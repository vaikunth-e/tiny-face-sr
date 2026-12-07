"""Separate an existing integer FaceSR graph without recalibrating its weights"""

from copy import deepcopy
from pathlib import Path
import json

import numpy as np

from tinysr.common.io import sha256
from tinysr.models.face_lite import model_description
from tinysr.models.runtime import interpreter

SCHEMA = "tinysr.face_split.v1"
MARGIN = 2


def schema():
    """Use the schema distributed with the installed inference or conversion runtime"""
    try:
        from ai_edge_litert import schema_py_generated
    except ImportError:
        from tensorflow.lite.python import schema_py_generated
    return schema_py_generated


def unpack(raw):
    """Read owned model objects so edits cannot change the original model bytes"""
    fb = schema()
    if raw[4:8] != b"TFL3":
        raise ValueError("Expected a TFLite model")
    return fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(raw, 0))


def pack(model):
    """Serialize the existing integer graph without invoking a converter"""
    import flatbuffers

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def operation_code(model, op):
    """Read modern and legacy builtin operator codes consistently"""
    code = model.operatorCodes[op.opcodeIndex]
    return max(code.builtinCode, code.deprecatedBuiltinCode)


def is_constant(model, tensor):
    """Identify stored data by its contents, not by whether its buffer number is zero"""
    data = model.buffers[tensor.buffer].data
    return data is not None and len(data) > 0


def component(model, operators, input_index, output_index):
    """Retain one connected component and only its own tensors and constant buffers"""
    result = deepcopy(model)
    graph = result.subgraphs[0]
    selected = [graph.operators[index] for index in operators]
    used = {input_index, output_index}
    for op in selected:
        used.update(int(index) for index in (*op.inputs, *op.outputs) if index >= 0)
        if op.intermediates is not None and len(op.intermediates):
            raise ValueError("Operator-owned intermediate tensors are not supported")
    indices = sorted(used)
    remap = {old: new for new, old in enumerate(indices)}
    graph.tensors = [graph.tensors[index] for index in indices]
    for op in selected:
        op.inputs = [remap[int(index)] if index >= 0 else -1 for index in op.inputs]
        op.outputs = [remap[int(index)] for index in op.outputs]
    graph.operators = selected
    graph.inputs, graph.outputs = [remap[input_index]], [remap[output_index]]
    buffers = sorted({0, *(tensor.buffer for tensor in graph.tensors)})
    buffer_map = {old: new for new, old in enumerate(buffers)}
    result.buffers = [result.buffers[index] for index in buffers]
    for tensor in graph.tensors:
        tensor.buffer = buffer_map[tensor.buffer]
        # signatures refer to the old graph's fixed input and tensor numbering
        tensor.shapeSignature = None
    codes = sorted({op.opcodeIndex for op in selected})
    code_map = {old: new for new, old in enumerate(codes)}
    result.operatorCodes = [result.operatorCodes[index] for index in codes]
    for op in selected:
        op.opcodeIndex = code_map[op.opcodeIndex]
    result.signatureDefs, result.metadata, result.metadataBuffer = None, None, None
    return result


def separate(raw, channels):
    """Recognize the residual 8x enlargement chain and preserve every quantization step"""
    fb = schema()
    model = unpack(raw)
    if len(model.subgraphs) != 1:
        raise ValueError("Expected one inference subgraph")
    graph = model.subgraphs[0]
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise ValueError("Expected one RGB input and one correction output")
    if any(buffer.offset or buffer.size for buffer in model.buffers):
        raise ValueError("External constant buffers are not supported")
    for tensor in graph.tensors:
        if tensor.type not in (fb.TensorType.INT8, fb.TensorType.INT32) or tensor.isVariable:
            raise ValueError("Expected a fully integer inference graph")
    expected = [fb.BuiltinOperator.CONV_2D, fb.BuiltinOperator.DEPTH_TO_SPACE] * 3
    expected += [fb.BuiltinOperator.CONV_2D]
    cut = len(graph.operators) - len(expected)
    tail = graph.operators[cut:]
    if cut < 1 or [operation_code(model, op) for op in tail] != expected:
        raise ValueError("Expected three convolution/shuffle stages and an RGB convolution")
    boundary = int(tail[0].inputs[0])
    previous = boundary
    for position, op in enumerate(tail):
        if len(op.outputs) != 1 or int(op.inputs[0]) != previous:
            raise ValueError("Enlargement must be a single connected chain")
        options = op.builtinOptions
        if position % 2 == 0:
            kernel = graph.tensors[int(op.inputs[1])]
            colors = 3 if position == 6 else channels * 4
            if list(kernel.shape) != [colors, 3, 3, channels]:
                raise ValueError("Unexpected enlargement convolution geometry")
            if (options.padding != fb.Padding.SAME or options.strideH != 1
                    or options.strideW != 1 or options.dilationHFactor != 1
                    or options.dilationWFactor != 1
                    or options.fusedActivationFunction != fb.ActivationFunctionType.NONE):
                raise ValueError("Enlargement requires unactivated stride-one 3x3 convolutions")
            # all other inputs must be constants, never an unpreserved skip connection
            if any(not is_constant(model, graph.tensors[int(index)])
                   for index in op.inputs[1:] if index >= 0):
                raise ValueError("Enlargement has another live input")
        elif options.blockSize != 2:
            raise ValueError("Expected three 2x pixel shuffles")
        previous = int(op.outputs[0])
    if previous != int(graph.outputs[0]):
        raise ValueError("The RGB convolution must be the graph output")
    if list(graph.tensors[boundary].shape)[-1] != channels:
        raise ValueError("Feature channels differ from the model description")
    first = component(model, range(cut), int(graph.inputs[0]), boundary)
    second = component(model, range(cut, len(graph.operators)), boundary, previous)
    # a graph cut is valid only when the boundary is the sole nonconstant dependency
    for part in (first, second):
        available = set(part.subgraphs[0].inputs)
        available.update(i for i, tensor in enumerate(part.subgraphs[0].tensors)
                         if is_constant(part, tensor))
        for op in part.subgraphs[0].operators:
            if any(int(index) not in available for index in op.inputs if index >= 0):
                raise ValueError("Graph cut would omit a live dependency")
            available.update(int(index) for index in op.outputs)
    return first, second


def fixed_shape(model, shape):
    """Propagate fixed component dimensions without allocating the full original network"""
    fb = schema()
    graph = model.subgraphs[0]
    graph.tensors[int(graph.inputs[0])].shape = list(shape)
    for op in graph.operators:
        inputs = [graph.tensors[int(index)] for index in op.inputs if index >= 0]
        value = list(inputs[0].shape)
        code = operation_code(model, op)
        if code in (fb.BuiltinOperator.ADD, fb.BuiltinOperator.MUL):
            # scalars can appear before images even when computed by another operator
            value = list(np.broadcast_shapes(*(tensor.shape for tensor in inputs)))
        elif code == fb.BuiltinOperator.CONV_2D:
            value[-1] = int(graph.tensors[int(op.inputs[1])].shape[0])
            options = op.builtinOptions
            if (options.padding != fb.Padding.SAME or options.strideH != 1
                    or options.strideW != 1):
                raise ValueError("Feature extraction requires same-padded stride-one convolutions")
        elif code == fb.BuiltinOperator.DEPTH_TO_SPACE:
            factor = op.builtinOptions.blockSize
            value = [value[0], value[1] * factor, value[2] * factor, value[3] // factor**2]
        elif code not in (fb.BuiltinOperator.RELU, fb.BuiltinOperator.RELU6,
                          fb.BuiltinOperator.QUANTIZE):
            raise ValueError("Unsupported operator in feature extraction: " + str(code))
        for index in op.outputs:
            graph.tensors[int(index)].shape = value.copy()
    return model


def tensor_description(detail):
    """Record integer geometry and affine units without runtime-specific objects"""
    return {"shape": detail["shape"].tolist(), "dtype": np.dtype(detail["dtype"]).name,
            "scale": float(detail["quantization"][0]),
            "zero_point": int(detail["quantization"][1])}


def array_bound(model):
    """Report the largest live array shape, not the allocator's arena or total peak"""
    fb = schema()
    return max(int(np.prod(tensor.shape)) * (4 if tensor.type == fb.TensorType.INT32 else 1)
               for tensor in model.subgraphs[0].tensors if not is_constant(model, tensor))


def prepare(source, output, side=128, core=16):
    """Write two fixed integer components and a manifest bound to their exact bytes"""
    source, output = Path(source), Path(output)
    if side < 1 or core < 1:
        raise ValueError("Input side and retained region side must be positive")
    metadata = model_description(source)
    config = metadata["model_config"]
    if config["architecture"] != "residual" or config["scale"] != 8:
        raise ValueError("This split supports the residual 8x model")
    features, enlargement = separate(source.read_bytes(), config["channels"])
    window = min(side, core + 2 * MARGIN)
    features = fixed_shape(features, [1, side, side, 3])
    enlargement = fixed_shape(enlargement, [1, window, window, config["channels"]])
    output.mkdir(parents=True, exist_ok=False)
    entries = {}
    for name, model in (("features", features), ("enlargement", enlargement)):
        path = output / (name + ".tflite")
        path.write_bytes(pack(model))
        print(f"Checking {name}: {path.stat().st_size:,} bytes", flush=True)
        runtime = interpreter(path)
        entries[name] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
                         "input": tensor_description(runtime.get_input_details()[0]),
                         "output": tensor_description(runtime.get_output_details()[0]),
                         "largest_individual_array_bytes": array_bound(model)}
        del runtime
    a, b = entries["features"]["output"], entries["enlargement"]["input"]
    if any(a[field] != b[field] for field in ("dtype", "scale", "zero_point")):
        raise ValueError("Component feature units changed at the graph cut")
    manifest = {"schema": SCHEMA, "source_sha256": sha256(source), "model_config": config,
                "core": core, "margin": MARGIN, "input_side": side, "components": entries,
                "weights_retrained": False, "quantization_recalibrated": False,
                "camera_measured": False}
    (output / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
