"""Compare real integer kernels across a graph cut and overlapped enlargement"""

import json

import numpy as np
import pytest

fb = pytest.importorskip("ai_edge_litert.schema_py_generated")

from tinysr.common.io import sha256
from tinysr.conversion.face_split import is_constant, pack, prepare, separate, unpack
from tinysr.models.face_lite import SCHEMA, SEMANTICS
from tinysr.models.face_split import SplitFace, regions, resize
from tinysr.models.runtime import interpreter


def fixture_model(path, channels=4, blocks=1, nonzero_empty_buffers=False):
    """Build a nonzero residual model with the same enlargement geometry as the GAN"""
    rng = np.random.default_rng(19)
    model, graph = fb.ModelT(), fb.SubGraphT()
    model.version, model.subgraphs = 3, [graph]
    model.buffers, model.operatorCodes = [fb.BufferT()], []
    graph.tensors, graph.operators = [], []
    codes = {}

    def buffer(data):
        item = fb.BufferT()
        item.data = np.frombuffer(data, dtype=np.uint8).copy()
        model.buffers.append(item)
        return len(model.buffers) - 1

    def tensor(shape, scale, zero, dtype=fb.TensorType.INT8, data=None):
        item = fb.TensorT()
        item.name = f"tensor_{len(graph.tensors)}".encode()
        item.shape, item.type, item.buffer = list(shape), dtype, 0 if data is None else buffer(data)
        item.quantization = fb.QuantizationParametersT()
        item.quantization.scale, item.quantization.zeroPoint = [scale], [zero]
        graph.tensors.append(item)
        return len(graph.tensors) - 1

    def op(code, inputs, output, options, kind):
        if code not in codes:
            item = fb.OperatorCodeT()
            item.builtinCode, item.deprecatedBuiltinCode = code, min(code, 127)
            item.version = 3 if code == fb.BuiltinOperator.CONV_2D else 2
            codes[code] = len(model.operatorCodes)
            model.operatorCodes.append(item)
        item = fb.OperatorT()
        item.opcodeIndex, item.inputs, item.outputs = codes[code], inputs, [output]
        item.builtinOptions, item.builtinOptionsType = options, kind
        graph.operators.append(item)
        return output

    def conv(value, colors, scale=0.025, zero=-9, relu=False):
        inp = graph.tensors[value]
        batch, height, width, channels = inp.shape
        kernel = rng.integers(-3, 4, (colors, 3, 3, channels), dtype=np.int8)
        weights = tensor(kernel.shape, 0.02, 0, data=kernel.tobytes())
        # use nonuniform per-output-channel scales to exercise preserved quantization
        scales = np.linspace(0.015, 0.025, colors, dtype=np.float32)
        graph.tensors[weights].quantization.scale = scales
        graph.tensors[weights].quantization.zeroPoint = np.zeros(colors, dtype=np.int64)
        graph.tensors[weights].quantization.quantizedDimension = 0
        bias = rng.integers(-10, 11, colors, dtype=np.int32)
        biases = tensor([colors], 0.001, 0, fb.TensorType.INT32, bias.tobytes())
        graph.tensors[biases].quantization.scale = scales * inp.quantization.scale[0]
        graph.tensors[biases].quantization.zeroPoint = np.zeros(colors, dtype=np.int64)
        output = tensor([batch, height, width, colors], scale, zero)
        options = fb.Conv2DOptionsT()
        options.padding, options.strideH, options.strideW = fb.Padding.SAME, 1, 1
        options.dilationHFactor, options.dilationWFactor = 1, 1
        options.fusedActivationFunction = fb.ActivationFunctionType.RELU if relu else fb.ActivationFunctionType.NONE
        return op(fb.BuiltinOperator.CONV_2D, [value, weights, biases], output,
                  options, fb.BuiltinOptions.Conv2DOptions)

    def add(first, second):
        output = tensor(graph.tensors[first].shape, 0.025, -9)
        return op(fb.BuiltinOperator.ADD, [first, second], output,
                  fb.AddOptionsT(), fb.BuiltinOptions.AddOptions)

    def scaled(value):
        constant = tensor([], 0.1, 0, data=np.array([1],dtype=np.int8).tobytes())
        output = tensor(graph.tensors[value].shape, 0.025, -9)
        # the scalar comes first to exercise commutative-input shape propagation
        return op(fb.BuiltinOperator.MUL, [constant, value], output,
                  fb.MulOptionsT(), fb.BuiltinOptions.MulOptions)

    low = tensor([1, 4, 4, 3], 1/255, -128)
    initial = conv(low, channels)
    value = initial
    for _ in range(blocks):
        value = add(value, scaled(conv(conv(value, channels, relu=True), channels)))
    value = add(initial, conv(value, channels))
    for stage in range(3):
        value = conv(value, channels*4, 0.019 + stage * 0.003, -7 + stage)
        shape = graph.tensors[value].shape
        output = tensor([1, shape[1]*2, shape[2]*2, channels], 0.019 + stage * 0.003, -7 + stage)
        options = fb.DepthToSpaceOptionsT()
        options.blockSize = 2
        value = op(fb.BuiltinOperator.DEPTH_TO_SPACE, [value], output,
                   options, fb.BuiltinOptions.DepthToSpaceOptions)
    value = conv(value, 3, scale=0.003, zero=5)
    graph.inputs, graph.outputs = [low], [value]
    if nonzero_empty_buffers:
        # converter exports can assign distinct empty buffers to all runtime tensors
        for item in graph.tensors:
            if not is_constant(model, item):
                item.buffer = len(model.buffers)
                model.buffers.append(fb.BufferT())
    path.write_bytes(pack(model))
    metadata = {"schema": SCHEMA, "semantics": SEMANTICS,
                "model_sha256": sha256(path), "objective": "synthetic_test",
                "model_config": {"architecture": "residual", "channels": channels,
                                 "blocks": blocks, "scale": 8, "input_size": 128}}
    path.with_suffix(".json").write_text(json.dumps(metadata))
    return path


@pytest.fixture(params=[False, True], ids=["buffer-zero", "nonzero-empty-buffers"])
def split(tmp_path, request):
    source = fixture_model(tmp_path / "model.tflite", nonzero_empty_buffers=request.param)
    folder = tmp_path / "split"
    prepare(source, folder, side=13, core=4)
    return source, folder


def invoke(runtime, values):
    inp, out = resize(runtime, values.shape)
    runtime.set_tensor(inp["index"], values)
    runtime.invoke()
    return runtime.get_tensor(out["index"])


@pytest.mark.parametrize("height,width", [(13,13), (17,19), (8,8), (3,5), (1,1), (9,2)])
def test_raw_integer_output_matches_at_internal_and_true_image_edges(split, height, width):
    source, folder = split
    rng = np.random.default_rng(43)
    values = rng.integers(-128, 128, (1,height,width,3), dtype=np.int8)
    expected = invoke(interpreter(source), values)
    actual = SplitFace(folder).raw(values)
    np.testing.assert_array_equal(actual, expected)
    assert np.ptp(expected.astype(np.int16)) > 0


def test_same_split_runs_all_restoration_sizes(split):
    source, folder = split
    runtime, predictor = interpreter(source), SplitFace(folder)
    for side in (128, 85, 64):
        values = np.random.default_rng(side).integers(-128,128,(1,side,side,3),dtype=np.int8)
        np.testing.assert_array_equal(predictor.raw(values), invoke(runtime, values))


def test_graph_cut_preserves_constants_quantization_and_operator_versions(split):
    source, folder = split
    original = unpack(source.read_bytes())
    retained = [unpack((folder / (name + ".tflite")).read_bytes())
                for name in ("features", "enlargement")]
    assert sum(len(part.subgraphs[0].operators) for part in retained) == len(original.subgraphs[0].operators)
    original_tensors = {tensor.name: tensor for tensor in original.subgraphs[0].tensors}
    original_codes = {(code.builtinCode, code.version) for code in original.operatorCodes}
    for part in retained:
        assert {(code.builtinCode, code.version) for code in part.operatorCodes} <= original_codes
        for tensor in part.subgraphs[0].tensors:
            previous = original_tensors[tensor.name]
            for field in ("scale", "zeroPoint"):
                np.testing.assert_array_equal(getattr(tensor.quantization,field), getattr(previous.quantization,field))
            assert tensor.quantization.quantizedDimension == previous.quantization.quantizedDimension
            if is_constant(part, tensor):
                np.testing.assert_array_equal(part.buffers[tensor.buffer].data,
                                              original.buffers[previous.buffer].data)


def test_changed_component_is_rejected_before_execution(split):
    _, folder = split
    (folder / "features.tflite").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        SplitFace(folder)


def test_unsupported_enlargement_activation_is_rejected(tmp_path):
    source = fixture_model(tmp_path / "model.tflite")
    changed = unpack(source.read_bytes())
    changed.subgraphs[0].operators[-7].builtinOptions.fusedActivationFunction = fb.ActivationFunctionType.RELU
    with pytest.raises(ValueError, match="unactivated"):
        separate(pack(changed), channels=4)


def test_missing_live_boundary_dependency_is_rejected(tmp_path):
    source = fixture_model(tmp_path / "model.tflite")
    changed = unpack(source.read_bytes())
    inputs = list(changed.subgraphs[0].operators[-7].inputs)
    inputs[1] = int(changed.subgraphs[0].inputs[0])
    changed.subgraphs[0].operators[-7].inputs = inputs
    with pytest.raises(ValueError):
        separate(pack(changed), channels=4)


def test_region_coverage_and_context_are_exact():
    for side in range(1, 40):
        coverage = np.zeros(side, dtype=np.int8)
        for start, end, left, right in regions(side, 7, 2):
            coverage[start:end] += 1
            assert right - left == min(side, 11)
            assert left == 0 or start-left >= 2
            assert right == side or right-end >= 2
        np.testing.assert_array_equal(coverage, np.ones(side))


def test_preparation_will_not_replace_an_existing_output(split):
    source, folder = split
    saved = (folder / "split.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare(source, folder)
    assert (folder / "split.json").read_bytes() == saved


def test_dataset_review_exercises_the_four_agreed_cases_and_exports_no_photos(tmp_path):
    from PIL import Image
    from zipfile import ZipFile
    from tinysr.evaluation.split_review import review

    source = fixture_model(tmp_path / "model.tflite")
    images = tmp_path / "dataset"
    images.mkdir()
    # a nonuniform dataset fixture exercises rendering as well as raw integer equality
    y, x = np.indices((1024,1024))
    pixels = np.stack((x % 256, y % 256, (x+y) % 256), axis=-1).astype(np.uint8)
    Image.fromarray(pixels).save(images / "sample.png")
    output = tmp_path / "review"
    report = review(source, output, images=images, count=1)
    assert report["status"] == "passed"
    assert [row["test"] for row in report["cases"]] == [
        "upscale_128_to_1024", "restore_2x_to_256", "restore_3x_to_256", "restore_4x_to_256"]
    assert [row["input_shape"][0] for row in report["cases"]] == [128,128,85,64]
    assert all(row["rendered_max_absolute_error"] == 0 for row in report["cases"])
    assert len(list((output / "local_only").rglob("comparison.png"))) == 4
    with ZipFile(output / "metrics_only.zip") as archive:
        assert archive.namelist() == ["report.json"]
        contents = archive.read("report.json").decode()
    assert str(tmp_path) not in contents and "sample.png" not in contents
    assert report["camera_measured"] is False
    # both stored components retain the requested fixed dimensions for a later device check
    features = interpreter(output / "components/features.tflite")
    enlargement = interpreter(output / "components/enlargement.tflite")
    assert list(features.get_input_details()[0]["shape"]) == [1,128,128,3]
    assert list(enlargement.get_input_details()[0]["shape"]) == [1,20,20,4]


def test_synthetic_review_cannot_be_confused_with_a_face_quality_measurement(tmp_path):
    from tinysr.evaluation.split_review import review

    source = fixture_model(tmp_path / "model.tflite")
    report = review(source, tmp_path / "review", synthetic=True)
    assert report["input_kind"] == "synthetic"
    assert all(row["test"] == "synthetic" for row in report["cases"])
    assert not (tmp_path / "review/local_only").exists()


def test_split_predictor_keeps_the_existing_compositor_contract(split):
    from PIL import Image
    from tinysr.models.face_lite import LiteFace
    from tinysr.models.face_inference import reconstruct

    source, folder = split
    pixels = np.random.default_rng(31).integers(0,256,(13,17,3),dtype=np.uint8)
    photo = Image.fromarray(pixels)
    expected = reconstruct(photo, LiteFace(source))
    actual = reconstruct(photo, SplitFace(folder))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("empty_buffers", [False, True])
def test_nominal_c64_b16_components_allocate_without_the_64_mib_array(tmp_path, empty_buffers):
    source = fixture_model(tmp_path / "model.tflite", channels=64, blocks=16,
                           nonzero_empty_buffers=empty_buffers)
    manifest = prepare(source, tmp_path / "split")
    features, enlargement = (manifest["components"][name] for name in ("features", "enlargement"))
    assert features["largest_individual_array_bytes"] == 1024**2
    assert enlargement["largest_individual_array_bytes"] == 1638400
    assert features["output"]["shape"] == [1,128,128,64]
    assert enlargement["output"]["shape"] == [1,160,160,3]
    # execute this full width and depth on a smaller image with real integer kernels
    values = np.random.default_rng(83).integers(-128,128,(1,17,17,3),dtype=np.int8)
    np.testing.assert_array_equal(SplitFace(tmp_path / "split").raw(values),
                                  invoke(interpreter(source), values))


def test_review_retains_a_failed_parity_report_instead_of_accepting_similar_pixels(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from tinysr.evaluation.split_review import review

    source = fixture_model(tmp_path / "model.tflite")
    original = SplitFace.raw

    def changed(self, encoded, progress=None):
        value = original(self, encoded, progress)
        value[0,0,0,0] = -128 if value[0,0,0,0] != -128 else 127
        return value

    monkeypatch.setattr(SplitFace, "raw", changed)
    output = tmp_path / "review"
    with pytest.raises(RuntimeError, match="differs"):
        review(source, output, synthetic=True)
    with ZipFile(output / "metrics_only.zip") as archive:
        report = json.loads(archive.read("report.json"))
    assert report["status"] == "failed_parity"
    assert all(row["raw_max_absolute_error"] > 0 for row in report["cases"])


def test_buffer_numbers_do_not_decide_whether_tensor_data_is_constant(tmp_path):
    source = fixture_model(tmp_path / "model.tflite", nonzero_empty_buffers=True)
    model = unpack(source.read_bytes())
    graph = model.subgraphs[0]
    assert graph.tensors[int(graph.inputs[0])].buffer > 0
    assert not is_constant(model, graph.tensors[int(graph.inputs[0])])
    kernel = graph.tensors[int(graph.operators[0].inputs[1])]
    assert is_constant(model, kernel)
    # an all-zero weight buffer still contains stored constants
    model.buffers[kernel.buffer].data = np.zeros_like(model.buffers[kernel.buffer].data)
    assert is_constant(model, kernel)


def test_shape_propagation_handles_an_operator_computed_scalar_before_the_image(tmp_path):
    from copy import deepcopy

    source = fixture_model(tmp_path / "model.tflite", nonzero_empty_buffers=True)
    model = unpack(source.read_bytes())
    graph = model.subgraphs[0]
    position = next(i for i, op in enumerate(graph.operators)
                    if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.MUL)
    multiply = graph.operators[position]
    scalar = int(multiply.inputs[0])
    computed = deepcopy(graph.tensors[scalar])
    computed.name, computed.buffer = b"computed_scalar", 0
    graph.tensors.append(computed)
    computed_index = len(graph.tensors) - 1
    code = fb.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = fb.BuiltinOperator.QUANTIZE
    code.version = 2
    model.operatorCodes.append(code)
    operation = fb.OperatorT()
    operation.opcodeIndex = len(model.operatorCodes) - 1
    operation.inputs, operation.outputs = [scalar], [computed_index]
    graph.operators.insert(position, operation)
    multiply.inputs = [computed_index, int(multiply.inputs[1])]
    source.write_bytes(pack(model))
    metadata_path = source.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    metadata["model_sha256"] = sha256(source)
    metadata_path.write_text(json.dumps(metadata))
    folder = tmp_path / "split"
    prepare(source, folder, side=13, core=4)
    values = np.random.default_rng(61).integers(-128,128,(1,13,17,3),dtype=np.int8)
    np.testing.assert_array_equal(SplitFace(folder).raw(values), invoke(interpreter(source), values))
