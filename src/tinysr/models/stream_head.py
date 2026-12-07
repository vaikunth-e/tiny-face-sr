"""Check a native streaming schedule against unchanged TFLite enlargement operators"""

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from tinysr.conversion.face_split import is_constant, operation_code, schema, unpack


class Layer(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p) for name in ("weights", "bias", "multipliers", "shifts")
    ] + [
        (name, ctypes.c_int)
        for name in (
            "input_channels",
            "filters",
            "input_zero",
            "output_zero",
            "factor",
            "single_rounding",
        )
    ]


def build(output, compiler=None):
    """Compile a host reference library without changing the camera firmware"""
    compiler = compiler or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("The optional native prototype needs g++ or clang++")
    source = Path(__file__).parents[1] / "native/stream_head.cpp"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


def parameters(raw):
    """Read four unactivated 3x3 convolutions and their original affine integer units"""
    fb, model = schema(), unpack(raw)
    graph = model.subgraphs[0]
    expected = [fb.BuiltinOperator.CONV_2D, fb.BuiltinOperator.DEPTH_TO_SPACE] * 3 + [
        fb.BuiltinOperator.CONV_2D
    ]
    if [operation_code(model, op) for op in graph.operators] != expected:
        raise ValueError("Expected the verified four-convolution enlargement chain")
    storage, specs = [], []
    for index, op in enumerate(graph.operators[::2]):
        tensors = [graph.tensors[int(i)] for i in op.inputs]
        inp, kernel, bias = tensors
        out = graph.tensors[int(op.outputs[0])]
        options = op.builtinOptions
        if (
            list(kernel.shape)[1:3] != [3, 3]
            or options.strideH != 1
            or options.strideW != 1
            or options.padding != fb.Padding.SAME
            or options.fusedActivationFunction != fb.ActivationFunctionType.NONE
            or options.dilationHFactor != 1
            or options.dilationWFactor != 1
        ):
            raise ValueError("Unsupported convolution geometry")
        if (
            any(t.type != fb.TensorType.INT8 for t in (inp, kernel, out))
            or bias.type != fb.TensorType.INT32
        ):
            raise ValueError("Expected INT8 activations/weights and INT32 bias")
        if not is_constant(model, kernel) or not is_constant(model, bias):
            raise ValueError("Weights must be constants")
        filters, _, _, channels = map(int, kernel.shape)
        if int(kernel.quantization.quantizedDimension) != 0 or np.any(
            kernel.quantization.zeroPoint
        ):
            raise ValueError("Expected symmetric output-channel weight quantization")
        scales = np.asarray(kernel.quantization.scale, dtype=np.float64)
        if (
            len(scales) != filters
            or len(inp.quantization.scale) != 1
            or len(out.quantization.scale) != 1
        ):
            raise ValueError("Expected per-channel weights and per-tensor activations")
        real = (
            float(inp.quantization.scale[0]) * scales / float(out.quantization.scale[0])
        )
        multipliers, shifts = [], []
        for scale in real:
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid quantization scale")
            fraction, shift = math.frexp(scale)
            multiplier = math.floor(fraction * (1 << 31) + 0.5)
            if multiplier == 1 << 31:
                multiplier //= 2
                shift += 1
            if shift < -31 or shift > 30:
                raise ValueError("Unsupported multiplier range")
            multipliers.append(multiplier)
            shifts.append(shift)
        arrays = [
            np.frombuffer(bytes(model.buffers[kernel.buffer].data), np.int8).copy(),
            np.frombuffer(bytes(model.buffers[bias.buffer].data), "<i4").copy(),
            np.array(multipliers, np.int32),
            np.array(shifts, np.int32),
        ]
        if arrays[0].size != filters * 9 * channels or arrays[1].size != filters:
            raise ValueError("Invalid constant length")
        storage.extend(arrays)
        specs.append(
            Layer(
                *(a.ctypes.data for a in arrays),
                channels,
                filters,
                int(inp.quantization.zeroPoint[0]),
                int(out.quantization.zeroPoint[0]),
                1 if index == 3 else 2,
                1,
            )
        )
        if index < 3:
            shuffle = graph.operators[index * 2 + 1]
            result = graph.tensors[int(shuffle.outputs[0])]
            if shuffle.builtinOptions.blockSize != 2 or any(
                not np.array_equal(
                    getattr(out.quantization, name), getattr(result.quantization, name)
                )
                for name in ("scale", "zeroPoint")
            ):
                raise ValueError("Shuffle must preserve integer units")
    return storage, (Layer * 4)(*specs)


class StreamHead:
    """Execute the same dense connections using three retained rows per stage"""

    def __init__(self, model, library):
        self.storage, self.specs = parameters(Path(model).read_bytes())
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.run = self.library.tinysr_stream
        self.run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(Layer),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.run.restype = ctypes.c_int

    def __call__(self, inputs, group=16, single_rounding=False):
        if (
            inputs.dtype != np.int8
            or inputs.ndim != 4
            or inputs.shape[0] != 1
            or inputs.shape[-1] != self.specs[0].input_channels
        ):
            raise ValueError("Expected one NHWC INT8 feature image")
        if group < 1:
            raise ValueError("Output-channel group must be positive")
        inputs = np.ascontiguousarray(inputs)
        _, h, w, _ = inputs.shape
        output = np.empty((1, h * 8, w * 8, 3), np.int8)
        for layer in self.specs:
            layer.single_rounding = int(single_rounding)
        stats = (ctypes.c_uint64 * 6)()
        code = self.run(
            inputs.ctypes.data, h, w, self.specs, group, output.ctypes.data, stats
        )
        if code:
            raise RuntimeError(f"Native streaming refused execution: {code}")
        return output, {
            "row_buffer_bytes": stats[0],
            "executed_nonpadding_macs": stats[1],
            "convolution_rows": list(stats)[2:],
            "input_bytes": inputs.nbytes,
            "output_bytes": output.nbytes,
            "group": group,
            "rounding": "single_rounding"
            if single_rounding
            else "gemmlowp_double_rounding",
            "camera_measured": False,
            "optimized_arm_kernels": False,
            "buffer_accounting_excludes": [
                "weights",
                "allocator_overhead",
                "stack",
                "Python",
                "interpreter",
            ],
        }
