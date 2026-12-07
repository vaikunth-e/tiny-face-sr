"""Compare native row scheduling and channel groups to unchanged integer operators"""

import shutil

import numpy as np
import pytest
from test_face_split import fixture_model
from tinysr.conversion.face_split import fixed_shape, pack, separate
from tinysr.models.stream_head import StreamHead, build


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if not (shutil.which("g++") or shutil.which("clang++")):
        pytest.skip("optional C++ host compiler")
    return build(tmp_path_factory.mktemp("native") / "stream.so")


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (7, 6)])
@pytest.mark.parametrize("group", [1, 3, 8, 64])
def test_native_stream_matches_integer_graph(tmp_path, library, shape, group):
    source = tmp_path / "whole.tflite"
    fixture_model(source)
    _, head = separate(source.read_bytes(), 4)
    h, w = shape
    head = fixed_shape(head, [1, h, w, 4])
    path = tmp_path / "head.tflite"
    path.write_bytes(pack(head))
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    runtime = Interpreter(
        model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    runtime.allocate_tensors()
    value = np.random.default_rng(12).integers(-128, 128, (1, h, w, 4), dtype=np.int8)
    runtime.set_tensor(runtime.get_input_details()[0]["index"], value)
    runtime.invoke()
    expected = runtime.get_tensor(runtime.get_output_details()[0]["index"])
    actual, stats = StreamHead(path, library)(value, group, single_rounding=False)
    np.testing.assert_array_equal(actual, expected)
    assert stats["convolution_rows"] == [h, h * 2, h * 4, h * 8]
    assert stats["row_buffer_bytes"] < 100000


def test_full_width_channel_geometry_and_group_invariance(tmp_path, library):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    source = tmp_path / "whole.tflite"
    fixture_model(source, channels=64)
    _, head = separate(source.read_bytes(), 64)
    head = fixed_shape(head, [1, 3, 5, 64])
    path = tmp_path / "head.tflite"
    path.write_bytes(pack(head))
    runtime = Interpreter(
        model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_REF
    )
    runtime.allocate_tensors()
    value = np.random.default_rng(116).integers(-128, 128, (1, 3, 5, 64), dtype=np.int8)
    runtime.set_tensor(runtime.get_input_details()[0]["index"], value)
    runtime.invoke()
    expected = runtime.get_tensor(runtime.get_output_details()[0]["index"])
    engine = StreamHead(path, library)
    for group in (8, 16, 32, 256):
        actual, stats = engine(value, group)
        np.testing.assert_array_equal(actual, expected)
        assert stats["convolution_rows"] == [3, 6, 12, 24]
