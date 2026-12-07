"""Measure numerical agreement of candidate enlargement schedules on desktop"""

import argparse
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from tinysr.common.io import sha256, write_json
from tinysr.models.folded_head import extract_head, fold
from tinysr.models.generative import generator
from tinysr.models.stream_head import StreamHead, build


def review(checkpoint, components, output, native=False):
    """Use actual trained weights, synthetic features and explicit reference/optimized gates"""
    output, components = Path(output), Path(components)
    if output.exists():
        raise FileExistsError("Use a new prototype output directory")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["model_config"]
    if (config.get("architecture"), config["scale"]) != ("residual", 8):
        raise ValueError("Expected a residual 8x checkpoint")
    model = generator(config)
    model.load_state_dict(saved["model_state"], strict=True)
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    print("Deriving affine head from trained weights; 192 output phases", flush=True)
    began = time.perf_counter()
    folded = fold(
        model, lambda done, total: print(f"Fold phases {done}/{total}", flush=True)
    )
    plain = extract_head(model).double()
    records = []
    torch.manual_seed(112)
    with torch.no_grad():
        for h, w in ((5, 5), (7, 9), (12, 6)):
            value = torch.randn(1, config["channels"], h, w, dtype=torch.float64)
            expected, actual = plain(value), folded(value)
            records.append(
                {
                    "input_hw": [h, w],
                    "max_absolute_error": float((actual - expected).abs().max()),
                }
            )
    if max(r["max_absolute_error"] for r in records) > 1e-9:
        raise ValueError("Affine head failed numerical agreement; retain this output")
    torch.save(
        {
            "schema": "tinysr.affine_head_research.v1",
            "state": folded.state_dict(),
            "model_config": config,
            "checkpoint_sha256": sha256(checkpoint),
            "boundary_method": "original_head_strips",
            "integer_equivalence_claimed": False,
        },
        output / "affine_head.pt",
    )
    c = config["channels"]
    n = config["input_size"]
    report = {
        "schema": "tinysr.execution_desktop.v1",
        "checkpoint_sha256": sha256(checkpoint),
        "affine_seconds": time.perf_counter() - began,
        "affine_tests": records,
        "affine_boundary_method": "original_head_strips",
        "collapsed_interior_macs": n * n * c * 192 * 25,
        "collapsed_interior_macs_exclude": [
            "original-head border work",
            "feature extraction",
        ],
        "synthetic_features": True,
        "image_quality_measured": False,
        "camera_measured": False,
        "approved_for_deployment": False,
        "native": [],
    }
    if native:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        library = build(output / "stream_head.so")
        head = components / "enlargement.tflite"
        executor = StreamHead(head, library)
        inputs = np.random.default_rng(113).integers(
            -128, 128, (1, 7, 6, c), dtype=np.int8
        )
        engines = {}
        for label, kind in (
            ("reference", OpResolverType.BUILTIN_REF),
            ("optimized", OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES),
        ):
            runtime = Interpreter(
                model_path=str(head), experimental_op_resolver_type=kind, num_threads=1
            )
            runtime.resize_tensor_input(
                runtime.get_input_details()[0]["index"],
                list(inputs.shape),
                strict=False,
            )
            runtime.allocate_tensors()
            runtime.set_tensor(runtime.get_input_details()[0]["index"], inputs)
            runtime.invoke()
            engines[label] = runtime.get_tensor(
                runtime.get_output_details()[0]["index"]
            )
        for single in (False, True):
            for group in (8, 16, 32, 256):
                began = time.perf_counter()
                actual, stats = executor(inputs, group, single)
                report["native"].append(
                    {
                        **stats,
                        "desktop_seconds": time.perf_counter() - began,
                        "agreement": {
                            label: {
                                "exact": bool(np.array_equal(actual, expected)),
                                "max_int8_error": int(
                                    np.abs(
                                        actual.astype(np.int16)
                                        - expected.astype(np.int16)
                                    ).max()
                                ),
                            }
                            for label, expected in engines.items()
                        },
                    }
                )
    write_json(output / "report.json", report)
    with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(output / "report.json", "report.json")
    print("Prototype report:", output / "metrics_only.zip", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--components", type=Path, default=Path("work/split_int8_02/components")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--native",
        action="store_true",
        help="also build the optional host C++ reference",
    )
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
