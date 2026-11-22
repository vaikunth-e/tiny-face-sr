"""Isolated upstream inference worker, invoked by absolute path in a model environment"""

import argparse
import json
import sys
import time
from pathlib import Path


def components(request):
    """Import the exact upstream inference components before acquiring large checkpoints"""
    sys.path.insert(0, request["root"])
    if request["kind"] == "codeformer":
        import types

        # provide metadata without invoking the upstream source-tree installer
        version = types.ModuleType("basicsr.version")
        version.__version__ = (
            (Path(request["root"]) / "basicsr/VERSION").read_text().strip()
        )
        version.__gitsha__ = request["revision"]
        sys.modules["basicsr.version"] = version
        # upstream BasicSR imports this legacy name on recent torchvision releases
        import torchvision.transforms.functional as functional

        sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
        import cv2
        from basicsr.utils.registry import ARCH_REGISTRY
        from facelib.utils.face_restoration_helper import FaceRestoreHelper

        return ARCH_REGISTRY, FaceRestoreHelper, cv2
    if request["kind"] == "supir":
        import types

        # resolve upstream CLIP weights through their supported download path
        locations = types.ModuleType("CKPT_PTH")
        for key in (
            "LLAVA_CLIP_PATH",
            "LLAVA_MODEL_PATH",
            "SDXL_CLIP1_PATH",
            "SDXL_CLIP2_CKPT_PTH",
        ):
            setattr(locations, key, None)
        sys.modules["CKPT_PTH"] = locations
        from SUPIR.util import create_SUPIR_model, PIL2Tensor, Tensor2PIL, convert_dtype

        from sgm.modules.diffusionmodules import sampling
        from sgm.modules.encoders import modules
        from SUPIR.models.SUPIR_model import SUPIRModel

        return create_SUPIR_model, PIL2Tensor, Tensor2PIL, convert_dtype
    raise ValueError("Unknown external profile")


def run(request):
    """Fail on missing faces or failed inference instead of substituting input pixels"""
    import numpy as np
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("This external quality profile requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = Image.open(request["source"]).convert("RGB")
    sys.path.insert(0, request["root"])
    kind = request["kind"]
    if kind == "codeformer":
        ARCH_REGISTRY, FaceRestoreHelper, cv2 = components(request)
        network = (
            ARCH_REGISTRY.get("CodeFormer")(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            )
            .to("cuda")
            .eval()
        )
        weights = torch.load(
            request["checkpoint"], map_location="cpu", weights_only=True
        )
        network.load_state_dict(weights["params_ema"], strict=True)
        helper = FaceRestoreHelper(
            4,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=torch.device("cuda"),
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        native_bgr = np.asarray(source)[:, :, ::-1].copy()
        helper.read_image(native_bgr)
        # retain native coordinates because the helper otherwise enlarges small frames
        helper.input_img = native_bgr
        count = helper.get_face_landmarks_5(
            only_center_face=True, resize=640, eye_dist_threshold=5
        )
        if count != 1:
            raise ValueError("CodeFormer did not locate exactly one center face")
        x, y, w, h = request["roi"]
        center = np.asarray(helper.all_landmarks_5[0]).mean(axis=0)
        if not (x <= center[0] < x + w and y <= center[1] < y + h):
            raise ValueError("CodeFormer selected a face outside the confirmed ROI")
        helper.align_warp_face()
        # use the original unenhanced frame for alignment, never an SR result
        crop = helper.cropped_faces[0]
        tensor = torch.from_numpy(crop[:, :, ::-1].copy().transpose(2, 0, 1)).float()
        tensor = tensor.unsqueeze(0).to("cuda") / 127.5 - 1
        with torch.inference_mode():
            predicted = network(tensor, w=request["fidelity"], adain=True)[0]
        if not torch.isfinite(predicted).all():
            raise ValueError("Nonfinite face prediction")
        rgb = ((predicted[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        face = rgb.permute(1, 2, 0).cpu().numpy()[:, :, ::-1].copy()
        helper.add_restored_face(face, crop)
        helper.get_inverse_affine(None)
        # a shared bicubic background keeps this pipeline's comparison background controlled
        background = np.asarray(source.resize((1280, 960), Image.Resampling.BICUBIC))[
            :, :, ::-1
        ].copy()
        restored = helper.paste_faces_to_input_image(
            upsample_img=background, draw_box=False
        )
        image = Image.fromarray(cv2.cvtColor(restored, cv2.COLOR_BGR2RGB))
        scope = "face_detection_alignment_restoration_inverse_warp"
    elif kind == "supir":
        create_SUPIR_model, PIL2Tensor, Tensor2PIL, convert_dtype = components(request)
        import open_clip

        # the worker also runs directly in an isolated environment without tinysr installed
        if __package__:
            from .supir_loading import local_openclip_weights
        else:
            from supir_loading import local_openclip_weights

        with local_openclip_weights(
            open_clip, request["base_checkpoint"]
        ) as text_audit:
            network = create_SUPIR_model(request["configuration"], SUPIR_sign="Q")
        # keep autoencoder and text conditioning weights consistent with FP32 computation
        network.model.half()
        network.ae_dtype = convert_dtype("fp32")
        network.model.dtype = convert_dtype("fp16")
        network = network.to("cuda")
        # captioning is deliberately disabled to avoid another model and variable prompts
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        tensor, h, w = PIL2Tensor(source, upsacle=4, min_size=960)
        tensor = tensor.unsqueeze(0).to("cuda")[:, :3]
        with torch.inference_mode():
            samples = network.batchify_sample(
                tensor,
                [""],
                num_steps=50,
                restoration_scale=-1,
                s_churn=5,
                s_noise=1.01,
                cfg_scale=4.0,
                control_scale=1.0,
                seed=request["seed"],
                num_samples=1,
                p_p="a natural photograph",
                n_p="painting, illustration, deformed",
                color_fix_type="Wavelet",
                use_linear_CFG=True,
                use_linear_control_scale=False,
                cfg_scale_start=1.0,
                control_scale_start=0.0,
            )
        if len(samples) != 1 or not torch.isfinite(samples[0]).all():
            raise ValueError("Invalid diffusion prediction")
        image = Tensor2PIL(samples[0], h, w).convert("RGB")
        scope = "diffusion_sampling_transfer_and_color_fix"
    else:
        raise ValueError("Unknown external profile")
    torch.cuda.synchronize()
    stats = {
        "parameters": sum(p.numel() for p in network.parameters()),
        "wall_ms": (time.perf_counter() - begin) * 1000,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "timing_scope_local": scope,
    }
    if kind == "supir":
        stats["text_encoder_tensors_loaded"] = text_audit["text_tensors_loaded"]
    if image.size != (1280, 960):
        raise ValueError("External output geometry differs from exact x4")
    image.save(request["prediction"])
    Path(request["stats"]).write_text(json.dumps(stats), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--check-imports", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if args.check_imports:
        components(request)
        print("Upstream inference imports passed")
    else:
        run(request)
