"""Initialize SUPIR's OpenCLIP text branch from its existing SDXL checkpoint"""

from contextlib import contextmanager


@contextmanager
def local_openclip_weights(open_clip, checkpoint):
    """Require complete text-state coverage while avoiding unused visual-weight acquisition"""
    from safetensors import safe_open

    original = open_clip.create_model_and_transforms
    audit = {"calls": 0, "text_tensors_loaded": 0}

    def construct(model_name, *args, **kwargs):
        if (
            model_name != "ViT-bigG-14"
            or args
            or kwargs.get("pretrained") != "laion2b_s39b_b160k"
        ):
            raise ValueError("Unexpected OpenCLIP initialization profile")
        # the upstream embedder deletes visual immediately and retains only text state
        result = original(
            model_name,
            pretrained=None,
            **{k: v for k, v in kwargs.items() if k != "pretrained"},
        )
        model = result[0]
        state = model.state_dict()
        names = {name for name in state if not name.startswith("visual.")}
        if not names or "text_projection" not in names:
            raise ValueError("Expected the native OpenCLIP text-state layout")
        prefix = "conditioner.embedders.1.model."
        with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
            available = set(weights.keys())
            missing = {prefix + name for name in names} - available
            if missing:
                raise ValueError(
                    "SDXL checkpoint lacks required OpenCLIP text tensors: "
                    + ", ".join(sorted(missing))
                )
            selected = {name: weights.get_tensor(prefix + name) for name in names}
            if any(
                tuple(selected[name].shape) != tuple(state[name].shape)
                for name in names
            ):
                raise ValueError("SDXL and OpenCLIP text tensor shapes differ")
            incompatible = model.load_state_dict(selected, strict=False)
        if (
            incompatible.unexpected_keys
            or set(incompatible.missing_keys) != set(state) - names
        ):
            raise ValueError(
                "Unexpected missing or extra state during OpenCLIP initialization"
            )
        audit["calls"] += 1
        audit["text_tensors_loaded"] += len(selected)
        return result

    open_clip.create_model_and_transforms = construct
    try:
        yield audit
        if audit["calls"] != 1:
            raise ValueError("Expected exactly one SDXL-backed OpenCLIP initialization")
    finally:
        # restore the library even when construction or checkpoint loading fails
        open_clip.create_model_and_transforms = original
