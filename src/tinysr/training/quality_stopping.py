"""Choose perceptual checkpoints and stop after repeated validation plateaus"""

import math


def update_plateau(state, config, metrics):
    """Reduce both learning rates before stopping; keep a separate best inference snapshot"""
    modes = [key[:-6] for key in metrics if key.endswith("_lpips")]
    if not modes or any(not math.isfinite(float(v)) for v in metrics.values()):
        raise ValueError(
            "Validation must contain finite perceptual and fidelity metrics"
        )
    score = sum(float(metrics[mode + "_lpips"]) for mode in modes) / len(modes)
    state["validation_lpips"] = score
    state.setdefault("learning_rate", config["learning_rate"])
    policy = config.get("stopping", {})
    if state["step"] == 0:
        # all four arms share the original float GAN as their fidelity reference
        state["baseline_metrics"] = dict(metrics)
        state["baseline_lpips"] = score
        return "baseline"
    monitor = state.setdefault("plateau_monitor", {"bad": 0, "best": None})
    if state["step"] < config["observer_freeze"]:
        return "range_warmup"
    eligible = all(
        metrics[mode + "_l1"]
        <= state["baseline_metrics"][mode + "_l1"] * policy.get("l1_limit", 1.05)
        for mode in modes
    )
    best = monitor["best"]
    significant = eligible and (
        best is None or score < best * (1 - policy.get("relative_improvement", 0.002))
    )
    # save every numerical best while using a larger threshold to judge the trend
    selected = eligible and score < state.get("best_lpips", math.inf)
    if selected:
        state.update(
            best_lpips=score,
            best_step=state["step"],
            improved_over_frozen=score < state["baseline_lpips"],
        )
    if significant:
        monitor.update(best=score, bad=0)
    else:
        monitor["bad"] += 1
    if state["step"] < policy.get("minimum_updates", 5000):
        monitor["bad"] = 0
        return "best" if selected else "minimum_training"
    floor = policy.get("lr_floor", 1.25e-6)
    patience = policy.get("lr_patience", 4)
    if monitor["bad"] >= patience and state["learning_rate"] > floor:
        state["learning_rate"] = max(floor, state["learning_rate"] * 0.5)
        monitor["bad"] = 0
        return "reduce_learning_rate"
    if state["learning_rate"] <= floor and monitor["bad"] >= policy.get(
        "stop_patience", 8
    ):
        state["status"] = "plateau"
        state["stop_reason"] = (
            "no_material_eligible_lpips_gain_at_minimum_learning_rate"
        )
        return "plateau"
    return "best" if selected else "wait"
