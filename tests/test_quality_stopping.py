"""Exercise perceptual stopping without pretending CPU fixtures measure image quality"""

from copy import deepcopy

from tinysr.training.quality_stopping import update_plateau


def measurements(lpips=0.1, l1=0.01):
    return {
        "direct_lpips": lpips,
        "two_step_lpips": lpips * 2,
        "direct_l1": l1,
        "two_step_l1": l1,
    }


def settings():
    return {
        "learning_rate": 1e-5,
        "observer_freeze": 1000,
        "stopping": {
            "minimum_updates": 5000,
            "relative_improvement": 0.002,
            "lr_patience": 4,
            "stop_patience": 8,
            "lr_floor": 1.25e-6,
            "l1_limit": 1.05,
        },
    }


def test_flat_validation_reduces_rates_before_stopping_and_can_resume_monitor():
    cfg, state = settings(), {"step": 0}
    update_plateau(state, cfg, measurements())
    decisions, rates = [], []
    for step in range(1000, 50001, 1000):
        state["step"] = step
        # a round trip through saved state cannot reset patience
        state = deepcopy(state)
        decisions.append(update_plateau(state, cfg, measurements()))
        rates.append(state["learning_rate"])
        if state.get("status") == "plateau":
            break
    assert decisions.count("reduce_learning_rate") == 3
    assert state["step"] > 5000
    assert rates[-1] == cfg["stopping"]["lr_floor"]
    assert state["best_step"] == 1000
    assert decisions[-1] == "plateau"


def test_continuing_gains_have_no_fixed_update_endpoint():
    cfg, state = settings(), {"step": 0}
    update_plateau(state, cfg, measurements())
    for step in range(1000, 101000, 1000):
        state["step"] = step
        assert (
            update_plateau(state, cfg, measurements(0.1 * 0.99 ** (step // 1000)))
            == "best"
        )
    assert state.get("status") != "plateau"
    assert state["learning_rate"] == 1e-5


def test_fidelity_guard_and_observer_warmup_do_not_select_invalid_weights():
    cfg, state = settings(), {"step": 0}
    update_plateau(state, cfg, measurements())
    state["step"] = 500
    assert update_plateau(state, cfg, measurements(0.08)) == "range_warmup"
    state["step"] = 1000
    update_plateau(state, cfg, measurements(0.08, l1=0.02))
    assert "best_step" not in state
    update_plateau(state, cfg, measurements(0.08))
    assert state["best_step"] == 1000
    assert state["improved_over_frozen"]
