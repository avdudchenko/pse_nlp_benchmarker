"""Config sections and steps, applied to the toy problem (no solver needed)."""

import copy
import json

import pyomo.environ as pyo
import pytest

from pse_nlp_benchmarker.problems import build_model, load_problem
from pse_nlp_benchmarker.problems.apply import (
    CaseSetupError,
    Resolver,
    apply_section,
    apply_step,
    check_optimize,
    check_square,
    ensure_benchmark_block,
    key_outputs,
)
from pse_nlp_benchmarker.problems.config import ConfigError, config_root, parse_problem


def toy_data():
    return json.loads((config_root() / "test" / "toy.json").read_text())


def toy_model(cfg=None):
    cfg = cfg or load_problem("test.toy")
    m, _ = build_model(cfg)
    ensure_benchmark_block(m, cfg)
    apply_section(m, cfg, cfg.square, "square")
    return cfg, m


@pytest.mark.unit
def test_toy_cases():
    cfg = load_problem("test.toy")
    assert cfg.cases() == [(t, s) for t in ("square", "optimize") for s in ("base", "small", "medium", "large")] + [
        ("cold", "base")]
    assert not cfg.needs_solved_state("square", "base") and cfg.needs_solved_state("optimize", "base")


@pytest.mark.unit
def test_square_is_square():
    _, m = toy_model()
    assert check_square(m) == 0
    assert pyo.value(m.benchmark.x_max) == 1.8


@pytest.mark.unit
def test_optimize_section_hook_unfix_constraint_objective():
    cfg, m = toy_model()
    info = apply_section(m, cfg, cfg.optimize, "optimize")
    assert info.decision_vars == ["fs.feed"] and not m.fs.feed.fixed
    assert (m.fs.feed.lb, m.fs.feed.ub) == (1.0, 9.0)
    assert info.constraints == ["benchmark.x_limit"] and info.objective == "benchmark.objective"
    assert m.benchmark.objective.sense == pyo.maximize
    assert pyo.value(m.benchmark.objective) == pyo.value(m.fs.feed)  # via the add_value hook
    assert check_optimize(m, info) == 1


@pytest.mark.unit
def test_objective_replaces_existing_objectives():
    cfg, m = toy_model()
    m.old = pyo.Objective(expr=m.fs.x)
    apply_section(m, cfg, cfg.optimize, "optimize")
    assert not m.old.active and m.benchmark.objective.active


@pytest.mark.unit
def test_var_step_sets_fixed_target():
    cfg, m = toy_model()
    info = apply_step(m, cfg, "square", "large")
    assert m.fs.feed.fixed and pyo.value(m.fs.feed) == 8.0
    assert info["target"] == "fs.feed" and info["base_value"] == 4.0 and not info["base_mismatch"]


@pytest.mark.unit
def test_param_step_and_base_mismatch():
    cfg, m = toy_model()
    apply_section(m, cfg, cfg.optimize, "optimize")
    info = apply_step(m, cfg, "optimize", "medium")
    assert pyo.value(m.benchmark.x_max) == 2.2 and info["value"] == 2.2
    m.benchmark.x_max.set_value(1.0)
    assert apply_step(m, cfg, "optimize", "base")["base_mismatch"]


@pytest.mark.unit
def test_unfixed_step_target_rejected():
    cfg, m = toy_model()
    m.fs.feed.unfix()
    with pytest.raises(CaseSetupError, match="not fixed"):
        apply_step(m, cfg, "square", "small")


@pytest.mark.unit
def test_swap_in_step_apply():
    data = toy_data()
    data["step"]["square"] = {
        "apply": {"swap": [{"unfix": "fs.feed", "fix": "fs.x"}]},
        "target": {"var": "fs.x"},
        "values": {"small": 1.7, "medium": 1.9, "large": 2.2},
    }
    cfg, m = toy_model(parse_problem(data))
    apply_step(m, cfg, "square", "small")
    assert not m.fs.feed.fixed and m.fs.x.fixed and pyo.value(m.fs.x) == 1.7
    assert check_square(m) == 0


@pytest.mark.unit
def test_base_case_does_not_run_the_step_apply_section():
    """square/base must stay the plain square problem: the step's swap only runs when
    stepping, or when continuation asks for it at its base point."""
    data = toy_data()
    data["step"]["square"] = {
        "apply": {"swap": [{"unfix": "fs.feed", "fix": "fs.x"}]},
        "target": {"var": "fs.x"},
        "values": {"small": 1.7, "medium": 1.9, "large": 2.2},
    }
    cfg = parse_problem(data)
    _, m = toy_model(cfg)
    info = apply_step(m, cfg, "square", "base")
    assert m.fs.feed.fixed and not m.fs.x.fixed  # no swap
    assert info["base_value"] == pytest.approx(1.6)
    _, m2 = toy_model(cfg)
    apply_step(m2, cfg, "square", "base", run_apply=True)
    assert not m2.fs.feed.fixed and m2.fs.x.fixed  # continuation's base point


@pytest.mark.unit
def test_optimize_only_problem():
    """A flowsheet without a usable square problem: tracks = ["optimize"]. Its cases
    start from the initialized state (no solved square stage)."""
    data = toy_data()
    data["tracks"] = ["optimize"]
    data["step"].pop("square")
    cfg = parse_problem(data)
    assert cfg.tracks() == ["optimize"]
    assert cfg.cases() == [("optimize", s) for s in ("base", "small", "medium", "large")]
    assert not any(cfg.needs_solved_state(t, s) for t, s in cfg.cases())
    with pytest.raises(ConfigError, match="step.square given"):
        bad = toy_data()
        bad["tracks"] = ["optimize"]
        parse_problem(bad)


@pytest.mark.unit
def test_dof_and_bound_checks():
    cfg, m = toy_model()
    m.fs.feed.unfix()
    with pytest.raises(CaseSetupError, match="degrees of freedom"):
        check_square(m)
    data = toy_data()
    data["optimize"]["unfix"] = [{"var": "fs.feed", "lb": 1.0, "ub": None}]
    cfg2, m2 = toy_model(parse_problem(data))
    info = apply_section(m2, cfg2, cfg2.optimize, "optimize")
    with pytest.raises(CaseSetupError, match="need both bounds"):
        check_optimize(m2, info)


@pytest.mark.unit
def test_unknown_names_are_reported():
    data = toy_data()
    data["optimize"]["constraints"] = {"bad": "{fs.does_not_exist} <= 1"}
    cfg, m = toy_model(parse_problem(data))
    with pytest.raises(CaseSetupError, match="not found"):
        apply_section(m, cfg, cfg.optimize, "optimize")


@pytest.mark.unit
def test_resolver_handles_none_index():
    m = pyo.ConcreteModel()
    m.a = pyo.Var([None], initialize=3.0)
    assert Resolver(m).var("a[None]") is m.a[None]


@pytest.mark.unit
def test_key_outputs():
    cfg, m = toy_model()
    assert key_outputs(m, cfg) == {"x": 1.6, "feed": 4.0, "product": 4.2}


@pytest.mark.unit
@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda d: [d["optimize"].pop(k) for k in ("objective", "hooks")], "needs an 'objective'"),
        (lambda d: d["step"]["optimize"]["target"].update(param="nope"), "not in params"),
        (lambda d: d["optimize"]["constraints"].update(c="{undeclared} <= 1"), "not a component path or a config param"),
        (lambda d: d["optimize"].update(bogus=1), "Additional properties"),
        (lambda d: d["step"]["square"]["values"].pop("large"), "'large' is a required property"),
        (lambda d: d["optimize"]["constraints"].update(c="{fs.x} + 1"), "must be a comparison"),
        (lambda d: d.pop("optimize"), "no optimize section"),
    ],
)
def test_semantic_validation(mutate, match):
    data = toy_data()
    mutate(data)
    with pytest.raises(ConfigError, match=match):
        parse_problem(data)


@pytest.mark.unit
@pytest.mark.parametrize("blocks", [("zo_costing", "ro_costing"), ("costing",)])
def test_initialize_flowsheet_costing_handles_both_watertap_layouts(blocks):
    from types import SimpleNamespace

    from pse_nlp_benchmarker.problems.hooks.watertap.common import initialize_flowsheet_costing

    calls = []
    fs = SimpleNamespace(**{b: SimpleNamespace(initialize=lambda b=b: calls.append(b)) for b in blocks})
    initialize_flowsheet_costing(SimpleNamespace(fs=fs))
    assert calls == list(blocks)
    with pytest.raises(RuntimeError, match="no flowsheet costing block"):
        initialize_flowsheet_costing(SimpleNamespace(fs=SimpleNamespace()))
