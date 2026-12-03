import pytest

from pse_nlp_benchmarker.problems import ConfigError, build_model, list_problems, load_problem
from pse_nlp_benchmarker.problems.config import BuildError, parse_problem


@pytest.mark.unit
def test_shipped_configs_parse():
    ids = list_problems()
    assert {"watertap.ro_erd", "watertap.seawater_ro"} <= set(ids)
    assert "test.toy" not in ids and "test.toy" in list_problems(include_test=True)
    for pid in list_problems(include_test=True):
        cfg = load_problem(pid)
        assert cfg.id == pid
        assert all(s.kind in ("setup", "initialize") for s in cfg.steps)


@pytest.mark.unit
def test_build_model_runs_only_requested_kinds():
    cfg = load_problem("test.toy")
    m, timings = build_model(cfg, kinds=("setup",))
    assert m.fs.feed.fixed and m.fs.feed.value == 4.0  # setup ran
    assert m.fs.x.value == 1.0  # initialize did not
    m, timings = build_model(cfg)
    assert m.fs.x.value == 1.6
    assert set(timings) == {"build", "0:set_operating_conditions", "1:initialize"}


def _minimal(**entry):
    return {"id": "x.y", "schema_version": 1, "package": "x", "entry": {"module": "math", **entry}}


@pytest.mark.unit
@pytest.mark.parametrize(
    "data,match",
    [
        ({"id": "x.y", "schema_version": 1, "package": "x"}, "missing required key 'entry'"),
        ({**_minimal(), "schema_version": 9}, "schema_version"),
        (_minimal(steps=[{"function": "f", "kind": "solve"}]), "kind must be one of"),
        (_minimal(steps=[{"kwargs": {}}]), "expected a function name"),
        (_minimal(build={"function": "f", "kwargs": [1]}), "'kwargs' must be an object"),
    ],
)
def test_invalid_configs_are_rejected(data, match):
    with pytest.raises(ConfigError, match=match):
        parse_problem(data)


@pytest.mark.unit
def test_build_errors_name_the_failing_step():
    cfg = parse_problem(_minimal(build="sqrt", steps=["nonexistent_function"]))
    with pytest.raises(BuildError, match="build 'sqrt' failed"):
        build_model(cfg)  # math.sqrt() needs an argument


@pytest.mark.unit
def test_unknown_problem_id():
    with pytest.raises(ConfigError, match="No problem config"):
        load_problem("watertap.does_not_exist")


@pytest.mark.unit
def test_state_cache_is_keyed_by_config_content(tmp_path):
    import copy
    import json

    from pse_nlp_benchmarker.problems.config import config_root
    from pse_nlp_benchmarker.state.cache import state_path

    data = json.loads((config_root() / "test" / "toy.json").read_text())
    base = parse_problem(data)
    p_init, p_solved = state_path(base, tmp_path, "initialized"), state_path(base, tmp_path, "solved")

    steps = copy.deepcopy(data)
    steps["step"]["square"]["values"]["large"] = 9.0  # steps do not affect cached states
    steps["optimize"]["constraints"]["x_limit"] = "{fs.x} <= 2 * {x_max}"
    assert state_path(parse_problem(steps), tmp_path, "solved") == p_solved

    entry = copy.deepcopy(data)
    entry["entry"]["steps"][0]["kwargs"]["feed"] = 5.0  # setup changed: both states invalid
    assert state_path(parse_problem(entry), tmp_path, "initialized") != p_init
    assert state_path(parse_problem(entry), tmp_path, "solved") != p_solved

    square = copy.deepcopy(data)
    square["square"] = {"fix": [{"var": "fs.feed", "value": 4.0}]}  # only the solved state changes
    assert state_path(parse_problem(square), tmp_path, "initialized") == p_init
    assert state_path(parse_problem(square), tmp_path, "solved") != p_solved
