import pytest
from pyomo.environ import Block, ConcreteModel, Constraint, Objective, Param, Var, value
import idaes.core.util.scaling as iscale

from pse_nlp_benchmarker.state import ModelState, StateMismatchError, diff_states


def build():
    m = ConcreteModel()
    m.x = Var(initialize=1.0, bounds=(0.0, 10.0))
    m.y = Var(["a", "b"], initialize=2.0)
    m.p = Param(initialize=3.0, mutable=True)
    m.k = Param(initialize=7.0)  # immutable: must be skipped
    m.blk = Block()
    m.blk.z = Var(initialize=5.0, bounds=(1.0, 20.0))
    m.eq_y = Constraint(expr=m.y["a"] == m.p * m.x)
    m.eq_z = Constraint(expr=m.blk.z == m.x + m.y["b"])
    m.obj = Objective(expr=m.x + m.y["a"])
    m.obj2 = Objective(expr=m.blk.z)
    m.obj2.deactivate()
    return m


def modify(m):
    """What an initialization routine might do."""
    m.x.fix(4.0)
    m.y["a"].set_value(12.0)
    m.blk.z.setub(15.0)
    m.p.set_value(3.5)
    m.eq_z.deactivate()
    m.obj.deactivate()
    m.obj2.activate()
    m.blk.deactivate()
    iscale.set_scaling_factor(m.x, 1e-2)
    iscale.set_scaling_factor(m.eq_y, 1e3)
    iscale.constraint_scaling_transform(m.eq_z, 0.5)


@pytest.mark.unit
def test_roundtrip_onto_fresh_model(tmp_path):
    m = build()
    modify(m)
    state = ModelState.capture(m, label="toy")
    state.save(tmp_path / "s.json")

    m2 = build()
    ModelState.load(tmp_path / "s.json").restore(m2)

    assert m2.x.fixed and value(m2.x) == 4.0
    assert value(m2.y["a"]) == 12.0
    assert m2.blk.z.ub == 15.0
    assert value(m2.p) == 3.5
    assert not m2.eq_z.active
    assert not m2.obj.active and m2.obj2.active
    assert not m2.blk.active
    assert iscale.get_scaling_factor(m2.x) == 1e-2
    assert iscale.get_scaling_factor(m2.eq_y) == 1e3
    assert iscale.get_constraint_transform_applied_scaling_factor(m2.eq_z) == 0.5
    assert "k" not in state.data["params"]
    assert diff_states(state, ModelState.capture(m2)) == {}


@pytest.mark.unit
def test_restore_is_idempotent_for_transform_scaling():
    m = build()
    modify(m)
    state = ModelState.capture(m)
    body_before = str(m.eq_z.body)
    state.restore(m)
    state.restore(m)
    assert str(m.eq_z.body) == body_before


@pytest.mark.unit
def test_restore_removes_scaling_not_in_state():
    m = build()
    state = ModelState.capture(m)
    iscale.set_scaling_factor(m.x, 10)
    iscale.constraint_scaling_transform(m.eq_y, 2)
    state.restore(m)
    assert iscale.get_scaling_factor(m.x) is None
    assert iscale.get_constraint_transform_applied_scaling_factor(m.eq_y) is None


@pytest.mark.unit
def test_structure_mismatch_raises():
    state = ModelState.capture(build())
    m2 = build()
    m2.extra = Var()
    with pytest.raises(StateMismatchError):
        state.restore(m2)
    # Without the structure check, extra target components are tolerated.
    state.restore(m2, check_structure=False)


@pytest.mark.unit
def test_missing_component_raises():
    m = build()
    state = ModelState.capture(m)
    m2 = build()
    m2.del_component(m2.eq_z)
    with pytest.raises(StateMismatchError, match="not found"):
        state.restore(m2, check_structure=False)


@pytest.mark.unit
def test_none_indexed_components_restore():
    """IDAES zero-order costing uses Vars indexed by None: 'p[None]' can't be parsed
    back by find_component, so restore must resolve names without parsing them."""

    def make():
        m = ConcreteModel()
        m.a = Var([None], initialize=1.0)
        return m

    m = make()
    m.a[None].fix(42.0)
    state = ModelState.capture(m)
    assert "a[None]" in state.data["vars"]
    m2 = make()
    state.restore(m2)
    assert m2.a[None].fixed and value(m2.a[None]) == 42.0


@pytest.mark.unit
def test_lazily_built_param_entries_are_recreated():
    """Mutable indexed Params build entries on first access; an entry created during
    an initialize step doesn't exist on a model rebuilt with setup steps only."""

    def make():
        m = ConcreteModel()
        m.p = Param(["a", "b"], mutable=True, default=1.0)
        m.x = Var(initialize=0.0)
        return m

    m = make()
    m.p["b"] = 5.0  # creates the entry, like an initialize step would
    state = ModelState.capture(m)
    m2 = make()
    assert "b" not in m2.p._data
    state.restore(m2)
    assert value(m2.p["b"]) == 5.0
    assert diff_states(state, ModelState.capture(m2)) == {}


@pytest.mark.unit
def test_diff_reports_value_change():
    m = build()
    a = ModelState.capture(m)
    m.y["b"].set_value(2.0000001)
    d = diff_states(a, ModelState.capture(m))
    assert [k for k, *_ in d["vars"]] == ["y[b]"]
    assert diff_states(a, ModelState.capture(m), rtol=1e-6) == {}


@pytest.mark.unit
def test_default_only_scalar_param_is_recreated():
    """A mutable scalar Param with only default= has no data until set (IDAES
    temperature_ref, CSTR S_O_eq). Initialization sets it, so the captured state has
    it while a model rebuilt with setup steps only does not; restore must recreate it."""

    def make():
        m = ConcreteModel()
        m.p = Param(mutable=True, default=2.0)
        m.x = Var(initialize=0.0)
        return m

    m = make()
    m.p.set_value(3.0)  # like an initialize step touching it
    state = ModelState.capture(m)
    assert "p" in state.data["params"]
    m2 = make()
    assert "p" not in {str(d) for d in m2.component_data_objects(Param)}
    state.restore(m2)
    assert value(m2.p) == 3.0
    assert diff_states(state, ModelState.capture(m2)) == {}


@pytest.mark.unit
def test_capture_skips_indexed_immutable_params():
    """Indexed immutable Params (e.g. PrOMMiS precipitator alpha) yield plain floats from
    component_data_objects; capture must skip them, and still record mutable ones."""
    import pyomo.environ as pyo

    from pse_nlp_benchmarker.state.model_state import ModelState

    m = pyo.ConcreteModel()
    m.i = pyo.Set(initialize=[1, 2])
    m.alpha = pyo.Param(m.i, initialize={1: 0.5, 2: 0.7})  # immutable
    m.beta = pyo.Param(m.i, initialize={1: 1.0, 2: 2.0}, mutable=True)
    m.x = pyo.Var(m.i, initialize=1.0)
    m.c = pyo.Constraint(m.i, rule=lambda m, i: m.x[i] == m.alpha[i] * m.beta[i])
    state = ModelState.capture(m)
    names = set(state.data["params"])
    assert {"beta[1]", "beta[2]"} <= names and not any(n.startswith("alpha") for n in names)
    m.beta[2] = 5.0
    state.restore(m)  # restore must not trip over alpha either
    assert pyo.value(m.beta[2]) == 2.0


@pytest.mark.unit
def test_save_accepts_numpy_values(tmp_path):
    """A flowsheet may fix a Var to a numpy scalar (PrOMMiS IX reads bed depth from pandas)."""
    import numpy as np

    from pse_nlp_benchmarker.state.model_state import ModelState

    m = ConcreteModel()
    m.x = Var(initialize=np.int64(3))
    m.x.fix(np.float64(2.5))
    m.y = Var(initialize=np.int64(4))
    path = tmp_path / "s.json"
    ModelState.capture(m).save(path)
    m.x.fix(0.0)
    ModelState.load(path).restore(m)
    assert value(m.x) == 2.5 and value(m.y) == 4
