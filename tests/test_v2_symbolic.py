import numpy as np
import pandas as pd
import pytest
import torch

import gatedphys as gp
from gatedphys import symbolic as sym
from gatedphys.data import TaskData
from gatedphys.inner import InnerSplits
from gatedphys.symbolic import Library, polynomial_features


def osc_library() -> Library:
    return Library(polynomial_features([0, 1], ["x", "v"], 3), "rhs", [1], ["v"])


def test_polynomial_names_degree3():
    names = [f.name for f in polynomial_features([0, 1], ["x", "v"], 3)]
    assert names == ["x", "v", "x^2", "x v", "v^2", "x^3", "x^2 v", "x v^2", "v^3"]


def test_polynomial_order_matches_pysindy():
    ps = pytest.importorskip("pysindy")
    lib = ps.PolynomialLibrary(degree=3, include_bias=False).fit(np.zeros((3, 3)))
    import itertools

    rows = []
    for d in range(1, 4):
        for c in itertools.combinations_with_replacement(range(3), d):
            rows.append(np.bincount(c, minlength=3))
    np.testing.assert_array_equal(lib.powers_, np.asarray(rows))


def test_symbolic_ode_matches_base_and_truth():
    t = gp.tasks.get("oscillator_inverse")
    x = torch.as_tensor(t.load().x[:300], dtype=torch.float64)
    phys = t.physics().double()
    sp = sym.make_symbolic(phys, osc_library())
    with torch.no_grad():
        assert torch.allclose(sp(x), phys(x))
        for n, v in t.true_parameters.items():
            phys.raw[n].fill_(np.log(v))
        sp.xi[0, 5] = -3.0  # x^3
        sp.mask[0, 5] = True
        out = sp(x).numpy()
    np.testing.assert_allclose(out, t.true_map(x.numpy()), atol=1e-4)


def test_tangent_matches_finite_differences():
    t = gp.tasks.get("oscillator_inverse")
    x = torch.as_tensor(t.load().x[:200], dtype=torch.float64)
    sp = sym.make_symbolic(t.physics().double(), osc_library())
    names = sp.learnable_names()
    xi = torch.zeros(1, 9, dtype=torch.float64)
    xi[0, 5] = -1.0
    cols = [5, 2]
    J = sym.tangent(sp, x, cols, names, xi=xi).numpy()
    raw0 = {n: sp.base.raw[n].detach().double() for n in names}
    h = 1e-6

    def f(raw, xi_):
        with torch.no_grad():
            return sp.evaluate(x, raw=raw, xi=xi_).numpy()

    fd = []
    for n in names:
        up = {**raw0, n: raw0[n] + h}
        dn = {**raw0, n: raw0[n] - h}
        fd.append((f(up, xi) - f(dn, xi)) / (2 * h))
    for c in cols:
        a, b = xi.clone(), xi.clone()
        a[0, c] += h
        b[0, c] -= h
        fd.append((f(raw0, a) - f(raw0, b)) / (2 * h))
    fd = np.stack(fd, -1)
    assert np.linalg.norm(J - fd) / np.linalg.norm(fd) < 1e-3


def test_project_out_duplicate_column():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(100, 3))
    Td = np.column_stack([T, T[:, 1]])
    U, Ud = sym.project_out(T), sym.project_out(Td)
    assert Ud.shape[1] == Td.shape[1] - 1 == U.shape[1]
    np.testing.assert_allclose(U @ U.T, Ud @ Ud.T, atol=1e-10)


def test_project_removes_tangent_span():
    rng = np.random.default_rng(1)
    T = rng.normal(size=(200, 2))
    r = rng.normal(size=200)
    U = sym.project_out(T)
    rp = r - U @ (U.T @ r)
    assert np.abs(T.T @ rp).max() < 1e-10


def _stlsq_problem(seed=0):
    rng = np.random.default_rng(seed)
    n = 2000
    x = rng.uniform(-1.5, 1.5, n)
    u = rng.normal(size=n)
    t = x + 0.1 * u
    y = 2 * t + 3 * x**3 + 0.01 * rng.normal(size=n)
    Psi = np.column_stack([x**2, x**3, x**4])
    units = np.arange(n) // 20
    return t[:, None], Psi, y, units


def test_stlsq_step_recovers_sparse_term():
    T, Psi, y, units = _stlsq_problem()
    st = sym.stlsq_step(T, Psi, y, units, tau=0.01, ridge=1e-5)
    assert st.active.tolist() == [False, True, False]
    assert st.coef[1] == pytest.approx(3.0, rel=0.02)
    assert st.dtheta[0] == pytest.approx(2.0, rel=0.02)


def test_numpy_stlsq_matches_pysindy():
    pytest.importorskip("pysindy")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 6))
    y = X[:, 1] * 2 - X[:, 4] * 0.5 + 0.01 * rng.normal(size=300)
    np.testing.assert_allclose(sym._stlsq(X, y, 0.1, 1e-5), sym._stlsq_numpy(X, y, 0.1, 1e-5), atol=1e-8)


def test_aliased_column_is_listed():
    T, Psi, y, units = _stlsq_problem()
    Psi2 = np.column_stack([Psi, 3 * T[:, 0]])
    st = sym.stlsq_step(T, Psi2, y, units, tau=0.01, ridge=1e-5)
    assert st.aliased.tolist() == [False, False, False, True]
    assert not st.active[3]


def test_cluster_t_smaller_with_copies():
    rng = np.random.default_rng(3)
    X0 = rng.normal(size=(30, 2))
    y0 = X0 @ np.array([0.3, 0.0]) + rng.normal(size=30)
    X, y = np.repeat(X0, 10, axis=0), np.repeat(y0, 10)
    units = np.repeat(np.arange(30), 10)
    _, t_cl = sym.cluster_t(X, y, units)
    _, t_iid = sym.cluster_t(X, y, np.arange(len(y)))
    assert np.all(np.abs(t_cl) < np.abs(t_iid))


def _problem(task_name="oscillator_inverse", n_rows=1500):
    t = gp.tasks.get(task_name)
    d = t.load()
    rows = d.splits["train"][:n_rows]
    sp = sym.make_symbolic(t.physics(), t.library())
    return sym._problem(sp, d.x, d.y, d.meta.unit.to_numpy(), rows, sp.library)


def test_fit_support_never_increases_mse():
    prob = _problem()
    seen = []
    orig = prob.mse

    def rec(theta, xi, ridge=0.0):
        v = orig(theta, xi, ridge)
        seen.append(v)
        return v

    prob.mse = rec  # type: ignore[method-assign]
    assert prob.library is not None
    names = prob.library.flat_names()
    s = np.array([list(prob.E).index(names.index("v:x^3"))])
    _th, _xi, m = sym.fit_support(prob, s, gp.ModelConfig())
    start = seen[0]
    accepted = [start]
    for v in seen[1:]:
        if v < accepted[-1]:
            accepted.append(v)
    assert m == accepted[-1] <= start
    assert np.all(np.diff(accepted) < 0)


def test_selection_non_nested_one_se():
    cands = [
        {"support": ["a", "b"], "n_terms": 2, "cv_mse": 1.00, "cv_se": 0.05},
        {"support": ["c"], "n_terms": 1, "cv_mse": 1.04, "cv_se": 0.05},
        {"support": ["a", "b", "c"], "n_terms": 3, "cv_mse": 0.99, "cv_se": 0.05},
    ]
    assert sym.select_candidate(cands) == 1


def _noise_task(n_units=40, seed=0):
    rng = np.random.default_rng(seed)
    n = n_units * 30
    x = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
    y = (0.5 * x[:, 0] + 0.05 * rng.normal(size=n)).astype(np.float32)
    units = np.arange(n) // 30
    sp_ = gp.data.split_by_unit(units, seed=0)
    meta = pd.DataFrame({"unit": units})
    data = TaskData(x, y, sp_, meta, ["a", "b"], ["y"])
    phys = gp.CallablePhysics(lambda x, p: p["s"] * x[:, 0], {"s": gp.PhysicalParameter(0.2, learnable=True)})
    lib = Library(polynomial_features([0, 1], ["a", "b"], 2, source="x"), "output", [0], ["y"])
    return data, phys, lib


def test_identify_selects_empty_on_noise():
    data, phys, lib = _noise_task()
    sp = sym.make_symbolic(phys, lib)
    inner = InnerSplits.make(data, 5, 0)
    res = sym.identify(sp, data, inner, gp.ModelConfig(), 0, lib)
    assert res.support == ()
    assert res.theta["s"] == pytest.approx(0.5, abs=0.02)


def test_identify_too_few_units_is_empty():
    data, phys, lib = _noise_task(n_units=6)
    data.y[:, 0] += 0.8 * data.x[:, 1] ** 2
    sp = sym.make_symbolic(phys, lib)
    inner = InnerSplits.make(data, 5, 0)
    assert len(np.unique(data.meta.unit.to_numpy()[data.splits["train"]])) < 5
    res = sym.identify(sp, data, inner, gp.ModelConfig(), 0, lib)
    assert res.support == ()
    assert res.candidates[0]["n_terms"] == 0


def test_recovery_edge_cases():
    r = sym.recovery({}, {}, {})
    assert (
        r["sym_precision"] == 1
        and r["sym_recall"] == 1
        and r["sym_exact"] == 1
        and np.isnan(r["sym_coef_err"])
    )
    r = sym.recovery({}, {"y:a": 1.0}, {"y:a": 1.0})
    assert r["sym_precision"] == 1 and r["sym_recall"] == 0 and r["sym_f1"] == 0 and r["sym_coef_err"] == 1
    r = sym.recovery({"y:a": 1.1, "y:b": 0.2}, {"y:a": 1.0}, {"y:a": 1.0})
    assert r["sym_precision"] == 0.5 and r["sym_recall"] == 1 and r["sym_n_terms"] == 2
    assert r["sym_coef_err"] == pytest.approx(np.hypot(0.1, 0.2))


def test_reference_coefficients_real_gas():
    t = gp.tasks.get("real_gas")
    ref = sym.reference_coefficients(t)
    taylor = sym.flatten_terms(t.true_terms)
    assert ref["p:r^2"] == pytest.approx(taylor["p:r^2"], rel=0.05)
    assert ref["p:tau r^2"] == pytest.approx(taylor["p:tau r^2"], rel=0.05)
    # the smallest term absorbs part of the truncated tail (deviations log)
    assert ref["p:tau r^3"] == pytest.approx(taylor["p:tau r^3"], rel=0.25)


def test_library_without_and_stats():
    lib = osc_library()
    m = lib.without({"v:x^3"})
    assert not m.allowed[0, 5] and lib.allowed[0, 5]
    d = sym.default_library(gp.tasks.get("heat"))
    d2 = d.with_stats(np.array([[0.0, 1.0], [2.0, 3.0]]))
    np.testing.assert_allclose(d2.mu, [1.0, 2.0])
    np.testing.assert_allclose(d.mu, [0.0, 0.0])


def test_cv_scale_comes_from_the_fold_complement():
    """Review finding 2: held-out errors are scaled by the target sd of the
    fold's fitting rows, not of all rows under cross-validation."""
    data, phys, lib = _noise_task()
    units = data.meta.unit.to_numpy()
    rows = data.splits["train"]
    inner = InnerSplits.make(data, 5, 0)
    f0 = inner.folds[0]
    data.y[f0[units[f0] == units[f0][0]]] += 20.0  # one outlying held-out unit
    cfg = gp.ModelConfig()
    sp = sym.make_symbolic(phys, lib)
    res = sym.identify_rows(sp, data.x, data.y, units, rows, inner.folds, cfg, 0, lib)
    unit_err = {}
    for f in inner.folds:
        pf = sym._problem(sym.make_symbolic(phys, lib), data.x, data.y, units, np.setdiff1d(rows, f), lib)
        th, xi, _ = sym.fit_support(pf, np.zeros(0, int), cfg)
        e = np.mean(((data.y[f] - pf.predict(th, xi, data.x[f])) / pf.y_sd) ** 2, axis=1)
        for u in np.unique(units[f]):
            unit_err[u] = e[units[f] == u].mean()
    empty = next(c for c in res.candidates if c["tau"] is None)
    assert empty["cv_mse"] == pytest.approx(np.mean(list(unit_err.values())), rel=1e-6)
