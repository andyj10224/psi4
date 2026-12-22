"""Mixed PAO/TNO correction at fixed screening, doubles and fitting domains."""

import psi4
import pytest

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.dlpno]


OH = "0 2\nO\nH 1 0.97"
WATER = "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5"


@pytest.mark.parametrize("method,reference,geometry,expected", [
    ("dlpno-ccsd(t)", "rhf", WATER, -1.04382973e-6),
    ("dlpno-ccsd(t)", "rohf", WATER, -1.04382973e-6),
    ("dlpno-ccsd(t)", "rohf", OH, -1.43792118e-7),
    ("dlpno-bccd(t)", "rhf", WATER, -1.00104487e-6),
    ("dlpno-bccd(t)", "rohf", OH, -1.35059866e-7),
])
def test_coulomb_tno(method, reference, geometry, expected):
    # Diffuse functions leave a nonempty discarded space at the production cutoff.
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    psi4.set_options(dict(reference=reference, basis="aug-cc-pvdz", scf_type="direct", freeze_core=True,
                          e_convergence=1.e-10, r_convergence=1.e-9, d_convergence=1.e-10,
                          t_cut_tno_strong_scale=1.0, t_cut_tno_weak_scale=1.0,
                          brueckner_orbs_r_convergence=1.e-7, brueckner_maxiter=80,
                          t_cut_do=0.0, t_cut_mkn=0.0, t_cut_pno=0.0, t_cut_pno_mp2=0.0,
                          t_cut_pairs=0.0, t_cut_tno_pre=0.0, t_cut_triples_weak=0.0,
                          t_cut_do_triples=0.0, t_cut_mkn_triples=0.0, t_cut_iter=0.0))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)

    def run(method, cutoff, correction):
        psi4.set_options(dict(t_cut_tno=cutoff, dlpno_tno_correction=correction))
        return psi4.energy(method, ref_wfn=ref, molecule=mol, return_wfn=True)

    key = "DLPNO TNO TRUNCATION ERROR"
    if method == "dlpno-ccsd(t)":
        _, full = run("dlpno-ccsd(t0)", 0.0, True)
        assert full.variable(key) == 0.0
    bare, w0 = run(method, 1.e-7, False)
    corrected, w = run(method, 1.e-7, True)
    delta = w.variable(key)
    assert delta == pytest.approx(expected, abs=1.e-9)
    assert corrected - bare == pytest.approx(delta, abs=1.e-10)
    shift = w.variable("(T) CORRECTION ENERGY") - w0.variable("(T) CORRECTION ENERGY")
    assert shift == pytest.approx(delta, abs=1.e-10)
    for label in ("DLPNO SEMICANONICAL (T0) ENERGY", "DLPNO SCREENED TRIPLETS ENERGY"):
        assert w.variable(label) == pytest.approx(w0.variable(label), abs=1.e-10)
    if method == "dlpno-bccd(t)":
        assert w.variable("BRUECKNER ITERATIONS") > 0
        assert w.variable("B(T) CORRECTION ENERGY") == pytest.approx(w.variable("(T) CORRECTION ENERGY"), abs=1.e-12)
        for label in ("BCCD(T) TOTAL ENERGY", "DLPNO-BCCD(T) TOTAL ENERGY"):
            assert w.variable(label) == pytest.approx(corrected, abs=1.e-10)
        assert w.variable("BCCD TOTAL ENERGY") + w.variable("(T) CORRECTION ENERGY") == pytest.approx(corrected, abs=1.e-10)
    if reference == "rohf":
        total = sum(w.variable(s + " (T) CORRECTION ENERGY") for s in ("AAA", "AAB", "ABB", "BBB"))
        assert total == pytest.approx(w.variable("(T) CORRECTION ENERGY"), abs=1.e-11)
