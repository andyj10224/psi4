"""Mixed PAO/TNO correction at fixed screening, doubles and fitting domains."""

import psi4
import pytest

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.dlpno]


WATER = "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5"


@pytest.mark.parametrize("reference,geometry,expected", [
    ("rhf", WATER, -4.93189e-5),
    ("rohf", WATER, -4.93189e-5),
    ("rohf", "0 2\nO\nH 1 0.97", -1.32503e-5),
])
def test_coulomb_tno(reference, geometry, expected):
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    psi4.set_options(dict(reference=reference, basis="cc-pvdz", scf_type="direct", freeze_core=True,
                          e_convergence=1.e-10, r_convergence=1.e-9, d_convergence=1.e-10,
                          t_cut_do=0.0, t_cut_mkn=0.0, t_cut_pno=0.0, t_cut_pno_mp2=0.0,
                          t_cut_pairs=0.0, t_cut_tno_pre=0.0, t_cut_triples_weak=0.0,
                          t_cut_do_triples=0.0, t_cut_mkn_triples=0.0, t_cut_iter=0.0))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)

    def run(method, cutoff, correction):
        psi4.set_options(dict(t_cut_tno=cutoff, dlpno_tno_correction=correction))
        return psi4.energy(method, ref_wfn=ref, molecule=mol, return_wfn=True)

    key = "DLPNO TNO TRUNCATION ERROR"
    _, full = run("dlpno-ccsd(t0)", 0.0, True)
    assert full.variable(key) == 0.0
    bare, w0 = run("dlpno-ccsd(t)", 1.e-5, False)
    corrected, w = run("dlpno-ccsd(t)", 1.e-5, True)
    delta = w.variable(key)
    assert delta == pytest.approx(expected, abs=1.e-9)
    assert corrected - bare == pytest.approx(delta, abs=1.e-10)
    shift = w.variable("(T) CORRECTION ENERGY") - w0.variable("(T) CORRECTION ENERGY")
    assert shift == pytest.approx(delta, abs=1.e-10)
    for label in ("DLPNO SEMICANONICAL (T0) ENERGY", "DLPNO SCREENED TRIPLETS ENERGY"):
        assert w.variable(label) == pytest.approx(w0.variable(label), abs=1.e-10)
    if reference == "rohf":
        total = sum(w.variable(s + " (T) CORRECTION ENERGY") for s in ("AAA", "AAB", "ABB", "BBB"))
        assert total == pytest.approx(w.variable("(T) CORRECTION ENERGY"), abs=1.e-11)
