import pytest
import psi4
from addons import using
from utils import compare_values

pytestmark = [pytest.mark.psi, pytest.mark.api, *using("einsums")]

ZERO_CUTOFFS = {
    "e_convergence": 1e-12,
    "d_convergence": 1e-12,
    "r_convergence": 1e-10,
    "dlpno_maxiter": 100,
    "min_pnos": 100,
    "t_cut_pno": 0.0,
    "t_cut_pno_mp2": 0.0,
    "t_cut_pairs": 0.0,
    "t_cut_pairs_mp2": 0.0,
    "t_cut_do": 0.0,
    "t_cut_mkn": 0.0,
    "t_cut_tno": 0.0,
    "t_cut_tno_pre": 0.0,
    "t_cut_tno_full": 0.0,
    "t_cut_triples_weak": 0.0,
    "t_cut_do_triples": 0.0,
    "t_cut_do_triples_pre": 0.0,
    "t_cut_mkn_triples": 0.0,
    "t_cut_mkn_triples_pre": 0.0,
    "t_cut_qno": 0.0,
    "t_cut_qno_pre": 0.0,
    "t_cut_qno_strong": 0.0,
    "t_cut_qno_weak": 0.0,
    "t_cut_qno_full": 0.0,
    "t_cut_xpno": 0.0,
    "t_cut_quads_weak": 0.0,
    "t_cut_do_quads": 0.0,
    "t_cut_do_quads_pre": 0.0,
    "t_cut_mkn_quads": 0.0,
    "t_cut_mkn_quads_pre": 0.0,
    "t_cut_iter": 0.0,
    "t_cut_do_pre": 0.0,
    "t_cut_do_ij": 0.0,
    "t_cut_pre": 0.0,
    "t_cut_clmo": 0.0,
    "f_cut_t": 0.0,
    "f_cut_q": 0.0,
    "t_cut_iter_q": 0.0,
    "f_cut": 0.0,
    "dlpno_ccsdtq_disk_ints": False,
}


@pytest.mark.parametrize("method", ["dlpno-ccsdtq", "dlpno-bccdtq"])
def test_ro_dlpno_ccsdtq_matches_rhf_closed_shell(method):
    """ROHF DLPNO-CCSDTQ and DLPNO-BCCDTQ must reproduce RHF on a closed-shell singlet."""
    mol_str = """
    0 1
    B 0.0 0.0 0.0
    H 0.0 0.0 1.232
    symmetry c1
    """
    opts = dict(
        ZERO_CUTOFFS,
        basis="6-31g",
        df_basis_cc="cc-pvtz-ri",
        scf_type="df",
        freeze_core=True,
    )

    results = {}
    for ref in ("rhf", "rohf"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(opts, reference=ref))
        results[ref] = psi4.energy(method)

    assert compare_values(results["rhf"], results["rohf"], 10, f"BH {method} total energy RHF vs ROHF")


def test_ro_dlpno_ccsdtq_matches_rhf_normal_tier():
    """Shared-domain ROHF DLPNO-CCSDTQ reproduces RHF DLPNO-CCSDTQ at normal PNO convergence."""
    mol_str = """
    0 1
    O 0.0  0.000  0.000
    H 0.0  0.757  0.586
    H 0.0 -0.757  0.586
    symmetry c1
    """
    opts = {
        "basis": "6-31g",
        "df_basis_cc": "cc-pvtz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "normal",
        "e_convergence": 1e-12,
        "d_convergence": 1e-12,
        "r_convergence": 1e-10,
    }
    res = {}
    for ref in ("rhf", "rohf"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(opts, reference=ref))
        res[ref] = psi4.energy("dlpno-ccsdtq")

    assert compare_values(res["rhf"], res["rohf"], 5, "H2O/6-31g normal total RHF vs ROHF")


@pytest.mark.parametrize(
    "label, mol_str, freeze_core, ref_tot",
    [
        # Validated against exact DF-ERI spin-integrated ROHF-CCSDTQ oracle to < 2e-12 Eh.
        ("Be triplet (3a,1b -> AAAB)", "0 3\nBe 0 0 0\nsymmetry c1", False, -14.508390741903),
        ("C2+ quintet (4a,0b -> AAAA)", "2 5\nC 0 0 0\nsymmetry c1", False, -25.581660343404),
        ("OH doublet (4a,3b)", "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1", True, -75.461976283288),
        ("CH2 triplet (4a,2b)", "0 3\nC 0 0 0\nH 0 0.8 0.6\nH 0 -0.8 0.6\nsymmetry c1", True, -38.952956410098),
        ("F doublet (all 5 spins)", "0 2\nF 0 0 0\nsymmetry c1", False, -99.447400257456),
        ("N quartet (3 SOMOs)", "0 4\nN 0 0 0\nsymmetry c1", False, -54.419927847930),
        ("C quintet (4 SOMOs)", "0 5\nC 0 0 0\nsymmetry c1", False, -37.601185614144),
    ],
)
def test_ro_dlpno_ccsdtq_exact_df_spin_states(label, mol_str, freeze_core, ref_tot):
    """Exact-DF zero-cutoff ROHF DLPNO-CCSDTQ across doublet, triplet, quartet, and quintet states."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="df",
            freeze_core=freeze_core,
        )
    )
    e_tot = psi4.energy("dlpno-ccsdtq")

    assert compare_values(ref_tot, e_tot, 10, f"{label} exact-DF RO-DLPNO-CCSDTQ total energy")
    assert compare_values(e_tot, psi4.variable("CCSDTQ TOTAL ENERGY"), 12, f"{label} CCSDTQ TOTAL ENERGY")


def test_ro_dlpno_bccdtq_and_mixed_orbitals():
    """Open-shell ROHF DLPNO-BCCDTQ and mixed orbital-rank RO-DLPNO-CCSDTQ match exact DF oracle."""
    # Be triplet (4-electron full BCCDTQ)
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 3\nBe 0 0 0\nsymmetry c1")
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="df",
            freeze_core=False,
            brueckner_orbs_r_convergence=1e-7,
        )
    )
    e_be = psi4.energy("dlpno-bccdtq")
    assert compare_values(-14.508390742031, e_be, 10, "Be triplet exact-DF RO-DLPNO-BCCDTQ")
    assert psi4.variable("CC T1 DIAGNOSTIC") < 1e-6
    assert compare_values(e_be, psi4.variable("BCCDTQ TOTAL ENERGY"), 12, "BCCDTQ TOTAL ENERGY variable")
    assert compare_values(e_be, psi4.variable("DLPNO-BCCDTQ TOTAL ENERGY"), 12, "DLPNO-BCCDTQ TOTAL ENERGY variable")

    # OH doublet with BCCDT orbitals feeding RO-DLPNO-CCSDTQ
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1")
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="df",
            freeze_core=True,
            dlpno_reference_orbitals="bccdt",
            brueckner_orbs_r_convergence=1e-7,
        )
    )
    e_oh_bccdt = psi4.energy("dlpno-ccsdtq")
    assert compare_values(-75.461975756786, e_oh_bccdt, 9, "OH doublet RO-DLPNO-CCSDTQ on BCCDT orbitals")


def test_ro_dlpno_ccsdtq_disk_extrapolate_and_threads(request):
    """Disk-backed QNO integrals, EXTRAPOLATE_T4, and OpenMP threads match in-core single-thread energies."""
    oh = "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1"
    base_opts = {
        "basis": "cc-pvdz",
        "df_basis_cc": "cc-pvdz-ri",
        "reference": "rohf",
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "normal",
        "e_convergence": 1e-12,
        "d_convergence": 1e-12,
        "r_convergence": 1e-10,
    }

    threads = psi4.get_num_threads()
    request.addfinalizer(lambda: psi4.set_num_threads(threads))
    psi4.set_num_threads(1)
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(oh)
    psi4.set_options(dict(base_opts, dlpno_ccsdtq_disk_ints=False, extrapolate_t4=True))
    e_ic = psi4.energy("dlpno-ccsdtq")

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(oh)
    psi4.set_options(dict(base_opts, dlpno_ccsdtq_disk_ints=True, extrapolate_t4=True))
    e_dk = psi4.energy("dlpno-ccsdtq")

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(oh)
    psi4.set_options(dict(base_opts, dlpno_ccsdtq_disk_ints=False, extrapolate_t4=False))
    e_noext = psi4.energy("dlpno-ccsdtq")

    psi4.set_num_threads(4)
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(oh)
    psi4.set_options(dict(base_opts, dlpno_ccsdtq_disk_ints=False, extrapolate_t4=True))
    e_omp4 = psi4.energy("dlpno-ccsdtq")

    assert compare_values(e_ic, e_dk, 11, "OH/cc-pVDZ in-core vs disk-backed RO-DLPNO-CCSDTQ")
    assert compare_values(e_ic, e_noext, 9, "OH/cc-pVDZ EXTRAPOLATE_T4=True vs False")
    assert compare_values(e_ic, e_omp4, 10, "OH/cc-pVDZ 1 vs 4 threads RO-DLPNO-CCSDTQ")
