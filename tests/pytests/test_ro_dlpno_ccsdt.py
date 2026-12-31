"""Regression tests for spin-integrated open-shell ROHF DLPNO-CCSDT and DLPNO-BCCDT."""

import psi4
import pytest
from addons import using

pytestmark = [pytest.mark.psi, pytest.mark.api, *using("einsums")]

ZERO_CUTOFFS = {
    "e_convergence": 1.0e-12,
    "d_convergence": 1.0e-12,
    "r_convergence": 1.0e-10,
    "t_cut_pno": 0.0,
    "t_cut_pno_mp2": 0.0,
    "t_cut_pairs": 0.0,
    "t_cut_pairs_mp2": 0.0,
    "t_cut_do": 0.0,
    "t_cut_do_pre": 0.0,
    "t_cut_do_ij": 0.0,
    "t_cut_mkn": 0.0,
    "t_cut_tno": 0.0,
    "t_cut_tno_full": 0.0,
    "t_cut_tno_pre": 0.0,
    "f_cut_t": 0.0,
    "t_cut_iter": 0.0,
    "t_cut_pre": 0.0,
    "t_cut_clmo": 0.0,
    "t_cut_pno_diag_scale": 1.0,
    "t_cut_tno_strong_scale": 1.0,
    "t_cut_tno_weak_scale": 1.0,
}


def test_ro_dlpno_ccsdt_closed_shell_limit():
    """Closed-shell ROHF DLPNO-CCSDT must reproduce RHF DLPNO-CCSDT at zero cutoffs."""
    mol_str = "0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\nsymmetry c1"
    opts = dict(
        ZERO_CUTOFFS,
        basis="6-31g",
        df_basis_mp2="cc-pvtz-ri",
        df_basis_cc="cc-pvtz-ri",
        scf_type="pk",
        freeze_core=True,
    )

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    psi4.set_options(dict(opts, reference="rhf"))
    e_rhf = psi4.energy("dlpno-ccsdt")

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    psi4.set_options(dict(opts, reference="rohf"))
    e_rohf = psi4.energy("dlpno-ccsdt")

    assert e_rohf == pytest.approx(e_rhf, abs=1.0e-10)


@pytest.mark.parametrize(
    "mol_str,freeze_core,expected",
    [
        # Verified against independent exact-DF spin-orbital CCSDT oracle (<= 1.4e-12 Eh).
        ("0 2\nLi 0 0 0\nsymmetry c1", False, -7.431554328885),
        ("0 2\nBe 0 0 0\nH 0 0 1.34\nsymmetry c1", True, -15.167674529381),
        ("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1", True, -75.461770225347),
        ("0 2\nN 0 0 0\nH 0 0.80 0.63\nH 0 -0.80 0.63\nsymmetry c1", True, -55.633615933242),
        ("0 3\nC 0 0 0\nH 0 0.99 0.43\nH 0 -0.99 0.43\nsymmetry c1", True, -38.980052313249),
        ("0 4\nN 0 0 0\nsymmetry c1", True, -54.418990076876),
    ],
    ids=["Li-doublet", "BeH-doublet", "OH-doublet", "NH2-doublet", "CH2-triplet", "N-quartet"],
)
def test_ro_dlpno_ccsdt_canonical_df_limit(mol_str, freeze_core, expected):
    """Exact-DF zero-cutoff ROHF DLPNO-CCSDT across doublet, triplet, and quartet spin states."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_mp2="cc-pvtz-ri",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="pk",
            freeze_core=freeze_core,
        )
    )
    e_tot, wfn = psi4.energy("dlpno-ccsdt", return_wfn=True)
    assert e_tot == pytest.approx(expected, abs=1.0e-9)
    assert wfn.variable("CCSDT TOTAL ENERGY") == pytest.approx(e_tot, abs=1.0e-12)
    assert not wfn.has_scalar_variable("DLPNO TNO TRUNCATION ERROR")


def test_ro_dlpno_ccsdt_disk_ints_and_finite_pno_stability():
    """Disk-backed TNO DF integrals match in-core, and finite PNO truncation converges cleanly."""
    mol_str = "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1"
    base = dict(
        ZERO_CUTOFFS,
        basis="6-31g",
        df_basis_mp2="cc-pvtz-ri",
        df_basis_cc="cc-pvtz-ri",
        reference="rohf",
        scf_type="pk",
        freeze_core=True,
    )

    # Disk-backed exact-DF check
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    psi4.set_options(dict(base, dlpno_ccsdt_disk_ints=True))
    e_disk = psi4.energy("dlpno-ccsdt")
    assert e_disk == pytest.approx(-75.461770225347, abs=1.0e-9)

    # Finite T_CUT_PNO_MP2 tight-residual convergence check (fermionic antisymmetry stability)
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(mol_str)
    # The OH DOCC-SOMO pair densities have three nonzero occupations out of six.
    # A minimum of five PNOs splits the null space, so the energy depends on
    # arbitrary eigensolver rotations. Use the occupation cutoff for this test.
    psi4.set_options(dict(base, t_cut_pno_mp2=3.33e-9, min_pnos=1, t_cut_energy_mp2=0.,
                          dlpno_ccsdt_disk_ints=False))
    e_pno = psi4.energy("dlpno-ccsdt")
    assert e_pno == pytest.approx(-75.461771687689, abs=1.0e-9)


def test_ro_dlpno_bccdt_beh_exact_df():
    """Exact-DF BeH/6-31g ROHF DLPNO-BCCDT (verified against rotated-orbital spin-orbital CCSDT oracle)."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 2\nBe 0 0 0\nH 0 0 1.34\nsymmetry c1")
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_mp2="cc-pvtz-ri",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="pk",
            freeze_core=True,
            brueckner_orbs_r_convergence=1.0e-7,
        )
    )
    e_beh, wfn_beh = psi4.energy("dlpno-bccdt", return_wfn=True)
    assert e_beh == pytest.approx(-15.167674508797, abs=1.0e-9)
    assert wfn_beh.variable("BRUECKNER ITERATIONS") > 0
    assert wfn_beh.variable("BRUECKNER ORBITAL RESIDUAL MAX") < 1.0e-7


@pytest.mark.parametrize(
    "method, expected, extra_opts",
    [
        ("dlpno-ccsdt", -75.559530813886, {}),
        # The earlier -75.5595458750 was not reproduced. The parent and revised
        # solvers agree at the stable BCCDT fixed point with max |T1| = 1.29e-6.
        ("dlpno-bccdt", -75.559523297838, {"brueckner_orbs_r_convergence": 1.0e-5}),
    ],
)
def test_ro_dlpno_ccsdt_oh_normal_tier(method, expected, extra_opts):
    """Production NORMAL-tier ROHF DLPNO-CCSDT and DLPNO-BCCDT on OH/cc-pVDZ."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1")
    psi4.set_options(
        dict(
            basis="cc-pvdz",
            reference="rohf",
            freeze_core=True,
            pno_convergence="normal",
            e_convergence=1.0e-10,
            r_convergence=1.0e-8,
            **extra_opts,
        )
    )
    e_oh, wfn = psi4.energy(method, return_wfn=True)
    assert e_oh == pytest.approx(expected, abs=1.0e-8)
    if method == "dlpno-bccdt":
        assert wfn.variable("BRUECKNER ORBITAL RESIDUAL MAX") < 1.0e-5
        assert wfn.variable("BRUECKNER STABILITY CONVERGED") == 1
        assert wfn.variable("BRUECKNER STABILITY MAX CURVATURE") < 0.0


def test_ro_dlpno_ccsdt_openmp_determinism():
    """Single-thread and multi-thread ROHF DLPNO-CCSDT must agree to tight precision."""
    mol_str = "0 3\nC 0 0 0\nH 0 0.99 0.43\nH 0 -0.99 0.43\nsymmetry c1"
    orig_threads = psi4.get_num_threads()
    energies = {}
    try:
        for nt in (1, 2):
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.set_num_threads(nt)
            psi4.geometry(mol_str)
            psi4.set_options(
                dict(
                    basis="cc-pvdz",
                    reference="rohf",
                    freeze_core=True,
                    pno_convergence="normal",
                    e_convergence=1.0e-10,
                    r_convergence=1.0e-8,
                )
            )
            energies[nt] = psi4.energy("dlpno-ccsdt")
    finally:
        psi4.set_num_threads(orig_threads)

    assert energies[1] == pytest.approx(energies[2], abs=1.0e-10)


@pytest.mark.parametrize("ref,geom,total,pseudo", [
    ("rhf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5", -76.119700267720, -0.135359018823),
    ("rohf", "0 2\nO\nH 1 0.97", -75.461775661715, -0.099450649126),
    ("rohf", "0 3\nN\nH 1 1.03", -55.011700443301, -0.072803888586),
])
@pytest.mark.parametrize("microiterations", [1, 3, "nested", "damped"])
def test_dlpno_ccsdt_lambda(ref, geom, total, pseudo, microiterations):
    """Full-space left solutions checked against PySCF RCCSDT/UCCSDT Lagrangian derivatives."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(geom + "\nsymmetry c1")
    psi4.set_options(dict(ZERO_CUTOFFS, reference=ref, basis="6-31g", scf_type="direct", freeze_core=True,
                          dlpno_do_lambda=True, dlpno_ccsdt_disk_ints=ref == "rohf", low_memory_overlap=True,
                          dlpno_maxiter=80))
    if microiterations == "nested":
        psi4.set_options(dict(dlpno_t1_per_t2=3, dlpno_t2_per_t3=3, dlpno_diis_max_rank=2,
                              dlpno_lambda1_per_lambda2=2, dlpno_lambda2_per_lambda3=3,
                              dlpno_lambda_diis_max_rank=2, dlpno_dynamic_damping=True, dlpno_lambda_dynamic_damping=True))
    elif microiterations == "damped":
        # Matthews (2020), Eqs. (27) and (31), without lower-rank subiterations.
        psi4.set_options(dict(dlpno_ccsdt_microiterations=1, dlpno_dynamic_damping=True,
                              dlpno_lambda_dynamic_damping=True))
    else:
        psi4.set_options(dict(dlpno_ccsdt_microiterations=microiterations))
    energy, wfn = psi4.energy("dlpno-ccsdt", molecule=mol, return_wfn=True)
    assert energy == pytest.approx(total, abs=1.e-9, rel=0.0)
    assert wfn.variable("DLPNO CCSDT LAMBDA PSEUDOENERGY") == pytest.approx(pseudo, abs=1.e-9, rel=0.0)
    for rank in (1, 2, 3):
        assert wfn.variable(f"DLPNO LAMBDA{rank} MAX RMS") < 1.e-10
    assert not wfn.has_variable("A-(T) CORRECTION ENERGY")


def test_dlpno_ccsdt_lambda_empty_triplets():
    """The empty triples space has zero residual norm. Singles and doubles still iterate."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry("0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5\nsymmetry c1")
    psi4.set_options(dict(ZERO_CUTOFFS, reference="rhf", basis="6-31g", scf_type="direct", freeze_core=True,
                          t_cut_pairs=1.0, triples_max_weak_pairs=0, dlpno_do_lambda=True))
    _, wfn = psi4.energy("dlpno-ccsdt", molecule=mol, return_wfn=True)
    assert wfn.variable("DLPNO LAMBDA3 MAX RMS") == 0.0
    assert wfn.variable("DLPNO LAMBDA2 MAX RMS") < 1.e-10
    assert wfn.variable("DLPNO LAMBDA1 MAX RMS") < 1.e-10


@pytest.mark.parametrize("ref,geom,total,pseudo", [
    ("rhf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5", -76.119700267720, -0.135359018823),
    ("rohf", "0 2\nO\nH 1 0.97", -75.461775661715, -0.099450649126),
])
def test_dlpno_ccsdt_lambda_openmp_determinism(ref, geom, total, pseudo):
    """Multi-thread CCSDT Lambda must match the single-thread reference to tight precision."""
    orig_threads = psi4.get_num_threads()
    try:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(2)
        mol = psi4.geometry(geom + "\nsymmetry c1")
        psi4.set_options(dict(ZERO_CUTOFFS, reference=ref, basis="6-31g", scf_type="direct",
                              freeze_core=True, dlpno_do_lambda=True, dlpno_maxiter=80))
        energy, wfn = psi4.energy("dlpno-ccsdt", molecule=mol, return_wfn=True)
        assert (energy, wfn.variable("DLPNO CCSDT LAMBDA PSEUDOENERGY")) == pytest.approx((total, pseudo), abs=1.e-10)
    finally:
        psi4.set_num_threads(orig_threads)


def test_ro_dlpno_ccsd_schur_lambda_and_option_validation():
    """Standalone RO-DLPNO-CCSD Lambda with DLPNO_SCHUR converges cleanly, and invalid options fail early."""
    from psi4.driver.p4util.exceptions import ValidationError

    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry("0 2\nO\nH 1 0.97\nsymmetry c1")
    psi4.set_options(dict(ZERO_CUTOFFS, reference="rohf", basis="6-31g", scf_type="direct",
                          freeze_core=True, dlpno_schur=True, t_cut_pairs=8.e-3, t_cut_pno=3.e-4,
                          min_pnos=2, t_cut_trace=0., t_cut_energy=0., dlpno_do_lambda=True))
    _, wfn = psi4.energy("dlpno-ccsd", molecule=mol, return_wfn=True)
    assert wfn.variable("DLPNO LAMBDA1 MAX RMS") < 1.e-9
    assert wfn.variable("DLPNO LAMBDA2 MAX RMS") < 1.e-9

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options(dict(reference="rhf", basis="6-31g", dlpno_do_lambda=True))
    with pytest.raises(ValidationError, match="DLPNO_DO_LAMBDA"):
        psi4.energy("dlpno-ccsd(t)", molecule=psi4.geometry("0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5\nsymmetry c1"))


@pytest.mark.parametrize("ref", ["rhf", "rohf"])
def test_dlpno_ccsdt_lambda_all_electron_core_triplets(ref):
    """All-electron RHF CCSDT Lambda with deep 1s core repeated-index triplets must match ROHF."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry("0 1\nB 0 0 0\nH 0 0 1.232\nsymmetry c1")
    psi4.set_options(dict(ZERO_CUTOFFS, reference=ref, basis="6-31g", scf_type="direct",
                          freeze_core=False, dlpno_schur=True, dlpno_maxiter=60,
                          t_cut_qno=0.))
    energy, wfn = psi4.energy("dlpno-ccsdt(q)_l", molecule=mol, return_wfn=True)
    for rank in (1, 2, 3):
        assert wfn.variable(f"DLPNO LAMBDA{rank} MAX RMS") < 1.e-9
    assert energy == pytest.approx(-25.172637913384, abs=1.e-9)
