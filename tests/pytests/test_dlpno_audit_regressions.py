"""Regression tests for DLPNO ComputeGraph audit findings:
- Option boundary validation and clean same-process recovery
- Adaptive damping history across macroiterations (RHF/ROHF CCSDT & CCSDTQ)
- Unscreened fixed-state residual verification in iterative (T) and (Q)
- Unconfounded single-flag storage & fixed-storage thread parity (including streamed disk RHF/ROHF (Q) and ETN reader pool)
- Complete high-rank domain screening (0 surviving triplets/quadruplets)
- Metric solver parity across CHOLESKY, CHOLESKY_EINSUMS (in-place row-major), and SPECTRAL
"""

import math
import pytest
import psi4
from addons import using
from utils import compare_values

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.dlpno, *using("einsums")]

H2O = """
0 1
O 0.0  0.000  0.000
H 0.0  0.757  0.586
H 0.0 -0.757  0.586
symmetry c1
"""

OH = """
0 2
O 0.0 0.0 0.0
H 0.0 0.0 0.97
symmetry c1
"""

BH = """
0 1
B 0.0 0.0 0.0
H 0.0 0.0 1.232
symmetry c1
"""


@pytest.mark.parametrize(
    "bad_opt",
    [
        {"triples_damping_ratio": 1.0},
        {"triples_damping_ratio": -0.1},
        {"quadruples_damping_ratio": 1.0},
        {"dlpno_t1_per_t2": 0},
        {"dlpno_t2_per_t3": -1},
        {"dlpno_t3_per_t4": 0},
        {"dlpno_t1_per_t2": 100000, "dlpno_t2_per_t3": 100000},
        {"dlpno_lambda1_per_lambda2": 0},
        {"dlpno_lambda2_per_lambda3": 0},
        {"dlpno_diis_max_rank": 5},
        {"dlpno_lambda_diis_max_rank": 1},
        {"dlpno_t1_damping": 1.0},
        {"dlpno_t2_damping": -0.05},
        {"dlpno_lambda_damping": 1.0},
        {"dlpno_ccsdt_microiterations": 0},
        {"dlpno_ccsdtq_microiterations": 0},
        {"dlpno_ccsdt_damping": -0.1},
        {"dlpno_ccsdtq_damping": 1.0},
        {"dlpno_triples_microiterations": 0},
        {"dlpno_quads_microiterations": 0},
        {"t_cut_iter": -1.0e-4},
        {"t_cut_iter_q": -1.0e-4},
        {"t_cut_naf": -1.e-6, "dlpno_naf": True},
        {"t_cut_naf": 1., "dlpno_naf": True},
        {"t_cut_do_pre": 1.5e-2, "pno_convergence": "loose"},
        {"t_cut_mkn_pre": 1.0e-4, "t_cut_mkn": 1.0e-3},
        {"t_cut_mkn_diag": -0.1},
    ],
)
def test_invalid_option_bounds_and_clean_recovery(bad_opt):
    """Invalid damping, microiteration, and screening options fail upfront cleanly,
    and a subsequent valid job succeeds in the same process."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(H2O)
    opts = {
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
    }
    opts.update(bad_opt)
    psi4.set_options(opts)
    with pytest.raises(RuntimeError, match=next(iter(bad_opt)).upper()):
        psi4.energy("dlpno-mp2")

    # Clean recovery in the same process
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(H2O)
    psi4.set_options(
        {
            "basis": "6-31g",
            "df_basis_mp2": "cc-pvdz-ri",
            "df_basis_cc": "cc-pvdz-ri",
            "scf_type": "df",
            "freeze_core": True,
            "e_convergence": 1.0e-9,
            "r_convergence": 1.0e-8,
        }
    )
    e_ok = psi4.energy("dlpno-ccsd(t)")
    assert math.isfinite(e_ok)


@pytest.mark.parametrize(
    "method, reference, mol_str, damp_key",
    [
        ("dlpno-ccsdt", "rhf", BH, "triples_damping_ratio"),
        ("dlpno-ccsdt", "rohf", OH, "triples_damping_ratio"),
        ("dlpno-ccsdtq", "rhf", BH, "quadruples_damping_ratio"),
    ],
)
def test_adaptive_damping_convergence_parity(method, reference, mol_str, damp_key):
    """Persistent adaptive damping history converges to the exact same energy as undamped runs."""
    base_opts = {
        "reference": reference,
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1.0e-10,
        "r_convergence": 1.0e-9,
        "d_convergence": 1.0e-10,
        "dlpno_toggle_memory": False,
    }
    energies = {}
    for damp in (0.0, 0.25):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(base_opts, **{damp_key: damp}))
        energies[damp] = psi4.energy(method)

    assert compare_values(energies[0.0], energies[0.25], 9, f"{method} ({reference}) damp=0 vs damp=0.25")


@pytest.mark.parametrize(
    "method, reference, mol_str, screen_key",
    [
        ("dlpno-ccsd(t)", "rhf", H2O, "t_cut_iter"),
        ("dlpno-ccsd(t)", "rohf", OH, "t_cut_iter"),
        ("dlpno-ccsdt(q)", "rhf", H2O, "t_cut_iter_q"),
        ("dlpno-ccsdt(q)", "rohf", OH, "t_cut_iter_q"),
    ],
)
def test_unscreened_residual_verification_parity(method, reference, mol_str, screen_key):
    """Iterative (T) and (Q) with aggressive screening must still pass the unscreened fixed-state
    residual verification and match the unscreened (cutoff=0) energy."""
    base_opts = {
        "reference": reference,
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1.0e-10,
        "r_convergence": 1.0e-9,
        "d_convergence": 1.0e-10,
        "dlpno_toggle_memory": False,
    }
    energies = {}
    for cut in (0.0, 1.0e-2):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(base_opts, **{screen_key: cut}))
        energies[cut] = psi4.energy(method)

    assert compare_values(energies[0.0], energies[1.0e-2], 9, f"{method} ({reference}) {screen_key}=0 vs 1e-2")


def test_unconfounded_storage_and_thread_matrix():
    """Verify single-flag storage toggles (streamed disk RHF (Q), ETN TNO reader pool,
    disk QIA, semi-direct overlaps) at fixed thread count and 1/2/4-thread invariance
    against a true all-RAM baseline (DLPNO_TOGGLE_MEMORY=False)."""
    prev_threads = psi4.get_num_threads()
    try:
        base_opts = {
            "reference": "rhf",
            "basis": "6-31g",
            "df_basis_mp2": "cc-pvdz-ri",
            "df_basis_cc": "cc-pvdz-ri",
            "scf_type": "df",
            "freeze_core": True,
            "e_convergence": 1.0e-10,
            "r_convergence": 1.0e-9,
            "d_convergence": 1.0e-10,
            "dlpno_toggle_memory": False,
            "low_memory_overlap": False,
            "write_qia_pno": False,
            "write_qab_pno": False,
            "write_triples_intermediates": False,
            "write_triples_amplitudes": False,
            "write_quadruples_intermediates": False,
            "dlpno_ccsdt_disk_ints": False,
        }

        def run_case(nthreads, overrides=None):
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.set_num_threads(nthreads)
            psi4.geometry(H2O)
            opts = dict(base_opts)
            if overrides:
                opts.update(overrides)
            psi4.set_options(opts)
            e_tot = psi4.energy("dlpno-ccsdt(q)")
            return e_tot, psi4.variable("(Q) CORRECTION ENERGY")

        # 1. All-RAM baseline at 2 threads
        ref_tot, ref_q = run_case(2)

        # 2. Single-flag storage toggles at fixed 2 threads
        for label, flag in [
            ("streamed disk (Q)", {"write_quadruples_intermediates": True}),
            ("ETN TNO disk ints", {"dlpno_ccsdt_disk_ints": True}),
            ("disk QIA_PNO", {"write_qia_pno": True}),
            ("low_memory_overlap", {"low_memory_overlap": True}),
        ]:
            e_tot, e_q = run_case(2, flag)
            assert compare_values(ref_tot, e_tot, 9, f"RHF CCSDT(Q) total: all-RAM vs {label}")
            assert compare_values(ref_q, e_q, 10, f"RHF (Q) corr: all-RAM vs {label}")

        # 3. Fixed all-RAM storage across 1 and 4 threads
        for nthreads in (1, 4):
            e_tot, e_q = run_case(nthreads)
            assert compare_values(ref_tot, e_tot, 9, f"RHF CCSDT(Q) total: 2t vs {nthreads}t")
            assert compare_values(ref_q, e_q, 10, f"RHF (Q) corr: 2t vs {nthreads}t")
    finally:
        psi4.set_num_threads(prev_threads)


def test_rohf_disk_q_and_triples_fock_graph_parity():
    """Verify ROHF iterative (T) (RoTripletFockActionGraph) and streamed disk-backed (Q)
    match all-RAM across total, (Q), and all 5 spin-resolved components."""
    base_opts = {
        "reference": "rohf",
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1.0e-10,
        "r_convergence": 1.0e-9,
        "d_convergence": 1.0e-10,
        "dlpno_toggle_memory": False,
    }
    res = {}
    for mode, overrides in [
        ("ram", {"write_triples_amplitudes": False, "write_quadruples_intermediates": False}),
        ("disk", {"write_quadruples_intermediates": True}),
    ]:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(OH)
        psi4.set_options(dict(base_opts, **overrides))
        e_tot = psi4.energy("dlpno-ccsdt(q)")
        spins = tuple(psi4.variable(f"{s} (Q) CORRECTION ENERGY") for s in ("AAAA", "AAAB", "AABB", "BBBA", "BBBB"))
        res[mode] = (e_tot, psi4.variable("(Q) CORRECTION ENERGY"), spins)

    assert compare_values(res["ram"][0], res["disk"][0], 9, "ROHF CCSDT(Q) total RAM vs disk")
    assert compare_values(res["ram"][1], res["disk"][1], 10, "ROHF (Q) corr RAM vs disk")
    for s, v_ram, v_disk in zip(("AAAA", "AAAB", "AABB", "BBBA", "BBBB"), res["ram"][2], res["disk"][2]):
        assert compare_values(v_ram, v_disk, 10, f"ROHF {s} (Q) corr RAM vs disk")


def test_rohf_quadruples_all_spin_sectors():
    """All-electron H2O+ has five alpha and four beta occupied orbitals, so even BBBB contributes."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(H2O.replace("0 1", "1 2") + "\nno_com\nno_reorient")
    psi4.set_options(dict(reference="rohf", basis="3-21g", scf_type="df", freeze_core=False,
                          df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                          t_cut_pairs=0., t_cut_pairs_mp2=0., t_cut_pre=0., e_convergence=1.e-9, r_convergence=1.e-9))
    try:
        total = psi4.energy("dlpno-ccsdtq", molecule=mol)
        # Independent pre-refactor driver run at 2c2efec. Test individual
        # projections before their sum can obscure a mixed-spin transposition.
        expected = {"AAAA": -8.92164068e-7, "AAAB": -4.2960178454e-5, "AABB": -8.8140973914e-5,
                    "BBBA": -9.794848547e-6, "BBBB": -6.56715270e-10}
        for spin, value in expected.items():
            assert psi4.variable(f"{spin} (Q) CORRECTION ENERGY") == pytest.approx(value, abs=1.e-10, rel=0.)
        assert psi4.variable("Q CORRECTION ENERGY") == pytest.approx(-0.000146162301, abs=1.e-9, rel=0.)
        assert total == pytest.approx(-75.303698589154, abs=1.e-8, rel=0.)
    finally:
        psi4.core.clean()
        psi4.core.clean_options()


def test_complete_high_rank_screening():
    """Verify clean execution without divide-by-zero when all triplets and quadruplets are screened."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(BH)
    psi4.set_options(
        {
            "reference": "rhf",
            "basis": "6-31g",
            "df_basis_mp2": "cc-pvdz-ri",
            "df_basis_cc": "cc-pvdz-ri",
            "scf_type": "df",
            "freeze_core": True,
            "e_convergence": 1.0e-9,
            "r_convergence": 1.0e-8,
            "t_cut_pairs": 1.0,
            "t_cut_pairs_mp2": 0.0,
            "triples_max_weak_pairs": 0,
            "quads_max_weak_pairs": 0,
        }
    )
    e_q = psi4.energy("dlpno-ccsdtq")
    assert math.isfinite(e_q)


def test_metric_solve_cholesky_einsums_parity():
    """Verify CHOLESKY, CHOLESKY_EINSUMS (in-place row-major potrf/trtrs), and SPECTRAL agree."""
    base_opts = {
        "reference": "rhf",
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1.0e-10,
        "r_convergence": 1.0e-9,
        "d_convergence": 1.0e-10,
        "dlpno_toggle_memory": False,
    }
    res = {}
    for mode in ("CHOLESKY", "CHOLESKY_EINSUMS", "SPECTRAL"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(H2O)
        psi4.set_options(dict(base_opts, dlpno_metric_solve=mode))
        res[mode] = psi4.energy("dlpno-ccsdt(q)")

    assert compare_values(res["CHOLESKY"], res["CHOLESKY_EINSUMS"], 10, "CHOLESKY vs CHOLESKY_EINSUMS")
    assert compare_values(res["CHOLESKY"], res["SPECTRAL"], 10, "CHOLESKY vs SPECTRAL")


@pytest.mark.parametrize("reference,geometry", [("rhf", BH), ("rohf", OH)])
@pytest.mark.parametrize("method", ["dlpno-ccsd", "dlpno-ccsdtq"])
def test_dlpno_nested_pulay(reference, geometry, method):
    '''Check energy parity with nested, damped SD-only DIIS.'''
    energies = []
    for controls in ({}, {"dlpno_dynamic_damping": True},
                     dict(dlpno_t1_per_t2=3, dlpno_t2_per_t3=3, dlpno_t3_per_t4=2,
                          dlpno_diis_max_rank=2, dlpno_dynamic_damping=True)):
        psi4.core.clean()
        psi4.core.clean_options()
        mol = psi4.geometry(geometry)
        psi4.set_options(dict(reference=reference, basis="6-31g", df_basis_mp2="cc-pvdz-ri",
                              df_basis_cc="cc-pvdz-ri", scf_type="df", freeze_core=True, dlpno_maxiter=100,
                              e_convergence=1.e-10, d_convergence=1.e-10, r_convergence=1.e-9, **controls))
        energies.append(psi4.energy(method, molecule=mol))
    for energy in energies[1:]:
        assert energy == pytest.approx(energies[0], abs=1.e-9, rel=0.0)


def _mixed_domain_molecule(reference, charge_spin, last_h, pair_cutoff):
    """H6 or H5 with both active and frozen triplets and quadruplets."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(f"""
    {charge_spin}
    H 0 0 -0.37
    H 0 0 0.37
    H 1.3 0 -0.37
    H 1.40 0.15 0.38
    H 3.35 0.3 -0.19
    {last_h}
    symmetry c1
    no_com
    no_reorient
    """)
    psi4.set_options({
        "reference": reference, "basis": "6-31g", "scf_type": "df",
        "df_basis_scf": "cc-pvdz-jkfit", "df_basis_cc": "cc-pvdz-ri",
        "freeze_core": True, "pno_convergence": "normal",
        "t_cut_pairs": pair_cutoff, "t_cut_pairs_mp2": 0., "t_cut_pre": 0.,
        "dlpno_local_orbitals": "pipek_mezey", "dlpno_local_fock_weight": 1.0,
        "dlpno_somo_orbitals": "localized", "scf__e_convergence": 1.e-10,
        "scf__d_convergence": 1.e-8, "e_convergence": 1.e-8, "r_convergence": 1.e-8,
    })
    return mol


@pytest.mark.parametrize("reference,charge_spin,last_h,pair_cutoff", [
    ("rhf", "0 1", "H 3.5 0.47 0.52", 1.e-4),
    ("rohf", "0 2", "", 3.e-4),
])
def test_dlpno_perturbative_stages(reference, charge_spin, last_h, pair_cutoff):
    """Use unequal ranks and frozen sources. Only the guesses pass to the connected solves."""
    mol = _mixed_domain_molecule(reference, charge_spin, last_h, pair_cutoff)
    psi4.set_options({
        "e_convergence": 1.e-10, "r_convergence": 1.e-9,
        "min_tnos": 2, "min_qnos": 2, "t_cut_tno": 1.e-10, "t_cut_qno": 1.e-9,
        "t_cut_tno_leading": 1.e-6, "t_cut_tno_tail": 1.e-5, "t_cut_tno_full": 1.e-5,
        "t_cut_qno_leading": 1.e-6, "t_cut_qno_tail": 1.e-5, "t_cut_qno_full": 1.e-5,
    })
    try:
        energy, wfn = psi4.energy("dlpno-ccsdtq", molecule=mol, return_wfn=True)
        assert wfn.variable("CURRENT ENERGY") == pytest.approx(energy, abs=1.e-12, rel=0.)
        for domains in ("TRIPLETS", "QUADRUPLETS"):
            assert wfn.variable(f"DLPNO FROZEN {domains}") > 0
        # Standalone iterations need matching cutoffs. The higher method overrides
        # both energy classes with _FULL while retaining the tight (T0)/(Q0).
        psi4.set_options({"t_cut_tno_leading": 1.e-5, "t_cut_qno_leading": 1.e-5})
        for label in ("CCSD(T0)", "CCSD(T)", "CCSDT(Q0)", "CCSDT(Q)"):
            stage = wfn.variable(f"DLPNO {label} STAGE TOTAL ENERGY")
            psi4.core.clean()
            standalone = psi4.energy("dlpno-" + label.lower(), molecule=mol)
            assert stage == pytest.approx(standalone, abs=1.e-10, rel=0.), label

        # Move both perturbative cutoffs without changing either connected space.
        psi4.core.clean()
        psi4.set_options({"t_cut_tno": 1.e-5, "t_cut_qno": 1.e-5})
        repeat, other = psi4.energy("dlpno-ccsdtq", molecule=mol, return_wfn=True)
        assert repeat == pytest.approx(energy, abs=1.e-9, rel=0.)
        assert other.variable("DLPNO CCSDT STAGE TOTAL ENERGY") == pytest.approx(
            wfn.variable("DLPNO CCSDT STAGE TOTAL ENERGY"), abs=1.e-9, rel=0.)
        for rank in ("T", "Q"):
            stage = f"DLPNO ({rank}) STAGE CORRECTION ENERGY"
            semicanonical = f"DLPNO ({rank}0) STAGE CORRECTION ENERGY"
            shift = other.variable(semicanonical) - wfn.variable(semicanonical)
            assert abs(shift) > 1.e-9
            assert other.variable(stage) - wfn.variable(stage) == pytest.approx(shift, abs=1.e-10, rel=0.)
    finally:
        psi4.core.clean()
        psi4.core.clean_options()


@pytest.mark.parametrize("reference,charge_spin,last_h,pair_cutoff", [
    ("rhf", "0 1", "H 3.5 0.47 0.52", 1.e-4),
    ("rohf", "0 2", "", 3.e-4),
])
@pytest.mark.parametrize("method,rank,correction", [
    ("dlpno-ccsd(t)", "T", "(T) CORRECTION ENERGY"),
    ("dlpno-ccsd(t)_l", "T", "A-(T) CORRECTION ENERGY"),
    ("dlpno-ccsdt", "T", "DLPNO (T) STAGE CORRECTION ENERGY"),
    ("dlpno-ccsdt(q)", "Q", "(Q) CORRECTION ENERGY"),
    ("dlpno-ccsdt(q)_l", "Q", "(Q)_L CORRECTION ENERGY"),
    ("dlpno-ccsdtq", "Q", "DLPNO (Q) STAGE CORRECTION ENERGY"),
])
@pytest.mark.parametrize("schur", [True, False])
def test_frozen_feedback(reference, charge_spin, last_h, pair_cutoff, method, rank, correction, schur):
    """Frozen T3/T4 enter their own rank only through off-diagonal Fock coupling."""
    mol = _mixed_domain_molecule(reference, charge_spin, last_h, pair_cutoff)
    # Keep the full local RI space throughout each frozen/active comparison.
    psi4.set_options({"dlpno_naf": False})
    if method in ("dlpno-ccsdtq", "dlpno-ccsdt(q)_l"):
        # The full-Q totals and Lambda3 pseudoenergies predate diagonal-pair
        # enrichment and source-domain rho/XOSV (ddf256d), and used the same
        # Mulliken cutoff for diagonal and off-diagonal pairs (before 2906a56).
        psi4.set_options({
            "t_cut_mkn": 1.e-3, "t_cut_mkn_diag": -1.,
            "dlpno_diagonal_pair_density": False,
            "dlpno_source_rho": False, "dlpno_shared_spaces": False,
        })
    # Exercise the default with both references and check the explicit opt-out.
    assert psi4.core.get_option("DLPNO", "DLPNO_SCHUR")
    if not schur:
        psi4.set_options({"dlpno_schur": False})
    # Change just one rank. For (Q) the contributing T3 space must stay fixed.
    domains = "TRIPLETS" if rank == "T" else "QUADRUPLETS"
    limit = "triples_max_weak_pairs" if rank == "T" else "quads_max_weak_pairs"
    preliminary = f"DLPNO SEMICANONICAL ({rank}0) ENERGY"
    energy = psi4.energy(method, molecule=mol)
    if method == "dlpno-ccsdtq":
        # Mixed active/frozen domains. Check both the spin recoupling and the full R4 solve.
        reference_energy = {
            ("rhf", True): -3.35237463483557,
            ("rhf", False): -3.35237438590856,
            ("rohf", True): -2.70311357933188,
            ("rohf", False): -2.70311340035099,
        }
        assert energy == pytest.approx(reference_energy[reference, schur], abs=1.e-9, rel=0.)
    if rank == "Q":
        assert psi4.variable("DLPNO FROZEN TRIPLETS") > 0
    if schur and method == "dlpno-ccsdt(q)_l":
        # Check the active-space adjoint independently of the (Q)_L increment.
        pseudo = {"rhf": -0.080105003663, "rohf": -0.054871205067}
        assert psi4.variable("DLPNO CCSDT LAMBDA PSEUDOENERGY") == pytest.approx(
            pseudo[reference], abs=1.e-9, rel=0.)
    assert psi4.variable(f"DLPNO FROZEN {domains}") > 0
    screened = psi4.variable(f"DLPNO SCREENED {domains} ENERGY")
    initial = psi4.variable(preliminary)
    iterative = psi4.variable(correction)
    # The (T0) sum is symmetric even in the asymmetric triples calculation.
    contribution = psi4.variable("DLPNO ASYMMETRIC SCREENED TRIPLETS ENERGY") if method == "dlpno-ccsd(t)_l" else screened

    assert psi4.variable("CURRENT ENERGY") == pytest.approx(energy, abs=1.e-11, rel=0.)
    psi4.core.clean()

    psi4.set_options({limit: 0})
    active_energy = psi4.energy(method, molecule=mol)
    assert psi4.variable(f"DLPNO FROZEN {domains}") == 0
    assert psi4.variable(f"DLPNO SCREENED {domains} ENERGY") == pytest.approx(0., abs=1.e-13)
    assert initial - psi4.variable(preliminary) == pytest.approx(screened, abs=1.e-10)
    assert abs(contribution) > 1.e-9
    for change in (iterative - psi4.variable(correction), energy - active_energy):
        if schur:
            assert abs(change - contribution) > 1.e-9
        else:
            assert abs(change - contribution) < 1.e-10
    psi4.core.clean()

    if schur:
        # Remove only the off-diagonal occupied Fock channel at this rank.
        # At a solved rank the screened scalar must now be the entire
        # difference as well. This detects feedback through R1 or R2.
        cutoff = "f_cut_t" if rank == "T" else "f_cut_q"
        psi4.set_options({cutoff: 100.})
        active_only = psi4.energy(method, molecule=mol)
        active_correction = psi4.variable(correction)
        psi4.core.clean()
        psi4.set_options({limit: 3 if rank == "T" else 6})
        with_frozen = psi4.energy(method, molecule=mol)
        assert psi4.variable(preliminary) == pytest.approx(initial, abs=1.e-10, rel=0.)
        assert psi4.variable(correction) - active_correction == pytest.approx(contribution, abs=1.e-10, rel=0.)
        assert with_frozen - active_only == pytest.approx(contribution, abs=1.e-10, rel=0.)
        psi4.core.clean()
    psi4.core.clean_options()


@pytest.mark.parametrize("reference,geometry", [
    ("rhf", "0 1\nC 0 0 0\nO 0 0 1.1626\nO 0 0 -1.1626"),
    ("rohf", "0 3\nO 0 0 0.6039\nO 0 0 -0.6039"),
])
def test_diagonal_fock_lambda(reference, geometry):
    """Jiang Eqs. 98–101 and the diagonal density transpose. Exercise the left amplitudes through (T)_L."""
    results = {}
    threads = psi4.get_num_threads()
    try:
        psi4.set_num_threads(1)
        for mode, complete, disk in [("NONE", False, False), ("COULOMB", False, False), ("COULOMB", False, True),
                                     ("NONE", True, False), ("COULOMB", True, False)]:
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(geometry + "\nsymmetry c1\nno_reorient\nno_com")
            opts = dict(reference=reference, basis="6-31g", freeze_core=True, scf_type="df",
                        df_basis_scf="cc-pvqz-jkfit", df_basis_mp2="cc-pvqz-ri", df_basis_cc="cc-pvqz-ri",
                        pno_convergence="normal", dlpno_local_orbitals="pipek_mezey", dlpno_local_fock_weight=1.,
                        dlpno_somo_orbitals="localized", dlpno_fock_diagonal_singles=mode,
                        write_qia_pno=disk, write_qab_pno=disk, dlpno_schur=True, dlpno_maxiter=100,
                        scf__e_convergence=1.e-10, scf__d_convergence=1.e-8, e_convergence=1.e-8, r_convergence=1.e-8)
            if complete:
                opts.update(t_cut_pno_mp2=0., t_cut_pno=0.)
            psi4.set_options(opts)
            total = psi4.energy("dlpno-ccsd(t)_l", molecule=mol)
            results[mode, complete, disk] = (total, total - psi4.variable("CCSD TOTAL ENERGY"),
                                                  total - psi4.variable("CCSD(T) TOTAL ENERGY"))

    finally:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(threads)

    # When every virtual direction survives, both projectors represent the same singles.
    assert results["COULOMB", True, False] == pytest.approx(results["NONE", True, False], abs=1.e-8, rel=0.)
    assert results["COULOMB", False, True] == pytest.approx(results["COULOMB", False, False], abs=1.e-8, rel=0.)
    # Both the energy and the Lambda-dependent correction must respond to truncation.
    for baseline, corrected in zip(results["NONE", False, False], results["COULOMB", False, False]):
        assert abs(corrected - baseline) > 1.e-8


@pytest.mark.parametrize("mode", ["NONE", "COULOMB"])
def test_dlpno_o2_null_space_threads(mode):
    """O2 has four significant PNOs in perpendicular pi pairs. MIN_PNOS splits the null space."""
    from pathlib import Path
    import re

    basis = (Path(psi4.core.get_datadir()) / "basis" / "cc-pvdz.gbs").read_text()
    oxygen = re.search(r"(?ms)^O +0 .*?^D ", basis).group()[:-2]
    old_threads = psi4.get_num_threads()
    energies = []
    try:
        for nthreads in (1, 2):
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.set_num_threads(1)
            mol = psi4.geometry("0 3\nO 0 0 0.6039\nO 0 0 -0.6039\nsymmetry c1\nno_reorient\nno_com")
            psi4.basis_helper("assign OSP\n[OSP]\nspherical\n****\n" + oxygen + "****\n", name="VDZPS")
            psi4.set_options(dict(reference="rohf", freeze_core=True, scf_type="df",
                                  df_basis_scf="cc-pvqz-jkfit", df_basis_mp2="cc-pvqz-ri", df_basis_cc="cc-pvqz-ri",
                                  pno_convergence="normal", min_pnos=5, dlpno_somo_orbitals="localized",
                                  dlpno_fock_diagonal_singles=mode, dlpno_local_orbitals="pipek_mezey",
                                  dlpno_local_fock_weight=1., scf__e_convergence=1.e-10, scf__d_convergence=1.e-8,
                                  e_convergence=1.e-8, r_convergence=1.e-8, dlpno_maxiter=100))
            _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
            psi4.set_num_threads(nthreads)
            energies.append(psi4.energy("dlpno-ccsd", molecule=mol, ref_wfn=ref))
    finally:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(old_threads)
    assert energies[1] == pytest.approx(energies[0], abs=1.e-10, rel=0.)


@pytest.mark.parametrize("reference,geometry", [("rhf", H2O), ("rohf", OH)])
@pytest.mark.parametrize("method", ["dlpno-ccsdt(q)_l", "dlpno-ccsdtq"])
def test_dlpno_connected_density_complete_spaces(reference, geometry, method):
    """With complete virtual spaces the two Coulomb densities agree even after local NAF rotations."""
    results = []
    try:
        for mode in ("NONE", "COULOMB"):
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(geometry + "\nno_reorient\nno_com")
            psi4.set_options(dict(reference=reference, basis="6-31g", scf_type="df", freeze_core=True,
                                  df_basis_scf="cc-pvqz-jkfit", df_basis_cc="cc-pvqz-ri", df_basis_mp2="cc-pvqz-ri",
                                  t_cut_pno=0., t_cut_pno_mp2=0., min_tnos=32, min_qnos=32,
                                  dlpno_naf=True, t_cut_naf=1.e-5, dlpno_fock_diagonal_singles=mode,
                                  e_convergence=1.e-8, r_convergence=1.e-8, dlpno_maxiter=100))
            total = psi4.energy(method, molecule=mol)
            results.append((total, psi4.variable("(Q)_L CORRECTION ENERGY") if method.endswith("_l") else 0.))
    finally:
        psi4.core.clean()
        psi4.core.clean_options()
    assert results[1] == pytest.approx(results[0], abs=1.e-9, rel=0.)


@pytest.mark.parametrize(
    "reference,element,geometry,reduced",
    [
        ("rhf", "B", "0 1\nB 0 0 0.205543\nH 0 0 -1.027713", {"min_xpnos": 2, "t_cut_xpno": 100.0}),
        ("rohf", "C", "0 2\nC 0 0 0.160038\nH 0 0 -0.960230", {}),
    ],
)
def test_xpno_diagonal_ladder(reference, element, geometry, reduced):
    """Check the RHF and ROHF ladder with truncated and complete XPNO spaces."""
    from pathlib import Path

    # W4-17 BH and CH geometries (Karton et al., doi:10.1002/jcc.24854).
    # W4Lambda VDZ(p,s) retains B/C s,p and H s shells of cc-pVDZ.
    basis = (Path(psi4.core.get_datadir()) / "basis" / "cc-pvdz.gbs").read_text()
    blocks = ["assign LADDERVDZPS", "[LADDERVDZPS]", "spherical", "****"]
    for atom, first_omitted in ((element, "D"), ("H", "P")):
        block = next(part.strip() for part in basis.split("****") if part.strip().split()[:2] == [atom, "0"])
        for line in block.splitlines():
            if line.split()[:1] == [first_omitted]:
                break
            blocks.append(line)
        blocks.append("****")

    # BH has just one spatial quadruplet. Force two XPNOs to isolate its self term.
    # CH has seven XPNOs at the default cutoff and up to eight QNOs.
    energies = []
    try:
        for settings in (reduced, {"t_cut_xpno": 0.0}):
            psi4.core.clean()
            psi4.core.clean_options()
            assert psi4.core.get_option("DLPNO", "DLPNO_FOCK_DIAGONAL_SINGLES") == "COULOMB"
            assert psi4.core.get_option("DLPNO", "T_CUT_TNO_FULL") == 3.33e-8
            mol = psi4.geometry(geometry + "\nunits angstrom\nsymmetry c1\nno_reorient\nno_com")
            psi4.basis_helper("\n".join(blocks) + "\n", name="LADDER_" + element)
            psi4.set_options(dict(reference=reference, basis="LADDER_" + element, freeze_core=True, scf_type="df",
                                  df_basis_scf="cc-pvqz-jkfit", df_basis_cc="cc-pvqz-ri", df_basis_mp2="cc-pvqz-ri",
                                  pno_convergence="loose", dlpno_schur=True, scf__e_convergence=1.e-10,
                                  scf__d_convergence=1.e-8, e_convergence=1.e-8, r_convergence=1.e-8,
                                  dlpno_maxiter=40, **settings))
            energy, wfn = psi4.energy("dlpno-ccsdtq", molecule=mol, return_wfn=True)
            assert wfn.basisset().nbf() == 11
            energies.append(energy)
    finally:
        psi4.core.clean()
        psi4.core.clean_options()
    assert energies[0] == pytest.approx(energies[1], abs=1.e-8, rel=0.)


def test_dlpno_mulliken_rotation():
    """At fixed PAO/PNO coverage, a rigid rotation must preserve the screened RI domains."""
    import numpy as np

    xyz = np.array([[0., 0., 0.], [.96, 0., 0.], [-.242, .93, 0.],
                    [2.90, .20, 0.], [3.25, .30, .90], [3.24, .90, -.55]])
    energies = []
    for angle in (0., 37.):
        psi4.core.clean()
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        rotated = xyz @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        geometry = "\n".join(f"{a} {x:.14f} {y:.14f} {z:.14f}" for a, (x, y, z) in zip("OHHOHH", rotated))
        mol = psi4.geometry(geometry + "\nsymmetry c1\nno_com\nno_reorient")
        psi4.set_options(dict(reference="rhf", basis="6-31g", scf_type="df", freeze_core=True,
                              df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                              pno_convergence="normal", e_convergence=1.e-10, d_convergence=1.e-10, r_convergence=1.e-10,
                              t_cut_pre=0., t_cut_do=0., t_cut_do_pre=0., t_cut_do_ij=0., t_cut_do_uv=0.,
                              t_cut_pno=0., t_cut_clmo=0., t_cut_cpao=0., t_cut_mkn=5.e-4))
        energies.append(psi4.energy("dlpno-ccsd", molecule=mol))
    assert energies[1] == pytest.approx(energies[0], abs=1.e-9, rel=0.)


def test_dlpno_sparse_coulomb_sources(tmp_path):
    """Replicate separated fragments. The dense product quadruples while the source rows only double."""
    import re

    counts = []
    original = psi4.core.get_output_file()
    for n in (2, 4):
        psi4.core.clean()
        geometry = []
        for i in range(n):
            for atom, x, y in (("O", 0., 0.), ("H", .96, 0.), ("H", -.242, .93)):
                geometry.append(f"{atom} {9 * i + x} {.02 * i + y} {.1 * i}")
        mol = psi4.geometry("\n".join(geometry) + "\nsymmetry c1\nno_com\nno_reorient")
        psi4.set_options(dict(reference="rhf", basis="sto-3g", scf_type="df", freeze_core=True,
                              df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                              pno_convergence="normal", dlpno_fock_diagonal_singles="coulomb"))
        output = tmp_path / f"water{n}.out"
        try:
            psi4.core.set_output_file(str(output), False)
            assert math.isfinite(psi4.energy("dlpno-ccsd", molecule=mol))
        finally:
            psi4.core.set_output_file(original, True)
        match = re.search(r"Rank 2 Coulomb sources: (\d+) of (\d+)", output.read_text())
        assert match
        counts.append(tuple(map(int, match.groups())))
    (rows, dense), (rows2, dense2) = counts
    assert 0 < rows < dense
    assert dense2 == 4 * dense
    assert rows2 == 2 * rows


@pytest.mark.parametrize("reference,geometry", [("rhf", H2O), ("rohf", OH)])
def test_dlpno_no_sieve(reference, geometry):
    """Use a common SCF reference to isolate screening of the DLPNO integrals."""
    psi4.geometry(geometry)
    psi4.set_options({
        "reference": reference,
        "basis": "6-31g",
        "scf_type": "df",
        "df_basis_scf": "cc-pvdz-jkfit",
        "df_basis_cc": "cc-pvdz-ri",
        "freeze_core": True,
        "t_cut_do": 1.0e-2,
        "t_cut_do_pre": 1.0e-2,
        "t_cut_mkn": 1.0e-3,
        "t_cut_mkn_pre": 1.0e-3,
    })
    _, wfn = psi4.energy("scf", return_wfn=True)
    original = psi4.core.get_global_option("SCREENING")
    try:
        psi4.core.set_global_option("SCREENING", "CSAM")
        screened = psi4.energy("dlpno-ccsd", ref_wfn=wfn)
        psi4.core.set_global_option("SCREENING", "NONE")
        unscreened = psi4.energy("dlpno-ccsd", ref_wfn=wfn)
        assert unscreened == pytest.approx(screened, abs=1.0e-9)
    finally:
        psi4.core.set_global_option("SCREENING", original)


@pytest.mark.parametrize("prefix", ["", "dlpno__"])
def test_dlpno_retired_brueckner_option(prefix):
    with pytest.raises(psi4.ValidationError, match="Remove DLPNO_BRUECKNER_N_MICRO_ITER"):
        psi4.set_options({prefix + "dlpno_brueckner_n_micro_iter": 1})


@pytest.mark.parametrize("reference,charge_spin,last_h", [
    ("rhf", "0 1", "H 3.5 0.47 0.52"),
    ("rohf", "0 2", ""),
])
def test_lambda3_disk_ladders(reference, charge_spin, last_h, request):
    """Force the chi RAM cap to zero and verify actual ETN use and Lambda3 parity."""
    threads = psi4.get_num_threads()
    request.addfinalizer(lambda: psi4.set_num_threads(threads))
    psi4.set_num_threads(1)
    results = []
    for disk_mib in (0, 512):
        psi4.core.clean()
        psi4.core.clean_options()
        mol = psi4.geometry(f"""
        {charge_spin}
        H 0 0 -0.37
        H 0 0 0.37
        H 1.3 0 -0.37
        H 1.40 0.15 0.38
        H 3.35 0.3 -0.19
        {last_h}
        symmetry c1
        no_com
        no_reorient
        """)
        psi4.set_options(dict(reference=reference, basis="6-311g", scf_type="df", freeze_core=True,
                              df_basis_scf="cc-pvqz-jkfit", df_basis_cc="cc-pvqz-ri",
                              e_convergence=1.e-8, r_convergence=1.e-8, pno_convergence="normal",
                              dlpno_chi_ram_mib=0, dlpno_chi_disk_mib=disk_mib))
        energy, wfn = psi4.energy("dlpno-ccsdt(q)_l", molecule=mol, return_wfn=True)
        assert (wfn.variable("DLPNO LAMBDA3 DISK LADDERS") > 0) == bool(disk_mib)
        results.append((energy, wfn.variable("DLPNO CCSDT LAMBDA PSEUDOENERGY"),
                        wfn.variable("(Q)_L CORRECTION ENERGY")))
    assert results[0] == pytest.approx(results[1], abs=1.e-10, rel=0.)


def test_dlpno_pair_selection_defaults():
    """Keep the energy classifiers separate from the virtual occupation cutoffs."""
    psi4.core.clean_options()
    for key, expected in {
        "DLPNO_DIAGONAL_PAIR_DENSITY": True,
        "DLPNO_DELTA_PNO": True,
        "DLPNO_DELTA_PNO_TWO_STAGE": True,
        "DLPNO_SHARED_SPACES": True,
        "DLPNO_SOURCE_RHO": True,
        "T_CUT_MKN": 1.e-3,
        "T_CUT_MKN_DIAG": 1.e-4,
        "T_CUT_XOSV": 1.e-7,
        "T_CUT_TRIPLES_STRONG": 1.e-5,
        "T_CUT_QUADRUPLES_STRONG": 1.e-6,
    }.items():
        assert psi4.core.get_global_option(key) == expected


def test_dlpno_source_rho_complete_spaces():
    """Source and direct projections agree for complete virtual and occupied domains."""
    results = []
    try:
        for shared in (False, True):
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(H2O + "\nno_reorient\nno_com")
            psi4.set_options(dict(reference="rhf", basis="6-31g", scf_type="df", freeze_core=True,
                                  df_basis_scf="cc-pvqz-jkfit", df_basis_cc="cc-pvqz-ri", df_basis_mp2="cc-pvqz-ri",
                                  t_cut_pno=0., t_cut_pno_mp2=0., t_cut_pairs=0., t_cut_xosv=1.e-13,
                                  t_cut_do=0., t_cut_mkn=0., t_cut_do_pre=0., t_cut_mkn_pre=0.,
                                  min_tnos=32, min_qnos=32, dlpno_naf=False,
                                  dlpno_source_rho=shared, dlpno_shared_spaces=shared,
                                  dlpno_ccsdt_disk_ints=shared, e_convergence=1.e-9, r_convergence=1.e-9))
            energy = psi4.energy("dlpno-ccsdt(q)_l", molecule=mol)
            results.append((energy, psi4.variable("(Q)_L CORRECTION ENERGY")))
    finally:
        psi4.core.clean()
        psi4.core.clean_options()
    assert results[1] == pytest.approx(results[0], abs=1.e-8, rel=0.)


@pytest.mark.parametrize("reference,geometry", [("rhf", BH), ("rohf", OH)])
@pytest.mark.parametrize("method", ["dlpno-ccsd(t)_l", "dlpno-ccsdt(q)_l", "dlpno-ccsdtq"])
def test_dlpno_joint_naf(reference, geometry, method, tmp_path):
    """One switch for (T0), T3, (Q0) and T4. Check full-rank invariance and compressed disk replay."""
    psi4.core.clean_options()
    assert not psi4.core.get_global_option("DLPNO_NAF")
    assert psi4.core.get_global_option("T_CUT_NAF") == pytest.approx(1.e-6)
    original = psi4.core.get_output_file()
    output = tmp_path / "compressed.out"
    results = []
    try:
        for enabled, cutoff, disk in [(None, None, False), (True, 0., False),
                                      (True, None, False), (True, 1.e-6, True)]:
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(geometry + "\nno_reorient\nno_com")
            opts = dict(reference=reference, basis="3-21g", scf_type="df", freeze_core=True,
                        df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                        pno_convergence="tight", t_cut_mkn=1.e-4, t_cut_mkn_pre=0.1,
                        dlpno_ccsdt_disk_ints=disk, dlpno_ccsdtq_disk_ints=disk,
                        e_convergence=1.e-9, r_convergence=1.e-9)
            if enabled is not None:
                opts["dlpno_naf"] = enabled
            if cutoff is not None:
                opts["t_cut_naf"] = cutoff
            psi4.set_options(opts)
            if enabled and cutoff is None:
                psi4.core.set_output_file(str(output), False)
            total, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
            if enabled and cutoff is None:
                psi4.core.set_output_file(original, True)
            if method == "dlpno-ccsdt(q)_l":
                results.append((total, wfn.variable("(Q)_L CORRECTION ENERGY"),
                                wfn.variable("DLPNO CCSDT LAMBDA PSEUDOENERGY")))
            else:
                results.append((total,))
    finally:
        psi4.core.set_output_file(original, True)
        psi4.core.clean()
        psi4.core.clean_options()
    # Energy parity alone would also pass if a stage silently skipped compression.
    log = output.read_text()
    assert "Pair NAF Compression" in log
    stages = ["(T0) OV"]
    if method != "dlpno-ccsd(t)_l":
        stages.extend(["T3 joint", "(Q0) joint"])
    if method == "dlpno-ccsdtq":
        stages.append("T4 joint")
    for stage in stages:
        rows = next(line for line in log.splitlines() if f"{stage} NAF auxiliary rows:" in line)
        initial, retained = map(int, rows.split(":")[-1].split("->"))
        assert 0 < retained < initial
    assert results[1] == pytest.approx(results[0], abs=1.e-9, rel=0.)
    assert results[3] == pytest.approx(results[2], abs=1.e-9, rel=0.)
    assert results[2] == pytest.approx(results[0], abs=1.e-5, rel=0.)


@pytest.mark.parametrize("tier,mkn,diag,pre", [
    ("loose", 1.e-3, 1.e-3, 1.e-1),
    ("normal", 1.e-3, 1.e-4, 1.e-1),
    ("tight", 1.e-4, 1.e-6, 1.e-1),
    ("very_tight", 1.e-4, 1.e-6, 1.e-2),
    ("glacier", 1.e-5, 1.e-5, 1.e-3),
])
def test_dlpno_mkn_presets(tier, mkn, diag, pre, tmp_path):
    """Check the effective fitting cutoffs and keep the coarse screen independent of enrichment."""
    original = psi4.core.get_output_file()
    output = tmp_path / "mkn.out"
    try:
        psi4.core.clean_options()
        psi4.core.set_output_file(str(output), False)
        mol = psi4.geometry(BH)
        psi4.set_options(dict(reference="rhf", basis="3-21g", scf_type="df", freeze_core=True,
                              df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                              pno_convergence=tier))
        psi4.energy("dlpno-ccsd", molecule=mol)
    finally:
        psi4.core.set_output_file(original, True)
        psi4.core.clean()
        psi4.core.clean_options()
    log = output.read_text()
    for key, value in [("T_CUT_MKN", mkn), ("T_CUT_MKN_DIAG", diag), ("T_CUT_MKN_PRE", pre)]:
        row = next(line for line in log.splitlines() if line.split()[:2] == [key, "="])
        assert float(row.split()[2]) == value
    assert log.count("Diagonal RI (") == (2 if diag < mkn else 0)


@pytest.mark.parametrize("reference,geometry", [("rhf", H2O), ("rohf", H2O.replace("0 1", "1 2"))])
def test_dlpno_diagonal_ri_lambda(reference, geometry, tmp_path):
    """Separate Q_ii from Q_ij and replay both right and left amplitudes from disk."""
    psi4.core.clean_options()
    original = psi4.core.get_output_file()
    output = tmp_path / "diagonal-ri.out"
    results = []
    try:
        for cutoff, disk in [(-1., False), (0.1, False), (None, False), (1.e-4, True)]:
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(geometry + "\nno_com\nno_reorient")
            opts = dict(reference=reference, basis="3-21g", scf_type="df", freeze_core=True,
                        df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                        pno_convergence="normal", t_cut_mkn=0.1, t_cut_mkn_pre=0.1,
                        write_qia_pno=disk, write_qab_pno=disk, e_convergence=1.e-9, r_convergence=1.e-9)
            if cutoff is not None:
                opts["t_cut_mkn_diag"] = cutoff
            psi4.set_options(opts)
            if disk:
                psi4.core.set_output_file(str(output), False)
            total, wfn = psi4.energy("dlpno-ccsd(t)_l", molecule=mol, return_wfn=True)
            right = wfn.variable("CCSD(T) TOTAL ENERGY")
            results.append((wfn.variable("CCSD TOTAL ENERGY"), right, total - right))
    finally:
        psi4.core.set_output_file(original, True)
        psi4.core.clean()
        psi4.core.clean_options()
    log = output.read_text()
    assert log.count("Diagonal RI (refined") == log.count("Diagonal RI (final") == 1
    assert results[0] == pytest.approx(results[1], abs=1.e-9, rel=0.)
    assert results[2] == pytest.approx(results[3], abs=1.e-9, rel=0.)
    assert abs(results[0][0] - results[2][0]) > 1.e-9


def test_dlpno_mp2_minimum_rank_threads():
    """Three water pairs have rank 3 but keep 5 PNOs. Rebuild the SCF reference for each thread count."""
    old_threads = psi4.get_num_threads()
    energies = []
    try:
        for threads in (1, 2):
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.set_num_threads(threads)
            mol = psi4.geometry(H2O + "\nno_com\nno_reorient")
            psi4.set_options(dict(reference="rhf", basis="3-21g", scf_type="df", freeze_core=True,
                                  df_basis_scf="cc-pvdz-jkfit", df_basis_mp2="cc-pvdz-ri",
                                  pno_convergence="tight", min_pnos=5, e_convergence=1.e-9, r_convergence=1.e-9))
            energies.append(psi4.energy("dlpno-mp2", molecule=mol))
    finally:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(old_threads)
    # Check the low-Fock-energy completion even if both SCF runs happen to be identical.
    assert energies[0] == pytest.approx(-75.705892162760, abs=1.e-10, rel=0.)
    assert energies[1] == pytest.approx(energies[0], abs=1.e-11, rel=0.)


@pytest.mark.parametrize("reference,geometry", [("rhf", H2O), ("rohf", H2O.replace("0 1", "1 2"))])
def test_dlpno_semidirect_mp2_parent(reference, geometry, tmp_path):
    """Replay the same Lambda calculation after forcing empty crude domains and streamed parent records."""
    original = psi4.core.get_output_file()
    output = tmp_path / "semidirect.out"
    energies = []
    try:
        for direct in (False, True):
            psi4.core.clean()
            psi4.core.clean_options()
            mol = psi4.geometry(geometry + "\nno_com\nno_reorient")
            psi4.set_options(dict(reference=reference, basis="3-21g", scf_type="df", freeze_core=True,
                                  df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri",
                                  df_basis_mp2="cc-pvdz-ri", pno_convergence="tight", t_cut_mkn_pre=2.,
                                  low_memory_overlap=direct, write_mp2_parent=direct,
                                  e_convergence=1.e-9, r_convergence=1.e-9))
            if direct:
                psi4.core.set_output_file(str(output), False)
            total, wfn = psi4.energy("dlpno-ccsd(t)_l", molecule=mol, return_wfn=True)
            energies.append((wfn.variable("CCSD TOTAL ENERGY"), wfn.variable("CCSD(T) TOTAL ENERGY"), total))
    finally:
        psi4.core.set_output_file(original, True)
        psi4.core.clean()
        psi4.core.clean_options()
    log = output.read_text()
    assert "empty Mulliken screen" in log
    assert "MP2 parent records: Tensor I/O" in log
    assert "LMP2 overlaps: semi-direct" in log
    if reference == "rhf":
        assert "Lambda-PNO-LMP2 Memory Estimate" in log
        assert log.count("LMP2 overlaps: semi-direct") == 2
    assert energies[0] == pytest.approx(energies[1], abs=1.e-9, rel=0.)


@pytest.mark.parametrize("reference,charge_spin,second_h,mp2_source,r2_source,ccsd,total", [
    ("rhf", "0 1", "H -.241 .925 0", 5.8334197539e-4, 6.8605406245e-4, -151.445305119727, -151.447974081423),
    ("rohf", "0 2", "", 6.3642990770e-4, 1.0291400747e-3, -150.792029436413, -150.793869660621),
])
def test_dlpno_screened_lmp2_disk_lambda(reference, charge_spin, second_h, mp2_source, r2_source, ccsd, total, tmp_path):
    """Compare streamed (T)Lambda against the ordered-pair, in-core results from 951a92e."""
    geometry = f"""
    {charge_spin}
    O 0 0 0
    H .956 0 0
    {second_h}
    O 2.88 0 0
    H 3.171 -.489 .769
    H 3.171 -.489 -.769
    symmetry c1
    no_reorient
    no_com
    """
    original = psi4.core.get_output_file()
    old_threads = psi4.get_num_threads()
    output = tmp_path / "lmp2_disk.out"
    try:
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(2)
        psi4.core.set_output_file(str(output), False)
        mol = psi4.geometry(geometry)
        psi4.set_options(dict(reference=reference, basis="3-21g", scf_type="df", freeze_core=True,
                              df_basis_scf="cc-pvdz-jkfit", df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri",
                              pno_convergence="normal", t_cut_pairs_mp2=0.003, t_cut_pairs=0.004, t_cut_pre=0.,
                              f_cut=1.e-8, low_memory_overlap=True, write_mp2_parent=True, write_mp2_diis=True,
                              e_convergence=1.e-9, r_convergence=1.e-9))
        energy, wfn = psi4.energy("dlpno-ccsd(t)_l", molecule=mol, return_wfn=True)
        assert wfn.variable("CCSD TOTAL ENERGY") == pytest.approx(ccsd, abs=1.e-8, rel=0.)
        assert energy == pytest.approx(total, abs=1.e-8, rel=0.)
    finally:
        psi4.core.set_output_file(original, True)
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_num_threads(old_threads)
    log = output.read_text()
    assert log.count("LMP2 DIIS: disk") == (2 if reference == "rhf" else 1)
    assert "MP2 parent records: Tensor I/O" in log
    checks = [("Frozen SC-LMP2 source norm", mp2_source),
              ("Frozen dipole + SC-MP2 R2 source norm", r2_source)]
    if reference == "rhf":
        checks.append(("Fixed-domain SC-LMP2 source derivative", -1.100030679e-3))
    for label, expected in checks:
        value = next(float(line.split()[-1]) for line in log.splitlines() if label in line)
        assert value == pytest.approx(expected, abs=1.e-9, rel=0.)
