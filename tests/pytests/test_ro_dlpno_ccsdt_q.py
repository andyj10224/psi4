import pytest
from addons import using
import psi4
from utils import compare_values

pytestmark = [pytest.mark.psi, pytest.mark.api, *using("einsums")]

ZERO_CUTOFFS = {
    "e_convergence": 1e-12,
    "d_convergence": 1e-12,
    "r_convergence": 1e-10,
    "t_cut_pno": 0.0,
    "t_cut_pno_mp2": 0.0,
    "t_cut_pairs": 0.0,
    "t_cut_pairs_mp2": 0.0,
    "t_cut_do": 0.0,
    "t_cut_do_pre": 0.0,
    "t_cut_do_ij": 0.0,
    "t_cut_mkn": 0.0,
    "t_cut_tno": 0.0,
    "t_cut_tno_pre": 0.0,
    "t_cut_tno_full": 0.0,
    "t_cut_triples_weak": 0.0,
    "t_cut_do_triples": 0.0,
    "t_cut_do_triples_pre": 0.0,
    "t_cut_mkn_triples": 0.0,
    "t_cut_mkn_triples_pre": 0.0,
    "f_cut_t": 0.0,
    "t_cut_iter": 0.0,
    "t_cut_pre": 0.0,
    "t_cut_clmo": 0.0,
    "t_cut_qno": 0.0,
    "t_cut_qno_pre": 0.0,
    "t_cut_qno_full": 0.0,
    "t_cut_qno_strong": 0.0,
    "t_cut_qno_weak": 0.0,
    "t_cut_quads_weak": 0.0,
    "t_cut_do_quads": 0.0,
    "t_cut_do_quads_pre": 0.0,
    "t_cut_mkn_quads": 0.0,
    "t_cut_mkn_quads_pre": 0.0,
    "f_cut_q": 0.0,
    "t_cut_iter_q": 0.0,
}

SPIN_CASES = ("AAAA", "AAAB", "AABB", "BBBA", "BBBB")


@pytest.mark.parametrize("method", ["dlpno-ccsdt(q0)", "dlpno-ccsdt(q)", "dlpno-bccdt(q0)", "dlpno-bccdt(q)"])
def test_ro_dlpno_ccsdt_q_matches_rhf_closed_shell(method):
    """ROHF DLPNO-CCSDT(Q)/(Q0) and BCCDT(Q)/(Q0) must reproduce RHF on a closed-shell singlet."""
    mol_str = """
    0 1
    B 0.0 0.0 0.0
    H 0.0 0.0 1.232
    symmetry c1
    """
    opts = dict(
        ZERO_CUTOFFS,
        basis="6-31g",
        df_basis_mp2="cc-pvtz-ri",
        df_basis_cc="cc-pvtz-ri",
        scf_type="pk",
        freeze_core=True,
        brueckner_orbs_r_convergence=1e-8,
    )
    q_var = "(Q0) CORRECTION ENERGY" if "q0" in method else "(Q) CORRECTION ENERGY"

    results = {}
    for ref in ("rhf", "rohf"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(opts, reference=ref))
        e_tot = psi4.energy(method)
        results[ref] = (e_tot, psi4.variable(q_var))

    assert compare_values(results["rhf"][0], results["rohf"][0], 10, f"BH {method} total energy RHF vs ROHF")
    assert compare_values(results["rhf"][1], results["rohf"][1], 11, f"BH {method} (Q) correction RHF vs ROHF")


def test_ro_dlpno_ccsdt_q_matches_rhf_normal_tier():
    """Shared-domain ROHF DLPNO-CCSDT(Q) reproduces RHF DLPNO-CCSDT(Q) at normal PNO convergence."""
    mol_str = """
    0 1
    O 0.0  0.000  0.000
    H 0.0  0.757  0.586
    H 0.0 -0.757  0.586
    symmetry c1
    """
    opts = {
        "basis": "6-31g",
        "df_basis_mp2": "cc-pvdz-ri",
        "df_basis_cc": "cc-pvdz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "normal",
        "e_convergence": 1e-10,
        "r_convergence": 1e-8,
    }
    res = {}
    for ref in ("rhf", "rohf"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(mol_str)
        psi4.set_options(dict(opts, reference=ref))
        res[ref] = (psi4.energy("dlpno-ccsdt(q)"), psi4.variable("(Q) CORRECTION ENERGY"))

    assert compare_values(res["rhf"][0], res["rohf"][0], 8, "H2O/6-31g normal total RHF vs ROHF")
    assert compare_values(res["rhf"][1], res["rohf"][1], 9, "H2O/6-31g normal (Q) RHF vs ROHF")


@pytest.mark.parametrize(
    "label, mol_str, freeze_core, ref_q_corr",
    [
        # Validated against independent spin-orbital / spin-integrated DF CCSDT(Q) oracles to < 6e-14 Eh.
        ("N quartet (3 SOMOs)", "0 4\nN 0 0 0\nsymmetry c1", True, -0.000005160265),
        ("C quintet (4 SOMOs)", "0 5\nC 0 0 0\nsymmetry c1", False, -0.000001263859),
        ("OH doublet (4 spins)", "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1", True, -0.000207723211),
        ("CH2 triplet (2 SOMOs)", "0 3\nC 0 0 0\nH 0 0.99 0.43\nH 0 -0.99 0.43\nsymmetry c1", True, -0.000056716777),
        ("F doublet (all 5 spins)", "0 2\nF 0 0 0\nsymmetry c1", False, -0.000061874435),
    ],
)
def test_ro_dlpno_ccsdt_q_exact_df_spin_states(label, mol_str, freeze_core, ref_q_corr):
    """Exact-DF zero-cutoff ROHF DLPNO-CCSDT(Q) across doublet, triplet, quartet, and quintet states."""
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
    e_tot = psi4.energy("dlpno-ccsdt(q)")
    e_q = psi4.variable("(Q) CORRECTION ENERGY")
    spin_sum = sum(psi4.variable(f"{sp} (Q) CORRECTION ENERGY") for sp in SPIN_CASES)

    assert compare_values(ref_q_corr, e_q, 9, f"{label} exact-DF (Q) correction")
    assert compare_values(e_q, spin_sum, 11, f"{label} spin-case sum == (Q)")
    assert compare_values(
        psi4.variable("CCSDT TOTAL ENERGY") + e_q, e_tot, 11, f"{label} CCSDT + (Q) == CCSDT(Q)"
    )


def test_ro_dlpno_bccdt_q_open_shell():
    """Open-shell ROHF DLPNO-BCCDT(Q) reproduces exact non-Brillouin spin-orbital (Q) including E_Fov."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 4\nN 0 0 0\nsymmetry c1")
    psi4.set_options(
        dict(
            ZERO_CUTOFFS,
            basis="6-31g",
            df_basis_mp2="cc-pvtz-ri",
            df_basis_cc="cc-pvtz-ri",
            reference="rohf",
            scf_type="pk",
            freeze_core=True,
            brueckner_orbs_r_convergence=1e-8,
        )
    )
    e_tot = psi4.energy("dlpno-bccdt(q)")
    e_q = psi4.variable("(Q) CORRECTION ENERGY")

    assert compare_values(-0.000005707386, e_q, 9, "N quartet exact-DF BCCDT(Q) (Q) correction")
    assert compare_values(e_tot, psi4.variable("BCCDT(Q) TOTAL ENERGY"), 12, "BCCDT(Q) TOTAL ENERGY variable")
    assert compare_values(e_tot, psi4.variable("DLPNO-BCCDT(Q) TOTAL ENERGY"), 12, "DLPNO-BCCDT(Q) TOTAL ENERGY variable")


def test_ro_dlpno_ccsdt_q_disk_intermediates():
    """Disk-backed iterative-(Q) intermediates reproduce in-core RO-DLPNO-CCSDT(Q) energy."""
    oh = "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1"
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(oh)
    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "reference": "rohf",
            "scf_type": "df",
            "freeze_core": True,
            "pno_convergence": "normal",
            "write_quadruples_intermediates": True,
            "e_convergence": 1e-10,
            "r_convergence": 1e-8,
        }
    )
    e_disk = psi4.energy("dlpno-ccsdt(q)")
    assert compare_values(-75.559648961450, e_disk, 10, "OH/cc-pVDZ in-core vs disk-backed RO-DLPNO-CCSDT(Q)")


def test_ro_dlpno_ccsdt_q_openmp_determinism():
    """Single-thread and multi-thread OpenMP RO-DLPNO-CCSDT(Q) energies must agree."""
    ch2 = "0 3\nC 0 0 0\nH 0 0.99 0.43\nH 0 -0.99 0.43\nsymmetry c1"
    orig_threads = psi4.get_num_threads()
    e_threads = {}
    try:
        for nthr in (1, 2):
            psi4.set_num_threads(nthr)
            psi4.core.clean()
            psi4.core.clean_options()
            psi4.geometry(ch2)
            psi4.set_options(
                {
                    "basis": "cc-pvdz",
                    "reference": "rohf",
                    "scf_type": "df",
                    "freeze_core": True,
                    "pno_convergence": "normal",
                    "e_convergence": 1e-10,
                    "r_convergence": 1e-8,
                }
            )
            e_threads[nthr] = psi4.energy("dlpno-ccsdt(q)")
    finally:
        psi4.set_num_threads(orig_threads)
    assert compare_values(e_threads[1], e_threads[2], 10, "CH2/cc-pVDZ 1 vs 2 threads RO-DLPNO-CCSDT(Q)")


@pytest.mark.parametrize(
    "tier, expected_tot, expected_q",
    [
        ("loose", -75.559642142406, -0.000248486545),
        ("normal", -75.559648961450, -0.000248392337),
        ("tight", -75.559648961450, -0.000248392337),
    ],
)
def test_ro_dlpno_ccsdt_q_pno_convergence_tiers(tier, expected_tot, expected_q):
    """Verify loose -> normal -> tight PNO_CONVERGENCE tiers on OH/cc-pVDZ."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1")
    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "reference": "rohf",
            "scf_type": "df",
            "freeze_core": True,
            "pno_convergence": tier,
            "e_convergence": 1e-10,
            "r_convergence": 1e-8,
        }
    )
    e_tot = psi4.energy("dlpno-ccsdt(q)")
    e_q = psi4.variable("(Q) CORRECTION ENERGY")
    spin_sum = sum(psi4.variable(f"{sp} (Q) CORRECTION ENERGY") for sp in SPIN_CASES)
    assert compare_values(expected_tot, e_tot, 10, f"OH/cc-pVDZ {tier} total")
    assert compare_values(expected_q, e_q, 10, f"OH/cc-pVDZ {tier} (Q)")
    assert compare_values(e_q, spin_sum, 11, f"OH/cc-pVDZ {tier} spin sum")
    assert e_q < 0.0


@pytest.mark.parametrize("method", ["dlpno-bccdt(q0)", "dlpno-bccdt(q)"])
def test_ro_dlpno_bccdt_q_oh_normal_tier(method):
    """Verify open-shell RO-DLPNO-BCCDT(Q0) and BCCDT(Q) on OH/cc-pVDZ."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1")
    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "reference": "rohf",
            "scf_type": "df",
            "freeze_core": True,
            "pno_convergence": "normal",
            "e_convergence": 1e-10,
            "r_convergence": 1e-8,
        }
    )
    e_tot = psi4.energy(method)
    lbl = "BCCDT(Q0)" if "q0" in method else "BCCDT(Q)"
    assert compare_values(e_tot, psi4.variable(f"{lbl} TOTAL ENERGY"), 12, f"OH/cc-pVDZ {lbl} total")


@pytest.mark.parametrize("method", ["dlpno-ccsdt(q)", "dlpno-bccdt(q)", "dlpno-ccsdtq", "dlpno-bccdtq"])
def test_qro_dlpno_ccsdt_q(method):
    """The UHF energy is retained for provenance when correlation starts from frozen-core QROs."""
    mol = psi4.geometry("0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1")
    psi4.set_options(dict(ZERO_CUTOFFS, basis="6-31g", reference="uhf", freeze_core=True,
                          scf_type="direct", e_convergence=1.e-10, r_convergence=1.e-8,
                          brueckner_orbs_r_convergence=1.e-7))
    e_uhf, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    energy, wfn = psi4.energy(method, molecule=mol, ref_wfn=ref, return_wfn=True)
    assert wfn.variable("SCF TOTAL ENERGY") == pytest.approx(e_uhf, abs=1.e-10)
    assert wfn.variable("QRO ORTHONORMALITY ERROR") < 1.e-9
    assert abs(wfn.variable("QRO REFERENCE ENERGY") - e_uhf) > 1.e-5
    full = method.endswith("tq")
    if method.startswith("dlpno-b"):
        assert wfn.variable("BRUECKNER REFERENCE RANK") == (4 if full else 3)
        assert wfn.variable("BRUECKNER ORBITAL RESIDUAL MAX") < 1.e-7
        assert wfn.variable(method[6:].upper() + " TOTAL ENERGY") == pytest.approx(energy, abs=1.e-10)
    else:
        assert wfn.variable("CURRENT REFERENCE ENERGY") == pytest.approx(wfn.variable("QRO REFERENCE ENERGY"), abs=1.e-10)
    correction = wfn.variable("Q CORRECTION ENERGY" if full else "(Q) CORRECTION ENERGY")
    assert energy == pytest.approx(wfn.variable("CCSDT TOTAL ENERGY") + correction, abs=1.e-10)


@pytest.mark.parametrize("reference,geom", [
    ("rhf", "0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\nsymmetry c1"),
    ("rohf", "0 2\nO 0 0 0\nH 0 0 0.97\nsymmetry c1"),
])
@pytest.mark.parametrize("suffix", ["(q)", "(q)_l", "q"])
def test_ro_dlpno_ccsdt_q_schur(reference, geom, suffix):
    """Weak pairs and both PNO spaces survive through perturbative and iterative quadruples."""
    mol = psi4.geometry(geom)
    psi4.set_options(dict(ZERO_CUTOFFS, basis="6-31g", reference=reference, freeze_core=True, scf_type="direct",
                          dlpno_schur=True, t_cut_pairs=8.e-3, t_cut_pno=3.e-4, min_pnos=2,
                          t_cut_trace=0., t_cut_energy=0.))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    results = []
    for disk in (False, True):
        psi4.set_options(dict(low_memory_overlap=disk, write_qia_pno=disk, write_qab_pno=disk,
                              write_triples_intermediates=disk, write_triples_amplitudes=disk, dlpno_ccsdt_disk_ints=disk,
                              write_quadruples_intermediates=disk, dlpno_ccsdtq_disk_ints=disk))
        energy, wfn = psi4.energy("dlpno-ccsdt" + suffix, molecule=mol, ref_wfn=ref, return_wfn=True)
        weak = wfn.variable("DLPNO LMP2 WEAK PAIR ENERGY")
        correction = wfn.variable(f"{suffix.upper()} CORRECTION ENERGY")
        assert abs(weak) > 1.e-6
        assert abs(correction) > 1.e-8
        results.append((energy, weak, correction))
    assert results[0] == pytest.approx(results[1], abs=1.e-10, rel=0.0)


@pytest.mark.parametrize("method,reference,geometry,expected", [
    ("ccsdt(q)_l", "rhf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5", -0.000458482962381),
    ("ccsdt(q)_l", "rohf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5", -0.000458482962381),
    ("ccsdt(q)_l", "rohf", "0 2\nO\nH 1 0.97", -0.000206769794806),
    ("ccsdt(q)_l", "rohf", "0 3\nN\nH 1 1.03", -0.000084853679463),
    ("bccdt(q)_l", "rhf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5", -0.000466966822862),
    ("bccdt(q)_l", "rohf", "0 2\nO\nH 1 0.97", -0.000211493000535),
])
def test_dlpno_q_lambda(method, reference, geometry, expected):
    """Matthews (2014), Eq. 3.61, independently contracted with PySCF determinant operators."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    brueckner = method.startswith("b")
    psi4.set_options(dict(ZERO_CUTOFFS, reference=reference, basis="6-31g", scf_type="direct", freeze_core=True,
                          df_basis_cc="cc-pvdz-ri", df_basis_mp2="cc-pvdz-ri", dlpno_maxiter=100,
                          brueckner_orbs_r_convergence=1.e-7, dlpno_ccsdt_disk_ints=brueckner,
                          write_quadruples_intermediates=brueckner))
    energy, wfn = psi4.energy("dlpno-" + method, molecule=mol, return_wfn=True)
    correction = wfn.variable("(Q)_L CORRECTION ENERGY")
    assert correction == pytest.approx(expected, abs=1.e-10)
    assert energy == pytest.approx(wfn.variable("CCSDT TOTAL ENERGY") + correction, abs=1.e-12)
    assert energy == pytest.approx(wfn.variable(method.upper() + " TOTAL ENERGY"), abs=1.e-12)
    assert not wfn.has_variable("(Q) CORRECTION ENERGY")
    for rank in (1, 2, 3):
        assert wfn.variable(f"DLPNO LAMBDA{rank} MAX RMS") < 1.e-10
    if brueckner:
        assert wfn.variable("BRUECKNER ORBITAL RESIDUAL MAX") < 1.e-7
    if reference == "rohf":
        spin_sum = sum(wfn.variable(f"{spin} (Q)_L CORRECTION ENERGY") for spin in SPIN_CASES)
        assert spin_sum == pytest.approx(correction, abs=1.e-12)


@pytest.mark.parametrize("reference,geometry", [
    ("rhf", "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5"),
    ("rohf", "0 3\nC 0 0 0\nH 0 0.99 0.42\nH 0 -0.99 0.42"),
])
def test_lambda_triples_microiterations_and_incore_diis(reference, geometry, tmp_path):
    """DLPNO_TRIPLES_MICROITERATIONS accelerates Lambda-CCSDT without changing converged energies."""
    import re
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    out_file = tmp_path / f"lambda_micro_{reference}.out"
    orig_out = psi4.core.get_output_file()
    energies = {}
    outer_iters = {}
    for micro in (1, 3):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_options(dict(
            ZERO_CUTOFFS,
            reference=reference,
            basis="6-31g",
            scf_type="df",
            freeze_core=True,
            e_convergence=1.0e-10,
            r_convergence=1.0e-9,
            dlpno_triples_microiterations=micro,
        ))
        try:
            psi4.core.set_output_file(str(out_file), False)
            energies[micro] = psi4.energy("dlpno-ccsdt(q)_l", molecule=mol)
        finally:
            psi4.core.set_output_file(orig_out, True)
        txt = out_file.read_text()
        assert "in-core DIIS" in txt
        pattern = r"@RO-Lambda-CCSDT\s+\d+:" if reference == "rohf" else r"@Lambda-CCSDT\s+\d+:"
        outer_iters[micro] = len(re.findall(pattern, txt))
    assert energies[3] == pytest.approx(energies[1], abs=1.0e-9)
    assert outer_iters[3] < outer_iters[1]
