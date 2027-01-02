"""Mixed PAO/TNO correction at fixed screening, doubles and fitting domains."""

import psi4
import pytest

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.dlpno]


OH = "0 2\nO\nH 1 0.97"
WATER = "0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5"


@pytest.fixture
def tno_run(reference, geometry):
    # The stored TNO corrections were evaluated in unweighted Boys orbitals.
    # Diffuse functions leave a nonempty discarded space at the production cutoff.
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    psi4.set_options(dict(reference=reference, basis="aug-cc-pvdz", scf_type="direct", freeze_core=True,
                          e_convergence=1.e-10, r_convergence=1.e-9, d_convergence=1.e-10,
                          dlpno_local_orbitals="boys", dlpno_local_fock_weight=0.0, local_ah_max_subspace=20,
                          t_cut_tno_strong_scale=1.0, t_cut_tno_weak_scale=1.0,
                          brueckner_orbs_r_convergence=1.e-7, brueckner_maxiter=80,
                          t_cut_do=0.0, t_cut_mkn=0.0, t_cut_pno=0.0, t_cut_pno_mp2=0.0,
                          dlpno_naf=False, t_cut_pairs=0.0, t_cut_tno_pre=0.0, t_cut_iter=0.0))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)

    def run(method, cutoff, correction):
        psi4.set_options(dict(t_cut_tno=cutoff, dlpno_tno_correction=correction))
        return psi4.energy(method, ref_wfn=ref, molecule=mol, return_wfn=True)

    return run


@pytest.mark.parametrize("method,reference,geometry,expected", [
    ("dlpno-ccsd(t)", "rhf", WATER, -1.04382973e-6),
    ("dlpno-ccsd(t)", "rohf", WATER, -1.04382973e-6),
    ("dlpno-ccsd(t)", "rohf", OH, -1.43792118e-7),
    ("dlpno-bccd(t)", "rhf", WATER, -1.00104487e-6),
    ("dlpno-bccd(t)", "rohf", OH, -1.35059866e-7),
])
def test_coulomb_tno(method, reference, expected, tno_run):
    run = tno_run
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


@pytest.mark.parametrize("reference,geometry", [("rhf", WATER)])
@pytest.mark.parametrize("method,lambda1,expected", [
    ("dlpno-ccsd(at)", True, -1.01251296e-6),
    ("dlpno-bccd(at)", True, -9.72763573e-7),
    ("dlpno-bccd(t)_l", False, -9.82411991e-7),
])
def test_asymmetric_tno(method, lambda1, expected, tno_run):
    psi4.set_options(dict(dlpno_brueckner_lambda1=lambda1, low_memory_overlap=not lambda1))
    right = "DLPNO TNO TRUNCATION ERROR"
    left = "DLPNO ASYMMETRIC TNO TRUNCATION ERROR"
    if method == "dlpno-ccsd(at)":
        _, full = tno_run(method, 0.0, True)
        assert full.variable(left) == full.variable(right) == 0.0

    bare, w0 = tno_run(method, 1.e-7, False)
    corrected, w = tno_run(method, 1.e-7, True)
    assert w.variable(left) == pytest.approx(expected, abs=1.e-10)
    assert corrected - bare == pytest.approx(w.variable(left), abs=1.e-10)
    for label, key in [("CCSD(T) TOTAL ENERGY", right), ("(T) CORRECTION ENERGY", right),
                       ("A-(T) CORRECTION ENERGY", left), ("CCSD(AT) TOTAL ENERGY", left)]:
        assert w.variable(label) - w0.variable(label) == pytest.approx(w.variable(key), abs=1.e-10)
    if "bccd" in method:
        assert w.variable("BCCD(AT) TOTAL ENERGY") == pytest.approx(corrected, abs=1.e-10)
        assert w.variable("DLPNO-BCCD(T)_L TOTAL ENERGY") == pytest.approx(corrected, abs=1.e-10)
        assert w.variable("MP2 SINGLES ENERGY") == pytest.approx(-0.0015824769, abs=1.e-8)


@pytest.mark.parametrize("method,geometry,lambda1,ordinary,asymmetric", [
    ("dlpno-ccsd(at)", WATER, True, -0.000992902179, -0.001007100381),
    ("dlpno-ccsd(t)_l", OH, True, -0.000549439584, -0.000573215362),
    ("dlpno-ccsd(at)", "0 3\nN\nH 1 1.03", True, -0.000427602701, -0.000427503686),
    ("dlpno-bccd(t)_l", OH, True, -0.000635829482, -0.000649865563),
    ("dlpno-bccd(at)", OH, False, -0.000635829482, -0.000636152640),
])
def test_ro_lambda(method, geometry, lambda1, ordinary, asymmetric):
    # Full-space PySCF UCCSD/Lambda at the same determinant, Fock blocks
    # and DF integrals. The Lambda2-only value is a regression reference.
    mol = psi4.geometry(geometry + "\nsymmetry c1")
    disk = method == "dlpno-ccsd(t)_l"
    psi4.set_options(dict(reference="rohf", basis="6-31g", scf_type="direct", freeze_core=True,
                          e_convergence=1.e-11, r_convergence=1.e-10, d_convergence=1.e-10,
                          dlpno_brueckner_lambda1=lambda1, brueckner_orbs_r_convergence=1.e-7,
                          brueckner_maxiter=80, dlpno_maxiter=125, dlpno_schur=False,
                          low_memory_overlap=disk, write_qia_pno=disk, write_qab_pno=disk,
                          write_triples_intermediates=disk, write_triples_amplitudes=disk,
                          t_cut_do=0., t_cut_mkn=0., t_cut_pno=0., t_cut_pno_mp2=0., t_cut_pairs=0., dlpno_naf=False,
                          t_cut_pairs_mp2=0., t_cut_pre=0., t_cut_do_ij=0., t_cut_tno=0.,
                          t_cut_tno_pre=0., t_cut_iter=0.))
    energy, w = psi4.energy(method, molecule=mol, return_wfn=True)
    assert w.variable("DLPNO LAMBDA1 MAX RMS") < 1.e-10
    assert w.variable("DLPNO LAMBDA2 MAX RMS") < 1.e-10
    assert w.variable("(T) CORRECTION ENERGY") == pytest.approx(ordinary, abs=1.e-9)
    assert w.variable("A-(T) CORRECTION ENERGY") == pytest.approx(asymmetric, abs=1.e-9)
    assert energy - w.variable("CCSD TOTAL ENERGY") == pytest.approx(asymmetric, abs=1.e-9)
    if "bccd" in method:
        assert w.variable("BCCD(T)_L TOTAL ENERGY") == pytest.approx(energy, abs=1.e-10)
        assert w.variable("BCCD(T) TOTAL ENERGY") - energy == pytest.approx(ordinary - asymmetric, abs=1.e-9)


@pytest.mark.parametrize("reference,geometry", [("rohf", OH)])
def test_ro_asymmetric_tno(tno_run):
    bare, _ = tno_run("dlpno-ccsd(at)", 1.e-7, False)
    energy, w = tno_run("dlpno-ccsd(at)", 1.e-7, True)
    delta = w.variable("DLPNO ASYMMETRIC TNO TRUNCATION ERROR")
    assert delta == pytest.approx(-1.39247241e-7, abs=1.e-10)
    assert energy - bare == pytest.approx(delta, abs=1.e-10)


@pytest.mark.parametrize("reference,geometry", [("rhf", WATER), ("rohf", OH)])
def test_iterative_triples_moment_storage(reference, geometry, tno_run):
    """Keep the raw iterate fixed in memory while moving just the energy and residual moments."""
    results = []
    for disk in (False, True):
        psi4.set_options(dict(dlpno_toggle_memory=False, write_triples_intermediates=disk,
                              write_triples_amplitudes=False, t0_approximation=False))
        _, wfn = tno_run("dlpno-ccsd(at)", 1.e-8, False)
        results.append((wfn.variable("(T) CORRECTION ENERGY"), wfn.variable("A-(T) CORRECTION ENERGY")))
    assert results[0] == pytest.approx(results[1], abs=1.e-11, rel=0.0)


@pytest.mark.parametrize("reference,geometry,triples,delta", [
    ("rhf", WATER, -0.00336995708592, -1.94583076207e-4),
    ("rohf", OH, -0.00245890774151, -6.68049226840e-5),
])
def test_tno_pair_span_disk(reference, geometry, triples, delta, tno_run):
    # Keep the small occupation-selected pair spaces fixed. Enrichment
    # would restore most of the discarded TNO space in this test.
    psi4.set_options(dict(t_cut_pno=3.e-4, t_cut_energy=0.0, t_cut_trace=0.0, min_pnos=2, min_tnos=2,
                          dlpno_delta_pno=False, dlpno_schur=False, dlpno_fock_diagonal_singles="none",
                          t_cut_tno_tail_scale=10.0,
                          dlpno_toggle_memory=False, write_triples_intermediates=True, write_triples_amplitudes=True))
    _, w = tno_run("dlpno-ccsd(t)", 1.e-8, True)
    assert w.variable("(T) CORRECTION ENERGY") == pytest.approx(triples, abs=1.e-9)
    assert w.variable("DLPNO TNO TRUNCATION ERROR") == pytest.approx(delta, abs=1.e-10)


dimers = pytest.mark.parametrize("reference,first_monomer", [
    ("rhf", "0 1\nO 0 0 0\nH 0.96 0 0\nH -0.242 0.93 0"),
    ("rohf", "0 2\nO 0 0 0\nH -0.242 0.93 0"),
], ids=["water-water", "oh-water"])


@dimers
def test_ccsd_storage(reference, first_monomer, tmp_path):
    """Compare the same strong and weak pairs with stored and semi-direct overlaps."""
    mol = psi4.geometry(first_monomer + """
        O  2.90  0.20  0.00
        H  3.25  0.30  0.90
        H  3.24  0.90 -0.55
        symmetry c1
    """)
    psi4.set_options(dict(basis="6-31g", reference=reference, freeze_core=True, scf_type="df",
                          t_cut_pairs_mp2=2.e-5, t_cut_pairs=1.e-4, dlpno_toggle_memory=False,
                          diis_max_vecs=8, dlpno_maxiter=120,
                          e_convergence=1.e-10, r_convergence=1.e-9, d_convergence=1.e-10))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    output = tmp_path / "ccsd.out"
    original = psi4.core.get_output_file()
    for disk in (False, True):
        psi4.set_options(dict(low_memory_overlap=disk, write_qia_pno=disk, write_qab_pno=disk))
        try:
            psi4.core.set_output_file(str(output), False)
            energy, wfn = psi4.energy("dlpno-ccsd", molecule=mol, ref_wfn=ref, return_wfn=True)
        finally:
            psi4.core.set_output_file(original, True)
        report = output.read_text().split("DLPNO-CCSD Memory Estimate <==")[-1]
        assert "Jiang 2024 Eq." in report
        memory = {line.split(":")[0].strip(): float(line.split()[-2])
                  for line in report.splitlines() if line.endswith("[GiB]")}
        assert memory["Estimated peak"] == max(memory["Integral build peak"], memory["Overlap build peak"],
                                               memory["CCSD iteration peak"])
        # In-core ComputeGraph DIIS works directly on registered tensor views without
        # allocating four full flat packing/dot-product copies of the amplitude space.
        assert memory["Iterations / ComputeGraph DIIS solve scratch"] <= memory["Iterations / DIIS history (maximum)"]
        for block in ("(Q|ma) in RAM", "(Q|ab) in RAM"):
            assert (memory[block] == 0) == disk
        if disk:
            assert "S(ij,kl) = semi-direct" in report
            assert memory["Stored PNO overlaps (Eq. 65)"] <= stored_overlap
            assert energy == pytest.approx(stored_energy, abs=1.e-10)
            assert wfn.variable("CC T1 DIAGNOSTIC") == pytest.approx(stored_t1, abs=1.e-9)
        else:
            assert "S(ij,kl) = in-core" in report
            stored_overlap = memory["Stored PNO overlaps (Eq. 65)"]
            stored_energy, stored_t1 = energy, wfn.variable("CC T1 DIAGNOSTIC")


@dimers
def test_iterative_triples_threads(reference, first_monomer):
    # Hold the SCF orbitals fixed and disable triplet freezing to isolate the
    # in-place Fock couplings in Jiang Eqs. 111-112.
    mol = psi4.geometry(first_monomer + """
        O  2.90  0.20  0.00
        H  3.25  0.30  0.90
        H  3.24  0.90 -0.55
        symmetry c1
    """)
    psi4.set_options(dict(basis="6-31g", reference=reference, freeze_core=True, scf_type="df",
                          dlpno_maxiter=80, t_cut_iter=0.0, t_cut_tno=1.e-7, t_cut_tno_strong_scale=1.0,
                          t_cut_tno_weak_scale=1.0, e_convergence=1.e-8,
                          r_convergence=1.e-8, d_convergence=1.e-9))
    nthreads = psi4.get_num_threads()
    try:
        psi4.set_num_threads(1)
        _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
        triples = []
        for threads, disk in ((1, False), (4, False), (2, True)):
            psi4.set_num_threads(threads)
            psi4.set_options({"write_triples_amplitudes": disk})
            _, wfn = psi4.energy("dlpno-ccsd(t)", molecule=mol, ref_wfn=ref, return_wfn=True)
            triples.append(wfn.variable("(T) CORRECTION ENERGY"))
        assert abs(triples[0]) > 1.e-4
        assert max(triples) - min(triples) < 1.e-12
    finally:
        psi4.set_num_threads(nthreads)


def test_lambda_semidirect():
    """Use screened pairs and unequal PNO ranks to exercise both directions of S(ij,kl)."""
    mol = psi4.geometry("""
        O  0.00  0.00  0.00
        H  0.96  0.00  0.00
        H -0.242 0.93  0.00
        O  2.90  0.20  0.00
        H  3.25  0.30  0.90
        H  3.24  0.90 -0.55
        symmetry c1
    """)
    psi4.set_options(dict(basis="6-31g", reference="rhf", freeze_core=True, scf_type="df",
                          t_cut_pairs_mp2=2.e-5, t_cut_pairs=2.e-5, t_cut_do=0.04,
                          t_cut_pno=1.e-5, t_cut_energy=0.0, t_cut_trace=0.0, min_pnos=2,
                          e_convergence=1.e-10, r_convergence=1.e-9, d_convergence=1.e-10,
                          t_cut_tno=1.e-7, dlpno_toggle_memory=False))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    for low, disk in ((False, False), (True, False), (True, True)):
        psi4.set_options(dict(low_memory_overlap=low, write_qia_pno=disk, write_qab_pno=disk))
        _, wfn = psi4.energy("dlpno-ccsd(at)", molecule=mol, ref_wfn=ref, return_wfn=True, _dlpno_do_onepdm=True)
        triples = wfn.variable("A-(T) CORRECTION ENERGY")
        density = wfn.array_variable("DLPNO-CCSD AO OPDM")
        assert abs(triples) > 1.e-4
        assert density.vector_dot(ref.S()) == pytest.approx(20.0, abs=1.e-9)
        if low:
            assert triples == pytest.approx(stored_triples, abs=1.e-11)
            assert density.np == pytest.approx(stored_density, abs=1.e-10)
        else:
            stored_triples, stored_density = triples, density.np.copy()


@dimers
@pytest.mark.parametrize("dipole", [True, False], ids=["dipole", "semicanonical"])
def test_schur_screened_r2(reference, first_monomer, dipole):
    """Isolate each frozen source and switch off its occupied Fock couplings."""
    mol = psi4.geometry(first_monomer + """
        O  2.90  0.20  0.00
        H  3.25  0.30  0.90
        H  3.24  0.90 -0.55
        symmetry c1
    """)
    psi4.set_options(dict(basis="6-31g", reference=reference, freeze_core=True, scf_type="df",
                          dlpno_local_orbitals="boys", dlpno_local_fock_weight=0., local_ah_max_subspace=20,
                          dlpno_schur=True, t_cut_do_ij=0.08 if dipole else 0., t_cut_pre=1.e-4 if dipole else 0.,
                          t_cut_pairs_mp2=0. if dipole else 1.e-4, t_cut_pairs=4.e-4 if reference == "rhf" else 3.e-3,
                          min_pnos=2, t_cut_pno=2.e-5, t_cut_trace=0., t_cut_energy=0.))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    for cutoff in (1.e-5, 100.):
        psi4.set_options({"f_cut": cutoff})
        _, wfn = psi4.energy("dlpno-ccsd", molecule=mol, ref_wfn=ref, return_wfn=True)
        assert (abs(wfn.variable("DLPNO DIPOLE ENERGY")) > 1.e-10) == dipole
        assert (abs(wfn.variable("DLPNO SC-LMP2 PAIR ENERGY")) > 1.e-10) != dipole
        norm = wfn.variable("DLPNO SCREENED R2 SOURCE NORM")
        if cutoff == 100.:
            assert norm == 0.
        else:
            assert norm > 1.e-8


@dimers
def test_schur_pairs(reference, first_monomer):
    """Activate all four pair classes and compare stored and semi-direct overlaps."""
    mol = psi4.geometry(first_monomer + """
        O  2.90  0.20  0.00
        H  3.25  0.30  0.90
        H  3.24  0.90 -0.55
        symmetry c1
    """)
    rhf = reference == "rhf"
    method = "dlpno-ccsd(at)" if rhf else "dlpno-ccsd(t)"
    psi4.set_options(dict(basis="6-31g", reference=reference, freeze_core=True, scf_type="df",
                          # Keep the original finite-difference domains and dressing.
                          dlpno_delta_pno=False, dlpno_fock_diagonal_singles="none", t_cut_pno_mp2=3.33e-9,
                          dlpno_local_orbitals="boys", dlpno_local_fock_weight=0.0, local_ah_max_subspace=20,
                          dlpno_schur=True, t_cut_do_ij=0.08, t_cut_pre=1.e-4, t_cut_pairs_mp2=1.e-4,
                          t_cut_pairs=4.e-4 if rhf else 3.e-3, min_pnos=2, t_cut_pno=2.e-5,
                          t_cut_tno_strong_scale=1., t_cut_tno_weak_scale=1.,
                          t_cut_trace=0., t_cut_energy=0., triples_max_weak_pairs=3, t_cut_tno=1.e-7,
                          diis_max_vecs=8, dlpno_maxiter=130, dlpno_toggle_memory=False,
                          e_convergence=1.e-9, r_convergence=1.e-8, d_convergence=1.e-10))
    _, ref = psi4.energy("scf", molecule=mol, return_wfn=True)
    keys = ["DLPNO DIPOLE TO SC-LMP2 ENERGY", "DLPNO SC-LMP2 SOURCE NORM", "DLPNO SCREENED R2 SOURCE NORM",
            "DLPNO LMP2 WEAK PAIR ENERGY", "(T) CORRECTION ENERGY"]
    if rhf:
        # Centered CCSD differences at fixed atomic Mulliken domains, h = 0.1. For the
        # weak-only directions displace the sole independent weak pair by
        # -h D_w^{-1} U^T b U. For the full directions re-solve all MP2 pairs
        # and vary the fixed CC R2 source along with the explicit energy terms.
        derivatives = {
            "DLPNO WEAK LAMBDA SC-LMP2 RESPONSE": -5.93715034e-6,
            "DLPNO WEAK LAMBDA DIPOLE RESPONSE": -3.33094555e-8,
            "DLPNO LAMBDA SC-LMP2 RESPONSE": -4.69354837e-4,
            "DLPNO LAMBDA DIPOLE RESPONSE": -1.10593810e-4,
        }
        keys += [*derivatives, "A-(T) CORRECTION ENERGY"]
    for disk in (False, True):
        psi4.set_options(dict(low_memory_overlap=disk, write_qia_pno=disk, write_qab_pno=disk))
        energy, wfn = psi4.energy(method, molecule=mol, ref_wfn=ref, return_wfn=True)
        values = [energy] + [wfn.variable(key) for key in keys]
        assert all(abs(value) > 1.e-12 for value in values)
        if rhf:
            for key, fd in derivatives.items():
                assert wfn.variable(key) == pytest.approx(fd, abs=2.e-11, rel=1.e-5)
            assert wfn.variable("DLPNO MP2 ADJOINT MAX RMS") < 1.e-10
        if disk:
            assert values == pytest.approx(stored, abs=1.e-9, rel=0.)
        else:
            stored = values


@pytest.mark.parametrize("reference,geometry", [("rhf", WATER), ("rohf", OH)])
def test_schur_complete_space(reference, geometry, tno_run):
    """With no discarded PNOs or screened pairs, lifting is a change of basis."""
    method = "dlpno-ccsd(at)" if reference == "rhf" else "dlpno-ccsd(t)"
    psi4.set_options(dict(t_cut_pre=0., t_cut_do_ij=0., t_cut_pairs_mp2=0., dlpno_schur=False))
    original, _ = tno_run(method, 1.e-7, False)
    psi4.set_options(dict(dlpno_schur=True))
    lifted, wfn = tno_run(method, 1.e-7, False)
    assert wfn.variable("DLPNO SC-LMP2 SOURCE NORM") == 0.
    assert wfn.variable("DLPNO SCREENED R2 SOURCE NORM") == 0.
    assert lifted == pytest.approx(original, abs=1.e-9, rel=0.)


def test_stretched_n2_ccsd_resilience():
    """Adaptive level shift / DIIS recovery converges stretched RHF N2 within default DLPNO_MAXITER=50."""
    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry("""
        0 1
        N
        N 1 2.35
        units angstrom
        symmetry d2h
    """)
    psi4.set_options({
        "basis": "cc-pvdz",
        "reference": "rhf",
        "scf_type": "direct",
        "freeze_core": True,
        "docc": [3, 0, 0, 0, 0, 2, 1, 1],
        "e_convergence": 1.0e-8,
        "r_convergence": 1.0e-8,
        "diis_max_vecs": 30,
        "dlpno_maxiter": 50,
        "pno_convergence": "tight",
        "dlpno_local_orbitals": "pipek_mezey",
        "dlpno_schur": True,
    })
    e_ccsd = psi4.energy("dlpno-ccsd", molecule=mol)
    assert e_ccsd == pytest.approx(-108.938, abs=0.05)


def test_bccd_lambda1_orbital_response():
    """Verify Taube Eq. (3-70a) BCCD Lambda1 orbital response for both standard and Schur solvers and dipole moment."""
    base_opts = {
        "freeze_core": True,
        "guess": "sad",
        "e_convergence": 1.0e-10,
        "d_convergence": 1.0e-10,
        "r_convergence": 1.0e-9,
        "brueckner_orbs_r_convergence": 1.0e-8,
        "dlpno_naf": False,
        "t_cut_pno": 0.0,
        "t_cut_pno_mp2": 0.0,
        "t_cut_do": 0.0,
        "t_cut_do_pre": 0.0,
        "t_cut_do_ij": 0.0,
        "t_cut_do_uv": 0.0,
        "t_cut_mkn": 0.0,
        "t_cut_pairs": 0.0,
        "t_cut_pairs_mp2": 0.0,
        "t_cut_pre": 0.0,
        "t_cut_clmo": 0.0,
        "t_cut_cpao": 0.0,
        "f_cut": 0.0,
        "dlpno_ao_ints_tol": 1.0e-14,
        "t_cut_tno": 0.0,
        "t_cut_tno_pre": 0.0,
        "f_cut_t": 0.0,
        "t_cut_iter": 0.0,
        "dlpno_toggle_memory": False,
    }
    mol_hf = psi4.geometry("0 1\nH\nF 1 1.8\nsymmetry c1")

    for schur in (False, True):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_options({
            **base_opts,
            "basis": "6-31g**",
            "scf_type": "direct",
            "dlpno_brueckner_lambda1": True,
            "dlpno_schur": schur,
        })
        _, wfn = psi4.energy("dlpno-bccd(t)_l", molecule=mol_hf, return_wfn=True)
        assert wfn.variable("BCCD TOTAL ENERGY") == pytest.approx(-100.0298597834, abs=1.0e-7)
        assert wfn.variable("A-(T) CORRECTION ENERGY") == pytest.approx(-0.0076109863, abs=1.0e-7)

    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({
        **base_opts,
        "basis": "6-31g**",
        "scf_type": "direct",
        "dlpno_brueckner_lambda1": False,
        "dlpno_schur": False,
    })
    _, wfn = psi4.energy("dlpno-bccd(t)_l", molecule=mol_hf, return_wfn=True)
    assert wfn.variable("A-(T) CORRECTION ENERGY") == pytest.approx(-0.0074238347, abs=1.0e-7)

    mol_dip = psi4.geometry("0 1\nH\nF 1 1.3\nsymmetry c1")
    dip_opts = {
        **base_opts,
        "basis": "cc-pvdz",
        "freeze_core": False,
        "scf_type": "df",
        "df_basis_scf": "cc-pvtz-jkfit",
        "df_basis_cc": "cc-pvtz-jkfit",
        "dlpno_brueckner_lambda1": True,
        "dlpno_schur": False,
    }
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options(dip_opts)
    _, wfn = psi4.properties("dlpno-bccd", properties=["dipole"], molecule=mol_dip, return_wfn=True)
    dipole_z = wfn.array_variable("DLPNO-BCCD DIPOLE").to_array().ravel()[2]

    energies = []
    for field in (5.0e-4, -5.0e-4):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_options({
            **dip_opts,
            "perturb_h": True,
            "perturb_with": "dipole",
            "perturb_dipole": [0.0, 0.0, field],
        })
        energies.append(psi4.energy("dlpno-bccd", molecule=mol_dip))
    assert dipole_z == pytest.approx((energies[0] - energies[1]) / 1.0e-3, abs=1.0e-5)
