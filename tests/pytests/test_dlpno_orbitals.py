"""Molden export of final DLPNO domains in the AO metric.

These integration tests require a compiled Psi4. In particular they check the
ROHF SOMO augmentation and final Brueckner state, not just file existence.
"""

from pathlib import Path

import numpy as np
import pytest
import psi4

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.dlpno]


def _read_molden(path, wfn):
    text = path.read_text()
    assert text.startswith('[Molden Format]\n')
    assert '[Atoms] (AU)' in text and '[GTO]' in text and '[MO]' in text
    nbf = wfn.basisset().nbf()
    columns, occupations, energies = [], [], []
    for block in text.split('[MO]', 1)[1].split('Sym=')[1:]:
        lines = block.splitlines()
        coeffs = np.zeros(nbf)
        seen = []
        for line in lines[1:]:
            if '=' in line:
                key, value = (part.strip() for part in line.split('=', 1))
                if key == 'Occup':
                    occupations.append(float(value))
                elif key == 'Ene':
                    energies.append(float(value))
                elif key == 'Spin':
                    assert value in ('Alpha', 'Beta')
            elif line.strip():
                i, value = line.split()
                seen.append(int(i))
                coeffs[int(i) - 1] = float(value)
        assert seen == list(range(1, nbf + 1)), path
        columns.append(coeffs)
    C = np.column_stack(columns)
    assert np.isfinite(C).all() and np.isfinite(energies).all()
    assert len(occupations) == len(energies) == C.shape[1]
    return C, np.asarray(occupations), np.asarray(energies)


def _psi4_coefficients(C_molden, wfn):
    """Undo Molden ordering using the documented Cartesian exponent lists."""
    molden_powers = {
        2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
        3: [(3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0),
            (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1)],
        4: [(4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1),
            (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0),
            (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
    }
    C = C_molden.copy()
    basis = wfn.basisset()
    offset = 0
    for s in range(basis.nshell()):
        shell = basis.shell(s)
        am, size = shell.am, shell.nfunction
        if am == 1 and basis.has_puream():
            # Psi4 spherical p: z,x,y; Molden: x,y,z.
            C[offset:offset + size] = C_molden[offset + np.array([2, 0, 1])]
        elif am >= 2 and shell.is_cartesian():
            powers = [(x, y, am - x - y) for x in range(am, -1, -1)
                      for y in range(am - x, -1, -1)]
            positions = [molden_powers[am].index(power) for power in powers]
            C[offset:offset + size] = C_molden[offset + np.asarray(positions)]
        offset += size
    S = psi4.core.MintsHelper(basis).ao_overlap().np
    return C / np.sqrt(np.diag(S))[:, None]


def _check_export(root, wfn, kinds, brueckner=False):
    index = [line.split('\t') for line in (root / 'index.tsv').read_text().splitlines()]
    assert index[0] == ['file', 'orbitals']
    files = {name: int(count) for name, count in index[1:]}
    assert len(files) == len(index) - 1
    assert {Path(name).parts[0] for name in files} == set(kinds)
    S = psi4.core.MintsHelper(wfn.basisset()).ao_overlap().np
    L_molden, occupation, _ = _read_molden(root / 'LMO/lmo.molden', wfn)
    L = _psi4_coefficients(L_molden, wfn)
    naocc, nbocc = wfn.nalpha() - wfn.nfrzc(), wfn.nbeta() - wfn.nfrzc()
    nsomo = naocc - nbocc
    assert L.shape[1] == naocc
    np.testing.assert_array_equal(occupation, [2.0] * nbocc + [1.0] * nsomo)
    # The frozen space is unchanged even for Brueckner optimization.
    core = wfn.reference_wavefunction().Ca_subset('AO', 'FROZEN_OCC').np
    docc = np.column_stack((core, L[:, :nbocc]))
    for name, count in files.items():
        raw, occ, _ = _read_molden(root / name, wfn)
        C = _psi4_coefficients(raw, wfn)
        assert C.shape[1] == count
        np.testing.assert_allclose(C.T @ S @ C, np.eye(count), atol=2.e-8, rtol=0)
        kind = Path(name).parts[0]
        if kind in ('PNO', 'TNO', 'QNO'):
            np.testing.assert_array_equal(occ, np.zeros(count))
            np.testing.assert_allclose(docc.T @ S @ C, 0, atol=2.e-8, rtol=0)
            indices = [int(i) for i in Path(name).stem.split('_')[1:]]
            assert len(indices) == {'PNO': 2, 'TNO': 3, 'QNO': 4}[kind]
            assert all(1 <= i <= naocc for i in indices)
            if kind == 'PNO' or not nsomo:
                assert indices == sorted(indices)
            if nsomo:
                # SOMOs are explicit trailing columns, not accidentally dropped
                # when transforming the augmented local PAO domain into AOs.
                np.testing.assert_allclose(C[:, -nsomo:], L[:, -nsomo:], atol=2.e-8, rtol=0)
                np.testing.assert_allclose(L.T @ S @ C[:, :-nsomo], 0, atol=2.e-8, rtol=0)
    if brueckner:
        C, occ, eps = _read_molden(root / 'Brueckner/brueckner.molden', wfn)
        C = _psi4_coefficients(C, wfn)
        # Semicanonicalization preserves the DOCC, SOMO and virtual spaces,
        # but individual columns may rotate or change sign within each block.
        Fa, Fb = wfn.Fa().np, wfn.Fb().np
        for first, last, F in ((0, wfn.nbeta(), Fb),
                               (wfn.nbeta(), wfn.nalpha(), (Fa + Fb) / 2),
                               (wfn.nalpha(), wfn.nmo(), Fa)):
            block = C[:, first:last]
            for coeff in (wfn.Ca().np, wfn.Cb().np):
                original = coeff[:, first:last]
                np.testing.assert_allclose(block @ block.T, original @ original.T, atol=2.e-12, rtol=0)
            np.testing.assert_allclose(block.T @ F @ block, np.diag(eps[first:last]), atol=2.e-10, rtol=0)
            assert np.all(np.diff(eps[first:last]) >= -2.e-12)
        expected_occ = np.zeros(wfn.nmo())
        expected_occ[:wfn.nalpha()] += 1
        expected_occ[:wfn.nbeta()] += 1
        np.testing.assert_array_equal(occ, expected_occ)
        # Compare against Psi4's independent public Molden writer, which sorts
        # orbitals by energy and, for ROHF, writes both spin channels.
        standard = root / 'standard.molden'
        wfn.write_molden(str(standard), do_virtual=True)
        C_standard, _, _ = _read_molden(standard, wfn)
        C_standard = _psi4_coefficients(C_standard, wfn)
        order = np.argsort(wfn.epsilon_a().np, kind='stable')
        np.testing.assert_allclose(C_standard[:, :wfn.nmo()], wfn.Ca().np[:, order], atol=2.e-8, rtol=0)
    return files


def _options():
    psi4.set_options({'basis': 'cc-pvdz', 'scf_type': 'df', 'freeze_core': True,
                      'df_basis_scf': 'cc-pvdz-jkfit', 'df_basis_cc': 'cc-pvdz-ri',
                      'e_convergence': 1.e-10, 'd_convergence': 1.e-10,
                      'r_convergence': 1.e-9, 'dlpno_maxiter': 100})


@pytest.mark.parametrize('puream', [True, False], ids=['spherical', 'cartesian'])
def test_dlpno_molden_mp2(puream, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol = psi4.geometry('''0 1
O
H 1 0.96
H 1 0.96 2 104.5
symmetry c1
''')
    _options()
    psi4.set_options({'reference': 'rhf', 'puream': puream})
    _, ref = psi4.energy('scf', molecule=mol, return_wfn=True)
    off = psi4.energy('dlpno-mp2', ref_wfn=ref)
    assert not Path('dlpno_info').exists()
    psi4.set_options({'dlpno_write_orbitals': True})
    on, wfn = psi4.energy('dlpno-mp2', ref_wfn=ref, return_wfn=True)
    assert abs(on - off) < 1.e-12
    files = _check_export(Path('dlpno_info'), wfn, ['LMO', 'PNO'])
    saved = {name: (Path('dlpno_info') / name).read_bytes() for name in files}
    psi4.energy('dlpno-mp2', ref_wfn=ref)
    _check_export(Path('dlpno_info/run_2'), wfn, ['LMO', 'PNO'])
    for name, contents in saved.items():
        assert (Path('dlpno_info') / name).read_bytes() == contents


@pytest.mark.parametrize('localizer', ['ibo', 'er'])
def test_dlpno_unweighted_localizers(localizer):
    """IBO and ER keep their original objectives when the Fock weight is omitted."""
    mol = psi4.geometry('0 1\nO\nH 1 0.96\nH 1 0.99 2 104.5\nsymmetry c1')
    _options()
    psi4.set_options({'dlpno_local_orbitals': localizer})
    _, ref = psi4.energy('scf', molecule=mol, return_wfn=True)
    implicit = psi4.energy('dlpno-mp2', ref_wfn=ref)
    psi4.set_options({'dlpno_local_fock_weight': 0.0})
    assert psi4.energy('dlpno-mp2', ref_wfn=ref) == pytest.approx(implicit, abs=1.e-10, rel=0)
    psi4.set_options({'dlpno_local_fock_weight': 1.0})
    with pytest.raises(RuntimeError, match='Fock weighting'):
        psi4.energy('dlpno-mp2', ref_wfn=ref)


@pytest.mark.parametrize('reference,mode,m', [('rhf', 'localized', 0.0), ('rhf', 'localized', 2.0),
                                              ('rohf', 'localized', 0.0), ('rohf', 'semicanonical', 2.0),
                                              ('rohf', 'fock_alpha', 2.0), ('rohf', 'auto', 2.0)])
def test_dlpno_localization_metric(reference, mode, m, tmp_path, monkeypatch):
    """Rebuild the combined PM gradient independently from the exported valence orbitals."""
    monkeypatch.chdir(tmp_path)
    rhf = reference == 'rhf'
    geometry = '0 1\nO\nH 1 0.96\nH 1 0.99 2 104.5' if rhf else '0 3\nC\nH 1 1.08\nH 1 1.10 2 133.0'
    mol = psi4.geometry(geometry + '\nsymmetry c1')
    _options()
    assert psi4.core.get_option('DLPNO', 'DLPNO_LOCAL_ORBITALS') == 'PIPEK_MEZEY'
    assert psi4.core.get_option('DLPNO', 'LOCAL_AH_MAX_SUBSPACE') == 40
    weight = psi4.core.get_option('DLPNO', 'DLPNO_LOCAL_FOCK_WEIGHT')
    assert weight == 1.0
    psi4.set_options({'reference': reference, 'dlpno_write_orbitals': True})
    if m:
        psi4.set_options({'dlpno_somo_orbitals': mode, 'dlpno_local_pm_inverse_power': m})
    else:
        assert psi4.core.get_option('DLPNO', 'DLPNO_SOMO_ORBITALS') == 'LOCALIZED'
        assert psi4.core.get_option('DLPNO', 'DLPNO_LOCAL_PM_INVERSE_POWER') == 0.0
    _, ref = psi4.energy('scf', molecule=mol, return_wfn=True)
    _, wfn = psi4.energy('dlpno-mp2' if rhf else 'dlpno-ccsd', ref_wfn=ref, return_wfn=True)
    raw, occ, _ = _read_molden(Path('dlpno_info/LMO/lmo.molden'), wfn)
    L = _psi4_coefficients(raw, wfn)
    S = ref.S().np
    np.testing.assert_allclose(L.T @ S @ L, np.eye(len(occ)), atol=1.e-10, rtol=0)
    C = L[:, occ == 2]
    SC = S @ C
    centers = np.array([ref.basisset().function_to_center(mu) for mu in range(len(C))])
    Q = np.stack([C[centers == a].T @ SC[centers == a] for a in range(mol.natom())])
    Q = (Q + Q.transpose(0, 2, 1)) / 2
    q = np.diagonal(Q, axis1=1, axis2=2)
    # h'(p_i) = 1 for ordinary PM or m / p_i^(m+1) for inverse PM. The two spin Fock squares enter separately.
    w = m / np.sum(q**2, axis=0)**(m + 1) if m else 1.0
    G = 4 * np.sum(Q * (q * w)[:, :, None], axis=0)
    Fa, Fb = ref.Fa().np, ref.Fb().np
    for F in (Fa, Fb):
        f = C.T @ F @ C
        G += 2 * weight * f * np.diag(f)[:, None]
    np.testing.assert_allclose(G - G.T, 0, atol=1.01e-8, rtol=0)
    if not rhf and mode != 'localized':
        B = L[:, occ == 1]
        assert B.shape[1] == 2
        F = Fa if mode == 'fock_alpha' else (Fa + Fb) / 2
        if mode == 'auto':
            _, U = np.linalg.eigh(B.T @ F @ B)
            start = B @ U
            assert abs((B.T @ Fa @ B)[0, 1]) <= max(1.e-3, abs((start.T @ Fa @ start)[0, 1])) + 1.e-10
        else:
            assert abs((B.T @ F @ B)[0, 1]) < 1.e-10


def test_dlpno_molden_rohf_brueckner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol = psi4.geometry('''0 3
C
H 1 1.08
H 1 1.08 2 133.0
symmetry c1
''')
    _options()
    psi4.set_options({'reference': 'rohf', 'dlpno_write_orbitals': True,
                      'brueckner_orbs_r_convergence': 1.e-7, 'brueckner_maxiter': 80,
                      't_cut_pno': 0.0, 't_cut_pno_mp2': 0.0, 't_cut_pairs': 0.0,
                      't_cut_tno': 0.0, 't_cut_tno_pre': 0.0})
    _, ref = psi4.energy('scf', molecule=mol, return_wfn=True)
    _, wfn = psi4.energy('dlpno-bccd(t)', ref_wfn=ref, return_wfn=True)
    assert wfn.variable('BRUECKNER ITERATIONS') > 0
    assert not np.allclose(wfn.Ca().np, ref.Ca().np, atol=1.e-7, rtol=0)
    _check_export(Path('dlpno_info'), wfn, ['LMO', 'PNO', 'TNO', 'Brueckner'], brueckner=True)
    # Inner orbital macroiterations must not create additional snapshots.
    assert not list(Path('dlpno_info').glob('run_*'))


@uusing('einsums')
@pytest.mark.parametrize('reference,geometry', [('rhf', '0 1\nB\nH 1 1.232'), ('rohf', '0 3\nBe 0 0 0')])
def test_dlpno_molden_quadruples(reference, geometry, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol = psi4.geometry(geometry + '\nsymmetry c1')
    _options()
    if reference == 'rohf':
        psi4.set_options({'df_basis_scf': 'def2-universal-jkfit', 'df_basis_cc': 'cc-pvtz-ri'})
    psi4.set_options({'basis': '6-31g', 'reference': reference, 'freeze_core': reference == 'rhf',
                      'dlpno_write_orbitals': True,
                      't_cut_pno': 0.0, 't_cut_pno_mp2': 0.0, 't_cut_pairs': 0.0,
                      't_cut_tno': 0.0, 't_cut_tno_pre': 0.0, 't_cut_tno_full': 0.0,
                      't_cut_qno': 0.0, 't_cut_qno_pre': 0.0, 't_cut_qno_full': 0.0,
                      't_cut_triples_weak': 0.0, 't_cut_quads_weak': 0.0})
    _, wfn = psi4.energy('dlpno-ccsdtq', molecule=mol, return_wfn=True)
    _check_export(Path('dlpno_info'), wfn, ['LMO', 'PNO', 'TNO', 'QNO'])
