/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "dlpno.h"
#include <map>
#include "sparse.h"

#include "psi4/lib3index/3index.h"
#include "psi4/libdiis/diismanager.h"
#include "psi4/libfock/cubature.h"
#include "psi4/libfock/points.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/local.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/orthog.h"
#include "psi4/libmints/twobody.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include <chrono>
#include <limits>
#include <set>
#include <algorithm>
#include <numeric>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

DLPNOCCSD::DLPNOCCSD(SharedWavefunction ref_wfn, Options& options) : DLPNO(ref_wfn, options) {
    // Lambda is opt-in for energies. A one-particle property request also
    // requires the stationary left amplitudes used in Toth Eqs. A1--A5.
    lambda_requested_ = options_.get_bool("DLPNO_DO_LAMBDA");
    onepdm_requested_ = options_.get_bool("DLPNO_DO_ONEPDM");
    if (schur_ && onepdm_requested_)
        throw PSIEXCEPTION("DLPNO_SCHUR does not include the response of the MP2 completion in the OPDM.");
    lambda_requested_ = lambda_requested_ || onepdm_requested_;
}
DLPNOCCSD::~DLPNOCCSD() {}

SharedMatrix DLPNOCCSD::S_PNO(const int ij, const int mn) {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& [m, n] = ij_to_i_j_[mn];
    const int ji = ij_to_ji_[ij];

    if (i == m) { // S(ij, mn) -> S(ij, in) -> S(ji, ni)
        return S_pno_ij_kj_[ji][n];
    } else if (i == n) { // S(ij, mn) -> S(ij, mi) -> S(ji, mi)
        return S_pno_ij_kj_[ji][m];
    } else if (j == m) { // S(ij, mn) -> S(ij, jn) -> S(ij, nj)
        return S_pno_ij_kj_[ij][n];
    } else if (j == n) { // S(ij, mn) -> S(ij, mj)
        return S_pno_ij_kj_[ij][m];
    } else if (m == n) {
        const int ij_idx = (i > j) ? ji : ij;
        return S_pno_ij_nn_[ij_idx][m];
    } else {
        const int m_ij = lmopair_to_lmos_dense_[ij][m], n_ij = lmopair_to_lmos_dense_[ij][n];
        if (m_ij == -1 || n_ij == -1 || low_memory_overlap_) {
            auto S_ij_mn = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[mn]);
            return linalg::triplet(X_pno_[ij], S_ij_mn, X_pno_[mn], true, false, false);
        }

        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        const int mn_ij = std::min(m_ij, n_ij) * nlmo_ij + std::max(m_ij, n_ij);
        return S_pno_ij_mn_[i > j ? ji : ij][mn_ij];
    }
}

std::vector<SharedMatrix> DLPNOCCSD::QIA_PNO(const int ij) {
    const auto& [i, j] = ij_to_i_j_[ij];
    int pair_idx = (i > j) ? ij_to_ji_[ij] : ij;

    if (write_qia_pno_) {
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        std::stringstream toc_entry;
        toc_entry << "QIA (PNO) " << pair_idx;

        auto q_ov = std::make_shared<Matrix>(toc_entry.str(), naux_ij, nlmo_ij * npno_ij);
#pragma omp critical
        q_ov->load(psio_, PSIF_DLPNO_QIA_PNO, ::psi::Matrix::SubBlocks);

        std::vector<SharedMatrix> Qma_pno(naux_ij);
        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            Qma_pno[q_ij] = std::make_shared<Matrix>(nlmo_ij, npno_ij);
            ::memcpy(&(*Qma_pno[q_ij])(0, 0), &(*q_ov)(q_ij, 0), nlmo_ij * npno_ij * sizeof(double));
        }
        return Qma_pno;
    } else {
        return Qma_ij_[pair_idx];
    }
}

std::vector<SharedMatrix> DLPNOCCSD::QAB_PNO(const int ij) {
    const auto& [i, j] = ij_to_i_j_[ij];
    int pair_idx = (i > j) ? ij_to_ji_[ij] : ij;

    if (write_qab_pno_) {
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int npno_ij = n_pno_[ij];

        std::stringstream toc_entry;
        toc_entry << "QAB (PNO) " << pair_idx;

        auto q_vv = std::make_shared<Matrix>(toc_entry.str(), naux_ij, npno_ij * npno_ij);
#pragma omp critical
        q_vv->load(psio_, PSIF_DLPNO_QAB_PNO, ::psi::Matrix::ThreeIndexLowerTriangle);

        std::vector<SharedMatrix> Qab_pno(naux_ij);
        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            Qab_pno[q_ij] = std::make_shared<Matrix>(npno_ij, npno_ij);
            ::memcpy(&(*Qab_pno[q_ij])(0, 0), &(*q_vv)(q_ij, 0), npno_ij * npno_ij * sizeof(double));
        }
        return Qab_pno;
    } else {
        return Qab_ij_[pair_idx];
    }
}

// Semi-direct Jiang Eq. 65. The rows span the extended PAO domain of ij
// and the columns are transformed to the PNO space of ij. Since PAO(kl)
// is PAO(k) union PAO(l), each LMO domain need only be merged once.
SharedMatrix DLPNOCCSD::half_transform_overlap(int ij, std::vector<int>& paos) const {
    if (!low_memory_overlap_) return nullptr;
    for (const int k : lmopair_to_lmos_[ij]) paos = merge_lists(paos, lmo_to_paos_[k]);
    const auto S_uv = submatrix_rows_and_cols(*S_pao_, paos, lmopair_to_paos_[ij]);
    return linalg::doublet(S_uv, X_pno_[ij]);
}

SharedMatrix DLPNOCCSD::S_PNO(int ij, int kl, const SharedMatrix& S_ij, const std::vector<int>& paos) {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& [k, l] = ij_to_i_j_[kl];
    // S(ij,kj) and S(ij,kk) are resident in both storage modes.
    if (!S_ij || i == k || i == l || j == k || j == l || k == l) return S_PNO(ij, kl);
    const auto S_kl = submatrix_rows(*S_ij, index_list(paos, lmopair_to_paos_[kl]));
    return linalg::doublet(S_kl, X_pno_[kl], true, false);
}

// Jiang Eq. 65. Transform the common side once over the union of the requested columns.
void DLPNOCCSD::project_pno_row(int ij, const std::vector<SharedMatrix>& X,
                                 const std::vector<std::pair<int, SharedMatrix*>>& overlaps) const {
    if (overlaps.empty()) return;
    std::vector<int> pao_union;
    for (const auto& [mn, S_ij_mn] : overlaps) pao_union = merge_lists(pao_union, lmopair_to_paos_[mn]);
    size_t nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_num_threads();
#endif
    // Avoid a large union buffer on memory-constrained jobs.
    if (pao_union.size() * (lmopair_to_paos_[ij].size() + X[ij]->ncol()) > memory_ / (20 * nthreads * sizeof(double))) {
        for (const auto& [mn, S_ij_mn] : overlaps) {
            auto S_uv = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[mn]);
            *S_ij_mn = linalg::triplet(X[ij], S_uv, X[mn], true, false, false);
        }
        return;
    }
    auto S_uv = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], pao_union);
    auto S_ij = linalg::doublet(X[ij], S_uv, true, false);
    for (const auto& [mn, S_ij_mn] : overlaps) {
        auto S_mn = submatrix_cols(*S_ij, index_list(pao_union, lmopair_to_paos_[mn]));
        *S_ij_mn = linalg::doublet(S_mn, X[mn]);
    }
}

void DLPNOCCSD::compute_pno_overlaps() {

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();

    S_pno_ij_kj_.resize(n_lmo_pairs);
    S_pno_ij_nn_.resize(n_lmo_pairs);
    if (!low_memory_overlap_) S_pno_ij_mn_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        S_pno_ij_kj_[ij].resize(naocc);

        std::vector<std::pair<int, SharedMatrix*>> overlaps;
        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        for (int k = 0; k < naocc; ++k) {
            int kj = i_j_to_ij_[k][j];

            if (kj == -1) continue;

            overlaps.emplace_back(kj, &S_pno_ij_kj_[ij][k]);
        }

        if (i > j) {
            project_pno_row(ij, X_pno_, overlaps);
            continue;
        }

        S_pno_ij_nn_[ij].resize(naocc);

        for (const int k : lmopair_to_lmos_[ij]) {
            int kk = i_j_to_ij_[k][k];

            overlaps.emplace_back(kk, &S_pno_ij_nn_[ij][k]);
        }

        if (!low_memory_overlap_) {
            S_pno_ij_mn_[ij].resize(nlmo_ij * nlmo_ij);

            for (int mn_ij = 0; mn_ij < nlmo_ij * nlmo_ij; ++mn_ij) {
                const int m_ij = mn_ij / nlmo_ij, n_ij = mn_ij % nlmo_ij;
                const int m = lmopair_to_lmos_[ij][m_ij], n = lmopair_to_lmos_[ij][n_ij];
                const int mn = i_j_to_ij_[m][n];

                // If these are true, the quantity has already been formed in a previous intermediate
                if (i == m || i == n || j == m || j == n || m == n) continue;
                if (mn == -1 || m_ij > n_ij) continue;

                overlaps.emplace_back(mn, &S_pno_ij_mn_[ij][mn_ij]);
            }
        }
        project_pno_row(ij, X_pno_, overlaps);
    }
}

// Count the matrices actually retained after the latest sparsity pass. The
// SROMP2 selector and the SOMO-augmented CCSD calculation use different domains.
size_t DLPNOCCSD::df_memory() {
    qij_memory_ = qia_memory_ = 0;
    for (const auto& Q : qij_)
        if (Q) qij_memory_ += static_cast<size_t>(Q->nrow()) * Q->ncol();
    for (const auto& Q : qia_)
        if (Q) qia_memory_ += static_cast<size_t>(Q->nrow()) * Q->ncol();

    size_t words = qij_memory_ + qia_memory_;
    std::set<const Matrix*> counted;
    for (const auto& M : {full_metric_, C_lmo_, C_pao_, S_pao_, F_lmo_, F_pao_, F_lmo_pao_, F_lmo_a_, F_lmo_b_})
        if (M && counted.insert(M.get()).second) words += static_cast<size_t>(M->nrow()) * M->ncol();
    return words;
}

// A frozen right-hand block can still be a source for the transpose
// equations (Toth Eqs. 75 and 86-91) and for the higher-rank residuals.
bool DLPNOCCSD::need_pair_integrals(int i, int j) const {
    return i_j_to_ij_strong_[i][j] != -1 ||
           (schur_ && (lambda_requested_ || algorithm_ == DLPNOMethod::CCSDT ||
                       algorithm_ == DLPNOMethod::CCSDT_Q || algorithm_ == DLPNOMethod::CCSDTQ));
}

void DLPNOCCSD::estimate_memory() {
    const size_t naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const bool ro = somo_augmented_;
    const size_t spins = ro ? 2 : 1, spin_pairs = ro ? 3 : 1;
    size_t nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif
    const size_t df = df_memory() + qab_memory_;  // compute_qab counts the packed PAO triangles
    size_t metric = 0;
    for (const auto& group : repeated_domains(lmopair_to_ribfs_, memory_ / (50 * sizeof(double)), true)) {
        const size_t naux = lmopair_to_ribfs_[group.front()].size();
        metric += naux * naux;
    }

    size_t pno = 0, eri = 0, qov = 0, qvv = 0, overlaps = 0, general_overlaps = 0;
    size_t singles = 0, doubles = 0, strong_doubles = 0, selector = 0, weak_extra = 0;
    size_t projected = 0, dressed = 0, fock = 0, fock_temp = 0, beta = 0;
    // All partners requested by project_pno_row(ij) are contained in
    // the union of the kj domains. Build this union once per j.
    std::vector<size_t> row_paos(naocc);
    size_t max_pair_paos = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : max_pair_paos)
    for (size_t j = 0; j < naocc; ++j) {
        std::vector<int> paos;
        for (const int k : lmopair_to_lmos_[i_j_to_ij_[j][j]]) {
            const auto& kj = lmopair_to_paos_[i_j_to_ij_[k][j]];
            paos = merge_lists(paos, kj);
            max_pair_paos = std::max(max_pair_paos, kj.size());
        }
        row_paos[j] = paos.size();
    }

    // Pair dimensions. For a fixed ij, o = nlmo_{ij}, v = npno_{ij},
    // p = npao_{ij}, and q = naux_{ij}. Multiply in size_t throughout.
    // oo: (k_{ij}, l_{ij}) for \beta_{ij}^{kl}
    // ov: (k_{ij}, c_{ij}) for K_mibj, J_ijmb, L_mibj and F_kc
    // vv: (a_{ij}, b_{ij}) for K_iajb, T_iajb, Tt_iajb, L_iajb,
    //     \gamma_{ki}^{ac}, \delta_{ik}^{ac}, F_ab_t1 and F_ab
    // vv_non_proj: (a_{ij}, c_{kj}) for J_{ik}^{ac} and K_{ik}^{ac}
    // qo, qv: (Q_{ij} | k_{ij} i) and (Q_{ij} | a_{ij} i)
    // qov, qvv: (Q_{ij} | m_{ij} a_{ij}) and (Q_{ij} | a_{ij} b_{ij})
    size_t overlap_buffer = 0;
    size_t eri_buffer = 0, contraction = 0, semidirect = 0, max_qov = 0, max_qvv = 0, max_qov_vv = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pno, eri, qov, qvv, overlaps, general_overlaps) \
    reduction(+ : singles, doubles, strong_doubles, selector, weak_extra, projected, dressed, fock, fock_temp, beta) \
    reduction(max : overlap_buffer, eri_buffer, contraction, semidirect, max_qov, max_qvv, max_qov_vv)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& lmos = lmopair_to_lmos_[ij];
        const size_t o = lmos.size(), v = n_pno_[ij], p = lmopair_to_paos_[ij].size();
        const size_t q = lmopair_to_ribfs_[ij].size(), ov = o * v, vv = v * v;
        const size_t v_mp2 = v - (ro ? nalpha_ - nbeta_ : 0);
        const bool strong = need_pair_integrals(i, j);

        // Ordered pairs store K_mibj, L_mibj, K_iajb, L_iajb and (i a_{ij} | b_{ij} c_{ij}).
        // T_iajb and Tt_iajb retain the selector rank. Only the fixed weak-pair
        // SROLMP2 copies grow to the full SOMO-augmented rank during initialization.
        eri += 2 * ov + 2 * vv + v * vv;
        selector += v_mp2 * v_mp2;
        if (i == j) singles += v;
        doubles += vv;
        if (i_j_to_ij_strong_[i][j] != -1) strong_doubles += vv;
        else weak_extra += vv - v_mp2 * v_mp2;
        projected += spins * ov;  // T_n_ij, Jiang Eq. 70
        if (strong || ro) dressed += spins * q * (o + v);  // Eqs. 91 and 92
        fock += spins * v;  // Fkc
        if (!ro) fock_temp += v;  // L_ik_T_k
        if (ro || (strong && (i <= j || lambda_requested_))) beta += spin_pairs * o * o;

        // S(ij,kj) is stored for every ordered pair. S(ij,kk) and S(ij,kl)
        // share the ij and ji frames (Jiang Eq. 65).
        for (const int k : lmopair_to_lmos_[i_j_to_ij_[j][j]]) overlaps += v * n_pno_[i_j_to_ij_[k][j]];
        const size_t row = row_paos[j] * (p + v);
        const size_t buffer = row > memory_ / (20 * nthreads * sizeof(double))
                                  ? max_pair_paos * (p + v)
                                  : row + std::min(row_paos[j], max_pair_paos) * v;
        overlap_buffer = std::max(overlap_buffer, buffer);
        if (strong) {
            eri += q * (o + v);  // B^{Q}_{k_{ij} i}, B^{Q}_{a_{ij} i}
            // Non-projected (i k | a_{ij} c_{kj}) and (i a_{ij} | k c_{kj}).
            for (const int k : lmos) eri += 2 * v * n_pno_[i_j_to_ij_[j][k]];
        }
        // K_ivvv is reshaped on a private copy in R1 and delta.
        contraction = std::max(contraction, v * vv + 4 * vv);
        if (i > j) continue;
        pno += p * v + v;  // X_pno and e_pno
        eri += ov;  // J_ijmb
        if (ro || strong) {
            fock += ro ? 4 * vv : ov + vv;  // bare and dressed Fab (RO), Fkc_bar and Fab (RHF)
            fock_temp += ro ? 2 * (ov + vv) : vv;
        }

        size_t max_v = 0, max_p = 0;
        auto paos = lmopair_to_paos_[ij];
        for (const int k : lmos) {
            overlaps += v * n_pno_[i_j_to_ij_[k][k]];
            if (strong) paos = merge_lists(paos, lmo_to_paos_[k]);
            for (const int l : lmos) {
                const int kl = i_j_to_ij_[k][l];
                if (k > l || kl == -1) continue;
                if (k != l && k != i && k != j && l != i && l != j) general_overlaps += v * n_pno_[kl];
                max_v = std::max(max_v, static_cast<size_t>(n_pno_[kl]));
                max_p = std::max(max_p, lmopair_to_paos_[kl].size());
            }
        }

        // The half transform (Q_{ij}|a_{ij} u) survives the metric transform
        // and the construction of both orientations of K_iovv_partial.
        const size_t ext = paos.size();
        const size_t transform = q * (1 + 4 * (o + v) + ov + vv) + p * ext + (strong ? q * v * ext : 0);
        eri_buffer = std::max(eri_buffer, transform + q * q + std::max({q * ov, q * vv, 2 * ov * ext}));
        if (!strong) continue;
        qov += q * ov;  // B^{Q_{ij}}_{k_{ij} a_{ij}}
        qvv += q * vv;  // B^{Q_{ij}}_{a_{ij} b_{ij}}
        max_qov = std::max(max_qov, q * ov);
        max_qvv = std::max(max_qvv, q * vv);
        max_qov_vv = std::max(max_qov_vv, q * (ov + 2 * vv));

        // B, Fbc'', spin masks and rectangular pair projections. The
        // semi-direct path first forms S_uv X_ij, then extracts the kl rows.
        const size_t grouped = (ro ? 7 : 5) * vv + (ro ? 4 : 2) * max_v * v + 2 * max_v * max_v;
        contraction = std::max(contraction, grouped);
        semidirect = std::max(semidirect, std::max(ext * (p + v), grouped + (ext + max_p) * v));
    }

    const size_t occupied = spins * naocc * naocc;
    fock += occupied + (ro ? 4 : 1) * singles;  // Fkj, Fai and the RO Fia energy blocks
    if (ro) {
        // Spin-resolved PAO Fock matrices and bare LMO-PAO energy blocks.
        const size_t npao = C_pao_->ncol();
        fock += 2 * npao * (npao + naocc);
    }
    fock_temp += occupied + spins * singles;
    // beta_{ij}^{kl}, gamma_{ki}^{ac}, delta_{ik}^{ac} and Fkj'' coexist in R2.
    // RO has four gamma, four delta and four barred delta blocks.
    const size_t residual_temp = beta + (ro ? 12 : 2) * doubles + occupied;
    // Relative to the RO right solve, Lambda additionally retains dE2,
    // two F''_ab, four gamma and four delta adjoints (delta_bar merged),
    // Fbar_kc, dFki, dFbar_ki and the left singles. Allow for a second
    // reshaped K_ivvv and live projections on each worker.
    const size_t ro_lambda = ro && lambda_requested_
        ? 13 * doubles + projected + 3 * occupied + 6 * singles + nthreads * contraction : 0;
    const size_t amplitudes = 2 * selector + (ro ? 3 * selector : 0);
    // T1, R1 and per-thread R1 buffers, R2 and Rn2, plus the RO T2 spin blocks.
    const size_t iteration = projected + (2 + nthreads) * spins * singles + 2 * spin_pairs * doubles +
                             (ro ? 3 * (doubles + weak_extra) : 0);
    // Only strong-pair doubles (always in the small CC PNO frame) enter DIIS.
    // Include both flattened vectors and the two largest clones used by the DIIS dot product.
    size_t completion = 0;
    if (schur_) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const size_t v = n_pno_[ij], V = X_pno_large_[ij]->ncol();
            if (i <= j) completion += V * (lmopair_to_paos_[ij].size() + v);
            completion += v * v + (2 + spin_pairs) * V * V;
            if (lambda_requested_ && R_sc_mp2_[ij]) completion += 2 * V * V;
            if (ro) eri_buffer = std::max(eri_buffer, 3 * V * lmopair_to_ribfs_[ij].size());
        }
    }
    const size_t diis_size = spins * singles + spin_pairs * strong_doubles;
    const size_t history = 2 * diis_size * std::max(0, options_.get_int("DIIS_MAX_VECS"));
    const size_t limit = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t common = df + pno + eri + amplitudes + completion;

    // Honor explicit storage requests. Try semi-direct overlaps before
    // disk, and test each DF block independently since unpacking costs RAM.
    const bool low = options_.get_bool("LOW_MEMORY_OVERLAP");
    const bool disk_ia = options_.get_bool("WRITE_QIA_PNO");
    const bool disk_ab = options_.get_bool("WRITE_QAB_PNO");
    size_t build = 0, project = 0, solve = 0, overlap = 0, reload = 0;
    ccsd_peak_memory_doubles_ = std::numeric_limits<size_t>::max();
    // The three bits add semi-direct overlaps, disk Qma and disk Qab, in that order.
    for (int mode = 0; mode < (toggle_memory_ ? 8 : 1); ++mode) {
        const bool direct = low || (mode & 1);
        const bool write_ia = disk_ia || (mode & 2);
        const bool write_ab = disk_ab || (mode & 4);
        const size_t stored = (write_ia ? 0 : qov) + (write_ab ? 0 : qvv);
        // QIA_PNO loads first. Its unpacked matrices survive the QAB_PNO read.
        size_t read_buffer = write_ia ? 2 * max_qov : 0;
        if (write_ab) read_buffer = std::max(read_buffer, write_ia ? max_qov_vv : 2 * max_qvv);
        const size_t cached = overlaps + (direct ? 0 : general_overlaps);
        const size_t scratch = nthreads * (read_buffer + (direct ? std::max(contraction, semidirect) : contraction));
        // Higher ranks supply their own projected singles, residuals and DIIS.
        const size_t baseline = common + stored + cached + dressed + fock;
        const size_t workspace = std::max(fock_temp, residual_temp) + scratch;
        const size_t integral_peak = common + stored + metric + nthreads * eri_buffer;
        const size_t overlap_peak = common + stored + cached + nthreads * overlap_buffer;
        const size_t iteration_peak = baseline + iteration + history + ro_lambda +
                                      std::max(workspace, 4 * diis_size);
        const size_t peak = std::max({integral_peak, overlap_peak, iteration_peak});
        if (peak >= ccsd_peak_memory_doubles_) continue;
        low_memory_overlap_ = direct;
        write_qia_pno_ = write_ia;
        write_qab_pno_ = write_ab;
        overlap = cached;
        reload = read_buffer;
        build = integral_peak;
        project = overlap_peak;
        solve = iteration_peak;
        ccsd_baseline_memory_doubles_ = baseline;
        ccsd_iteration_workspace_doubles_ = workspace;
        ccsd_peak_memory_doubles_ = peak;
        if (peak <= limit) break;
    }

    outfile->Printf("\n  ==> %sDLPNO-CCSD Memory Estimate <==\n\n", ro ? "RO-" : "");
    outfile->Printf("    Numerical storage for %zu threads, excluding allocator and library overhead.\n", nthreads);
    outfile->Printf("    Storage selection: %s\n\n", toggle_memory_ ? "automatic (90% limit)" : "manual");
    print_memory_line("LMO/PAO matrices, DF metric and sparse integrals", df);
    print_memory_line("PNO coefficients and orbital energies", pno);
    print_memory_line("PNO integrals including non-projected J and K", eri);
    if (schur_) print_memory_line("Two-space PNO transforms, amplitudes and integrals", completion);
    print_memory_line("MP2 amplitudes and spin copies before iteration", amplitudes);
    print_memory_line("(Q|ma) in RAM", write_qia_pno_ ? 0 : qov);
    print_memory_line("(Q|ab) in RAM", write_qab_pno_ ? 0 : qvv);
    print_memory_line("Integral build only / metric cache and workspace", metric + nthreads * eri_buffer);
    print_memory_line("Overlap build only / transformation workspace", nthreads * overlap_buffer);
    print_memory_line("Stored PNO overlaps (Eq. 65)", overlap);
    print_memory_line("Iterations / dressed DF and Fock (Eqs. 91-101)", dressed + fock);
    print_memory_line("Iterations / amplitudes, projections and residuals", iteration);
    if (ro_lambda) print_memory_line("RO Lambda / additional storage bound", ro_lambda);
    print_memory_line("Iterations / DIIS history (maximum)", history);
    print_memory_line("Iterations / Fock or residual workspace", ccsd_iteration_workspace_doubles_);
    print_memory_line("  Disk read buffers included in contractions", nthreads * reload);
    print_memory_line("Iterations / DIIS packing and dot products", 4 * diis_size);
    outfile->Printf("\n    Peaks include only the workspace needed at each stage.\n");
    print_memory_line("Integral build peak", build);
    print_memory_line("Overlap build peak", project);
    print_memory_line("CCSD iteration peak", solve);
    print_memory_line("Estimated peak", ccsd_peak_memory_doubles_);
    print_memory_line("Available memory", memory_ / sizeof(double));
    outfile->Printf("\n    S(ij,kl) = %-11s  (Q|ma) = %-4s  (Q|ab) = %s\n\n",
                    low_memory_overlap_ ? "semi-direct" : "in-core", write_qia_pno_ ? "disk" : "RAM",
                    write_qab_pno_ ? "disk" : "RAM");
    if (ccsd_peak_memory_doubles_ > limit) {
        if (toggle_memory_) throw PSIEXCEPTION("DLPNO-CCSD requires more than 90% of available memory.");
        outfile->Printf("    Warning: estimate exceeds 90%% of available memory. Keeping requested storage modes.\n\n");
    }
}

double DLPNOCCSD::compute_mp2_singles_energy(int i, const SharedMatrix& X_virtual,
                                             const SharedVector& epsilon_virtual) const {
    // Manuscript Eq. 20. At a non-Brillouin reference, the first-order singles amplitudes are
    // t_i^a = F_ia / (F_ii - epsilon_a). Their contribution is therefore
    // 2 sum_a |F_ia|^2 / (F_ii - epsilon_a) for a closed shell. X_virtual maps
    // the PAOs of diagonal pair ii into the orthonormal virtual subspace in
    // which epsilon_virtual is diagonal.
    const int ii = i_j_to_ij_[i][i];
    auto Fia_pao =
        submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>{i}, lmopair_to_paos_[ii]);
    auto Fia = linalg::doublet(Fia_pao, X_virtual);

    double energy = 0.0;
    for (int a = 0; a < Fia->ncol(); ++a) {
        const double denominator = F_lmo_->get(i, i) - epsilon_virtual->get(a);
        if (std::fabs(denominator) > 1.0e-12) {
            const double fia = Fia->get(0, a);
            energy += 2.0 * fia * fia / denominator;
        }
    }
    return energy;
}

// Form X^T (i_qa^T j_qa) X in the lower-cost order for both spin cases.
static SharedMatrix pair_exchange(const SharedMatrix& i_qa, const SharedMatrix& j_qa, const SharedMatrix& X_pao_ij) {
    const size_t npao = X_pao_ij->nrow(), naux = i_qa->nrow(), nvir = X_pao_ij->ncol();
    if (naux * nvir * (2 * npao + nvir) < npao * (naux * npao + npao * nvir + nvir * nvir))
        return linalg::doublet(linalg::doublet(i_qa, X_pao_ij), linalg::doublet(j_qa, X_pao_ij), true, false);
    return linalg::triplet(X_pao_ij, linalg::doublet(i_qa, j_qa, true, false), X_pao_ij, true, false, false);
}

// Only the selected rows and columns enter the pair energy test (Jiang Eq. 61).
// Delta E_ij(a) = K_ij^{aa} Tt_ij^{aa} + sum_{b in a_curr} (K_ij^{ab} Tt_ij^{ab} + K_ij^{ba} Tt_ij^{ba})
static double pno_energy_increment(int a, const std::vector<int>& a_curr, const SharedMatrix& X_pno_ij,
                                   const SharedMatrix& K_ij, const SharedMatrix& Tt_ij, SharedMatrix& K_pno,
                                   SharedMatrix& Tt_pno) {
    if (!K_pno || a >= K_pno->ncol()) {
        Dimension zero(1), end(1);
        end.fill(std::min<int>(X_pno_ij->ncol(), std::max(16, 2 * (a + 1))));
        SharedMatrix X_pno = X_pno_ij->get_block({zero, X_pno_ij->rowspi()}, {zero, end});
        K_pno = linalg::triplet(X_pno, K_ij, X_pno, true, false, false);
        Tt_pno = linalg::triplet(X_pno, Tt_ij, X_pno, true, false, false);
    }
    double de_pno = (*K_pno)(a, a) * (*Tt_pno)(a, a);
    for (const int b : a_curr)
        de_pno += (*K_pno)(a, b) * (*Tt_pno)(a, b) + (*K_pno)(b, a) * (*Tt_pno)(b, a);
    return de_pno;
}

template<bool crude> std::vector<double> DLPNOCCSD::compute_pair_energies() {
    /*
        If crude, runs semicanonical (non-iterative) MP2
        If non-crude, computes PNOs (through PNO transform), runs full iterative LMP2
    */

    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();

    const int MIN_PNOS = options_.get_int("MIN_PNOS");

    std::vector<double> e_ijs(n_lmo_pairs);
    std::vector<double> de_pno_singles(n_lmo_pairs, 0.0);

    if constexpr (crude) {
        outfile->Printf("\n  ==> Semi-Canonical MP2 Pair Prescreening <==\n\n");
    }

    if constexpr (!crude) {
        outfile->Printf("\n  ==> Forming Pair Natural Orbitals (for LMP2) <==\n");

        K_iajb_.resize(n_lmo_pairs);
        T_iajb_.resize(n_lmo_pairs);
        Tt_iajb_.resize(n_lmo_pairs);
        X_pno_.resize(n_lmo_pairs);
        e_pno_.resize(n_lmo_pairs);

        n_pno_.resize(n_lmo_pairs);
        occ_pno_.resize(n_lmo_pairs);
        trace_pno_.resize(n_lmo_pairs);
        e_ratio_pno_.resize(n_lmo_pairs);
        de_pno_.resize(n_lmo_pairs);
    }

    auto canonical_pao_ij = pair_pao_cache();

    // Step 1: compute SC-LMP2 pair energies
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        //                                                   //
        // ==> Assemble (ia|jb) for pair ij in PAO basis <== //
        //                                                   //

        // number of PAOs in the pair domain (before removing linear dependencies)
        const int npao_ij = lmopair_to_paos_[ij].size();  // X_pao_ij->rowspi(0);

        // number of auxiliary basis in the domain
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        auto i_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);
        auto j_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);

        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            int q = lmopair_to_ribfs_[ij][q_ij];
            int centerq = ribasis_->function_to_center(q);
            for (int a_ij = 0; a_ij < npao_ij; a_ij++) {
                int a = lmopair_to_paos_[ij][a_ij];
                i_qa->set(q_ij, a_ij, qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][a]));
                j_qa->set(q_ij, a_ij, qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][a]));
            }
        }

        auto A_solve = submatrix_rows_and_cols(*full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);
        C_DGESV_wrapper(A_solve, i_qa);

        // ==> Canonicalize PAOs of pair ij <== //
        const auto [X_pao_ij, e_pao_ij] =
            canonical_pao_ij[ij].first ? canonical_pao_ij[ij] : canonical_paos(lmopair_to_paos_[ij], F_pao_);

        auto K_pao_ij = pair_exchange(i_qa, j_qa, X_pao_ij);

        // number of PAOs in the domain after removing linear dependencies
        int npao_can_ij = X_pao_ij->ncol();
        auto T_pao_ij = K_pao_ij->clone();
        for (int a = 0; a < npao_can_ij; ++a) {
            for (int b = 0; b < npao_can_ij; ++b) {
                T_pao_ij->set(a, b, T_pao_ij->get(a, b) /
                                        (-e_pao_ij->get(b) + -e_pao_ij->get(a) + F_lmo_->get(i, i) + F_lmo_->get(j, j)));
            }
        }

        // Compute semi-canonical MP2 pair energy using PAOs
        size_t nvir_ij = K_pao_ij->nrow();

        auto Tt_pao_ij = T_pao_ij->clone();
        Tt_pao_ij->scale(2.0);
        Tt_pao_ij->subtract(T_pao_ij->transpose());

        // MP2 energy of this LMO pair before transformation to PNOs. For a
        // non-Brillouin reference, assign the F_ia term in manuscript Eq. 20
        // to diagonal pair ii; diagonal pairs are retained unconditionally.
        const double e_ij_doubles_initial = K_pao_ij->vector_dot(Tt_pao_ij);
        const double e_ij_singles_initial =
            (i == j) ? compute_mp2_singles_energy(i, X_pao_ij, e_pao_ij) : 0.0;
        const double e_ij_initial = e_ij_doubles_initial + e_ij_singles_initial;

        e_ijs[ij] = e_ij_initial;
        if (i < j) {
            e_ijs[ji] = e_ij_initial;
        }

        if constexpr (crude) {
            if (schur_ && i != j && std::fabs(e_ij_initial) < T_CUT_PAIRS_MP2_) {
                dress_screened_pair(ij, X_pao_ij, e_pao_ij, T_pao_ij);
                Tt_pao_ij->copy(T_pao_ij);
                Tt_pao_ij->scale(2.0);
                Tt_pao_ij->subtract(T_pao_ij->transpose());
                e_ijs[ij] = e_ijs[ji] = K_pao_ij->vector_dot(Tt_pao_ij);
                de_sc_dipole_[ij] = de_sc_dipole_[ji] = e_ijs[ij] - e_ij_initial;
            }
        }

        // Compute PNOs in the non-crude prescreening step :)
        if constexpr (!crude) {
            //                                           //
            // ==> Canonical PAOs  to Canonical PNOs <== //
            //                                           //

            // PNOs defined in (DOI: 10.1063/1.3086717), EQ 17 through EQ 24

            // Construct pair density from amplitudes
            auto D_ij = linalg::doublet(Tt_pao_ij, T_pao_ij, false, true);
            D_ij->add(linalg::doublet(Tt_pao_ij, T_pao_ij, true, false));
            if (i == j) D_ij->scale(0.5);

            // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
            auto X_pno_ij = std::make_shared<Matrix>("eigenvectors", nvir_ij, nvir_ij);
            Vector pno_occ("eigenvalues", nvir_ij);
            D_ij->diagonalize(*X_pno_ij, pno_occ, descending);

            double t_cut_scale = 1.0;
            if (i == j) t_cut_scale *= T_CUT_PNO_DIAG_SCALE_;
            if (i < ncore_ || j < ncore_) t_cut_scale *= T_CUT_PNO_CORE_SCALE_;

            double occ_total = 0.0;
            for (size_t a = 0; a < nvir_ij; ++a) {
                occ_total += pno_occ.get(a);
            }

            double e_pno = 0.0;
            double occ_pno = 0.0;

            int nvir_ij_final = 0;
            std::vector<int> a_curr;
            SharedMatrix K_pno_init, Tt_pno_init;
            double de_pno = 0.0;

            for (size_t a = 0; a < nvir_ij; ++a) {
                if (fabs(pno_occ.get(a)) >= t_cut_scale * T_CUT_PNO_MP2_ || occ_pno / occ_total < T_CUT_TRACE_MP2_ ||
                        std::fabs(e_pno) < T_CUT_ENERGY_MP2_ * std::fabs(e_ij_doubles_initial) || a < MIN_PNOS) {
                    // The initial selector tests the energy one retained orbital behind.
                    e_pno += de_pno;
                    de_pno = pno_energy_increment(a, a_curr, X_pno_ij, K_pao_ij, Tt_pao_ij, K_pno_init, Tt_pno_init);

                    // Trace criteria
                    occ_pno += pno_occ.get(a);

                    // Add PNO to list
                    a_curr.push_back(a);
                    nvir_ij_final++;
                }
            }

            // Make sure there is at least one PNO per pair :)
            nvir_ij_final = std::max(1, nvir_ij_final);

            Dimension zero(1);
            Dimension dim_final(1);
            dim_final.fill(nvir_ij_final);

            // This transformation gives orbitals that are orthonormal but not canonical
            X_pno_ij = X_pno_ij->get_block({zero, X_pno_ij->rowspi()}, {zero, dim_final});
            pno_occ = pno_occ.get_block({zero, dim_final});

            SharedMatrix pno_canon;
            SharedVector e_pno_ij;
            auto F_pao_ij = std::make_shared<Matrix>(nvir_ij, nvir_ij);
            F_pao_ij->set_diagonal(e_pao_ij);
            std::tie(pno_canon, e_pno_ij) = canonicalizer(X_pno_ij, F_pao_ij);

            // This transformation gives orbitals that are orthonormal and canonical
            X_pno_ij = linalg::doublet(X_pno_ij, pno_canon, false, false);

            auto K_pno_ij = linalg::triplet(X_pno_ij, K_pao_ij, X_pno_ij, true, false, false);
            auto T_pno_ij = linalg::triplet(X_pno_ij, T_pao_ij, X_pno_ij, true, false, false);
            auto Tt_pno_ij = linalg::triplet(X_pno_ij, Tt_pao_ij, X_pno_ij, true, false, false);

            X_pno_ij = linalg::doublet(X_pao_ij, X_pno_ij, false, false);

            // MP2 energy after PNO truncation. The singles term is recomputed
            // in the canonical retained PNO subspace, following the same
            // semicanonical treatment used by the ROHF implementation.
            const double e_ij_doubles_trunc = K_pno_ij->vector_dot(Tt_pno_ij);
            const double e_ij_singles_trunc =
                (i == j) ? compute_mp2_singles_energy(i, X_pno_ij, e_pno_ij) : 0.0;
            const double e_ij_trunc = e_ij_doubles_trunc + e_ij_singles_trunc;

            // Manuscript Eq. 20: the lost F_ia energy contributes to the PNO
            // truncation correction only for diagonal pairs.
            const double de_pno_ij = e_ij_initial - e_ij_trunc;
            de_pno_singles[ij] = e_ij_singles_initial - e_ij_singles_trunc;

            // Set values for relavant PNO-related quantities
            K_iajb_[ij] = K_pno_ij;
            T_iajb_[ij] = T_pno_ij;
            Tt_iajb_[ij] = Tt_pno_ij;
            X_pno_[ij] = X_pno_ij;
            e_pno_[ij] = e_pno_ij;
            n_pno_[ij] = X_pno_ij->ncol();
            occ_pno_[ij] = pno_occ.get(n_pno_[ij] - 1);
            trace_pno_[ij] = occ_pno / occ_total;
            e_ratio_pno_[ij] =
                std::fabs(e_ij_initial) > 1.0e-16 ? e_ij_trunc / e_ij_initial : 1.0;
            de_pno_[ij] = de_pno_ij;

            // account for symmetry
            if (i < j) {
                K_iajb_[ji] = K_iajb_[ij]->transpose();
                T_iajb_[ji] = T_iajb_[ij]->transpose();
                Tt_iajb_[ji] = Tt_iajb_[ij]->transpose();
                X_pno_[ji] = X_pno_[ij];
                e_pno_[ji] = e_pno_[ij];
                n_pno_[ji] = n_pno_[ij];
                occ_pno_[ji] = occ_pno_[ij];
                trace_pno_[ji] = trace_pno_[ij];
                e_ratio_pno_[ji] = e_ratio_pno_[ij];
                de_pno_[ji] = de_pno_ij;
            }
        }
    } // end for (ij pairs)

    if constexpr (!crude) {
        // Print out PNO domain information
        int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
        double occ_number_total = 0.0, occ_number_min = 2.0, occ_number_max = 0.0;
        double trace_total = 0.0, trace_min = 1.0, trace_max = 0.0;
        double energy_total = 0.0, energy_min = 1.0, energy_max = 0.0;
        de_pno_total_ = 0.0;
        de_pno_singles_total_ = 0.0;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            pno_count_total += n_pno_[ij];
            pno_count_min = std::min(pno_count_min, n_pno_[ij]);
            pno_count_max = std::max(pno_count_max, n_pno_[ij]);

            occ_number_total += occ_pno_[ij];
            occ_number_min = std::min(occ_number_min, occ_pno_[ij]);
            occ_number_max = std::max(occ_number_max, occ_pno_[ij]);

            trace_total += trace_pno_[ij];
            trace_min = std::min(trace_min, trace_pno_[ij]);
            trace_max = std::max(trace_max, trace_pno_[ij]);

            energy_total += e_ratio_pno_[ij];
            energy_min = std::min(energy_min, e_ratio_pno_[ij]);
            energy_max = std::max(energy_max, e_ratio_pno_[ij]);

            de_pno_total_ += de_pno_[ij];
            de_pno_singles_total_ += de_pno_singles[ij];
        }

        outfile->Printf("  \n");
        outfile->Printf("    Natural Orbitals per Local MO pair:\n");
        outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
        outfile->Printf("      Min: %3d NOs \n", pno_count_min);
        outfile->Printf("      Max: %3d NOs \n\n", pno_count_max);

        outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_number_total / n_lmo_pairs);
        outfile->Printf("      Min Occ Number Tol: %.3e \n", occ_number_min);
        outfile->Printf("      Max Occ Number Tol: %.3e \n\n", occ_number_max);

        outfile->Printf("      Avg Trace Sum: %.6f \n", trace_total / n_lmo_pairs);
        outfile->Printf("      Min Trace Sum: %.6f \n", trace_min);
        outfile->Printf("      Max Trace Sum: %.6f \n\n", trace_max);

        outfile->Printf("      Avg Energy Ratio: %.6f \n", energy_total / n_lmo_pairs);
        outfile->Printf("      Min Energy Ratio: %.6f \n", energy_min);
        outfile->Printf("      Max Energy Ratio: %.6f \n\n", energy_max);

        outfile->Printf("    PNO truncation energy            = %.12f\n", de_pno_total_);
        outfile->Printf("      Singles Fock part              = %.12f\n", de_pno_singles_total_);
    }

    return e_ijs;
}

std::vector<double> DLPNOCCSD::pno_lmp2_iterations(const std::vector<SharedMatrix>& adjoint_source) {
    /* Code borrowed and adapted from Zach Glick's DLPNO-MP2 */

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();

    // A is self-adjoint in the ordered-pair metric. Use the same two Fock
    // sums, overlap screens, preconditioner and DIIS for A^T Z = -dL/dM.
    const bool adjoint = !adjoint_source.empty();
    const auto& X = adjoint ? X_pno_large_ : X_pno_;
    const auto& eps = adjoint ? e_pno_large_ : e_pno_;
    const auto& source = adjoint ? adjoint_source : K_iajb_;
    auto& T = adjoint ? lambda_iajb_large_ : T_iajb_;
    std::vector<int> rank(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) rank[ij] = X[ij]->ncol();
    const char* label = adjoint ? "Lambda-PNO-LMP2" : "PNO-LMP2";
    outfile->Printf("\n  ==> %s Memory Estimate <== \n\n", label);

    const double F_CUT_MP2 = options_.get_double("F_CUT");

    size_t pno_transform_memory = 0, amplitude_memory = 0, pno_overlap_memory = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pno_transform_memory, amplitude_memory, pno_overlap_memory)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t npno_ij = rank[ij];
        amplitude_memory += npno_ij * npno_ij;
        if (i > j) continue;
        pno_transform_memory += (lmopair_to_paos_[ij].size() + 1) * npno_ij;

        for (int k = 0; k < naocc; ++k) {
            int kj = i_j_to_ij_[k][j];
            int ik = i_j_to_ij_[i][k];

            if (kj != -1 && i != k && fabs(F_lmo_->get(i, k)) > F_CUT_MP2) {
                pno_overlap_memory += npno_ij * rank[kj];
            }
            if (i != j && ik != -1 && j != k && fabs(F_lmo_->get(k, j)) > F_CUT_MP2) {
                pno_overlap_memory += npno_ij * rank[ik];
            }
        }
    }

    // PNO-LMP2 extrapolates all ordered pairs, before the strong-pair screen.
    const auto R_sc = schur_ && !adjoint ? screened_pair_residual() : std::vector<SharedMatrix>{};
    size_t frozen = 0;
    for (const auto& R : R_sc)
        if (R) frozen += static_cast<size_t>(R->nrow()) * R->ncol();
    if (lambda_requested_) frozen *= 2;  // Also retain the dipole direction.
    if (adjoint) {
        for (const auto& R : R_sc_mp2_)
            if (R) frozen += 2 * static_cast<size_t>(R->nrow()) * R->ncol();
    }
    if (schur_) print_memory_line("Frozen SC-LMP2 contributions to R2", frozen);
    const size_t df = df_memory();
    const size_t history = 2 * amplitude_memory * std::max(0, options_.get_int("DIIS_MAX_VECS"));
    const size_t total_memory = df + frozen + pno_transform_memory + pno_overlap_memory + 8 * amplitude_memory + history;
    print_memory_line("LMO/PAO matrices, metric and occupied DF blocks", df);
    print_memory_line("PNO coefficients and orbital energies", pno_transform_memory);
    print_memory_line("Pair integrals, T, U and residuals", 4 * amplitude_memory);
    print_memory_line("PNO overlaps", pno_overlap_memory);
    print_memory_line("DIIS history (maximum)", history);
    print_memory_line("DIIS packing and dot products", 4 * amplitude_memory);
    print_memory_line("Estimated iteration peak", total_memory);
    print_memory_line("Available memory", memory_ / sizeof(double));
    if (total_memory > 0.9 * memory_ / sizeof(double)) {
        if (toggle_memory_) throw PSIEXCEPTION("PNO-LMP2 requires more than 90% of available memory.");
        outfile->Printf("    Warning: estimate exceeds 90%% of available memory.\n");
    }

    // => Form PNO overlap integrals for preceding DLPNO-MP2 iterations

    std::vector<std::vector<SharedMatrix>> S_pno_ij_ik(n_lmo_pairs);
    std::vector<std::vector<SharedMatrix>> S_pno_ij_kj(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        if (i > j) continue;

        S_pno_ij_ik[ij].resize(naocc);
        S_pno_ij_kj[ij].resize(naocc);

        std::vector<std::pair<int, SharedMatrix*>> overlaps;
        for (int k = 0; k < naocc; ++k) {
            int kj = i_j_to_ij_[k][j];
            int ik = i_j_to_ij_[i][k];

            if (kj != -1 && i != k && fabs(F_lmo_->get(i, k)) > F_CUT_MP2) {
                overlaps.emplace_back(kj, &S_pno_ij_kj[ij][k]);
            }
            if (i != j && ik != -1 && j != k && fabs(F_lmo_->get(k, j)) > F_CUT_MP2) {
                overlaps.emplace_back(ik, &S_pno_ij_ik[ij][k]);
            }
        } // end k
        project_pno_row(ij, X, overlaps);
        if (i == j) S_pno_ij_ik[ij] = S_pno_ij_kj[ij];
    } // end ij

    // Store the energy for each pair (used to filter out strong and weak pairs later)
    std::vector<double> e_ijs(n_lmo_pairs);

    // The doubles amplitudes below are optimized iteratively, whereas the
    // non-Brillouin MP2 singles amplitudes are semicanonical and independent
    // for every occupied orbital (manuscript Eq. 20). Associate each retained
    // singles contribution with diagonal pair ii so pair-energy bookkeeping
    // remains unchanged elsewhere.
    std::vector<double> e_lmp2_singles_ii(n_lmo_pairs, 0.0);
    double e_lmp2_singles = 0.0;
#pragma omp parallel for reduction(+ : e_lmp2_singles)
    for (int i = 0; i < (adjoint ? 0 : naocc); ++i) {
        const int ii = i_j_to_ij_[i][i];
        const double e_ia = compute_mp2_singles_energy(i, X[ii], eps[ii]);
        e_lmp2_singles_ii[ii] = e_ia;
        e_lmp2_singles += e_ia;
    }
    if (!adjoint) e_lmp2_singles_ = e_lmp2_singles;

    // => Computing Truncated LMP2 energies (basically running DLPNO-MP2 here)

    if (adjoint)
        outfile->Printf("\n  ==> PNO-LMP2 adjoint (strong and weak pairs) <==\n\n");
    else
        outfile->Printf("\n  ==> Iterative Local MP2 with Pair Natural Orbitals (PNOs) <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", 0.01 * options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", 0.01 * options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                      %16s    Delta E    Max RMS   Time (s)\n",
                    adjoint ? "Pseudoenergy" : "Corr. Energy");

    std::vector<SharedMatrix> R_iajb(n_lmo_pairs);

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, r_curr = 0.0;
    bool e_converged = false, r_converged = false;
    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "LMP2 DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::InCore);

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

        // Calculate residuals from current amplitudes
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (i > j) continue;

            R_iajb[ij] = std::make_shared<Matrix>("Residual", rank[ij], rank[ij]);

            if (rank[ij] == 0) continue;

            for (int a = 0; a < rank[ij]; ++a) {
                for (int b = 0; b < rank[ij]; ++b) {
                    R_iajb[ij]->set(a, b,
                                    source[ij]->get(a, b) +
                                        (eps[ij]->get(a) + eps[ij]->get(b) - F_lmo_->get(i, i) - F_lmo_->get(j, j)) *
                                            T[ij]->get(a, b));
                }
            }

            if (!R_sc.empty() && R_sc[ij]) R_iajb[ij]->add(R_sc[ij]);

            for (int k = 0; k < naocc; ++k) {
                int kj = i_j_to_ij_[k][j];
                int ik = i_j_to_ij_[i][k];

                if (kj != -1 && i != k && fabs(F_lmo_->get(i, k)) > F_CUT_MP2 && rank[kj] > 0) {
                    const auto& S_ij_kj = S_pno_ij_kj[ij][k];
                    R_iajb[ij]->axpy(-F_lmo_->get(i, k),
                                     linalg::triplet(S_ij_kj, T[kj], S_ij_kj, false, false, true));
                }
                if (ik != -1 && j != k && fabs(F_lmo_->get(k, j)) > F_CUT_MP2 && rank[ik] > 0) {
                    const auto& S_ij_ik = S_pno_ij_ik[ij][k];
                    R_iajb[ij]->axpy(-F_lmo_->get(k, j),
                                     linalg::triplet(S_ij_ik, T[ik], S_ij_ik, false, false, true));
                }
            }

            R_iajb_rms[ij] = R_iajb[ij]->rms();

            if (i < j) {
                int ji = ij_to_ji_[ij];
                R_iajb[ji] = R_iajb[ij]->transpose();
                R_iajb_rms[ji] = R_iajb_rms[ij];
            }
        }

// use residuals to get next amplitudes
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            for (int a = 0; a < rank[ij]; ++a) {
                for (int b = 0; b < rank[ij]; ++b) {
                    T[ij]->add(a, b, -R_iajb[ij]->get(a, b) / ((eps[ij]->get(a) + eps[ij]->get(b)) -
                                                                    (F_lmo_->get(i, i) + F_lmo_->get(j, j))));
                }
            }
        }

        // DIIS extrapolation
        auto T_iajb_flat = flatten_mats(T);
        auto R_iajb_flat = flatten_mats(R_iajb);

        if (iteration == 1) {
            diis.set_error_vector_size(R_iajb_flat.get());
            diis.set_vector_size(T_iajb_flat.get());
        }

        diis.add_entry(R_iajb_flat.get(), T_iajb_flat.get());
        diis.extrapolate(T_iajb_flat.get());

        copy_flat_mats(T_iajb_flat, T);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < (adjoint ? 0 : n_lmo_pairs); ++ij) {
            Tt_iajb_[ij]->copy(T[ij]);
            Tt_iajb_[ij]->scale(2.0);
            Tt_iajb_[ij]->subtract(T[ij]->transpose());
        }

        // evaluate convergence using current amplitudes and residuals
        e_prev = e_curr;
        e_curr = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {

            e_ijs[ij] = adjoint ? 0.5 * source[ij]->vector_dot(T[ij])
                                : K_iajb_[ij]->vector_dot(Tt_iajb_[ij]) + e_lmp2_singles_ii[ij];
            e_curr += e_ijs[ij];
        }

        r_curr = *max_element(R_iajb_rms.begin(), R_iajb_rms.end());

        r_converged = (fabs(r_curr) < 0.01 * options_.get_double("R_CONVERGENCE"));
        e_converged = (fabs(e_curr - e_prev) < 0.01 * options_.get_double("E_CONVERGENCE"));

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n", label, iteration, e_curr, e_curr - e_prev, r_curr, elapsed.count());

        iteration++;

        if (iteration > max_iteration + 1) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    // The raw PNO-LMP2 energy contains both the iterated pair-doubles energy
    // and the retained semicanonical F_ia singles energy.
    if (adjoint)
        set_scalar_variable("DLPNO MP2 ADJOINT MAX RMS", r_curr);
    else
        e_lmp2_ = e_curr;

    return e_ijs;
}

// The second PNO diagonalization is inside the first space. Thus U^T U = I
// and U^T T_MP2_large U = T_MP2_small. Only the CC increment is lifted.
// For RO, append the SOMO identity to U and keep the semi-internal blocks
// of the spin solver. The frozen MP2 complement is purely external.
void DLPNOCCSD::lift_doubles(const std::vector<SharedMatrix>& small, std::vector<SharedMatrix>& large, int spin) {
    large.resize(small.size());
    const int nbocc = nbeta_ - nfrzc();
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < small.size(); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& U = U_ij_[ij];
        const auto& S = T_iajb_mp2_small_[ij];
        const auto& L = T_iajb_mp2_large_[ij];
        auto delta = small[ij]->clone();
        const bool same = spin == 0 || spin == 2;
        const bool allowed = spin < 0 || spin == 0 || (j < nbocc && (spin == 1 || i < nbocc));
        if (allowed) {
            for (int a = 0; a < S->nrow(); ++a)
                for (int b = 0; b < S->ncol(); ++b)
                    (*delta)(a, b) -= (*S)(a, b) - (same ? (*S)(b, a) : 0.0);
        }
        large[ij] = linalg::triplet(U, delta, U, false, false, true);
        if (allowed) {
            for (int a = 0; a < L->nrow(); ++a)
                for (int b = 0; b < L->ncol(); ++b)
                    (*large[ij])(a, b) += (*L)(a, b) - (same ? (*L)(b, a) : 0.0);
        }
    }
}

// Jiang 2024 Eq. 102 in the first PNO frame. Project the diagonal singles
// directly, since projection via the truncated ij frame loses components.
double DLPNOCCSD::large_pair_energy(int ij, const SharedMatrix& T, const SharedMatrix& ti,
                                    const SharedMatrix& tj, int spin) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
    const auto S_i = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
    const auto S_j = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
    const auto t_i = linalg::triplet(X_pno_large_[ij], S_i, linalg::doublet(X_pno_[ii], ti), true, false, false);
    const auto t_j = linalg::triplet(X_pno_large_[ij], S_j, linalg::doublet(X_pno_[jj], tj), true, false, false);
    const auto& K = K_iajb_large_[ij];
    const bool same = spin == 0 || spin == 2;
    const int external = T->nrow() - (nalpha_ - nbeta_);
    double energy = 0.0;
    for (int a = 0; a < T->nrow(); ++a) {
        if ((spin == 0 || spin == 1) && a >= external) continue;
        for (int b = 0; b < T->ncol(); ++b) {
            if (spin == 0 && b >= external) continue;
            const double L = spin < 0 ? 2 * (*K)(a, b) - (*K)(b, a)
                                      : (*K)(a, b) - (same ? (*K)(b, a) : 0.0);
            energy += L * ((same ? 0.25 : 1.0) * (*T)(a, b) +
                           (same ? 0.5 : 1.0) * (*t_i)(a, 0) * (*t_j)(b, 0));
        }
    }
    return energy;
}

// Enter and leave the perturbative (T)/(Q) stages as a unit. The iterative
// higher-rank residuals always see their original small-space matrices.
void DLPNOCCSD::swap_pair_space() {
    if (!schur_) return;
    const bool enter = n_pno_large_.empty();
    if (enter) {
        n_pno_large_.resize(n_pno_.size());
        Tt_iajb_large_.resize(n_pno_.size());
        T_ia_large_.resize(T_ia_.size());
        if (lambda_requested_) {
            // The coupled MP2 adjoint already supplies the completed left doubles.
            lambda_ia_large_.resize(lambda_ia_.size());
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_pno_.size(); ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            n_pno_large_[ij] = X_pno_large_[ij]->ncol();
            auto U = T_iajb_large_[ij]->clone();
            U->scale(2.0);
            U->subtract(T_iajb_large_[ij]->transpose());
            Tt_iajb_large_[ij] = U;
            if (i != j) continue;
            T_ia_large_[i] = linalg::doublet(U_ij_[ij], T_ia_[i]);
            if (lambda_requested_) lambda_ia_large_[i] = linalg::doublet(U_ij_[ij], lambda_ia_[i]);
        }
    }
    X_pno_.swap(X_pno_large_);
    n_pno_.swap(n_pno_large_);
    T_iajb_.swap(T_iajb_large_);
    Tt_iajb_.swap(Tt_iajb_large_);
    T_ia_.swap(T_ia_large_);
    if (lambda_requested_) {
        lambda_ia_.swap(lambda_ia_large_);
        lambda_iajb_.swap(lambda_iajb_large_);
    }
    if (!enter) {
        n_pno_large_.clear();
        Tt_iajb_large_.clear();
        T_ia_large_.clear();
        lambda_ia_large_.clear();
    }
}

void DLPNOCCSD::recompute_pnos() {
    /* Recompute Pair Natural Orbitals for LCCSD iterations */

    if (schur_) {
        if (lambda_requested_) e_pno_large_ = e_pno_;
        X_pno_large_ = X_pno_;
        K_iajb_large_ = K_iajb_;
        T_iajb_mp2_large_ = T_iajb_;
        U_ij_.resize(n_pno_.size());
    }
    timer_on("Compute PNOs (CCSD)");

    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int MIN_PNOS = options_.get_int("MIN_PNOS");

    outfile->Printf("\n  ==> Forming Pair Natural Orbitals (for LCCSD) <==\n");

    double weak_doubles = 0.0;
    std::vector<double> de_pno_singles(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : weak_doubles)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        auto F_pao_ij = submatrix_rows_and_cols(*F_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
        auto F_pno_ij_init = linalg::triplet(X_pno_[ij], F_pao_ij, X_pno_[ij], true, false, false);

        // Construct pair density from amplitudes
        auto D_ij = linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], false, true);
        D_ij->add(linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], true, false));
        if (i == j) D_ij->scale(0.5);

        int nvir_ij = F_pno_ij_init->nrow();

        // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
        auto X_pno_ij = std::make_shared<Matrix>("eigenvectors", nvir_ij, nvir_ij);
        Vector pno_occ("eigenvalues", nvir_ij);
        D_ij->diagonalize(*X_pno_ij, pno_occ, descending);

        double t_cut_scale = 1.0;
        if (i == j) t_cut_scale *= T_CUT_PNO_DIAG_SCALE_;
        if (i < ncore_ || j < ncore_) t_cut_scale *= T_CUT_PNO_CORE_SCALE_;

        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_ij; ++a) {
            occ_total += pno_occ.get(a);
        }

        double e_pno = 0.0;
        const double e_ij_doubles_total = K_iajb_[ij]->vector_dot(Tt_iajb_[ij]);
        const double e_ij_singles_total =
            (i == j) ? compute_mp2_singles_energy(i, X_pno_[ij], e_pno_[ij]) : 0.0;
        double occ_pno = 0.0;

        int nvir_ij_final = 0;
        std::vector<int> a_curr;
        SharedMatrix K_pno_init, Tt_pno_init;

        for (size_t a = 0; a < nvir_ij; ++a) {
            if (fabs(pno_occ.get(a)) >= t_cut_scale * T_CUT_PNO_ || occ_pno / occ_total < T_CUT_TRACE_ ||
                    std::fabs(e_pno) < T_CUT_ENERGY_ * std::fabs(e_ij_doubles_total) || a < MIN_PNOS) {
                e_pno += pno_energy_increment(a, a_curr, X_pno_ij, K_iajb_[ij], Tt_iajb_[ij], K_pno_init, Tt_pno_init);
                a_curr.push_back(a);

                // Trace criteria
                occ_pno += pno_occ.get(a);

                nvir_ij_final++;
            }
        }

        // Make sure there is at least one PNO per pair :)
        nvir_ij_final = std::max(1, nvir_ij_final);

        Dimension zero(1);
        Dimension dim_final(1);
        dim_final.fill(nvir_ij_final);

        // This transformation gives orbitals that are orthonormal but not canonical
        X_pno_ij = X_pno_ij->get_block({zero, X_pno_ij->rowspi()}, {zero, dim_final});
        pno_occ = pno_occ.get_block({zero, dim_final});

        SharedMatrix pno_canon;
        SharedVector e_pno_ij;
        std::tie(pno_canon, e_pno_ij) = canonicalizer(X_pno_ij, F_pno_ij_init);

        // This transformation gives orbitals that are orthonormal and canonical
        X_pno_ij = linalg::doublet(X_pno_ij, pno_canon, false, false);

        auto K_pno_ij = linalg::triplet(X_pno_ij, K_iajb_[ij], X_pno_ij, true, false, false);
        auto T_pno_ij = linalg::triplet(X_pno_ij, T_iajb_[ij], X_pno_ij, true, false, false);
        auto Tt_pno_ij = linalg::triplet(X_pno_ij, Tt_iajb_[ij], X_pno_ij, true, false, false);

        if (schur_) U_ij_[ij] = U_ij_[ji] = X_pno_ij;
        // New PNO transformation matrix
        X_pno_ij = linalg::doublet(X_pno_[ij], X_pno_ij, false, false);

        const double e_ij_doubles_trunc = K_pno_ij->vector_dot(Tt_pno_ij);
        const double e_ij_singles_trunc =
            (i == j) ? compute_mp2_singles_energy(i, X_pno_ij, e_pno_ij) : 0.0;

        if (i_j_to_ij_weak_[i][j] != -1)
            weak_doubles += 2.0 * (schur_ ? e_ij_doubles_total : e_ij_doubles_trunc);

        // Add the second-stage loss of both doubles and the diagonal-pair
        // singles Fock energy to the accumulated MP2 PNO correction.
        // With the MP2 complement, the doubles loss is already in Eq. 102.
        const double de_pno_ij = (schur_ ? 0.0 : e_ij_doubles_total - e_ij_doubles_trunc) +
                                 (e_ij_singles_total - e_ij_singles_trunc);
        de_pno_singles[ij] = e_ij_singles_total - e_ij_singles_trunc;

        K_iajb_[ij] = K_pno_ij;
        T_iajb_[ij] = T_pno_ij;
        Tt_iajb_[ij] = Tt_pno_ij;
        X_pno_[ij] = X_pno_ij;
        e_pno_[ij] = e_pno_ij;
        n_pno_[ij] = X_pno_ij->ncol();
        occ_pno_[ij] = pno_occ.get(n_pno_[ij] - 1);
        trace_pno_[ij] = occ_pno / occ_total;
        const double e_ij_total = e_ij_doubles_total + e_ij_singles_total;
        const double e_ij_trunc = e_ij_doubles_trunc + e_ij_singles_trunc;
        e_ratio_pno_[ij] = std::fabs(e_ij_total) > 1.0e-16 ? e_ij_trunc / e_ij_total : 1.0;
        de_pno_[ij] += de_pno_ij;

        // account for symmetry
        if (i < j) {
            K_iajb_[ji] = K_iajb_[ij]->transpose();
            T_iajb_[ji] = T_iajb_[ij]->transpose();
            Tt_iajb_[ji] = Tt_iajb_[ij]->transpose();
            X_pno_[ji] = X_pno_[ij];
            e_pno_[ji] = e_pno_[ij];
            n_pno_[ji] = n_pno_[ij];
            occ_pno_[ji] = occ_pno_[ij];
            trace_pno_[ji] = trace_pno_[ij];
            e_ratio_pno_[ji] = e_ratio_pno_[ij];
            de_pno_[ji] += de_pno_ij;
        } // end if (i < j)
    }

    if (schur_) {
        T_iajb_mp2_small_.resize(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            T_iajb_mp2_small_[ij] = T_iajb_[ij]->clone();
        }
    }

    // Print out PNO domain information
    int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
    double occ_number_total = 0.0, occ_number_min = 2.0, occ_number_max = 0.0;
    double trace_total = 0.0, trace_min = 1.0, trace_max = 0.0;
    double energy_total = 0.0, energy_min = 1.0, energy_max = 0.0;
    de_weak_ = weak_doubles;
    de_pno_total_ = 0.0;

    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        pno_count_total += n_pno_[ij];
        pno_count_min = std::min(pno_count_min, n_pno_[ij]);
        pno_count_max = std::max(pno_count_max, n_pno_[ij]);

        occ_number_total += occ_pno_[ij];
        occ_number_min = std::min(occ_number_min, occ_pno_[ij]);
        occ_number_max = std::max(occ_number_max, occ_pno_[ij]);

        trace_total += trace_pno_[ij];
        trace_min = std::min(trace_min, trace_pno_[ij]);
        trace_max = std::max(trace_max, trace_pno_[ij]);

        energy_total += e_ratio_pno_[ij];
        energy_min = std::min(energy_min, e_ratio_pno_[ij]);
        energy_max = std::max(energy_max, e_ratio_pno_[ij]);

        de_pno_total_ += de_pno_[ij];
        de_pno_singles_total_ += de_pno_singles[ij];
    }

    outfile->Printf("  \n");
    outfile->Printf("    Natural Orbitals per Local MO pair:\n");
    outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
    outfile->Printf("      Min: %3d NOs \n", pno_count_min);
    outfile->Printf("      Max: %3d NOs \n\n", pno_count_max);

    outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_number_total / n_lmo_pairs);
    outfile->Printf("      Min Occ Number Tol: %.3e \n", occ_number_min);
    outfile->Printf("      Max Occ Number Tol: %.3e \n\n", occ_number_max);

    outfile->Printf("      Avg Trace Sum: %.6f \n", trace_total / n_lmo_pairs);
    outfile->Printf("      Min Trace Sum: %.6f \n", trace_min);
    outfile->Printf("      Max Trace Sum: %.6f \n\n", trace_max);

    outfile->Printf("      Avg Energy Ratio: %.6f \n", energy_total / n_lmo_pairs);
    outfile->Printf("      Min Energy Ratio: %.6f \n", energy_min);
    outfile->Printf("      Max Energy Ratio: %.6f \n\n", energy_max);

    outfile->Printf("    LMP2 Weak Pair energy before CCSD = %.12f\n", de_weak_);
    outfile->Printf("    PNO truncation energy            = %.12f\n", de_pno_total_);
    outfile->Printf("      Singles Fock part              = %.12f\n", de_pno_singles_total_);

    timer_off("Compute PNOs (CCSD)");
}

// Adaptive multilevel local correlation, Project 01 (Level I, frozen source),
// Magyarorszag 2027 research notes. Pair projections follow Jiang et al.,
// J. Chem. Phys. 161, 082502 (2024), Eqs. 65 and 102.
// One forward substitution in the dipole -> SC-LMP2 -> PNO-LMP2 hierarchy.
// Recover the SIGNED dipole integral before squaring (cf. compute_dipole_ints,
// Guo et al., JCP 144, 094111 (2016), Eq. 25 for the screening bound only).
void DLPNOCCSD::dress_screened_pair(int ij, const SharedMatrix& X, const SharedVector& eps, const SharedMatrix& T) {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& paos = lmopair_to_paos_[ij];
    const auto T_sc = lambda_requested_ ? T->clone() : nullptr;
    for (const int p : {i, j}) {
        for (const int k : fock_neighbors_[p]) {
            const int m = p == i ? k : i, n = p == j ? k : j;
            if (i_j_to_ij_[m][n] != -1 || m >= X_dipole_.size() || n >= X_dipole_.size()) continue;
            double r[3], r2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                r[d] = dipole_centers_->get(m, d) - dipole_centers_->get(n, d);
                r2 += r[d] * r[d];
            }
            if (r2 < 1.e-20) continue;
            auto D = std::make_shared<Matrix>(3, 3);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    D->set(a, b, ((a == b) - 3.0 * r[a] * r[b] / r2) / (r2 * std::sqrt(r2)));
            auto T_mn = linalg::triplet(mu_dipole_[m], D, mu_dipole_[n], false, false, true);
            for (int a = 0; a < T_mn->nrow(); ++a)
                for (int b = 0; b < T_mn->ncol(); ++b)
                    (*T_mn)(a, b) /= F_lmo_->get(m, m) + F_lmo_->get(n, n) -
                                     eps_dipole_[m]->get(a) - eps_dipole_[n]->get(b);

            // The two dipole indices belong to different one-center frames.
            const auto S_m = linalg::triplet(X, submatrix_rows_and_cols(*S_pao_, paos, dipole_paos_[m]),
                                              X_dipole_[m], true, false, false);
            const auto S_n = linalg::triplet(X, submatrix_rows_and_cols(*S_pao_, paos, dipole_paos_[n]),
                                              X_dipole_[n], true, false, false);
            const auto T_ij = linalg::triplet(S_m, T_mn, S_n, false, false, true);
            for (int a = 0; a < T->nrow(); ++a)
                for (int b = 0; b < T->ncol(); ++b)
                    (*T)(a, b) += F_lmo_->get(p, k) * (*T_ij)(a, b) /
                                  (eps->get(a) + eps->get(b) - F_lmo_->get(i, i) - F_lmo_->get(j, j));
        }
    }
    // Freeze in the crude PAO domain before the refined sparsity pass replaces it.
    const int ji = ij_to_ji_[ij];
    sc_paos_[ij] = sc_paos_[ji] = paos;
    T_sc_uv_[ij] = linalg::triplet(X, T, X, false, false, true);
    T_sc_uv_[ji] = T_sc_uv_[ij]->transpose();
    if (lambda_requested_) {
        // dT_C/d eta for K_C + eta A_CD T_D + D_C T_C = 0.
        T_sc->scale(-1.0);
        T_sc->add(T);
        dT_sc_uv_[ij] = linalg::triplet(X, T_sc, X, false, false, true);
        dT_sc_uv_[ji] = dT_sc_uv_[ij]->transpose();
    }
}

std::vector<SharedMatrix> DLPNOCCSD::screened_pair_residual() {
    std::vector<SharedMatrix> R(ij_to_i_j_.size());
    const double de_sc = std::accumulate(de_sc_dipole_.begin(), de_sc_dipole_.end(), 0.0);
    set_scalar_variable("DLPNO DIPOLE TO SC-LMP2 ENERGY", de_sc);
    outfile->Printf("    Dipole contribution included in SC-LMP2 = %16.12f\n", de_sc);
    de_sc_dipole_.clear();
    if (lambda_requested_) dR_sc_mp2_.assign(R.size(), nullptr);
    double norm2 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : norm2)
    for (int ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        for (int side = 0; side < 2; ++side) {
            const int p = side == 0 ? i : j;
            for (const int k : fock_neighbors_[p]) {
                const int mn = side == 0 ? sc_pairs_[k][j] : sc_pairs_[i][k];
                if (mn < 0 || !T_sc_uv_[mn]) continue;
                const auto S_uv = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], sc_paos_[mn]);
                const auto S = linalg::doublet(X_pno_[ij], S_uv, true, false);
                if (!R[ij]) R[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
                const double F_pk = F_lmo_->get(p, k);
                R[ij]->axpy(-F_pk, linalg::triplet(S, T_sc_uv_[mn], S, false, false, true));
                if (lambda_requested_) {
                    if (!dR_sc_mp2_[ij]) dR_sc_mp2_[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
                    dR_sc_mp2_[ij]->axpy(-F_pk, linalg::triplet(S, dT_sc_uv_[mn], S, false, false, true));
                }
            }
        }
        if (R[ij]) norm2 += R[ij]->vector_dot(R[ij]);
    }
    set_scalar_variable("DLPNO SC-LMP2 SOURCE NORM", std::sqrt(norm2));
    outfile->Printf("    Frozen SC-LMP2 source norm (i <= j) = %.10e\n", std::sqrt(norm2));
    if (lambda_requested_) R_sc_mp2_ = R;
    dT_sc_uv_.clear();
    T_sc_uv_.clear();
    sc_paos_.clear();
    sc_pairs_.clear();
    if (!lambda_requested_) fock_neighbors_.clear();
    return R;
}

template<bool crude> double DLPNOCCSD::filter_pairs(const std::vector<double>& e_ijs) {
    /* If crude, this function filters out semicanonical MP2 pairs. Otherwise, it filters out the weak pairs from the strong pairs */

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();

    if constexpr (crude) {
        // Clear information from old maps
        std::vector<std::vector<int>> i_j_to_ij_new;
        std::vector<std::pair<int,int>> ij_to_i_j_new;
        std::vector<int> ij_to_ji_new;

        // Allocate space for new intermediates
        i_j_to_ij_new.resize(naocc);

        for (size_t i = 0; i < naocc; i++) {
            i_j_to_ij_new[i].resize(naocc, -1);
        }

        double delta_e_crude = 0.0;

        int ij_new = 0;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            // Preserve the original screening decision even if dressing changes the energy.
            const bool keep = schur_ ? !T_sc_uv_[ij] : (std::fabs(e_ijs[ij]) >= T_CUT_PAIRS_MP2_ || i == j);
            if (keep) { // If this pair survives, it continues in the computation
                i_j_to_ij_new[i][j] = ij_new;
                ij_to_i_j_new.push_back(std::make_pair(i, j));
                ++ij_new;
            } else { // Otherwise, it dies forever :)
                delta_e_crude += e_ijs[ij];
            }
        }

        for (size_t ij = 0; ij < ij_to_i_j_new.size(); ++ij) {
            auto &[i, j] = ij_to_i_j_new[ij];
            ij_to_ji_new.push_back(i_j_to_ij_new[j][i]);
        }

        if (schur_) sc_pairs_ = std::move(i_j_to_ij_);
        i_j_to_ij_ = i_j_to_ij_new;
        ij_to_i_j_ = ij_to_i_j_new;
        ij_to_ji_ = ij_to_ji_new;

        return delta_e_crude;

    } else {
        i_j_to_ij_strong_.clear();
        i_j_to_ij_weak_.clear();
        ij_to_i_j_strong_.clear();
        ij_to_i_j_weak_.clear();

        i_j_to_ij_strong_.resize(naocc);
        i_j_to_ij_weak_.resize(naocc);

        for (size_t i = 0; i < naocc; i++) {
            i_j_to_ij_strong_[i].resize(naocc, -1);
            i_j_to_ij_weak_[i].resize(naocc, -1);
        }

        double delta_e_weak = 0.0;

        // The present Lambda residuals (Toth Eqs. 58, 67--75, and 86--91)
        // require the integral/amplitude tensors allocated for strong pairs.
        // Only the original algorithm promotes weak pairs for Lambda and Brueckner.
        const bool force_strong = !schur_ && (lambda_requested_ || brueckner_orbs_);
        int ij_strong = 0, ij_weak = 0;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (force_strong || std::fabs(e_ijs[ij]) >= T_CUT_PAIRS_ || i == j) {
                // Ordinary right-hand calculations retain the requested
                // strong/weak partition.
                i_j_to_ij_strong_[i][j] = ij_strong;
                ij_to_i_j_strong_.push_back(std::make_pair(i, j));
                ++ij_strong;
            } else { // Pair is weak pair
                i_j_to_ij_weak_[i][j] = ij_weak;
                ij_to_i_j_weak_.push_back(std::make_pair(i, j));
                delta_e_weak += e_ijs[ij];
                ++ij_weak;
            } // end else
        } // end ij

        ij_to_ji_strong_.clear();
        ij_to_ji_weak_.clear();

        for (size_t ij = 0; ij < ij_to_i_j_strong_.size(); ++ij) {
            auto &[i, j] = ij_to_i_j_strong_[ij];
            ij_to_ji_strong_.push_back(i_j_to_ij_strong_[j][i]);
        } // end ij

        for (size_t ij = 0; ij < ij_to_i_j_weak_.size(); ++ij) {
            auto &[i, j] = ij_to_i_j_weak_[ij];
            ij_to_ji_weak_.push_back(i_j_to_ij_weak_[j][i]);
        } // end ij

        return delta_e_weak;
    }
}

template<bool crude> void DLPNOCCSD::pair_prescreening() {


    if constexpr (crude) {
        outfile->Printf("\n  ==> Initial semi-canonical MP2 prescreening of pairs <==\n");

        int n_lmo_pairs_init = ij_to_i_j_.size();

        if (schur_) {
            sc_paos_.resize(n_lmo_pairs_init);
            T_sc_uv_.assign(n_lmo_pairs_init, nullptr);
            de_sc_dipole_.assign(n_lmo_pairs_init, 0.0);
            if (lambda_requested_) dT_sc_uv_.assign(n_lmo_pairs_init, nullptr);
        }
        const std::vector<double>& e_ijs_crude = compute_pair_energies<true>();
        if (schur_) {
            X_dipole_.clear();
            mu_dipole_.clear();
            eps_dipole_.clear();
            dipole_paos_.clear();
            dipole_centers_.reset();
        }
        de_lmp2_eliminated_ = filter_pairs<true>(e_ijs_crude);

        int n_lmo_pairs_final = ij_to_i_j_.size();
        int n_eliminated_pairs = n_lmo_pairs_init - n_lmo_pairs_final;

        outfile->Printf("    Eliminated Pairs (SC-LMP2)         = %d\n", n_eliminated_pairs);
        outfile->Printf("    Surviving Pairs                    = %d\n", n_lmo_pairs_final);
        outfile->Printf("    Surviving Pairs / Non-dipole Pairs = (%.2f %%)\n", (100.0 * n_lmo_pairs_final) / (n_lmo_pairs_init));
        outfile->Printf("    Eliminated Pair dE                 = %.12f\n\n", de_lmp2_eliminated_);
    } else {
        outfile->Printf("\n  ==> Determining Strong and Weak Pairs (Refined Prescreening Step) <==\n");

        const int n_lmo_pairs = ij_to_i_j_.size();

        compute_pair_energies<false>();

        // Compute full LMP2 energies for remaining pairs for a better energy estimate
        timer_on("PNO-LMP2 Iterations");
        const std::vector<double>& e_ijs = pno_lmp2_iterations();
        timer_off("PNO-LMP2 Iterations");

        filter_pairs<false>(e_ijs);

        int n_strong_pairs = ij_to_i_j_strong_.size();
        int n_weak_pairs = ij_to_i_j_weak_.size();

        outfile->Printf("\n  ==> Final Strong and Weak Pairs <==\n\n");
        outfile->Printf("    Weak Pairs                      = %d\n", n_weak_pairs);
        outfile->Printf("    Strong Pairs                    = %d\n", n_strong_pairs);
        outfile->Printf("    Strong Pairs / Total Pairs      = (%.2f %%)\n", (100.0 * n_strong_pairs) / n_lmo_pairs);
    }
}

// Factor the unmodified local metric once for all right-hand sides. Replace the
// shared pointers so callers may retain the bare three-index integrals.
void DLPNOCCSD::solve_metric(const SharedMatrix& J_PQ, std::initializer_list<SharedMatrix*> blocks) {
    std::vector<SharedMatrix> columns;
    for (auto block : blocks) columns.push_back(*block);
    auto Q_pq = linalg::horzcat(columns);
    C_DGESV_wrapper(J_PQ->clone(), Q_pq);
    Dimension zero(1), begin(1), end(1);
    int offset = 0;
    for (auto block : blocks) {
        begin.fill(offset);
        offset += (*block)->ncol();
        end.fill(offset);
        *block = Q_pq->get_block({zero, Q_pq->rowspi()}, {begin, end});
    }
}

void DLPNOCCSD::print_memory_line(const std::string& label, size_t words) const {
    outfile->Printf("    %-52s : %8.3f [GB]\n", label.c_str(), words * (sizeof(double) * 1.0e-9));
}

SparseMap DLPNOCCSD::repeated_domains(const SparseMap& domains, size_t words, bool pairs) const {
    using Domain = std::vector<int>;
    std::map<std::reference_wrapper<const Domain>, std::vector<int>, std::less<const Domain>> groups;
    for (int p = 0; p < domains.size(); ++p) {
        if (pairs && ij_to_i_j_[p].first > ij_to_i_j_[p].second) continue;
        groups[domains[p]].push_back(p);
    }
    SparseMap repeated;
    for (auto& [domain, group] : groups) {
        const size_t n = domain.get().size();
        if (group.size() < 2 || n * (n + 1) > words) continue;
        words -= n * (n + 1);
        repeated.push_back(std::move(group));
    }
    return repeated;
}

std::pair<SharedMatrix, SharedVector> DLPNOCCSD::canonical_paos(const std::vector<int>& paos,
                                                               const SharedMatrix& F_pao) {
    return orthocanonicalizer(submatrix_rows_and_cols(*S_pao_, paos, paos),
                              submatrix_rows_and_cols(*F_pao, paos, paos));
}

DLPNOCCSD::OrbitalEigenpairs DLPNOCCSD::pair_pao_cache() {
    const auto repeated = repeated_domains(lmopair_to_paos_, memory_ / (50 * sizeof(double)), true);
    OrbitalEigenpairs X_pao(lmopair_to_paos_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        auto orbitals = canonical_paos(lmopair_to_paos_[repeated[g].front()], F_pao_);
        for (const int ij : repeated[g]) X_pao[ij] = orbitals;
    }
    return X_pao;
}

std::vector<SharedMatrix> DLPNOCCSD::metric_cache(const SparseMap& domains, bool pairs) {
    const auto repeated = repeated_domains(domains, memory_ / (50 * sizeof(double)), pairs);
    std::vector<SharedMatrix> J_mhalf(domains.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        const auto& ribfs = domains[repeated[g].front()];
        SharedMatrix J_PQ = submatrix_rows_and_cols(*full_metric_, ribfs, ribfs);
        J_PQ->power(-0.5, 1.0e-14);
        for (const int p : repeated[g]) J_mhalf[p] = J_PQ;
    }
    return J_mhalf;
}

void DLPNOCCSD::prepare_ccsd_integrals() {
    timer_on("PNO Integrals");
    estimate_memory();
    outfile->Printf("  ==> %sDLPNO-CCSD Integral Setup <==\n\n", somo_augmented_ ? "RO-" : "");
    outfile->Printf("    %-36s %-18s %10s\n", "Intermediate", "Jiang 2024 Eq.", "Time (s)");
    outfile->Printf("    ------------------------------------------------------------------\n");
    const auto start = std::chrono::steady_clock::now();
    compute_pno_integrals();
    const auto transformed = std::chrono::steady_clock::now();
    const std::chrono::duration<double> integrals = transformed - start;
    outfile->Printf("    %-36s %-18s %10.2f\n", "PNO integrals (J, K, L)", "71-73", integrals.count());
    timer_off("PNO Integrals");

    timer_on("PNO Overlaps");
    compute_pno_overlaps();
    const std::chrono::duration<double> overlaps = std::chrono::steady_clock::now() - transformed;
    outfile->Printf("    %-36s %-18s %10.2f\n", "Stored PNO overlaps", "65", overlaps.count());
    timer_off("PNO Overlaps");
}

void DLPNOCCSD::compute_pno_integrals() {

    const int n_lmo_pairs = ij_to_i_j_.size();

    // 1 virtual
    K_mibj_.clear();
    J_ijmb_.clear();
    L_mibj_.clear();
    K_mibj_.resize(n_lmo_pairs);
    J_ijmb_.resize(n_lmo_pairs);
    L_mibj_.resize(n_lmo_pairs);

    // 2 virtual
    L_iajb_.clear();
    L_iajb_.resize(n_lmo_pairs);

    // 2-virtual non-projected
    J_ikac_non_proj_.clear();
    K_iakc_non_proj_.clear();
    J_ikac_non_proj_.resize(n_lmo_pairs);
    K_iakc_non_proj_.resize(n_lmo_pairs);

    // 3 virtual
    K_ivvv_.clear();
    K_ivvv_.resize(n_lmo_pairs);

    // Release the previous pair space even if a Brueckner step switches to disk.
    S_pno_ij_kj_.clear();
    S_pno_ij_nn_.clear();
    S_pno_ij_mn_.clear();
    Qma_ij_.clear();
    Qab_ij_.clear();
    if (!write_qia_pno_) Qma_ij_.resize(n_lmo_pairs);
    if (!write_qab_pno_) Qab_ij_.resize(n_lmo_pairs);

    i_Qa_ij_.clear();
    i_Qk_ij_.clear();
    i_Qa_ij_.resize(n_lmo_pairs);
    i_Qk_ij_.resize(n_lmo_pairs);

    psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_NEW);
    psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_NEW);

    const auto time_start = std::chrono::steady_clock::now();
    auto time_lap = time_start;

    // Sort pairs by the approximate number of operations (for maximal parallel efficiency)
    std::vector<std::pair<int, size_t>> ij_cost_tuple(n_lmo_pairs);

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        const int npao_ij = lmopair_to_paos_[ij].size();
        const size_t naux_ij = lmopair_to_ribfs_[ij].size();
        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        size_t cost = 0;

        if (i <= j) {
            // Cost of transforming q_vv from PAO to PNO basis
            cost += naux_ij * npao_ij * npao_ij * n_pno_[ij];
            cost += naux_ij * npao_ij * n_pno_[ij] * n_pno_[ij];
            // Cost of transforming q_ov from PAO to PNO basis
            cost += naux_ij * npao_ij * nlmo_ij * n_pno_[ij];

            // For strong pairs, there are the non-projected integrals
            if (need_pair_integrals(i, j)) {

                std::vector<int> extended_pao_domain = lmopair_to_paos_[ij];

                for (const int k : lmopair_to_lmos_[ij]) {
                    extended_pao_domain = merge_lists(extended_pao_domain, lmo_to_paos_[k]);
                }

                const int npao_ext_ij = extended_pao_domain.size();
                cost += naux_ij * npao_ext_ij * npao_ij * n_pno_[ij]; // Most expensive step in forming non-projected integrals
            } // end if
        }

        ij_cost_tuple[ij] = std::make_pair(ij, cost);
    }

    std::ranges::sort(ij_cost_tuple, std::greater<>{}, &std::pair<int, size_t>::second);

    auto J_mhalf_ij = metric_cache(lmopair_to_ribfs_, true);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij_idx = 0; ij_idx < n_lmo_pairs; ++ij_idx) {
        const int ij = ij_cost_tuple[ij_idx].first;

        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        const bool is_strong_pair = need_pair_integrals(i, j);

        // number of PNOs in the pair domain
        const int npno_ij = n_pno_[ij];

        if (i > j) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // number of LMOs in the pair domain
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        // number of PAOs in the pair domain (before removing linear dependencies)
        const int npao_ij = lmopair_to_paos_[ij].size();
        // number of auxiliary functions in the pair domain
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        SharedMatrix q_iv_large, q_jv_large;
        if (schur_ && somo_augmented_) {
            q_iv_large = std::make_shared<Matrix>(naux_ij, X_pno_large_[ij]->ncol());
            q_jv_large = std::make_shared<Matrix>(naux_ij, X_pno_large_[ij]->ncol());
        }
        auto q_pair = std::make_shared<Matrix>(naux_ij, 1);

        auto q_io = std::make_shared<Matrix>(naux_ij, nlmo_ij);
        auto q_jo = std::make_shared<Matrix>(naux_ij, nlmo_ij);

        auto q_iv = std::make_shared<Matrix>(naux_ij, npno_ij);
        auto q_jv = std::make_shared<Matrix>(naux_ij, npno_ij);

        auto q_ov = std::make_shared<Matrix>(naux_ij, nlmo_ij * npno_ij);
        auto q_vv = std::make_shared<Matrix>(naux_ij, npno_ij * npno_ij);

        J_ikac_non_proj_[ij].resize(nlmo_ij);
        if (i != j) J_ikac_non_proj_[ji].resize(nlmo_ij);

        K_iakc_non_proj_[ij].resize(nlmo_ij);
        if (i != j) K_iakc_non_proj_[ji].resize(nlmo_ij);

        // Extended PAO domain of ij is formed from the union of PAOs
        // from all interacting k_ij (LMOs k such that ik AND kj form a valid pair)
        std::vector<int> extended_pao_domain;
        int npao_ext_ij;

        extended_pao_domain = lmopair_to_paos_[ij];
        for (const int k : lmopair_to_lmos_[ij]) {
            extended_pao_domain = merge_lists(extended_pao_domain, lmo_to_paos_[k]);
        }
        npao_ext_ij = extended_pao_domain.size();

        if (thread == 0) timer_on("DLPNO-CCSD: Setup Integrals");

        // The strong-pair half transform also supplies the pair's own (Q|ab).
        const auto pao_ij_idx = index_list(extended_pao_domain, lmopair_to_paos_[ij]);
        const int npao_v = is_strong_pair ? npao_ext_ij : npao_ij;
        const auto& pao_v = is_strong_pair ? extended_pao_domain : lmopair_to_paos_[ij];
        // Partially transformed q_vv with first index transformed into PNO virtual space,
        // (Q_{ij}|a_{ij} v) = sum_u X_{u a}^{ij} (Q_{ij}|u v).
        SharedMatrix q_vv_partial;
        if (is_strong_pair) q_vv_partial = std::make_shared<Matrix>(naux_ij, npno_ij * npao_v);
        auto Q_uv = std::make_shared<Matrix>(npao_ij, npao_v);
        std::vector<int> sparse_lmo_list, sparse_pao_list;
        int last_center = -1;
        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            const int q = lmopair_to_ribfs_[ij][q_ij];
            const int centerq = ribasis_->function_to_center(q);

            const int i_sparse = riatom_to_lmos_ext_dense_[centerq][i];
            const int j_sparse = riatom_to_lmos_ext_dense_[centerq][j];
            if (centerq != last_center) {
                sparse_lmo_list = index_list(riatom_to_lmos_ext_[centerq], lmopair_to_lmos_[ij]);
                sparse_pao_list = index_list(riatom_to_paos_ext_[centerq], lmopair_to_paos_[ij]);
                last_center = centerq;
            }
            (*q_pair)(q_ij, 0) = (*qij_[q])(i_sparse, j_sparse);
            for (int k = 0; k < nlmo_ij; ++k) {
                (*q_io)(q_ij, k) = (*qij_[q])(i_sparse, sparse_lmo_list[k]);
                (*q_jo)(q_ij, k) = (*qij_[q])(j_sparse, sparse_lmo_list[k]);
            }
            if (q_iv_large) {
                const auto Q = linalg::doublet(submatrix_rows_and_cols(*qia_[q], {i_sparse, j_sparse}, sparse_pao_list),
                                                X_pno_large_[ij]);
                for (int a = 0; a < Q->ncol(); ++a) {
                    (*q_iv_large)(q_ij, a) = (*Q)(0, a);
                    (*q_jv_large)(q_ij, a) = (*Q)(1, a);
                }
            }
            auto Q_ma = linalg::doublet(submatrix_rows_and_cols(*qia_[q], sparse_lmo_list, sparse_pao_list), X_pno_[ij]);
            ::memcpy(q_ov->pointer()[q_ij], Q_ma->get_pointer(), nlmo_ij * npno_ij * sizeof(double));
            ::memcpy(q_iv->pointer()[q_ij], Q_ma->pointer()[lmopair_to_lmos_dense_[ij][i]], npno_ij * sizeof(double));
            ::memcpy(q_jv->pointer()[q_ij], Q_ma->pointer()[lmopair_to_lmos_dense_[ij][j]], npno_ij * sizeof(double));

            for (int u = 0; u < npao_ij; ++u) {
                const auto& row = riatom_to_pao_pairs_dense_[centerq][lmopair_to_paos_[ij][u]];
                for (int v = 0; v < npao_v; ++v) {
                    const int uv = row[pao_v[v]];
                    (*Q_uv)(u, v) = uv < 0 ? 0.0 : (*qab_[q])(uv, 0);
                }
            }
            SharedMatrix Q_av = linalg::doublet(X_pno_[ij], Q_uv, true, false);
            if (is_strong_pair)
                ::memcpy(q_vv_partial->pointer()[q_ij], Q_av->get_pointer(), npno_ij * npao_v * sizeof(double));
            auto Q_av_ij = npao_v == npao_ij ? Q_av : submatrix_cols(*Q_av, pao_ij_idx);
            SharedMatrix Q_ab = linalg::doublet(Q_av_ij, X_pno_[ij]);
            ::memcpy(q_vv->pointer()[q_ij], Q_ab->get_pointer(), npno_ij * npno_ij * sizeof(double));
        }
        Q_uv.reset();

        auto A_solve = J_mhalf_ij[ij];
        if (!A_solve || is_strong_pair)
            A_solve = submatrix_rows_and_cols(*full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);

        // Only strong pairs need the full inverse for the non-projected integrals.
        SharedMatrix q_io_metric, q_jo_metric, q_iv_metric, q_jv_metric;
        if (is_strong_pair) {
            // (P_{ij}|Q_{ij})^{-1} (Q_{ij}|m_{ij}i)
            // (P_{ij}|Q_{ij})^{-1} (Q_{ij}|a_{ij}i)
            q_io_metric = q_io;
            q_iv_metric = q_iv;
            if (i == j) {
                solve_metric(A_solve, {&q_io_metric, &q_iv_metric});
            } else {
                q_jo_metric = q_jo;
                q_jv_metric = q_jv;
                solve_metric(A_solve, {&q_io_metric, &q_iv_metric, &q_jo_metric, &q_jv_metric});
            }
        }

        // (P_{ij}|Q_{ij})^{-1/2} (Q_{ij}|p q)
        if (J_mhalf_ij[ij])
            A_solve = J_mhalf_ij[ij];
        else
            A_solve->power(-0.5, 1.0e-14);
        if (q_iv_large) {
            q_iv_large = linalg::doublet(A_solve, q_iv_large);
            q_jv_large = linalg::doublet(A_solve, q_jv_large);
            K_iajb_large_[ij] = linalg::doublet(q_iv_large, q_jv_large, true, false);
            if (i != j) K_iajb_large_[ji] = K_iajb_large_[ij]->transpose();
        }
        q_pair = linalg::doublet(A_solve, q_pair);
        q_io = linalg::doublet(A_solve, q_io);
        q_jo = linalg::doublet(A_solve, q_jo);
        q_iv = linalg::doublet(A_solve, q_iv);
        q_jv = linalg::doublet(A_solve, q_jv);
        q_ov = linalg::doublet(A_solve, q_ov);
        q_vv = linalg::doublet(A_solve, q_vv);
        A_solve.reset();

        if (thread == 0) timer_off("DLPNO-CCSD: Setup Integrals");

        if (is_strong_pair) {

            if (thread == 0) timer_on("DLPNO-CCSD: J_ikac integrals");

            SharedMatrix K_iovv_partial = linalg::doublet(q_io_metric, q_vv_partial, true, false);
            SharedMatrix K_jovv_partial;

            if (i != j) {
                K_jovv_partial = linalg::doublet(q_jo_metric, q_vv_partial, true, false);
            }
            q_vv_partial.reset();

            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                int k = lmopair_to_lmos_[ij][k_ij];
                int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];

                auto K_iovv_slice = submatrix_rows(*K_iovv_partial, std::vector<int>(1, k_ij));
                K_iovv_slice->reshape(npno_ij, npao_ext_ij);
                K_iovv_slice = submatrix_cols(*K_iovv_slice, index_list(extended_pao_domain, lmopair_to_paos_[kj]));
                J_ikac_non_proj_[ij][k_ij] = linalg::doublet(K_iovv_slice, X_pno_[kj]);

                if (i != j) {
                    auto K_jovv_slice = submatrix_rows(*K_jovv_partial, std::vector<int>(1, k_ij));
                    K_jovv_slice->reshape(npno_ij, npao_ext_ij);
                    K_jovv_slice = submatrix_cols(*K_jovv_slice, index_list(extended_pao_domain, lmopair_to_paos_[ik]));
                    J_ikac_non_proj_[ji][k_ij] = linalg::doublet(K_jovv_slice, X_pno_[ik]);
                } // end if
            } // end for

            if (thread == 0) timer_off("DLPNO-CCSD: J_ikac integrals");

            if (thread == 0) timer_on("DLPNO-CCSD: K_iakc integrals");

            // Compute (i k_{ij} | a_{ij} b_{kj}) integrals through density-fitting (exchange ordering).
            // K_{ik}^{ab} = (i a_{ij} | k_{ij} b_{kj}), with b transformed from the PAOs to the PNOs of kj.
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                for (const int pair : {ij, ji}) {
                    const int kj = pair == ij ? i_j_to_ij_[k][j] : i_j_to_ij_[i][k];
                    const auto& Q_ia = pair == ij ? q_iv_metric : q_jv_metric;
                    const auto& paos_kj = lmopair_to_paos_[kj];
                    auto Q_kv = std::make_shared<Matrix>(naux_ij, paos_kj.size());
                    for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                        const int q = lmopair_to_ribfs_[ij][q_ij];
                        const int centerq = ribasis_->function_to_center(q);
                        const int k_sparse = riatom_to_lmos_ext_dense_[centerq][k];
                        const auto& pao_idx = riatom_to_paos_ext_dense_[centerq];
                        for (int v = 0; v < paos_kj.size(); ++v)
                            (*Q_kv)(q_ij, v) = (*qia_[q])(k_sparse, pao_idx[paos_kj[v]]);
                    }
                    K_iakc_non_proj_[pair][k_ij] = linalg::triplet(Q_ia, Q_kv, X_pno_[kj], true, false, false);
                    if (i == j) break;
                }
            }

            if (thread == 0) timer_off("DLPNO-CCSD: K_iakc integrals");

        } // end if

        if (thread == 0) timer_on("DLPNO-CCSD: Contract Integrals");

        K_mibj_[ij] = linalg::doublet(q_io, q_jv, true, false);
        J_ijmb_[ij] = linalg::doublet(q_pair, q_ov, true, false);
        J_ijmb_[ij]->reshape(nlmo_ij, npno_ij);
        K_ivvv_[ij] = linalg::doublet(q_iv, q_vv, true, false);

        L_mibj_[ij] = K_mibj_[ij]->clone();

        if (i != j) {
            K_mibj_[ji] = linalg::doublet(q_jo, q_iv, true, false);
            J_ijmb_[ji] = J_ijmb_[ij];
            K_ivvv_[ji] = linalg::doublet(q_jv, q_vv, true, false);

            L_mibj_[ij]->scale(2.0);
            L_mibj_[ij]->subtract(K_mibj_[ji]);

            L_mibj_[ji] = K_mibj_[ji]->clone();
            L_mibj_[ji]->scale(2.0);
            L_mibj_[ji]->subtract(L_mibj_[ij]);
        }

        // Save DF integrals (only for strong pairs)
        if (is_strong_pair) {
            i_Qk_ij_[ij] = q_io;
            i_Qa_ij_[ij] = q_iv;

            if (i != j) {
                i_Qk_ij_[ji] = q_jo;
                i_Qa_ij_[ji] = q_jv;
            }
        }

        if (is_strong_pair) {
            if (!write_qia_pno_) {
                Qma_ij_[ij].resize(naux_ij);
                for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                    // Save transformed (Q_ij | m_ij a_ij) integrals
                    Qma_ij_[ij][q_ij] = std::make_shared<Matrix>(nlmo_ij, npno_ij);
                    ::memcpy(&(*Qma_ij_[ij][q_ij])(0, 0), &(*q_ov)(q_ij,0), nlmo_ij * npno_ij * sizeof(double));
                }
            } else {
                std::stringstream toc_entry;
                toc_entry << "QIA (PNO) " << ij;
                q_ov->set_name(toc_entry.str());
    #pragma omp critical
                q_ov->save(psio_, PSIF_DLPNO_QIA_PNO, ::psi::Matrix::SubBlocks);
            }
        }

        if (is_strong_pair) {
            if (!write_qab_pno_) {
                Qab_ij_[ij].resize(naux_ij);
                for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                    // Save transformed (Q_ij | a_ij b_ij) integrals
                    Qab_ij_[ij][q_ij] = std::make_shared<Matrix>(npno_ij, npno_ij);
                    ::memcpy(&(*Qab_ij_[ij][q_ij])(0, 0), &(*q_vv)(q_ij,0), npno_ij * npno_ij * sizeof(double));
                }
            } else {
                std::stringstream toc_entry;
                toc_entry << "QAB (PNO) " << ij;
                q_vv->set_name(toc_entry.str());
    #pragma omp critical
                q_vv->save(psio_, PSIF_DLPNO_QAB_PNO, ::psi::Matrix::ThreeIndexLowerTriangle);
            }
        }

        // K_iajb.  recompute_pnos() built this *before* the SOMOs were appended to the PNO
        // space, so in the open-shell case the cached copy still has the pre-augmentation
        // dimensions (and is missing the (i a | j s) / (i s | j t) blocks entirely).  Rebuild
        // it here from the symmetrically fitted DF integrals of the current (augmented) basis.
        if (somo_augmented_) {
            K_iajb_[ij] = linalg::doublet(q_iv, q_jv, true, false);
            if (i != j) K_iajb_[ji] = K_iajb_[ij]->transpose();
        }

        // L_iajb
        L_iajb_[ij] = K_iajb_[ij]->clone();
        L_iajb_[ij]->scale(2.0);
        L_iajb_[ij]->subtract(K_iajb_[ij]->transpose());

        if (i != j) {
            L_iajb_[ji] = L_iajb_[ij]->transpose();
        }

        if (thread == 0) timer_off("DLPNO-CCSD: Contract Integrals");

        if (thread == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now - time_lap > std::chrono::seconds(60)) {
                const std::chrono::duration<double> elapsed = now - time_start;
                outfile->Printf("    PNO integral transformation in progress (%9.2f s)\n", elapsed.count());
                time_lap = now;
            }
        }
    }
}

void DLPNOCCSD::project_t1() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    // Step 1: Create T_n intermediate (Jiang Eq. 70)
    // T_{n_{ij}}^{a_{ij}} = S(a_{ij}, a_{nn}) T_{n}^{a_{nn}}
    // n_{ij} is all n such that in and jn form valid pairs
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        T_n_ij_[ij] = std::make_shared<Matrix>(nlmo_ij, npno_ij);

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int nn = i_j_to_ij_[n][n];

            // (a_{ij}, a_{nn}) (a_{nn}, 1) -> (a_{ij}, 1)
            const auto T_n_ij = linalg::doublet(S_PNO(ij, nn), T_ia_[n], false, false);

            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                (*T_n_ij_[ij])(n_ij, a_ij) = (*T_n_ij)(a_ij, 0);
            } // end a_ij
        } // end n_ij
    } // end ij
}

void DLPNOCCSD::t1_ints() {

    timer_on("DLPNO-CCSD: T1 Ints");

    const int n_lmo_pairs = ij_to_i_j_.size();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int npno_ij = n_pno_[ij];
        int i_ij = lmopair_to_lmos_dense_[ij][i];

        // These are only needed to be computed over strong pairs
        if (!need_pair_integrals(i, j)) continue;

        // => Jiang Eq. 91 <= //
        // \widetilde{B}^{Q}_{ki} = B^{Q}_{ki} + B^{Q}_{ka} T_{i}^{a}
        i_Qk_t1_[ij] = i_Qk_ij_[ij]->clone(); // (Q, k)

        auto qma_ij = QIA_PNO(ij);
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                    (*i_Qk_t1_[ij])(q_ij, k_ij) += (*qma_ij[q_ij])(k_ij, a_ij) * (*T_n_ij_[ij])(i_ij, a_ij);
                }
            }
        }

        // => Jiang Eq. 92 <= //
        // \widetilde{B}^{Q}_{ai} = B^{Q}_{ai} - T_{k}^{a} B^{Q}_{ki} + B^{Q}_{ab} T_{i}^{b} - T_{k}^{a} B^{Q}_{kb} T_{i}^{b}
        // = B^{Q}_{ai} - T_{k}^{a} \widetilde{B}^{Q}_{ki} + B^{Q}_{ab} T_{i}^{b}
        i_Qa_t1_[ij] = i_Qa_ij_[ij]->clone(); // (Q, a)
        i_Qa_t1_[ij]->subtract(linalg::doublet(i_Qk_t1_[ij], T_n_ij_[ij])); // (Q, k) (k, a)

        auto qab_ij = QAB_PNO(ij);
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                    (*i_Qa_t1_[ij])(q_ij, a_ij) += (*qab_ij[q_ij])(a_ij, b_ij) * (*T_n_ij_[ij])(i_ij, b_ij); // (Q, a, b) (i, b)
                } // end b_ij
            } // end a_ij
        } // end q_ij
    }

    timer_off("DLPNO-CCSD: T1 Ints");
}

void DLPNOCCSD::t1_fock() {

    timer_on("DLPNO-CCSD: T1 Fock");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    // => Step 1: Dressing over the contracted indices <= //

    SharedMatrix Fij_bar = F_lmo_->clone(); // (i, j)
    Fkc_bar_.resize(n_lmo_pairs); // (k_{ij}, c_{ij})
    std::vector<SharedMatrix> Fai_bar(naocc); // (a_{ii})
    std::vector<SharedMatrix> Fab_bar(n_lmo_pairs); // (a_{ij}, b_{ij})

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        // Partially dress Fij (Jiang Eq. 98)
        // \overline{F}_{ij} = f_{ij} + [2(ij|kc) - (ic|kj)] T_{k}^{c} =>
        // \overline{F}_{ij} = f_{ij} + [2J_{ij}^{kc} - K_{ji}^{kc})] T_{k}^{c}
        (*Fij_bar)(i, j) += 2.0 * T_n_ij_[ij]->vector_dot(J_ijmb_[ij]);
        (*Fij_bar)(i, j) -= T_n_ij_[ij]->vector_dot(K_mibj_[ji]);

        if (i > j || (!lambda_requested_ && !need_pair_integrals(i, j))) continue;

        // Partially dress Fia and Fab (Jiang Eq. 99 and 101)
        // \overline{F}_{kc} = f_{kc} + [2(kc|me) - (ke|mc)] T_{m}^{e}
        // In closed-shell RHF reference, f_{kc} is zero
        Fkc_bar_[ij] = submatrix_rows_and_cols(*F_lmo_pao_, lmopair_to_lmos_[ij], lmopair_to_paos_[ij]);
        Fkc_bar_[ij] = linalg::doublet(Fkc_bar_[ij], X_pno_[ij], false, false); // (k, c)

        // \overline{F}_{ab} = f_{ab} + [2(ab|me) - (ae|mb)] T_{m}^{e}
        // In canonical PNO representation, f_{ab} is diagonal
        Fab_bar[ij] = std::make_shared<Matrix>(npno_ij, npno_ij);
        Fab_bar[ij]->set_diagonal(e_pno_[ij]);

        auto qma_ij = QIA_PNO(ij);
        auto qab_ij = QAB_PNO(ij);
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            auto Qma = qma_ij[q_ij]; // (k, c)
            auto Qab = qab_ij[q_ij]; // (a, b)
            // Common intermediate
            // \Gamma_{Q} = B^{Q}_{me} t_{m}^{e}
            double gamma = Qma->vector_dot(T_n_ij_[ij]);

            // J like contributions
            // \overline{F}_{kc} += 2 B^{Q}_{kc} \Gamma_{Q}
            auto Jcont = Qma->clone();
            Jcont->scale(2.0 * gamma);
            Fkc_bar_[ij]->add(Jcont);

            // \overline{F}_{ab} += 2 B^{Q}_{ab} \Gamma_{Q}
            Jcont = Qab->clone();
            Jcont->scale(2.0 * gamma);
            Fab_bar[ij]->add(Jcont);

            // K like contributions
            // \overline{F}_{ab} -= B^{Q}_{ke} T_{m}^{e} B^{Q}_{mc}
            auto Kcont = linalg::triplet(Qma, T_n_ij_[ij], Qma, false, true, false); // (k, e) (m, e) (m, c) -> (k, c)
            Fkc_bar_[ij]->subtract(Kcont);

            // \overline{F}_{ab} -= B^{Q}_{ae} T_{m}^{e} B^{Q}_{mb}
            Kcont = linalg::triplet(Qab, T_n_ij_[ij], Qma, false, true, false); // (a, e) (m, e) (m, b) -> (a, b)
            Fab_bar[ij]->subtract(Kcont);
        }

        // Partially dress Fai (Jiang Eq. 100)
        if (i == j) {
            // \overline{F}_{ai} = f_{ai} + [2(ai|me) - (ae|mi)] T_{m}^{e}
            // In closed-shell RHF reference, f_{kc} is zero
            Fai_bar[i] = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>(1, i), lmopair_to_paos_[ij]);
            Fai_bar[i] = linalg::doublet(Fai_bar[i], X_pno_[ij], false, false)->transpose(); // (a, i)

            auto Qia = i_Qa_ij_[ij];
            auto Qik = i_Qk_ij_[ij];

            for (int q_i = 0; q_i < naux_ij; ++q_i) {
                auto Qma = qma_ij[q_i];
                double gamma = Qma->vector_dot(T_n_ij_[ij]); // (m, e) (m, e)

                auto Qab = qab_ij[q_i];
                auto lambda = linalg::doublet(Qab, T_n_ij_[ij], false, true); // (a, e) (m, e) -> (a, m)

                for (int a_i = 0; a_i < npno_ij; ++a_i) {
                    // J like contribution
                    (*Fai_bar[i])(a_i, 0) += 2.0 * gamma * (*Qia)(q_i, a_i); // (a, i)
                    for (int k_i = 0; k_i < nlmo_ij; ++k_i) {
                        // K like contribution
                        (*Fai_bar[i])(a_i, 0) -= (*lambda)(a_i, k_i) * (*Qik)(q_i, k_i); // (a, m) (m, i)
                    } // end k_i
                } // end a_i
            } // end q_i
        } // end i == j

    } // end ij

    // => Step 2: Dressing over the free/non-contracted indices <= //

    Fkj_ = Fij_bar->clone();

    Fkc_.clear();
    Fai_.clear();
    Fab_.clear();

    // Jiang Eq. 95. Only the final projection of L_ik T_k depends on j.
    std::vector<SharedMatrix> L_ik_T_k(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const int k = ij_to_i_j_[ik].second;
        auto T_k = linalg::doublet(S_PNO(ik, i_j_to_ij_[k][k]), T_ia_[k]);
        L_ik_T_k[ik] = linalg::doublet(L_iajb_[ik], T_k); // (a, c) (c, 1) -> (a, 1)
    }

    Fkc_.resize(n_lmo_pairs);
    Fai_.resize(naocc);
    Fab_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int jj = i_j_to_ij_[j][j];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        // Fully dress Fkj matrices (Jiang Eq. 94)
        // \widetilde{F}_{ij} = \overline{F}_{ij} (initialized earlier) + \overline{F}_{ic} T_{j}^{c}
        int i_jj = lmopair_to_lmos_dense_[jj][i];
        for (int a_jj = 0; a_jj < n_pno_[jj]; ++a_jj) {
            (*Fkj_)(i, j) += (*Fkc_bar_[jj])(i_jj, a_jj) * (*T_ia_[j])(a_jj, 0);
        }

        // Fkc matrices (Jiang Eq. 95)
        // (built separately since \overline{F}_{kc} intermediate is NOT built over weak pairs)
        // \widetilde{F}_{ia} = \overline{F}_{ia} = f_{ia} + [2(ia|kc) - (ic|ka)] T_{k}^{c}
        // => L_{ik}^{ac} T_{k}^{c}
        Fkc_[ij] = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>(1, i), lmopair_to_paos_[ij]);
        Fkc_[ij] = linalg::doublet(Fkc_[ij], X_pno_[ij], false, false)->transpose();

        for (const int k : lmopair_to_lmos_[ij]) {
            int ik = i_j_to_ij_[i][k];
            Fkc_[ij]->add(linalg::doublet(S_PNO(ij, ik), L_ik_T_k[ik]));
        }

        // The rest of these quantities need only to be computed over strong pairs
        // i <= j is only needed due to the equivalence of PNO domains ij and ji
        if (!need_pair_integrals(i, j) || i > j) continue;

        // Fully dress Fab matrices (Jiang Eq. 97)
        // \widetilde{F}_{ab} = \overline{F}_{ab} - T_{k}^{a} \overline{F}_{kb}
        Fab_[ij] = Fab_bar[ij]->clone(); // (a, b)
        Fab_[ij]->subtract(linalg::doublet(T_n_ij_[ij], Fkc_bar_[ij], true, false)); // (k, a) (k, b) -> (a, b)

        // Fully dress Fai matrices (Jiang Eq. 96)
        // \widetilde{F}_{ai} = \overline{F}_{ai} - T_{k}^{a} \overline{F}_{ki}
        // + \overline{F}_{ab} T_{i}^{b} - T_{k}^{a} \overline{F}_{kb} T_{i}^{b}
        if (i == j) {
            Fai_[i] = Fai_bar[i]->clone(); // (a, 1)
            Fai_[i]->add(linalg::doublet(Fab_bar[ij], T_ia_[i], false, false)); // (a, b) (i, b)
            Fai_[i]->subtract(linalg::triplet(T_n_ij_[ij], Fkc_bar_[ij], T_ia_[i], true, false, false)); // (k, a) (k, b) (i, b)

            for (int a_i = 0; a_i < npno_ij; ++a_i) {
                for (int k_i = 0; k_i < nlmo_ij; ++k_i) {
                    int k = lmopair_to_lmos_[ij][k_i];
                    (*Fai_[i])(a_i, 0) -= (*T_n_ij_[ij])(k_i, a_i) * (*Fij_bar)(k, i); // (k, a) (k, i)
                } // end k_i
            } // end a_i

        } // end i == j
    }

    timer_off("DLPNO-CCSD: T1 Fock");
}

std::vector<SharedMatrix> DLPNOCCSD::compute_beta() {
    timer_on("DLPNO-CCSD: beta");

    const int n_lmo_pairs = ij_to_i_j_.size();

    // Jiang Eq. 82
    // \beta_{ij}^{kl} = \widetilde{B}^{Q}_{ki} \widetilde{B}^{Q}_{lj} + t_{ij}^{cd} B^{Q}_{kc} B^{Q}_{ld}
    std::vector<SharedMatrix> beta(n_lmo_pairs); // Stored as n_lmo_pairs * (nlmo_ij, nlmo_ij)

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        // This only needs to be computed over strong pairs
        if (!need_pair_integrals(i, j)) continue;
        if (i > j && !lambda_requested_) continue;  // Eq. 77 reads only i <= j. Lambda needs both.

        const int naux_ij = lmopair_to_ribfs_[ij].size();

        // Jiang Eq. 82a
        beta[ij] = linalg::doublet(i_Qk_t1_[ij], i_Qk_t1_[ji], true, false); // (Q, k) (Q, l) -> (k, l)

        // Jiang Eq. 82b
        auto qma_ij = QIA_PNO(ij);
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            beta[ij]->add(linalg::triplet(qma_ij[q_ij], T_iajb_[ij], qma_ij[q_ij], false, false, true)); // (k, c) (c, d) (l, d) -> (k, l)
        }
    }

    timer_off("DLPNO-CCSD: beta");

    return beta;
}

std::vector<SharedMatrix> DLPNOCCSD::compute_gamma() {

    timer_on("DLPNO-CCSD: gamma");

    const int n_lmo_pairs = ij_to_i_j_.size();

    // Jiang Eq. 83
    // \gamma_{ki}^{ac} = -t_{l}^{a} (ki|lc) + t_{i}^{b} (kb|ac) - t_{i}^{b} (kb|lc) t_{l}^{a} - 0.5 t_{li}^{ad} (kd|lc)
    std::vector<SharedMatrix> gamma(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        int ii = i_j_to_ij_[i][i];

        const int npno_ki = n_pno_[ki];

        gamma[ki] = std::make_shared<Matrix>(npno_ki, npno_ki);
        gamma[ki]->zero();

        // Jiang Eq. 83a \gamma_{ki}^{ac} -= t_{l}^{a} (ki|lc)
        gamma[ki]->subtract(linalg::doublet(T_n_ij_[ki], J_ijmb_[ki], true, false)); // (l, a) (l, c)

        // Jiang Eq. 83b \gamma_{ki}^{ac} += t_{i}^{b} (kb|ac)
        auto T_i = linalg::doublet(S_PNO(ki, ii), T_ia_[i]); // Project from PNO space ii to PNO space ki
        auto K_temp = linalg::doublet(T_i, K_ivvv_[ki], true, false); // (i, b) (b, a * c) -> (a * c)
        K_temp->reshape(n_pno_[ki], n_pno_[ki]); // (a * c) -> (a, c)
        gamma[ki]->add(K_temp);

        // Jiang Eq. 83c \gamma_{ki}^{ac} -= t_{i}^{b} (kb|lc) t_{l}^{a}
        for (const int l : lmopair_to_lmos_[ki]) {
            int kl = i_j_to_ij_[k][l], ll = i_j_to_ij_[l][l];

            auto T_l = linalg::doublet(S_PNO(ki, ll), T_ia_[l]); // Project from PNO space ll to PNO space ki
            auto T_i_kl = linalg::doublet(S_PNO(kl, ii), T_ia_[i]); // Project from PNO space ii to PNO space kl

            // (b, c) (b, 1) -> (c, 1)... c is also projected to the PNO space of ki
            auto K_kl = linalg::triplet(S_PNO(ki, kl), K_iajb_[kl], T_i_kl, false, true, false);

            // GERRRR! This performs the outer product (a) (c) -> (a, c)
            C_DGER(npno_ki, npno_ki, -1.0, T_l->get_pointer(), 1, K_kl->get_pointer(), 1, gamma[ki]->get_pointer(), npno_ki);
        }

        // Jiang Eq. 83d \gamma_{ki}^{ac} -= 0.5 t_{li}^{ad} (kd|lc)
        for (const int l : lmopair_to_lmos_[ki]) {
            int li = i_j_to_ij_[l][i], kl = i_j_to_ij_[k][l];

            // (a_{li}, d_{li}) (d_{li}, d_{kl}) (d_{kl}, c_{kl}) -> (a_{li}, c_{kl})
            auto gamma_temp = linalg::triplet(T_iajb_[li], S_PNO(li, kl), K_iajb_[kl]);

            // (a_{ki}, a_{li}) (a_{li}, c_{kl}) (c_{kl}, c_{ki}) -> (a_{ki}, c_{ki})
            gamma_temp = linalg::triplet(S_PNO(ki, li), gamma_temp, S_PNO(kl, ki));
            gamma_temp->scale(0.5);

            gamma[ki]->subtract(gamma_temp);
        }
    }

    timer_off("DLPNO-CCSD: gamma");

    return gamma;
}

std::vector<SharedMatrix> DLPNOCCSD::compute_delta() {

    timer_on("DLPNO-CCSD: delta");

    const int n_lmo_pairs = ij_to_i_j_.size();

    // Jiang Eq. 84 (This term is a doozy)
    // \delta_{ik}^{ac} = -t_{l}^{a} [2(il|kc) - (ik|lc)] + t_{i}^{b} [2(kc|ab) - (kb|ca)]
    // - t_{i}^{b} [2(lb|kc) - (lc|kb)] t_{l}^{a} + 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
    std::vector<SharedMatrix> delta(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        int ii = i_j_to_ij_[i][i], ki = ij_to_ji_[ik];

        const int npno_ik = n_pno_[ik];

        delta[ik] = std::make_shared<Matrix>(npno_ik, npno_ik);
        delta[ik]->zero();

        // Jiang Eq. 84a \delta_{ik}^{ac} -= t_{l}^{a} [2(il|kc) - (ik|lc)]
        auto M_iklc = K_mibj_[ik]->clone(); // (i l_{ik} | k c_{ik})
        M_iklc->scale(2.0);
        M_iklc->subtract(J_ijmb_[ik]); // (i k | l_{ik} c_{ik})
        delta[ik]->subtract(linalg::doublet(T_n_ij_[ik], M_iklc, true, false)); // (l, a) (l, c) -> (a, c)

        // Jiang Eq. 84b \delta_{ik}^{ac} += t_{i}^{b} [2(kc|ab) - (kb|ca)], this is further

        // \delta_{ik}^{ac} += 2.0 t_{i}^{b} (kc|ab)
        auto T_i = linalg::doublet(S_PNO(ik, ii), T_ia_[i]); // (i, b_{ii}) -> (i, b_{ik})
        auto L_temp = K_ivvv_[ki]->clone(); // (k c_{ik} | a_{ik} b_{ik}), stored as (c_{ik}, a_{ik} * b_{ik})
        L_temp->scale(2.0);
        L_temp->reshape(npno_ik * npno_ik, npno_ik); // (c_{ik}, a_{ik} * b_{ik}) -> (c_{ik} * a_{ik}, b_{ik})
        L_temp = linalg::doublet(L_temp, T_i); // (c_{ik} * a_{ik}, b_{ik}) (i, b_{ik}) -> (c_{ik} * a_{ik}, 1)
        L_temp->reshape(npno_ik, npno_ik); // (c_{ik} * a_{ik}, 1) -> (c_{ik}, a_{ik})
        delta[ik]->add(L_temp->transpose()); // (c_{ik}, a_{ik}) -> (a_{ik}, c_{ik})

        // \delta_{ik}^{ac} -= t_{i}^{b} (kb|ca) => t_{i}^{b} (kb|ac) (by symmetry)
        // (k b_{ik} | a_{ik} c_{ik}), stored as (b_{ik}, a_{ik} * c_{ik})
        L_temp = linalg::doublet(T_i, K_ivvv_[ki], true, false); // (b_{ik}, 1) (b_{ik}, a_{ik} * c_{ik}) -> (1, a_{ik} * c_{ik})
        L_temp->reshape(npno_ik, npno_ik); // (1, a_{ik} * c_{ik}) -> (a_{ik}, c_{ik})
        delta[ik]->subtract(L_temp);

        // Jiang Eq. 84c \delta_{ik}^{ac} -= t_{l}^{a} [2(lb|kc) - (lc|kb)] t_{i}^{b}
        // => t_{i}^{b} L_{lk}^{bc} t_{l}^{a}
        for (const int l : lmopair_to_lmos_[ik]) {
            int ll = i_j_to_ij_[l][l], lk = i_j_to_ij_[l][k];

            auto T_l = linalg::doublet(S_PNO(ik, ll), T_ia_[l]); // (l, a_{ll}) -> (l, a_{ik})
            auto T_i_lk = linalg::doublet(S_PNO(lk, ii), T_ia_[i]); // (i, b_{ii}) -> (i, b_{lk})

             // (b_{lk}, 1) (b_{lk}, c_{lk}) (c_{lk}, c_{ik}) -> (1, c_{ik})
            auto L_lk = linalg::triplet(T_i_lk, L_iajb_[lk], S_PNO(lk, ik), true, false, false);

            // GERRRR! This performs the outer product (a_{ik}) (c_{ik}) -> (a_{ik}, c_{ik})
            C_DGER(npno_ik, npno_ik, -1.0, T_l->get_pointer(), 1, L_lk->get_pointer(), 1, delta[ik]->get_pointer(), npno_ik);
        }

        // Jiang Eq. 84d \delta_{ik}^{ac} += 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
        // => 0.5 u_{il}^{ad} L_{kl}^{cd} or 0.5 u_{il}^{ad} L_{lk}^{dc}
        for (const int l : lmopair_to_lmos_[ik]) {
            int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];

            // (a_{il}, d_{il}) (d_{il}, d_{lk}) (d_{lk}, c_{lk}) -> (a_{il}, c_{lk})
            auto delta_temp = linalg::triplet(Tt_iajb_[il], S_PNO(il, lk), L_iajb_[lk]);

            // (a_{ik}, a_{il}) (a_{il}, c_{lk}) (c_{lk}, c_{ik}) -> (a_{ik}, c_{ik})
            delta_temp = linalg::triplet(S_PNO(ik, il), delta_temp, S_PNO(lk, ik));
            delta_temp->scale(0.5);

            delta[ik]->add(delta_temp);
        }
    }

    timer_off("DLPNO-CCSD: delta");

    return delta;
}

SharedMatrix DLPNOCCSD::compute_Fkj_double_tilde() {

    timer_on("DLPNO-CCSD: Fkj double tilde");

    const int n_lmo_pairs = ij_to_i_j_.size();

    // Jiang Eq. 86
    // F_{kj}'' = F_{kj}' + u_{lj}^{cd} (lc|kd) (primes represent tildes)
    // this is equivalent to F_{ij}'' = F_{ij}' + u_{lj}^{cd} (lc|id) by replacing k with i
    SharedMatrix Fkj_double_tilde = Fkj_->clone();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        for (const int l : lmopair_to_lmos_[ij]) {

            int li = i_j_to_ij_[l][i], lj = i_j_to_ij_[l][j];
            if (li == -1 || lj == -1) continue;

            // F_{ij}'' += u_{lj}^{cd} K_{li}^{cd}

            // (c_{li}, c_{lj}) (c_{lj}, d_{lj}) (d_{lj}, d_{li}) -> (c_{li}, d_{li})
            auto U_lj = linalg::triplet(S_PNO(li, lj), Tt_iajb_[lj], S_PNO(lj, li));

            // (c_{li}, d_{li}) (c_{li}, d_{li}) -> scalar
            (*Fkj_double_tilde)(i, j) += K_iajb_[li]->vector_dot(U_lj);
        } // end l
    } // end ij

    timer_off("DLPNO-CCSD: Fkj double tilde");

    return Fkj_double_tilde;
}

void DLPNOCCSD::compute_R_ia(std::vector<SharedMatrix>& R_ia, std::vector<std::vector<SharedMatrix>>& R_ia_buffer) {

    timer_on("DLPNO-CCSD: Compute R1");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // Initialize R1 residuals, Jiang Eq. 87a
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        // Initialize Ria as T1-dressed Fock matrix element Fai
        R_ia[i]->copy(Fai_[i]);
    }

    // Zero out buffers
    for (int thread = 0; thread < nthreads; ++thread) {
        for (int i = 0; i < naocc; ++i) {
            R_ia_buffer[thread][i]->zero();
        }
    }

    // Compute residual for singles amplitude (A and C contributions)
#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        int ki = ij_to_ji_[ik];

        const int npno_ik = n_pno_[ik];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        int k_ik = lmopair_to_lmos_dense_[ik][k];
        std::vector<int> k_ik_slice = std::vector<int>(1, k_ik);
        int ii = i_j_to_ij_[i][i];

        // A_{i}^{a} = u_{ki}^{cd} [(kc|da) - t_{l}^{a}(ld|kc)] (Jiang Eq. 88)

        // A_{i}^{a} += u_{ki}^{cd} (kc|da)
        auto K_kcad = K_ivvv_[ki]->clone(); // (k c_{ki} | d_{ki} a_{ki}), stored as (c_{ki}, d_{ki} * a_{ki})
        K_kcad->reshape(n_pno_[ki] * n_pno_[ki], n_pno_[ki]); // (c_{ki}, d_{ki} * a_{ki}) -> (c_{ki} * d_{ki}, a_{ki})
        auto Uki = Tt_iajb_[ki]->clone();   // (c_{ki}, d_{ki})
        Uki->reshape(npno_ik * npno_ik, 1); // (c_{ki}, d_{ki}) -> (c_{ki} * d_{ki}, 1)

        // (a_{ki}, a_{ii}) (c_{ki} * d_{ki}, a_{ki}) (c_{ki} * d_{ki}, 1) -> (a_{ii})
        R_ia_buffer[thread][i]->add(linalg::triplet(S_PNO(ki, ii), K_kcad, Uki, true, true, false));

        // A_{i}^{a} -= u_{ki}^{cd} (kc|ld) t_{l}^{a}
        for (const int l : lmopair_to_lmos_[ik]) {
            int kl = i_j_to_ij_[k][l], ll = i_j_to_ij_[l][l];

            auto T_l = linalg::doublet(S_PNO(ii, ll), T_ia_[l]); // (l, a_{ll}) -> (l, a_{ii})

            // (c_{kl}, c_{ki}) (c_{ki}, d_{ki}) (d_{ki}, d_{kl}) -> (c_{kl}, d_{kl})
            auto U_ki = linalg::triplet(S_PNO(kl, ki), Tt_iajb_[ki], S_PNO(ki, kl));

            // (c_{kl}, d_{kl}) * (c_{kl}, d_{kl}) * (a_{ii}) -> (a_{ii})
            T_l->scale(U_ki->vector_dot(K_iajb_[kl]));
            R_ia_buffer[thread][i]->subtract(T_l);
        }

        // C_{i}^{a} = F_{kc}U_{ik}^{ac} (Jiang Eq. 90)
        // (a_{ik}, a_{ii}) (a_{ik}, c_{ik}) (k, c_{ik}) -> (a_{ii})
        R_ia_buffer[thread][i]->add(linalg::triplet(S_PNO(ik, ii), Tt_iajb_[ik], Fkc_[ki], true, false, false));
    } // end ki

    // B contributions
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {

        const int nlmo_kl = lmopair_to_lmos_[kl].size();

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // B_{i}^{a} = -u_{kl}^{ac}[(ki|lc) + t_{i}^{b} (kb|lc)] (Jiang Eq. 89)
        auto K_kilc = K_mibj_[kl]->clone(); // (k i_{kl} | l c_{kl}), stored as (i_{kl}, c_{kl})
        K_kilc->add(linalg::doublet(T_n_ij_[kl], K_iajb_[kl])); // (i_{kl}, b_{kl}) (b_{kl}, c_{kl}) -> (i_{kl}, c_{kl})
        auto B_ia = linalg::doublet(K_kilc, Tt_iajb_[kl], false, true); // (i_{kl}, c_{kl}) (a_{kl}, c_{kl})  -> (i_{kl}, a_{kl})

        // Flush results into buffer
        for (int i_kl = 0; i_kl < nlmo_kl; ++i_kl) {
            int i = lmopair_to_lmos_[kl][i_kl];
            int ii = i_j_to_ij_[i][i];
            std::vector<int> i_kl_slice(1, i_kl);

            // (i_{kl}, a_{kl}) (a_{kl}, a_{ii}) -> (a_{ii})
            auto B_ia_proj = linalg::doublet(submatrix_rows(*B_ia, i_kl_slice), S_PNO(kl, ii), false, false);
            R_ia_buffer[thread][i]->subtract(B_ia_proj->transpose());
        } // end i_kl
    } // end kl

    // Add R_ia buffers to R_ia
    for (int i = 0; i < naocc; ++i) {
        for (int thread = 0; thread < nthreads; ++thread) {
            R_ia[i]->add(R_ia_buffer[thread][i]);
        }
    }

    timer_off("DLPNO-CCSD: Compute R1");
}

// One set of non-overlapping wall times per solve, including Brueckner macroiterations.
// The higher-rank residual routines reuse compute_R_iajb without collecting these times.
struct DLPNOCCSD::CCSDTimings {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    double project = 0, df = 0, fock = 0, r1 = 0, beta = 0, gamma = 0, delta = 0, occupied = 0, r2 = 0;
    double update = 0, energy = 0;

    void record(double& seconds) {
        const auto now = Clock::now();
        seconds += std::chrono::duration<double>(now - start).count();
        start = now;
    }

    void print(bool ro) const {
        outfile->Printf("\n  ==> %sDLPNO-CCSD Intermediates <==\n\n", ro ? "RO-" : "");
        outfile->Printf("    Wall times summed over all iterations of this solve.\n");
        if (ro) outfile->Printf("    Jiang 2024 equations denote the closed-shell analogues.\n");
        outfile->Printf("\n    %-36s %-18s %10s\n", "Intermediate", "Jiang 2024 Eq.", "Time (s)");
        outfile->Printf("    ------------------------------------------------------------------\n");
        outfile->Printf("    %-36s %-18s %10.2f\n", "Projected singles", "70", project);
        outfile->Printf("    %-36s %-18s %10.2f\n", "T1-dressed DF integrals", "91-92", df);
        outfile->Printf("    %-36s %-18s %10.2f\n", "T1-dressed Fock matrices", "94-101", fock);
        outfile->Printf("    %-36s %-18s %10.2f\n", "Singles residual", "87-90", r1);
        outfile->Printf("    %-36s %-18s %10.2f\n", "beta", "82", beta);
        outfile->Printf("    %-36s %-18s %10.2f\n", "gamma", "83", gamma);
        outfile->Printf("    %-36s %-18s %10.2f\n", ro ? "delta and barred delta" : "delta", "84", delta);
        outfile->Printf("    %-36s %-18s %10.2f\n", "Occupied Fock (double tilde)", "86", occupied);
        outfile->Printf("    %-36s %-18s %10.2f\n", "Doubles residual incl. virtual Fock", "75-81, 85, 93", r2);
        outfile->Printf("    %-36s %-18s %10.2f\n", "Amplitude updates and DIIS", ro ? "104, 107" : "103, 106", update);
        outfile->Printf("    %-36s %-18s %10.2f\n", "Correlation energy", "102", energy);
    }
};

void DLPNOCCSD::compute_R_iajb(std::vector<SharedMatrix>& R_iajb, std::vector<SharedMatrix>& Rn_iajb,
                               CCSDTimings* timings) {

    timer_on("DLPNO-CCSD: Compute R2");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Compute intermediates to make our lives easier
    auto beta = compute_beta(); // n_lmo_pairs * (nlmo_ij, nlmo_ij)
    if (timings) timings->record(timings->beta);
    auto gamma = compute_gamma(); // n_lmo_pairs * (npno_ij, npno_ij)
    if (timings) timings->record(timings->gamma);
    auto delta = compute_delta(); // n_lmo_pairs * (npno_ij, npno_ij)
    if (timings) timings->record(timings->delta);
    auto Fkj_double_tilde = compute_Fkj_double_tilde(); // (nlmo, nlmo)
    if (timings) timings->record(timings->occupied);

    // Zero out residuals
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij]->zero();
        Rn_iajb[ij]->zero();
    }

    // Sort pairs by the approximate number of operations (for maximal parallel efficiency)
    std::vector<std::pair<int, size_t>> ij_cost_tuple(n_lmo_pairs);

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        size_t cost = 0;

        if (i <= j) {
            // Cost of PNO projections
            for (const int k : lmopair_to_lmos_[ij]) {
                for (const int l : lmopair_to_lmos_[ij]) {
                    int kl = i_j_to_ij_[k][l];
                    if (kl == -1) continue;

                    cost += n_pno_[ij] * n_pno_[ij] * n_pno_[kl];
                    cost += n_pno_[ij] * n_pno_[kl] * n_pno_[kl];
                } // end l
            } // end k
        } else {
            // Cost of PNO projections
            for (const int k : lmopair_to_lmos_[ij]) {
                int ik = i_j_to_ij_[i][k], jk = i_j_to_ij_[j][k];

                cost += n_pno_[ij] * n_pno_[ij] * n_pno_[ik];
                cost += n_pno_[ij] * n_pno_[ik] * n_pno_[ik];
                cost += n_pno_[ij] * n_pno_[ij] * n_pno_[jk];
                cost += n_pno_[ij] * n_pno_[jk] * n_pno_[jk];
            } // end k
        } // end else

        ij_cost_tuple[ij] = std::make_pair(ij, cost);
    }

    std::ranges::sort(ij_cost_tuple, std::greater<>{}, &std::pair<int, size_t>::second);

    // Compute residual for doubles amplitude
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij_idx = 0; ij_idx < n_lmo_pairs; ++ij_idx) {
        const int ij = ij_cost_tuple[ij_idx].first;

        const auto& [i, j] = ij_to_i_j_[ij];
        bool is_weak_pair = (i_j_to_ij_strong_[i][j] == -1);
        int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int npno_ij = n_pno_[ij];

        // Skip if this pair is a "weak pair"
        if (is_weak_pair) continue;


        if (i <= j) {
            // R_{ij}^{ab} += \widetilde{B}^{Q}_{ai} \widetilde{B}^{Q}_{bj} (Jiang Eq. 75)
            auto K_ij = linalg::doublet(i_Qa_t1_[ij], i_Qa_t1_[ji], true, false); // (Q, a) (Q, b) -> (a, b)
            R_iajb[ij]->add(K_ij);
            if (i != j) R_iajb[ji]->add(K_ij->transpose());

            // A_{ij}^{ab} = \widetilde{B}^{Q}_{ac} * t_{ij}^{cd} * \widetilde{B}^{Q}_{bd} (Jiang Eq. 76)
            auto A_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
            A_ij->zero();

            auto qma_ij = QIA_PNO(ij); // naux_ij * (nlmo_ij, npno_ij)
            auto qab_ij = QAB_PNO(ij); // naux_ij * (npno_ij, npno_ij)
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                // Form the T1-dressed Qab intermediate on the fly; it is used once.
                // \widetilde{B}^{Q}_{ab} = B^{Q}_{ab} - t_{k}^{a} B^{Q}_{kb} (Jiang Eq. 93)
                auto Qab_t1 = qab_ij[q_ij]->clone(); // (a, b)
                Qab_t1->subtract(linalg::doublet(T_n_ij_[ij], qma_ij[q_ij], true, false)); // (k, a) (k, b) -> (a, b)

                // A_{ij}^{ab} = \widetilde{B}^{Q}_{ac} * t_{ij}^{cd} * \widetilde{B}^{Q}_{bd} (Jiang Eq. 76)
                A_ij->add(linalg::triplet(Qab_t1, T_iajb_[ij], Qab_t1, false, false, true)); // (a, c) (c, d) (b, d)
            } // end q_ij
            R_iajb[ij]->add(A_ij);
            if (i != j) R_iajb[ji]->add(A_ij->transpose());

            std::vector<int> pair_ext_domain;
            const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

            // => These two intermediates involve the expensive S(a_{kl}, a_{ij}) PNO projection matrices

            // B_{ij}^{ab} = t_{kl}^{ab} * \beta_{ij}^{kl} (Jiang Eq. 77)
            auto B_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
            B_ij->zero();

            // F_{bc}'' = F_{bc}' - u_{kl}^{bd} K_{kl}^{cd} (Jiang Eq. 85)
            auto F_bc_double_tilde = Fab_[ij]->clone();

            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                int k = lmopair_to_lmos_[ij][k_ij];
                for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                    int l = lmopair_to_lmos_[ij][l_ij];
                    int kl = i_j_to_ij_[k][l];
                    if (kl == -1 || n_pno_[kl] == 0) continue;

                    const auto S_ij_kl = S_PNO(ij, kl, S_ij, pair_ext_domain);

                    // B contributions
                    // (a_{kl}, b_{kl}) -> (a_{ij}, b_{ij})
                    auto T_kl = linalg::triplet(S_ij_kl, T_iajb_[kl], S_ij_kl, false, false, true);
                    // \beta_{ij}^{kl} T_{kl}^{ab}
                    T_kl->scale((*beta[ij])(k_ij, l_ij));
                    B_ij->add(T_kl);

                    // F_double_tilde contributions
                    auto E_temp = linalg::doublet(Tt_iajb_[kl], K_iajb_[kl], false, true); // (b, d) (c, d) -> (b, c)

                    // (b_{kl}, c_{kl}) -> (b_{ij}, c_{ij})
                    F_bc_double_tilde->subtract(linalg::triplet(S_ij_kl, E_temp, S_ij_kl, false, false, true));
                } // end l_ij
            } // end k_ij
            R_iajb[ij]->add(B_ij);
            if (i != j) R_iajb[ji]->add(B_ij->transpose());

            // E_{ij}^{ab} = t_{ij}^{ac} F_{bc}'' (Jiang Eq. 80)
            // For the residual contribution, this needs to be symmetrized
            // P_{ij}^{ab} t_{ij}^{ac} F_{bc}'' => t_{ij}^{ac} F_{bc}'' + F_{ac}'' t_{ij}^{cb}
            auto E_ij = linalg::doublet(T_iajb_[ij], F_bc_double_tilde, false, true);
            E_ij->add(linalg::doublet(F_bc_double_tilde, T_iajb_[ij], false, false));

            R_iajb[ij]->add(E_ij);
            if (i != j) R_iajb[ji]->add(E_ij->transpose());
        } // end if

        // C_{ij}^{ab} = [-\gamma_{ki}^{ac} - (i k | a_{ij} c_{kj})] t_{kj}^{bc} (Jiang Eq. 78)
        auto C_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
        C_ij->zero();

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            int k = lmopair_to_lmos_[ij][k_ij];
            int ki = i_j_to_ij_[k][i], kj = i_j_to_ij_[k][j];

            auto gamma_total = J_ikac_non_proj_[ij][k_ij]->clone(); // (i k | a_{ij} c_{kj})
            gamma_total->add(linalg::triplet(S_PNO(ij, ki), gamma[ki], S_PNO(ki, kj))); // (a_{ki}, c_{ki}) -> (a_{ij}, c_{kj})

            // (a_{ij}, c_{kj}) (b_{kj}, c_{kj}) (b_{kj}, b_{ij}) -> (a_{ij}, b_{ij})
            C_ij->subtract(linalg::triplet(gamma_total, T_iajb_[kj], S_PNO(kj, ij), false, true, false));
        }
        // Add all the C terms to the non-symmetrized R buffer
        // P_{ij}^{ab} [0.5 C_{ij}^{ab} + C_{ij}^{ba}] (Jiang Eq. 19)
        auto C_ij_total = C_ij->clone();
        C_ij_total->scale(0.5);
        C_ij_total->add(C_ij->transpose());
        Rn_iajb[ij]->add(C_ij_total);

        // D_{ij}^{ab} = 0.5 [\delta_{ik}^{ac} + 2 (i a_{ij} | k c_{jk}) - (i k | a_{ij} c_{jk})] u_{jk}^{bc}  (Jiang Eq. 79)
        auto D_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
        D_ij->zero();

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            int k = lmopair_to_lmos_[ij][k_ij];
            int ik = i_j_to_ij_[i][k], jk = i_j_to_ij_[j][k];

            // 2 (i a_{ij} | k c_{jk}) - (i k | a_{ij} c_{jk})
            auto delta_total = K_iakc_non_proj_[ij][k_ij]->clone();
            delta_total->scale(2.0);
            delta_total->subtract(J_ikac_non_proj_[ij][k_ij]);

            // (a_{ik}, c_{ik}) -> (a_{ij}, c_{jk})
            delta_total->add(linalg::triplet(S_PNO(ij, ik), delta[ik], S_PNO(ik, jk)));

            // (a_{ij}, c_{jk}) (b_{jk} c_{jk}) (b_{jk}, b_{ij}) -> (a_{ij}, b_{ij})
            D_ij->add(linalg::triplet(delta_total, Tt_iajb_[jk], S_PNO(jk, ij), false, true, false));
        }
        D_ij->scale(0.5);
        Rn_iajb[ij]->add(D_ij);

        // G_{ij}^{ab} = -t_{ik}^{ab} F_{kj}'' (Jiang Eq. 81)
        auto G_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
        G_ij->zero();

        for (int k = 0; k < naocc; ++k) {
            int ik = i_j_to_ij_[i][k];
            if (ik == -1) continue;

            // (a_{ik}, b_{ik}) -> (a_{ij}, b_{ij})
            auto T_ik = linalg::triplet(S_PNO(ij, ik), T_iajb_[ik], S_PNO(ik, ij), false, false, false);
            T_ik->scale((*Fkj_double_tilde)(k, j));
            G_ij->subtract(T_ik);
        }
        Rn_iajb[ij]->add(G_ij);
    } // end ij

    // Add the contributions from projection corrections
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i_j_to_ij_strong_[i][j] != -1) {
            R_iajb[ij]->add(Rn_iajb[ij]);
            R_iajb[ij]->add(Rn_iajb[ji]->transpose());
        } else {
            R_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            R_iajb[ij]->zero();
        }
    }

    timer_off("DLPNO-CCSD: Compute R2");
}

double DLPNOCCSD::singles_fock_energy(const std::vector<SharedMatrix>& singles) const {
    // E_corr = 2 f_ia t_i^a + (2(ia|jb)-(ib|ja))(t_ij^ab+t_i^a t_j^b).
    // This term survives at a mixed-rank reference, and is needed throughout
    // every Brueckner macroiteration, even though the optimized singles vanish.
    double energy = 0.0;
    for (int i = 0; i < nalpha_ - nfrzc(); ++i) {
        const int ii = i_j_to_ij_[i][i];
        auto F = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>{i}, lmopair_to_paos_[ii]);
        auto F_pno = linalg::doublet(F, X_pno_[ii])->transpose();
        energy += F_pno->vector_dot(singles[i]);
    }
    return energy;
}

void DLPNOCCSD::lccsd_iterations() {

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    CCSDTimings times;
    outfile->Printf("\n  ==> DLPNO-CCSD Iterations <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                       Corr. Energy    Delta E    Max RMS1   Max RMS2  Time (s)\n");

    // => Initialize Residuals and Amplitudes <= //

    std::vector<SharedMatrix> R_ia(naocc);
    std::vector<SharedMatrix> Rn_iajb(n_lmo_pairs);
    std::vector<SharedMatrix> R_iajb(n_lmo_pairs);

    // => Initialize Singles Residuals and Amplitudes <= //
    T_ia_.clear();
    T_ia_.resize(naocc);

#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        T_ia_[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        R_ia[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
    }

    // => Initialize Doubles Residuals and Amplitudes <= //

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
    }

    // => Thread buffers <= //

    std::vector<std::vector<SharedMatrix>> R_ia_buffer(nthreads);
    for (int thread = 0; thread < nthreads; ++thread) {
        R_ia_buffer[thread].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            R_ia_buffer[thread][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        }
    }

    double t1_damping = options_.get_double("DLPNO_T1_DAMPING");
    double t2_damping = options_.get_double("DLPNO_T2_DAMPING");
    const double e_conv = options_.get_double("E_CONVERGENCE");
    const double r_conv = options_.get_double("R_CONVERGENCE");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    bool e_converged = false, r_converged = false;
    double prev_max_rms = std::numeric_limits<double>::infinity();
    double best_rms = std::numeric_limits<double>::infinity();
    double level_shift = 0.0;
    int stagnant_iters = 0;
    int diis_cooldown = 0;
    bool diis_initialized = false;

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "LCCSD DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::InCore);


    i_Qk_t1_.clear();
    i_Qa_t1_.clear();

    T_n_ij_.clear();

    i_Qk_t1_.resize(n_lmo_pairs);
    i_Qa_t1_.resize(n_lmo_pairs);

    T_n_ij_.resize(n_lmo_pairs);

    // Orbital updates and convergence checks must use converged CC amplitudes.
    while (!(e_converged && r_converged)) {
        // RMS of residual per single LMO, for assessing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = CCSDTimings::Clock::now();
        times.start = time_start;

        project_t1();
        times.record(times.project);

        // Step 2: T1-dress integrals and Fock matrices
        t1_ints();
        times.record(times.df);
        t1_fock();
        times.record(times.fock);

        // Step 3: Compute R1 residual
        compute_R_ia(R_ia, R_ia_buffer);

        // Get rms of R_ia
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            R_ia_rms[i] = R_ia[i]->rms();
        }

        times.record(times.r1);

        // Step 4: Compute R2 residual
        compute_R_iajb(R_iajb, Rn_iajb, &times);

        // Get rms of R_iajb
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_rms[ij] = R_iajb[ij]->rms();
        }

        times.record(times.r2);

        const double r_curr1 = *std::max_element(R_ia_rms.begin(), R_ia_rms.end());
        const double r_curr2 = *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
        const double max_rms = std::max(r_curr1, r_curr2);
        if (!std::isfinite(max_rms)) {
            throw PSIEXCEPTION("Nonfinite LCCSD residual.");
        }

        // Guard strongly correlated / stretched-bond iterations against LMP2-guess
        // overshoot, small denominators, and DIIS subspace stagnation without altering
        // well-behaved solves (level_shift stays 0.0 unless instability is detected;
        // converged fixed points R = 0 are exact and unaffected by level_shift).
        if (diis_cooldown == 0 && diis.subspace_size() >= 3) {
            const bool stagnant = (diis.subspace_size() >= 6 && stagnant_iters >= 6 && max_rms > 10.0 * r_conv);
            const bool overshoot = (max_rms > 3.0 * best_rms && max_rms > 1.0e-4) ||
                                   (iteration > 2 && e_curr > 0.0 && best_rms < 1.0e-2);
            if (stagnant || overshoot) {
                level_shift = std::min(3.0, std::max(0.5, level_shift + 0.5));
                outfile->Printf("  Resetting LCCSD DIIS subspace (%s, Max RMS = %10.3e); applying level shift %.2f Eh.\n",
                                stagnant ? "stagnation" : "overshoot", max_rms, level_shift);
                diis.reset_subspace();
                stagnant_iters = 0;
                best_rms = max_rms;
                diis_cooldown = 2;
            }
        }

        double eff_t1_damping = t1_damping;
        double eff_t2_damping = t2_damping;
        bool skip_diis = false;
        if (diis_cooldown > 0) {
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
            skip_diis = true;
            --diis_cooldown;
        } else if ((iteration == 1 && max_rms > 1.2e-2) || (iteration > 1 && e_curr > 0.0)) {
            level_shift = std::min(3.0, std::max(0.5, level_shift));
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
            skip_diis = true;
        } else if (iteration > 1 && max_rms > 1.5 * prev_max_rms && max_rms > 1.0e-3) {
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
        }

        if (max_rms < 0.95 * best_rms) {
            best_rms = max_rms;
            stagnant_iters = 0;
        } else if (!skip_diis) {
            ++stagnant_iters;
        }
        prev_max_rms = max_rms;

        // Update Singles Amplitude (Jiang Eq. 103)
#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                const double raw_denom = e_pno_[ii]->get(a_ii) - F_lmo_->get(i, i);
                const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                if (std::fabs(denom) > 1.0e-14) {
                    (*T_ia_[i])(a_ii, 0) -= (1.0 - eff_t1_damping) * (*R_ia[i])(a_ii, 0) / denom;
                }
            } // end a_ii
        } // end i

        // Update Doubles Amplitude (Jiang Eq. 106). Eq. 104 uses F_aa for singles.
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                    const double raw_denom =
                        e_pno_[ij]->get(a_ij) + e_pno_[ij]->get(b_ij) - F_lmo_->get(i, i) - F_lmo_->get(j, j);
                    const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                    if (std::fabs(denom) > 1.0e-14) {
                        (*T_iajb_[ij])(a_ij, b_ij) -= (1.0 - eff_t2_damping) * (*R_iajb[ij])(a_ij, b_ij) / denom;
                    }
                }
            }

        }

        // DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy and subsequent perturbative (T)/(Q) stages).
        if (!skip_diis) {
            std::vector<SharedMatrix> T_vecs;
            T_vecs.reserve(T_ia_.size() + T_iajb_.size());
            T_vecs.insert(T_vecs.end(), T_ia_.begin(), T_ia_.end());

            std::vector<SharedMatrix> R_vecs;
            R_vecs.reserve(R_ia.size() + R_iajb.size());
            R_vecs.insert(R_vecs.end(), R_ia.begin(), R_ia.end());
            // Weak-pair amplitudes stay at LMP2 and have zero residual.
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                T_vecs.push_back(T_iajb_[ij]);
                R_vecs.push_back(R_iajb[ij]);
            }

            auto T_vecs_flat = flatten_mats(T_vecs);
            auto R_vecs_flat = flatten_mats(R_vecs);

            if (!diis_initialized) {
                diis.set_error_vector_size(R_vecs_flat);
                diis.set_vector_size(T_vecs_flat);
                diis_initialized = true;
            }

            diis.add_entry(R_vecs_flat.get(), T_vecs_flat.get());
            diis.extrapolate(T_vecs_flat.get());

            copy_flat_mats(T_vecs_flat, T_vecs);
        }
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);

        // Update symmetrized doubles amplitude
        // Tt_iajb (or U_iajb)
        // u_{ij}^{ab} = 2t_{ij}^{ab} - t_{ij}^{ba}
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ij++) {
            Tt_iajb_[ij] = T_iajb_[ij]->clone();
            Tt_iajb_[ij]->scale(2.0);
            Tt_iajb_[ij]->subtract(T_iajb_[ij]->transpose());
        }

        // evaluate convergence using current amplitudes and residuals
        e_prev = e_curr;

        // Compute LCCSD energy (Jiang Eq. 45, local form in Eq. 102)
        // E_{CCSD} = (t_{ij}^{ab} + t_{i}^{a}t_{j}^{b}) L_{ij}^{ab}
        // Note, the singles contribution to weak pairs is still computed!!!
        times.record(times.update);
        e_curr = 0.0, e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

            if (schur_) {
                const double e_ij = large_pair_energy(ij, T_iajb_large_[ij], T_ia_[i], T_ia_[j]);
                e_curr += e_ij;
                if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
                continue;
            }

            auto T_i = linalg::doublet(S_PNO(ij, ii), T_ia_[i]);
            auto T_j = linalg::doublet(S_PNO(ij, jj), T_ia_[j]);

            // \tau_{ij}^{ab} = (t_{ij}^{ab} + t_{i}^{a}t_{j}^{b})
            auto tau = T_iajb_[ij]->clone();

            for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                    (*tau)(a_ij, b_ij) += (*T_i)(a_ij, 0) * (*T_j)(b_ij, 0);
                } // end b_ij
            } // end a_ij

            double e_ij = tau->vector_dot(L_iajb_[ij]);

            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }
        e_curr += singles_fock_energy();
        times.record(times.energy);
        if (!std::isfinite(e_curr)) {
            throw PSIEXCEPTION("Nonfinite LCCSD correlation energy.");
        }

        r_converged = (fabs(r_curr1) < r_conv) && (fabs(r_curr2) < r_conv);
        e_converged = (fabs(e_curr - e_prev) < e_conv);

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @LCCSD iter %3d: %16.12f %10.3e %10.3e %10.3e %8.2f\n", iteration,
                        e_curr, e_curr - e_prev, r_curr1, r_curr2, elapsed.count());

        iteration++;

        if (!(e_converged && r_converged) && iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    times.print(false);
    e_lccsd_ = e_curr - e_weak;
    de_weak_ = e_weak;
}

double DLPNOCCSD::compute_dlpno_ccsd_energy() {
    timer_on("DLPNO-CCSD");

    // Any Lambda amplitudes or density from an earlier Brueckner
    // macroiteration no longer correspond to the current orbitals.
    reset_lambda_state();

    print_header();

    timer_on("Setup Orbitals");
    setup_orbitals();
    timer_off("Setup Orbitals");

    timer_on("Overlap Ints");
    compute_overlap_ints();
    timer_off("Overlap Ints");

    timer_on("Dipole Ints");
    compute_dipole_ints();
    timer_off("Dipole Ints");

    timer_on("Compute Metric");
    compute_metric();
    timer_off("Compute Metric");

    // Adjust parameters for "crude" prescreening
    T_CUT_MKN_ *= 100;
    T_CUT_DO_ *= 2;

    outfile->Printf("  ==> Crude Prescreening (Determines Semicanonical-MP2 Pairs) <==\n\n");
    outfile->Printf("    T_CUT_MKN set to %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_DO  set to %6.3e\n\n", T_CUT_DO_);

    timer_on("Sparsity");
    prep_sparsity(true, false);
    timer_off("Sparsity");

    timer_on("Crude DF Ints");
    compute_qia();
    timer_off("Crude DF Ints");

    timer_on("Initial Pair Prescreening");
    pair_prescreening<true>();
    timer_off("Initial Pair Prescreening");

    // Reset Sparsity After
    T_CUT_MKN_ *= 0.01;
    T_CUT_DO_ *= 0.5;

    outfile->Printf("  ==> Refined Prescreening (Determines Strong and Weak Pairs) <==\n\n");
    outfile->Printf("    T_CUT_MKN reset to %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_DO  reset to %6.3e\n\n", T_CUT_DO_);

    timer_on("Sparsity");
    prep_sparsity(false, false);
    timer_off("Sparsity");

    timer_on("Refined DF Ints");
    print_integral_sparsity();
    const auto riatom_to_bfs1_fit = riatom_to_bfs1_;
    const auto riatom_to_lmos_fit = riatom_to_lmos_ext_;
    compute_qia(true);
    timer_off("Refined DF Ints");

    timer_on("Refined Pair Prescreening");
    pair_prescreening<false>();
    timer_off("Refined Pair Prescreening");

    // Set variables from LMP2
    const double e_scf = reference_energy_;
    const double e_lmp2_corr = e_lmp2_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double e_lmp2_singles_corr = e_lmp2_singles_ + de_pno_singles_total_;
    const double e_lmp2_doubles_corr = e_lmp2_corr - e_lmp2_singles_corr;
    const double e_lmp2_total = e_scf + e_lmp2_corr;

    set_scalar_variable("MP2 CORRELATION ENERGY", e_lmp2_corr);
    set_scalar_variable("MP2 SINGLES ENERGY", e_lmp2_singles_corr);
    set_scalar_variable("MP2 DOUBLES ENERGY", e_lmp2_doubles_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_lmp2_corr);
    set_scalar_variable("MP2 TOTAL ENERGY", e_lmp2_total);
    set_scalar_variable("CURRENT ENERGY", e_lmp2_total);

    print_mp2_results(e_lmp2_corr, e_lmp2_total, false);

    // Now we do the hard stuff (CCSD)
    timer_on("Sparsity");
    prep_sparsity(false, true);
    timer_off("Sparsity");

    recompute_pnos();

    timer_on("DF Ints");
    // Rebuild any occupied blocks whose domains changed in the final sparsity pass.
    for (int a = 0; a < molecule_->natom(); ++a) {
        if (riatom_to_bfs1_fit[a] != riatom_to_bfs1_[a] || riatom_to_lmos_fit[a] != riatom_to_lmos_ext_[a])
            for (const int q : atom_to_ribf_[a]) qij_[q].reset();
    }
    compute_qij();
    compute_qab();
    timer_off("DF Ints");

    prepare_ccsd_integrals();

    timer_on("LCCSD");
    lccsd_iterations();
    timer_off("LCCSD");

    // Lambda and CCSDT consume disk-backed PNO integrals built in this stage.
    // Preserve only the requested files. The last consumer deletes them.
    const bool ccsdt_follows = algorithm_ == DLPNOMethod::CCSDT ||
                               algorithm_ == DLPNOMethod::CCSDT_Q ||
                               algorithm_ == DLPNOMethod::CCSDTQ;
    const bool keep_pno_integrals = ccsdt_follows || lambda_requested_;
    psio_->close(PSIF_DLPNO_QIA_PNO, keep_pno_integrals && write_qia_pno_);
    psio_->close(PSIF_DLPNO_QAB_PNO, keep_pno_integrals && write_qab_pno_);

    print_results();

    timer_off("DLPNO-CCSD");

    double e_ccsd_corr = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsd_total = e_scf + e_ccsd_corr;

    set_scalar_variable("CCSD CORRELATION ENERGY", e_ccsd_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsd_corr);
    set_scalar_variable("CCSD TOTAL ENERGY", e_ccsd_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsd_total);

    // psivars for LCCSD energy components
    set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("DLPNO SC-LMP2 PAIR ENERGY", de_lmp2_eliminated_);
    set_scalar_variable("DLPNO DIPOLE ENERGY", de_dipole_);
    set_scalar_variable("DLPNO PNO TRUNCATION ERROR", de_pno_total_);

    return e_ccsd_total;
}

void DLPNOCCSD::post_ccsd_correction(DLPNOCCSDPhase phase) {
    // Solve the left-hand equations only for a requested final result.
    if (!lambda_requested_) return;

    if (write_qia_pno_) psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
    if (write_qab_pno_) psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);

    // The Lambda2-only Brueckner approximation is selectable independently of (T).
    solve_lambda(phase != DLPNOCCSDPhase::FinalBrueckner || options_.get_bool("DLPNO_BRUECKNER_LAMBDA1"));
    if (write_qia_pno_) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
    if (write_qab_pno_) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
    if (onepdm_requested_) compute_ao_opdm();
}

double DLPNOCCSD::compute_orbital_reference_energy() { return compute_dlpno_ccsd_energy(); }

void DLPNOCCSD::require_converged_brueckner_reference(int stage_rank, const std::string& stage) const {
    if (brueckner_orbs_ && !brueckner_converged_ && stage_rank > brueckner_reference_rank_) {
        throw PSIEXCEPTION("DLPNO-" + stage +
                           " cannot run before the selected Brueckner orbital reference has converged.");
    }
}

SharedMatrix DLPNOCCSD::brueckner_singles_generator(const SharedMatrix& C_opt) {
    const int naocc = nalpha_ - nfrzc();
    const int nactmo = C_opt->ncol();
    std::vector<int> occ(naocc);
    std::iota(occ.begin(), occ.end(), 0);
    SharedMatrix C_occ = submatrix_cols(*C_opt, occ);

    // S_ij = <i_opt|j_lmo>, S_pa = <p_opt|a_jj>
    // t_i^p = sum_{ja} S_ij S_pa t_j^a
    SharedMatrix S_ij = linalg::triplet(C_occ, reference_wavefunction_->S(), C_lmo_, true, false, false);
    SharedMatrix T_ip_lmo = std::make_shared<Matrix>("Singles in complete optimizer frame", naocc, nactmo);
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        SharedMatrix C_pno_ii = linalg::doublet(submatrix_cols(*C_pao_, lmopair_to_paos_[ii]), X_pno_[ii]);
        SharedMatrix S_pa = linalg::triplet(C_opt, reference_wavefunction_->S(), C_pno_ii, true, false, false);
        SharedMatrix T_ip = linalg::doublet(S_pa, T_ia_[i]);
        for (int p = 0; p < nactmo; ++p) T_ip_lmo->set(i, p, T_ip->get(p, 0));
    }
    SharedMatrix T_ia = linalg::doublet(S_ij, T_ip_lmo);
    SharedMatrix kappa = std::make_shared<Matrix>("Brueckner singles generator", nactmo, nactmo);

    // kappa_ia = t_i^a, kappa_ai = -kappa_ia
    for (int i = 0; i < naocc; ++i) {
        for (int a = naocc; a < nactmo; ++a) {
            kappa->set(i, a, T_ia->get(i, a));
            kappa->set(a, i, -T_ia->get(i, a));
        }
    }
    set_scalar_variable("BRUECKNER ORBITAL RESIDUAL MAX", kappa->absmax());
    return kappa;
}

SharedMatrix RO_DLPNOCCSD::brueckner_singles_generator(const SharedMatrix& C_opt) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc();
    const int nactmo = C_opt->ncol();
    std::vector<int> occ(naocc);
    std::iota(occ.begin(), occ.end(), 0);
    SharedMatrix C_occ = submatrix_cols(*C_opt, occ);

    // S_ij = <i_opt|j_lmo>, S_pa = <p_opt|a_jj>
    // t_i^p = sum_{ja} S_ij S_pa t_j^a
    SharedMatrix S_ij = linalg::triplet(C_occ, reference_wavefunction_->S(), C_lmo_, true, false, false);
    std::array<SharedMatrix, 2> T_ia;
    for (int spin = 0; spin < 2; ++spin) {
        SharedMatrix T_ip_lmo = std::make_shared<Matrix>("RO singles in optimizer frame", naocc, nactmo);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            SharedMatrix C_pno_ii = linalg::doublet(submatrix_cols(*C_pao_, lmopair_to_paos_[ii]), X_pno_[ii]);
            SharedMatrix S_pa = linalg::triplet(C_opt, reference_wavefunction_->S(), C_pno_ii, true, false, false);
            SharedMatrix T_ip = linalg::doublet(S_pa, T_ia_spin_[spin][i]);
            for (int p = 0; p < nactmo; ++p) T_ip_lmo->set(i, p, T_ip->get(p, 0));
        }
        T_ia[spin] = linalg::doublet(S_ij, T_ip_lmo);
    }
    SharedMatrix kappa = std::make_shared<Matrix>("Spin-restricted Brueckner singles generator", nactmo, nactmo);
    double T_ia_max = 0.0, T_iw_max = 0.0, T_wa_max = 0.0;

    // roccsd.py spin_restricted_brueckner_rotation uses C_opt = C_ref exp(kappa)^T.
    // For each rotation s, kappa_{pq} = +s and kappa_{qp} = -s.
    // Each SOMO occurs once, so C_opt^T S C_opt = I.
    for (int i = 0; i < nbocc; ++i) {
        // DOCC -> virtual: kappa_ia = (t_i^a(alpha) + t_i^a(beta)) / 2
        // The convergence test uses the full spin sum.
        for (int a = naocc; a < nactmo; ++a) {
            const double t_ia = T_ia[0]->get(i, a) + T_ia[1]->get(i, a);
            const double kappa_ia = 0.5 * t_ia;
            kappa->set(i, a, kappa_ia);
            kappa->set(a, i, -kappa_ia);
            T_ia_max = std::max(T_ia_max, std::fabs(t_ia));
        }

        // DOCC -> SOMO: kappa_iw = t_i^w(beta) / sqrt(2)
        for (int w = nbocc; w < naocc; ++w) {
            const double kappa_iw = T_ia[1]->get(i, w) / std::sqrt(2.0);
            kappa->set(i, w, kappa_iw);
            kappa->set(w, i, -kappa_iw);
            T_iw_max = std::max(T_iw_max, std::fabs(kappa_iw));
        }
    }

    // SOMO -> virtual: kappa_wa = t_w^a(alpha) / sqrt(2)
    for (int w = nbocc; w < naocc; ++w) {
        for (int a = naocc; a < nactmo; ++a) {
            const double kappa_wa = T_ia[0]->get(w, a) / std::sqrt(2.0);
            kappa->set(w, a, kappa_wa);
            kappa->set(a, w, -kappa_wa);
            T_wa_max = std::max(T_wa_max, std::fabs(kappa_wa));
        }
    }

    set_scalar_variable("BRUECKNER MAX SPIN-SUM SINGLES", T_ia_max);
    set_scalar_variable("BRUECKNER MAX DOCC-SOMO SINGLES", T_iw_max);
    set_scalar_variable("BRUECKNER MAX SOMO-VIRTUAL SINGLES", T_wa_max);
    set_scalar_variable("BRUECKNER ORBITAL RESIDUAL MAX", std::max({T_ia_max, T_iw_max, T_wa_max}));
    outfile->Printf("    RO Brueckner: max |T1a+T1b| = %10.3e, max |T_iw|/sqrt(2) = %10.3e, "
                    "max |T_wa|/sqrt(2) = %10.3e\n", T_ia_max, T_iw_max, T_wa_max);
    return kappa;
}

double DLPNOCCSD::compute_energy() {

    if (brueckner_orbs_) {
        // Rank information
        const int nbf = basisset_->nbf();
        const int naocc = nalpha_ - nfrzc();
        int nvirt = nmo() - nalpha_;

        const std::string reference_label = brueckner_reference_rank_ == 4 ? "CCSDTQ" :
                                            brueckner_reference_rank_ == 3 ? "CCSDT" : "CCSD";
        const std::string brueckner_label = brueckner_reference_rank_ == 4 ? "BCCDTQ" :
                                            brueckner_reference_rank_ == 3 ? "BCCDT" : "BCCD";
        outfile->Printf("    Orbital-optimization level: DLPNO-%s\n", brueckner_label.c_str());

        // After the initial set of T1s are computed, rotate the orbitals and recompute everything until convergence
        brueckner_converged_ = false;
        int iteration = 0;
        double T1_max = 1.0;
        const int BRUECKNER_MAXITER = options_.get_int("BRUECKNER_MAXITER");
        const double B_ALPHA = options_.get_double("DLPNO_BRUECKNER_ALPHA");
        const double BRUECKNER_R_CONV = options_.get_double("BRUECKNER_ORBS_R_CONVERGENCE");
        const double BRUECKNER_GMIX_START = options_.get_double("BRUECKNER_GMIX_START");
        const int BRUECKNER_DIIS_START = options_.get_int("BRUECKNER_DIIS_START");
        const int BRUECKNER_DIIS_DELAY = std::max(0, options_.get_int("BRUECKNER_DIIS_DELAY"));
        const int BRUECKNER_DIIS_MAX_VECS = options_.get_int("BRUECKNER_DIIS_MAX_VECS");
        const bool use_brueckner_diis = BRUECKNER_DIIS_START >= 0 && BRUECKNER_DIIS_MAX_VECS >= 2;

        // The orbital optimization lives in one fixed macroiteration-zero MO
        // frame.  kappa_total is an absolute anti-Hermitian coordinate in
        // that frame; unlike the old kappa_ia_old, it is not an incremental
        // rotation whose meaning changes when the LMOs are relocalized.
        const int nactmo = naocc + nvirt;
        SharedMatrix C_brueckner_ref;
        SharedMatrix kappa_total =
            std::make_shared<Matrix>("Accumulated fixed-reference Brueckner kappa", nactmo, nactmo);
        SharedMatrix R_kappa_old;
        double previous_T1_rms = 0.0;
        constexpr double BRUECKNER_MAX_STEP = 0.05;

        DIISManager brueckner_diis(std::max(2, BRUECKNER_DIIS_MAX_VECS), "DLPNO Brueckner orbital DIIS",
                                   DIISManager::RemovalPolicy::LargestError,
                                   DIISManager::StoragePolicy::OnDisk);
        bool brueckner_diis_initialized = false;
        int brueckner_diis_vectors_since_reset = 0;

        double e_dlpno_ccsd = 0.0;

        if (use_brueckner_diis) {
            outfile->Printf(
                "\n    Fixed-reference Brueckner DIIS: collect at iteration %d, extrapolate after %d additional "
                "iterations, max vectors %d\n",
                BRUECKNER_DIIS_START, BRUECKNER_DIIS_DELAY, BRUECKNER_DIIS_MAX_VECS);
            outfile->Printf("    Maximum accepted orbital-rotation step: %7.4f\n", BRUECKNER_MAX_STEP);
        }

        while (!brueckner_converged_) {
            outfile->Printf("\n  ==> Brueckner Orbital Optimization Iteration %d <==\n\n", iteration);

            // Converge the selected rank before evaluating its singles. For
            // BCCDT/BCCDTQ this includes the iterative T3/T4 feedback into T1.
            e_dlpno_ccsd = compute_orbital_reference_energy();

            // A localization branch change invalidates the local linear model
            // represented by both Pulay history and the preceding mixed T1
            // residual.  setup_orbitals() has already aligned harmless phase
            // and permutation changes; this flag is reserved for a genuinely
            // poor occupied-frame transport or maximum-overlap match.
            if (brueckner_localization_frame_discontinuous_) {
                if (brueckner_diis_initialized) {
                    brueckner_diis.reset_subspace();
                    brueckner_diis_vectors_since_reset = 0;
                }
                R_kappa_old.reset();
                previous_T1_rms = 0.0;
            }

            if (iteration == 0) {
                // Save only stages needed by the selected orbital reference.
                // Do not run the final higher-rank method in the starting HF
                // orbitals: its amplitudes would be discarded after rotation.
                for (const std::string label : {"CCSD", "CCSD(T)", "CCSD(T0)",
                                                "CCSDT", "CCSDT(Q)", "CCSDT(Q0)", "CCSDTQ"}) {
                    for (const std::string component : {" TOTAL ENERGY", " CORRELATION ENERGY"}) {
                        if (has_scalar_variable(label + component))
                            set_scalar_variable("INITIAL DLPNO-" + label + component,
                                                scalar_variable(label + component));
                    }
                }
            }

            // Canonicalize the current PAOs only as a complete global virtual
            // bridge out of the changing diagonal-pair PNO spaces.  Neither
            // these orbitals nor the repeatedly localized C_lmo_ are stored in
            // DIIS; both carry iteration-dependent gauges.
            SharedMatrix X_pao_canon;  // canonical transformation of this domain's PAOs to
            SharedVector e_pao_canon;  // energies of the canonical PAOs
            std::vector<int> external_paos(nbf);
            std::iota(external_paos.begin(), external_paos.end(), 0);
            auto S_external = submatrix_rows_and_cols(*S_pao_, external_paos, external_paos);
            auto F_external = submatrix_rows_and_cols(*F_pao_, external_paos, external_paos);
            std::tie(X_pao_canon, e_pao_canon) = orthocanonicalizer(S_external, F_external);
            auto C_pao_canon = linalg::doublet(submatrix_cols(*C_pao_, external_paos), X_pao_canon);
            if (C_pao_canon->ncol() != nvirt) {
                throw PSIEXCEPTION("The canonical PAO rank changed during the Brueckner optimization.");
            }

            // At macroiteration zero, [C_lmo C_pao_canon] is an orthonormal
            // active occupied/virtual reference.  Subsequent optimizer
            // orbitals are always reconstructed from this matrix.
            if (!C_brueckner_ref) C_brueckner_ref = linalg::horzcat({C_lmo_->clone(), C_pao_canon});

            SharedMatrix U = kappa_total->clone();
            U->expm(4, true);
            SharedMatrix C_opt = linalg::doublet(C_brueckner_ref, U, false, true);
            SharedMatrix kappa_opt = brueckner_singles_generator(C_opt);
            T1_max = scalar_variable("BRUECKNER ORBITAL RESIDUAL MAX");
            const double T1_rms = kappa_opt->rms();

            outfile->Printf("\n    Brueckner Iteration %d: Energy = %16.12f, Max |T1| = %10.3e, RMS T1 = %10.3e\n",
                            iteration, e_dlpno_ccsd, T1_max, T1_rms);

            if (fabs(T1_max) < BRUECKNER_R_CONV) {
                brueckner_converged_ = true;
                outfile->Printf("    Brueckner orbital optimization converged in %d iterations!\n", iteration);

                set_scalar_variable("BRUECKNER ITERATIONS", iteration);
                set_scalar_variable("BRUECKNER REFERENCE RANK", brueckner_reference_rank_);
                const double bccd_corr = scalar_variable(reference_label + " CORRELATION ENERGY");
                const double bccd_total = scalar_variable(reference_label + " TOTAL ENERGY");

                set_scalar_variable(brueckner_label + " CORRELATION ENERGY", bccd_corr);
                set_scalar_variable(brueckner_label + " TOTAL ENERGY", bccd_total);
                set_scalar_variable("DLPNO-" + brueckner_label + " CORRELATION ENERGY", bccd_corr);
                set_scalar_variable("DLPNO-" + brueckner_label + " TOTAL ENERGY", bccd_total);
                set_scalar_variable("CURRENT CORRELATION ENERGY", bccd_corr);
                set_scalar_variable("CURRENT ENERGY", bccd_total);
                // Continue from the converged reference amplitudes. The
                // derived hooks run only the remaining higher-rank stages;
                // none of these stages may rotate the optimized orbitals.
                post_ccsd_correction(DLPNOCCSDPhase::FinalBrueckner);
                break;
            } else if (iteration >= BRUECKNER_MAXITER) {
                outfile->Printf(
                    "    WARNING: Brueckner orbital optimization did not converge in %d iterations! Max |T1| = "
                    "%10.3e\n",
                    iteration, T1_max);
                throw PSIEXCEPTION(
                    "Brueckner orbital optimization did not converge; no final Brueckner result was published.");
            }

            // > BRUECKNER OPTIMIZATION < //

            // Parallel-transport the T1 generator to the fixed reference
            // frame. With C_opt = C_ref Q, Q K Q^T is invariant to the
            // occupied and virtual gauges used to build the local equations.
            // C_opt was built as C_ref exp(kappa_total)^T, so this is
            // exactly C_ref^T S C_opt without another AO-basis product.
            // R_kappa = S_ref_opt kappa_opt S_ref_opt^T
            SharedMatrix S_ref_opt = U->transpose();
            SharedMatrix R_kappa =
                linalg::triplet(S_ref_opt, kappa_opt, S_ref_opt, false, false, true);
            SharedMatrix R_kappa_t = R_kappa->transpose();
            R_kappa->subtract(R_kappa_t);
            R_kappa->scale(0.5);

            // A large increase means that a local-space discontinuity or a
            // poor extrapolation has invalidated the Pulay model.  Discard the
            // subspace and resume from the safe fixed-point step.
            if (brueckner_diis_initialized && previous_T1_rms > 0.0 && T1_rms > 1.5 * previous_T1_rms) {
                outfile->Printf("    Resetting Brueckner DIIS after a T1 residual increase (%10.3e -> %10.3e).\n",
                                previous_T1_rms, T1_rms);
                brueckner_diis.reset_subspace();
                brueckner_diis_vectors_since_reset = 0;
            }
            previous_T1_rms = T1_rms;

            // The ordinary fixed-point step is the transported T1 generator.
            // Near convergence, the legacy gradient mixing is retained, but
            // now both vectors live in the same reference frame and the
            // damping factor is applied exactly once.
            SharedMatrix dkappa = R_kappa->clone();
            dkappa->scale(B_ALPHA);
            if (T1_max <= BRUECKNER_GMIX_START && R_kappa_old) {
                SharedMatrix R_kappa_mix = R_kappa_old->clone();
                R_kappa_mix->scale(1.0 - B_ALPHA);
                dkappa->add(R_kappa_mix);
            }
            R_kappa_old = R_kappa->clone();

            // Trust-region safeguard for both ordinary and DIIS steps.
            const double dkappa_max = dkappa->absmax();
            if (dkappa_max > BRUECKNER_MAX_STEP) dkappa->scale(BRUECKNER_MAX_STEP / dkappa_max);

            SharedMatrix kappa_old = kappa_total->clone();
            kappa_total->add(dkappa);
            SharedMatrix kappa_fp = kappa_total->clone();

            bool diis_applied = false;
            if (use_brueckner_diis && iteration >= BRUECKNER_DIIS_START) {
                if (!brueckner_diis_initialized) {
                    brueckner_diis.set_error_vector_size(R_kappa.get());
                    brueckner_diis.set_vector_size(kappa_total.get());
                    brueckner_diis_initialized = true;
                }
                if (brueckner_diis.add_entry(R_kappa.get(), kappa_total.get())) {
                    ++brueckner_diis_vectors_since_reset;
                }
                if (brueckner_diis_vectors_since_reset > BRUECKNER_DIIS_DELAY &&
                    brueckner_diis.subspace_size() >= 2) {
                    diis_applied = brueckner_diis.extrapolate(kappa_total.get());
                }
            }

            // A Pulay combination can leave the local trust region even when
            // every stored fixed-point step was safe.  Limit the accepted
            // displacement from the current orbital state.
            SharedMatrix dkappa_trial = kappa_total->clone();
            dkappa_trial->subtract(kappa_old);
            const double dkappa_trial_max = dkappa_trial->absmax();
            if (diis_applied && dkappa_trial_max > BRUECKNER_MAX_STEP) {
                kappa_total = kappa_fp;
                brueckner_diis.reset_subspace();
                brueckner_diis_vectors_since_reset = 0;
                outfile->Printf(
                    "    Rejected Brueckner DIIS step (%7.4f); using the trust-restricted T1 step instead.\n",
                    dkappa_trial_max);
            } else if (dkappa_trial_max > BRUECKNER_MAX_STEP) {
                dkappa_trial->scale(BRUECKNER_MAX_STEP / dkappa_trial_max);
                kappa_total = kappa_old->clone();
                kappa_total->add(dkappa_trial);
                outfile->Printf("    Brueckner orbital step restricted to %7.4f.\n", BRUECKNER_MAX_STEP);
            } else if (diis_applied) {
                outfile->Printf("    Applied Brueckner DIIS with %d stored vectors.\n",
                                brueckner_diis.subspace_size());
            }

            // Remove roundoff in the nominally anti-Hermitian accumulated
            // coordinate before exponentiation.
            SharedMatrix kappa_total_t = kappa_total->transpose();
            kappa_total->subtract(kappa_total_t);
            kappa_total->scale(0.5);

            // Set brueckner orbitals iteration control to true
            brueckner_iter_ = true;

            // Rebuild the optimizer occupied space from the fixed reference.
            brueckner_rotation(C_brueckner_ref, kappa_total);

            // Recanonicalize LMOs after rotation
            lmo_canonicalize();

            iteration++;
        }
    } else {
        compute_orbital_reference_energy();
        post_ccsd_correction(DLPNOCCSDPhase::SinglePoint);
    }
    write_orbitals();
    return scalar_variable("CURRENT ENERGY");
}

void DLPNOCCSD::print_integral_sparsity() {
    // statistics for number of (MN|K) shell triplets we need to compute

    const size_t nbf = basisset_->nbf();
    const size_t nshell = basisset_->nshell();
    const size_t naux = ribasis_->nbf();
    const size_t naocc = nalpha_ - nfrzc();

    size_t triplets = 0;          // computed (MN|K) triplets with no screening
    size_t triplets_lmo = 0;      // computed (MN|K) triplets with only LMO screening
    size_t triplets_pao = 0;      // computed (MN|K) triplets with only PAO screening
    size_t triplets_lmo_lmo = 0;  // computed (MN|K) triplets with LMO and LMO screening
    size_t triplets_lmo_pao = 0;  // computed (MN|K) triplets with LMO and PAO screening
    size_t triplets_pao_pao = 0;  // computed (MN|K) triplets with PAO and PAO screening

    for (size_t atom = 0; atom < riatom_to_shells1_.size(); atom++) {
        size_t nshellri_atom = atom_to_rishell_[atom].size();
        triplets += nshell * nshell * nshellri_atom;
        triplets_lmo += riatom_to_shells1_[atom].size() * nshell * nshellri_atom;
        triplets_pao += nshell * riatom_to_shells2_[atom].size() * nshellri_atom;
        triplets_lmo_lmo += riatom_to_shells1_[atom].size() * riatom_to_shells1_[atom].size() * nshellri_atom;
        triplets_lmo_pao += riatom_to_shells1_[atom].size() * riatom_to_shells2_[atom].size() * nshellri_atom;
        triplets_pao_pao += riatom_to_shells2_[atom].size() * riatom_to_shells2_[atom].size() * nshellri_atom;
    }
    size_t screened_total = 3 * triplets - triplets_lmo_lmo - triplets_lmo_pao - triplets_pao_pao;
    size_t screened_lmo = triplets - triplets_lmo;
    size_t screened_pao = triplets - triplets_pao;

    // statistics for the number of (iu|Q) integrals we're left with after the transformation

    size_t total_integrals = naocc * nbf * naux + naocc * naocc * naux + nbf * nbf * naux;


    qij_memory_ = 0;
    qia_memory_ = 0;
    qab_memory_ = 0;

    for (size_t atom = 0; atom < riatom_to_shells1_.size(); atom++) {
        qij_memory_ +=
            riatom_to_lmos_ext_[atom].size() * riatom_to_lmos_ext_[atom].size() * atom_to_ribf_[atom].size();
        qia_memory_ +=
            riatom_to_lmos_ext_[atom].size() * riatom_to_paos_ext_[atom].size() * atom_to_ribf_[atom].size();
        qab_memory_ +=
            riatom_to_paos_ext_[atom].size() * riatom_to_paos_ext_[atom].size() * atom_to_ribf_[atom].size();
    }

    const size_t actual_integrals = qij_memory_ + qia_memory_ + qab_memory_;

    outfile->Printf("\n");
    outfile->Printf("    Coefficient sparsity in AO -> LMO transform: %6.2f %% \n", screened_lmo * 100.0 / triplets);
    outfile->Printf("    Coefficient sparsity in AO -> PAO transform: %6.2f %% \n", screened_pao * 100.0 / triplets);
    outfile->Printf("    Coefficient sparsity in combined transforms: %6.2f %% \n", screened_total * 100.0 / (3.0 * triplets));
    outfile->Printf("\n");
    print_memory_line("Initial sparse DF estimate (before PAO packing)", actual_integrals);
    outfile->Printf("    Reduction from dense storage: %.2f %%\n", 100.0 * (1.0 - double(actual_integrals) / total_integrals));
}

void DLPNOCCSD::print_ccsd_thresholds() {
    outfile->Printf("  Detailed DLPNO thresholds and cutoffs:\n");
    if (schur_) outfile->Printf("    DLPNO_SCHUR      = true (experimental frozen pair sources)\n");
    outfile->Printf("    T_CUT_PNO        = %6.4e \n", T_CUT_PNO_);
    outfile->Printf("    T_DIAG_SCALE     = %6.4e \n", T_CUT_PNO_DIAG_SCALE_);
    outfile->Printf("    T_CORE_SCALE     = %6.4e \n", T_CUT_PNO_CORE_SCALE_);
    outfile->Printf("    T_CUT_TRACE      = %6.4e \n", T_CUT_TRACE_);
    outfile->Printf("    T_CUT_ENERGY     = %6.4e \n", T_CUT_ENERGY_);
    outfile->Printf("    T_CUT_PAIRS      = %6.4e \n", T_CUT_PAIRS_);
    outfile->Printf("    T_CUT_PAIRS_MP2  = %6.4e \n", T_CUT_PAIRS_MP2_);
    outfile->Printf("    T_CUT_PRE        = %6.4e \n", T_CUT_PRE_);
    outfile->Printf("    T_CUT_DO_PRE     = %6.4e \n", options_.get_double("T_CUT_DO_PRE"));
    outfile->Printf("    T_CUT_MKN        = %6.4e \n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_PNO_MP2    = %6.4e \n", T_CUT_PNO_MP2_);
    outfile->Printf("    T_CUT_TRACE_MP2  = %6.4e \n", T_CUT_TRACE_MP2_);
    outfile->Printf("    T_CUT_ENERGY_MP2 = %6.4e \n", T_CUT_ENERGY_MP2_);
    outfile->Printf("    T_CUT_DO         = %6.4e \n", T_CUT_DO_);
    outfile->Printf("    T_CUT_DO_IJ      = %6.4e \n", options_.get_double("T_CUT_DO_IJ"));
    outfile->Printf("    T_CUT_DO_UV      = %6.4e \n", options_.get_double("T_CUT_DO_UV"));
    outfile->Printf("    T_CUT_CLMO       = %6.4e \n", options_.get_double("T_CUT_CLMO"));
    outfile->Printf("    T_CUT_CPAO       = %6.4e \n", options_.get_double("T_CUT_CPAO"));
    outfile->Printf("    S_CUT            = %6.4e \n", options_.get_double("S_CUT"));
    outfile->Printf("    F_CUT            = %6.4e \n", options_.get_double("F_CUT"));
    outfile->Printf("    INTS_TOL (AO)    = %6.4e \n", options_.get_double("DLPNO_AO_INTS_TOL"));
    outfile->Printf("    MIN_PNOS         = %6d   \n", options_.get_int("MIN_PNOS"));
}

void DLPNOCCSD::print_header() {
    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                    DLPNO-CCSD                 \n");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("              DOI: 10.1063/5.0219963           \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence            : %s\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    print_ccsd_thresholds();
    const bool post_ccsd_t = algorithm_ == DLPNOMethod::CCSDT || algorithm_ == DLPNOMethod::CCSDT_Q ||
                             algorithm_ == DLPNOMethod::CCSDTQ;
    if (post_ccsd_t && !schur_ && options_["T_CUT_PAIRS_MP2"].has_changed()) {
        outfile->Printf(
            "\n    WARNING: T_CUT_PAIRS_MP2 does not define a separate weak-pair interval for\n"
            "             DLPNO-CCSDT and higher methods. Its value is overridden by\n"
            "             T_CUT_PAIRS = %6.4e, and every retained pair is treated as strong.\n",
            T_CUT_PAIRS_);
    }
    outfile->Printf("\n\n");

    outfile->Printf("  ==> RHF Orbital-Space Information <==\n\n");
    outfile->Printf("   ----------------------------------------------\n");
    outfile->Printf("      NBF   NFRZC   NACT   NDOCC   NVIR   NAUX   \n");
    outfile->Printf("   ----------------------------------------------\n");
    outfile->Printf("    %5d  %5d  %5d   %5d   %5d  %5d\n", basisset_->nbf(), nfrzc(), nalpha_ - nfrzc(), nalpha_,
                                                                                nmo_ - nalpha_, ribasis_->nbf());
    outfile->Printf("   ----------------------------------------------\n\n");

}

void DLPNOCCSD::print_results() {
    const int naocc = i_j_to_ij_.size();
    double t1diag = 0.0;
#pragma omp parallel for reduction(+ : t1diag)
    for (int i = 0; i < naocc; ++i) {
        t1diag += T_ia_[i]->vector_dot(T_ia_[i]);
    }
    t1diag = std::sqrt(t1diag / (2.0 * naocc));
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);
    print_ccsd_results(t1diag);
}

void DLPNOCCSD::print_mp2_results(double e_corr, double e_total, bool ro) const {
    outfile->Printf("\n  ==> %s Results <==\n\n", ro ? "SROLMP2" : "PNO-LMP2");
    if (ro) {
        outfile->Printf("    %-38s %20.12f\n", "SROLMP2 Correlation Energy", e_lmp2_);
    } else {
        outfile->Printf("    %-38s %20.12f\n", "PNO-LMP2 Doubles Energy", e_lmp2_ - e_lmp2_singles_);
        outfile->Printf("    %-38s %20.12f\n", "Singles Fock Energy", e_lmp2_singles_ + de_pno_singles_total_);
    }
    outfile->Printf("    %-38s %20.12f\n", ro ? "Semicanonical SROMP2 Correction" : "Semicanonical MP2 Correction",
                    de_lmp2_eliminated_);
    outfile->Printf("    %-38s %20.12f\n", "Dipole Pair Correction", de_dipole_);
    outfile->Printf("    %-38s %20.12f\n", "PNO Truncation Correction",
                    ro ? de_pno_total_ : de_pno_total_ - de_pno_singles_total_);
    outfile->Printf("    -----------------------------------------------------------\n");
    outfile->Printf("    %-38s %20.12f\n", "Total DLPNO-MP2 Correlation Energy", e_corr);
    outfile->Printf("\n  @Total DLPNO-MP2 Energy: %16.12f\n\n", e_total);
    outfile->Printf("    Semicanonical prescreening and tighter CC cutoffs can give a different\n"
                    "    energy from a standalone DLPNO-MP2 calculation.\n\n");
}

void DLPNOCCSD::print_ccsd_results(double t1diag) const {
    const bool ro = somo_augmented_;
    const double e_corr = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    outfile->Printf("\n  ==> %sDLPNO-CCSD Results <==\n\n", ro ? "RO-" : "");
    outfile->Printf("    %sT1 Diagnostic: %.8f\n", ro ? "ROHF " : "", t1diag);
    if (t1diag > 0.02) outfile->Printf("    Warning: T1 diagnostic exceeds 0.02. CCSD results may be unreliable.\n");
    outfile->Printf("\n    %-38s %20.12f\n", "Reference Energy", reference_energy_);
    outfile->Printf("    %-38s %20.12f\n", ro ? "Strong-Pair RCCSD Contribution" : "Strong-Pair CCSD Contribution", e_lccsd_);
    outfile->Printf("    %-38s %20.12f\n", ro ? "SROLMP2 Weak-Pair Contribution" : "LMP2 Weak-Pair Contribution", de_weak_);
    outfile->Printf("    %-38s %20.12f\n", ro ? "Semicanonical SROMP2 Correction" : "Semicanonical MP2 Correction",
                    de_lmp2_eliminated_);
    outfile->Printf("    %-38s %20.12f\n", "Dipole Pair Correction", de_dipole_);
    outfile->Printf("    %-38s %20.12f\n", "PNO Truncation Correction", de_pno_total_);
    outfile->Printf("    -----------------------------------------------------------\n");
    outfile->Printf("    %-38s %20.12f\n",
                    ro ? "Total RO-DLPNO-CCSD Correlation Energy" : "Total DLPNO-CCSD Correlation Energy", e_corr);
    outfile->Printf("\n  @Total %sDLPNO-CCSD Energy: %16.12f\n", ro ? "Restricted-Open-Shell " : "", reference_energy_ + e_corr);
    if (qro_reference_ && !brueckner_orbs_)
        outfile->Printf("    (QRO reference %16.12f + correlation %16.12f)\n", reference_energy_, e_corr);
    outfile->Printf("    *** A thousand hallelujahs!!!\n\n");
}

RO_DLPNOCCSD::RO_DLPNOCCSD(SharedWavefunction ref_wfn, Options& options) : DLPNOCCSD(ref_wfn, options) {}
RO_DLPNOCCSD::~RO_DLPNOCCSD() {}

void RO_DLPNOCCSD::print_header() {
    const int nbf = basisset_->nbf();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = nalpha_ - nbeta_;

    outfile->Printf("   --------------------------------------------------\n");
    outfile->Printf("     Restricted Open-Shell T1-Transformed DLPNO-CCSD\n");
    outfile->Printf("                    by Andy Jiang                    \n");
    outfile->Printf("       Closed-shell engine: DOI 10.1063/5.0219963   \n");
    outfile->Printf("   --------------------------------------------------\n\n");
    outfile->Printf("  Reference                    : %s\n",
                    qro_reference_ ? "UHF -> QRO" : "ROHF");
    if (qro_reference_) {
        outfile->Printf("  Initial determinant           : QRO\n");
        outfile->Printf("  Input UHF SCF energy          : %20.12f\n", input_scf_energy_);
        outfile->Printf("  QRO reference energy          : %20.12f\n", scalar_variable("QRO REFERENCE ENERGY"));
    }
    outfile->Printf("  PNO selector                 : spin-independent SROMP2\n");
    outfile->Printf("  SOMO treatment               : appended to every pair space\n");
    outfile->Printf("  DLPNO convergence            : %s\n\n",
                    options_.get_str("PNO_CONVERGENCE").c_str());

    print_ccsd_thresholds();
    outfile->Printf("\n");

    outfile->Printf("  ==> ROHF Orbital-Space Information <==\n\n");
    outfile->Printf("   -----------------------------------------------------------------------------\n");
    outfile->Printf("    NBF  NFRZC  ACT-A  ACT-B  DOCC  SOMO  VIRT-A  VIRT-B  NAUX\n");
    outfile->Printf("   -----------------------------------------------------------------------------\n");
    outfile->Printf("   %4d  %5d  %5d  %5d  %4d  %4d  %6d  %6d  %4d\n",
                    nbf, nfrzc(), naocc, nbocc, nbeta_, nsomo,
                    nmo_ - nalpha_, nmo_ - nbeta_, ribasis_->nbf());
    outfile->Printf("   -----------------------------------------------------------------------------\n\n");
}

double RO_DLPNOCCSD::ro_t1_diagnostic() const {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_active_electrons = naocc + nbocc;
    double t1diag_norm = 0.0;

    // This is the standard Psi4 ROHF T1 diagnostic expressed in the common
    // SOMO-augmented diagonal-pair PNO spaces.  For DOCC -> external
    // excitations the spin-adapted combination is t(alpha) + t(beta).
    // DOCC -> SOMO and SOMO -> external excitations are the two allowed
    // semi-internal sectors and carry the conventional factor of two.
#pragma omp parallel for reduction(+ : t1diag_norm)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        const int n_external = n_pno_[ii] - nsomo;

        if (i < nbocc) {
            for (int a = 0; a < n_external; ++a) {
                const double t_spin_adapted =
                    (*T_ia_spin_[static_cast<int>(SpinCase::Alpha)][i])(a, 0) +
                    (*T_ia_spin_[static_cast<int>(SpinCase::Beta)][i])(a, 0);
                t1diag_norm += t_spin_adapted * t_spin_adapted;
            }
            for (int a = n_external; a < n_pno_[ii]; ++a) {
                const double t_beta =
                    (*T_ia_spin_[static_cast<int>(SpinCase::Beta)][i])(a, 0);
                t1diag_norm += 2.0 * t_beta * t_beta;
            }
        } else {
            for (int a = 0; a < n_external; ++a) {
                const double t_alpha =
                    (*T_ia_spin_[static_cast<int>(SpinCase::Alpha)][i])(a, 0);
                t1diag_norm += 2.0 * t_alpha * t_alpha;
            }
        }
    }

    return n_active_electrons > 0 ? 0.5 * std::sqrt(t1diag_norm / n_active_electrons) : 0.0;
}

void RO_DLPNOCCSD::print_results() {
    const double t1diag = ro_t1_diagnostic();
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);
    print_ccsd_results(t1diag);
}

std::vector<double> RO_DLPNOCCSD::compute_semicanonical_sromp2_pair_energies(bool print_header) {
    /*
     * The selector amplitudes deliberately have the same spatial form as
     * closed-shell MP2.  This is the essential SROMP2 idea of Krause and
     * Werner, JCTC 15, 987 (2019), DOI: 10.1021/acs.jctc.8b01012: one set of
     * spin-free amplitudes and therefore one set of PNOs per spatial pair.
     * Ma and Werner subsequently used spin-independent SROMP2 PNOs for
     * PNO-RCCSD, JCTC 16, 3135 (2020), DOI: 10.1021/acs.jctc.0c00192.
     *
     * Only the energy bookkeeping below is spin resolved.  Consequently the
     * PNO occupation, trace, and energy truncation tests remain exactly the
     * closed-shell Jiang implementation, independent of whether i and j are
     * DOCCs or SOMOs.
     */
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const std::array<SharedMatrix, 2> F_lmo_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_lmo_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_lmo_, true, false, false)};
    const std::array<SharedMatrix, 2> F_pao_spin = {
        linalg::triplet(C_pao_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_pao_, F_reference_b_, C_pao_, true, false, false)};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    if (print_header) {
        outfile->Printf("\n  ==> Spin-Restricted Open-Shell Semicanonical MP2 Pair Prescreening <==\n\n");
    }

    for (auto& block : sromp2_pair_energies_) block.assign(n_lmo_pairs, 0.0);
    auto canonical_pao_ij = pair_pao_cache();

    std::vector<double> e_ijs(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i > j) continue;

        const int npao_ij = lmopair_to_paos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        auto i_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);
        auto j_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);

        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            const int q = lmopair_to_ribfs_[ij][q_ij];
            const int centerq = ribasis_->function_to_center(q);
            for (int a_ij = 0; a_ij < npao_ij; ++a_ij) {
                const int a = lmopair_to_paos_[ij][a_ij];
                i_qa->set(q_ij, a_ij,
                          qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][i],
                                       riatom_to_paos_ext_dense_[centerq][a]));
                j_qa->set(q_ij, a_ij,
                          qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][j],
                                       riatom_to_paos_ext_dense_[centerq][a]));
            }
        }

        auto A_solve = submatrix_rows_and_cols(*full_metric_, lmopair_to_ribfs_[ij],
                                                lmopair_to_ribfs_[ij]);
        C_DGESV_wrapper(A_solve, i_qa);
        // ==> Canonicalize PAOs of pair ij <== //
        const auto [X_pao_ij, e_pao_ij] =
            canonical_pao_ij[ij].first ? canonical_pao_ij[ij] : canonical_paos(lmopair_to_paos_[ij], F_pao_);

        auto K_pao_ij = pair_exchange(i_qa, j_qa, X_pao_ij);

        auto T_pao_ij = K_pao_ij->clone();
        for (int a = 0; a < T_pao_ij->nrow(); ++a) {
            for (int b = 0; b < T_pao_ij->ncol(); ++b) {
                const double denominator = F_lmo_->get(i, i) + F_lmo_->get(j, j) -
                                           e_pao_ij->get(a) - e_pao_ij->get(b);
                T_pao_ij->set(a, b, T_pao_ij->get(a, b) / denominator);
            }
        }

        for (const int pair : {ij, ji}) {
            const auto& [occ1, occ2] = ij_to_i_j_[pair];
            SharedMatrix K = pair == ij ? K_pao_ij : K_pao_ij->transpose();
            SharedMatrix T = pair == ij ? T_pao_ij : T_pao_ij->transpose();
            double e_aa = 0.0;
            if (occ1 != occ2) {
                auto L = K->clone();
                L->subtract(K->transpose());
                auto U = T->clone();
                U->subtract(T->transpose());
                e_aa = 0.25 * L->vector_dot(U);
            }
            const double e_ab = (occ2 < nbocc) ? K->vector_dot(T) : 0.0;
            const double e_bb = (occ1 < nbocc && occ2 < nbocc) ? e_aa : 0.0;

            sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::AA)][pair] = e_aa;
            sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::AB)][pair] = e_ab;
            sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::BB)][pair] = e_bb;
            e_ijs[pair] = e_aa + e_ab + e_bb;
            if (i == j) break;
        }
        // Keep the original AA/AB/BB screening decision. Dress the common
        // spatial selector only after both ordered orientations have failed.
        if (schur_ && print_header && i != j) {
            bool screened = true;
            for (const auto& block : sromp2_pair_energies_)
                if (std::fabs(block[ij]) >= T_CUT_PAIRS_MP2_ || std::fabs(block[ji]) >= T_CUT_PAIRS_MP2_)
                    screened = false;
            if (screened) {
                dress_screened_pair(ij, X_pao_ij, e_pao_ij, T_pao_ij);
                const double e_sc = e_ijs[ij] + e_ijs[ji];
                const double direct = K_pao_ij->vector_dot(T_pao_ij);
                const double same = 0.5 * (direct - K_pao_ij->vector_dot(T_pao_ij->transpose()));
                const double parallel = (i < nbocc && j < nbocc) ? 2 * same : same;
                e_ijs[ij] = parallel + (j < nbocc ? direct : 0.0);
                e_ijs[ji] = parallel + (i < nbocc ? direct : 0.0);
                de_sc_dipole_[ij] = e_ijs[ij] + e_ijs[ji] - e_sc;
            }
        }
        if (i == j) {
            // ROHF Brillouin conditions apply to the spin-adapted orbital
            // rotations, not necessarily to Fa(ia) and Fb(ia) separately.
            // Assign their second-order f(ia)t(i,a) contribution to the
            // diagonal spatial pair.  It never changes pair survival because
            // diagonal pairs are retained unconditionally.
            double e_singles = 0.0;
            for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
                const int s = static_cast<int>(sigma);
                if (sigma == SpinCase::Beta && i >= nbocc) continue;
                auto Fia_pao = submatrix_rows_and_cols(
                    *F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
                auto Fia = linalg::doublet(Fia_pao, X_pao_ij);
                auto Fvv_pao = submatrix_rows_and_cols(
                    *F_pao_spin[s], lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
                auto Fvv = linalg::triplet(X_pao_ij, Fvv_pao, X_pao_ij,
                                            true, false, false);
                for (int a = 0; a < Fia->ncol(); ++a) {
                    const double denominator = (*F_lmo_spin[s])(i, i) - (*Fvv)(a, a);
                    if (std::fabs(denominator) > 1.0e-12) {
                        e_singles += (*Fia)(0, a) * (*Fia)(0, a) / denominator;
                    }
                }
            }
            e_ijs[ij] += e_singles;
        }
    }

    return e_ijs;
}

std::vector<double> RO_DLPNOCCSD::update_sromp2_pair_energies() {
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const std::array<SharedMatrix, 2> F_lmo_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_lmo_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_lmo_, true, false, false)};
    const std::array<SharedMatrix, 2> F_pao_spin = {
        linalg::triplet(C_pao_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_pao_, F_reference_b_, C_pao_, true, false, false)};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};
    for (auto& block : sromp2_pair_energies_) block.assign(n_lmo_pairs, 0.0);
    std::vector<double> e_ijs(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        auto K = K_iajb_[ij];
        auto T = T_iajb_[ij];

        double e_aa = 0.0;
        if (i != j) {
            auto L = K->clone();
            L->subtract(K->transpose());
            auto U = T->clone();
            U->subtract(T->transpose());
            e_aa = 0.25 * L->vector_dot(U);
        }
        const double e_ab = (j < nbocc) ? K->vector_dot(T) : 0.0;
        const double e_bb = (i < nbocc && j < nbocc) ? e_aa : 0.0;

        sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::AA)][ij] = e_aa;
        sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::AB)][ij] = e_ab;
        sromp2_pair_energies_[static_cast<int>(DoubleSpinCase::BB)][ij] = e_bb;
        e_ijs[ij] = e_aa + e_ab + e_bb;

        if (i == j) {
            double e_singles = 0.0;
            for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
                const int s = static_cast<int>(sigma);
                if (sigma == SpinCase::Beta && i >= nbocc) continue;
                auto Fia_pao = submatrix_rows_and_cols(
                    *F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
                auto Fia = linalg::doublet(Fia_pao, X_pno_[ij]);
                auto Fvv_pao = submatrix_rows_and_cols(
                    *F_pao_spin[s], lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
                auto Fvv = linalg::triplet(X_pno_[ij], Fvv_pao, X_pno_[ij],
                                            true, false, false);
                for (int a = 0; a < Fia->ncol(); ++a) {
                    const double denominator = (*F_lmo_spin[s])(i, i) - (*Fvv)(a, a);
                    if (std::fabs(denominator) > 1.0e-12) {
                        e_singles += (*Fia)(0, a) * (*Fia)(0, a) / denominator;
                    }
                }
            }
            e_ijs[ij] += e_singles;
        }
    }

    return e_ijs;
}

template<bool crude>
std::vector<double> RO_DLPNOCCSD::compute_pair_energies() {
    if constexpr (crude) {
        return compute_semicanonical_sromp2_pair_energies(true);
    } else {
        // Save the untruncated physical pair energy.  The base routine then
        // constructs and truncates one closed-shell-form PNO density, exactly
        // as required for SOMO-independent PNO selection.
        const auto e_ijs_full = compute_semicanonical_sromp2_pair_energies(false);
        DLPNOCCSD::compute_pair_energies<false>();
        const auto e_ijs_truncated = update_sromp2_pair_energies();

        de_pno_total_ = 0.0;
        for (int ij = 0; ij < static_cast<int>(de_pno_.size()); ++ij) {
            de_pno_[ij] = e_ijs_full[ij] - e_ijs_truncated[ij];
            de_pno_total_ += de_pno_[ij];
        }
        outfile->Printf("    SROMP2 spin-adapted PNO truncation energy = %.12f\n", de_pno_total_);
        return e_ijs_full;
    }
}

std::vector<double> RO_DLPNOCCSD::pno_lmp2_iterations() {
    // Optimize the single spin-free SROMP2 amplitude set with precisely the
    // mature closed-shell local-MP2 machinery.  Only the physical energy and
    // subsequent pair classification are spin resolved.
    DLPNOCCSD::pno_lmp2_iterations();
    auto e_ijs = update_sromp2_pair_energies();
    e_lmp2_ = 0.0;
    for (const double e_ij : e_ijs) e_lmp2_ += e_ij;
    outfile->Printf("    Final spin-adapted SROLMP2 correlation energy = %.12f\n", e_lmp2_);
    return e_ijs;
}

template<bool crude>
double RO_DLPNOCCSD::filter_pairs(const std::vector<double>& e_ijs) {
    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const double threshold = crude ? T_CUT_PAIRS_MP2_ : T_CUT_PAIRS_;

    std::vector<bool> keep_pair(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        keep_pair[ij] = i == j || (!crude && (brueckner_orbs_ || lambda_requested_) && !schur_);
        const int ji = ij_to_ji_[ij];
        // A spatial pair is discarded if and only if AA, AB/BA, and BB all
        // fail.  Inspecting both ordered orientations makes the decision
        // symmetric for a DOCC-SOMO pair, for which only one AB orientation
        // is physically occupied.
        for (const DoubleSpinCase spin : {DoubleSpinCase::AA, DoubleSpinCase::AB,
                                    DoubleSpinCase::BB}) {
            const int ds = static_cast<int>(spin);
            if (std::fabs(sromp2_pair_energies_[ds][ij]) >= threshold ||
                std::fabs(sromp2_pair_energies_[ds][ji]) >= threshold) {
                keep_pair[ij] = true;
                break;
            }
        }
    }

    if constexpr (crude) {
        std::vector<std::vector<int>> i_j_to_ij_new(naocc, std::vector<int>(naocc, -1));
        std::vector<std::pair<int, int>> ij_to_i_j_new;
        std::vector<int> ij_to_ji_new;
        double delta_e_crude = 0.0;

        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (keep_pair[ij]) {
                i_j_to_ij_new[i][j] = ij_to_i_j_new.size();
                ij_to_i_j_new.emplace_back(i, j);
            } else {
                delta_e_crude += e_ijs[ij];
            }
        }
        for (const auto& pair : ij_to_i_j_new) {
            ij_to_ji_new.push_back(i_j_to_ij_new[pair.second][pair.first]);
        }
        if (schur_) sc_pairs_ = std::move(i_j_to_ij_);
        i_j_to_ij_ = std::move(i_j_to_ij_new);
        ij_to_i_j_ = std::move(ij_to_i_j_new);
        ij_to_ji_ = std::move(ij_to_ji_new);
        return delta_e_crude;
    } else {
        i_j_to_ij_strong_.assign(naocc, std::vector<int>(naocc, -1));
        i_j_to_ij_weak_.assign(naocc, std::vector<int>(naocc, -1));
        ij_to_i_j_strong_.clear();
        ij_to_i_j_weak_.clear();
        double delta_e_weak = 0.0;

        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (keep_pair[ij]) {
                i_j_to_ij_strong_[i][j] = ij_to_i_j_strong_.size();
                ij_to_i_j_strong_.emplace_back(i, j);
            } else {
                i_j_to_ij_weak_[i][j] = ij_to_i_j_weak_.size();
                ij_to_i_j_weak_.emplace_back(i, j);
                delta_e_weak += e_ijs[ij];
            }
        }

        ij_to_ji_strong_.clear();
        for (const auto& pair : ij_to_i_j_strong_) {
            ij_to_ji_strong_.push_back(i_j_to_ij_strong_[pair.second][pair.first]);
        }
        ij_to_ji_weak_.clear();
        for (const auto& pair : ij_to_i_j_weak_) {
            ij_to_ji_weak_.push_back(i_j_to_ij_weak_[pair.second][pair.first]);
        }
        return delta_e_weak;
    }
}

template<bool crude>
void RO_DLPNOCCSD::pair_prescreening() {
    if constexpr (crude) {
        outfile->Printf("\n  ==> Initial SROMP2 prescreening of pairs <==\n");
        const int n_lmo_pairs_init = ij_to_i_j_.size();
        if (schur_) {
            sc_paos_.resize(n_lmo_pairs_init);
            T_sc_uv_.assign(n_lmo_pairs_init, nullptr);
            de_sc_dipole_.assign(n_lmo_pairs_init, 0.0);
            if (lambda_requested_) dT_sc_uv_.assign(n_lmo_pairs_init, nullptr);
        }
        const auto e_ijs_crude = compute_pair_energies<true>();
        if (schur_) {
            X_dipole_.clear();
            mu_dipole_.clear();
            eps_dipole_.clear();
            dipole_paos_.clear();
            dipole_centers_.reset();
        }
        de_lmp2_eliminated_ = filter_pairs<true>(e_ijs_crude);
        const int n_lmo_pairs_final = ij_to_i_j_.size();
        outfile->Printf("    Eliminated Pairs (SC-SROMP2)       = %d\n",
                        n_lmo_pairs_init - n_lmo_pairs_final);
        outfile->Printf("    Surviving Pairs                    = %d\n", n_lmo_pairs_final);
        outfile->Printf("    Surviving Pairs / Non-dipole Pairs = (%.2f %%)\n",
                        100.0 * n_lmo_pairs_final / n_lmo_pairs_init);
        outfile->Printf("    Eliminated Pair dE                 = %.12f\n\n", de_lmp2_eliminated_);
    } else {
        outfile->Printf("\n  ==> Determining Strong and Weak Pairs with SROLMP2 <==\n");
        const int n_lmo_pairs = ij_to_i_j_.size();
        compute_pair_energies<false>();
        timer_on("PNO-SROLMP2 Iterations");
        const auto e_ijs = pno_lmp2_iterations();
        timer_off("PNO-SROLMP2 Iterations");
        filter_pairs<false>(e_ijs);

        outfile->Printf("\n  ==> Final Strong and Weak Pairs <==\n\n");
        outfile->Printf("    Weak Pairs                      = %d\n",
                        static_cast<int>(ij_to_i_j_weak_.size()));
        outfile->Printf("    Strong Pairs                    = %d\n",
                        static_cast<int>(ij_to_i_j_strong_.size()));
        outfile->Printf("    Strong Pairs / Total Pairs      = (%.2f %%)\n",
                        100.0 * ij_to_i_j_strong_.size() / n_lmo_pairs);
    }
}

void RO_DLPNOCCSD::cache_srolmp2_spin_amplitudes() {
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    for (auto& block : T_iajb_srolmp2_spin_) block.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        auto same_spin = T_iajb_[ij]->clone();
        same_spin->subtract(T_iajb_[ij]->transpose());

        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AA)][ij] = same_spin;
        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AB)][ij] = T_iajb_[ij]->clone();
        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::BB)][ij] = same_spin->clone();

        if (j >= nbocc) {
            T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AB)][ij]->zero();
        }
        if (i >= nbocc || j >= nbocc) {
            T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::BB)][ij]->zero();
        }
    }
}

void RO_DLPNOCCSD::recompute_pnos() {
    // Preserve the physical correction already accumulated in the first PNO
    // truncation, then add the second truncation in spin-adapted form.
    const auto e_before = update_sromp2_pair_energies();
    const auto de_pno_before = de_pno_;
    DLPNOCCSD::recompute_pnos();
    const auto e_after = update_sromp2_pair_energies();

    de_pno_total_ = 0.0;
    de_weak_ = 0.0;
    for (int ij = 0; ij < static_cast<int>(de_pno_.size()); ++ij) {
        de_pno_[ij] = schur_ ? de_pno_before[ij] : de_pno_before[ij] + e_before[ij] - e_after[ij];
        de_pno_total_ += de_pno_[ij];
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) de_weak_ += schur_ ? e_before[ij] : e_after[ij];
    }
    cache_srolmp2_spin_amplitudes();

    outfile->Printf("    Spin-adapted SROLMP2 weak-pair energy = %.12f\n", de_weak_);
    outfile->Printf("    Spin-adapted total PNO truncation energy = %.12f\n", de_pno_total_);
}

void RO_DLPNOCCSD::restore_srolmp2_weak_amplitudes() {
    const int n_lmo_pairs = ij_to_i_j_.size();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] != -1) continue;
        for (const DoubleSpinCase spin : {DoubleSpinCase::AA, DoubleSpinCase::AB,
                                    DoubleSpinCase::BB}) {
            const int ds = static_cast<int>(spin);
            T_iajb_spin_[ds][ij]->copy(T_iajb_srolmp2_spin_[ds][ij]);
        }
    }
}

void RO_DLPNOCCSD::extend_virtual_by_somo() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbf = basisset_->nbf();
    const int nbocc = nbeta_ - nfrzc();
    int nsomo = nalpha_ - nbeta_;

    // Update PAO transformation matrix
    auto C_pao_new = std::make_shared<Matrix>(nbf, nbf + nsomo);

#pragma omp parallel for
    for (int u = 0; u < nbf; ++u) {
        // Original PAO block
        for (int v = 0; v < nbf; ++v) {
            C_pao_new->set(u, v, C_pao_->get(u, v));
        } // end for

        // Block with SOMOs
        for (int v = nbf; v < nbf + nsomo; ++v) {
            // Append the same separately localized SOMOs used in C_lmo_.
            // Using canonical SOMOs here would give the occupied and beta-
            // virtual copies different rotations within the SOMO space.
            C_pao_new->set(u, v, C_lmo_->get(u, nbocc + (v-nbf)));
        } // end for
    } // end for

    // Reset PAO coefficient matrix and release the previous spin Fock blocks.
    F_pao_a_.reset();
    F_pao_b_.reset();
    C_pao_ = C_pao_new;
    // Recompute S_pao and F_pao
    S_pao_ = linalg::triplet(C_pao_, reference_wavefunction_->S(), C_pao_, true, false, false);
    F_pao_ = linalg::triplet(C_pao_, F_reference_a_, C_pao_, true, false, false);

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        const int npao_ij = lmopair_to_paos_[ij].size();
        const int npno_ij = n_pno_[ij];

        if (schur_ && nsomo) {
            for (auto* frames : {&X_pno_large_, &U_ij_}) {
                const auto& A = (*frames)[ij];
                auto augmented = std::make_shared<Matrix>(A->nrow() + nsomo, A->ncol() + nsomo);
                for (int a = 0; a < A->nrow(); ++a)
                    for (int b = 0; b < A->ncol(); ++b) (*augmented)(a, b) = (*A)(a, b);
                for (int t = 0; t < nsomo; ++t) (*augmented)(A->nrow() + t, A->ncol() + t) = 1.0;
                (*frames)[ij] = (*frames)[ji] = augmented;
            }
        }
        auto X_pno_new = std::make_shared<Matrix>(npao_ij + nsomo, npno_ij + nsomo);

        for (int u_ij = 0; u_ij < npao_ij; ++u_ij) {
            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                X_pno_new->set(u_ij, a_ij, X_pno_[ij]->get(u_ij, a_ij));
            } // end a_ij
        } // end u_ij

        for (int t = 0; t < nsomo; ++t) {
            X_pno_new->set(npao_ij + t, npno_ij + t, 1.0);
        } // end t

        auto e_pno_new = std::make_shared<Vector>(npno_ij + nsomo);

        for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
            e_pno_new->set(a_ij, e_pno_[ij]->get(a_ij));
        } // end for

        for (int t = 0; t < nsomo; ++t) {
            e_pno_new->set(npno_ij + t, F_lmo_->get(nbocc + t, nbocc + t));
        } // end for

        X_pno_[ij] = X_pno_new;
        e_pno_[ij] = e_pno_new;
        n_pno_[ij] = n_pno_[ij] + nsomo;

        if (i < j) {
            X_pno_[ji] = X_pno_new;
            e_pno_[ji] = e_pno_new;
            n_pno_[ji] = n_pno_[ji] + nsomo;
        } // end if
    } // end for

    // Everything cached in the pre-augmentation PNO basis (K_iajb_ above all) is now stale.
    somo_augmented_ = true;
}

SharedMatrix RO_DLPNOCCSD::T_iajb_spin_helper(const int ij, const SpinCase& sigma1, const SpinCase& sigma2) {
    const int ji = ij_to_ji_[ij];
    const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);
    DoubleSpinCase double_sigma = to_double_spin(sigma1, sigma2);
    const int ds = static_cast<int>(double_sigma);

    SharedMatrix T_iajb_s1_s2 = (s1 <= s2) ? T_iajb_spin_[ds][ij] : T_iajb_spin_[ds][ji]->transpose();
    return T_iajb_s1_s2;
}

void RO_DLPNOCCSD::spin_enforcer(std::vector<SharedMatrix>& X_ia, const SpinCase &sigma) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    if (sigma == SpinCase::Alpha) {
        // For the alpha case, set the last nsomo virtual elements to zero
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            for (int a_ii = 0; a_ii < nsomo; ++a_ii) {
                (*X_ia[i])(n_pno_[ii] - a_ii - 1, 0) = 0.0;
            } // end a_ii
        } // end i
    } else if (sigma == SpinCase::Beta) {
        // For the beta case, set the last somo occupied amplitudes to zero
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = nbocc; i < nbocc + nsomo; ++i) {
            X_ia[i]->zero();
        } // end i
    } else {
        throw PSIEXCEPTION("Undefined spin case in function RO_DLPNOCCSD::spin_enforcer");
    } // end else
}

void RO_DLPNOCCSD::double_spin_enforcer(std::vector<SharedMatrix>& X_iajb, const DoubleSpinCase &double_sigma, bool reverse_ab) {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    if (double_sigma == DoubleSpinCase::AA) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {

            // AA spin case, last nsomo virtual elements are zero
            for (int a_ij = 0; a_ij < nsomo; ++a_ij) {
                for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                    (*X_iajb[ij])(n_pno_[ij] - a_ij - 1, b_ij) = 0.0;
                } // end b_ij
            } // end a_ij

            for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                for (int b_ij = 0; b_ij < nsomo; ++b_ij) {
                    (*X_iajb[ij])(a_ij, n_pno_[ij] - b_ij - 1) = 0.0;
                } // end b_ij
            } // end a_ij
        }
    } else if (double_sigma == DoubleSpinCase::AB) {
        // For T2 amplitudes, yikes
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (!reverse_ab) {
                // AB spin case, for i, zero out last somo virtuals, for j... zero out occupied >= nbocc
                for (int a_ij = 0; a_ij < nsomo; ++a_ij) {
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        (*X_iajb[ij])(n_pno_[ij] - a_ij - 1, b_ij) = 0.0;
                    } // end b_ij
                } // end a_ij

                if (j >= nbocc) X_iajb[ij]->zero();

            } else {
                if (i >= nbocc) X_iajb[ij]->zero();

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < nsomo; ++b_ij) {
                        (*X_iajb[ij])(a_ij, n_pno_[ij] - b_ij - 1) = 0.0;
                    } // end b_ij
                } // end a_ij

            } // end else
        } // end for
    } else if (double_sigma == DoubleSpinCase::BB) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (i >= nbocc || j >= nbocc) X_iajb[ij]->zero();
        }
    } else {
        throw PSIEXCEPTION("Undefined spin case in function RO_DLPNOCCSD::double_spin_enforcer");
    } // end else
} // end function

void RO_DLPNOCCSD::matrix_spin_enforcer_qo(SharedMatrix &X, const int &ij, const SpinCase &sigma) {
    const int nbocc = nbeta_ - nfrzc();

    // Do nothing in alpha case, all occupied indices are valid
    if (sigma == SpinCase::Alpha) return;

    // Zero out occupied indices greater than nbocc (they are not occupied in beta case)
    if (sigma == SpinCase::Beta) {
        for (int q_ij = 0; q_ij < X->rowspi(0); ++q_ij) {
            for (int k_ij = 0; k_ij < X->colspi(0); ++k_ij) {
                int k = lmopair_to_lmos_[ij][k_ij];
                if (k >= nbocc) (*X)(q_ij, k_ij) = 0.0;
            } // end for
        } // end for
    } // end if
}

void RO_DLPNOCCSD::matrix_spin_enforcer_qv(SharedMatrix &X, const SpinCase &sigma) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    // Do nothing in beta case, all virtual indices are valid
    if (sigma == SpinCase::Beta) return;

    if (sigma == SpinCase::Alpha) {
        for (int q_ij = 0; q_ij < X->rowspi(0); ++q_ij) {
            for (int a_ij = 0; a_ij < nsomo; ++a_ij) {
                int a_idx = X->colspi(0) - a_ij - 1;
                (*X)(q_ij, a_idx) = 0.0;
            } // end for
        } // end for
    } // end if
}

void RO_DLPNOCCSD::matrix_spin_enforcer_oo(SharedMatrix &X, const int &ij, const SpinCase &sigma) {
    matrix_spin_enforcer_oo(X, ij, sigma, sigma);
}

void RO_DLPNOCCSD::matrix_spin_enforcer_oo(SharedMatrix &X, const int &ij,
                                            const SpinCase &row_sigma,
                                            const SpinCase &col_sigma) {
    const int nbocc = nbeta_ - nfrzc();

    // Rows and columns can carry different spins (for example, beta_ijkl in
    // an alpha-beta block).  Project each occupied index independently.
    if (row_sigma == SpinCase::Beta) {
        for (int k_ij = 0; k_ij < X->rowspi(0); ++k_ij) {
            if (lmopair_to_lmos_[ij][k_ij] >= nbocc) X->zero_row(0, k_ij);
        }
    }
    if (col_sigma == SpinCase::Beta) {
        for (int l_ij = 0; l_ij < X->colspi(0); ++l_ij) {
            if (lmopair_to_lmos_[ij][l_ij] >= nbocc) X->zero_column(0, l_ij);
        }
    }
}

void RO_DLPNOCCSD::matrix_spin_enforcer_vv(SharedMatrix &X, const SpinCase &sigma) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    // Do nothing in beta case, all virtual indices are valid
    if (sigma == SpinCase::Beta) return;

    if (sigma == SpinCase::Alpha) {
        // For alpha spin the appended SOMOs are occupied, not virtual.  Remove
        // every matrix element carrying one of those virtual indices.
        for (int a = 0; a < nsomo; ++a) {
            int a_idx = X->rowspi(0) - a - 1;
            for (int b = 0; b < X->colspi(0); ++b) (*X)(a_idx, b) = 0.0;
        }
        for (int b = 0; b < nsomo; ++b) {
            int b_idx = X->colspi(0) - b - 1;
            for (int a = 0; a < X->rowspi(0); ++a) (*X)(a, b_idx) = 0.0;
        }

    } else {
        throw PSIEXCEPTION("Undefined spin case in function RO_DLPNOCCSD::matrix_spin_enforcer_vv");
    }
}

SharedMatrix RO_DLPNOCCSD::spin_pno_overlap(int ij, int kl, SpinCase sigma) {
    auto overlap = S_PNO(ij, kl);
    if (sigma == SpinCase::Alpha && nalpha_ != nbeta_) {
        overlap = overlap->clone();
        matrix_spin_enforcer_vv(overlap, sigma);
    }
    return overlap;
}

void RO_DLPNOCCSD::form_projected_singles() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        T_n_ij_spin_[s].resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const int nlmo_ij = lmopair_to_lmos_[ij].size();
            const int npno_ij = n_pno_[ij];
            T_n_ij_spin_[s][ij] = std::make_shared<Matrix>(nlmo_ij, npno_ij);

            for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
                const int n = lmopair_to_lmos_[ij][n_ij];
                if (sigma == SpinCase::Beta && n >= nbocc) continue;

                const int nn = i_j_to_ij_[n][n];
                auto S_ij_nn = spin_pno_overlap(ij, nn, sigma);
                auto T_n = linalg::doublet(S_ij_nn, T_ia_spin_[s][n]);

                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                    (*T_n_ij_spin_[s][ij])(n_ij, a_ij) = (*T_n)(a_ij, 0);
                }
            }
        }
    }
}

void RO_DLPNOCCSD::t1_ints_spin() {
    timer_on("DLPNO-ROCCSD: T1 Ints");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        i_Qk_t1_spin_[s].resize(n_lmo_pairs);
        i_Qa_t1_spin_[s].resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const int nlmo_ij = lmopair_to_lmos_[ij].size();
            const int naux_ij = lmopair_to_ribfs_[ij].size();
            const int npno_ij = n_pno_[ij];
            const int i_ij = lmopair_to_lmos_dense_[ij][i];

            // Always allocate these intermediates.  Invalid beta blocks and
            // screened pairs remain exactly zero, avoiding null matrices in
            // the spin-summed contractions downstream.
            i_Qk_t1_spin_[s][ij] = std::make_shared<Matrix>(naux_ij, nlmo_ij);
            i_Qa_t1_spin_[s][ij] = std::make_shared<Matrix>(naux_ij, npno_ij);

            if (i_j_to_ij_strong_[i][j] == -1) continue;
            if (sigma == SpinCase::Beta && i >= nbocc) continue;

            // Eq. 1: B~(Q,ki) = B(Q,ki) + B(Q,ka) t(i,a).
            i_Qk_t1_spin_[s][ij]->copy(i_Qk_ij_[ij]);
            matrix_spin_enforcer_qo(i_Qk_t1_spin_[s][ij], ij, sigma);

            auto qma_ij = QIA_PNO(ij);
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                    for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                        (*i_Qk_t1_spin_[s][ij])(q_ij, k_ij) +=
                            (*qma_ij[q_ij])(k_ij, a_ij) * (*T_n_ij_spin_[s][ij])(i_ij, a_ij);
                    }
                }
            }
            // The T1 addition above is formed from the common spatial QIA
            // tensor and can repopulate SOMO columns that are not occupied
            // beta orbitals.  Reapply the occupied projector to the complete
            // transformed tensor, not only to its bare QKI contribution.
            matrix_spin_enforcer_qo(i_Qk_t1_spin_[s][ij], ij, sigma);

            // Eq. 3: B~(Q,ai) = B(Q,ai) - t(k,a) B~(Q,ki)
            //                         + B(Q,ab) t(i,b).
            i_Qa_t1_spin_[s][ij]->copy(i_Qa_ij_[ij]);
            matrix_spin_enforcer_qv(i_Qa_t1_spin_[s][ij], sigma);
            i_Qa_t1_spin_[s][ij]->subtract(
                linalg::doublet(i_Qk_t1_spin_[s][ij], T_n_ij_spin_[s][ij]));

            auto qab_ij = QAB_PNO(ij);
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                auto Qab = qab_ij[q_ij]->clone();
                matrix_spin_enforcer_vv(Qab, sigma);
                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                    for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                        (*i_Qa_t1_spin_[s][ij])(q_ij, a_ij) +=
                            (*Qab)(a_ij, b_ij) * (*T_n_ij_spin_[s][ij])(i_ij, b_ij);
                    }
                }
            }
            matrix_spin_enforcer_qv(i_Qa_t1_spin_[s][ij], sigma);
        }
    }

    timer_off("DLPNO-ROCCSD: T1 Ints");
}

void RO_DLPNOCCSD::t1_fock_spin(const std::array<SharedMatrix, 2>& F_lmo_pao_spin,
                                std::array<SharedMatrix, 2>* Fki_lambda,
                                std::array<std::vector<SharedMatrix>, 2>* Fkc_lambda) {
    timer_on("DLPNO-ROCCSD: T1 Fock");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    // The bars denote dressing over contracted indices.  The Coulomb part
    // contains alpha + beta T1 density; exchange is same-spin only.
    std::array<SharedMatrix, 2> Fki_bar;
    std::array<std::vector<SharedMatrix>, 2> Fkc_bar;
    std::array<std::vector<SharedMatrix>, 2> Fai_bar;
    std::array<std::vector<SharedMatrix>, 2> Fab_bar;

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        Fki_bar[s] = (sigma == SpinCase::Alpha) ? F_lmo_a_->clone() : F_lmo_b_->clone();
        Fkc_bar[s].resize(n_lmo_pairs);
        Fai_bar[s].resize(naocc);
        Fab_bar[s].resize(n_lmo_pairs);
        Fkc_tilde_spin_[s].resize(n_lmo_pairs);
        Fai_tilde_spin_[s].resize(naocc);
        Fab_tilde_spin_[s].resize(n_lmo_pairs);
    }

    // Eq. 9 occupied/occupied barred block.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;

        const double coulomb = T_n_ij_spin_[0][ij]->vector_dot(J_ijmb_[ij]) +
                               T_n_ij_spin_[1][ij]->vector_dot(J_ijmb_[ij]);
        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;

            (*Fki_bar[s])(i, j) += coulomb;
            (*Fki_bar[s])(i, j) -= T_n_ij_spin_[s][ij]->vector_dot(K_mibj_[ji]);
        }
    }

    // Remaining barred blocks.  The expensive DF objects exist only for
    // strong pairs; all local CC equations below intentionally use that same
    // strong-pair space.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i > j) continue;

        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        // The DF integrals and Coulomb density are common to both output
        // spins. Load/contract once, including when QIA/QAB live on disk.
        std::vector<SharedMatrix> qma_ij, qab_ij;
        std::vector<double> density_q(naux_ij, 0.0);
        if (strong) {
            qma_ij = QIA_PNO(ij);
            qab_ij = QAB_PNO(ij);
            for (int q = 0; q < naux_ij; ++q) {
                density_q[q] = qma_ij[q]->vector_dot(T_n_ij_spin_[0][ij]) +
                               qma_ij[q]->vector_dot(T_n_ij_spin_[1][ij]);
            }
        }

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);

            Fkc_bar[s][ij] = submatrix_rows_and_cols(*F_lmo_pao_spin[s],
                                                      lmopair_to_lmos_[ij], lmopair_to_paos_[ij]);
            Fkc_bar[s][ij] = linalg::doublet(Fkc_bar[s][ij], X_pno_[ij]);
            Fab_bar[s][ij] = F_pno_spin_[s][ij]->clone();

            if (i == j) {
                Fai_bar[s][i] = submatrix_rows_and_cols(*F_lmo_pao_spin[s],
                                                        std::vector<int>(1, i), lmopair_to_paos_[ij]);
                Fai_bar[s][i] = linalg::doublet(Fai_bar[s][i], X_pno_[ij])->transpose();
            }

            if (strong && !(sigma == SpinCase::Beta && i >= nbocc)) {
                auto Qia = i_Qa_ij_[ij]->clone();
                auto Qik = i_Qk_ij_[ij]->clone();
                matrix_spin_enforcer_qv(Qia, sigma);
                matrix_spin_enforcer_qo(Qik, ij, sigma);

                for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                    Fkc_bar[s][ij]->axpy(density_q[q_ij], qma_ij[q_ij]);
                    Fab_bar[s][ij]->axpy(density_q[q_ij], qab_ij[q_ij]);
                    if (i == j) {
                        for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                            (*Fai_bar[s][i])(a_ij, 0) += density_q[q_ij] * (*Qia)(q_ij, a_ij);
                        }
                    }

                    // Same-spin exchange pieces.
                    Fkc_bar[s][ij]->subtract(linalg::triplet(
                        qma_ij[q_ij], T_n_ij_spin_[s][ij], qma_ij[q_ij], false, true, false));
                    Fab_bar[s][ij]->subtract(linalg::triplet(
                        qab_ij[q_ij], T_n_ij_spin_[s][ij], qma_ij[q_ij], false, true, false));

                    if (i == j) {
                        auto lambda = linalg::doublet(qab_ij[q_ij], T_n_ij_spin_[s][ij], false, true);
                        for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                                (*Fai_bar[s][i])(a_ij, 0) -=
                                    (*lambda)(a_ij, k_ij) * (*Qik)(q_ij, k_ij);
                            }
                        }
                    }
                }
            }

            // Enforce the ROHF occupied/virtual interpretation explicitly.
            if (sigma == SpinCase::Alpha) {
                for (int a = 0; a < nsomo; ++a) {
                    const int av = npno_ij - a - 1;
                    for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) (*Fkc_bar[s][ij])(k_ij, av) = 0.0;
                    if (i == j) (*Fai_bar[s][i])(av, 0) = 0.0;
                }
            } else {
                for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                    if (lmopair_to_lmos_[ij][k_ij] >= nbocc) {
                        for (int a = 0; a < npno_ij; ++a) (*Fkc_bar[s][ij])(k_ij, a) = 0.0;
                    }
                }
                if (i == j && i >= nbocc) Fai_bar[s][i]->zero();
            }
            matrix_spin_enforcer_vv(Fab_bar[s][ij], sigma);

            if (i != j) {
                Fkc_bar[s][ji] = Fkc_bar[s][ij];
                Fab_bar[s][ji] = Fab_bar[s][ij];
            }
        }
    }

    // Eq. 5.  Notice the plus sign from dressing the free occupied index.
    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        Fki_tilde_spin_[s] = Fki_bar[s]->clone();

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;
            const int jj = i_j_to_ij_[j][j];
            const int i_jj = lmopair_to_lmos_dense_[jj][i];
            if (i_jj == -1 || !Fkc_bar[s][jj]) continue;

            for (int a_jj = 0; a_jj < n_pno_[jj]; ++a_jj) {
                (*Fki_tilde_spin_[s])(i, j) +=
                    (*Fkc_bar[s][jj])(i_jj, a_jj) * (*T_ia_spin_[s][j])(a_jj, 0);
            }
        }

        if (sigma == SpinCase::Beta) {
            for (int k = 0; k < naocc; ++k) {
                for (int i = 0; i < naocc; ++i) {
                    if (k >= nbocc || i >= nbocc) (*Fki_tilde_spin_[s])(k, i) = 0.0;
                }
            }
        }
    }

    // Eqs. 6--8: form the free-index transformed blocks.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);

            // Eq. 6 is unchanged by the free-index T1 transformation, but in
            // the local algorithm it must be formed by the direct analogue of
            // Jiang Eq. 95.  Taking a row of Fkc_bar evaluates the contraction
            // after projecting every T1 amplitude into the current ij domain;
            // that is not the RHF DLPNO projection convention and does not
            // recover the closed-shell implementation at finite PNO cutoffs.
            auto Fia_pao = submatrix_rows_and_cols(
                *F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
            Fkc_tilde_spin_[s][ij] =
                linalg::doublet(Fia_pao, X_pno_[ij], false, false)->transpose();

            for (const int k : lmopair_to_lmos_[ij]) {
                const int ik = i_j_to_ij_[i][k];
                const int kk = i_j_to_ij_[k][k];
                if (ik == -1 || kk == -1) continue;

                auto S_ij_ik_s = spin_pno_overlap(ij, ik, sigma);

                // Coulomb density: sum the alpha and beta T1 amplitudes.
                for (const SpinCase tau : spins) {
                    if (tau == SpinCase::Beta && k >= nbocc) continue;
                    const int t = static_cast<int>(tau);
                    auto S_ik_kk_t = spin_pno_overlap(ik, kk, tau);
                    auto T_k = linalg::doublet(S_ik_kk_t, T_ia_spin_[t][k]);
                    Fkc_tilde_spin_[s][ij]->add(linalg::triplet(
                        S_ij_ik_s, K_iajb_[ik], T_k));
                }

                // Exchange density: same spin only.
                if (!(sigma == SpinCase::Beta && k >= nbocc)) {
                    auto S_ik_kk_s = spin_pno_overlap(ik, kk, sigma);
                    auto T_k = linalg::doublet(S_ik_kk_s, T_ia_spin_[s][k]);
                    Fkc_tilde_spin_[s][ij]->subtract(linalg::triplet(
                        S_ij_ik_s, K_iajb_[ik], T_k, false, true, false));
                }
            }

            if (sigma == SpinCase::Alpha) {
                for (int a = 0; a < nsomo; ++a) {
                    (*Fkc_tilde_spin_[s][ij])(n_pno_[ij] - a - 1, 0) = 0.0;
                }
            } else if (i >= nbocc) {
                Fkc_tilde_spin_[s][ij]->zero();
            }

            if (i <= j) {
                Fab_tilde_spin_[s][ij] = Fab_bar[s][ij]->clone();
                if (strong) {
                    // Eq. 8 has a minus sign from e^{-T1} H e^{T1}; this
                    // also recovers the validated closed-shell implementation.
                    Fab_tilde_spin_[s][ij]->subtract(linalg::doublet(
                        T_n_ij_spin_[s][ij], Fkc_bar[s][ij], true, false));
                }
                matrix_spin_enforcer_vv(Fab_tilde_spin_[s][ij], sigma);
                if (i != j) Fab_tilde_spin_[s][ji] = Fab_tilde_spin_[s][ij];
            }

            if (i == j) {
                Fai_tilde_spin_[s][i] = Fai_bar[s][i]->clone();
                Fai_tilde_spin_[s][i]->add(linalg::doublet(
                    Fab_bar[s][ij], T_ia_spin_[s][i]));
                Fai_tilde_spin_[s][i]->subtract(linalg::triplet(
                    T_n_ij_spin_[s][ij], Fkc_bar[s][ij], T_ia_spin_[s][i], true, false, false));

                for (int a_i = 0; a_i < n_pno_[ij]; ++a_i) {
                    for (int k_i = 0; k_i < static_cast<int>(lmopair_to_lmos_[ij].size()); ++k_i) {
                        const int k = lmopair_to_lmos_[ij][k_i];
                        (*Fai_tilde_spin_[s][i])(a_i, 0) -=
                            (*T_n_ij_spin_[s][ij])(k_i, a_i) * (*Fki_bar[s])(k, i);
                    }
                }

                if (sigma == SpinCase::Alpha) {
                    for (int a = 0; a < nsomo; ++a) {
                        (*Fai_tilde_spin_[s][i])(n_pno_[ij] - a - 1, 0) = 0.0;
                    }
                } else if (i >= nbocc) {
                    Fai_tilde_spin_[s][i]->zero();
                }
            }
        }
    }

    timer_off("DLPNO-ROCCSD: T1 Fock");
    // Only Lambda needs the barred blocks after the Fock transformation.
    if (Fki_lambda) *Fki_lambda = std::move(Fki_bar);
    if (Fkc_lambda) *Fkc_lambda = std::move(Fkc_bar);
}

std::array<std::vector<SharedMatrix>, 3> RO_DLPNOCCSD::compute_beta() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    std::array<std::vector<SharedMatrix>, 3> beta_ijkl;
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = { DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB };

    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
        beta_ijkl[static_cast<int>(double_sigma)].resize(n_lmo_pairs);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            beta_ijkl[ds][ij] = std::make_shared<Matrix>(nlmo_ij, nlmo_ij);
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
            if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

            beta_ijkl[ds][ij]->add(linalg::doublet(
                i_Qk_t1_spin_[s1][ij], i_Qk_t1_spin_[s2][ji], true, false));

            double prefactor = (s1 == s2) ? 0.5 : 1.0;

            auto qma_ij = QIA_PNO(ij);
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                auto beta_temp = linalg::triplet(qma_ij[q_ij], T_iajb_spin_[ds][ij],
                                                 qma_ij[q_ij], false, false, true);
                beta_temp->scale(prefactor);
                beta_ijkl[ds][ij]->add(beta_temp);
            }

            // beta_ijkl carries an occupied sigma1 row and occupied sigma2
            // column.  The bare QIA factors are spatial tensors, so the T2
            // contribution must be projected explicitly in mixed-spin cases.
            matrix_spin_enforcer_oo(beta_ijkl[ds][ij], ij, sigma1, sigma2);
        }
    }

    return beta_ijkl;
}

std::array<std::array<std::vector<SharedMatrix>, 2>, 2> RO_DLPNOCCSD::compute_gamma() {

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    constexpr std::array<SpinCase, 2> singles_spin_cases = { SpinCase::Alpha, SpinCase::Beta };

    std::array<std::array<std::vector<SharedMatrix>, 2>, 2> gamma;

    for (const SpinCase sigma1 : singles_spin_cases) {
        const int s1 = static_cast<int>(sigma1);
        for (const SpinCase sigma2 : singles_spin_cases) {
            const int s2 = static_cast<int>(sigma2);
            gamma[s1][s2].resize(n_lmo_pairs);
        } // end sigma2
    } // end sigma1

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];

        const int npno_ki = n_pno_[ki];

        for (const SpinCase sigma1 : singles_spin_cases) {
            const int s1 = static_cast<int>(sigma1);

            for (const SpinCase sigma2 : singles_spin_cases) {
                const int s2 = static_cast<int>(sigma2);

                gamma[s1][s2][ki] = std::make_shared<Matrix>(npno_ki, npno_ki);
                if (sigma1 == SpinCase::Beta && (k >= nbocc || i >= nbocc)) continue;

                // Eq. 14a: -t_l^a(s2) (ki|lc).
                gamma[s1][s2][ki]->subtract(linalg::doublet(
                    T_n_ij_spin_[s2][ki], J_ijmb_[ki], true, false));

                // Eq. 14b: +t_i^b(s1) (kb|ac).
                auto S_ki_ii_s1 = spin_pno_overlap(ki, ii, sigma1);
                auto T_i = linalg::doublet(S_ki_ii_s1, T_ia_spin_[s1][i]);
                auto gamma_vvv = linalg::doublet(T_i, K_ivvv_[ki], true, false);
                gamma_vvv->reshape(npno_ki, npno_ki);
                matrix_spin_enforcer_vv(gamma_vvv, sigma2);
                gamma[s1][s2][ki]->add(gamma_vvv);

                // Eq. 14c: -t_i^b(s1) (kb|lc) t_l^a(s2).
                for (const int l : lmopair_to_lmos_[ki]) {
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;
                    const int kl = i_j_to_ij_[k][l];
                    const int ll = i_j_to_ij_[l][l];
                    if (kl == -1 || ll == -1) continue;

                    auto S_ki_ll_s2 = spin_pno_overlap(ki, ll, sigma2);
                    auto T_l = linalg::doublet(S_ki_ll_s2, T_ia_spin_[s2][l]);

                    auto S_kl_ii_s1 = spin_pno_overlap(kl, ii, sigma1);
                    auto T_i_kl = linalg::doublet(S_kl_ii_s1, T_ia_spin_[s1][i]);

                    auto S_ki_kl_s2 = spin_pno_overlap(ki, kl, sigma2);
                    auto K_kl = linalg::triplet(S_ki_kl_s2, K_iajb_[kl], T_i_kl,
                                                false, true, false);
                    C_DGER(npno_ki, npno_ki, -1.0, T_l->get_pointer(), 1,
                           K_kl->get_pointer(), 1, gamma[s1][s2][ki]->get_pointer(), npno_ki);
                }

                for (const int l : lmopair_to_lmos_[ki]) {
                    int li = i_j_to_ij_[l][i], kl = i_j_to_ij_[k][l];
                    if (li == -1 || kl == -1) continue;
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;

                    auto T_iajb_li_s2_s1 = T_iajb_spin_helper(li, sigma2, sigma1);
                    auto S_li_kl_s1 = spin_pno_overlap(li, kl, sigma1);

                    auto gamma_temp = linalg::triplet(T_iajb_li_s2_s1, S_li_kl_s1, K_iajb_[kl]);

                    auto S_ki_li_s2 = spin_pno_overlap(ki, li, sigma2);
                    auto S_kl_ki_s2 = spin_pno_overlap(kl, ki, sigma2);

                    gamma_temp = linalg::triplet(S_ki_li_s2, gamma_temp, S_kl_ki_s2);
                    // The authoritative spin-resolved contraction uses
                    // gamma_T2 = -1/2 T(li) K(kl).  Together with -J-gamma
                    // in Eq. 25 this gives the positive quadratic C term.
                    gamma_temp->scale(0.5);

                    gamma[s1][s2][ki]->subtract(gamma_temp);
                } // end l

                matrix_spin_enforcer_vv(gamma[s1][s2][ki], sigma2);
            } // end sigma2
        } // end sigma1
    } // end ki

    return gamma;
}

std::array<RO_DLPNOCCSD::SpinPairMatrixBlocks, 2> RO_DLPNOCCSD::compute_delta() {

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    int nsomo = naocc - nbocc;

    constexpr std::array<SpinCase, 2> singles_spin_cases = { SpinCase::Alpha, SpinCase::Beta };

    SpinPairMatrixBlocks delta;
    SpinPairMatrixBlocks delta_bar;

    for (const SpinCase sigma1 : singles_spin_cases) {
        const int s1 = static_cast<int>(sigma1);
        for (const SpinCase sigma2 : singles_spin_cases) {
            const int s2 = static_cast<int>(sigma2);
            delta[s1][s2].resize(n_lmo_pairs);
            delta_bar[s1][s2].resize(n_lmo_pairs);
        } // end sigma2
    } // end sigma1

#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ki = ij_to_ji_[ik];
        const int ii = i_j_to_ij_[i][i];

        const int npno_ik = n_pno_[ik];

        for (const SpinCase sigma1 : singles_spin_cases) {
            const int s1 = static_cast<int>(sigma1);
            for (const SpinCase sigma2 : singles_spin_cases) {
                const int s2 = static_cast<int>(sigma2);

                delta[s1][s2][ik] = std::make_shared<Matrix>(npno_ik, npno_ik);
                delta[s1][s2][ik]->zero();
                delta_bar[s1][s2][ik] = std::make_shared<Matrix>(npno_ik, npno_ik);
                delta_bar[s1][s2][ik]->zero();

                if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                if (sigma2 == SpinCase::Beta && k >= nbocc) continue;

                // Eq. 15a: -t_l^a(s1) [(il|kc) - delta(s1,s2)(ik|lc)].
                auto M_iklc = K_mibj_[ik]->clone();
                if (s1 == s2) M_iklc->subtract(J_ijmb_[ik]);
                delta[s1][s2][ik]->subtract(linalg::doublet(
                    T_n_ij_spin_[s1][ik], M_iklc, true, false));

                // Eq. 15b: t_i^b(s1) [(kc|ab) - delta(s1,s2)(kb|ca)].
                auto S_ik_ii_s1 = spin_pno_overlap(ik, ii, sigma1);
                auto T_i = linalg::doublet(S_ik_ii_s1, T_ia_spin_[s1][i]);

                auto direct = K_ivvv_[ki]->clone();
                direct->reshape(npno_ik * npno_ik, npno_ik);
                direct = linalg::doublet(direct, T_i);
                direct->reshape(npno_ik, npno_ik);
                delta[s1][s2][ik]->add(direct->transpose());

                if (s1 == s2) {
                    auto exchange = linalg::doublet(T_i, K_ivvv_[ki], true, false);
                    exchange->reshape(npno_ik, npno_ik);
                    delta[s1][s2][ik]->subtract(exchange);
                }

                // Eq. 15c: -t_l^a(s1) [(lb|kc) - delta(s1,s2)(lc|kb)] t_i^b(s1).
                for (const int l : lmopair_to_lmos_[ik]) {
                    if (sigma1 == SpinCase::Beta && l >= nbocc) continue;
                    const int ll = i_j_to_ij_[l][l];
                    const int lk = i_j_to_ij_[l][k];
                    if (ll == -1 || lk == -1) continue;

                    auto S_ik_ll_s1 = spin_pno_overlap(ik, ll, sigma1);
                    auto T_l = linalg::doublet(S_ik_ll_s1, T_ia_spin_[s1][l]);

                    auto S_lk_ii_s1 = spin_pno_overlap(lk, ii, sigma1);
                    auto T_i_lk = linalg::doublet(S_lk_ii_s1, T_ia_spin_[s1][i]);

                    auto L_lk = K_iajb_[lk]->clone();
                    if (s1 == s2) L_lk->subtract(K_iajb_[lk]->transpose());
                    auto S_lk_ik_s2 = spin_pno_overlap(lk, ik, sigma2);
                    auto L_contract = linalg::triplet(T_i_lk, L_lk, S_lk_ik_s2,
                                                      true, false, false);
                    C_DGER(npno_ik, npno_ik, -1.0, T_l->get_pointer(), 1,
                           L_contract->get_pointer(), 1,
                           delta[s1][s2][ik]->get_pointer(), npno_ik);
                }

                // Jiang Eq. 84d \delta_{ik}^{ac} += 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
                // => 0.5 u_{il}^{ad} L_{kl}^{cd} or 0.5 u_{il}^{ad} L_{lk}^{dc}
                for (const int l : lmopair_to_lmos_[ik]) {
                    int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];
                    if (il == -1 || lk == -1) continue;

                    for (const SpinCase gamma : singles_spin_cases) {
                        auto S_ik_il_s1 = spin_pno_overlap(ik, il, sigma1);

                        if (gamma == SpinCase::Beta && l >= nbocc) continue;

                        auto T_il_s1_g = T_iajb_spin_helper(il, sigma1, gamma);
                        auto S_il_lk_g = spin_pno_overlap(il, lk, gamma);

                        auto L_lk = K_iajb_[lk]->clone();
                        if (sigma2 == gamma) L_lk->subtract(K_iajb_[lk]->transpose());
                        auto S_lk_ik_s2 = spin_pno_overlap(lk, ik, sigma2);

                        // (a_{il}, d_{il}) (d_{il}, d_{lk}) (d_{lk}, c_{lk}) -> (a_{il}, c_{lk})
                        auto delta_temp = linalg::triplet(T_il_s1_g, S_il_lk_g, L_lk);

                        // (a_{ik}, a_{il}) (a_{il}, c_{lk}) (c_{lk}, c_{ik}) -> (a_{ik}, c_{ik})
                        delta_temp = linalg::triplet(S_ik_il_s1, delta_temp, S_lk_ik_s2);
                        delta_temp->scale(0.5);

                        delta_bar[s1][s2][ik]->add(delta_temp);
                    }
                } // end l

                // Rows carry s1 virtuals; columns carry s2 virtuals.
                if (sigma1 == SpinCase::Alpha) {
                    for (int a = 0; a < nsomo; ++a) {
                        const int av = npno_ik - a - 1;
                        for (int c = 0; c < npno_ik; ++c) {
                            (*delta[s1][s2][ik])(av, c) = 0.0;
                            (*delta_bar[s1][s2][ik])(av, c) = 0.0;
                        }
                    }
                }
                if (sigma2 == SpinCase::Alpha) {
                    for (int c = 0; c < nsomo; ++c) {
                        const int cv = npno_ik - c - 1;
                        for (int a = 0; a < npno_ik; ++a) {
                            (*delta[s1][s2][ik])(a, cv) = 0.0;
                            (*delta_bar[s1][s2][ik])(a, cv) = 0.0;
                        }
                    }
                }
            } // end sigma2
        } // end sigma1
    } // end ik

    return {std::move(delta), std::move(delta_bar)};
}

std::array<SharedMatrix, 2> RO_DLPNOCCSD::compute_Fki_double_tilde() {

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();

    constexpr std::array<SpinCase, 2> singles_spin_cases = { SpinCase::Alpha, SpinCase::Beta };
    std::array<SharedMatrix, 2> F_ki_double_tilde;

    // Begin from the spin-resolved T1-transformed occupied block.
    F_ki_double_tilde[static_cast<int>(SpinCase::Alpha)] =
        Fki_tilde_spin_[static_cast<int>(SpinCase::Alpha)]->clone();
    F_ki_double_tilde[static_cast<int>(SpinCase::Beta)] =
        Fki_tilde_spin_[static_cast<int>(SpinCase::Beta)]->clone();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;

            for (const SpinCase gamma : singles_spin_cases) {
                for (const int l : lmopair_to_lmos_[ij]) {
                    int il = i_j_to_ij_[i][l], jl = i_j_to_ij_[j][l];
                    if (gamma == SpinCase::Beta && l >= nbocc) continue;

                    auto S_il_jl_s = spin_pno_overlap(il, jl, sigma);
                    auto S_il_jl_g = spin_pno_overlap(il, jl, gamma);

                    auto T_jl_s_g = T_iajb_spin_helper(jl, sigma, gamma);
                    auto T_jl_s_g_proj = linalg::triplet(S_il_jl_s, T_jl_s_g, S_il_jl_g, false, false, true);

                    // The zero-ing of necessary virtuals is taken care of by the T amplitudes and overlaps S
                    (*F_ki_double_tilde[s])(i, j) += K_iajb_[il]->vector_dot(T_jl_s_g_proj);
                } // end l

            } // end gamma
        } // end sigma
    } // end ij

#pragma omp parallel for collapse(2)
    for (int k = 0; k < naocc; ++k) {
        for (int i = 0; i < naocc; ++i) {
            if (k >= nbocc || i >= nbocc) {
                (*F_ki_double_tilde[static_cast<int>(SpinCase::Beta)])(k, i) = 0.0;
            }
        }
    }

    return F_ki_double_tilde;
}

void RO_DLPNOCCSD::compute_R_ia(
    std::array<std::vector<SharedMatrix>, 2>& R_ia,
    std::array<std::vector<std::vector<SharedMatrix>>, 2>& R_ia_buffer) {

    timer_on("DLPNO-ROCCSD: Compute R1");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    // Eq. 12a: the one-body T1-transformed contribution.
    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            R_ia[s][i]->copy(Fai_tilde_spin_[s][i]);
            if (sigma == SpinCase::Beta && i >= nbocc) R_ia[s][i]->zero();
        }
        for (int thread = 0; thread < nthreads; ++thread) {
            for (int i = 0; i < naocc; ++i) R_ia_buffer[s][thread][i]->zero();
        }
    }

    // Three-external and F*T2 pieces of Eq. 12.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ki = ij_to_ji_[ik];
        const int ii = i_j_to_ij_[i][i];
        const int npno_ik = n_pno_[ik];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && i >= nbocc) continue;

            for (const SpinCase tau : spins) {
                const int t = static_cast<int>(tau);
                if (tau == SpinCase::Beta && k >= nbocc) continue;
                const double prefactor = (s == t) ? 0.5 : 1.0;

                // Match the executable spin-resolved equation literally:
                // u(ki,cd) = t(ki,cd) - t(ik,cd).  Fermionic symmetry also
                // makes this equal to t(ki,cd) - t(ki,dc), but using the
                // occupied-pair swap avoids assuming that the independently
                // stored local blocks already obey the latter identity.
                auto U_ki = T_iajb_spin_helper(ki, tau, sigma)->clone();
                if (s == t) U_ki->subtract(T_iajb_spin_helper(ik, tau, sigma));

                // 1/2 u(ki,cd)<kc|da> for same spin; the explicit
                // opposite-spin block carries unit prefactor.
                auto U_ki_flat = U_ki->clone();
                auto K_kcad = K_ivvv_[ki]->clone();
                K_kcad->reshape(npno_ik * npno_ik, npno_ik);
                U_ki_flat->reshape(npno_ik * npno_ik, 1);

                auto S_ki_ii_s = spin_pno_overlap(ki, ii, sigma);
                auto A_i = linalg::triplet(S_ki_ii_s, K_kcad, U_ki_flat, true, true, false);
                A_i->scale(prefactor);
                R_ia_buffer[s][thread][i]->add(A_i);

                // The T1 part of the transformed three-external integral.
                for (const int l : lmopair_to_lmos_[ik]) {
                    if (sigma == SpinCase::Beta && l >= nbocc) continue;
                    const int kl = i_j_to_ij_[k][l];
                    const int ll = i_j_to_ij_[l][l];
                    if (kl == -1 || ll == -1) continue;

                    auto S_kl_ki_t = spin_pno_overlap(kl, ki, tau);
                    auto S_ki_kl_s = spin_pno_overlap(ki, kl, sigma);
                    auto U_proj = linalg::triplet(S_kl_ki_t, U_ki, S_ki_kl_s);

                    auto S_ii_ll_s = spin_pno_overlap(ii, ll, sigma);
                    auto T_l = linalg::doublet(S_ii_ll_s, T_ia_spin_[s][l]);
                    T_l->scale(prefactor * U_proj->vector_dot(K_iajb_[kl]));
                    R_ia_buffer[s][thread][i]->subtract(T_l);
                }

                // F~(kc,tau) t(ik,ac;sigma,tau).
                auto T_ik = T_iajb_spin_helper(ik, sigma, tau);
                auto C_i = linalg::triplet(S_PNO(ik, ii), T_ik,
                                           Fkc_tilde_spin_[t][ki], true, false, false);
                R_ia_buffer[s][thread][i]->add(C_i);
            }
        }
    }

    // Negative occupied/external contraction in Eq. 12.
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        const int lk = ij_to_ji_[kl];
        const int nlmo_kl = lmopair_to_lmos_[kl].size();

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && k >= nbocc) continue;

            for (const SpinCase tau : spins) {
                const int t = static_cast<int>(tau);
                if (tau == SpinCase::Beta && l >= nbocc) continue;
                const double prefactor = (s == t) ? 0.5 : 1.0;

                auto K_kilc = K_mibj_[kl]->clone();
                K_kilc->add(linalg::doublet(T_n_ij_spin_[s][kl], K_iajb_[kl]));
                // The NumPy reference forms u with the occupied-pair swap.
                auto U_kl = T_iajb_spin_helper(kl, sigma, tau)->clone();
                if (s == t) U_kl->subtract(T_iajb_spin_helper(lk, sigma, tau));
                auto B_ia = linalg::doublet(K_kilc, U_kl, false, true);
                B_ia->scale(prefactor);

                for (int i_kl = 0; i_kl < nlmo_kl; ++i_kl) {
                    const int i = lmopair_to_lmos_[kl][i_kl];
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;
                    const int ii = i_j_to_ij_[i][i];
                    auto S_kl_ii_s = spin_pno_overlap(kl, ii, sigma);
                    auto B_i = linalg::doublet(
                        submatrix_rows(*B_ia, std::vector<int>(1, i_kl)), S_kl_ii_s);
                    R_ia_buffer[s][thread][i]->subtract(B_i->transpose());
                }
            }
        }
    }

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        for (int i = 0; i < naocc; ++i) {
            for (int thread = 0; thread < nthreads; ++thread) {
                R_ia[s][i]->add(R_ia_buffer[s][thread][i]);
            }
        }
        spin_enforcer(R_ia[s], sigma);
    }

    timer_off("DLPNO-ROCCSD: Compute R1");
}

void RO_DLPNOCCSD::compute_R_iajb(std::array<std::vector<SharedMatrix>, 3>& R_iajb,
                                  std::array<std::vector<SharedMatrix>, 3>& Rn_iajb, CCSDTimings* timings) {
    timer_on("DLPNO-ROCCSD: Compute R2");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    auto beta_ijkl = compute_beta();
    if (timings) timings->record(timings->beta);
    auto gamma_ki = compute_gamma();
    if (timings) timings->record(timings->gamma);
    auto delta_terms = compute_delta();
    if (timings) timings->record(timings->delta);
    auto& delta_jk = delta_terms[0];
    auto& delta_bar_jk = delta_terms[1];
    auto F_ki_double_tilde = compute_Fki_double_tilde();
    if (timings) timings->record(timings->occupied);

    constexpr std::array<SpinCase, 2> singles_spin_cases = { SpinCase::Alpha, SpinCase::Beta };
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = { DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB };

    // Residual matrices persist across iterations.  Clear every spin block,
    // including invalid beta/SOMO blocks, before any early exit below.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            R_iajb[ds][ij]->zero();
            Rn_iajb[ds][ij]->zero();
        }
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        // The CC equations in this first implementation are strong-pair only.
        // Weak/semicanonical/dipole corrections remain the existing MP2 ones.
        if (i_j_to_ij_strong_[i][j] == -1) continue;

        auto qma_ij = QIA_PNO(ij);
        auto qab_ij = QAB_PNO(ij);

        /*
         * The beta*T2 term (Eq. 21) and F_bc'' (used in Eq. 22) are the only
         * ROHF doubles terms that require general S(PNO_kl, PNO_ij)
         * overlaps.  Group them so LOW_MEMORY_OVERLAP can use the same
         * semi-direct algorithm as the RHF implementation: construct one
         * extended-PAO-by-PNO_ij overlap, then transform only the rows needed
         * by each kl pair.  This avoids rebuilding the PAO overlap for every
         * spin block and every contraction.
         */
        std::array<SharedMatrix, 3> B_ij_spin;
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            B_ij_spin[ds] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            B_ij_spin[ds]->zero();
        }

        std::array<SharedMatrix, 2> F_bc_double_tilde_ij;
        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            F_bc_double_tilde_ij[s] = Fab_tilde_spin_[s][ij]->clone();
        }

        std::vector<int> pair_ext_domain;
        const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                const int l = lmopair_to_lmos_[ij][l_ij];
                const int kl = i_j_to_ij_[k][l];
                if (kl == -1 || n_pno_[kl] == 0) continue;

                // The high-memory cache is organized by the target ij domain.
                // Transpose that orientation to give both paths the same S_kl_ij
                // shape without an uncached PAO transformation from the kl side.
                const auto S_kl_ij = S_PNO(ij, kl, S_ij, pair_ext_domain)->transpose();

                std::array<SharedMatrix, 2> S_kl_ij_spin;
                for (const SpinCase sigma : singles_spin_cases) {
                    const int s = static_cast<int>(sigma);
                    S_kl_ij_spin[s] = S_kl_ij->clone();
                    matrix_spin_enforcer_vv(S_kl_ij_spin[s], sigma);
                }

                // Eq. 21: B_ij(s1,s2) += beta_kl^ij T_kl(s1,s2).
                for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                    const int ds = static_cast<int>(double_sigma);
                    const std::pair<SpinCase, SpinCase> spin_pair =
                        get_spin_pair(double_sigma);
                    const SpinCase sigma1 = spin_pair.first;
                    const SpinCase sigma2 = spin_pair.second;
                    const int s1 = static_cast<int>(sigma1);
                    const int s2 = static_cast<int>(sigma2);

                    if (sigma1 == SpinCase::Beta && k >= nbocc) continue;
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;

                    auto T_kl = linalg::triplet(
                        S_kl_ij_spin[s1], T_iajb_spin_[ds][kl],
                        S_kl_ij_spin[s2], true, false, false);
                    T_kl->scale((*beta_ijkl[ds][ij])(k_ij, l_ij));
                    B_ij_spin[ds]->add(T_kl);
                }

                // Eq. 17: F_bc''(sigma) -=
                // sum_gamma u_kl(sigma,gamma) K_kl, projected to PNO_ij.
                for (const SpinCase sigma : singles_spin_cases) {
                    if (sigma == SpinCase::Beta && k >= nbocc) continue;
                    const int s = static_cast<int>(sigma);

                    for (const SpinCase gamma : singles_spin_cases) {
                        if (gamma == SpinCase::Beta && l >= nbocc) continue;

                        auto T_kl_s_g = T_iajb_spin_helper(kl, sigma, gamma);
                        auto F_bc_temp = linalg::doublet(
                            T_kl_s_g, K_iajb_[kl], false, true);
                        F_bc_double_tilde_ij[s]->subtract(linalg::triplet(
                            S_kl_ij_spin[s], F_bc_temp, S_kl_ij_spin[s],
                            true, false, false));
                    }
                }
            }
        }

        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            matrix_spin_enforcer_vv(F_bc_double_tilde_ij[s], sigma);
        }

        // Eq. 20: Qbar_ab depends on the spin and auxiliary index, not on
        // the doubles spin block. Build alpha/beta once per q and reuse them
        // for AA, AB, BB (including both sides of a same-spin contraction).
        // Stream q to keep the workspace at two PNO matrices per worker.
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            std::array<SharedMatrix, 2> Qab_t1;
            for (const SpinCase sigma : singles_spin_cases) {
                const int s = static_cast<int>(sigma);
                Qab_t1[s] = qab_ij[q_ij]->clone();
                Qab_t1[s]->subtract(linalg::doublet(T_n_ij_spin_[s][ij], qma_ij[q_ij], true, false));
                matrix_spin_enforcer_vv(Qab_t1[s], sigma);
            }
            for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                const auto spin_pair = get_spin_pair(double_sigma);
                if (spin_pair.first == SpinCase::Beta && i >= nbocc) continue;
                if (spin_pair.second == SpinCase::Beta && j >= nbocc) continue;
                const int ds = static_cast<int>(double_sigma);
                const int s1 = static_cast<int>(spin_pair.first), s2 = static_cast<int>(spin_pair.second);
                R_iajb[ds][ij]->add(linalg::triplet(Qab_t1[s1], T_iajb_spin_[ds][ij], Qab_t1[s2],
                                                  false, false, true));
            }
        }

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            // All pairs are valid for AA case

            // j >= nbocc is not valid for AB spin case
            if (double_sigma == DoubleSpinCase::AB && j >= nbocc) continue;

            // Both i >= nbocc and j >= nbocc make invalid pairs in BB spin case
            if (double_sigma == DoubleSpinCase::BB && (i >= nbocc || j >= nbocc)) continue;

            // Helpful alias
            auto T_ij = T_iajb_spin_[ds][ij];

            // Jiang and Toth Eq. 11a
            auto L_iajb = linalg::doublet(i_Qa_t1_spin_[s1][ij],
                                           i_Qa_t1_spin_[s2][ji], true, false);
            R_iajb[ds][ij]->add(L_iajb);
            if (s1 == s2) R_iajb[ds][ij]->subtract(L_iajb->transpose());

            // Jiang and Toth Eq. 21 (formed with F_bc'' above so both terms
            // share the semi-direct PNO overlaps).
            R_iajb[ds][ij]->add(B_ij_spin[ds]);

            // Jiang and Toth Eq. 22
            R_iajb[ds][ij]->add(linalg::doublet(
                T_ij, F_bc_double_tilde_ij[s2], false, true));
            R_iajb[ds][ij]->add(linalg::doublet(
                F_bc_double_tilde_ij[s1], T_ij, false, false));

            // Jiang and Toth Eq. 23
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                const int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];
                if (ik == -1 || kj == -1) continue;

                // Get necessary overlap matrices
                auto S_ij_ik_s1 = spin_pno_overlap(ij, ik, sigma1);

                auto S_ij_ik_s2 = spin_pno_overlap(ij, ik, sigma2);

                auto S_ij_kj_s1 = spin_pno_overlap(ij, kj, sigma1);

                auto S_ij_kj_s2 = spin_pno_overlap(ij, kj, sigma2);

                // ik contribution
                auto T_ik = linalg::triplet(S_ij_ik_s1, T_iajb_spin_[ds][ik], S_ij_ik_s2, false, false, true);
                T_ik->scale((*F_ki_double_tilde[s2])(k, j));
                R_iajb[ds][ij]->subtract(T_ik);

                // kj contribution
                auto T_kj = linalg::triplet(S_ij_kj_s1, T_iajb_spin_[ds][kj], S_ij_kj_s2, false, false, true);
                T_kj->scale((*F_ki_double_tilde[s1])(k, i));
                R_iajb[ds][ij]->subtract(T_kj);
            } // end k_ij

            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                int k = lmopair_to_lmos_[ij][k_ij];
                int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];
                if (ik == -1 || kj == -1) continue;
                int ki = ij_to_ji_[ik], jk = ij_to_ji_[kj];

                auto S_ij_ik_s1 = spin_pno_overlap(ij, ik, sigma1);

                auto S_ij_ik_s2 = spin_pno_overlap(ij, ik, sigma2);

                auto S_ij_kj_s1 = spin_pno_overlap(ij, kj, sigma1);

                auto S_ij_kj_s2 = spin_pno_overlap(ij, kj, sigma2);

                auto S_ik_kj_s1 = spin_pno_overlap(ik, kj, sigma1);

                auto S_ik_kj_s2 = spin_pno_overlap(ik, kj, sigma2);

                // Same spin contributions
                if (s1 == s2) {
                    for (const SpinCase gamma : singles_spin_cases) {
                        const int g = static_cast<int>(gamma);
                        if (gamma == SpinCase::Beta && k >= nbocc) continue;

                        // "C" term: Jiang and Toth Eq. 24
                        SharedMatrix T_ik_s1_g = T_iajb_spin_helper(ik, sigma1, gamma);
                        auto S_ik_jk_g = spin_pno_overlap(ik, jk, gamma);

                        SharedMatrix L_jbck = K_iakc_non_proj_[ji][k_ij]->clone();
                        if (g == s2) L_jbck->subtract(J_ikac_non_proj_[ji][k_ij]);

                        // Eq. 24 contains the unbarred delta from Eq. 15.  It
                        // is the part that completes the T1 transformation of
                        // L(kbcj); it must be inside both P(i/j) and P(a/b).
                        auto delta_jbck = linalg::triplet(
                            S_ij_kj_s1, delta_jk[s1][g][jk], S_ik_jk_g,
                            false, false, true);
                        L_jbck->add(delta_jbck);

                        // last somo occupied orbitals DO NOT contribute to the beta spin case
                        auto C_iajb = linalg::triplet(S_ij_ik_s1, T_ik_s1_g, L_jbck, false, false, true);

                        Rn_iajb[ds][ij]->add(C_iajb);
                        Rn_iajb[ds][ij]->subtract(C_iajb->transpose());

                        // "D" term: Jiang and Toth Eq. 26
                        auto D_iajb = linalg::triplet(S_ij_ik_s1, T_ik_s1_g, S_ik_jk_g);
                        D_iajb = linalg::triplet(
                            D_iajb, delta_bar_jk[s1][g][jk], S_ij_kj_s1,
                            false, true, true);

                        SharedMatrix T_jk_s1_g = T_iajb_spin_helper(jk, sigma1, gamma);
                        auto D_jaib = linalg::triplet(S_ij_kj_s1, T_jk_s1_g, S_ik_jk_g, false, false, true);
                        D_jaib = linalg::triplet(
                            D_jaib, delta_bar_jk[s1][g][ik], S_ij_ik_s1,
                            false, true, true);

                        // Eq. 16 defines delta_bar with 1/2.  In the
                        // opposite-spin Eq. 27 both spin-swapped halves supply
                        // that factor; Eq. 26 has only one half before P(i/j).
                        // The executable NumPy contraction therefore equals
                        // 2 * Eq. 26 as printed in the current manuscript.
                        D_iajb->scale(2.0);
                        D_jaib->scale(2.0);

                        R_iajb[ds][ij]->add(D_iajb);
                        R_iajb[ds][ij]->subtract(D_jaib);

                    } // end gamma
                } else {
                    // "C" term: Jiang and Toth Eq. 25
                    SharedMatrix J_kjac = J_ikac_non_proj_[ji][k_ij]->clone();
                    J_kjac->scale(-1.0);
                    matrix_spin_enforcer_vv(J_kjac, sigma1);

                    SharedMatrix T_ik_s1_s2 = T_iajb_spin_helper(ik, sigma1, sigma2);
                    R_iajb[ds][ij]->add(linalg::triplet(J_kjac, T_ik_s1_s2, S_ij_ik_s2, false, false, true));

                    auto gamma_kj_temp = linalg::triplet(S_ij_kj_s1, gamma_ki[s2][s1][kj], S_ik_kj_s1, false, false, true);
                    R_iajb[ds][ij]->subtract(linalg::triplet(
                        gamma_kj_temp, T_ik_s1_s2, S_ij_ik_s2,
                        false, false, true));

                    SharedMatrix J_kibc = J_ikac_non_proj_[ij][k_ij]->clone();
                    J_kibc->scale(-1.0);
                    matrix_spin_enforcer_vv(J_kibc, sigma2);

                    SharedMatrix T_kj_s1_s2 = T_iajb_spin_helper(kj, sigma1, sigma2);
                    R_iajb[ds][ij]->add(linalg::triplet(S_ij_kj_s1, T_kj_s1_s2, J_kibc, false, false, true));

                    auto gamma_ki_temp = linalg::triplet(S_ij_ik_s2, gamma_ki[s1][s2][ki], S_ik_kj_s2, false, false, false);
                    R_iajb[ds][ij]->subtract(linalg::triplet(
                        S_ij_kj_s1, T_kj_s1_s2, gamma_ki_temp,
                        false, false, true));

                    // "D" term: Jiang and Toth Eq. 27
                    for (const SpinCase gamma : singles_spin_cases) {
                        const int g = static_cast<int>(gamma);

                        SharedMatrix T_ik_s1_g = T_iajb_spin_helper(ik, sigma1, gamma);
                        SharedMatrix L_jbck = K_iakc_non_proj_[ji][k_ij]->clone();
                        if (g == s2) L_jbck->subtract(J_ikac_non_proj_[ji][k_ij]);

                        // last somo occupied orbitals DO NOT contribute to the beta spin case
                        R_iajb[ds][ij]->add(linalg::triplet(S_ij_ik_s1, T_ik_s1_g, L_jbck, false, false, true));

                        SharedMatrix T_jk_s2_g = T_iajb_spin_helper(jk, sigma2, gamma);
                        SharedMatrix L_iack = K_iakc_non_proj_[ij][k_ij]->clone();
                        if (g == s1) L_iack->subtract(J_ikac_non_proj_[ij][k_ij]);

                        R_iajb[ds][ij]->add(linalg::triplet(L_iack, T_jk_s2_g, S_ij_kj_s2, false, true, true));

                        auto S_ik_jk_g = spin_pno_overlap(ik, jk, gamma);
                        auto T_ik_proj = linalg::triplet(S_ij_ik_s1, T_ik_s1_g, S_ik_jk_g);
                        auto delta_full_jk = delta_jk[s2][g][jk]->clone();
                        delta_full_jk->add(delta_bar_jk[s2][g][jk]);
                        R_iajb[ds][ij]->add(linalg::triplet(
                            T_ik_proj, delta_full_jk, S_ij_kj_s2,
                            false, true, true));

                        auto T_jk_proj = linalg::triplet(S_ij_kj_s2, T_jk_s2_g, S_ik_jk_g, false, false, true);
                        auto delta_full_ik = delta_jk[s1][g][ik]->clone();
                        delta_full_ik->add(delta_bar_jk[s1][g][ik]);
                        R_iajb[ds][ij]->add(linalg::triplet(
                            S_ij_ik_s1, delta_full_ik, T_jk_proj,
                            false, false, true));
                    } // end for
                } // end else
            }
        } // end for
    } // end for

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);

            R_iajb[ds][ij]->add(Rn_iajb[ds][ij]);
            R_iajb[ds][ij]->add(Rn_iajb[ds][ji]->transpose());
        } // end for
    } // end for

    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
        const int ds = static_cast<int>(double_sigma);
        double_spin_enforcer(R_iajb[ds], double_sigma);
    }
    timer_off("DLPNO-ROCCSD: Compute R2");
} // end void

// Return the total correlation energy and its weak-pair contribution for both CCSD and CCSDT.
std::pair<double, double> RO_DLPNOCCSD::ro_correlation_energy(
    const std::array<std::vector<SharedMatrix>, 2>& Fia_energy_spin) {
    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    double e_curr = 0.0, e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

        double e_ij = 0.0;

        // The amplitudes are already spin-enforced

        for (const DoubleSpinCase double_sigma : {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB}) {
            auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            if (schur_) {
                e_ij += large_pair_energy(ij, T_iajb_large_spin_[ds][ij], T_ia_spin_[s1][i], T_ia_spin_[s2][j], ds);
                continue;
            }
            auto S_ij_ii_s1 = spin_pno_overlap(ij, ii, sigma1);
            auto S_ij_jj_s2 = spin_pno_overlap(ij, jj, sigma2);
            auto T_i = linalg::doublet(S_ij_ii_s1, T_ia_spin_[s1][i]);
            auto T_j = linalg::doublet(S_ij_jj_s2, T_ia_spin_[s2][j]);
            auto t1t1 = linalg::doublet(T_i, T_j, false, true);

            auto g_iajb = K_iajb_[ij]->clone();
            if (s1 == s2) {
                g_iajb->subtract(K_iajb_[ij]->transpose());
                e_ij += 0.25 * T_iajb_spin_[ds][ij]->vector_dot(g_iajb);
                e_ij += 0.50 * t1t1->vector_dot(g_iajb);
            } else {
                e_ij += T_iajb_spin_[ds][ij]->vector_dot(g_iajb);
                e_ij += t1t1->vector_dot(g_iajb);
            }
        }

        // Update energies
        e_curr += e_ij;
        if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
    }

    // Authoritative roccsd.py lines 306--307: sum_sigma f(ia) t(i,a).
    for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
        const int s = static_cast<int>(sigma);
        for (int i = 0; i < naocc; ++i) {
            e_curr += Fia_energy_spin[s][i]->vector_dot(T_ia_spin_[s][i]);
        }
    }
    return {e_curr, e_weak};
}

void RO_DLPNOCCSD::lccsd_iterations() {

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    int nsomo = naocc - nbocc;

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    std::array<SharedMatrix, 2> F_lmo_spin;
    std::array<std::vector<SharedMatrix>, 2> Fia_energy_spin;

    F_lmo_a_ = linalg::triplet(C_lmo_, F_reference_a_, C_lmo_, true, false, false);
    F_lmo_b_ = linalg::triplet(C_lmo_, F_reference_b_, C_lmo_, true, false, false);

    F_pao_a_ = linalg::triplet(C_pao_, F_reference_a_, C_pao_, true, false, false);
    F_pao_b_ = linalg::triplet(C_pao_, F_reference_b_, C_pao_, true, false, false);

    F_lmo_spin[static_cast<int>(SpinCase::Alpha)] = F_lmo_a_;
    F_lmo_spin[static_cast<int>(SpinCase::Beta)] = F_lmo_b_;

    // Bare f(ia) blocks for the spin-resolved CCSD energy.  These vanish in
    // the canonical closed-shell limit, but not for a general ROHF reference.
    std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};
    for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
        Fia_energy_spin[static_cast<int>(sigma)].resize(naocc);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
            const int s = static_cast<int>(sigma);
            auto Fia_pao = submatrix_rows_and_cols(
                *F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ii]);
            Fia_energy_spin[s][i] = linalg::doublet(Fia_pao, X_pno_[ii]);
            matrix_spin_enforcer_qv(Fia_energy_spin[s][i], sigma);
            if (sigma == SpinCase::Beta && i >= nbocc) Fia_energy_spin[s][i]->zero();
        }
    }

    // The appended SOMOs make a single spin-independent e_pno denominator
    // inappropriate.  Retain the actual alpha/beta Fock matrices in every
    // PNO domain for the Jacobi updates.
    for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
        F_pno_spin_[static_cast<int>(sigma)].resize(n_lmo_pairs);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& pair = ij_to_i_j_[ij];
        if (pair.first > pair.second) continue;
        // F_pao_a_/F_pao_b_ span the *full* (nbf + nsomo) PAO space, while X_pno_[ij] only spans the
        // PAO domain of pair ij. Restrict the Fock matrices to that domain before transforming.
        auto F_pao_ij_a = submatrix_rows_and_cols(*F_pao_a_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
        auto F_pao_ij_b = submatrix_rows_and_cols(*F_pao_b_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);

        F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij] =
            linalg::triplet(X_pno_[ij], F_pao_ij_a, X_pno_[ij], true, false, false);
        F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij] =
            linalg::triplet(X_pno_[ij], F_pao_ij_b, X_pno_[ij], true, false, false);

        // These are spin-labelled virtual-virtual blocks, even though both
        // are stored in the common augmented PNO space.  Keep the forbidden
        // alpha/SOMO rows and columns identically zero at their source.
        matrix_spin_enforcer_vv(F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij],
                                SpinCase::Alpha);
        matrix_spin_enforcer_vv(F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij],
                                SpinCase::Beta);
        const int ji = ij_to_ji_[ij];
        F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ji] = F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij];
        F_pno_spin_[static_cast<int>(SpinCase::Beta)][ji] = F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij];
    }

    CCSDTimings times;
    outfile->Printf("\n  ==> RO-DLPNO-CCSD Iterations <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                       Corr. Energy    Delta E    Max RMS1   Max RMS2  Time (s)\n");

    // => Initialize Residuals and Amplitudes <= //
    std::array<std::vector<SharedMatrix>, 2> R_ia_spin;
    std::array<std::vector<SharedMatrix>, 3> R_iajb_spin;
    std::array<std::vector<SharedMatrix>, 3> Rn_iajb_spin;

    // To make the loops easier to deal with, we are letting both dimensions be equal to naocc
    // For the Beta spin case, all occupied indices >= nbocc will be zeroed out!!!
    // Likewise, all virtual dimensions for the Alpha spin case that is in the somo indices will be zeroed out!

    constexpr std::array<SpinCase, 2> singles_spin_cases = { SpinCase::Alpha, SpinCase::Beta };
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = { DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB };

    for (const SpinCase sigma : singles_spin_cases) {
        const int s = static_cast<int>(sigma);
        R_ia_spin[s].clear();
        T_ia_spin_[s].clear();

        R_ia_spin[s].resize(naocc);
        T_ia_spin_[s].resize(naocc);

#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            R_ia_spin[s][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
            T_ia_spin_[s][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        }
    }

    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
        const int ds = static_cast<int>(double_sigma);
        // NOTE: plain variables, not a structured binding.  These names are read inside the
        // `omp parallel for` below, and clang cannot capture structured bindings in an OpenMP
        // region.  (Elsewhere the binding is declared *inside* the loop body, which is fine.)
        const std::pair<SpinCase, SpinCase> spin_pair = get_spin_pair(double_sigma);
        const SpinCase sigma1 = spin_pair.first;
        const SpinCase sigma2 = spin_pair.second;
        const int s1 = static_cast<int>(sigma1);
        const int s2 = static_cast<int>(sigma2);
        R_iajb_spin[ds].clear();
        Rn_iajb_spin[ds].clear();
        T_iajb_spin_[ds].clear();

        R_iajb_spin[ds].resize(n_lmo_pairs);
        Rn_iajb_spin[ds].resize(n_lmo_pairs);
        T_iajb_spin_[ds].resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_spin[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            Rn_iajb_spin[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            T_iajb_spin_[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);

            // Initialize every spin block from the single spin-free SROLMP2
            // amplitude set.  Strong pairs subsequently relax at RCCSD;
            // weak pairs retain this value and enter the neighboring strong-
            // pair residuals through the existing pair-coupling terms.
            const int n_selector_pno = n_pno_[ij] - nsomo;
            for (int a = 0; a < n_selector_pno; ++a) {
                for (int b = 0; b < n_selector_pno; ++b) {
                    T_iajb_spin_[ds][ij]->set(
                        a, b, T_iajb_srolmp2_spin_[ds][ij]->get(a, b));
                }
            }

            // The SOMOs are appended only after the common spatial PNOs have
            // been selected.  Supply the new, physically allowed beta-
            // virtual sectors with semicanonical first-order amplitudes;
            // leaving these blocks at zero would omit semi-internal weak-pair
            // correlation even though the augmented orbitals are present.
            const auto& [i, j] = ij_to_i_j_[ij];
            const bool occupied_block_allowed =
                !(sigma1 == SpinCase::Beta && i >= nbocc) &&
                !(sigma2 == SpinCase::Beta && j >= nbocc);
            if (occupied_block_allowed) {
                for (int a = 0; a < n_pno_[ij]; ++a) {
                    if (sigma1 == SpinCase::Alpha && a >= n_selector_pno) continue;
                    for (int b = 0; b < n_pno_[ij]; ++b) {
                        if (a < n_selector_pno && b < n_selector_pno) continue;
                        if (sigma2 == SpinCase::Alpha && b >= n_selector_pno) continue;

                        double numerator = K_iajb_[ij]->get(a, b);
                        if (sigma1 == sigma2) {
                            numerator -= K_iajb_[ij]->get(b, a);
                        }
                        const double denominator =
                            (*F_lmo_spin[s1])(i, i) + (*F_lmo_spin[s2])(j, j) -
                            (*F_pno_spin_[s1][ij])(a, a) - (*F_pno_spin_[s2][ij])(b, b);
                        if (std::fabs(denominator) > 1.0e-12) {
                            T_iajb_spin_[ds][ij]->set(a, b, numerator / denominator);
                        }
                    }
                }
            }
        } // end for
    } // end for

    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
        double_spin_enforcer(T_iajb_spin_[static_cast<int>(double_sigma)], double_sigma);
    }

    // From this point onward the fixed weak-pair cache must span the full
    // SOMO-augmented PNO space, including the semi-internal blocks above.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] != -1) continue;
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            T_iajb_srolmp2_spin_[ds][ij] = T_iajb_spin_[ds][ij]->clone();
        }
    }

    // => Thread buffers <= //

    std::array<std::vector<std::vector<SharedMatrix>>, 2> R_ia_buffer;

    for (const SpinCase sigma : singles_spin_cases) {
        const int s = static_cast<int>(sigma);
        R_ia_buffer[s].resize(nthreads);

        for (int thread = 0; thread < nthreads; ++thread) {
            R_ia_buffer[s][thread].resize(naocc);
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                R_ia_buffer[s][thread][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
            } // end for
        } // end for
    } // end for

    const double t1_damping = options_.get_double("DLPNO_T1_DAMPING");
    const double t2_damping = options_.get_double("DLPNO_T2_DAMPING");
    const double e_conv = options_.get_double("E_CONVERGENCE");
    const double r_conv = options_.get_double("R_CONVERGENCE");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    bool e_converged = false, r_converged = false;
    double prev_max_rms = std::numeric_limits<double>::infinity();
    double best_rms = std::numeric_limits<double>::infinity();
    double level_shift = 0.0;
    int stagnant_iters = 0;
    int diis_cooldown = 0;
    bool diis_initialized = false;

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "LCCSD DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::InCore);

    while (!(e_converged && r_converged)) {
        // RMS of residual per single LMO, for assesing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = CCSDTimings::Clock::now();
        times.start = time_start;

        // Project T1 and form the similarity-transformed Hamiltonian.
        form_projected_singles();
        times.record(times.project);
        t1_ints_spin();
        times.record(times.df);
        t1_fock_spin(F_lmo_pao_spin);
        times.record(times.fock);

        // Compute singles residual.
        compute_R_ia(R_ia_spin, R_ia_buffer);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            for (const SpinCase sigma : singles_spin_cases) {
                const int s = static_cast<int>(sigma);
                R_ia_rms[i] = std::max(R_ia_rms[i], R_ia_spin[s][i]->rms());
            }
        }

        times.record(times.r1);

        // Compute doubles residual.
        compute_R_iajb(R_iajb_spin, Rn_iajb_spin, &times);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                const int ds = static_cast<int>(double_sigma);
                R_iajb_rms[ij] = std::max(R_iajb_rms[ij], R_iajb_spin[ds][ij]->rms());
            } // end double_sigma
        } // end for

        times.record(times.r2);

        const double r_curr1 = *std::max_element(R_ia_rms.begin(), R_ia_rms.end());
        const double r_curr2 = *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
        const double max_rms = std::max(r_curr1, r_curr2);
        if (!std::isfinite(max_rms)) {
            throw PSIEXCEPTION("Nonfinite RO-LCCSD residual.");
        }

        // Guard strongly correlated / stretched-bond iterations against SROLMP2-guess
        // overshoot, small denominators, and DIIS subspace stagnation without altering
        // well-behaved solves (level_shift stays 0.0 unless instability is detected;
        // converged fixed points R = 0 are exact and unaffected by level_shift).
        if (diis_cooldown == 0 && diis.subspace_size() >= 3) {
            const bool stagnant = (diis.subspace_size() >= 6 && stagnant_iters >= 6 && max_rms > 10.0 * r_conv);
            const bool overshoot = (max_rms > 3.0 * best_rms && max_rms > 1.0e-4) ||
                                   (iteration > 2 && e_curr > 0.0 && best_rms < 1.0e-2);
            if (stagnant || overshoot) {
                level_shift = std::min(3.0, std::max(0.5, level_shift + 0.5));
                outfile->Printf("  Resetting RO-LCCSD DIIS subspace (%s, Max RMS = %10.3e); applying level shift %.2f Eh.\n",
                                stagnant ? "stagnation" : "overshoot", max_rms, level_shift);
                diis.reset_subspace();
                stagnant_iters = 0;
                best_rms = max_rms;
                diis_cooldown = 2;
            }
        }

        double eff_t1_damping = t1_damping;
        double eff_t2_damping = t2_damping;
        bool skip_diis = false;
        if (diis_cooldown > 0) {
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
            skip_diis = true;
            --diis_cooldown;
        } else if ((iteration == 1 && max_rms > 1.2e-2) || (iteration > 1 && e_curr > 0.0)) {
            level_shift = std::min(3.0, std::max(0.5, level_shift));
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
            skip_diis = true;
        } else if (iteration > 1 && max_rms > 1.5 * prev_max_rms && max_rms > 1.0e-3) {
            eff_t1_damping = std::max(eff_t1_damping, 0.3);
            eff_t2_damping = std::max(eff_t2_damping, 0.3);
        }

        if (max_rms < 0.95 * best_rms) {
            best_rms = max_rms;
            stagnant_iters = 0;
        } else if (!skip_diis) {
            ++stagnant_iters;
        }
        prev_max_rms = max_rms;

        // Spin-resolved singles Jacobi update.
        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                if (sigma == SpinCase::Beta && i >= nbocc) continue;
                const int ii = i_j_to_ij_[i][i];
                const int alpha_virtual_end = n_pno_[ii] - nsomo;
                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    if (sigma == SpinCase::Alpha && a_ii >= alpha_virtual_end) continue;
                    const double raw_denom = (*F_pno_spin_[s][ii])(a_ii, a_ii) - (*F_lmo_spin[s])(i, i);
                    const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                    if (std::fabs(denom) > 1.0e-14) {
                        (*T_ia_spin_[s][i])(a_ii, 0) -= (1.0 - eff_t1_damping) * (*R_ia_spin[s][i])(a_ii, 0) / denom;
                    }
                }
            }
            spin_enforcer(T_ia_spin_[s], sigma);
        }

        // Update doubles amplitude
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                auto [sigma1, sigma2] = get_spin_pair(double_sigma);
                const int ds = static_cast<int>(double_sigma);
                const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

                if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

                auto T_ij = T_iajb_spin_[ds][ij];
                const int alpha_virtual_end = n_pno_[ij] - nsomo;

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    if (sigma1 == SpinCase::Alpha && a_ij >= alpha_virtual_end) continue;
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        if (sigma2 == SpinCase::Alpha && b_ij >= alpha_virtual_end) continue;
                        const double raw_denom = (*F_pno_spin_[s1][ij])(a_ij, a_ij) +
                                                 (*F_pno_spin_[s2][ij])(b_ij, b_ij) -
                                                 (*F_lmo_spin[s1])(i, i) - (*F_lmo_spin[s2])(j, j);
                        const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                        if (std::fabs(denom) > 1.0e-14) {
                            (*T_ij)(a_ij, b_ij) -= (1.0 - eff_t2_damping) * (*R_iajb_spin[ds][ij])(a_ij, b_ij) / denom;
                        }
                    } // end b_ij
                } // end a_ij

            } // end double_sigma
        } // end ij

        // Probably not needed, but good to get into the habit of doing
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            double_spin_enforcer(T_iajb_spin_[ds], double_sigma);
        }

        // DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy and subsequent perturbative (T)/(Q) stages).
        if (!skip_diis) {
            std::vector<SharedMatrix> T_vecs;
            T_vecs.reserve(T_ia_spin_[0].size() + T_ia_spin_[1].size() +
                           T_iajb_spin_[0].size() + T_iajb_spin_[1].size() + T_iajb_spin_[2].size());
            T_vecs.insert(T_vecs.end(), T_ia_spin_[0].begin(), T_ia_spin_[0].end());
            T_vecs.insert(T_vecs.end(), T_ia_spin_[1].begin(), T_ia_spin_[1].end());

            std::vector<SharedMatrix> R_vecs;
            R_vecs.reserve(R_ia_spin[0].size() + R_ia_spin[1].size() +
                           R_iajb_spin[0].size() + R_iajb_spin[1].size() + R_iajb_spin[2].size());
            R_vecs.insert(R_vecs.end(), R_ia_spin[0].begin(), R_ia_spin[0].end());
            R_vecs.insert(R_vecs.end(), R_ia_spin[1].begin(), R_ia_spin[1].end());
            for (int ds = 0; ds < 3; ++ds) {
                for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                    const auto [i, j] = ij_to_i_j_[ij];
                    if (i_j_to_ij_strong_[i][j] == -1) continue;
                    T_vecs.push_back(T_iajb_spin_[ds][ij]);
                    R_vecs.push_back(R_iajb_spin[ds][ij]);
                }
            }

            auto T_vecs_flat = flatten_mats(T_vecs);
            auto R_vecs_flat = flatten_mats(R_vecs);

            if (!diis_initialized) {
                diis.set_error_vector_size(R_vecs_flat);
                diis.set_vector_size(T_vecs_flat);
                diis_initialized = true;
            }

            diis.add_entry(R_vecs_flat.get(), T_vecs_flat.get());
            diis.extrapolate(T_vecs_flat.get());

            copy_flat_mats(T_vecs_flat, T_vecs);
        }

        // DIIS combines flattened matrices without knowing the ROHF masks.
        // Reimpose them so invalid SOMO amplitudes cannot leak back in.
        for (const SpinCase sigma : singles_spin_cases) {
            spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
        }
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            double_spin_enforcer(T_iajb_spin_[static_cast<int>(double_sigma)], double_sigma);
        }
        // A zero residual is not, by itself, a sufficiently explicit promise
        // that DIIS will leave a weak-pair vector bit-for-bit fixed.  Restore
        // the SROLMP2 blocks after every extrapolation.
        restore_srolmp2_weak_amplitudes();
        if (schur_)
            for (int ds = 0; ds < 3; ++ds) lift_doubles(T_iajb_spin_[ds], T_iajb_large_spin_[ds], ds);

        // evaluate convergence using current amplitudes and residuals
        e_prev = e_curr;

        times.record(times.update);
        std::tie(e_curr, e_weak) = ro_correlation_energy(Fia_energy_spin);
        times.record(times.energy);
        if (!std::isfinite(e_curr)) {
            throw PSIEXCEPTION("Nonfinite RO-LCCSD correlation energy.");
        }

        r_converged = (fabs(r_curr1) < r_conv) && (fabs(r_curr2) < r_conv);
        e_converged = (fabs(e_curr - e_prev) < e_conv);

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @LCCSD iter %3d: %16.12f %10.3e %10.3e %10.3e %8.2f\n", iteration,
                        e_curr, e_curr - e_prev, r_curr1, r_curr2, elapsed.count());

        iteration++;

        if (!(e_converged && r_converged) && iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    times.print(true);
    e_lccsd_ = e_curr - e_weak;
    de_weak_ = e_weak;
}

double RO_DLPNOCCSD::compute_dlpno_ccsd_energy() {
    timer_on("DLPNO-CCSD");

    prepare_reference();
    somo_augmented_ = false;
    print_header();

    timer_on("Setup Orbitals");
    setup_orbitals();

    // SROMP2/PNO-RCCSD uses one spin-free Fock operator for the common
    // spatial selector amplitudes and PNOs.  The actual RCCSD equations and
    // Jacobi denominators below continue to use F^alpha and F^beta.
    auto F_spin_free_ao = F_reference_a_->clone();
    F_spin_free_ao->add(F_reference_b_);
    F_spin_free_ao->scale(0.5);
    F_lmo_ = linalg::triplet(C_lmo_, F_spin_free_ao, C_lmo_, true, false, false);
    F_pao_ = linalg::triplet(C_pao_, F_spin_free_ao, C_pao_, true, false, false);
    F_lmo_pao_ = linalg::triplet(C_lmo_, F_spin_free_ao, C_pao_, true, false, false);
    F_spin_free_ao.reset();
    timer_off("Setup Orbitals");

    timer_on("Overlap Ints");
    compute_overlap_ints();
    timer_off("Overlap Ints");

    timer_on("Dipole Ints");
    compute_dipole_ints();
    timer_off("Dipole Ints");

    timer_on("Compute Metric");
    compute_metric();
    timer_off("Compute Metric");

    // Adjust parameters for "crude" prescreening
    T_CUT_MKN_ *= 100;
    T_CUT_DO_ *= 2;

    outfile->Printf("  ==> Crude Prescreening (Determines Semicanonical-MP2 Pairs) <==\n\n");
    outfile->Printf("    T_CUT_MKN set to %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_DO  set to %6.3e\n\n", T_CUT_DO_);

    timer_on("Sparsity");
    prep_sparsity(true, false);
    timer_off("Sparsity");

    timer_on("Crude DF Ints");
    compute_qia();
    timer_off("Crude DF Ints");

    timer_on("Initial Pair Prescreening");
    pair_prescreening<true>();
    timer_off("Initial Pair Prescreening");

    // Reset Sparsity After
    T_CUT_MKN_ *= 0.01;
    T_CUT_DO_ *= 0.5;

    outfile->Printf("  ==> Refined Prescreening (Determines Strong and Weak Pairs) <==\n\n");
    outfile->Printf("    T_CUT_MKN reset to %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_DO  reset to %6.3e\n\n", T_CUT_DO_);

    timer_on("Sparsity");
    prep_sparsity(false, false);
    timer_off("Sparsity");

    timer_on("Refined DF Ints");
    print_integral_sparsity();
    compute_qia();
    timer_off("Refined DF Ints");

    timer_on("Refined Pair Prescreening");
    pair_prescreening<false>();
    timer_off("Refined Pair Prescreening");

    // Set variables from LMP2
    const double e_reference = reference_energy_;
    double e_lmp2_corr = e_lmp2_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_lmp2_total = e_reference + e_lmp2_corr;

    set_scalar_variable("CURRENT REFERENCE ENERGY", e_reference);
    set_scalar_variable("MP2 CORRELATION ENERGY", e_lmp2_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_lmp2_corr);
    set_scalar_variable("MP2 TOTAL ENERGY", e_lmp2_total);
    set_scalar_variable("CURRENT ENERGY", e_lmp2_total);

    print_mp2_results(e_lmp2_corr, e_lmp2_total, true);

    // Recompute PNOs using MP2 densities
    recompute_pnos();
    // Add SOMOs to PAO and PNO space (for open-shell case)
    extend_virtual_by_somo();

    // Prepare Sparsity Information with augmented virtual space (after adding SOMOs)
    timer_on("Sparsity");
    prep_sparsity(false, true);
    timer_off("Sparsity");

    timer_on("DF Ints");
    compute_qia(true);
    compute_qij();
    compute_qab();
    timer_off("DF Ints");

    prepare_ccsd_integrals();

    timer_on("LCCSD");
    lccsd_iterations();
    timer_off("LCCSD");

    // Lambda and iterative triples both reuse the disk-backed PNO integrals.
    const bool keep_pno_integrals = lambda_requested_ || algorithm_ == DLPNOMethod::CCSDT ||
                                    algorithm_ == DLPNOMethod::CCSDT_Q || algorithm_ == DLPNOMethod::CCSDTQ;
    psio_->close(PSIF_DLPNO_QIA_PNO, keep_pno_integrals && write_qia_pno_);
    psio_->close(PSIF_DLPNO_QAB_PNO, keep_pno_integrals && write_qab_pno_);

    print_results();

    timer_off("DLPNO-CCSD");

    double e_ccsd_corr = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsd_total = e_reference + e_ccsd_corr;

    set_scalar_variable("CURRENT REFERENCE ENERGY", e_reference);
    set_scalar_variable("CCSD CORRELATION ENERGY", e_ccsd_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsd_corr);
    set_scalar_variable("CCSD TOTAL ENERGY", e_ccsd_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsd_total);

    // psivars for LCCSD energy components
    set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("DLPNO SC-LMP2 PAIR ENERGY", de_lmp2_eliminated_);
    set_scalar_variable("DLPNO DIPOLE ENERGY", de_dipole_);
    set_scalar_variable("DLPNO PNO TRUNCATION ERROR", de_pno_total_);

    return e_ccsd_total;
}

double RO_DLPNOCCSD::compute_energy() { return DLPNOCCSD::compute_energy(); }

}  // namespace dlpno
}  // namespace psi
