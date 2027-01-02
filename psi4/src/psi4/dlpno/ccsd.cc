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
#include <random>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

constexpr size_t brueckner_krylov_limit = 96;

/// Copy a vector of Einsums tensors safely, skipping default-constructed empty entries.
template <size_t Rank>
std::vector<Tensor<double, Rank>> copy_tensor_vec(const std::vector<Tensor<double, Rank>>& src) {
    std::vector<Tensor<double, Rank>> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i].size() > 0) dst[i] = src[i];
    }
    return dst;
}

/// Form 2 T - T^T for a rank-2 pair amplitude tensor.
Tensor<double, 2> spin_adapt_pair(const Tensor<double, 2>& T, const std::string& name = "Tt") {
    Tensor<double, 2> Tt(name, T.dim(0), T.dim(1));
    if (T.size() > 0) {
        cg::permute("ab <- ab", 0.0, &Tt,  2.0, T);
        cg::permute("ab <- ba", 1.0, &Tt, -1.0, T);
    }
    return Tt;
}

}  // namespace

// One lazily captured set per OpenMP worker, retained over orbital and amplitude
// iterations. Worker graphs rebind each domain and release scratch after its last use.
struct DLPNOCCSD::CCSDGraphs {
    // Reusable per-thread symbolic ComputeGraph for the DF driving term (Jiang Eq. 75),
    // T1-dressed Qab (Jiang Eq. 93), and particle-particle ladder A_{ij}^{ab} (Jiang Eq. 76).
    struct PairLadderGraph {
        cg::Graph graph{"ccsd_pair_ladder_tpl"};
        Tensor<double, 2> q_ia{"q_ia", 1, 1};
        Tensor<double, 2> q_jb{"q_jb", 1, 1};
        Tensor<double, 2> T_n{"T_n", 1, 1};
        Tensor<double, 2> T_ij{"T_ij", 1, 1};
        Tensor<double, 3> Qma{"Qma", 1, 1, 1};
        Tensor<double, 3> Qab{"Qab", 1, 1, 1};
        Tensor<double, 2> R_ij{"R_ij", 1, 1};

        PairLadderGraph() {
            auto& Qab_t1 = graph.scratch<double, 3>("Qab_t1", 1, 1, 1);
            auto& Q_T = graph.scratch<double, 3>("Q_T", 1, 1, 1);
            {
                cg::CaptureGuard const guard(graph);
                // R_{ij}^{ab} += \widetilde{B}^{Q}_{ai} \widetilde{B}^{Q}_{bj} (Jiang Eq. 75)
                cg::einsum("ab <- Qa ; Qb", 1.0, &R_ij, 1.0, q_ia, q_jb);
                // \widetilde{B}^{Q}_{ab} = B^{Q}_{ab} - t_{k}^{a} B^{Q}_{kb} (Jiang Eq. 93)
                cg::axpby(1.0, Qab, 0.0, &Qab_t1);
                cg::einsum("Qab <- ka ; Qkb", 1.0, &Qab_t1, -1.0, T_n, Qma);
                // A_{ij}^{ab} = \widetilde{B}^{Q}_{ac} * t_{ij}^{cd} * \widetilde{B}^{Q}_{bd} (Jiang Eq. 76)
                cg::einsum("Qad <- Qac ; cd", 0.0, &Q_T, 1.0, Qab_t1, T_ij);
                cg::einsum("ab <- Qad ; Qbd", 1.0, &R_ij, 1.0, Q_T, Qab_t1);
            }
            graph.annotate_dims(q_ia, {"naux", "npno"});
            graph.annotate_dims(q_jb, {"naux", "npno"});
            graph.annotate_dims(T_n, {"nlmo", "npno"});
            graph.annotate_dims(T_ij, {"npno", "npno"});
            graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
            graph.annotate_dims(Qab, {"naux", "npno", "npno"});
            graph.annotate_dims(R_ij, {"npno", "npno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    CcsdT1DressDfGraph t1_df_tpl{};
    CcsdT1FockGraph fock_diag_tpl{true};
    CcsdT1FockGraph fock_offdiag_tpl{false};
    CcsdBetaOoooGraph beta_diag_tpl{true, 1.0};
    CcsdBetaOoooGraph beta_offdiag_tpl{false, 1.0};
    CcsdGammaLocalGraph gamma_local_tpl{};
    CcsdGammaDoublesRingGraph gamma_dring_tpl{};
    CcsdDeltaLocalGraph delta_local_tpl{2.0, -1.0, 2.0, -1.0};
    CcsdDeltaDoublesRingGraph delta_dring_tpl{};
    CcsdSinglesACGraph ac_diag_tpl{true, 1.0};
    CcsdSinglesACGraph ac_offdiag_tpl{false, 1.0};
    CcsdSinglesBGraph b_tpl{1.0, true};
    PairLadderGraph ladder_tpl{};
    DlpnoPairUpdateGraph pair_upd_tpl{};
};

// Called from serial drivers, including residual evaluations outside the energy loop.
// Never resize while a worker holds a reference to its graph slot.
void DLPNOCCSD::ensure_worker_graphs() {
    size_t count = 1;
#ifdef _OPENMP
    count = omp_get_max_threads();
#endif
    if (ccsd_graphs_.size() < count) ccsd_graphs_.resize(count);
}

DLPNOCCSD::CCSDGraphs& DLPNOCCSD::worker_graphs() {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    auto& graphs = ccsd_graphs_.at(worker);
    if (!graphs) graphs = std::make_unique<CCSDGraphs>();
    return *graphs;
}

DLPNOCCSD::DLPNOCCSD(SharedWavefunction ref_wfn, Options& options) : DLPNO(ref_wfn, options) {
    // Lambda is opt-in for energies. A one-particle property request also
    // requires the stationary left amplitudes used in Toth Eqs. A1--A5.
    lambda_requested_ = options_.get_bool("DLPNO_DO_LAMBDA");
    onepdm_requested_ = options_.get_bool("DLPNO_DO_ONEPDM");
    if (schur_ && onepdm_requested_)
        throw PSIEXCEPTION("DLPNO_SCHUR does not include the response of the MP2 completion in the OPDM.");
    if (onepdm_requested_)
        outfile->Printf("    Warning: DLPNO properties require complete pairs and disable Schur coupling.\n"
                        "    The resulting energy can differ from a standalone energy calculation.\n");
    lambda_requested_ = lambda_requested_ || onepdm_requested_;
}
DLPNOCCSD::~DLPNOCCSD() {}

// Jiang Eq. 65. All pairs sharing an occupied index, and all required
// diagonal-pair projections, are resident even in semi-direct mode.
const Tensor<double, 2>& DLPNOCCSD::stored_pno_overlap(int ij, int mn) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& [m, n] = ij_to_i_j_[mn];
    const int ji = ij_to_ji_[ij];
    // The jj domain contains every k with a retained kj, even if ik was screened.
    if (i == m) return S_pno_ij_kj_[ji][lmopair_to_lmos_dense_[i_j_to_ij_[i][i]][n]];
    if (i == n) return S_pno_ij_kj_[ji][lmopair_to_lmos_dense_[i_j_to_ij_[i][i]][m]];
    if (j == m) return S_pno_ij_kj_[ij][lmopair_to_lmos_dense_[i_j_to_ij_[j][j]][n]];
    if (j == n) return S_pno_ij_kj_[ij][lmopair_to_lmos_dense_[i_j_to_ij_[j][j]][m]];
    if (m == n) {
        const int slot = lmopair_to_lmos_dense_[ij][m];
        // Preserve the empty slot of a screened diagonal outside the intersection.
        static const Tensor<double, 2> empty;
        return slot < 0 ? empty : S_pno_ij_nn_[i > j ? ji : ij][slot];
    }

    const int m_ij = lmopair_to_lmos_dense_[ij][m], n_ij = lmopair_to_lmos_dense_[ij][n];
    const size_t nlmo = lmopair_to_lmos_[ij].size();
    const size_t mn_ij = std::min(m_ij, n_ij) * nlmo + std::max(m_ij, n_ij);
    return S_pno_ij_mn_[i > j ? ji : ij][mn_ij];
}

Tensor<double, 2> DLPNOCCSD::S_PNO(const int ij, const int mn) {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& [m, n] = ij_to_i_j_[mn];
    if (i != m && i != n && j != m && j != n && m != n &&
        (low_memory_overlap_ || lmopair_to_lmos_dense_[ij][m] == -1 || lmopair_to_lmos_dense_[ij][n] == -1)) {
        const auto S = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[mn]);
        return tensor_overlap(X_pno_[ij], S, X_pno_[mn], "S_PNO");
    }
    const auto& S = stored_pno_overlap(ij, mn);
    if (!S.size()) return Tensor<double, 2>("S_PNO", n_pno_[ij], n_pno_[mn]);
    return S;
}

const Tensor<double, 3>& DLPNOCCSD::QIA_PNO(int ij, Tensor<double, 3>& scratch) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const int pair_idx = (i > j) ? ij_to_ji_[ij] : ij;

    if (write_qia_pno_) {
        const size_t naux_ij = naux_pno(ij);
        const size_t nlmo_ij = lmopair_to_lmos_[ij].size();
        const size_t npno_ij = n_pno_[ij];
        scratch = Tensor<double, 3>("QIA_disk", naux_ij, nlmo_ij, npno_ij);
        pno_qia_etn_.read("QIA_" + std::to_string(pair_idx), scratch);
        return scratch;
    } else {
        return Qma_ij_[pair_idx];
    }
}

const Tensor<double, 3>& DLPNOCCSD::QAB_PNO(int ij, Tensor<double, 3>& scratch) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const int pair_idx = (i > j) ? ij_to_ji_[ij] : ij;

    if (write_qab_pno_) {
        const size_t naux_ij = naux_pno(ij);
        const size_t npno_ij = n_pno_[ij];
        scratch = Tensor<double, 3>("QAB_disk", naux_ij, npno_ij, npno_ij);
        pno_qab_etn_.read("QAB_" + std::to_string(pair_idx), scratch);
        return scratch;
    } else {
        return Qab_ij_[pair_idx];
    }
}

// Semi-direct Jiang Eq. 65. The rows span the extended PAO domain of ij
// and the columns are transformed to the PNO space of ij. Since PAO(kl)
// is PAO(k) union PAO(l), each LMO domain need only be merged once.
Tensor<double, 2> DLPNOCCSD::half_transform_overlap(int ij, std::vector<int>& paos) const {
    if (!low_memory_overlap_) return Tensor<double, 2>();
    for (const int k : lmopair_to_lmos_[ij]) paos = merge_lists(paos, lmo_to_paos_[k]);
    const auto S_uv = subtensor_rows_and_cols(S_pao_, paos, lmopair_to_paos_[ij]);
    return tensor_gemm<false, false>(S_uv, X_pno_[ij], "S_half");
}

const Tensor<double, 2>& DLPNOCCSD::pair_overlap(int ij, int kl, Tensor<double, 2>& scratch,
                                               const Tensor<double, 2>& S_ij, const std::vector<int>& paos) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& [k, l] = ij_to_i_j_[kl];
    if (i == k || i == l || j == k || j == l || k == l ||
        (!low_memory_overlap_ && lmopair_to_lmos_dense_[ij][k] >= 0 && lmopair_to_lmos_dense_[ij][l] >= 0)) {
        const auto& S = stored_pno_overlap(ij, kl);
        if (S.size()) return S;
        scratch = Tensor<double, 2>("S_PNO", n_pno_[ij], n_pno_[kl]);
    } else if (S_ij.size()) {
        const auto S_kl = subtensor_rows(S_ij, index_list(paos, lmopair_to_paos_[kl]));
        scratch = tensor_gemm<true, false>(S_kl, X_pno_[kl], "S_PNO");
    } else {
        const auto S = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[kl]);
        scratch = tensor_overlap(X_pno_[ij], S, X_pno_[kl], "S_PNO");
    }
    return scratch;
}

// Jiang Eq. 65. Transform the common side once over the union of the requested columns.
void DLPNO::project_pno_row(int ij, const std::vector<Tensor<double, 2>>& X,
                            const std::vector<std::pair<int, Tensor<double, 2>*>>& overlaps) const {
    if (overlaps.empty()) return;
    std::vector<int> pao_union;
    for (const auto& [mn, S_ij_mn] : overlaps) pao_union = merge_lists(pao_union, lmopair_to_paos_[mn]);
    size_t nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_num_threads();
#endif
    // Avoid a large union buffer on memory-constrained jobs.
    if (pao_union.size() * (lmopair_to_paos_[ij].size() + X[ij].dim(1)) > memory_ / (20 * nthreads * sizeof(double))) {
        for (const auto& [mn, S_ij_mn] : overlaps) {
            const auto S_uv = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[mn]);
            *S_ij_mn = tensor_overlap(X[ij], S_uv, X[mn], "S_pno");
        }
        return;
    }
    const auto S_uv = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], pao_union);
    const auto S_ij = tensor_gemm<true, false>(X[ij], S_uv, "S_ij_union");
    for (const auto& [mn, S_ij_mn] : overlaps) {
        const auto S_mn = subtensor_cols(S_ij, index_list(pao_union, lmopair_to_paos_[mn]));
        *S_ij_mn = tensor_gemm<false, false>(S_mn, X[mn], "S_pno");
    }
}

void DLPNOCCSD::compute_pno_overlaps() {
    const int n_lmo_pairs = ij_to_i_j_.size();

    S_pno_ij_kj_.clear();
    S_pno_ij_kj_.resize(n_lmo_pairs);
    S_pno_ij_nn_.clear();
    S_pno_ij_nn_.resize(n_lmo_pairs);
    S_pno_ij_mn_.clear();
    if (!low_memory_overlap_) S_pno_ij_mn_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        const auto& partners = lmopair_to_lmos_[i_j_to_ij_[j][j]];
        S_pno_ij_kj_[ij].resize(partners.size());
        std::vector<std::pair<int, Tensor<double, 2>*>> overlaps;
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        for (size_t slot = 0; slot < partners.size(); ++slot) {
            const int kj = i_j_to_ij_[partners[slot]][j];
            overlaps.emplace_back(kj, &S_pno_ij_kj_[ij][slot]);
        }

        if (i > j) {
            project_pno_row(ij, X_pno_, overlaps);
            continue;
        }

        S_pno_ij_nn_[ij].resize(nlmo_ij);

        for (const int k : lmopair_to_lmos_[ij]) {
            int kk = i_j_to_ij_[k][k];

            overlaps.emplace_back(kk, &S_pno_ij_nn_[ij][lmopair_to_lmos_dense_[ij][k]]);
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
    // Different worker graphs may first bind the same shared-index block.
#pragma omp parallel for schedule(static)
    for (const auto& row : S_pno_ij_kj_)
        for (const auto& S : row)
            if (S.size()) (void)S.liveness_token();
}

// Count the matrices actually retained after the latest sparsity pass. The
// SROMP2 selector and the SOMO-augmented CCSD calculation use different domains.
size_t DLPNOCCSD::df_memory() {
    qij_memory_ = qia_memory_ = 0;
    for (const auto& Q : qij_) qij_memory_ += Q.size();
    for (const auto& Q : qia_) qia_memory_ += Q.size();

    size_t words = qij_memory_ + qia_memory_;
    for (const auto* rows : {&riatom_to_lmos_ext_dense_, &riatom_to_paos_ext_dense_, &lmopair_to_lmos_dense_})
        for (const auto& row : *rows) words += (row.bytes() + sizeof(double) - 1) / sizeof(double);
    for (const auto& address : riatom_to_pao_pairs_dense_)
        words += (address.capacity() * sizeof(int) + sizeof(double) - 1) / sizeof(double);
    words += full_metric_.size() + C_lmo_.size() + C_pao_.size() + S_pao_.size() +
             F_lmo_.size() + F_pao_.size() + F_lmo_pao_.size() + F_lmo_a_.size() + F_lmo_b_.size();
    return words;
}

// (T) and (Q) can exchange the small and large PNO frames. Count the
// actual surviving tensors in both frames, including ordered ij and ji.
size_t DLPNOCCSD::retained_pair_memory() const {
    size_t words = brueckner_memory_doubles_;
    for (const auto* blocks : {&T_ia_, &lambda_ia_, &e_pno_, &T_ia_large_, &lambda_ia_large_, &e_pno_large_})
        for (const auto& block : *blocks) words = checked_add_size(words, block.size());
    for (const auto* blocks : {&X_pno_, &K_iajb_, &T_iajb_, &Tt_iajb_, &lambda_iajb_, &lambda_iajb_bar_,
                               &X_pno_large_, &K_iajb_large_, &T_iajb_large_, &Tt_iajb_large_, &lambda_iajb_large_,
                               &U_ij_, &T_iajb_mp2_small_, &T_iajb_mp2_large_, &R_sc_mp2_, &dR_sc_mp2_, &dT_sc_uv_})
        for (const auto& block : *blocks) words = checked_add_size(words, block.size());
    for (const auto& spin : R2_screened_)
        for (const auto& R : spin) words = checked_add_size(words, R.size());
    return words;
}

// A frozen right-hand block can still be a source for the transpose
// equations (Toth Eqs. 75 and 86-91) and for the higher-rank residuals.
bool DLPNOCCSD::need_pair_integrals(int i, int j) const {
    return i_j_to_ij_strong_[i][j] != -1 || lambda_requested_ || is_post_ccsd_t();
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
    const bool diagonal = diagonal_singles();
    const auto owners = density_owners();
    fock += owners.size() * (sizeof(DiagonalFock) + 3 * sizeof(SinglesList::value_type)) / sizeof(double);
    diagonal_fock_.clear();
    diagonal_sources_.clear();
    triplet_density_.clear();
    quadruplet_density_.clear();
    rho_Q_.clear();
    diagonal_fock_.resize(owners.size());
    for (size_t ij = 0; ij < owners.size(); ++ij) diagonal_fock_[ij].owner = owners[ij];
    const size_t density_words = plan_density_sources(2);
    const bool use_naf = options_.get_bool("DLPNO_NAF");
    size_t domains = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pno, eri, qov, qvv, domains, overlaps, general_overlaps) \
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
        constexpr size_t header = (sizeof(Tensor<double, 2>) + sizeof(double) - 1) / sizeof(double);
        overlaps += header * lmopair_to_lmos_[i_j_to_ij_[j][j]].size();
        if (i <= j) {
            overlaps += header * o;
            general_overlaps += header * o * o;
        }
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
        // Opposite orientations own separate Einsums tensors.
        pno += X_pno_[ij].size() + e_pno_[ij].size();
        if (i > j) continue;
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
        if (diagonal && i <= j && owners[ij] >= 0) fock += q;  // B(Q,ij)
        if (diagonal && owners[ij] == ij) {
            ++domains;
            fock += 2 * q;  // Current spin sum and its replacement or adjoint
        }
        const size_t gather = (p * ext * sizeof(int) + sizeof(double) - 1) / sizeof(double);
        const size_t transform = q * (1 + 4 * (o + v) + ov + vv) + p * ext + gather + (strong ? q * v * ext : 0);
        const size_t naf_scratch = use_naf ? naf_workspace(q) : 0;
        eri_buffer = std::max(eri_buffer, transform + q * q + std::max({q * ov, q * vv, 2 * ov * ext, naf_scratch}));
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
    fock += occupied + 2 * spins * singles;  // Fkj, Fai and the cached bare Fia energy blocks
    if (ro) {
        // Spin-resolved PAO Fock matrices and bare LMO-PAO energy blocks.
        const size_t npao = C_pao_.dim(1);
        fock += 2 * npao * (npao + naocc);
    }
    fock_temp += occupied + spins * singles;
    // beta_{ij}^{kl}, gamma_{ki}^{ac}, delta_{ik}^{ac} and Fkj'' coexist in R2.
    // RO has four gamma, four delta and four barred delta blocks.
    // RHF: shared Delta F and T_n K, one U K^T sum per unordered pair,
    // and the W rows for one singles ring per worker.
    size_t shared_products = 0, max_ring = 0;
    if (!ro) {
        shared_products = n_lmo_pairs + projected;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const size_t v = n_pno_[ij];
            if (i <= j) shared_products += v * v;
            max_ring = std::max(max_ring, (lmopair_to_lmos_[ij].size() + 1) * v);
        }
        shared_products += nthreads * max_ring;
    }
    const size_t residual_temp = beta + (ro ? 12 : 2) * doubles + occupied + shared_products;
    // Relative to the RO right solve, Lambda additionally retains dE2,
    // two F''_ab, four gamma and four delta adjoints (delta_bar merged),
    // Fbar_kc, dFki, dFbar_ki and the left singles. Allow for a second
    // reshaped K_ivvv and live projections on each worker.
    const size_t ro_lambda = ro && (lambda_requested_ || options_.get_bool("DLPNO_DO_LAMBDA"))
        ? 13 * doubles + projected + 3 * occupied + 6 * singles + nthreads * contraction : 0;
    const size_t amplitudes = 2 * selector + (ro ? 3 * selector : 0);
    // T1, R1 and per-thread R1 buffers, R2 and Rn2, plus the RO T2 spin blocks.
    const size_t iteration = projected + (2 + nthreads) * spins * singles + 2 * spin_pairs * doubles +
                             (ro ? 3 * (doubles + weak_extra) : 0);
    size_t completion = 0;
    if (schur_) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const size_t v = n_pno_[ij], V = X_pno_large_[ij].dim(1);
            completion += X_pno_large_[ij].size() + U_ij_[ij].size();
            if (!e_pno_large_.empty()) completion += e_pno_large_[ij].size();
            completion += v * v + (2 + spin_pairs) * V * V;
            for (const auto& spin : R2_screened_)
                if (!spin.empty()) completion += spin[ij].size();
            if (lambda_requested_ && R_sc_mp2_[ij].size() > 0) completion += 2 * V * V;
            if (ro) eri_buffer = std::max(eri_buffer, 3 * V * lmopair_to_ribfs_[ij].size());
        }
    }
    // Only strong-pair doubles (always in the small CC PNO frame) enter DIIS.
    const size_t diis_size = spins * singles + spin_pairs * strong_doubles;
    const int max_vecs = options_.get_int("DIIS_MAX_VECS");
    // Allow for every doubles block falling back to dense DIIS. The secants
    // are per ordered pair/spin, and the left and right solves do not overlap.
    const size_t secants = dynamic_damping_ || (lambda_requested_ && lambda_dynamic_damping_)
        ? spin_pairs * n_lmo_pairs * sizeof(JacobiSecant) / sizeof(double) : 0;
    const size_t history = checked_add_size(diis_memory_words(diis_size, max_vecs), secants);
    const size_t limit = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t common = df + pno + eri + amplitudes + completion + brueckner_memory_doubles_;

    // Stability follows the final inner solve. Account for the retained Krylov
    // basis, three working rows per occupied, small eigensolve and RO spin terms.
    size_t stability = 0;
    if (brueckner_orbs_) {
        const size_t k = std::min(singles, brueckner_krylov_limit);
        stability = checked_add_size(checked_mul_size(k + 3, singles), 3 * k * k);
        if (nalpha_ > nbeta_) {
            const int ndocc = nbeta_ - nfrzc();
            for (const auto& [i, j] : ij_to_i_j_)
                if (i < ndocc && j < ndocc) stability += n_pno_[i_j_to_ij_[j][j]];
            for (int w = ndocc; w < naocc; ++w)
                stability += checked_mul_size(ndocc, n_pno_[i_j_to_ij_[w][w]]);
        }
        // Per worker, a PAO overlap, its half transform and both diagonal projections.
        stability = checked_add_size(stability, checked_mul_size(4 * nthreads, checked_mul_size(max_pair_paos, max_pair_paos)));
    }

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
        const size_t stored = density_words + (write_ia ? 0 : qov) + (write_ab ? 0 : qvv);
        // QIA_PNO loads first. Its unpacked matrices survive the QAB_PNO read.
        size_t read_buffer = write_ia ? 2 * max_qov : 0;
        if (write_ab) read_buffer = std::max(read_buffer, write_ia ? max_qov_vv : 2 * max_qvv);
        const size_t cached = overlaps + (direct ? 0 : general_overlaps);
        const size_t scratch = nthreads * (read_buffer + (direct ? std::max(contraction, semidirect) : contraction));
        // Higher ranks supply their own projected singles, residuals and DIIS.
        const size_t baseline = common + stored + cached + dressed + fock;
        const size_t workspace = std::max(fock_temp + (ro ? 0 : n_lmo_pairs), residual_temp) + scratch;
        const size_t integral_peak = common + stored + metric + nthreads * eri_buffer;
        const size_t overlap_peak = common + stored + cached + nthreads * overlap_buffer;
        // With full triples, Lambda is solved only after CCSDT has converged.
        const size_t iteration_peak = checked_add_size(baseline + iteration + workspace +
                                                       (is_post_ccsd_t() ? 0 : ro_lambda), history);
        const size_t peak = std::max({integral_peak, overlap_peak, iteration_peak, checked_add_size(baseline, stability)});
        if (peak >= ccsd_peak_memory_doubles_) continue;
        low_memory_overlap_ = direct;
        write_qia_pno_ = write_ia;
        write_qab_pno_ = write_ab;
        overlap = cached;
        reload = read_buffer;
        build = integral_peak;
        project = overlap_peak;
        solve = iteration_peak;
        // The RO spin amplitudes survive into the triples and quadruples stages.
        ccsd_baseline_memory_doubles_ = baseline + (ro ? 2 * singles + 3 * (doubles + weak_extra) : 0);
        ro_lambda_workspace_doubles_ = ro_lambda;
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
    if (diagonal) {
        outfile->Printf("    Eqs. 98-101 diagonal Coulomb domains: %zu\n", domains);
        print_memory_line("Sparse diagonal DF, metrics and workspace", density_words);
    }
    print_memory_line("Integral build only / metric cache and workspace", metric + nthreads * eri_buffer);
    print_memory_line("Overlap build only / transformation workspace", nthreads * overlap_buffer);
    print_memory_line("Stored PNO overlaps (Eq. 65)", overlap);
    print_memory_line("Iterations / dressed DF and Fock (Eqs. 91-101)", dressed + fock);
    print_memory_line("Iterations / amplitudes, projections and residuals", iteration);
    if (ro_lambda && !is_post_ccsd_t()) print_memory_line("RO Lambda / additional storage bound", ro_lambda);
    const size_t snapshots = max_vecs < 2 ? 0 : checked_mul_size(2 * size_t(max_vecs), diis_size);
    print_memory_line("Iterations / DIIS history (maximum)", snapshots);
    print_memory_line("Iterations / ComputeGraph DIIS solve scratch", history - snapshots - secants);
    if (secants) print_memory_line("Iterations / dynamic damping", secants);
    print_memory_line("Iterations / Fock or residual workspace", ccsd_iteration_workspace_doubles_);
    print_memory_line("  Disk read buffers included in contractions", nthreads * reload);
    if (brueckner_memory_doubles_) print_memory_line("Outer Brueckner rotations and DIIS", brueckner_memory_doubles_);
    outfile->Printf("\n    Peaks include only the workspace needed at each stage.\n");
    if (stability) print_memory_line("Projected Brueckner stability workspace", stability);
    print_memory_line("Integral build peak", build);
    print_memory_line("Overlap build peak", project);
    print_memory_line("CCSD iteration peak", solve);
    print_memory_line("Estimated peak", ccsd_peak_memory_doubles_);
    print_memory_line("Available memory", memory_ / sizeof(double));
    outfile->Printf("\n    S(ij,kl) = %-11s  (Q|ma) = %-4s  (Q|ab) = %s\n\n",
                    low_memory_overlap_ ? "semi-direct" : "in-core", write_qia_pno_ ? "disk" : "RAM",
                    write_qab_pno_ ? "disk" : "RAM");
    if (ccsd_peak_memory_doubles_ > limit) {
        if (toggle_memory_ || is_post_ccsd_t()) throw PSIEXCEPTION("DLPNO-CCSD requires more than 90% of available memory.");
        outfile->Printf("    Warning: estimate exceeds 90%% of available memory. Keeping requested storage modes.\n\n");
    }
}

double DLPNOCCSD::compute_mp2_singles_energy(int i, const Tensor<double, 2>& X_virtual,
                                             const Tensor<double, 1>& epsilon_virtual) const {
    // Manuscript Eq. 20. At a non-Brillouin reference, the first-order singles amplitudes are
    // t_i^a = F_ia / (F_ii - epsilon_a). Their contribution is therefore
    // 2 sum_a |F_ia|^2 / (F_ii - epsilon_a) for a closed shell. X_virtual maps
    // the PAOs of diagonal pair ii into the orthonormal virtual subspace in
    // which epsilon_virtual is diagonal.
    const int ii = i_j_to_ij_[i][i];
    const auto Fia_pao = subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>{i}, lmopair_to_paos_[ii]);
    const auto Fia = tensor_gemm<false, false>(Fia_pao, X_virtual);

    double energy = 0.0;
    for (size_t a = 0; a < Fia.dim(1); ++a) {
        const double denominator = F_lmo_(i, i) - epsilon_virtual(a);
        if (std::fabs(denominator) > 1.0e-12) {
            const double fia = Fia(0, a);
            energy += 2.0 * fia * fia / denominator;
        }
    }
    return energy;
}

// Form X^T (i_qa^T j_qa) X in the lower-cost order for both spin cases.
static Tensor<double, 2> pair_exchange(const Tensor<double, 2>& i_qa, const Tensor<double, 2>& j_qa,
                                       const Tensor<double, 2>& X_pao_ij) {
    const size_t npao = X_pao_ij.dim(0), naux = i_qa.dim(0), nvir = X_pao_ij.dim(1);
    if (naux * nvir * (2 * npao + nvir) < npao * (naux * npao + npao * nvir + nvir * nvir)) {
        return tensor_gemm<true, false>(tensor_gemm<false, false>(i_qa, X_pao_ij),
                                        tensor_gemm<false, false>(j_qa, X_pao_ij), "K_pao");
    }
    return tensor_project(X_pao_ij, tensor_gemm<true, false>(i_qa, j_qa), true, "K_pao");
}

// Only the selected rows and columns enter the pair energy test (Jiang Eq. 61).
// Delta E_ij(a) = K_ij^{aa} Tt_ij^{aa} + sum_{b in a_curr} (K_ij^{ab} Tt_ij^{ab} + K_ij^{ba} Tt_ij^{ba})
static double pno_energy_increment(int a, const std::vector<int>& a_curr, const Tensor<double, 2>& X_pno_ij,
                                   const Tensor<double, 2>& K_ij, const Tensor<double, 2>& Tt_ij,
                                   Tensor<double, 2>& K_pno, Tensor<double, 2>& Tt_pno) {
    if (K_pno.size() == 0 || static_cast<size_t>(a) >= K_pno.dim(1)) {
        const size_t end = std::min<size_t>(X_pno_ij.dim(1), std::max<size_t>(16, 2 * static_cast<size_t>(a + 1)));
        const auto X_pno = tensor_subcols(X_pno_ij, end, "X_pno_inc");
        K_pno = tensor_project(X_pno, K_ij, true, "K_pno_inc");
        Tt_pno = tensor_project(X_pno, Tt_ij, true, "Tt_pno_inc");
    }
    double de_pno = K_pno(a, a) * Tt_pno(a, a);
    for (const int b : a_curr)
        de_pno += K_pno(a, b) * Tt_pno(a, b) + K_pno(b, a) * Tt_pno(b, a);
    return de_pno;
}

// Preserve an explicit choice of an alternative adaptive metric. The
// DELTA_PNO metric remains an alias for enriched occupation selection.
// Alternative amplitude and residual metrics have their own density definitions.
static bool diagonal_pair_density_enabled(Options& options) {
    if (!options.get_bool("DLPNO_DIAGONAL_PAIR_DENSITY")) return false;
    const auto metric = options.get_str("DLPNO_PNO_METRIC");
    if (metric == "OCCUPATION" || metric == "DELTA_PNO") return true;
    if (options["DLPNO_DIAGONAL_PAIR_DENSITY"].has_changed())
        throw PSIEXCEPTION("Diagonal pair density requires OCCUPATION or DELTA_PNO.");
    return false;
}

static bool delta_pno_enabled(Options& options) {
    const auto metric = options.get_str("DLPNO_PNO_METRIC");
    return metric == "DELTA_PNO" || (options.get_bool("DLPNO_DELTA_PNO") &&
                                    (metric == "OCCUPATION" || options["DLPNO_DELTA_PNO"].has_changed()));
}

// Use the same unscaled tail budget in both spaces. An explicit value
// overrides the tier even when it equals the registered option default.
static double delta_pno_cutoff(Options& options) {
    if (!options["T_CUT_DELTA_PNO"].has_changed()) {
        const auto tier = options.get_str("PNO_CONVERGENCE");
        if (tier == "LOOSE" || tier == "NORMAL") return 3.33e-5;
        if (tier == "TIGHT") return 1.0e-5;
    }
    return options.get_double("T_CUT_DELTA_PNO");
}

// Pair lists can shrink or reorder independently at the MP2 and CC stages.
// Remap by matched LMO labels before parallel selection, with one writer
// per unordered pair. Discard absent pairs and discontinuous frames.
void DLPNOCCSD::transport_pair_ranks(std::vector<BruecknerPairRanks>& ranks) {
    if (!track_brueckner_ranks_) return;
    std::vector<BruecknerPairRanks> current(ij_to_i_j_.size());
    if (brueckner_iter_ && !brueckner_localization_frame_discontinuous_) {
        for (const auto& pair : ranks) {
            if (pair.i < 0) continue;
            const int ij = i_j_to_ij_[pair.i][pair.j];
            if (ij >= 0) current[ij] = pair;
        }
    }
    for (size_t ij = 0; ij < current.size(); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        current[ij].i = i;
        current[ij].j = j;
        current[ij].baseline.raised = current[ij].delta.raised = current[ij].guard.raised = false;
    }
    constexpr size_t words = (sizeof(BruecknerPairRanks) + sizeof(double) - 1) / sizeof(double);
    brueckner_memory_doubles_ -= words * ranks.capacity();
    brueckner_memory_doubles_ = checked_add_size(brueckner_memory_doubles_, checked_mul_size(words, current.capacity()));
    ranks.swap(current);
}

// Both signed density differences and guard densities are ranked by
// decreasing magnitude. Never split a tied shell at the tail boundary.
static size_t response_rank(const std::vector<double>& weights, double budget, BruecknerPairRanks::Rank* history,
                            double& discarded) {
    size_t keep = weights.size();
    discarded = 0.0;
    while (keep && discarded + weights[keep - 1] <= budget) discarded += weights[--keep];
    const size_t requested = keep;
    if (history) {
        keep = history->retain(requested, weights.size());
        // Never carry an old rank into the numerical null space of a new response.
        const double tol = 64.0 * weights.size() * std::numeric_limits<double>::epsilon() * weights.front();
        while (keep > requested && weights[keep - 1] <= tol) --keep;
    }
    const double tie = std::sqrt(std::numeric_limits<double>::epsilon());
    while (keep && keep < weights.size() && weights[keep] > 0.0 &&
           weights[keep - 1] - weights[keep] <= tie * weights[keep - 1]) ++keep;
    if (keep != requested) discarded = std::accumulate(weights.begin() + keep, weights.end(), 0.0);
    return keep;
}

// Both selectors use the same signed density difference and response guard.
static void augment_delta_pnos(int i, int j, const Tensor<double, 2>& T, const Tensor<double, 2>& U,
                                const Tensor<double, 2>& dT_ij, double tau_delta, bool delta_pno_guard,
                                Tensor<double, 2>& X_pno_ij, int& nvir_ij_final, double& tail,
                                const Tensor<double, 2>& density, double& trace, BruecknerPairRanks* ranks) {
    const size_t nvir_ij = T.dim(0);
    // Experimental Delta-PNO augmentation (Jiang & Gyori, Delta-PNOs, Secs. 2--4):
    // Exact spin-adapted RHF pair-density difference:
    //   T = T_0 + dT,  U = U_0 + dU,  dU = 2 dT - dT^T,
    //   Delta D_RHF = c_ij [ (U dT^T + dU T^T - dU dT^T) + (U^T dT + dU^T T - dU^T dT) ]
    //               = c_ij [ (U_0 dT^T + dU T_0^T + dU dT^T) + (U_0^T dT + dU^T T_0 + dU^T dT) ],
    // where c_ij = 1/2 (i == j) or 1 (i != j). Select signed eigenvectors by |lambda_a|
    // under an absolute nuclear-norm tail budget, optionally guarded by M(dT), and
    // augment the retained orthonormal baseline subspace via two-pass Modified Gram-Schmidt.
    const auto dU_ij = spin_adapt_pair(dT_ij, "dU_ij");

    Tensor<double, 2> Delta_D("Delta_D_RHF", nvir_ij, nvir_ij);
    cg::gemm<false, true>(1.0, U, dT_ij, 0.0, &Delta_D);
    cg::gemm<false, true>(1.0, dU_ij, T, 1.0, &Delta_D);
    cg::gemm<false, true>(1.0, dU_ij, dT_ij, 1.0, &Delta_D);
    cg::gemm<true, false>(1.0, U, dT_ij, 1.0, &Delta_D);
    cg::gemm<true, false>(1.0, dU_ij, T, 1.0, &Delta_D);
    cg::gemm<true, false>(1.0, dU_ij, dT_ij, 1.0, &Delta_D);
    if (i == j) cg::scale(0.5, &Delta_D);
    // Symmetrize to eliminate floating-point asymmetry before eigendecomposition.
    const auto Delta_D_t = transpose_tensor(Delta_D, "Delta_D_t");
    cg::axpby(0.5, Delta_D_t, 0.5, &Delta_D);

    Tensor<double, 1> delta_evals;
    const auto V_delta = tensor_syev_descending(Delta_D, delta_evals);
    // Descending algebraic order means the largest remaining magnitude is at either end.
    std::vector<size_t> abs_order(nvir_ij);
    size_t first = 0, last = nvir_ij;
    for (auto& col : abs_order)
        col = std::fabs(delta_evals(first)) >= std::fabs(delta_evals(last - 1)) ? first++ : --last;

    std::vector<double> delta_weights(nvir_ij), guard_weights;
    for (size_t a = 0; a < nvir_ij; ++a) delta_weights[a] = std::abs(delta_evals(abs_order[a]));
    const size_t r_delta = response_rank(delta_weights, tau_delta, ranks ? &ranks->delta : nullptr, tail);

    Tensor<double, 2> V_guard;
    size_t r_guard = 0;
    if (delta_pno_guard) {
        auto M_dT = pair_density(dT_ij, dT_ij);
        Tensor<double, 1> guard_evals;
        V_guard = tensor_syev_descending(M_dT, guard_evals);
        guard_weights.resize(nvir_ij);
        for (size_t a = 0; a < nvir_ij; ++a) guard_weights[a] = std::abs(guard_evals(a));
        double disc_guard;
        r_guard = response_rank(guard_weights, tau_delta, ranks ? &ranks->guard : nullptr, disc_guard);
    }

    if (r_delta > 0 || r_guard > 0) {
        const size_t baseline_rank = static_cast<size_t>(nvir_ij_final);
        Tensor<double, 2> X_aug("X_pno_delta_aug", nvir_ij, nvir_ij);
        for (size_t row = 0; row < nvir_ij; ++row) {
            for (size_t col = 0; col < baseline_rank; ++col) {
                X_aug(row, col) = X_pno_ij(row, col);
            }
        }
        size_t ncols = baseline_rank;
        std::vector<double> cand(nvir_ij);

        // NCCN has degenerate response vectors straddling the MGS dependence
        // test. LAPACK may rotate them arbitrarily. For a tied block V, resolve
        // its directions by the singular values of Y = (I - X X^T) V. Form
        // Y explicitly to avoid cancellation in I - V^T X X^T V near dependence.
        const double tie = std::sqrt(std::numeric_limits<double>::epsilon());
        Tensor<double, 2> resolved;
        size_t begin = 0, end = 0;
        for (size_t idx = 0; idx < r_delta + r_guard && ncols < nvir_ij; ++idx) {
            const bool delta = idx < r_delta;
            const auto& V_src = delta ? V_delta : V_guard;
            if (idx == end) {
                begin = idx;
                const auto& w = delta ? delta_weights : guard_weights;
                const size_t offset = delta ? 0 : r_delta;
                const size_t limit = delta ? r_delta : r_delta + r_guard;
                ++end;
                while (end < limit && std::abs(w[idx - offset] - w[end - offset]) <= tie * w[idx - offset]) ++end;
                if (end > begin + 1) {
                    Tensor<double, 2> Y("Projected response shell", nvir_ij, end - begin);
                    for (size_t a = begin; a < end; ++a) {
                        const size_t src = delta ? abs_order[a] : a - offset;
                        for (size_t row = 0; row < nvir_ij; ++row) Y(row, a - begin) = V_src(row, src);
                    }
                    const auto X = tensor_subcols(X_aug, ncols);
                    const auto S = tensor_gemm<true, false>(X, Y);
                    cg::gemm<false, false>(-1.0, X, S, 1.0, &Y);
                    Tensor<double, 1> norm2;
                    const auto U = tensor_syev_descending(tensor_gemm<true, false>(Y, Y), norm2);
                    resolved = tensor_gemm<false, false>(Y, U);
                }
            }
            const size_t src = delta ? abs_order[idx] : idx - r_delta;
            for (size_t row = 0; row < nvir_ij; ++row)
                cand[row] = end > begin + 1 ? resolved(row, idx - begin) : V_src(row, src);
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t col = 0; col < ncols; ++col) {
                    double proj = 0.0;
                    for (size_t row = 0; row < nvir_ij; ++row) proj += X_aug(row, col) * cand[row];
                    for (size_t row = 0; row < nvir_ij; ++row) cand[row] -= proj * X_aug(row, col);
                }
            }
            double norm2 = 0.0;
            for (size_t row = 0; row < nvir_ij; ++row) norm2 += cand[row] * cand[row];
            if (norm2 > 1.0e-12) {
                const double inv_norm = 1.0 / std::sqrt(norm2);
                for (size_t row = 0; row < nvir_ij; ++row) X_aug(row, ncols) = cand[row] * inv_norm;
                ++ncols;
            }
        }

        const int added = static_cast<int>(ncols - baseline_rank);
        if (added > 0) {
            X_pno_ij = tensor_subcols(X_aug, ncols, "X_pno_delta_trunc");
            nvir_ij_final = static_cast<int>(ncols);
            trace = cg::dot(X_pno_ij, tensor_gemm<false, false>(density, X_pno_ij));
        }
    }
}

// Kevin Kong, DLPNO points to discuss II, Eq. (1). Snapshot X_ii D_ii X_ii^T
// in the diagonal PAOs before any parent is rotated. Only the selector sees
// the extra density. Neither the amplitudes nor the energy gain another term.
static Tensor<double, 2> diagonal_density_pao(const Tensor<double, 2>& X, const Tensor<double, 2>& T,
                                               const Tensor<double, 2>& U, const Tensor<double, 2>* semi) {
    Tensor<double, 2> density("D_ii", T.dim(0), T.dim(0));
    cg::gemm<false, true>(0.5, U, T, 0.0, &density);
    cg::gemm<true, false>(0.5, U, T, 1.0, &density);
    if (semi && semi->size()) cg::gemm<false, true>(1.0, *semi, *semi, 1.0, &density);
    return tensor_project(X, density);
}

void DLPNOCCSD::add_diagonal_density(int ij, const Tensor<double, 2>& X,
                                     const std::vector<Tensor<double, 2>>& diagonal, Tensor<double, 2>& density) {
    const auto [i, j] = ij_to_i_j_[ij];
    if (i == j || diagonal.empty()) return;
    double weight = 0.0;
    for (size_t a = 0; a < density.dim(0); ++a) weight += density(a, a);
    for (int k : {i, j}) {
        const int kk = i_j_to_ij_[k][k];
        const auto S = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[kk]);
        const auto A = tensor_gemm<true, false>(X, S);
        const auto AD = tensor_gemm<false, false>(A, diagonal[k]);
        cg::gemm<false, true>(weight, AD, A, 1.0, &density);
    }
}

int DLPNOCCSD::select_mp2_pnos(int ij, const Tensor<double, 2>& X_pao_ij, const Tensor<double, 1>& e_pao_ij,
                        const Tensor<double, 2>& K_pao_ij, const Tensor<double, 2>& T_pao_ij,
                        const Tensor<double, 2>& Tt_pao_ij, double e_ij_initial, double e_ij_singles_initial,
                        double& singles_loss, MP2Parent* parent) {
    const auto [i, j] = ij_to_i_j_[ij];
    const int ji = ij_to_ji_[ij];
    const size_t nvir_ij = T_pao_ij.dim(0);
    const int nsomo_ij = T_iajS_.empty() || i >= nbeta_ - nfrzc() ? 0 : nalpha_ - nbeta_;
    const double e_ij_doubles_initial = i == j ? cg::dot(K_pao_ij, Tt_pao_ij) : e_ij_initial;
    const int MIN_PNOS = options_.get_int("MIN_PNOS");

    //                                           //
    // ==> Canonical PAOs  to Canonical PNOs <== //
    //                                           //

    // PNOs defined in (DOI: 10.1063/1.3086717), EQ 17 through EQ 24

    // Construct pair density from amplitudes
    auto D_ij = pair_density(Tt_pao_ij, T_pao_ij);
    if (i == j) cg::scale(0.5, &D_ij);
    if (nsomo_ij) cg::einsum("ab <- ap ; bp", 1.0, &D_ij, 1.0, T_iajS_[ij], T_iajS_[ij]);

    if (parent) add_diagonal_density(ij, X_pao_ij, parent->diagonal, D_ij);

    // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
    Tensor<double, 1> pno_occ;
    auto X_pno_ij = tensor_syev_descending(D_ij, pno_occ);

    double t_cut_scale = 1.0;
    if (i == j) t_cut_scale *= T_CUT_PNO_DIAG_SCALE_;
    if (i < ncore_ || j < ncore_) t_cut_scale *= T_CUT_PNO_CORE_SCALE_;

    double occ_total = 0.0;
    for (size_t a = 0; a < nvir_ij; ++a) {
        occ_total += pno_occ(a);
    }

    double e_pno = 0.0;
    double occ_pno = 0.0;

    int nvir_ij_final = 0;
    std::vector<int> a_curr;
    Tensor<double, 2> K_pno_init, Tt_pno_init;

    for (size_t a = 0; a < nvir_ij; ++a) {
        if (fabs(pno_occ(a)) >= t_cut_scale * T_CUT_PNO_MP2_ || occ_pno / occ_total < T_CUT_TRACE_MP2_ ||
                std::fabs(e_pno) < T_CUT_ENERGY_MP2_ * std::fabs(e_ij_doubles_initial) ||
                static_cast<int>(a) < MIN_PNOS) {
            // The next decision must use the energy of the entire retained prefix, including a.
            e_pno += pno_energy_increment(a, a_curr, X_pno_ij, K_pao_ij, Tt_pao_ij, K_pno_init, Tt_pno_init);

            // Trace criteria
            occ_pno += pno_occ(a);

            // Add PNO to list
            a_curr.push_back(a);
            nvir_ij_final++;
        }
    }

    // Make sure there is at least one PNO per pair :)
    nvir_ij_final = std::max(1, nvir_ij_final);

    auto* ranks = track_brueckner_ranks_ ? &brueckner_mp2_ranks_[ij] : nullptr;
    if (ranks) {
        const int keep = ranks->baseline.retain(nvir_ij_final, nvir_ij);
        while (nvir_ij_final < keep) occ_pno += pno_occ(nvir_ij_final++);
    }

    // This transformation gives orbitals that are orthonormal but not canonical
    Tensor<double, 2> F_pao_ij("F_pao_diag", nvir_ij, nvir_ij);
    F_pao_ij.zero();
    for (size_t a = 0; a < nvir_ij; ++a) F_pao_ij(a, a) = e_pao_ij(a);
    X_pno_ij = truncate_pair_density(X_pno_ij, pno_occ, F_pao_ij, nvir_ij_final);

    // Only baseline columns are eigenvectors of D. Report their cutoff and the augmented trace.
    const int baseline = nvir_ij_final;
    if (parent && !parent->links.rows.empty() && baseline < static_cast<int>(nvir_ij)) {
        // One simultaneous Jacobi step of Pinski Eq. (13) in the untruncated parent.
        // Visit existing kj and ik only. The reverse pair has the same frame and T_ji = T_ij^T.
        Tensor<double, 2> dT("Occupied Fock response", nvir_ij, nvir_ij);
        dT.zero();
        bool coupled = false;
        const auto& row = parent->links.rows[ij];
        PairProjectionRow projection;
        const bool blocked = parent->projections.empty();
        for (size_t edge = 0; edge < row.size(); ++edge) {
            const auto [k, mn, left, block] = row[edge];
            if (blocked && edge == projection.end) project_lmp2_block(ij, X_pao_ij, row, projection);
            const bool use_i = (left || i == j) && std::fabs(F_lmo_(i, k)) > parent->cutoff;
            const bool use_j = (!left || i == j) && std::fabs(F_lmo_(k, j)) > parent->cutoff;
            if (!use_i && !use_j) continue;

            // Pass the block to the reciprocal target only if budget permits.
            // A simultaneous second visitor computes its own block. No worker
            // waits for another contraction or holds a lock during Tensor I/O.
            std::unique_ptr<Tensor<double, 2>> overlap;
            bool publish = false;
            if (!parent->projections.empty()) {
                std::lock_guard<std::mutex> lock(parent->projection_mutex);
                auto& slot = parent->projections[block];
                publish = !slot.pending;
                slot.pending = publish;
                overlap = std::move(slot.overlap);
                if (overlap) parent->free_words += overlap->size();
            }
            const bool disk = !parent->store.path.empty();
            Tensor<double, 2> local_T;
            if (disk) parent->store.read("T" + std::to_string(mn), local_T);
            const auto& T = disk ? local_T : parent->amplitudes[mn];
            if (!overlap) {
                const auto& frame = parent->orbitals[mn].first;
                Tensor<double, 2> local_X;
                if (!frame) parent->store.read("X" + std::to_string(mn), local_X);
                const auto& X = frame ? *frame : local_X;
                if (blocked) {
                    overlap = std::make_unique<Tensor<double, 2>>(finish_lmp2_projection(projection, mn, X));
                } else {
                    // Reciprocal cache entries always have the lower pair index on the left.
                    const int lo = std::min(ij, mn), hi = std::max(ij, mn);
                    const auto S_uv = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[lo], lmopair_to_paos_[hi]);
                    overlap = std::make_unique<Tensor<double, 2>>(
                        tensor_overlap(ij < mn ? X_pao_ij : X, S_uv, ij < mn ? X : X_pao_ij));
                }
            }
            const bool transpose = !blocked && ij > mn;
            if (use_i) add_pair_projection(*overlap, T, F_lmo_(i, k), transpose, k > j, dT);
            if (use_j) add_pair_projection(*overlap, T, F_lmo_(k, j), transpose, i > k, dT);
            coupled = true;
            if (publish) {
                std::lock_guard<std::mutex> lock(parent->projection_mutex);
                auto& slot = parent->projections[block];
                if (slot.pending && overlap->size() <= parent->free_words) {
                    parent->free_words -= overlap->size();
                    slot.overlap = std::move(overlap);
                }
            }
        }
        if (coupled) {
            const double f_occ = F_lmo_(i, i) + F_lmo_(j, j);
            for (size_t a = 0; a < nvir_ij; ++a)
                for (size_t b = 0; b < nvir_ij; ++b)
                    dT(a, b) /= f_occ - e_pao_ij(a) - e_pao_ij(b);
            double tail = 0.0;
            augment_delta_pnos(i, j, T_pao_ij, Tt_pao_ij, dT, t_cut_scale * parent->budget,
                               parent->guard, X_pno_ij, nvir_ij_final, tail, D_ij, occ_pno, ranks);
        }
    }

    auto [pno_canon, e_pno_ij] = canonicalizer_tensor(X_pno_ij, F_pao_ij);

    // This transformation gives orbitals that are orthonormal and canonical
    X_pno_ij = tensor_gemm<false, false>(X_pno_ij, pno_canon, "X_pno_can");

    if (nsomo_ij) T_iajS_[ij] = tensor_gemm<true, false>(X_pno_ij, T_iajS_[ij], "T_iajS");
    auto K_pno_ij = tensor_project(X_pno_ij, K_pao_ij, true, "K_pno_ij");
    auto T_pno_ij = tensor_project(X_pno_ij, T_pao_ij, true, "T_pno_ij");
    auto Tt_pno_ij = tensor_project(X_pno_ij, Tt_pao_ij, true, "Tt_pno_ij");

    X_pno_ij = tensor_gemm<false, false>(X_pao_ij, X_pno_ij, "X_pno");

    // MP2 energy after PNO truncation. The singles term is recomputed
    // in the canonical retained PNO subspace, following the same
    // semicanonical treatment used by the ROHF implementation.
    const double e_ij_doubles_trunc = cg::dot(K_pno_ij, Tt_pno_ij);
    const double e_ij_singles_trunc =
        (i == j) ? compute_mp2_singles_energy(i, X_pno_ij, e_pno_ij) : 0.0;
    const double e_ij_trunc = e_ij_doubles_trunc + e_ij_singles_trunc;

    // Manuscript Eq. 20: the lost F_ia energy contributes to the PNO
    // truncation correction only for diagonal pairs.
    const double de_pno_ij = e_ij_initial - e_ij_trunc;
    singles_loss = e_ij_singles_initial - e_ij_singles_trunc;

    // Set values for relevant PNO-related quantities
    K_iajb_[ij] = std::move(K_pno_ij);
    T_iajb_[ij] = std::move(T_pno_ij);
    X_pno_[ij] = std::move(X_pno_ij);
    e_pno_[ij] = std::move(e_pno_ij);
    n_pno_[ij] = nvir_ij_final;
    occ_pno_[ij] = pno_occ(baseline - 1);
    trace_pno_[ij] = occ_pno / occ_total;
    e_ratio_pno_[ij] =
        std::fabs(e_ij_initial) > 1.0e-16 ? e_ij_trunc / e_ij_initial : 1.0;
    de_pno_[ij] = de_pno_ij;

    // account for symmetry
    if (i < j) {
        K_iajb_[ji] = transpose_tensor(K_iajb_[ij], "K_iajb");
        T_iajb_[ji] = transpose_tensor(T_iajb_[ij], "T_iajb");
        // The spatial frame is owned by ij until CC space selection.
        e_pno_[ji] = e_pno_[ij];
        n_pno_[ji] = n_pno_[ij];
        occ_pno_[ji] = occ_pno_[ij];
        trace_pno_[ji] = trace_pno_[ij];
        e_ratio_pno_[ji] = e_ratio_pno_[ij];
        de_pno_[ji] = de_pno_ij;
    }
    return nvir_ij_final - baseline;
}

template<bool crude> std::vector<double> DLPNOCCSD::compute_pair_energies() {
    /*
        If crude, runs semicanonical (non-iterative) MP2
        If non-crude, computes PNOs (through PNO transform), runs full iterative LMP2
    */

    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();

    std::vector<double> e_ijs(n_lmo_pairs);
    std::vector<double> de_pno_singles(n_lmo_pairs, 0.0);

    if constexpr (crude) {
        outfile->Printf("\n  ==> Semi-Canonical MP2 Pair Prescreening <==\n\n");
    }

    if constexpr (!crude) {
        outfile->Printf("\n  ==> Forming Pair Natural Orbitals (for LMP2) <==\n");

        transport_pair_ranks(brueckner_mp2_ranks_);
        K_iajb_.clear();
        T_iajb_.clear();
        Tt_iajb_.clear();
        X_pno_.clear();
        e_pno_.clear();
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

    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = T_iajS_.empty() ? 0 : nalpha_ - nbeta_;
    size_t cache_words = memory_ / (50 * sizeof(double));
    auto canonical_pao_ij = pair_pao_cache(cache_words);

    const bool use_delta = !crude && T_CUT_PNO_MP2_ > 0.0 &&
                           delta_pno_enabled(options_) && options_.get_bool("DLPNO_DELTA_PNO_TWO_STAGE");
    const bool enrich = !crude && diagonal_pair_density_enabled(options_);
    MP2Parent parent{canonical_pao_ij};
    const size_t available = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t workers = Process::environment.get_n_threads();
    size_t parent_words = 0, selection_words = 0, upper = 0;
    bool disk = false;
    if (enrich) parent.diagonal.resize(i_j_to_ij_.size());
    if (use_delta || enrich) {
        parent.budget = delta_pno_cutoff(options_);
        parent.guard = options_.get_bool("DLPNO_DELTA_PNO_GUARD");
        parent.cutoff = options_.get_double("F_CUT");
        if (use_delta) parent.links = lmp2_neighbors();
        // Count a shared canonical frame once. Its actual rank is known.
        // Unique frames have only a raw PAO bound until the first pass.
        size_t shared = memory_ / (50 * sizeof(double)) - cache_words;
        shared = checked_add_size(shared, checked_mul_size(parent.links.rows.capacity(),
                                                        sizeof(std::vector<LMP2Coupling>)) / sizeof(double));
        size_t max_square = 0;
        for (const auto& row : parent.links.rows)
            shared = checked_add_size(shared, checked_mul_size(row.capacity(), sizeof(LMP2Coupling)) / sizeof(double));
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i > j) continue;
            const size_t p = lmopair_to_paos_[ij].size();
            const auto& X = canonical_pao_ij[ij].first;
            const size_t rank = X ? X->dim(1) : p;
            const size_t pp = checked_mul_size(p, p);
            max_square = std::max(max_square, pp);
            if (enrich && i == j) shared = checked_add_size(shared, pp);
            upper = checked_add_size(upper, checked_mul_size(2, checked_mul_size(rank, rank)));
            if (!X) upper = checked_add_size(upper, checked_add_size(pp, p));
        }
        // Include target and source Tensor I/O buffers in the disk working set.
        size_t scratch = checked_mul_size(enrich ? 24 : 21, max_square);
        const size_t base = checked_add_size(df_memory(), shared);
        const size_t ram = checked_add_size(checked_add_size(base, upper), checked_mul_size(workers, scratch));
        disk = options_.get_bool("WRITE_MP2_PARENT") || ram > available;
        if (disk) scratch = checked_add_size(scratch, checked_mul_size(6, max_square));
        selection_words = checked_add_size(base, checked_mul_size(workers, scratch));
        if (!disk) selection_words = checked_add_size(selection_words, upper);
        print_memory_line("Delta-PNO MP2 parent (upper bound)", checked_add_size(shared, upper));
        print_memory_line("Delta-PNO selection scratch per worker (estimate)", scratch);
        if (selection_words > available) {
            if (toggle_memory_ || is_post_ccsd_t())
                throw PSIEXCEPTION("Delta-PNO working set exceeds available memory even with streamed parents.");
            outfile->Printf("    Warning: Delta-PNO working set exceeds 90%% of available memory.\n");
        }
        size_t headroom = selection_words < available ? available - selection_words : 0;
        cache_words = std::min(cache_words, headroom);
        selection_words += cache_words;
        headroom -= cache_words;
        const size_t quota = std::min(headroom / 4, static_cast<size_t>(memory_ / (50 * sizeof(double))));
        const size_t slots = checked_mul_size(parent.links.count, sizeof(MP2Parent::Projection) +
                                               sizeof(Tensor<double, 2>)) / sizeof(double);
        // For large or streamed domains reuse the half transform within a row.
        // Small resident parents may instead share the full reciprocal projection.
        size_t cache_bound = slots;
        for (size_t ij = 0; ij < parent.links.rows.size() && cache_bound < quota; ++ij) {
            for (const auto& link : parent.links.rows[ij]) {
                if (static_cast<size_t>(link.source) > ij)
                    cache_bound = checked_add_size(cache_bound, checked_mul_size(lmopair_to_paos_[ij].size(),
                                                                               lmopair_to_paos_[link.source].size()));
            }
        }
        if (use_delta && !disk && !options_.get_bool("LOW_MEMORY_OVERLAP") && cache_bound <= quota) {
            parent.projections.resize(parent.links.count);
            parent.free_words = cache_bound - slots;
            selection_words += cache_bound;
            print_memory_line("Delta-PNO reciprocal overlap cache (limit)", cache_bound);
        } else if (use_delta) {
            outfile->Printf("    Delta-PNO MP2 overlaps: blocked half transforms\n");
        }
        if (disk)
            parent.store.open_write(dlpno_etn_scratch_path("mp2_parent", PSIF_DLPNO_QIA_PNO, this));
        else
            parent.amplitudes.resize(n_lmo_pairs);
    }

    // Step 1: compute SC-LMP2 pair energies
    const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    size_t fallbacks = 0;
    const auto factors = pair_metric_factors(metric_mode, cache_words, fallbacks);
    if (fallbacks) outfile->Printf("    Repeated metric domains requiring LU fallback: %zu\n", fallbacks);
    std::vector<std::string> solve_errors(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : parent_words)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        //                                                   //
        // ==> Assemble (ia|jb) for pair ij in PAO basis <== //
        //                                                   //

        // number of PAOs in the pair domain (before removing linear dependencies)
        const int npao_ij = lmopair_to_paos_[ij].size();

        // number of auxiliary basis in the domain
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        // i <= j. A beta hole is required for a semi-internal excitation into a SOMO S.
        const int nsomo_ij = i < nbocc ? nsomo : 0;
        Tensor<double, 2> i_qa("i_qa", naux_ij, npao_ij + nsomo_ij);
        Tensor<double, 2> j_qa("j_qa", naux_ij, npao_ij + nsomo_ij);

        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            int q = lmopair_to_ribfs_[ij][q_ij];
            int centerq = ribasis_->function_to_center(q);
            const auto& lmo = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(i_qa, q_ij, qia_[q], lmo[i], lmopair_to_paos_[ij], pao);
            gather_df_row(j_qa, q_ij, qia_[q], lmo[j], lmopair_to_paos_[ij], pao);
            // Include (iS|Q) in the same metric solve as (ia|Q).
            for (int S = 0; S < nsomo_ij; ++S) {
                const int s = lmo[nbocc + S];
                i_qa(q_ij, npao_ij + S) = s < 0 ? 0.0 : qij_[q](lmo[i], s);
                j_qa(q_ij, npao_ij + S) = s < 0 ? 0.0 : qij_[q](lmo[j], s);
            }
        }

        std::string err;
        if (solve_pair_metric(ij, i_qa, metric_mode, factors, err) != 0) {
            solve_errors[ij] = "DLPNOCCSD::compute_pair_energies failed for pair (" + std::to_string(i) + "," +
                               std::to_string(j) + ") [ij=" + std::to_string(ij) + "]: " + err;
            continue;
        }

        // ==> Canonicalize PAOs of pair ij <== //
        std::pair<Tensor<double, 2>, Tensor<double, 1>> local_pao_ij;
        if (!canonical_pao_ij[ij].first) {
            try {
                local_pao_ij = canonical_paos_tensor(lmopair_to_paos_[ij], F_pao_);
            } catch (const std::exception& e) {
                solve_errors[ij] = "Canonical PAOs for pair " + std::to_string(ij) + " (size " +
                                   std::to_string(lmopair_to_paos_[ij].size()) + "): " + e.what();
                continue;
            }
        }
        const Tensor<double, 2>& X_pao_ij =
            canonical_pao_ij[ij].first ? *canonical_pao_ij[ij].first : local_pao_ij.first;
        const Tensor<double, 1>& e_pao_ij =
            canonical_pao_ij[ij].second ? *canonical_pao_ij[ij].second : local_pao_ij.second;

        if (nsomo_ij) {
            const auto i_qS = tensor_col_block(i_qa, npao_ij, nsomo_ij);
            const auto j_qS = tensor_col_block(j_qa, npao_ij, nsomo_ij);
            i_qa = tensor_subcols(i_qa, npao_ij);
            j_qa = tensor_subcols(j_qa, npao_ij);

            // Local extension of the common SROMP2 selector described below (Krause and Werner,
            // JCTC 15, 987, 2019). Appending S after truncation cannot recover a discarded partner a.
            // D_semi = A A^T + B B^T + (A-B)(A-B)^T for distinct doubly occupied i,j.
            // A = (ia|jS)/Delta and B = (ja|iS)/Delta are the two alpha-beta orientations.
            // Delta = f_ii + f_jj - eps_a - f^beta_SS uses the common external orbital energies.
            // Only B survives for i == j or a singly occupied j. No MP2 energy is added here.
            const auto K_jaiS = tensor_gemm<true, false>(X_pao_ij, tensor_gemm<true, false>(j_qa, i_qS));
            const bool both = i != j && j < nbocc;
            const auto K_iajS = both ? tensor_gemm<true, false>(X_pao_ij, tensor_gemm<true, false>(i_qa, j_qS))
                                     : Tensor<double, 2>();
            auto& T_iajS = T_iajS_[ij];
            T_iajS = Tensor<double, 2>("T_iajS", X_pao_ij.dim(1), both ? 3 * nsomo_ij : nsomo_ij);
            for (size_t a = 0; a < X_pao_ij.dim(1); ++a) {
                for (int S = 0; S < nsomo_ij; ++S) {
                    const double denom = F_lmo_(i, i) + F_lmo_(j, j) - e_pao_ij(a) - F_lmo_b_(nbocc + S, nbocc + S);
                    if (std::abs(denom) < 1.e-14) {
                        solve_errors[ij] = "Singular semi-internal PNO denominator for pair (" + std::to_string(i) +
                                           "," + std::to_string(j) + ")";
                        break;
                    }
                    T_iajS(a, S) = K_jaiS(a, S) / denom;
                    if (both) {
                        T_iajS(a, nsomo_ij + S) = K_iajS(a, S) / denom;
                        T_iajS(a, 2 * nsomo_ij + S) = T_iajS(a, nsomo_ij + S) - T_iajS(a, S);
                    }
                }
            }
            if (!solve_errors[ij].empty()) continue;
        }
        auto K_pao_ij = pair_exchange(i_qa, j_qa, X_pao_ij);

        // number of PAOs in the domain after removing linear dependencies
        const size_t npao_can_ij = X_pao_ij.dim(1);
        Tensor<double, 2> T_pao_ij("T_pao_ij", npao_can_ij, npao_can_ij);
        for (size_t a = 0; a < npao_can_ij; ++a) {
            for (size_t b = 0; b < npao_can_ij; ++b) {
                T_pao_ij(a, b) = K_pao_ij(a, b) /
                                 (-e_pao_ij(b) + -e_pao_ij(a) + F_lmo_(i, i) + F_lmo_(j, j));
            }
        }

        // Compute semi-canonical MP2 pair energy using PAOs
        const size_t nvir_ij = K_pao_ij.dim(0);
        auto Tt_pao_ij = spin_adapt_pair(T_pao_ij, "Tt_pao_ij");

        // MP2 energy of this LMO pair before transformation to PNOs. For a
        // non-Brillouin reference, assign the F_ia term in manuscript Eq. 20
        // to diagonal pair ii; diagonal pairs are retained unconditionally.
        const double e_ij_doubles_initial = cg::dot(K_pao_ij, Tt_pao_ij);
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
                Tt_pao_ij = spin_adapt_pair(T_pao_ij, "Tt_pao_ij");
                e_ijs[ij] = e_ijs[ji] = cg::dot(K_pao_ij, Tt_pao_ij);
                de_sc_dipole_[ij] = de_sc_dipole_[ji] = e_ijs[ij] - e_ij_initial;
            }
        }

        if constexpr (!crude) {
            if (use_delta || enrich) {
                // Diagonal densities must be formed before moving the local frame.
                if (enrich && i == j)
                    parent.diagonal[i] = diagonal_density_pao(X_pao_ij, T_pao_ij, Tt_pao_ij,
                                                              nsomo_ij ? &T_iajS_[ij] : nullptr);
                parent_words += K_pao_ij.size() + T_pao_ij.size();
                if (!canonical_pao_ij[ij].first) parent_words += X_pao_ij.size() + e_pao_ij.size();
                if (disk) {
                    const auto id = std::to_string(ij);
                    if (!canonical_pao_ij[ij].first) {
                        parent.store.write("X" + id, X_pao_ij);
                        parent.store.write("e" + id, e_pao_ij);
                    }
                    parent.store.write("K" + id, K_pao_ij);
                    parent.store.write("T" + id, T_pao_ij);
                } else {
                    if (!canonical_pao_ij[ij].first) {
                        canonical_pao_ij[ij] = {std::make_shared<const Tensor<double, 2>>(std::move(local_pao_ij.first)),
                                                std::make_shared<const Tensor<double, 1>>(std::move(local_pao_ij.second))};
                    }
                    K_iajb_[ij] = std::move(K_pao_ij);
                    parent.amplitudes[ij] = std::move(T_pao_ij);
                }
                de_pno_singles[ij] = e_ij_singles_initial;
            } else {
                select_mp2_pnos(ij, X_pao_ij, e_pao_ij, K_pao_ij, T_pao_ij, Tt_pao_ij, e_ij_initial,
                                e_ij_singles_initial, de_pno_singles[ij], nullptr);
            }
        }
    } // end for (ij pairs)
    check_parallel_errors(solve_errors);

    if constexpr (!crude) {
        if (use_delta || enrich) {
            if (disk) parent.store.finish_writes_and_open_readers(workers);
            outfile->Printf("    MP2 parent records: %s, %.6f GiB (actual ranks)\n",
                            disk ? "Tensor I/O" : "RAM", parent_words * DOUBLES_TO_GIB);
            // Replace the unique-frame upper bound by the actual parent ranks.
            // During selection every target releases its K but retains both
            // ordered PNO outputs. Count these while the sources remain live.
            if (!disk) selection_words = checked_add_size(selection_words - upper, parent_words);
            std::atomic<size_t> live_words{selection_words};
            size_t peak_words = selection_words;
            const bool enforce = toggle_memory_ || is_post_ccsd_t();
            timer_on("Delta-PNO MP2 selection");
            prime_tensor_liveness_tokens(parent.amplitudes);
            prime_tensor_liveness_tokens(parent.diagonal);
            for (const auto& [X, eps] : canonical_pao_ij)
                if (X) (void)X->liveness_token();
            size_t added = 0;
            OmpFirstError error;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : added) reduction(max : peak_words)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                if (i > j || error.has_error()) continue;
                try {
                    const auto& [X, eps] = canonical_pao_ij[ij];
                    Tensor<double, 2> local_X, local_T, K;
                    Tensor<double, 1> local_eps;
                    if (disk) {
                        const auto id = std::to_string(ij);
                        if (!X) {
                            parent.store.read("X" + id, local_X);
                            parent.store.read("e" + id, local_eps);
                        }
                        parent.store.read("K" + id, K);
                        parent.store.read("T" + id, local_T);
                    } else {
                        K = std::move(K_iajb_[ij]);
                    }
                    const auto& T = disk ? local_T : parent.amplitudes[ij];
                    const double singles = de_pno_singles[ij];
                    const int extra = select_mp2_pnos(ij, X ? *X : local_X, eps ? *eps : local_eps, K, T,
                                                      spin_adapt_pair(T), e_ijs[ij], singles, de_pno_singles[ij], &parent);
                    const size_t copies = i == j ? 1 : 2;
                    added += copies * extra;
                    const size_t retained = X_pno_[ij].size() + copies * (2 * T_iajb_[ij].size() + e_pno_[ij].size());
                    const size_t released = disk ? 0 : K.size();
                    const size_t live = retained >= released
                        ? live_words.fetch_add(retained - released) + (retained - released)
                        : live_words.fetch_sub(released - retained) - (released - retained);
                    peak_words = std::max(peak_words, live);
                    if (enforce && live > available)
                        throw PSIEXCEPTION("MP2 parent plus retained PNOs exceeds available memory.");
                } catch (const std::exception& e) {
                    error.record("Delta-PNO MP2 pair " + std::to_string(ij), e);
                } catch (...) {
                    error.record_unknown("Delta-PNO MP2");
                }
            }
            timer_off("Delta-PNO MP2 selection");
            error.rethrow_if_failed();
            print_memory_line("Delta-PNO selection peak (estimate)", peak_words);
            if (use_delta) outfile->Printf("    Delta-PNO MP2 added %zu directions (ordered pairs, tau = %.4e)\n", added, parent.budget);
        }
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

std::vector<double> DLPNOCCSD::pno_lmp2_iterations(const std::vector<Tensor<double, 2>>& adjoint_source) {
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
    for (int ij = 0; ij < n_lmo_pairs; ++ij) rank[ij] = static_cast<int>(eps[ij].size());
    const char* label = adjoint ? "Lambda-PNO-LMP2" : "PNO-LMP2";
    outfile->Printf("\n  ==> %s Memory Estimate <== \n\n", label);

    const double F_CUT = options_.get_double("F_CUT");
    auto couplings = lmp2_neighbors();

    size_t pno_transform_memory = 0, amplitude_memory = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pno_transform_memory, amplitude_memory)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t npno_ij = rank[ij];
        amplitude_memory += npno_ij * npno_ij;
        pno_transform_memory += X[ij].size() + eps[ij].size();
        if (!T_iajS_.empty()) pno_transform_memory += T_iajS_[ij].size();
    }

    // PNO-LMP2 extrapolates all ordered pairs, before the strong-pair screen.
    const bool open_shell = options_.get_str("REFERENCE") != "RHF";
    if (schur_ && !adjoint) {
        for (auto& block : R2_screened_) block.clear();
        if (open_shell) build_screened_R2(true, true);
    }
    auto R_sc = schur_ && !adjoint ? screened_pair_residual() : std::vector<Tensor<double, 2>>{};
    size_t frozen = 0;
    for (const auto& R : R_sc) frozen += R.size();
    for (const auto& R : dR_sc_mp2_) frozen += R.size();
    for (const auto& R : R_sc_mp2_) frozen += R.size();
    for (const auto& spin : R2_screened_)
        for (const auto& R : spin) frozen += R.size();
    for (const auto& T : T_sc_uv_) frozen += T.size();
    for (const auto& X : X_dipole_) frozen += X.size();
    for (const auto& mu : mu_dipole_) frozen += mu.size();
    for (const auto& eps : eps_dipole_) frozen += eps.size();
    frozen += dipole_centers_.size();
    if (schur_) print_memory_line("Frozen dipole and SC-LMP2 pair data", frozen);
    const size_t df = df_memory();
    const size_t resident = checked_add_size(df + frozen + pno_transform_memory + brueckner_memory_doubles_,
                                             checked_mul_size(3, amplitude_memory));
    const size_t pno_overlap_memory = plan_lmp2_overlaps(couplings, X, resident);
    const size_t total_memory = checked_add_size(checked_add_size(resident, couplings.history), pno_overlap_memory);
    print_memory_line("LMO/PAO matrices, metric and occupied DF blocks", df);
    print_memory_line("PNO coefficients and orbital energies", pno_transform_memory);
    print_memory_line("Pair sources, amplitudes and residuals", 3 * amplitude_memory);
    print_memory_line("PNO overlaps", pno_overlap_memory);
    print_memory_line("DIIS history and solve", couplings.history);
    if (brueckner_memory_doubles_) print_memory_line("Outer Brueckner rotations and DIIS", brueckner_memory_doubles_);
    print_memory_line("Estimated iteration peak", total_memory);
    print_memory_line("Available memory", memory_ / sizeof(double));
    if (total_memory > 0.9 * memory_ / sizeof(double)) {
        if (toggle_memory_ || is_post_ccsd_t()) throw PSIEXCEPTION("PNO-LMP2 Algorithm requires more than 90% of available memory.");
        outfile->Printf("    Warning: estimate exceeds 90%% of available memory.\n");
    }

    // => Form PNO overlap integrals for preceding DLPNO-MP2 iterations

    compute_lmp2_overlaps(couplings, X);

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

    std::vector<Tensor<double, 2>> R_iajb(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = Tensor<double, 2>("Residual", rank[ij], rank[ij]);
        R_iajb[ij].zero();
    }

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, r_curr = 0.0;
    bool e_converged = false, r_converged = false;
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), adjoint ? "lambda_lmp2" : "ccsd_lmp2");
    register_lmp2_diis(diis, T, R_iajb);
    std::unique_ptr<DIISManager> disk;

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

        // Calculate residuals from current amplitudes
        OmpFirstError overlap_error;
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (i > j) continue;

            for (int a = 0; a < rank[ij]; ++a) {
                for (int b = 0; b < rank[ij]; ++b) {
                    R_iajb[ij](a, b) = source[ij](a, b) +
                                       (eps[ij](a) + eps[ij](b) - F_lmo_(i, i) - F_lmo_(j, j)) *
                                           T[ij](a, b);
                }
            }

            if (!R_sc.empty() && R_sc[ij].size() > 0) cg::axpy(1.0, R_sc[ij], &R_iajb[ij]);

            try {
                add_lmp2_couplings(ij, F_CUT, couplings, X, T, R_iajb[ij]);
            } catch (const std::exception& e) {
                overlap_error.record("LMP2 residual pair " + std::to_string(ij), e);
                continue;
            } catch (...) {
                overlap_error.record_unknown("LMP2 residual");
                continue;
            }

            R_iajb_rms[ij] = tensor_rms(R_iajb[ij]);

            if (i < j) {
                int ji = ij_to_ji_[ij];
                cg::permute("ba <- ab", 0.0, &R_iajb[ji], 1.0, R_iajb[ij]);
                R_iajb_rms[ji] = R_iajb_rms[ij];
            }
        }
        overlap_error.rethrow_if_failed();

        r_curr = R_iajb_rms.empty() ? 0.0 : *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
        if (!std::isfinite(r_curr)) throw PSIEXCEPTION("Nonfinite PNO-LMP2 residual.");

        // Use residuals to get next amplitudes via DenominatorFusion ComputeGraph
#pragma omp parallel
        {
        DlpnoPairUpdateGraph pair_upd_tpl;
#pragma omp for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const int r = rank[ij];
            const double occ_half = 0.5 * (F_lmo_(i, i) + F_lmo_(j, j));
            einsums::RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(r)});
            double min_e = std::numeric_limits<double>::max();
            for (int a = 0; a < r; ++a) {
                const double es = eps[ij](a) - occ_half;
                e_shift(a) = es;
                if (es < min_e) min_e = es;
            }
            if (2.0 * min_e > 1.0e-14) {
                pair_upd_tpl.run(R_iajb[ij], e_shift, T[ij]);
            } else {
                for (int a = 0; a < r; ++a) {
                    for (int b = 0; b < r; ++b) {
                        const double denom = (eps[ij](a) + eps[ij](b)) - (F_lmo_(i, i) + F_lmo_(j, j));
                        if (std::fabs(denom) > 1.0e-14) T[ij](a, b) -= R_iajb[ij](a, b) / denom;
                    }
                }
            }
        }
        }

        if (couplings.disk_diis)
            disk_diis_step(diis, disk, iteration);
        else
            diis.step();

        // evaluate convergence using current amplitudes and residuals
        e_prev = e_curr;
        e_curr = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            e_ijs[ij] = adjoint
                            ? (0.5 * cg::dot(source[ij], T[ij]))
                            : cg::dot(K_iajb_[ij], spin_adapt_pair(T[ij])) + e_lmp2_singles_ii[ij];
            e_curr += e_ijs[ij];
        }

        if (!std::isfinite(e_curr)) throw PSIEXCEPTION("Nonfinite PNO-LMP2 energy.");

        r_converged = (fabs(r_curr) < 0.01 * options_.get_double("R_CONVERGENCE"));
        e_converged = (fabs(e_curr - e_prev) < 0.01 * options_.get_double("E_CONVERGENCE"));

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n", label, iteration, e_curr, e_curr - e_prev, r_curr, elapsed.count());

        iteration++;

        if (!(e_converged && r_converged) && iteration > max_iteration) {
            throw ConvergenceError<int>(label, max_iteration,
                                        0.01 * options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : r_curr, __FILE__, __LINE__);
        }
    }

    // The raw PNO-LMP2 energy contains both the iterated pair-doubles energy
    // and the retained semicanonical F_ia singles energy.
    if (adjoint)
        set_scalar_variable("DLPNO MP2 ADJOINT MAX RMS", r_curr);
    else {
        e_lmp2_ = e_curr;
        // The RHF Schur source can be recycled after the LMP2 solve.
        if (schur_ && !open_shell) R2_screened_[0] = std::move(R_sc);
    }

    return e_ijs;
}

// The second PNO diagonalization is inside the first space. Thus U^T U = I
// and U^T T_MP2_large U = T_MP2_small. Only the CC increment is lifted.
// For RO, append the SOMO identity to U and keep the semi-internal blocks
// of the spin solver. The frozen MP2 complement is purely external.
void DLPNOCCSD::lift_doubles(const std::vector<Tensor<double, 2>>& small,
                             std::vector<Tensor<double, 2>>& large, int spin) {
    large.clear();
    large.resize(small.size());
    const int nbocc = nbeta_ - nfrzc();
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t ij = 0; ij < small.size(); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& U = U_ij_[ij];
        const auto& S = T_iajb_mp2_small_[ij];
        const auto& L = T_iajb_mp2_large_[ij];
        Tensor<double, 2> delta = (small[ij].size() > 0) ? Tensor<double, 2>(small[ij])
                                                         : Tensor<double, 2>("delta", U.dim(1), U.dim(1));
        const bool same = spin == 0 || spin == 2;
        const bool allowed = spin < 0 || spin == 0 || (j < nbocc && (spin == 1 || i < nbocc));
        if (allowed) {
            for (size_t a = 0; a < S.dim(0); ++a)
                for (size_t b = 0; b < S.dim(1); ++b)
                    delta(a, b) -= S(a, b) - (same ? S(b, a) : 0.0);
        }
        large[ij] = tensor_project(U, delta, false, "T_large");
        if (allowed) {
            for (size_t a = 0; a < L.dim(0); ++a)
                for (size_t b = 0; b < L.dim(1); ++b)
                    large[ij](a, b) += L(a, b) - (same ? L(b, a) : 0.0);
        }
    }
}

// Jiang 2024 Eq. 102 in the first PNO frame. Project the diagonal singles
// directly, since projection via the truncated ij frame loses components.
double DLPNOCCSD::large_pair_energy(int ij, const Tensor<double, 2>& T, const Tensor<double, 1>& ti,
                                    const Tensor<double, 1>& tj, int spin) const {
    const auto& [i, j] = ij_to_i_j_[ij];
    const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
    const auto S_i = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
    const auto S_j = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
    const auto S_ij_ii = tensor_overlap(X_pno_large_[ij], S_i, X_pno_[ii]);
    const auto S_ij_jj = tensor_overlap(X_pno_large_[ij], S_j, X_pno_[jj]);
    Tensor<double, 1> t_i("t_i_large", S_ij_ii.dim(0));
    Tensor<double, 1> t_j("t_j_large", S_ij_jj.dim(0));
    t_i.zero();
    t_j.zero();
    if (S_ij_ii.size() > 0 && ti.size() > 0) cg::einsum("a <- ap ; p", 0.0, &t_i, 1.0, S_ij_ii, ti);
    if (S_ij_jj.size() > 0 && tj.size() > 0) cg::einsum("a <- ap ; p", 0.0, &t_j, 1.0, S_ij_jj, tj);
    const auto& K = K_iajb_large_[ij];
    const bool same = spin == 0 || spin == 2;
    const int external = static_cast<int>(T.dim(0)) - (nalpha_ - nbeta_);
    double energy = 0.0;
    for (int a = 0; a < static_cast<int>(T.dim(0)); ++a) {
        if ((spin == 0 || spin == 1) && a >= external) continue;
        for (int b = 0; b < static_cast<int>(T.dim(1)); ++b) {
            if (spin == 0 && b >= external) continue;
            const double L = spin < 0 ? 2 * K(a, b) - K(b, a)
                                      : K(a, b) - (same ? K(b, a) : 0.0);
            energy += L * ((same ? 0.25 : 1.0) * T(a, b) +
                           (same ? 0.5 : 1.0) * t_i(a) * t_j(b));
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
        Tt_iajb_large_.clear();
        Tt_iajb_large_.resize(n_pno_.size());
        T_ia_large_.clear();
        T_ia_large_.resize(T_ia_.size());
        if (lambda_requested_) {
            // The coupled MP2 adjoint already supplies the completed left doubles.
            lambda_ia_large_.clear();
            lambda_ia_large_.resize(lambda_ia_.size());
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t ij = 0; ij < n_pno_.size(); ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            n_pno_large_[ij] = static_cast<int>(X_pno_large_[ij].dim(1));
            Tt_iajb_large_[ij] = spin_adapt_pair(T_iajb_large_[ij], "Tt_iajb_large");
            if (i != j) continue;
            T_ia_large_[i] = Tensor<double, 1>("T_ia_large", U_ij_[ij].dim(0));
            T_ia_large_[i].zero();
            if (U_ij_[ij].size() > 0 && T_ia_[i].size() > 0) {
                cg::einsum("a <- ap ; p", 0.0, &T_ia_large_[i], 1.0, U_ij_[ij], T_ia_[i]);
            }
            if (lambda_requested_) {
                lambda_ia_large_[i] = Tensor<double, 1>("lambda_ia_large", U_ij_[ij].dim(0));
                lambda_ia_large_[i].zero();
                if (U_ij_[ij].size() > 0 && lambda_ia_[i].size() > 0) {
                    cg::einsum("a <- ap ; p", 0.0, &lambda_ia_large_[i], 1.0, U_ij_[ij], lambda_ia_[i]);
                }
            }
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
        if (lambda_requested_) e_pno_large_ = copy_tensor_vec(e_pno_);
        X_pno_large_.clear();
        X_pno_large_.resize(X_pno_.size());
        K_iajb_large_ = copy_tensor_vec(K_iajb_);
        T_iajb_mp2_large_ = copy_tensor_vec(T_iajb_);
        U_ij_.clear();
        U_ij_.resize(n_pno_.size());
    }
    // Only the post-MP2 density and response require a persistent U = 2T - T^T.
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t ij = 0; ij < T_iajb_.size(); ++ij)
        Tt_iajb_[ij] = spin_adapt_pair(T_iajb_[ij], "Tt_iajb");

    timer_on("Compute PNOs (CCSD)");
    transport_pair_ranks(brueckner_cc_ranks_);

    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int MIN_PNOS = options_.get_int("MIN_PNOS");
    const std::string pno_metric = options_.get_str("DLPNO_PNO_METRIC");
    const double t_cut_abs_trace = options_.get_double("T_CUT_PNO_ABS_TRACE");
    const double residual_weight = options_.get_double("DLPNO_PNO_RESIDUAL_WEIGHT");
    const bool use_delta_pno = delta_pno_enabled(options_);
    const double t_cut_delta_pno = delta_pno_cutoff(options_);
    const bool delta_pno_guard = options_.get_bool("DLPNO_DELTA_PNO_GUARD");

    outfile->Printf("\n  ==> Forming Pair Natural Orbitals (for LCCSD) <==\n");

    double weak_doubles = 0.0;
    double adaptive_disc_trace_total = 0.0;
    double adaptive_max_fock_coupling = 0.0;
    int delta_pno_added_total = 0;
    int delta_pno_added_max = 0;
    int delta_pno_pairs = 0;
    double delta_pno_disc_tail = 0.0;
    std::vector<double> de_pno_singles(n_lmo_pairs, 0.0);

    // Complete all reads before rotating any parent. Only dT for i <= j crosses the barrier.
    const bool occupation = pno_metric == "OCCUPATION" || pno_metric == "DELTA_PNO";
    std::vector<Tensor<double, 2>> diagonal;
    size_t diagonal_words = 0;
    if (diagonal_pair_density_enabled(options_)) {
        diagonal.resize(i_j_to_ij_.size());
        size_t largest = 0;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            const auto n = lmopair_to_paos_[ij].size();
            largest = std::max(largest, n);
            if (i == j) diagonal_words = checked_add_size(diagonal_words, checked_mul_size(n, n));
        }
        diagonal_words = checked_add_size(diagonal_words, checked_mul_size(3 * Process::environment.get_n_threads(),
                                                                          checked_mul_size(largest, largest)));
        print_memory_line("Diagonal densities and projection workspace", diagonal_words);
        if (checked_add_size(checked_add_size(retained_pair_memory(), df_memory()), diagonal_words) >
            static_cast<size_t>(0.9 * memory_ / sizeof(double)))
            throw PSIEXCEPTION("Insufficient memory for diagonal pair selection.");
        for (size_t i = 0; i < diagonal.size(); ++i) {
            const int ii = i_j_to_ij_[i][i];
            if (ii < 0) throw PSIEXCEPTION("Diagonal pair missing during PNO selection.");
            diagonal[i] = diagonal_density_pao(X_pno_[ii], T_iajb_[ii], Tt_iajb_[ii],
                                               T_iajS_.empty() ? nullptr : &T_iajS_[ii]);
        }
        prime_tensor_liveness_tokens(diagonal);
    }
    const bool need_response = pno_metric == "RESIDUAL" || (use_delta_pno && (!occupation || T_CUT_PNO_ > 0.0));
    std::vector<Tensor<double, 2>> response;
    if (need_response) {
        size_t response_words = diagonal_words;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i <= j && (!occupation || n_pno_[ij] > MIN_PNOS))
                response_words = checked_add_size(response_words, T_iajb_[ij].size());
        }
        print_memory_line("PNO selection response (unordered pairs)", response_words);
        const size_t stored = checked_add_size(retained_pair_memory(), df_memory());
        if (checked_add_size(stored, response_words) > static_cast<size_t>(0.9 * memory_ / sizeof(double))) {
            if (toggle_memory_ || is_post_ccsd_t())
                throw PSIEXCEPTION("PNO selection response exceeds available memory.");
            outfile->Printf("    Warning: PNO selection response exceeds 90%% of available memory.\n");
        }
        prime_tensor_liveness_tokens(X_pno_);
        prime_tensor_liveness_tokens(T_iajb_);
        prime_tensor_liveness_tokens(Tt_iajb_);
        prime_tensor_liveness_tokens(K_iajb_);
        response.resize(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1) reduction(max : adaptive_max_fock_coupling)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i > j || (occupation && n_pno_[ij] <= MIN_PNOS)) continue;
            const size_t nvir_ij = T_iajb_[ij].dim(0);
            Tensor<double, 2> dR_ij("dR_ij", nvir_ij, nvir_ij);
            dR_ij.zero();
            const auto& paos_ij = lmopair_to_paos_[ij];
            const auto& lmos_ij = lmopair_to_lmos_[ij];
            for (const int k : lmos_ij) {
                const int ik = i_j_to_ij_[i][k];
                const int kj = i_j_to_ij_[k][j];
                if (ik != -1 && kj != -1) {
                    const auto& X_ik = X_pno_[i <= k ? ik : ij_to_ji_[ik]];
                    const auto& X_kj = X_pno_[k <= j ? kj : ij_to_ji_[kj]];
                    const auto S_ij_ik = tensor_overlap(
                        X_pno_[ij],
                        subtensor_rows_and_cols(S_pao_, paos_ij, lmopair_to_paos_[ik]),
                        X_ik, "S_ij_ik");
                    const auto S_ik_kj = tensor_overlap(
                        X_ik,
                        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ik], lmopair_to_paos_[kj]),
                        X_kj, "S_ik_kj");
                    const auto S_kj_ij = tensor_overlap(
                        X_kj,
                        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[kj], paos_ij),
                        X_pno_[ij], "S_kj_ij");
                    // Linearized CCSD ring channel in parent space: S_ij_ik * (U_ik * S_ik_kj * K_kj) * S_kj_ij
                    auto U_S = tensor_gemm<false, false>(Tt_iajb_[ik], S_ik_kj, "U_S");
                    auto ring_mid = tensor_gemm<false, false>(U_S, K_iajb_[kj], "ring_mid");
                    auto ring_right = tensor_gemm<false, false>(ring_mid, S_kj_ij, "ring_right");
                    auto ring_ij = tensor_gemm<false, false>(S_ij_ik, ring_right, "ring_ij");
                    cg::axpy(0.5, ring_ij, &dR_ij);
                    const auto ring_ij_t = transpose_tensor(ring_ij, "ring_ij_t");
                    cg::axpy(0.5, ring_ij_t, &dR_ij);
                    // Coupling-aware occupied-Fock bound |f_ik| ||S_ij_kj||_2^2 ||T_kj||_F
                    if (k != i && !occupation) {
                        const double fik = std::fabs(F_lmo_(i, k));
                        const double t_norm = linear_algebra::vec_norm(T_iajb_[kj]);
                        adaptive_max_fock_coupling = std::max(adaptive_max_fock_coupling, fik * t_norm);
                    }
                }
            }
            // Quadratic pair-amplitude term T_ij * K_ij^T * T_ij
            auto TK = tensor_gemm<false, true>(T_iajb_[ij], K_iajb_[ij], "TK");
            cg::gemm<false, false>(1.0, TK, T_iajb_[ij], 1.0, &dR_ij);

            auto& dT_ij = response[ij];
            dT_ij = Tensor<double, 2>("dT_ij", nvir_ij, nvir_ij);
            const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j);
            for (size_t a = 0; a < nvir_ij; ++a) {
                for (size_t b = 0; b < nvir_ij; ++b) {
                    const double denom = std::max(1.0e-4, e_pno_[ij](a) + e_pno_[ij](b) - f_occ_sum);
                    dT_ij(a, b) = -dR_ij(a, b) / denom;
                }
            }
        }
    }

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : weak_doubles, adaptive_disc_trace_total, delta_pno_added_total, delta_pno_pairs, delta_pno_disc_tail) reduction(max : delta_pno_added_max)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        const auto F_pao_ij = subtensor_rows_and_cols(F_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
        const auto F_pno_ij_init = tensor_project(X_pno_[ij], F_pao_ij, true, "F_pno_init");

        const size_t nvir_ij = F_pno_ij_init.dim(0);

        Tensor<double, 2> dT_ij;
        if (need_response && response[ij].size()) dT_ij = std::move(response[ij]);

        // Construct pair density from amplitudes (or opt-in Project 2 adaptive density)
        Tensor<double, 2> D_ij;
        if (pno_metric == "AMP_NORM" || pno_metric == "RESIDUAL") {
            // Metric B: positive semidefinite amplitude-norm density M(T) = T T^T + T^T T
            // satisfying ||T - P T P||_F^2 <= Tr[(I - P) M(T)].
            D_ij = pair_density(T_iajb_[ij], T_iajb_[ij]);
            if (pno_metric == "RESIDUAL") {
                auto M_dT = pair_density(dT_ij, dT_ij);
                cg::axpy(residual_weight, M_dT, &D_ij);
            }
        } else {
            D_ij = pair_density(Tt_iajb_[ij], T_iajb_[ij]);
            if (i == j) cg::scale(0.5, &D_ij);
        }

        // Keep the same semi-internal density in the parent PNO frame at the second selection.
        if (!T_iajS_.empty() && T_iajS_[ij].size())
            cg::einsum("ab <- ap ; bp", 1.0, &D_ij, 1.0, T_iajS_[ij], T_iajS_[ij]);

        add_diagonal_density(ij, X_pno_[ij], diagonal, D_ij);

        // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
        Tensor<double, 1> pno_occ;
        auto X_pno_ij = tensor_syev_descending(D_ij, pno_occ);

        double t_cut_scale = 1.0;
        if (i == j) t_cut_scale *= T_CUT_PNO_DIAG_SCALE_;
        if (i < ncore_ || j < ncore_) t_cut_scale *= T_CUT_PNO_CORE_SCALE_;

        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_ij; ++a) {
            occ_total += pno_occ(a);
        }

        double e_pno = 0.0;
        const double e_ij_doubles_total = cg::dot(K_iajb_[ij], Tt_iajb_[ij]);
        const double e_ij_singles_total =
            (i == j) ? compute_mp2_singles_energy(i, X_pno_[ij], e_pno_[ij]) : 0.0;
        double occ_pno = 0.0;

        int nvir_ij_final = 0;
        std::vector<int> a_curr;
        Tensor<double, 2> K_pno_init, Tt_pno_init;

        if (occupation) {
            for (size_t a = 0; a < nvir_ij; ++a) {
                if (fabs(pno_occ(a)) >= t_cut_scale * T_CUT_PNO_ || occ_pno / occ_total < T_CUT_TRACE_ ||
                        std::fabs(e_pno) < T_CUT_ENERGY_ * std::fabs(e_ij_doubles_total) ||
                        static_cast<int>(a) < MIN_PNOS) {
                    e_pno += pno_energy_increment(a, a_curr, X_pno_ij, K_iajb_[ij], Tt_iajb_[ij], K_pno_init, Tt_pno_init);
                    a_curr.push_back(a);

                    // Trace criteria
                    occ_pno += pno_occ(a);

                    nvir_ij_final++;
                }
            }
        } else {
            // Project 2 adaptive absolute discarded trace budget: sum_{a > r_ij} |lambda_a| <= t_cut_scale * tau_D.
            // Preserve MIN_PNOS for diagonal/core pairs; allow off-diagonal weak pairs to compress down to 1.
            const size_t min_rank = (i == j || i < ncore_ || j < ncore_)
                                        ? std::min(nvir_ij, static_cast<size_t>(std::max(1, MIN_PNOS)))
                                        : static_cast<size_t>(1);
            const double tau_pair = t_cut_scale * t_cut_abs_trace;
            double discarded = 0.0;
            size_t r_keep = nvir_ij;
            for (size_t a = nvir_ij; a-- > min_rank;) {
                const double w = std::fabs(pno_occ(a));
                if (discarded + w <= tau_pair) {
                    discarded += w;
                    r_keep = a;
                } else {
                    break;
                }
            }
            nvir_ij_final = static_cast<int>(r_keep);
            for (size_t a = 0; a < r_keep; ++a) occ_pno += pno_occ(a);
            adaptive_disc_trace_total += (i == j ? 1.0 : 2.0) * discarded;
        }

        // Make sure there is at least one PNO per pair :)
        nvir_ij_final = std::max(1, nvir_ij_final);

        auto* ranks = track_brueckner_ranks_ ? &brueckner_cc_ranks_[ij] : nullptr;
        if (ranks) {
            const int keep = ranks->baseline.retain(nvir_ij_final, nvir_ij);
            while (nvir_ij_final < keep) occ_pno += pno_occ(nvir_ij_final++);
        }

        // This transformation gives orbitals that are orthonormal but not canonical
        X_pno_ij = truncate_pair_density(X_pno_ij, pno_occ, F_pno_ij_init, nvir_ij_final);

        const int baseline = nvir_ij_final;
        if (use_delta_pno && dT_ij.size() && baseline < static_cast<int>(nvir_ij)) {
            double tail = 0.0;
            augment_delta_pnos(i, j, T_iajb_[ij], Tt_iajb_[ij], dT_ij, t_cut_scale * t_cut_delta_pno,
                               delta_pno_guard, X_pno_ij, nvir_ij_final, tail, D_ij, occ_pno, ranks);
            const int added = nvir_ij_final - baseline;
            delta_pno_added_total += (i == j ? 1 : 2) * added;
            delta_pno_added_max = std::max(delta_pno_added_max, added);
            delta_pno_disc_tail += (i == j ? 1 : 2) * tail;
            delta_pno_pairs += i == j ? 1 : 2;
        }

        auto [pno_canon, e_pno_ij] = canonicalizer_tensor(X_pno_ij, F_pno_ij_init);

        // This transformation gives orbitals that are orthonormal and canonical
        X_pno_ij = tensor_gemm<false, false>(X_pno_ij, pno_canon, "X_pno_can");

        auto K_pno_ij = tensor_project(X_pno_ij, K_iajb_[ij], true, "K_pno_ij");
        auto T_pno_ij = tensor_project(X_pno_ij, T_iajb_[ij], true, "T_pno_ij");
        auto Tt_pno_ij = tensor_project(X_pno_ij, Tt_iajb_[ij], true, "Tt_pno_ij");

        if (schur_) {
            U_ij_[ij] = X_pno_ij;
            if (i < j) U_ij_[ji] = X_pno_ij;
        }
        // New PNO transformation matrix
        X_pno_ij = tensor_gemm<false, false>(X_pno_[ij], X_pno_ij, "X_pno");

        const double e_ij_doubles_trunc = cg::dot(K_pno_ij, Tt_pno_ij);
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

        K_iajb_[ij] = std::move(K_pno_ij);
        T_iajb_[ij] = std::move(T_pno_ij);
        Tt_iajb_[ij] = std::move(Tt_pno_ij);
        // The old frame is dead here. Materialize the reverse only for
        // downstream ordered CC/triples consumers after the LMP2 history is gone.
        if (schur_) {
            X_pno_large_[ij] = std::move(X_pno_[ij]);
            if (i < j) X_pno_large_[ji] = X_pno_large_[ij];
        }
        X_pno_[ij] = std::move(X_pno_ij);
        e_pno_[ij] = std::move(e_pno_ij);
        n_pno_[ij] = nvir_ij_final;
        occ_pno_[ij] = pno_occ(baseline - 1);
        trace_pno_[ij] = occ_pno / occ_total;
        const double e_ij_total = e_ij_doubles_total + e_ij_singles_total;
        const double e_ij_trunc = e_ij_doubles_trunc + e_ij_singles_trunc;
        e_ratio_pno_[ij] = std::fabs(e_ij_total) > 1.0e-16 ? e_ij_trunc / e_ij_total : 1.0;
        de_pno_[ij] += de_pno_ij;

        // account for symmetry
        if (i < j) {
            K_iajb_[ji] = transpose_tensor(K_iajb_[ij], "K_iajb");
            T_iajb_[ji] = transpose_tensor(T_iajb_[ij], "T_iajb");
            Tt_iajb_[ji] = transpose_tensor(Tt_iajb_[ij], "Tt_iajb");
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
        T_iajb_mp2_small_ = copy_tensor_vec(T_iajb_);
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
    if (pno_metric != "OCCUPATION" && pno_metric != "DELTA_PNO") {
        outfile->Printf("    Adaptive PNO Metric              = %s (tau_D = %.3e)\n", pno_metric.c_str(), t_cut_abs_trace);
        outfile->Printf("    Cumulative Discarded Trace       = %.6e\n", adaptive_disc_trace_total);
        if (pno_metric == "RESIDUAL") {
            outfile->Printf("    Max Occupied-Fock Coupling Bound = %.6e\n", adaptive_max_fock_coupling);
        }
    }
    if (use_delta_pno) {
        const double avg_added = delta_pno_pairs > 0
                                     ? static_cast<double>(delta_pno_added_total) / delta_pno_pairs
                                     : 0.0;
        outfile->Printf("    Delta-PNO Augmentation           = ON (tau_Delta = %.3e, M(dT) guard = %s)\n",
                        t_cut_delta_pno, delta_pno_guard ? "ON" : "OFF");
        outfile->Printf("      Orbitals added per pair        = avg +%.2f, max +%d (nuclear-norm tail: %.3e)\n",
                        avg_added, delta_pno_added_max, delta_pno_disc_tail);
    }

    timer_off("Compute PNOs (CCSD)");
}

// Frozen dipole source. Pair projections follow Jiang et al.,
// J. Chem. Phys. 161, 082502 (2024), Eqs. 65 and 102.
// One forward substitution in the dipole -> SC-LMP2 -> PNO-LMP2 hierarchy.
// Recover the SIGNED dipole integral before squaring (cf. compute_dipole_ints,
// Guo et al., JCP 144, 094111 (2016), Eq. 25 for the screening bound only).
Tensor<double, 2> DLPNOCCSD::project_dipole_pair(int m, int n, const std::vector<int>& paos,
                                                   const Tensor<double, 2>& X) const {
    if (m >= static_cast<int>(X_dipole_.size()) || n >= static_cast<int>(X_dipole_.size())) return {};
    double r[3], r2 = 0.0;
    for (int d = 0; d < 3; ++d) {
        r[d] = dipole_centers_(m, d) - dipole_centers_(n, d);
        r2 += r[d] * r[d];
    }
    if (r2 < 1.e-20) return {};
    Tensor<double, 2> D("D_dip", 3, 3);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            D(a, b) = ((a == b) - 3.0 * r[a] * r[b] / r2) / (r2 * std::sqrt(r2));
    auto T_mn = tensor_gemm<false, true>(
        tensor_gemm<false, false>(mu_dipole_[m], D), mu_dipole_[n], "T_mn_dip");
    const double f = F_lmo_(m, m) + F_lmo_(n, n);
    for (size_t a = 0; a < T_mn.dim(0); ++a)
        for (size_t b = 0; b < T_mn.dim(1); ++b)
            T_mn.data()[a * T_mn.dim(1) + b] /= f - eps_dipole_[m].data()[a] - eps_dipole_[n].data()[b];

    // The two dipole indices belong to different one-center frames.
    const auto S_m = tensor_overlap(X, subtensor_rows_and_cols(S_pao_, paos, dipole_paos_[m]),
                                    X_dipole_[m]);
    const auto S_n = tensor_overlap(X, subtensor_rows_and_cols(S_pao_, paos, dipole_paos_[n]),
                                    X_dipole_[n]);
    return tensor_gemm<false, true>(tensor_gemm<false, false>(S_m, T_mn), S_n);
}

void DLPNOCCSD::dress_screened_pair(int ij, const Tensor<double, 2>& X, const Tensor<double, 1>& eps,
                                    Tensor<double, 2>& T) {
    const auto& [i, j] = ij_to_i_j_[ij];
    const auto& paos = lmopair_to_paos_[ij];
    Tensor<double, 2> T_sc;
    if (lambda_requested_ && T.size() > 0) T_sc = T;
    for (const int p : {i, j}) {
        for (const int k : fock_neighbors_[p]) {
            const int m = p == i ? k : i, n = p == j ? k : j;
            if (i_j_to_ij_[m][n] != -1) continue;
            const auto T_ij = project_dipole_pair(m, n, paos, X);
            if (!T_ij.size()) continue;
            for (size_t a = 0; a < T.dim(0); ++a)
                for (size_t b = 0; b < T.dim(1); ++b)
                    T(a, b) += F_lmo_(p, k) * T_ij(a, b) /
                               (eps(a) + eps(b) - F_lmo_(i, i) - F_lmo_(j, j));
        }
    }
    // Freeze in the crude PAO domain before the refined sparsity pass replaces it.
    // T_ji = T_ij^T. Transpose after projecting the sole PAO copy.
    sc_paos_[ij] = paos;
    T_sc_uv_[ij] = tensor_project(X, T, false, "T_sc_uv");
    if (lambda_requested_) {
        // dT_C/d eta for K_C + eta A_CD T_D + D_C T_C = 0.
        if (T_sc.size() > 0) {
            cg::scale(-1.0, &T_sc);
            cg::axpy(1.0, T, &T_sc);
        }
        dT_sc_uv_[ij] = tensor_project(X, T_sc, false, "dT_sc_uv");
    }
}

std::vector<Tensor<double, 2>> DLPNOCCSD::screened_pair_residual() {
    std::vector<Tensor<double, 2>> R(ij_to_i_j_.size());
    const double de_sc = std::accumulate(de_sc_dipole_.begin(), de_sc_dipole_.end(), 0.0);
    set_scalar_variable("DLPNO DIPOLE TO SC-LMP2 ENERGY", de_sc);
    outfile->Printf("    Dipole contribution included in SC-LMP2 = %16.12f\n", de_sc);
    de_sc_dipole_.clear();
    if (lambda_requested_) {
        dR_sc_mp2_.clear();
        dR_sc_mp2_.resize(R.size());
    }
    double norm2 = 0.0;
    OmpFirstError error;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : norm2)
    for (size_t ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i > j || error.has_error()) continue;
        try {
            for (int side = 0; side < 2; ++side) {
                const int p = side == 0 ? i : j;
                for (const int k : fock_neighbors_[p]) {
                    const int m = side == 0 ? k : i, n = side == 0 ? j : k;
                    const int mn = sc_pairs_[std::min(m, n)][std::max(m, n)];
                    if (mn < 0 || !T_sc_uv_[mn].size()) continue;
                    const auto S_uv = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], sc_paos_[mn]);
                    const auto S = tensor_gemm<true, false>(X_pno_[ij], S_uv);
                    if (!R[ij].size()) {
                        R[ij] = Tensor<double, 2>("R_sc", n_pno_[ij], n_pno_[ij]);
                        R[ij].zero();
                        if (lambda_requested_) {
                            dR_sc_mp2_[ij] = Tensor<double, 2>("dR_sc", n_pno_[ij], n_pno_[ij]);
                            dR_sc_mp2_[ij].zero();
                        }
                    }
                    add_pair_projection(S, T_sc_uv_[mn], F_lmo_(p, k), false, m > n, R[ij]);
                    if (lambda_requested_)
                        add_pair_projection(S, dT_sc_uv_[mn], F_lmo_(p, k), false, m > n, dR_sc_mp2_[ij]);
                }
            }
            if (R[ij].size()) norm2 += cg::dot(R[ij], R[ij]);
        } catch (const std::exception& e) {
            error.record("Frozen LMP2 source pair " + std::to_string(ij), e);
        } catch (...) {
            error.record_unknown("Frozen LMP2 source");
        }
    }
    error.rethrow_if_failed();
    T_sc_uv_.clear();
    sc_paos_.clear();
    set_scalar_variable("DLPNO SC-LMP2 SOURCE NORM", std::sqrt(norm2));
    outfile->Printf("    Frozen SC-LMP2 source norm (i <= j) = %.10e\n", std::sqrt(norm2));
    if (lambda_requested_) R_sc_mp2_ = copy_tensor_vec(R);
    dT_sc_uv_.clear();
    return R;
}

// Freeze SC-MP2 sources before freeing the crude PAOs. RHF reuses the
// spatial LMP2 source. ROHF needs ordered spin blocks and the SOMO rows
// because the alpha and beta occupied Fock couplings differ. In the final
// pass X_CC = X_MP2 U gives R_CC = U^T R_MP2 U. Add direct dipoles only then.
void DLPNOCCSD::build_screened_R2(bool open_shell, bool parent) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc();
    const double cutoff = options_.get_double("F_CUT");
    const int blocks = open_shell ? 3 : 1;
    Tensor<double, 2> S_somo_pao;
    if (parent) {
        for (auto& R : R2_screened_) R.resize(ij_to_i_j_.size());
        if (naocc > nbocc) {
            const auto C_somo = tensor_col_block(C_lmo_, nbocc, naocc - nbocc);
            const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
            S_somo_pao = tensor_overlap(C_somo, S_ao, C_pao_);
        }
    }
    // Keep the parent immutable until both RHF orientations have consumed it.
    std::array<std::vector<Tensor<double, 2>>, 3> frozen;
    if (!parent) {
        frozen.swap(R2_screened_);
        for (int ds = 0; ds < blocks; ++ds) R2_screened_[ds].resize(ij_to_i_j_.size());
    }

    // The selector uses a spin-free Fock matrix. Include either spin here, even
    // when alpha and beta cancel in that matrix. Test each spin separately below.
    SparseMap spin_neighbors;
    if (open_shell) {
        spin_neighbors.resize(naocc);
        for (int i = 0; i < naocc; ++i)
            for (int k = 0; k < naocc; ++k)
                if (i != k && (std::abs(F_lmo_a_(i, k)) > cutoff ||
                               (i < nbocc && k < nbocc && std::abs(F_lmo_b_(i, k)) > cutoff)))
                    spin_neighbors[i].push_back(k);
    }
    const auto& neighbors = open_shell ? spin_neighbors : fock_neighbors_;
    double norm2 = 0.0;
    OmpFirstError error;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : norm2)
    for (size_t ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (error.has_error() || !n_pno_[ij]) continue;
        if (!parent && i_j_to_ij_strong_[i][j] < 0) continue;
        try {
            const size_t frame = i > j ? ij_to_ji_[ij] : ij;
            const auto& X = X_pno_[frame];
            const auto& paos = lmopair_to_paos_[ij];
            const int rank = n_pno_[ij] + (parent ? naocc - nbocc : 0);
            if (!parent) {
                for (int ds = 0; ds < blocks; ++ds) {
                    const auto& source = frozen[ds][open_shell ? ij : frame];
                    if (!source.size()) continue;
                    auto& R = R2_screened_[ds][ij];
                    R = tensor_project(U_ij_[ij], source, true);
                    if (!open_shell && i > j) R = transpose_tensor(R);
                }
            }
            // -sum_k F_ik T_kj - sum_k F_jk T_ik. Both legs contribute for i == j.
            for (int side = 0; side < 2; ++side) {
                const int p = side == 0 ? i : j;
                for (const int k : neighbors[p]) {
                    const int m = side == 0 ? k : i, n = side == 0 ? j : k;
                    if (i_j_to_ij_[m][n] >= 0) continue;  // strong and weak PNO pairs already enter R2
                    const int mn = sc_pairs_[std::min(m, n)][std::max(m, n)];
                    Tensor<double, 2> T;
                    if (parent) {
                        if (mn < 0 || !T_sc_uv_[mn].size()) continue;
                        const auto& source_paos = sc_paos_[mn];
                        const auto S_uv = subtensor_rows_and_cols(S_pao_, paos, source_paos);
                        auto S = tensor_gemm<true, false>(X, S_uv);
                        if (S_somo_pao.size()) {
                            // Same block identity as extend_virtual_by_somo(), including
                            // finite-precision SOMO/PAO overlap rather than assuming zero.
                            Tensor<double, 2> augmented("S_PNO+SOMO", rank, source_paos.size());
                            std::copy_n(S.data(), S.size(), augmented.data());
                            const auto rows = subtensor_cols(S_somo_pao, source_paos);
                            std::copy_n(rows.data(), rows.size(), augmented.data() + S.size());
                            S = std::move(augmented);
                        }
                        T = tensor_project(S, T_sc_uv_[mn], false);
                        if (m > n) T = transpose_tensor(T);
                    } else {
                        if (mn >= 0) continue;
                        T = project_dipole_pair(m, n, paos, X);
                    }
                    if (!T.size()) continue;
                    for (int ds = 0; ds < blocks; ++ds) {
                        const auto [s, t] = get_spin_pair(static_cast<DoubleSpinCase>(ds));
                        if (open_shell && ((s == SpinCase::Beta && (i >= nbocc || m >= nbocc)) ||
                                           (t == SpinCase::Beta && (j >= nbocc || n >= nbocc)) ||
                                           (s == t && i == j))) continue;
                        const auto& F = !open_shell ? F_lmo_ : ((side == 0 ? s : t) == SpinCase::Alpha
                                                                ? F_lmo_a_ : F_lmo_b_);
                        const double f = F(p, k);
                        if (std::abs(f) <= cutoff) continue;
                        auto& R = R2_screened_[ds][ij];
                        if (!R.size()) {
                            R = Tensor<double, 2>("R2 screened", rank, rank);
                            R.zero();
                        }
                        cg::axpy(-f, T, &R);
                        if (open_shell && s == t) cg::permute("ab <- ba", 1.0, &R, f, T);
                    }
                }
            }
            for (int ds = 0; ds < blocks; ++ds) {
                const auto& R = R2_screened_[ds][ij];
                if (R.size()) norm2 += cg::dot(R, R);
            }
        } catch (const std::exception& e) {
            error.record("Screened R2 source", e);
        } catch (...) {
            error.record_unknown("Screened R2 source");
        }
    }
    error.rethrow_if_failed();
    if (parent) return;
    set_scalar_variable("DLPNO SCREENED R2 SOURCE NORM", std::sqrt(norm2));
    outfile->Printf("    Frozen dipole + SC-MP2 R2 source norm (ordered pairs) = %.10e\n", std::sqrt(norm2));
    X_dipole_.clear();
    mu_dipole_.clear();
    eps_dipole_.clear();
    dipole_paos_.clear();
    dipole_centers_ = Tensor<double, 2>();
    sc_pairs_.clear();
    if (!lambda_requested_) fock_neighbors_.clear();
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
            const bool keep = schur_ ? (T_sc_uv_[i <= j ? ij : ij_to_ji_[ij]].size() == 0) : (std::fabs(e_ijs[ij]) >= T_CUT_PAIRS_MP2_ || i == j);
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

        // Property calculations still need complete pairs for the OPDM.
        // Opt-in Project 2 (DLPNO_ADAPTIVE_ALL_PAIRS) also promotes all retained
        // nondistant pairs to CCSD at their adaptive per-pair rank.
        const bool adaptive_all = options_.get_bool("DLPNO_ADAPTIVE_ALL_PAIRS") &&
                                  options_.get_str("DLPNO_PNO_METRIC") != "OCCUPATION";
        const bool force_strong = onepdm_requested_ || adaptive_all;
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
            T_sc_uv_.clear();
            T_sc_uv_.resize(n_lmo_pairs_init);
            de_sc_dipole_.assign(n_lmo_pairs_init, 0.0);
            if (lambda_requested_) {
                dT_sc_uv_.clear();
                dT_sc_uv_.resize(n_lmo_pairs_init);
            }
        }
        const std::vector<double>& e_ijs_crude = compute_pair_energies<true>();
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

// Native Einsums 2.0 metric solver: solves J_PQ * X = B for all right-hand blocks in one vendor dgesv.
// Returns 0 on success and leaves all blocks untouched on failure.
int DLPNOCCSD::solve_metric_tensor(const einsums::Tensor<double, 2>& J_PQ,
                                   std::initializer_list<einsums::Tensor<double, 2>*> blocks,
                                   std::string* error_msg) {
    const size_t nrows = J_PQ.dim(0);
    if (nrows != J_PQ.dim(1)) {
        if (error_msg) {
            *error_msg = "non-square metric J_PQ (" + std::to_string(nrows) + "x" +
                         std::to_string(J_PQ.dim(1)) + "), status=-1";
        }
        return -1;
    }
    size_t total_cols = 0;
    for (auto* block : blocks) {
        if (!block || block->dim(0) != nrows) {
            if (error_msg) {
                *error_msg = "incompatible metric RHS block row dimension (expected " +
                             std::to_string(nrows) + ", got " +
                             std::to_string(block ? block->dim(0) : 0) + "), status=-2";
            }
            return -2;
        }
        total_cols += block->dim(1);
    }
    if (nrows == 0 || total_cols == 0) return 0;

    einsums::Tensor<double, 2> rhs("metric_rhs", nrows, total_cols);
    size_t offset = 0;
    for (auto* block : blocks) {
        const size_t nc = block->dim(1);
        if (nc == 0) continue;
        for (size_t r = 0; r < nrows; ++r) {
            ::memcpy(&rhs(r, offset), &(*block)(r, 0), nc * sizeof(double));
        }
        offset += nc;
    }

    const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    const int status = solve_spd_linear_system(J_PQ, rhs, metric_mode, error_msg);
    if (status != 0) return status;

    offset = 0;
    for (auto* block : blocks) {
        const size_t nc = block->dim(1);
        if (nc == 0) continue;
        einsums::Tensor<double, 2> solved(block->name(), nrows, nc);
        for (size_t r = 0; r < nrows; ++r) {
            ::memcpy(&solved(r, 0), &rhs(r, offset), nc * sizeof(double));
        }
        *block = std::move(solved);
        offset += nc;
    }
    return 0;
}

void DLPNOCCSD::print_memory_line(const std::string& label, size_t words) const {
    outfile->Printf("    %-52s : %8.3f [GiB]\n", label.c_str(), words * DOUBLES_TO_GIB);
}

// Share a factor only within a single sparsity pass. The ordered RI basis
// must match exactly, including any extra diagonal-pair fitting centers.
DLPNOCCSD::PairMetricFactors DLPNOCCSD::pair_metric_factors(MetricSolveMode mode, size_t words,
                                                            size_t& fallbacks) const {
    if (mode == MetricSolveMode::Spectral || !words) return {};
    const auto groups = repeated_domains(lmopair_to_ribfs_, words, true);
    if (groups.empty()) return {};
    PairMetricFactors factors(lmopair_to_ribfs_.size());
    size_t reused = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : fallbacks, reused)
    for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
        const auto& ribfs = lmopair_to_ribfs_[groups[g].front()];
        const auto J = subtensor_rows_and_cols(full_metric_, ribfs, ribfs);
        auto fac = std::make_shared<const LocalMetricFactor>(LocalMetricFactor::build(J, mode));
        if (fac->fell_back) ++fallbacks;
        (void)fac->factor.liveness_token();
        for (const int ij : groups[g]) factors[ij] = fac;
        reused += groups[g].size() - 1;
    }
    if (print_ > 1) outfile->Printf("    Reused %zu metric factors across %zu domains.\n", reused, groups.size());
    return factors;
}

int DLPNOCCSD::solve_pair_metric(int ij, Tensor<double, 2>& rhs, MetricSolveMode mode,
                                 const PairMetricFactors& factors, std::string& error) const {
    const auto* fac = factors.empty() ? nullptr : factors[ij].get();
    if (fac && fac->try_solve(rhs)) return 0;
    const auto& ribfs = lmopair_to_ribfs_[ij];
    const auto J = subtensor_rows_and_cols(full_metric_, ribfs, ribfs);
    // A rejected factor or nonfinite solve falls back to LU with the original RHS.
    return fac ? solve_linear_system(J, rhs, &error) : solve_spd_linear_system(J, rhs, mode, &error);
}

std::vector<DLPNOCCSD::SharedTensor2> DLPNOCCSD::metric_cache_tensor(const SparseMap& domains, bool pairs) {
    const auto repeated = repeated_domains(domains, memory_ / (50 * sizeof(double)), pairs);
    std::vector<SharedTensor2> J_mhalf(domains.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        const auto& ribfs = domains[repeated[g].front()];
        auto J_PQ = subtensor_rows_and_cols(full_metric_, ribfs, ribfs);
        auto J_inv_sqrt = std::make_shared<const Tensor<double, 2>>(
            cg::pow(J_PQ, -0.5, 1.0e-14));
        for (const int p : repeated[g]) {
            J_mhalf[p] = J_inv_sqrt;
        }
    }
    for (const auto& group : repeated) {
        (void)J_mhalf[group.front()]->liveness_token();
    }
    return J_mhalf;
}

void DLPNOCCSD::prepare_ccsd_integrals() {
    timer_on("PNO Integrals");
    if (schur_) build_screened_R2(somo_augmented_);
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

bool DLPNOCCSD::diagonal_singles() const {
    return options_.get_str("DLPNO_FOCK_DIAGONAL_SINGLES") == "COULOMB";
}

// Two pairs share a density only for identical ordered auxiliary and occupied
// lists. NAF rotations depend on target PNOs even when the lists agree.
std::vector<int> DLPNOCCSD::density_owners() const {
    if (!diagonal_singles()) return {};
    const bool naf = options_.get_bool("DLPNO_NAF");
    using Domain = std::vector<int>;
    std::map<std::pair<const Domain&, const Domain&>, int> groups;
    std::vector<int> owners(ij_to_i_j_.size(), -1);
    for (int ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        // RHF Eq. 98 includes weak pairs. RO Eq. 9 dresses only strong pairs.
        if (i > j || (somo_augmented_ && i_j_to_ij_strong_[i][j] == -1)) continue;
        const auto key = std::pair<const Domain&, const Domain&>(lmopair_to_ribfs_[ij], lmopair_to_lmos_[ij]);
        const int owner = naf ? ij : groups.emplace(key, ij).first->second;
        owners[ij] = owners[ij_to_ji_[ij]] = owner;
    }
    return owners;
}

// Jiang 2024, Algorithm S2, and Jiang 2026, Eq. 91. Active tuples use
// their own ordered auxiliary and occupied lists. A matching pair (or
// triplet) can supply exactly the same density before any NAF rotation.
size_t DLPNOCCSD::plan_densities(int rank, const SparseMap& aux, const SparseMap& occupied) {
    auto& owners = rank == 3 ? triplet_density_ : quadruplet_density_;
    owners.clear();
    if (diagonal_fock_.empty()) return 0;
    const auto& frozen = rank == 3 ? weak_triplets_ : weak_quadruplets_;
    const bool naf = options_.get_bool("DLPNO_NAF");
    const size_t npair = ij_to_i_j_.size();
    while (diagonal_fock_.size() > npair && diagonal_fock_.back().rank >= rank) diagonal_fock_.pop_back();
    using Key = std::pair<std::vector<int>, std::vector<int>>;
    std::map<Key, int> cache;
    if (!naf) {
        for (size_t p = 0; p < diagonal_fock_.size(); ++p) {
            const auto& df = diagonal_fock_[p];
            if (df.owner != static_cast<int>(p)) continue;
            if (p < npair) cache.emplace(Key{lmopair_to_ribfs_[p], lmopair_to_lmos_[p]}, p);
            else cache.emplace(Key{df.auxiliary, df.occupied}, p);
        }
    }
    owners.assign(aux.size(), -1);
    size_t words = owners.size(), added = 0, active = 0;
    constexpr size_t metadata = (sizeof(DiagonalFock) + 3 * sizeof(SinglesList::value_type) + sizeof(double) - 1) /
                                sizeof(double);
    for (int p = 0; p < aux.size(); ++p) {
        if (frozen[p]) continue;
        ++active;
        const int next = static_cast<int>(diagonal_fock_.size());
        owners[p] = naf ? next : cache.emplace(Key{aux[p], occupied[p]}, next).first->second;
        if (owners[p] != next) continue;
        auto& df = diagonal_fock_.emplace_back();
        df.owner = next;
        df.rank = rank;
        df.target = p;
        df.auxiliary = aux[p];
        df.occupied = occupied[p];
        ++added;
        words = checked_add_size(words, 3 * aux[p].size() + occupied[p].size() + metadata);
    }
    words = checked_add_size(words, plan_density_sources(rank));
    outfile->Printf("    Rank %d Coulomb density: %zu active, %zu new blocks, %.6f [GiB] including scratch\n",
                    rank, active, added, words * sizeof(double) * BYTES_TO_GIB);
    return words;
}

// Extra domains acquire their metric and NAF rotation alongside the matching
// tuple integrals. They use the same whitening and retained NAF columns.
DLPNOCCSD::DiagonalFock* DLPNOCCSD::tuple_density_block(int rank, int target) {
    const auto& owners = rank == 3 ? triplet_density_ : quadruplet_density_;
    if (owners.empty() || owners[target] < 0) return nullptr;
    auto& df = diagonal_fock_[owners[target]];
    if (df.rank != rank || df.target != target) return nullptr;
    return &df;
}

// For each m, retain just the union of Q requested by active domains containing m.
// The DF sparsity map can remove structurally zero rows even from that union.
// Neither the map built here nor the iteration vectors have an naux x naocc extent.
size_t DLPNOCCSD::plan_density_sources(int rank) {
    if (diagonal_fock_.empty()) return 0;
    const bool naf = options_.get_bool("DLPNO_NAF");
    const auto& sizes = rank == 3 && !n_pno_large_.empty() ? n_pno_large_ : n_pno_;
    const size_t naocc = i_j_to_ij_.size();
    diagonal_sources_.resize(naocc);
    SparseMap consumers(naocc);
    std::map<std::vector<int>, int> metrics;
    size_t words = 0, peak = 0, rows = 0, new_metrics = 0, ranges = 0;
    if (rank == 2) words = naocc * (sizeof(DiagonalSource) + sizeof(SinglesList::value_type)) / sizeof(double);
    for (int p = 0; p < diagonal_fock_.size(); ++p) {
        auto& df = diagonal_fock_[p];
        if (df.owner != p) continue;
        const auto& aux = df.rank == 2 ? lmopair_to_ribfs_[p] : df.auxiliary;
        const auto& occupied = df.rank == 2 ? lmopair_to_lmos_[p] : df.occupied;
        df.sources.clear();
        for (const int m : occupied) consumers[m].push_back(p);
        df.metric_owner = metrics.emplace(aux, p).first->second;
        if (df.rank != rank) continue;
        if (df.metric_owner == p) {
            df.metric = std::make_unique<LocalMetricFactor>();
            words = checked_add_size(words, (sizeof(LocalMetricFactor) + sizeof(double) - 1) / sizeof(double));
            ++new_metrics;
        }
        // Budget untruncated NAF columns, W once, and the raw Lambda seeds.
        const size_t q = aux.size();
        if (df.metric_owner == p) words = checked_add_size(words, checked_mul_size(q, q));
        if (naf) words = checked_add_size(words, checked_mul_size(q, q));
        words = checked_add_size(words, q);
        peak = std::max(peak, 2 * q);
    }

    for (int m = 0; m < naocc; ++m) {
        auto& src = diagonal_sources_[m];
        src.domains.clear();
        // NAF can generate many targets with the same Q list. Traverse each
        // distinct auxiliary domain only once when building the union for m.
        std::set<int> requested, seen_metrics;
        for (const int p : consumers[m]) {
            const auto& df = diagonal_fock_[p];
            if (!seen_metrics.insert(df.metric_owner).second) continue;
            const auto& aux = df.rank == 2 ? lmopair_to_ribfs_[p] : df.auxiliary;
            for (const int Q : aux) {
                const int center = ribasis_->function_to_center(Q);
                if (riatom_to_lmos_ext_dense_[center][m] >= 0) requested.insert(Q);
            }
        }
        const size_t previous = src.auxiliary.size();
        if (!std::ranges::equal(requested, src.auxiliary)) {
            src.auxiliary.assign(requested.begin(), requested.end());
            src.Qe = Tensor<double, 2>();
        }
        const size_t q = src.auxiliary.size();
        rows += q;
        const int mm = i_j_to_ij_[m][m];
        // The lower-rank estimate already includes the old rows and their v_m.
        if (q > previous) words = checked_add_size(words, checked_mul_size(q - previous, sizes[mm] + 2));
        if (src.Qe.size() == 0) peak = std::max(peak, checked_mul_size(q, lmopair_to_paos_[mm].size()));
        peak = std::max(peak, q + sizes[mm]);

        // Consecutive functions on a center share a single gather/scatter range.
        // Preserve the domain's actual ordering even if its auxiliary list is unsorted.
        for (const int p : consumers[m]) {
            auto& df = diagonal_fock_[p];
            const auto& aux = df.rank == 2 ? lmopair_to_ribfs_[p] : df.auxiliary;
            for (int d = 0; d < aux.size();) {
                const auto first = std::lower_bound(src.auxiliary.begin(), src.auxiliary.end(), aux[d]);
                if (first == src.auxiliary.end() || *first != aux[d]) {
                    ++d;
                    continue;
                }
                const int row = first - src.auxiliary.begin();
                int length = 1;
                while (d + length < aux.size() && row + length < q &&
                       src.auxiliary[row + length] == aux[d + length]) ++length;
                df.sources.push_back({m, row, d, length});
                src.domains.push_back({p, row, d, length});
                if (df.rank == rank) ++ranges;
                d += length;
            }
        }
    }
    // Both adjacency lists can grow geometrically. Allow spare vector capacity.
    words = checked_add_size(words, checked_mul_size(ranges, 4 * sizeof(DensityRange) / sizeof(double)));
    words = checked_add_size(words, checked_mul_size(peak, Process::environment.get_n_threads()));
    outfile->Printf("    Rank %d Coulomb sources: %zu of %zu (m,Q) rows, %zu new metrics\n",
                    rank, rows, checked_mul_size(naocc, ribasis_->nbf()), new_metrics);
    return words;
}

// Build only new or enlarged orbital blocks after returning from the (T) guess
// to the CC singles frame. All consumers use the same unwhitened diagonal PNOs.
void DLPNOCCSD::build_density_sources() {
    if (diagonal_sources_.empty()) return;
#pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < diagonal_sources_.size(); ++m) {
        auto& src = diagonal_sources_[m];
        if (src.auxiliary.empty() || src.Qe.size()) continue;
        const int mm = i_j_to_ij_[m][m];
        const auto& paos = lmopair_to_paos_[mm];
        Tensor<double, 2> Qmu("Qmu_mm", src.auxiliary.size(), paos.size());
        for (int q = 0; q < src.auxiliary.size(); ++q) {
            const int Q = src.auxiliary[q];
            const int center = ribasis_->function_to_center(Q);
            gather_df_row(Qmu, q, qia_[Q], riatom_to_lmos_ext_dense_[center][m], paos,
                          riatom_to_paos_ext_dense_[center]);
        }
        src.Qe = tensor_gemm<false, false>(Qmu, X_pno_[mm]);
    }
}

// Jiang Eqs. 98--101, fixed NAFs. Only diagonal singles enter the density.
// When their concatenated length h is shorter than Q, store (W B_mm)^T U
// [h,r] instead of U [Q,r]. Each m appears once, even across disjoint Q runs.
// Called after the parallel integral build so all shared metrics are ready.
void DLPNOCCSD::fold_naf_sources(int rank) {
    if (diagonal_fock_.empty() || !options_.get_bool("DLPNO_NAF")) return;
    size_t saved = 0, count = 0;
    timer_on("DLPNO: fold NAF sources");
#pragma omp parallel for schedule(dynamic, 1) reduction(+:saved,count)
    for (int p = 0; p < diagonal_fock_.size(); ++p) {
        auto& df = diagonal_fock_[p];
        if (df.owner != p || df.rank != rank || !df.naf.size()) continue;
        const auto& metric = *diagonal_fock_[df.metric_owner].metric;
        const size_t q = metric.factor.dim(0);
        if (df.naf.dim(0) != q) continue;
        size_t h = 0;
        int previous = -1;
        for (const auto& run : df.sources) {
            if (run.neighbor == previous) continue;
            previous = run.neighbor;
            h += diagonal_sources_[previous].Qe.dim(1);
        }
        if (!h || h >= q) continue;
        Tensor<double, 2> B("diagonal sources", q, h);
        B.zero();
        size_t end = 0;
        previous = -1;
        for (const auto& [m, row, d, length] : df.sources) {
            const auto& Qe = diagonal_sources_[m].Qe;
            const size_t v = Qe.dim(1);
            if (previous != m) end += v;
            previous = m;
            for (int k = 0; k < length; ++k)
                std::copy_n(Qe.data() + (row+k)*v, v, B.data() + (d+k)*h + end-v);
        }
        metric.whiten_2d_inplace(B);
        saved += (q-h) * df.naf.dim(1);
        ++count;
        df.naf = tensor_gemm<true, false>(B, df.naf, "NAF singles map");
    }
    timer_off("DLPNO: fold NAF sources");
    outfile->Printf("    Rank %d folded NAF maps: %zu, %.3f MiB saved\n", rank, count,
                     saved * sizeof(double) / 1048576.0);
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
    build_density_sources();
    if (!write_qia_pno_) Qma_ij_.resize(n_lmo_pairs);
    if (!write_qab_pno_) Qab_ij_.resize(n_lmo_pairs);

    i_Qa_ij_.clear();
    i_Qk_ij_.clear();
    i_Qa_ij_.resize(n_lmo_pairs);
    i_Qk_ij_.resize(n_lmo_pairs);

    pno_qia_etn_.cleanup();
    pno_qab_etn_.cleanup();
    if (write_qia_pno_) {
        pno_qia_etn_.open_write(dlpno_etn_scratch_path("pno_qia", PSIF_DLPNO_QIA_PNO, this));
    }
    if (write_qab_pno_) {
        pno_qab_etn_.open_write(dlpno_etn_scratch_path("pno_qab", PSIF_DLPNO_QAB_PNO, this));
    }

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

    const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    const bool use_naf = options_.get_bool("DLPNO_NAF");
    const double t_cut_naf = options_.get_double("T_CUT_NAF");
    n_aux_pno_.assign(n_lmo_pairs, 0);

    // Only the selected metric representation is materialized.
    size_t metric_fallbacks = 0;
    const auto metric_fac_ij = pair_metric_factors(metric_mode, memory_ / (50 * sizeof(double)), metric_fallbacks);
    std::vector<SharedTensor2> J_mhalf_ij;
    if (metric_mode == MetricSolveMode::Spectral) J_mhalf_ij = metric_cache_tensor(lmopair_to_ribfs_, true);
    prime_tensor_liveness_tokens(X_pno_);

    size_t naf_orig_sum = 0, naf_kept_sum = 0, naf_domains = 0;
    size_t naf_bytes_saved = 0;

    std::vector<std::string> solve_errors(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : metric_fallbacks, naf_orig_sum, naf_kept_sum, naf_domains, naf_bytes_saved)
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

        const bool build_large = schur_ && somo_augmented_;
        Tensor<double, 2> q_iv_large, q_jv_large;
        if (build_large) {
            q_iv_large = Tensor<double, 2>("q_iv_large", naux_ij, X_pno_large_[ij].dim(1));
            q_jv_large = Tensor<double, 2>("q_jv_large", naux_ij, X_pno_large_[ij].dim(1));
        }
        Tensor<double, 1> q_pair("q_pair", naux_ij);

        Tensor<double, 2> q_io("q_io", naux_ij, nlmo_ij);
        Tensor<double, 2> q_jo("q_jo", naux_ij, nlmo_ij);

        Tensor<double, 2> q_iv("q_iv", naux_ij, npno_ij);
        Tensor<double, 2> q_jv("q_jv", naux_ij, npno_ij);

        Tensor<double, 3> q_ov("q_ov", naux_ij, nlmo_ij, npno_ij);
        Tensor<double, 3> q_vv("q_vv", naux_ij, npno_ij, npno_ij);

        J_ikac_non_proj_[ij].resize(nlmo_ij);
        if (i != j) J_ikac_non_proj_[ji].resize(nlmo_ij);

        K_iakc_non_proj_[ij].resize(nlmo_ij);
        if (i != j) K_iakc_non_proj_[ji].resize(nlmo_ij);

        // Extended PAO domain of ij is formed from the union of PAOs
        // from all interacting k_ij (LMOs k such that ik AND kj form a valid pair)
        std::vector<int> extended_pao_domain = lmopair_to_paos_[ij];
        for (const int k : lmopair_to_lmos_[ij]) {
            extended_pao_domain = merge_lists(extended_pao_domain, lmo_to_paos_[k]);
        }
        const int npao_ext_ij = extended_pao_domain.size();

        if (thread == 0) timer_on("DLPNO-CCSD: Setup Integrals");

        // The strong-pair half transform also supplies the pair's own (Q|ab).
        const auto pao_ij_idx = index_list(extended_pao_domain, lmopair_to_paos_[ij]);
        auto* df = !diagonal_fock_.empty() && diagonal_fock_[ij].owner == ij ? &diagonal_fock_[ij] : nullptr;
        const int npao_v = is_strong_pair ? npao_ext_ij : npao_ij;
        const auto& pao_v = is_strong_pair ? extended_pao_domain : lmopair_to_paos_[ij];
        // Partially transformed q_vv with first index transformed into PNO virtual space,
        // (Q_{ij}|a_{ij} v) = sum_u X_{u a}^{ij} (Q_{ij}|u v).
        Tensor<double, 3> q_vv_partial;
        if (is_strong_pair) q_vv_partial = Tensor<double, 3>("q_vv_partial", naux_ij, npno_ij, npao_v);
        Tensor<double, 2> Q_uv("Q_uv", npao_ij, npao_v);
        Tensor<double, 2> Q_ia_buf("Q_ia_buf", nlmo_ij, npao_ij);
        Tensor<double, 2> Q_ma("Q_ma", nlmo_ij, npno_ij);
        Tensor<double, 2> Q_av("Q_av", npno_ij, npao_v);
        Tensor<double, 2> Q_av_ij;
        if (npao_v != npao_ij) Q_av_ij = Tensor<double, 2>("Q_av_ij", npno_ij, npao_ij);
        Tensor<double, 2> Q_ab("Q_ab", npno_ij, npno_ij);
        Tensor<double, 2> Q_l_buf, Q_l;
        if (build_large) {
            Q_l_buf = Tensor<double, 2>("Q_l_buf", 2, npao_ij);
            Q_l = Tensor<double, 2>("Q_l", 2, X_pno_large_[ij].dim(1));
        }
        const int i_ij = lmopair_to_lmos_dense_[ij][i];
        const int j_ij = lmopair_to_lmos_dense_[ij][j];
        // Translate the packed (u,v) addresses once per RI center, then
        // stream its Q rows. The extended strong-pair block can be rectangular.
        std::vector<int> uv_address(Q_uv.size());
        int previous_center = -1;
        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            const int q = lmopair_to_ribfs_[ij][q_ij];
            const int centerq = ribasis_->function_to_center(q);

            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            const auto& lmos = lmopair_to_lmos_[ij];
            const auto& paos = lmopair_to_paos_[ij];
            q_pair.data()[q_ij] = qij_[q].data()[lmo_dense[i] * qij_[q].dim(1) + lmo_dense[j]];
            gather_df_row(q_io, q_ij, qij_[q], lmo_dense[i], lmos, lmo_dense);
            gather_df_row(q_jo, q_ij, qij_[q], lmo_dense[j], lmos, lmo_dense);
            for (int k = 0; k < nlmo_ij; ++k)
                gather_df_row(Q_ia_buf, k, qia_[q], lmo_dense[lmos[k]], paos, pao_dense);

            if (build_large) {
                // i and j are already present in the gathered pair block.
                std::copy_n(Q_ia_buf.data() + i_ij * npao_ij, npao_ij, Q_l_buf.data());
                std::copy_n(Q_ia_buf.data() + j_ij * npao_ij, npao_ij, Q_l_buf.data() + npao_ij);
                cg::gemm<false, false>(1.0, Q_l_buf, X_pno_large_[ij], 0.0, &Q_l);
                const size_t nlarge = Q_l.dim(1);
                std::copy_n(Q_l.data(), nlarge, q_iv_large.data() + q_ij * nlarge);
                std::copy_n(Q_l.data() + nlarge, nlarge, q_jv_large.data() + q_ij * nlarge);
            }
            cg::gemm<false, false>(1.0, Q_ia_buf, X_pno_[ij], 0.0, &Q_ma);
            ::memcpy(&q_ov(q_ij, 0, 0), Q_ma.data(), static_cast<size_t>(nlmo_ij) * npno_ij * sizeof(double));
            ::memcpy(&q_iv(q_ij, 0), &Q_ma(i_ij, 0), static_cast<size_t>(npno_ij) * sizeof(double));
            ::memcpy(&q_jv(q_ij, 0), &Q_ma(j_ij, 0), static_cast<size_t>(npno_ij) * sizeof(double));

            if (centerq != previous_center) {
                const auto& pairs = riatom_to_pao_pairs_dense_[centerq];
                for (size_t u = 0; u < paos.size(); ++u) {
                    const int a = pao_dense[paos[u]];
                    for (size_t v = 0; v < pao_v.size(); ++v) {
                        const int b = pao_dense[pao_v[v]];
                        uv_address[u * pao_v.size() + v] = a < 0 || b < 0 ? -1 : pairs[local_pao_pair(a, b)];
                    }
                }
                previous_center = centerq;
            }
            const auto* packed = qab_[q].data();
            auto* values = Q_uv.data();
            for (size_t uv = 0; uv < uv_address.size(); ++uv) {
                const int address = uv_address[uv];
                values[uv] = address < 0 ? 0.0 : packed[address];
            }
            cg::gemm<true, false>(1.0, X_pno_[ij], Q_uv, 0.0, &Q_av);
            if (is_strong_pair) {
                ::memcpy(&q_vv_partial(q_ij, 0, 0), Q_av.data(),
                         static_cast<size_t>(npno_ij) * npao_v * sizeof(double));
            }
            if (npao_v == npao_ij) {
                cg::gemm<false, false>(1.0, Q_av, X_pno_[ij], 0.0, &Q_ab);
            } else {
                for (int a = 0; a < npno_ij; ++a) {
                    for (int u = 0; u < npao_ij; ++u) {
                        Q_av_ij.data()[a * npao_ij + u] = Q_av.data()[a * npao_v + pao_ij_idx[u]];
                    }
                }
                cg::gemm<false, false>(1.0, Q_av_ij, X_pno_[ij], 0.0, &Q_ab);
            }
            ::memcpy(&q_vv(q_ij, 0, 0), Q_ab.data(), static_cast<size_t>(npno_ij) * npno_ij * sizeof(double));
        }
        std::vector<int>().swap(uv_address);
        Q_uv = Tensor<double, 2>();

        // (P_{ij}|Q_{ij})^{-1/2} (Q_{ij}|p q)  [or L^{-1} (Q_{ij}|p q) under opt-in Cholesky]
        Tensor<double, 2> q_io_metric, q_jo_metric, q_iv_metric, q_jv_metric;
        if (metric_mode == MetricSolveMode::Spectral) {
            Tensor<double, 2> A_mhalf_local;
            if (!J_mhalf_ij[ij]) {
                const auto A_full = subtensor_rows_and_cols(full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);
                A_mhalf_local = cg::pow(A_full, -0.5, 1.0e-14);
            }
            const Tensor<double, 2>& A_mhalf = J_mhalf_ij[ij] ? *J_mhalf_ij[ij] : A_mhalf_local;

            if (df && df->metric) df->metric->factor = A_mhalf;
            if (build_large) {
                q_iv_large = tensor_gemm<false, false>(A_mhalf, q_iv_large, "q_iv_large");
                q_jv_large = tensor_gemm<false, false>(A_mhalf, q_jv_large, "q_jv_large");
                K_iajb_large_[ij] = tensor_gemm<true, false>(q_iv_large, q_jv_large, "K_iajb_large");
                if (i != j) K_iajb_large_[ji] = transpose_tensor(K_iajb_large_[ij], "K_iajb_large");
            }
            Tensor<double, 1> q_pair_t("q_pair_t", naux_ij);
            cg::einsum("P <- PQ ; Q", 0.0, &q_pair_t, 1.0, A_mhalf, q_pair);
            q_pair = std::move(q_pair_t);
            q_io = tensor_gemm<false, false>(A_mhalf, q_io, "q_io");
            q_jo = tensor_gemm<false, false>(A_mhalf, q_jo, "q_jo");
            q_iv = tensor_gemm<false, false>(A_mhalf, q_iv, "q_iv");
            q_jv = tensor_gemm<false, false>(A_mhalf, q_jv, "q_jv");

            // Strong pairs also need (P_{ij}|Q_{ij})^{-1} (Q_{ij}|m_{ij}i) and (Q_{ij}|a_{ij}i) for
            // non-projected J_ikac/K_iakc; applying A_mhalf a second time avoids an O(N_aux^3) dgesv.
            if (is_strong_pair) {
                q_io_metric = tensor_gemm<false, false>(A_mhalf, q_io, "q_io_metric");
                q_iv_metric = tensor_gemm<false, false>(A_mhalf, q_iv, "q_iv_metric");
                if (i != j) {
                    q_jo_metric = tensor_gemm<false, false>(A_mhalf, q_jo, "q_jo_metric");
                    q_jv_metric = tensor_gemm<false, false>(A_mhalf, q_jv, "q_jv_metric");
                }
            }
            {
                Tensor<double, 3> q_ov_t("q_ov", naux_ij, nlmo_ij, npno_ij);
                TensorView<double, 2> q_ov_2d(q_ov.data(), Dim<2>{naux_ij, nlmo_ij * npno_ij});
                TensorView<double, 2> q_ov_t_2d(q_ov_t.data(), Dim<2>{naux_ij, nlmo_ij * npno_ij});
                cg::gemm<false, false>(1.0, A_mhalf, q_ov_2d, 0.0, &q_ov_t_2d);
                q_ov = std::move(q_ov_t);
            }
            {
                Tensor<double, 3> q_vv_t("q_vv", naux_ij, npno_ij, npno_ij);
                TensorView<double, 2> q_vv_2d(q_vv.data(), Dim<2>{naux_ij, npno_ij * npno_ij});
                TensorView<double, 2> q_vv_t_2d(q_vv_t.data(), Dim<2>{naux_ij, npno_ij * npno_ij});
                cg::gemm<false, false>(1.0, A_mhalf, q_vv_2d, 0.0, &q_vv_t_2d);
                q_vv = std::move(q_vv_t);
            }
        } else {
            LocalMetricFactor local_fac;
            const auto* cached = metric_fac_ij.empty() ? nullptr : metric_fac_ij[ij].get();
            if (!cached) {
                const auto A_full = subtensor_rows_and_cols(full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);
                local_fac = LocalMetricFactor::build(A_full, metric_mode);
                if (local_fac.fell_back) metric_fallbacks++;
            }
            const auto& fac = cached ? *cached : local_fac;

            if (build_large) {
                fac.whiten_2d_inplace(q_iv_large);
                fac.whiten_2d_inplace(q_jv_large);
                K_iajb_large_[ij] = tensor_gemm<true, false>(q_iv_large, q_jv_large, "K_iajb_large");
                if (i != j) K_iajb_large_[ji] = transpose_tensor(K_iajb_large_[ij], "K_iajb_large");
            }
            fac.whiten_1d_inplace(q_pair);
            fac.whiten_2d_inplace(q_io);
            fac.whiten_2d_inplace(q_jo);
            fac.whiten_2d_inplace(q_iv);
            fac.whiten_2d_inplace(q_jv);
            if (is_strong_pair) {
                q_io_metric = fac.solve_from_whitened(q_io, "q_io_metric");
                q_iv_metric = fac.solve_from_whitened(q_iv, "q_iv_metric");
                if (i != j) {
                    q_jo_metric = fac.solve_from_whitened(q_jo, "q_jo_metric");
                    q_jv_metric = fac.solve_from_whitened(q_jv, "q_jv_metric");
                }
            }
            if (df && df->metric) *df->metric = fac;
            fac.whiten_3d_inplace(q_ov);
            fac.whiten_3d_inplace(q_vv);
        }

        // Joint Natural Auxiliary Function (NAF) compression of all whitened
        // blocks sharing auxiliary domain Q_ij (q_*_metric stays in full naux_ij for raw qia/qab contractions).
        size_t eff_naux_ij = static_cast<size_t>(naux_ij);
        if (use_naf) {
            std::vector<Tensor<double, 1>*> b1 = {&q_pair};
            std::vector<Tensor<double, 2>*> b2 = {&q_io, &q_jo, &q_iv, &q_jv};
            std::vector<Tensor<double, 3>*> b3 = {&q_ov, &q_vv};
            // Do not change the NAF selection when changing the singles space.
            Tensor<double, 2> retained;
            eff_naux_ij = compress_df_blocks_naf(b1, b2, b3, t_cut_naf, df ? &retained : nullptr);
            if (df) df->naf = std::move(retained);
            naf_orig_sum += static_cast<size_t>(naux_ij);
            naf_kept_sum += eff_naux_ij;
            naf_domains += 1;
            if (is_strong_pair && eff_naux_ij < static_cast<size_t>(naux_ij)) {
                const size_t dropped = static_cast<size_t>(naux_ij) - eff_naux_ij;
                const size_t cols = static_cast<size_t>(nlmo_ij) * npno_ij + static_cast<size_t>(npno_ij) * npno_ij +
                                    (i == j ? 1 : 2) * (static_cast<size_t>(nlmo_ij) + static_cast<size_t>(npno_ij));
                naf_bytes_saved += dropped * cols * sizeof(double);
            }
        }
        n_aux_pno_[ij] = eff_naux_ij;
        if (i != j) n_aux_pno_[ji] = eff_naux_ij;

        if (thread == 0) timer_off("DLPNO-CCSD: Setup Integrals");

        if (is_strong_pair) {

            if (thread == 0) timer_on("DLPNO-CCSD: J_ikac integrals");

            Tensor<double, 3> K_iovv_partial("K_iovv_partial", nlmo_ij, npno_ij, npao_ext_ij);
            Tensor<double, 3> K_jovv_partial;
            {
                TensorView<double, 2> q_vvp_2d(q_vv_partial.data(), Dim<2>{naux_ij, npno_ij * npao_ext_ij});
                TensorView<double, 2> K_io_2d(K_iovv_partial.data(), Dim<2>{nlmo_ij, npno_ij * npao_ext_ij});
                cg::gemm<true, false>(1.0, q_io_metric, q_vvp_2d, 0.0, &K_io_2d);
                if (i != j) {
                    K_jovv_partial = Tensor<double, 3>("K_jovv_partial", nlmo_ij, npno_ij, npao_ext_ij);
                    TensorView<double, 2> K_jo_2d(K_jovv_partial.data(), Dim<2>{nlmo_ij, npno_ij * npao_ext_ij});
                    cg::gemm<true, false>(1.0, q_jo_metric, q_vvp_2d, 0.0, &K_jo_2d);
                }
            }
            q_vv_partial = Tensor<double, 3>();

            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                const int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];

                const auto idx_kj = index_list(extended_pao_domain, lmopair_to_paos_[kj]);
                Tensor<double, 2> K_slice("K_iovv_slice", npno_ij, idx_kj.size());
                for (int a = 0; a < npno_ij; ++a) {
                    for (size_t v = 0; v < idx_kj.size(); ++v) {
                        K_slice(a, v) = K_iovv_partial(k_ij, a, idx_kj[v]);
                    }
                }
                J_ikac_non_proj_[ij][k_ij] = tensor_gemm<false, false>(K_slice, X_pno_[kj], "J_ikac");

                if (i != j) {
                    const auto idx_ik = index_list(extended_pao_domain, lmopair_to_paos_[ik]);
                    Tensor<double, 2> Kj_slice("K_jovv_slice", npno_ij, idx_ik.size());
                    for (int a = 0; a < npno_ij; ++a) {
                        for (size_t v = 0; v < idx_ik.size(); ++v) {
                            Kj_slice(a, v) = K_jovv_partial(k_ij, a, idx_ik[v]);
                        }
                    }
                    J_ikac_non_proj_[ji][k_ij] = tensor_gemm<false, false>(Kj_slice, X_pno_[ik], "J_ikac");
                } // end if
            } // end for

            if (thread == 0) timer_off("DLPNO-CCSD: J_ikac integrals");

            if (thread == 0) timer_on("DLPNO-CCSD: K_iakc integrals");

            // Compute (i k_{ij} | a_{ij} b_{kj}) integrals through density-fitting (exchange ordering).
            // K_{ik}^{ab} = (i a_{ij} | k_{ij} b_{kj}), with b transformed from the PAOs to the PNOs of kj.
            std::vector<int> center_q(naux_ij);
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                center_q[q_ij] = ribasis_->function_to_center(lmopair_to_ribfs_[ij][q_ij]);
            }
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                for (const int pair : {ij, ji}) {
                    const int kj = pair == ij ? i_j_to_ij_[k][j] : i_j_to_ij_[i][k];
                    const auto& Q_ia = pair == ij ? q_iv_metric : q_jv_metric;
                    const auto& paos_kj = lmopair_to_paos_[kj];
                    Tensor<double, 2> Q_kv("Q_kv", naux_ij, paos_kj.size());
                    for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                        const int q = lmopair_to_ribfs_[ij][q_ij];
                        const int centerq = center_q[q_ij];
                        const int k_sparse = riatom_to_lmos_ext_dense_[centerq][k];
                        gather_df_row(Q_kv, q_ij, qia_[q], k_sparse, paos_kj, riatom_to_paos_ext_dense_[centerq]);
                    }
                    K_iakc_non_proj_[pair][k_ij] = tensor_overlap(Q_ia, Q_kv, X_pno_[kj], "K_iakc");
                    if (i == j) break;
                }
            }

            if (thread == 0) timer_off("DLPNO-CCSD: K_iakc integrals");

        } // end if

        if (thread == 0) timer_on("DLPNO-CCSD: Contract Integrals");

        K_mibj_[ij] = tensor_gemm<true, false>(q_io, q_jv, "K_mibj");
        J_ijmb_[ij] = Tensor<double, 2>("J_ijmb", nlmo_ij, npno_ij);
        K_ivvv_[ij] = Tensor<double, 3>("K_ivvv", npno_ij, npno_ij, npno_ij);
        cg::einsum("ma <- Q ; Qma", 0.0, &J_ijmb_[ij], 1.0, q_pair, q_ov);
        cg::einsum("eab <- Qe ; Qab", 0.0, &K_ivvv_[ij], 1.0, q_iv, q_vv);

        L_mibj_[ij] = Tensor<double, 2>(K_mibj_[ij]);

        if (i != j) {
            K_mibj_[ji] = tensor_gemm<true, false>(q_jo, q_iv, "K_mibj");
            J_ijmb_[ji] = Tensor<double, 2>(J_ijmb_[ij]);
            K_ivvv_[ji] = Tensor<double, 3>("K_ivvv", npno_ij, npno_ij, npno_ij);
            cg::einsum("eab <- Qe ; Qab", 0.0, &K_ivvv_[ji], 1.0, q_jv, q_vv);

            cg::scale(2.0, &L_mibj_[ij]);
            cg::axpy(-1.0, K_mibj_[ji], &L_mibj_[ij]);
            L_mibj_[ji] = Tensor<double, 2>(K_mibj_[ji]);
            cg::scale(2.0, &L_mibj_[ji]);
            cg::axpy(-1.0, L_mibj_[ij], &L_mibj_[ji]);
        }

        if (!diagonal_fock_.empty() && diagonal_fock_[ij].owner >= 0) diagonal_fock_[ij].Qij = std::move(q_pair);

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
                Qma_ij_[ij] = std::move(q_ov);
            } else if (q_ov.size() > 0) {
                pno_qia_etn_.write("QIA_" + std::to_string(ij), q_ov);
            }
        }

        if (is_strong_pair) {
            if (!write_qab_pno_) {
                Qab_ij_[ij] = std::move(q_vv);
            } else if (q_vv.size() > 0) {
                pno_qab_etn_.write("QAB_" + std::to_string(ij), q_vv);
            }
        }

        // K_iajb.  recompute_pnos() built this *before* the SOMOs were appended to the PNO
        // space, so in the open-shell case the cached copy still has the pre-augmentation
        // dimensions (and is missing the (i a | j s) / (i s | j t) blocks entirely).  Rebuild
        // it here from the symmetrically fitted DF integrals of the current (augmented) basis.
        if (somo_augmented_) {
            K_iajb_[ij] = tensor_gemm<true, false>(q_iv, q_jv, "K_iajb");
            if (i != j) K_iajb_[ji] = transpose_tensor(K_iajb_[ij], "K_iajb");
        }

        // L_iajb
        L_iajb_[ij] = spin_adapt_pair(K_iajb_[ij], "L_iajb");
        if (i != j) {
            L_iajb_[ji] = transpose_tensor(L_iajb_[ij], "L_iajb");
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
    check_parallel_errors(solve_errors);

    if (metric_mode != MetricSolveMode::Cholesky || metric_fallbacks > 0) {
        outfile->Printf("    Auxiliary Metric Solve           = %s (fallbacks: %zu)\n",
                        options_.get_str("DLPNO_METRIC_SOLVE").c_str(), metric_fallbacks);
    }
    if (use_naf && naf_domains > 0) {
        const double avg_orig = static_cast<double>(naf_orig_sum) / naf_domains;
        const double avg_kept = static_cast<double>(naf_kept_sum) / naf_domains;
        outfile->Printf("    Pair NAF Compression (T_CUT=%.2e): avg %.1f -> %.1f (%.1f%% retained, %.2f MB saved)\n",
                        t_cut_naf, avg_orig, avg_kept, 100.0 * avg_kept / std::max(1.0, avg_orig),
                        static_cast<double>(naf_bytes_saved) / (1024.0 * 1024.0));
    }

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif
    if (write_qia_pno_) pno_qia_etn_.finish_writes_and_open_readers(nthreads);
    if (write_qab_pno_) pno_qab_etn_.finish_writes_and_open_readers(nthreads);

    fold_naf_sources(2);
    if (!diagonal_sources_.empty()) {
        size_t raw = 0, metric = 0, naf = 0;
        for (const auto& src : diagonal_sources_) raw += src.Qe.size();
        for (const auto& df : diagonal_fock_) {
            if (df.metric) metric += df.metric->factor.size();
            naf += df.naf.size();
        }
        outfile->Printf("    Pair Coulomb storage [GiB]: raw %.6f, metrics %.6f, NAF %.6f\n",
                        raw * sizeof(double) * BYTES_TO_GIB, metric * sizeof(double) * BYTES_TO_GIB,
                        naf * sizeof(double) * BYTES_TO_GIB);
    }
    prime_tensor_liveness_tokens(Qma_ij_);
    prime_tensor_liveness_tokens(Qab_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(K_iajb_);
    prime_tensor_liveness_tokens(L_iajb_);
    prime_tensor_liveness_tokens(K_mibj_);
    prime_tensor_liveness_tokens(J_ijmb_);
    prime_tensor_liveness_tokens(L_mibj_);
    prime_tensor_liveness_tokens(J_ikac_non_proj_);
    prime_tensor_liveness_tokens(K_iakc_non_proj_);
}

void DLPNOCCSD::project_t1() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_ia_);
    // Step 1: Create T_n intermediate (Jiang Eq. 70)
    // T_{n_{ij}}^{a_{ij}} = S(a_{ij}, a_{nn}) T_{n}^{a_{nn}}
    // n_{ij} is all n such that in and jn form valid pairs
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        T_n_ij_[ij] = Tensor<double, 2>("T_n_ij", nlmo_ij, npno_ij);
        T_n_ij_[ij].zero();

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int nn = i_j_to_ij_[n][n];

            // (a_{ij}, a_{nn}) (a_{nn}) -> (a_{ij})
            auto row = T_n_ij_[ij](n_ij, All);
            cg::einsum("a <- ap ; p", 0.0, &row, 1.0, stored_pno_overlap(ij, nn), T_ia_[n]);
        } // end n_ij
    } // end ij
    prime_tensor_liveness_tokens(T_n_ij_);
}

void DLPNOCCSD::t1_ints() {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: T1 Ints");

    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(i_Qa_ij_);

#pragma omp parallel
    {
    auto& t1_df_tpl = worker_graphs().t1_df_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        const int npno_ij = n_pno_[ij];
        const int i_ij = lmopair_to_lmos_dense_[ij][i];

        // These are only needed to be computed over strong pairs
        if (!need_pair_integrals(i, j)) continue;

        i_Qk_t1_[ij] = Tensor<double, 2>(i_Qk_ij_[ij]);
        i_Qa_t1_[ij] = Tensor<double, 2>(i_Qa_ij_[ij]);

        Tensor<double, 3> qma_buf, qab_buf;
        const auto& Qma = QIA_PNO(ij, qma_buf);
        const auto& Qab = QAB_PNO(ij, qab_buf);
        Tensor<double, 1> t_i("t_i", npno_ij);
        std::memcpy(t_i.data(), &T_n_ij_[ij](i_ij, 0), static_cast<size_t>(npno_ij) * sizeof(double));

        // => Jiang Eqs. 91--92 via reusable symbolic CcsdT1DressDfGraph <= //
        // Eq. 91: \widetilde{B}^{Q}_{ki} = B^{Q}_{ki} + B^{Q}_{ka} T_{i}^{a}
        // Eq. 92: \widetilde{B}^{Q}_{ai} = B^{Q}_{ai} - T_{k}^{a} \widetilde{B}^{Q}_{ki} + B^{Q}_{ab} T_{i}^{b}
        // (The final mixed product -T_{k}^{a} B^{Q}_{kb} T_{i}^{b} is already folded into \widetilde{B}^{Q}_{ki}.)
        t1_df_tpl.run(Qma, Qab, T_n_ij_[ij], t_i, i_Qk_t1_[ij], i_Qa_t1_[ij]);
    }
    } // end omp parallel

    prime_tensor_liveness_tokens(i_Qk_t1_);
    prime_tensor_liveness_tokens(i_Qa_t1_);
    timer_off("DLPNO-CCSD: T1 Ints");
}

// Jiang Eqs. 98--101. Form v_m(Q) once in the diagonal PNO frame, then
// rho_D = U_D^T W_D sum_{m in D} v_m(Q_D). With no source, allocate seeds.
DLPNOCCSD::SinglesList DLPNOCCSD::diagonal_density(const SinglesList* alpha, const SinglesList* beta) const {
    SinglesList rho(diagonal_fock_.size());
    if (rho.empty()) return rho;
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = nalpha_ - nbeta_;
    SinglesList v_m(alpha ? diagonal_sources_.size() : 0);
    SinglesList singles(options_.get_bool("DLPNO_NAF") ? v_m.size() : 0);
#pragma omp parallel for schedule(dynamic, 1) if(alpha)
    for (int m = 0; m < v_m.size(); ++m) {
        const auto& src = diagonal_sources_[m];
        if (src.auxiliary.empty()) continue;
        const int v = src.Qe.dim(1);
        Tensor<double, 1> t("t_m_e_mm", v);
        for (int e = 0; e < v; ++e) {
            const double a = e < v - nsomo ? (*alpha)[m].data()[e] : 0.0;
            t.data()[e] = beta ? a + (m < nbocc ? (*beta)[m].data()[e] : 0.0) : 2.0 * a;
        }
        bool need_raw = singles.empty();
        if (!need_raw) {
            for (const auto& run : src.domains) {
                const auto& df = diagonal_fock_[run.neighbor];
                if (!df.naf.size() || df.naf.dim(0) == diagonal_fock_[df.metric_owner].metric->factor.dim(0)) {
                    need_raw = true;
                    break;
                }
            }
        }
        if (need_raw) {
            v_m[m] = Tensor<double, 1>("v_m", src.auxiliary.size());
            cg::einsum("Q <- Qe ; e", 0.0, &v_m[m], 1.0, src.Qe, t);
        }
        if (!singles.empty()) singles[m] = std::move(t);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < diagonal_fock_.size(); ++p) {
        const auto& df = diagonal_fock_[p];
        if (df.owner != p) continue;
        const auto& metric = *diagonal_fock_[df.metric_owner].metric;
        const size_t q = metric.factor.dim(0);
        if (!alpha) {
            rho[p] = Tensor<double, 1>("drho_Q", df.naf.size() ? df.naf.dim(1) : q);
            rho[p].zero();
            continue;
        }
        if (df.naf.size() && df.naf.dim(0) < q) {
            Tensor<double, 1> packed("t_me", df.naf.dim(0));
            size_t offset = 0;
            int previous = -1;
            for (const auto& run : df.sources) {
                if (run.neighbor == previous) continue;
                previous = run.neighbor;
                const auto& t = singles[previous];
                std::copy_n(t.data(), t.size(), packed.data() + offset);
                offset += t.size();
            }
            rho[p] = Tensor<double, 1>("rho_NAF", df.naf.dim(1));
            cg::einsum("P <- eP ; e", 0.0, &rho[p], 1.0, df.naf, packed);
            continue;
        }
        Tensor<double, 1> raw("rho_Q", q);
        raw.zero();
        for (const auto& [m, row, d, length] : df.sources) {
            const auto* src = v_m[m].data() + row;
            for (int k = 0; k < length; ++k) raw.data()[d + k] += src[k];
        }
        metric.whiten_1d_inplace(raw);
        if (df.naf.size()) {
            rho[p] = Tensor<double, 1>("rho_NAF", df.naf.dim(1));
            cg::einsum("P <- QP ; Q", 0.0, &rho[p], 1.0, df.naf, raw);
        } else {
            rho[p] = std::move(raw);
        }
    }
    prime_tensor_liveness_tokens(rho);
    return rho;
}

void DLPNOCCSD::t1_fock() {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: T1 Fock");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(T_ia_);

    // => Step 1: Dressing over the contracted indices <= //

    Tensor<double, 2> Fij_bar(F_lmo_); // (i, j)
    Fkc_bar_.clear();
    Fkc_bar_.resize(n_lmo_pairs); // (k_{ij}, c_{ij})
    std::vector<Tensor<double, 1>> Fai_bar(naocc); // (a_{ii})
    std::vector<Tensor<double, 2>> Fab_bar(n_lmo_pairs); // (a_{ij}, b_{ij})

    rho_Q_ = diagonal_density(&T_ia_);
    const auto& rho = rho_Q_;
#pragma omp parallel
    {
    auto& fock_diag_tpl = worker_graphs().fock_diag_tpl;
    auto& fock_offdiag_tpl = worker_graphs().fock_offdiag_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        const int npno_ij = n_pno_[ij];

        // Partially dress Fij (Jiang Eq. 98)
        // \overline{F}_{ij} = f_{ij} + [2(ij|kc) - (ic|kj)] T_{k}^{c} =>
        // \overline{F}_{ij} = f_{ij} + [2J_{ij}^{kc} - K_{ji}^{kc})] T_{k}^{c}
        Fij_bar(i, j) += rho.empty() ? 2.0 * cg::dot(T_n_ij_[ij], J_ijmb_[ij])
                                     : cg::dot(diagonal_fock_[i <= j ? ij : ji].Qij, rho[diagonal_fock_[ij].owner]);
        Fij_bar(i, j) -= cg::dot(T_n_ij_[ij], K_mibj_[ji]);

        if (i > j || (!lambda_requested_ && !need_pair_integrals(i, j))) continue;

        // Partially dress Fia and Fab (Jiang Eq. 99 and 101)
        // \overline{F}_{kc} = f_{kc} + [2(kc|me) - (ke|mc)] T_{m}^{e}
        // In closed-shell RHF reference, f_{kc} is zero
        const auto F_ov_pao = subtensor_rows_and_cols(F_lmo_pao_, lmopair_to_lmos_[ij], lmopair_to_paos_[ij]);
        Fkc_bar_[ij] = tensor_gemm<false, false>(F_ov_pao, X_pno_[ij], "Fkc_bar"); // (k, c)

        // \overline{F}_{ab} = f_{ab} + [2(ab|me) - (ae|mb)] T_{m}^{e}
        // In canonical PNO representation, f_{ab} is diagonal
        Fab_bar[ij] = Tensor<double, 2>("Fab_bar", npno_ij, npno_ij);
        Fab_bar[ij].zero();
        for (int a = 0; a < npno_ij; ++a) Fab_bar[ij](a, a) = e_pno_[ij](a);

        // Partially dress Fai (Jiang Eq. 100)
        if (i == j) {
            // \overline{F}_{ai} = f_{ai} + [2(ai|me) - (ae|mi)] T_{m}^{e}
            // In closed-shell RHF reference, f_{kc} is zero
            const auto F_i_pao = subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>(1, i), lmopair_to_paos_[ij]);
            const auto F_i_pno = tensor_gemm<false, false>(F_i_pao, X_pno_[ij]);
            Fai_bar[i] = Tensor<double, 1>("Fai_bar", npno_ij);
            for (int a = 0; a < npno_ij; ++a) Fai_bar[i](a) = F_i_pno(0, a);
        }

        {
            Tensor<double, 3> qma_buf, qab_buf;
            const auto& Qma = QIA_PNO(ij, qma_buf);
            const auto& Qab = QAB_PNO(ij, qab_buf);

            // The same spin-summed density dresses Fkc, Fab and Fai.
            // Exchange continues to use T_n in the target pair frame.
            Tensor<double, 1> projected;
            if (rho.empty()) {
                projected = Tensor<double, 1>("rho_Q", Qma.dim(0));
                cg::einsum("Q <- me ; Qme", 0.0, &projected, 2.0, T_n_ij_[ij], Qma);
            }
            const auto& density_q = rho.empty() ? projected : rho[diagonal_fock_[ij].owner];
            if (i == j) {
                fock_diag_tpl.execute_bound("Qma", Qma, "Qab", Qab, "density_q", density_q,
                                            "T_n", T_n_ij_[ij], "Fkc_bar", Fkc_bar_[ij],
                                            "Fab_bar", Fab_bar[ij], "i_Qa", i_Qa_ij_[ij],
                                            "i_Qk", i_Qk_ij_[ij], "Fai_bar", Fai_bar[i]);
            } else {
                fock_offdiag_tpl.execute_bound("Qma", Qma, "Qab", Qab, "density_q", density_q,
                                               "T_n", T_n_ij_[ij], "Fkc_bar", Fkc_bar_[ij],
                                               "Fab_bar", Fab_bar[ij]);
            }
        }
    } // end ij
    } // end omp parallel

    // => Step 2: Dressing over the free/non-contracted indices <= //

    Fkj_ = Fij_bar;

    Fkc_.clear();
    Fai_.clear();
    Fab_.clear();

    // Jiang Eq. 95. Only the final projection of L_ik T_k depends on j.
    std::vector<Tensor<double, 1>> L_ik_T_k(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const int k = ij_to_i_j_[ik].second;
        const int kk = i_j_to_ij_[k][k];
        L_ik_T_k[ik] = Tensor<double, 1>("L_ik_T_k", n_pno_[ik]);
        Tensor<double, 1> T_k("T_k", n_pno_[ik]);
        cg::einsum("c <- cp ; p", 0.0, &T_k, 1.0, stored_pno_overlap(ik, kk), T_ia_[k]);
        cg::einsum("a <- ac ; c", 0.0, &L_ik_T_k[ik], 1.0, L_iajb_[ik], T_k);
    }

    Fkc_.resize(n_lmo_pairs);
    Fai_.resize(naocc);
    Fab_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int jj = i_j_to_ij_[j][j];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        // Fully dress Fkj matrices (Jiang Eq. 94)
        // \widetilde{F}_{ij} = \overline{F}_{ij} (initialized earlier) + \overline{F}_{ic} T_{j}^{c}
        const int i_jj = lmopair_to_lmos_dense_[jj][i];
        Fkj_(i, j) += cg::dot(Fkc_bar_[jj](i_jj, All), T_ia_[j]);

        // Fkc matrices (Jiang Eq. 95)
        // (built separately since \overline{F}_{kc} intermediate is NOT built over weak pairs)
        // \widetilde{F}_{ia} = \overline{F}_{ia} = f_{ia} + [2(ia|kc) - (ic|ka)] T_{k}^{c}
        // => L_{ik}^{ac} T_{k}^{c}
        const auto F_i_pao = subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>(1, i), lmopair_to_paos_[ij]);
        const auto F_i_pno = tensor_gemm<false, false>(F_i_pao, X_pno_[ij]);
        Fkc_[ij] = Tensor<double, 1>("Fkc", npno_ij);
        for (int a = 0; a < npno_ij; ++a) Fkc_[ij](a) = F_i_pno(0, a);

        for (const int k : lmopair_to_lmos_[ij]) {
            const int ik = i_j_to_ij_[i][k];
            cg::einsum("a <- ap ; p", 1.0, &Fkc_[ij], 1.0, stored_pno_overlap(ij, ik), L_ik_T_k[ik]);
        }

        // The rest of these quantities need only to be computed over strong pairs
        // i <= j is only needed due to the equivalence of PNO domains ij and ji
        if (!need_pair_integrals(i, j) || i > j) continue;

        // Fully dress Fab matrices (Jiang Eq. 97)
        // \widetilde{F}_{ab} = \overline{F}_{ab} - T_{k}^{a} \overline{F}_{kb}
        Fab_[ij] = Tensor<double, 2>(Fab_bar[ij]);
        cg::axpy(-1.0, tensor_gemm<true, false>(T_n_ij_[ij], Fkc_bar_[ij]), &Fab_[ij]);

        // Fully dress Fai matrices (Jiang Eq. 96)
        // \widetilde{F}_{ai} = \overline{F}_{ai} - T_{k}^{a} \overline{F}_{ki}
        // + \overline{F}_{ab} T_{i}^{b} - T_{k}^{a} \overline{F}_{kb} T_{i}^{b}
        if (i == j) {
            Fai_[i] = Tensor<double, 1>(Fai_bar[i]);
            cg::einsum("a <- ab ; b", 1.0, &Fai_[i], 1.0, Fab_[ij], T_ia_[i]);
            Tensor<double, 1> F_ki("F_ki", nlmo_ij);
            for (int k_i = 0; k_i < nlmo_ij; ++k_i) {
                F_ki(k_i) = Fij_bar(lmopair_to_lmos_[ij][k_i], i);
            }
            cg::einsum("a <- ka ; k", 1.0, &Fai_[i], -1.0, T_n_ij_[ij], F_ki);
        } // end i == j
    }

    prime_tensor_liveness_tokens(Fkc_);
    prime_tensor_liveness_tokens(Fai_);
    prime_tensor_liveness_tokens(Fab_);
    prime_tensor_liveness_tokens(Fkc_bar_);
    timer_off("DLPNO-CCSD: T1 Fock");
}

std::vector<Tensor<double, 2>> DLPNOCCSD::compute_beta() {
    ensure_worker_graphs();
    timer_on("DLPNO-CCSD: beta");

    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(i_Qk_t1_);
    prime_tensor_liveness_tokens(T_iajb_);

    // Jiang Eq. 82
    // \beta_{ij}^{kl} = \widetilde{B}^{Q}_{ki} \widetilde{B}^{Q}_{lj} + t_{ij}^{cd} B^{Q}_{kc} B^{Q}_{ld}
    std::vector<Tensor<double, 2>> beta(n_lmo_pairs); // Stored as n_lmo_pairs * (nlmo_ij, nlmo_ij)

#pragma omp parallel
    {
    auto& beta_diag_tpl = worker_graphs().beta_diag_tpl;
    auto& beta_offdiag_tpl = worker_graphs().beta_offdiag_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        // This only needs to be computed over strong pairs
        if (!need_pair_integrals(i, j)) continue;
        if (i > j && !lambda_requested_) continue;  // Eq. 77 reads only i <= j. Lambda needs both.

        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        beta[ij] = Tensor<double, 2>("beta", nlmo_ij, nlmo_ij);

        Tensor<double, 3> qma_buf;
        const auto& Qma = QIA_PNO(ij, qma_buf);

        // Jiang Eqs. 82a--b via reusable symbolic CcsdBetaOoooGraph
        if (i == j) {
            beta_diag_tpl.execute_bound("q_ik", i_Qk_t1_[ij], "Qma", Qma,
                                        "T2", T_iajb_[ij], "beta", beta[ij]);
        } else {
            beta_offdiag_tpl.execute_bound("q_ik", i_Qk_t1_[ij], "q_jk", i_Qk_t1_[ji],
                                           "Qma", Qma,
                                           "T2", T_iajb_[ij], "beta", beta[ij]);
        }
    }
    } // end omp parallel

    timer_off("DLPNO-CCSD: beta");

    return beta;
}

// Jiang Eqs. 83c, 84c and 89 share M_kl = T_n^kl K_kl (Turney review, item 3).
DLPNOCCSD::PairMatrices DLPNOCCSD::singles_times_K() const {
    PairMatrices M(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t kl = 0; kl < M.size(); ++kl)
        M[kl] = tensor_gemm<false, false>(T_n_ij_[kl], K_iajb_[kl]);
    return M;
}

// Jiang Eq. 85. Both orders have the same PNO basis. Sum the two U K^T
// products before projecting into any target domain (Turney review, item 1).
DLPNOCCSD::PairMatrices DLPNOCCSD::virtual_fock_products() const {
    PairMatrices products(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t kl = 0; kl < products.size(); ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;
        products[kl] = tensor_gemm<false, true>(Tt_iajb_[kl], K_iajb_[kl]);
        if (k != l) {
            const int lk = ij_to_ji_[kl];
            cg::gemm<false, true>(1.0, Tt_iajb_[lk], K_iajb_[lk], 1.0, &products[kl]);
        }
    }
    return products;
}

// Share S(ij,kl) between B (Jiang Eq. 77) and the virtual Fock matrix
// (Eq. 85). Lambda needs only the latter. Count diagonal pairs once.
void DLPNOCCSD::project_pair_products(int ij, const PairMatrices& products, Tensor<double, 2>& F,
                                      const Tensor<double, 2>* beta, Tensor<double, 2>* R) const {
    std::vector<int> paos;
    const auto S_ij = half_transform_overlap(ij, paos);
    const auto& lmos = lmopair_to_lmos_[ij];
    for (size_t k_ij = 0; k_ij < lmos.size(); ++k_ij) {
        const int k = lmos[k_ij];
        for (size_t l_ij = 0; l_ij < lmos.size(); ++l_ij) {
            const int l = lmos[l_ij];
            if (k > l) continue;
            const int kl = i_j_to_ij_[k][l];
            if (kl == -1) continue;

            Tensor<double, 2> scratch;
            const auto& S = pair_overlap(ij, kl, scratch, S_ij, paos);
            if (beta) {
                // S (beta_kl T_kl + beta_lk T_lk) S^T
                Tensor<double, 2> X(T_iajb_[kl]);
                cg::scale((*beta)(k_ij, l_ij), &X);
                if (k != l) cg::axpy((*beta)(l_ij, k_ij), T_iajb_[ij_to_ji_[kl]], &X);
                cg::axpy(1.0, tensor_project(S, X, false), R);
            }
            cg::axpy(-1.0, tensor_project(S, products[kl], false), &F);
        }
    }
}

std::vector<Tensor<double, 2>> DLPNOCCSD::compute_gamma(const PairMatrices& singles_K) {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: gamma");

    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(J_ijmb_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(T_iajb_);
    prime_tensor_liveness_tokens(T_ia_);

    // Jiang Eq. 83
    // \gamma_{ki}^{ac} = -t_{l}^{a} (ki|lc) + t_{i}^{b} (kb|ac) - t_{i}^{b} (kb|lc) t_{l}^{a} - 0.5 t_{li}^{ad} (kd|lc)
    std::vector<Tensor<double, 2>> gamma(n_lmo_pairs);

#pragma omp parallel
    {
    auto& gamma_local_tpl = worker_graphs().gamma_local_tpl;
    auto& gamma_dring_tpl = worker_graphs().gamma_dring_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];

        const int npno_ki = n_pno_[ki];

        gamma[ki] = Tensor<double, 2>("gamma", npno_ki, npno_ki);

        // Jiang Eq. 83a \gamma_{ki}^{ac} -= t_{l}^{a} (ki|lc)
        // Jiang Eq. 83b \gamma_{ki}^{ac} += t_{i}^{b} (kb|ac)
        {
            const auto& S_ki_ii = stored_pno_overlap(ki, ii);
            gamma_local_tpl.execute_bound("T_n", T_n_ij_[ki], "J_ijmb", J_ijmb_[ki],
                                          "S_ki_ii", S_ki_ii, "T_i", T_ia_[i],
                                          "K_ivvv", K_ivvv_[ki], "gamma", gamma[ki]);
        }

        // Jiang Eq. 83c \gamma_{ki}^{ac} -= t_{i}^{b} (kb|lc) t_{l}^{a}
        Tensor<double, 2> W("W_ki", T_n_ij_[ki].dim(0), npno_ki);
        for (const int l : lmopair_to_lmos_[ki]) {
            const int kl = i_j_to_ij_[k][l];
            auto row = W(lmopair_to_lmos_dense_[ki][l], All);
            const auto M_i = singles_K[kl](lmopair_to_lmos_dense_[kl][i], All);
            cg::einsum("c <- cd ; d", 0.0, &row, 1.0, stored_pno_overlap(ki, kl), M_i);
        }
        cg::gemm<true, false>(-1.0, T_n_ij_[ki], W, 1.0, &gamma[ki]);

        // Jiang Eq. 83d \gamma_{ki}^{ac} -= 0.5 t_{li}^{ad} (kd|lc)
        Tensor<double, 2> second, third;
        for (const int l : lmopair_to_lmos_[ki]) {
            const int li = i_j_to_ij_[l][i], kl = i_j_to_ij_[k][l];

            const auto& S_ki_li = stored_pno_overlap(ki, li);
            const auto& S_li_kl = stored_pno_overlap(li, kl);
            const auto& S_kl_ki = stored_pno_overlap(kl, ki);
            // Only i = k = l maps all three read-only graph slots to one block.
            const bool coincident = (i == k && i == l);
            if (coincident) {
                second = S_li_kl;
                third = S_kl_ki;
            }
            gamma_dring_tpl.execute_bound("S_ki_li", S_ki_li, "T_li", T_iajb_[li],
                                          "S_li_kl", coincident ? second : S_li_kl, "K_kl", K_iajb_[kl],
                                          "S_kl_ki", coincident ? third : S_kl_ki, "gamma", gamma[ki]);
        }
    }
    } // end omp parallel

    timer_off("DLPNO-CCSD: gamma");

    return gamma;
}

std::vector<Tensor<double, 2>> DLPNOCCSD::compute_delta(const PairMatrices& singles_K) {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: delta");

    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(K_mibj_);
    prime_tensor_liveness_tokens(J_ijmb_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(Tt_iajb_);
    prime_tensor_liveness_tokens(T_ia_);

    // Jiang Eq. 84 (This term is a doozy)
    // \delta_{ik}^{ac} = -t_{l}^{a} [2(il|kc) - (ik|lc)] + t_{i}^{b} [2(kc|ab) - (kb|ca)]
    // - t_{i}^{b} [2(lb|kc) - (lc|kb)] t_{l}^{a} + 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
    std::vector<Tensor<double, 2>> delta(n_lmo_pairs);

#pragma omp parallel
    {
    auto& delta_local_tpl = worker_graphs().delta_local_tpl;
    auto& delta_dring_tpl = worker_graphs().delta_dring_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ii = i_j_to_ij_[i][i], ki = ij_to_ji_[ik];

        const int npno_ik = n_pno_[ik];

        delta[ik] = Tensor<double, 2>("delta", npno_ik, npno_ik);

        // Jiang Eq. 84a \delta_{ik}^{ac} -= t_{l}^{a} [2(il|kc) - (ik|lc)]
        // Jiang Eq. 84b \delta_{ik}^{ac} += t_{i}^{b} [2(kc|ab) - (kb|ca)]
        {
            const auto& S_ik_ii = stored_pno_overlap(ik, ii);
            delta_local_tpl.execute_bound("T_n", T_n_ij_[ik], "K_mibj", K_mibj_[ik],
                                          "J_ijmb", J_ijmb_[ik], "S_ik_ii", S_ik_ii,
                                          "T_i", T_ia_[i], "K_ivvv", K_ivvv_[ki],
                                          "delta", delta[ik]);
        }

        // Jiang Eq. 84c \delta_{ik}^{ac} -= t_{l}^{a} [2(lb|kc) - (lc|kb)] t_{i}^{b}
        // => t_{i}^{b} L_{lk}^{bc} t_{l}^{a}
        // lk and kl share their projected singles, so T_n L_lk = 2 M_lk - M_kl.
        Tensor<double, 2> W("W_ik", T_n_ij_[ik].dim(0), n_pno_[ik]);
        for (const int l : lmopair_to_lmos_[ik]) {
            const int lk = i_j_to_ij_[l][k], kl = ij_to_ji_[lk];
            auto row = W(lmopair_to_lmos_dense_[ik][l], All);
            Tensor<double, 1> L_i("T_i L_lk", n_pno_[lk]);
            cg::axpby(2.0, singles_K[lk](lmopair_to_lmos_dense_[lk][i], All), 0.0, &L_i);
            cg::axpy(-1.0, singles_K[kl](lmopair_to_lmos_dense_[kl][i], All), &L_i);
            cg::einsum("c <- dc ; d", 0.0, &row, 1.0, stored_pno_overlap(lk, ik), L_i);
        }
        cg::gemm<true, false>(-1.0, T_n_ij_[ik], W, 1.0, &delta[ik]);

        // Jiang Eq. 84d \delta_{ik}^{ac} += 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
        // => 0.5 u_{il}^{ad} L_{kl}^{cd} or 0.5 u_{il}^{ad} L_{lk}^{dc}
        Tensor<double, 2> second, third;
        for (const int l : lmopair_to_lmos_[ik]) {
            const int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];

            const auto& S_ik_il = stored_pno_overlap(ik, il);
            const auto& S_il_lk = stored_pno_overlap(il, lk);
            const auto& S_lk_ik = stored_pno_overlap(lk, ik);
            // Only i = k = l maps all three read-only graph slots to one block.
            const bool coincident = (i == k && i == l);
            if (coincident) {
                second = S_il_lk;
                third = S_lk_ik;
            }
            delta_dring_tpl.execute_bound("S_ik_il", S_ik_il, "U_il", Tt_iajb_[il],
                                          "S_il_lk", coincident ? second : S_il_lk, "L_lk", L_iajb_[lk],
                                          "S_lk_ik", coincident ? third : S_lk_ik, "delta", delta[ik]);
        }
    }
    } // end omp parallel

    timer_off("DLPNO-CCSD: delta");

    return delta;
}

std::vector<double> DLPNOCCSD::occupied_fock_correction() {

    timer_on("DLPNO-CCSD: Fkj double tilde");

    const int n_lmo_pairs = ij_to_i_j_.size();

    // Jiang Eq. 86
    // F_{kj}'' = F_{kj}' + u_{lj}^{cd} (lc|kd) (primes represent tildes)
    // this is equivalent to F_{ij}'' = F_{ij}' + u_{lj}^{cd} (lc|id) by replacing k with i
    // One scalar per retained pair, shared with Eq. 88 (Turney review, item 2).
    std::vector<double> correction(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        for (const int l : lmopair_to_lmos_[ij]) {
            const int li = i_j_to_ij_[l][i], lj = i_j_to_ij_[l][j];
            if (li == -1 || lj == -1) continue;

            // F_{ij}'' += u_{lj}^{cd} K_{li}^{cd}
            // (c_{li}, c_{lj}) (c_{lj}, d_{lj}) (d_{lj}, d_{li}) -> (c_{li}, d_{li})
            const auto U_lj = tensor_project(stored_pno_overlap(li, lj), Tt_iajb_[lj], false);
            correction[ij] += cg::dot(K_iajb_[li], U_lj);
        } // end l
    } // end ij

    timer_off("DLPNO-CCSD: Fkj double tilde");

    return correction;
}

Tensor<double, 2> DLPNOCCSD::compute_Fkj_double_tilde(const std::vector<double>& correction) const {
    Tensor<double, 2> F(Fkj_);
    for (size_t ij = 0; ij < correction.size(); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        F(i, j) += correction[ij];
    }
    return F;
}

void DLPNOCCSD::compute_R_ia(std::vector<Tensor<double, 1>>& R_ia,
                             std::vector<std::vector<Tensor<double, 1>>>& R_ia_buffer, CCSDContractions* shared) {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: Compute R1");
    CCSDContractions local;
    auto& terms = shared ? *shared : local;
    if (terms.occupied.empty()) terms.occupied = occupied_fock_correction();
    terms.singles_K = singles_times_K();

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(Tt_iajb_);
    prime_tensor_liveness_tokens(Fkc_);
    prime_tensor_liveness_tokens(T_ia_);

    // Initialize R1 residuals, Jiang Eq. 87a (in-place to keep DIIS buffer addresses stable)
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        // Initialize Ria as T1-dressed Fock matrix element Fai
        if (Fai_[i].size() > 0) cg::axpby(1.0, Fai_[i], 0.0, &R_ia[i]);

        // Jiang Eq. 88: -sum_kl u_ki (kc|ld) t_l = -sum_l Delta F_li t_l.
        // Eq. 86 sums over exactly the common neighbors k of l and i.
        const int ii = i_j_to_ij_[i][i];
        const auto& lmos = lmopair_to_lmos_[ii];
        Tensor<double, 1> column("Delta F_li", lmos.size());
        for (size_t l_ii = 0; l_ii < lmos.size(); ++l_ii)
            column(l_ii) = terms.occupied[i_j_to_ij_[lmos[l_ii]][i]];
        cg::einsum("a <- la ; l", 1.0, &R_ia[i], -1.0, T_n_ij_[ii], column);
    }

    // Zero out buffers
    for (int thread = 0; thread < nthreads; ++thread) {
        for (int i = 0; i < naocc; ++i) {
            R_ia_buffer[thread][i].zero();
        }
    }

    // Compute residual for singles amplitude (A and C contributions)
#pragma omp parallel
    {
    auto& ac_diag_tpl = worker_graphs().ac_diag_tpl;
    auto& ac_offdiag_tpl = worker_graphs().ac_offdiag_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ki = ij_to_ji_[ik];
        const int ii = i_j_to_ij_[i][i];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // A_{i}^{a} = u_{ki}^{cd} [(kc|da) - t_{l}^{a}(ld|kc)] (Jiang Eq. 88)
        // C_{i}^{a} = F_{kc}U_{ik}^{ac} (Jiang Eq. 90)
        // Fuse 3-external A (Eq. 88a) + F*T2 C (Eq. 90) via reusable symbolic CcsdSinglesACGraph.
        if (i == k) {
            const auto& S_ki_ii = stored_pno_overlap(ki, ii);
            ac_diag_tpl.execute_bound("K_ivvv", K_ivvv_[ki], "U_ki", Tt_iajb_[ki],
                                      "S_ki_ii", S_ki_ii, "Fkc", Fkc_[ki],
                                      "R_buf", R_ia_buffer[thread][i]);
        } else {
            const auto& S_ki_ii = stored_pno_overlap(ki, ii);
            // Distinct graph slots cannot bind the same underlying overlap.
            auto S_ik_ii = stored_pno_overlap(ik, ii);
            ac_offdiag_tpl.execute_bound("K_ivvv", K_ivvv_[ki], "U_ki", Tt_iajb_[ki],
                                         "S_ki_ii", S_ki_ii, "T_ik", Tt_iajb_[ik],
                                         "Fkc", Fkc_[ki], "S_ik_ii", S_ik_ii,
                                         "R_buf", R_ia_buffer[thread][i]);
        }
    } // end ki
    } // end omp parallel

    // B contributions
#pragma omp parallel
    {
    auto& b_tpl = worker_graphs().b_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const int nlmo_kl = lmopair_to_lmos_[kl].size();

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // B_{i}^{a} = -u_{kl}^{ac}[(ki|lc) + t_{i}^{b} (kb|lc)] (Jiang Eq. 89)
        Tensor<double, 2> B_ia("B_ia", nlmo_kl, n_pno_[kl]);
        b_tpl.execute_bound("K_mibj", K_mibj_[kl], "T_n", terms.singles_K[kl],
                            "U_kl", Tt_iajb_[kl], "B_ia", B_ia);

        // Flush results into buffer
        for (int i_kl = 0; i_kl < nlmo_kl; ++i_kl) {
            const int i = lmopair_to_lmos_[kl][i_kl];
            const int ii = i_j_to_ij_[i][i];

            // (i_{kl}, a_{kl}) (a_{kl}, a_{ii}) -> (a_{ii})
            cg::einsum("p <- ap ; a", 1.0, &R_ia_buffer[thread][i], -1.0, stored_pno_overlap(kl, ii), B_ia(i_kl, All));
        } // end i_kl
    } // end kl
    } // end omp parallel

    // Add R_ia buffers to R_ia
    for (int i = 0; i < naocc; ++i) {
        for (int thread = 0; thread < nthreads; ++thread) {
            cg::axpy(1.0, R_ia_buffer[thread][i], &R_ia[i]);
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

void DLPNOCCSD::compute_R_iajb(std::vector<Tensor<double, 2>>& R_iajb, std::vector<Tensor<double, 2>>& Rn_iajb,
                               CCSDTimings* timings, const CCSDContractions* shared) {
    ensure_worker_graphs();

    timer_on("DLPNO-CCSD: Compute R2");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Higher-rank solvers can update doubles between R2 and R1. Reuse
    // products only when the caller guarantees the same amplitude snapshot.
    CCSDContractions local;
    if (!shared) {
        local.occupied = occupied_fock_correction();
        local.singles_K = singles_times_K();
        shared = &local;
    }

    const auto beta = compute_beta(); // n_lmo_pairs * (nlmo_ij, nlmo_ij)
    if (timings) timings->record(timings->beta);
    const auto gamma = compute_gamma(shared->singles_K); // n_lmo_pairs * (npno_ij, npno_ij)
    if (timings) timings->record(timings->gamma);
    const auto delta = compute_delta(shared->singles_K); // n_lmo_pairs * (npno_ij, npno_ij)
    if (timings) timings->record(timings->delta);
    const auto Fkj_double_tilde = compute_Fkj_double_tilde(shared->occupied);
    if (timings) timings->record(timings->occupied);
    const auto products = virtual_fock_products();

    prime_tensor_liveness_tokens(i_Qa_t1_);
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(T_iajb_);
    prime_tensor_liveness_tokens(Tt_iajb_);
    prime_tensor_liveness_tokens(Fab_);

    // Zero out residuals
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij].zero();
        Rn_iajb[ij].zero();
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
                    if (k > l) continue;
                    const int kl = i_j_to_ij_[k][l];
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
#pragma omp parallel
    {
        auto& ladder_tpl = worker_graphs().ladder_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij_idx = 0; ij_idx < n_lmo_pairs; ++ij_idx) {
        const int ij = ij_cost_tuple[ij_idx].first;

        const auto& [i, j] = ij_to_i_j_[ij];
        const bool is_weak_pair = (i_j_to_ij_strong_[i][j] == -1);
        const int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int npno_ij = n_pno_[ij];

        // Skip if this pair is a "weak pair"
        if (is_weak_pair) continue;

        if (i <= j) {
            // DF driving term (Jiang Eq. 75), T1-dressed Qab (Jiang Eq. 93), and
            // particle-particle ladder A_{ij}^{ab} (Jiang Eq. 76) via per-thread symbolic ComputeGraph.
            {
                Tensor<double, 3> qma_buf, qab_buf;
                const auto& Qma = QIA_PNO(ij, qma_buf);
                const auto& Qab = QAB_PNO(ij, qab_buf);

                ladder_tpl.graph.clear_bindings();
                ladder_tpl.graph.bind_begin();
                ladder_tpl.graph.bind_add("q_ia", i_Qa_t1_[ij]);
                if (i == j) {
                    // Avoid binding identical storage to two distinct graph slots when i == j.
                    Tensor<double, 2> q_jb_copy(i_Qa_t1_[ji]);
                    ladder_tpl.graph.bind_add("q_jb", q_jb_copy);
                    ladder_tpl.graph.bind_add("T_n", T_n_ij_[ij]);
                    ladder_tpl.graph.bind_add("T_ij", T_iajb_[ij]);
                    ladder_tpl.graph.bind_add("Qma", Qma);
                    ladder_tpl.graph.bind_add("Qab", Qab);
                    ladder_tpl.graph.bind_add("R_ij", R_iajb[ij]);
                    ladder_tpl.graph.bind_commit();
                    ladder_tpl.graph.execute();
                } else {
                    ladder_tpl.graph.bind_add("q_jb", i_Qa_t1_[ji]);
                    ladder_tpl.graph.bind_add("T_n", T_n_ij_[ij]);
                    ladder_tpl.graph.bind_add("T_ij", T_iajb_[ij]);
                    ladder_tpl.graph.bind_add("Qma", Qma);
                    ladder_tpl.graph.bind_add("Qab", Qab);
                    ladder_tpl.graph.bind_add("R_ij", R_iajb[ij]);
                    ladder_tpl.graph.bind_commit();
                    ladder_tpl.graph.execute();
                }
            }

            Tensor<double, 2> F_bc_double_tilde(Fab_[ij]);
            project_pair_products(ij, products, F_bc_double_tilde, &beta[ij], &R_iajb[ij]);

            // E_{ij}^{ab} = t_{ij}^{ac} F_{bc}'' (Jiang Eq. 80)
            // P_{ij}^{ab} t_{ij}^{ac} F_{bc}'' => t_{ij}^{ac} F_{bc}'' + F_{ac}'' t_{ij}^{cb}
            cg::gemm<false, true>(1.0, T_iajb_[ij], F_bc_double_tilde, 1.0, &R_iajb[ij]);
            cg::gemm<false, false>(1.0, F_bc_double_tilde, T_iajb_[ij], 1.0, &R_iajb[ij]);

            if (i != j) {
                cg::permute("ba <- ab", 1.0, &R_iajb[ji], 1.0, R_iajb[ij]);
            }
        } // end if

        // C_{ij}^{ab} = [-\gamma_{ki}^{ac} - (i k | a_{ij} c_{kj})] t_{kj}^{bc} (Jiang Eq. 78)
        Tensor<double, 2> C_ij("C_ij", npno_ij, npno_ij);
        C_ij.zero();

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            const int ki = i_j_to_ij_[k][i], kj = i_j_to_ij_[k][j];

            Tensor<double, 2> gamma_total(J_ikac_non_proj_[ij][k_ij]); // (i k | a_{ij} c_{kj})
            const auto g_proj = tensor_gemm<false, false>(
                tensor_gemm<false, false>(stored_pno_overlap(ij, ki), gamma[ki]), stored_pno_overlap(ki, kj));
            cg::axpy(1.0, g_proj, &gamma_total);

            // (a_{ij}, c_{kj}) (b_{kj}, c_{kj}) (b_{kj}, b_{ij}) -> (a_{ij}, b_{ij})
            const auto term = tensor_gemm<false, false>(
                tensor_gemm<false, true>(gamma_total, T_iajb_[kj]), stored_pno_overlap(kj, ij));
            cg::axpy(-1.0, term, &C_ij);
        }
        // Add all the C terms to the non-symmetrized R buffer
        // P_{ij}^{ab} [0.5 C_{ij}^{ab} + C_{ij}^{ba}] (Jiang Eq. 19)
        cg::axpy(0.5, C_ij, &Rn_iajb[ij]);
        cg::permute("ba <- ab", 1.0, &Rn_iajb[ij], 1.0, C_ij);

        // D_{ij}^{ab} = 0.5 [\delta_{ik}^{ac} + 2 (i a_{ij} | k c_{jk}) - (i k | a_{ij} c_{jk})] u_{jk}^{bc}  (Jiang Eq. 79)
        Tensor<double, 2> D_ij("D_ij", npno_ij, npno_ij);
        D_ij.zero();

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            const int ik = i_j_to_ij_[i][k], jk = i_j_to_ij_[j][k];

            // 2 (i a_{ij} | k c_{jk}) - (i k | a_{ij} c_{jk})
            Tensor<double, 2> delta_total(K_iakc_non_proj_[ij][k_ij]);
            cg::scale(2.0, &delta_total);
            cg::axpy(-1.0, J_ikac_non_proj_[ij][k_ij], &delta_total);

            const auto d_proj = tensor_gemm<false, false>(
                tensor_gemm<false, false>(stored_pno_overlap(ij, ik), delta[ik]), stored_pno_overlap(ik, jk));
            cg::axpy(1.0, d_proj, &delta_total);

            // (a_{ij}, c_{jk}) (b_{jk} c_{jk}) (b_{jk}, b_{ij}) -> (a_{ij}, b_{ij})
            const auto term = tensor_gemm<false, false>(
                tensor_gemm<false, true>(delta_total, Tt_iajb_[jk]), stored_pno_overlap(jk, ij));
            cg::axpy(1.0, term, &D_ij);
        }
        cg::axpy(0.5, D_ij, &Rn_iajb[ij]);

        // G_{ij}^{ab} = -t_{ik}^{ab} F_{kj}'' (Jiang Eq. 81)
        for (int k = 0; k < naocc; ++k) {
            const int ik = i_j_to_ij_[i][k];
            if (ik == -1) continue;

            // (a_{ik}, b_{ik}) -> (a_{ij}, b_{ij})
            const auto T_ik = tensor_project(stored_pno_overlap(ij, ik), T_iajb_[ik], false);
            cg::axpy(-Fkj_double_tilde(k, j), T_ik, &Rn_iajb[ij]);
        }
    } // end ij
    } // end omp parallel

    // Add the contributions from projection corrections
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        if (i_j_to_ij_strong_[i][j] != -1) {
            cg::axpy(1.0, Rn_iajb[ij], &R_iajb[ij]);
            cg::permute("ba <- ab", 1.0, &R_iajb[ij], 1.0, Rn_iajb[ji]);
            if (schur_ && R2_screened_[0][ij].size()) cg::axpy(1.0, R2_screened_[0][ij], &R_iajb[ij]);
        } else {
            R_iajb[ij].zero();
        }
    }

    timer_off("DLPNO-CCSD: Compute R2");
}

// Bare f_ia in the diagonal pair basis is fixed throughout a solve, including
// for a non-Brillouin reference. Rebuild only when the orbital frame changes.
std::vector<Tensor<double, 1>> DLPNOCCSD::projected_fock(const Tensor<double, 2>& F) {
    std::vector<Tensor<double, 1>> Fia(i_j_to_ij_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < static_cast<int>(Fia.size()); ++i) {
        const int ii = i_j_to_ij_[i][i];
        auto row = subtensor_rows_and_cols(F, {i}, lmopair_to_paos_[ii]);
        auto projected = tensor_gemm<false, false>(row, X_pno_[ii]);
        Fia[i] = Tensor<double, 1>("f_ia", n_pno_[ii]);
        std::copy_n(projected.data(), n_pno_[ii], Fia[i].data());
    }
    return Fia;
}

// Matthews, Mol. Phys. (2020), Eqs. (27)-(31), in the active CC PNOs.
// D = sum f_ii - sum f_aa. R1,R2 contain only the high-rank sources.
// In the RHF adjoint, U1 is spin summed. The ordered raw U2 gradient
// contracts directly with K: the ij,ji permutation cancels the 1/2 metric.
double DLPNOCCSD::partial_energy(const std::vector<Tensor<double, 1>>& R1,
                                  const std::vector<Tensor<double, 2>>& R2,
                                  const std::vector<Tensor<double, 1>>& Fia, bool left) {
    auto Q1 = R1;
    double A = 0.0;
    for (int i = 0; i < static_cast<int>(Q1.size()); ++i) {
        const int ii = i_j_to_ij_[i][i];
        for (int a = 0; a < n_pno_[ii]; ++a) {
            const double D = F_lmo_(i, i) - e_pno_[ii](a);
            Q1[i](a) = std::abs(D) > 1.e-14 ? (left ? 0.5 : 1.0) * R1[i](a) / D : 0.0;
        }
        if (Q1[i].size()) A += 2.0 * cg::dot(Fia[i], Q1[i]);
    }
    prime_tensor_liveness_tokens(Q1);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : A)
    for (int ij = 0; ij < static_cast<int>(R2.size()); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        const int n = n_pno_[ij];
        if (!n) continue;
        const bool active = i_j_to_ij_strong_[i][j] >= 0;
        Tensor<double, 1> Qi("Qi", n), Qj("Qj", n);
        cg::einsum("a <- ap ; p", &Qi, stored_pno_overlap(ij, i_j_to_ij_[i][i]), Q1[i]);
        cg::einsum("b <- bp ; p", &Qj, stored_pno_overlap(ij, i_j_to_ij_[j][j]), Q1[j]);
        const auto& K = K_iajb_[ij];
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
                const double D = F_lmo_(i, i) + F_lmo_(j, j) - e_pno_[ij](a) - e_pno_[ij](b);
                const double Q2 = active && std::abs(D) > 1.e-14 ? R2[ij](a, b) / D : 0.0;
                const double L = 2.0 * K(a, b) - K(b, a);
                A += (left ? K(a, b) : L) * Q2 + L * Qi(a) * Qj(b);
            }
    }
    return A;
}

// Spin-integrated Matthews (2020), Eqs. (27)-(31). As in Jiang Eq. 102,
// AA/BB have weights 1/4 for Q2 and 1/2 for Q1 Q1. In Eq. (31) the raw
// adjoint source precedes (1-Pij)(1-Pab), cancelling the 1/4. AB occurs once.
double RO_DLPNOCCSD::partial_energy(const std::array<std::vector<Tensor<double, 1>>, 2>& R1,
                                     const std::array<std::vector<Tensor<double, 2>>, 3>& R2,
                                     const std::array<std::vector<Tensor<double, 1>>, 2>& Fia, bool left) {
    const int nbocc = nbeta_ - nfrzc(), nsomo = nalpha_ - nbeta_;
    const std::array<const Tensor<double, 2>*, 2> F = {&F_lmo_a_, &F_lmo_b_};
    auto Q1 = R1;
    double A = 0.0;
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < static_cast<int>(Q1[s].size()); ++i) {
            const int ii = i_j_to_ij_[i][i];
            Q1[s][i].zero();
            if (s && i >= nbocc) continue;
            for (int a = 0; a < n_pno_[ii] - (s ? 0 : nsomo); ++a) {
                const double D = (*F[s])(i, i) - F_pno_spin_[s][ii](a, a);
                if (std::abs(D) > 1.e-14) Q1[s][i](a) = R1[s][i](a) / D;
            }
            if (Q1[s][i].size()) A += cg::dot(Fia[s][i], Q1[s][i]);
        }
        prime_tensor_liveness_tokens(Q1[s]);
    }
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : A)
    for (int ij = 0; ij < static_cast<int>(ij_to_i_j_.size()); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        const int n = n_pno_[ij];
        const bool active = i_j_to_ij_strong_[i][j] >= 0;
        if (!n) continue;
        const auto& K = K_iajb_[ij];
        for (const auto spin : {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB}) {
            const auto [sigma, tau] = get_spin_pair(spin);
            const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
            if ((s && i >= nbocc) || (t && j >= nbocc) || (s == t && i == j)) continue;
            const auto& R = R2[static_cast<int>(spin)][ij];
            Tensor<double, 1> Qi("Qi", n), Qj("Qj", n);
            cg::einsum("a <- ap ; p", &Qi, spin_pno_overlap(ij, i_j_to_ij_[i][i], sigma), Q1[s][i]);
            cg::einsum("b <- bp ; p", &Qj, spin_pno_overlap(ij, i_j_to_ij_[j][j], tau), Q1[t][j]);
            for (int a = 0; a < n - (s ? 0 : nsomo); ++a)
                for (int b = 0; b < n - (t ? 0 : nsomo); ++b) {
                    const double D = (*F[s])(i, i) + (*F[t])(j, j) -
                                     F_pno_spin_[s][ij](a, a) - F_pno_spin_[t][ij](b, b);
                    const double Q2 = active && std::abs(D) > 1.e-14 ? R(a, b) / D : 0.0;
                    const double g = s == t ? K(a, b) - K(b, a) : K(a, b);
                    A += g * ((s == t && !left ? 0.25 : 1.0) * Q2 + (s == t ? 0.5 : 1.0) * Qi(a) * Qj(b));
                }
        }
    }
    return A;
}

double DLPNOCCSD::singles_fock_energy(const std::vector<Tensor<double, 1>>& singles,
                                       const std::vector<Tensor<double, 1>>& Fia) const {
    // E_corr = 2 f_ia t_i^a + (2(ia|jb)-(ib|ja))(t_ij^ab+t_i^a t_j^b).
    // This term survives at a mixed-rank reference, and is needed throughout
    // every Brueckner macroiteration, even though the optimized singles vanish.
    double energy = 0.0;
    for (size_t i = 0; i < Fia.size(); ++i)
        if (Fia[i].size()) energy += cg::dot(Fia[i], singles[i]);
    return energy;
}

void DLPNOCCSD::lccsd_iterations() {
    ensure_worker_graphs();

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

    std::vector<Tensor<double, 1>> R_ia(naocc);
    std::vector<Tensor<double, 2>> Rn_iajb(n_lmo_pairs);
    std::vector<Tensor<double, 2>> R_iajb(n_lmo_pairs);

    // => Initialize Singles Residuals and Amplitudes <= //
    T_ia_.clear();
    T_ia_.resize(naocc);

#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        T_ia_[i] = Tensor<double, 1>("T_ia", n_pno_[ii]);
        T_ia_[i].zero();
        R_ia[i] = Tensor<double, 1>("R_ia", n_pno_[ii]);
        R_ia[i].zero();
    }

    // => Initialize Doubles Residuals and Amplitudes <= //

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = Tensor<double, 2>("R_iajb", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij].zero();
        Rn_iajb[ij] = Tensor<double, 2>("Rn_iajb", n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij].zero();
    }

    // => Thread buffers <= //

    std::vector<std::vector<Tensor<double, 1>>> R_ia_buffer(nthreads);
    for (int thread = 0; thread < nthreads; ++thread) {
        R_ia_buffer[thread].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            R_ia_buffer[thread][i] = Tensor<double, 1>("R_ia_buf", n_pno_[ii]);
            R_ia_buffer[thread][i].zero();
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

    const auto Fia = projected_fock(F_lmo_pao_);
    std::vector<JacobiSecant> history(dynamic_damping_ ? n_lmo_pairs : 0);
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_lccsd_diis");
    for (int i = 0; i < naocc; ++i) {
        diis.add_pair(T_ia_[i], R_ia[i]);
    }
    // Weak-pair amplitudes stay at LMP2 and have zero residual.
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        const int ji = ij_to_ji_[ij];
        if (ji < 0 || i_j_to_ij_strong_[j][i] == -1)
            diis.add_pair(T_iajb_[ij], R_iajb[ij]);
        else if (i <= j)
            diis.add_doubles(T_iajb_[ij], R_iajb[ij], T_iajb_[ji], R_iajb[ji]);
    }
    diis.finalize();

    i_Qk_t1_.clear();
    i_Qa_t1_.clear();
    T_n_ij_.clear();

    i_Qk_t1_.resize(n_lmo_pairs);
    i_Qa_t1_.resize(n_lmo_pairs);
    T_n_ij_.resize(n_lmo_pairs);

    // Orbital updates and convergence checks must use converged CC amplitudes.
    while (true) {
        const bool verify = e_converged && r_converged;
        if (verify && t1_per_t2_ == 1 && !dynamic_damping_) break;
        // RMS of residual per single LMO, for assessing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = CCSDTimings::Clock::now();
        times.start = time_start;

        // Delta F depends on T2 only. All singles microsteps share it.
        CCSDContractions terms;
        terms.occupied = occupied_fock_correction();
        times.record(times.occupied);

        // Eric Fowler (Georgia Tech), discussion with Andy Jiang: try three T1 updates
        // per T2. Full step last (Matthews, Mol. Phys. 2020, Sec. 2.4). Share the
        // final dressing across R1 and R2 and advance DIIS only on the joint step.
        double r_curr1 = 0.0, r_curr2 = 0.0, max_rms = 0.0;
        double eff_t1_damping = t1_damping, eff_t2_damping = t2_damping;
        bool skip_diis = false;
        for (int single = verify ? t1_per_t2_ - 1 : 0; single < t1_per_t2_; ++single) {
            project_t1();
            times.record(times.project);

            // Step 2: T1-dress integrals and Fock matrices
            t1_ints();
            times.record(times.df);
            t1_fock();
            times.record(times.fock);

            // Step 3: Compute R1 residual
            compute_R_ia(R_ia, R_ia_buffer, &terms);
            if (single + 1 < t1_per_t2_) terms.singles_K.clear();

            // Get rms of R_ia
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                R_ia_rms[i] = tensor_rms(R_ia[i]);
            }

            times.record(times.r1);

            if (single + 1 == t1_per_t2_) {
                // Step 4: Compute R2 residual
                compute_R_iajb(R_iajb, Rn_iajb, &times, &terms);
                terms.singles_K.clear();

                // Get rms of R_iajb
#pragma omp parallel for schedule(dynamic, 1)
                for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                    R_iajb_rms[ij] = tensor_rms(R_iajb[ij]);
                }

                times.record(times.r2);

                r_curr1 = R_ia_rms.empty() ? 0.0 : *std::max_element(R_ia_rms.begin(), R_ia_rms.end());
                r_curr2 = R_iajb_rms.empty() ? 0.0 : *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
                max_rms = std::max(r_curr1, r_curr2);
                if (!std::isfinite(max_rms)) {
                    throw PSIEXCEPTION("Nonfinite LCCSD residual.");
                }

                if (verify) break;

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
                        diis.reset();
                        std::fill(history.begin(), history.end(), JacobiSecant{});
                        stagnant_iters = 0;
                        best_rms = max_rms;
                        diis_cooldown = 2;
                    }
                }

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
            }

            // Update Singles Amplitude (Jiang Eq. 103)
#pragma omp parallel for
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    const double raw_denom = e_pno_[ii](a_ii) - F_lmo_(i, i);
                    const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                    if (std::fabs(denom) > 1.0e-14) {
                        T_ia_[i](a_ii) -= (1.0 - eff_t1_damping) * R_ia[i](a_ii) / denom;
                    }
                } // end a_ii
            } // end i
        }

        if (verify) {
            outfile->Printf("    DLPNO-CCSD final-state maximum RMS = %.3e\n", max_rms);
            if (max_rms < r_conv) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("DLPNO-CCSD", max_iteration, r_conv, max_rms, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        // Update Doubles Amplitude (Jiang Eq. 106). Eq. 104 uses F_aa for singles.
        // Use DenominatorFusion ComputeGraph when unshifted & undamped with positive denominators.
#pragma omp parallel
        {
        auto& pair_upd_tpl = worker_graphs().pair_upd_tpl;
#pragma omp for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const int npno_ij = n_pno_[ij];
            // Matthews (2020), Eqs. (20)-(26), adapted to the pair energy.
            double pair_damping = eff_t2_damping;
            if (dynamic_damping_ && i_j_to_ij_strong_[i][j] != -1)
                pair_damping = std::max(pair_damping, history[ij].pair(T_iajb_[ij], R_iajb[ij], K_iajb_[ij],
                    e_pno_[ij], e_pno_[ij], F_lmo_(i, i) + F_lmo_(j, j), level_shift));
            if (level_shift == 0.0 && pair_damping == 0.0) {
                const double occ_half = 0.5 * (F_lmo_(i, i) + F_lmo_(j, j));
                einsums::RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(npno_ij)});
                double min_e = std::numeric_limits<double>::max();
                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                    const double es = e_pno_[ij](a_ij) - occ_half;
                    e_shift(a_ij) = es;
                    if (es < min_e) min_e = es;
                }
                if (2.0 * min_e > 1.0e-14) {
                    pair_upd_tpl.run(R_iajb[ij], e_shift, T_iajb_[ij]);
                    continue;
                }
            }
            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                    const double raw_denom =
                        e_pno_[ij](a_ij) + e_pno_[ij](b_ij) - F_lmo_(i, i) - F_lmo_(j, j);
                    const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                    if (std::fabs(denom) > 1.0e-14) {
                        T_iajb_[ij](a_ij, b_ij) -= (1.0 - pair_damping) * R_iajb[ij](a_ij, b_ij) / denom;
                    }
                }
            }
        }
        }

        // ComputeGraph Pulay DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted
        // after DIIS solely for the completed energy and subsequent perturbative (T)/(Q) stages).
        if (!skip_diis) {
            diis.step();
        }
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);

        // Update symmetrized doubles amplitude
        // Tt_iajb (or U_iajb)
        // u_{ij}^{ab} = 2t_{ij}^{ab} - t_{ij}^{ba}
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ij++) {
            Tt_iajb_[ij] = spin_adapt_pair(T_iajb_[ij], "Tt_iajb");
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
            const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

            if (schur_) {
                const double e_ij = large_pair_energy(ij, T_iajb_large_[ij], T_ia_[i], T_ia_[j]);
                e_curr += e_ij;
                if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
                continue;
            }

            Tensor<double, 1> T_i("T_i_ij", n_pno_[ij]);
            Tensor<double, 1> T_j("T_j_ij", n_pno_[ij]);
            cg::einsum("a <- ap ; p", 0.0, &T_i, 1.0, stored_pno_overlap(ij, ii), T_ia_[i]);
            cg::einsum("a <- ap ; p", 0.0, &T_j, 1.0, stored_pno_overlap(ij, jj), T_ia_[j]);

            // \tau_{ij}^{ab} = (t_{ij}^{ab} + t_{i}^{a}t_{j}^{b})
            Tensor<double, 2> tau(T_iajb_[ij]);
            cg::einsum("ab <- a ; b", 1.0, &tau, 1.0, T_i, T_j);

            const double e_ij = cg::dot(tau, L_iajb_[ij]);

            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }
        e_curr += 2.0 * singles_fock_energy(T_ia_, Fia);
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
            throw ConvergenceError<int>("DLPNO-CCSD", max_iteration, r_converged ? e_conv : r_conv,
                                        r_converged ? std::abs(e_curr - e_prev) : std::max(r_curr1, r_curr2),
                                        __FILE__, __LINE__);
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
    const double final_mkn = T_CUT_MKN_, final_do = T_CUT_DO_;
    T_CUT_MKN_ = T_CUT_MKN_PRE_;
    T_CUT_DO_ = T_CUT_DO_PRE_;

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
    T_CUT_MKN_ = final_mkn;
    T_CUT_DO_ = final_do;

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
            for (const int q : atom_to_ribf_[a]) qij_[q] = Tensor<double, 2>();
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
    if (!keep_pno_integrals) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
    }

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

    // The Lambda2-only Brueckner approximation is selectable independently of (T).
    solve_lambda(phase != DLPNOCCSDPhase::FinalBrueckner || options_.get_bool("DLPNO_BRUECKNER_LAMBDA1"));
    pno_qia_etn_.cleanup();
    pno_qab_etn_.cleanup();
    if (onepdm_requested_) compute_ao_opdm();
}

double DLPNOCCSD::compute_orbital_reference_energy() { return compute_dlpno_ccsd_energy(); }

void DLPNOCCSD::require_converged_brueckner_reference(int stage_rank, const std::string& stage) const {
    if (brueckner_orbs_ && !brueckner_converged_ && stage_rank > brueckner_reference_rank_) {
        throw PSIEXCEPTION("DLPNO-" + stage +
                           " cannot run before the selected Brueckner orbital reference has converged.");
    }
}

// x_i lives in the diagonal pair ii. Project to the optimizer only after assembling
// each spatial row in the LMO frame. C_opt = C_ref exp(kappa)^T, kappa_ai = -kappa_ia.
SharedMatrix DLPNOCCSD::brueckner_generator(const Tensor<double, 2>& S_ij, const Tensor<double, 2>& S_p_pao,
                                            const OrbitalRows& x, bool residual) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc(), nactmo = S_p_pao.dim(0);
    // S_ij = <i_opt|j_lmo>, S_pa = <p_opt|a_jj>, x_i^p = sum_{ja} S_ij S_pa x_j^a.
    Tensor<double, 2> X_ip("X_ip", naocc, nactmo);
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        const auto S_pa = tensor_gemm<false, false>(subtensor_cols(S_p_pao, lmopair_to_paos_[ii]), X_pno_[ii]);
        auto row = X_ip(i, All);
        cg::einsum("p <- pa ; a", 0.0, &row, 1.0, S_pa, x[i]);
    }
    const auto X_ia = tensor_gemm<false, false>(S_ij, X_ip);
    auto kappa = std::make_shared<Matrix>("Brueckner generator", nactmo, nactmo);
    for (int i = 0; i < naocc; ++i) {
        for (int a = i < nbocc ? nbocc : naocc; a < nactmo; ++a) {
            kappa->set(i, a, X_ia(i, a));
            kappa->set(a, i, -X_ia(i, a));
        }
    }
    if (!residual) return kappa;

    // Keep the roccsd.py pilot convergence convention, independently of the trial step.
    double maximum = kappa->absmax();
    if (brueckner_amplitudes().aa) {
        double T_ia_max = 0.0, T_iw_max = 0.0, T_wa_max = 0.0;
        for (int i = 0; i < nbocc; ++i) {
            for (int a = naocc; a < nactmo; ++a) T_ia_max = std::max(T_ia_max, 2.0 * std::abs(X_ia(i, a)));
            for (int w = nbocc; w < naocc; ++w) T_iw_max = std::max(T_iw_max, std::abs(X_ia(i, w)) / std::sqrt(2.0));
        }
        for (int w = nbocc; w < naocc; ++w)
            for (int a = naocc; a < nactmo; ++a) T_wa_max = std::max(T_wa_max, std::abs(X_ia(w, a)) / std::sqrt(2.0));
        maximum = std::max({T_ia_max, T_iw_max, T_wa_max});
        set_scalar_variable("BRUECKNER MAX SPIN-SUM SINGLES", T_ia_max);
        set_scalar_variable("BRUECKNER MAX DOCC-SOMO SINGLES", T_iw_max);
        set_scalar_variable("BRUECKNER MAX SOMO-VIRTUAL SINGLES", T_wa_max);
        outfile->Printf("    RO Brueckner: max |T1a+T1b| = %10.3e, max |T_iw|/sqrt(2) = %10.3e, "
                        "max |T_wa|/sqrt(2) = %10.3e\n", T_ia_max, T_iw_max, T_wa_max);
    }
    set_scalar_variable("BRUECKNER ORBITAL RESIDUAL MAX", maximum);
    return kappa;
}

// Local adaptation of A. G. Taube (2008), Eqs. 3-64/65. In physical spatial angles
// y_i = M_i^-1 sum_j S(ij,ii)^T (P^T T2 P)_ij S(ij,jj) x_j, M = P^T P.
// The same action preconditions singles and supplies the final overlap curvature.
DLPNOCCSD::OrbitalRows DLPNOCCSD::brueckner_doubles_action(
    const OrbitalRows& x, const std::vector<std::vector<int>>& pairs) const {
    const auto t = brueckner_amplitudes();
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc(), nsomo = naocc - nbocc;
    OrbitalRows y(naocc);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        y[i] = Tensor<double, 1>("T2 x", n_pno_[ii]);
        y[i].zero();
        for (const int ij : pairs[i]) {
            const int j = ij_to_i_j_[ij].second, ji = ij_to_ji_[ij], jj = i_j_to_ij_[j][j];
            const int n = n_pno_[ij];
            if (!n) continue;
            // ij and ji share a PNO frame. Higher-rank stages may have released the CCSD overlaps.
            Tensor<double, 2> Si, Sj;
            const bool cached = !S_pno_ij_kj_.empty() && !S_pno_ij_kj_[ij].empty() &&
                                !S_pno_ij_kj_[ji].empty() && stored_pno_overlap(ij, jj).size() &&
                                stored_pno_overlap(ij, ii).size();
            if (!cached) {
                const auto& paos = lmopair_to_paos_[ij];
                Si = tensor_overlap(X_pno_[ij], subtensor_rows_and_cols(S_pao_, paos, lmopair_to_paos_[ii]), X_pno_[ii]);
                Sj = tensor_overlap(X_pno_[ij], subtensor_rows_and_cols(S_pao_, paos, lmopair_to_paos_[jj]), X_pno_[jj]);
            }
            const auto& S_ij_ii = cached ? stored_pno_overlap(ij, ii) : Si;
            const auto& S_ij_jj = cached ? stored_pno_overlap(ij, jj) : Sj;
            Tensor<double, 1> v("x_j in ij", n), w("T2_ij x_j", n);
            cg::einsum("b <- bc ; c", 0.0, &v, 1.0, S_ij_jj, x[j]);
            if (!t.aa) {
                // RHF spin sum divided by M = 2 gives 2 T_ij - T_ij^T.
                cg::einsum("a <- ab ; b", 0.0, &w, 2.0, t.ab[ij], v);
                cg::einsum("a <- ba ; b", 1.0, &w, -1.0, t.ab[ij], v);
            } else {
                // AA and BB include exchange. Average their two ordered estimates
                // to keep the curvature symmetric at finite inner-solver tolerance.
                // BA_ij = AB_ji^T. Forbidden spin blocks are zero.
                cg::einsum("a <- ab ; b", 0.0, &w, 1.0, t.ab[ij], v);
                cg::einsum("a <- ba ; b", 1.0, &w, 1.0, t.ab[ji], v);
                for (const auto* spin : {t.aa, t.bb}) {
                    cg::einsum("a <- ab ; b", 1.0, &w, 0.5, (*spin)[ij], v);
                    cg::einsum("a <- ba ; b", 1.0, &w, 0.5, (*spin)[ji], v);
                }
            }
            cg::einsum("c <- ac ; a", 1.0, &y[i], 1.0, S_ij_ii, w);
        }
        if (t.aa) {
            const int external = n_pno_[ii] - nsomo;
            if (i < nbocc) {
                for (int a = 0; a < external; ++a) y[i](a) *= 0.5;
            } else {
                for (int a = external; a < n_pno_[ii]; ++a) y[i](a) = 0.0;
            }
        }
    }
    return y;
}

// Taube (2008), Eq. 3-65, with the identity delta_ij delta_ab subtracted from
// the largest Ritz value. Probe all independent real rotations in diagonal PNOs,
// including the two semi-internal blocks. This is a fixed-state overlap test.
void DLPNOCCSD::brueckner_stability(const std::vector<std::vector<int>>& pairs) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc(), nsomo = naocc - nbocc;
    const auto t = brueckner_amplitudes();
    std::vector<int> external(naocc);
    size_t dimension = 0;
    for (int i = 0; i < naocc; ++i) {
        external[i] = n_pno_[i_j_to_ij_[i][i]] - nsomo;
        dimension += external[i] + (i < nbocc ? nsomo : 0);
    }
    outfile->Printf("\n  ==> Brueckner projected overlap stability <==\n\n");
    set_scalar_variable("BRUECKNER STABILITY DIMENSION", dimension);
    if (!dimension) {
        outfile->Printf("    No independent orbital rotations.\n");
        return;
    }

    // Local RO adaptation at restricted stationarity: t_beta = -t_alpha = u in D->V.
    // P^T C2 P contains disconnected exchange -u_j^a u_i^b after normalization.
    // Keep the same ordered pairs as T2. The spatial exponential also gives
    // G_iw,wa = (t_i^a(beta) - t_i^a(alpha))/2 and its transpose for every SOMO w.
    OrbitalRows exchange, mixed;
    if (nsomo) {
        exchange.resize(ij_to_i_j_.size());
        mixed.resize(checked_mul_size(nbocc, nsomo));
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nbocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            auto u = t.beta[i];
            cg::axpy(-1.0, t.alpha[i], &u);
            cg::scale(0.5, &u);
            for (size_t a = external[i]; a < u.dim(0); ++a) u(a) = 0.0;
            for (const int ij : pairs[i]) {
                const int j = ij_to_i_j_[ij].second, jj = i_j_to_ij_[j][j];
                if (j >= nbocc) continue;
                const auto S = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[jj], lmopair_to_paos_[ii]);
                const auto S_jj_ii = tensor_overlap(X_pno_[jj], S, X_pno_[ii]);
                exchange[ij] = Tensor<double, 1>("u_i in jj", n_pno_[jj]);
                cg::einsum("a <- ab ; b", 0.0, &exchange[ij], 1.0, S_jj_ii, u);
                for (int a = external[j]; a < n_pno_[jj]; ++a) exchange[ij](a) = 0.0;
            }
            for (int w = nbocc; w < naocc; ++w) {
                const int ww = i_j_to_ij_[w][w];
                const auto S = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ww], lmopair_to_paos_[ii]);
                const auto S_ww_ii = tensor_overlap(X_pno_[ww], S, X_pno_[ii]);
                auto& g = mixed[i * nsomo + w - nbocc];
                g = Tensor<double, 1>("G_iw,wa", n_pno_[ww]);
                cg::einsum("a <- ab ; b", 0.0, &g, 1.0, S_ww_ii, u);
                for (int a = external[w]; a < n_pno_[ww]; ++a) g(a) = 0.0;
            }
        }
    }

    // Symmetric Lanczos, with reorthogonalization. A deterministic non-singles
    // seed samples symmetry sectors even if the converged singles vanish.
    const int limit = std::min(dimension, brueckner_krylov_limit);
    constexpr double tolerance = 1.0e-7;
    std::mt19937 engine(365);
    std::uniform_real_distribution<double> sample(-1.0, 1.0);
    std::vector<OrbitalRows> basis;
    OrbitalRows q(naocc);
    double norm2 = 0.0;
    for (int i = 0; i < naocc; ++i) {
        q[i] = Tensor<double, 1>("Lanczos vector", n_pno_[i_j_to_ij_[i][i]]);
        q[i].zero();
        for (int a = 0; a < external[i] + (i < nbocc ? nsomo : 0); ++a) q[i](a) = sample(engine);
        norm2 += cg::dot(q[i], q[i]);
    }
    for (auto& row : q) cg::scale(1.0 / std::sqrt(norm2), &row);
    std::vector<double> alpha, beta;
    double curvature = 0.0, error = 0.0;
    for (int k = 0; k < limit; ++k) {
        basis.push_back(std::move(q));
        const auto& v = basis.back();
        // Change from metric-normalized coordinates to physical angles and back:
        // M^(1/2) [M^-1 P^T T2 P] M^(-1/2). Only D->V has multiplicity two.
        auto x = v;
        for (int i = 0; i < nbocc; ++i)
            for (int a = 0; a < external[i]; ++a) x[i](a) /= std::sqrt(2.0);
        q = brueckner_doubles_action(x, pairs);
        for (int i = 0; i < nbocc; ++i) {
            for (int a = 0; a < external[i]; ++a) q[i](a) *= std::sqrt(2.0);
            if (!nsomo) continue;
            for (const int ij : pairs[i]) {
                const int j = ij_to_i_j_[ij].second;
                if (j < nbocc) cg::axpy(-cg::dot(exchange[ij], v[j]), exchange[ij_to_ji_[ij]], &q[i]);
            }
            for (int w = nbocc; w < naocc; ++w) {
                const auto& g = mixed[i * nsomo + w - nbocc];
                const int iw = external[i] + w - nbocc;
                q[i](iw) += cg::dot(g, v[w]);
                cg::axpy(v[i](iw), g, &q[w]);
            }
        }
        for (int l = k; l >= 0; --l) {
            double overlap = 0.0;
            for (int i = 0; i < naocc; ++i) overlap += cg::dot(basis[l][i], q[i]);
            if (l == k) alpha.push_back(overlap);
            for (int i = 0; i < naocc; ++i) cg::axpy(-overlap, basis[l][i], &q[i]);
        }
        norm2 = 0.0;
        for (const auto& row : q) norm2 += cg::dot(row, row);
        beta.push_back(std::sqrt(norm2));

        Tensor<double, 2> projected("Lanczos tridiagonal", k + 1, k + 1);
        projected.zero();
        for (int l = 0; l <= k; ++l) {
            projected(l, l) = alpha[l];
            if (l) projected(l - 1, l) = projected(l, l - 1) = beta[l - 1];
        }
        Tensor<double, 1> values;
        const auto vectors = tensor_syev_descending(projected, values);
        curvature = values(0) - 1.0;
        error = beta[k] * std::abs(vectors(k, 0));
        if (!std::isfinite(curvature) || !std::isfinite(error))
            throw PSIEXCEPTION("Nonfinite Brueckner stability estimate.");
        if (error <= tolerance) break;
        for (auto& row : q) cg::scale(1.0 / beta[k], &row);
    }
    set_scalar_variable("BRUECKNER STABILITY MAX CURVATURE", curvature);
    set_scalar_variable("BRUECKNER STABILITY RESIDUAL", error);
    set_scalar_variable("BRUECKNER STABILITY ITERATIONS", basis.size());
    set_scalar_variable("BRUECKNER STABILITY CONVERGED", error <= tolerance);
    outfile->Printf("    Largest projected overlap curvature (Ritz): % .10e  residual: %.3e  steps: %zu\n",
                    curvature, error, basis.size());
    if (curvature > tolerance)
        outfile->Printf("    WARNING: positive curvature detected. Brueckner orbitals may be unstable.\n");
    else if (error > tolerance || curvature >= -tolerance)
        outfile->Printf("    Inconclusive stability test (unresolved or near-zero curvature).\n");
    else
        outfile->Printf("    No positive curvature found in the sampled orbital subspace.\n");
    if (error > tolerance) outfile->Printf("    WARNING: stability Ritz estimate did not converge.\n");
}

double DLPNOCCSD::compute_energy_impl() {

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
        track_brueckner_ranks_ = false;
        std::vector<BruecknerPairRanks>().swap(brueckner_mp2_ranks_);
        std::vector<BruecknerPairRanks>().swap(brueckner_cc_ranks_);
        int iteration = 0;
        double previous_T1_max = 0.0;
        bool previous_second_order = false;
        int second_order_steps = 0;
        const auto step = options_.get_str("DLPNO_BRUECKNER_STEP");
        outfile->Printf("    Brueckner orbital step: %s\n", step.c_str());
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
        // kappa_total, R_kappa_old, the two live DIIS tensors and fixed reference
        // orbitals survive across inner correlation solves.
        const size_t kappa_words = checked_mul_size(nactmo, nactmo);
        const size_t rotations = checked_add_size(checked_mul_size(4, kappa_words), checked_mul_size(nbf, nactmo));
        brueckner_memory_doubles_ = checked_add_size(
            rotations, diis_memory_words(kappa_words, use_brueckner_diis ? BRUECKNER_DIIS_MAX_VECS : 0));
        SharedMatrix C_brueckner_ref;
        SharedMatrix kappa_total =
            std::make_shared<Matrix>("Accumulated fixed-reference Brueckner kappa", nactmo, nactmo);
        SharedMatrix R_kappa_old;
        double previous_T1_rms = 0.0;
        constexpr double BRUECKNER_MAX_STEP = 0.05;

        Tensor<double, 2> kappa_diis_amp("brueckner_kappa_diis", nactmo, nactmo);
        Tensor<double, 2> kappa_diis_err("brueckner_R_kappa_diis", nactmo, nactmo);
        kappa_diis_amp.zero();
        kappa_diis_err.zero();
        DlpnoDiisGraph brueckner_diis(std::max(2, BRUECKNER_DIIS_MAX_VECS), "dlpno_brueckner_diis");
        brueckner_diis.add_pair(kappa_diis_amp, kappa_diis_err);
        brueckner_diis.finalize();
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

            // A rank lock changes the local residual surface. Drop Pulay vectors
            // once on each new lock, not every time the floor is subsequently used.
            size_t locks = 0;
            for (const auto* stage : {&brueckner_mp2_ranks_, &brueckner_cc_ranks_})
                for (const auto& pair : *stage)
                    if (pair.baseline.raised || pair.delta.raised || pair.guard.raised) ++locks;
            if (locks) outfile->Printf("    Brueckner: stabilized %zu oscillating pair selections.\n", locks);

            // A localization branch change invalidates the local linear model
            // represented by both Pulay history and the preceding mixed T1
            // residual.  setup_orbitals() has already aligned harmless phase
            // and permutation changes; this flag is reserved for a genuinely
            // poor occupied-frame transport or maximum-overlap match.
            if (locks || brueckner_localization_frame_discontinuous_) {
                if (brueckner_diis.subspace_size() > 0) {
                    brueckner_diis.reset();
                    brueckner_diis_vectors_since_reset = 0;
                }
                R_kappa_old.reset();
                previous_T1_rms = 0.0;
                previous_T1_max = 0.0;
                previous_second_order = false;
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
            std::vector<int> external_paos(nbf);
            std::iota(external_paos.begin(), external_paos.end(), 0);
            const auto S_external = subtensor_rows_and_cols(S_pao_, external_paos, external_paos);
            const auto F_external = subtensor_rows_and_cols(F_pao_, external_paos, external_paos);
            auto [X_pao_canon, e_pao_canon] = orthocanonicalizer_tensor(S_external, F_external);
            const auto C_pao_canon =
                tensor_gemm<false, false>(subtensor_cols(C_pao_, external_paos), X_pao_canon, "Canonical PAOs");
            if (static_cast<int>(C_pao_canon.dim(1)) != nvirt) {
                throw PSIEXCEPTION("The canonical PAO rank changed during the Brueckner optimization.");
            }

            // At macroiteration zero, [C_lmo C_pao_canon] is an orthonormal
            // active occupied/virtual reference.  Subsequent optimizer
            // orbitals are always reconstructed from this matrix.
            if (!C_brueckner_ref) {
                C_brueckner_ref = tensor_to_matrix(tensor_horzcat(C_lmo_, C_pao_canon, "Brueckner reference orbitals"),
                                                   "Brueckner reference orbitals");
            }

            SharedMatrix U = kappa_total->clone();
            U->expm(4, true);
            const auto U_t = matrix_to_tensor(*U, "U");
            SharedMatrix C_opt =
                tensor_to_matrix(tensor_gemm<false, true>(matrix_to_tensor(*C_brueckner_ref, "C_brueckner_ref"), U_t),
                                 "C_opt");
            // Use the physical angles x = M^-1 P^T t1. For RO the appended SOMOs are
            // beta virtuals only. Redundant SOMO -> SOMO rotations are excluded.
            const auto t = brueckner_amplitudes();
            const int nbocc = nbeta_ - nfrzc(), nsomo = naocc - nbocc;
            OrbitalRows x(naocc);
            for (int i = 0; i < naocc; ++i) {
                x[i] = t.alpha[i];
                if (i >= nbocc) continue;
                const int external = n_pno_[i_j_to_ij_[i][i]] - nsomo;
                for (int a = 0; a < external; ++a) x[i](a) = 0.5 * (t.alpha[i](a) + t.beta[i](a));
                for (int w = 0; w < nsomo; ++w) x[i](external + w) = t.beta[i](external + w);
            }
            // Share both bridges between the raw singles and preconditioned direction.
            const auto C_opt_t = matrix_to_tensor(*C_opt, "C_opt");
            const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
            const auto C_occ = tensor_subcols(C_opt_t, naocc, "C_occ");
            const auto S_ij = tensor_overlap(C_occ, S_ao, C_lmo_, "S_ij");
            const auto S_p_pao = tensor_overlap(C_opt_t, S_ao, C_pao_, "S_p_pao");
            SharedMatrix kappa_opt = brueckner_generator(S_ij, S_p_pao, x, true);
            const double T1_max = scalar_variable("BRUECKNER ORBITAL RESIDUAL MAX");
            const bool converged = T1_max < BRUECKNER_R_CONV;
            const bool grew = previous_T1_max > 0.0 && T1_max > previous_T1_max;
            // A new frame has no usable history. Try the corrected direction first,
            // then on slow reduction or final approach. Fall back once after growth.
            const bool slow = previous_T1_max == 0.0 || T1_max >= 0.5 * previous_T1_max;
            // Start watching only after a slow orbital step. A rank reversal
            // must still be observed in subsequent matched frames.
            if (!converged && previous_T1_max > 0.0 && slow) track_brueckner_ranks_ = true;
            const bool correct = !converged && (step == "SECOND_ORDER" ||
                (step == "AUTO" && !(grew && previous_second_order) && (slow || T1_max < 10.0 * BRUECKNER_R_CONV)));
            std::vector<std::vector<int>> pairs(naocc);
            if (correct || converged) {
                for (size_t ij = 0; ij < ij_to_i_j_.size(); ++ij) pairs[ij_to_i_j_[ij].first].push_back(ij);
            }
            const double T1_rms = kappa_opt->rms();

            outfile->Printf("\n    Brueckner Iteration %d: Energy = %16.12f, Max |T1| = %10.3e, RMS T1 = %10.3e\n",
                            iteration, e_dlpno_ccsd, T1_max, T1_rms);

            if (converged) {
                brueckner_converged_ = true;
                outfile->Printf("    Brueckner orbital optimization converged in %d iterations!\n", iteration);

                // Diagnose the converged reference exactly once, before any higher-rank or Lambda stage.
                timer_on("DLPNO: Brueckner stability");
                brueckner_stability(pairs);
                timer_off("DLPNO: Brueckner stability");
                set_scalar_variable("BRUECKNER SECOND ORDER STEPS", second_order_steps);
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
            const auto kappa_opt_t = matrix_to_tensor(*kappa_opt, "kappa_opt");
            SharedMatrix R_kappa =
                tensor_to_matrix(tensor_project(U_t, kappa_opt_t, true), "R_kappa");
            SharedMatrix R_kappa_t = R_kappa->transpose();
            R_kappa->subtract(R_kappa_t);
            R_kappa->scale(0.5);

            // Discard stale history on max-residual growth or a large RMS increase.
            if (grew) R_kappa_old.reset();
            if (brueckner_diis.subspace_size() > 0 &&
                (grew || (previous_T1_rms > 0.0 && T1_rms > 1.5 * previous_T1_rms))) {
                outfile->Printf("    Resetting Brueckner DIIS after a T1 residual increase (%10.3e -> %10.3e).\n",
                                previous_T1_rms, T1_rms);
                brueckner_diis.reset();
                brueckner_diis_vectors_since_reset = 0;
            }
            previous_T1_rms = T1_rms;

            // First inverse-series correction to (I - M^-1 P^T T2 P) y = x.
            // Keep the unpreconditioned singles in the Pulay error and stopping test.
            auto direction = R_kappa;
            if (correct) {
                const auto correction = brueckner_doubles_action(x, pairs);
                for (int i = 0; i < naocc; ++i) cg::axpy(1.0, correction[i], &x[i]);
                const auto trial = matrix_to_tensor(*brueckner_generator(S_ij, S_p_pao, x, false), "Brueckner trial");
                direction = tensor_to_matrix(tensor_project(U_t, trial, true), "Transported Brueckner trial");
                ++second_order_steps;
            }
            outfile->Printf("    Brueckner direction: %s\n", correct ? "SECOND_ORDER" : "FIRST_ORDER");
            previous_T1_max = T1_max;
            previous_second_order = correct;
            SharedMatrix dkappa = direction->clone();
            dkappa->scale(B_ALPHA);
            if (T1_max <= BRUECKNER_GMIX_START && R_kappa_old) {
                SharedMatrix R_kappa_mix = R_kappa_old->clone();
                R_kappa_mix->scale(1.0 - B_ALPHA);
                dkappa->add(R_kappa_mix);
            }
            R_kappa_old = direction->clone();

            // Trust-region safeguard for both ordinary and DIIS steps.
            const double dkappa_max = dkappa->absmax();
            if (dkappa_max > BRUECKNER_MAX_STEP) dkappa->scale(BRUECKNER_MAX_STEP / dkappa_max);

            SharedMatrix kappa_old = kappa_total->clone();
            kappa_total->add(dkappa);
            SharedMatrix kappa_fp = kappa_total->clone();

            bool diis_applied = false;
            if (use_brueckner_diis && iteration >= BRUECKNER_DIIS_START) {
                const size_t n_kappa_bytes = static_cast<size_t>(nactmo) * nactmo * sizeof(double);
                std::memcpy(kappa_diis_amp.data(), kappa_total->pointer()[0], n_kappa_bytes);
                std::memcpy(kappa_diis_err.data(), R_kappa->pointer()[0], n_kappa_bytes);
                brueckner_diis.step();
                ++brueckner_diis_vectors_since_reset;
                if (brueckner_diis_vectors_since_reset > BRUECKNER_DIIS_DELAY &&
                    brueckner_diis.subspace_size() >= 2) {
                    std::memcpy(kappa_total->pointer()[0], kappa_diis_amp.data(), n_kappa_bytes);
                    diis_applied = true;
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
                brueckner_diis.reset();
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
                outfile->Printf("    Applied Brueckner DIIS with %zu stored vectors.\n",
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
    ccsd_graphs_.clear();
    // Orbital updates and the left equations use the parent energies until the last
    // stage finishes. Only now distinguish those stages from standalone CBS results.
    if (is_post_ccsd_t()) {
        set_scalar_variable("DLPNO MP2 STAGE CORRELATION ENERGY", variables_.at("MP2 CORRELATION ENERGY"));
        set_scalar_variable("DLPNO MP2 STAGE TOTAL ENERGY", variables_.at("MP2 TOTAL ENERGY"));
        set_scalar_variable("DLPNO CCSD STAGE CORRELATION ENERGY", variables_.at("CCSD CORRELATION ENERGY"));
        set_scalar_variable("DLPNO CCSD STAGE TOTAL ENERGY", variables_.at("CCSD TOTAL ENERGY"));
        // As for (Q0), expose a stage total without changing CURRENT ENERGY or the CBS labels.
        const double t0 = variables_.at("DLPNO SEMICANONICAL (T0) ENERGY") +
                          (options_.get_bool("DLPNO_TNO_CORRECTION") ? variables_.at("DLPNO TNO TRUNCATION ERROR") : 0.0);
        set_scalar_variable("DLPNO (T0) STAGE CORRECTION ENERGY", t0);
        set_scalar_variable("DLPNO CCSD(T0) STAGE CORRELATION ENERGY", variables_.at("CCSD CORRELATION ENERGY") + t0);
        set_scalar_variable("DLPNO CCSD(T0) STAGE TOTAL ENERGY", variables_.at("CCSD TOTAL ENERGY") + t0);
        set_scalar_variable("DLPNO CCSD(T) STAGE CORRELATION ENERGY", variables_.at("CCSD(T) CORRELATION ENERGY"));
        set_scalar_variable("DLPNO CCSD(T) STAGE TOTAL ENERGY", variables_.at("CCSD(T) TOTAL ENERGY"));
        set_scalar_variable("DLPNO (T) STAGE CORRECTION ENERGY", variables_.at("(T) CORRECTION ENERGY"));
        for (const auto* label : {"MP2 CORRELATION ENERGY", "MP2 TOTAL ENERGY", "MP2 SINGLES ENERGY",
                                  "MP2 DOUBLES ENERGY", "CCSD CORRELATION ENERGY", "CCSD TOTAL ENERGY",
                                  "CCSD(T) CORRELATION ENERGY", "CCSD(T) TOTAL ENERGY", "(T) CORRECTION ENERGY"})
            variables_.erase(label);

        if (algorithm_ != DLPNOMethod::CCSDT) {
            set_scalar_variable("DLPNO CCSDT STAGE CORRELATION ENERGY", variables_.at("CCSDT CORRELATION ENERGY"));
            set_scalar_variable("DLPNO CCSDT STAGE TOTAL ENERGY", variables_.at("CCSDT TOTAL ENERGY"));
            set_scalar_variable("DLPNO T STAGE CORRECTION ENERGY", variables_.at("T CORRECTION ENERGY"));
            variables_.erase("CCSDT CORRELATION ENERGY");
            variables_.erase("CCSDT TOTAL ENERGY");
            variables_.erase("T CORRECTION ENERGY");
        }
        if (algorithm_ == DLPNOMethod::CCSDTQ) {
            set_scalar_variable("DLPNO CCSDT(Q) STAGE CORRELATION ENERGY", variables_.at("CCSDT(Q) CORRELATION ENERGY"));
            set_scalar_variable("DLPNO CCSDT(Q) STAGE TOTAL ENERGY", variables_.at("CCSDT(Q) TOTAL ENERGY"));
            set_scalar_variable("DLPNO (Q) STAGE CORRECTION ENERGY", variables_.at("(Q) CORRECTION ENERGY"));
            variables_.erase("CCSDT(Q) CORRELATION ENERGY");
            variables_.erase("CCSDT(Q) TOTAL ENERGY");
            variables_.erase("(Q) CORRECTION ENERGY");
        }
    } else if (algorithm_ == DLPNOMethod::CCSD_T && options_.get_bool("T0_APPROXIMATION")) {
        variables_.erase("CCSD(T) CORRELATION ENERGY");
        variables_.erase("CCSD(T) TOTAL ENERGY");
        variables_.erase("(T) CORRECTION ENERGY");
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
    const bool delta = delta_pno_enabled(options_);
    outfile->Printf("    DLPNO_DELTA_PNO  = %s\n", delta ? "true" : "false");
    if (delta) {
        outfile->Printf("    DLPNO_DELTA_PNO_TWO_STAGE = %s\n",
                        options_.get_bool("DLPNO_DELTA_PNO_TWO_STAGE") ? "true" : "false");
        outfile->Printf("    T_CUT_DELTA_PNO  = %6.4e\n", delta_pno_cutoff(options_));
    }
    outfile->Printf("    T_CUT_PNO        = %6.4e \n", T_CUT_PNO_);
    outfile->Printf("    T_DIAG_SCALE     = %6.4e \n", T_CUT_PNO_DIAG_SCALE_);
    outfile->Printf("    T_CORE_SCALE     = %6.4e \n", T_CUT_PNO_CORE_SCALE_);
    outfile->Printf("    T_CUT_TRACE      = %6.4e \n", T_CUT_TRACE_);
    outfile->Printf("    T_CUT_ENERGY     = %6.4e \n", T_CUT_ENERGY_);
    outfile->Printf("    T_CUT_PAIRS      = %6.4e \n", T_CUT_PAIRS_);
    outfile->Printf("    T_CUT_PAIRS_MP2  = %6.4e \n", T_CUT_PAIRS_MP2_);
    outfile->Printf("    T_CUT_PRE        = %6.4e \n", T_CUT_PRE_);
    outfile->Printf("    T_CUT_DO_PRE     = %6.4e \n", T_CUT_DO_PRE_);
    outfile->Printf("    T_CUT_MKN        = %6.4e \n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_MKN_DIAG   = %6.4e \n", T_CUT_MKN_DIAG_);
    outfile->Printf("    T_CUT_MKN_PRE    = %6.4e \n", T_CUT_MKN_PRE_);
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
    print_pno_convergence();
    print_ccsd_thresholds();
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
        if (T_ia_[i].size() > 0) {
            t1diag += cg::dot(T_ia_[i], T_ia_[i]);
        }
    }
    t1diag = std::sqrt(t1diag / (2.0 * naocc));
    if (is_post_ccsd_t()) set_scalar_variable("DLPNO CCSD STAGE T1 DIAGNOSTIC", t1diag);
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
    print_pno_convergence();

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
                    T_ia_spin_[static_cast<int>(SpinCase::Alpha)][i](a) +
                    T_ia_spin_[static_cast<int>(SpinCase::Beta)][i](a);
                t1diag_norm += t_spin_adapted * t_spin_adapted;
            }
            for (int a = n_external; a < n_pno_[ii]; ++a) {
                const double t_beta =
                    T_ia_spin_[static_cast<int>(SpinCase::Beta)][i](a);
                t1diag_norm += 2.0 * t_beta * t_beta;
            }
        } else {
            for (int a = 0; a < n_external; ++a) {
                const double t_alpha =
                    T_ia_spin_[static_cast<int>(SpinCase::Alpha)][i](a);
                t1diag_norm += 2.0 * t_alpha * t_alpha;
            }
        }
    }

    return n_active_electrons > 0 ? 0.5 * std::sqrt(t1diag_norm / n_active_electrons) : 0.0;
}

void RO_DLPNOCCSD::print_results() {
    const double t1diag = ro_t1_diagnostic();
    if (is_post_ccsd_t()) set_scalar_variable("DLPNO CCSD STAGE T1 DIAGNOSTIC", t1diag);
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
     * The energy bookkeeping below is spin resolved. The Jiang occupation,
     * trace and energy tests use one common density per pair. Its external
     * block also includes the semi-internal partners in compute_pair_energies.
     */
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const std::array<Tensor<double, 2>, 2> F_lmo_spin = {
        tensor_project(C_lmo_, F_reference_a_, true),
        tensor_project(C_lmo_, F_reference_b_, true)};
    const std::array<Tensor<double, 2>, 2> F_pao_spin = {
        tensor_project(C_pao_, F_reference_a_, true),
        tensor_project(C_pao_, F_reference_b_, true)};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_)};

    if (print_header) {
        outfile->Printf("\n  ==> Spin-Restricted Open-Shell Semicanonical MP2 Pair Prescreening <==\n\n");
    }

    for (auto& block : sromp2_pair_energies_) block.assign(n_lmo_pairs, 0.0);
    size_t cache_words = memory_ / (50 * sizeof(double));
    const auto canonical_pao_ij = pair_pao_cache(cache_words);

    std::vector<double> e_ijs(n_lmo_pairs, 0.0);

    const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    size_t fallbacks = 0;
    const auto factors = pair_metric_factors(metric_mode, cache_words, fallbacks);
    if (fallbacks) outfile->Printf("    Repeated metric domains requiring LU fallback: %zu\n", fallbacks);
    std::vector<std::string> solve_errors(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i > j) continue;

        const int npao_ij = lmopair_to_paos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        Tensor<double, 2> i_qa("Three-index Integrals", naux_ij, npao_ij);
        Tensor<double, 2> j_qa("Three-index Integrals", naux_ij, npao_ij);

        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            const int q = lmopair_to_ribfs_[ij][q_ij];
            const int centerq = ribasis_->function_to_center(q);
            const auto& lmo = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(i_qa, q_ij, qia_[q], lmo[i], lmopair_to_paos_[ij], pao);
            gather_df_row(j_qa, q_ij, qia_[q], lmo[j], lmopair_to_paos_[ij], pao);
        }

        std::string err;
        if (solve_pair_metric(ij, i_qa, metric_mode, factors, err) != 0) {
            solve_errors[ij] = "RO_DLPNOCCSD::compute_pair_energies failed for pair (" + std::to_string(i) + "," +
                               std::to_string(j) + ") [ij=" + std::to_string(ij) + "]: " + err;
            continue;
        }
        // ==> Canonicalize PAOs of pair ij <== //
        std::pair<Tensor<double, 2>, Tensor<double, 1>> local_pao_ij;
        if (!canonical_pao_ij[ij].first) {
            try {
                local_pao_ij = canonical_paos_tensor(lmopair_to_paos_[ij], F_pao_);
            } catch (const std::exception& e) {
                solve_errors[ij] = "Canonical PAOs for pair " + std::to_string(ij) + " (size " +
                                   std::to_string(lmopair_to_paos_[ij].size()) + "): " + e.what();
                continue;
            }
        }
        const Tensor<double, 2>& X_pao_ij =
            canonical_pao_ij[ij].first ? *canonical_pao_ij[ij].first : local_pao_ij.first;
        const Tensor<double, 1>& e_pao_ij =
            canonical_pao_ij[ij].second ? *canonical_pao_ij[ij].second : local_pao_ij.second;

        const auto K_pao_ij = pair_exchange(i_qa, j_qa, X_pao_ij);
        const int ncan = static_cast<int>(K_pao_ij.dim(0));

        Tensor<double, 2> T_pao_ij(K_pao_ij);
        for (int a = 0; a < ncan; ++a) {
            for (int b = 0; b < ncan; ++b) {
                const double denominator = F_lmo_(i, i) + F_lmo_(j, j) - e_pao_ij(a) - e_pao_ij(b);
                T_pao_ij(a, b) /= denominator;
            }
        }

        const auto K_pao_ji = (i != j) ? transpose_tensor(K_pao_ij) : Tensor<double, 2>();
        const auto T_pao_ji = (i != j) ? transpose_tensor(T_pao_ij) : Tensor<double, 2>();

        for (const int pair : {ij, ji}) {
            const auto& [occ1, occ2] = ij_to_i_j_[pair];
            const auto& K = (pair == ij) ? K_pao_ij : K_pao_ji;
            const auto& T = (pair == ij) ? T_pao_ij : T_pao_ji;
            double e_aa = 0.0;
            if (occ1 != occ2 && ncan > 0) {
                const auto K_t = transpose_tensor(K);
                const auto T_t = transpose_tensor(T);
                Tensor<double, 2> L(K);
                cg::axpy(-1.0, K_t, &L);
                Tensor<double, 2> U(T);
                cg::axpy(-1.0, T_t, &U);
                e_aa = 0.25 * cg::dot(L, U);
            }
            const double e_ab = (occ2 < nbocc && ncan > 0) ? cg::dot(K, T) : 0.0;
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
                const double direct = cg::dot(K_pao_ij, T_pao_ij);
                const double same = 0.5 * (direct - cg::dot(K_pao_ij, transpose_tensor(T_pao_ij)));
                const double parallel = (i < nbocc && j < nbocc) ? 2 * same : same;
                e_ijs[ij] = parallel + (j < nbocc ? direct : 0.0);
                e_ijs[ji] = parallel + (i < nbocc ? direct : 0.0);
                de_sc_dipole_[ij] = e_ijs[ij] + e_ijs[ji] - e_sc;
            }
        }
        if (i == j && ncan > 0) {
            // ROHF Brillouin conditions apply to the spin-adapted orbital
            // rotations, not necessarily to Fa(ia) and Fb(ia) separately.
            // Assign their second-order f(ia)t(i,a) contribution to the
            // diagonal spatial pair.  It never changes pair survival because
            // diagonal pairs are retained unconditionally.
            double e_singles = 0.0;
            for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
                const int s = static_cast<int>(sigma);
                if (sigma == SpinCase::Beta && i >= nbocc) continue;
                const auto Fia_pao =
                    subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
                const auto Fia = tensor_gemm<false, false>(Fia_pao, X_pao_ij);
                const auto Fvv_pao =
                    subtensor_rows_and_cols(F_pao_spin[s], lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
                const auto Fvv = tensor_project(X_pao_ij, Fvv_pao, true);
                for (int a = 0; a < ncan; ++a) {
                    const double denominator = F_lmo_spin[s](i, i) - Fvv(a, a);
                    if (std::fabs(denominator) > 1.0e-12) {
                        e_singles += Fia(0, a) * Fia(0, a) / denominator;
                    }
                }
            }
            e_ijs[ij] += e_singles;
        }
    }
    check_parallel_errors(solve_errors);

    return e_ijs;
}

std::vector<double> RO_DLPNOCCSD::update_sromp2_pair_energies() {
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const std::array<Tensor<double, 2>, 2> F_lmo_spin = {
        tensor_project(C_lmo_, F_reference_a_, true),
        tensor_project(C_lmo_, F_reference_b_, true)};
    const std::array<Tensor<double, 2>, 2> F_pao_spin = {
        tensor_project(C_pao_, F_reference_a_, true),
        tensor_project(C_pao_, F_reference_b_, true)};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_)};
    for (auto& block : sromp2_pair_energies_) block.assign(n_lmo_pairs, 0.0);
    std::vector<double> e_ijs(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& K = K_iajb_[ij];
        const auto& T = T_iajb_[ij];
        const int npno_ij = n_pno_[ij];

        double e_aa = 0.0;
        if (i != j) {
            Tensor<double, 2> L(K);
            cg::axpy(-1.0, transpose_tensor(K), &L);
            Tensor<double, 2> U(T);
            cg::axpy(-1.0, transpose_tensor(T), &U);
            e_aa = 0.25 * cg::dot(L, U);
        }
        const double e_ab = (j < nbocc) ? cg::dot(K, T) : 0.0;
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
                const auto Fia_pao =
                    subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
                const auto Fia = tensor_gemm<false, false>(Fia_pao, X_pno_[ij]);
                const auto Fvv_pao =
                    subtensor_rows_and_cols(F_pao_spin[s], lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
                const auto Fvv = tensor_project(X_pno_[ij], Fvv_pao, true);
                for (int a = 0; a < npno_ij; ++a) {
                    const double denominator = F_lmo_spin[s](i, i) - Fvv(a, a);
                    if (std::fabs(denominator) > 1.0e-12) {
                        e_singles += Fia(0, a) * Fia(0, a) / denominator;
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
        // truncates one common PNO density for all spin cases, including
        // the external partners of excitations into beta SOMOs.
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
        keep_pair[ij] = i == j || (!crude && onepdm_requested_);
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
            T_sc_uv_.clear();
            T_sc_uv_.resize(n_lmo_pairs_init);
            de_sc_dipole_.assign(n_lmo_pairs_init, 0.0);
            if (lambda_requested_) {
                dT_sc_uv_.clear();
                dT_sc_uv_.resize(n_lmo_pairs_init);
            }
        }
        const auto e_ijs_crude = compute_pair_energies<true>();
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
        qij_.clear();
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
    for (auto& block : T_iajb_srolmp2_spin_) {
        block.clear();
        block.resize(n_lmo_pairs);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int npno_ij = n_pno_[ij];
        Tensor<double, 2> same_spin(T_iajb_[ij]);
        cg::axpy(-1.0, transpose_tensor(T_iajb_[ij]), &same_spin);

        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AA)][ij] = same_spin;
        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AB)][ij] = Tensor<double, 2>(T_iajb_[ij]);
        T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::BB)][ij] = same_spin;

        if (j >= nbocc) {
            T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::AB)][ij].zero();
        }
        if (i >= nbocc || j >= nbocc) {
            T_iajb_srolmp2_spin_[static_cast<int>(DoubleSpinCase::BB)][ij].zero();
        }
    }
}

void RO_DLPNOCCSD::recompute_pnos() {
    // Preserve the physical correction already accumulated in the first PNO
    // truncation, then add the second truncation in spin-adapted form.
    const auto e_before = update_sromp2_pair_energies();
    const auto de_pno_before = de_pno_;
    DLPNOCCSD::recompute_pnos();
    T_iajS_.clear();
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
            if (T_iajb_srolmp2_spin_[ds][ij].size() > 0) {
                T_iajb_spin_[ds][ij] = T_iajb_srolmp2_spin_[ds][ij];
            }
        }
    }
}

void RO_DLPNOCCSD::extend_virtual_by_somo() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbf = basisset_->nbf();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = nalpha_ - nbeta_;

    // Update PAO transformation matrix: append the same separately localized
    // SOMOs used in C_lmo_ (using canonical SOMOs here would give the occupied
    // and beta-virtual copies different rotations within the SOMO space).
    const auto C_somo = tensor_col_block(C_lmo_, nbocc, nsomo, "C_somo");
    C_pao_ = tensor_horzcat(C_pao_, C_somo, "Projected Atomic Orbitals + SOMOs");

    // Release the previous spin Fock blocks and recompute S_pao and F_pao
    F_pao_a_ = Tensor<double, 2>();
    F_pao_b_ = Tensor<double, 2>();
    const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
    S_pao_ = tensor_project(C_pao_, S_ao, true, "S_pao");
    F_pao_ = tensor_project(C_pao_, F_reference_a_, true, "F_pao");

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        if (i > j) continue;

        const int npao_ij = lmopair_to_paos_[ij].size();
        const int npno_ij = n_pno_[ij];

        if (schur_ && nsomo) {
            for (auto* frames : {&X_pno_large_, &U_ij_}) {
                const auto& A = (*frames)[ij];
                const int nr = static_cast<int>(A.dim(0));
                const int nc = static_cast<int>(A.dim(1));
                Tensor<double, 2> augmented("augmented", nr + nsomo, nc + nsomo);
                augmented.zero();
                for (int a = 0; a < nr; ++a)
                    for (int b = 0; b < nc; ++b) augmented(a, b) = A(a, b);
                for (int t = 0; t < nsomo; ++t) augmented(nr + t, nc + t) = 1.0;
                (*frames)[ij] = augmented;
                if (i < j) (*frames)[ji] = augmented;
            }
        }
        Tensor<double, 2> X_pno_new("X_pno", npao_ij + nsomo, npno_ij + nsomo);
        X_pno_new.zero();

        for (int u_ij = 0; u_ij < npao_ij; ++u_ij) {
            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                X_pno_new(u_ij, a_ij) = X_pno_[ij](u_ij, a_ij);
            } // end a_ij
        } // end u_ij

        for (int t = 0; t < nsomo; ++t) {
            X_pno_new(npao_ij + t, npno_ij + t) = 1.0;
        } // end t

        Tensor<double, 1> e_pno_new("e_pno", npno_ij + nsomo);

        for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
            e_pno_new(a_ij) = e_pno_[ij](a_ij);
        } // end for

        for (int t = 0; t < nsomo; ++t) {
            e_pno_new(npno_ij + t) = F_lmo_(nbocc + t, nbocc + t);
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

Tensor<double, 2> RO_DLPNOCCSD::T_iajb_spin_helper(const int ij, const SpinCase& sigma1, const SpinCase& sigma2) {
    const int ji = ij_to_ji_[ij];
    const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);
    const DoubleSpinCase double_sigma = to_double_spin(sigma1, sigma2);
    const int ds = static_cast<int>(double_sigma);

    if (s1 <= s2) {
        return (T_iajb_spin_[ds][ij].size() > 0) ? Tensor<double, 2>(T_iajb_spin_[ds][ij])
                                                 : Tensor<double, 2>("T_empty", 0, 0);
    }
    return transpose_tensor(T_iajb_spin_[ds][ji]);
}

void RO_DLPNOCCSD::spin_enforcer(std::vector<Tensor<double, 1>>& X_ia, const SpinCase& sigma) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    if (sigma == SpinCase::Alpha) {
        // For the alpha case, set the last nsomo virtual elements to zero
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            for (int a_ii = 0; a_ii < nsomo; ++a_ii) {
                X_ia[i](n_pno_[ii] - a_ii - 1) = 0.0;
            } // end a_ii
        } // end i
    } else if (sigma == SpinCase::Beta) {
        // For the beta case, set the last somo occupied amplitudes to zero
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = nbocc; i < nbocc + nsomo; ++i) {
            X_ia[i].zero();
        } // end i
    } else {
        throw PSIEXCEPTION("Undefined spin case in function RO_DLPNOCCSD::spin_enforcer");
    } // end else
}

void RO_DLPNOCCSD::double_spin_enforcer(std::vector<Tensor<double, 2>>& X_iajb, const DoubleSpinCase& double_sigma,
                                        bool reverse_ab) {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    if (double_sigma == DoubleSpinCase::AA) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            // AA spin case, last nsomo virtual elements are zero
            tensor_spin_enforcer_vv(X_iajb[ij], SpinCase::Alpha);
        }
    } else if (double_sigma == DoubleSpinCase::AB) {
        // For T2 amplitudes, yikes
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (!reverse_ab) {
                // AB spin case, for i, zero out last somo virtuals, for j... zero out occupied >= nbocc
                for (int a_ij = 0; a_ij < nsomo; ++a_ij) {
                    const int av = n_pno_[ij] - a_ij - 1;
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        X_iajb[ij](av, b_ij) = 0.0;
                    } // end b_ij
                } // end a_ij

                if (j >= nbocc) X_iajb[ij].zero();

            } else {
                if (i >= nbocc) X_iajb[ij].zero();

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < nsomo; ++b_ij) {
                        X_iajb[ij](a_ij, n_pno_[ij] - b_ij - 1) = 0.0;
                    } // end b_ij
                } // end a_ij

            } // end else
        } // end for
    } else if (double_sigma == DoubleSpinCase::BB) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            if (i >= nbocc || j >= nbocc) X_iajb[ij].zero();
        }
    } else {
        throw PSIEXCEPTION("Undefined spin case in function RO_DLPNOCCSD::double_spin_enforcer");
    } // end else
} // end function

void RO_DLPNOCCSD::tensor_spin_enforcer_qo(Tensor<double, 2>& X, int ij, SpinCase sigma) const {
    const int nbocc = nbeta_ - nfrzc();

    // Do nothing in alpha case, all occupied indices are valid
    if (sigma == SpinCase::Alpha) return;

    // Zero out occupied indices greater than nbocc (they are not occupied in beta case)
    if (sigma == SpinCase::Beta) {
        const size_t nr = X.dim(0);
        const size_t nc = X.dim(1);
        for (size_t k_ij = 0; k_ij < nc; ++k_ij) {
            if (lmopair_to_lmos_[ij][k_ij] >= nbocc) {
                for (size_t q_ij = 0; q_ij < nr; ++q_ij) {
                    X(q_ij, k_ij) = 0.0;
                }
            }
        }
    }
}

void RO_DLPNOCCSD::tensor_spin_enforcer_qv(Tensor<double, 2>& X, SpinCase sigma) const {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    // Do nothing in beta case, all virtual indices are valid
    if (sigma == SpinCase::Beta || nsomo <= 0) return;

    if (sigma == SpinCase::Alpha) {
        const size_t nr = X.dim(0);
        const size_t nc = X.dim(1);
        const size_t c_ext = nc - static_cast<size_t>(nsomo);
        for (size_t q_ij = 0; q_ij < nr; ++q_ij) {
            std::memset(&X(q_ij, c_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
        }
    }
}

void RO_DLPNOCCSD::tensor_spin_enforcer_oo(Tensor<double, 2>& X, int ij, SpinCase sigma) const {
    tensor_spin_enforcer_oo(X, ij, sigma, sigma);
}

void RO_DLPNOCCSD::tensor_spin_enforcer_oo(Tensor<double, 2>& X, int ij,
                                           SpinCase row_sigma, SpinCase col_sigma) const {
    const int nbocc = nbeta_ - nfrzc();
    const size_t nr = X.dim(0);
    const size_t nc = X.dim(1);

    // Rows and columns can carry different spins (for example, beta_ijkl in
    // an alpha-beta block).  Project each occupied index independently.
    if (row_sigma == SpinCase::Beta) {
        for (size_t k_ij = 0; k_ij < nr; ++k_ij) {
            if (lmopair_to_lmos_[ij][k_ij] >= nbocc) {
                std::memset(&X(k_ij, 0), 0, nc * sizeof(double));
            }
        }
    }
    if (col_sigma == SpinCase::Beta) {
        for (size_t l_ij = 0; l_ij < nc; ++l_ij) {
            if (lmopair_to_lmos_[ij][l_ij] >= nbocc) {
                for (size_t k_ij = 0; k_ij < nr; ++k_ij) X(k_ij, l_ij) = 0.0;
            }
        }
    }
}

Tensor<double, 2> RO_DLPNOCCSD::spin_pno_overlap(int ij, int kl, SpinCase sigma) {
    auto overlap = S_PNO(ij, kl);
    if (sigma == SpinCase::Alpha && nalpha_ != nbeta_) {
        tensor_spin_enforcer_vv(overlap, sigma);
    }
    return overlap;
}

void RO_DLPNOCCSD::form_projected_singles() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    prime_tensor_liveness_tokens(T_ia_spin_);

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        T_n_ij_spin_[s].clear();
        T_n_ij_spin_[s].resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const int nlmo_ij = lmopair_to_lmos_[ij].size();
            const int npno_ij = n_pno_[ij];
            T_n_ij_spin_[s][ij] = Tensor<double, 2>("T_n_ij_spin", nlmo_ij, npno_ij);
            T_n_ij_spin_[s][ij].zero();

            for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
                const int n = lmopair_to_lmos_[ij][n_ij];
                if (sigma == SpinCase::Beta && n >= nbocc) continue;

                const int nn = i_j_to_ij_[n][n];
                const auto S_ij_nn = spin_pno_overlap(ij, nn, sigma);
                auto row = T_n_ij_spin_[s][ij](n_ij, All);
                cg::einsum("a <- ab ; b", 0.0, &row, 1.0, S_ij_nn, T_ia_spin_[s][n]);
            }
        }
    }
    prime_tensor_liveness_tokens(T_n_ij_spin_);
}

void RO_DLPNOCCSD::t1_ints_spin() {
    timer_on("DLPNO-ROCCSD: T1 Ints");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(T_n_ij_spin_);

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        i_Qk_t1_spin_[s].clear();
        i_Qa_t1_spin_[s].clear();
        i_Qk_t1_spin_[s].resize(n_lmo_pairs);
        i_Qa_t1_spin_[s].resize(n_lmo_pairs);
    }

    // Jiang and Toth Eqs. 1 and 3 (analogous to Jiang 2024 Eqs. 91--92).
    // Load QIA/QAB once per strong pair and reuse across both spins.
#pragma omp parallel
    {
    CcsdT1DressDfGraph t1_df_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int npno_ij = n_pno_[ij];
        const int i_ij = lmopair_to_lmos_dense_[ij][i];
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        // Always allocate these intermediates.  Invalid beta blocks and
        // screened pairs remain exactly zero, avoiding null tensors in
        // the spin-summed contractions downstream.
        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            i_Qk_t1_spin_[s][ij] = Tensor<double, 2>("i_Qk_t1_spin", naux_ij, nlmo_ij);
            i_Qa_t1_spin_[s][ij] = Tensor<double, 2>("i_Qa_t1_spin", naux_ij, npno_ij);
            i_Qk_t1_spin_[s][ij].zero();
            i_Qa_t1_spin_[s][ij].zero();
        }

        if (!strong) continue;

        Tensor<double, 3> qma_buf, qab_buf;
        const auto& Qma = QIA_PNO(ij, qma_buf);
        const auto& Qab = QAB_PNO(ij, qab_buf);

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && i >= nbocc) continue;

            // T_n_ij_spin_[s][ij] already enforces beta occupied zeros (k >= nbocc)
            // and alpha SOMO virtual zeros (a >= npno - nsomo).
            Tensor<double, 1> t_i("t_i", npno_ij);
            std::memcpy(t_i.data(), &T_n_ij_spin_[s][ij](i_ij, 0), static_cast<size_t>(npno_ij) * sizeof(double));

            // Eqs. 1 and 3 (analogous to Jiang 2024 Eqs. 91--92) via reusable symbolic CcsdT1DressDfGraph:
            //   B~(Q,ki) = B(Q,ki) + B(Q,ka) t(i,a),
            //   B~(Q,ai) = B(Q,ai) - t(k,a) B~(Q,ki) + B(Q,ab) t(i,b).
            i_Qk_t1_spin_[s][ij] = Tensor<double, 2>(i_Qk_ij_[ij]);
            i_Qa_t1_spin_[s][ij] = Tensor<double, 2>(i_Qa_ij_[ij]);
            t1_df_tpl.run(Qma, Qab, T_n_ij_spin_[s][ij], t_i, i_Qk_t1_spin_[s][ij], i_Qa_t1_spin_[s][ij]);

            // Reapply occupied/virtual ROHF projectors to the complete transformed tensors.
            tensor_spin_enforcer_qo(i_Qk_t1_spin_[s][ij], ij, sigma);
            tensor_spin_enforcer_qv(i_Qa_t1_spin_[s][ij], sigma);
        }
    }
    } // end omp parallel

    prime_tensor_liveness_tokens(i_Qk_t1_spin_);
    prime_tensor_liveness_tokens(i_Qa_t1_spin_);
    timer_off("DLPNO-ROCCSD: T1 Ints");
}

void RO_DLPNOCCSD::t1_fock_spin(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                std::array<Tensor<double, 2>, 2>* Fki_lambda,
                                std::array<std::vector<Tensor<double, 2>>, 2>* Fkc_lambda) {
    timer_on("DLPNO-ROCCSD: T1 Fock");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    prime_tensor_liveness_tokens(T_n_ij_spin_);
    prime_tensor_liveness_tokens(T_ia_spin_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(K_iajb_);

    // The bars denote dressing over contracted indices.  The Coulomb part
    // contains alpha + beta T1 density; exchange is same-spin only.
    std::array<Tensor<double, 2>, 2> Fki_bar;
    std::array<std::vector<Tensor<double, 2>>, 2> Fkc_bar;
    std::array<std::vector<Tensor<double, 1>>, 2> Fai_bar;
    std::array<std::vector<Tensor<double, 2>>, 2> Fab_bar;

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        Fki_bar[s] = (sigma == SpinCase::Alpha) ? F_lmo_a_ : F_lmo_b_;
        Fkc_bar[s].resize(n_lmo_pairs);
        Fai_bar[s].resize(naocc);
        Fab_bar[s].resize(n_lmo_pairs);
        Fkc_tilde_spin_[s].clear();
        Fkc_tilde_spin_[s].resize(n_lmo_pairs);
        Fai_tilde_spin_[s].clear();
        Fai_tilde_spin_[s].resize(naocc);
        Fab_tilde_spin_[s].clear();
        Fab_tilde_spin_[s].resize(n_lmo_pairs);
    }

    rho_Q_ = diagonal_density(&T_ia_spin_[0], &T_ia_spin_[1]);
    const auto& rho = rho_Q_;
    // Eq. 9 occupied/occupied barred block (analogous to Jiang 2024 Eq. 98).
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        if (T_n_ij_spin_[0][ij].size() == 0) continue;

        const double coulomb = rho.empty()
            ? cg::dot(T_n_ij_spin_[0][ij], J_ijmb_[ij]) + cg::dot(T_n_ij_spin_[1][ij], J_ijmb_[ij])
            : cg::dot(diagonal_fock_[i <= j ? ij : ji].Qij, rho[diagonal_fock_[ij].owner]);
        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;

            Fki_bar[s](i, j) += coulomb;
            Fki_bar[s](i, j) -= cg::dot(T_n_ij_spin_[s][ij], K_mibj_[ji]);
        }
    }

    // Remaining barred blocks (Jiang and Toth Eqs. 9--11; analogous to Jiang 2024 Eqs. 99--101).
    // The expensive DF objects exist only for strong pairs; all local CC equations
    // below intentionally use that same strong-pair space.
#pragma omp parallel
    {
    CcsdT1FockGraph ro_fock_diag_tpl(true);
    CcsdT1FockGraph ro_fock_offdiag_tpl(false);
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i > j) continue;

        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        // The DF integrals and Coulomb density are common to both output
        // spins. Load/contract once, including when QIA/QAB live on disk.
        Tensor<double, 3> qma_buf, qab_buf;
        Tensor<double, 1> projected;
        const Tensor<double, 3>* Qma_ptr = nullptr;
        const Tensor<double, 3>* Qab_ptr = nullptr;
        if (strong) {
            Qma_ptr = &QIA_PNO(ij, qma_buf);
            Qab_ptr = &QAB_PNO(ij, qab_buf);
            if (rho.empty()) {
                projected = Tensor<double, 1>("rho_Q", naux_ij);
                Tensor<double, 2> T_n_sum(T_n_ij_spin_[0][ij]);
                cg::axpy(1.0, T_n_ij_spin_[1][ij], &T_n_sum);
                cg::einsum("q <- qka ; ka", 0.0, &projected, 1.0, *Qma_ptr, T_n_sum);
            }
        }
        const auto& density_q = rho.empty() || !strong ? projected : rho[diagonal_fock_[ij].owner];

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);

            const auto F_kc_pao =
                subtensor_rows_and_cols(F_lmo_pao_spin[s], lmopair_to_lmos_[ij], lmopair_to_paos_[ij]);
            Fkc_bar[s][ij] = tensor_gemm<false, false>(F_kc_pao, X_pno_[ij], "Fkc_bar");
            Fab_bar[s][ij] = Tensor<double, 2>(F_pno_spin_[s][ij]);

            if (i == j) {
                const auto F_ai_pao =
                    subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
                Fai_bar[s][i] = Tensor<double, 1>("Fai_bar", npno_ij);
                const auto F_ai_pno = tensor_gemm<false, false>(F_ai_pao, X_pno_[ij]);
                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) Fai_bar[s][i](a_ij) = F_ai_pno(0, a_ij);
            }

            if (strong && !(sigma == SpinCase::Beta && i >= nbocc)) {
                const auto& Qma = *Qma_ptr;
                const auto& Qab = *Qab_ptr;

                // Coulomb + same-spin exchange dressing for Fkc_bar, Fab_bar, and Fai_bar
                // via reusable symbolic CcsdT1FockGraph (reuses lam_qam between Fab_bar and Fai_bar).
                if (i == j) {
                    ro_fock_diag_tpl.execute_bound("Qma", Qma, "Qab", Qab,
                                                   "density_q", density_q, "T_n", T_n_ij_spin_[s][ij],
                                                   "Fkc_bar", Fkc_bar[s][ij], "Fab_bar", Fab_bar[s][ij],
                                                   "i_Qa", i_Qa_ij_[ij], "i_Qk", i_Qk_ij_[ij],
                                                   "Fai_bar", Fai_bar[s][i]);
                } else {
                    ro_fock_offdiag_tpl.execute_bound("Qma", Qma, "Qab", Qab,
                                                      "density_q", density_q, "T_n", T_n_ij_spin_[s][ij],
                                                      "Fkc_bar", Fkc_bar[s][ij], "Fab_bar", Fab_bar[s][ij]);
                }
            }
            // Enforce the ROHF occupied/virtual interpretation explicitly.
            if (sigma == SpinCase::Alpha) {
                for (int a = 0; a < nsomo; ++a) {
                    const int av = npno_ij - a - 1;
                    for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) Fkc_bar[s][ij](k_ij, av) = 0.0;
                    if (i == j) Fai_bar[s][i](av) = 0.0;
                }
            } else {
                for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                    if (lmopair_to_lmos_[ij][k_ij] >= nbocc) {
                        for (int a = 0; a < npno_ij; ++a) Fkc_bar[s][ij](k_ij, a) = 0.0;
                    }
                }
                if (i == j && i >= nbocc) Fai_bar[s][i].zero();
            }
            tensor_spin_enforcer_vv(Fab_bar[s][ij], sigma);

            if (i != j) {
                Fkc_bar[s][ji] = Fkc_bar[s][ij];
                Fab_bar[s][ji] = Fab_bar[s][ij];
            }
        }
    }
    } // end omp parallel

    // Eq. 5 (analogous to Jiang 2024 Eq. 94).  Notice the plus sign from dressing the free occupied index.
    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        Fki_tilde_spin_[s] = Tensor<double, 2>(Fki_bar[s]);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;
            const int jj = i_j_to_ij_[j][j];
            const int i_jj = lmopair_to_lmos_dense_[jj][i];
            if (i_jj == -1 || Fkc_bar[s][jj].size() == 0) continue;

            Fki_tilde_spin_[s](i, j) += cg::dot(Fkc_bar[s][jj](i_jj, All), T_ia_spin_[s][j]);
        }

        if (sigma == SpinCase::Beta) {
            for (int k = 0; k < naocc; ++k) {
                for (int i = 0; i < naocc; ++i) {
                    if (k >= nbocc || i >= nbocc) Fki_tilde_spin_[s](k, i) = 0.0;
                }
            }
        }
    }

    // Eqs. 6--8 (analogous to Jiang 2024 Eqs. 95--97): form the free-index transformed blocks.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        for (const SpinCase sigma : spins) {
            const int s = static_cast<int>(sigma);

            // Eq. 6 is unchanged by the free-index T1 transformation, but in
            // the local algorithm it must be formed by the direct analogue of
            // Jiang Eq. 95.  Taking a row of Fkc_bar evaluates the contraction
            // after projecting every T1 amplitude into the current ij domain;
            // that is not the RHF DLPNO projection convention and does not
            // recover the closed-shell implementation at finite PNO cutoffs.
            Fkc_tilde_spin_[s][ij] = Tensor<double, 1>("Fkc_tilde_spin", npno_ij);
            const auto Fia_pao =
                subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ij]);
            const auto Fia_pno = tensor_gemm<false, false>(Fia_pao, X_pno_[ij]);
            for (int a = 0; a < npno_ij; ++a) Fkc_tilde_spin_[s][ij](a) = Fia_pno(0, a);

            for (const int k : lmopair_to_lmos_[ij]) {
                const int ik = i_j_to_ij_[i][k];
                const int kk = i_j_to_ij_[k][k];
                if (ik == -1 || kk == -1) continue;

                const auto S_ij_ik_s = spin_pno_overlap(ij, ik, sigma);
                Tensor<double, 1> K_T_ik("K_T_ik", n_pno_[ik]);
                K_T_ik.zero();

                // Coulomb density: sum the alpha and beta T1 amplitudes.
                for (const SpinCase tau : spins) {
                    if (tau == SpinCase::Beta && k >= nbocc) continue;
                    const int t = static_cast<int>(tau);
                    const auto S_ik_kk_t = spin_pno_overlap(ik, kk, tau);
                    Tensor<double, 1> T_k("T_k", n_pno_[ik]);
                    cg::einsum("c <- cp ; p", 0.0, &T_k, 1.0, S_ik_kk_t, T_ia_spin_[t][k]);
                    cg::einsum("a <- ac ; c", 1.0, &K_T_ik, 1.0, K_iajb_[ik], T_k);
                }

                // Exchange density: same spin only.
                if (!(sigma == SpinCase::Beta && k >= nbocc)) {
                    const auto S_ik_kk_s = spin_pno_overlap(ik, kk, sigma);
                    Tensor<double, 1> T_k("T_k", n_pno_[ik]);
                    cg::einsum("c <- cp ; p", 0.0, &T_k, 1.0, S_ik_kk_s, T_ia_spin_[s][k]);
                    cg::einsum("a <- ca ; c", 1.0, &K_T_ik, -1.0, K_iajb_[ik], T_k);
                }

                cg::einsum("a <- ap ; p", 1.0, &Fkc_tilde_spin_[s][ij], 1.0, S_ij_ik_s, K_T_ik);
            }

            if (sigma == SpinCase::Alpha) {
                for (int a = 0; a < nsomo; ++a) {
                    Fkc_tilde_spin_[s][ij](npno_ij - a - 1) = 0.0;
                }
            } else if (i >= nbocc) {
                Fkc_tilde_spin_[s][ij].zero();
            }

            if (i <= j) {
                Fab_tilde_spin_[s][ij] = Tensor<double, 2>(Fab_bar[s][ij]);
                if (strong) {
                    // Eq. 8 (analogous to Jiang 2024 Eq. 97) has a minus sign from e^{-T1} H e^{T1};
                    // this also recovers the validated closed-shell implementation.
                    cg::axpy(-1.0, tensor_gemm<true, false>(T_n_ij_spin_[s][ij], Fkc_bar[s][ij]),
                                         &Fab_tilde_spin_[s][ij]);
                }
                tensor_spin_enforcer_vv(Fab_tilde_spin_[s][ij], sigma);
                if (i != j) Fab_tilde_spin_[s][ji] = Fab_tilde_spin_[s][ij];
            }

            if (i == j) {
                // Eq. 7 (analogous to Jiang 2024 Eq. 96):
                // Fai~ = Fai_bar + Fab~ * T_i - T_n^T * Fki_bar(:, i)
                Fai_tilde_spin_[s][i] = Tensor<double, 1>(Fai_bar[s][i]);
                cg::einsum("a <- ab ; b", 1.0, &Fai_tilde_spin_[s][i], 1.0, Fab_tilde_spin_[s][ij],
                           T_ia_spin_[s][i]);
                Tensor<double, 1> F_ki("F_ki", nlmo_ij);
                for (int k_i = 0; k_i < nlmo_ij; ++k_i) {
                    F_ki(k_i) = Fki_bar[s](lmopair_to_lmos_[ij][k_i], i);
                }
                cg::einsum("a <- ka ; k", 1.0, &Fai_tilde_spin_[s][i], -1.0, T_n_ij_spin_[s][ij], F_ki);

                if (sigma == SpinCase::Alpha) {
                    for (int a = 0; a < nsomo; ++a) {
                        Fai_tilde_spin_[s][i](npno_ij - a - 1) = 0.0;
                    }
                } else if (i >= nbocc) {
                    Fai_tilde_spin_[s][i].zero();
                }
            }
        }
    }

    prime_tensor_liveness_tokens(Fkc_tilde_spin_);
    prime_tensor_liveness_tokens(Fai_tilde_spin_);
    prime_tensor_liveness_tokens(Fab_tilde_spin_);
    timer_off("DLPNO-ROCCSD: T1 Fock");
    // Only Lambda needs the barred blocks after the Fock transformation.
    if (Fki_lambda) *Fki_lambda = std::move(Fki_bar);
    if (Fkc_lambda) *Fkc_lambda = std::move(Fkc_bar);
}

std::array<std::vector<Tensor<double, 2>>, 3> RO_DLPNOCCSD::compute_beta() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    prime_tensor_liveness_tokens(i_Qk_t1_spin_);
    prime_tensor_liveness_tokens(T_iajb_spin_);

    // Jiang and Toth Eq. 13 (analogous to Jiang 2024 Eq. 82).
    std::array<std::vector<Tensor<double, 2>>, 3> beta_ijkl;
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = {DoubleSpinCase::AA, DoubleSpinCase::AB,
                                                                  DoubleSpinCase::BB};

    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
        beta_ijkl[static_cast<int>(double_sigma)].resize(n_lmo_pairs);
    }

#pragma omp parallel
    {
    CcsdBetaOoooGraph beta_ss_diag_tpl(true, 0.5);
    CcsdBetaOoooGraph beta_ss_offdiag_tpl(false, 0.5);
    CcsdBetaOoooGraph beta_ab_tpl(false, 1.0);
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const bool strong = (i_j_to_ij_strong_[i][j] != -1);

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            beta_ijkl[ds][ij] = Tensor<double, 2>("beta_spin", nlmo_ij, nlmo_ij);
            beta_ijkl[ds][ij].zero();
        }
        if (!strong) continue;

        Tensor<double, 3> qma_buf;
        const auto& Qma = QIA_PNO(ij, qma_buf);

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
            if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

            // Eqs. 13a--b (analogous to Jiang 2024 Eqs. 82a--b) via reusable symbolic CcsdBetaOoooGraph
            if (s1 == s2 && i == j) {
                beta_ss_diag_tpl.execute_bound("q_ik", i_Qk_t1_spin_[s1][ij],
                                               "Qma", Qma,
                                               "T2", T_iajb_spin_[ds][ij], "beta", beta_ijkl[ds][ij]);
            } else if (s1 == s2) {
                beta_ss_offdiag_tpl.execute_bound("q_ik", i_Qk_t1_spin_[s1][ij], "q_jk", i_Qk_t1_spin_[s2][ji],
                                                  "Qma", Qma,
                                                  "T2", T_iajb_spin_[ds][ij], "beta", beta_ijkl[ds][ij]);
            } else {
                beta_ab_tpl.execute_bound("q_ik", i_Qk_t1_spin_[s1][ij], "q_jk", i_Qk_t1_spin_[s2][ji],
                                          "Qma", Qma,
                                          "T2", T_iajb_spin_[ds][ij], "beta", beta_ijkl[ds][ij]);
            }

            // beta_ijkl carries an occupied sigma1 row and occupied sigma2
            // column.  The bare QIA factors are spatial tensors, so the T2
            // contribution must be projected explicitly in mixed-spin cases.
            tensor_spin_enforcer_oo(beta_ijkl[ds][ij], ij, sigma1, sigma2);
        }
    }
    } // end omp parallel

    return beta_ijkl;
}

RO_DLPNOCCSD::SpinPairTensorBlocks RO_DLPNOCCSD::compute_gamma() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    prime_tensor_liveness_tokens(T_n_ij_spin_);
    prime_tensor_liveness_tokens(T_ia_spin_);
    prime_tensor_liveness_tokens(J_ijmb_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(K_iajb_);

    constexpr std::array<SpinCase, 2> singles_spin_cases = {SpinCase::Alpha, SpinCase::Beta};

    // Jiang and Toth Eq. 14 (analogous to Jiang 2024 Eq. 83).
    SpinPairTensorBlocks gamma;

    for (const SpinCase sigma1 : singles_spin_cases) {
        const int s1 = static_cast<int>(sigma1);
        for (const SpinCase sigma2 : singles_spin_cases) {
            const int s2 = static_cast<int>(sigma2);
            gamma[s1][s2].resize(n_lmo_pairs);
        } // end sigma2
    } // end sigma1

#pragma omp parallel
    {
    CcsdGammaLocalGraph gamma_local_tpl;
    CcsdSinglesRingGraph gamma_sring_tpl(false);
    CcsdGammaDoublesRingGraph gamma_dring_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];

        const int npno_ki = n_pno_[ki];

        for (const SpinCase sigma1 : singles_spin_cases) {
            const int s1 = static_cast<int>(sigma1);

            for (const SpinCase sigma2 : singles_spin_cases) {
                const int s2 = static_cast<int>(sigma2);

                gamma[s1][s2][ki] = Tensor<double, 2>("gamma_spin", npno_ki, npno_ki);
                gamma[s1][s2][ki].zero();
                if (sigma1 == SpinCase::Beta && (k >= nbocc || i >= nbocc)) continue;

                // Eq. 14a (analogous to Jiang 2024 Eq. 83a): -t_l^a(s2) (ki|lc).
                // Eq. 14b (analogous to Jiang 2024 Eq. 83b): +t_i^b(s1) (kb|ac).
                {
                    auto S_ki_ii_s1 = spin_pno_overlap(ki, ii, sigma1);
                    gamma_local_tpl.execute_bound("T_n", T_n_ij_spin_[s2][ki], "J_ijmb", J_ijmb_[ki],
                                                  "S_ki_ii", S_ki_ii_s1, "T_i", T_ia_spin_[s1][i],
                                                  "K_ivvv", K_ivvv_[ki], "gamma", gamma[s1][s2][ki]);
                }

                // Eq. 14c (analogous to Jiang 2024 Eq. 83c): -t_i^b(s1) (kb|lc) t_l^a(s2).
                for (const int l : lmopair_to_lmos_[ki]) {
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;
                    const int kl = i_j_to_ij_[k][l];
                    const int ll = i_j_to_ij_[l][l];
                    if (kl == -1 || ll == -1) continue;

                    auto S_ki_kl_s2 = spin_pno_overlap(ki, kl, sigma2);
                    gamma_sring_tpl.run(T_n_ij_spin_[s2][ki], lmopair_to_lmos_dense_[ki][l],
                                        T_n_ij_spin_[s1][kl], lmopair_to_lmos_dense_[kl][i],
                                        K_iajb_[kl], S_ki_kl_s2, gamma[s1][s2][ki]);
                }

                // Eq. 14d (analogous to Jiang 2024 Eq. 83d): -1/2 t_li(s2,s1) (kd|lc).
                for (const int l : lmopair_to_lmos_[ki]) {
                    const int li = i_j_to_ij_[l][i], kl = i_j_to_ij_[k][l];
                    if (li == -1 || kl == -1) continue;
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;

                    auto T_iajb_li_s2_s1 = T_iajb_spin_helper(li, sigma2, sigma1);
                    auto S_li_kl_s1 = spin_pno_overlap(li, kl, sigma1);
                    auto S_ki_li_s2 = spin_pno_overlap(ki, li, sigma2);
                    auto S_kl_ki_s2 = spin_pno_overlap(kl, ki, sigma2);
                    // The authoritative spin-resolved contraction uses
                    // gamma_T2 = -1/2 T(li) K(kl).  Together with -J-gamma
                    // in Eq. 25 this gives the positive quadratic C term.
                    gamma_dring_tpl.execute_bound("S_ki_li", S_ki_li_s2, "T_li", T_iajb_li_s2_s1,
                                                  "S_li_kl", S_li_kl_s1, "K_kl", K_iajb_[kl],
                                                  "S_kl_ki", S_kl_ki_s2, "gamma", gamma[s1][s2][ki]);
                } // end l

                tensor_spin_enforcer_vv(gamma[s1][s2][ki], sigma2);
            } // end sigma2
        } // end sigma1
    } // end ki
    } // end omp parallel

    return gamma;
}

std::array<RO_DLPNOCCSD::SpinPairTensorBlocks, 2> RO_DLPNOCCSD::compute_delta() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    prime_tensor_liveness_tokens(T_n_ij_spin_);
    prime_tensor_liveness_tokens(T_ia_spin_);
    prime_tensor_liveness_tokens(K_mibj_);
    prime_tensor_liveness_tokens(J_ijmb_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(K_iajb_);

    constexpr std::array<SpinCase, 2> singles_spin_cases = {SpinCase::Alpha, SpinCase::Beta};

    // Jiang and Toth Eqs. 15--16 (analogous to Jiang 2024 Eq. 84).
    SpinPairTensorBlocks delta;
    SpinPairTensorBlocks delta_bar;

    for (const SpinCase sigma1 : singles_spin_cases) {
        const int s1 = static_cast<int>(sigma1);
        for (const SpinCase sigma2 : singles_spin_cases) {
            const int s2 = static_cast<int>(sigma2);
            delta[s1][s2].resize(n_lmo_pairs);
            delta_bar[s1][s2].resize(n_lmo_pairs);
        } // end sigma2
    } // end sigma1

#pragma omp parallel
    {
    CcsdDeltaLocalGraph delta_ss_local_tpl(1.0, -1.0, 1.0, -1.0);
    CcsdDeltaLocalGraph delta_os_local_tpl(1.0, 0.0, 1.0, 0.0);
    CcsdSinglesRingGraph delta_sring_tpl(true);
    CcsdDeltaDoublesRingGraph delta_dring_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ki = ij_to_ji_[ik];
        const int ii = i_j_to_ij_[i][i];

        const int npno_ik = n_pno_[ik];

        for (const SpinCase sigma1 : singles_spin_cases) {
            const int s1 = static_cast<int>(sigma1);
            for (const SpinCase sigma2 : singles_spin_cases) {
                const int s2 = static_cast<int>(sigma2);

                delta[s1][s2][ik] = Tensor<double, 2>("delta_spin", npno_ik, npno_ik);
                delta[s1][s2][ik].zero();
                delta_bar[s1][s2][ik] = Tensor<double, 2>("delta_bar_spin", npno_ik, npno_ik);
                delta_bar[s1][s2][ik].zero();

                if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                if (sigma2 == SpinCase::Beta && k >= nbocc) continue;

                // Eq. 15a (analogous to Jiang 2024 Eq. 84a):
                //   -t_l^a(s1) [(il|kc) - delta(s1,s2)(ik|lc)].
                // Eq. 15b (analogous to Jiang 2024 Eq. 84b):
                //   t_i^b(s1) [(kc|ab) - delta(s1,s2)(kb|ca)].
                {
                    auto S_ik_ii_s1 = spin_pno_overlap(ik, ii, sigma1);
                    if (s1 == s2) {
                        delta_ss_local_tpl.execute_bound("T_n", T_n_ij_spin_[s1][ik], "K_mibj", K_mibj_[ik],
                                                         "J_ijmb", J_ijmb_[ik], "S_ik_ii", S_ik_ii_s1,
                                                         "T_i", T_ia_spin_[s1][i], "K_ivvv", K_ivvv_[ki],
                                                         "delta", delta[s1][s2][ik]);
                    } else {
                        delta_os_local_tpl.execute_bound("T_n", T_n_ij_spin_[s1][ik], "K_mibj", K_mibj_[ik],
                                                         "S_ik_ii", S_ik_ii_s1, "T_i", T_ia_spin_[s1][i],
                                                         "K_ivvv", K_ivvv_[ki], "delta", delta[s1][s2][ik]);
                    }
                }

                // Eq. 15c (analogous to Jiang 2024 Eq. 84c):
                // -t_l^a(s1) [(lb|kc) - delta(s1,s2)(lc|kb)] t_i^b(s1).
                for (const int l : lmopair_to_lmos_[ik]) {
                    if (sigma1 == SpinCase::Beta && l >= nbocc) continue;
                    const int ll = i_j_to_ij_[l][l];
                    const int lk = i_j_to_ij_[l][k];
                    if (ll == -1 || lk == -1) continue;

                    Tensor<double, 2> L_lk(K_iajb_[lk]);
                    if (s1 == s2) cg::axpy(-1.0, transpose_tensor(K_iajb_[lk]), &L_lk);
                    auto S_lk_ik_s2 = spin_pno_overlap(lk, ik, sigma2);
                    delta_sring_tpl.run(T_n_ij_spin_[s1][ik], lmopair_to_lmos_dense_[ik][l],
                                        T_n_ij_spin_[s1][lk], lmopair_to_lmos_dense_[lk][i],
                                        L_lk, S_lk_ik_s2, delta[s1][s2][ik]);
                }

                // Eq. 16 (analogous to Jiang 2024 Eq. 84d):
                // \delta_{ik}^{ac} += 0.5 u_{il}^{ad} [2(kc|ld) - (kd|lc)]
                // => 0.5 u_{il}^{ad} L_{kl}^{cd} or 0.5 u_{il}^{ad} L_{lk}^{dc}
                for (const int l : lmopair_to_lmos_[ik]) {
                    const int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];
                    if (il == -1 || lk == -1) continue;

                    for (const SpinCase gamma : singles_spin_cases) {
                        if (gamma == SpinCase::Beta && l >= nbocc) continue;

                        auto S_ik_il_s1 = spin_pno_overlap(ik, il, sigma1);
                        auto T_il_s1_g = T_iajb_spin_helper(il, sigma1, gamma);
                        auto S_il_lk_g = spin_pno_overlap(il, lk, gamma);

                        Tensor<double, 2> L_lk(K_iajb_[lk]);
                        if (sigma2 == gamma) cg::axpy(-1.0, transpose_tensor(K_iajb_[lk]), &L_lk);
                        auto S_lk_ik_s2 = spin_pno_overlap(lk, ik, sigma2);

                        delta_dring_tpl.execute_bound("S_ik_il", S_ik_il_s1, "U_il", T_il_s1_g,
                                                      "S_il_lk", S_il_lk_g, "L_lk", L_lk,
                                                      "S_lk_ik", S_lk_ik_s2, "delta", delta_bar[s1][s2][ik]);
                    }
                } // end l

                // Rows carry s1 virtuals; columns carry s2 virtuals.
                if (sigma1 == SpinCase::Alpha) {
                    for (int a = 0; a < nsomo; ++a) {
                        const int av = npno_ik - a - 1;
                        for (int c = 0; c < npno_ik; ++c) {
                            delta[s1][s2][ik](av, c) = 0.0;
                            delta_bar[s1][s2][ik](av, c) = 0.0;
                        }
                    }
                }
                if (sigma2 == SpinCase::Alpha) {
                    for (int c = 0; c < nsomo; ++c) {
                        const int cv = npno_ik - c - 1;
                        for (int a = 0; a < npno_ik; ++a) {
                            delta[s1][s2][ik](a, cv) = 0.0;
                            delta_bar[s1][s2][ik](a, cv) = 0.0;
                        }
                    }
                }
            } // end sigma2
        } // end sigma1
    } // end ik
    } // end omp parallel

    return {std::move(delta), std::move(delta_bar)};
}

std::array<Tensor<double, 2>, 2> RO_DLPNOCCSD::compute_Fki_double_tilde() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();

    constexpr std::array<SpinCase, 2> singles_spin_cases = {SpinCase::Alpha, SpinCase::Beta};
    // Jiang and Toth Eq. 18 (analogous to Jiang 2024 Eq. 86).
    std::array<Tensor<double, 2>, 2> F_ki_double_tilde;

    // Begin from the spin-resolved T1-transformed occupied block.
    F_ki_double_tilde[static_cast<int>(SpinCase::Alpha)] =
        Tensor<double, 2>(Fki_tilde_spin_[static_cast<int>(SpinCase::Alpha)]);
    F_ki_double_tilde[static_cast<int>(SpinCase::Beta)] =
        Tensor<double, 2>(Fki_tilde_spin_[static_cast<int>(SpinCase::Beta)]);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            if (sigma == SpinCase::Beta && (i >= nbocc || j >= nbocc)) continue;

            for (const SpinCase gamma : singles_spin_cases) {
                for (const int l : lmopair_to_lmos_[ij]) {
                    const int il = i_j_to_ij_[i][l], jl = i_j_to_ij_[j][l];
                    if (il == -1 || jl == -1) continue;
                    if (gamma == SpinCase::Beta && l >= nbocc) continue;

                    const auto S_il_jl_s = spin_pno_overlap(il, jl, sigma);
                    const auto S_il_jl_g = spin_pno_overlap(il, jl, gamma);

                    const auto T_jl_s_g = T_iajb_spin_helper(jl, sigma, gamma);
                    const auto T_jl_s_g_proj = tensor_project(S_il_jl_s, T_jl_s_g, S_il_jl_g, false, true);

                    // The zero-ing of necessary virtuals is taken care of by the T amplitudes and overlaps S
                    F_ki_double_tilde[s](i, j) += cg::dot(K_iajb_[il], T_jl_s_g_proj);
                } // end l
            } // end gamma
        } // end sigma
    } // end ij

#pragma omp parallel for collapse(2)
    for (int k = 0; k < naocc; ++k) {
        for (int i = 0; i < naocc; ++i) {
            if (k >= nbocc || i >= nbocc) {
                F_ki_double_tilde[static_cast<int>(SpinCase::Beta)](k, i) = 0.0;
            }
        }
    }

    return F_ki_double_tilde;
}

void RO_DLPNOCCSD::compute_R_ia(
    std::array<std::vector<Tensor<double, 1>>, 2>& R_ia,
    std::array<std::vector<std::vector<Tensor<double, 1>>>, 2>& R_ia_buffer) {
    timer_on("DLPNO-ROCCSD: Compute R1");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(T_ia_spin_);
    prime_tensor_liveness_tokens(Fkc_tilde_spin_);

    constexpr std::array<SpinCase, 2> spins = {SpinCase::Alpha, SpinCase::Beta};

    // Eq. 12a (analogous to Jiang 2024 Eq. 87a): the one-body T1-transformed contribution.
    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            if (Fai_tilde_spin_[s][i].size() > 0) cg::axpby(1.0, Fai_tilde_spin_[s][i], 0.0, &R_ia[s][i]);
            if (sigma == SpinCase::Beta && i >= nbocc) R_ia[s][i].zero();
        }
        for (int thread = 0; thread < nthreads; ++thread) {
            for (int i = 0; i < naocc; ++i) R_ia_buffer[s][thread][i].zero();
        }
    }

    // Three-external and F*T2 pieces of Eq. 12 (analogous to Jiang 2024 Eqs. 88 and 90).
#pragma omp parallel
    {
    CcsdSinglesACGraph ac_ss_tpl(false, 0.5);
    CcsdSinglesACGraph ac_os_tpl(false, 1.0);
#pragma omp for schedule(dynamic, 1)
    for (int ik = 0; ik < n_lmo_pairs; ++ik) {
        const auto& [i, k] = ij_to_i_j_[ik];
        const int ki = ij_to_ji_[ik];
        const int ii = i_j_to_ij_[i][i];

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
                auto U_ki = T_iajb_spin_helper(ki, tau, sigma);
                if (s == t) {
                    cg::axpy(-1.0, T_iajb_spin_helper(ik, tau, sigma), &U_ki);
                }

                // 1/2 u(ki,cd)<kc|da> (same spin) or u(ki,cd)<kc|da> (opposite spin)
                // + F~(kc,tau) t(ik,ac;sigma,tau) (analogous to Jiang 2024 Eqs. 88a and 90)
                // via reusable symbolic CcsdSinglesACGraph.
                {
                    auto S_ki_ii_s = spin_pno_overlap(ki, ii, sigma);
                    auto T_ik = T_iajb_spin_helper(ik, sigma, tau);
                    auto S_ik_ii = S_PNO(ik, ii);
                    auto& ac_tpl = (s == t) ? ac_ss_tpl : ac_os_tpl;
                    ac_tpl.execute_bound("K_ivvv", K_ivvv_[ki], "U_ki", U_ki, "S_ki_ii", S_ki_ii_s,
                                         "T_ik", T_ik, "Fkc", Fkc_tilde_spin_[t][ki], "S_ik_ii", S_ik_ii,
                                         "R_buf", R_ia_buffer[s][thread][i]);
                }

                // The T1 part of the transformed three-external integral (analogous to Jiang 2024 Eq. 88b).
                for (const int l : lmopair_to_lmos_[ik]) {
                    if (sigma == SpinCase::Beta && l >= nbocc) continue;
                    const int kl = i_j_to_ij_[k][l];
                    const int ll = i_j_to_ij_[l][l];
                    if (kl == -1 || ll == -1) continue;

                    const auto S_kl_ki_t = spin_pno_overlap(kl, ki, tau);
                    const auto S_ki_kl_s = spin_pno_overlap(ki, kl, sigma);
                    const auto U_proj = tensor_project(S_kl_ki_t, U_ki, S_ki_kl_s, false, false);

                    const auto S_ii_ll_s = spin_pno_overlap(ii, ll, sigma);
                    const double coeff = prefactor * cg::dot(U_proj, K_iajb_[kl]);
                    cg::einsum("a <- ap ; p", 1.0, &R_ia_buffer[s][thread][i], -coeff,
                               S_ii_ll_s, T_ia_spin_[s][l]);
                }
            }
        }
    }
    } // end omp parallel

    // Negative occupied/external contraction in Eq. 12 (analogous to Jiang 2024 Eq. 89).
#pragma omp parallel
    {
    CcsdSinglesBGraph b_ss_tpl(0.5);
    CcsdSinglesBGraph b_os_tpl(1.0);
#pragma omp for schedule(dynamic, 1)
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

                // The NumPy reference forms u with the occupied-pair swap.
                auto U_kl = T_iajb_spin_helper(kl, sigma, tau);
                if (s == t) cg::axpy(-1.0, T_iajb_spin_helper(lk, sigma, tau), &U_kl);
                Tensor<double, 2> B_ia("B_ia", nlmo_kl, n_pno_[kl]);
                auto& b_tpl = (s == t) ? b_ss_tpl : b_os_tpl;
                b_tpl.execute_bound("K_mibj", K_mibj_[kl], "T_n", T_n_ij_spin_[s][kl],
                                    "K_iajb", K_iajb_[kl], "U_kl", U_kl, "B_ia", B_ia);

                for (int i_kl = 0; i_kl < nlmo_kl; ++i_kl) {
                    const int i = lmopair_to_lmos_[kl][i_kl];
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;
                    const int ii = i_j_to_ij_[i][i];
                    const auto S_kl_ii_s = spin_pno_overlap(kl, ii, sigma);
                    const auto b_row = B_ia(i_kl, All);
                    cg::einsum("p <- a ; ap", 1.0, &R_ia_buffer[s][thread][i], -1.0, b_row, S_kl_ii_s);
                }
            }
        }
    }
    } // end omp parallel

    for (const SpinCase sigma : spins) {
        const int s = static_cast<int>(sigma);
        for (int i = 0; i < naocc; ++i) {
            for (int thread = 0; thread < nthreads; ++thread) {
                if (R_ia[s][i].size() > 0) {
                    cg::axpy(1.0, R_ia_buffer[s][thread][i], &R_ia[s][i]);
                }
            }
        }
        spin_enforcer(R_ia[s], sigma);
    }

    timer_off("DLPNO-ROCCSD: Compute R1");
}

void RO_DLPNOCCSD::compute_R_iajb(std::array<std::vector<Tensor<double, 2>>, 3>& R_iajb,
                                  std::array<std::vector<Tensor<double, 2>>, 3>& Rn_iajb, CCSDTimings* timings) {
    timer_on("DLPNO-ROCCSD: Compute R2");

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int nbocc = nbeta_ - nfrzc();

    const auto beta_ijkl = compute_beta();
    if (timings) timings->record(timings->beta);
    const auto gamma_ki = compute_gamma();
    if (timings) timings->record(timings->gamma);
    auto delta_terms = compute_delta();
    if (timings) timings->record(timings->delta);
    const auto& delta_jk = delta_terms[0];
    const auto& delta_bar_jk = delta_terms[1];
    const auto F_ki_double_tilde = compute_Fki_double_tilde();
    if (timings) timings->record(timings->occupied);

    prime_tensor_liveness_tokens(i_Qa_t1_spin_);
    prime_tensor_liveness_tokens(T_n_ij_spin_);
    prime_tensor_liveness_tokens(T_iajb_spin_);

    constexpr std::array<SpinCase, 2> singles_spin_cases = {SpinCase::Alpha, SpinCase::Beta};
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = {DoubleSpinCase::AA, DoubleSpinCase::AB,
                                                                  DoubleSpinCase::BB};

    // Residual tensors persist across iterations.  Clear every spin block,
    // including invalid beta/SOMO blocks, before any early exit below.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            R_iajb[ds][ij].zero();
            Rn_iajb[ds][ij].zero();
        }
    }

    // Reusable per-thread symbolic ComputeGraph for RO-DLPNO-CCSD T1-dressed Qab and
    // spin-resolved particle-particle ladder (Jiang and Toth Eq. 20; analogous to Jiang 2024 Eqs. 76 & 93).
    struct RoPairLadderGraph {
        cg::Graph graph{"ro_ccsd_pair_ladder_tpl"};
        Tensor<double, 3> Qma{"Qma", 1, 1, 1};
        Tensor<double, 3> Qab{"Qab", 1, 1, 1};
        Tensor<double, 2> T_n_a{"T_n_a", 1, 1};
        Tensor<double, 2> T_n_b{"T_n_b", 1, 1};
        Tensor<double, 2> T_aa{"T_aa", 1, 1};
        Tensor<double, 2> T_ab{"T_ab", 1, 1};
        Tensor<double, 2> T_bb{"T_bb", 1, 1};
        Tensor<double, 2> R_aa{"R_aa", 1, 1};
        Tensor<double, 2> R_ab{"R_ab", 1, 1};
        Tensor<double, 2> R_bb{"R_bb", 1, 1};

        RoPairLadderGraph() {
            auto& Qab_t1_a = graph.scratch<double, 3>("Qab_t1_a", 1, 1, 1);
            auto& Qab_t1_b = graph.scratch<double, 3>("Qab_t1_b", 1, 1, 1);
            auto& Q_T = graph.scratch<double, 3>("Q_T", 1, 1, 1);
            {
                cg::CaptureGuard const guard(graph);
                // \widetilde{B}^{Q,s}_{ab} = B^{Q}_{ab} - t_{k}^{a,s} B^{Q}_{kb} (Jiang and Toth Eq. 20)
                cg::axpby(1.0, Qab, 0.0, &Qab_t1_a);
                cg::einsum("Qab <- ka ; Qkb", 1.0, &Qab_t1_a, -1.0, T_n_a, Qma);
                cg::axpby(1.0, Qab, 0.0, &Qab_t1_b);
                cg::einsum("Qab <- ka ; Qkb", 1.0, &Qab_t1_b, -1.0, T_n_b, Qma);
                // Particle-particle ladder for AA, AB, BB (Jiang and Toth Eq. 20; Jiang 2024 Eq. 76)
                cg::einsum("Qad <- Qac ; cd", 0.0, &Q_T, 1.0, Qab_t1_a, T_aa);
                cg::einsum("ab <- Qad ; Qbd", 1.0, &R_aa, 1.0, Q_T, Qab_t1_a);
                cg::einsum("Qad <- Qac ; cd", 0.0, &Q_T, 1.0, Qab_t1_a, T_ab);
                cg::einsum("ab <- Qad ; Qbd", 1.0, &R_ab, 1.0, Q_T, Qab_t1_b);
                cg::einsum("Qad <- Qac ; cd", 0.0, &Q_T, 1.0, Qab_t1_b, T_bb);
                cg::einsum("ab <- Qad ; Qbd", 1.0, &R_bb, 1.0, Q_T, Qab_t1_b);
            }
            graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
            graph.annotate_dims(Qab, {"naux", "npno", "npno"});
            graph.annotate_dims(T_n_a, {"nlmo", "npno"});
            graph.annotate_dims(T_n_b, {"nlmo", "npno"});
            graph.annotate_dims(T_aa, {"npno", "npno"});
            graph.annotate_dims(T_ab, {"npno", "npno"});
            graph.annotate_dims(T_bb, {"npno", "npno"});
            graph.annotate_dims(R_aa, {"npno", "npno"});
            graph.annotate_dims(R_ab, {"npno", "npno"});
            graph.annotate_dims(R_bb, {"npno", "npno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

#pragma omp parallel
    {
        RoPairLadderGraph ro_ladder_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int npno_ij = n_pno_[ij];

        // The CC equations in this first implementation are strong-pair only.
        // Weak/semicanonical/dipole corrections remain the existing MP2 ones.
        if (i_j_to_ij_strong_[i][j] == -1) continue;

        /*
         * The beta*T2 term (Eq. 21; analogous to Jiang 2024 Eq. 77) and F_bc''
         * (Eq. 17, used in Eq. 22; analogous to Jiang 2024 Eqs. 85 and 80) are
         * the only ROHF doubles terms that require general S(PNO_kl, PNO_ij)
         * overlaps.  Group them so LOW_MEMORY_OVERLAP can use the same
         * semi-direct algorithm as the RHF implementation: construct one
         * extended-PAO-by-PNO_ij overlap, then transform only the rows needed
         * by each kl pair.  This avoids rebuilding the PAO overlap for every
         * spin block and every contraction.
         */
        std::array<Tensor<double, 2>, 3> B_ij_spin;
        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);
            B_ij_spin[ds] = Tensor<double, 2>("B_ij_spin", npno_ij, npno_ij);
            B_ij_spin[ds].zero();
        }

        std::array<Tensor<double, 2>, 2> F_bc_double_tilde_ij;
        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            F_bc_double_tilde_ij[s] = Tensor<double, 2>(Fab_tilde_spin_[s][ij]);
        }

        std::vector<int> pair_ext_domain;
        const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                const int l = lmopair_to_lmos_[ij][l_ij];
                const int kl = i_j_to_ij_[k][l];
                if (kl == -1) continue;

                // The high-memory cache is organized by the target ij domain.
                // S_ij_kl has shape (npno_ij, npno_kl) so S_ij_kl * M_kl * S_ij_kl^T
                // projects directly without an extra transpose.
                Tensor<double, 2> overlap_scratch;
                const auto& S_ij_kl = pair_overlap(ij, kl, overlap_scratch, S_ij, pair_ext_domain);

                std::array<Tensor<double, 2>, 2> S_ij_kl_spin;
                for (const SpinCase sigma : singles_spin_cases) {
                    const int s = static_cast<int>(sigma);
                    S_ij_kl_spin[s] = Tensor<double, 2>(S_ij_kl);
                    tensor_spin_enforcer_vv(S_ij_kl_spin[s], sigma);
                }

                // Eq. 21 (analogous to Jiang 2024 Eq. 77):
                // B_ij(s1,s2) += beta_kl^ij T_kl(s1,s2).
                for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                    const int ds = static_cast<int>(double_sigma);
                    const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
                    const int s1 = static_cast<int>(sigma1);
                    const int s2 = static_cast<int>(sigma2);

                    if (sigma1 == SpinCase::Beta && k >= nbocc) continue;
                    if (sigma2 == SpinCase::Beta && l >= nbocc) continue;

                    const auto T_kl = tensor_project(S_ij_kl_spin[s1], T_iajb_spin_[ds][kl],
                                                     S_ij_kl_spin[s2], false, true);
                    cg::axpy(beta_ijkl[ds][ij](k_ij, l_ij), T_kl, &B_ij_spin[ds]);
                }

                // Eq. 17 (analogous to Jiang 2024 Eq. 85):
                // F_bc''(sigma) -= sum_gamma u_kl(sigma,gamma) K_kl, projected to PNO_ij.
                for (const SpinCase sigma : singles_spin_cases) {
                    if (sigma == SpinCase::Beta && k >= nbocc) continue;
                    const int s = static_cast<int>(sigma);

                    for (const SpinCase gamma : singles_spin_cases) {
                        if (gamma == SpinCase::Beta && l >= nbocc) continue;

                        const auto T_kl_s_g = T_iajb_spin_helper(kl, sigma, gamma);
                        const auto F_bc_temp = tensor_gemm<false, true>(T_kl_s_g, K_iajb_[kl]);
                        cg::axpy(-1.0, tensor_project(S_ij_kl_spin[s], F_bc_temp, false),
                                             &F_bc_double_tilde_ij[s]);
                    }
                }
            }
        }

        for (const SpinCase sigma : singles_spin_cases) {
            const int s = static_cast<int>(sigma);
            tensor_spin_enforcer_vv(F_bc_double_tilde_ij[s], sigma);
        }

        // Fused DF driving term (Jiang and Toth Eq. 11a; analogous to Jiang 2024 Eq. 75)
        // and particle-particle ladder (Jiang and Toth Eq. 20; analogous to Jiang 2024 Eqs. 76 & 93)
        // via L2-cache-tiled Q-blocks (builds alpha/beta B~_q once per tile, eliminates full
        // 2*naux*npno^2 + Q_T allocations and packed_gemm overhead).
        {
            Tensor<double, 3> qma_buf, qab_buf;
            const auto& Qma = QIA_PNO(ij, qma_buf);
            const auto& Qab = QAB_PNO(ij, qab_buf);

            // Jiang and Toth Eq. 11a (analogous to Jiang 2024 Eq. 75)
            for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
                if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                if (sigma2 == SpinCase::Beta && j >= nbocc) continue;
                const int ds = static_cast<int>(double_sigma);
                const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);
                if (s1 == s2) {
                    Tensor<double, 2> L_iajb("L_iajb", npno_ij, npno_ij);
                    cg::gemm<true, false>(1.0, i_Qa_t1_spin_[s1][ij], i_Qa_t1_spin_[s2][ji],
                                                      0.0, &L_iajb);
                    cg::axpy(1.0, L_iajb, &R_iajb[ds][ij]);
                    cg::permute("ba <- ab", 1.0, &R_iajb[ds][ij], -1.0, L_iajb);
                } else {
                    cg::gemm<true, false>(1.0, i_Qa_t1_spin_[s1][ij], i_Qa_t1_spin_[s2][ji],
                                                      1.0, &R_iajb[ds][ij]);
                }
            }

            // Jiang and Toth Eq. 20 (analogous to Jiang 2024 Eqs. 76 & 93) via per-thread symbolic ComputeGraph.
            // Inactive spin blocks (e.g., beta index >= nbocc) have zeroed T_iajb_spin_ and are enforced after the loop.
            ro_ladder_tpl.graph.clear_bindings();
            ro_ladder_tpl.graph.bind_begin();
            ro_ladder_tpl.graph.bind_add("Qma", Qma);
            ro_ladder_tpl.graph.bind_add("Qab", Qab);
            ro_ladder_tpl.graph.bind_add("T_n_a", T_n_ij_spin_[0][ij]);
            ro_ladder_tpl.graph.bind_add("T_n_b", T_n_ij_spin_[1][ij]);
            ro_ladder_tpl.graph.bind_add("T_aa", T_iajb_spin_[static_cast<int>(DoubleSpinCase::AA)][ij]);
            ro_ladder_tpl.graph.bind_add("T_ab", T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)][ij]);
            ro_ladder_tpl.graph.bind_add("T_bb", T_iajb_spin_[static_cast<int>(DoubleSpinCase::BB)][ij]);
            ro_ladder_tpl.graph.bind_add("R_aa", R_iajb[static_cast<int>(DoubleSpinCase::AA)][ij]);
            ro_ladder_tpl.graph.bind_add("R_ab", R_iajb[static_cast<int>(DoubleSpinCase::AB)][ij]);
            ro_ladder_tpl.graph.bind_add("R_bb", R_iajb[static_cast<int>(DoubleSpinCase::BB)][ij]);
            ro_ladder_tpl.graph.bind_commit();
            ro_ladder_tpl.graph.execute();
        }

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            // All pairs are valid for AA case

            // j >= nbocc is not valid for AB spin case
            if (double_sigma == DoubleSpinCase::AB && j >= nbocc) continue;

            // Both i >= nbocc and j >= nbocc make invalid pairs in BB spin case
            if (double_sigma == DoubleSpinCase::BB && (i >= nbocc || j >= nbocc)) continue;

            // Helpful alias
            const auto& T_ij = T_iajb_spin_[ds][ij];

            // Jiang and Toth Eq. 21 (analogous to Jiang 2024 Eq. 77; formed with F_bc'' above
            // so both terms share the semi-direct PNO overlaps).
            cg::axpy(1.0, B_ij_spin[ds], &R_iajb[ds][ij]);

            // Jiang and Toth Eq. 22 (analogous to Jiang 2024 Eq. 80)
            cg::axpy(1.0, tensor_gemm<false, true>(T_ij, F_bc_double_tilde_ij[s2]), &R_iajb[ds][ij]);
            cg::axpy(1.0, tensor_gemm<false, false>(F_bc_double_tilde_ij[s1], T_ij), &R_iajb[ds][ij]);

            // Jiang and Toth Eq. 23 (analogous to Jiang 2024 Eq. 81)
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                const int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];
                if (ik == -1 || kj == -1) continue;

                // ik contribution
                {
                    const auto S_ij_ik_s1 = spin_pno_overlap(ij, ik, sigma1);
                    const auto S_ij_ik_s2 = spin_pno_overlap(ij, ik, sigma2);
                    const auto T_ik = tensor_project(S_ij_ik_s1, T_iajb_spin_[ds][ik], S_ij_ik_s2, false, true);
                    cg::axpy(-F_ki_double_tilde[s2](k, j), T_ik, &R_iajb[ds][ij]);
                }

                // kj contribution
                {
                    const auto S_ij_kj_s1 = spin_pno_overlap(ij, kj, sigma1);
                    const auto S_ij_kj_s2 = spin_pno_overlap(ij, kj, sigma2);
                    const auto T_kj = tensor_project(S_ij_kj_s1, T_iajb_spin_[ds][kj], S_ij_kj_s2, false, true);
                    cg::axpy(-F_ki_double_tilde[s1](k, i), T_kj, &R_iajb[ds][ij]);
                }
            } // end k_ij

            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                const int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];
                if (ik == -1 || kj == -1) continue;
                const int ki = ij_to_ji_[ik], jk = ij_to_ji_[kj];

                const auto S_ij_ik_s1 = spin_pno_overlap(ij, ik, sigma1);
                const auto S_ij_ik_s2 = spin_pno_overlap(ij, ik, sigma2);
                const auto S_ij_kj_s1 = spin_pno_overlap(ij, kj, sigma1);
                const auto S_ij_kj_s2 = spin_pno_overlap(ij, kj, sigma2);
                const auto S_ik_kj_s1 = spin_pno_overlap(ik, kj, sigma1);
                const auto S_ik_kj_s2 = spin_pno_overlap(ik, kj, sigma2);

                // Same spin contributions
                if (s1 == s2) {
                    for (const SpinCase gamma : singles_spin_cases) {
                        const int g = static_cast<int>(gamma);
                        if (gamma == SpinCase::Beta && k >= nbocc) continue;

                        // "C" term: Jiang and Toth Eq. 24 (analogous to Jiang 2024 Eq. 78)
                        const auto T_ik_s1_g = T_iajb_spin_helper(ik, sigma1, gamma);
                        const auto S_ik_jk_g = spin_pno_overlap(ik, jk, gamma);

                        Tensor<double, 2> L_jbck(K_iakc_non_proj_[ji][k_ij]);
                        if (g == s2) cg::axpy(-1.0, J_ikac_non_proj_[ji][k_ij], &L_jbck);

                        // Eq. 24 contains the unbarred delta from Eq. 15.  It
                        // is the part that completes the T1 transformation of
                        // L(kbcj); it must be inside both P(i/j) and P(a/b).
                        const auto delta_jbck =
                            tensor_project(S_ij_kj_s1, delta_jk[s1][g][jk], S_ik_jk_g, false, true);
                        cg::axpy(1.0, delta_jbck, &L_jbck);

                        // last somo occupied orbitals DO NOT contribute to the beta spin case
                        const auto C_iajb = tensor_project(S_ij_ik_s1, T_ik_s1_g, L_jbck, false, true);

                        cg::axpy(1.0, C_iajb, &Rn_iajb[ds][ij]);
                        cg::axpy(-1.0, transpose_tensor(C_iajb), &Rn_iajb[ds][ij]);

                        // "D" term: Jiang and Toth Eq. 26 (analogous to Jiang 2024 Eq. 79)
                        const auto D_iajb_left = tensor_project(S_ij_ik_s1, T_ik_s1_g, S_ik_jk_g, false, false);
                        const auto D_iajb = tensor_gemm<false, true>(
                            tensor_gemm<false, true>(D_iajb_left, delta_bar_jk[s1][g][jk]), S_ij_kj_s1);

                        const auto T_jk_s1_g = T_iajb_spin_helper(jk, sigma1, gamma);
                        const auto D_jaib_left = tensor_project(S_ij_kj_s1, T_jk_s1_g, S_ik_jk_g, false, true);
                        const auto D_jaib = tensor_gemm<false, true>(
                            tensor_gemm<false, true>(D_jaib_left, delta_bar_jk[s1][g][ik]), S_ij_ik_s1);

                        // Eq. 16 defines delta_bar with 1/2.  In the
                        // opposite-spin Eq. 27 both spin-swapped halves supply
                        // that factor; Eq. 26 has only one half before P(i/j).
                        // The executable NumPy contraction therefore equals
                        // 2 * Eq. 26 as printed in the current manuscript.
                        cg::axpy(2.0, D_iajb, &R_iajb[ds][ij]);
                        cg::axpy(-2.0, D_jaib, &R_iajb[ds][ij]);
                    } // end gamma
                } else {
                    // "C" term: Jiang and Toth Eq. 25 (analogous to Jiang 2024 Eq. 78)
                    Tensor<double, 2> J_kjac(J_ikac_non_proj_[ji][k_ij]);
                    cg::scale(-1.0, &J_kjac);
                    tensor_spin_enforcer_vv(J_kjac, sigma1);

                    const auto T_ik_s1_s2 = T_iajb_spin_helper(ik, sigma1, sigma2);
                    cg::axpy(1.0, tensor_project(J_kjac, T_ik_s1_s2, S_ij_ik_s2, false, true),
                                         &R_iajb[ds][ij]);

                    const auto gamma_kj_temp =
                        tensor_project(S_ij_kj_s1, gamma_ki[s2][s1][kj], S_ik_kj_s1, false, true);
                    cg::axpy(-1.0, tensor_project(gamma_kj_temp, T_ik_s1_s2, S_ij_ik_s2, false, true),
                                         &R_iajb[ds][ij]);

                    Tensor<double, 2> J_kibc(J_ikac_non_proj_[ij][k_ij]);
                    cg::scale(-1.0, &J_kibc);
                    tensor_spin_enforcer_vv(J_kibc, sigma2);

                    const auto T_kj_s1_s2 = T_iajb_spin_helper(kj, sigma1, sigma2);
                    cg::axpy(1.0, tensor_project(S_ij_kj_s1, T_kj_s1_s2, J_kibc, false, true),
                                         &R_iajb[ds][ij]);

                    const auto gamma_ki_temp =
                        tensor_project(S_ij_ik_s2, gamma_ki[s1][s2][ki], S_ik_kj_s2, false, false);
                    cg::axpy(-1.0, tensor_project(S_ij_kj_s1, T_kj_s1_s2, gamma_ki_temp, false, true),
                                         &R_iajb[ds][ij]);

                    // "D" term: Jiang and Toth Eq. 27 (analogous to Jiang 2024 Eq. 79)
                    for (const SpinCase gamma : singles_spin_cases) {
                        const int g = static_cast<int>(gamma);

                        const auto T_ik_s1_g = T_iajb_spin_helper(ik, sigma1, gamma);
                        Tensor<double, 2> L_jbck(K_iakc_non_proj_[ji][k_ij]);
                        if (g == s2) cg::axpy(-1.0, J_ikac_non_proj_[ji][k_ij], &L_jbck);

                        // last somo occupied orbitals DO NOT contribute to the beta spin case
                        cg::axpy(1.0, tensor_project(S_ij_ik_s1, T_ik_s1_g, L_jbck, false, true),
                                             &R_iajb[ds][ij]);

                        const auto T_jk_s2_g = T_iajb_spin_helper(jk, sigma2, gamma);
                        Tensor<double, 2> L_iack(K_iakc_non_proj_[ij][k_ij]);
                        if (g == s1) cg::axpy(-1.0, J_ikac_non_proj_[ij][k_ij], &L_iack);

                        cg::axpy(
                            1.0,
                            tensor_gemm<false, true>(tensor_gemm<false, true>(L_iack, T_jk_s2_g), S_ij_kj_s2),
                            &R_iajb[ds][ij]);

                        const auto S_ik_jk_g = spin_pno_overlap(ik, jk, gamma);
                        const auto T_ik_proj = tensor_project(S_ij_ik_s1, T_ik_s1_g, S_ik_jk_g, false, false);
                        Tensor<double, 2> delta_full_jk(delta_jk[s2][g][jk]);
                        cg::axpy(1.0, delta_bar_jk[s2][g][jk], &delta_full_jk);
                        cg::axpy(
                            1.0,
                            tensor_gemm<false, true>(tensor_gemm<false, true>(T_ik_proj, delta_full_jk), S_ij_kj_s2),
                            &R_iajb[ds][ij]);

                        const auto T_jk_proj = tensor_project(S_ij_kj_s2, T_jk_s2_g, S_ik_jk_g, false, true);
                        Tensor<double, 2> delta_full_ik(delta_jk[s1][g][ik]);
                        cg::axpy(1.0, delta_bar_jk[s1][g][ik], &delta_full_ik);
                        cg::axpy(1.0, tensor_project(S_ij_ik_s1, delta_full_ik, T_jk_proj, false, true),
                                             &R_iajb[ds][ij]);
                    } // end for
                } // end else
            }
        } // end for
    } // end for
    } // end omp parallel

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;

        for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
            const int ds = static_cast<int>(double_sigma);

            cg::axpy(1.0, Rn_iajb[ds][ij], &R_iajb[ds][ij]);
            cg::axpy(1.0, transpose_tensor(Rn_iajb[ds][ji]), &R_iajb[ds][ij]);
            if (schur_ && R2_screened_[ds][ij].size()) cg::axpy(1.0, R2_screened_[ds][ij], &R_iajb[ds][ij]);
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
    const std::array<std::vector<Tensor<double, 1>>, 2>& Fia_energy_spin) {
    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_ia_spin_);

    double e_curr = 0.0, e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
        const int npno_ij = n_pno_[ij];

        double e_ij = 0.0;

        // The amplitudes are already spin-enforced

        for (const DoubleSpinCase double_sigma : {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB}) {
            const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
            const int ds = static_cast<int>(double_sigma);
            const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

            if (schur_) {
                e_ij += large_pair_energy(ij, T_iajb_large_spin_[ds][ij], T_ia_spin_[s1][i], T_ia_spin_[s2][j], ds);
                continue;
            }

            Tensor<double, 1> T_i("T_i", npno_ij);
            Tensor<double, 1> T_j("T_j", npno_ij);
            cg::einsum("a <- ap ; p", 0.0, &T_i, 1.0, spin_pno_overlap(ij, ii, sigma1), T_ia_spin_[s1][i]);
            cg::einsum("b <- bp ; p", 0.0, &T_j, 1.0, spin_pno_overlap(ij, jj, sigma2), T_ia_spin_[s2][j]);
            Tensor<double, 2> t1t1("t1t1", npno_ij, npno_ij);
            cg::einsum("ab <- a ; b", 0.0, &t1t1, 1.0, T_i, T_j);

            Tensor<double, 2> g_iajb(K_iajb_[ij]);
            if (s1 == s2) {
                cg::axpy(-1.0, transpose_tensor(K_iajb_[ij]), &g_iajb);
                e_ij += 0.25 * cg::dot(T_iajb_spin_[ds][ij], g_iajb);
                e_ij += 0.50 * cg::dot(t1t1, g_iajb);
            } else {
                e_ij += cg::dot(T_iajb_spin_[ds][ij], g_iajb);
                e_ij += cg::dot(t1t1, g_iajb);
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
            if (Fia_energy_spin[s][i].size() > 0) {
                e_curr += cg::dot(Fia_energy_spin[s][i], T_ia_spin_[s][i]);
            }
        }
    }
    return {e_curr, e_weak};
}

void RO_DLPNOCCSD::lccsd_iterations() {
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    F_lmo_a_ = tensor_project(C_lmo_, F_reference_a_, true, "F_lmo_a");
    F_lmo_b_ = tensor_project(C_lmo_, F_reference_b_, true, "F_lmo_b");

    F_pao_a_ = tensor_project(C_pao_, F_reference_a_, true, "F_pao_a");
    F_pao_b_ = tensor_project(C_pao_, F_reference_b_, true, "F_pao_b");

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};

    // Bare f(ia) blocks for the spin-resolved CCSD energy.  These vanish in
    // the canonical closed-shell limit, but not for a general ROHF reference.
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};
    std::array<std::vector<Tensor<double, 1>>, 2> Fia_energy_spin;
    for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
        Fia_energy_spin[static_cast<int>(sigma)].resize(naocc);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        const int npno_ii = n_pno_[ii];
        for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
            const int s = static_cast<int>(sigma);
            Fia_energy_spin[s][i] = Tensor<double, 1>("Fia_energy_spin", npno_ii);
            Fia_energy_spin[s][i].zero();
            if (sigma == SpinCase::Beta && i >= nbocc) continue;
            const auto Fia_pao =
                subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ii]);
            auto Fia = tensor_gemm<false, false>(Fia_pao, X_pno_[ii]);
            tensor_spin_enforcer_qv(Fia, sigma);
            for (int a = 0; a < npno_ii; ++a) Fia_energy_spin[s][i](a) = Fia(0, a);
        }
    }

    // The appended SOMOs make a single spin-independent e_pno denominator
    // inappropriate.  Retain the actual alpha/beta Fock matrices in every
    // PNO domain for the Jacobi updates.
    for (const SpinCase sigma : {SpinCase::Alpha, SpinCase::Beta}) {
        F_pno_spin_[static_cast<int>(sigma)].clear();
        F_pno_spin_[static_cast<int>(sigma)].resize(n_lmo_pairs);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& pair = ij_to_i_j_[ij];
        if (pair.first > pair.second) continue;
        const int ji = ij_to_ji_[ij];
        // F_pao_a_/F_pao_b_ span the *full* (nbf + nsomo) PAO space, while X_pno_[ij] only spans the
        // PAO domain of pair ij. Restrict the Fock matrices to that domain before transforming.
        const auto F_pao_ij_a = subtensor_rows_and_cols(F_pao_a_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
        const auto F_pao_ij_b = subtensor_rows_and_cols(F_pao_b_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);

        F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij] = tensor_project(X_pno_[ij], F_pao_ij_a, true);
        F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij] = tensor_project(X_pno_[ij], F_pao_ij_b, true);

        // These are spin-labelled virtual-virtual blocks, even though both
        // are stored in the common augmented PNO space.  Keep the forbidden
        // alpha/SOMO rows and columns identically zero at their source.
        tensor_spin_enforcer_vv(F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij], SpinCase::Alpha);
        tensor_spin_enforcer_vv(F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij], SpinCase::Beta);
        if (pair.first < pair.second) {
            F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ji] = F_pno_spin_[static_cast<int>(SpinCase::Alpha)][ij];
            F_pno_spin_[static_cast<int>(SpinCase::Beta)][ji] = F_pno_spin_[static_cast<int>(SpinCase::Beta)][ij];
        }
    }

    CCSDTimings times;
    outfile->Printf("\n  ==> RO-DLPNO-CCSD Iterations <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                       Corr. Energy    Delta E    Max RMS1   Max RMS2  Time (s)\n");

    // => Initialize Residuals and Amplitudes <= //
    std::array<std::vector<Tensor<double, 1>>, 2> R_ia_spin;
    std::array<std::vector<Tensor<double, 2>>, 3> R_iajb_spin;
    std::array<std::vector<Tensor<double, 2>>, 3> Rn_iajb_spin;

    // To make the loops easier to deal with, we are letting both dimensions be equal to naocc
    // For the Beta spin case, all occupied indices >= nbocc will be zeroed out!!!
    // Likewise, all virtual dimensions for the Alpha spin case that is in the somo indices will be zeroed out!

    constexpr std::array<SpinCase, 2> singles_spin_cases = {SpinCase::Alpha, SpinCase::Beta};
    constexpr std::array<DoubleSpinCase, 3> doubles_spin_cases = {DoubleSpinCase::AA, DoubleSpinCase::AB,
                                                                  DoubleSpinCase::BB};

    for (const SpinCase sigma : singles_spin_cases) {
        const int s = static_cast<int>(sigma);
        R_ia_spin[s].clear();
        T_ia_spin_[s].clear();

        R_ia_spin[s].resize(naocc);
        T_ia_spin_[s].resize(naocc);

#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            R_ia_spin[s][i] = Tensor<double, 1>("R_ia_spin", n_pno_[ii]);
            T_ia_spin_[s][i] = Tensor<double, 1>("T_ia_spin", n_pno_[ii]);
            R_ia_spin[s][i].zero();
            T_ia_spin_[s][i].zero();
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
            const int npno_ij = n_pno_[ij];
            R_iajb_spin[ds][ij] = Tensor<double, 2>("R_iajb_spin", npno_ij, npno_ij);
            Rn_iajb_spin[ds][ij] = Tensor<double, 2>("Rn_iajb_spin", npno_ij, npno_ij);
            T_iajb_spin_[ds][ij] = Tensor<double, 2>("T_iajb_spin", npno_ij, npno_ij);
            R_iajb_spin[ds][ij].zero();
            Rn_iajb_spin[ds][ij].zero();
            T_iajb_spin_[ds][ij].zero();

            // Initialize every spin block from the single spin-free SROLMP2
            // amplitude set.  Strong pairs subsequently relax at RCCSD;
            // weak pairs retain this value and enter the neighboring strong-
            // pair residuals through the existing pair-coupling terms.
            const int n_selector_pno = npno_ij - nsomo;
            for (int a = 0; a < n_selector_pno; ++a) {
                for (int b = 0; b < n_selector_pno; ++b) {
                    T_iajb_spin_[ds][ij](a, b) = T_iajb_srolmp2_spin_[ds][ij](a, b);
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
                for (int a = 0; a < npno_ij; ++a) {
                    if (sigma1 == SpinCase::Alpha && a >= n_selector_pno) continue;
                    for (int b = 0; b < npno_ij; ++b) {
                        if (a < n_selector_pno && b < n_selector_pno) continue;
                        if (sigma2 == SpinCase::Alpha && b >= n_selector_pno) continue;

                        double numerator = K_iajb_[ij](a, b);
                        if (sigma1 == sigma2) {
                            numerator -= K_iajb_[ij](b, a);
                        }
                        const double denominator =
                            (*F_lmo_spin[s1])(i, i) + (*F_lmo_spin[s2])(j, j) -
                            F_pno_spin_[s1][ij](a, a) - F_pno_spin_[s2][ij](b, b);
                        if (std::fabs(denominator) > 1.0e-12) {
                            T_iajb_spin_[ds][ij](a, b) = numerator / denominator;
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
            if (T_iajb_spin_[ds][ij].size() > 0) {
                T_iajb_srolmp2_spin_[ds][ij] = T_iajb_spin_[ds][ij];
            }
        }
    }

    // => Thread buffers <= //

    std::array<std::vector<std::vector<Tensor<double, 1>>>, 2> R_ia_buffer;

    for (const SpinCase sigma : singles_spin_cases) {
        const int s = static_cast<int>(sigma);
        R_ia_buffer[s].resize(nthreads);

        for (int thread = 0; thread < nthreads; ++thread) {
            R_ia_buffer[s][thread].resize(naocc);
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                R_ia_buffer[s][thread][i] = Tensor<double, 1>("R_ia_buffer", n_pno_[ii]);
                R_ia_buffer[s][thread][i].zero();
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

    std::vector<JacobiSecant> history(dynamic_damping_ ? 3UL * n_lmo_pairs : 0);
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_ro_lccsd_diis");
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < naocc; ++i) {
            diis.add_pair(T_ia_spin_[s][i], R_ia_spin[s][i]);
        }
    }
    for (int ds = 0; ds < 3; ++ds) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            add_spin_doubles(diis, static_cast<DoubleSpinCase>(ds), ij, T_iajb_spin_[ds], R_iajb_spin[ds]);
        }
    }
    diis.finalize();

    while (true) {
        const bool verify = e_converged && r_converged;
        if (verify && t1_per_t2_ == 1 && !dynamic_damping_) break;
        // RMS of residual per single LMO, for assesing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = CCSDTimings::Clock::now();
        times.start = time_start;

        // Eric Fowler (Georgia Tech), discussion with Andy Jiang: try three T1 updates
        // per T2. Full step last (Matthews, Mol. Phys. 2020, Sec. 2.4). Share the
        // final dressing across R1 and R2 and advance DIIS only on the joint step.
        double r_curr1 = 0.0, r_curr2 = 0.0, max_rms = 0.0;
        double eff_t1_damping = t1_damping, eff_t2_damping = t2_damping;
        bool skip_diis = false;
        for (int single = verify ? t1_per_t2_ - 1 : 0; single < t1_per_t2_; ++single) {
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
                R_ia_rms[i] = 0.0;
                for (const SpinCase sigma : singles_spin_cases) {
                    const int s = static_cast<int>(sigma);
                    R_ia_rms[i] = std::max(R_ia_rms[i], tensor_rms(R_ia_spin[s][i]));
                }
            }

            times.record(times.r1);

            if (single + 1 == t1_per_t2_) {
                // Compute doubles residual.
                compute_R_iajb(R_iajb_spin, Rn_iajb_spin, &times);

#pragma omp parallel for schedule(dynamic, 1)
                for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                    for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                        const int ds = static_cast<int>(double_sigma);
                        R_iajb_rms[ij] = std::max(R_iajb_rms[ij], tensor_rms(R_iajb_spin[ds][ij]));
                    } // end double_sigma
                } // end for

                times.record(times.r2);

                r_curr1 = R_ia_rms.empty() ? 0.0 : *std::max_element(R_ia_rms.begin(), R_ia_rms.end());
                r_curr2 = R_iajb_rms.empty() ? 0.0 : *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
                max_rms = std::max(r_curr1, r_curr2);
                if (!std::isfinite(max_rms)) {
                    throw PSIEXCEPTION("Nonfinite RO-LCCSD residual.");
                }

                if (verify) break;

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
                        diis.reset();
                        std::fill(history.begin(), history.end(), JacobiSecant{});
                        stagnant_iters = 0;
                        best_rms = max_rms;
                        diis_cooldown = 2;
                    }
                }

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
            }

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
                        const double raw_denom = F_pno_spin_[s][ii](a_ii, a_ii) - (*F_lmo_spin[s])(i, i);
                        const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                        if (std::fabs(denom) > 1.0e-14) {
                            T_ia_spin_[s][i](a_ii) -= (1.0 - eff_t1_damping) * R_ia_spin[s][i](a_ii) / denom;
                        }
                    }
                }
                spin_enforcer(T_ia_spin_[s], sigma);
            }
        }

        if (verify) {
            outfile->Printf("    RO-DLPNO-CCSD final-state maximum RMS = %.3e\n", max_rms);
            if (max_rms < r_conv) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("RO-DLPNO-CCSD", max_iteration, r_conv, max_rms, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        // Update doubles amplitude
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            for (const DoubleSpinCase double_sigma : doubles_spin_cases) {
                const auto [sigma1, sigma2] = get_spin_pair(double_sigma);
                const int ds = static_cast<int>(double_sigma);
                const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);

                if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

                auto& T_ij = T_iajb_spin_[ds][ij];
                // Matthews (2020), Eqs. (20)-(26), adapted to the spin-pair energy.
                double pair_damping = eff_t2_damping;
                if (dynamic_damping_ && i_j_to_ij_strong_[i][j] != -1)
                    pair_damping = std::max(pair_damping, history[3UL * ij + ds].pair(
                        T_ij, R_iajb_spin[ds][ij], K_iajb_[ij], F_pno_spin_[s1][ij], F_pno_spin_[s2][ij],
                        (*F_lmo_spin[s1])(i, i) + (*F_lmo_spin[s2])(j, j), level_shift));
                const int alpha_virtual_end = n_pno_[ij] - nsomo;

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    if (sigma1 == SpinCase::Alpha && a_ij >= alpha_virtual_end) continue;
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        if (sigma2 == SpinCase::Alpha && b_ij >= alpha_virtual_end) continue;
                        const double raw_denom = F_pno_spin_[s1][ij](a_ij, a_ij) +
                                                 F_pno_spin_[s2][ij](b_ij, b_ij) -
                                                 (*F_lmo_spin[s1])(i, i) - (*F_lmo_spin[s2])(j, j);
                        const double denom = (raw_denom >= 0.0) ? (raw_denom + level_shift) : (raw_denom - level_shift);
                        if (std::fabs(denom) > 1.0e-14) {
                            T_ij(a_ij, b_ij) -= (1.0 - pair_damping) * R_iajb_spin[ds][ij](a_ij, b_ij) / denom;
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

        // ComputeGraph Pulay DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted
        // after DIIS solely for the completed energy and subsequent perturbative (T)/(Q) stages).
        if (!skip_diis) {
            diis.step();
        }

        // DIIS combines flattened tensors without knowing the ROHF masks.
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
            throw ConvergenceError<int>("RO-DLPNO-CCSD", max_iteration, r_converged ? e_conv : r_conv,
                                        r_converged ? std::abs(e_curr - e_prev) : std::max(r_curr1, r_curr2),
                                        __FILE__, __LINE__);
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
    Tensor<double, 2> F_spin_free_ao(F_reference_a_);
    cg::axpy(1.0, F_reference_b_, &F_spin_free_ao);
    cg::scale(0.5, &F_spin_free_ao);
    F_lmo_ = tensor_project(C_lmo_, F_spin_free_ao, true, "F_lmo");
    F_pao_ = tensor_project(C_pao_, F_spin_free_ao, true, "F_pao");
    F_lmo_pao_ = tensor_overlap(C_lmo_, F_spin_free_ao, C_pao_, "F_lmo_pao");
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
    const double final_mkn = T_CUT_MKN_, final_do = T_CUT_DO_;
    T_CUT_MKN_ = T_CUT_MKN_PRE_;
    T_CUT_DO_ = T_CUT_DO_PRE_;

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
    T_CUT_MKN_ = final_mkn;
    T_CUT_DO_ = final_do;

    outfile->Printf("  ==> Refined Prescreening (Determines Strong and Weak Pairs) <==\n\n");
    outfile->Printf("    T_CUT_MKN reset to %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_DO  reset to %6.3e\n\n", T_CUT_DO_);

    timer_on("Sparsity");
    prep_sparsity(false, false);
    timer_off("Sparsity");

    timer_on("Refined DF Ints");
    print_integral_sparsity();
    const bool semi_internal = nalpha_ > nbeta_ && (T_CUT_PNO_MP2_ > 0.0 || T_CUT_PNO_ > 0.0);
    compute_qia(semi_internal);
    if (semi_internal) {
        compute_qij();
        T_iajS_.resize(ij_to_i_j_.size());
    }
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
    if (!keep_pno_integrals) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
    }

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


}  // namespace dlpno
}  // namespace psi
