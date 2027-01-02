/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2024 The Psi4 Developers.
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

#ifdef __linux__
#include <linux/magic.h>
#include <sys/vfs.h>
#endif

#include "dlpno.h"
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

#include <algorithm>
#include <chrono>
#include <charconv>
#include <filesystem>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <optional>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

using namespace einsums;
namespace cg = einsums::compute_graph;

/*
 * Equation references and index conventions
 * -----------------------------------------
 * "Toth Eq." refers to E. C. Toth, A. Jiang, and H. F. Schaefer III,
 * J. Chem. Theory Comput. 22, 7667-7681 (2026), DOI: 10.1021/acs.jctc.6c00758.
 * "Jiang Eq." refers to A. Jiang et al., J. Chem. Phys. 161, 082502 (2024),
 * DOI: 10.1063/5.0219963. The latter supplies the right-hand DLPNO-CCSD
 * intermediates reused by the Lambda equations.
 *
 * Occupied indices i, j, ... label LMOs. A compound integer such as ij is the
 * ordered-pair table index i_j_to_ij_[i][j], while a virtual label a_{ij}
 * belongs to that pair's PNO space. S_PNO(target, source) projects a tensor
 * from the source PNO space into the target PNO space. Triples tensors use
 * row a and flattened column (b * nvirtual + c).
 */

size_t DLPNOCCSD::estimate_lambda_memory(bool include_singles, int nthreads, bool report) const {
    const bool transpose = schur_ || lambda_includes_triples() || diagonal_singles();
    // The (T) guess temporarily exchanges the two Schur frames.
    const auto& rank = n_pno_large_.empty() ? n_pno_ : n_pno_large_;
    const size_t naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    size_t singles = 0, doubles = 0, beta = 0, F_vv = 0, gamma_delta = 0;
    size_t vvv = 0, ov = 0, delta_imae = 0, F_knia = 0, projected_t1 = 0;
    size_t overlap_buffer = 0, alpha_buffer = 0, df_buffer = 0;

#pragma omp parallel for reduction(+ : singles, doubles, beta, F_vv, gamma_delta, vvv, ov, delta_imae, F_knia, projected_t1) \
    reduction(max : overlap_buffer, alpha_buffer, df_buffer)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t npno_ij = rank[ij], nlmo_ij = lmopair_to_lmos_[ij].size();
        const size_t npno_ii = rank[i_j_to_ij_[i][i]], npno_jj = rank[i_j_to_ij_[j][j]];
        if (i == j) singles += npno_ii;
        doubles += npno_ij * npno_ij;
        beta += nlmo_ij * nlmo_ij;
        if (i <= j) {
            F_vv += npno_ij * npno_ij;
            alpha_buffer = std::max(alpha_buffer, nlmo_ij * nlmo_ij);
        }

        // Memory estimate for K_{ma_{ii}}^{e_{mi} f_{mi}} and M, J, L (Eqs. 59, 61, 64, 73)
        // and K_{e_{mn} i}^{m n} and M, J, K (Eqs. 60, 62, 63, 74).
        if (include_singles && transpose) projected_t1 += nlmo_ij * npno_ij;
        if (include_singles && !transpose) {
            vvv += 4 * npno_jj * npno_ij * npno_ij;
            ov += 4 * nlmo_ij * npno_ij;
            delta_imae += npno_ii * npno_jj;
        }
        std::vector<int> paos;
        for (const int n : lmopair_to_lmos_[ij]) {
            if (transpose) {
                if (i_j_to_ij_strong_[i][j] >= 0) gamma_delta += 2 * npno_ij * rank[i_j_to_ij_[j][n]];
            } else {
                gamma_delta += npno_ij * (rank[i_j_to_ij_[j][n]] + rank[i_j_to_ij_[n][i]]);
            }
            if (include_singles && !transpose) F_knia += rank[i_j_to_ij_[n][n]];
            if (low_memory_overlap_) paos = merge_lists(paos, lmo_to_paos_[n]);
        }
        // Disk-backed QIA and QAB are unpacked into per-thread matrices.
        const size_t naux_ij = naux_pno(ij);
        const size_t qia = write_qia_pno_ ? naux_ij * nlmo_ij * npno_ij : 0;
        const size_t qab = write_qab_pno_ ? naux_ij * npno_ij * npno_ij : 0;
        df_buffer = std::max(df_buffer, std::max(2 * qia, qia + 2 * qab));
        // S(PAO,PAO) and S(PAO,ij) during the half transformation.
        overlap_buffer = std::max(overlap_buffer, paos.size() * (lmopair_to_paos_[ij].size() + npno_ij));
    }

    // Ordered pairs. Lambda1 remains allocated as zero for Lambda2-only triples.
    size_t response = 0;
    if (transpose) {
        if (include_singles) response += singles;
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const size_t v = rank[i_j_to_ij_[i][j]];
            response += v * v;
        }
    }
    const size_t lambda1 = vvv + ov + delta_imae + F_knia + projected_t1;
    const size_t fixed = beta + gamma_delta + F_vv + naocc * naocc;
    // Lambda2, barred Lambda2, both residual blocks, rho^VV and rho^OO.
    // In the exact transpose these become Lambda2, L2, dU, dGamma, dDelta and dFkj.
    const size_t iter = 5 * doubles + naocc * naocc + singles + (include_singles ? singles : 0) +
                        (include_singles ? singles + (transpose ? doubles : nthreads * singles) : 0);
    const size_t scratch = nthreads * (alpha_buffer + overlap_buffer + df_buffer);
    // CCSDT prices the combined Lambda1/2/3 vector in its own preflight.
    const size_t workspace = lambda1 + fixed + iter + response + scratch;
    if (!report) return workspace;
    const size_t diis = lambda_includes_triples() ? 0 :
        diis_memory_words(doubles + (include_singles ? singles : 0), options_.get_int("DIIS_MAX_VECS"));
    const size_t total = checked_add_size(workspace, diis);

    outfile->Printf("  ==> Lambda DLPNO-CCSD Memory Estimate <==\n\n");
    outfile->Printf("    S(ij,kl) overlaps                 : %s\n", low_memory_overlap_ ? "semi-direct" : "stored");
    outfile->Printf("    Lambda1 intermediates             : %8.3f [GiB]\n", lambda1 * DOUBLES_TO_GIB);
    if (!transpose) outfile->Printf("      Three-virtual blocks            : %8.3f [GiB]\n", vvv * DOUBLES_TO_GIB);
    outfile->Printf("    Fock, beta, gamma and delta       : %8.3f [GiB]\n", fixed * DOUBLES_TO_GIB);
    outfile->Printf("    Amplitudes, residuals and density : %8.3f [GiB]\n", iter * DOUBLES_TO_GIB);
    if (transpose) outfile->Printf("    Pair and singles sources          : %8.3f [GiB]\n", response * DOUBLES_TO_GIB);
    if (lambda_includes_triples())
        outfile->Printf("    Combined Lambda DIIS included in the CCSDT estimate.\n");
    else
        print_memory_line("Lambda DIIS history and solve", diis);
    outfile->Printf("    Alpha and overlap setup           : %8.3f [GiB]\n", nthreads * (alpha_buffer + overlap_buffer) * DOUBLES_TO_GIB);
    outfile->Printf("    Disk integral buffers             : %8.3f [GiB]\n", nthreads * df_buffer * DOUBLES_TO_GIB);
    outfile->Printf("    Additional Lambda1/2 storage      : %8.3f [GiB]\n", total * DOUBLES_TO_GIB);
    outfile->Printf("    Excludes resident CCSD data, other temporaries and allocator overhead.\n\n");
    return total;
}

void DLPNOCCSD::form_goo() {
    // Lambda-density contractions rho^OO and rho^VV (Toth Eqs. 53 and 54).
    // They are rebuilt from the current Lambda amplitudes every iteration and
    // are reused by both Lambda residuals and the unrelaxed CCSD OPDM.
    // Number of active occupied orbitals
    const int naocc = nalpha_ - nfrzc();
    // Number of surviving pairs after DLPNO screening
    const int n_lmo_pairs = ij_to_i_j_.size();

    // \rho^{OO}_{nk} = \sum_{m, e, f} \lambda_{mn}^{e_{mn} f_{mn}} [S(e_{mn}, e_{mk}) T_{mk}^{e_{mk} f_{mk}} S(f_{mk}, f_{mn})]
    rho_oo_ = Tensor<double, 2>("rho_oo", naocc, naocc);
    rho_oo_.zero();

#pragma omp parallel for schedule(dynamic, 1)
    for (int nk = 0; nk < n_lmo_pairs; ++nk) {
        const auto& [n, k] = ij_to_i_j_[nk];

        double rho_nk = 0.0;
        for (const int m : lmopair_to_lmos_[nk]) {
            const int mn = i_j_to_ij_[m][n], mk = i_j_to_ij_[m][k];

            // Transform amplitude from domain of mk to mn [S(e_{mn}, e_{mk}) T_{mk}^{e_{mk} f_{mk}} S(f_{mk}, f_{mn})]
            const auto T_mk_to_mn = tensor_project(S_PNO(mn, mk), T_iajb_[mk], false);

            // \rho^{OO}_{nk} += \lambda_{mn}^{e_{mn} f_{mn}} T_mk_to_mn(e_{mn} f_{mn})
            rho_nk += cg::dot(lambda_iajb_[mn], T_mk_to_mn);
        } // end m
        rho_oo_(n, k) = rho_nk;
    } // end nk

    // \rho^{VV}_{f_{mn} c{mn}} = \sum_{e_{mn}} \lambda_{mn}^{e_{mn} f_{mn}} T_{mn}^{e_{mn} c_{mn}}
    rho_vv_.clear();
    rho_vv_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        rho_vv_[mn] = tensor_gemm<true, false>(lambda_iajb_[mn], T_iajb_[mn], "rho_vv");
    } // end
}

static void print_lambda_intermediate(const char* name, const char* toth, const char* jiang,
                                      std::chrono::steady_clock::time_point start) {
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    outfile->Printf("    %-31s %-21s %-18s %9.2f\n", name, toth, jiang, elapsed.count());
}

void DLPNOCCSD::compute_lambda_intermediates(bool include_singles) {

    // Build the reusable tensors entering the stationary Lambda equations.
    // Published equation map: Toth Eqs. 57, 59--66, 73--74, 76--83,
    // 103, and 105. beta/gamma/delta and the doubly transformed Fock
    // matrices are shared with the right-hand implementation (Jiang
    // Eqs. 82--86). Keeping this map here makes the residual routines below
    // readable without relying on the order in which storage is allocated.

    outfile->Printf("  ==> Lambda DLPNO-CCSD Intermediates <==\n\n");
    outfile->Printf("    %-31s %-21s %-18s %9s\n", "Intermediate", "Toth 2026 Eq.", "Jiang 2024 Eq.", "Time (s)");
    outfile->Printf("    ----------------------------------------------------------------------------------\n");

    // Number of surviving pairs after DLPNO screening
    const int n_lmo_pairs = ij_to_i_j_.size();

    const auto start = std::chrono::steady_clock::now();
    auto time_start = start;

    project_t1();  // Jiang Eq. 70

    // Step 2: T1-dress integrals and Fock matrices
    t1_ints();
    t1_fock();

    print_lambda_intermediate("T1-dressed integrals and Fock", "42-52", "70, 91-101", time_start);

    if (include_singles && !lambda_includes_triples() && ((!schur_ && !diagonal_singles()) || brueckner_converged_)) {
        compute_lambda1_intermediates();
    }

    time_start = std::chrono::steady_clock::now();

    beta_ = compute_beta();
    auto singles_K = singles_times_K();
    const auto gamma = compute_gamma(singles_K);
    const auto delta = compute_delta(singles_K);
    singles_K.clear();

    print_lambda_intermediate("beta, gamma, delta", "76-78", "82-84", time_start);

    time_start = std::chrono::steady_clock::now();

    // Reuse the right-hand doubly transformed virtual Fock matrix (Jiang Eq. 85).
    F_vv_double_tilde_.clear();
    F_vv_double_tilde_.resize(n_lmo_pairs);
    auto products = virtual_fock_products();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        if (i > j) continue; // Only compute for upper triangle pairs, since F_vv_double_tilde_[ij] = F_vv_double_tilde_[ji]

        F_vv_double_tilde_[ij] = Tensor<double, 2>(Fab_[ij]);
        project_pair_products(ij, products, F_vv_double_tilde_[ij]);
    } // end ij
    products.clear();

    print_lambda_intermediate("F''(a,b)", "79", "85", time_start);

    time_start = std::chrono::steady_clock::now();

    // Reuse the right-hand doubly transformed occupied Fock matrix (Jiang Eq. 86).
    F_im_double_tilde_ = compute_Fkj_double_tilde(occupied_fock_correction());

    print_lambda_intermediate("F''(i,m)", "80", "86", time_start);

    time_start = std::chrono::steady_clock::now();

    gamma_ij_n_.clear();
    gamma_ij_n_.resize(n_lmo_pairs);
    delta_ij_n_.clear();
    delta_ij_n_.resize(n_lmo_pairs);

    if (schur_ || lambda_includes_triples() || diagonal_singles()) {
        // Preserve the exact right-hand projection order for C and D
        // (Jiang Eqs. 78--79). These products are fixed during the adjoint solve.
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            const int o = lmopair_to_lmos_[ij].size();
            gamma_ij_n_[ij].resize(o);
            delta_ij_n_[ij].resize(o);
            for (int m = 0; m < o; ++m) {
                const int k = lmopair_to_lmos_[ij][m];
                const int ki = i_j_to_ij_[k][i], ik = ij_to_ji_[ki];
                const int kj = i_j_to_ij_[k][j], jk = ij_to_ji_[kj];
                auto G = tensor_gemm<false, false>(
                    tensor_gemm<false, false>(S_PNO(ij, ki), gamma[ki]),
                    S_PNO(ki, kj), "gamma_ij_n");
                cg::axpy(1.0, J_ikac_non_proj_[ij][m], &G);
                gamma_ij_n_[ij][m] = std::move(G);

                auto D = tensor_gemm<false, false>(
                    tensor_gemm<false, false>(S_PNO(ij, ik), delta[ik]),
                    S_PNO(ik, jk), "delta_ij_n");
                cg::axpy(2.0, K_iakc_non_proj_[ij][m], &D);
                cg::axpy(-1.0, J_ikac_non_proj_[ij][m], &D);
                delta_ij_n_[ij][m] = std::move(D);
            }
        }
        print_lambda_intermediate("Local C and D contractions", "transpose", "78-79", time_start);
        return;
    }

    // Combine Eqs. 82 and 83 with the higher-order doubles-residual intermediates
    // (Toth Eqs. 103 and 105) before contracting with Lambda2 in Eqs. 106 and 107.
#pragma omp parallel
    {
    LambdaGammaHoGraph gamma_ho_tpl;
    LambdaDeltaHoGraph delta_ho_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        gamma_ij_n_[ij].resize(nlmo_ij);
        delta_ij_n_[ij].resize(nlmo_ij);

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int jn = i_j_to_ij_[j][n];

            Tensor<double, 2> gamma_ho("gamma_ho", n_pno_[jn], n_pno_[ij]);
            gamma_ho.zero();

            for (const int k : lmopair_to_lmos_[ij]) {
                const int kn = i_j_to_ij_[k][n], ik = i_j_to_ij_[i][k];
                if (kn == -1) continue;

                auto S_jn_kn = S_PNO(jn, kn);
                auto S_kn_ik = S_PNO(kn, ik);
                auto S_ik_ij = S_PNO(ik, ij);
                gamma_ho_tpl.execute_bound("S_jn_kn", S_jn_kn, "T_kn", T_iajb_[kn],
                                           "S_kn_ik", S_kn_ik, "K_ik", K_iajb_[ik],
                                           "S_ik_ij", S_ik_ij, "gamma_ho", gamma_ho);
            } // end k

            // Toth Eq. 88a. Add the non-projected integral contribution before contracting
            // with the barred Lambda doubles. Eq. 88b subtracts half of Eq. 103 here.
            const int nj = ij_to_ji_[jn], in = i_j_to_ij_[i][n];
            const int i_nj = lmopair_to_lmos_dense_[nj][i];
            auto gamma_ij_n = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(nj, in), gamma[in]),
                S_PNO(in, ij), "gamma_ij_n");
            cg::axpy(1.0, J_ikac_non_proj_[nj][i_nj], &gamma_ij_n);
            cg::axpy(-0.5, gamma_ho, &gamma_ij_n);
            gamma_ij_n_[ij][n_ij] = std::move(gamma_ij_n);
        } // end n_ij

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int ni = i_j_to_ij_[n][i];

            Tensor<double, 2> delta_ho("delta_ho", n_pno_[ni], n_pno_[ij]);
            delta_ho.zero();

            for (const int k : lmopair_to_lmos_[ij]) {
                const int nk = i_j_to_ij_[n][k], kj = i_j_to_ij_[k][j];
                if (nk == -1) continue;

                auto S_ni_nk = S_PNO(ni, nk);
                auto S_nk_kj = S_PNO(nk, kj);
                auto S_kj_ij = S_PNO(kj, ij);
                delta_ho_tpl.execute_bound("S_ni_nk", S_ni_nk, "U_nk", Tt_iajb_[nk],
                                           "S_nk_kj", S_nk_kj, "L_kj", L_iajb_[kj],
                                           "S_kj_ij", S_kj_ij, "delta_ho", delta_ho);
            } // end k

            // Toth Eq. 89a and its higher-order partner, Toth Eq. 89b (half of Eq. 105).
            const int nj = i_j_to_ij_[n][j], j_ni = lmopair_to_lmos_dense_[ni][j];
            /// [ij][k_ij] => (i a_{ij} | k c_{kj})
            /// [ij][k_ij] => (i k | a_{ij} c_{kj})

            /// [ni][j_ni] => (n a_{ni} | j c_{ji})

            /// (n f_{ni} | j b_{ij})
            // Clone because the following spin adaptation must not mutate the
            // stored non-projected integral block.
            Tensor<double, 2> delta_ij_n(K_iakc_non_proj_[ni][j_ni]);
            cg::scale(2.0, &delta_ij_n);
            /// (n j | f_{ni} b_{ij})
            cg::axpy(-1.0, J_ikac_non_proj_[ni][j_ni], &delta_ij_n);
            const auto d_proj = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(ni, nj), delta[nj]),
                S_PNO(nj, ij));
            cg::axpy(1.0, d_proj, &delta_ij_n);
            cg::axpy(0.5, delta_ho, &delta_ij_n);
            delta_ij_n_[ij][n_ij] = std::move(delta_ij_n);
        }
    } // end ij
    } // end omp parallel

    print_lambda_intermediate("gamma(ij,n), delta(ij,n)", "82, 83, 103, 105", "-", time_start);
    outfile->Printf("    ----------------------------------------------------------------------------------\n");
    print_lambda_intermediate("Total build time", "", "", start);
    outfile->Printf("\n");
    if (include_singles) outfile->Printf("    F-hat(fc,ia) (Eq. 65) is contracted directly in Eq. 68a.\n");
    outfile->Printf("    Each iteration forms rho(OO), rho(VV), barred Lambda2 and alpha (Eqs. 53-55, 81).\n");
}

// Toth Eqs. 57, 59--66 and the Lambda1 terms of Eq. 75 (Eqs. 73--74).
void DLPNOCCSD::compute_lambda1_intermediates() {
    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    auto time_start = std::chrono::steady_clock::now();

    prime_tensor_liveness_tokens(i_Qa_t1_);
    prime_tensor_liveness_tokens(i_Qk_t1_);
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(T_iajb_);
    prime_tensor_liveness_tokens(Fkc_bar_);
    prime_tensor_liveness_tokens(K_ivvv_);
    prime_tensor_liveness_tokens(T_ia_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);

    // Toth Eq. 59 (\widetilde{\widetilde{K}}_{m a_{ii}}^{e_{mi} f_{mi}})
    K_maef_dt_.clear();
    K_maef_dt_.resize(n_lmo_pairs);

#pragma omp parallel
    {
    LambdaKMaefDfGraph k_maef_df_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int mi = 0; mi < n_lmo_pairs; ++mi) {
        const auto& [m, i] = ij_to_i_j_[mi];
        const int ii = i_j_to_ij_[i][i];

        const int naux_mi = static_cast<int>(naux_pno(mi));
        const int nlmo_mi = lmopair_to_lmos_[mi].size();
        const int npno_mi = n_pno_[mi];
        const int npno_ii = n_pno_[ii];

        Tensor<double, 3> K_mi("K_maef_mi", npno_mi, npno_mi, npno_mi);
        K_mi.zero();
        Tensor<double, 3> g_tilde("g_tilde_kmla", nlmo_mi, nlmo_mi, npno_mi);
        g_tilde.zero();

        // Toth Eq. 59a: +\widetilde{B}^{Q_mi}_{e_mi m}\widetilde{B}^{Q_mi}_{f_mi a_mi}S^{a_mi}_{a_ii}
        // and Toth Eq. 59b integral factor: \widetilde{B}^{Q_{mi}}_{k_{mi} m} B^{Q_{mi}}_{l_{mi} a_{mi}}
        {
            Tensor<double, 3> qov_buf, qvv_buf;
            const auto& Qov = QIA_PNO(mi, qov_buf);
            const auto& Qvv = QAB_PNO(mi, qvv_buf);

            k_maef_df_tpl.execute_bound("Qov", Qov, "Qvv", Qvv,
                                        "T_n", T_n_ij_[mi], "i_Qa_t1", i_Qa_t1_[mi],
                                        "i_Qk_t1", i_Qk_t1_[mi], "K_mi", K_mi, "g_tilde", g_tilde);
        }

        std::vector<int> pair_ext_domain;
        const auto S_mi = half_transform_overlap(mi, pair_ext_domain);
        // Toth Eq. 59b: +(S T_kl S)^{e_mi f_mi}\widetilde{B}^{Q_mi}_{k_mi m}
        // B^{Q_mi}_{l_mi a_mi}S^{a_mi}_{a_ii}
        Tensor<double, 3> T_kl_block("T_kl_block", nlmo_mi, npno_mi, npno_mi);
        for (int k_mi = 0; k_mi < nlmo_mi; ++k_mi) {
            const int k = lmopair_to_lmos_[mi][k_mi];
            T_kl_block.zero();
            bool any_kl = false;
            for (int l_mi = 0; l_mi < nlmo_mi; ++l_mi) {
                const int l = lmopair_to_lmos_[mi][l_mi], kl = i_j_to_ij_[k][l];
                if (kl == -1) continue;
                Tensor<double, 2> overlap_scratch;
                const auto& S_mi_kl = pair_overlap(mi, kl, overlap_scratch, S_mi, pair_ext_domain);
                const auto T_kl_to_mi = tensor_project(S_mi_kl, T_iajb_[kl], false);
                std::memcpy(&T_kl_block(l_mi, 0, 0), T_kl_to_mi.data(),
                            static_cast<size_t>(npno_mi) * npno_mi * sizeof(double));
                any_kl = true;
            }
            if (any_kl) {
                cg::einsum("aef <- la ; lef", 1.0, &K_mi, 1.0, g_tilde(k_mi, All, All), T_kl_block);
            }
        } // end k_mi

        // Project the common free index of Eqs. 59a and 59b once:
        // (S^{a_{ii}}_{a_{mi}}) * B^{Q_{mi}}_{l_{mi}a_{mi}} -> (a_{ii}, 1)
        K_maef_dt_[mi] = Tensor<double, 3>("K_maef_dt", npno_ii, npno_mi, npno_mi);
        cg::einsum("aef <- am ; mef", 0.0, &K_maef_dt_[mi], 1.0, S_PNO(ii, mi), K_mi);

        // Toth Eq. 59c: -(S T_mk S)^{e_mi f_mi} \overline{F}_{k_ii a_ii}
        // Note: only a single \overline{F}_{k_ii a_ii} factor enters Eq. 59c
        // (an earlier draft erroneously included a repeated Fock factor).
        Tensor<double, 2> Fkc_sub("Fkc_sub", nlmo_mi, npno_ii);
        Tensor<double, 3> T_mk_block("T_mk_block", nlmo_mi, npno_mi, npno_mi);
        for (int k_mi = 0; k_mi < nlmo_mi; ++k_mi) {
            const int k = lmopair_to_lmos_[mi][k_mi];
            const int k_ii = lmopair_to_lmos_dense_[ii][k];
            const int mk = i_j_to_ij_[m][k];
            std::memcpy(&Fkc_sub(k_mi, 0), &Fkc_bar_[ii](k_ii, 0),
                        static_cast<size_t>(npno_ii) * sizeof(double));
            const auto T_mk_to_mi = tensor_project(S_PNO(mi, mk), T_iajb_[mk], false);
            std::memcpy(&T_mk_block(k_mi, 0, 0), T_mk_to_mi.data(),
                        static_cast<size_t>(npno_mi) * npno_mi * sizeof(double));
        }
        cg::einsum("aef <- ka ; kef", 1.0, &K_maef_dt_[mi], -1.0, Fkc_sub, T_mk_block);
    } // end mi
    } // end omp parallel

    print_lambda_intermediate("K''(ma,ef)", "59", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 60: \widetilde{\widetilde{K}}_{e_mn i}^{mn}
    K_eimn_dt_.clear();
    K_eimn_dt_.resize(n_lmo_pairs);
#pragma omp parallel
    {
    LambdaKEimnDfGraph k_eimn_df_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];
        const int nm = ij_to_ji_[mn];

        const int nlmo_mn = lmopair_to_lmos_[mn].size();
        const int npno_mn = n_pno_[mn];
        const int mn_idx = (m < n) ? mn : nm;

        K_eimn_dt_[mn] = Tensor<double, 2>("K_eimn_dt", npno_mn, nlmo_mn);
        Tensor<double, 3> qov_buf, qvv_buf;
        const auto& Qov = QIA_PNO(mn, qov_buf);
        const auto& Qvv = QAB_PNO(mn, qvv_buf);

        // Toth Eqs. 60a--60c via reusable symbolic ComputeGraph:
        //   60a: +\widetilde{B}^{Q_mn}_{e_mn m}\widetilde{B}^{Q_mn}_{i_mn n}
        //   60b: +\widetilde{B}^{Q_mn}_{e_mn c_mn}T_mn^{c_mn d_mn}B^{Q_mn}_{i_mn d_mn}
        //   60c: +T_mn^{e_mn c_mn}\overline{F}_{i_mn c_mn}
        k_eimn_df_tpl.execute_bound("Qov", Qov, "Qvv", Qvv,
                                    "T_n", T_n_ij_[mn], "T2", T_iajb_[mn],
                                    "i_Qa_t1", i_Qa_t1_[mn], "i_Qk_t1", i_Qk_t1_[nm],
                                    "Fkc_bar", Fkc_bar_[mn_idx], "K_eimn", K_eimn_dt_[mn]);
    } // end mn
    } // end omp parallel

    print_lambda_intermediate("K''(ei,mn)", "60", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 61: \overline{M}_{k a_ii}^{c_ki e_ki}
    M_kace_bar_.clear();
    M_kace_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];
        const int npno_ki = n_pno_[ki];
        const int npno_ii = n_pno_[ii];
        const int nlmo_ki = lmopair_to_lmos_[ki].size();

        M_kace_bar_[ki] = Tensor<double, 3>("M_kace_bar", npno_ii, npno_ki, npno_ki);

        const auto S_ii_ki = S_PNO(ii, ki);
        {
            Tensor<double, 3> M_ki("M_ki", npno_ki, npno_ki, npno_ki);
            cg::permute("ace <- cae", 0.0, &M_ki,  2.0, K_ivvv_[ki]);
            cg::axpy(-1.0, K_ivvv_[ki], &M_ki);
            cg::einsum("ace <- am ; mce", 0.0, &M_kace_bar_[ki], 1.0, S_ii_ki, M_ki);
        }

        Tensor<double, 3> L_block("L_lk_block", nlmo_ki, npno_ii, npno_ki);
        Tensor<double, 2> T_block("T_l_ki_block", nlmo_ki, npno_ki);
        for (int l_idx = 0; l_idx < nlmo_ki; ++l_idx) {
            const int l = lmopair_to_lmos_[ki][l_idx];
            const int lk = i_j_to_ij_[l][k], ll = i_j_to_ij_[l][l];

            const auto L_lk_to_ii_ki = tensor_gemm<false, false>(
                tensor_gemm<true, false>(S_PNO(lk, ii), L_iajb_[lk]),
                S_PNO(lk, ki));
            std::memcpy(&L_block(l_idx, 0, 0), L_lk_to_ii_ki.data(),
                        static_cast<size_t>(npno_ii) * npno_ki * sizeof(double));
            auto T_row = T_block(l_idx, All);
            cg::einsum("e <- ep ; p", 0.0, &T_row, 1.0, S_PNO(ki, ll), T_ia_[l]);
        }
        cg::einsum("ace <- lac ; le", 1.0, &M_kace_bar_[ki], -1.0, L_block, T_block);
    } // end ki

    print_lambda_intermediate("M-bar(ka,ce)", "61", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 62: \overline{M}_{mk}^{i c_mk}
    M_mkic_bar_.clear();
    M_mkic_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mk = 0; mk < n_lmo_pairs; ++mk) {
        const auto& [m, k] = ij_to_i_j_[mk];
        const int mm = i_j_to_ij_[m][m];
        const int nlmo_mk = lmopair_to_lmos_[mk].size();

        M_mkic_bar_[mk] = Tensor<double, 2>(K_mibj_[mk]);
        cg::scale(2.0, &M_mkic_bar_[mk]);
        cg::axpy(-1.0, J_ijmb_[mk], &M_mkic_bar_[mk]);

        for (int i_mk = 0; i_mk < nlmo_mk; ++i_mk) {
            const int i = lmopair_to_lmos_[mk][i_mk];
            const int ik = i_j_to_ij_[i][k];

            Tensor<double, 1> T_m_ik("T_m_ik", n_pno_[ik]);
            Tensor<double, 1> T_L("T_L", n_pno_[ik]);
            cg::einsum("a <- ap ; p", 0.0, &T_m_ik, 1.0, S_PNO(ik, mm), T_ia_[m]);
            cg::einsum("c <- ac ; a", 0.0, &T_L, 1.0, L_iajb_[ik], T_m_ik);
            auto row = M_mkic_bar_[mk](i_mk, All);
            cg::einsum("p <- cp ; c", 1.0, &row, 1.0, S_PNO(ik, mk), T_L);
        } // end i_mk
    } // end mk

    print_lambda_intermediate("M-bar(mk,ic)", "62", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 63: \overline{J}_{km}^{i c_km}
    // \overline{J}_{km}^{ic} = (km | i c_{km}) + \widetilde{T}_{m}^{f_{ki}} (k f_{ki} | i c_{ki})
    //  S_{c_{ki}}^{c_{km}}
    J_kmic_bar_.clear();
    J_kmic_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int km = 0; km < n_lmo_pairs; ++km) {
        const auto& [k, m] = ij_to_i_j_[km];
        const int mm = i_j_to_ij_[m][m];
        const int nlmo_km = lmopair_to_lmos_[km].size();

        J_kmic_bar_[km] = Tensor<double, 2>(J_ijmb_[km]);

        for (int i_km = 0; i_km < nlmo_km; ++i_km) {
            const int i = lmopair_to_lmos_[km][i_km];
            const int ki = i_j_to_ij_[k][i];

            Tensor<double, 1> T_m_ki("T_m_ki", n_pno_[ki]);
            Tensor<double, 1> T_K("T_K", n_pno_[ki]);
            cg::einsum("a <- ap ; p", 0.0, &T_m_ki, 1.0, S_PNO(ki, mm), T_ia_[m]);
            cg::einsum("c <- ac ; a", 0.0, &T_K, 1.0, K_iajb_[ki], T_m_ki);
            auto row = J_kmic_bar_[km](i_km, All);
            cg::einsum("p <- cp ; c", 1.0, &row, 1.0, S_PNO(ki, km), T_K);
        } // end i_km
    } // end km

    print_lambda_intermediate("J-bar(km,ic)", "63", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 64: \overline{J}_{k a_ii}^{e_ki c_ki}
    // \overline{J}_{ka_{ii}}^{e_{ki}c_{ki}} = S^{a_{ii}}_{a_{ki}} (ka_{ki}|e_{ki}c_{ki}) -
    // S_{a_{ii}}^{a_{kl}} (k a_{kl} | l c_{kl}) S_{c_{kl}}^{c_{ki}} \widetilde{T}_{l}^{e_{ki}}
    J_kaec_bar_.clear();
    J_kaec_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];
        const int npno_ki = n_pno_[ki];
        const int npno_ii = n_pno_[ii];
        const int nlmo_ki = lmopair_to_lmos_[ki].size();

        J_kaec_bar_[ki] = Tensor<double, 3>("J_kaec_bar", npno_ii, npno_ki, npno_ki);
        cg::einsum("aec <- am ; mec", 0.0, &J_kaec_bar_[ki], 1.0, S_PNO(ii, ki), K_ivvv_[ki]);

        Tensor<double, 3> K_block("K_kl_block", nlmo_ki, npno_ii, npno_ki);
        Tensor<double, 2> T_block("T_l_ki_block", nlmo_ki, npno_ki);
        for (int l_idx = 0; l_idx < nlmo_ki; ++l_idx) {
            const int l = lmopair_to_lmos_[ki][l_idx];
            const int kl = i_j_to_ij_[k][l], ll = i_j_to_ij_[l][l];

            // S_{a_{ii}}^{a_{kl}} (k a_{kl} | l c_{kl}) S_{c_{kl}}^{c_{ki}}
            const auto K_kl_to_ii_ki = tensor_gemm<false, false>(
                tensor_gemm<true, false>(S_PNO(kl, ii), K_iajb_[kl]),
                S_PNO(kl, ki));
            std::memcpy(&K_block(l_idx, 0, 0), K_kl_to_ii_ki.data(),
                        static_cast<size_t>(npno_ii) * npno_ki * sizeof(double));
            // \widetilde{T}_{l}^{e_{ki}} (Jiang Eq. 70)
            auto T_row = T_block(l_idx, All);
            cg::einsum("e <- ep ; p", 0.0, &T_row, 1.0, S_PNO(ki, ll), T_ia_[l]);
        }
        cg::einsum("aec <- lac ; le", 1.0, &J_kaec_bar_[ki], -1.0, K_block, T_block);
    } // end for ki

    print_lambda_intermediate("J-bar(ka,ec)", "64", "-", time_start);

    // Toth Eq. 65 (previous code label: Eq. 33). This three-virtual intermediate and its matching
    // residual contraction are retained below as documentation but disabled;
    // the active factorized Eq. 68a contraction avoids storing it.
    /*
    F_fcia_hat_.resize(n_lmo_pairs);
    ... (disabled in favor of factorized Eq. 68a in compute_L_ia)
    */

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 66a (previous code label: Eq. 34a)
    F_knia_hat_.clear();
    F_knia_hat_.resize(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int kn = 0; kn < n_lmo_pairs; ++kn) {
        const int nk = ij_to_ji_[kn];
        const int nlmo_kn = lmopair_to_lmos_[kn].size();

        F_knia_hat_[kn].resize(nlmo_kn);

        Tensor<double, 2> F_knia_temp(J_ijmb_[kn]);
        cg::scale(2.0, &F_knia_temp);
        cg::axpy(-1.0, K_mibj_[nk], &F_knia_temp);

        for (int i_kn = 0; i_kn < nlmo_kn; ++i_kn) {
            const int i = lmopair_to_lmos_[kn][i_kn];
            const int ii = i_j_to_ij_[i][i];

            F_knia_hat_[kn][i_kn] = Tensor<double, 1>("F_knia_hat", n_pno_[ii]);
            cg::einsum("a <- pa ; p", 0.0, &F_knia_hat_[kn][i_kn], 1.0,
                       S_PNO(kn, ii), F_knia_temp(i_kn, All));
        } // end i_kn
    } // end kn

    // Toth Eq. 66b (previous code label: Eq. 34b). Sum Q before projecting a_nn to a_ii.
#pragma omp parallel for schedule(dynamic, 1)
    for (int n = 0; n < naocc; ++n) {
        const int nn = i_j_to_ij_[n][n];

        const int naux_nn = static_cast<int>(naux_pno(nn)); // Number of auxiliary functions in domain of nn
        const int nlmo_nn = lmopair_to_lmos_[nn].size(); // Number of LMOs in domain of pair nn
        const int npno_nn = n_pno_[nn];

        Tensor<double, 3> qov_buf;
        const auto& Qov_nn = QIA_PNO(nn, qov_buf);
        Tensor<double, 2> B_Qk("B_Qk", naux_nn, nlmo_nn);
        cg::einsum("Qk <- Qkc ; c", 0.0, &B_Qk, 1.0, Qov_nn, T_ia_[n]);

        for (int k_nn = 0; k_nn < nlmo_nn; ++k_nn) {
            const int k = lmopair_to_lmos_[nn][k_nn], kn = i_j_to_ij_[k][n];
            Tensor<double, 2> F_knia("F_knia", nlmo_nn, npno_nn);
            cg::einsum("ia <- Q ; Qia", 0.0, &F_knia,  2.0, B_Qk(All, k_nn), Qov_nn);
            cg::einsum("ia <- Qi ; Qa", 1.0, &F_knia, -1.0, B_Qk, Qov_nn(All, k_nn, All));
            for (size_t i_kn = 0; i_kn < lmopair_to_lmos_[kn].size(); ++i_kn) {
                const int i = lmopair_to_lmos_[kn][i_kn], ii = i_j_to_ij_[i][i];
                const int i_nn = lmopair_to_lmos_dense_[nn][i];
                cg::einsum("a <- ap ; p", 1.0, &F_knia_hat_[kn][i_kn], 1.0,
                           S_PNO(ii, nn), F_knia(i_nn, All));
            }
        } // end k_nn
    } // end n

    print_lambda_intermediate("F-hat(kn,ia)", "66", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    L_ieab_bar_.clear();
    L_ieab_bar_.resize(n_lmo_pairs);
    K_ijmb_bar_.clear();
    K_ijmb_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int jj = i_j_to_ij_[j][j];
        const int npno_ij = n_pno_[ij];
        const int npno_jj = n_pno_[jj];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        // Toth Eq. 73: S_{e_ij}^{e_jj} \overline{L}_{i e_ij}^{a_ij b_ij}
        // - \widetilde{T}_{l}^{e_{jj}} [S_{a_{il}}^{a_{ij}}L_{il}^{a_{il}b_{il}}]S_{b_{il}}^{b_{ij}}
        // L_{ie_{ij}}^{a_{ij} b_{ij}} = 2 (i a_{ij} | e_{ij} b_{ij}) - (i b_{ij} | e_{ij} a_{ij})
        L_ieab_bar_[ij] = Tensor<double, 3>("L_ieab_bar", npno_jj, npno_ij, npno_ij);
        const auto S_jj_ij = S_PNO(jj, ij);
        {
            Tensor<double, 3> L_ij("L_ij", npno_ij, npno_ij, npno_ij);
            cg::permute("eab <- aeb", 0.0, &L_ij,  2.0, K_ivvv_[ij]);
            cg::permute("eab <- bea", 1.0, &L_ij, -1.0, K_ivvv_[ij]);
            cg::einsum("eab <- em ; mab", 0.0, &L_ieab_bar_[ij], 1.0, S_jj_ij, L_ij);
        }

        Tensor<double, 2> T_block("T_l_j_block", nlmo_ij, npno_jj);
        Tensor<double, 3> L_block("L_il_block", nlmo_ij, npno_ij, npno_ij);
        for (int l_idx = 0; l_idx < nlmo_ij; ++l_idx) {
            const int l = lmopair_to_lmos_[ij][l_idx];
            const int il = i_j_to_ij_[i][l], ll = i_j_to_ij_[l][l];

            auto T_row = T_block(l_idx, All);
            cg::einsum("e <- ep ; p", 0.0, &T_row, 1.0, S_PNO(jj, ll), T_ia_[l]);
            const auto L_il_to_ij = tensor_project(S_PNO(ij, il), L_iajb_[il], false);
            std::memcpy(&L_block(l_idx, 0, 0), L_il_to_ij.data(),
                        static_cast<size_t>(npno_ij) * npno_ij * sizeof(double));
        }
        cg::einsum("eab <- le ; lab", 1.0, &L_ieab_bar_[ij], -1.0, T_block, L_block);

        // Toth Eq. 74: \overline{K}_{ij}^{m b_ij} = K_{ij}^{m b_ij}
        // + \widetilde{T}_m^{e_ij} K_{ij}^{e_ij b_ij}
        K_ijmb_bar_[ij] = Tensor<double, 2>(K_mibj_[ij]);
        const auto TK = tensor_gemm<false, false>(T_n_ij_[ij], K_iajb_[ij]);
        cg::axpy(1.0, TK, &K_ijmb_bar_[ij]);
    } // end ij

    print_lambda_intermediate("L-bar(ie,ab), K-bar(ij,mb)", "73, 74", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 57: \widetilde{\delta}_{im}^{a_ii e_mm}. The following
    // contractions form its integral, singles-dressed, and doubles-dressed terms.
    delta_imae_tilde_.clear();
    delta_imae_tilde_.resize(n_lmo_pairs);
    prime_tensor_liveness_tokens(F_knia_hat_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < naocc; ++m) {
        const int mm = i_j_to_ij_[m][m];
        const int npno_mm = n_pno_[mm], nlmo_mm = lmopair_to_lmos_[mm].size();

        // Read the density-fitted integrals once for all i in the domain of mm.
        Tensor<double, 3> qov_buf, qvv_buf;
        const auto& Qov = QIA_PNO(mm, qov_buf); // (Q_{mm} | i_{mm} a_{mm})
        const auto& Qvv = QAB_PNO(mm, qvv_buf); // (Q_{mm} | a_{mm} e_{mm})
        Tensor<double, 2> Qme(i_Qa_ij_[mm]);
        Tensor<double, 2> Qmi(i_Qk_ij_[mm]);

        // Toth Eq. 57, bare-integral contribution:
        // S(a_ii, a_mm) M_im^{a_mm e_mm}.
        // M_{im}^{a_{mm}e_{mm}} = 2(ia_{mm}|me_{mm}) - (im|a_{mm}e_{mm})
        // Toth Eq. 57, first singles-dressed contribution:
        // S(a_ii, a_mm) M_{i f_mm}^{a_mm e_mm} T_m^{f_mm}.
        // M_{if_{mm}}^{a_{mm}e_{mm}} = 2 (ia_{mm} | f_{mm} e_{mm}) - (if_{mm} | a_{mm} e_{mm}) (24c)
        // Contract f_mm first, avoiding the three-virtual M_ifae intermediate.
        // The resulting \tilde(Q_{mm} | m e_{mm}) and \tilde(Q_{mm} | m i_{mm})
        // dress only the occupied m index.
        cg::einsum("Qe <- Qfe ; f", 1.0, &Qme, 1.0, Qvv, T_ia_[m]);
        cg::einsum("Qi <- Qif ; f", 1.0, &Qmi, 1.0, Qov, T_ia_[m]);

        Tensor<double, 2> M_imae("M_imae", npno_mm, npno_mm);
        for (int i_mm = 0; i_mm < nlmo_mm; ++i_mm) {
            const int i = lmopair_to_lmos_[mm][i_mm];
            const int im = i_j_to_ij_[i][m], ii = i_j_to_ij_[i][i];
            const int npno_ii = n_pno_[ii];

            delta_imae_tilde_[im] = Tensor<double, 2>("delta_imae_tilde", npno_ii, npno_mm);
            auto& delta_im = delta_imae_tilde_[im];

            cg::einsum("ae <- Qa ; Qe", 0.0, &M_imae,  2.0, Qov(All, i_mm, All), Qme);
            cg::einsum("ae <- Q ; Qae", 1.0, &M_imae, -1.0, Qmi(All, i_mm), Qvv);
            cg::gemm<false, false>(1.0, S_PNO(ii, mm), M_imae, 0.0, &delta_im);

            for (const int k : lmopair_to_lmos_[im]) {
                const int ik = i_j_to_ij_[i][k], km = i_j_to_ij_[k][m];
                const int k_mm = lmopair_to_lmos_dense_[mm][k], i_km = lmopair_to_lmos_dense_[km][i];

                // Toth Eq. 57, second singles-dressed contribution:
                // -\widetilde{T}_k^{e_mm} N_{mk}^{i a_mk} S(a_mk, a_ii).
                // N_{mk}^{ia_{mk}} = 2 (mk | ia_{mk}) - (mi | ka_{mk})
                // Toth Eq. 57, bilinear-singles contribution:
                // -\widetilde{T}_k^{e_mm} L_{ik}^{a_mm f_mm} S^{a_mm}_{a_ii} T_m^{f_mm}.
                // L_{ik}^{a_{mm}f_{mm}} = 2(ia_{mm} | kf_{mm}) - (if_{mm} | ka_{mm})
                // S_{a_{ii}}^{a_{mm}} L^{a_{mm}f_{mm}}_{ik} T^{f_{mm}}_m is the second term of Eq. 66.
                // Both terms are -F-hat(km,ia) T_k_m by Eq. 66, with
                // T_k_m = \widetilde{T}_{k}^{e_{mm}} and J_mk = J_km.
                const auto& F_kmi = F_knia_hat_[km][i_km];
                cg::einsum("ae <- a ; e", 1.0, &delta_im, -1.0, F_kmi, T_n_ij_[mm](k_mm, All));

                // Toth Eq. 57, doubles-dressed contribution:
                // S^{a_ii}_{a_ik} L_{ik}^{a_ik c_ik} S^{c_ik}_{c_km}
                // U_{km}^{c_km e_km} S^{e_km}_{e_mm}.
                const auto L_U = tensor_gemm<false, false>(
                    tensor_gemm<false, false>(L_iajb_[ik], S_PNO(ik, km)),
                    Tt_iajb_[km]);
                const auto L_U_proj = tensor_gemm<false, false>(
                    tensor_gemm<false, false>(S_PNO(ii, ik), L_U),
                    S_PNO(km, mm));
                cg::axpy(1.0, L_U_proj, &delta_im);
            } // end k
        } // end i_mm
    } // end m

    print_lambda_intermediate("delta-tilde(im,ae)", "57", "-", time_start);
}

std::vector<Tensor<double, 2>> DLPNOCCSD::compute_alpha_ijkl() {
    // Toth Eq. 81: \alpha_{ij}^{kl} = \lambda_{ij}^{e_{ij} f_{ij}}
    // (S_{e_{kl}}^{e_{ij}} T_{kl}^{e_{kl} f_{kl}} S_{f_{kl}}^{f_{ij}})
    const int n_lmo_pairs = ij_to_i_j_.size();
    std::vector<Tensor<double, 2>> alpha(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        alpha[ij] = Tensor<double, 2>("alpha_ijkl", nlmo_ij, nlmo_ij);
        alpha[ij].zero();
        std::vector<int> pair_ext_domain;
        const auto S_ij = half_transform_overlap(ij, pair_ext_domain);
        for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                const int l = lmopair_to_lmos_[ij][l_ij];
                const int kl = i_j_to_ij_[k][l];
                if (kl == -1) continue;
                Tensor<double, 2> overlap_scratch;
                const auto& S_ij_kl = pair_overlap(ij, kl, overlap_scratch, S_ij, pair_ext_domain);
                const auto T_kl_to_ij = tensor_project(S_ij_kl, T_iajb_[kl], false);
                alpha[ij](k_ij, l_ij) = cg::dot(T_kl_to_ij, lambda_iajb_[ij]);
            }
        }
    }
    return alpha;
}

/*
 * Orbital response of Brueckner CCD
 * ---------------------------------
 * For converged Brueckner orbitals, orbital rotations take the place of T1 as wave function parameters. Lambda1 then
 * follows from <0| (1 + \Lambda) e^{-T2} ([H, a^+ i] + [i^+ a, H]) e^{T2} |0> = 0 (A. G. Taube, Ph.D. dissertation,
 * University of Florida, 2008, Eq. 3-70a). The first commutator gives the CCSD residual. With T1 = 0, the second one
 * adds the terms of Toth Eqs. 68--72 with transposed densities and
 *
 *   2 f_{ia} - \rho^{OO}_{mi} f_{ma} - f_{ie} \rho^{VV}_{ea} + \Gamma_{mi}^{ef} (me|fa) - \Gamma_{nm}^{ea} (mi|ne)
 *   + \alpha_{mn}^{il} (nl|ma) - \lambda_{mn}^{ef} (ie|gf) t_{mn}^{ag} + M_{im}^{ae} \lambda_{m}^{e}.
 *
 * compute_brueckner_gamma() returns \Gamma and the densities of Toth Eqs. 69--72, V and Z. As matrices in the virtual
 * indices, and with W_{ij} = u_{ik} V_{kj} and X_{ij} = t_{ki} Z_{kj}, they are
 *
 *   V_{ij} = \lambda_{ik} u_{kj},   Z_{ij} = \overline{\lambda}_{ik} t_{jk},
 *   \Gamma_{ij} = 2 u_{ij} + W_{ij} - 1/2 W_{ij}^T + X_{ij}^T + \alpha_{mn}^{ij} t_{mn}
 *                 - u_{ij} \rho^{VV} - (\rho^{VV})^T u_{ij} - \rho^{OO}_{mj} u_{im} - \rho^{OO}_{mi} u_{mj}.
 */
std::vector<Tensor<double, 2>> DLPNOCCSD::compute_brueckner_gamma(std::vector<Tensor<double, 2>>& V,
                                                                  std::vector<Tensor<double, 2>>& Z) {
    const int n_lmo_pairs = ij_to_i_j_.size();
    std::vector<Tensor<double, 2>> Gamma(n_lmo_pairs);
    V.resize(n_lmo_pairs);
    Z.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        V[ij] = Tensor<double, 2>("BCCD_V", n_pno_[ij], n_pno_[ij]);
        V[ij].zero();
        Z[ij] = Tensor<double, 2>("BCCD_Z", n_pno_[ij], n_pno_[ij]);
        Z[ij].zero();
        for (const int k : lmopair_to_lmos_[ij]) {
            const int ik = i_j_to_ij_[i][k], kj = i_j_to_ij_[k][j];
            const auto S_ij_ik = S_PNO(ij, ik);
            const auto S_ik_kj = S_PNO(ik, kj);
            const auto S_kj_ij = S_PNO(kj, ij);

            Tensor<double, 2> lambda_bar("lambda_bar_ik", n_pno_[ik], n_pno_[ik]);
            cg::permute("ab <- ba", 0.0, &lambda_bar, 1.0, lambda_iajb_[ik]);
            cg::axpy(0.5, lambda_iajb_[ik], &lambda_bar);

            const auto V_left = tensor_gemm<false, false>(tensor_gemm<false, false>(S_ij_ik, lambda_iajb_[ik]), S_ik_kj);
            cg::axpy(1.0, tensor_gemm<false, false>(tensor_gemm<false, false>(V_left, Tt_iajb_[kj]), S_kj_ij), &V[ij]);

            const auto Z_left = tensor_gemm<false, false>(tensor_gemm<false, false>(S_ij_ik, lambda_bar), S_ik_kj);
            cg::axpy(1.0, tensor_gemm<false, false>(tensor_gemm<false, false>(Z_left, T_iajb_[ij_to_ji_[kj]]), S_kj_ij), &Z[ij]);
        } // end k
    } // end ij

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;

        Tensor<double, 2> W("BCCD_W", n_pno_[ij], n_pno_[ij]);
        Tensor<double, 2> X("BCCD_X", n_pno_[ij], n_pno_[ij]);
        Tensor<double, 2> rho_vv("BCCD_rho_vv", n_pno_[ij], n_pno_[ij]);
        W.zero();
        X.zero();
        rho_vv.zero();

        Gamma[ij] = Tensor<double, 2>(Tt_iajb_[ij]);
        cg::scale(2.0, &Gamma[ij]);
        std::vector<int> pair_ext_domain;
        const auto S_ij = half_transform_overlap(ij, pair_ext_domain);
        for (const int m : lmopair_to_lmos_[ij]) {
            const int im = i_j_to_ij_[i][m], mj = i_j_to_ij_[m][j];
            const auto& S_ij_im = stored_pno_overlap(ij, im);
            const auto& S_im_mj = stored_pno_overlap(im, mj);
            const auto& S_mj_ij = stored_pno_overlap(mj, ij);
            const auto& S_ij_mj = stored_pno_overlap(ij, mj);

            const auto W_left = tensor_gemm<false, false>(tensor_gemm<false, false>(S_ij_im, Tt_iajb_[im]), S_im_mj);
            cg::axpy(1.0, tensor_gemm<false, false>(tensor_gemm<false, false>(W_left, V[mj]), S_mj_ij), &W);

            const auto X_left = tensor_gemm<false, false>(tensor_gemm<false, false>(S_ij_im, T_iajb_[ij_to_ji_[im]]), S_im_mj);
            cg::axpy(1.0, tensor_gemm<false, false>(tensor_gemm<false, false>(X_left, Z[mj]), S_mj_ij), &X);

            cg::axpy(-rho_oo_(m, j), tensor_project(S_ij_im, Tt_iajb_[im], false), &Gamma[ij]);
            cg::axpy(-rho_oo_(m, i), tensor_project(S_ij_mj, Tt_iajb_[mj], false), &Gamma[ij]);
            for (const int n : lmopair_to_lmos_[ij]) {
                const int mn = i_j_to_ij_[m][n];
                if (mn == -1) continue;
                Tensor<double, 2> overlap_scratch;
                const auto& S = pair_overlap(ij, mn, overlap_scratch, S_ij, pair_ext_domain);
                const auto lambda_mn = tensor_project(S, lambda_iajb_[mn], false);
                const auto T_mn = tensor_project(S, T_iajb_[mn], false);
                cg::axpy(cg::dot(lambda_mn, T_iajb_[ij]), T_mn, &Gamma[ij]);
                cg::axpy(1.0, tensor_project(S, rho_vv_[mn], false), &rho_vv);
            } // end n
        } // end m
        cg::axpy(1.0, W, &Gamma[ij]);
        cg::permute("ab <- ba", 1.0, &Gamma[ij], -0.5, W);
        cg::permute("ab <- ba", 1.0, &Gamma[ij], 1.0, X);
        cg::gemm<false, false>(-1.0, Tt_iajb_[ij], rho_vv, 1.0, &Gamma[ij]);
        cg::gemm<true, false>(-1.0, rho_vv, Tt_iajb_[ij], 1.0, &Gamma[ij]);
        if (i != j) {
            Gamma[ij_to_ji_[ij]] = Tensor<double, 2>("BCCD_Gamma_ji", n_pno_[ij], n_pno_[ij]);
            cg::permute("ab <- ba", 0.0, &Gamma[ij_to_ji_[ij]], 1.0, Gamma[ij]);
        }
    } // end ij

    return Gamma;
}

void DLPNOCCSD::add_brueckner_delta_imae() {
    // Add M_{im} to \widetilde{\delta}_{im} (Toth Eq. 57). It contains the linear terms of the T2 equations. Because
    // these are converged, their quadratic terms are used instead, i.e. \Gamma with 2 L_{ij} in place of \lambda_{ij}:
    // M_{im} = u_{im} - 1/2 \Gamma_{im} - u_{il} [2 (ld|me) - (lm|de) + \delta_{lm} f_{de} - f_{lm} \delta_{de}]
    const int n_lmo_pairs = ij_to_i_j_.size();
    lambda_iajb_.clear();
    lambda_iajb_.resize(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        lambda_iajb_[ij] = Tensor<double, 2>(L_iajb_[ij]);
        cg::scale(2.0, &lambda_iajb_[ij]);
    }
    form_goo();
    std::vector<Tensor<double, 2>> V, Z;
    const auto Gamma = compute_brueckner_gamma(V, Z);

#pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_lmo_pairs; ++im) {
        const auto& [i, m] = ij_to_i_j_[im];
        const int ii = i_j_to_ij_[i][i], mm = i_j_to_ij_[m][m];
        Tensor<double, 2> M_im(Tt_iajb_[im]);
        cg::axpy(-0.5, Gamma[im], &M_im);
        for (const int l : lmopair_to_lmos_[im]) {
            const int il = i_j_to_ij_[i][l], li = i_j_to_ij_[l][i], m_li = lmopair_to_lmos_dense_[li][m];
            Tensor<double, 2> A_lm(K_iakc_non_proj_[li][m_li]); // (d_li, e_im)
            cg::scale(2.0, &A_lm);
            cg::axpy(-1.0, J_ikac_non_proj_[li][m_li], &A_lm);
            cg::axpy(-F_lmo_(l, m), S_PNO(li, im), &A_lm);
            if (l == m) cg::axpy(1.0, Fab_[(i <= m) ? il : li], &A_lm);
            const auto U_A = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(im, il), Tt_iajb_[il]), A_lm);
            cg::axpy(-1.0, U_A, &M_im);
        } // end l
        const auto M_proj = tensor_gemm<false, false>(
            tensor_gemm<false, false>(S_PNO(ii, im), M_im), S_PNO(im, mm));
        cg::axpy(1.0, M_proj, &delta_imae_tilde_[im]);
    } // end im
    lambda_iajb_.clear();
}

static void add_adjoint_v(Tensor<double, 1>& target, const Tensor<double, 1>& term, double scale = 1.0);

void DLPNOCCSD::add_brueckner_schur_L_ia(std::vector<Tensor<double, 1>>& L_ia) {
    // Add the second commutator <0| (1 + \Lambda) e^{-T2} [i^+ a, H] e^{T2} |0> (Taube Eq. 3-70a)
    // to L_ia when solving the first commutator via schur_cc_adjoint().
    const int n_lmo_pairs = ij_to_i_j_.size();
    std::vector<Tensor<double, 2>> V, Z;
    const auto Gamma = compute_brueckner_gamma(V, Z);
    const auto alpha = compute_alpha_ijkl();

    prime_tensor_liveness_tokens(delta_imae_tilde_);
    prime_tensor_liveness_tokens(M_mkic_bar_);
    prime_tensor_liveness_tokens(J_kmic_bar_);
    prime_tensor_liveness_tokens(M_kace_bar_);
    prime_tensor_liveness_tokens(J_kaec_bar_);
    prime_tensor_liveness_tokens(F_knia_hat_);
    prime_tensor_liveness_tokens(Fkc_bar_);
    prime_tensor_liveness_tokens(Fkc_);
    prime_tensor_liveness_tokens(K_mibj_);
    prime_tensor_liveness_tokens(rho_vv_);
    prime_tensor_liveness_tokens(lambda_ia_);
    prime_tensor_liveness_tokens(lambda_iajb_);
    prime_tensor_liveness_tokens(T_iajb_);
    prime_tensor_liveness_tokens(T_n_ij_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_lmo_pairs; ++im) {
        const auto& [i, m] = ij_to_i_j_[im];
        Tensor<double, 1> term("bccd_M_l1", n_pno_[i_j_to_ij_[i][i]]);
        cg::einsum("a <- ae ; e", 0.0, &term, 1.0, delta_imae_tilde_[im], lambda_ia_[m]);
        add_adjoint_v(L_ia[i], term);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];
        const int nm = ij_to_ji_[mn], mm = i_j_to_ij_[m][m], nn = i_j_to_ij_[n][n];
        const int mn_idx = (m < n) ? mn : nm;
        const int naux_mn = static_cast<int>(naux_pno(mn));
        const int nlmo_mn = lmopair_to_lmos_[mn].size();
        const int npno_mn = n_pno_[mn];

        // V and Z contribute like \Gamma: 2 (mi|ne) = \overline{M} + \overline{J}, and similarly for (me|fa)
        Tensor<double, 2> V_eff(V[nm]);
        cg::axpy(1.0, Gamma[nm], &V_eff);
        cg::scale(0.5, &V_eff);
        Tensor<double, 2> Z_eff(Z[nm]);
        cg::axpy(-0.5, Gamma[nm], &Z_eff);

        Tensor<double, 2> L_ia_mn("bccd_L_ia_mn", nlmo_mn, npno_mn);
        cg::gemm<false, false>(-1.0, M_mkic_bar_[mn], V_eff, 0.0, &L_ia_mn);
        cg::gemm<false, false>(1.0, J_kmic_bar_[mn], Z_eff, 1.0, &L_ia_mn);
        cg::gemm<false, false>(-1.0, Fkc_bar_[mn_idx], rho_vv_[mn], 1.0, &L_ia_mn);
        if (m > n) {
            cg::gemm<true, false>(1.0, alpha[mn_idx], K_mibj_[nm], 1.0, &L_ia_mn);
        } else {
            cg::gemm<false, false>(1.0, alpha[mn_idx], K_mibj_[nm], 1.0, &L_ia_mn);
        }

        {
            Tensor<double, 1> term_m("bccd_term_m", n_pno_[mm]);
            term_m.zero();
            cg::einsum("a <- ace ; ce", 1.0, &term_m,  1.0, M_kace_bar_[nm], V_eff);
            cg::einsum("a <- aec ; ec", 1.0, &term_m, -1.0, J_kaec_bar_[nm], Z_eff);
            if (m == n) cg::axpy(2.0, Fkc_[mn], &term_m);
            add_adjoint_v(L_ia[m], term_m);

            const int m_nn = lmopair_to_lmos_dense_[nn][m];
            if (m_nn != -1) {
                Tensor<double, 1> term_n("bccd_term_n", n_pno_[nn]);
                for (int a = 0; a < n_pno_[nn]; ++a) term_n(a) = -rho_oo_(m, n) * Fkc_bar_[nn](m_nn, a);
                add_adjoint_v(L_ia[n], term_n);
            }
        }

        {
            Tensor<double, 3> qov_buf, qvv_buf;
            const auto& Qov = QIA_PNO(mn, qov_buf);
            const auto& Qvv = QAB_PNO(mn, qvv_buf);

            // Transposed rho^VV contribution (Toth Eq. 68a) and -\lambda_{mn}^{ef} (ie|gf) t_{mn}^{ag}
            Tensor<double, 2> rho_vv_T("rho_vv_T", npno_mn, npno_mn);
            cg::permute("fc <- cf", 0.0, &rho_vv_T, 1.0, rho_vv_[mn]);
            Tensor<double, 1> w_q("w_q", naux_mn);
            Tensor<double, 3> tmp("Qov_rhoT", naux_mn, nlmo_mn, npno_mn);
            cg::einsum("Q <- fc ; Qfc", 0.0, &w_q, 2.0, rho_vv_T, Qvv);
            cg::einsum("ia <- Q ; Qia", 1.0, &L_ia_mn, 1.0, w_q, Qov);
            cg::einsum("Qif <- Qic ; fc", 0.0, &tmp, 1.0, Qov, rho_vv_T);
            cg::einsum("ia <- Qif ; Qfa", 1.0, &L_ia_mn, -1.0, tmp, Qvv);

            Tensor<double, 3> Q_lam("Q_lam", naux_mn, nlmo_mn, npno_mn);
            Tensor<double, 3> Q_vv_T("Q_vv_T", naux_mn, npno_mn, npno_mn);
            cg::einsum("Qif <- Qie ; ef", 0.0, &Q_lam, 1.0, Qov, lambda_iajb_[mn]);
            cg::einsum("Qfa <- Qfg ; ag", 0.0, &Q_vv_T, 1.0, Qvv, T_iajb_[mn]);
            cg::einsum("ia <- Qif ; Qfa", 1.0, &L_ia_mn, -1.0, Q_lam, Q_vv_T);
        }

        for (int i_mn = 0; i_mn < nlmo_mn; ++i_mn) {
            const int i = lmopair_to_lmos_[mn][i_mn];
            const int ii = i_j_to_ij_[i][i];
            Tensor<double, 1> term_i("bccd_term_i", n_pno_[ii]);
            cg::einsum("a <- pa ; p", 0.0, &term_i, 1.0, S_PNO(mn, ii), L_ia_mn(i_mn, All));
            cg::axpy(-rho_oo_(m, n), F_knia_hat_[mn][i_mn], &term_i);
            add_adjoint_v(L_ia[i], term_i);
        }
    }
}

void DLPNOCCSD::compute_L_ia(std::vector<Tensor<double, 1>>& L_ia,
                             std::vector<std::vector<Tensor<double, 1>>>& L_ia_buffer) {

    // Assemble l_i^{a_ii} = dL_CCSD/dt_i^{a_ii}, the Lambda-singles
    // stationarity residual. The leading transformed-Fock/delta terms are
    // Toth Eq. 58; the remaining contractions are Toth Eqs. 67--72.

    timer_on("DLPNO-CCSD Lambda : Compute L1");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    prime_tensor_liveness_tokens(F_vv_double_tilde_);
    prime_tensor_liveness_tokens(delta_imae_tilde_);
    prime_tensor_liveness_tokens(K_maef_dt_);
    prime_tensor_liveness_tokens(K_eimn_dt_);
    prime_tensor_liveness_tokens(rho_vv_);
    prime_tensor_liveness_tokens(F_knia_hat_);
    prime_tensor_liveness_tokens(J_kmic_bar_);
    prime_tensor_liveness_tokens(M_mkic_bar_);
    prime_tensor_liveness_tokens(J_kaec_bar_);
    prime_tensor_liveness_tokens(M_kace_bar_);
    prime_tensor_liveness_tokens(lambda_iajb_bar_);
    prime_tensor_liveness_tokens(lambda_ia_);
    prime_tensor_liveness_tokens(lambda_iajb_);
    prime_tensor_liveness_tokens(T_n_ij_);

    // Zero out buffers
    for (auto& buffer : L_ia_buffer) {
        for (auto& L_i : buffer) L_i.zero();
    }

    // Orbital response of Brueckner CCD (Taube Eq. 3-70a), see compute_brueckner_gamma()
    const bool orbital_response = brueckner_converged_ && !lambda_includes_triples();
    std::vector<Tensor<double, 2>> Gamma, V, Z, alpha;
    if (orbital_response) {
        Gamma = compute_brueckner_gamma(V, Z);
        alpha = compute_alpha_ijkl();
        prime_tensor_liveness_tokens(Fkc_bar_);
        prime_tensor_liveness_tokens(K_mibj_);
        prime_tensor_liveness_tokens(Fkc_);
    }

    // Fkc already contains the bare f_ia and the contraction of L_ik with T_k (Jiang Eq. 95).
    // 2 Fkc_i^a = 2 f_i^a
    // + 2.0 * (S^{a_{ii}}_{a_{in}} L_{in}^{a_{in}f_{in}} S^{f_{in}}_{f_{nn}}) T_{n}^{f_{nn}}
    // \lambda_i^{e_ii}\widetilde{\widetilde{F}}_{e_ii a_ii} (Toth Eq. 58c)
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];

        cg::axpby(2.0, Fkc_[ii], 0.0, &L_ia[i]);
        cg::einsum("a <- ea ; e", 1.0, &L_ia[i], 1.0, F_vv_double_tilde_[ii], lambda_ia_[i]);
    } // end for

#pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_lmo_pairs; ++im) {
        const auto& [i, m] = ij_to_i_j_[im];
        const int ii = i_j_to_ij_[i][i], mm = i_j_to_ij_[m][m], mi = i_j_to_ij_[m][i];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        auto& buf_v = L_ia_buffer[thread][i];

        const auto S_ii_mm = S_PNO(ii, mm);
        const double f_im = F_im_double_tilde_(i, m);

        // \widetilde{\delta}_{im}^{a_ii e_mm}\lambda_m^{e_mm} (Toth Eq. 58a)
        cg::einsum("a <- ae ; e", 1.0, &buf_v, 1.0, delta_imae_tilde_[im], lambda_ia_[m]);
        // -\widetilde{\widetilde{F}}_{im}\lambda_m^{a_mm}S_{a_mm}^{a_ii} (Toth Eq. 58b)
        cg::einsum("a <- ae ; e", 1.0, &buf_v, -f_im, S_ii_mm, lambda_ia_[m]);
        // l_i^{a_ii} += \widetilde{\widetilde{K}}_{m a_ii}^{e_mi f_mi}
        //                  \widetilde{\lambda}_{mi}^{e_mi f_mi} (Toth Eq. 67a)
        cg::einsum("a <- aef ; ef", 1.0, &buf_v, 1.0, K_maef_dt_[mi], lambda_iajb_[mi]);
    } // end im

#pragma omp parallel
    {
    LambdaSinglesRhoVvGraph rho_vv_df_tpl(orbital_response);
#pragma omp for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        const int nlmo_mn = lmopair_to_lmos_[mn].size();
        const int npno_mn = n_pno_[mn];

        Tensor<double, 2> L_ia_mn("L_ia_mn", nlmo_mn, npno_mn);
        {
            Tensor<double, 3> qov_buf, qvv_buf;
            const auto& Qov = QIA_PNO(mn, qov_buf);
            const auto& Qvv = QAB_PNO(mn, qvv_buf);

            // l_i^{a_ii} -= \widetilde{\widetilde{K}}_{e_mn i}^{mn}
            //                  \widetilde{\lambda}_{mn}^{e_mn a_mn}S_{a_mn}^{a_ii} (Toth Eq. 67b)
            cg::gemm<true, false>(-1.0, K_eimn_dt_[mn], lambda_iajb_[mn], 0.0, &L_ia_mn);

            Tensor<double, 2> rho_vv_eff(rho_vv_[mn]);
            if (orbital_response) {
                const int nm = ij_to_ji_[mn], nn = i_j_to_ij_[n][n], mn_idx = (m < n) ? mn : nm;
                // V and Z contribute like \Gamma: 2 (mi|ne) = \overline{M} + \overline{J}, and similarly for (me|fa)
                Tensor<double, 2> V_eff(V[nm]);
                cg::axpy(1.0, Gamma[nm], &V_eff);
                cg::scale(0.5, &V_eff);
                Tensor<double, 2> Z_eff(Z[nm]);
                cg::axpy(-0.5, Gamma[nm], &Z_eff);

                cg::gemm<false, false>(-1.0, M_mkic_bar_[mn], V_eff, 1.0, &L_ia_mn); // (i, e) (e, a)
                cg::gemm<false, false>( 1.0, J_kmic_bar_[mn], Z_eff, 1.0, &L_ia_mn);
                cg::gemm<false, false>(-1.0, Fkc_bar_[mn_idx], rho_vv_[mn], 1.0, &L_ia_mn); // (i, e) (e, a)
                if (m > n) {
                    cg::gemm<true, false>(1.0, alpha[mn_idx], K_mibj_[nm], 1.0, &L_ia_mn); // (i, l) (l, a)
                } else {
                    cg::gemm<false, false>(1.0, alpha[mn_idx], K_mibj_[nm], 1.0, &L_ia_mn);
                }

                cg::einsum("a <- ace ; ce", 1.0, &L_ia_buffer[thread][m],  1.0, M_kace_bar_[nm], V_eff);
                cg::einsum("a <- aec ; ec", 1.0, &L_ia_buffer[thread][m], -1.0, J_kaec_bar_[nm], Z_eff);
                if (m == n) cg::axpy(2.0, Fkc_[mn], &L_ia_buffer[thread][m]);
                const int m_nn = lmopair_to_lmos_dense_[nn][m];
                if (m_nn != -1) {
                    const double w_mn = -rho_oo_(m, n);
                    auto& buf_n = L_ia_buffer[thread][n];
                    for (int a = 0; a < n_pno_[nn]; ++a) buf_n(a) += w_mn * Fkc_bar_[nn](m_nn, a);
                }
                // Toth Eq. 68a below then includes the transposed density
                cg::permute("fc <- cf", 1.0, &rho_vv_eff, 1.0, rho_vv_[mn]);
            }

            // rho^VV contribution to l_i^{a_ii} (Toth Eq. 68a) + orbital response term
            // via reusable symbolic LambdaSinglesRhoVvGraph.
            if (orbital_response) {
                rho_vv_df_tpl.execute_bound("Qov", Qov, "Qvv", Qvv,
                                            "T_n", T_n_ij_[mn], "rho_vv", rho_vv_eff,
                                            "lambda_ij", lambda_iajb_[mn], "T2", T_iajb_[mn],
                                            "L_ia_mn", L_ia_mn);
            } else {
                rho_vv_df_tpl.execute_bound("Qov", Qov, "Qvv", Qvv,
                                            "T_n", T_n_ij_[mn], "rho_vv", rho_vv_eff,
                                            "L_ia_mn", L_ia_mn);
            }
        }

        // -rho^OO_nm \hat{F}_{mn}^{i a_ii} contribution (Toth Eq. 68b).
        for (int i_mn = 0; i_mn < nlmo_mn; ++i_mn) {
            const int i = lmopair_to_lmos_[mn][i_mn];
            // S(ii,mn) = S(mn,ii)^T. The latter is stored even in semi-direct mode.
            const int ii = i_j_to_ij_[i][i];
            auto& buf_v = L_ia_buffer[thread][i];
            cg::einsum("a <- pa ; p", 1.0, &buf_v, 1.0, S_PNO(mn, ii), L_ia_mn(i_mn, All));
            cg::axpy(-rho_oo_(n, m), F_knia_hat_[mn][i_mn], &buf_v); // Needs to be (n, m) not mn
            if (orbital_response) cg::axpy(-rho_oo_(m, n), F_knia_hat_[mn][i_mn], &buf_v);
        }
    } // end mn
    } // end omp parallel

    /* \textcolor{blue}{\begin{equation}
        l^{a_{ii}}_{i} \mathrel{+}= [S^{a_{ii}}_{a_{km}}S^{a_{km}}_{a_{mn}}\overline{\lambda}^{a_{mn}f_{mn}}_{mn}S^{f_{kn}}_{f_{mn}}]T^{f_{kn}c_{kn}}_{kn}S^{c_{km}}_{c_{kn}}\overline{J}^{ic_{km}}_{km} (Toth Eq. 69)
        \end{equation}}
    */
    /*
        \textcolor{blue}{\begin{equation}
            l^{a_{ii}}_i \mathrel{-}= \frac{1}{2}[S^{a_{ii}}_{a_{mk}}(S^{a_{mk}}_{a_{mn}}\widetilde{\lambda}^{a_{mn}f_{mn}}_{mn}S^{f_{mn}}_{f_{nk}})]u^{f_{nk}c_{nk}}_{nk}S^{c_{nk}}_{c_{mk}}\overline{M}^{ic_{mk}}_{mk} (Toth Eq. 72)
        \end{equation}}
    */
#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // i belongs to the domain of mk and hence mm, but need not belong to mn.
        // Sum over k before projecting the common free index a_mn to a_ii.
        const int mm = i_j_to_ij_[m][m];
        const int npno_mn = n_pno_[mn];

        Tensor<double, 2> L_ia_mn("L_ia_mn_69_72", lmopair_to_lmos_[mm].size(), npno_mn);
        L_ia_mn.zero();
        for (const int k : lmopair_to_lmos_[mn]) {
            const int km = i_j_to_ij_[k][m], kn = i_j_to_ij_[k][n];
            const int mk = ij_to_ji_[km], nk = ij_to_ji_[kn];

            const auto lambda_bar_mn_kn = tensor_gemm<false, false>(lambda_iajb_bar_[mn], S_PNO(mn, kn));
            const auto lambda_T = tensor_gemm<false, false>(
                tensor_gemm<false, false>(lambda_bar_mn_kn, T_iajb_[kn]), S_PNO(kn, km));

            // Contract with the \overline{J} intermediate from Toth Eq. 63.
            auto L_ia_km = tensor_gemm<false, true>(J_kmic_bar_[km], lambda_T); // (i, c) (a, c) -> (i, a)

            // Toth Eq. 72 with the \overline{M} intermediate from Eq. 62.
            const auto lambda_mn_nk = tensor_gemm<false, false>(lambda_iajb_[mn], S_PNO(mn, nk));
            const auto lambda_U = tensor_gemm<false, false>(
                tensor_gemm<false, false>(lambda_mn_nk, Tt_iajb_[nk]), S_PNO(nk, mk));
            const auto M_term = tensor_gemm<false, true>(M_mkic_bar_[mk], lambda_U);
            cg::axpy(-0.5, M_term, &L_ia_km);

            for (size_t i_km = 0; i_km < lmopair_to_lmos_[km].size(); ++i_km) {
                const int i = lmopair_to_lmos_[km][i_km], i_mm = lmopair_to_lmos_dense_[mm][i];
                auto dst_row = L_ia_mn(i_mm, All);
                cg::axpy(1.0, L_ia_km(i_km, All), &dst_row);
            }
        }
        for (const int i : lmopair_to_lmos_[mm]) {
            const int ii = i_j_to_ij_[i][i], i_mm = lmopair_to_lmos_dense_[mm][i];
            auto& buf_v = L_ia_buffer[thread][i];
            if (lmopair_to_lmos_dense_[mn][i] != -1) {
                cg::einsum("a <- pa ; p", 1.0, &buf_v, 1.0, S_PNO(mn, ii), L_ia_mn(i_mm, All));
            } else {
                cg::einsum("a <- ap ; p", 1.0, &buf_v, 1.0, S_PNO(ii, mn), L_ia_mn(i_mm, All));
            }
        }
    } // end mn

    // l_i^{a_ii} -= (S \overline{\lambda}_{in} S) T_kn S \overline{J}_{k a_ii}
    // (Toth Eq. 70; \overline{J} is defined in Toth Eq. 64).
#pragma omp parallel for schedule(dynamic, 1)
    for (int in = 0; in < n_lmo_pairs; ++in) {
        const auto& [i, n] = ij_to_i_j_[in];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        auto& buf_v = L_ia_buffer[thread][i];

        for (const int k : lmopair_to_lmos_[in]) {
            const int kn = i_j_to_ij_[k][n], ki = i_j_to_ij_[k][i];
            auto lambda_bar_T = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(ki, in), lambda_iajb_bar_[in]),
                S_PNO(in, kn));
            lambda_bar_T = tensor_gemm<false, false>(
                tensor_gemm<false, false>(lambda_bar_T, T_iajb_[kn]),
                S_PNO(kn, ki));

            cg::einsum("a <- aec ; ec", 1.0, &buf_v, -1.0, J_kaec_bar_[ki], lambda_bar_T);
        } // end k
    } // end in

    /*
    \textcolor{blue}{\begin{equation}
        l^{a_{ii}}_i \mathrel{+}= \frac{1}{2} \widetilde{\lambda}_{in}^{e_{in}f_{in}} [S^{e_{in}}_{e_{ik}}(S^{c_{nk}}_{c_{ik}}u^{f_{nk}c_{nk}}_{nk}S^{f_{in}}_{f_{nk}})]\overline{M}^{c_{ki}e_{ki}}_{ka_{ii}} (Toth Eq. 71)
    \end{equation}}
    */
#pragma omp parallel for schedule(dynamic, 1)
    for (int in = 0; in < n_lmo_pairs; ++in) {
        const auto& [i, n] = ij_to_i_j_[in];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        auto& buf_v = L_ia_buffer[thread][i];

        for (const int k : lmopair_to_lmos_[in]) {
            const int nk = i_j_to_ij_[n][k], ki = i_j_to_ij_[k][i];
            auto lambda_U = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(ki, in), lambda_iajb_[in]),
                S_PNO(in, nk)); // (e_{ki}, e_{in}) (e_{in}, f_{in}) (f_{in}, f_{nk}) -> (e_{ki}, f_{nk})
            lambda_U = tensor_gemm<false, false>(
                tensor_gemm<false, false>(lambda_U, Tt_iajb_[nk]),
                S_PNO(nk, ki));

            // M_kace_bar_(a, c, e) contracted with lambda_U(e, c) directly (steak sauce)
            cg::einsum("a <- ace ; ec", 1.0, &buf_v, 0.5, M_kace_bar_[ki], lambda_U);
        } // end k
    } // end in

    // Add L_ia_buffers to L_ia
#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        for (const auto& buffer : L_ia_buffer) cg::axpy(1.0, buffer[i], &L_ia[i]);
    } // end int i

    timer_off("DLPNO-CCSD Lambda : Compute L1");
}

void DLPNOCCSD::compute_L_iajb(std::vector<Tensor<double, 2>>& L_iajb, std::vector<Tensor<double, 2>>& Ln_iajb,
                               bool include_singles) {

    // Assemble the ordered-pair Lambda-doubles stationarity residual. Ln_ij
    // holds the nonsymmetric contribution in Toth Eq. 75; the final loop adds
    // Ln_ij + (Ln_ji)^T (Toth Eq. 92). The expensive pair-symmetric contractions below are
    // the grouped contributions in Toth Eqs. 86--91.

    timer_on("DLPNO-CCSD Lambda : Compute L2");

    const int n_lmo_pairs = ij_to_i_j_.size();

    prime_tensor_liveness_tokens(F_vv_double_tilde_);
    prime_tensor_liveness_tokens(beta_);
    prime_tensor_liveness_tokens(rho_vv_);
    prime_tensor_liveness_tokens(L_ieab_bar_);
    prime_tensor_liveness_tokens(K_ijmb_bar_);
    prime_tensor_liveness_tokens(lambda_iajb_bar_);
    prime_tensor_liveness_tokens(gamma_ij_n_);
    prime_tensor_liveness_tokens(delta_ij_n_);
    prime_tensor_liveness_tokens(lambda_ia_);
    prime_tensor_liveness_tokens(lambda_iajb_);
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(L_iajb_);
    prime_tensor_liveness_tokens(Fkc_);

    // Reusable per-thread symbolic ComputeGraph for closed-shell Lambda-doubles DF/Fock/rho^VV
    // contractions (Toth Eqs. 86a, 86b, 90; Jiang Eq. 93).
    struct LambdaPairLadderGraph {
        cg::Graph graph{"ccsd_lambda_pair_ladder_tpl"};
        Tensor<double, 3> Qma{"Qma", 1, 1, 1};
        Tensor<double, 3> Qab{"Qab", 1, 1, 1};
        Tensor<double, 2> T_n{"T_n", 1, 1};
        Tensor<double, 2> lambda_ij{"lambda_ij", 1, 1};
        Tensor<double, 2> alpha_ij{"alpha_ij", 1, 1};
        Tensor<double, 2> F_vv{"F_vv", 1, 1};
        Tensor<double, 2> rho_vv{"rho_vv", 1, 1};
        Tensor<double, 2> L_bare{"L_bare", 1, 1};
        Tensor<double, 2> L_out{"L_out", 1, 1};

        LambdaPairLadderGraph() {
            auto& Qab_t1 = graph.scratch<double, 3>("Qab_t1", 1, 1, 1);
            auto& W_ab = graph.scratch<double, 3>("W_ab", 1, 1, 1);
            auto& Qma_alpha = graph.scratch<double, 3>("Qma_alpha", 1, 1, 1);
            {
                cg::CaptureGuard const guard(graph);
                // \widetilde{B}^{Q}_{ab} = B^{Q}_{ab} - t_{k}^{a} B^{Q}_{kb} (Jiang Eq. 93)
                cg::axpby(1.0, Qab, 0.0, &Qab_t1);
                cg::einsum("Qab <- ka ; Qkb", 1.0, &Qab_t1, -1.0, T_n, Qma);
                // l_ij^{a_ij b_ij} += \widetilde{\lambda}_ij^{e_ij f_ij}
                //     \widetilde{B}^{Q_ij}_{e_ij a_ij}\widetilde{B}^{Q_ij}_{f_ij b_ij} (Toth Eq. 86a).
                cg::einsum("Qaf <- Qea ; ef", 0.0, &W_ab, 1.0, Qab_t1, lambda_ij);
                cg::einsum("ab <- Qaf ; Qfb", 1.0, &L_out, 1.0, W_ab, Qab_t1);
                // l_ij^{a_ij b_ij} += B^{Q_ij}_{k_ij a_ij}B^{Q_ij}_{l_ij b_ij}
                //     alpha_ij^{k_ij l_ij} (Toth Eq. 86b; alpha is Eq. 81).
                cg::einsum("Qal <- Qka ; kl", 0.0, &Qma_alpha, 1.0, Qma, alpha_ij);
                cg::einsum("ab <- Qal ; Qlb", 1.0, &L_out, 1.0, Qma_alpha, Qma);
                // Virtual-Fock and rho^VV contributions (Toth Eq. 90).
                cg::einsum("ab <- ae ; eb", 1.0, &L_out, 1.0, lambda_ij, F_vv);
                cg::einsum("ab <- ea ; eb", 1.0, &L_out, 1.0, F_vv, lambda_ij);
                cg::einsum("ab <- ae ; eb", 1.0, &L_out, -1.0, rho_vv, L_bare);
                cg::einsum("ab <- ae ; be", 1.0, &L_out, -1.0, L_bare, rho_vv);
            }
            graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
            graph.annotate_dims(Qab, {"naux", "npno", "npno"});
            graph.annotate_dims(T_n, {"nlmo", "npno"});
            graph.annotate_dims(lambda_ij, {"npno", "npno"});
            graph.annotate_dims(alpha_ij, {"nlmo", "nlmo"});
            graph.annotate_dims(F_vv, {"npno", "npno"});
            graph.annotate_dims(rho_vv, {"npno", "npno"});
            graph.annotate_dims(L_bare, {"npno", "npno"});
            graph.annotate_dims(L_out, {"npno", "npno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

#pragma omp parallel
    {
        LambdaPairLadderGraph lam_ladder_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij], ii = i_j_to_ij_[i][i];

        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        Ln_iajb[ij] = L_iajb_[ij];

        // Pair-symmetric terms need be formed only for one orientation; their
        // transpose supplies the reverse ordered pair before adding Ln (Toth Eqs. 108--112).
        if (i <= j) {
            L_iajb[ij].zero();
            Tensor<double, 2> alpha_ij("alpha_ijkl", nlmo_ij, nlmo_ij);
            alpha_ij.zero();
            Tensor<double, 2> rho_vv_ij("rho_vv_ij", npno_ij, npno_ij);
            rho_vv_ij.zero();
            std::vector<int> pair_ext_domain;
            const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

            // Use S(ij,kl) and its transpose for all three projections.
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                    const int l = lmopair_to_lmos_[ij][l_ij];
                    const int kl = i_j_to_ij_[k][l];
                    if (kl == -1) continue;
                    Tensor<double, 2> overlap_scratch;
                    const auto& S_ij_kl = pair_overlap(ij, kl, overlap_scratch, S_ij, pair_ext_domain);

                    // alpha_{ij}^{kl} = \lambda_{ij}^{e_ij f_ij}
                    // (S_{e_kl}^{e_ij} T_{kl}^{e_kl f_kl} S_{f_kl}^{f_ij}) (Toth Eq. 81)
                    const auto T_kl_to_ij = tensor_project(S_ij_kl, T_iajb_[kl], false);
                    alpha_ij(k_ij, l_ij) = cg::dot(T_kl_to_ij, lambda_iajb_[ij]);

                    // Projected Lambda-doubles/beta contraction (Toth Eq. 87;
                    // beta is the right-hand intermediate of Jiang Eq. 82).
                    const int i_kl = lmopair_to_lmos_dense_[kl][i], j_kl = lmopair_to_lmos_dense_[kl][j];
                    const auto lambda_kl_to_ij = tensor_project(S_ij_kl, lambda_iajb_[kl], false);
                    cg::axpy(beta_[kl](i_kl, j_kl), lambda_kl_to_ij, &L_iajb[ij]);

                    // rho^VV is defined in Eq. 54 and projected from every overlapping pair (Toth Eq. 90).
                    const auto rho_kl_to_ij = tensor_project(S_ij_kl, rho_vv_[kl], false);
                    cg::axpy(1.0, rho_kl_to_ij, &rho_vv_ij);
                } // end l_ij
            } // end k_ij

            {
                // Necessary three-center integrals
                Tensor<double, 3> qma_buf, qab_buf;
                const auto& Qma = QIA_PNO(ij, qma_buf);
                const auto& Qab = QAB_PNO(ij, qab_buf);

                // Four-index/DF contractions (Toth Eqs. 86a, 86b; Jiang Eq. 93) + virtual-Fock/rho^VV (Toth Eq. 90)
                // via per-thread symbolic LambdaPairLadderGraph.
                lam_ladder_tpl.graph.clear_bindings();
                lam_ladder_tpl.graph.bind_begin();
                lam_ladder_tpl.graph.bind_add("Qma", Qma);
                lam_ladder_tpl.graph.bind_add("Qab", Qab);
                lam_ladder_tpl.graph.bind_add("T_n", T_n_ij_[ij]);
                lam_ladder_tpl.graph.bind_add("lambda_ij", lambda_iajb_[ij]);
                lam_ladder_tpl.graph.bind_add("alpha_ij", alpha_ij);
                lam_ladder_tpl.graph.bind_add("F_vv", F_vv_double_tilde_[ij]);
                lam_ladder_tpl.graph.bind_add("rho_vv", rho_vv_ij);
                lam_ladder_tpl.graph.bind_add("L_bare", L_iajb_[ij]);
                lam_ladder_tpl.graph.bind_add("L_out", L_iajb[ij]);
                lam_ladder_tpl.graph.bind_commit();
                lam_ladder_tpl.graph.execute();
            }
            if (i != j) {
                cg::permute("ba <- ab", 0.0, &L_iajb[ji], 1.0, L_iajb[ij]);
            }
        } // end i <= j

        if (include_singles) {
            // Lambda-singles contribution to the nonsymmetric residual in Toth
            // Eq. 75, using \overline{L} from Eq. 73.
            cg::einsum("ab <- e ; eab", 1.0, &Ln_iajb[ij], 1.0, lambda_ia_[j], L_ieab_bar_[ij]);

            // Lambda-singles/\overline{K} contribution to Toth Eq. 75;
            // \overline{K}_ij^{m b_ij} is defined in Eq. 74.
            Tensor<double, 2> lam_m_mat("lam_m_mat", nlmo_ij, npno_ij);
            for (int m_ij = 0; m_ij < nlmo_ij; ++m_ij) {
                const int m = lmopair_to_lmos_[ij][m_ij];
                const int mm = i_j_to_ij_[m][m];
                auto row = lam_m_mat(m_ij, All);
                cg::einsum("a <- ap ; p", 0.0, &row, 1.0, S_PNO(ij, mm), lambda_ia_[m]);
            }
            cg::gemm<true, false>(-2.0, lam_m_mat, K_ijmb_bar_[ij], 1.0, &Ln_iajb[ij]);
            cg::gemm<true, false>( 1.0, K_ijmb_bar_[ij], lam_m_mat, 1.0, &Ln_iajb[ij]);

            // Lambda-singles/Fock contribution to the nonsymmetric residual in
            // Toth Eq. 75; the explicit 2-P_ab action is applied.
            Tensor<double, 1> lambda_i("lambda_i_ij", npno_ij);
            cg::einsum("a <- ap ; p", 0.0, &lambda_i, 1.0, S_PNO(ij, ii), lambda_ia_[i]);
            cg::einsum("ab <- a ; b", 1.0, &Ln_iajb[ij],  2.0, lambda_i, Fkc_[ji]);
            cg::einsum("ab <- b ; a", 1.0, &Ln_iajb[ij], -1.0, lambda_i, Fkc_[ji]);
        }

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int in = i_j_to_ij_[i][n], jn = i_j_to_ij_[j][n];

            // Barred-Lambda/gamma contraction (Toth Eqs. 88a and 88b).
            const auto L_ij_gamma = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(ij, jn), lambda_iajb_bar_[jn]),
                gamma_ij_n_[ij][n_ij]);
            cg::axpy(-1.0, L_ij_gamma, &Ln_iajb[ij]);

            // Lambda-doubles/delta contribution (Toth Eqs. 89a and 89b);
            // the following additions explicitly apply its 2-P_ab spin adaptation.
            const auto L_ij_delta = tensor_gemm<false, false>(
                tensor_gemm<false, false>(S_PNO(ij, in), lambda_iajb_[in]),
                delta_ij_n_[ij][n_ij]);
            cg::axpy(1.0, L_ij_delta, &Ln_iajb[ij]);
            cg::permute("ba <- ab", 1.0, &Ln_iajb[ij], -0.5, L_ij_delta);
        } // end n_ij

        // Occupied-Fock and rho^OO contributions (Toth Eq. 91; rho^OO is
        // defined in Eq. 53). Both source-pair tensors are projected to ij.
        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int in = i_j_to_ij_[i][n];
            const auto S_ij_in = S_PNO(ij, in);
            const auto lambda_in_to_ij = tensor_project(S_ij_in, lambda_iajb_[in], false);
            cg::axpy(-F_im_double_tilde_(j, n), lambda_in_to_ij, &Ln_iajb[ij]);

            const auto L_in_to_ij = tensor_project(S_ij_in, L_iajb_[in], false);
            cg::axpy(-rho_oo_(j, n), L_in_to_ij, &Ln_iajb[ij]);
        } // end n_ij
    } // end ij
    } // end omp parallel

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const int ji = ij_to_ji_[ij];
        cg::axpy(1.0, Ln_iajb[ij], &L_iajb[ij]);
        cg::permute("ba <- ab", 1.0, &L_iajb[ij], 1.0, Ln_iajb[ji]);
    }

    timer_off("DLPNO-CCSD Lambda : Compute L2");
}

void DLPNOCCSD::reset_lambda_state() {
    lambda_solved_ = false;

    lambda_ia_.clear();
    lambda_iajb_.clear();
    clear_lambda_intermediates();
    Doo_ = Tensor<double, 2>("Doo", 0, 0);
    Dov_.clear();
    Dvv_singles_.clear();
    Dvv_pair_.clear();

    if (has_array_variable("DLPNO-CCSD AO OPDM")) {
        del_array_variable("DLPNO-CCSD AO OPDM");
    }
}

// Triples and properties need the converged amplitudes, not the residual intermediates.
void DLPNOCCSD::clear_lambda_intermediates() {
    lambda_iajb_bar_.clear();
    delta_imae_tilde_.clear();
    F_im_double_tilde_ = Tensor<double, 2>("F_im_double_tilde", 0, 0);
    F_vv_double_tilde_.clear();
    beta_.clear();
    gamma_ij_n_.clear();
    delta_ij_n_.clear();
    rho_oo_ = Tensor<double, 2>("rho_oo", 0, 0);
    rho_vv_.clear();
    F_fcia_hat_.clear();
    F_knia_hat_.clear();
    K_maef_dt_.clear();
    K_eimn_dt_.clear();
    M_kace_bar_.clear();
    M_mkic_bar_.clear();
    J_kmic_bar_.clear();
    J_kaec_bar_.clear();
    L_ieab_bar_.clear();
    K_ijmb_bar_.clear();
}

namespace {
// Explicit Psi4 limits take precedence over the original environment variables.
// The RAM ceiling applies solely to ladders and cannot raise the solver budget.
size_t chi_limit_words(Options& options, const std::string& key, size_t fallback) {
    if (options[key].has_changed()) {
        const int mib = options.get_int(key);
        if (mib < -1) throw PSIEXCEPTION(key + " must be -1 or a nonnegative integer in MiB.");
        return mib == -1 ? fallback : checked_mul_size(mib, 1048576 / sizeof(double));
    }
    const auto name = "PSI4_" + key;
    const char* value = std::getenv(name.c_str());
    if (!value) return fallback;
    const char* end = value + std::strlen(value);
    size_t mib = 0;
    const auto parsed = std::from_chars(value, end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw PSIEXCEPTION(std::string(name) + " must be a nonnegative integer in MiB.");
    return checked_mul_size(mib, 1048576 / sizeof(double));
}

template <size_t Spins>
size_t plan_lambda_chi(Lambda3Intermediates<Spins>& fixed, Options& options, size_t memory, size_t peak, int threads,
                       const std::vector<int>& order, const std::vector<uint8_t>& weak,
                       const std::vector<int>& ranks, const SparseMap& domains,
                       const std::vector<einsums::Tensor<double, 2>>& q_io, int maxiter) {
    const size_t ram = chi_limit_words(options, "DLPNO_CHI_RAM_MIB", std::numeric_limits<size_t>::max());
    size_t disk = chi_limit_words(options, "DLPNO_CHI_DISK_MIB", memory / sizeof(double));
    std::string path;
    if (disk) {
        path = dlpno_etn_scratch_path("dlpno_lambda_chi", PSIF_DLPNO_QIA_TNO, &fixed);
        // Bound automatic scratch to one quarter of free space, at most
        // the job memory by default. An unavailable estimate disables spill.
        std::error_code error;
        const auto directory = std::filesystem::path(path).parent_path();
#ifdef __linux__
        // Automatic spills to tmpfs compete with the solver for RAM. An explicit
        // disk budget still permits a user-managed RAM-backed scratch area.
        struct statfs fs {};
        if (options.get_int("DLPNO_CHI_DISK_MIB") == -1 && !std::getenv("PSI4_DLPNO_CHI_DISK_MIB") &&
            statfs(directory.c_str(), &fs) == 0 && (fs.f_type == TMPFS_MAGIC || fs.f_type == RAMFS_MAGIC))
            disk = 0;
#endif
        const auto space = std::filesystem::space(directory, error);
        disk = error || space.available == static_cast<std::uintmax_t>(-1)
                   ? 0 : std::min<std::uintmax_t>(disk, space.available / (4 * sizeof(double)));
    }
    const size_t words = fixed.plan(memory, peak, order, weak, ranks, domains, threads, ram, disk, q_io, maxiter);
    if (fixed.chi_store) {
        try {
            fixed.open_chi(path);
        } catch (const std::exception& e) {
            // The first sweep has not started. Keep the RAM plan and rebuild
            // the optional disk subset. Later I/O errors must propagate.
            for (auto& block : fixed.blocks)
                if (block) block->chi_rank = 0;
            fixed.chi_store.reset();
            fixed.disk_ladders = fixed.disk_words = 0;
            outfile->Printf("    Rebuilding Lambda ladders after scratch setup failed (%s).\n", e.what());
            return words;
        }
        outfile->Printf("    Triplet domains storing four-virtual chi on disk: %zu (%.6f GiB payload)\n",
                        fixed.disk_ladders, fixed.disk_words * sizeof(double) / 1073741824.0);
    }
    return words;
}

// Several ij residuals contribute to one kl multiplier. Keep the projections
// thread-local and synchronize only the final accumulation via striped target
// locks so updates to distinct targets proceed concurrently.
#ifdef _OPENMP
struct StripedOmpLocks {
    static constexpr size_t kNumLocks = 64;
    std::array<omp_lock_t, kNumLocks> locks;
    StripedOmpLocks() {
        for (auto& lock : locks) omp_init_lock(&lock);
    }
    ~StripedOmpLocks() {
        for (auto& lock : locks) omp_destroy_lock(&lock);
    }
    omp_lock_t* for_ptr(const void* ptr) {
        return &locks[(reinterpret_cast<std::uintptr_t>(ptr) >> 6) % kNumLocks];
    }
};
StripedOmpLocks& adjoint_locks() {
    static StripedOmpLocks pool;
    return pool;
}
#endif
}  // namespace

static void add_adjoint_t(Tensor<double, 2>& target, const Tensor<double, 2>& term, double scale = 1.0) {
    if (term.size() == 0 || target.size() == 0) return;
#ifdef _OPENMP
    omp_lock_t* lock = adjoint_locks().for_ptr(target.data());
    omp_set_lock(lock);
    cg::axpy(scale, term, &target);
    omp_unset_lock(lock);
#else
    cg::axpy(scale, term, &target);
#endif
}

static void add_adjoint_v(Tensor<double, 1>& target, const Tensor<double, 1>& term, double scale) {
    if (term.size() == 0 || target.size() == 0) return;
#ifdef _OPENMP
    omp_lock_t* lock = adjoint_locks().for_ptr(target.data());
    omp_set_lock(lock);
    cg::axpy(scale, term, &target);
    omp_unset_lock(lock);
#else
    cg::axpy(scale, term, &target);
#endif
}

// Several tuples may refer to the same density, including on different workers.
void DLPNOCCSD::add_triplet_density_adjoint(int ijk, const Tensor<double, 1>& seed, SinglesList& drho,
                                             double scale) const {
    add_adjoint_v(drho[triplet_density_[ijk]], seed, scale);
}

// Transpose the spin-summed density once after all Eqs. 98--101 consumers
// (including the other orientation and the occupied Fock pass) have contributed.
void DLPNOCCSD::diagonal_density_adjoint(const SinglesList& drho, SinglesList& alpha, SinglesList* beta) const {
    if (drho.empty()) return;
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = nalpha_ - nbeta_;
    SinglesList raw(drho.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < drho.size(); ++p) {
        const auto& df = diagonal_fock_[p];
        if (df.owner != p || tensor_absmax(drho[p]) == 0.0) continue;
        const auto& metric = *diagonal_fock_[df.metric_owner].metric;
        // Adjoint of the domain projection: W_D^T U_D drho_D.
        if (df.naf.size()) {
            raw[p] = Tensor<double, 1>("drho_raw", df.naf.dim(0));
            cg::einsum("Q <- QP ; P", 0.0, &raw[p], 1.0, df.naf, drho[p]);
        } else {
            raw[p] = drho[p];
        }
        if (raw[p].size() == metric.factor.dim(0)) metric.whiten_1d_inplace(raw[p], true);
    }

    // Folded maps already include W and the diagonal sources. Reduce in domain
    // order so repeated m contributions are deterministic, then apply spin weights.
    SinglesList folded(options_.get_bool("DLPNO_NAF") ? diagonal_sources_.size() : 0);
    if (!folded.empty()) {
        for (size_t p = 0; p < raw.size(); ++p) {
            const auto& df = diagonal_fock_[p];
            if (!raw[p].size() || raw[p].size() == diagonal_fock_[df.metric_owner].metric->factor.dim(0)) continue;
            int previous = -1;
            size_t offset = 0;
            for (const auto& run : df.sources) {
                const int m = run.neighbor;
                if (m == previous) continue;
                previous = m;
                const size_t v = diagonal_sources_[m].Qe.dim(1);
                if (!folded[m].size()) {
                    folded[m] = Tensor<double, 1>("folded dT", v);
                    folded[m].zero();
                }
                for (size_t e = 0; e < v; ++e) folded[m].data()[e] += raw[p].data()[offset+e];
                offset += v;
            }
            raw[p] = Tensor<double, 1>();
        }
    }
    // Gather by m so a single worker owns both spin contributions to dT_m.
#pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < diagonal_sources_.size(); ++m) {
        const auto& src = diagonal_sources_[m];
        if (src.auxiliary.empty()) continue;
        const int v = src.Qe.dim(1);
        Tensor<double, 1> dt("dT_m", v);
        dt.zero();
        if (!folded.empty() && folded[m].size()) dt = std::move(folded[m]);
        Tensor<double, 1> dv;
        for (const auto& [p, row, d, length] : src.domains) {
            if (!raw[p].size()) continue;
            if (!dv.size()) {
                dv = Tensor<double, 1>("dv_m", src.auxiliary.size());
                dv.zero();
            }
            for (int k = 0; k < length; ++k) dv.data()[row + k] += raw[p].data()[d + k];
        }
        if (dv.size()) cg::einsum("e <- Qe ; Q", 1.0, &dt, 1.0, src.Qe, dv);
        if (!beta) einsums::linear_algebra::scale(2.0, &dt);
        if (beta && m < nbocc) add_adjoint_v((*beta)[m], dt);
        std::fill_n(dt.data() + v - nsomo, nsomo, 0.0);
        add_adjoint_v(alpha[m], dt);
    }
}

// Transpose the actual local contractions in Jiang Eqs. 70--102. In a
// truncated space S(ij,kl) S(kl,mn) need not equal S(ij,mn). Reordering
// these projections as in a canonical Lambda factorization changes J^T.
// The ordered-pair Lagrangian is E + Lambda1.R1 + 1/2 sum_ij Lambda2_ij.R2_ij.
// A weak T is a source in R1 and R2, but has no CC doubles equation.
void DLPNOCCSD::schur_cc_adjoint(std::vector<Tensor<double, 1>>& L_ia, std::vector<Tensor<double, 2>>& L_iajb,
                                 bool run_triples,
                                 std::vector<Tensor<double, 1>>* L3_ia_cache,
                                 std::vector<Tensor<double, 2>>* L3_iajb_cache, Lambda3Intermediates<1>* lambda3_ints) {
    timer_on("DLPNO Lambda : L2 source");
    const int npair = ij_to_i_j_.size(), naocc = i_j_to_ij_.size();
    const bool singles = !L_ia.empty();
    std::vector<Tensor<double, 2>> dU(npair), dGamma(npair), dDelta(npair), dTn(npair), dFab(npair);
    Tensor<double, 2> dFkj("dFkj", naocc, naocc);
    dFkj.zero();

    prime_tensor_liveness_tokens(F_vv_double_tilde_);
    prime_tensor_liveness_tokens(beta_);
    prime_tensor_liveness_tokens(gamma_ij_n_);
    prime_tensor_liveness_tokens(delta_ij_n_);
    prime_tensor_liveness_tokens(T_n_ij_);
    prime_tensor_liveness_tokens(T_iajb_);
    prime_tensor_liveness_tokens(Tt_iajb_);
    prime_tensor_liveness_tokens(T_ia_);
    prime_tensor_liveness_tokens(lambda_ia_);
    prime_tensor_liveness_tokens(lambda_iajb_);
    prime_tensor_liveness_tokens(i_Qa_t1_);
    prime_tensor_liveness_tokens(i_Qk_t1_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(Fab_);
    prime_tensor_liveness_tokens(Fkc_);
    prime_tensor_liveness_tokens(Fkc_bar_);
    prime_tensor_liveness_tokens(K_ivvv_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int v = n_pno_[ij];
        cg::axpby(1.0, L_iajb_[ij], 0.0, &L_iajb[ij]);  // Eq. 102, U^T L_large U
        dU[ij] = Tensor<double, 2>("dU", v, v);
        dU[ij].zero();
        dGamma[ij] = Tensor<double, 2>("dGamma", v, v);
        dGamma[ij].zero();
        dDelta[ij] = Tensor<double, 2>("dDelta", v, v);
        dDelta[ij].zero();
        if (!singles) continue;
        dTn[ij] = Tensor<double, 2>("dTn", lmopair_to_lmos_[ij].size(), v);
        dTn[ij].zero();
        dFab[ij] = Tensor<double, 2>("dFab", v, v);
        dFab[ij].zero();
        if (i != j) continue;
        cg::einsum("a <- ea ; e", 0.0, &L_ia[i], 1.0, Fab_[ij], lambda_ia_[i]);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        const int ji = ij_to_ji_[ij], v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
        const auto& lam = lambda_iajb_[ij];
        const auto& T = T_iajb_[ij];
        const auto& F = F_vv_double_tilde_[i <= j ? ij : ji];

        // B and E (Eqs. 77, 80, 82, 85). Keep both ordered orientations
        // of the symmetric terms with weight 1/2, including diagonal pairs.
        Tensor<double, 2> dF = tensor_gemm<false, true>(lam, T, "dF");
        if (singles) cg::axpy(1.0, dF, &dFab[ij]);
        add_adjoint_t(L_iajb[ij], tensor_gemm<true, false>(F, lam));
        Tensor<double, 2> dBeta("dBeta", o, o);
        dBeta.zero();
        std::vector<int> paos;
        const auto S_ij = half_transform_overlap(ij, paos);
        for (int k = 0; k < o; ++k) {
            for (int l = 0; l < o; ++l) {
                const int kl = i_j_to_ij_[lmopair_to_lmos_[ij][k]][lmopair_to_lmos_[ij][l]];
                if (kl < 0) continue;
                Tensor<double, 2> overlap_scratch;
                const auto& S = pair_overlap(ij, kl, overlap_scratch, S_ij, paos);
                const auto lambda_kl = tensor_project(S, lam, true);
                dBeta(k, l) = cg::dot(lambda_kl, T_iajb_[kl]);
                add_adjoint_t(L_iajb[kl], lambda_kl, 0.5 * beta_[ij](k, l));
                const auto dUK = tensor_project(S, dF, true);
                add_adjoint_t(dU[kl], tensor_gemm<false, false>(dUK, K_iajb_[kl]), -1.0);
            }
        }

        // Eqs. 75, 76, 82, 91--93. Qac' = Qac - Tn^T Qmc.
        const int naux = static_cast<int>(naux_pno(ij));
        {
            Tensor<double, 3> qma_buf, qab_buf;
            const auto& Qma = QIA_PNO(ij, qma_buf);
            const auto& Qab = QAB_PNO(ij, qab_buf);
            const int i_ij = lmopair_to_lmos_dense_[ij][i];
            Tensor<double, 2> dT("dT", v, v);
            Tensor<double, 3> Q(Qab);
            cg::einsum("Qab <- ka ; Qkb", 1.0, &Q, -1.0, T_n_ij_[ij], Qma);

            Tensor<double, 3> Q_lam("Q_lam", naux, v, v);
            cg::einsum("Qaf <- Qea ; ef", 0.0, &Q_lam, 1.0, Q, lam);
            cg::einsum("ab <- Qaf ; Qfb", 0.0, &dT, 1.0, Q_lam, Q);

            Tensor<double, 3> Qma_db("Qma_dBeta", naux, v, o);
            cg::einsum("Qal <- Qka ; kl", 0.0, &Qma_db, 1.0, Qma, dBeta);
            cg::einsum("ab <- Qal ; Qlb", 1.0, &dT, 1.0, Qma_db, Qma);

            if (singles) {
                Tensor<double, 2> dQa("dQa", naux, v);
                cg::gemm<false, true>(1.0, i_Qa_t1_[ji], lam, 0.0, &dQa);
                Tensor<double, 2> dQk("dQk", naux, o);
                cg::gemm<false, true>(1.0, i_Qk_t1_[ji], dBeta, 0.0, &dQk);
                cg::gemm<false, true>(-1.0, dQa, T_n_ij_[ij], 1.0, &dQk);
                cg::gemm<true, false>(-1.0, i_Qk_t1_[ij], dQa, 1.0, &dTn[ij]);

                Tensor<double, 3> lam_Q("lam_Q", naux, v, v);
                Tensor<double, 3> lamT_Q("lamT_Q", naux, v, v);
                Tensor<double, 3> dQ("dQ", naux, v, v);
                cg::einsum("Qeb <- ef ; Qfb", 0.0, &lam_Q, 1.0, lam, Q);
                cg::einsum("Qea <- Qeb ; ab", 0.0, &dQ, 1.0, lam_Q, T);
                cg::einsum("Qeb <- fe ; Qfb", 0.0, &lamT_Q, 1.0, lam, Q);
                cg::einsum("Qea <- Qeb ; ba", 1.0, &dQ, 1.0, lamT_Q, T);
                cg::einsum("ke <- Qka ; Qea", 1.0, &dTn[ij], -0.5, Qma, dQ);

                auto dst_row = dTn[ij](i_ij, All);
                cg::einsum("a <- Qk ; Qka", 1.0, &dst_row, 1.0, dQk, Qma);
                cg::einsum("a <- Qb ; Qba", 1.0, &dst_row, 1.0, dQa, Qab);
            }
            add_adjoint_t(L_iajb[ij], dT, 0.5);
        }

        // C and D (Eqs. 78--79). The permutation in Rn_ij + Rn_ji^T
        // cancels the ordered-pair factor for these nonsymmetric terms.
        Tensor<double, 2> dC("dC", v, v);
        cg::permute("ba <- ab", 0.0, &dC, 1.0, lam);
        cg::axpy(0.5, lam, &dC);
        for (int k_ij = 0; k_ij < o; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            const int ki = i_j_to_ij_[k][i], ik = ij_to_ji_[ki];
            const int kj = i_j_to_ij_[k][j], jk = ij_to_ji_[kj];
            const auto S = S_PNO(kj, ij);
            const auto& G = gamma_ij_n_[ij][k_ij];
            const auto& D = delta_ij_n_[ij][k_ij];

            add_adjoint_t(L_iajb[kj],
                          tensor_gemm<false, false>(tensor_gemm<false, true>(S, dC), G), -1.0);
            add_adjoint_t(dU[jk],
                          tensor_gemm<false, false>(tensor_gemm<false, true>(S, lam), D), 0.5);
            const auto dG = tensor_gemm<false, false>(tensor_gemm<false, true>(dC, S), T_iajb_[kj]);
            const auto dD = tensor_gemm<false, false>(tensor_gemm<false, true>(lam, S), Tt_iajb_[jk]);
            add_adjoint_t(dGamma[ki],
                          tensor_gemm<false, false>(tensor_gemm<false, false>(S_PNO(ki, ij), dG),
                                                    S_PNO(kj, ki)),
                          -1.0);
            add_adjoint_t(dDelta[ik],
                          tensor_gemm<false, false>(tensor_gemm<false, false>(S_PNO(ik, ij), dD),
                                                    S_PNO(jk, ik)),
                          0.5);
        }

        // G (Eq. 81) also visits ik when kj has no pair domain.
        for (const int k : lmopair_to_lmos_[i_j_to_ij_[i][i]]) {
            const int ik = i_j_to_ij_[i][k];
            const auto S = S_PNO(ij, ik);
            const auto dT_ik = tensor_project(S, lam, true);
            add_adjoint_t(L_iajb[ik], dT_ik, -F_im_double_tilde_(k, j));
            const double value = cg::dot(dT_ik, T_iajb_[ik]);
#pragma omp atomic update
            dFkj(k, j) -= value;
        }
    }

    timer_off("DLPNO Lambda : L2 source");
    timer_on("DLPNO Lambda : L1 source");
    // Eqs. 87--88 share the contraction in Eq. 86. Combine them before
    // differentiation: F_ai - sum_l t_l (F''_li - F'_li)
    // = Fbar_ai + Fbar_ab t_i - sum_l t_l F''_li.
    prime_tensor_liveness_tokens(dGamma);
    prime_tensor_liveness_tokens(dDelta);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij], ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
        const int v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
        Tensor<double, 1> dF_ic;
        if (singles) {
            Tensor<double, 1> lambda_j("lambda_j_ij", v);
            cg::einsum("a <- ap ; p", 0.0, &lambda_j, 1.0, S_PNO(ij, jj), lambda_ia_[j]);
            dF_ic = Tensor<double, 1>("dF_ic", v);
            cg::einsum("c <- ac ; a", 0.0, &dF_ic, 1.0, Tt_iajb_[ji], lambda_j);
            Tensor<double, 1> t_i_jj("t_i_jj", n_pno_[jj]);
            cg::einsum("a <- ap ; p", 0.0, &t_i_jj, 1.0, S_PNO(jj, ii), T_ia_[i]);
            dFkj(i, j) -= cg::dot(lambda_ia_[j], t_i_jj);

            // Eq. 88, (ic|da) Lambda_j^a. Eq. 90, U_ji F_ic.
            Tensor<double, 2> dU_ij("dU_ij", v, v);
            cg::einsum("ab <- abc ; c", 0.0, &dU_ij, 1.0, K_ivvv_[ij], lambda_j);
            add_adjoint_t(dU[ij], dU_ij);

            Tensor<double, 2> dU_ji("dU_ji", v, v);
            cg::einsum("ab <- a ; b", 0.0, &dU_ji, 1.0, lambda_j, Fkc_[ij]);
            add_adjoint_t(dU[ji], dU_ji);

            // Eq. 89. Project Lambda_n directly into ij before contracting.
            Tensor<double, 2> lambda_n("lambda_n", o, v);
            for (int m = 0; m < o; ++m) {
                const int n = lmopair_to_lmos_[ij][m];
                const int nn = i_j_to_ij_[n][n];
                auto row = lambda_n(m, All);
                cg::einsum("a <- ap ; p", 0.0, &row, 1.0, S_PNO(ij, nn), lambda_ia_[n]);
            }
            Tensor<double, 2> K_injc(K_mibj_[ij]);
            const auto T_K = tensor_gemm<false, false>(T_n_ij_[ij], K_iajb_[ij]);
            cg::axpy(1.0, T_K, &K_injc);
            add_adjoint_t(dU[ij], tensor_gemm<true, false>(lambda_n, K_injc), -1.0);
            const auto lam_U_K = tensor_gemm<false, true>(
                tensor_gemm<false, false>(lambda_n, Tt_iajb_[ij]), K_iajb_[ij]);
            cg::axpy(-1.0, lam_U_K, &dTn[ij]);

            // Eqs. 83a,b and 84a,b share (ib|ac) in the ij frame.
            const auto J_dG = tensor_gemm<false, true>(J_ijmb_[ij], dGamma[ij]);
            cg::axpy(-1.0, J_dG, &dTn[ij]);
            Tensor<double, 2> M(K_mibj_[ji]);
            cg::scale(2.0, &M);
            cg::axpy(-1.0, J_ijmb_[ji], &M);
            const auto M_dD = tensor_gemm<false, true>(M, dDelta[ji]);
            cg::axpy(-1.0, M_dD, &dTn[ij]);

            Tensor<double, 2> dK(dGamma[ij]);
            cg::axpy(-1.0, dDelta[ji], &dK);
            const int j_ij = lmopair_to_lmos_dense_[ij][j];
            auto dst_row = dTn[ij](j_ij, All);
            cg::einsum("a <- abc ; bc", 1.0, &dst_row, 1.0, K_ivvv_[ij], dK);
            cg::einsum("c <- abc ; ba", 1.0, &dst_row, 2.0, K_ivvv_[ij], dDelta[ji]);
        }

        for (int m = 0; m < o; ++m) {
            const int l = lmopair_to_lmos_[ij][m];
            const int il = i_j_to_ij_[i][l], li = ij_to_ji_[il], lj = i_j_to_ij_[l][j], jl = ij_to_ji_[lj];
            const auto S_il = S_PNO(ij, il);
            const auto S_lj = S_PNO(ij, lj);
            // Eqs. 83d, 84d and 86. The intermediate frame il must survive.
            const auto dG = tensor_gemm<false, false>(tensor_gemm<true, false>(S_lj, dGamma[ij]), S_il);
            const auto dD = tensor_gemm<false, false>(tensor_gemm<true, false>(S_lj, dDelta[ji]), S_il);
            add_adjoint_t(L_iajb[lj],
                          tensor_gemm<false, false>(tensor_gemm<false, true>(dG, K_iajb_[il]),
                                                    S_PNO(il, lj)),
                          -0.5);
            add_adjoint_t(dU[jl],
                          tensor_gemm<false, false>(tensor_gemm<false, true>(dD, L_iajb_[li]),
                                                    S_PNO(li, jl)),
                          0.5);
            const auto S = S_PNO(li, lj);
            add_adjoint_t(dU[lj], tensor_project(S, K_iajb_[li], true), dFkj(i, j));
            if (!singles) continue;

            // Eqs. 83c and 84c, t_l in ij and t_j in il.
            auto t_l = T_n_ij_[ij](m, All);
            Tensor<double, 1> t_j("t_j_il", n_pno_[il]);
            cg::einsum("a <- ap ; p", 0.0, &t_j, 1.0, S_PNO(il, jj), T_ia_[j]);
            auto G = tensor_gemm<false, true>(tensor_gemm<false, false>(dGamma[ij], S_il), K_iajb_[il]);
            const auto D = tensor_gemm<false, true>(tensor_gemm<false, false>(dDelta[ji], S_il), L_iajb_[li]);
            cg::axpy(1.0, D, &G);
            {
                auto dst_row = dTn[ij](m, All);
                cg::einsum("a <- ab ; b", 1.0, &dst_row, -1.0, G, t_j);
                Tensor<double, 1> g_tl("g_tl", n_pno_[il]);
                cg::einsum("b <- ab ; a", 0.0, &g_tl, 1.0, G, t_l);
                Tensor<double, 1> dL_j("dL_j", n_pno_[jj]);
                cg::einsum("p <- pb ; b", 0.0, &dL_j, 1.0, S_PNO(jj, il), g_tl);
                add_adjoint_v(L_ia[j], dL_j, -1.0);
            }

            // Eq. 95, F_ic(ij) += S(ij,il) L_il S(il,ll) t_l.
            const int ll = i_j_to_ij_[l][l];
            Tensor<double, 1> dF_il("dF_il", n_pno_[il]);
            Tensor<double, 1> L_dF("L_dF", n_pno_[il]);
            Tensor<double, 1> dL_l("dL_l", n_pno_[ll]);
            cg::einsum("b <- ab ; a", 0.0, &dF_il, 1.0, S_il, dF_ic);
            cg::einsum("a <- ba ; b", 0.0, &L_dF, 1.0, L_iajb_[il], dF_il);
            cg::einsum("p <- pa ; a", 0.0, &dL_l, 1.0, S_PNO(ll, il), L_dF);
            add_adjoint_v(L_ia[l], dL_l);
        }
    }

    timer_off("DLPNO Lambda : L1 source");
    timer_on("DLPNO Lambda : L1/L2 dressing");
    auto drho = singles ? diagonal_density() : SinglesList{};
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        const int o = lmopair_to_lmos_[ij].size(), v = n_pno_[ij];
        // U = 2T - T^T. The final ij + ji^T sum gives the raw Lambda2 residual.
        cg::axpy(2.0, dU[ij], &L_iajb[ij]);
        cg::permute("ba <- ab", 1.0, &L_iajb[ij], -1.0, dU[ij]);
        if (!singles) continue;

        // Fock dressing (Eqs. 94--101).
        auto& dt = dTn[ij];
        if (drho.empty()) cg::axpy(2.0 * dFkj(i, j), J_ijmb_[ij], &dt);
        else add_adjoint_v(drho[diagonal_fock_[ij].owner], diagonal_fock_[i <= j ? ij : ji].Qij, dFkj(i, j));
        cg::axpy(-dFkj(i, j), K_mibj_[ji], &dt);
        Tensor<double, 2> dFkc = tensor_gemm<false, false>(T_n_ij_[ij], dFab[ij], "dFkc");
        cg::scale(-1.0, &dFkc);
        const auto Fbar_dFab = tensor_gemm<false, true>(Fkc_bar_[i <= j ? ij : ji], dFab[ij]);
        cg::axpy(-1.0, Fbar_dFab, &dt);
        if (i == j) {
            cg::einsum("ab <- a ; b", 1.0, &dFab[ij], 1.0, lambda_ia_[i], T_ia_[i]);
            // Fab_ already contains -Tn^T Fbar_kc. Restore that part of Fbar_ab.
            const auto& Fbar_v = Fkc_bar_[ij];
            const auto& Tn_v = T_n_ij_[ij];
            Tensor<double, 1> dT_i("dT_i", v);
            Tensor<double, 1> Tn_lam("Tn_lam", o);
            cg::einsum("m <- ma ; a", 0.0, &Tn_lam, 1.0, Tn_v, lambda_ia_[i]);
            cg::einsum("a <- ma ; m", 0.0, &dT_i, 1.0, Fbar_v, Tn_lam);
            for (int m = 0; m < o; ++m) {
                const int k = lmopair_to_lmos_[ij][m];
                const double f_ki = F_im_double_tilde_(k, i);
                const double df_ki = dFkj(k, i);
                for (int a = 0; a < v; ++a) {
                    dt(m, a) -= f_ki * lambda_ia_[i](a);
                    dFkc(m, a) += df_ki * T_ia_[i](a);
                    dT_i(a) += df_ki * Fbar_v(m, a);
                }
            }
            add_adjoint_v(L_ia[i], dT_i);
        }
        const int naux = static_cast<int>(naux_pno(ij));
        {
            Tensor<double, 3> qma_buf, qab_buf;
            const auto& Qma = QIA_PNO(ij, qma_buf);
            const auto& Qab = QAB_PNO(ij, qab_buf);
            Tensor<double, 1> coulomb("coulomb", naux);
            cg::einsum("Q <- ab ; Qab", 0.0, &coulomb, 1.0, dFab[ij], Qab);
            cg::einsum("Q <- ma ; Qma", 1.0, &coulomb, 1.0, dFkc, Qma);
            if (i == j) {
                cg::einsum("Q <- a ; Qa", 1.0, &coulomb, 1.0, lambda_ia_[i], i_Qa_ij_[ij]);
                Tensor<double, 2> dQ("dQ_diag", naux, v);
                cg::einsum("Qa <- Qba ; b", 0.0, &dQ, 1.0, Qab, lambda_ia_[i]);
                cg::gemm<true, false>(-1.0, i_Qk_ij_[ij], dQ, 1.0, &dt);
            }
            if (drho.empty())
                cg::einsum("ma <- Q ; Qma", 1.0, &dt, 2.0, coulomb, Qma);
            else
                add_adjoint_v(drho[diagonal_fock_[ij].owner], coulomb);
            Tensor<double, 3> tmp_fkc("Qma_dFkc", naux, o, o);
            cg::einsum("Qmn <- Qmb ; nb", 0.0, &tmp_fkc, 1.0, Qma, dFkc);
            cg::einsum("ma <- Qmn ; Qna", 1.0, &dt, -1.0, tmp_fkc, Qma);

            Tensor<double, 3> tmp_fab("Qma_dFab", naux, o, v);
            cg::einsum("Qmb <- Qmc ; bc", 0.0, &tmp_fab, 1.0, Qma, dFab[ij]);
            cg::einsum("ma <- Qmb ; Qba", 1.0, &dt, -1.0, tmp_fab, Qab);
        }
        // Reverse Eq. 70 last, after all contractions into the pair frame.
        for (int m = 0; m < o; ++m) {
            const int n = lmopair_to_lmos_[ij][m];
            const int nn = i_j_to_ij_[n][n];
            Tensor<double, 1> dL_n("dL_n", n_pno_[nn]);
            cg::einsum("p <- ap ; a", 0.0, &dL_n, 1.0, S_PNO(ij, nn), dt(m, All));
            add_adjoint_v(L_ia[n], dL_n);
        }
    }
    if (!drho.empty()) diagonal_density_adjoint(drho, L_ia);
    timer_off("DLPNO Lambda : L1/L2 dressing");
    if (lambda_includes_triples()) {
        // Toth Eq. 75 in ordered pairs. L2:R2 carries 1/2 before the
        // ij,ji symmetrization below. L3 already includes its multiplicity.
        auto& cc = static_cast<DLPNOCCSDT&>(*this);
        if (run_triples) {
            std::vector<Tensor<double, 1>> L_ia_before;
            std::vector<Tensor<double, 2>> L_iajb_before;
            if (L3_ia_cache && L3_iajb_cache) {
                L_ia_before.resize(naocc);
                L_iajb_before.resize(npair);
                for (int i = 0; i < naocc; ++i) L_ia_before[i] = L_ia[i];
                for (int ij = 0; ij < npair; ++ij) L_iajb_before[ij] = L_iajb[ij];
            }
            std::vector<Tensor<double, 2>> L2(npair);
            for (int ij = 0; ij < npair; ++ij) {
                L2[ij] = lambda_iajb_[ij];
                cg::scale(0.5, &L2[ij]);
            }
            cc.Z_ia_ = std::move(L_ia);
            cc.Z_iajb_ = std::move(L_iajb);
            cc.compute_lambda3(lambda_ia_, L2, cc.lambda_iajbkc_, cc.Z_iajbkc_, lambda3_ints);
            L_ia = std::move(cc.Z_ia_);
            L_iajb = std::move(cc.Z_iajb_);
            if (L3_ia_cache && L3_iajb_cache) {
                L3_ia_cache->clear();
                L3_ia_cache->resize(naocc);
                L3_iajb_cache->clear();
                L3_iajb_cache->resize(npair);
                for (int i = 0; i < naocc; ++i) {
                    (*L3_ia_cache)[i] = L_ia[i];
                    cg::axpy(-1.0, L_ia_before[i], &(*L3_ia_cache)[i]);
                }
                for (int ij = 0; ij < npair; ++ij) {
                    (*L3_iajb_cache)[ij] = L_iajb[ij];
                    cg::axpy(-1.0, L_iajb_before[ij], &(*L3_iajb_cache)[ij]);
                }
            }
        } else if (L3_ia_cache && L3_iajb_cache) {
            for (int i = 0; i < naocc; ++i) cg::axpy(1.0, (*L3_ia_cache)[i], &L_ia[i]);
            for (int ij = 0; ij < npair; ++ij) cg::axpy(1.0, (*L3_iajb_cache)[ij], &L_iajb[ij]);
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const int ji = ij_to_ji_[ij];
        if (ij > ji) continue;
        if (ij == ji) {
            Tensor<double, 2> L_copy(L_iajb[ij]);
            cg::permute("ba <- ab", 1.0, &L_iajb[ij], 1.0, L_copy);
        } else {
            cg::permute("ba <- ab", 1.0, &L_iajb[ij], 1.0, L_iajb[ji]);
            cg::permute("ba <- ab", 0.0, &L_iajb[ji], 1.0, L_iajb[ij]);
        }
    }
}

// M is the coupled first-stage PNO-LMP2 solution (strong AND weak).
// T_L = M + U (T_s - U^T M U) U^T on strong pairs, T_L = M on weak pairs.
// Solve A^T Z = -2 dL_CC/dM in the same ordered-pair metric as Lambda2.
void DLPNOCCSD::solve_mp2_adjoint(const std::vector<Tensor<double, 2>>& dL_dT) {
    const int npair = ij_to_i_j_.size();
    std::vector<Tensor<double, 2>> source(npair);
    lambda_iajb_large_.clear();
    lambda_iajb_large_.resize(npair);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& K = K_iajb_large_[ij];
        const auto& U = U_ij_[ij];
        Tensor<double, 2> src("mp2_adj_src", K.dim(0), K.dim(1));
        src.zero();
        if (K.size() > 0) {
            cg::permute("ab <- ab", 0.0, &src,  4.0, K);
            cg::permute("ab <- ba", 1.0, &src, -2.0, K);
        }
        // Subtract the retained energy derivative on every pair. On weak
        // pairs restore the full derivative of the CC Lagrangian w.r.t. T_s.
        Tensor<double, 2> retained(L_iajb_[ij]);
        cg::scale(-2.0, &retained);
        if (i_j_to_ij_weak_[i][j] >= 0) cg::axpy(1.0, dL_dT[ij], &retained);
        const auto proj = tensor_project(U, retained, false);
        cg::axpy(1.0, proj, &src);
        source[ij] = std::move(src);
        lambda_iajb_large_[ij] = Tensor<double, 2>("lambda_iajb_large", K.dim(0), K.dim(1));
        lambda_iajb_large_[ij].zero();
    }
    pno_lmp2_iterations(source);

    // Eliminate the diagonal screened and dipole adjoints by back substitution:
    // D_C Z_C = -2 L_C - A_IC^T Z, D_D Z_D = -2 L_D - A_CD^T Z_C.
    // Contract before applying the transpose. D_C^{-1} and D_D^{-1} have
    // already been applied to the two directions in dress_screened_pair.
    // This includes every path through M without storing distant pair tensors.
    double sc = 0.0, dipole = 0.0;
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        const double weight = i == j ? 0.5 : 1.0;
        // The fixed CC source has no T derivative. Its dipole direction is the
        // direct dipole term plus the part transmitted through SC-LMP2.
        const auto& R = R2_screened_[0][ij];
        if (R.size()) dipole += weight * cg::dot(lambda_iajb_[ij], R);
        if (!R_sc_mp2_[ij].size()) continue;
        sc += weight * cg::dot(lambda_iajb_large_[ij], R_sc_mp2_[ij]);
        dipole += weight * cg::dot(lambda_iajb_large_[ij], dR_sc_mp2_[ij]);
        if (R.size()) {
            const auto L = tensor_project(U_ij_[ij], lambda_iajb_[ij], false);
            const double cc_sc = weight * cg::dot(L, R_sc_mp2_[ij]);
            sc += cc_sc;
            dipole += weight * cg::dot(L, dR_sc_mp2_[ij]) - cc_sc;
        }
    }
    // Scale the right-hand driving terms, holding the energy integrals fixed.
    // Both direct terms are already present in the energy. Do not add them again.
    sc += de_lmp2_eliminated_;
    dipole += de_dipole_ + scalar_variable("DLPNO DIPOLE TO SC-LMP2 ENERGY");
    set_scalar_variable("DLPNO LAMBDA SC-LMP2 RESPONSE", sc);
    set_scalar_variable("DLPNO LAMBDA DIPOLE RESPONSE", dipole);
    outfile->Printf("    Fixed-domain SC-LMP2 source derivative     = %16.9e\n", sc);
    outfile->Printf("    Fixed-domain dipole source derivative      = %16.9e\n", dipole);

    // The completed left doubles are dual to the first-frame amplitude:
    // Z + U Lambda_s U^T on strong pairs, Z alone on weak pairs.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] >= 0) {
            const auto proj = tensor_project(U_ij_[ij], lambda_iajb_[ij], false);
            cg::axpy(1.0, proj, &lambda_iajb_large_[ij]);
        } else {
            lambda_iajb_[ij] = tensor_project(U_ij_[ij], lambda_iajb_large_[ij], true, "lambda_weak");
        }
    }
}

// Matthews, Mol. Phys. (2020), Eq. (31). U3 is affine in Lambda3 at
// fixed Lambda2 and T. Keep the accepted unsymmetrized numerator for
// subiterations and return its change for the current lower-rank step.
template <size_t Rank>
static void accept_lambda3_source(double step, std::vector<Tensor<double, Rank>>& trial,
                                  std::vector<Tensor<double, Rank>>& source) {
    for (size_t p = 0; p < source.size(); ++p) {
        if (!source[p].size()) continue;
        cg::axpby(-step, source[p], step, &trial[p]);
        cg::axpy(1.0, trial[p], &source[p]);
    }
}

void DLPNOCCSD::solve_lambda(bool include_singles) {

    // Solve dL_CCSD/dT = 0 for the left amplitudes after the right-hand CCSD
    // amplitudes have converged. Lambda1 stays zero in the Lambda2-only variant.
    reset_lambda_state();
    const bool triples = lambda_includes_triples();
    if (triples && !include_singles) {
        throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
    }
    // The explicit reverse pass keeps the diagonal and projected singles
    // derivatives separate even when weak-pair feedback is disabled.
    const bool transpose = schur_ || triples || diagonal_singles();

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    estimate_lambda_memory(include_singles, nthreads);
    compute_lambda_intermediates(include_singles);
    const bool bccd_orbital_response = include_singles && brueckner_converged_ && !triples;
    if (bccd_orbital_response) {
        if (transpose) {
            for (auto& d_im : delta_imae_tilde_) d_im.zero();
        }
        add_brueckner_delta_imae();
    }

    outfile->Printf("\n  ==> Lambda DLPNO-CCSD%s <==\n\n", triples ? "T" : "");
    outfile->Printf("    Left amplitudes: %s\n", triples ? "Lambda1 + Lambda2 + Lambda3" : include_singles ? "Lambda1 + Lambda2" : "Lambda2 only");
    outfile->Printf("    Lambda1 equation: %s\n", !include_singles ? "none" : triples ? "CCSDT" : brueckner_converged_ ? "BCCD" : "CCSD");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                            Pseudoenergy    Delta E     Max RMS1   Max RMS2 %s  Time (s)\n", triples ? " Max RMS3 " : "");

    // => Initialize Residuals and Amplitudes <= //

    std::vector<Tensor<double, 1>> L_ia(include_singles ? naocc : 0);
    std::vector<Tensor<double, 2>> Ln_iajb(transpose ? 0 : n_lmo_pairs);
    std::vector<Tensor<double, 2>> L_iajb(n_lmo_pairs);

    // => Initialize Singles and Doubles Residuals and Amplitudes <= //
    lambda_ia_.clear();
    lambda_ia_.resize(naocc);
    lambda_iajb_.clear();
    lambda_iajb_.resize(n_lmo_pairs);
    lambda_iajb_bar_.clear();
    lambda_iajb_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        lambda_ia_[i] = Tensor<double, 1>("lambda_ia", n_pno_[ii]);
        lambda_ia_[i].zero();
        if (include_singles) {
            L_ia[i] = Tensor<double, 1>("L_ia", n_pno_[ii]);
            L_ia[i].zero();
        }
    }

    // Differentiate the T1 T1 term of Jiang Eq. 102 in the large pair frame.
    // Only the energy derivative changes. Keep Eq. 95 in the small CC frame.
    const auto Fia = include_singles ? projected_fock(F_lmo_pao_) : std::vector<Tensor<double, 1>>{};
    std::vector<Tensor<double, 1>> dE_ia;
    if (transpose && include_singles) {
        const auto& X = schur_ ? X_pno_large_ : X_pno_;
        const auto& K = schur_ ? K_iajb_large_ : K_iajb_;
        dE_ia.resize(naocc);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            dE_ia[i] = Fia[i];
            cg::scale(2.0, &dE_ia[i]);
            for (const int j : lmopair_to_lmos_[ii]) {
                const int ij = i_j_to_ij_[i][j], jj = i_j_to_ij_[j][j];
                if (K[ij].size() == 0) continue;
                const auto S_i = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
                const auto S_j = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
                const auto Si = tensor_overlap(X[ij], S_i, X_pno_[ii]);
                const auto Sj = tensor_overlap(X[ij], S_j, X_pno_[jj]);
                Tensor<double, 2> L("L_ij", K[ij].dim(0), K[ij].dim(1));
                cg::permute("ab <- ab", 0.0, &L,  2.0, K[ij]);
                cg::permute("ab <- ba", 1.0, &L, -1.0, K[ij]);
                Tensor<double, 1> Sj_tj("Sj_tj", Sj.dim(0));
                Tensor<double, 1> L_Sj_tj("L_Sj_tj", L.dim(0));
                cg::einsum("b <- bp ; p", 0.0, &Sj_tj, 1.0, Sj, T_ia_[j]);
                cg::einsum("a <- ab ; b", 0.0, &L_Sj_tj, 1.0, L, Sj_tj);
                cg::einsum("p <- ap ; a", 1.0, &dE_ia[i], 2.0, Si, L_Sj_tj);
            }
        }
    }

    // => Initialize Doubles Residuals and Amplitudes <= //

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        lambda_iajb_[ij] = Tensor<double, 2>("lambda_iajb", n_pno_[ij], n_pno_[ij]);
        lambda_iajb_[ij].zero();
        if (!transpose) {
            lambda_iajb_bar_[ij] = Tensor<double, 2>("lambda_iajb_bar", n_pno_[ij], n_pno_[ij]);
            lambda_iajb_bar_[ij].zero();
        }
        L_iajb[ij] = Tensor<double, 2>("L_iajb", n_pno_[ij], n_pno_[ij]);
        L_iajb[ij].zero();
        if (!transpose) {
            Ln_iajb[ij] = Tensor<double, 2>("Ln_iajb", n_pno_[ij], n_pno_[ij]);
            Ln_iajb[ij].zero();
        }
    }

    // => Thread buffers <= //

    std::vector<std::vector<Tensor<double, 1>>> L_ia_buffer(include_singles && !transpose ? nthreads : 0);
    for (auto& buffer : L_ia_buffer) {
        buffer.resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            buffer[i] = Tensor<double, 1>("L_ia_buf", n_pno_[ii]);
            buffer[i].zero();
        } // end i
    } // end thread

    // The conventional CC blocks follow Toth et al., JCTC 22, 7667 (2026).
    // In the triangular approximation the weak equations are MP2 equations.
    // Keep their multipliers out of J_CC^T Lambda. The weak target of the
    // ordinary CC transpose contraction supplies dE/dT_w + J_sw^T Lambda_s.
    std::vector<Tensor<double, 2>> weak_lambda2;
    std::vector<Tensor<double, 2>*> lambda2(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) lambda2[ij] = &lambda_iajb_[ij];
    // In the transpose solver only Schur CCSD has weak MP2 equations.
    // Register and iterate exactly the same rows, in the full pair index space.
    const bool solve_weak = schur_ && !triples;
    const auto& lambda_pairs = !transpose || solve_weak ? ij_to_i_j_ : ij_to_i_j_strong_;
    if (solve_weak) {
        weak_lambda2.resize(n_lmo_pairs);
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const int ij = i_j_to_ij_[i][j];
            weak_lambda2[ij] = Tensor<double, 2>("weak_lambda2", n_pno_[ij], n_pno_[ij]);
            weak_lambda2[ij].zero();
            lambda2[ij] = &weak_lambda2[ij];
        }
        outfile->Printf("    MP2 transpose response for %zu ordered weak pairs.\n", ij_to_i_j_weak_.size());
    }

    auto* cc = triples ? static_cast<DLPNOCCSDT*>(this) : nullptr;
    std::vector<einsums::Tensor<double, 1>*> lambda3_amps;
    std::vector<const einsums::Tensor<double, 1>*> lambda3_res;
    if (cc) cc->initialize_lambda3(lambda3_amps, lambda3_res);
    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    Lambda3Intermediates<1> lambda3_ints;
    if (cc) {
        const size_t words = plan_lambda_chi(lambda3_ints, options_, memory_, cc->lambda_peak_words_, nthreads,
                                             cc->sorted_triplets_, weak_triplets_,
                                             cc->n_tno_, cc->lmotriplet_to_lmos_, cc->q_io_, max_iteration);
        print_memory_line("Retained Lambda triplet intermediates", words);
        set_scalar_variable("DLPNO LAMBDA3 DISK LADDERS", lambda3_ints.disk_ladders);
        outfile->Printf("    Triplet domains retaining four-virtual chi: %zu\n", lambda3_ints.retained_ladders);
    }
    // Restricted DIIS (Matthews, Mol. Phys. 2020, Sec. 2.4). Only the
    // registration lists change. Lambda3 and its residual remain live.
    if (lambda_diis_max_rank_ < 3) {
        lambda3_amps.clear();
        lambda3_res.clear();
    }
    int iteration = 1;
    const double damping = options_.get_double("DLPNO_LAMBDA_DAMPING");
    // Left subiterations after Matthews, Mol. Phys. (2020), Sec. 2.4.
    // Seed the adjoint sources and check all ranks on the same first iterate.
    // Extend Eric Fowler's singles ratio to Lambda only when singles are active.
    const int singles_per_double = include_singles ? lambda1_per_lambda2_ : 1;
    const int n_microiterations = singles_per_double * (triples ? lambda2_per_lambda3_ : 1);
    const bool cache_triples = triples && (n_microiterations > 1 || lambda_dynamic_damping_);
    JacobiSecant triples_history;
    std::vector<JacobiSecant> history(lambda_dynamic_damping_ && !cc ? n_lmo_pairs : 0);
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, l_converged = false;
    bool lambda_disk_diis = false;
    if (cc) lambda_disk_diis = cc->lambda_disk_diis_;

    std::unique_ptr<DIISManager> disk_diis;
    // Use bounded vector chunks for the joint Lambda1, Lambda2, Lambda3 history.
    // Check the adjoint symmetries independently of the right-hand solution.
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_lambda_diis");
    if (lambda_disk_diis && diis.enabled()) {
        disk_diis = std::make_unique<DIISManager>(
            options_.get_int("DIIS_MAX_VECS"), "LCCSD DIIS", DIISManager::RemovalPolicy::LargestError,
            DIISManager::StoragePolicy::OnDisk);
    }
    if (include_singles) {
        for (int i = 0; i < naocc; ++i) diis.add_pair(lambda_ia_[i], L_ia[i]);
    }
    for (const auto& [i, j] : lambda_pairs) {
        const int ij = i_j_to_ij_[i][j];
        const int ji = ij_to_ji_[ij];
        if (ji < 0)
            diis.add_pair(*lambda2[ij], L_iajb[ij]);
        else if (ij <= ji)
            diis.add_doubles(*lambda2[ij], L_iajb[ij], *lambda2[ji], L_iajb[ji]);
    }
    for (size_t idx = 0; idx < lambda3_amps.size(); ++idx) {
        if (lambda3_amps[idx] && lambda3_res[idx]) diis.add_pair(*lambda3_amps[idx], *lambda3_res[idx]);
    }

    std::vector<Tensor<double, 1>> L3_ia_cache;
    std::vector<Tensor<double, 2>> L3_iajb_cache;

    while (true) {
        // Lambda-CCSDT already checks the full input before the first update.
        const bool verify = e_converged && l_converged;
        if (verify && singles_per_double == 1 && !lambda_dynamic_damping_) break;
        // RMS of residual per single LMO, for assessing convergence
        std::vector<double> L_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> L_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = std::chrono::steady_clock::now();
        bool triples_converged = false;

        for (int miter = verify ? n_microiterations - 1 : 0; miter < n_microiterations; ++miter) {
            const bool update_lambda2 = (miter + 1) % singles_per_double == 0;
            if (transpose) {
                schur_cc_adjoint(L_ia, L_iajb, miter == 0,
                                 cache_triples ? &L3_ia_cache : nullptr,
                                 cache_triples ? &L3_iajb_cache : nullptr, &lambda3_ints);
            } else if (update_lambda2) {
                // Density intermediates entering both residuals (Toth Eqs. 53--54).
                form_goo();
                // Lambda-doubles residual (Toth Eqs. 75 and 86--91).
                compute_L_iajb(L_iajb, Ln_iajb, include_singles);
            }

            // Add A_ww^T Lambda_w. The real symmetric Fock matrix and the two
            // transposed overlaps give the same action as the PNO-LMP2 residual.
            if (update_lambda2 && solve_weak) {
#pragma omp parallel for schedule(dynamic, 1)
                for (int w = 0; w < static_cast<int>(ij_to_i_j_weak_.size()); ++w) {
                    const auto& [i, j] = ij_to_i_j_weak_[w];
                    const int ij = i_j_to_ij_[i][j];
                    for (int a = 0; a < n_pno_[ij]; ++a)
                        for (int b = 0; b < n_pno_[ij]; ++b)
                            L_iajb[ij](a, b) += (*lambda2[ij])(a, b) *
                                (e_pno_[ij](a) + e_pno_[ij](b) - F_lmo_(i, i) - F_lmo_(j, j));
                    for (const int p : {i, j}) {
                        for (const int k : fock_neighbors_[p]) {
                            const int m = p == i ? k : i, n = p == j ? k : j;
                            if (i_j_to_ij_weak_[m][n] == -1) continue;
                            const int mn = i_j_to_ij_[m][n];
                            const auto proj = tensor_project(S_PNO(ij, mn), *lambda2[mn], false);
                            cg::axpy(-F_lmo_(p, k), proj, &L_iajb[ij]);
                        }
                    }
                }
            }

            if (triples) {
                if (miter == 0) {
                    // All three residuals must refer to the same pre-DIIS iterate.
                    double rms1 = 0.0, rms2 = 0.0;
                    const double rms3 = cc->update_lambda3(0.0);
                    e_curr = singles_fock_energy(lambda_ia_, Fia);
                    for (int i = 0; i < naocc; ++i) {
                        if (L_ia[i].size() > 0) cg::axpy(1.0, dE_ia[i], &L_ia[i]);
                        const double rms = tensor_rms(L_ia[i]);
                        if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite Lambda1 residual.");
                        rms1 = std::max(rms1, rms);
                    }
                    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                        const auto [i, j] = ij_to_i_j_[ij];
                        if (i_j_to_ij_strong_[i][j] == -1) L_iajb[ij].zero();
                        const double rms = tensor_rms(L_iajb[ij]);
                        if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite Lambda2 residual.");
                        rms2 = std::max(rms2, rms);
                        e_curr += 0.5 * cg::dot(K_iajb_[ij], *lambda2[ij]);
                    }
                    if (!std::isfinite(e_curr + rms3)) throw PSIEXCEPTION("Nonfinite CCSDT Lambda iteration.");
                    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;
                    outfile->Printf("  @Lambda-CCSDT %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8.2f\n",
                                    iteration, e_curr, e_curr - e_prev, rms1, rms2, rms3, elapsed.count());
                    if (std::max({rms1, rms2, rms3}) < options_.get_double("R_CONVERGENCE") &&
                        std::abs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE")) {
                        set_scalar_variable("DLPNO LAMBDA1 MAX RMS", rms1);
                        set_scalar_variable("DLPNO LAMBDA2 MAX RMS", rms2);
                        set_scalar_variable("DLPNO LAMBDA3 MAX RMS", rms3);
                        set_scalar_variable("DLPNO CCSDT LAMBDA PSEUDOENERGY", e_curr);
                        cc->Z_ia_.clear();
                        cc->Z_iajb_.clear();
                        cc->Z_iajbkc_.clear();
                        cc->Z3_packed_.clear();
                        cc->dT_n_ijk_.clear();
                        cc->rho_dbck_cont_lambda_.clear();
                        triples_converged = true;
                        break;
                    }
                    if (iteration > max_iteration) throw PSIEXCEPTION("Maximum DLPNO-CCSDT Lambda iterations exceeded.");
                    if (!lambda_dynamic_damping_) {
                        cc->update_lambda3(1.0 - damping);
                    } else {
                        // Matthews (2020), Eqs. (15)-(16), (20)-(26), (31). Keep
                        // Lambda2 V T3 in U3, and reverse only the Delta Lambda3 seed.
                        const double input = partial_energy(L3_ia_cache, L3_iajb_cache, Fia, true);
                        decltype(cc->lambda_iajbkc_) increment(cc->lambda_iajbkc_.size());
                        cc->update_lambda3(1.0, &increment);
                        cc->Z_ia_ = L3_ia_cache;
                        cc->Z_iajb_ = L3_iajb_cache;
                        cc->compute_R_iajbkc(cc->Z_iajbkc_, {}, &increment);
                        const double output = partial_energy(cc->Z_ia_, cc->Z_iajb_, Fia, true);
                        const double step = 1.0 - std::max(damping, triples_history.damping(input, output));
                        for (size_t ijk = 0; ijk < increment.size(); ++ijk) {
                            if (increment[ijk].size()) cg::axpy(step, increment[ijk], &cc->lambda_iajbkc_[ijk]);
                            cc->Z_iajbkc_[ijk] = Tensor<double, 3>();
                        }
                        accept_lambda3_source(step, cc->Z_ia_, L3_ia_cache);
                        accept_lambda3_source(step, cc->Z_iajb_, L3_iajb_cache);
                        for (int i = 0; i < naocc; ++i)
                            if (L_ia[i].size()) cg::axpy(1.0, cc->Z_ia_[i], &L_ia[i]);
                        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                            const auto [i, j] = ij_to_i_j_[ij];
                            if (i_j_to_ij_strong_[i][j] < 0) continue;
                            cg::axpy(1.0, cc->Z_iajb_[ij], &L_iajb[ij]);
                            cg::permute("ba <- ab", 1.0, &L_iajb[ij], 1.0, cc->Z_iajb_[ij_to_ji_[ij]]);
                        }
                        cc->Z_ia_.clear();
                        cc->Z_iajb_.clear();
                    }
                } else {
                    for (int i = 0; i < naocc; ++i) {
                        if (L_ia[i].size() > 0) cg::axpy(1.0, dE_ia[i], &L_ia[i]);
                    }
                    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                        const auto [i, j] = ij_to_i_j_[ij];
                        if (i_j_to_ij_strong_[i][j] == -1) L_iajb[ij].zero();
                    }
                }
            }
            if (update_lambda2) {
                // Track the largest pair RMS as the Lambda2 convergence metric.
#pragma omp parallel for schedule(dynamic, 1)
                for (int row = 0; row < static_cast<int>(lambda_pairs.size()); ++row) {
                    const auto& [i, j] = lambda_pairs[row];
                    const int ij = i_j_to_ij_[i][j];
                    L_iajb_rms[ij] = tensor_rms(L_iajb[ij]);
                }

                // Jacobi update of Lambda2 with the diagonal semicanonical PNO
                // denominator; damping is applied before DIIS extrapolation.
#pragma omp parallel for schedule(dynamic, 1)
                for (int row = 0; row < static_cast<int>(lambda_pairs.size()); ++row) {
                    if (verify) continue;
                    const auto& [i, j] = lambda_pairs[row];
                    const int ij = i_j_to_ij_[i][j];

                    // Matthews (2020), Sec. 2.3, using the pair pseudoenergy for Lambda-CCSD.
                    double pair_damping = damping;
                    if (!cc && lambda_dynamic_damping_)
                        pair_damping = std::max(damping, history[ij].pair(*lambda2[ij], L_iajb[ij], K_iajb_[ij],
                            e_pno_[ij], e_pno_[ij], F_lmo_(i, i) + F_lmo_(j, j)));
                    for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                        for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                            const double D = e_pno_[ij](a_ij) + e_pno_[ij](b_ij) - F_lmo_(i, i) - F_lmo_(j, j);
                            if (std::abs(D) > 1.0e-14) {
                                (*lambda2[ij])(a_ij, b_ij) -= (1.0 - pair_damping) * L_iajb[ij](a_ij, b_ij) / D;
                            }
                        }
                    }
                }
            }

            if (include_singles) {
                if (!transpose) {
                    // Lambda2 has changed, so rebuild Eqs. 53--54 before Lambda1.
                    form_goo();
                    // Lambda-singles residual (Toth Eqs. 58 and 67--72).
                    compute_L_ia(L_ia, L_ia_buffer);
                } else if (bccd_orbital_response) {
                    form_goo();
                    add_brueckner_schur_L_ia(L_ia);
                }

                // Track the largest occupied-domain RMS as the Lambda1 metric.
#pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < naocc; ++i) {
                    if (transpose && !triples && L_ia[i].size() > 0) {
                        cg::axpy(1.0, dE_ia[i], &L_ia[i]);
                    }
                    L_ia_rms[i] = tensor_rms(L_ia[i]);
                }

                if (verify) break;
                // Jacobi update of Lambda1 with its diagonal PNO denominator.
#pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < naocc; ++i) {
                    const int ii = i_j_to_ij_[i][i];

                    for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                        const double D = e_pno_[ii](a_ii) - F_lmo_(i, i);
                        if (std::abs(D) > 1.0e-14) {
                            lambda_ia_[i](a_ii) -= (1.0 - damping) * L_ia[i](a_ii) / D;
                        }
                    }
                }
            }
        }
        if (triples_converged) break;
        if (verify) {
            const double residual = std::max(*std::max_element(L_ia_rms.begin(), L_ia_rms.end()),
                                             *std::max_element(L_iajb_rms.begin(), L_iajb_rms.end()));
            outfile->Printf("    Lambda-CCSD final-state maximum RMS = %.3e\n", residual);
            if (residual < options_.get_double("R_CONVERGENCE")) break;
            if (iteration > max_iteration) throw PSIEXCEPTION("Maximum DLPNO-CCSD Lambda iterations exceeded.");
            l_converged = false;
            continue;
        }

        // Pulay DIIS: in-core ComputeGraph DIIS when memory permits, chunked OnDisk DIIS fallback otherwise.
        if (disk_diis)
            ccsdt_diis_step(diis, disk_diis, iteration);
        else
            diis.step();
        if (triples) {
            ++iteration;
            e_prev = e_curr;
            continue;
        }

        // Rebuild the spin-adapted Lambda2 combination (Toth Eq. 55) and use
        // its conventional pseudoenergy as an inexpensive iteration diagnostic;
        // this value is not reported as a physical correlation energy.
        e_curr = include_singles ? singles_fock_energy(lambda_ia_, Fia) : 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            if (!transpose) {
                cg::permute("ab <- ab", 0.0, &lambda_iajb_bar_[ij], 0.5, lambda_iajb_[ij]);
                cg::permute("ab <- ba", 1.0, &lambda_iajb_bar_[ij], 1.0, lambda_iajb_[ij]);
            }

            e_curr += 0.5 * cg::dot(K_iajb_[ij], *lambda2[ij]);
        }

        const double l_curr1 = *max_element(L_ia_rms.begin(), L_ia_rms.end());
        const double l_curr2 = *max_element(L_iajb_rms.begin(), L_iajb_rms.end());

        l_converged = (fabs(l_curr1) < options_.get_double("R_CONVERGENCE"));
        l_converged &= (fabs(l_curr2) < options_.get_double("R_CONVERGENCE"));
        e_converged = (fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE"));

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @Lambda-CCSD iter %3d: %16.12f %10.3e %10.3e %10.3e %8.2f\n",
                        iteration, e_curr, e_curr - e_prev, l_curr1, l_curr2, elapsed.count());

        iteration++;

        if (iteration > max_iteration && !(e_converged && l_converged)) {
            throw PSIEXCEPTION("Maximum DLPNO-CCSD Lambda iterations exceeded.");
        }

        // For next iteration
        e_prev = e_curr;
    } // end iter

    // Contract the two source directions with the projected weak adjoint.
    // The 1/2 in the ordered-pair Lagrangian cancels the ij,ji multiplicity.
    // These are response diagnostics only, with strong MP2 and PNO tails fixed.
    if (schur_ && !triples) {
        double sc_response = 0.0, dipole_response = 0.0;
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const int ij = i_j_to_ij_[i][j];
            if (R_sc_mp2_[ij].size() == 0) continue;
            const auto Z = tensor_project(U_ij_[ij], *lambda2[ij], false);
            sc_response += cg::dot(Z, R_sc_mp2_[ij]);
            dipole_response += cg::dot(Z, dR_sc_mp2_[ij]);
        }
        set_scalar_variable("DLPNO WEAK LAMBDA SC-LMP2 RESPONSE", sc_response);
        set_scalar_variable("DLPNO WEAK LAMBDA DIPOLE RESPONSE", dipole_response);
        outfile->Printf("    Weak Lambda response to the SC-LMP2 source = %16.9e\n", sc_response);
        outfile->Printf("    Weak Lambda response through dipole pairs  = %16.9e\n", dipole_response);
        // Re-evaluate the weak CC source at the final extrapolate, without
        // A_ww^T Lambda_w. Release the CC intermediates before MP2 DIIS.
        diis.reset();
        if (disk_diis) disk_diis->reset_subspace();
        schur_cc_adjoint(L_ia, L_iajb);
        clear_lambda_intermediates();
        solve_mp2_adjoint(L_iajb);
        R_sc_mp2_.clear();
        dR_sc_mp2_.clear();
    }
    if (!schur_ || triples) clear_lambda_intermediates();
    lambda_solved_ = true;
}


// Spatial ROHF analogue of schur_cc_adjoint. Reverse Jiang's projections
// in their original order, including S(ij,kl) in the particle and hole
// ladders. The ordered-pair metric is 1 for AB and 1/4 for AA and BB.
// BA is the transpose of AB on the reversed occupied pair.
static void add_spin_adjoint_t(std::array<std::vector<Tensor<double, 2>>, 3>& L, int ij, int ji,
                               SpinCase s, SpinCase t, const Tensor<double, 2>& term, double scale = 1.0) {
    if (term.size() == 0) return;
    const int ds = static_cast<int>(to_double_spin(s, t));
    if (s <= t) {
        add_adjoint_t(L[ds][ij], term, scale);
    } else {
        Tensor<double, 2> term_T("term_T", term.dim(1), term.dim(0));
        cg::permute("ba <- ab", 0.0, &term_T, 1.0, term);
        add_adjoint_t(L[ds][ji], term_T, scale);
    }
}

void RO_DLPNOCCSD::solve_lambda(bool include_singles) {
    constexpr auto alpha = SpinCase::Alpha, beta = SpinCase::Beta;
    constexpr std::array spins = {alpha, beta};
    constexpr std::array pairs = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc(), nsomo = naocc - nbocc;
    const int npair = ij_to_i_j_.size();
    const std::array<const Tensor<double, 2>*, 2> F_lmo = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "RO F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "RO F_lmo_pao_b")};
    const bool triples = lambda_includes_triples();
    if (triples && !include_singles) {
        throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
    }
    lambda_solved_ = false;
    for (auto& v : lambda_ia_spin_) v.clear();
    for (auto& v : lambda_iajb_large_spin_) v.clear();
    outfile->Printf("\n  ==> RO-DLPNO-CCSD%s Lambda (%s) <==\n\n", triples ? "T" : "", triples ? "singles, doubles and triples" : include_singles ? "singles and doubles" : "doubles");

    // Toth, Jiang and Schaefer (2026), doi:10.1021/acs.jctc.6c00758.
    // Differentiate E + Lambda1.R1 + sum_st w_st Lambda2(st):R2(st)
    // with the spin blocks and local projectors of the RO right equations.
    // Refresh all right intermediates at the final DIIS extrapolate.
    form_projected_singles();
    t1_ints_spin();
    std::array<Tensor<double, 2>, 2> Fki_bar;
    std::array<std::vector<Tensor<double, 2>>, 2> Fkc_bar;
    t1_fock_spin(F_lmo_pao, &Fki_bar, &Fkc_bar);
    const auto beta_ijkl = compute_beta();
    const auto gamma = compute_gamma();
    auto delta_pair = compute_delta();
    auto& delta = delta_pair[0];
    auto& delta_bar = delta_pair[1];
    const auto Fki = compute_Fki_double_tilde();

    prime_tensor_liveness_tokens(T_ia_spin_);
    prime_tensor_liveness_tokens(T_n_ij_spin_);
    prime_tensor_liveness_tokens(T_iajb_spin_);
    prime_tensor_liveness_tokens(i_Qa_t1_spin_);
    prime_tensor_liveness_tokens(i_Qk_t1_spin_);
    prime_tensor_liveness_tokens(i_Qa_ij_);
    prime_tensor_liveness_tokens(i_Qk_ij_);
    prime_tensor_liveness_tokens(Fkc_tilde_spin_);
    prime_tensor_liveness_tokens(Fab_tilde_spin_);
    prime_tensor_liveness_tokens(K_ivvv_);

    std::array<Tensor<double, 2>, 2> dFki;
    std::array<std::vector<Tensor<double, 2>>, 2> Fab;
    std::array<std::vector<Tensor<double, 1>>, 2> dE_ia;
    std::array<std::vector<Tensor<double, 1>>, 2> L_ia;
    std::array<std::array<std::vector<Tensor<double, 2>>, 2>, 2> dGamma, dDelta;
    std::array<std::vector<Tensor<double, 2>>, 3> L_iajb;
    std::array<std::vector<Tensor<double, 2>>, 3> dE_iajb;

    std::array<std::vector<Tensor<double, 1>>, 2> Fia;
    for (const auto s : spins) {
        const int is = static_cast<int>(s);
        dFki[is] = Tensor<double, 2>("RO dFki", naocc, naocc);
        dFki[is].zero();
        Fab[is].resize(npair);
        for (const auto t : spins) {
            const int it = static_cast<int>(t);
            dGamma[is][it].resize(npair);
            dDelta[is][it].resize(npair);
            for (int ij = 0; ij < npair; ++ij) {
                if (delta[is][it][ij].size() > 0) {
                    cg::axpy(1.0, delta_bar[is][it][ij], &delta[is][it][ij]);
                }
                dGamma[is][it][ij] = Tensor<double, 2>("RO dGamma", n_pno_[ij], n_pno_[ij]);
                dGamma[is][it][ij].zero();
                dDelta[is][it][ij] = Tensor<double, 2>("RO dDelta", n_pno_[ij], n_pno_[ij]);
                dDelta[is][it][ij].zero();
            }
        }
        dE_ia[is] = projected_fock(F_lmo_pao[is]);
        if (triples && lambda_dynamic_damping_) Fia[is] = dE_ia[is];
        L_ia[is].resize(naocc);
        lambda_ia_spin_[is].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            L_ia[is][i] = Tensor<double, 1>("RO L_ia", n_pno_[ii]);
            L_ia[is][i].zero();
            lambda_ia_spin_[is][i] = Tensor<double, 1>("RO lambda_ia", n_pno_[ii]);
            lambda_ia_spin_[is][i].zero();
        }
    }
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) delta_bar[s][t].clear();
    for (const auto st : pairs) {
        const int ds = static_cast<int>(st);
        const auto [s, t] = get_spin_pair(st);
        dE_iajb[ds].resize(npair);
        L_iajb[ds].resize(npair);
        lambda_iajb_spin_[ds].clear();
        lambda_iajb_spin_[ds].resize(npair);
        for (int ij = 0; ij < npair; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            L_iajb[ds][ij] = Tensor<double, 2>("RO L_iajb", n_pno_[ij], n_pno_[ij]);
            L_iajb[ds][ij].zero();
            lambda_iajb_spin_[ds][ij] = Tensor<double, 2>("RO lambda_iajb", n_pno_[ij], n_pno_[ij]);
            lambda_iajb_spin_[ds][ij].zero();
            if ((s == beta && i >= nbocc) || (t == beta && j >= nbocc) || (s == t && i == j)) continue;
            // Jiang Eq. 102. Differentiate the energy in its own PNO frame.
            const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
            const int is = static_cast<int>(s), it = static_cast<int>(t);
            const auto& K_raw = (schur_ ? K_iajb_large_ : K_iajb_)[ij];
            Tensor<double, 2> K("RO K_energy", K_raw.dim(0), K_raw.dim(1));
            K.zero();
            if (K_raw.size() > 0) {
                cg::permute("ab <- ab", 0.0, &K, 1.0, K_raw);
                if (s == t) cg::permute("ab <- ba", 1.0, &K, -1.0, K_raw);
            }
            const int nrow_k = static_cast<int>(K.dim(0));
            const int external = nrow_k - nsomo;
            for (int a = external; a < nrow_k; ++a) {
                if (s == alpha) {
                    for (int b = 0; b < nrow_k; ++b) K(a, b) = 0.0;
                }
                if (t == alpha) {
                    for (int b = 0; b < nrow_k; ++b) K(b, a) = 0.0;
                }
            }
            dE_iajb[ds][ij] = schur_ ? tensor_project(U_ij_[ij], K, true, "RO dE_iajb") : K;
            if (!include_singles || K.size() == 0) continue;
            Tensor<double, 2> Si, Sj;
            if (schur_) {
                const auto S_i = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
                const auto S_j = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
                Si = tensor_overlap(X_pno_large_[ij], S_i, X_pno_[ii]);
                Sj = tensor_overlap(X_pno_large_[ij], S_j, X_pno_[jj]);
            } else {
                Si = spin_pno_overlap(ij, ii, s);
                Sj = spin_pno_overlap(ij, jj, t);
            }
            const auto K_ii_jj = tensor_gemm<false, false>(tensor_gemm<true, false>(Si, K), Sj);
            const double w = (s == t) ? 0.5 : 1.0;
            cg::einsum("a <- ab ; b", 1.0, &dE_ia[is][i], w, K_ii_jj, T_ia_spin_[it][j]);
            cg::einsum("b <- ab ; a", 1.0, &dE_ia[it][j], w, K_ii_jj, T_ia_spin_[is][i]);
        }
    }

    auto* cc = triples ? static_cast<RO_DLPNOCCSDT*>(this) : nullptr;
    std::vector<einsums::Tensor<double, 1>*> lambda3_amps;
    std::vector<const einsums::Tensor<double, 1>*> lambda3_res;
    if (cc) cc->initialize_lambda3(lambda3_amps, lambda3_res);
    // Restricted DIIS (Matthews, Mol. Phys. 2020, Sec. 2.4). Only the
    // registration lists change. Lambda3 and its residual remain live.
    if (lambda_diis_max_rank_ < 3) {
        lambda3_amps.clear();
        lambda3_res.clear();
    }
    const int maxiter = options_.get_int("DLPNO_MAXITER");
    const double step = 1.0 - options_.get_double("DLPNO_LAMBDA_DAMPING");
    // Left subiterations after Matthews, Mol. Phys. (2020), Sec. 2.4.
    // Seed the adjoint sources and check all ranks on the same first iterate.
    // Extend Eric Fowler's singles ratio to Lambda only when singles are active.
    const int singles_per_double = include_singles ? lambda1_per_lambda2_ : 1;
    const int n_microiterations = singles_per_double * (triples ? lambda2_per_lambda3_ : 1);
    const bool cache_triples = triples && (n_microiterations > 1 || lambda_dynamic_damping_);
    JacobiSecant triples_history;
    std::vector<JacobiSecant> history(lambda_dynamic_damping_ && !cc ? 3UL * npair : 0);
    bool lambda_disk_diis = false;
    if (cc) lambda_disk_diis = cc->lambda_disk_diis_ro_;
    std::unique_ptr<DIISManager> disk_diis;
    // Use bounded vector chunks for the joint Lambda1, Lambda2, Lambda3 history.
    // Check the adjoint symmetries independently of the right-hand solution.
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_ro_lambda_diis");
    if (lambda_disk_diis && diis.enabled()) {
        disk_diis = std::make_unique<DIISManager>(
            options_.get_int("DIIS_MAX_VECS"), "RO Lambda DIIS",
            DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::OnDisk);
    }
    if (include_singles) {
        for (const auto s : spins) {
            const int is = static_cast<int>(s);
            for (int i = 0; i < naocc; ++i) {
                if (s == beta && i >= nbocc) continue;
                diis.add_pair(lambda_ia_spin_[is][i], L_ia[is][i]);
            }
        }
    }
    for (const auto st : pairs) {
        const int ds = static_cast<int>(st);
        const auto [s, t] = get_spin_pair(st);
        for (int ij = 0; ij < npair; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if ((s == beta && i >= nbocc) || (t == beta && j >= nbocc) || (s == t && i == j)) continue;
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            add_spin_doubles(diis, st, ij, lambda_iajb_spin_[ds], L_iajb[ds]);
        }
    }
    for (size_t idx = 0; idx < lambda3_amps.size(); ++idx) {
        if (lambda3_amps[idx] && lambda3_res[idx]) diis.add_pair(*lambda3_amps[idx], *lambda3_res[idx]);
    }
    // With the right amplitudes fixed, the two Qma*T2*Qab_t1 contractions are independent of Lambda.
    // Cache only the active ordered spin pairs, within the estimated headroom and 2% of available RAM.
    std::array<std::vector<Tensor<double, 2>>, 3> M_mc, N_ma;
    size_t mn_words = 0;
    if (include_singles) {
        mn_words = checked_mul_size(6 * size_t(npair), sizeof(Tensor<double, 2>)) / sizeof(double);
        for (int ij = 0; ij < npair; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            for (const auto& spin : dE_iajb)
                if (spin[ij].size()) mn_words = checked_add_size(mn_words, 2 * lmopair_to_lmos_[ij].size() * n_pno_[ij]);
        }
    }
    const size_t peak_words = cc ? cc->lambda_peak_words_ro_ : ccsd_peak_memory_doubles_;
    const size_t limit = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const bool cache_mn = mn_words && mn_words <= memory_ / (50 * sizeof(double)) &&
                          peak_words < limit && mn_words <= limit - peak_words;
    if (cache_mn) {
        for (auto& spin : M_mc) spin.resize(npair);
        for (auto& spin : N_ma) spin.resize(npair);
    }
    if (include_singles) print_memory_line("Retained RO Lambda M_mc and N_ma", cache_mn ? mn_words : 0);
    Lambda3Intermediates<2> lambda3_ints;
    if (cc) {
        const size_t peak = checked_add_size(peak_words, cache_mn ? mn_words : 0);
        const size_t words = plan_lambda_chi(lambda3_ints, options_, memory_, peak, Process::environment.get_n_threads(),
                                             cc->sorted_triplets_ro_, weak_triplets_,
                                             cc->n_tno_ro_, cc->lmotriplet_to_lmos_ro_, cc->q_io_ro_, maxiter);
        print_memory_line("Retained RO Lambda triplet intermediates", words);
        set_scalar_variable("DLPNO LAMBDA3 DISK LADDERS", lambda3_ints.disk_ladders);
        outfile->Printf("    Triplet domains retaining four-virtual chi: %zu\n", lambda3_ints.retained_ladders);
    }

    outfile->Printf("                      Pseudoenergy    Delta E    Max RMS1   Max RMS2 %s Time (s)\n", triples ? " Max RMS3 " : "");
    double previous = 0.0;
    std::array<std::vector<Tensor<double, 1>>, 2> L3_ia_cache;
    std::array<std::vector<Tensor<double, 2>>, 3> L3_iajb_cache;
    for (int iter = 1; iter <= maxiter + 1; ++iter) {
        const auto start = std::chrono::steady_clock::now();
        bool stop_iter = false;
        for (int miter = 0; miter < n_microiterations; ++miter) {
            const bool update_lambda2 = (miter + 1) % singles_per_double == 0;
        timer_on("RO-DLPNO Lambda : L2 source");
        for (int s = 0; s < 2; ++s) {
            dFki[s].zero();
            for (int i = 0; i < naocc; ++i) {
                if (L_ia[s][i].size() > 0) cg::axpby(1.0, dE_ia[s][i], 0.0, &L_ia[s][i]);
            }
            for (int t = 0; t < 2; ++t)
                for (int ij = 0; ij < npair; ++ij) {
                    dGamma[s][t][ij].zero();
                    dDelta[s][t][ij].zero();
                }
        }
        for (auto& block : L_iajb)
            for (auto& L : block) L.zero();

        prime_tensor_liveness_tokens(lambda_ia_spin_);
        prime_tensor_liveness_tokens(lambda_iajb_spin_);
        if (iter > 1 || miter > 0) {
            prime_tensor_liveness_tokens(Fab);
        }

        // Reusable per-thread symbolic ComputeGraph for RO-CCSD Lambda particle-ladder, dBeta,
        // and factorized Qma*T*Qab_t1*L singles adjoint contractions.
        struct RoLambdaSpinGraph {
            cg::Graph graph;
            bool same_spin;
            bool with_singles;
            Tensor<double, 3> A{"A", 1, 1, 1};
            Tensor<double, 3> B{"B", 1, 1, 1};
            Tensor<double, 3> Qma{"Qma", 1, 1, 1};
            Tensor<double, 2> L{"L", 1, 1};
            Tensor<double, 2> M{"M", 1, 1}, N{"N", 1, 1};
            Tensor<double, 2> dBeta{"dBeta", 1, 1};
            Tensor<double, 2> dT{"dT", 1, 1};
            Tensor<double, 2> dTn_s{"dTn_s", 1, 1};
            Tensor<double, 2> dTn_t{"dTn_t", 1, 1};

            RoLambdaSpinGraph(bool same, bool singles)
                : graph(same ? "ro_lam_ss_tpl" : "ro_lam_ab_tpl"), same_spin(same), with_singles(singles) {
                auto& A_L = graph.scratch<double, 3>("A_L", 1, 1, 1);
                auto& Qma_db = graph.scratch<double, 3>("Qma_db", 1, 1, 1);
                const Tensor<double, 3>& B_ref = same ? A : B;
                const double beta_scale = same ? 0.5 : 1.0;
                {
                    cg::CaptureGuard const guard(graph);
                    cg::einsum("Qad <- Qca ; cd", 0.0, &A_L, 1.0, A, L);
                    cg::einsum("ab <- Qad ; Qdb", 1.0, &dT, 1.0, A_L, B_ref);

                    cg::einsum("Qan <- Qma ; mn", 0.0, &Qma_db, 1.0, Qma, dBeta);
                    cg::einsum("ab <- Qan ; Qnb", 1.0, &dT, beta_scale, Qma_db, Qma);

                    if (singles) {
                        cg::einsum("ma <- mc ; ac", 1.0, &dTn_s, -1.0, M, L);
                        cg::einsum("mb <- ma ; ab", 1.0, same ? &dTn_s : &dTn_t, -1.0, N, L);
                    }
                }
                graph.annotate_dims(A, {"naux", "npno", "npno"});
                if (!same) graph.annotate_dims(B, {"naux", "npno", "npno"});
                graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
                graph.annotate_dims(L, {"npno", "npno"});
                graph.annotate_dims(dBeta, {"nlmo", "nlmo"});
                graph.annotate_dims(dT, {"npno", "npno"});
                if (singles) {
                    graph.annotate_dims(M, {"nlmo", "npno"});
                    graph.annotate_dims(N, {"nlmo", "npno"});
                    graph.annotate_dims(dTn_s, {"nlmo", "npno"});
                    if (!same) graph.annotate_dims(dTn_t, {"nlmo", "npno"});
                }
                graph.apply<cg::passes::PermuteFusion>();
                graph.apply<cg::passes::Materialization>();
                graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
            }
        };

        auto drho = include_singles ? diagonal_density() : SinglesList{};
        OmpFirstError lambda_error;
#pragma omp parallel
        {
            std::optional<RoLambdaSpinGraph> ro_lam_ss_tpl, ro_lam_ab_tpl;
#pragma omp for schedule(dynamic, 1)
        for (int ij = 0; ij < npair; ++ij) {
            if (lambda_error.has_error()) continue;
            try {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            const int ji = ij_to_ji_[ij], v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
            const int naux = static_cast<int>(naux_pno(ij));
            Tensor<double, 3> qma_buf, qab_buf;
            const auto& Qma = QIA_PNO(ij, qma_buf);
            const auto& Qab = QAB_PNO(ij, qab_buf);
            std::array<Tensor<double, 2>, 3> lambda, dBeta;
            std::array<bool, 3> has_lambda = {false, false, false};
            std::array<Tensor<double, 2>, 2> dFab, dT_n;
            for (int s = 0; s < 2; ++s) {
                if (iter == 1 && miter == 0) {
                    Fab[s][ij] = Tensor<double, 2>(Fab_tilde_spin_[s][ij]);
                }
                dFab[s] = Tensor<double, 2>("RO dFab", v, v);
                dFab[s].zero();
                dT_n[s] = Tensor<double, 2>("RO dT_n", o, v);
                dT_n[s].zero();
            }
            for (const auto st : pairs) {
                const int ds = static_cast<int>(st);
                if (dE_iajb[ds][ij].size() == 0) continue;
                const auto [sigma, tau] = get_spin_pair(st);
                const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                const auto& T = T_iajb_spin_[ds][ij];
                lambda[ds] = Tensor<double, 2>(lambda_iajb_spin_[ds][ij]);
                if (s == t) cg::scale(0.25, &lambda[ds]);
                has_lambda[ds] = true;
                dBeta[ds] = Tensor<double, 2>("RO dBeta", o, o);
                dBeta[ds].zero();
                const auto df_s = tensor_gemm<false, true>(lambda[ds], T);
                const auto df_t = tensor_gemm<true, false>(lambda[ds], T);
                cg::axpy(1.0, df_s, &dFab[s]);
                cg::axpy(1.0, df_t, &dFab[t]);
            }

            // Hole ladder and F''_ab (RO Eqs. 21-22). Share the same
            // half-transformed PAO overlap across all spin contractions.
            std::vector<int> domain;
            const auto S_ij = half_transform_overlap(ij, domain);
            for (int m = 0; m < o; ++m) {
                const int k = lmopair_to_lmos_[ij][m];
                for (int n = 0; n < o; ++n) {
                    const int l = lmopair_to_lmos_[ij][n], kl = i_j_to_ij_[k][l];
                    if (kl == -1) continue;
                    Tensor<double, 2> overlap_scratch;
                    const auto& S_beta = pair_overlap(ij, kl, overlap_scratch, S_ij, domain);
                    Tensor<double, 2> S_alpha;
                    if (nsomo) {
                        S_alpha = Tensor<double, 2>(S_beta);
                        tensor_spin_enforcer_vv(S_alpha, alpha);
                    }
                    const auto get_P = [&](int sp) -> const Tensor<double, 2>& {
                        return (sp == 0 && nsomo) ? S_alpha : S_beta;
                    };
                    for (const auto st : pairs) {
                        const int ds = static_cast<int>(st);
                        if (!has_lambda[ds]) continue;
                        const auto [sigma, tau] = get_spin_pair(st);
                        const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                        const auto L_kl = tensor_gemm<false, false>(
                            tensor_gemm<true, false>(get_P(s), lambda[ds]), get_P(t));
                        dBeta[ds](m, n) = cg::dot(L_kl, T_iajb_spin_[ds][kl]);
                        add_adjoint_t(L_iajb[ds][kl], L_kl, beta_ijkl[ds][ij](m, n));
                    }
                    for (const auto sigma : spins) {
                        if (sigma == beta && k >= nbocc) continue;
                        const int s = static_cast<int>(sigma);
                        const auto& P_s = get_P(s);
                        const auto dT_kl = tensor_project(P_s, dFab[s], true);
                        for (const auto tau : spins) {
                            if (tau == beta && l >= nbocc) continue;
                            if (iter == 1 && miter == 0) {
                                const auto T_kl = T_iajb_spin_helper(kl, sigma, tau);
                                const auto TK = tensor_gemm<false, true>(T_kl, K_iajb_[kl]);
                                const auto proj = tensor_project(P_s, TK, false);
                                cg::axpy(-1.0, proj, &Fab[s][ij]);
                            }
                            add_spin_adjoint_t(L_iajb, kl, ij_to_ji_[kl], sigma, tau,
                                               tensor_gemm<false, false>(dT_kl, K_iajb_[kl]), -1.0);
                        }
                    }
                }
            }

            // Precompute spin-enforced T1-dressed Qab tensors Qab_t1_s[0..1] once per pair ij.
            std::array<Tensor<double, 3>, 2> Qab_t1_s;
            {
                const int ext = v - nsomo;
                for (int s = 0; s < 2; ++s) {
                    Qab_t1_s[s] = Tensor<double, 3>(Qab);
                    cg::einsum("Qab <- ma ; Qmb", 1.0, &Qab_t1_s[s], -1.0, T_n_ij_spin_[s][ij], Qma);
                    if (s == 0 && nsomo > 0) {
                        for (int q = 0; q < naux; ++q) {
                            for (int a = ext; a < v; ++a) {
                                for (int b = 0; b < v; ++b) {
                                    Qab_t1_s[0](q, a, b) = 0.0;
                                    Qab_t1_s[0](q, b, a) = 0.0;
                                }
                            }
                        }
                    }
                }
            }

            // Particle ladder, beta and the T1-dressed driving term.
            for (const auto st : pairs) {
                const int ds = static_cast<int>(st);
                if (!has_lambda[ds]) continue;
                const auto [sigma, tau] = get_spin_pair(st);
                const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                const auto& L = lambda[ds];
                const auto& T = T_iajb_spin_[ds][ij];
                auto dT = tensor_gemm<true, false>(Fab[s][ij], L, "RO dT");
                const auto L_Fab = tensor_gemm<false, false>(L, Fab[t][ij]);
                cg::axpy(1.0, L_Fab, &dT);

                // Spin-enforce dBeta[ds] on occupied beta SOMO rows/cols
                tensor_spin_enforcer_oo(dBeta[ds], ij, sigma, tau);

                {
                    auto& spin_graph = (s == t) ? ro_lam_ss_tpl : ro_lam_ab_tpl;
                    if (!spin_graph) spin_graph.emplace(s == t, include_singles);
                    auto& tpl = *spin_graph;
                    Tensor<double, 2> M_local, N_local;
                    auto& M = cache_mn ? M_mc[ds][ij] : M_local;
                    auto& N = cache_mn ? N_ma[ds][ij] : N_local;
                    if (include_singles && (!cache_mn || (iter == 1 && miter == 0))) {
                        // Factorize O(naux*v^3) -> O(naux*o*v^2) by contracting Qma with T first and pulling L out of Q.
                        Tensor<double, 3> Q_T("RO Q_T", naux, o, v);
                        M = Tensor<double, 2>("RO M_mc", o, v);
                        N = Tensor<double, 2>("RO N_ma", o, v);
                        cg::einsum("Qmd <- Qmb ; bd", 0.0, &Q_T, 1.0, Qma, T);
                        cg::einsum("mc <- Qmd ; Qcd", 0.0, &M, 1.0, Q_T, Qab_t1_s[t]);
                        cg::einsum("Qmd <- Qmb ; db", 0.0, &Q_T, 1.0, Qma, T);
                        cg::einsum("ma <- Qmd ; Qad", 0.0, &N, 1.0, Q_T, Qab_t1_s[s]);
                    }
                    tpl.graph.clear_bindings();
                    tpl.graph.bind_begin();
                    tpl.graph.bind_add("A", Qab_t1_s[s]);
                    if (s != t) tpl.graph.bind_add("B", Qab_t1_s[t]);
                    tpl.graph.bind_add("Qma", Qma);
                    tpl.graph.bind_add("L", L);
                    tpl.graph.bind_add("dBeta", dBeta[ds]);
                    tpl.graph.bind_add("dT", dT);
                    if (include_singles) {
                        tpl.graph.bind_add("M", M);
                        tpl.graph.bind_add("N", N);
                        tpl.graph.bind_add("dTn_s", dT_n[s]);
                        if (s != t) tpl.graph.bind_add("dTn_t", dT_n[t]);
                    }
                    tpl.graph.bind_commit();
                    tpl.graph.execute();
                }
                add_adjoint_t(L_iajb[ds][ij], dT);
                if (include_singles) {
                    for (const bool reverse : {false, true}) {
                        const int u = reverse ? t : s, w = reverse ? s : t;
                        const int pq = reverse ? ji : ij, qp = reverse ? ij : ji;
                        Tensor<double, 2> dQa = reverse
                            ? tensor_gemm<false, false>(i_Qa_t1_spin_[w][qp], L, "RO dQa")
                            : tensor_gemm<false, true>(i_Qa_t1_spin_[w][qp], L, "RO dQa");
                        if (s == t) cg::scale(2.0, &dQa);
                        Tensor<double, 2> dQk = reverse
                            ? tensor_gemm<false, false>(i_Qk_t1_spin_[w][qp], dBeta[ds], "RO dQk")
                            : tensor_gemm<false, true>(i_Qk_t1_spin_[w][qp], dBeta[ds], "RO dQk");
                        const auto dQa_Tn = tensor_gemm<false, true>(dQa, T_n_ij_spin_[u][pq]);
                        cg::axpy(-1.0, dQa_Tn, &dQk);
                        tensor_spin_enforcer_qo(dQk, pq, spins[u]);
                        const auto Qk_dQa = tensor_gemm<true, false>(i_Qk_t1_spin_[u][pq], dQa);
                        cg::axpy(-1.0, Qk_dQa, &dT_n[u]);

                        const int p = reverse ? j : i, row = lmopair_to_lmos_dense_[ij][p];
                        Tensor<double, 1> dt_row("RO dt_row", v);
                        cg::einsum("a <- Qb ; Qba", 0.0, &dt_row, 1.0, dQa, Qab);
                        cg::einsum("a <- Qk ; Qka", 1.0, &dt_row, 1.0, dQk, Qma);
                        auto dst_row = dT_n[u](row, All);
                        cg::axpy(1.0, dt_row, &dst_row);
                    }
                }

                // Interchange the two occupied and virtual labels together.
                // C - C^T and 2 D give the same factor against antisymmetric
                // Lambda; thus delta and delta_bar share one adjoint.
                for (const bool reverse : {false, true}) {
                    const int p = reverse ? j : i, r = reverse ? i : j, rp = reverse ? ij : ji;
                    const auto spin_u = reverse ? tau : sigma, spin_w = reverse ? sigma : tau;
                    const int s_u = static_cast<int>(spin_u), s_w = static_cast<int>(spin_w);
                    Tensor<double, 2> L_rev;
                    if (reverse) {
                        L_rev = Tensor<double, 2>("RO L_rev", v, v);
                        cg::permute("ba <- ab", 0.0, &L_rev, 1.0, L);
                    }
                    const auto& L_orient = reverse ? L_rev : L;
                    for (int m = 0; m < o; ++m) {
                        const int k = lmopair_to_lmos_[ij][m];
                        const int pk = i_j_to_ij_[p][k], rk = i_j_to_ij_[r][k];
                        if (pk == -1 || rk == -1) continue;
                        const int kp = ij_to_ji_[pk], kr = ij_to_ji_[rk];
                        const auto S_ij_pk_u = spin_pno_overlap(ij, pk, spin_u);
                        const auto S_ij_pk_w = spin_pno_overlap(ij, pk, spin_w);
                        const auto T_pk = T_iajb_spin_helper(pk, spin_u, spin_w);
                        const auto L_pk_left = tensor_gemm<true, false>(S_ij_pk_u, L_orient);
                        const auto L_pk = tensor_gemm<false, false>(L_pk_left, S_ij_pk_w);
                        add_spin_adjoint_t(L_iajb, pk, kp, spin_u, spin_w, L_pk, -Fki[s_w](k, r));
                        const double dF = cg::dot(L_pk, T_pk);
#pragma omp atomic
                        dFki[s_w](k, r) -= dF;

                        const auto S_ij_rk_w = spin_pno_overlap(ij, rk, spin_w);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && k >= nbocc) continue;
                            const int s_g = static_cast<int>(spin_g);
                            const auto S_pk_rk_g = spin_pno_overlap(pk, rk, spin_g);
                            const auto T_pg = T_iajb_spin_helper(pk, spin_u, spin_g);
                            auto D = tensor_gemm<false, true>(
                                tensor_gemm<false, false>(S_ij_rk_w, delta[s_w][s_g][rk]),
                                S_pk_rk_g, "RO D_adj");
                            cg::axpy(1.0, K_iakc_non_proj_[rp][m], &D);
                            if (spin_g == spin_w) {
                                cg::axpy(-1.0, J_ikac_non_proj_[rp][m], &D);
                            }
                            const double factor = s == t ? 2.0 : 1.0;
                            add_spin_adjoint_t(L_iajb, pk, kp, spin_u, spin_g,
                                               tensor_gemm<false, false>(L_pk_left, D), factor);
                            const auto dD = tensor_gemm<false, false>(
                                tensor_gemm<true, false>(L_pk_left, T_pg), S_pk_rk_g);
                            add_adjoint_t(dDelta[s_w][s_g][rk], tensor_gemm<true, false>(S_ij_rk_w, dD), factor);
                        }
                        if (s == t || (spin_w == beta && k >= nbocc)) continue;
                        const auto S_pk_kr_u = spin_pno_overlap(pk, kr, spin_u);
                        const auto S_ij_kr_u = spin_pno_overlap(ij, kr, spin_u);
                        auto G = tensor_gemm<false, true>(
                            tensor_gemm<false, false>(S_ij_kr_u, gamma[s_w][s_u][kr]),
                            S_pk_kr_u, "RO G_adj");
                        cg::axpy(1.0, J_ikac_non_proj_[rp][m], &G);
                        const auto L_pk_right = tensor_gemm<false, false>(L_orient, S_ij_pk_w);
                        add_spin_adjoint_t(L_iajb, pk, kp, spin_u, spin_w,
                                           tensor_gemm<true, false>(G, L_pk_right), -1.0);
                        const auto dG = tensor_gemm<false, true>(
                            tensor_gemm<true, false>(S_ij_kr_u, L_pk_right), T_pk);
                        add_adjoint_t(dGamma[s_w][s_u][kr], tensor_gemm<false, false>(dG, S_pk_kr_u), -1.0);
                    }
                }
            }

            if (!include_singles) continue;
            // Reverse the spin-dependent Fock dressing. The occupied
            // derivative from F''_ki is added in the next pass.
            for (int s = 0; s < 2; ++s) {
                if (i == j) {
                    cg::einsum("ab <- a ; b", 1.0, &dFab[s], 1.0, lambda_ia_spin_[s][i], T_ia_spin_[s][i]);
                    Tensor<double, 1> dL_i("RO dL_i", v);
                    cg::einsum("a <- ea ; e", 0.0, &dL_i, 1.0, Fab_tilde_spin_[s][ij], lambda_ia_spin_[s][i]);
                    add_adjoint_v(L_ia[s][i], dL_i);
                }
                const auto Fbar_dFab = tensor_gemm<false, true>(Fkc_bar[s][ij], dFab[s]);
                cg::axpy(-1.0, Fbar_dFab, &dT_n[s]);
                Tensor<double, 2> dFkc = tensor_gemm<false, false>(T_n_ij_spin_[s][ij], dFab[s], "RO dFkc");
                cg::scale(-1.0, &dFkc);
                if (i == j) {
                    for (int m = 0; m < o; ++m) {
                        const int k = lmopair_to_lmos_[ij][m];
                        const double f_ki = Fki_bar[s](k, i);
                        for (int a = 0; a < v; ++a) dT_n[s](m, a) -= f_ki * lambda_ia_spin_[s][i](a);
                    }
                }
                if (s == 1 && std::min(i, j) >= nbocc) continue;
                {
                    if (!drho.empty() && s == 0) tensor_spin_enforcer_vv(dFab[s], SpinCase::Alpha);
                    Tensor<double, 1> rho("rho", naux);
                    cg::einsum("Q <- ab ; Qab", 0.0, &rho, 1.0, dFab[s], Qab);
                    cg::einsum("Q <- ma ; Qma", 1.0, &rho, 1.0, dFkc, Qma);
                    if (i == j) {
                        cg::einsum("Q <- a ; Qa", 1.0, &rho, 1.0, lambda_ia_spin_[s][i], i_Qa_ij_[ij]);
                        Tensor<double, 2> dt("dt_diag", naux, v);
                        cg::einsum("Qa <- Qba ; b", 0.0, &dt, 1.0, Qab, lambda_ia_spin_[s][i]);
                        cg::gemm<true, false>(-1.0, i_Qk_ij_[ij], dt, 1.0, &dT_n[s]);
                    }
                    Tensor<double, 3> tmp_fkc("Qma_dFkc", naux, o, o);
                    cg::einsum("Qmn <- Qmb ; nb", 0.0, &tmp_fkc, 1.0, Qma, dFkc);
                    cg::einsum("ma <- Qmn ; Qna", 1.0, &dT_n[s], -1.0, tmp_fkc, Qma);

                    Tensor<double, 3> tmp_fab("Qma_dFab", naux, o, v);
                    cg::einsum("Qmb <- Qmc ; bc", 0.0, &tmp_fab, 1.0, Qma, dFab[s]);
                    cg::einsum("ma <- Qmb ; Qba", 1.0, &dT_n[s], -1.0, tmp_fab, Qab);

                    if (drho.empty()) {
                        cg::einsum("ma <- Q ; Qma", 1.0, &dT_n[0], 1.0, rho, Qma);
                        cg::einsum("ma <- Q ; Qma", 1.0, &dT_n[1], 1.0, rho, Qma);
                    } else {
                        add_adjoint_v(drho[diagonal_fock_[ij].owner], rho);
                    }
                }
            }
            for (int s = 0; s < 2; ++s) {
                for (int m = 0; m < o; ++m) {
                    const int k = lmopair_to_lmos_[ij][m];
                    const int kk = i_j_to_ij_[k][k];
                    const auto S = spin_pno_overlap(ij, kk, spins[s]);
                    Tensor<double, 1> dL_k("RO dL_k", n_pno_[kk]);
                    cg::einsum("p <- ap ; a", 0.0, &dL_k, 1.0, S, dT_n[s](m, All));
                    add_adjoint_v(L_ia[s][k], dL_k);
                }
            }
            } catch (const std::exception& e) {
                lambda_error.record("RO Lambda pair " + std::to_string(ij), e);
            } catch (...) {
                lambda_error.record_unknown("RO Lambda pair");
            }
        }
        } // end omp parallel
        timer_off("RO-DLPNO Lambda : L2 source");
        lambda_error.rethrow_if_failed();

        timer_on("RO-DLPNO Lambda : L1/L2 dressing");
        std::array<Tensor<double, 2>, 2> dFbar = {dFki[0], dFki[1]};
        // F'_ki = Fbar_ki + Fbar_kc t_i. Only its diagonal pair
        // supplies Fbar_kc; its derivative is a separate density.
        if (include_singles) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const int o_ii = lmopair_to_lmos_[ii].size(), v_ii = n_pno_[ii];
                const int naux = static_cast<int>(naux_pno(ii));
                Tensor<double, 3> qma_buf;
                const auto& Qma = QIA_PNO(ii, qma_buf);
                for (int s = 0; s < 2; ++s) {
                    if (s == 1 && i >= nbocc) continue;
                    Tensor<double, 2> dFkc("RO dFkc_ii", o_ii, v_ii);
                    dFkc.zero();
                    const auto& t_i = T_ia_spin_[s][i];
                    const auto& lam_i = lambda_ia_spin_[s][i];
                    const auto& Fbar_v = Fkc_bar[s][ii];
                    const auto& Tn_v = T_n_ij_spin_[s][ii];
                    for (const int k : lmopair_to_lmos_[ii]) {
                        if (s == 1 && k >= nbocc) continue;
                        const int m = lmopair_to_lmos_dense_[ii][k];
                        const double df_ki = dFki[s](k, i);
                        Tensor<double, 1> Fbar_row("RO Fbar_row", v_ii);
                        for (int a = 0; a < v_ii; ++a) {
                            dFkc(m, a) = df_ki * t_i(a);
                            Fbar_row(a) = Fbar_v(m, a);
                        }
                        add_adjoint_v(L_ia[s][i], Fbar_row, df_ki);
                        dFbar[s](k, i) -= cg::dot(Tn_v(m, All), lam_i);
                    }
                    Tensor<double, 2> J("RO J_dfki", o_ii, v_ii);
                    Tensor<double, 2> K("RO K_dfki", o_ii, v_ii);
                    {
                        Tensor<double, 1> w_q("w_q", naux);
                        cg::einsum("Q <- ma ; Qma", 0.0, &w_q, 1.0, dFkc, Qma);
                        if (drho.empty()) {
                            cg::einsum("ma <- Q ; Qma", 0.0, &J, 1.0, w_q, Qma);
                        } else {
                            add_adjoint_v(drho[diagonal_fock_[ii].owner], w_q);
                            J.zero();
                        }

                        Tensor<double, 3> tmp_k("Q_dFkc", naux, o_ii, o_ii);
                        cg::einsum("Qmn <- Qmb ; nb", 0.0, &tmp_k, 1.0, Qma, dFkc);
                        cg::einsum("ma <- Qmn ; Qna", 0.0, &K, 1.0, tmp_k, Qma);
                    }
                    Tensor<double, 2> J_minus_K(J);
                    cg::axpy(-1.0, K, &J_minus_K);
                    for (int t = 0; t < 2; ++t) {
                        if (!drho.empty() && s != t) continue;
                        const auto& src_mat = (s == t) ? J_minus_K : J;
                        for (int m = 0; m < o_ii; ++m) {
                            const int k = lmopair_to_lmos_[ii][m];
                            const int kk = i_j_to_ij_[k][k];
                            const auto S = spin_pno_overlap(ii, kk, spins[t]);
                            Tensor<double, 1> dL_k("RO dL_k", n_pno_[kk]);
                            cg::einsum("p <- ap ; a", 0.0, &dL_k, 1.0, S, src_mat(m, All));
                            add_adjoint_v(L_ia[t][k], dL_k);
                        }
                    }
                }
            }
        }

        timer_off("RO-DLPNO Lambda : L1/L2 dressing");
        timer_on("RO-DLPNO Lambda : L1 source");
        // Transpose gamma_ki and delta_ik (Jiang Eqs. 83-84), the
        // occupied Fock block and R1 over each local domain ik.
        for (int s = 0; s < 2; ++s) {
            for (int t = 0; t < 2; ++t) {
                prime_tensor_liveness_tokens(dGamma[s][t]);
                prime_tensor_liveness_tokens(dDelta[s][t]);
            }
        }

#pragma omp parallel for schedule(dynamic, 1)
        for (int ik = 0; ik < npair; ++ik) {
            const auto [i, k] = ij_to_i_j_[ik];
            const int ki = ij_to_ji_[ik], ii = i_j_to_ij_[i][i], kk = i_j_to_ij_[k][k];
            const int v = n_pno_[ik], o = lmopair_to_lmos_[ik].size();
            std::array<Tensor<double, 2>, 2> dN, lambda_n;
            for (int s = 0; s < 2; ++s) {
                dN[s] = Tensor<double, 2>("RO dN", o, v);
                dN[s].zero();
                if (!include_singles) continue;
                lambda_n[s] = Tensor<double, 2>("RO lambda_n", o, v);
                lambda_n[s].zero();
                for (int m = 0; m < o; ++m) {
                    const int l = lmopair_to_lmos_[ik][m];
                    const int ll = i_j_to_ij_[l][l];
                    const auto S = spin_pno_overlap(ik, ll, spins[s]);
                    auto row = lambda_n[s](m, All);
                    cg::einsum("a <- ap ; p", 0.0, &row, 1.0, S, lambda_ia_spin_[s][l]);
                }
                if (i_j_to_ij_strong_[i][k] != -1) {
                    // RO Eq. 9 has one common Coulomb term for both allowed output spins.
                    const double seed = dFbar[0](i, k) + (i < nbocc && k < nbocc ? dFbar[1](i, k) : 0.0);
                    if (drho.empty()) cg::axpy(seed, J_ijmb_[ik], &dN[s]);
                    else if (s == 0) add_adjoint_v(drho[diagonal_fock_[ik].owner],
                                                   diagonal_fock_[i <= k ? ik : ki].Qij, seed);
                    cg::axpy(-dFbar[s](i, k), K_mibj_[ki], &dN[s]);
                }
            }
            for (const auto sigma : spins) {
                const int s = static_cast<int>(sigma);
                if (sigma == beta && i >= nbocc) continue;
                const auto Si = spin_pno_overlap(ik, ii, sigma);
                for (const auto tau : spins) {
                    const int t = static_cast<int>(tau);
                    const auto& D = dDelta[s][t][ik];
                    const auto& G = dGamma[s][t][ki];
                    const bool use_delta = tau == alpha || k < nbocc;
                    const bool use_gamma = sigma == alpha || k < nbocc;
                    if (!use_delta && !use_gamma) continue;
                    if (include_singles) {
                        cg::axpy(-1.0, tensor_gemm<false, true>(K_mibj_[ik], D), &dN[s]);
                        if (s == t) {
                            cg::axpy(1.0, tensor_gemm<false, true>(J_ijmb_[ik], D), &dN[s]);
                        }
                        cg::axpy(-1.0, tensor_gemm<false, true>(J_ijmb_[ki], G), &dN[t]);

                        Tensor<double, 2> exchange(G);
                        if (s == t) cg::axpy(-1.0, D, &exchange);
                        Tensor<double, 1> dt("RO dt_kivvv", v);
                        cg::einsum("c <- abc ; ba", 0.0, &dt, 1.0, K_ivvv_[ki], D);
                        cg::einsum("a <- abc ; bc", 1.0, &dt, 1.0, K_ivvv_[ki], exchange);
                        Tensor<double, 1> dL_i("RO dL_i", n_pno_[ii]);
                        cg::einsum("p <- ap ; a", 0.0, &dL_i, 1.0, Si, dt);
                        add_adjoint_v(L_ia[s][i], dL_i);
                    }
                    for (const int l : lmopair_to_lmos_[ik]) {
                        const int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];
                        if (lk == -1) continue;
                        const int kl = ij_to_ji_[lk], ll = i_j_to_ij_[l][l];
                        Tensor<double, 2> K_lk("RO K_lk", n_pno_[lk], n_pno_[lk]);
                        cg::permute("ab <- ab", 0.0, &K_lk, 1.0, K_iajb_[lk]);
                        if (s == t) cg::permute("ab <- ba", 1.0, &K_lk, -1.0, K_iajb_[lk]);
                        const auto S_lk_ik = spin_pno_overlap(lk, ik, tau);
                        if (include_singles) {
                            const auto S_lk_ii = spin_pno_overlap(lk, ii, sigma);
                            Tensor<double, 1> ti("RO ti_lk", n_pno_[lk]);
                            cg::einsum("a <- ap ; p", 0.0, &ti, 1.0, S_lk_ii, T_ia_spin_[s][i]);
                            // Delta contains t_i^T (K_lk - delta_st K_kl).
                            // Gamma instead contains t_i^T K_kl (Eq. 14c).
                            for (const bool hole : {false, true}) {
                                const auto spin_u = hole ? tau : sigma;
                                if ((hole ? !use_gamma : !use_delta) || (spin_u == beta && l >= nbocc)) continue;
                                const auto& Y = hole ? G : D;
                                const auto B = hole
                                    ? tensor_gemm<false, false>(K_iajb_[kl], S_lk_ik)
                                    : tensor_gemm<false, false>(K_lk, S_lk_ik);
                                const auto S_ik_ll = spin_pno_overlap(ik, ll, spin_u);
                                Tensor<double, 1> tl("RO tl_ik", v);
                                cg::einsum("a <- ap ; p", 0.0, &tl, 1.0, S_ik_ll,
                                           T_ia_spin_[static_cast<int>(spin_u)][l]);
                                Tensor<double, 1> Y_tl("Y_tl", v), dti("dti", n_pno_[lk]);
                                Tensor<double, 1> B_ti("B_ti", v), dtl("dtl", v);
                                cg::einsum("b <- ab ; a", 0.0, &Y_tl, 1.0, Y, tl);
                                cg::einsum("c <- cb ; b", 0.0, &dti, 1.0, B, Y_tl);
                                cg::einsum("b <- cb ; c", 0.0, &B_ti, 1.0, B, ti);
                                cg::einsum("a <- ab ; b", 0.0, &dtl, 1.0, Y, B_ti);
                                Tensor<double, 1> dL_i("RO dL_i", n_pno_[ii]);
                                cg::einsum("p <- ap ; a", 0.0, &dL_i, 1.0, S_lk_ii, dti);
                                add_adjoint_v(L_ia[s][i], dL_i, -1.0);
                                Tensor<double, 1> dL_l("RO dL_l", n_pno_[ll]);
                                cg::einsum("p <- ap ; a", 0.0, &dL_l, 1.0, S_ik_ll, dtl);
                                add_adjoint_v(L_ia[static_cast<int>(spin_u)][l], dL_l, -1.0);
                            }
                        }
                        if (il == -1) continue;
                        const int li = ij_to_ji_[il];
                        if (use_gamma && !(tau == beta && l >= nbocc)) {
                            const auto S_li_kl = spin_pno_overlap(li, kl, sigma);
                            const auto S_ik_li = spin_pno_overlap(ik, li, tau);
                            const auto dG = tensor_gemm<false, true>(tensor_gemm<true, false>(S_ik_li, G), S_lk_ik);
                            add_spin_adjoint_t(L_iajb, li, il, tau, sigma,
                                               tensor_gemm<false, true>(
                                                   tensor_gemm<false, true>(dG, K_iajb_[kl]), S_li_kl),
                                               -0.5);
                            const auto S_il_kl = spin_pno_overlap(il, kl, tau);
                            const auto dT_kl = tensor_gemm<false, false>(
                                tensor_gemm<true, false>(S_li_kl, K_iajb_[il]), S_il_kl);
                            add_spin_adjoint_t(L_iajb, kl, lk, sigma, tau, dT_kl, dFki[s](i, k));
                        }
                        if (!use_delta) continue;
                        const auto S_ik_il = spin_pno_overlap(ik, il, sigma);
                        const auto dD = tensor_gemm<false, true>(tensor_gemm<true, false>(S_ik_il, D), S_lk_ik);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && l >= nbocc) continue;
                            Tensor<double, 2> A("RO A_lk", n_pno_[lk], n_pno_[lk]);
                            cg::permute("ab <- ab", 0.0, &A, 1.0, K_iajb_[lk]);
                            if (spin_g == tau) cg::permute("ab <- ba", 1.0, &A, -1.0, K_iajb_[lk]);
                            const auto S_il_lk = spin_pno_overlap(il, lk, spin_g);
                            add_spin_adjoint_t(L_iajb, il, li, sigma, spin_g,
                                               tensor_gemm<false, true>(tensor_gemm<false, true>(dD, A), S_il_lk),
                                               0.5);
                        }
                    }
                    if (!include_singles || !use_delta) continue;
                    // R1: A_k, B_l and C_k. On the antisymmetric subspace
                    // 1/2 (T_ik - T_ki) = T_ik for equal spins.
                    const auto T = T_iajb_spin_helper(ik, sigma, tau);
                    Tensor<double, 1> lambda_k("RO lambda_k", v);
                    cg::einsum("a <- ap ; p", 0.0, &lambda_k, 1.0, spin_pno_overlap(ik, kk, tau),
                               lambda_ia_spin_[t][k]);
                    Tensor<double, 2> dT("RO dT_r1", v, v);
                    cg::einsum("ab <- abc ; c", 0.0, &dT, 1.0, K_ivvv_[ik], lambda_k);
                    Tensor<double, 2> B(K_mibj_[ik]);
                    cg::axpy(1.0, tensor_gemm<false, false>(T_n_ij_spin_[s][ik], K_iajb_[ik]), &B);
                    cg::axpy(-1.0, tensor_gemm<true, false>(lambda_n[s], B), &dT);
                    cg::axpy(
                        -1.0, tensor_gemm<false, true>(tensor_gemm<false, false>(lambda_n[s], T), K_iajb_[ik]),
                        &dN[s]);
                    Tensor<double, 2> lam_Fkc("RO lam_Fkc", v, v);
                    cg::einsum("ab <- a ; b", 0.0, &lam_Fkc, 1.0, lambda_k, Fkc_tilde_spin_[s][ik]);
                    add_spin_adjoint_t(L_iajb, ki, ik, tau, sigma, lam_Fkc);
                    Tensor<double, 1> dF("RO dF_ik", v);
                    cg::einsum("b <- ab ; a", 0.0, &dF, 1.0, T_iajb_spin_helper(ki, tau, sigma), lambda_k);
                    for (const int l : lmopair_to_lmos_[ik]) {
                        const int il = i_j_to_ij_[i][l], ll = i_j_to_ij_[l][l];
                        if (il == -1) continue;
                        const auto S_ik_il = spin_pno_overlap(ik, il, sigma);
                        if (tau == alpha || l < nbocc) {
                            const auto S_ik_il_t = spin_pno_overlap(ik, il, tau);
                            const auto K_il = tensor_gemm<false, true>(
                                tensor_gemm<false, false>(S_ik_il, K_iajb_[il]), S_ik_il_t);
                            Tensor<double, 1> dl("RO dl", n_pno_[ll]);
                            cg::einsum("p <- ap ; a", 0.0, &dl, 1.0,
                                       spin_pno_overlap(kk, ll, tau), lambda_ia_spin_[t][k]);
                            cg::axpy(-cg::dot(dl, T_ia_spin_[t][l]), K_il, &dT);
                            add_adjoint_v(L_ia[t][l], dl, -cg::dot(T, K_il));
                        }
                        // F'_ic, Jiang Eq. 95, has its own ik -> il -> ll chain.
                        Tensor<double, 1> dF_il("RO dF_il", n_pno_[il]);
                        cg::einsum("b <- ab ; a", 0.0, &dF_il, 1.0, S_ik_il, dF);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && l >= nbocc) continue;
                            const auto S_il_ll = spin_pno_overlap(il, ll, spin_g);
                            Tensor<double, 1> dt_il("RO dt_il", n_pno_[il]);
                            cg::einsum("b <- ab ; a", 0.0, &dt_il, 1.0, K_iajb_[il], dF_il);
                            if (sigma == spin_g) {
                                cg::einsum("a <- ab ; b", 1.0, &dt_il, -1.0, K_iajb_[il], dF_il);
                            }
                            Tensor<double, 1> dL_l("RO dL_l", n_pno_[ll]);
                            cg::einsum("p <- ap ; a", 0.0, &dL_l, 1.0, S_il_ll, dt_il);
                            add_adjoint_v(L_ia[static_cast<int>(spin_g)][l], dL_l);
                        }
                    }
                    add_spin_adjoint_t(L_iajb, ik, ki, sigma, tau, dT);
                }
            }
            if (include_singles) {
                for (int s = 0; s < 2; ++s) {
                    for (int m = 0; m < o; ++m) {
                        const int l = lmopair_to_lmos_[ik][m];
                        const int ll = i_j_to_ij_[l][l];
                        const auto S = spin_pno_overlap(ik, ll, spins[s]);
                        Tensor<double, 1> dL_l("RO dL_l", n_pno_[ll]);
                        cg::einsum("p <- ap ; a", 0.0, &dL_l, 1.0, S, dN[s](m, All));
                        add_adjoint_v(L_ia[s][l], dL_l);
                    }
                }
            }
        }

        if (!drho.empty()) diagonal_density_adjoint(drho, L_ia[0], &L_ia[1]);
        timer_off("RO-DLPNO Lambda : L1 source");

        double rms3 = 0.0;
        if (cc) {
            if (miter == 0) {
                std::array<std::vector<Tensor<double, 1>>, 2> L_ia_before;
                std::array<std::vector<Tensor<double, 2>>, 3> L_iajb_before;
                if (cache_triples) {
                    for (int s = 0; s < 2; ++s) {
                        L_ia_before[s].resize(naocc);
                        for (int i = 0; i < naocc; ++i)
                            if (L_ia[s][i].size() > 0) L_ia_before[s][i] = L_ia[s][i];
                    }
                    for (int ds = 0; ds < 3; ++ds) {
                        L_iajb_before[ds].resize(npair);
                        for (int ij = 0; ij < npair; ++ij)
                            if (L_iajb[ds][ij].size() > 0) L_iajb_before[ds][ij] = L_iajb[ds][ij];
                    }
                }
                // Apply the AA/BB metric before J23^T and before reversing
                // the T1 dressing. AB and the two singles blocks have unit weight.
                std::array<std::vector<Tensor<double, 2>>, 3> L2;
                for (int ds = 0; ds < 3; ++ds) {
                    L2[ds].resize(npair);
                    const bool scale_quarter = (ds == static_cast<int>(DoubleSpinCase::AA) ||
                                                ds == static_cast<int>(DoubleSpinCase::BB));
                    for (int ij = 0; ij < npair; ++ij) {
                        if (lambda_iajb_spin_[ds][ij].size() > 0) {
                            L2[ds][ij] = lambda_iajb_spin_[ds][ij];
                            if (scale_quarter) cg::scale(0.25, &L2[ds][ij]);
                        } else {
                            L2[ds][ij] = Tensor<double, 2>("L2_empty", 0, 0);
                        }
                    }
                }
                cc->Z_ia_ = std::move(L_ia);
                cc->Z_iajb_ = std::move(L_iajb);
                cc->compute_lambda3(F_lmo_pao, lambda_ia_spin_, L2, cc->lambda_iajbkc_, cc->Z_iajbkc_, &lambda3_ints);
                L_ia = std::move(cc->Z_ia_);
                L_iajb = std::move(cc->Z_iajb_);
                rms3 = cc->update_lambda3(0.0);
                if (cache_triples) {
                    for (int s = 0; s < 2; ++s) {
                        L3_ia_cache[s].clear();
                        L3_ia_cache[s].resize(naocc);
                        for (int i = 0; i < naocc; ++i) {
                            if (L_ia[s][i].size() > 0) {
                                L3_ia_cache[s][i] = L_ia[s][i];
                                cg::axpy(-1.0, L_ia_before[s][i], &L3_ia_cache[s][i]);
                            }
                        }
                    }
                    for (int ds = 0; ds < 3; ++ds) {
                        L3_iajb_cache[ds].clear();
                        L3_iajb_cache[ds].resize(npair);
                        for (int ij = 0; ij < npair; ++ij) {
                            if (L_iajb[ds][ij].size() > 0) {
                                L3_iajb_cache[ds][ij] = L_iajb[ds][ij];
                                cg::axpy(-1.0, L_iajb_before[ds][ij], &L3_iajb_cache[ds][ij]);
                            }
                        }
                    }
                }
            } else {
                for (int s = 0; s < 2; ++s)
                    for (int i = 0; i < naocc; ++i)
                        if (L_ia[s][i].size() > 0) cg::axpy(1.0, L3_ia_cache[s][i], &L_ia[s][i]);
                for (int ds = 0; ds < 3; ++ds)
                    for (int ij = 0; ij < npair; ++ij)
                        if (L_iajb[ds][ij].size() > 0) cg::axpy(1.0, L3_iajb_cache[ds][ij], &L_iajb[ds][ij]);
            }
        }
        // Apply (1-P_ij)(1-P_ab) to the ordered AA and BB gradients.
        // The factor of four cancels the Lagrangian metric exactly.
        double rms1 = 0.0, rms2 = 0.0, energy = 0.0;
        for (const auto st : pairs) {
            const int ds = static_cast<int>(st);
            const auto [sigma, tau] = get_spin_pair(st);
            const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
            double_spin_enforcer(L_iajb[ds], st);
#pragma omp parallel for schedule(dynamic, 1) reduction(max : rms2) reduction(+ : energy)
            for (int ij = 0; ij < npair; ++ij) {
                const int ji = ij_to_ji_[ij];
                if (s == t && ij > ji) continue;
                auto& L = L_iajb[ds][ij];
                if (dE_iajb[ds][ij].size() == 0) {
                    L.zero();
                    continue;
                }
                const auto [i, j] = ij_to_i_j_[ij];
                if (s == t) {
                    cg::axpy(-1.0, L_iajb[ds][ji], &L);
                    Tensor<double, 2> L_copy(L);
                    cg::permute("ba <- ab", 1.0, &L, -1.0, L_copy);
                }
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                cg::axpy(1.0, dE_iajb[ds][ij], &L);
                if (s == t && ij != ji) {
                    cg::permute("ba <- ab", 0.0, &L_iajb[ds][ji], 1.0, L);
                }
                const double rms = tensor_rms(L);
                rms2 = std::isfinite(rms) ? std::max(rms2, rms) : std::numeric_limits<double>::infinity();
                energy += (s == t ? 0.5 : 1.0) * cg::dot(dE_iajb[ds][ij], lambda_iajb_spin_[ds][ij]);
            }
        }
        if (include_singles) {
            for (int s = 0; s < 2; ++s) {
                spin_enforcer(L_ia[s], spins[s]);
                for (int i = 0; i < naocc; ++i) {
                    const double rms = tensor_rms(L_ia[s][i]);
                    if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite RO Lambda singles residual.");
                    rms1 = std::max(rms1, rms);
                    if (lambda_ia_spin_[s][i].size() > 0) {
                        energy += cg::dot(lambda_ia_spin_[s][i], dE_ia[s][i]);
                    }
                }
            }
        }
        if (miter == 0) {
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            if (triples)
                outfile->Printf("  @RO-Lambda-CCSDT %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8.2f\n",
                                iter, energy, energy - previous, rms1, rms2, rms3, elapsed.count());
            else
                outfile->Printf("  @RO-Lambda %3d: %16.12f %10.3e %10.3e %10.3e %8.2f\n",
                                iter, energy, energy - previous, rms1, rms2, elapsed.count());
            if (!std::isfinite(energy) || !std::isfinite(rms1 + rms2 + rms3))
                throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSD Lambda iteration.");
            if (std::max({rms1, rms2, rms3}) < options_.get_double("R_CONVERGENCE") &&
                std::abs(energy - previous) < options_.get_double("E_CONVERGENCE")) {
                set_scalar_variable("DLPNO LAMBDA1 MAX RMS", rms1);
                set_scalar_variable("DLPNO LAMBDA2 MAX RMS", rms2);
                if (cc) {
                    set_scalar_variable("DLPNO LAMBDA3 MAX RMS", rms3);
                    set_scalar_variable("DLPNO CCSDT LAMBDA PSEUDOENERGY", energy);
                    for (auto& v : cc->Z_ia_) v.clear();
                    for (auto& v : cc->Z_iajb_) v.clear();
                    for (auto& v : cc->Z_iajbkc_) v.clear();
                    for (auto& v : cc->Z3_packed_) v.clear();
                    for (auto& v : cc->dT_n_ijk_) v.clear();
                    for (auto& row : cc->rho_dbck_cont_lambda_ro_)
                        for (auto& v : row) v.clear();
                }
                lambda_solved_ = true;
                stop_iter = true;
                break;
            }
            if (iter > maxiter) {
                stop_iter = true;
                break;
            }
            previous = energy;
            if (cc && !lambda_dynamic_damping_) {
                cc->update_lambda3(step);
            } else if (cc) {
                // Spin-integrated Matthews (2020), Eqs. (15)-(16), (20)-(26), (31).
                // Only Delta Lambda3 changes the trial U3 at fixed T and Lambda2.
                const double input = partial_energy(L3_ia_cache, L3_iajb_cache, Fia, true);
                decltype(cc->lambda_iajbkc_) increment;
                for (int ts = 0; ts < 4; ++ts) increment[ts].resize(cc->lambda_iajbkc_[ts].size());
                cc->update_lambda3(1.0, &increment);
                cc->Z_ia_ = L3_ia_cache;
                cc->Z_iajb_ = L3_iajb_cache;
                cc->ro_ccsdt_compute_R_iajbkc(F_lmo_pao, cc->Z_iajbkc_, {}, &increment);
                const double output = partial_energy(cc->Z_ia_, cc->Z_iajb_, Fia, true);
                const double accepted = std::min(step, 1.0 - triples_history.damping(input, output));
                for (int ts = 0; ts < 4; ++ts) {
                    for (size_t ijk = 0; ijk < increment[ts].size(); ++ijk) {
                        const auto& dL = increment[ts][ijk];
                        if (dL.size()) cg::axpy(accepted, dL, &cc->lambda_iajbkc_[ts][ijk]);
                        cc->Z_iajbkc_[ts][ijk] = Tensor<double, 3>();
                    }
                }
                for (int s = 0; s < 2; ++s) {
                    accept_lambda3_source(accepted, cc->Z_ia_[s], L3_ia_cache[s]);
                    spin_enforcer(cc->Z_ia_[s], spins[s]);
                    for (int i = 0; i < naocc; ++i)
                        if (L_ia[s][i].size()) cg::axpy(1.0, cc->Z_ia_[s][i], &L_ia[s][i]);
                    cc->Z_ia_[s].clear();
                }
                for (const auto st : pairs) {
                    const int ds = static_cast<int>(st);
                    auto& delta = cc->Z_iajb_[ds];
                    accept_lambda3_source(accepted, delta, L3_iajb_cache[ds]);
                    double_spin_enforcer(delta, st);
                    // Restore (1-Pij)(1-Pab) from the normalized AA/BB projector.
                    if (st != DoubleSpinCase::AB) cc->antisymmetrize_same_spin_doubles(delta);
                    for (int ij = 0; ij < npair; ++ij) {
                        const auto [i, j] = ij_to_i_j_[ij];
                        if (i_j_to_ij_strong_[i][j] < 0 || !delta[ij].size()) continue;
                        cg::axpy(st == DoubleSpinCase::AB ? 1.0 : 4.0, delta[ij], &L_iajb[ds][ij]);
                    }
                    delta.clear();
                }
            }
        }

        // Use precisely the RO right-hand denominators and allowed SOMO ranges.
        if (include_singles)
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < (s ? nbocc : naocc); ++i) {
                    const int ii = i_j_to_ij_[i][i];
                    for (int a = 0; a < n_pno_[ii] - (s ? 0 : nsomo); ++a) {
                        const double D = F_pno_spin_[s][ii](a, a) - (*F_lmo[s])(i, i);
                        if (std::abs(D) > 1.0e-14)
                            lambda_ia_spin_[s][i](a) -= step * L_ia[s][i](a) / D;
                    }
                }
        if (update_lambda2) {
            for (const auto st : pairs) {
                const int ds = static_cast<int>(st);
                const auto [sigma, tau] = get_spin_pair(st);
                const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
#pragma omp parallel for schedule(dynamic, 1)
                for (int ij = 0; ij < npair; ++ij) {
                    const auto [i, j] = ij_to_i_j_[ij];
                    if (dE_iajb[ds][ij].size() == 0 || i_j_to_ij_strong_[i][j] == -1) continue;
                    // Matthews (2020), Sec. 2.3, using the spin-pair pseudoenergy for Lambda-CCSD.
                    double pair_step = step;
                    if (!cc && lambda_dynamic_damping_)
                        pair_step = std::min(step, 1.0 - history[3UL * ij + ds].pair(
                            lambda_iajb_spin_[ds][ij], L_iajb[ds][ij], K_iajb_[ij], F_pno_spin_[s][ij],
                            F_pno_spin_[t][ij], (*F_lmo[s])(i, i) + (*F_lmo[t])(j, j)));
                    for (int a = 0; a < n_pno_[ij] - (s ? 0 : nsomo); ++a)
                        for (int b = 0; b < n_pno_[ij] - (t ? 0 : nsomo); ++b) {
                            const double D = F_pno_spin_[s][ij](a, a) + F_pno_spin_[t][ij](b, b) -
                                             (*F_lmo[s])(i, i) - (*F_lmo[t])(j, j);
                            if (std::abs(D) > 1.0e-14)
                                lambda_iajb_spin_[ds][ij](a, b) -= pair_step * L_iajb[ds][ij](a, b) / D;
                        }
                }
            }
        }
        }  // end miter
        if (stop_iter) break;

        if (disk_diis)
            ccsdt_diis_step(diis, disk_diis, iter);
        else
            diis.step();
    }
    if (!lambda_solved_) throw PSIEXCEPTION("Maximum RO-DLPNO-CCSD Lambda iterations exceeded.");

    diis.reset();
    if (disk_diis) disk_diis->reset_subspace();
    // Schur Level I. Frozen weak pairs and the external MP2 complement
    // use their spin-resolved first-order left amplitudes. Lift into the
    // dedicated large-PNO buffer only for (T)_L and (Q)_L, keeping
    // lambda_iajb_spin_ in the small CC PNO frame matching X_pno_.
    if (schur_ && (algorithm_ == DLPNOMethod::CCSD_T || algorithm_ == DLPNOMethod::CCSDT_Q)) {
        for (int ds = 0; ds < 3; ++ds) {
            std::vector<Tensor<double, 2>> small_completed(npair);
            for (int ij = 0; ij < npair; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];
                const auto& src = (i_j_to_ij_weak_[i][j] != -1) ? T_iajb_spin_[ds][ij] : lambda_iajb_spin_[ds][ij];
                if (src.size() > 0) small_completed[ij] = src;
            }
            lift_doubles(small_completed, lambda_iajb_large_spin_[ds], ds);
        }
    }
}


void DLPNOCCSD::compute_opdm() {

    // Form the local blocks of the unrelaxed, spin-summed CCSD one-particle
    // density from the converged right and left amplitudes (Toth Appendix A,
    // Eqs. A2--A5). compute_ao_opdm() transforms and accumulates these blocks.

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();

    form_goo();

    // Occupied-occupied correlation block (Toth Eq. A2).
    Doo_ = rho_oo_;
    cg::scale(-1.0, &Doo_);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

        Tensor<double, 1> S_tj("S_tj", n_pno_[ii]);
        cg::einsum("a <- ab ; b", 0.0, &S_tj, 1.0, S_PNO(ii, jj), T_ia_[j]);
        Doo_(i, j) -= cg::dot(lambda_ia_[i], S_tj);
    } // end ij

    // Zero out buffers

    // Thread and OMP Parallel Info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    std::vector<std::vector<Tensor<double, 1>>> D_ov_buffer(nthreads);
    for (int thread = 0; thread < nthreads; ++thread) {
        D_ov_buffer[thread].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            D_ov_buffer[thread][i] = Tensor<double, 1>("D_ov_buf", n_pno_[ii]);
            D_ov_buffer[thread][i].zero();
        }
    }

    // Occupied-virtual block, starting with the first term of Toth Eq. A3.
    Dov_.clear();
    Dov_.resize(naocc);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        Dov_[i] = Tensor<double, 1>("Dov", n_pno_[ii]);
        cg::axpby(2.0, T_ia_[i], 0.0, &Dov_[i]);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Toth Eq. A3, second term
        const auto D_ov_temp = tensor_gemm<false, false>(
            tensor_gemm<false, false>(S_PNO(ii, ij), Tt_iajb_[ij]),
            S_PNO(ij, jj));
        cg::einsum("a <- ab ; b", 1.0, &D_ov_buffer[thread][i], 1.0, D_ov_temp, lambda_ia_[j]);

        // Toth Eq. A3, third term
        cg::einsum("a <- ab ; b", 1.0, &D_ov_buffer[thread][i], -rho_oo_(j, i),
                   S_PNO(ii, jj), T_ia_[j]);
    }

    prime_tensor_liveness_tokens(rho_vv_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        for (const int i : lmopair_to_lmos_[mn]) {
            const int ii = i_j_to_ij_[i][i];

            // Toth Eq. A3, fourth term
            // (e_{ii}, 1), (e_{ii}, e_{mn}), (e_{mn}, a_{mn})
            const auto S_mn_ii = S_PNO(mn, ii);
            Tensor<double, 1> t_mn("t_mn", n_pno_[mn]);
            Tensor<double, 1> rho_t("rho_t", n_pno_[mn]);
            cg::einsum("e <- ep ; p", 0.0, &t_mn, 1.0, S_mn_ii, T_ia_[i]);
            cg::einsum("a <- ea ; e", 0.0, &rho_t, 1.0, rho_vv_[mn], t_mn);
            cg::einsum("p <- ap ; a", 1.0, &D_ov_buffer[thread][i], -1.0, S_mn_ii, rho_t);
        } // end i
    } // end mn

    for (int i = 0; i < naocc; ++i) {
        for (int thread = 0; thread < nthreads; ++thread) {
            cg::axpy(1.0, D_ov_buffer[thread][i], &Dov_[i]);
        } // end thread
    } // end int i

    Dvv_pair_.clear();
    Dvv_pair_.resize(n_lmo_pairs);
    // Pair-resolved virtual-virtual block rho^VV_ij (Toth Eq. A4).
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        Dvv_pair_[ij] = rho_vv_[ij];
    }

    Dvv_singles_.clear();
    Dvv_singles_.resize(naocc);
    // Singles contribution to the virtual-virtual block (Toth Eq. A5).
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        Dvv_singles_[i] = Tensor<double, 2>("Dvv_singles", n_pno_[ii], n_pno_[ii]);
        cg::einsum("ab <- a ; b", 0.0, &Dvv_singles_[i], 1.0, T_ia_[i], lambda_ia_[i]);
    } // end i

} // end function

SharedMatrix DLPNOCCSD::compute_ao_opdm() {
    if (!lambda_solved_) {
        throw PSIEXCEPTION("The DLPNO-CCSD Lambda equations must be solved before forming the OPDM.");
    }

    compute_opdm();

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    // Assemble the AO density whose one-electron contraction gives Toth
    // Eq. A1. Begin with the spin-summed density of the *current* occupied orbitals.
    // For Brueckner calculations C_lmo_ has been rotated away from the SCF
    // reference, so rebuilding this block from reference C_occ would give an
    // inconsistent OEProp density.
    auto D_ao = tensor_gemm<false, true>(C_lmo_, C_lmo_, "D_ao");
    cg::scale(2.0, &D_ao);
    auto C_core = reference_wavefunction_->Ca_subset("AO", "FROZEN_OCC");
    if (C_core->ncol() > 0) {
        const auto C_core_t = matrix_to_tensor(*C_core, "C_core");
        const auto D_core = tensor_gemm<false, true>(C_core_t, C_core_t);
        cg::axpy(2.0, D_core, &D_ao);
    }

    // Correlated occupied-occupied block (Toth Eq. A2).
    cg::axpy(1.0, tensor_project(C_lmo_, Doo_, false), &D_ao);

    // Toth Eqs. A4 and A5. Scatter X_ij D_ij X_ij^T in the pair PAOs
    // before applying the common C_pao transformation. The ii pair also
    // carries the singles density. Both orientations of ij contribute.
    const size_t npao = C_pao_.dim(1);
    Tensor<double, 2> D_pao("PAO virtual density", npao, npao);
    D_pao.zero();
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& paos = lmopair_to_paos_[ij];
        auto D_pair = tensor_project(X_pno_[ij], Dvv_pair_[ij], false);
        if (i == j) cg::axpy(1.0, tensor_project(X_pno_[ij], Dvv_singles_[i], false), &D_pair);
        for (size_t u = 0; u < paos.size(); ++u)
            for (size_t v = 0; v < paos.size(); ++v)
                D_pao.data()[paos[u] * npao + paos[v]] += D_pair.data()[u * paos.size() + v];
    }
    const auto C_D = tensor_gemm<false, false>(C_pao_, D_pao);
    cg::gemm<false, true>(1.0, C_D, C_pao_, 1.0, &D_ao);

    // Toth Eq. A3 and the opposite-direction Lambda1 block. Hermitize
    // after the common AO transformation as for the virtual density.
    Tensor<double, 2> D_ip("LMO-PAO density", naocc, npao);
    D_ip.zero();
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        Tensor<double, 1> Dov_total(Dov_[i]);
        cg::axpy(1.0, lambda_ia_[i], &Dov_total);
        const auto& paos = lmopair_to_paos_[ii];
        Tensor<double, 1> D_i("D_i", paos.size());
        cg::einsum("u <- ua ; a", 0.0, &D_i, 1.0, X_pno_[ii], Dov_total);
        for (size_t u = 0; u < paos.size(); ++u) D_ip.data()[i * npao + paos[u]] += D_i.data()[u];
    }
    const auto D_imu = tensor_gemm<false, true>(D_ip, C_pao_);
    cg::gemm<false, false>(1.0, C_lmo_, D_imu, 1.0, &D_ao);

    Tensor<double, 2> D_sym("D_sym", D_ao.dim(0), D_ao.dim(1));
    cg::permute("mn <- mn", 0.0, &D_sym, 0.5, D_ao);
    cg::permute("mn <- nm", 1.0, &D_sym, 0.5, D_ao);
    auto D_ao_mat = tensor_to_matrix(D_sym, "DLPNO-CCSD spin-summed AO OPDM");
    set_array_variable("DLPNO-CCSD AO OPDM", D_ao_mat);
    return D_ao_mat;
}

} // end dlpno
} // end psi
