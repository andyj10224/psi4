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

#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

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

void DLPNOCCSD::estimate_lambda_memory(bool include_singles, int nthreads) const {
    const bool transpose = schur_ || lambda_includes_triples();
    const size_t naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    size_t singles = 0, doubles = 0, beta = 0, F_vv = 0, gamma_delta = 0;
    size_t vvv = 0, ov = 0, delta_imae = 0, F_knia = 0, projected_t1 = 0;
    size_t overlap_buffer = 0, alpha_buffer = 0, df_buffer = 0;

#pragma omp parallel for reduction(+ : singles, doubles, beta, F_vv, gamma_delta, vvv, ov, delta_imae, F_knia, projected_t1) \
    reduction(max : overlap_buffer, alpha_buffer, df_buffer)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t npno_ij = n_pno_[ij], nlmo_ij = lmopair_to_lmos_[ij].size();
        const size_t npno_ii = n_pno_[i_j_to_ij_[i][i]], npno_jj = n_pno_[i_j_to_ij_[j][j]];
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
                if (i_j_to_ij_strong_[i][j] >= 0) gamma_delta += 2 * npno_ij * n_pno_[i_j_to_ij_[j][n]];
            } else {
                gamma_delta += npno_ij * (n_pno_[i_j_to_ij_[j][n]] + n_pno_[i_j_to_ij_[n][i]]);
            }
            if (include_singles && !transpose) F_knia += n_pno_[i_j_to_ij_[n][n]];
            if (low_memory_overlap_) paos = merge_lists(paos, lmo_to_paos_[n]);
        }
        // Disk-backed QIA and QAB are unpacked into per-thread matrices.
        const size_t naux_ij = lmopair_to_ribfs_[ij].size();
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
            const size_t v = n_pno_[i_j_to_ij_[i][j]];
            response += v * v;
        }
    }
    const size_t lambda1 = vvv + ov + delta_imae + F_knia + projected_t1;
    const size_t fixed = beta + gamma_delta + F_vv + naocc * naocc;
    // Lambda2, barred Lambda2, both residual blocks, rho^VV and rho^OO.
    // In the exact transpose these become Lambda2, L2, dU, dGamma, dDelta and dFkj.
    const size_t iter = 5 * doubles + naocc * naocc + singles +
                        (include_singles ? singles + (transpose ? doubles : nthreads * singles) : 0);
    const size_t vectors = 2 * (doubles + (include_singles ? singles : 0));
    const size_t diis = vectors * options_.get_int("DIIS_MAX_VECS");
    const size_t scratch = nthreads * (alpha_buffer + overlap_buffer + df_buffer);
    const size_t total = lambda1 + fixed + iter + response + diis + std::max(vectors, scratch);

    // 1 GB = 1000^3 = 10^9 Bytes
    constexpr double gb = sizeof(double) * 1.e-9;
    outfile->Printf("  ==> Lambda DLPNO-CCSD Memory Estimate <==\n\n");
    outfile->Printf("    S(ij,kl) overlaps                 : %s\n", low_memory_overlap_ ? "semi-direct" : "stored");
    outfile->Printf("    Lambda1 intermediates             : %8.3f [GB]\n", lambda1 * gb);
    if (!transpose) outfile->Printf("      Three-virtual blocks            : %8.3f [GB]\n", vvv * gb);
    outfile->Printf("    Fock, beta, gamma and delta       : %8.3f [GB]\n", fixed * gb);
    outfile->Printf("    Amplitudes, residuals and density : %8.3f [GB]\n", iter * gb);
    if (transpose) outfile->Printf("    Pair and singles sources          : %8.3f [GB]\n", response * gb);
    outfile->Printf("    In-core DIIS history (full)       : %8.3f [GB]\n", diis * gb);
    outfile->Printf("    Flattened DIIS vectors            : %8.3f [GB]\n", vectors * gb);
    outfile->Printf("    Alpha and overlap setup           : %8.3f [GB]\n", nthreads * (alpha_buffer + overlap_buffer) * gb);
    outfile->Printf("    Disk integral buffers             : %8.3f [GB]\n", nthreads * df_buffer * gb);
    outfile->Printf("    Additional Lambda1/2 storage      : %8.3f [GB]\n", total * gb);
    outfile->Printf("    Includes the larger of DIIS packing and workspace for %d threads.\n", nthreads);
    outfile->Printf("    Excludes resident CCSD data, other temporaries and allocator overhead.\n\n");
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
    rho_oo_ = std::make_shared<Matrix>("rho_oo", naocc, naocc);

#pragma omp parallel for schedule(dynamic, 1)
    for (int nk = 0; nk < n_lmo_pairs; ++nk) {
        const auto& [n, k] = ij_to_i_j_[nk];

        double rho_nk = 0.0;
        for (const int m : lmopair_to_lmos_[nk]) {
            const int mn = i_j_to_ij_[m][n], mk = i_j_to_ij_[m][k];

            // Transform amplitude from domain of mk to mn [S(e_{mn}, e_{mk}) T_{mk}^{e_{mk} f_{mk}} S(f_{mk}, f_{mn})]
            auto T_mk_to_mn = linalg::triplet(S_PNO(mn, mk), T_iajb_[mk], S_PNO(mk, mn)); // (e_{mn}, f_{mn})

            // \rho^{OO}_{nk} += \lambda_{mn}^{e_{mn} f_{mn}} T_mk_to_mn(e_{mn} f_{mn})
            rho_nk += lambda_iajb_[mn]->vector_dot(T_mk_to_mn);
        } // end m
        rho_oo_->set(n, k, rho_nk);
    } // end nk

    // \rho^{VV}_{f_{mn} c{mn}} = \sum_{e_{mn}} \lambda_{mn}^{e_{mn} f_{mn}} T_{mn}^{e_{mn} c_{mn}}
    rho_vv_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        rho_vv_[mn] = linalg::doublet(lambda_iajb_[mn], T_iajb_[mn], true, false);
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

    if (include_singles && !schur_ && !lambda_includes_triples()) compute_lambda1_intermediates();

    time_start = std::chrono::steady_clock::now();

    beta_ = compute_beta();
    const auto gamma = compute_gamma();
    const auto delta = compute_delta();

    print_lambda_intermediate("beta, gamma, delta", "76-78", "82-84", time_start);

    time_start = std::chrono::steady_clock::now();

    // Reuse the right-hand doubly transformed virtual Fock matrix (Jiang Eq. 85).
    F_vv_double_tilde_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        if (i > j) continue; // Only compute for upper triangle pairs, since F_vv_double_tilde_[ij] = F_vv_double_tilde_[ji]

        F_vv_double_tilde_[ij] = Fab_[ij]->clone();
        std::vector<int> pair_ext_domain;
        const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

        for (const int k : lmopair_to_lmos_[ij]) {

            for (const int l : lmopair_to_lmos_[ij]) {
                const int kl = i_j_to_ij_[k][l];
                if (kl == -1) continue;

                const auto S_ij_kl = S_PNO(ij, kl, S_ij, pair_ext_domain);
                const auto U_K_kl = linalg::doublet(Tt_iajb_[kl], K_iajb_[kl], false, true);
                F_vv_double_tilde_[ij]->subtract(linalg::triplet(S_ij_kl, U_K_kl, S_ij_kl, false, false, true));

            } // end l
        } // end k
    } // end ij

    print_lambda_intermediate("F''(a,b)", "79", "85", time_start);

    time_start = std::chrono::steady_clock::now();

    // Reuse the right-hand doubly transformed occupied Fock matrix (Jiang Eq. 86).
    F_im_double_tilde_ = compute_Fkj_double_tilde();

    print_lambda_intermediate("F''(i,m)", "80", "86", time_start);

    time_start = std::chrono::steady_clock::now();

    if (schur_ || lambda_includes_triples()) {
        // Preserve the exact right-hand projection order for C and D
        // (Jiang Eqs. 78--79). These products are fixed during the adjoint solve.
        gamma_ij_n_.resize(n_lmo_pairs);
        delta_ij_n_.resize(n_lmo_pairs);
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
                auto G = linalg::triplet(S_PNO(ij, ki), gamma[ki], S_PNO(ki, kj));
                G->add(J_ikac_non_proj_[ij][m]);
                gamma_ij_n_[ij][m] = G;
                auto D = linalg::triplet(S_PNO(ij, ik), delta[ik], S_PNO(ik, jk));
                D->axpy(2.0, K_iakc_non_proj_[ij][m]);
                D->subtract(J_ikac_non_proj_[ij][m]);
                delta_ij_n_[ij][m] = D;
            }
        }
        print_lambda_intermediate("Local C and D contractions", "transpose", "78-79", time_start);
        return;
    }

    // Combine Eqs. 82 and 83 with the higher-order doubles-residual intermediates
    // (Toth Eqs. 103 and 105) before contracting with Lambda2 in Eqs. 106 and 107.
    gamma_ij_n_.resize(n_lmo_pairs);
    delta_ij_n_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        const int nlmo_ij = lmopair_to_lmos_[ij].size();

        gamma_ij_n_[ij].resize(nlmo_ij);
        delta_ij_n_[ij].resize(nlmo_ij);

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int jn = i_j_to_ij_[j][n];

            gamma_ij_n_[ij][n_ij] = std::make_shared<Matrix>(n_pno_[jn], n_pno_[ij]);
            gamma_ij_n_[ij][n_ij]->zero();

            for (const int k : lmopair_to_lmos_[ij]) {
                const int kn = i_j_to_ij_[k][n], ik = i_j_to_ij_[i][k];
                if (kn == -1) continue;

                auto T_kn = linalg::triplet(S_PNO(jn, kn), T_iajb_[kn], S_PNO(kn, ik));
                auto K_ik = linalg::doublet(K_iajb_[ik], S_PNO(ik, ij));

                gamma_ij_n_[ij][n_ij]->add(linalg::doublet(T_kn, K_ik));

            } // end k

            // Toth Eq. 88a. Add the non-projected integral contribution before contracting
            // with the barred Lambda doubles. Eq. 88b subtracts half of Eq. 103 here.
            const int nj = ij_to_ji_[jn], in = i_j_to_ij_[i][n];
            const int i_nj = lmopair_to_lmos_dense_[nj][i];
            auto gamma_ij_n = linalg::triplet(S_PNO(nj, in), gamma[in], S_PNO(in, ij));
            gamma_ij_n->add(J_ikac_non_proj_[nj][i_nj]);
            gamma_ij_n->axpy(-0.5, gamma_ij_n_[ij][n_ij]);
            gamma_ij_n_[ij][n_ij] = gamma_ij_n;
        } // end n_ij

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int ni = i_j_to_ij_[n][i];

            delta_ij_n_[ij][n_ij] = std::make_shared<Matrix>(n_pno_[ni], n_pno_[ij]);
            delta_ij_n_[ij][n_ij]->zero();

            for (const int k : lmopair_to_lmos_[ij]) {
                const int nk = i_j_to_ij_[n][k], kj = i_j_to_ij_[k][j];
                if (nk == -1) continue;

                auto U_nk = linalg::triplet(S_PNO(ni, nk), Tt_iajb_[nk], S_PNO(nk, kj));
                auto L_kj = linalg::doublet(L_iajb_[kj], S_PNO(kj, ij));

                delta_ij_n_[ij][n_ij]->add(linalg::doublet(U_nk, L_kj));
            } // end k

            // Toth Eq. 89a and its higher-order partner, Toth Eq. 89b (half of Eq. 105).
            const int nj = i_j_to_ij_[n][j], j_ni = lmopair_to_lmos_dense_[ni][j];
            /// [ij][k_ij] => (i a_{ij} | k c_{kj})
            /// [ij][k_ij] => (i k | a_{ij} c_{kj})

            /// [ni][j_ni] => (n a_{ni} | j c_{ji})

            /// (n f_{ni} | j b_{ij})
            // Clone because the following spin adaptation must not mutate the
            // stored non-projected integral block.
            auto delta_ij_n = K_iakc_non_proj_[ni][j_ni]->clone();
            delta_ij_n->scale(2.0);
            /// (n j | f_{ni} b_{ij})
            delta_ij_n->subtract(J_ikac_non_proj_[ni][j_ni]);
            delta_ij_n->add(linalg::triplet(S_PNO(ni, nj), delta[nj], S_PNO(nj, ij))); // (f_{ni}, b_{ij})
            delta_ij_n->axpy(0.5, delta_ij_n_[ij][n_ij]);
            delta_ij_n_[ij][n_ij] = delta_ij_n;
        }
    } // end ij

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

    // Toth Eq. 59 (\widetilde{\widetilde{K}}_{m a_{ii}}^{e_{mi} f_{mi}})
    K_maef_dt_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mi = 0; mi < n_lmo_pairs; ++mi) {
        const auto& [m, i] = ij_to_i_j_[mi];
        const int ii = i_j_to_ij_[i][i];

        const int naux_mi = lmopair_to_ribfs_[mi].size();
        const int nlmo_mi = lmopair_to_lmos_[mi].size();
        const int npno_mi = n_pno_[mi];

        const auto& q_vo_t1 = i_Qa_t1_[mi];
        const auto& q_oo_t1 = i_Qk_t1_[mi];
        const auto q_ov = QIA_PNO(mi);
        const auto q_vv = QAB_PNO(mi);

        K_maef_dt_[mi] = std::make_shared<Matrix>(npno_mi, npno_mi * npno_mi); // (a_{mi}, e_{mi} f_{mi}) -> (a_{ii}, e_{mi} f_{mi}) later
        K_maef_dt_[mi]->zero();

        // Toth Eq. 59a: +\widetilde{B}^{Q_mi}_{e_mi m}\widetilde{B}^{Q_mi}_{f_mi a_mi}S^{a_mi}_{a_ii}

        for (int q_mi = 0; q_mi < naux_mi; ++q_mi) {
            auto q_vv_t1 = q_vv[q_mi]->clone();
            q_vv_t1->subtract(linalg::doublet(T_n_ij_[mi], q_ov[q_mi], true, false)); // (k_{mi}, f_{mi}) (k_{mi}, a_{mi})

            for (int a_mi = 0; a_mi < n_pno_[mi]; ++a_mi) {
                for (int e_mi = 0; e_mi < n_pno_[mi]; ++e_mi) {
                    for (int f_mi = 0; f_mi < n_pno_[mi]; ++f_mi) {
                        (*K_maef_dt_[mi])(a_mi, e_mi * n_pno_[mi] + f_mi) += (*q_vv_t1)(f_mi, a_mi) * (*q_vo_t1)(q_mi, e_mi);
                    } // end f_mi
                } // end e_mi
            } // end a_ii
        } // end q_mi

        std::vector<int> pair_ext_domain;
        const auto S_mi = half_transform_overlap(mi, pair_ext_domain);
        // Toth Eq. 59b: +(S T_kl S)^{e_mi f_mi}\widetilde{B}^{Q_mi}_{k_mi m}
        // B^{Q_mi}_{l_mi a_mi}S^{a_mi}_{a_ii}
        for (int k_mi = 0; k_mi < nlmo_mi; ++k_mi) {
            const int k = lmopair_to_lmos_[mi][k_mi];

            // \widetilde{B}^{Q_{mi}}_{k_{mi} m} B^{Q_{mi}}_{l_{mi} a_{mi}}
            auto g_tilde_kmla = std::make_shared<Matrix>(nlmo_mi, npno_mi);
            for (int q_mi = 0; q_mi < naux_mi; ++q_mi)
                g_tilde_kmla->axpy((*q_oo_t1)(q_mi, k_mi), q_ov[q_mi]);

            for (int l_mi = 0; l_mi < nlmo_mi; ++l_mi) {
                const int l = lmopair_to_lmos_[mi][l_mi], kl = i_j_to_ij_[k][l];
                if (kl == -1 || n_pno_[kl] == 0) continue;
                const auto S_mi_kl = S_PNO(mi, kl, S_mi, pair_ext_domain);
                const auto T_kl_to_mi = linalg::triplet(S_mi_kl, T_iajb_[kl], S_mi_kl, false, false, true);

                for (int a_mi = 0; a_mi < npno_mi; ++a_mi) {
                    const double g_kmla = (*g_tilde_kmla)(l_mi, a_mi);
                    for (int e_mi = 0; e_mi < npno_mi; ++e_mi) {
                        for (int f_mi = 0; f_mi < npno_mi; ++f_mi)
                            (*K_maef_dt_[mi])(a_mi, e_mi * npno_mi + f_mi) += g_kmla * (*T_kl_to_mi)(e_mi, f_mi);
                    }
                }
            } // end l_mi
        } // end k_mi

        // Project the common free index of Eqs. 59a and 59b once:
        // (S^{a_{ii}}_{a_{mi}}) * B^{Q_{mi}}_{l_{mi}a_{mi}} -> (a_{ii}, 1)
        K_maef_dt_[mi] = linalg::doublet(S_PNO(ii, mi), K_maef_dt_[mi]); // (a_{mi}, e_{mi} f_{mi}) -> (a_{ii}, e_{mi} f_{mi})

        for (int k_mi = 0; k_mi < nlmo_mi; ++k_mi) {
            const int k = lmopair_to_lmos_[mi][k_mi];
            const int k_ii = lmopair_to_lmos_dense_[ii][k];
            const int mk = i_j_to_ij_[m][k];

            // Toth Eq. 59c: -(S T_mk S)^{e_mi f_mi} \overline{F}_{k_ii a_ii}

            const auto S_mi_mk = S_PNO(mi, mk);
            const auto T_mk_to_mi = linalg::triplet(S_mi_mk, T_iajb_[mk], S_mi_mk, false, false, true);

            for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                for (int e_mi = 0; e_mi < n_pno_[mi]; ++e_mi) {
                    for (int f_mi = 0; f_mi < n_pno_[mi]; ++f_mi) {
                        (*K_maef_dt_[mi])(a_ii, e_mi * npno_mi + f_mi) -=
                            (*Fkc_bar_[ii])(k_ii, a_ii) * (*T_mk_to_mi)(e_mi, f_mi);
                        // Earlier draft (the repeated Fock factor is absent in Eq. 59c):
                        // (*K_maef_dt_[mi])(a_ii, e_mi * npno_mi + f_mi) -= (*Fkc_bar_[ii])(k_ii, a_ii) * (*T_mk_to_mi)(e_mi, f_mi) * (*Fkc_bar_[ii])(k_ii, a_ii);
                    } // end f_mi
                } // end e_mi
            } // end a_ii
        } // end k_mi
    } // end mi

    print_lambda_intermediate("K''(ma,ef)", "59", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 60: \widetilde{\widetilde{K}}_{e_mn i}^{mn}

    K_eimn_dt_.resize(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];
        const int nm = ij_to_ji_[mn];

        const int naux_mn = lmopair_to_ribfs_[mn].size();

        const auto q_vv = QAB_PNO(mn);
        const auto q_ov = QIA_PNO(mn);
        const auto& q_vo_t1 = i_Qa_t1_[mn];
        const auto& q_oo_t1 = i_Qk_t1_[nm];

        // Toth Eq. 60a: +\widetilde{B}^{Q_mn}_{e_mn m}\widetilde{B}^{Q_mn}_{i_mn n}
        K_eimn_dt_[mn] = linalg::doublet(q_vo_t1, q_oo_t1, true, false); // (Q, e) (Q, i) -> (e, i)

        for (int q_mn = 0; q_mn < naux_mn; ++q_mn) {
            auto q_vv_t1 = q_vv[q_mn]->clone();
            q_vv_t1->subtract(linalg::doublet(T_n_ij_[mn], q_ov[q_mn], true, false)); // (k_{mi}, f_{mi}) (k_{mi}, a_{mi})

            // Toth Eq. 60b: +\widetilde{B}^{Q_mn}_{e_mn c_mn}T_mn^{c_mn d_mn}B^{Q_mn}_{i_mn d_mn}
            K_eimn_dt_[mn]->add(linalg::triplet(q_vv_t1, T_iajb_[mn], q_ov[q_mn], false, false, true)); // (e, c) (c, d) (i, d) -> (e, i)
        } // end q_mn

        // Toth Eq. 60c: +T_mn^{e_mn c_mn}\overline{F}_{i_mn c_mn}
        const int mn_idx = (m < n) ? mn : nm;
        K_eimn_dt_[mn]->add(linalg::doublet(T_iajb_[mn], Fkc_bar_[mn_idx], false, true)); // (e, c) (i, c) -> (e, i)
    } // end mn

    print_lambda_intermediate("K''(ei,mn)", "60", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 61: \overline{M}_{k a_ii}^{c_ki e_ki}
    M_kace_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];

        M_kace_bar_[ki] = std::make_shared<Matrix>(n_pno_[ki], n_pno_[ki] * n_pno_[ki]);

        for (int a_ki = 0; a_ki < n_pno_[ki]; ++a_ki) {
            for (int c_ki = 0; c_ki < n_pno_[ki]; ++c_ki) {
                for (int e_ki = 0; e_ki < n_pno_[ki]; ++e_ki) {
                    double val = 2.0 * K_ivvv_[ki]->get(c_ki, a_ki * n_pno_[ki] + e_ki) - K_ivvv_[ki]->get(a_ki, c_ki * n_pno_[ki] + e_ki);
                    M_kace_bar_[ki]->set(a_ki, c_ki * n_pno_[ki] + e_ki, val);
                    // (*M_kace_bar_[ki])(a_ki, c_ki * n_pno_[ki] + e_ki) = 2.0 * (*K_ivvv_[ki])(c_ki, a_ki * n_pno_[ki] + e_ki)
                            // - (*K_ivvv_[ki])(a_ki, c_ki * n_pno_[ki] + e_ki);
                } // end e_ki
            } // end c_i
        } // end a_ki

        M_kace_bar_[ki] = linalg::doublet(S_PNO(ii, ki), M_kace_bar_[ki]);

        for (const int l : lmopair_to_lmos_[ki]) {
            const int lk = i_j_to_ij_[l][k], ll = i_j_to_ij_[l][l];

            auto L_lk_to_ii_ki = linalg::triplet(S_PNO(lk, ii), L_iajb_[lk], S_PNO(lk, ki), true, false, false);
            auto T_l_ki = linalg::doublet(S_PNO(ki, ll), T_ia_[l]);

            for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                for (int c_ki = 0; c_ki < n_pno_[ki]; ++c_ki) {
                    for (int e_ki = 0; e_ki < n_pno_[ki]; ++e_ki) {
                        double val = -L_lk_to_ii_ki->get(a_ii, c_ki) * T_l_ki->get(e_ki, 0)
                            + M_kace_bar_[ki]->get(a_ii, c_ki * n_pno_[ki] + e_ki);
                        M_kace_bar_[ki]->set(a_ii, c_ki * n_pno_[ki] + e_ki, val);
                        // (*M_kace_bar_[ki])(a_ii, c_ki * n_pno_[ki] + e_ki) -= (*L_lk_to_ii_ki)(a_ii, c_ki) * (*T_l_ki)(e_ki, 0);
                    } // end e_ki
                } // end c_ki
            } // end a_ki
        } // end l

    } // end ki

    print_lambda_intermediate("M-bar(ka,ce)", "61", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 62: \overline{M}_{mk}^{i c_mk}
    M_mkic_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mk = 0; mk < n_lmo_pairs; ++mk) {
        const auto& [m, k] = ij_to_i_j_[mk];
        const int mm = i_j_to_ij_[m][m];

        const int nlmo_mk = lmopair_to_lmos_[mk].size();

        M_mkic_bar_[mk] = K_mibj_[mk]->clone();
        M_mkic_bar_[mk]->scale(2.0);
        M_mkic_bar_[mk]->subtract(J_ijmb_[mk]);

        for (int i_mk = 0; i_mk < nlmo_mk; ++i_mk) {
            const int i = lmopair_to_lmos_[mk][i_mk];
            const int ik = i_j_to_ij_[i][k];

            auto T_m_ik = linalg::doublet(S_PNO(ik, mm), T_ia_[m]); // (f_ik, 1)

            const auto M_ic_mk = linalg::triplet(T_m_ik, L_iajb_[ik], S_PNO(ik, mk), true, false, false);

            for (int c_mk = 0; c_mk < n_pno_[mk]; ++c_mk) {
                double val = M_ic_mk->get(0, c_mk) + M_mkic_bar_[mk]->get(i_mk, c_mk);
                M_mkic_bar_[mk]->set(i_mk, c_mk, val);
                // (*M_mkic_bar_[mk])(i_mk, c_mk) += (*M_ic_mk)(0, c_mk);
            }
        } // end i_mk
    } // end mk

    print_lambda_intermediate("M-bar(mk,ic)", "62", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 63: \overline{J}_{km}^{i c_km}
    // \overline{J}_{km}^{ic} = (km | i c_{km}) + \widetilde{T}_{m}^{f_{ki}} (k f_{ki} | i c_{ki})
    //  S_{c_{ki}}^{c_{km}}
    J_kmic_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int km = 0; km < n_lmo_pairs; ++km) {
        const auto& [k, m] = ij_to_i_j_[km];
        const int mm = i_j_to_ij_[m][m];

        J_kmic_bar_[km] = J_ijmb_[km]->clone();

        for (int i_km = 0; i_km < lmopair_to_lmos_[km].size(); ++i_km) {
            const int i = lmopair_to_lmos_[km][i_km];
            const int ki = i_j_to_ij_[k][i];

            auto T_m_ki = linalg::doublet(S_PNO(ki, mm), T_ia_[m]);
            auto J_kmic_temp = linalg::triplet(T_m_ki, K_iajb_[ki], S_PNO(ki, km), true, false, false); // a column vector of dimension (1, n_pno_[km])

            for (int c_km = 0; c_km < n_pno_[km]; ++c_km) {
                double val = J_kmic_temp->get(0, c_km) + J_kmic_bar_[km]->get(i_km, c_km);
                J_kmic_bar_[km]->set(i_km, c_km, val);
                // (*J_kmic_bar_[km])(i_km, c_km) += (*J_kmic_temp)(0, c_km);
            } // end c_km
        } // end i_km
    } // end km

    print_lambda_intermediate("J-bar(km,ic)", "63", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 64: \overline{J}_{k a_ii}^{e_ki c_ki}
    // \overline{J}_{ka_{ii}}^{e_{ki}c_{ki}} = S^{a_{ii}}_{a_{ki}} (ka_{ki}|e_{ki}c_{ki}) -
    // S_{a_{ii}}^{a_{kl}} (k a_{kl} | l c_{kl}) S_{c_{kl}}^{c_{ki}} \widetilde{T}_{l}^{e_{ki}}
    J_kaec_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ki = 0; ki < n_lmo_pairs; ++ki) {
        const auto& [k, i] = ij_to_i_j_[ki];
        const int ii = i_j_to_ij_[i][i];

        J_kaec_bar_[ki] = linalg::doublet(S_PNO(ii, ki), K_ivvv_[ki]); // (a, e * c)

        for (const int l : lmopair_to_lmos_[ki]) {
            const int kl = i_j_to_ij_[k][l], ll = i_j_to_ij_[l][l];

            // S_{a_{ii}}^{a_{kl}} (k a_{kl} | l c_{kl}) S_{c_{kl}}^{c_{ki}}
            auto K_kl_to_ii_ki = linalg::triplet(S_PNO(kl, ii), K_iajb_[kl], S_PNO(kl, ki), true, false, false);
            auto T_l_ki = linalg::doublet(S_PNO(ki, ll), T_ia_[l]); // \widetilde{T}_{l}^{e_{ki}} (Jiang Eq. 70)

            for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                for (int e_ki = 0; e_ki < n_pno_[ki]; ++e_ki) {
                    for (int c_ki = 0; c_ki < n_pno_[ki]; ++c_ki) {
                        double val = J_kaec_bar_[ki]->get(a_ii, e_ki * n_pno_[ki] + c_ki) - K_kl_to_ii_ki->get(a_ii, c_ki) * T_l_ki->get(e_ki, 0);
                        J_kaec_bar_[ki]->set(a_ii, e_ki * n_pno_[ki] + c_ki, val);
                    } // end c_ki
                } // end e_ki
            } // end a_ii

        } // end l
    } // end for ki

    print_lambda_intermediate("J-bar(ka,ec)", "64", "-", time_start);

    // Toth Eq. 65 (previous code label: Eq. 33). This three-virtual intermediate and its matching
    // residual contraction are retained below as documentation but disabled;
    // the active factorized Eq. 68a contraction avoids storing it.
    /*
    F_fcia_hat_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];

        const int naux_mn = lmopair_to_ribfs_[mn].size();
        const int nlmo_mn = lmopair_to_lmos_[mn].size();
        const int npno_mn = n_pno_[mn];

        F_fcia_hat_[mn].resize(nlmo_mn);

        auto qia_mn = QIA_PNO(mn); // naux_mn * (nlmo_mn, npno_mn)
        auto qab_mn = QAB_PNO(mn); // naux_mn * (npno_mn, npno_mn)

        SharedMatrix F_fcia_temp = std::make_shared<Matrix>("F_fcia_temp", nlmo_mn * npno_mn, npno_mn * npno_mn);

        // Eq 33a and b
        // TODO: Add tilde to B^{Q}_{fc} term
        for (int q_mn = 0; q_mn < naux_mn; ++q_mn) {
            auto q_vv = qab_mn[q_mn]->clone(); // (npno_mn, npno_mn)
            const auto& q_ov = qia_mn[q_mn]; // (nlmo_mn, npno_mn)

            // This performs a "T1-dressing" on Qvv,
            // B^{Q_{mn}}_{f_{mn}c_{mn}} -= \widetilde{T}_{k_{mn}}^{f_{mn}} B^{Q_{mn}}_{k_{mn}c_{mn}}
            q_vv->subtract(linalg::doublet(T_n_ij_[mn], q_ov, true, false));

            for (int i_mn = 0; i_mn < nlmo_mn; ++i_mn) {
                for (int a_mn = 0; a_mn < npno_mn; ++a_mn) {
                    for (int f_mn = 0; f_mn < npno_mn; ++f_mn) {
                        for (int c_mn = 0; c_mn < npno_mn; ++c_mn) {
                            double val = 2.0 * q_vv->get(f_mn, c_mn) * q_ov->get(i_mn, a_mn) - q_vv->get(f_mn, a_mn) * q_ov->get(i_mn, c_mn);
                            F_fcia_temp->set(i_mn * npno_mn + a_mn, f_mn * npno_mn + c_mn,
                                                F_fcia_temp->get(i_mn * npno_mn + a_mn, f_mn * npno_mn + c_mn) + val);
                        } // end c_mn
                    } // end f_mn
                } // end a_mn
            } // end i_mn
        }

        // Change the dimensions of F_fcia_temp to be (i_mn, a_mn * f_mn * c_mn)
        F_fcia_temp->reshape(nlmo_mn, npno_mn * npno_mn * npno_mn); // (i_mn, a_mn * f_mn * c_mn)

        // Package it up into F_fcia_hat_[mn][i_mn]
        for (int i_mn = 0; i_mn < nlmo_mn; ++i_mn) {
            const int i = lmopair_to_lmos_[mn][i_mn];
            const int ii = i_j_to_ij_[i][i];

            // This is the slice of F_fcia_temp corresponding to the current i_mn
            F_fcia_hat_[mn][i_mn] = submatrix_rows(*F_fcia_temp, std::vector<int>(1, i_mn)); // (1, a_mn * f_mn * c_mn)
            F_fcia_hat_[mn][i_mn]->reshape(npno_mn, npno_mn * npno_mn); // (a_mn, f_mn * c_mn)
            F_fcia_hat_[mn][i_mn] = linalg::doublet(S_PNO(ii, mn), F_fcia_hat_[mn][i_mn]); // (a_ii, f_mn * c_mn)
        } // end i_mn
    } // end mn
     */

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 66a (previous code label: Eq. 34a)
    F_knia_hat_.resize(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int kn = 0; kn < n_lmo_pairs; ++kn) {
        const int nk = ij_to_ji_[kn];

        const int nlmo_kn = lmopair_to_lmos_[kn].size();
        const int npno_kn = n_pno_[kn];

        F_knia_hat_[kn].resize(nlmo_kn);

        auto F_knia_temp = J_ijmb_[kn]->clone(); // (i_kn, a_kn)
        F_knia_temp->scale(2.0);
        F_knia_temp->subtract(K_mibj_[nk]); // (i_kn, a_kn)

        for (int i_kn = 0; i_kn < nlmo_kn; ++i_kn) {
            const int i = lmopair_to_lmos_[kn][i_kn];
            const int ii = i_j_to_ij_[i][i];

            F_knia_hat_[kn][i_kn] = submatrix_rows(*F_knia_temp, std::vector<int>(1, i_kn)); // (1, a_kn)
            F_knia_hat_[kn][i_kn]->reshape(npno_kn, 1); // (a_kn, 1)
            F_knia_hat_[kn][i_kn] = linalg::doublet(S_PNO(kn, ii), F_knia_hat_[kn][i_kn], true, false); // (a_ii, 1)
        } // end i_kn
    } // end kn

    // Toth Eq. 66b (previous code label: Eq. 34b). Sum Q before projecting a_nn to a_ii.
#pragma omp parallel for schedule(dynamic, 1)
    for (int n = 0; n < naocc; ++n) {
        const int nn = i_j_to_ij_[n][n];

        const int naux_nn = lmopair_to_ribfs_[nn].size(); // Number of auxiliary functions in domain of nn
        const int nlmo_nn = lmopair_to_lmos_[nn].size(); // Number of LMOs in domain of pair nn
        const int npno_nn = n_pno_[nn];

        const auto qov_nn = QIA_PNO(nn); // naux_nn * (nlmo_nn, npno_nn)
        auto B_Qk = std::make_shared<Matrix>(naux_nn, nlmo_nn);
        for (int q_nn = 0; q_nn < naux_nn; ++q_nn) {
            const auto B_k = linalg::doublet(qov_nn[q_nn], T_ia_[n]); // (k, c) (c, 1) -> (k, 1)
            for (int k_nn = 0; k_nn < nlmo_nn; ++k_nn) (*B_Qk)(q_nn, k_nn) = (*B_k)(k_nn, 0);
        }

        for (int k_nn = 0; k_nn < nlmo_nn; ++k_nn) {
            const int k = lmopair_to_lmos_[nn][k_nn], kn = i_j_to_ij_[k][n];
            auto F_knia = std::make_shared<Matrix>(nlmo_nn, npno_nn);
            for (int q_nn = 0; q_nn < naux_nn; ++q_nn) {
                const auto& B_ia = qov_nn[q_nn];
                F_knia->axpy(2.0 * (*B_Qk)(q_nn, k_nn), B_ia);
                for (int i_nn = 0; i_nn < nlmo_nn; ++i_nn) {
                    for (int a_nn = 0; a_nn < npno_nn; ++a_nn)
                        (*F_knia)(i_nn, a_nn) -= (*B_Qk)(q_nn, i_nn) * (*B_ia)(k_nn, a_nn);
                }
            }
            for (int i_kn = 0; i_kn < lmopair_to_lmos_[kn].size(); ++i_kn) {
                const int i = lmopair_to_lmos_[kn][i_kn], ii = i_j_to_ij_[i][i];
                const int i_nn = lmopair_to_lmos_dense_[nn][i];
                const auto F_kni = submatrix_rows(*F_knia, {i_nn});
                F_knia_hat_[kn][i_kn]->add(linalg::doublet(S_PNO(ii, nn), F_kni, false, true));
            }
        } // end k_nn
    } // end n

    print_lambda_intermediate("F-hat(kn,ia)", "66", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    L_ieab_bar_.resize(n_lmo_pairs);
    K_ijmb_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int jj = i_j_to_ij_[j][j];

        const int npno_ij = n_pno_[ij];

        // Toth Eq. 73: S_{e_ij}^{e_jj} \overline{L}_{i e_ij}^{a_ij b_ij}
        // - \widetilde{T}_{l}^{e_{jj}} [S_{a_{il}}^{a_{ij}}L_{il}^{a_{il}b_{il}}]S_{b_{il}}^{b_{ij}}
        L_ieab_bar_[ij] = std::make_shared<Matrix>("L_ieab_bar", npno_ij, npno_ij * npno_ij); // (e_ij, a_ij * b_ij)

        for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
            for (int e_ij = 0; e_ij < npno_ij; ++e_ij) {
                for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                    // L_{ie_{ij}}^{a_{ij} b_{ij}} = 2 (i a_{ij} | e_{ij} b_{ij}) - (i b_{ij} | e_{ij} a_{ij})
                    double val = 2.0 * K_ivvv_[ij]->get(a_ij, e_ij * n_pno_[ij] + b_ij) - K_ivvv_[ij]->get(b_ij, e_ij * n_pno_[ij] + a_ij);
                    L_ieab_bar_[ij]->set(e_ij, a_ij * npno_ij + b_ij, val);
                } // end b_ij
            } // end e_ij
        } // end a_ij

        L_ieab_bar_[ij] = linalg::doublet(S_PNO(jj, ij), L_ieab_bar_[ij]); // (e_ij, a_ij * b_ij) -> (e_jj, a_ij * b_ij)

        for (const int l : lmopair_to_lmos_[ij]) {
            const int il = i_j_to_ij_[i][l], ll = i_j_to_ij_[l][l];

            auto T_l_j = linalg::doublet(S_PNO(jj, ll), T_ia_[l]); // (e_ll, 1) -> (e_jj, 1)
            auto L_il_to_ij = linalg::triplet(S_PNO(ij, il), L_iajb_[il], S_PNO(il, ij)); // (a_ij, b_ij)

            for (int e_jj = 0; e_jj < n_pno_[jj]; ++e_jj) {
                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        double val = (L_ieab_bar_[ij])->get(e_jj, a_ij * n_pno_[ij] + b_ij) - T_l_j->get(e_jj, 0) * L_il_to_ij->get(a_ij, b_ij);
                        L_ieab_bar_[ij]->set(e_jj, a_ij * n_pno_[ij] + b_ij, val);
                    } // end b_ij
                } // end a_ij
            } // end e_jj
        } // end l

        // Toth Eq. 74: \overline{K}_{ij}^{m b_ij} = K_{ij}^{m b_ij}
        // + \widetilde{T}_m^{e_ij} K_{ij}^{e_ij b_ij}
        K_ijmb_bar_[ij] = K_mibj_[ij]->clone();
        K_ijmb_bar_[ij]->add(linalg::doublet(T_n_ij_[ij], K_iajb_[ij])); // (m, e) (e, b) -> (m, b)
    } // end ij

    print_lambda_intermediate("L-bar(ie,ab), K-bar(ij,mb)", "73, 74", "-", time_start);

    time_start = std::chrono::steady_clock::now();

    // Toth Eq. 57: \widetilde{\delta}_{im}^{a_ii e_mm}. The following
    // contractions form its integral, singles-dressed, and doubles-dressed terms.
    delta_imae_tilde_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m < naocc; ++m) {
        const int mm = i_j_to_ij_[m][m];
        const int npno_mm = n_pno_[mm], nlmo_mm = lmopair_to_lmos_[mm].size();

        // Read the density-fitted integrals once for all i in the domain of mm.
        const auto Qov = QIA_PNO(mm); // (Q_{mm} | i_{mm} a_{mm})
        const auto Qvv = QAB_PNO(mm); // (Q_{mm} | a_{mm} e_{mm})
        auto Qme = i_Qa_ij_[mm]->clone(); // (Q_{mm} | m e_{mm})
        auto Qmi = i_Qk_ij_[mm]->clone(); // (Q_{mm} | m i_{mm})

        // Toth Eq. 57, bare-integral contribution:
        // S(a_ii, a_mm) M_im^{a_mm e_mm}.
        // M_{im}^{a_{mm}e_{mm}} = 2(ia_{mm}|me_{mm}) - (im|a_{mm}e_{mm})
        // Toth Eq. 57, first singles-dressed contribution:
        // S(a_ii, a_mm) M_{i f_mm}^{a_mm e_mm} T_m^{f_mm}.
        // M_{if_{mm}}^{a_{mm}e_{mm}} = 2 (ia_{mm} | f_{mm} e_{mm}) - (if_{mm} | a_{mm} e_{mm}) (24c)
        // (f_mm, 1) x (f_mm, a_mm * e_mm) -> (1, a_mm * e_mm) -> (a_mm, e_mm)
        // Contract f_mm first, avoiding the three-virtual M_ifae intermediate.
        // The resulting \tilde(Q_{mm} | m e_{mm}) and \tilde(Q_{mm} | m i_{mm})
        // dress only the occupied m index.
        for (int q_mm = 0; q_mm < Qov.size(); ++q_mm) {
            const auto Qfe_T = linalg::doublet(Qvv[q_mm], T_ia_[m], true, false);
            const auto Qif_T = linalg::doublet(Qov[q_mm], T_ia_[m]);
            for (int e_mm = 0; e_mm < npno_mm; ++e_mm) (*Qme)(q_mm, e_mm) += (*Qfe_T)(e_mm, 0);
            for (int i_mm = 0; i_mm < nlmo_mm; ++i_mm) (*Qmi)(q_mm, i_mm) += (*Qif_T)(i_mm, 0);
        }

        for (int i_mm = 0; i_mm < nlmo_mm; ++i_mm) {
            const int i = lmopair_to_lmos_[mm][i_mm];
            const int im = i_j_to_ij_[i][m], ii = i_j_to_ij_[i][i];
            auto M_imae = std::make_shared<Matrix>(npno_mm, npno_mm);
            for (int q_mm = 0; q_mm < Qov.size(); ++q_mm) {
                M_imae->axpy(-(*Qmi)(q_mm, i_mm), Qvv[q_mm]);
                for (int a_mm = 0; a_mm < npno_mm; ++a_mm) {
                    const double B_ia = (*Qov[q_mm])(i_mm, a_mm);
                    for (int e_mm = 0; e_mm < npno_mm; ++e_mm)
                        (*M_imae)(a_mm, e_mm) += 2.0 * B_ia * (*Qme)(q_mm, e_mm);
                }
            }
            auto& delta_im = delta_imae_tilde_[im];
            delta_im = linalg::doublet(S_PNO(ii, mm), M_imae);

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
                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    for (int e_mm = 0; e_mm < npno_mm; ++e_mm)
                        (*delta_im)(a_ii, e_mm) -= (*F_kmi)(a_ii, 0) * (*T_n_ij_[mm])(k_mm, e_mm);
                }

                // Toth Eq. 57, doubles-dressed contribution:
                // S^{a_ii}_{a_ik} L_{ik}^{a_ik c_ik} S^{c_ik}_{c_km}
                // U_{km}^{c_km e_km} S^{e_km}_{e_mm}.
                const auto L_U = linalg::triplet(L_iajb_[ik], S_PNO(ik, km), Tt_iajb_[km]);
                delta_im->add(linalg::triplet(S_PNO(ii, ik), L_U, S_PNO(km, mm)));
            } // end k
        } // end i_mm
    } // end m

    print_lambda_intermediate("delta-tilde(im,ae)", "57", "-", time_start);
}

void DLPNOCCSD::compute_L_ia(std::vector<SharedMatrix>& L_ia, std::vector<std::vector<SharedMatrix>> &L_ia_buffer) {

    // Assemble l_i^{a_ii} = dL_CCSD/dt_i^{a_ii}, the Lambda-singles
    // stationarity residual. The leading transformed-Fock/delta terms are
    // Toth Eq. 58; the remaining contractions are Toth Eqs. 67--72.

    timer_on("DLPNO-CCSD Lambda : Compute L1");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    // Zero out buffers
    for (const auto& buffer : L_ia_buffer) {
        for (const auto& L_i : buffer) L_i->zero();
    }

    // Fkc already contains the bare f_ia and the contraction of L_ik with T_k (Jiang Eq. 95).
    // 2 Fkc_i^a = 2 f_i^a
    // + 2.0 * (S^{a_{ii}}_{a_{in}} L_{in}^{a_{in}f_{in}} S^{f_{in}}_{f_{nn}}) T_{n}^{f_{nn}}
    // \lambda_i^{e_ii}\widetilde{\widetilde{F}}_{e_ii a_ii} (Toth Eq. 58c)
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];

        L_ia[i]->copy(Fkc_[ii]);
        L_ia[i]->scale(2.0);
        L_ia[i]->add(linalg::doublet(F_vv_double_tilde_[ii], lambda_ia_[i], true, false)); // (e, a) x (e, 1) -> (a, 1)
    } // end for

#pragma omp parallel for schedule(dynamic, 1)
    for (int im = 0; im < n_lmo_pairs; ++im) {
        const auto& [i, m] = ij_to_i_j_[im];
        const int ii = i_j_to_ij_[i][i], mm = i_j_to_ij_[m][m], mi = i_j_to_ij_[m][i];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // \widetilde{\delta}_{im}^{a_ii e_mm}\lambda_m^{e_mm} (Toth Eq. 58a)
        L_ia_buffer[thread][i]->add(linalg::doublet(delta_imae_tilde_[im], lambda_ia_[m]));

        // -\widetilde{\widetilde{F}}_{im}\lambda_m^{a_mm}S_{a_mm}^{a_ii} (Toth Eq. 58b)
        auto lambda_m_to_i = linalg::doublet(S_PNO(ii, mm), lambda_ia_[m]);
        lambda_m_to_i->scale(F_im_double_tilde_->get(i, m));
        L_ia_buffer[thread][i]->subtract(lambda_m_to_i);

        // l_i^{a_ii} += \widetilde{\widetilde{K}}_{m a_ii}^{e_mi f_mi}
        //                  \widetilde{\lambda}_{mi}^{e_mi f_mi} (Toth Eq. 67a)
        auto lambda_mi_slice = lambda_iajb_[mi]->clone();
        lambda_mi_slice->reshape(n_pno_[mi] * n_pno_[mi], 1);
        L_ia_buffer[thread][i]->add(linalg::doublet(K_maef_dt_[mi], lambda_mi_slice)); // (a_{ii}, e_{mi} * f_{mi}) (e_{mi} * f_{mi}, 1)
    } // end im

#pragma omp parallel for schedule(dynamic, 1)
    for (int mn = 0; mn < n_lmo_pairs; ++mn) {
        const auto& [m, n] = ij_to_i_j_[mn];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

	    const int naux_mn = lmopair_to_ribfs_[mn].size();

        auto qia_mn = QIA_PNO(mn); // naux_mn * (nlmo_mn, npno_mn)
        auto qab_mn = QAB_PNO(mn); // naux_mn * (npno_mn, npno_mn)

        // l_i^{a_ii} -= \widetilde{\widetilde{K}}_{e_mn i}^{mn}
        //                  \widetilde{\lambda}_{mn}^{e_mn a_mn}S_{a_mn}^{a_ii} (Toth Eq. 67b)
        auto L_ia_mn = linalg::doublet(K_eimn_dt_[mn], lambda_iajb_[mn], true, false); // (e, i) (e, a) -> (i, a)
        L_ia_mn->scale(-1.0);

        // rho^VV contribution to l_i^{a_ii} (Toth Eq. 68a).
        for (int q_mn = 0; q_mn < naux_mn; ++q_mn) {
            auto q_vv = qab_mn[q_mn]->clone(); // (npno_mn, npno_mn)
            const auto& q_ov = qia_mn[q_mn]; // (nlmo_mn, npno_mn)

            // This performs a "T1-dressing" on Qvv,
            // B^{Q_{mn}}_{f_{mn}c_{mn}} -= \widetilde{T}_{k_{mn}}^{f_{mn}} B^{Q_{mn}}_{k_{mn}c_{mn}}
            q_vv->subtract(linalg::doublet(T_n_ij_[mn], q_ov, true, false));

            L_ia_mn->axpy(2.0 * rho_vv_[mn]->vector_dot(q_vv), q_ov);
            L_ia_mn->subtract(linalg::triplet(q_ov, rho_vv_[mn], q_vv, false, true, false)); // (i, c) (f, c) (f, a) -> (i, a)
        } // end q_mn

        // -rho^OO_nm \hat{F}_{mn}^{i a_ii} contribution (Toth Eq. 68b).
        for (int i_mn = 0; i_mn < lmopair_to_lmos_[mn].size(); ++i_mn) {
            const int i = lmopair_to_lmos_[mn][i_mn];

            /*
            auto Gvv_temp = linalg::doublet(F_fcia_hat_[mn][i_mn], Gvv_slice, false, false); // (a_ii, f_mn * c_mn) (f_mn * c_mn, 1) -> (a_ii, 1)
            L_ia_buffer[thread][i]->add(Gvv_temp);
            */

            // S(ii,mn) = S(mn,ii)^T. The latter is stored even in semi-direct mode.
            const int ii = i_j_to_ij_[i][i];
            const auto L_i_mn = submatrix_rows(*L_ia_mn, {i_mn});
            L_ia_buffer[thread][i]->add(linalg::doublet(S_PNO(mn, ii), L_i_mn, true, true));
            L_ia_buffer[thread][i]->axpy(-rho_oo_->get(n, m), F_knia_hat_[mn][i_mn]); // Needs to be (n, m) not mn
        }
    } // end mn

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
        auto L_ia_mn = std::make_shared<Matrix>(lmopair_to_lmos_[mm].size(), n_pno_[mn]);
        for (const int k : lmopair_to_lmos_[mn]) {
            const int km = i_j_to_ij_[k][m], kn = i_j_to_ij_[k][n];
            const int mk = ij_to_ji_[km], nk = ij_to_ji_[kn];
            const auto lambda_bar_mn_kn = linalg::doublet(lambda_iajb_bar_[mn], S_PNO(mn, kn));
            const auto lambda_T = linalg::triplet(lambda_bar_mn_kn, T_iajb_[kn], S_PNO(kn, km));

            // Contract with the \overline{J} intermediate from Toth Eq. 63.
            auto L_ia_km = linalg::doublet(J_kmic_bar_[km], lambda_T, false, true); // (i, c) (a, c) -> (i, a)

            // Toth Eq. 72 with the \overline{M} intermediate from Eq. 62.
            const auto lambda_mn_nk = linalg::doublet(lambda_iajb_[mn], S_PNO(mn, nk));
            const auto lambda_U = linalg::triplet(lambda_mn_nk, Tt_iajb_[nk], S_PNO(nk, mk));
            L_ia_km->axpy(-0.5, linalg::doublet(M_mkic_bar_[mk], lambda_U, false, true));

            for (int i_km = 0; i_km < lmopair_to_lmos_[km].size(); ++i_km) {
                const int i = lmopair_to_lmos_[km][i_km], i_mm = lmopair_to_lmos_dense_[mm][i];
                for (int a_mn = 0; a_mn < n_pno_[mn]; ++a_mn)
                    (*L_ia_mn)(i_mm, a_mn) += (*L_ia_km)(i_km, a_mn);
            }
        }
        for (const int i : lmopair_to_lmos_[mm]) {
            const int ii = i_j_to_ij_[i][i], i_mm = lmopair_to_lmos_dense_[mm][i];
            const auto L_i_mn = submatrix_rows(*L_ia_mn, {i_mm});
            if (lmopair_to_lmos_dense_[mn][i] != -1)
                L_ia_buffer[thread][i]->add(linalg::doublet(S_PNO(mn, ii), L_i_mn, true, true));
            else
                L_ia_buffer[thread][i]->add(linalg::doublet(S_PNO(ii, mn), L_i_mn, false, true));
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

        for (const int k : lmopair_to_lmos_[in]) {
            const int kn = i_j_to_ij_[k][n], ki = i_j_to_ij_[k][i];
            auto lambda_bar_T = linalg::triplet(S_PNO(ki, in), lambda_iajb_bar_[in], S_PNO(in, kn));
            lambda_bar_T = linalg::triplet(lambda_bar_T, T_iajb_[kn], S_PNO(kn, ki));

            lambda_bar_T->reshape(n_pno_[ki] * n_pno_[ki], 1);
            const auto J_lambda_T = linalg::doublet(J_kaec_bar_[ki], lambda_bar_T); // (a, e * c) (e * c, 1) => (a, 1)
            L_ia_buffer[thread][i]->subtract(J_lambda_T);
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

        for (const int k : lmopair_to_lmos_[in]) {
            const int nk = i_j_to_ij_[n][k], ki = i_j_to_ij_[k][i];
            auto lambda_U = linalg::triplet(S_PNO(ki, in), lambda_iajb_[in], S_PNO(in, nk)); // (e_{ki}, e_{in}) (e_{in}, f_{in}) (f_{in}, f_{nk}) -> (e_{ki}, f_{nk})
            lambda_U = linalg::triplet(lambda_U, Tt_iajb_[nk], S_PNO(nk, ki));

            lambda_U->transpose_this(); // (e, c) -> (c, e)
            lambda_U->reshape(n_pno_[ki] * n_pno_[ki], 1);
            const auto M_lambda_U = linalg::doublet(M_kace_bar_[ki], lambda_U); // (a, c * e) (c * e, 1) => (a, 1) (steak sauce)
            L_ia_buffer[thread][i]->axpy(0.5, M_lambda_U);
        } // end k
    } // end in

    // Add L_ia_buffers to L_ia
#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        for (const auto& buffer : L_ia_buffer) L_ia[i]->add(buffer[i]);
    } // end int i

    timer_off("DLPNO-CCSD Lambda : Compute L1");
}

void DLPNOCCSD::compute_L_iajb(std::vector<SharedMatrix>& L_iajb, std::vector<SharedMatrix>& Ln_iajb,
                               bool include_singles) {

    // Assemble the ordered-pair Lambda-doubles stationarity residual. Ln_ij
    // holds the nonsymmetric contribution in Toth Eq. 75; the final loop adds
    // Ln_ij + (Ln_ji)^T (Toth Eq. 92). The expensive pair-symmetric contractions below are
    // the grouped contributions in Toth Eqs. 86--91.

    timer_on("DLPNO-CCSD Lambda : Compute L2");

    const int n_lmo_pairs = ij_to_i_j_.size();

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij], ii = i_j_to_ij_[i][i];

        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int npno_ij = n_pno_[ij];

        Ln_iajb[ij]->copy(L_iajb_[ij]);

        // Pair-symmetric terms need be formed only for one orientation; their
        // transpose supplies the reverse ordered pair before adding Ln (Toth Eqs. 108--112).
        if (i <= j) {
            L_iajb[ij]->zero();
            auto alpha_ij = std::make_shared<Matrix>("alpha_ijkl", nlmo_ij, nlmo_ij);
            auto rho_vv_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
            std::vector<int> pair_ext_domain;
            const auto S_ij = half_transform_overlap(ij, pair_ext_domain);

            // Use S(ij,kl) and its transpose for all three projections.
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                for (int l_ij = 0; l_ij < nlmo_ij; ++l_ij) {
                    const int l = lmopair_to_lmos_[ij][l_ij];
                    const int kl = i_j_to_ij_[k][l];
                    if (kl == -1 || n_pno_[kl] == 0) continue;
                    const auto S_ij_kl = S_PNO(ij, kl, S_ij, pair_ext_domain);

                    // alpha_{ij}^{kl} = \lambda_{ij}^{e_ij f_ij}
                    // (S_{e_kl}^{e_ij} T_{kl}^{e_kl f_kl} S_{f_kl}^{f_ij}) (Toth Eq. 81)
                    const auto T_kl_to_ij = linalg::triplet(S_ij_kl, T_iajb_[kl], S_ij_kl, false, false, true);
                    alpha_ij->set(k_ij, l_ij, T_kl_to_ij->vector_dot(lambda_iajb_[ij]));

                    // Projected Lambda-doubles/beta contraction (Toth Eq. 87;
                    // beta is the right-hand intermediate of Jiang Eq. 82).
                    const int i_kl = lmopair_to_lmos_dense_[kl][i], j_kl = lmopair_to_lmos_dense_[kl][j];
                    const auto lambda_kl_to_ij = linalg::triplet(S_ij_kl, lambda_iajb_[kl], S_ij_kl, false, false, true);
                    L_iajb[ij]->axpy(beta_[kl]->get(i_kl, j_kl), lambda_kl_to_ij);

                    // rho^VV is defined in Eq. 54 and projected from every overlapping pair (Toth Eq. 90).
                    rho_vv_ij->add(linalg::triplet(S_ij_kl, rho_vv_[kl], S_ij_kl, false, false, true));
                } // end l_ij
            } // end k_ij

            // Necessary three-center integrals
            auto qma_ij = QIA_PNO(ij); // naux_ij * (nlmo_ij, npno_ij)
            auto qab_ij = QAB_PNO(ij); // naux_ij * (npno_ij, npno_ij)

            // Four-index/DF contractions collected in Toth Eq. 86.
            for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
                // Form the T1-dressed Qab intermediate on the fly; it is used once.
                // \widetilde{B}^{Q}_{ab} = B^{Q}_{ab} - t_{k}^{a} B^{Q}_{kb} (Jiang Eq. 93)
                auto Qab_t1 = qab_ij[q_ij]->clone(); // (a, b)
                Qab_t1->subtract(linalg::doublet(T_n_ij_[ij], qma_ij[q_ij], true, false)); // (k, a) (k, b) -> (a, b)

                // l_ij^{a_ij b_ij} += \widetilde{\lambda}_ij^{e_ij f_ij}
                //     \widetilde{B}^{Q_ij}_{e_ij a_ij}\widetilde{B}^{Q_ij}_{f_ij b_ij} (Toth Eq. 86a).
                auto A_ij = linalg::triplet(Qab_t1, lambda_iajb_[ij], Qab_t1, true, false, false); // (e, a) (e, f) (f, b)
                // l_ij^{a_ij b_ij} += B^{Q_ij}_{k_ij a_ij}B^{Q_ij}_{l_ij b_ij}
                //     alpha_ij^{k_ij l_ij} (Toth Eq. 86b; alpha is Eq. 81).
                A_ij->add(linalg::triplet(qma_ij[q_ij], alpha_ij, qma_ij[q_ij], true, false, false)); // (k, a) (k, l) (l, b)

                L_iajb[ij]->add(A_ij);
            } // end q_ij

            // Virtual-Fock and rho^VV contributions (Toth Eq. 90).
            auto E_ij = linalg::doublet(lambda_iajb_[ij], F_vv_double_tilde_[ij], false, false); // (a, f) (f, b) -> (a, b)
            E_ij->add(linalg::doublet(F_vv_double_tilde_[ij], lambda_iajb_[ij], true, false)); // (f, a) (f, b) -> (a, b)

            E_ij->subtract(linalg::doublet(rho_vv_ij, L_iajb_[ij])); // (a, c) (c, b) -> (a, b)
            E_ij->subtract(linalg::doublet(L_iajb_[ij], rho_vv_ij, false, true)); // (a, c) (b, c) -> (a, b)

            L_iajb[ij]->add(E_ij);
            if (i != j) L_iajb[ji]->copy(L_iajb[ij]->transpose());
        } // end i <= j

        if (include_singles) {
            // Lambda-singles contribution to the nonsymmetric residual in Toth
            // Eq. 75, using \overline{L} from Eq. 73.
            auto L_ij_singles = linalg::doublet(lambda_ia_[j], L_ieab_bar_[ij], true, false); // (e, 1) (e, a * b) -> (1, a * b)
            L_ij_singles->reshape(n_pno_[ij], n_pno_[ij]);
            Ln_iajb[ij]->add(L_ij_singles);

            // Lambda-singles/\overline{K} contribution to Toth Eq. 75;
            // \overline{K}_ij^{m b_ij} is defined in Eq. 74.
            for (int m_ij = 0; m_ij < nlmo_ij; ++m_ij) {
                const int m = lmopair_to_lmos_[ij][m_ij];
                const int mm = i_j_to_ij_[m][m];

                auto lambda_m_ij = linalg::doublet(S_PNO(ij, mm), lambda_ia_[m]);
                for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                    for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                        double val = Ln_iajb[ij]->get(a_ij, b_ij) - 2.0 * lambda_m_ij->get(a_ij, 0) * K_ijmb_bar_[ij]->get(m_ij, b_ij)
                                        + lambda_m_ij->get(b_ij, 0) * K_ijmb_bar_[ij]->get(m_ij, a_ij);
                        Ln_iajb[ij]->set(a_ij, b_ij, val);
                    } // end b_ij
                } // end a_ij
            } // end m_ij

            // Lambda-singles/Fock contribution to the nonsymmetric residual in
            // Toth Eq. 75; the explicit 2-P_ab action is applied elementwise.
            auto lambda_i = linalg::doublet(S_PNO(ij, ii), lambda_ia_[i]);
            for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                for (int b_ij = 0; b_ij < npno_ij; ++b_ij) {
                    double val = Ln_iajb[ij]->get(a_ij, b_ij) + 2.0 * lambda_i->get(a_ij, 0) * Fkc_[ji]->get(b_ij, 0)
                                    - lambda_i->get(b_ij, 0) * Fkc_[ji]->get(a_ij, 0);
                    Ln_iajb[ij]->set(a_ij, b_ij, val);
                } // end b_ij
            } // end a_ij
        }

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int in = i_j_to_ij_[i][n], jn = i_j_to_ij_[j][n];

            // Barred-Lambda/gamma contraction (Toth Eqs. 88a and 88b).
            Ln_iajb[ij]->subtract(linalg::triplet(S_PNO(ij, jn), lambda_iajb_bar_[jn], gamma_ij_n_[ij][n_ij]));

            // Lambda-doubles/delta contribution (Toth Eqs. 89a and 89b);
            // the following additions explicitly apply its 2-P_ab spin adaptation.
            const auto L_ij_delta = linalg::triplet(S_PNO(ij, in), lambda_iajb_[in], delta_ij_n_[ij][n_ij]);
            Ln_iajb[ij]->add(L_ij_delta);
            Ln_iajb[ij]->axpy(-0.5, L_ij_delta->transpose());
        } // end n_ij

        // Occupied-Fock and rho^OO contributions (Toth Eq. 91; rho^OO is
        // defined in Eq. 53). Both source-pair tensors are projected to ij.
        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            const int in = i_j_to_ij_[i][n];
            const auto S_ij_in = S_PNO(ij, in);
            auto lambda_in_to_ij = linalg::triplet(S_ij_in, lambda_iajb_[in], S_ij_in, false, false, true);
            lambda_in_to_ij->scale(F_im_double_tilde_->get(j, n));
            Ln_iajb[ij]->subtract(lambda_in_to_ij);

            auto L_in_to_ij = linalg::triplet(S_ij_in, L_iajb_[in], S_ij_in, false, false, true);
            L_in_to_ij->scale(rho_oo_->get(j, n));
            Ln_iajb[ij]->subtract(L_in_to_ij);
        } // end n_ij
    } // end ij

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const int ji = ij_to_ji_[ij];

        L_iajb[ij]->add(Ln_iajb[ij]);
        L_iajb[ij]->add(Ln_iajb[ji]->transpose());
    }

    timer_off("DLPNO-CCSD Lambda : Compute L2");
}

void DLPNOCCSD::reset_lambda_state() {
    lambda_solved_ = false;

    lambda_ia_.clear();
    lambda_iajb_.clear();
    clear_lambda_intermediates();
    Doo_.reset();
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
    F_im_double_tilde_.reset();
    F_vv_double_tilde_.clear();
    beta_.clear();
    gamma_ij_n_.clear();
    delta_ij_n_.clear();
    rho_oo_.reset();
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

// Several ij residuals contribute to one kl multiplier. Keep the projections
// thread-local and synchronize only the final accumulation via striped target
// locks so updates to distinct targets proceed concurrently.
#ifdef _OPENMP
namespace {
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
}  // namespace
#endif

static void add_adjoint(const SharedMatrix& target, const SharedMatrix& term, double scale = 1.0) {
#ifdef _OPENMP
    omp_lock_t* lock = adjoint_locks().for_ptr(target.get());
    omp_set_lock(lock);
    target->axpy(scale, term);
    omp_unset_lock(lock);
#else
    target->axpy(scale, term);
#endif
}

// Transpose the actual local contractions in Jiang Eqs. 70--102. In a
// truncated space S(ij,kl) S(kl,mn) need not equal S(ij,mn). Reordering
// these projections as in a canonical Lambda factorization changes J^T.
// The ordered-pair Lagrangian is E + Lambda1.R1 + 1/2 sum_ij Lambda2_ij.R2_ij.
// A weak T is a source in R1 and R2, but has no CC doubles equation.
void DLPNOCCSD::schur_cc_adjoint(std::vector<SharedMatrix>& L_ia, std::vector<SharedMatrix>& L_iajb,
                                 bool run_triples,
                                 std::vector<SharedMatrix>* L3_ia_cache,
                                 std::vector<SharedMatrix>* L3_iajb_cache) {
    const int npair = ij_to_i_j_.size(), naocc = i_j_to_ij_.size();
    const bool singles = !L_ia.empty();
    std::vector<SharedMatrix> dU(npair), dGamma(npair), dDelta(npair), dTn(npair), dFab(npair);
    auto dFkj = std::make_shared<Matrix>(naocc, naocc);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int v = n_pno_[ij];
        L_iajb[ij]->copy(L_iajb_[ij]);  // Eq. 102, U^T L_large U
        dU[ij] = std::make_shared<Matrix>(v, v);
        dGamma[ij] = std::make_shared<Matrix>(v, v);
        dDelta[ij] = std::make_shared<Matrix>(v, v);
        if (!singles) continue;
        dTn[ij] = std::make_shared<Matrix>(lmopair_to_lmos_[ij].size(), v);
        dFab[ij] = std::make_shared<Matrix>(v, v);
        if (i != j) continue;
        L_ia[i]->copy(linalg::doublet(Fab_[ij], lambda_ia_[i], true, false));
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        const int ji = ij_to_ji_[ij], v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
        const auto& lambda = lambda_iajb_[ij];
        const auto& T = T_iajb_[ij];
        const auto& F = F_vv_double_tilde_[i <= j ? ij : ji];

        // B and E (Eqs. 77, 80, 82, 85). Keep both ordered orientations
        // of the symmetric terms with weight 1/2, including diagonal pairs.
        auto dF = linalg::doublet(lambda, T, false, true);
        if (singles) dFab[ij]->add(dF);
        add_adjoint(L_iajb[ij], linalg::doublet(F, lambda, true, false));
        auto dBeta = std::make_shared<Matrix>(o, o);
        std::vector<int> paos;
        const auto S_ij = half_transform_overlap(ij, paos);
        for (int k = 0; k < o; ++k) {
            for (int l = 0; l < o; ++l) {
                const int kl = i_j_to_ij_[lmopair_to_lmos_[ij][k]][lmopair_to_lmos_[ij][l]];
                if (kl < 0 || !n_pno_[kl]) continue;
                const auto S = S_PNO(ij, kl, S_ij, paos);
                const auto lambda_kl = linalg::triplet(S, lambda, S, true, false, false);
                dBeta->set(k, l, lambda_kl->vector_dot(T_iajb_[kl]));
                add_adjoint(L_iajb[kl], lambda_kl, 0.5 * beta_[ij]->get(k, l));
                const auto dUK = linalg::triplet(S, dF, S, true, false, false);
                add_adjoint(dU[kl], linalg::doublet(dUK, K_iajb_[kl]), -1.0);
            }
        }

        // Eqs. 75, 76, 82, 91--93. Qac' = Qac - Tn^T Qmc.
        const auto Qma = QIA_PNO(ij), Qab = QAB_PNO(ij);
        SharedMatrix dQa, dQk;
        const int i_ij = lmopair_to_lmos_dense_[ij][i];
        if (singles) {
            dQa = linalg::doublet(i_Qa_t1_[ji], lambda, false, true);
            dQk = linalg::doublet(i_Qk_t1_[ji], dBeta, false, true);
            dQk->subtract(linalg::doublet(dQa, T_n_ij_[ij], false, true));
            dTn[ij]->subtract(linalg::doublet(i_Qk_t1_[ij], dQa, true, false));
        }
        auto dT = std::make_shared<Matrix>(v, v);
        for (int q = 0; q < Qma.size(); ++q) {
            auto Q = Qab[q]->clone();
            Q->subtract(linalg::doublet(T_n_ij_[ij], Qma[q], true, false));
            dT->add(linalg::triplet(Q, lambda, Q, true, false, false));
            dT->add(linalg::triplet(Qma[q], dBeta, Qma[q], true, false, false));
            if (!singles) continue;
            auto dQ = linalg::triplet(lambda, Q, T, false, false, true);
            dQ->add(linalg::triplet(lambda, Q, T, true, false, false));
            dTn[ij]->axpy(-0.5, linalg::doublet(Qma[q], dQ, false, true));
            for (int a = 0; a < v; ++a) {
                for (int k = 0; k < o; ++k) (*dTn[ij])(i_ij, a) += (*dQk)(q, k) * (*Qma[q])(k, a);
                for (int b = 0; b < v; ++b) (*dTn[ij])(i_ij, a) += (*dQa)(q, b) * (*Qab[q])(b, a);
            }
        }
        add_adjoint(L_iajb[ij], dT, 0.5);

        // C and D (Eqs. 78--79). The permutation in Rn_ij + Rn_ji^T
        // cancels the ordered-pair factor for these nonsymmetric terms.
        auto dC = lambda->transpose();
        dC->axpy(0.5, lambda);
        for (int k_ij = 0; k_ij < o; ++k_ij) {
            const int k = lmopair_to_lmos_[ij][k_ij];
            const int ki = i_j_to_ij_[k][i], ik = ij_to_ji_[ki];
            const int kj = i_j_to_ij_[k][j], jk = ij_to_ji_[kj];
            const auto S = S_PNO(kj, ij);
            const auto G = gamma_ij_n_[ij][k_ij], D = delta_ij_n_[ij][k_ij];
            add_adjoint(L_iajb[kj], linalg::triplet(S, dC, G, false, true, false), -1.0);
            add_adjoint(dU[jk], linalg::triplet(S, lambda, D, false, true, false), 0.5);
            const auto dG = linalg::triplet(dC, S, T_iajb_[kj], false, true, false);
            const auto dD = linalg::triplet(lambda, S, Tt_iajb_[jk], false, true, false);
            add_adjoint(dGamma[ki], linalg::triplet(S_PNO(ki, ij), dG, S_PNO(kj, ki)), -1.0);
            add_adjoint(dDelta[ik], linalg::triplet(S_PNO(ik, ij), dD, S_PNO(jk, ik)), 0.5);
        }

        // G (Eq. 81) also visits ik when kj has no pair domain.
        for (const int k : lmopair_to_lmos_[i_j_to_ij_[i][i]]) {
            const int ik = i_j_to_ij_[i][k];
            const auto S = S_PNO(ij, ik);
            const auto dT_ik = linalg::triplet(S, lambda, S, true, false, false);
            add_adjoint(L_iajb[ik], dT_ik, -F_im_double_tilde_->get(k, j));
            const double value = dT_ik->vector_dot(T_iajb_[ik]);
#pragma omp atomic update
            (*dFkj)(k, j) -= value;
        }
    }

    // Eqs. 87--88 share the contraction in Eq. 86. Combine them before
    // differentiation: F_ai - sum_l t_l (F''_li - F'_li)
    // = Fbar_ai + Fbar_ab t_i - sum_l t_l F''_li.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij], ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
        const int v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
        SharedMatrix dF_ic;
        if (singles) {
            const auto lambda_j = linalg::doublet(S_PNO(ij, jj), lambda_ia_[j]);
            dF_ic = linalg::doublet(Tt_iajb_[ji], lambda_j, true, false);
            (*dFkj)(i, j) -= lambda_ia_[j]->vector_dot(linalg::doublet(S_PNO(jj, ii), T_ia_[i]));

            // Eq. 88, (ic|da) Lambda_j^a. Eq. 90, U_ji F_ic.
            auto K = K_ivvv_[ij]->clone();
            K->reshape(v * v, v);
            auto dU_ij = linalg::doublet(K, lambda_j);
            dU_ij->reshape(v, v);
            add_adjoint(dU[ij], dU_ij);
            add_adjoint(dU[ji], linalg::doublet(lambda_j, Fkc_[ij], false, true));

            // Eq. 89. Project Lambda_n directly into ij before contracting.
            auto lambda_n = std::make_shared<Matrix>(o, v);
            for (int m = 0; m < o; ++m) {
                const int n = lmopair_to_lmos_[ij][m];
                const auto row = linalg::doublet(S_PNO(ij, i_j_to_ij_[n][n]), lambda_ia_[n]);
                for (int a = 0; a < v; ++a) (*lambda_n)(m, a) = (*row)(a, 0);
            }
            auto K_injc = K_mibj_[ij]->clone();
            K_injc->add(linalg::doublet(T_n_ij_[ij], K_iajb_[ij]));
            add_adjoint(dU[ij], linalg::doublet(lambda_n, K_injc, true, false), -1.0);
            dTn[ij]->subtract(linalg::triplet(lambda_n, Tt_iajb_[ij], K_iajb_[ij], false, false, true));

            // Eqs. 83a,b and 84a,b share (ib|ac) in the ij frame.
            dTn[ij]->subtract(linalg::doublet(J_ijmb_[ij], dGamma[ij], false, true));
            auto M = K_mibj_[ji]->clone();
            M->scale(2.0);
            M->subtract(J_ijmb_[ji]);
            dTn[ij]->subtract(linalg::doublet(M, dDelta[ji], false, true));
            auto dK = dGamma[ij]->clone();
            dK->subtract(dDelta[ji]);
            dK->reshape(v * v, 1);
            auto dt_j = linalg::doublet(K_ivvv_[ij], dK);
            auto dK_ca = dDelta[ji]->transpose();
            dK_ca->reshape(v * v, 1);
            dt_j->axpy(2.0, linalg::doublet(K, dK_ca, true, false));
            const int j_ij = lmopair_to_lmos_dense_[ij][j];
            for (int a = 0; a < v; ++a) (*dTn[ij])(j_ij, a) += (*dt_j)(a, 0);
        }

        for (int m = 0; m < o; ++m) {
            const int l = lmopair_to_lmos_[ij][m];
            const int il = i_j_to_ij_[i][l], li = ij_to_ji_[il], lj = i_j_to_ij_[l][j], jl = ij_to_ji_[lj];
            const auto S_il = S_PNO(ij, il), S_lj = S_PNO(ij, lj);
            // Eqs. 83d, 84d and 86. The intermediate frame il must survive.
            const auto dG = linalg::triplet(S_lj, dGamma[ij], S_il, true, false, false);
            const auto dD = linalg::triplet(S_lj, dDelta[ji], S_il, true, false, false);
            add_adjoint(L_iajb[lj], linalg::triplet(dG, K_iajb_[il], S_PNO(il, lj), false, true, false), -0.5);
            add_adjoint(dU[jl], linalg::triplet(dD, L_iajb_[li], S_PNO(li, jl), false, true, false), 0.5);
            const auto S = S_PNO(li, lj);
            add_adjoint(dU[lj], linalg::triplet(S, K_iajb_[li], S, true, false, false), dFkj->get(i, j));
            if (!singles) continue;

            // Eqs. 83c and 84c, t_l in ij and t_j in il.
            const auto t_l = submatrix_rows(*T_n_ij_[ij], {m})->transpose();
            const auto t_j = linalg::doublet(S_PNO(il, jj), T_ia_[j]);
            const auto G = linalg::triplet(dGamma[ij], S_il, K_iajb_[il], false, false, true);
            const auto D = linalg::triplet(dDelta[ji], S_il, L_iajb_[li], false, false, true);
            G->add(D);
            const auto dt_l = linalg::doublet(G, t_j);
            for (int a = 0; a < v; ++a) (*dTn[ij])(m, a) -= (*dt_l)(a, 0);
            add_adjoint(L_ia[j], linalg::triplet(S_PNO(jj, il), G, t_l, false, true, false), -1.0);

            // Eq. 95, F_ic(ij) += S(ij,il) L_il S(il,ll) t_l.
            const int ll = i_j_to_ij_[l][l];
            const auto dF_il = linalg::doublet(S_il, dF_ic, true, false);
            add_adjoint(L_ia[l], linalg::triplet(S_PNO(ll, il), L_iajb_[il], dF_il, false, true, false));
        }
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ji = ij_to_ji_[ij];
        // U = 2T - T^T. The final ij + ji^T sum gives the raw Lambda2 residual.
        L_iajb[ij]->axpy(2.0, dU[ij]);
        L_iajb[ij]->subtract(dU[ij]->transpose());
        if (!singles) continue;

        // Fock dressing (Eqs. 94--101).
        const int o = lmopair_to_lmos_[ij].size(), v = n_pno_[ij];
        auto& dt = dTn[ij];
        dt->axpy(2.0 * dFkj->get(i, j), J_ijmb_[ij]);
        dt->axpy(-dFkj->get(i, j), K_mibj_[ji]);
        auto dFkc = linalg::doublet(T_n_ij_[ij], dFab[ij]);
        dFkc->scale(-1.0);
        dt->subtract(linalg::doublet(Fkc_bar_[i <= j ? ij : ji], dFab[ij], false, true));
        if (i == j) {
            const auto& lambda = lambda_ia_[i];
            dFab[ij]->add(linalg::doublet(lambda, T_ia_[i], false, true));
            // Fab_ already contains -Tn^T Fbar_kc. Restore that part of Fbar_ab.
            auto dT_i = linalg::triplet(Fkc_bar_[ij], T_n_ij_[ij], lambda, true, false, false);
            for (int m = 0; m < o; ++m) {
                const int k = lmopair_to_lmos_[ij][m];
                for (int a = 0; a < v; ++a) {
                    (*dt)(m, a) -= F_im_double_tilde_->get(k, i) * (*lambda)(a, 0);
                    (*dFkc)(m, a) += dFkj->get(k, i) * (*T_ia_[i])(a, 0);
                    (*dT_i)(a, 0) += dFkj->get(k, i) * (*Fkc_bar_[ij])(m, a);
                }
            }
            add_adjoint(L_ia[i], dT_i);
        }
        const auto Qma = QIA_PNO(ij), Qab = QAB_PNO(ij);
        for (int q = 0; q < Qma.size(); ++q) {
            double coulomb = dFkc->vector_dot(Qma[q]) + dFab[ij]->vector_dot(Qab[q]);
            if (i == j) {
                const auto dQ = linalg::doublet(Qab[q], lambda_ia_[i], true, false);
                for (int a = 0; a < v; ++a) {
                    coulomb += (*lambda_ia_[i])(a, 0) * (*i_Qa_ij_[ij])(q, a);
                    for (int m = 0; m < o; ++m) (*dt)(m, a) -= (*i_Qk_ij_[ij])(q, m) * (*dQ)(a, 0);
                }
            }
            dt->axpy(2.0 * coulomb, Qma[q]);
            dt->subtract(linalg::triplet(Qma[q], dFkc, Qma[q], false, true, false));
            dt->subtract(linalg::triplet(Qma[q], dFab[ij], Qab[q], false, true, false));
        }
        // Reverse Eq. 70 last, after all contractions into the pair frame.
        for (int m = 0; m < o; ++m) {
            const int n = lmopair_to_lmos_[ij][m];
            const auto row = submatrix_rows(*dt, {m});
            add_adjoint(L_ia[n], linalg::doublet(S_PNO(ij, i_j_to_ij_[n][n]), row, true, true));
        }
    }
#ifdef USING_Einsums
    if (lambda_includes_triples()) {
        // Toth Eq. 75 in ordered pairs. L2:R2 carries 1/2 before the
        // ij,ji symmetrization below. L3 already includes its multiplicity.
        auto& cc = static_cast<DLPNOCCSDT&>(*this);
        if (run_triples) {
            std::vector<SharedMatrix> L_ia_before, L_iajb_before;
            if (L3_ia_cache && L3_iajb_cache) {
                L_ia_before.resize(naocc);
                L_iajb_before.resize(npair);
                for (int i = 0; i < naocc; ++i) L_ia_before[i] = L_ia[i]->clone();
                for (int ij = 0; ij < npair; ++ij) L_iajb_before[ij] = L_iajb[ij]->clone();
            }
            auto L2 = lambda_iajb_;
            for (auto& L : L2) {
                L = L->clone();
                L->scale(0.5);
            }
            cc.Z_ia_ = L_ia;
            cc.Z_iajb_ = L_iajb;
            cc.compute_lambda3(lambda_ia_, L2, cc.lambda_iajbkc_, cc.Z_iajbkc_);
            if (L3_ia_cache && L3_iajb_cache) {
                L3_ia_cache->resize(naocc);
                L3_iajb_cache->resize(npair);
                for (int i = 0; i < naocc; ++i) {
                    (*L3_ia_cache)[i] = L_ia[i]->clone();
                    (*L3_ia_cache)[i]->subtract(L_ia_before[i]);
                }
                for (int ij = 0; ij < npair; ++ij) {
                    (*L3_iajb_cache)[ij] = L_iajb[ij]->clone();
                    (*L3_iajb_cache)[ij]->subtract(L_iajb_before[ij]);
                }
            }
        } else if (L3_ia_cache && L3_iajb_cache) {
            for (int i = 0; i < naocc; ++i) L_ia[i]->add((*L3_ia_cache)[i]);
            for (int ij = 0; ij < npair; ++ij) L_iajb[ij]->add((*L3_iajb_cache)[ij]);
        }
    }
#endif
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const int ji = ij_to_ji_[ij];
        if (ij > ji) continue;
        L_iajb[ij]->add(L_iajb[ji]->transpose());
        if (ij != ji) L_iajb[ji]->copy(L_iajb[ij]->transpose());
    }
}

// M is the coupled first-stage PNO-LMP2 solution (strong AND weak).
// T_L = M + U (T_s - U^T M U) U^T on strong pairs, T_L = M on weak pairs.
// Solve A^T Z = -2 dL_CC/dM in the same ordered-pair metric as Lambda2.
void DLPNOCCSD::solve_mp2_adjoint(const std::vector<SharedMatrix>& dL_dT) {
    const int npair = ij_to_i_j_.size();
    std::vector<SharedMatrix> source(npair);
    lambda_iajb_large_.resize(npair);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < npair; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const auto& K = K_iajb_large_[ij];
        const auto& U = U_ij_[ij];
        source[ij] = K->clone();
        source[ij]->scale(4.0);
        source[ij]->axpy(-2.0, K->transpose());
        // Subtract the retained energy derivative on every pair. On weak
        // pairs restore the full derivative of the CC Lagrangian w.r.t. T_s.
        auto retained = L_iajb_[ij]->clone();
        retained->scale(-2.0);
        if (i_j_to_ij_weak_[i][j] >= 0) retained->add(dL_dT[ij]);
        source[ij]->add(linalg::triplet(U, retained, U, false, false, true));
        lambda_iajb_large_[ij] = std::make_shared<Matrix>(K->nrow(), K->ncol());
    }
    pno_lmp2_iterations(source);

    // Eliminate the diagonal screened and dipole adjoints by back substitution:
    // D_C Z_C = -2 L_C - A_IC^T Z, D_D Z_D = -2 L_D - A_CD^T Z_C.
    // Contract before applying the transpose. D_C^{-1} and D_D^{-1} have
    // already been applied to the two directions in dress_screened_pair.
    // This includes every path through M without storing distant pair tensors.
    double sc = 0.0, dipole = 0.0;
    for (int ij = 0; ij < npair; ++ij) {
        if (!R_sc_mp2_[ij]) continue;
        const auto& [i, j] = ij_to_i_j_[ij];
        const double weight = i == j ? 0.5 : 1.0;
        sc += weight * lambda_iajb_large_[ij]->vector_dot(R_sc_mp2_[ij]);
        dipole += weight * lambda_iajb_large_[ij]->vector_dot(dR_sc_mp2_[ij]);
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
        const auto& U = U_ij_[ij];
        if (i_j_to_ij_strong_[i][j] >= 0)
            lambda_iajb_large_[ij]->add(linalg::triplet(U, lambda_iajb_[ij], U, false, false, true));
        else
            lambda_iajb_[ij] = linalg::triplet(U, lambda_iajb_large_[ij], U, true, false, false);
    }
}

// Use bounded vector chunks for the joint Lambda1, Lambda2, Lambda3 history.
void DLPNOCCSD::lambda_diis(DIISManager& diis, int iteration, std::vector<SharedMatrix>& amplitudes,
                             const std::vector<SharedMatrix>& residuals) {
    auto values = flatten_mats_chunked(amplitudes, "Lambda DIIS");
    auto errors = flatten_mats_chunked(residuals, "Lambda residual DIIS");
    if (iteration == 1) {
        diis.set_error_vector_size_from_list(errors);
        diis.set_vector_size_from_list(values);
    }
    diis.add_entry_from_lists(errors, values);
    errors.clear();
    diis.extrapolate_from_list(values);
    copy_flat_mats_chunked(values, amplitudes);
}

void DLPNOCCSD::solve_lambda(bool include_singles) {

    // Solve dL_CCSD/dT = 0 for the left amplitudes after the right-hand CCSD
    // amplitudes have converged. Lambda1 stays zero in the Lambda2-only variant.
    reset_lambda_state();
    const bool triples = lambda_includes_triples();
    if (triples && !include_singles) {
        throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
    }
    const bool transpose = schur_ || triples;

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    estimate_lambda_memory(include_singles, nthreads);
    compute_lambda_intermediates(include_singles);

    outfile->Printf("\n  ==> Lambda DLPNO-CCSD%s <==\n\n", triples ? "T" : "");
    outfile->Printf("    Left amplitudes: %s\n", triples ? "Lambda1 + Lambda2 + Lambda3" : include_singles ? "Lambda1 + Lambda2" : "Lambda2 only");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                            Pseudoenergy    Delta E     Max RMS1   Max RMS2 %s  Time (s)\n", triples ? " Max RMS3 " : "");

    // => Initialize Residuals and Amplitudes <= //

    std::vector<SharedMatrix> L_ia(include_singles ? naocc : 0);
    std::vector<SharedMatrix> Ln_iajb(transpose ? 0 : n_lmo_pairs);
    std::vector<SharedMatrix> L_iajb(n_lmo_pairs);

    // => Initialize Singles and Doubles Residuals and Amplitudes <= //
    lambda_ia_.resize(naocc);
    lambda_iajb_.resize(n_lmo_pairs);
    lambda_iajb_bar_.resize(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        lambda_ia_[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        if (include_singles) L_ia[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
    }

    // Differentiate the T1 T1 term of Jiang Eq. 102 in the large pair frame.
    // Only the energy derivative changes. Keep Eq. 95 in the small CC frame.
    std::vector<SharedMatrix> dE_ia;
    if (transpose && include_singles) {
        const auto& X = schur_ ? X_pno_large_ : X_pno_;
        const auto& K = schur_ ? K_iajb_large_ : K_iajb_;
        dE_ia.resize(naocc);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            const auto F = submatrix_rows_and_cols(*F_lmo_pao_, {i}, lmopair_to_paos_[ii]);
            dE_ia[i] = linalg::doublet(F, X_pno_[ii])->transpose();
            dE_ia[i]->scale(2.0);
            for (const int j : lmopair_to_lmos_[ii]) {
                const int ij = i_j_to_ij_[i][j], jj = i_j_to_ij_[j][j];
                const auto S_i = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
                const auto S_j = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
                const auto Si = linalg::triplet(X[ij], S_i, X_pno_[ii], true, false, false);
                const auto Sj = linalg::triplet(X[ij], S_j, X_pno_[jj], true, false, false);
                auto L = K[ij]->clone();
                L->scale(2.0);
                L->subtract(K[ij]->transpose());
                dE_ia[i]->axpy(2.0, linalg::triplet(Si, L, linalg::doublet(Sj, T_ia_[j]), true, false, false));
            }
        }
    }

    // => Initialize Doubles Residuals and Amplitudes <= //

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        lambda_iajb_[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        if (!transpose) lambda_iajb_bar_[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        L_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        if (!transpose) Ln_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
    }

    // => Thread buffers <= //

    std::vector<std::vector<SharedMatrix>> L_ia_buffer(include_singles && !transpose ? nthreads : 0);
    for (auto& buffer : L_ia_buffer) {
        buffer.resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            buffer[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        } // end i
    } // end thread

    // Pulay DIIS: the Lambda residuals are error vectors and the Lambda
    // amplitudes are the vectors extrapolated toward the stationary point.
    // All blocks are updated in place. Pack only the active amplitudes.
    std::vector<SharedMatrix> lambda_vecs, L_vecs;
    if (include_singles) {
        lambda_vecs = lambda_ia_;
        L_vecs = L_ia;
    }
    // The conventional CC blocks follow Toth et al., JCTC 22, 7667 (2026).
    // In the triangular approximation the weak equations are MP2 equations.
    // Keep their multipliers out of J_CC^T Lambda. The weak target of the
    // ordinary CC transpose contraction supplies dE/dT_w + J_sw^T Lambda_s.
    auto lambda2 = lambda_iajb_;
    if (schur_ && !triples) {
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const int ij = i_j_to_ij_[i][j];
            lambda2[ij] = lambda_iajb_[ij]->clone();
        }
        outfile->Printf("    MP2 transpose response for %zu ordered weak pairs.\n", ij_to_i_j_weak_.size());
    }
    lambda_vecs.insert(lambda_vecs.end(), lambda2.begin(), lambda2.end());
    L_vecs.insert(L_vecs.end(), L_iajb.begin(), L_iajb.end());

#ifdef USING_Einsums
    auto* cc = triples ? static_cast<DLPNOCCSDT*>(this) : nullptr;
    if (cc) cc->initialize_lambda3(lambda_vecs, L_vecs);
#endif
    int iteration = 1;
    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    const double damping = options_.get_double("DLPNO_LAMBDA_DAMPING");
    const int n_microiterations = triples ? std::max(1, options_.get_int("DLPNO_TRIPLES_MICROITERATIONS")) : 1;
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, l_converged = false;
    bool lambda_disk_diis = false;
#ifdef USING_Einsums
    if (cc) lambda_disk_diis = cc->lambda_disk_diis_;
#endif

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "LCCSD DIIS", DIISManager::RemovalPolicy::LargestError,
                     lambda_disk_diis ? DIISManager::StoragePolicy::OnDisk : DIISManager::StoragePolicy::InCore);

    std::vector<SharedMatrix> L3_ia_cache, L3_iajb_cache;

    while (!(e_converged && l_converged)) {
        // RMS of residual per single LMO, for assessing convergence
        std::vector<double> L_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> L_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = std::chrono::steady_clock::now();
        bool triples_converged = false;

        for (int miter = 0; miter < n_microiterations; ++miter) {
            if (transpose) {
                schur_cc_adjoint(L_ia, L_iajb, miter == 0,
                                 (triples && n_microiterations > 1) ? &L3_ia_cache : nullptr,
                                 (triples && n_microiterations > 1) ? &L3_iajb_cache : nullptr);
            } else {
                // Density intermediates entering both residuals (Toth Eqs. 53--54).
                form_goo();
                // Lambda-doubles residual (Toth Eqs. 75 and 86--91).
                compute_L_iajb(L_iajb, Ln_iajb, include_singles);
            }

            // Add A_ww^T Lambda_w. The real symmetric Fock matrix and the two
            // transposed overlaps give the same action as the PNO-LMP2 residual.
            if (schur_ && !triples) {
#pragma omp parallel for schedule(dynamic, 1)
                for (int w = 0; w < ij_to_i_j_weak_.size(); ++w) {
                    const auto& [i, j] = ij_to_i_j_weak_[w];
                    const int ij = i_j_to_ij_[i][j];
                    for (int a = 0; a < n_pno_[ij]; ++a)
                        for (int b = 0; b < n_pno_[ij]; ++b)
                            (*L_iajb[ij])(a, b) += (*lambda2[ij])(a, b) *
                                (e_pno_[ij]->get(a) + e_pno_[ij]->get(b) - F_lmo_->get(i, i) - F_lmo_->get(j, j));
                    for (const int p : {i, j}) {
                        for (const int k : fock_neighbors_[p]) {
                            const int m = p == i ? k : i, n = p == j ? k : j;
                            if (i_j_to_ij_weak_[m][n] == -1) continue;
                            const int mn = i_j_to_ij_[m][n];
                            const auto S = S_PNO(ij, mn);
                            L_iajb[ij]->axpy(-F_lmo_->get(p, k), linalg::triplet(S, lambda2[mn], S, false, false, true));
                        }
                    }
                }
            }

#ifdef USING_Einsums
            if (triples) {
                if (miter == 0) {
                    // All three residuals must refer to the same pre-DIIS iterate.
                    double rms1 = 0.0, rms2 = 0.0;
                    const double rms3 = cc->update_lambda3(0.0);
                    e_curr = singles_fock_energy(lambda_ia_);
                    for (int i = 0; i < naocc; ++i) {
                        L_ia[i]->add(dE_ia[i]);
                        const double rms = L_ia[i]->rms();
                        if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite Lambda1 residual.");
                        rms1 = std::max(rms1, rms);
                    }
                    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                        const auto [i, j] = ij_to_i_j_[ij];
                        if (i_j_to_ij_strong_[i][j] == -1) L_iajb[ij]->zero();
                        const double rms = L_iajb[ij]->rms();
                        if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite Lambda2 residual.");
                        rms2 = std::max(rms2, rms);
                        e_curr += 0.5 * K_iajb_[ij]->vector_dot(lambda2[ij]);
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
                        cc->Z_ia_ = {};
                        cc->Z_iajb_ = {};
                        cc->Z_iajbkc_ = {};
                        cc->dT_n_ijk_ = {};
                        cc->rho_dbck_cont_lambda_.clear();
                        triples_converged = true;
                        break;
                    }
                    if (iteration > max_iteration) throw PSIEXCEPTION("Maximum DLPNO-CCSDT Lambda iterations exceeded.");
                    cc->update_lambda3(1.0 - damping);
                } else {
                    for (int i = 0; i < naocc; ++i) L_ia[i]->add(dE_ia[i]);
                    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                        const auto [i, j] = ij_to_i_j_[ij];
                        if (i_j_to_ij_strong_[i][j] == -1) L_iajb[ij]->zero();
                    }
                }
            }
#endif
            // Track the largest pair RMS as the Lambda2 convergence metric.
#pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                L_iajb_rms[ij] = L_iajb[ij]->rms();
            }

            // Jacobi update of Lambda2 with the diagonal semicanonical PNO
            // denominator; damping is applied before DIIS extrapolation.
#pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        const double D = e_pno_[ij]->get(a_ij) + e_pno_[ij]->get(b_ij) - F_lmo_->get(i, i) - F_lmo_->get(j, j);
                        if (std::abs(D) > 1.0e-14) {
                            double val = lambda2[ij]->get(a_ij, b_ij) - (1.0 - damping) * L_iajb[ij]->get(a_ij, b_ij) / D;
                            lambda2[ij]->set(a_ij, b_ij, val);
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
                }

                // Track the largest occupied-domain RMS as the Lambda1 metric.
#pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < naocc; ++i) {
                    if (transpose && !triples) L_ia[i]->add(dE_ia[i]);
                    L_ia_rms[i] = L_ia[i]->rms();
                }

                // Jacobi update of Lambda1 with its diagonal PNO denominator.
#pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < naocc; ++i) {
                    const int ii = i_j_to_ij_[i][i];

                    for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                        const double D = e_pno_[ii]->get(a_ii) - F_lmo_->get(i, i);
                        if (std::abs(D) > 1.0e-14) {
                            double val = lambda_ia_[i]->get(a_ii, 0) - (1.0 - damping) * L_ia[i]->get(a_ii, 0) / D;
                            lambda_ia_[i]->set(a_ii, 0, val);
                        }
                    }
                }
            }
        }
        if (triples_converged) break;

        lambda_diis(diis, iteration, lambda_vecs, L_vecs);
        if (triples) {
            ++iteration;
            e_prev = e_curr;
            continue;
        }

        // Rebuild the spin-adapted Lambda2 combination (Toth Eq. 55) and use
        // its conventional pseudoenergy as an inexpensive iteration diagnostic;
        // this value is not reported as a physical correlation energy.
        e_curr = include_singles ? singles_fock_energy(lambda_ia_) : 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            if (!transpose) {
                lambda_iajb_bar_[ij]->copy(lambda_iajb_[ij]);
                lambda_iajb_bar_[ij]->scale(0.5);
                lambda_iajb_bar_[ij]->add(lambda_iajb_[ij]->transpose());
            }

            e_curr += 0.5 * K_iajb_[ij]->vector_dot(lambda2[ij]);
        }

        double l_curr1 = *max_element(L_ia_rms.begin(), L_ia_rms.end());
        double l_curr2 = *max_element(L_iajb_rms.begin(), L_iajb_rms.end());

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
            if (!R_sc_mp2_[ij]) continue;
            const auto Z = linalg::triplet(U_ij_[ij], lambda2[ij], U_ij_[ij], false, false, true);
            sc_response += Z->vector_dot(R_sc_mp2_[ij]);
            dipole_response += Z->vector_dot(dR_sc_mp2_[ij]);
        }
        set_scalar_variable("DLPNO WEAK LAMBDA SC-LMP2 RESPONSE", sc_response);
        set_scalar_variable("DLPNO WEAK LAMBDA DIPOLE RESPONSE", dipole_response);
        outfile->Printf("    Weak Lambda response to the SC-LMP2 source = %16.9e\n", sc_response);
        outfile->Printf("    Weak Lambda response through dipole pairs  = %16.9e\n", dipole_response);
        // Re-evaluate the weak CC source at the final extrapolate, without
        // A_ww^T Lambda_w. Release the CC intermediates before MP2 DIIS.
        diis.reset_subspace();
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
static void add_spin_adjoint(std::array<std::vector<SharedMatrix>, 3>& L, int ij, int ji,
                             SpinCase s, SpinCase t, const SharedMatrix& term, double scale = 1.0) {
    const int ds = static_cast<int>(to_double_spin(s, t));
    if (s <= t)
        add_adjoint(L[ds][ij], term, scale);
    else
        add_adjoint(L[ds][ji], term->transpose(), scale);
}

void RO_DLPNOCCSD::solve_lambda(bool include_singles) {
    using linalg::doublet;
    using linalg::triplet;
    constexpr auto alpha = SpinCase::Alpha, beta = SpinCase::Beta;
    constexpr std::array spins = {alpha, beta};
    constexpr std::array pairs = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc(), nsomo = naocc - nbocc;
    const int npair = ij_to_i_j_.size();
    const std::array F_lmo = {F_lmo_a_, F_lmo_b_};
    const std::array F_lmo_pao = {triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
                                  triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};
    const bool triples = lambda_includes_triples();
    if (triples && !include_singles) {
        throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
    }
    lambda_solved_ = false;
    lambda_ia_spin_ = {};
    lambda_iajb_large_spin_ = {};
    outfile->Printf("\n  ==> RO-DLPNO-CCSD%s Lambda (%s) <==\n\n", triples ? "T" : "", triples ? "singles, doubles and triples" : include_singles ? "singles and doubles" : "doubles");

    // Toth, Jiang and Schaefer (2026), doi:10.1021/acs.jctc.6c00758.
    // Differentiate E + Lambda1.R1 + sum_st w_st Lambda2(st):R2(st)
    // with the spin blocks and local projectors of the RO right equations.
    // Refresh all right intermediates at the final DIIS extrapolate.
    form_projected_singles();
    t1_ints_spin();
    std::array<SharedMatrix, 2> Fki_bar, dFki;
    std::array<std::vector<SharedMatrix>, 2> Fkc_bar, Fab, dE_ia, L_ia;
    t1_fock_spin(F_lmo_pao, &Fki_bar, &Fkc_bar);
    const auto beta_ijkl = compute_beta();
    const auto gamma = compute_gamma();
    auto delta_pair = compute_delta();
    auto& delta = delta_pair[0];
    auto& delta_bar = delta_pair[1];
    const auto Fki = compute_Fki_double_tilde();
    SpinPairMatrixBlocks dGamma, dDelta;
    std::array<std::vector<SharedMatrix>, 3> L_iajb, dE_iajb;
    std::vector<SharedMatrix> multipliers, residuals;

    for (const auto s : spins) {
        const int is = static_cast<int>(s);
        dFki[is] = std::make_shared<Matrix>(naocc, naocc);
        Fab[is].resize(npair);
        for (const auto t : spins) {
            const int it = static_cast<int>(t);
            dGamma[is][it].resize(npair);
            dDelta[is][it].resize(npair);
            for (int ij = 0; ij < npair; ++ij) {
                delta[is][it][ij]->add(delta_bar[is][it][ij]);
                dGamma[is][it][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
                dDelta[is][it][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            }
        }
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            const auto Fia = submatrix_rows_and_cols(*F_lmo_pao[is], {i}, lmopair_to_paos_[ii]);
            dE_ia[is].push_back(doublet(X_pno_[ii], Fia, true, true));
            L_ia[is].push_back(std::make_shared<Matrix>(n_pno_[ii], 1));
            lambda_ia_spin_[is].push_back(std::make_shared<Matrix>(n_pno_[ii], 1));
            if (include_singles && (s == alpha || i < nbocc)) {
                multipliers.push_back(lambda_ia_spin_[is][i]);
                residuals.push_back(L_ia[is][i]);
            }
        }
    }
    delta_bar = {};
    for (const auto st : pairs) {
        const int ds = static_cast<int>(st);
        const auto [s, t] = get_spin_pair(st);
        dE_iajb[ds].resize(npair);
        L_iajb[ds].resize(npair);
        lambda_iajb_spin_[ds].resize(npair);
        for (int ij = 0; ij < npair; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            L_iajb[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            lambda_iajb_spin_[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            if ((s == beta && i >= nbocc) || (t == beta && j >= nbocc) || (s == t && i == j)) continue;
            if (i_j_to_ij_strong_[i][j] != -1) {
                multipliers.push_back(lambda_iajb_spin_[ds][ij]);
                residuals.push_back(L_iajb[ds][ij]);
            }
            // Jiang Eq. 102. Differentiate the energy in its own PNO frame.
            const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];
            const int is = static_cast<int>(s), it = static_cast<int>(t);
            auto K = (schur_ ? K_iajb_large_ : K_iajb_)[ij]->clone();
            if (s == t) K->subtract(K->transpose());
            const int external = K->nrow() - nsomo;
            for (int a = external; a < K->nrow(); ++a) {
                if (s == alpha) K->zero_row(0, a);
                if (t == alpha) K->zero_column(0, a);
            }
            dE_iajb[ds][ij] = schur_ ? triplet(U_ij_[ij], K, U_ij_[ij], true, false, false) : K;
            if (!include_singles) continue;
            SharedMatrix Si, Sj;
            if (schur_) {
                const auto S_i = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
                const auto S_j = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
                Si = triplet(X_pno_large_[ij], S_i, X_pno_[ii], true, false, false);
                Sj = triplet(X_pno_large_[ij], S_j, X_pno_[jj], true, false, false);
            } else {
                Si = spin_pno_overlap(ij, ii, s);
                Sj = spin_pno_overlap(ij, jj, t);
            }
            const auto K_ii_jj = triplet(Si, K, Sj, true, false, false);
            dE_ia[is][i]->axpy(s == t ? 0.5 : 1.0, doublet(K_ii_jj, T_ia_spin_[it][j]));
            dE_ia[it][j]->axpy(s == t ? 0.5 : 1.0, doublet(K_ii_jj, T_ia_spin_[is][i], true, false));
        }
    }

#ifdef USING_Einsums
    auto* cc = triples ? static_cast<RO_DLPNOCCSDT*>(this) : nullptr;
    if (cc) cc->initialize_lambda3(multipliers, residuals);
#endif
    const int maxiter = options_.get_int("DLPNO_MAXITER");
    const double step = 1.0 - options_.get_double("DLPNO_LAMBDA_DAMPING");
    const int n_microiterations = triples ? std::max(1, options_.get_int("DLPNO_TRIPLES_MICROITERATIONS")) : 1;
    bool lambda_disk_diis = false;
#ifdef USING_Einsums
    if (cc) lambda_disk_diis = cc->lambda_disk_diis_ro_;
#endif
    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "RO Lambda DIIS",
                     DIISManager::RemovalPolicy::LargestError,
                     lambda_disk_diis ? DIISManager::StoragePolicy::OnDisk : DIISManager::StoragePolicy::InCore);
    outfile->Printf("                      Pseudoenergy    Delta E    Max RMS1   Max RMS2 %s Time (s)\n", triples ? " Max RMS3 " : "");
    double previous = 0.0;
    std::array<std::vector<SharedMatrix>, 2> L3_ia_cache;
    std::array<std::vector<SharedMatrix>, 3> L3_iajb_cache;
    for (int iter = 1; iter <= maxiter + 1; ++iter) {
        const auto start = std::chrono::steady_clock::now();
        bool stop_iter = false;
        for (int miter = 0; miter < n_microiterations; ++miter) {
        for (int s = 0; s < 2; ++s) {
            dFki[s]->zero();
            for (int i = 0; i < naocc; ++i) L_ia[s][i]->copy(dE_ia[s][i]);
            for (int t = 0; t < 2; ++t)
                for (int ij = 0; ij < npair; ++ij) {
                    dGamma[s][t][ij]->zero();
                    dDelta[s][t][ij]->zero();
                }
        }
        for (auto& block : L_iajb)
            for (auto& L : block) L->zero();

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < npair; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            const int ji = ij_to_ji_[ij], v = n_pno_[ij], o = lmopair_to_lmos_[ij].size();
            const auto Qma = QIA_PNO(ij), Qab = QAB_PNO(ij);
            const int naux = static_cast<int>(Qab.size());
            SharedMatrix Qma_flat, Qab_flat;
            if (include_singles && naux > 0) {
                Qma_flat = std::make_shared<Matrix>(naux * o, v);
                Qab_flat = std::make_shared<Matrix>(naux * v, v);
                double* qma_dst = Qma_flat->get_pointer();
                double* qab_dst = Qab_flat->get_pointer();
                const size_t ov_words = static_cast<size_t>(o) * v;
                const size_t vv_words = static_cast<size_t>(v) * v;
                for (int q = 0; q < naux; ++q) {
                    std::memcpy(qma_dst + q * ov_words, Qma[q]->get_pointer(), ov_words * sizeof(double));
                    std::memcpy(qab_dst + q * vv_words, Qab[q]->get_pointer(), vv_words * sizeof(double));
                }
            }
            std::array<SharedMatrix, 3> lambda, dBeta;
            std::array<SharedMatrix, 2> dFab, dT_n;
            for (int s = 0; s < 2; ++s) {
                if (iter == 1 && miter == 0) Fab[s][ij] = Fab_tilde_spin_[s][ij]->clone();
                dFab[s] = std::make_shared<Matrix>(v, v);
                dT_n[s] = std::make_shared<Matrix>(o, v);
            }
            for (const auto st : pairs) {
                const int ds = static_cast<int>(st);
                if (!dE_iajb[ds][ij]) continue;
                const auto [sigma, tau] = get_spin_pair(st);
                const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                const auto& T = T_iajb_spin_[ds][ij];
                lambda[ds] = lambda_iajb_spin_[ds][ij]->clone();
                if (s == t) lambda[ds]->scale(0.25);
                dBeta[ds] = std::make_shared<Matrix>(o, o);
                dFab[s]->add(doublet(lambda[ds], T, false, true));
                dFab[t]->add(doublet(lambda[ds], T, true, false));
            }

            // Hole ladder and F''_ab (RO Eqs. 21-22). Share the same
            // half-transformed PAO overlap across all spin contractions.
            std::vector<int> domain;
            const auto S_ij = half_transform_overlap(ij, domain);
            for (int m = 0; m < o; ++m) {
                const int k = lmopair_to_lmos_[ij][m];
                for (int n = 0; n < o; ++n) {
                    const int l = lmopair_to_lmos_[ij][n], kl = i_j_to_ij_[k][l];
                    if (kl == -1 || !n_pno_[kl]) continue;
                    const auto S = S_PNO(ij, kl, S_ij, domain);
                    std::array<SharedMatrix, 2> P = {nsomo ? S->clone() : S, S};
                    if (nsomo) matrix_spin_enforcer_vv(P[0], alpha);
                    for (const auto st : pairs) {
                        const int ds = static_cast<int>(st);
                        if (!lambda[ds]) continue;
                        const auto [sigma, tau] = get_spin_pair(st);
                        const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                        auto L = triplet(P[s], lambda[ds], P[t], true, false, false);
                        (*dBeta[ds])(m, n) = L->vector_dot(T_iajb_spin_[ds][kl]);
                        add_adjoint(L_iajb[ds][kl], L, beta_ijkl[ds][ij]->get(m, n));
                    }
                    for (const auto sigma : spins) {
                        if (sigma == beta && k >= nbocc) continue;
                        const int s = static_cast<int>(sigma);
                        const auto dT = triplet(P[s], dFab[s], P[s], true, false, false);
                        for (const auto tau : spins) {
                            if (tau == beta && l >= nbocc) continue;
                            if (iter == 1 && miter == 0) {
                                const auto T = T_iajb_spin_helper(kl, sigma, tau);
                                const auto TK = doublet(T, K_iajb_[kl], false, true);
                                Fab[s][ij]->subtract(triplet(P[s], TK, P[s], false, false, true));
                            }
                            add_spin_adjoint(L_iajb, kl, ij_to_ji_[kl], sigma, tau, doublet(dT, K_iajb_[kl]), -1.0);
                        }
                    }
                }
            }

            // Particle ladder, beta and the T1-dressed driving term.
            for (const auto st : pairs) {
                const int ds = static_cast<int>(st);
                if (!lambda[ds]) continue;
                const auto [sigma, tau] = get_spin_pair(st);
                const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
                const auto& L = lambda[ds];
                const auto& T = T_iajb_spin_[ds][ij];
                auto dT = doublet(Fab[s][ij], L, true, false);
                dT->add(doublet(L, Fab[t][ij]));
                matrix_spin_enforcer_oo(dBeta[ds], ij, sigma, tau);
                for (int q = 0; q < Qab.size(); ++q) {
                    auto A = Qab[q]->clone();
                    A->subtract(doublet(T_n_ij_spin_[s][ij], Qma[q], true, false));
                    matrix_spin_enforcer_vv(A, sigma);
                    auto B = A;
                    if (s != t) {
                        B = Qab[q]->clone();
                        B->subtract(doublet(T_n_ij_spin_[t][ij], Qma[q], true, false));
                        matrix_spin_enforcer_vv(B, tau);
                    }
                    dT->add(triplet(A, L, B, true, false, false));
                    dT->axpy(s == t ? 0.5 : 1.0, triplet(Qma[q], dBeta[ds], Qma[q], true, false, false));
                    if (!include_singles) continue;
                    const auto dA = triplet(L, B, T, false, false, true);
                    const auto dB = triplet(L, A, T, true, false, false);
                    dT_n[s]->subtract(doublet(Qma[q], dA, false, true));
                    dT_n[t]->subtract(doublet(Qma[q], dB, false, true));
                }
                add_adjoint(L_iajb[ds][ij], dT);
                if (include_singles) {
                    for (const bool reverse : {false, true}) {
                        const int u = reverse ? t : s, w = reverse ? s : t;
                        const int pq = reverse ? ji : ij, qp = reverse ? ij : ji;
                        auto dQa = doublet(i_Qa_t1_spin_[w][qp], L, false, !reverse);
                        if (s == t) dQa->scale(2.0);
                        auto dQk = doublet(i_Qk_t1_spin_[w][qp], dBeta[ds], false, !reverse);
                        dQk->subtract(doublet(dQa, T_n_ij_spin_[u][pq], false, true));
                        matrix_spin_enforcer_qo(dQk, pq, spins[u]);
                        dT_n[u]->subtract(doublet(i_Qk_t1_spin_[u][pq], dQa, true, false));
                        const int p = reverse ? j : i, row = lmopair_to_lmos_dense_[ij][p];
                        if (naux > 0) {
                            dQk->reshape(1, naux * o);
                            dQa->reshape(1, naux * v);
                            auto dt = doublet(dQk, Qma_flat);
                            dt->add(doublet(dQa, Qab_flat));
                            for (int a = 0; a < v; ++a) (*dT_n[u])(row, a) += dt->get(0, a);
                        }
                    }
                }

                // Interchange the two occupied and virtual labels together.
                // C - C^T and 2 D give the same factor against antisymmetric
                // Lambda; thus delta and delta_bar share one adjoint.
                for (const bool reverse : {false, true}) {
                    const int p = reverse ? j : i, r = reverse ? i : j, rp = reverse ? ij : ji;
                    const auto spin_u = reverse ? tau : sigma, spin_w = reverse ? sigma : tau;
                    const int s_u = static_cast<int>(spin_u), s_w = static_cast<int>(spin_w);
                    const auto L_orient = reverse ? L->transpose() : L;
                    for (int m = 0; m < o; ++m) {
                        const int k = lmopair_to_lmos_[ij][m];
                        const int pk = i_j_to_ij_[p][k], rk = i_j_to_ij_[r][k];
                        if (pk == -1 || rk == -1) continue;
                        const int kp = ij_to_ji_[pk], kr = ij_to_ji_[rk];
                        const auto S_ij_pk_u = spin_pno_overlap(ij, pk, spin_u);
                        const auto S_ij_pk_w = spin_pno_overlap(ij, pk, spin_w);
                        const auto T_pk = T_iajb_spin_helper(pk, spin_u, spin_w);
                        const auto L_pk_left = doublet(S_ij_pk_u, L_orient, true, false);
                        const auto L_pk = doublet(L_pk_left, S_ij_pk_w);
                        add_spin_adjoint(L_iajb, pk, kp, spin_u, spin_w, L_pk, -Fki[s_w]->get(k, r));
                        const double dF = L_pk->vector_dot(T_pk);
#pragma omp atomic
                        (*dFki[s_w])(k, r) -= dF;

                        const auto S_ij_rk_w = spin_pno_overlap(ij, rk, spin_w);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && k >= nbocc) continue;
                            const int s_g = static_cast<int>(spin_g);
                            const auto S_pk_rk_g = spin_pno_overlap(pk, rk, spin_g);
                            const auto T_pg = T_iajb_spin_helper(pk, spin_u, spin_g);
                            auto D = triplet(S_ij_rk_w, delta[s_w][s_g][rk], S_pk_rk_g, false, false, true);
                            D->add(K_iakc_non_proj_[rp][m]);
                            if (spin_g == spin_w) D->subtract(J_ikac_non_proj_[rp][m]);
                            const double factor = s == t ? 2.0 : 1.0;
                            add_spin_adjoint(L_iajb, pk, kp, spin_u, spin_g, doublet(L_pk_left, D), factor);
                            const auto dD = triplet(L_pk_left, T_pg, S_pk_rk_g, true, false, false);
                            add_adjoint(dDelta[s_w][s_g][rk], doublet(S_ij_rk_w, dD, true, false), factor);
                        }
                        if (s == t || (spin_w == beta && k >= nbocc)) continue;
                        const auto S_pk_kr_u = spin_pno_overlap(pk, kr, spin_u);
                        const auto S_ij_kr_u = spin_pno_overlap(ij, kr, spin_u);
                        auto G = triplet(S_ij_kr_u, gamma[s_w][s_u][kr], S_pk_kr_u, false, false, true);
                        G->add(J_ikac_non_proj_[rp][m]);
                        const auto L_pk_right = doublet(L_orient, S_ij_pk_w);
                        add_spin_adjoint(L_iajb, pk, kp, spin_u, spin_w, doublet(G, L_pk_right, true, false), -1.0);
                        const auto dG = triplet(S_ij_kr_u, L_pk_right, T_pk, true, false, true);
                        add_adjoint(dGamma[s_w][s_u][kr], doublet(dG, S_pk_kr_u), -1.0);
                    }
                }
            }

            if (!include_singles) continue;
            // Reverse the spin-dependent Fock dressing. The occupied
            // derivative from F''_ki is added in the next pass.
            for (int s = 0; s < 2; ++s) {
                if (i == j) {
                    dFab[s]->add(doublet(lambda_ia_spin_[s][i], T_ia_spin_[s][i], false, true));
                    add_adjoint(L_ia[s][i], doublet(Fab_tilde_spin_[s][ij], lambda_ia_spin_[s][i], true, false));
                }
                dT_n[s]->subtract(doublet(Fkc_bar[s][ij], dFab[s], false, true));
                auto dFkc = doublet(T_n_ij_spin_[s][ij], dFab[s]);
                dFkc->scale(-1.0);
                if (i == j) {
                    for (int m = 0; m < o; ++m) {
                        const int k = lmopair_to_lmos_[ij][m];
                        for (int a = 0; a < v; ++a)
                            (*dT_n[s])(m, a) -= Fki_bar[s]->get(k, i) * lambda_ia_spin_[s][i]->get(a, 0);
                    }
                }
                if (s == 1 && std::min(i, j) >= nbocc) continue;
                for (int q = 0; q < Qma.size(); ++q) {
                    double rho = Qma[q]->vector_dot(dFkc) + Qab[q]->vector_dot(dFab[s]);
                    dT_n[s]->subtract(triplet(Qma[q], dFkc, Qma[q], false, true, false));
                    dT_n[s]->subtract(triplet(Qma[q], dFab[s], Qab[q], false, true, false));
                    if (i == j) {
                        const auto dt = doublet(Qab[q], lambda_ia_spin_[s][i], true, false);
                        for (int a = 0; a < v; ++a) {
                            rho += i_Qa_ij_[ij]->get(q, a) * lambda_ia_spin_[s][i]->get(a, 0);
                            for (int m = 0; m < o; ++m)
                                (*dT_n[s])(m, a) -= i_Qk_ij_[ij]->get(q, m) * dt->get(a, 0);
                        }
                    }
                    for (auto& dN : dT_n) dN->axpy(rho, Qma[q]);
                }
            }
            for (int s = 0; s < 2; ++s)
                for (int m = 0; m < o; ++m) {
                    const int k = lmopair_to_lmos_[ij][m];
                    const auto S = spin_pno_overlap(ij, i_j_to_ij_[k][k], spins[s]);
                    add_adjoint(L_ia[s][k], doublet(S, submatrix_rows(*dT_n[s], {m}), true, true));
                }
        }

        const std::array dFbar = {dFki[0]->clone(), dFki[1]->clone()};
        // F'_ki = Fbar_ki + Fbar_kc t_i. Only its diagonal pair
        // supplies Fbar_kc; its derivative is a separate density.
        if (include_singles) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const auto Qma = QIA_PNO(ii);
                for (int s = 0; s < 2; ++s) {
                    if (s == 1 && i >= nbocc) continue;
                    auto dFkc = std::make_shared<Matrix>(lmopair_to_lmos_[ii].size(), n_pno_[ii]);
                    for (const int k : lmopair_to_lmos_[ii]) {
                        if (s == 1 && k >= nbocc) continue;
                        const int m = lmopair_to_lmos_dense_[ii][k];
                        for (int a = 0; a < n_pno_[ii]; ++a)
                            (*dFkc)(m, a) = dFki[s]->get(k, i) * T_ia_spin_[s][i]->get(a, 0);
                        const auto row = submatrix_rows(*Fkc_bar[s][ii], {m});
                        add_adjoint(L_ia[s][i], row->transpose(), dFki[s]->get(k, i));
                        dFbar[s]->add(k, i, -submatrix_rows(*T_n_ij_spin_[s][ii], {m})->vector_dot(lambda_ia_spin_[s][i]));
                    }
                    auto J = std::make_shared<Matrix>(dFkc->nrow(), dFkc->ncol());
                    auto K = std::make_shared<Matrix>(dFkc->nrow(), dFkc->ncol());
                    for (const auto& Q : Qma) {
                        J->axpy(Q->vector_dot(dFkc), Q);
                        K->add(triplet(Q, dFkc, Q, false, true, false));
                    }
                    for (int t = 0; t < 2; ++t)
                        for (int m = 0; m < J->nrow(); ++m) {
                            const int k = lmopair_to_lmos_[ii][m];
                            const auto S = spin_pno_overlap(ii, i_j_to_ij_[k][k], spins[t]);
                            auto row = submatrix_rows(*J, {m});
                            if (s == t) row->subtract(submatrix_rows(*K, {m}));
                            add_adjoint(L_ia[t][k], doublet(S, row, true, true));
                        }
                }
            }
        }

        // Transpose gamma_ki and delta_ik (Jiang Eqs. 83-84), the
        // occupied Fock block and R1 over each local domain ik.
#pragma omp parallel for schedule(dynamic, 1)
        for (int ik = 0; ik < npair; ++ik) {
            const auto [i, k] = ij_to_i_j_[ik];
            const int ki = ij_to_ji_[ik], ii = i_j_to_ij_[i][i], kk = i_j_to_ij_[k][k];
            const int v = n_pno_[ik], o = lmopair_to_lmos_[ik].size();
            std::array<SharedMatrix, 2> dN, lambda_n;
            SharedMatrix K_kbac, K_iabc;
            if (include_singles) {
                K_kbac = K_ivvv_[ki]->clone();
                K_kbac->reshape(v * v, v);
                K_iabc = K_ivvv_[ik]->clone();
                K_iabc->reshape(v * v, v);
            }
            for (int s = 0; s < 2; ++s) {
                dN[s] = std::make_shared<Matrix>(o, v);
                if (!include_singles) continue;
                lambda_n[s] = std::make_shared<Matrix>(o, v);
                for (int m = 0; m < o; ++m) {
                    const int l = lmopair_to_lmos_[ik][m];
                    const auto S = spin_pno_overlap(ik, i_j_to_ij_[l][l], spins[s]);
                    const auto row = doublet(S, lambda_ia_spin_[s][l]);
                    std::copy_n(row->get_pointer(), v, lambda_n[s]->pointer()[m]);
                }
                if (i_j_to_ij_strong_[i][k] != -1) {
                    dN[s]->axpy(dFbar[0]->get(i, k) + dFbar[1]->get(i, k), J_ijmb_[ik]);
                    dN[s]->axpy(-dFbar[s]->get(i, k), K_mibj_[ki]);
                }
            }
            for (const auto sigma : spins) {
                const int s = static_cast<int>(sigma);
                if (sigma == beta && i >= nbocc) continue;
                const auto Si = spin_pno_overlap(ik, ii, sigma);
                for (const auto tau : spins) {
                    const int t = static_cast<int>(tau);
                    auto& D = dDelta[s][t][ik];
                    auto& G = dGamma[s][t][ki];
                    const bool use_delta = tau == alpha || k < nbocc;
                    const bool use_gamma = sigma == alpha || k < nbocc;
                    if (!use_delta && !use_gamma) continue;
                    if (include_singles) {
                        dN[s]->subtract(doublet(K_mibj_[ik], D, false, true));
                        if (s == t) dN[s]->add(doublet(J_ijmb_[ik], D, false, true));
                        dN[t]->subtract(doublet(J_ijmb_[ki], G, false, true));
                        auto direct = D->transpose();
                        direct->reshape(v * v, 1);
                        auto exchange = G->clone();
                        if (s == t) exchange->subtract(D);
                        exchange->reshape(v * v, 1);
                        auto dt = doublet(K_kbac, direct, true, false);
                        dt->add(doublet(K_ivvv_[ki], exchange));
                        add_adjoint(L_ia[s][i], doublet(Si, dt, true, false));
                    }
                    for (const int l : lmopair_to_lmos_[ik]) {
                        const int il = i_j_to_ij_[i][l], lk = i_j_to_ij_[l][k];
                        if (lk == -1) continue;
                        const int kl = ij_to_ji_[lk], ll = i_j_to_ij_[l][l];
                        const auto S_lk_ik = spin_pno_overlap(lk, ik, tau);
                        auto K = K_iajb_[lk]->clone();
                        if (s == t) K->subtract(K_iajb_[lk]->transpose());
                        if (include_singles) {
                            const auto S_lk_ii = spin_pno_overlap(lk, ii, sigma);
                            const auto ti = doublet(S_lk_ii, T_ia_spin_[s][i]);
                            // Delta contains t_i^T (K_lk - delta_st K_kl).
                            // Gamma instead contains t_i^T K_kl (Eq. 14c).
                            for (const bool hole : {false, true}) {
                                const auto spin_u = hole ? tau : sigma;
                                if ((hole ? !use_gamma : !use_delta) || (spin_u == beta && l >= nbocc)) continue;
                                const auto& Y = hole ? G : D;
                                const auto A = hole ? K_iajb_[kl] : K;
                                const auto S_ik_ll = spin_pno_overlap(ik, ll, spin_u);
                                const auto tl = doublet(S_ik_ll, T_ia_spin_[static_cast<int>(spin_u)][l]);
                                const auto B = doublet(A, S_lk_ik);
                                const auto dti = triplet(B, Y, tl, false, true, false);
                                const auto dtl = triplet(Y, B, ti, false, true, false);
                                add_adjoint(L_ia[s][i], doublet(S_lk_ii, dti, true, false), -1.0);
                                add_adjoint(L_ia[static_cast<int>(spin_u)][l], doublet(S_ik_ll, dtl, true, false), -1.0);
                            }
                        }
                        if (il == -1) continue;
                        const int li = ij_to_ji_[il];
                        if (use_gamma && !(tau == beta && l >= nbocc)) {
                            const auto S_ik_li = spin_pno_overlap(ik, li, tau);
                            const auto S_li_kl = spin_pno_overlap(li, kl, sigma);
                            const auto dG = triplet(S_ik_li, G, S_lk_ik, true, false, true);
                            add_spin_adjoint(L_iajb, li, il, tau, sigma,
                                             triplet(dG, K_iajb_[kl], S_li_kl, false, true, true), -0.5);
                            const auto S_il_kl = spin_pno_overlap(il, kl, tau);
                            const auto dT = triplet(S_li_kl, K_iajb_[il], S_il_kl, true, false, false);
                            add_spin_adjoint(L_iajb, kl, lk, sigma, tau, dT, dFki[s]->get(i, k));
                        }
                        if (!use_delta) continue;
                        const auto S_ik_il = spin_pno_overlap(ik, il, sigma);
                        const auto dD = triplet(S_ik_il, D, S_lk_ik, true, false, true);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && l >= nbocc) continue;
                            auto A = K_iajb_[lk]->clone();
                            if (spin_g == tau) A->subtract(K_iajb_[lk]->transpose());
                            const auto S_il_lk = spin_pno_overlap(il, lk, spin_g);
                            add_spin_adjoint(L_iajb, il, li, sigma, spin_g, triplet(dD, A, S_il_lk, false, true, true), 0.5);
                        }
                    }
                    if (!include_singles || !use_delta) continue;
                    // R1: A_k, B_l and C_k. On the antisymmetric subspace
                    // 1/2 (T_ik - T_ki) = T_ik for equal spins.
                    const auto T = T_iajb_spin_helper(ik, sigma, tau);
                    const auto Sk = spin_pno_overlap(ik, kk, tau);
                    const auto lambda_k = doublet(Sk, lambda_ia_spin_[t][k]);
                    auto dT = doublet(K_iabc, lambda_k);
                    dT->reshape(v, v);
                    auto B = K_mibj_[ik]->clone();
                    B->add(doublet(T_n_ij_spin_[s][ik], K_iajb_[ik]));
                    dT->subtract(doublet(lambda_n[s], B, true, false));
                    dN[s]->subtract(triplet(lambda_n[s], T, K_iajb_[ik], false, false, true));
                    add_spin_adjoint(L_iajb, ki, ik, tau, sigma,
                                     doublet(lambda_k, Fkc_tilde_spin_[s][ik], false, true));
                    const auto dF = doublet(T_iajb_spin_helper(ki, tau, sigma), lambda_k, true, false);
                    for (const int l : lmopair_to_lmos_[ik]) {
                        const int il = i_j_to_ij_[i][l], ll = i_j_to_ij_[l][l];
                        if (il == -1) continue;
                        const auto S_ik_il = spin_pno_overlap(ik, il, sigma);
                        if (tau == alpha || l < nbocc) {
                            const auto S_ik_il_t = spin_pno_overlap(ik, il, tau);
                            const auto K_il = triplet(S_ik_il, K_iajb_[il], S_ik_il_t, false, false, true);
                            const auto dl = doublet(spin_pno_overlap(kk, ll, tau), lambda_ia_spin_[t][k], true, false);
                            dT->axpy(-dl->vector_dot(T_ia_spin_[t][l]), K_il);
                            add_adjoint(L_ia[t][l], dl, -T->vector_dot(K_il));
                        }
                        // F'_ic, Jiang Eq. 95, has its own ik -> il -> ll chain.
                        const auto dF_il = doublet(S_ik_il, dF, true, false);
                        for (const auto spin_g : spins) {
                            if (spin_g == beta && l >= nbocc) continue;
                            const auto S_il_ll = spin_pno_overlap(il, ll, spin_g);
                            auto dt = doublet(K_iajb_[il], dF_il, true, false);
                            if (sigma == spin_g) dt->subtract(doublet(K_iajb_[il], dF_il));
                            add_adjoint(L_ia[static_cast<int>(spin_g)][l], doublet(S_il_ll, dt, true, false));
                        }
                    }
                    add_spin_adjoint(L_iajb, ik, ki, sigma, tau, dT);
                }
            }
            if (include_singles)
                for (int s = 0; s < 2; ++s)
                    for (int m = 0; m < o; ++m) {
                        const int l = lmopair_to_lmos_[ik][m];
                        const auto S = spin_pno_overlap(ik, i_j_to_ij_[l][l], spins[s]);
                        add_adjoint(L_ia[s][l], doublet(S, submatrix_rows(*dN[s], {m}), true, true));
                    }
        }

        double rms3 = 0.0;
#ifdef USING_Einsums
        if (cc) {
            if (miter == 0) {
                std::array<std::vector<SharedMatrix>, 2> L_ia_before;
                std::array<std::vector<SharedMatrix>, 3> L_iajb_before;
                if (n_microiterations > 1) {
                    for (int s = 0; s < 2; ++s) {
                        L_ia_before[s].resize(naocc);
                        for (int i = 0; i < naocc; ++i) L_ia_before[s][i] = L_ia[s][i]->clone();
                    }
                    for (int ds = 0; ds < 3; ++ds) {
                        L_iajb_before[ds].resize(npair);
                        for (int ij = 0; ij < npair; ++ij) L_iajb_before[ds][ij] = L_iajb[ds][ij]->clone();
                    }
                }
                // Apply the AA/BB metric before J23^T and before reversing
                // the T1 dressing. AB and the two singles blocks have unit weight.
                auto L2 = lambda_iajb_spin_;
                for (const auto spin : {DoubleSpinCase::AA, DoubleSpinCase::BB})
                    for (auto& L : L2[static_cast<int>(spin)]) {
                        L = L->clone();
                        L->scale(0.25);
                    }
                cc->Z_ia_ = L_ia;
                cc->Z_iajb_ = L_iajb;
                cc->compute_lambda3(lambda_ia_spin_, L2, cc->lambda_iajbkc_, cc->Z_iajbkc_);
                rms3 = cc->update_lambda3(0.0);
                if (n_microiterations > 1) {
                    for (int s = 0; s < 2; ++s) {
                        L3_ia_cache[s].resize(naocc);
                        for (int i = 0; i < naocc; ++i) {
                            L3_ia_cache[s][i] = L_ia[s][i]->clone();
                            L3_ia_cache[s][i]->subtract(L_ia_before[s][i]);
                        }
                    }
                    for (int ds = 0; ds < 3; ++ds) {
                        L3_iajb_cache[ds].resize(npair);
                        for (int ij = 0; ij < npair; ++ij) {
                            L3_iajb_cache[ds][ij] = L_iajb[ds][ij]->clone();
                            L3_iajb_cache[ds][ij]->subtract(L_iajb_before[ds][ij]);
                        }
                    }
                }
            } else {
                for (int s = 0; s < 2; ++s)
                    for (int i = 0; i < naocc; ++i) L_ia[s][i]->add(L3_ia_cache[s][i]);
                for (int ds = 0; ds < 3; ++ds)
                    for (int ij = 0; ij < npair; ++ij) L_iajb[ds][ij]->add(L3_iajb_cache[ds][ij]);
            }
        }
#endif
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
                if (!dE_iajb[ds][ij]) {
                    L->zero();
                    continue;
                }
                const auto [i, j] = ij_to_i_j_[ij];
                if (s == t) {
                    L->subtract(L_iajb[ds][ji]);
                    L->subtract(L->transpose());
                }
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                L->add(dE_iajb[ds][ij]);
                if (s == t) L_iajb[ds][ji]->copy(L->transpose());
                const double rms = L->rms();
                rms2 = std::isfinite(rms) ? std::max(rms2, rms) : std::numeric_limits<double>::infinity();
                energy += (s == t ? 0.5 : 1.0) * dE_iajb[ds][ij]->vector_dot(lambda_iajb_spin_[ds][ij]);
            }
        }
        if (include_singles) {
            for (int s = 0; s < 2; ++s) {
                spin_enforcer(L_ia[s], spins[s]);
                for (int i = 0; i < naocc; ++i) {
                    const double rms = L_ia[s][i]->rms();
                    if (!std::isfinite(rms)) throw PSIEXCEPTION("Nonfinite RO Lambda singles residual.");
                    rms1 = std::max(rms1, rms);
                    energy += lambda_ia_spin_[s][i]->vector_dot(dE_ia[s][i]);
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
#ifdef USING_Einsums
                if (cc) {
                    set_scalar_variable("DLPNO LAMBDA3 MAX RMS", rms3);
                    set_scalar_variable("DLPNO CCSDT LAMBDA PSEUDOENERGY", energy);
                    cc->Z_ia_ = {};
                    cc->Z_iajb_ = {};
                    cc->Z_iajbkc_ = {};
                    cc->dT_n_ijk_ = {};
                    cc->rho_dbck_cont_lambda_ro_ = {};
                }
#endif
                lambda_solved_ = true;
                stop_iter = true;
                break;
            }
            if (iter > maxiter) {
                stop_iter = true;
                break;
            }
            previous = energy;
        }

        // Use precisely the RO right-hand denominators and allowed SOMO ranges.
        if (include_singles)
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < (s ? nbocc : naocc); ++i) {
                    const int ii = i_j_to_ij_[i][i];
                    for (int a = 0; a < n_pno_[ii] - (s ? 0 : nsomo); ++a) {
                        const double D = F_pno_spin_[s][ii]->get(a, a) - F_lmo[s]->get(i, i);
                        if (std::abs(D) > 1.0e-14)
                            (*lambda_ia_spin_[s][i])(a, 0) -= step * L_ia[s][i]->get(a, 0) / D;
                    }
                }
        for (const auto st : pairs) {
            const int ds = static_cast<int>(st);
            const auto [sigma, tau] = get_spin_pair(st);
            const int s = static_cast<int>(sigma), t = static_cast<int>(tau);
#pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < npair; ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                if (!dE_iajb[ds][ij] || i_j_to_ij_strong_[i][j] == -1) continue;
                for (int a = 0; a < n_pno_[ij] - (s ? 0 : nsomo); ++a)
                    for (int b = 0; b < n_pno_[ij] - (t ? 0 : nsomo); ++b) {
                        const double D = F_pno_spin_[s][ij]->get(a, a) + F_pno_spin_[t][ij]->get(b, b) -
                                         F_lmo[s]->get(i, i) - F_lmo[t]->get(j, j);
                        if (std::abs(D) > 1.0e-14)
                            (*lambda_iajb_spin_[ds][ij])(a, b) -= step * L_iajb[ds][ij]->get(a, b) / D;
                    }
            }
        }
#ifdef USING_Einsums
        if (cc && miter == 0) cc->update_lambda3(step);
#endif
        }  // end miter
        if (stop_iter) break;
        lambda_diis(diis, iter, multipliers, residuals);
    }
    if (!lambda_solved_) throw PSIEXCEPTION("Maximum RO-DLPNO-CCSD Lambda iterations exceeded.");

    diis.reset_subspace();
    // Schur Level I. Frozen weak pairs and the external MP2 complement
    // use their spin-resolved first-order left amplitudes. Lift into the
    // dedicated large-PNO buffer only for (T)_L and (Q)_L, keeping
    // lambda_iajb_spin_ in the small CC PNO frame matching X_pno_.
    if (schur_ && (algorithm_ == DLPNOMethod::CCSD_T || algorithm_ == DLPNOMethod::CCSDT_Q)) {
        for (int ds = 0; ds < 3; ++ds) {
            std::vector<SharedMatrix> small_completed = lambda_iajb_spin_[ds];
            for (const auto& [i, j] : ij_to_i_j_weak_) {
                const int ij = i_j_to_ij_[i][j];
                small_completed[ij] = T_iajb_spin_[ds][ij];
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
    Doo_ = rho_oo_->clone();
    Doo_->scale(-1.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int ii = i_j_to_ij_[i][i], jj = i_j_to_ij_[j][j];

        auto Doo_temp = linalg::triplet(lambda_ia_[i], S_PNO(ii, jj), T_ia_[j], true, false, false);
        (*Doo_)(i, j) -= Doo_temp->get(0, 0);
    } // end ij

    // Zero out buffers

    // Thread and OMP Parallel Info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    std::vector<std::vector<SharedMatrix>> D_ov_buffer(nthreads);
    for (int thread = 0; thread < nthreads; ++thread) {
        D_ov_buffer[thread].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            D_ov_buffer[thread][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        }
    }

    // Occupied-virtual block, starting with the first term of Toth Eq. A3.
    Dov_.resize(naocc);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        Dov_[i] = T_ia_[i]->clone();
        Dov_[i]->scale(2.0);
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
        auto D_ov_temp = linalg::triplet(S_PNO(ii, ij), Tt_iajb_[ij], S_PNO(ij, jj));
        D_ov_buffer[thread][i]->add(linalg::doublet(D_ov_temp, lambda_ia_[j]));

        // Toth Eq. A3, third term
        auto T_i_to_j = linalg::doublet(S_PNO(ii, jj), T_ia_[j]);
        T_i_to_j->scale(rho_oo_->get(j, i));
        D_ov_buffer[thread][i]->subtract(T_i_to_j);
    }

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
            auto rho_vv_temp = linalg::triplet(T_ia_[i], S_mn_ii, rho_vv_[mn], true, true, false);
            D_ov_buffer[thread][i]->subtract(linalg::doublet(S_mn_ii, rho_vv_temp, true, true));
        } // end i
    } // end mn

    for (int i = 0; i < naocc; ++i) {
        for (int thread = 0; thread < nthreads; ++thread) {
            Dov_[i]->add(D_ov_buffer[thread][i]);
        } // end thread
    } // end int i

    Dvv_pair_.resize(n_lmo_pairs);
    // Pair-resolved virtual-virtual block rho^VV_ij (Toth Eq. A4).
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        Dvv_pair_[ij] = rho_vv_[ij]->clone();
    }

    Dvv_singles_.resize(naocc);
    // Singles contribution to the virtual-virtual block (Toth Eq. A5).
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];

        Dvv_singles_[i] = std::make_shared<Matrix>(n_pno_[ii], n_pno_[ii]);

        for (int a = 0; a < n_pno_[ii]; ++a) {
            for (int b = 0; b < n_pno_[ii]; ++b) {
                Dvv_singles_[i]->set(a, b, T_ia_[i]->get(a, 0) * lambda_ia_[i]->get(b, 0));
            } // end b
        } // end a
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
    auto D_ao = linalg::doublet(C_lmo_, C_lmo_, false, true);
    D_ao->scale(2.0);
    auto C_core = reference_wavefunction_->Ca_subset("AO", "FROZEN_OCC");
    if (C_core->ncol() > 0) {
        auto D_core = linalg::doublet(C_core, C_core, false, true);
        D_core->scale(2.0);
        D_ao->add(D_core);
    }

    // Correlated occupied-occupied block (Toth Eq. A2).
    D_ao->add(linalg::triplet(C_lmo_, Doo_, C_lmo_, false, false, true));

    // Correlated pair virtual-virtual blocks (Toth Eq. A4).
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        auto C_pno = submatrix_cols(*C_pao_, lmopair_to_paos_[ij]);
        C_pno = linalg::doublet(C_pno, X_pno_[ij]);
        D_ao->add(linalg::triplet(C_pno, Dvv_pair_[ij], C_pno, false, false, true));
    }

    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        auto C_i = submatrix_cols(*C_lmo_, std::vector<int>{i});
        auto C_pno = submatrix_cols(*C_pao_, lmopair_to_paos_[ii]);
        C_pno = linalg::doublet(C_pno, X_pno_[ii]);

        // Correlated occupied-virtual block (Toth Eq. A3), plus Lambda1 as
        // the opposite-direction block. Hermitization supplies the transpose
        // without changing contractions with Hermitian one-electron operators.
        auto Dov_total = Dov_[i]->clone();
        Dov_total->add(lambda_ia_[i]);
        D_ao->add(linalg::triplet(C_i, Dov_total, C_pno, false, true, true));

        // Correlated singles virtual-virtual block (Toth Eq. A5).
        D_ao->add(linalg::triplet(C_pno, Dvv_singles_[i], C_pno, false, false, true));
    }

    D_ao->hermitivitize();
    D_ao->set_name("DLPNO-CCSD spin-summed AO OPDM");
    set_array_variable("DLPNO-CCSD AO OPDM", D_ao);
    return D_ao;
}

} // end dlpno
} // end psi
