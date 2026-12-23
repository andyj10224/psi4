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
    const size_t naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    size_t singles = 0, doubles = 0, beta = 0, F_vv = 0, gamma_delta = 0;
    size_t vvv = 0, ov = 0, delta_imae = 0, F_knia = 0;
    size_t overlap_buffer = 0, alpha_buffer = 0, df_buffer = 0;

#pragma omp parallel for reduction(+ : singles, doubles, beta, F_vv, gamma_delta, vvv, ov, delta_imae, F_knia) \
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
        if (include_singles) {
            vvv += 4 * npno_jj * npno_ij * npno_ij;
            ov += 4 * nlmo_ij * npno_ij;
            delta_imae += npno_ii * npno_jj;
        }
        std::vector<int> paos;
        for (const int n : lmopair_to_lmos_[ij]) {
            gamma_delta += npno_ij * (n_pno_[i_j_to_ij_[j][n]] + n_pno_[i_j_to_ij_[n][i]]);
            if (include_singles) F_knia += n_pno_[i_j_to_ij_[n][n]];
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
    if (schur_) {
        if (include_singles) response += singles;
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const size_t v = n_pno_[i_j_to_ij_[i][j]];
            response += v * v;
        }
    }
    const size_t lambda1 = vvv + ov + delta_imae + F_knia;
    const size_t fixed = beta + gamma_delta + F_vv + naocc * naocc;
    // Lambda2, barred Lambda2, both residual blocks, rho^VV and rho^OO.
    const size_t iter = 5 * doubles + naocc * naocc + singles + (include_singles ? (1 + nthreads) * singles : 0);
    const size_t vectors = 2 * (doubles + (include_singles ? singles : 0));
    const size_t diis = vectors * options_.get_int("DIIS_MAX_VECS");
    const size_t scratch = nthreads * (alpha_buffer + overlap_buffer + df_buffer);
    const size_t total = lambda1 + fixed + iter + response + diis + std::max(vectors, scratch);

    // 1 GB = 1000^3 = 10^9 Bytes
    constexpr double gb = sizeof(double) * 1.e-9;
    outfile->Printf("  ==> Lambda DLPNO-CCSD Memory Estimate <==\n\n");
    outfile->Printf("    S(ij,kl) overlaps                 : %s\n", low_memory_overlap_ ? "semi-direct" : "stored");
    outfile->Printf("    Lambda1 intermediates             : %9.5f [GB]\n", lambda1 * gb);
    outfile->Printf("      Three-virtual blocks            : %9.5f [GB]\n", vvv * gb);
    outfile->Printf("    Fock, beta, gamma and delta       : %9.5f [GB]\n", fixed * gb);
    outfile->Printf("    Amplitudes, residuals and density : %9.5f [GB]\n", iter * gb);
    if (schur_) outfile->Printf("    Weak Lambda2 and singles source   : %9.5f [GB]\n", response * gb);
    outfile->Printf("    In-core DIIS history (full)       : %9.5f [GB]\n", diis * gb);
    outfile->Printf("    Flattened DIIS vectors            : %9.5f [GB]\n", vectors * gb);
    outfile->Printf("    Alpha and overlap setup           : %9.5f [GB]\n", nthreads * (alpha_buffer + overlap_buffer) * gb);
    outfile->Printf("    Disk integral buffers             : %9.5f [GB]\n", nthreads * df_buffer * gb);
    outfile->Printf("    Additional Lambda storage         : %9.5f [GB]\n", total * gb);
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
    outfile->Printf("    %-31s %-21s %-18s %9.3f\n", name, toth, jiang, elapsed.count());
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

    if (include_singles) compute_lambda1_intermediates();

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

void DLPNOCCSD::solve_lambda(bool include_singles) {

    // Solve dL_CCSD/dT = 0 for the left amplitudes after the right-hand CCSD
    // amplitudes have converged. Lambda1 stays zero in the Lambda2-only variant.
    reset_lambda_state();

    const int n_lmo_pairs = ij_to_i_j_.size();
    const int naocc = nalpha_ - nfrzc();

    // Thread and OMP Parallel info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    estimate_lambda_memory(include_singles, nthreads);
    compute_lambda_intermediates(include_singles);

    outfile->Printf("\n  ==> Lambda DLPNO-CCSD <==\n\n");
    outfile->Printf("    Left amplitudes: %s\n", include_singles ? "Lambda1 + Lambda2" : "Lambda2 only");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                            Pseudoenergy    Delta E     Max RMS1   Max RMS2   Time (s)\n");

    // => Initialize Residuals and Amplitudes <= //

    std::vector<SharedMatrix> L_ia(include_singles ? naocc : 0);
    std::vector<SharedMatrix> Ln_iajb(n_lmo_pairs);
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
    if (schur_ && include_singles) {
        dE_ia.resize(naocc);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            dE_ia[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
            for (const int j : lmopair_to_lmos_[ii]) {
                const int ij = i_j_to_ij_[i][j], jj = i_j_to_ij_[j][j];
                const auto S_i = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ii]);
                const auto S_j = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[jj]);
                const auto Si = linalg::triplet(X_pno_large_[ij], S_i, X_pno_[ii], true, false, false);
                const auto Sj = linalg::triplet(X_pno_large_[ij], S_j, X_pno_[jj], true, false, false);
                auto L = K_iajb_large_[ij]->clone();
                L->scale(2.0);
                L->subtract(K_iajb_large_[ij]->transpose());
                dE_ia[i]->axpy(2.0, linalg::triplet(Si, L, linalg::doublet(Sj, T_ia_[j]), true, false, false));
                const auto T_j = linalg::doublet(S_PNO(ij, jj), T_ia_[j]);
                dE_ia[i]->axpy(-2.0, linalg::triplet(S_PNO(ii, ij), L_iajb_[ij], T_j));
            }
        }
    }

    // => Initialize Doubles Residuals and Amplitudes <= //

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        lambda_iajb_[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        lambda_iajb_bar_[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        L_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        Ln_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
    }

    // => Thread buffers <= //

    std::vector<std::vector<SharedMatrix>> L_ia_buffer(include_singles ? nthreads : 0);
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
    // The CC blocks follow Toth et al., JCTC 22, 7667 (2026).
    // In the triangular approximation the weak equations are MP2 equations.
    // Keep their multipliers out of J_CC^T Lambda. The weak target of the
    // ordinary CC transpose contraction supplies dE/dT_w + J_sw^T Lambda_s.
    auto lambda2 = lambda_iajb_;
    if (schur_) {
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const int ij = i_j_to_ij_[i][j];
            lambda2[ij] = lambda_iajb_[ij]->clone();
        }
        outfile->Printf("    MP2 transpose response for %zu ordered weak pairs.\n", ij_to_i_j_weak_.size());
    }
    lambda_vecs.insert(lambda_vecs.end(), lambda2.begin(), lambda2.end());
    L_vecs.insert(L_vecs.end(), L_iajb.begin(), L_iajb.end());

    int iteration = 1;
    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    const double damping = options_.get_double("DLPNO_LAMBDA_DAMPING");
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, l_converged = false;

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "LCCSD DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::InCore);

    while (!(e_converged && l_converged)) {
        // RMS of residual per single LMO, for assessing convergence
        std::vector<double> L_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> L_iajb_rms(n_lmo_pairs, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

        // Density intermediates entering both residuals (Toth Eqs. 53--54).
        form_goo();

        // Lambda-doubles residual (Toth Eqs. 75 and 86--91).
        compute_L_iajb(L_iajb, Ln_iajb, include_singles);

        // Add A_ww^T Lambda_w. The real symmetric Fock matrix and the two
        // transposed overlaps give the same action as the PNO-LMP2 residual.
        if (schur_) {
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

            // Dynamic Damping (inactive, so no previous residual is stored)
            /*
            double m = (iteration > 10) ? -L_iajb[ij]->vector_dot(K_iajb_[ij]) / L_iajb_prev[ij]->vector_dot(K_iajb_[ij]) : -0.3;
            double alpha = (m > 0.0) ? 1.0 : 1.0 / (1.0 - m);
            */

            for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                    double val = lambda2[ij]->get(a_ij, b_ij) - (1.0 - damping) * L_iajb[ij]->get(a_ij, b_ij) /
                                    (e_pno_[ij]->get(a_ij) + e_pno_[ij]->get(b_ij) - F_lmo_->get(i,i) - F_lmo_->get(j,j));
                    lambda2[ij]->set(a_ij, b_ij, val);
                }
            }
            // L_iajb[ij]->scale(alpha);
        }

        if (include_singles) {
            // Lambda2 has changed, so rebuild Eqs. 53--54 before Lambda1.
            form_goo();

            // Lambda-singles residual (Toth Eqs. 58 and 67--72).
            compute_L_ia(L_ia, L_ia_buffer);

            // Track the largest occupied-domain RMS as the Lambda1 metric.
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                if (schur_) L_ia[i]->add(dE_ia[i]);
                L_ia_rms[i] = L_ia[i]->rms();
            }

            // Jacobi update of Lambda1 with its diagonal PNO denominator.
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];

                // Dynamic Damping (inactive, so no previous residual is stored)
                /*
                double m = (iteration > 10) ? -L_ia[i]->vector_dot(linalg::doublet(K_iajb_[ii], L_ia[i]))
                                            / L_ia_prev[i]->vector_dot(linalg::doublet(K_iajb_[ii], L_ia_prev[i])) : -0.3;
                double alpha = (m > 0.0) ? 1.0 : 1.0 / (1.0 - m);
                */

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    double val = lambda_ia_[i]->get(a_ii, 0) - (1.0 - damping) * L_ia[i]->get(a_ii, 0) / (e_pno_[ii]->get(a_ii) - F_lmo_->get(i,i));
                    lambda_ia_[i]->set(a_ii, 0, val);
                }
                // L_ia[i]->scale(alpha);
            }
        }

        auto lambda_vecs_flat = flatten_mats(lambda_vecs);
        auto L_vecs_flat = flatten_mats(L_vecs);

        if (iteration == 1) {
            diis.set_error_vector_size(L_vecs_flat);
            diis.set_vector_size(lambda_vecs_flat);
        }

        diis.add_entry(L_vecs_flat.get(), lambda_vecs_flat.get());
        diis.extrapolate(lambda_vecs_flat.get());

        copy_flat_mats(lambda_vecs_flat, lambda_vecs);

        // Rebuild the spin-adapted Lambda2 combination (Toth Eq. 55) and use
        // its conventional pseudoenergy as an inexpensive iteration diagnostic;
        // this value is not reported as a physical correlation energy.
        e_curr = include_singles ? singles_fock_energy(lambda_ia_) : 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            lambda_iajb_bar_[ij]->copy(lambda_iajb_[ij]);
            lambda_iajb_bar_[ij]->scale(0.5);
            lambda_iajb_bar_[ij]->add(lambda_iajb_[ij]->transpose());

            e_curr += 0.5 * K_iajb_[ij]->vector_dot(lambda2[ij]);
        }

        double l_curr1 = *max_element(L_ia_rms.begin(), L_ia_rms.end());
        double l_curr2 = *max_element(L_iajb_rms.begin(), L_iajb_rms.end());

        l_converged = (fabs(l_curr1) < options_.get_double("R_CONVERGENCE"));
        l_converged &= (fabs(l_curr2) < options_.get_double("R_CONVERGENCE"));
        e_converged = (fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE"));

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - time_start;

        outfile->Printf("  @Lambda-CCSD iter %3d: %16.12f %10.3e %10.3e %10.3e %8.3f\n",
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
    if (schur_) {
        double sc_response = 0.0, dipole_response = 0.0;
        for (const auto& [i, j] : ij_to_i_j_weak_) {
            const int ij = i_j_to_ij_[i][j];
            if (!R_sc_weak_[ij]) continue;
            sc_response += lambda2[ij]->vector_dot(R_sc_weak_[ij]);
            dipole_response += lambda2[ij]->vector_dot(dR_sc_weak_[ij]);
        }
        set_scalar_variable("DLPNO WEAK LAMBDA SC-LMP2 RESPONSE", sc_response);
        set_scalar_variable("DLPNO WEAK LAMBDA DIPOLE RESPONSE", dipole_response);
        outfile->Printf("    Weak Lambda response to the SC-LMP2 source = %16.9e\n", sc_response);
        outfile->Printf("    Weak Lambda response through dipole pairs  = %16.9e\n", dipole_response);
        R_sc_weak_.clear();
        dR_sc_weak_.clear();
    }
    lambda_iajb_ = std::move(lambda2);
    clear_lambda_intermediates();
    lambda_solved_ = true;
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
