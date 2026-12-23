/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
 * of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along with Psi4; if not, write to the Free
 * Software Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "dlpno.h"
#include "sparse.h"

#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

namespace {

constexpr std::array<SpinCase, 2> kSpins = {SpinCase::Alpha, SpinCase::Beta};
constexpr std::array<TripleSpinCase, 4> kTripleSpins = {TripleSpinCase::AAA, TripleSpinCase::AAB, TripleSpinCase::BBA,
                                                        TripleSpinCase::BBB};

const char* triple_spin_label(TripleSpinCase spin) {
    switch (spin) {
        case TripleSpinCase::AAA:
            return "AAA";
        case TripleSpinCase::AAB:
            return "AAB";
        case TripleSpinCase::BBA:
            return "BBA";
        case TripleSpinCase::BBB:
            return "BBB";
    }
    return "UNKNOWN";
}

inline double cube_get(const SharedMatrix& X, int n, int a, int b, int c) { return X->get(a, b * n + c); }

inline void cube_set(const SharedMatrix& X, int n, int a, int b, int c, double value) { X->set(a, b * n + c, value); }

inline void cube_add(const SharedMatrix& X, int n, int a, int b, int c, double value) {
    X->add(0, a, b * n + c, value);
}

// Only the O(n^3) index permutation remains outside BLAS.
// Read both (a,b*c) and (a*b,c) products in contiguous abc order.
void ro_add_permuted_cube(const SharedMatrix& result, const SharedMatrix& source, int n,
                         const std::array<int, 3>& axes, double scale) {
    const auto src = source->get_pointer();
    auto dst = result->get_pointer();
    const size_t nn = static_cast<size_t>(n) * n;
    if (axes == std::array<int, 3>{0, 1, 2}) {
        C_DAXPY(n * nn, scale, src, 1, dst, 1);
        return;
    }
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int c = 0; c < n; ++c) {
                const std::array<int, 3> index = {a, b, c};
                dst[a * nn + b * n + c] +=
                    scale * src[index[axes[0]] * nn + index[axes[1]] * n + index[axes[2]]];
            }
        }
    }
}

}  // namespace

RO_DLPNOCCSD_T::RO_DLPNOCCSD_T(SharedWavefunction ref_wfn, Options& options) : RO_DLPNOCCSD(ref_wfn, options) {}

RO_DLPNOCCSD_T::~RO_DLPNOCCSD_T() = default;

void RO_DLPNOCCSD_T::ro_print_header() {
    const bool t0_only = options_.get_bool("T0_APPROXIMATION");
    const std::string triples_algorithm = t0_only ? "SEMICANONICAL (T0)" : "ITERATIVE (T)";
    const double t_cut_tno = options_.get_double("T_CUT_TNO");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                 RO-DLPNO-CCSD(T)              \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  Open-shell triples equations: DOI 10.1063/1.5127550\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Detailed DLPNO triples thresholds and cutoffs:\n");
    outfile->Printf("    ALGORITHM                    = %6s\n", triples_algorithm.c_str());
    outfile->Printf("    T_CUT_TNO (T0)              = %6.3e\n", t_cut_tno);
    outfile->Printf("    T_CUT_DO_TRIPLES (T0)       = %6.3e\n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("    T_CUT_MKN_TRIPLES (T0)      = %6.3e\n", options_.get_double("T_CUT_MKN_TRIPLES"));
    outfile->Printf("    T_CUT_TRIPLES_WEAK (T0)     = %6.3e\n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    outfile->Printf("    T_CUT_TNO_PRE (T0)          = %6.3e\n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO_TRIPLES_PRE (T0)   = %6.3e\n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("    T_CUT_MKN_TRIPLES_PRE (T0)  = %6.3e\n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));
    if (!t0_only) {
        outfile->Printf("    T_CUT_TNO_STRONG (T)        = %6.3e\n",
                        t_cut_tno * options_.get_double("T_CUT_TNO_STRONG_SCALE"));
        outfile->Printf("    T_CUT_TNO_WEAK (T)          = %6.3e\n",
                        t_cut_tno * options_.get_double("T_CUT_TNO_WEAK_SCALE"));
        outfile->Printf("    F_CUT_T (T)                 = %6.3e\n", options_.get_double("F_CUT_T"));
        outfile->Printf("    T_CUT_ITER (T)              = %6.3e\n", options_.get_double("T_CUT_ITER"));
    }
    outfile->Printf("    MIN_TNOS                    = %6d\n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS      = %6d\n\n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
}

SharedMatrix RO_DLPNOCCSD_T::ro_triples_permuter(const SharedMatrix& X, TripleSpinCase spin, int i, int j, int k) {
    const int n = X->nrow();
    // Callers only read the permuted tensor. An identity permutation may
    // safely share the neighboring amplitude, including disk-loaded blocks.
    if (i <= j && ((spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA) || j <= k)) return X;
    SharedMatrix Xperm = std::make_shared<Matrix>(n, n * n);

    if (spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA) {
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                for (int c = 0; c < n; ++c) cube_set(Xperm, n, a, b, c, cube_get(X, n, b, a, c));
            }
        }
        return Xperm;
    }

    int perm_idx = 5;
    if (i <= j && j <= k) {
        perm_idx = 0;
    } else if (i <= k && k <= j) {
        perm_idx = 1;
    } else if (j <= i && i <= k) {
        perm_idx = 2;
    } else if (j <= k && k <= i) {
        perm_idx = 3;
    } else if (k <= i && i <= j) {
        perm_idx = 4;
    }

    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int c = 0; c < n; ++c) {
                double X_abc = 0.0;
                if (perm_idx == 0) X_abc = cube_get(X, n, a, b, c);
                if (perm_idx == 1) X_abc = cube_get(X, n, a, c, b);
                if (perm_idx == 2) X_abc = cube_get(X, n, b, a, c);
                if (perm_idx == 3) X_abc = cube_get(X, n, b, c, a);
                if (perm_idx == 4) X_abc = cube_get(X, n, c, a, b);
                if (perm_idx == 5) X_abc = cube_get(X, n, c, b, a);
                cube_set(Xperm, n, a, b, c, X_abc);
            }
        }
    }
    return Xperm;
}

void RO_DLPNOCCSD_T::triples_spin_enforcer(SharedMatrix& X, TripleSpinCase spin, int i, int j, int k) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const auto spins = get_spin_triple(spin);
    const std::array<int, 3> occ = {i, j, k};

    if (i == j || ((spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) && (i == k || j == k))) {
        X->zero();
        return;
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (spins[axis] == SpinCase::Beta && occ[axis] >= nbocc) {
            X->zero();
            return;
        }
    }

    if (nsomo == 0) return;
    const int n = X->nrow();
    const int ntno_alpha = n - nsomo;
    auto X_abc = X->get_pointer();
    const size_t nn = static_cast<size_t>(n) * n;
    // Clear only forbidden contiguous slabs/rows/tails; do not scan every
    // allowed element of the cube to discover that it needs no change.
    const int a_end = spins[0] == SpinCase::Alpha ? ntno_alpha : n;
    const int b_end = spins[1] == SpinCase::Alpha ? ntno_alpha : n;
    if (a_end < n) std::fill(X_abc + a_end * nn, X_abc + n * nn, 0.0);
    for (int a = 0; a < a_end; ++a) {
        auto slab = X_abc + a * nn;
        if (b_end < n) std::fill(slab + b_end * n, slab + nn, 0.0);
        if (spins[2] == SpinCase::Alpha) {
            for (int b = 0; b < b_end; ++b)
                std::fill(slab + b * n + ntno_alpha, slab + (b + 1) * n, 0.0);
        }
    }
}

void RO_DLPNOCCSD_T::ro_triples_sparsity(bool prescreening) {
    timer_on("RO Triples Sparsity");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();

    if (prescreening) {
        ijk_to_i_j_k_ro_.clear();
        for (auto& active : active_ijk_spin_) active.clear();

        const int max_weak_pairs = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");
        for (int i = 0; i < naocc; ++i) {
            for (int j = i + 1; j < naocc; ++j) {
                const int ij = i_j_to_ij_[i][j];
                if (ij == -1) continue;
                for (const int k : lmopair_to_lmos_[ij]) {
                    const int ik = i_j_to_ij_[i][k];
                    const int jk = i_j_to_ij_[j][k];
                    if (ik == -1 || jk == -1) continue;

                    int weak_pair_count = 0;
                    if (i_j_to_ij_weak_[i][j] != -1) ++weak_pair_count;
                    if (i_j_to_ij_weak_[i][k] != -1) ++weak_pair_count;
                    if (i_j_to_ij_weak_[j][k] != -1) ++weak_pair_count;
                    if (weak_pair_count > max_weak_pairs) continue;

                    std::array<bool, 4> active = {j < k,                   // AAA: i < j < k
                                                  k < nbocc,               // AAB: i < j, k beta occupied
                                                  i < nbocc && j < nbocc,  // BBA: i < j beta occupied, k alpha occupied
                                                  j < k && k < nbocc};     // BBB: i < j < k beta occupied

                    if (std::find(active.begin(), active.end(), true) == active.end()) continue;
                    ijk_to_i_j_k_ro_.emplace_back(i, j, k);
                    for (int ts = 0; ts < 4; ++ts) active_ijk_spin_[ts].push_back(active[ts]);
                }
            }
        }
    } else {
        const double t_cut_triples_weak = options_.get_double("T_CUT_TRIPLES_WEAK");
        de_lccsd_t_screened_ro_ = de_screened_lambda_ = 0.0;
        de_lccsd_t_screened_spin_ro_.fill(0.0);

        std::vector<std::tuple<int, int, int>> retained_triplets;
        std::array<std::vector<bool>, 4> retained_active;
        for (int old_ijk = 0; old_ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++old_ijk) {
            if (std::fabs(e_ijk_ro_[old_ijk]) < t_cut_triples_weak &&
                (!lambda_requested_ || std::fabs(e_ijk_lambda_[old_ijk]) < t_cut_triples_weak)) {
                if (lambda_requested_) de_screened_lambda_ += e_ijk_lambda_[old_ijk];
                for (const TripleSpinCase spin : kTripleSpins) {
                    const int ts = static_cast<int>(spin);
                    if (!active_ijk_spin_[ts][old_ijk]) continue;
                    de_lccsd_t_screened_ro_ += e_ijk_spin_[ts][old_ijk];
                    de_lccsd_t_screened_spin_ro_[ts] += e_ijk_spin_[ts][old_ijk];
                }
                continue;
            }

            retained_triplets.push_back(ijk_to_i_j_k_ro_[old_ijk]);
            for (int ts = 0; ts < 4; ++ts) retained_active[ts].push_back(active_ijk_spin_[ts][old_ijk]);
        }
        ijk_to_i_j_k_ro_ = std::move(retained_triplets);
        active_ijk_spin_ = std::move(retained_active);
    }

    for (auto& ijk_map : i_j_k_to_ijk_spin_) ijk_map.clear();
    for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            auto& ijk_map = i_j_k_to_ijk_spin_[ts];
            if (spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA) {
                ijk_map[triplet_key(i, j, k, naocc)] = ijk;
                ijk_map[triplet_key(j, i, k, naocc)] = ijk;
            } else {
                const std::array<std::array<int, 3>, 6> permutations = {
                    std::array<int, 3>{i, j, k}, std::array<int, 3>{i, k, j}, std::array<int, 3>{j, i, k},
                    std::array<int, 3>{j, k, i}, std::array<int, 3>{k, i, j}, std::array<int, 3>{k, j, i}};
                for (const auto& p : permutations) ijk_map[triplet_key(p[0], p[1], p[2], naocc)] = ijk;
            }
        }
    }

    const int ntriplets = ijk_to_i_j_k_ro_.size();
    tno_scale_ro_.assign(ntriplets, 1.0);

    const double t_cut_mkn = options_.get_double(prescreening ? "T_CUT_MKN_TRIPLES_PRE" : "T_CUT_MKN_TRIPLES");
    const double t_cut_do = options_.get_double(prescreening ? "T_CUT_DO_TRIPLES_PRE" : "T_CUT_DO_TRIPLES");

    if (prescreening) lmo_populations_ = lmo_populations(true);
    const auto [lmo_to_ribfs, lmo_to_paos] = lmo_domains(t_cut_mkn, t_cut_do);

    lmotriplet_to_ribfs_ro_.assign(ntriplets, {});
    lmotriplet_to_lmos_ro_.assign(ntriplets, {});
    lmotriplet_to_paos_ro_.assign(ntriplets, {});

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        lmotriplet_to_ribfs_ro_[ijk] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], lmo_to_ribfs[k]));
        lmotriplet_to_paos_ro_[ijk] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], lmo_to_paos[k]));
        for (const int l : lmopair_to_lmos_[i_j_to_ij_[i][j]]) {
            if (i_j_to_ij_[k][l] != -1) lmotriplet_to_lmos_ro_[ijk].push_back(l);
        }
    }

    std::array<int, 4> case_counts{};
    for (int ts = 0; ts < 4; ++ts) {
        case_counts[ts] = std::count(active_ijk_spin_[ts].begin(), active_ijk_spin_[ts].end(), true);
    }
    outfile->Printf("    Retained oriented RO triplets: AAA %d, AAB %d, BBA %d, BBB %d (%d shared domains)\n",
                    case_counts[0], case_counts[1], case_counts[2], case_counts[3], ntriplets);

    timer_off("RO Triples Sparsity");
}

void RO_DLPNOCCSD_T::ro_sort_triplets(double E_T0) {
    timer_on("RO Sort Triplets");
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    std::vector<std::pair<int, double>> ijk_e_pairs(ntriplets);
    for (int ijk = 0; ijk < ntriplets; ++ijk) ijk_e_pairs[ijk] = {ijk, e_ijk_ro_[ijk]};
    std::sort(ijk_e_pairs.begin(), ijk_e_pairs.end(), compare_pair_energy);

    const double strong_scale = options_.get_double("T_CUT_TNO_STRONG_SCALE");
    const double weak_scale = options_.get_double("T_CUT_TNO_WEAK_SCALE");
    is_strong_triplet_ro_.assign(ntriplets, false);
    tno_scale_ro_.assign(ntriplets, weak_scale);

    double e_curr = 0.0;
    int nstrong = 0;
    const double e_target = 0.9 * std::fabs(E_T0);
    for (const auto& [ijk, energy] : ijk_e_pairs) {
        is_strong_triplet_ro_[ijk] = true;
        tno_scale_ro_[ijk] = strong_scale;
        e_curr += std::fabs(energy);
        ++nstrong;
        if (e_curr >= e_target) break;
    }
    outfile->Printf("    Number of strong RO triplet domains: %d of %d\n\n", nstrong, ntriplets);
    timer_off("RO Sort Triplets");
}

SharedMatrix RO_DLPNOCCSD::tno_pair_density(int ij) {
    // D_ij = [D(T_ij^aa)/4 + D(T_ij^ab)/2 + D(T_ij^ba)/2 + D(T_ij^bb)/4] / (1 + delta_ij)
    const int npno_ij = n_pno_[ij];
    SharedMatrix D_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
    // The spin trace includes both mixed-spin orientations and exactly recovers the established restricted
    // density D(T) + 1/2 D(T - T^T) when the alpha and beta amplitudes coincide.
    // D(T) = T T^T + T^T T is invariant to transposing T.
    // Use AB(ji) directly for BA(ij), avoiding an amplitude copy.
    const auto& T_aa = T_iajb_spin_[static_cast<int>(DoubleSpinCase::AA)];
    const auto& T_ab = T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)];
    const auto& T_bb = T_iajb_spin_[static_cast<int>(DoubleSpinCase::BB)];
    for (const auto& [T_ij, scale] : {std::pair{T_aa[ij], 0.25}, {T_ab[ij], 0.5},
                                      {T_ab[ij_to_ji_[ij]], 0.5}, {T_bb[ij], 0.25}}) {
        SharedMatrix D_ij_spin = linalg::doublet(T_ij, T_ij, false, true);
        D_ij_spin->add(linalg::doublet(T_ij, T_ij, true, false));
        D_ij_spin->scale(scale);
        D_ij->add(D_ij_spin);
    }
    const auto& [i, j] = ij_to_i_j_[ij];
    if (i == j) D_ij->scale(0.5);
    return D_ij;
}

void RO_DLPNOCCSD_T::ro_tno_transform(double tno_tolerance, OrbitalEigenpairs* tno_cache) {
    timer_on("RO TNO Transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int ntriplets = ijk_to_i_j_k_ro_.size();

    n_tno_ro_.assign(ntriplets, 0);
    for (auto& fock : F_tno_spin_) fock.assign(ntriplets, nullptr);

    const size_t budget = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t fixed = ro_triples_fixed_memory();
    size_t cache_budget = fixed < budget ? std::min(static_cast<size_t>(memory_ / (20 * sizeof(double))),
                                                    (budget - fixed) / 2) : 0;
    SharedMatrix F_pao_avg = F_pao_a_->clone();
    F_pao_avg->add(F_pao_b_);
    F_pao_avg->scale(0.5);

    std::vector<double> tno_cutoff(ntriplets);
    for (int ijk = 0; ijk < ntriplets; ++ijk) tno_cutoff[ijk] = tno_scale_ro_[ijk] * tno_tolerance;
    std::vector<SharedVector> e_tno;
    build_tnos(ijk_to_i_j_k_ro_, lmotriplet_to_paos_ro_, F_pao_avg, nsomo, cache_budget, tno_cutoff,
               tno_cache, X_tno_ro_, e_tno);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const auto& paos_ijk = lmotriplet_to_paos_ro_[ijk];
        const int npao = paos_ijk.size();
        const int npao_ext = npao - nsomo;

        if (npao_ext < 0 || (!X_tno_ro_[ijk] && !nsomo)) continue;
        SharedMatrix X_tno_ext = X_tno_ro_[ijk];
        const int ntno_ext = X_tno_ext ? X_tno_ext->ncol() : 0;
        const int ntno = ntno_ext + nsomo;
        SharedMatrix X_tno_ijk = std::make_shared<Matrix>(npao, ntno);
        for (int u = 0; u < npao_ext; ++u) {
            for (int a = 0; a < ntno_ext; ++a) X_tno_ijk->set(u, a, X_tno_ext->get(u, a));
        }
        // Preserve the SOMO block as explicit trailing orbitals so all existing spin masks remain exact.
        for (int s = 0; s < nsomo; ++s) X_tno_ijk->set(npao_ext + s, ntno_ext + s, 1.0);

        X_tno_ro_[ijk] = X_tno_ijk;
        n_tno_ro_[ijk] = ntno;
        const std::array<SharedMatrix, 2> F_pao_spin = {F_pao_a_, F_pao_b_};
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            SharedMatrix F_pao_ijk = submatrix_rows_and_cols(*F_pao_spin[s], paos_ijk, paos_ijk);
            F_tno_spin_[s][ijk] = linalg::triplet(X_tno_ijk, F_pao_ijk, X_tno_ijk, true, false, false);
            matrix_spin_enforcer_vv(F_tno_spin_[s][ijk], sigma);
        }
    }

    if (ntriplets == 0) {
        outfile->Printf("    No RO triples survived screening.\n\n");
        timer_off("RO TNO Transform");
        return;
    }
    int tno_count_total = 0;
    int tno_count_min = C_pao_->ncol();
    int tno_count_max = 0;
    for (const int ntno : n_tno_ro_) {
        tno_count_total += ntno;
        tno_count_min = std::min(tno_count_min, ntno);
        tno_count_max = std::max(tno_count_max, ntno);
    }
    outfile->Printf("    RO TNOs per shared triplet domain: avg %d, min %d, max %d\n\n",
                    tno_count_total / ntriplets, tno_count_min, tno_count_max);
    timer_off("RO TNO Transform");
}

SharedMatrix RO_DLPNOCCSD_T::project_T2(int ijk, int p, int q, SpinCase spin_p, SpinCase spin_q,
                                        std::unordered_map<size_t, SharedMatrix>& T2_tno, bool left) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc();
    const int ntno = n_tno_ro_[ijk], nsomo = naocc - nbocc;
    const size_t key = ((static_cast<size_t>(p) * naocc + q) * 2 + static_cast<int>(spin_p)) * 2 +
                       static_cast<int>(spin_q);
    SharedMatrix& T_pq = T2_tno[2 * key + left];
    if (T_pq) return T_pq;
    const int pq = i_j_to_ij_[p][q];
    if (pq == -1 || (spin_p == SpinCase::Beta && p >= nbocc) || (spin_q == SpinCase::Beta && q >= nbocc)) {
        T_pq = std::make_shared<Matrix>(ntno, ntno);
        return T_pq;
    }

    SharedMatrix S_pao_ijk =
        submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pq], lmotriplet_to_paos_ro_[ijk]);
    S_pao_ijk = linalg::doublet(S_pao_ijk, X_tno_ro_[ijk]);
    SharedMatrix S_pq_ijk = linalg::doublet(X_pno_[pq], S_pao_ijk, true, false);
    const auto& amplitudes = left ? lambda_iajb_spin_ : T_iajb_spin_;
    const int ds = static_cast<int>(to_double_spin(spin_p, spin_q));
    const auto& T = amplitudes[ds][spin_p <= spin_q ? pq : ij_to_ji_[pq]];
    T_pq = linalg::triplet(S_pq_ijk, T, S_pq_ijk, true, spin_p > spin_q, false);
    const int ntno_alpha = ntno - nsomo;
    if (spin_p == SpinCase::Alpha) {
        for (int a = ntno_alpha; a < ntno; ++a) T_pq->zero_row(0, a);
    }
    if (spin_q == SpinCase::Alpha) {
        for (int b = ntno_alpha; b < ntno; ++b) T_pq->zero_column(0, b);
    }
    return T_pq;
}

double RO_DLPNOCCSD_T::compute_ro_lccsd_t0(bool save_memory, std::array<double, 4>* de_tno_spin,
                                             size_t tno_cache_words) {
    timer_on("RO LCCSD(T0)");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int ntriplets = ijk_to_i_j_k_ro_.size();

    for (int ts = 0; ts < 4; ++ts) {
        e_ijk_spin_[ts].assign(ntriplets, 0.0);
        if (save_memory) {
            W_iajbkc_spin_[ts].assign(ntriplets, nullptr);
            V_iajbkc_spin_[ts].assign(ntriplets, nullptr);
            if (lambda_requested_) L_iajbkc_spin_[ts].assign(ntriplets, nullptr);
            T_iajbkc_spin_[ts].assign(ntriplets, nullptr);
        }
    }
    e_ijk_ro_.assign(ntriplets, 0.0);
    if (lambda_requested_) e_ijk_lambda_.assign(ntriplets, 0.0);
    std::vector<double> de_tno_left(de_tno_spin && lambda_requested_ ? ntriplets : 0);
    std::vector<std::array<double, 4>> de_tno_ijk(de_tno_spin ? ntriplets : 0);

    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    std::vector<std::pair<int, size_t>> ijk_cost_tuple(ntriplets);
#pragma omp parallel for
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const size_t npao = lmotriplet_to_paos_ro_[ijk].size();
        const size_t naux = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t ntno = n_tno_ro_[ijk];
        ijk_cost_tuple[ijk] = {ijk, naux * ntno * npao * (npao + ntno)};
    }
    std::ranges::sort(ijk_cost_tuple, std::greater<>{}, &std::pair<int, size_t>::second);

    double E_T0 = 0.0;
    std::time_t start_time = std::time(nullptr);

    int init_threads = 1;
#ifdef _OPENMP
    init_threads = std::min(omp_get_max_threads(), std::max(1, ntriplets));
#endif
    if (toggle_memory_) {
        size_t resident = ro_triples_fixed_memory() + tno_cache_words +
                          2 * static_cast<size_t>(naocc) * C_pao_->ncol();
        if (save_memory) {
            const size_t resident_blocks = (!write_intermediates_ro_ ? 2 + lambda_requested_ : 0) + (!write_amplitudes_ro_ ? 1 : 0);
            for (int ijk = 0; ijk < ntriplets; ++ijk) {
                const size_t n = n_tno_ro_[ijk];
                for (int ts = 0; ts < 4; ++ts)
                    if (active_ijk_spin_[ts][ijk]) resident += resident_blocks * n * n * n;
            }
        }
        const size_t budget = static_cast<size_t>(0.9 * memory_ / sizeof(double));
        const size_t workspace = ro_triples_init_workspace(de_tno_spin != nullptr);
        if (workspace > 0) {
            if (resident >= budget || workspace > budget - resident)
                throw PSIEXCEPTION("Too little memory for one RO-DLPNO-(T0) initialization worker");
            const int allowed = static_cast<int>(std::min(static_cast<size_t>(init_threads),
                                                          (budget - resident) / workspace));
            if (allowed < init_threads)
                outfile->Printf("    Limiting RO triples initialization to %d threads (memory budget).\n", allowed);
            init_threads = allowed;
        }
    }

#pragma omp parallel for schedule(dynamic, 1) num_threads(init_threads) reduction(+ : E_T0)
    for (int rank = 0; rank < ntriplets; ++rank) {
        const int ijk = ijk_cost_tuple[rank].first;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const std::array<int, 3> occ = {i, j, k};
        const int ntno = n_tno_ro_[ijk];
        if (ntno == 0) continue;

        const int nlmo = lmotriplet_to_lmos_ro_[ijk].size();
        const int npao = lmotriplet_to_paos_ro_[ijk].size();
        const int naux = lmotriplet_to_ribfs_ro_[ijk].size();

        std::array<SharedMatrix, 3> q_ov;
        std::array<SharedMatrix, 3> q_oo;
        for (int p = 0; p < 3; ++p) {
            q_ov[p] = std::make_shared<Matrix>(naux, npao);
            q_oo[p] = std::make_shared<Matrix>(naux, nlmo);
        }
        SharedMatrix q_vv = tno_q_vv(lmotriplet_to_paos_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk], X_tno_ro_[ijk]);
        for (int q_ijk = 0; q_ijk < naux; ++q_ijk) {
            const int q = lmotriplet_to_ribfs_ro_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);
            for (int l_ijk = 0; l_ijk < nlmo; ++l_ijk) {
                const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
                for (int p = 0; p < 3; ++p) {
                    q_oo[p]->set(q_ijk, l_ijk,
                                 qij_[q]->get(riatom_to_lmos_ext_dense_[centerq][occ[p]],
                                              riatom_to_lmos_ext_dense_[centerq][l]));
                }
            }
            for (int u_ijk = 0; u_ijk < npao; ++u_ijk) {
                const int u = lmotriplet_to_paos_ro_[ijk][u_ijk];
                for (int p = 0; p < 3; ++p) {
                    q_ov[p]->set(q_ijk, u_ijk,
                                 qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][occ[p]],
                                              riatom_to_paos_ext_dense_[centerq][u]));
                }
            }
        }
        SharedMatrix J_PQ =
            submatrix_rows_and_cols(*full_metric_, lmotriplet_to_ribfs_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk]);
        CoulombTNO coulomb;
        if (de_tno_spin)
            coulomb = prepare_coulomb_tno(lmotriplet_to_paos_ro_[ijk], X_tno_ro_[ijk], J_PQ, q_ov, q_oo, q_vv, true);
        for (int p = 0; p < 3; ++p) q_ov[p] = linalg::doublet(q_ov[p], X_tno_ro_[ijk]);

        if (coulomb.X_pao) coulomb.q_ov = q_ov;
        auto q_ov_metric = q_ov;
        solve_metric(J_PQ, {&q_ov_metric[0], &q_ov_metric[1], &q_ov_metric[2]});
        J_PQ->power(0.5, 1.0e-14);
        solve_metric(J_PQ, {&q_ov[0], &q_oo[0], &q_ov[1], &q_oo[1], &q_ov[2], &q_oo[2]});
        J_PQ.reset();

        // These twelve spatial integral blocks are formed once and reused by every spin case.
        std::array<SharedMatrix, 3> K_ovvv;
        for (int p = 0; p < 3; ++p) {
            K_ovvv[p] = contract_vv(q_ov_metric[p], q_vv, ntno);
            K_ovvv[p]->reshape(ntno * ntno, ntno);  // (a,b*d) -> (a*b,d)
        }

        std::array<std::array<SharedMatrix, 3>, 3> K_ooov{};
        K_ooov[0][1] = linalg::doublet(q_oo[0], q_ov[1], true, false);
        K_ooov[1][0] = linalg::doublet(q_oo[1], q_ov[0], true, false);
        K_ooov[2][1] = linalg::doublet(q_oo[2], q_ov[1], true, false);
        K_ooov[1][2] = linalg::doublet(q_oo[1], q_ov[2], true, false);
        K_ooov[0][2] = linalg::doublet(q_oo[0], q_ov[2], true, false);
        K_ooov[2][0] = linalg::doublet(q_oo[2], q_ov[0], true, false);

        std::array<std::array<SharedMatrix, 3>, 3> K_ovov{};
        K_ovov[0][1] = linalg::doublet(q_ov[0], q_ov[1], true, false);
        K_ovov[1][0] = K_ovov[0][1]->transpose();
        K_ovov[0][2] = linalg::doublet(q_ov[0], q_ov[2], true, false);
        K_ovov[2][0] = K_ovov[0][2]->transpose();
        K_ovov[1][2] = linalg::doublet(q_ov[1], q_ov[2], true, false);
        K_ovov[2][1] = K_ovov[1][2]->transpose();

        // Only the optional mixed-space correction still needs the raw q_vv block.
        q_vv.reset();
        for (int p = 0; p < 3; ++p) {
            q_ov[p].reset();
            q_oo[p].reset();
            q_ov_metric[p].reset();
        }

        std::unordered_map<size_t, SharedMatrix> T2_tno;
        std::array<TripletMatrices, 2> T_ia, lambda_ia, F_ia;
        SharedMatrix T_l_ab = std::make_shared<Matrix>(nlmo, ntno * ntno);
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            const auto spins = get_spin_triple(spin);

            TripletMatrices T1, Fov, F_ov;
            for (int p = 0; p < 3; ++p) {
                const int s = static_cast<int>(spins[p]);
                const int ip = occ[p], pp = i_j_to_ij_[ip][ip];
                Fov[p] = submatrix_rows_and_cols(*F_lmo_pao_spin[s], {ip}, lmotriplet_to_paos_ro_[ijk]);
                if (!T_ia[s][p]) {
                    SharedMatrix S_pao_ijk =
                        submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pp], lmotriplet_to_paos_ro_[ijk]);
                    S_pao_ijk = linalg::doublet(S_pao_ijk, X_tno_ro_[ijk]);
                    SharedMatrix S_pp_ijk = linalg::doublet(schur_ ? X_pno_large_[pp] : X_pno_[pp], S_pao_ijk, true, false);
                    T_ia[s][p] = linalg::doublet(S_pp_ijk, T_ia_spin_[s][ip], true, false);
                    if (lambda_requested_)
                        lambda_ia[s][p] = linalg::doublet(S_pp_ijk, lambda_ia_spin_[s][ip], true, false);
                    F_ia[s][p] = linalg::doublet(Fov[p], X_tno_ro_[ijk])->transpose();
                    if (spins[p] == SpinCase::Alpha) {
                        for (int a = ntno - nsomo; a < ntno; ++a) {
                            T_ia[s][p]->set(a, 0, 0.0);
                            if (lambda_requested_) lambda_ia[s][p]->set(a, 0, 0.0);
                            F_ia[s][p]->set(a, 0, 0.0);
                        }
                    }
                }
                T1[p] = T_ia[s][p];
                if (lambda_requested_) coulomb.lambda1[p] = lambda_ia[s][p];
                F_ov[p] = F_ia[s][p];
            }

            if (coulomb.X_pao) {
                // In the closed-shell limit AB is the spatial T2. AA and BB
                // already contain exchange and would spoil the RHF direct term.
                TripletMatrices T2;
                std::array<SharedVector, 3> e_tno_spin;
                std::array<int, 3> s, nvir;
                double F_ii_jj_kk = 0.0;
                for (int p = 0; p < 3; ++p) {
                    const int q = (p + 1) % 3;
                    s[p] = static_cast<int>(spins[p]);
                    nvir[p] = spins[p] == SpinCase::Alpha ? ntno - nsomo : ntno;
                    F_ii_jj_kk += F_lmo_spin[s[p]]->get(occ[p], occ[p]);
                    e_tno_spin[p] = std::make_shared<Vector>(ntno);
                    for (int a = 0; a < ntno; ++a) e_tno_spin[p]->set(a, F_tno_spin_[s[p]][ijk]->get(a, a));
                    const auto spin_p = nsomo ? spins[p] : SpinCase::Alpha;
                    const auto spin_q = nsomo ? spins[q] : SpinCase::Beta;
                    T2[p] = project_T2(ijk, occ[p], occ[q], spin_p, spin_q, T2_tno);
                    if (lambda_requested_)
                        coulomb.lambda2[p] = project_T2(ijk, occ[p], occ[q], spin_p, spin_q, T2_tno, true);
                    for (const int u : {q, (p + 2) % 3}) {
                        if (u != q && spins[u] == spins[q]) continue;
                        auto& T_pl = coulomb.T_pl[p][static_cast<int>(spins[u])];
                        if (lambda_requested_) {
                            auto& lambda_pl = coulomb.lambda_pl[p][static_cast<int>(spins[u])];
                            lambda_pl.resize(nlmo);
                            for (int l = 0; l < nlmo; ++l)
                                lambda_pl[l] = project_T2(ijk, occ[p], lmotriplet_to_lmos_ro_[ijk][l], spin_p,
                                                         nsomo ? spins[u] : SpinCase::Beta, T2_tno, true);
                        }
                        T_pl.resize(nlmo);
                        for (int l = 0; l < nlmo; ++l)
                            T_pl[l] = project_T2(ijk, occ[p], lmotriplet_to_lmos_ro_[ijk][l], spin_p,
                                                 nsomo ? spins[u] : SpinCase::Beta, T2_tno);
                    }
                }
                // One direct term per active spin assignment. For a closed-shell
                // repeated triplet only AAB and BBA survive, sharing 8 p_ijk = 4.
                const double prefactor_tno = !nsomo && (i == k || j == k) ? 2.0 : 1.0;
                const auto [right, left] = coulomb.energy(
                    F_ii_jj_kk, T1, T2, {K_ovov[0][1], K_ovov[1][2], K_ovov[2][0]}, Fov, e_tno_spin, s, nvir);
                de_tno_ijk[ijk][ts] = prefactor_tno * right;
                if (lambda_requested_) de_tno_left[ijk] += prefactor_tno * left;
            }

            // As in Toth et al., doi:10.1021/acs.jctc.6c00758.
            // Lambda-CCSD(T): the right driving term remains W(T2).
            // Reuse every spatial permutation for W(Lambda2) + V(Lambda1,Lambda2),
            // including F_ia Lambda2 for a non-Brillouin determinant.
            SharedMatrix W_ijk, V_ijk, L_ijk;
            for (int left = 0; left <= lambda_requested_; ++left) {
                const auto& singles = left ? coulomb.lambda1 : T1;
                SharedMatrix W = std::make_shared<Matrix>(ntno, ntno * ntno);
                SharedMatrix V = std::make_shared<Matrix>(ntno, ntno * ntno);
                const auto spin_ij = spins[0], spin_k = spins[2];
                // p, q, r index the occupied slots (i,j,k). AAA and BBB share the same equations.
                if (spin_ij == spin_k) {
                    const int perms[][3] = {{0, 1, 2}, {1, 0, 2}, {2, 1, 0}};
                    for (const auto& [p, q, r] : perms) {
                        const double sign = p == 0 ? 1.0 : -1.0;
                        SharedMatrix T_qr = project_T2(ijk, occ[q], occ[r], spin_ij, spin_ij, T2_tno, left);
                        SharedMatrix W_pqr = std::make_shared<Matrix>(ntno, ntno * ntno);
                        // -K_p(c,b,d) T_qr(d,a) - K_p(b,c,d) T_qr(a,d)
                        ro_add_permuted_cube(W_pqr, linalg::doublet(K_ovvv[p], T_qr, false, false), ntno, {2, 1, 0}, -1.0);
                        ro_add_permuted_cube(W_pqr, linalg::doublet(K_ovvv[p], T_qr, false, true), ntno, {1, 2, 0}, -1.0);
                        // (jl|kc) t_{il}^{ab}   (l,c)^T (l,a*b) -> (c,a*b) before permutation.
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            SharedMatrix T_pm = project_T2(ijk, occ[p], m, spin_ij, spin_ij, T2_tno, left);
                            std::copy_n(T_pm->get_pointer(), ntno * ntno, T_l_ab->pointer()[l]);
                        }
                        ro_add_permuted_cube(W_pqr, linalg::doublet(K_ooov[q][r], T_l_ab, true, false),
                                             ntno, {0, 2, 1}, 1.0);
                        ro_add_permuted_cube(W_pqr, linalg::doublet(K_ooov[r][q], T_l_ab, true, false),
                                             ntno, {0, 1, 2}, 1.0);

                        SharedMatrix V_pqr = std::make_shared<Matrix>(ntno, ntno * ntno);
                        for (int a = 0; a < ntno; ++a) {
                            for (int b = 0; b < ntno; ++b) {
                                for (int c = 0; c < ntno; ++c) {
                                    const double V_abc =
                                        (K_ovov[q][r]->get(b, c) - K_ovov[q][r]->get(c, b)) * singles[p]->get(a, 0) +
                                        F_ov[p]->get(a, 0) * T_qr->get(b, c);
                                    cube_set(V_pqr, ntno, a, b, c, V_abc);
                                }
                            }
                        }
                        for (const auto& [X_ijk, X_pqr] : {std::pair{W, W_pqr}, {V, V_pqr}}) {
                            for (int a = 0; a < ntno; ++a)
                                for (int b = 0; b < ntno; ++b)
                                    for (int c = 0; c < ntno; ++c)
                                        cube_add(X_ijk, ntno, a, b, c, sign * (cube_get(X_pqr, ntno, a, b, c) -
                                            cube_get(X_pqr, ntno, b, a, c) - cube_get(X_pqr, ntno, c, b, a)));
                        }
                    }
                } else {
                    // For AAB and BBA, i and j have the same spin.
                    // W^{abc} = (1 - P_ij) W_pij^{abc} + (1 - P_ab) W_pab^{abc}
                    constexpr int r = 2;
                    for (int p = 0; p < 2; ++p) {
                        const int q = 1 - p;
                        const double sign = p == 0 ? 1.0 : -1.0;
                        SharedMatrix T_qr = project_T2(ijk, occ[q], occ[r], spin_ij, spin_k, T2_tno, left);
                        SharedMatrix T_pr = project_T2(ijk, occ[p], occ[r], spin_ij, spin_k, T2_tno, left);
                        SharedMatrix W_pq = std::make_shared<Matrix>(ntno, ntno * ntno);
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ovvv[p], T_qr, false, false), ntno, {0, 1, 2}, 1.0);
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ovvv[q], T_pr, false, true), ntno, {1, 2, 0}, 1.0);
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ovvv[p], T_qr, false, true), ntno, {0, 2, 1}, 1.0);
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ovvv[q], T_pr, false, false), ntno, {1, 0, 2}, 1.0);
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            SharedMatrix T_pm = project_T2(ijk, occ[p], m, spin_ij, spin_ij, T2_tno, left);
                            std::copy_n(T_pm->get_pointer(), ntno * ntno, T_l_ab->pointer()[l]);
                        }
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ooov[q][r], T_l_ab, true, false),
                                             ntno, {2, 0, 1}, -1.0);
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            SharedMatrix T_qm = project_T2(ijk, occ[q], m, spin_ij, spin_k, T2_tno, left);
                            std::copy_n(T_qm->get_pointer(), ntno * ntno, T_l_ab->pointer()[l]);
                        }
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ooov[r][p], T_l_ab, true, false),
                                             ntno, {0, 1, 2}, -1.0);
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            SharedMatrix T_pm = project_T2(ijk, occ[p], m, spin_ij, spin_k, T2_tno, left);
                            std::copy_n(T_pm->get_pointer(), ntno * ntno, T_l_ab->pointer()[l]);
                        }
                        ro_add_permuted_cube(W_pq, linalg::doublet(K_ooov[r][q], T_l_ab, true, false),
                                             ntno, {1, 0, 2}, -1.0);
                        W->axpy(sign, W_pq);

                        // The direct-minus-exchanged blocks already contain all four
                        // P(ij)P(ab) [t_i^a (jb|kc)] terms. Adding an unpermuted copy
                        // would double count one term and break occupied-orbital invariance.
                        for (int a = 0; a < ntno; ++a) {
                            for (int b = 0; b < ntno; ++b) {
                                for (int c = 0; c < ntno; ++c) {
                                    const double V_abc = K_ovov[q][r]->get(b, c) * singles[p]->get(a, 0) +
                                                         K_ovov[p][r]->get(a, c) * singles[q]->get(b, 0) +
                                                         K_ovov[p][q]->get(a, b) * singles[r]->get(c, 0) +
                                                         F_ov[p]->get(a, 0) * T_qr->get(b, c) +
                                                         F_ov[q]->get(b, 0) * T_pr->get(a, c);
                                    cube_add(V, ntno, a, b, c, sign * V_abc);
                                }
                            }
                        }
                    }

                    constexpr int p = 0, q = 1;
                    SharedMatrix T_pq = project_T2(ijk, i, j, spin_ij, spin_ij, T2_tno, left);
                    SharedMatrix W_ab = std::make_shared<Matrix>(ntno, ntno * ntno);
                    ro_add_permuted_cube(W_ab, linalg::doublet(K_ovvv[r], T_pq, false, true), ntno, {2, 1, 0}, 1.0);
                    for (int l = 0; l < nlmo; ++l) {
                        const int m = lmotriplet_to_lmos_ro_[ijk][l];
                        SharedMatrix T_mk = project_T2(ijk, m, k, spin_ij, spin_k, T2_tno, left);
                        std::copy_n(T_mk->get_pointer(), ntno * ntno, T_l_ab->pointer()[l]);
                    }
                    ro_add_permuted_cube(W_ab, linalg::doublet(K_ooov[q][p], T_l_ab, true, false),
                                         ntno, {0, 1, 2}, -1.0);
                    ro_add_permuted_cube(W_ab, linalg::doublet(K_ooov[p][q], T_l_ab, true, false),
                                         ntno, {1, 0, 2}, -1.0);
                    for (int a = 0; a < ntno; ++a)
                        for (int b = 0; b < ntno; ++b)
                            for (int c = 0; c < ntno; ++c) {
                                const double W_abc = cube_get(W, ntno, a, b, c) + cube_get(W_ab, ntno, a, b, c);
                                cube_set(W, ntno, a, b, c, W_abc - cube_get(W_ab, ntno, b, a, c));
                                cube_add(V, ntno, a, b, c, F_ov[r]->get(c, 0) * T_pq->get(a, b));
                            }
                }
                if (left) {
                    L_ijk = W;
                    L_ijk->add(V);
                    L_ijk->set_name(std::string("RO L ") + triple_spin_label(spin) + " " + std::to_string(ijk));
                    triples_spin_enforcer(L_ijk, spin, i, j, k);
                } else {
                    W_ijk = W;
                    V_ijk = V;
                }
            }
            W_ijk->set_name(std::string("RO W ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            V_ijk->set_name(std::string("RO V ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            triples_spin_enforcer(W_ijk, spin, i, j, k);
            triples_spin_enforcer(V_ijk, spin, i, j, k);

            // t_ijk^{abc} = W_ijk^{abc} / (F_ii + F_jj + F_kk - F_aa - F_bb - F_cc)
            SharedMatrix T_ijk = W_ijk->clone();
            T_ijk->set_name(ro_t_amplitude_name(spin, ijk));
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        const std::array<int, 3> vir = {a, b, c};
                        bool allowed = true;
                        for (int axis = 0; axis < 3; ++axis) {
                            if (spins[axis] == SpinCase::Alpha && vir[axis] >= ntno - nsomo) allowed = false;
                        }
                        if (!allowed) {
                            cube_set(T_ijk, ntno, a, b, c, 0.0);
                            continue;
                        }
                        const double D_ijk_abc = F_lmo_spin[static_cast<int>(spins[0])]->get(i, i) +
                                                 F_lmo_spin[static_cast<int>(spins[1])]->get(j, j) +
                                                 F_lmo_spin[static_cast<int>(spins[2])]->get(k, k) -
                                                 F_tno_spin_[static_cast<int>(spins[0])][ijk]->get(a, a) -
                                                 F_tno_spin_[static_cast<int>(spins[1])][ijk]->get(b, b) -
                                                 F_tno_spin_[static_cast<int>(spins[2])][ijk]->get(c, c);
                        cube_set(T_ijk, ntno, a, b, c,
                                 std::fabs(D_ijk_abc) > 1.0e-14 ? cube_get(W_ijk, ntno, a, b, c) / D_ijk_abc : 0.0);
                    }
                }
            }
            triples_spin_enforcer(T_ijk, spin, i, j, k);

            const double prefactor =
                (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 1.0 / 6.0 : 1.0 / 2.0;
            // E_ijk = p_ijk sum_{abc} (W_ijk^{abc} + V_ijk^{abc}) t_ijk^{abc}
            e_ijk_spin_[ts][ijk] = prefactor * (W_ijk->vector_dot(T_ijk) + V_ijk->vector_dot(T_ijk));
            e_ijk_ro_[ijk] += e_ijk_spin_[ts][ijk];
            E_T0 += e_ijk_spin_[ts][ijk];
            if (lambda_requested_) e_ijk_lambda_[ijk] += prefactor * L_ijk->vector_dot(T_ijk);

            if (!save_memory) continue;
            if (write_intermediates_ro_) {
#pragma omp critical(ro_triples_psio)
                {
                    W_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    if (lambda_requested_) L_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    V_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                }
            } else {
                W_iajbkc_spin_[ts][ijk] = W_ijk;
                V_iajbkc_spin_[ts][ijk] = V_ijk;
                if (lambda_requested_) L_iajbkc_spin_[ts][ijk] = L_ijk;
            }
            if (write_amplitudes_ro_) {
#pragma omp critical(ro_triples_psio)
                T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            } else {
                T_iajbkc_spin_[ts][ijk] = T_ijk;
            }
        }
    }

    if (save_memory) {
        outfile->Printf("    RO iterative triples initialization completed in %d s\n\n",
                        static_cast<int>(std::time(nullptr) - start_time));
    } else {
        outfile->Printf("    RO semicanonical (T0) completed in %d s\n\n",
                        static_cast<int>(std::time(nullptr) - start_time));
    }
    if (de_tno_spin) {
        de_tno_lambda_ = std::accumulate(de_tno_left.begin(), de_tno_left.end(), 0.0);
        for (const auto& triplet : de_tno_ijk)
            for (int ts = 0; ts < 4; ++ts) (*de_tno_spin)[ts] += triplet[ts];
    }
    timer_off("RO LCCSD(T0)");
    return E_T0;
}

size_t RO_DLPNOCCSD_T::ro_triples_fixed_memory() const {
    // Count resident matrices by allocation, not by ordered-pair alias.
    // CCSD-only intermediates have already been released at this point.
    size_t words = qij_memory_ + qia_memory_ + qab_memory_;
    std::unordered_set<SharedMatrix> counted;
    for (const auto& blocks : T_ia_spin_) counted.insert(blocks.begin(), blocks.end());
    for (const auto& blocks : T_iajb_spin_) counted.insert(blocks.begin(), blocks.end());
    if (schur_) {
        for (const auto& blocks : T_iajb_large_spin_) counted.insert(blocks.begin(), blocks.end());
        counted.insert(X_pno_large_.begin(), X_pno_large_.end());
        counted.insert(U_ij_.begin(), U_ij_.end());
        counted.insert(K_iajb_large_.begin(), K_iajb_large_.end());
        counted.insert(T_iajb_mp2_small_.begin(), T_iajb_mp2_small_.end());
        counted.insert(T_iajb_mp2_large_.begin(), T_iajb_mp2_large_.end());
    }
    for (const auto& blocks : lambda_ia_spin_) counted.insert(blocks.begin(), blocks.end());
    for (const auto& blocks : lambda_iajb_spin_) counted.insert(blocks.begin(), blocks.end());
    counted.insert(X_pno_.begin(), X_pno_.end());
    counted.insert(X_tno_ro_.begin(), X_tno_ro_.end());
    for (const auto& blocks : F_tno_spin_) counted.insert(blocks.begin(), blocks.end());
    counted.insert({C_lmo_, C_lmo_previous_, C_pao_, S_pao_, F_pao_, F_pao_a_, F_pao_b_,
                    F_lmo_, F_lmo_a_, F_lmo_b_, F_lmo_pao_, F_ao_, F_reference_a_, F_reference_b_,
                    full_metric_, DOI_ij_, DOI_iu_, DOI_uv_, dipole_pair_e_, dipole_pair_e_bound_,
                    er_thc_x_ao_, er_thc_Z_});
    // AO reference data can be shared with the wavefunction above.
    counted.insert({reference_wavefunction_->Ca(), reference_wavefunction_->Cb(),
                    reference_wavefunction_->Fa(), reference_wavefunction_->Fb(),
                    reference_wavefunction_->Da(), reference_wavefunction_->Db(),
                    reference_wavefunction_->S(), reference_wavefunction_->H()});
    for (const auto& matrix : counted)
        if (matrix)
            for (int h = 0; h < matrix->nirrep(); ++h) words += matrix->size(h);
    return words;
}

size_t RO_DLPNOCCSD_T::ro_triples_init_workspace(bool correct_tno) const {
    size_t maximum = 0;
    for (int ijk = 0; ijk < static_cast<int>(n_tno_ro_.size()); ++ijk) {
        const size_t n = n_tno_ro_[ijk];
        if (n == 0) continue;
        const size_t p = lmotriplet_to_paos_ro_[ijk].size();
        const size_t q = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t l = lmotriplet_to_lmos_ro_[ijk].size();
        // DF/metric transforms and numerator construction are separate peaks:
        // the auxiliary work arrays are released before building W/V/T.
        const size_t integrals = q * (n * (n + 1) / 2 + 3 * p + 12 * n + 9 * l) + 3 * q * q +
                                 3 * p * p + 6 * p * n + 3 * n * n * n + n * n * (n + 1) / 2;
        // Three K_ovvv, permutation parents, W/V/T, one BLAS work cube,
        // packed local pairs, and all cached projected spin pairs. The
        // bound also covers pair-projection and singles/Fia work arrays.
        const size_t moments = (lambda_requested_ ? 12 : 10) * n * n * n +
                               (lambda_requested_ ? 2 : 1) * (13 * l + 36) * n * n +
                               3 * p * p + 6 * p * n + 12 * l * n;
        // The optional correction keeps the raw fitting blocks through the spin loop.
        const size_t extra = correct_tno ? q * (n * n + 12 * p + 3 * l) + 6 * p * p + 3 * p * n * n + 2 * p * l : 0;
        maximum = std::max(maximum, std::max(integrals, moments) + extra);
    }
    return maximum;
}

void RO_DLPNOCCSD_T::ro_estimate_memory() {
    size_t cube_elements = 0;
    size_t max_cube_elements = 0;
    size_t active_spin_blocks = 0;
    for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
        const size_t n = n_tno_ro_[ijk];
        const size_t elements = n * n * n;
        for (int ts = 0; ts < 4; ++ts) {
            if (active_ijk_spin_[ts][ijk]) {
                cube_elements += elements;
                max_cube_elements = std::max(max_cube_elements, elements);
                ++active_spin_blocks;
            }
        }
    }

    write_intermediates_ro_ = options_.get_bool("WRITE_TRIPLES_INTERMEDIATES");
    write_amplitudes_ro_ = options_.get_bool("WRITE_TRIPLES_AMPLITUDES");

    const size_t integral_memory = qij_memory_ + qia_memory_ + qab_memory_;
    const size_t fixed_memory = ro_triples_fixed_memory();
    const size_t w_memory = cube_elements;
    const size_t v_memory = (1 + lambda_requested_) * cube_elements;
    const size_t t_memory = cube_elements;

    size_t nthreads = 1;
#ifdef _OPENMP
    nthreads = static_cast<size_t>(omp_get_max_threads());
#endif
    // Conservative per-worker bound for disk-loaded W/T, the residual,
    // the full virtual Fock action and neighbor permutation/projection buffers.
    constexpr size_t workspace_cubes_per_thread = 8;
    const size_t iteration_workspace = workspace_cubes_per_thread * max_cube_elements;
    // Initialization can use fewer workers than the iterative solver. Reserve
    // at least one initialization worker here; compute_ro_lccsd_t0 selects
    // the largest concurrency that fits after its resident W/V/T are counted.
    const size_t init_workspace = ro_triples_init_workspace();
    const size_t workspace_memory = std::max(nthreads * iteration_workspace,
                                             (toggle_memory_ ? 1 : nthreads) * init_workspace);
    // The two bare LMO-PAO blocks are local to compute_ro_lccsd_t0().
    const size_t fock_workspace = 2 * static_cast<size_t>(nalpha_ - nfrzc()) * C_pao_->ncol();

    const size_t all_in_core_memory =
        fixed_memory + w_memory + v_memory + t_memory + workspace_memory + fock_workspace;
    size_t resident_memory = fixed_memory + workspace_memory + fock_workspace;
    if (!write_intermediates_ro_) resident_memory += w_memory + v_memory;
    if (!write_amplitudes_ro_) resident_memory += t_memory;

    const double max_words = 0.9 * memory_ / sizeof(double);

    // Immutable W/V are consumed once per block and are therefore the
    // highest-throughput tensors to spill.  Preserve current T in memory as
    // long as possible because every residual can request several neighbor
    // amplitudes.
    if (toggle_memory_ && !write_intermediates_ro_ && resident_memory > max_words) {
        write_intermediates_ro_ = true;
        resident_memory -= w_memory + v_memory;
    }
    if (toggle_memory_ && !write_amplitudes_ro_ && resident_memory > max_words) {
        write_amplitudes_ro_ = true;
        resident_memory -= t_memory;
    }
    if (toggle_memory_ && resident_memory > max_words)
        throw PSIEXCEPTION("Too little memory for the RO-DLPNO-(T) intermediates");

    constexpr double words_to_gb = sizeof(double) * 1.0e-9;
    outfile->Printf("\n  ==> RO-DLPNO-(T) Memory Requirements <==\n\n");
    outfile->Printf("    Active spin-resolved T cubes : %zu\n", active_spin_blocks);
    outfile->Printf("    Integral storage              : %8.3f [GB]\n", integral_memory * words_to_gb);
    outfile->Printf("    Resident orbitals/amplitudes   : %8.3f [GB]\n",
                    (fixed_memory - integral_memory) * words_to_gb);
    outfile->Printf("    W generation                  : %8.3f [GB]\n", w_memory * words_to_gb);
    outfile->Printf("    V and optional Lambda moment  : %8.3f [GB]\n", v_memory * words_to_gb);
    outfile->Printf("    T amplitudes                  : %8.3f [GB]\n", t_memory * words_to_gb);
    outfile->Printf("    Initialization/iteration work : %8.3f [GB] (%zu iteration threads)\n",
                    (workspace_memory + fock_workspace) * words_to_gb, nthreads);
    outfile->Printf("    All-in-core requirement       : %8.3f [GB]\n", all_in_core_memory * words_to_gb);
    outfile->Printf("    Selected resident memory      : %8.3f [GB]\n", resident_memory * words_to_gb);
    outfile->Printf("    Automatic memory limit (90%%)  : %8.3f [GB]\n", 0.9 * memory_ * 1.0e-9);
    outfile->Printf("    Total memory available        : %8.3f [GB]\n\n", memory_ * 1.0e-9);
    if (write_intermediates_ro_)
        outfile->Printf("    Writing RO W, V%s to disk.\n", lambda_requested_ ? " and Lambda moments" : " intermediates");
    outfile->Printf("    Updating RO T amplitudes in place %s.\n\n", write_amplitudes_ro_ ? "on disk" : "in memory");
}

std::string RO_DLPNOCCSD_T::ro_t_amplitude_name(TripleSpinCase spin, int index) const {
    return std::string("RO T ") + triple_spin_label(spin) + " " + std::to_string(index);
}

double RO_DLPNOCCSD_T::compute_ro_t_iteration_energy() {
    timer_on("RO Compute (T) Energy");
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    for (auto& energies : e_ijk_spin_) energies.assign(ntriplets, 0.0);
    e_ijk_ro_.assign(ntriplets, 0.0);
    if (lambda_requested_) e_ijk_lambda_.assign(ntriplets, 0.0);

    double E_T = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : E_T)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const int ntno = n_tno_ro_[ijk];
        if (ntno == 0) continue;
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            SharedMatrix L_ijk = lambda_requested_ ? L_iajbkc_spin_[ts][ijk] : nullptr;
            SharedMatrix W_ijk = W_iajbkc_spin_[ts][ijk];
            SharedMatrix V_ijk = V_iajbkc_spin_[ts][ijk];
            if (write_intermediates_ro_) {
                const std::string label = std::string(triple_spin_label(spin)) + " " + std::to_string(ijk);
                W_ijk = std::make_shared<Matrix>("RO W " + label, ntno, ntno * ntno);
                V_ijk = std::make_shared<Matrix>("RO V " + label, ntno, ntno * ntno);
                if (lambda_requested_) L_ijk = std::make_shared<Matrix>("RO L " + label, ntno, ntno * ntno);
#pragma omp critical(ro_triples_psio)
                {
                    W_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    if (lambda_requested_) L_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    V_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                }
            }
            SharedMatrix T_ijk = T_iajbkc_spin_[ts][ijk];
            if (write_amplitudes_ro_) {
                T_ijk = std::make_shared<Matrix>(ro_t_amplitude_name(spin, ijk), ntno, ntno * ntno);
#pragma omp critical(ro_triples_psio)
                T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            }
            const double prefactor =
                (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 1.0 / 6.0 : 1.0 / 2.0;
            e_ijk_spin_[ts][ijk] = prefactor * (W_ijk->vector_dot(T_ijk) + V_ijk->vector_dot(T_ijk));
            e_ijk_ro_[ijk] += e_ijk_spin_[ts][ijk];
            E_T += e_ijk_spin_[ts][ijk];
            if (lambda_requested_) e_ijk_lambda_[ijk] += prefactor * L_ijk->vector_dot(T_ijk);
        }
    }
    timer_off("RO Compute (T) Energy");
    return E_T;
}

double RO_DLPNOCCSD_T::ro_lccsd_t_iterations() {
    timer_on("RO LCCSD(T) Iterations");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const double F_cut = options_.get_double("F_CUT_T");
    const double t_cut_iter = options_.get_double("T_CUT_ITER");

    outfile->Printf("\n  ==> Iterative RO-DLPNO-(T) <==\n\n");
    outfile->Printf("                         (T) Energy      Delta E       Max R     Time (s)\n");

    std::array<std::vector<double>, 4> e_ijk_spin_old;
    for (auto& energies : e_ijk_spin_old) energies.assign(ntriplets, 0.0);
    double E_T = 0.0;
    for (const auto& energies : e_ijk_spin_)
        for (const double energy : energies) E_T += energy;

    const int max_iterations = options_.get_int("DLPNO_MAXITER");
    bool energy_converged = false;
    bool residual_converged = false;
    int iteration = 1;

    // The virtual Fock action is local to ijk. Replacing one occupied index
    // changes the color even after permuting like-spin indices.
    SparseMap triplets_by_color(naocc);
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        triplets_by_color[(i + j + k) % naocc].push_back(ijk);
    }

    while (!(energy_converged && residual_converged)) {
        const std::time_t iteration_start = std::time(nullptr);
        std::array<std::vector<double>, 4> R_ijk_rms;
        for (auto& residuals : R_ijk_rms) residuals.assign(ntriplets, 0.0);

#pragma omp parallel
        {
            for (const auto& triplets : triplets_by_color) {
                // The implicit barrier makes the updated amplitudes available to the next color.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(triplets.size()); ++rank) {
                    const int ijk = triplets[rank];
                    const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                    const std::array<int, 3> occ = {i, j, k};
                    const int ntno = n_tno_ro_[ijk];
                    if (ntno == 0) continue;

                    for (const TripleSpinCase spin : kTripleSpins) {
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        if (iteration > 1 && std::fabs(e_ijk_spin_[ts][ijk] - e_ijk_spin_old[ts][ijk]) <
                                                 std::fabs(e_ijk_spin_old[ts][ijk] * t_cut_iter))
                            continue;

                        SharedMatrix W_ijk = W_iajbkc_spin_[ts][ijk];
                        if (write_intermediates_ro_) {
                            const std::string label = std::string(triple_spin_label(spin)) + " " + std::to_string(ijk);
                            W_ijk = std::make_shared<Matrix>("RO W " + label, ntno, ntno * ntno);
#pragma omp critical(ro_triples_psio)
                            W_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                        }
                        SharedMatrix T_ijk = T_iajbkc_spin_[ts][ijk];
                        if (write_amplitudes_ro_) {
                            T_ijk = std::make_shared<Matrix>(ro_t_amplitude_name(spin, ijk), ntno, ntno * ntno);
#pragma omp critical(ro_triples_psio)
                            T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                        }
                        SharedMatrix R_ijk = W_ijk->clone();
                        R_ijk->set_name("RO triples residual");
                        const auto spins = get_spin_triple(spin);

                        // R_ijk^{abc} = W_ijk^{abc} - (F_ii + F_jj + F_kk) t_ijk^{abc}
                        //             + sum_d (F_ad t_ijk^{dbc} + F_bd t_ijk^{adc} + F_cd t_ijk^{abd})
                        // Full spin-dependent virtual Fock action in the common RO TNO basis, without spin averaging.
                        // Its diagonal gives the T0 denominator;
                        // retaining the off-diagonal part makes the iterative result invariant to the common spatial basis.
                        const auto F_ad = F_tno_spin_[static_cast<int>(spins[0])][ijk];
                        const auto F_bd = F_tno_spin_[static_cast<int>(spins[1])][ijk];
                        const auto F_cd = F_tno_spin_[static_cast<int>(spins[2])][ijk];
                        const double F_ii_jj_kk = F_lmo_spin[static_cast<int>(spins[0])]->get(i, i) +
                                                  F_lmo_spin[static_cast<int>(spins[1])]->get(j, j) +
                                                  F_lmo_spin[static_cast<int>(spins[2])]->get(k, k);
                        R_ijk->axpy(-F_ii_jj_kk, T_ijk);
                        R_ijk->add(linalg::doublet(F_ad, T_ijk));
                        const int ntno2 = ntno * ntno;
                        T_ijk->reshape(ntno2, ntno);
                        R_ijk->reshape(ntno2, ntno);
                        R_ijk->add(linalg::doublet(T_ijk, F_cd, false, true));
                        T_ijk->reshape(ntno, ntno2);
                        R_ijk->reshape(ntno, ntno2);
                        // Fixed-a slices apply F_bd without a cube transpose or another work tensor.
                        for (int a = 0; a < ntno; ++a) {
                            const size_t offset = static_cast<size_t>(a) * ntno2;
                            R_ijk->gemm('N', 'N', ntno, ntno, ntno, 1.0, F_bd, ntno, T_ijk, ntno, 1.0, ntno,
                                        0, offset, offset);
                        }

                        // R_ijk^{abc} -= sum_{l != i} F_li t_ljk^{abc} + sum_{l != j} F_lj t_ilk^{abc}
                        //              + sum_{l != k} F_lk t_ijl^{abc}
                        // S_{ijk,lmn} transforms each neighboring amplitude into the TNOs of ijk.
                        for (int axis = 0; axis < 3; ++axis) {
                            const int s = static_cast<int>(spins[axis]);
                            const int noccupied = spins[axis] == SpinCase::Alpha ? naocc : nbocc;
                            for (int l = 0; l < noccupied; ++l) {
                                if (l == occ[axis]) continue;
                                const double F_lp = F_lmo_spin[s]->get(l, occ[axis]);
                                if (std::fabs(F_lp) < F_cut) continue;

                                auto occ_l = occ;
                                occ_l[axis] = l;
                                const size_t key = triplet_key(occ_l[0], occ_l[1], occ_l[2], naocc);
                                const int lmn = domain_index(i_j_k_to_ijk_spin_[ts], key);
                                if (lmn == -1 || n_tno_ro_[lmn] == 0) continue;

                                SharedMatrix T_lmn = T_iajbkc_spin_[ts][lmn];
                                if (write_amplitudes_ro_) {
                                    const int ntno_lmn = n_tno_ro_[lmn];
                                    T_lmn = std::make_shared<Matrix>(ro_t_amplitude_name(spin, lmn), ntno_lmn,
                                                                     ntno_lmn * ntno_lmn);
#pragma omp critical(ro_triples_psio)
                                    T_lmn->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                                }
                                T_lmn = ro_triples_permuter(T_lmn, spin, occ_l[0], occ_l[1], occ_l[2]);

                                SharedMatrix S_ijk_lmn =
                                    submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], lmotriplet_to_paos_ro_[lmn]);
                                S_ijk_lmn = linalg::triplet(X_tno_ro_[ijk], S_ijk_lmn, X_tno_ro_[lmn], true, false, false);
                                SharedMatrix T_lmn_ijk =
                                    matmul_3d(T_lmn, S_ijk_lmn, n_tno_ro_[lmn], n_tno_ro_[ijk]);
                                R_ijk->axpy(-F_lp, T_lmn_ijk);
                            }
                        }

                        triples_spin_enforcer(R_ijk, spin, i, j, k);
                        double R_ijk_squared = 0.0;
                        size_t nabc = 0;
                        for (int a = 0; a < ntno; ++a) {
                            for (int b = 0; b < ntno; ++b) {
                                for (int c = 0; c < ntno; ++c) {
                                    const std::array<int, 3> vir = {a, b, c};
                                    bool allowed = true;
                                    for (int axis = 0; axis < 3; ++axis) {
                                        if (spins[axis] == SpinCase::Alpha && vir[axis] >= ntno - nsomo) allowed = false;
                                    }
                                    if (!allowed) continue;
                                    const double R_abc = cube_get(R_ijk, ntno, a, b, c);
                                    R_ijk_squared += R_abc * R_abc;
                                    ++nabc;
                                    const double D_abc_ijk =
                                        F_ad->get(a, a) + F_bd->get(b, b) + F_cd->get(c, c) - F_ii_jj_kk;
                                    if (std::fabs(D_abc_ijk) > 1.0e-14)
                                        cube_add(T_ijk, ntno, a, b, c, -R_abc / D_abc_ijk);
                                }
                            }
                        }
                        triples_spin_enforcer(T_ijk, spin, i, j, k);
                        R_ijk_rms[ts][ijk] = nabc == 0 ? 0.0 : std::sqrt(R_ijk_squared / nabc);

                        if (write_amplitudes_ro_) {
#pragma omp critical(ro_triples_psio)
                            T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                        }
                    }
                }
            }
        }

        const double E_T_old = E_T;
        e_ijk_spin_old = e_ijk_spin_;
        const double old_lambda = std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        E_T = compute_ro_t_iteration_energy();
        const double new_lambda = std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);

        double max_residual = 0.0;
        for (const auto& residuals : R_ijk_rms)
            for (const double value : residuals) max_residual = std::max(max_residual, value);

        energy_converged = std::fabs(E_T - E_T_old) < options_.get_double("E_CONVERGENCE");
        energy_converged &= std::fabs(new_lambda - old_lambda) < options_.get_double("E_CONVERGENCE");
        residual_converged = max_residual < options_.get_double("R_CONVERGENCE");
        outfile->Printf("  @RO-LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8d\n", iteration, E_T,
                        E_T - E_T_old, max_residual,
                        static_cast<int>(std::time(nullptr) - iteration_start));

        if (++iteration > max_iterations + 1) throw PSIEXCEPTION("Maximum RO-DLPNO-(T) iterations exceeded");
    }

    timer_off("RO LCCSD(T) Iterations");
    return E_T;
}

double RO_DLPNOCCSD_T::compute_energy() { return DLPNOCCSD::compute_energy(); }

void RO_DLPNOCCSD_T::post_ccsd_correction(DLPNOCCSDPhase phase) {
    DLPNOCCSD::post_ccsd_correction(phase);
    if (schur_) {
        // Use the large pair density and doubles in every RO triples moment.
        // The diagonal singles remain in their original frame below.
        X_pno_.swap(X_pno_large_);
        T_iajb_spin_.swap(T_iajb_large_spin_);
        for (int ij = 0; ij < n_pno_.size(); ++ij) n_pno_[ij] = X_pno_[ij]->ncol();
    }
    compute_ro_triples_correction();
    if (schur_) {
        X_pno_.swap(X_pno_large_);
        T_iajb_spin_.swap(T_iajb_large_spin_);
        for (int ij = 0; ij < n_pno_.size(); ++ij) n_pno_[ij] = X_pno_[ij]->ncol();
    }
    const std::string suffix = options_.get_bool("T0_APPROXIMATION") ? "(T0)" : "(T)";
    if (phase == DLPNOCCSDPhase::FinalBrueckner) {
        set_scalar_variable("B(T) CORRECTION ENERGY", scalar_variable("(T) CORRECTION ENERGY"));
        set_scalar_variable("BCCD" + suffix + " TOTAL ENERGY", scalar_variable("CCSD(T) TOTAL ENERGY"));
        set_scalar_variable("BCCD" + suffix + " CORRELATION ENERGY", scalar_variable("CCSD(T) CORRELATION ENERGY"));
        set_scalar_variable("DLPNO-BCCD" + suffix + " TOTAL ENERGY", scalar_variable("CCSD(T) TOTAL ENERGY"));
        set_scalar_variable("DLPNO-BCCD" + suffix + " CORRELATION ENERGY", scalar_variable("CCSD(T) CORRELATION ENERGY"));
        outfile->Printf("\n  @Total RO-DLPNO-BCCD%s Energy: %16.12f\n", suffix.c_str(), scalar_variable("CCSD(T) TOTAL ENERGY"));
    }
}

double RO_DLPNOCCSD_T::compute_ro_triples_correction() {
    require_converged_brueckner_reference(3, "RO-CCSD(T)");
    timer_on("RO-DLPNO-CCSD(T)");

    // Release the CCSD-only integral, overlap, and dressed-intermediate caches before allocating triples cubes.
    K_mibj_.clear();
    J_ijmb_.clear();
    L_mibj_.clear();
    L_iajb_.clear();
    J_ikac_non_proj_.clear();
    K_iakc_non_proj_.clear();
    K_ivvv_.clear();
    Qma_ij_.clear();
    Qab_ij_.clear();
    i_Qk_ij_.clear();
    i_Qa_ij_.clear();
    i_Qk_t1_.clear();
    i_Qa_t1_.clear();
    S_pno_ij_kj_.clear();
    S_pno_ij_nn_.clear();
    S_pno_ij_mn_.clear();
    Fkc_.clear();
    Fai_.clear();
    Fab_.clear();
    T_n_ij_.clear();
    for (auto& block : T_n_ij_spin_) block.clear();
    for (auto& block : i_Qk_t1_spin_) block.clear();
    for (auto& block : i_Qa_t1_spin_) block.clear();
    for (auto& block : F_pno_spin_) block.clear();
    for (auto& block : Fkc_tilde_spin_) block.clear();
    for (auto& block : Fai_tilde_spin_) block.clear();
    for (auto& block : Fab_tilde_spin_) block.clear();
    for (auto& block : Fki_tilde_spin_) block.reset();
    K_iajb_.clear();
    T_iajb_.clear();
    Tt_iajb_.clear();
    T_ia_.clear();
    for (auto& block : T_iajb_srolmp2_spin_) block.clear();
    Fkj_.reset();

    psio_->open(PSIF_DLPNO_TRIPLES, PSIO_OPEN_NEW);
    ro_print_header();

    const double t_cut_tno_pre = options_.get_double("T_CUT_TNO_PRE");
    const double t_cut_tno = options_.get_double("T_CUT_TNO");

    outfile->Printf("\n   Starting spin-resolved RO triplet prescreening...\n");
    ro_triples_sparsity(true);
    ro_tno_transform(t_cut_tno_pre);
    compute_ro_lccsd_t0();

    outfile->Printf("\n   Continuing with RO triplets above %6.3e Eh...\n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    ro_triples_sparsity(false);
    outfile->Printf("    Screened RO triplet contribution: %.12f\n\n", de_lccsd_t_screened_ro_);
    OrbitalEigenpairs tno_cache;
    ro_tno_transform(t_cut_tno, options_.get_bool("T0_APPROXIMATION") ? nullptr : &tno_cache);
    size_t tno_cache_words = 0;
    for (const auto& [X_tno_ijk, tno_occ] : tno_cache)
        if (X_tno_ijk) tno_cache_words += X_tno_ijk->size(0) + tno_occ->dim();
    const bool correct_tno = options_.get_bool("DLPNO_TNO_CORRECTION");
    std::array<double, 4> de_tno_spin{};
    const double E_T0 = compute_ro_lccsd_t0(false, correct_tno ? &de_tno_spin : nullptr, tno_cache_words);

    double E_lambda = de_screened_lambda_ + std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
    std::array<double, 4> E_T_final_spin{};
    for (int ts = 0; ts < 4; ++ts) {
        E_T_final_spin[ts] = de_lccsd_t_screened_spin_ro_[ts];
        for (const double energy : e_ijk_spin_[ts]) E_T_final_spin[ts] += energy;
    }
    e_lccsd_t_ro_ = e_lccsd_ + E_T0 + de_lccsd_t_screened_ro_;

    outfile->Printf("    RO-DLPNO-CCSD(T0) correlation energy: %16.12f\n", e_lccsd_t_ro_);
    outfile->Printf("      DLPNO-CCSD contribution:            %16.12f\n", e_lccsd_);
    outfile->Printf("      RO-DLPNO-(T0) contribution:         %16.12f\n", E_T0);
    outfile->Printf("      Screened triplet contribution:      %16.12f\n\n", de_lccsd_t_screened_ro_);

    if (!options_.get_bool("T0_APPROXIMATION")) {
        outfile->Printf("\n  ==> Computing Full Iterative RO-DLPNO-(T) <==\n\n");
        ro_sort_triplets(E_T0);
        ro_tno_transform(t_cut_tno, &tno_cache);
        ro_estimate_memory();

        const double E_T0_crude = compute_ro_lccsd_t0(true);
        std::array<double, 4> E_T0_crude_spin{};
        for (int ts = 0; ts < 4; ++ts)
            for (const double energy : e_ijk_spin_[ts]) E_T0_crude_spin[ts] += energy;

        release_df_integrals();
        E_lambda -= std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        E_T_ro_ = ro_lccsd_t_iterations();
        E_lambda += std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        std::array<double, 4> E_T_spin{};
        for (int ts = 0; ts < 4; ++ts)
            for (const double energy : e_ijk_spin_[ts]) E_T_spin[ts] += energy;

        // E(T) = E(T0)_tight + [E(T)_crude - E(T0)_crude] + Delta E_TNO
        const double dE_T = E_T_ro_ - E_T0_crude;
        e_lccsd_t_ro_ += dE_T;
        for (int ts = 0; ts < 4; ++ts) E_T_final_spin[ts] += E_T_spin[ts] - E_T0_crude_spin[ts];

        outfile->Printf("    RO-DLPNO-(T0), iterative TNO space: %16.12f\n", E_T0_crude);
        outfile->Printf("    RO-DLPNO-(T),  iterative TNO space: %16.12f\n", E_T_ro_);
        outfile->Printf("    Net iterative triples increment:    %16.12f\n\n", dE_T);
    }

    // Add the accurate-space increment once, after the iterative energy difference.
    if (correct_tno) {
        double de_tno = 0.0;
        for (int ts = 0; ts < 4; ++ts) {
            E_T_final_spin[ts] += de_tno_spin[ts];
            de_tno += de_tno_spin[ts];
        }
        e_lccsd_t_ro_ += de_tno;
        set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno);
    }
    const double triples_energy = e_lccsd_t_ro_ - e_lccsd_;
    const double correlation_energy = e_lccsd_t_ro_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double total_energy = reference_energy_ + correlation_energy;

    if (options_.get_bool("T0_APPROXIMATION")) {
        set_scalar_variable("CCSD(T0) TOTAL ENERGY", total_energy);
        set_scalar_variable("CCSD(T0) CORRELATION ENERGY", correlation_energy);
        set_scalar_variable("(T0) CORRECTION ENERGY", triples_energy);
    }
    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    set_scalar_variable("CCSD(T) CORRELATION ENERGY", correlation_energy);
    set_scalar_variable("CURRENT CORRELATION ENERGY", correlation_energy);
    set_scalar_variable("CCSD(T) TOTAL ENERGY", total_energy);
    set_scalar_variable("CURRENT ENERGY", total_energy);
    set_scalar_variable("(T) CORRECTION ENERGY", triples_energy);
    set_scalar_variable("AAA (T) CORRECTION ENERGY", E_T_final_spin[0]);
    set_scalar_variable("AAB (T) CORRECTION ENERGY", E_T_final_spin[1]);
    set_scalar_variable("ABB (T) CORRECTION ENERGY", E_T_final_spin[2]);
    set_scalar_variable("BBB (T) CORRECTION ENERGY", E_T_final_spin[3]);
    set_scalar_variable("DLPNO SEMICANONICAL (T0) ENERGY", E_T0 + de_lccsd_t_screened_ro_);
    set_scalar_variable("DLPNO SCREENED TRIPLETS ENERGY", de_lccsd_t_screened_ro_);

    ro_print_results();
    if (lambda_requested_) {
        if (correct_tno) {
            E_lambda += de_tno_lambda_;
            set_scalar_variable("DLPNO ASYMMETRIC TNO TRUNCATION ERROR", de_tno_lambda_);
        }
        set_scalar_variable("DLPNO ASYMMETRIC SCREENED TRIPLETS ENERGY", de_screened_lambda_);
        set_scalar_variable("A-(T) CORRECTION ENERGY", E_lambda);
        const double corr = scalar_variable("CCSD CORRELATION ENERGY") + E_lambda;
        const double total = reference_energy_ + corr;
        const std::string method = brueckner_orbs_ ? "BCCD" : "CCSD";
        for (const auto& name : {method + "(T)_L", method + "(AT)", "DLPNO-" + method + "(T)_L",
                                 "DLPNO-" + method + "(AT)", "A-" + method + "(T)"}) {
            set_scalar_variable(name + " CORRELATION ENERGY", corr);
            set_scalar_variable(name + " TOTAL ENERGY", total);
        }
        if (brueckner_orbs_) {
            set_scalar_variable("A-CCSD(T) CORRELATION ENERGY", corr);
            set_scalar_variable("A-CCSD(T) TOTAL ENERGY", total);
            set_scalar_variable("CCSD(AT) CORRELATION ENERGY", corr);
            set_scalar_variable("CCSD(AT) TOTAL ENERGY", total);
        }
        set_scalar_variable("CURRENT CORRELATION ENERGY", corr);
        set_scalar_variable("CURRENT ENERGY", total);
        outfile->Printf("\n    RO-DLPNO-(T)_L contribution:   %16.12f\n",
                        E_lambda - de_screened_lambda_ - (correct_tno ? de_tno_lambda_ : 0.0));
        outfile->Printf("    Screened triplets (Lambda):   %16.12f\n", de_screened_lambda_);
        if (correct_tno) outfile->Printf("    TNO truncation error (Lambda):%16.12f\n", de_tno_lambda_);
        outfile->Printf("  @Total RO-DLPNO-%s(T)_L Energy: %16.12f\n", method.c_str(), total);
    }
    psio_->close(PSIF_DLPNO_TRIPLES, 0);
    timer_off("RO-DLPNO-CCSD(T)");
    return scalar_variable("CURRENT ENERGY");
}

void RO_DLPNOCCSD_T::ro_print_results() {
    const double triples = e_lccsd_t_ro_ - e_lccsd_;
    const double ccsd_correlation = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    const double total_correlation = ccsd_correlation + triples;
    outfile->Printf("\n  Total RO-DLPNO-CCSD(T) Correlation Energy: %16.12f\n", total_correlation);
    outfile->Printf("    RO-DLPNO-CCSD contribution:              %16.12f\n", ccsd_correlation);
    outfile->Printf("    RO-DLPNO-(T) contribution:               %16.12f\n", triples);
    if (options_.get_bool("DLPNO_TNO_CORRECTION"))
        outfile->Printf("      TNO Truncation Error (included):       %16.12f\n", scalar_variable("DLPNO TNO TRUNCATION ERROR"));
    outfile->Printf("      AAA: %16.12f\n", scalar_variable("AAA (T) CORRECTION ENERGY"));
    outfile->Printf("      AAB: %16.12f\n", scalar_variable("AAB (T) CORRECTION ENERGY"));
    outfile->Printf("      ABB: %16.12f\n", scalar_variable("ABB (T) CORRECTION ENERGY"));
    outfile->Printf("      BBB: %16.12f\n", scalar_variable("BBB (T) CORRECTION ENERGY"));
    outfile->Printf("    Screened triplet contribution:           %16.12f\n", de_lccsd_t_screened_ro_);
    outfile->Printf("\n  @Total RO-DLPNO-CCSD(T) Energy: %16.12f\n\n", reference_energy_ + total_correlation);
}

}  // namespace dlpno
}  // namespace psi
