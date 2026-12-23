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

#include "psi4/libdiis/diismanager.h"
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
#include <cstdint>
#include <cstring>
#include <ctime>
#include <limits>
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

#ifdef USING_Einsums
using einsums::All;
using einsums::Dim;
using einsums::Tensor;
using einsums::TensorView;
namespace cg = einsums::compute_graph;
#endif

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
    const auto lmo_doms = lmo_domains(t_cut_mkn, t_cut_do);
    const SparseMap& lmo_to_ribfs = lmo_doms.first;
    const SparseMap& lmo_to_paos = lmo_doms.second;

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
    // The iterative triples stage still needs CCSD integrals and pair amplitudes.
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
    if (schur_) {
        for (const auto& blocks : lambda_iajb_large_spin_) counted.insert(blocks.begin(), blocks.end());
    }
    counted.insert(K_iajb_.begin(), K_iajb_.end());
    counted.insert(T_iajb_.begin(), T_iajb_.end());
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

        if (!(energy_converged && residual_converged) && iteration >= max_iterations) {
            throw PSIEXCEPTION("Maximum RO-DLPNO-(T) iterations exceeded");
        }
        ++iteration;
    }

    timer_off("RO LCCSD(T) Iterations");
    return E_T;
}

double RO_DLPNOCCSD_T::compute_energy() { return DLPNOCCSD::compute_energy(); }

// Use large pair densities, doubles, and (when active) left doubles for (T) and (Q).
// Diagonal singles and iterative CCSDT/CCSDTQ residuals remain in their original small PNO spaces.
void RO_DLPNOCCSD_T::swap_ro_pair_space() {
    if (!schur_) return;
    X_pno_.swap(X_pno_large_);
    T_iajb_spin_.swap(T_iajb_large_spin_);
    if (lambda_requested_) lambda_iajb_spin_.swap(lambda_iajb_large_spin_);
    for (size_t ij = 0; ij < n_pno_.size(); ++ij) n_pno_[ij] = X_pno_[ij]->ncol();
}

void RO_DLPNOCCSD_T::post_ccsd_correction(DLPNOCCSDPhase phase) {
    // CCSDT uses ordinary (T) for its initial guess. Solve Lambda only after T3 converges.
    const bool solve_left = lambda_requested_;
    if (lambda_includes_triples()) lambda_requested_ = false;
    DLPNOCCSD::post_ccsd_correction(phase);
    swap_ro_pair_space();
    compute_ro_triples_correction();
    swap_ro_pair_space();
    lambda_requested_ = solve_left;
    const std::string suffix = options_.get_bool("T0_APPROXIMATION") ? "(T0)" : "(T)";
    if (phase == DLPNOCCSDPhase::FinalBrueckner && algorithm_ == DLPNOMethod::CCSD_T) {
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

    const bool full_triples_follow = algorithm_ != DLPNOMethod::CCSD_T;
    de_tno_ro_ = 0.0;

    // Release CCSD-only caches only when RO-DLPNO-CCSD(T) is the final stage.
    // Iterative RO-DLPNO-CCSDT and higher-rank methods continue to evaluate
    // the full CCSD residuals during coupled iterations.
    if (!full_triples_follow) {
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
    }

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
    const bool t0_only = !full_triples_follow && options_.get_bool("T0_APPROXIMATION");
    OrbitalEigenpairs tno_cache;
    ro_tno_transform(t_cut_tno, t0_only ? nullptr : &tno_cache);
    size_t tno_cache_words = 0;
    for (const auto& [X_tno_ijk, tno_occ] : tno_cache)
        if (X_tno_ijk) tno_cache_words += X_tno_ijk->size(0) + tno_occ->dim();
    const bool correct_tno = !full_triples_follow && options_.get_bool("DLPNO_TNO_CORRECTION");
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

    if (!t0_only) {
        outfile->Printf("\n  ==> Computing Full Iterative RO-DLPNO-(T) <==\n\n");
        if (full_triples_follow) {
            const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");
            outfile->Printf("     T_CUT_TNO set to %6.3e for iterative RO-CCSDT triplets\n\n", t_cut_tno_full);
            tno_scale_ro_.assign(ijk_to_i_j_k_ro_.size(), 1.0);
            ro_tno_transform(t_cut_tno_full, &tno_cache);
        } else {
            ro_sort_triplets(E_T0);
            ro_tno_transform(t_cut_tno, &tno_cache);
        }
        ro_estimate_memory();

        const double E_T0_crude = compute_ro_lccsd_t0(true);
        std::array<double, 4> E_T0_crude_spin{};
        for (int ts = 0; ts < 4; ++ts)
            for (const double energy : e_ijk_spin_[ts]) E_T0_crude_spin[ts] += energy;

        if (!full_triples_follow) release_df_integrals();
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

        // Carry the semicanonical TNO differential into full RO-DLPNO-CCSDT and
        // any subsequent higher-rank open-shell methods, matching closed-shell DLPNO-CCSDT.
        if (full_triples_follow) {
            de_tno_ro_ = E_T0 - E_T0_crude;
        }

        outfile->Printf("    RO-DLPNO-(T0), iterative TNO space: %16.12f\n", E_T0_crude);
        outfile->Printf("    RO-DLPNO-(T),  iterative TNO space: %16.12f\n", E_T_ro_);
        outfile->Printf("    Net iterative triples increment:    %16.12f\n", dE_T);
        if (full_triples_follow) {
            outfile->Printf("    RO TNO Truncation Error:            %16.12f\n", de_tno_ro_);
        }
        outfile->Printf("\n");
    }

    // Add the accurate-space increment once, after the iterative energy difference.
    if (correct_tno) {
        double de_tno = 0.0;
        for (int ts = 0; ts < 4; ++ts) {
            E_T_final_spin[ts] += de_tno_spin[ts];
            de_tno += de_tno_spin[ts];
        }
        de_tno_ro_ = de_tno;
        e_lccsd_t_ro_ += de_tno;
        set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno);
    } else if (full_triples_follow) {
        set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno_ro_);
    }

    // Hydrate converged (T) amplitudes before closing PSIF_DLPNO_TRIPLES when
    // iterative RO-DLPNO-CCSDT follows, and release W/V intermediates.
    if (full_triples_follow) {
        if (write_amplitudes_ro_) {
            const int ntriplets = ijk_to_i_j_k_ro_.size();
            for (const TripleSpinCase spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                T_iajbkc_spin_[ts].assign(ntriplets, nullptr);
                for (int ijk = 0; ijk < ntriplets; ++ijk) {
                    if (!active_ijk_spin_[ts][ijk]) continue;
                    const int ntno = n_tno_ro_[ijk];
                    auto T_ijk = std::make_shared<Matrix>(ro_t_amplitude_name(spin, ijk), ntno, ntno * ntno);
                    T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    T_iajbkc_spin_[ts][ijk] = std::move(T_ijk);
                }
            }
        }
        for (int ts = 0; ts < 4; ++ts) {
            W_iajbkc_spin_[ts].clear();
            V_iajbkc_spin_[ts].clear();
        }
    }

    const double triples_energy = e_lccsd_t_ro_ - e_lccsd_;
    const double correlation_energy = e_lccsd_t_ro_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double total_energy = reference_energy_ + correlation_energy;

    if (t0_only) {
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
    if (algorithm_ == DLPNOMethod::CCSD_T && options_.get_bool("DLPNO_TNO_CORRECTION"))
        outfile->Printf("      TNO Truncation Error (included):       %16.12f\n", scalar_variable("DLPNO TNO TRUNCATION ERROR"));
    outfile->Printf("      AAA: %16.12f\n", scalar_variable("AAA (T) CORRECTION ENERGY"));
    outfile->Printf("      AAB: %16.12f\n", scalar_variable("AAB (T) CORRECTION ENERGY"));
    outfile->Printf("      ABB: %16.12f\n", scalar_variable("ABB (T) CORRECTION ENERGY"));
    outfile->Printf("      BBB: %16.12f\n", scalar_variable("BBB (T) CORRECTION ENERGY"));
    outfile->Printf("    Screened triplet contribution:           %16.12f\n", de_lccsd_t_screened_ro_);
    outfile->Printf("\n  @Total RO-DLPNO-CCSD(T) Energy: %16.12f\n\n", reference_energy_ + total_correlation);
}

#ifdef USING_Einsums

namespace {

// Zero forbidden SOMO virtual elements (for alpha) or SOMO occupied elements
// (for beta) on rank-2/rank-3 Einsums tensors in the common RO TNO basis.
void enforce_tno_vec_v(Tensor<double, 1>& X, SpinCase sigma, int ntno, int nsomo) {
    if (sigma == SpinCase::Alpha && nsomo > 0) {
        const int ntno_alpha = ntno - nsomo;
        for (int a = ntno_alpha; a < ntno; ++a) X(a) = 0.0;
    }
}

void enforce_tno_vec_o(Tensor<double, 1>& X, const std::vector<int>& lmos, SpinCase sigma, int nbocc) {
    if (sigma == SpinCase::Beta) {
        const int nlmo = lmos.size();
        for (int l = 0; l < nlmo; ++l) {
            if (lmos[l] >= nbocc) X(l) = 0.0;
        }
    }
}

void enforce_tno_mat_vv(Tensor<double, 2>& X, SpinCase s1, SpinCase s2, int ntno, int nsomo) {
    if (nsomo == 0) return;
    const int ntno_alpha = ntno - nsomo;
    if (s1 == SpinCase::Alpha) {
        for (int a = ntno_alpha; a < ntno; ++a)
            for (int b = 0; b < ntno; ++b) X(a, b) = 0.0;
    }
    if (s2 == SpinCase::Alpha) {
        for (int a = 0; a < ntno; ++a)
            for (int b = ntno_alpha; b < ntno; ++b) X(a, b) = 0.0;
    }
}

void enforce_tno_mat_ov(Tensor<double, 2>& X, const std::vector<int>& lmos, SpinCase s_occ, SpinCase s_vir,
                        int nbocc, int ntno, int nsomo) {
    const int nlmo = lmos.size();
    const int ntno_alpha = ntno - nsomo;
    if (s_occ == SpinCase::Beta) {
        for (int l = 0; l < nlmo; ++l) {
            if (lmos[l] >= nbocc) {
                for (int a = 0; a < ntno; ++a) X(l, a) = 0.0;
            }
        }
    }
    if (s_vir == SpinCase::Alpha && nsomo > 0) {
        for (int l = 0; l < nlmo; ++l) {
            for (int a = ntno_alpha; a < ntno; ++a) X(l, a) = 0.0;
        }
    }
}

void enforce_tno_df_qo(Tensor<double, 2>& X, const std::vector<int>& lmos, SpinCase sigma, int nbocc) {
    if (sigma != SpinCase::Beta) return;
    const int naux = X.dim(0);
    const int nlmo = lmos.size();
    for (int q = 0; q < naux; ++q) {
        for (int l = 0; l < nlmo; ++l) {
            if (lmos[l] >= nbocc) X(q, l) = 0.0;
        }
    }
}

void enforce_tno_df_qv(Tensor<double, 2>& X, SpinCase sigma, int ntno, int nsomo) {
    if (sigma != SpinCase::Alpha || nsomo == 0) return;
    const int naux = X.dim(0);
    const int ntno_alpha = ntno - nsomo;
    for (int q = 0; q < naux; ++q) {
        for (int a = ntno_alpha; a < ntno; ++a) X(q, a) = 0.0;
    }
}

void enforce_tno_df_qov(Tensor<double, 3>& X, const std::vector<int>& lmos, SpinCase sigma, int nbocc, int ntno,
                        int nsomo) {
    const int naux = X.dim(0);
    const int nlmo = lmos.size();
    const int ntno_alpha = ntno - nsomo;
    if (sigma == SpinCase::Beta) {
        for (int q = 0; q < naux; ++q) {
            for (int l = 0; l < nlmo; ++l) {
                if (lmos[l] >= nbocc) {
                    for (int a = 0; a < ntno; ++a) X(q, l, a) = 0.0;
                }
            }
        }
    } else if (nsomo > 0) {
        for (int q = 0; q < naux; ++q) {
            for (int l = 0; l < nlmo; ++l) {
                for (int a = ntno_alpha; a < ntno; ++a) X(q, l, a) = 0.0;
            }
        }
    }
}

void enforce_tno_df_qvv(Tensor<double, 3>& X, SpinCase sigma, int ntno, int nsomo) {
    if (sigma != SpinCase::Alpha || nsomo == 0) return;
    const int naux = X.dim(0);
    const int ntno_alpha = ntno - nsomo;
    for (int q = 0; q < naux; ++q) {
        for (int a = ntno_alpha; a < ntno; ++a)
            for (int b = 0; b < ntno; ++b) X(q, a, b) = 0.0;
        for (int a = 0; a < ntno_alpha; ++a)
            for (int b = ntno_alpha; b < ntno; ++b) X(q, a, b) = 0.0;
    }
}

void enforce_tno_cube_vvv(Tensor<double, 3>& X, SpinCase s1, SpinCase s2, SpinCase s3, int n, int nsomo) {
    if (nsomo == 0) return;
    const int n_alpha = n - nsomo;
    const int a_end = (s1 == SpinCase::Alpha) ? n_alpha : n;
    const int b_end = (s2 == SpinCase::Alpha) ? n_alpha : n;
    const size_t nn = static_cast<size_t>(n) * n;
    double* ptr = X.data();
    if (a_end < n) std::fill(ptr + a_end * nn, ptr + n * nn, 0.0);
    for (int a = 0; a < a_end; ++a) {
        double* slab = ptr + a * nn;
        if (b_end < n) std::fill(slab + b_end * n, slab + nn, 0.0);
        if (s3 == SpinCase::Alpha) {
            for (int b = 0; b < b_end; ++b) std::fill(slab + b * n + n_alpha, slab + (b + 1) * n, 0.0);
        }
    }
}

}  // namespace

// Fermionic antisymmetry projector for spin-resolved triples tensors (open-shell analogue of
// closed-shell triples_spin_desummation(triples_spin_summation(...)) in triples.cc):
//   AAA / BBB: A_{abc} X = (1/6)(X_abc - X_acb - X_bac + X_bca + X_cab - X_cba)
//   AAB / BBA: A_{ab}  X = (1/2)(X_abc - X_bac)
// Exact identity on canonical tensors; suppresses Pauli-forbidden symmetric PNO/TNO truncation
// artifacts that otherwise flip the sign of the 1-body Fock operator under the 3-term P(a/bc).
void RO_DLPNOCCSDT::antisymmetrize_ro_t3(SharedMatrix& X, TripleSpinCase spin) const {
    const int n = X->nrow();
    if (n == 0) return;
    TensorView<double, 3> X_view(X->get_pointer(), Dim<3>{n, n, n});
    Tensor<double, 3> X_asym("RO T3 asym", n, n, n);
    if (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) {
        constexpr double inv6 = 1.0 / 6.0;
        cg::permute("abc <- abc", 0.0, &X_asym,  inv6, X_view);
        cg::permute("abc <- acb", 1.0, &X_asym, -inv6, X_view);
        cg::permute("abc <- bac", 1.0, &X_asym, -inv6, X_view);
        cg::permute("abc <- bca", 1.0, &X_asym,  inv6, X_view);
        cg::permute("abc <- cab", 1.0, &X_asym,  inv6, X_view);
        cg::permute("abc <- cba", 1.0, &X_asym, -inv6, X_view);
    } else {
        cg::permute("abc <- abc", 0.0, &X_asym,  0.5, X_view);
        cg::permute("abc <- bac", 1.0, &X_asym, -0.5, X_view);
    }
    ::memcpy(X->get_pointer(), X_asym.data(), static_cast<size_t>(n) * n * n * sizeof(double));
}

// Fermionic antisymmetry projector for same-spin (AA / BB) strong-pair doubles:
//   X_{ii}^{ab} = 0,  X_{ij}^{ab} = -X_{ij}^{ba} = -X_{ji}^{ab}
void RO_DLPNOCCSDT::antisymmetrize_same_spin_doubles(std::vector<SharedMatrix>& X_iajb) const {
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        if (i == j) {
            X_iajb[ij]->zero();
        } else if (i < j) {
            const int ji = i_j_to_ij_[j][i];
            auto X_asym = X_iajb[ij]->clone();
            X_asym->subtract(X_iajb[ij]->transpose());
            if (ji != -1 && i_j_to_ij_strong_[j][i] != -1) {
                X_asym->subtract(X_iajb[ji]);
                X_asym->add(X_iajb[ji]->transpose());
                X_asym->scale(0.25);
                X_iajb[ij]->copy(X_asym);
                X_iajb[ji]->copy(X_asym);
                X_iajb[ji]->scale(-1.0);
            } else {
                X_asym->scale(0.5);
                X_iajb[ij]->copy(X_asym);
            }
        }
    }
}

RO_DLPNOCCSDT::RO_DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options)
    : RO_DLPNOCCSD_T(ref_wfn, options), disk_ints_ro_(options.get_bool("DLPNO_CCSDT_DISK_INTS")) {}

RO_DLPNOCCSDT::~RO_DLPNOCCSDT() = default;

void RO_DLPNOCCSDT::ro_ccsdt_print_header() {
    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                RO-DLPNO-CCSDT                 \n");
    outfile->Printf("     Spin-Integrated T1-Dressed Formalism      \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Full-triples and inherited triples parameters:\n");
    outfile->Printf("    T_CUT_TNO                  = %6.3e\n", t_cut_tno);
    outfile->Printf("    T_CUT_TNO_FULL             = %6.3e\n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_PRE              = %6.3e\n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_TRIPLES_WEAK         = %6.3e\n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    outfile->Printf("    T_CUT_DO_TRIPLES           = %6.3e\n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("    T_CUT_MKN_TRIPLES          = %6.3e\n", options_.get_double("T_CUT_MKN_TRIPLES"));
    outfile->Printf("    TRIPLES_MICROITERATIONS    = %6d\n", options_.get_int("DLPNO_TRIPLES_MICROITERATIONS"));
    outfile->Printf("    TRIPLES_DAMPING_RATIO      = %6.3e\n", options_.get_double("TRIPLES_DAMPING_RATIO"));
    outfile->Printf("    E_CONVERGENCE              = %6.3e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE              = %6.3e\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER              = %6d\n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    DIIS_MAX_VECS              = %6d\n", options_.get_int("DIIS_MAX_VECS"));
    outfile->Printf("    DLPNO_TOGGLE_MEMORY        = %6s\n",
                    options_.get_bool("DLPNO_TOGGLE_MEMORY") ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_CCSDT_DISK_INTS      = %6s\n\n", disk_ints_ro_ ? "TRUE" : "FALSE");
}

void RO_DLPNOCCSDT::ro_ccsdt_estimate_memory() {
    const size_t n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t naocc = nalpha_ - nfrzc();
    const size_t nthreads = static_cast<size_t>(nthread_ro_);

    size_t triples_amplitude_memory = 0;
    size_t inexpensive_df_memory = 0;
    size_t k_ovov_cache_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t triples_iteration_memory = 0;
    size_t integral_workspace_per_thread = 0;
    size_t contraction_workspace_per_thread = 0;

    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t naux = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t nlmo = lmotriplet_to_lmos_ro_[ijk].size();
        const size_t npao = lmotriplet_to_paos_ro_[ijk].size();
        const size_t ntno = n_tno_ro_[ijk];
        const size_t ntno2 = ntno * ntno;
        const size_t ntno3 = ntno2 * ntno;
        const size_t ntno4 = ntno3 * ntno;
        const size_t nlmo2 = nlmo * nlmo;

        size_t active_spins = 0;
        for (int ts = 0; ts < 4; ++ts) {
            if (active_ijk_spin_[ts][ijk]) ++active_spins;
        }

        triples_amplitude_memory += active_spins * ntno3;
        inexpensive_df_memory += 3 * naux * (nlmo + ntno);
        k_ovov_cache_memory += 3 * ntno2;
        disk_eligible_df_memory += naux * nlmo * ntno + naux * ntno2;
        // T_n_ijk (2 spins), Einsums clone of active T3, and R3 matrices
        triples_iteration_memory += 2 * nlmo * ntno + 2 * active_spins * ntno3;

        const size_t integral_workspace =
            3 * naux * nlmo + 3 * naux * npao + naux * nlmo * ntno + naux * ntno2 +
            2 * naux * naux + nlmo * ntno + npao * npao +
            std::max(naux * nlmo * ntno, naux * ntno2);
        integral_workspace_per_thread = std::max(integral_workspace_per_thread, integral_workspace);

        const size_t r3_workspace =
            4 * ntno4 + 8 * nlmo2 * ntno2 + 24 * ntno3 + 24 * nlmo * ntno2 +
            12 * nlmo2 * ntno + 6 * naux * ntno2 + 6 * naux * nlmo * ntno + 12 * naux * (nlmo + ntno);
        contraction_workspace_per_thread = std::max(contraction_workspace_per_thread, r3_workspace);
    }

    // Each DIIS entry holds R and T strictly in the small CC PNO frame.
    size_t diis_words = 2 * triples_amplitude_memory;
    for (size_t i = 0; i < naocc; ++i) diis_words += 4 * static_cast<size_t>(n_pno_[i_j_to_ij_[i][i]]);
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        const size_t v = n_pno_[ij];
        diis_words += 6 * v * v;
    }
    const size_t diis_memory = (static_cast<size_t>(options_.get_int("DIIS_MAX_VECS")) + 1) * diis_words;

    size_t rho_intermediate_memory = 0;
    for (size_t i = 0; i < naocc; ++i) {
        const size_t npno = n_pno_[i_j_to_ij_[i][i]];
        rho_intermediate_memory += 4 * npno * npno * npno;
    }

    size_t in_core_disk_eligible_df_memory = disk_ints_ro_ ? 0 : disk_eligible_df_memory;
    const size_t base_memory = ro_triples_fixed_memory();

    const double words_to_gb = sizeof(double) * 1.0e-9;
    const char* title = "RO-DLPNO-CCSDT Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        const size_t common_memory = base_memory + triples_amplitude_memory +
                                     inexpensive_df_memory + k_ovov_cache_memory + in_core_disk_eligible_df_memory;
        const size_t integral_peak = common_memory + nthreads * integral_workspace_per_thread;
        const size_t right_iteration_peak = common_memory + triples_iteration_memory + diis_memory +
                                            rho_intermediate_memory + nthreads * contraction_workspace_per_thread;
        // Lambda3 uses on-disk DIIS, so only Lambda3 + Z3 + current packed chunks and
        // the cached rho_dbck_cont_lambda_ro_ + D_dbck_cont densities are resident in RAM.
        const size_t lambda_peak =
            lambda_requested_
                ? common_memory + triples_iteration_memory + 4 * triples_amplitude_memory +
                      2 * rho_intermediate_memory + nthreads * contraction_workspace_per_thread
                : 0;
        const size_t iteration_peak = std::max(right_iteration_peak, lambda_peak);
        required_memory = std::max(integral_peak, iteration_peak);

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "Inherited RO-DLPNO-CCSD/TNO resident memory",
                        base_memory * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "Spin-resolved T3 amplitudes (AAA/AAB/BBA/BBB)",
                        triples_amplitude_memory * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "In-core disk-eligible TNO DF integrals",
                        in_core_disk_eligible_df_memory * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "Chunked in-core DIIS upper bound", diis_memory * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "Estimated integral-build peak", integral_peak * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n", "Estimated RO-CCSDT-iteration peak",
                        iteration_peak * words_to_gb);
        outfile->Printf("    %-52s : %8.3f [GB]\n\n", "Total memory given", memory_ * 1.0e-9);

        if (!toggle_memory_ || disk_ints_ro_ || required_memory * sizeof(double) <= 0.9 * memory_) break;
        outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
        outfile->Printf("    Switching RO (Q_{ijk}|m_{ijk} a_{ijk}) and (Q_{ijk}|a_{ijk} b_{ijk}) to disk...\n");
        disk_ints_ro_ = true;
        in_core_disk_eligible_df_memory = 0;
        title = "Updated RO-DLPNO-CCSDT Memory Requirements";
    }

    ro_ccsdt_resident_memory_doubles_ = base_memory + triples_amplitude_memory +
                                        inexpensive_df_memory + k_ovov_cache_memory + in_core_disk_eligible_df_memory;
    // The coupled T4 solver keeps its DIIS history on disk. Only the current entry is packed.
    ro_ccsdt_iteration_workspace_doubles_ = triples_iteration_memory +
        std::max(diis_words, rho_intermediate_memory + nthreads * contraction_workspace_per_thread);

    if (disk_ints_ro_) {
        outfile->Printf("    Writing the largest RO TNO-basis DF integrals to disk.\n\n");
    } else {
        outfile->Printf("    Keeping all RO TNO-basis DF integrals in core.\n\n");
    }
}

void RO_DLPNOCCSDT::ro_ccsdt_compute_integrals() {
    const size_t n_lmo_triplets = ijk_to_i_j_k_ro_.size();

    q_io_ro_.resize(n_lmo_triplets);
    q_jo_ro_.resize(n_lmo_triplets);
    q_ko_ro_.resize(n_lmo_triplets);
    q_iv_ro_.resize(n_lmo_triplets);
    q_jv_ro_.resize(n_lmo_triplets);
    q_kv_ro_.resize(n_lmo_triplets);
    q_ov_ro_.resize(n_lmo_triplets);
    q_vv_ro_.resize(n_lmo_triplets);
    K_ovov_tno_cache_ro_.resize(n_lmo_triplets);

    // Build shared spin-independent spatial DF factors in each common RO TNO domain,
    // matching DLPNOCCSDT::compute_integrals() identically.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];
        if (ntno_ijk == 0) continue;

        const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        const int npao_ijk = lmotriplet_to_paos_ro_[ijk].size();

        auto q_io = std::make_shared<Matrix>("RO (Q_ijk | m i)", naux_ijk, nlmo_ijk);
        auto q_jo = std::make_shared<Matrix>("RO (Q_ijk | m j)", naux_ijk, nlmo_ijk);
        auto q_ko = std::make_shared<Matrix>("RO (Q_ijk | m k)", naux_ijk, nlmo_ijk);

        auto q_iv = std::make_shared<Matrix>("RO (Q_ijk | i a)", naux_ijk, npao_ijk);
        auto q_jv = std::make_shared<Matrix>("RO (Q_ijk | j b)", naux_ijk, npao_ijk);
        auto q_kv = std::make_shared<Matrix>("RO (Q_ijk | k c)", naux_ijk, npao_ijk);

        std::stringstream q_ov_name;
        q_ov_name << "RO (Q_ijk | m a) " << ijk;
        std::stringstream q_vv_name;
        q_vv_name << "RO (Q_ijk | a b) " << ijk;

        auto q_ov = std::make_shared<Matrix>(q_ov_name.str(), naux_ijk, nlmo_ijk * ntno_ijk);
        auto q_vv = std::make_shared<Matrix>(q_vv_name.str(), naux_ijk, ntno_ijk * ntno_ijk);

        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
            const int q = lmotriplet_to_ribfs_ro_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
                (*q_io)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_jo)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_ko)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_lmos_ext_dense_[centerq][l]);
            }

            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                const int u = lmotriplet_to_paos_ro_[ijk][u_ijk];
                (*q_iv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_jv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_kv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_paos_ext_dense_[centerq][u]);
            }

            auto q_ov_tmp = std::make_shared<Matrix>(nlmo_ijk, npao_ijk);
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
                for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                    const int u = lmotriplet_to_paos_ro_[ijk][u_ijk];
                    (*q_ov_tmp)(l_ijk, u_ijk) =
                        (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_paos_ext_dense_[centerq][u]);
                }
            }
            q_ov_tmp = linalg::doublet(q_ov_tmp, X_tno_ro_[ijk], false, false);
            ::memcpy(&(*q_ov)(q_ijk, 0), &(*q_ov_tmp)(0, 0), static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double));

            auto q_vv_tmp = std::make_shared<Matrix>(npao_ijk, npao_ijk);
            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                const int u = lmotriplet_to_paos_ro_[ijk][u_ijk];
                for (int v_ijk = 0; v_ijk < npao_ijk; ++v_ijk) {
                    const int v = lmotriplet_to_paos_ro_[ijk][v_ijk];
                    const int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx == -1) continue;
                    (*q_vv_tmp)(u_ijk, v_ijk) = (*qab_[q])(uv_idx, 0);
                }
            }
            q_vv_tmp = linalg::triplet(X_tno_ro_[ijk], q_vv_tmp, X_tno_ro_[ijk], true, false, false);
            ::memcpy(&(*q_vv)(q_ijk, 0), &(*q_vv_tmp)(0, 0), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
        }

        q_iv = linalg::doublet(q_iv, X_tno_ro_[ijk]);
        q_jv = linalg::doublet(q_jv, X_tno_ro_[ijk]);
        q_kv = linalg::doublet(q_kv, X_tno_ro_[ijk]);

        auto metric_inverse_sqrt =
            submatrix_rows_and_cols(*full_metric_, lmotriplet_to_ribfs_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk]);
        metric_inverse_sqrt->power(-0.5, 1.0e-14);

        q_io = linalg::doublet(metric_inverse_sqrt, q_io);
        q_jo = linalg::doublet(metric_inverse_sqrt, q_jo);
        q_ko = linalg::doublet(metric_inverse_sqrt, q_ko);
        q_iv = linalg::doublet(metric_inverse_sqrt, q_iv);
        q_jv = linalg::doublet(metric_inverse_sqrt, q_jv);
        q_kv = linalg::doublet(metric_inverse_sqrt, q_kv);
        q_ov = linalg::doublet(metric_inverse_sqrt, q_ov);
        q_vv = linalg::doublet(metric_inverse_sqrt, q_vv);
        q_ov->set_name(q_ov_name.str());
        q_vv->set_name(q_vv_name.str());
        metric_inverse_sqrt.reset();

        q_io_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m i)", naux_ijk, nlmo_ijk);
        q_jo_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m j)", naux_ijk, nlmo_ijk);
        q_ko_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m k)", naux_ijk, nlmo_ijk);
        q_iv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | i a)", naux_ijk, ntno_ijk);
        q_jv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | j b)", naux_ijk, ntno_ijk);
        q_kv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | k c)", naux_ijk, ntno_ijk);
        q_ov_ro_[ijk] = Tensor<double, 3>(q_ov->name(), naux_ijk, nlmo_ijk, ntno_ijk);
        q_vv_ro_[ijk] = Tensor<double, 3>(q_vv->name(), naux_ijk, ntno_ijk, ntno_ijk);

        ::memcpy(q_io_ro_[ijk].data(), q_io->get_pointer(), static_cast<size_t>(naux_ijk) * nlmo_ijk * sizeof(double));
        ::memcpy(q_jo_ro_[ijk].data(), q_jo->get_pointer(), static_cast<size_t>(naux_ijk) * nlmo_ijk * sizeof(double));
        ::memcpy(q_ko_ro_[ijk].data(), q_ko->get_pointer(), static_cast<size_t>(naux_ijk) * nlmo_ijk * sizeof(double));
        ::memcpy(q_iv_ro_[ijk].data(), q_iv->get_pointer(), static_cast<size_t>(naux_ijk) * ntno_ijk * sizeof(double));
        ::memcpy(q_jv_ro_[ijk].data(), q_jv->get_pointer(), static_cast<size_t>(naux_ijk) * ntno_ijk * sizeof(double));
        ::memcpy(q_kv_ro_[ijk].data(), q_kv->get_pointer(), static_cast<size_t>(naux_ijk) * ntno_ijk * sizeof(double));
        ::memcpy(q_ov_ro_[ijk].data(), q_ov->get_pointer(),
                 static_cast<size_t>(naux_ijk) * nlmo_ijk * ntno_ijk * sizeof(double));
        ::memcpy(q_vv_ro_[ijk].data(), q_vv->get_pointer(),
                 static_cast<size_t>(naux_ijk) * ntno_ijk * ntno_ijk * sizeof(double));

        // Shared spatial exchange matrices (ia|jb), (ia|kb), (ja|kb)
        auto& K_cache = K_ovov_tno_cache_ro_[ijk];
        K_cache[0] = Tensor<double, 2>("RO K_ivjv", ntno_ijk, ntno_ijk);
        K_cache[1] = Tensor<double, 2>("RO K_ivkv", ntno_ijk, ntno_ijk);
        K_cache[2] = Tensor<double, 2>("RO K_jvkv", ntno_ijk, ntno_ijk);
        cg::einsum("ab <- Qa ; Qb", &K_cache[0], q_iv_ro_[ijk], q_jv_ro_[ijk]);
        cg::einsum("ab <- Qa ; Qb", &K_cache[1], q_iv_ro_[ijk], q_kv_ro_[ijk]);
        cg::einsum("ab <- Qa ; Qb", &K_cache[2], q_jv_ro_[ijk], q_kv_ro_[ijk]);

        if (disk_ints_ro_) {
#pragma omp critical(ro_ccsdt_psio)
            {
                q_ov->save(psio_.get(), PSIF_DLPNO_QIA_TNO, Matrix::SubBlocks);
                q_vv->save(psio_.get(), PSIF_DLPNO_QAB_TNO, Matrix::ThreeIndexLowerTriangle);
            }
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov->name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv->name(), 0, 0, 0);
        }
    }
}

void RO_DLPNOCCSDT::load_qia_tno_ro(int ijk) {
    if (!disk_ints_ro_) return;
    const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();
    const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
    const int ntno_ijk = n_tno_ro_[ijk];

    std::stringstream q_ov_name;
    q_ov_name << "RO (Q_ijk | m a) " << ijk;
    auto q_ov = std::make_shared<Matrix>(q_ov_name.str(), naux_ijk, nlmo_ijk * ntno_ijk);
#pragma omp critical(ro_ccsdt_psio)
    q_ov->load(psio_.get(), PSIF_DLPNO_QIA_TNO, Matrix::SubBlocks);

    q_ov_ro_[ijk] = Tensor<double, 3>(q_ov->name(), naux_ijk, nlmo_ijk, ntno_ijk);
    ::memcpy(q_ov_ro_[ijk].data(), q_ov->get_pointer(),
             static_cast<size_t>(naux_ijk) * nlmo_ijk * ntno_ijk * sizeof(double));
}

void RO_DLPNOCCSDT::load_qab_tno_ro(int ijk) {
    if (!disk_ints_ro_) return;
    const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();
    const int ntno_ijk = n_tno_ro_[ijk];

    std::stringstream q_vv_name;
    q_vv_name << "RO (Q_ijk | a b) " << ijk;
    auto q_vv = std::make_shared<Matrix>(q_vv_name.str(), naux_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical(ro_ccsdt_psio)
    q_vv->load(psio_.get(), PSIF_DLPNO_QAB_TNO, Matrix::ThreeIndexLowerTriangle);

    q_vv_ro_[ijk] = Tensor<double, 3>(q_vv->name(), naux_ijk, ntno_ijk, ntno_ijk);
    ::memcpy(q_vv_ro_[ijk].data(), q_vv->get_pointer(),
             static_cast<size_t>(naux_ijk) * ntno_ijk * ntno_ijk * sizeof(double));
}

Tensor<double, 3> RO_DLPNOCCSDT::transform_ro_t3_neighbor(TripleSpinCase spin, int lmn,
                                                          const SharedMatrix& S_target_lmn, int dim_target,
                                                          int p, int q, int r, bool left) const {
    const int ts = static_cast<int>(spin);
    const auto& amplitudes = left ? L_iajbkc_q_spin_ : T_iajbkc_clone_spin_;
    const int dim_src = n_tno_ro_[lmn];
    // For AAA/BBB, stored order is i < j < k (all 6 permutations carry sign +1 under
    // simultaneous occupied/virtual permutation). For AAB/BBA, stored order is i < j
    // with arbitrary k, so only swapping axes 0 and 1 is possible when p > q.
    if (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) {
        return DLPNOCCSDT::transform_3d_tno_permuted(
            amplitudes[ts][lmn], S_target_lmn, dim_src, dim_target, p, q, r);
    }
    return DLPNOCCSDT::transform_3d_tno_permuted(
        amplitudes[ts][lmn], S_target_lmn, dim_src, dim_target,
        (p > q) ? 1 : 0, (p > q) ? 0 : 1, 2);
}

void RO_DLPNOCCSDT::ro_ccsdt_compute_R_ia(std::array<std::vector<SharedMatrix>, 2>& R_ia,
                                          std::array<std::vector<std::vector<SharedMatrix>>, 2>& R_ia_buffer) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();

    // Start from the full non-Brillouin ROHF CCSD singles residual.
    RO_DLPNOCCSD::compute_R_ia(R_ia, R_ia_buffer);

    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for
        for (int thread = 0; thread < nthread_ro_; ++thread) {
            for (int i = 0; i < naocc; ++i) R_ia_buffer[s][thread][i]->zero();
        }
    }

    // Spin-integrated T3 -> R1 contribution (analogue of closed-shell Jiang Eq. (32)/(80)):
    //   R_i^{a,sigma} += 1/2 sum_{jkbc} (jb|kc) t_{ijk}^{abc, sss}
    //                  +     sum_{jkbc} (jb|kc) t_{ijk}^{abc, s s sb}
    //                  + 1/2 sum_{jkbc} (jb|kc) t_{jki}^{bca, sb sb s}
    // Over unique stored triplets (i < j < k for AAA/BBB; i < j, all k for AAB/BBA),
    // every single contraction carries unit prefactor +1.0, mirroring closed-shell DLPNOCCSDT.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];
        if (ntno_ijk == 0) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        const auto& K_cache = K_ovov_tno_cache_ro_[ijk];
        const std::array<int, 3> output_lmos = {i, j, k};

        // Precompute the three TNO -> diagonal-PNO overlaps once per shared triplet domain.
        std::array<SharedMatrix, 3> S_ijk_oo;
        for (int p = 0; p < 3; ++p) {
            const int out_i = output_lmos[p];
            const int ii = i_j_to_ij_[out_i][out_i];
            auto S = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], lmopair_to_paos_[ii]);
            S_ijk_oo[p] = linalg::triplet(X_tno_ro_[ijk], S, X_pno_[ii], true, false, false);
        }

        std::array<Tensor<double, 1>, 3> R_ia_cont = {
            Tensor<double, 1>("RO R_ia_cont_0", ntno_ijk),
            Tensor<double, 1>("RO R_ia_cont_1", ntno_ijk),
            Tensor<double, 1>("RO R_ia_cont_2", ntno_ijk),
        };
        auto R_ia_psi = std::make_shared<Matrix>(ntno_ijk, 1);

        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const auto spins = get_spin_triple(spin);
            const auto& T3_ijk = T_iajbkc_clone_spin_[ts][ijk];

            cg::einsum("a <- abc ; bc", 0.0, &R_ia_cont[0], 1.0, T3_ijk, K_cache[2]);
            cg::einsum("b <- abc ; ac", 0.0, &R_ia_cont[1], 1.0, T3_ijk, K_cache[1]);
            cg::einsum("c <- abc ; ab", 0.0, &R_ia_cont[2], 1.0, T3_ijk, K_cache[0]);

            for (int p = 0; p < 3; ++p) {
                const SpinCase out_spin = spins[p];
                const int s = static_cast<int>(out_spin);
                const int out_i = output_lmos[p];
                if (out_spin == SpinCase::Beta && out_i >= nbocc) continue;

                ::memcpy(R_ia_psi->get_pointer(), R_ia_cont[p].data(), static_cast<size_t>(ntno_ijk) * sizeof(double));
                R_ia_buffer[s][thread][out_i]->add(linalg::doublet(S_ijk_oo[p], R_ia_psi, true, false));
            }
        }
    }

    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                R_ia[s][i]->add(R_ia_buffer[s][thread][i]);
            }
        }
        spin_enforcer(R_ia[s], sigma);
    }
}

void RO_DLPNOCCSDT::compute_lambda3(const std::array<std::vector<SharedMatrix>, 2>& lambda_ia,
                                    const std::array<std::vector<SharedMatrix>, 3>& lambda_iajb,
                                    const std::array<std::vector<SharedMatrix>, 4>& lambda_iajbkc,
                                    std::array<std::vector<SharedMatrix>, 4>& Z_iajbkc) {
    // Transpose the residual masks before projecting to the triplet domain.
    auto L_ia = lambda_ia;
    auto L_iajb = lambda_iajb;
    for (const auto spin : kSpins) {
        auto& L = L_ia[static_cast<int>(spin)];
        for (auto& block : L) block = block->clone();
        spin_enforcer(L, spin);
    }
    for (const auto spin : {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB}) {
        auto& L = L_iajb[static_cast<int>(spin)];
        for (auto& block : L) block = block->clone();
        double_spin_enforcer(L, spin);
        if (spin != DoubleSpinCase::AB)
            antisymmetrize_same_spin_doubles(L);
    }
    contract_triples_doubles(nullptr, L_ia, L_iajb, &Z_iajbkc);
    ro_ccsdt_compute_R_iajbkc(Z_iajbkc, &lambda_iajbkc);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ijk_to_i_j_k_ro_.size(); ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        for (const auto spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk] || !n_tno_ro_[ijk]) continue;
            antisymmetrize_ro_t3(Z_iajbkc[ts][ijk], spin);
            triples_spin_enforcer(Z_iajbkc[ts][ijk], spin, i, j, k);
        }
    }
}
void RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajb(std::array<std::vector<SharedMatrix>, 3>& R_iajb,
                                            std::array<std::vector<SharedMatrix>, 3>& Rn_iajb,
                                            std::array<std::vector<std::vector<SharedMatrix>>, 3>& R_iajb_buffer) {
    const int n_lmo_pairs = ij_to_i_j_.size();

    // Start from the full non-Brillouin ROHF CCSD doubles residual.
    RO_DLPNOCCSD::compute_R_iajb(R_iajb, Rn_iajb);

    constexpr std::array<DoubleSpinCase, 3> double_spins = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
#pragma omp parallel for
        for (int thread = 0; thread < nthread_ro_; ++thread) {
            for (int ij = 0; ij < n_lmo_pairs; ++ij) R_iajb_buffer[ds][thread][ij]->zero();
        }
    }

    contract_triples_doubles(&R_iajb_buffer, {}, {}, nullptr);
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                R_iajb[ds][ij]->add(R_iajb_buffer[ds][thread][ij]);
            }
        }
        if (ds_enum == DoubleSpinCase::AA || ds_enum == DoubleSpinCase::BB) {
            antisymmetrize_same_spin_doubles(R_iajb[ds]);
        }
        double_spin_enforcer(R_iajb[ds], ds_enum);
    }
}

void RO_DLPNOCCSDT::contract_triples_doubles(std::array<std::vector<std::vector<SharedMatrix>>, 3>* R_iajb_buffer,
                                             const std::array<std::vector<SharedMatrix>, 2>& lambda_ia,
                                             const std::array<std::vector<SharedMatrix>, 3>& lambda_iajb,
                                             std::array<std::vector<SharedMatrix>, 4>* Z_iajbkc) {
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    // Spin-integrated T3 -> R2 contribution (analogue of closed-shell Jiang Eqs. (33)-(34)/(87)-(90)):
    //   Same-spin (AA / BB):
    //     R_{ij}^{ab,ss} += sum_{kc} F~_{kc}^s t_{ijk}^{abc,sss} + sum_{kc} F~_{kc}^{sb} t_{ijk}^{abc,ssb}
    //                     + P(ab) sum_{kcd} [(b^dag d|k^dag c)_t1^{s,s} t_{ijk}^{adc,sss}
    //                                      + (b^dag d|k^dag c)_t1^{s,sb} t_{ijk}^{adc,ssb}]
    //                     - P(ij) sum_{klc} [(l^dag j|k^dag c)_t1^{s,s} t_{ilk}^{abc,sss}
    //                                      + (l^dag j|k^dag c)_t1^{s,sb} t_{ilk}^{abc,ssb}]
    //   Mixed-spin (AB):
    //     R_{ij}^{ab,ab} += sum_{kc} [F~_{kc}^a t_{ikj}^{acb,aab} + F~_{kc}^b t_{jki}^{bca,bba}]
    //                     + sum_{kcd} [(b^dag d|k^dag c)_t1^{b,a} t_{ikj}^{acd,aab}
    //                                + (b^dag d|k^dag c)_t1^{b,b} t_{jki}^{dca,bba}
    //                                + (a^dag d|k^dag c)_t1^{a,b} t_{jki}^{bcd,bba}
    //                                + (a^dag d|k^dag c)_t1^{a,a} t_{ikj}^{dcb,aab}]
    //                     - sum_{klc} [(l^dag j|k^dag c)_t1^{b,a} t_{ikl}^{acb,aab}
    //                                + (l^dag j|k^dag c)_t1^{b,b} t_{lki}^{bca,bba}
    //                                + (l^dag i|k^dag c)_t1^{a,b} t_{jkl}^{bca,bba}
    //                                + (l^dag i|k^dag c)_t1^{a,a} t_{lkj}^{acb,aab}]
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];
        if (ntno_ijk == 0) continue;

        const int ij = i_j_to_ij_[i][j];
        const int jk = i_j_to_ij_[j][k];
        const int ik = i_j_to_ij_[i][k];
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        if (disk_ints_ro_) {
            load_qia_tno_ro(ijk);
            load_qab_tno_ro(ijk);
        }

        // Spatial (i l | j b) and (m a | p b) integrals built once for all 4 spin cases
        std::array<std::array<Tensor<double, 2>, 3>, 3> K_poqv;
        std::array<const Tensor<double, 2>*, 3> q_po = {&q_io_ro_[ijk], &q_jo_ro_[ijk], &q_ko_ro_[ijk]};
        std::array<const Tensor<double, 2>*, 3> q_pv = {&q_iv_ro_[ijk], &q_jv_ro_[ijk], &q_kv_ro_[ijk]};
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                if (p == q) continue;
                K_poqv[p][q] = Tensor<double, 2>("RO K_poqv", nlmo_ijk, ntno_ijk);
                cg::einsum("la <- Ql ; Qa", &K_poqv[p][q], *q_po[p], *q_pv[q]);
            }
        }
        std::array<Tensor<double, 3>, 3> K_pvov;
        for (int p = 0; p < 3; ++p) {
            K_pvov[p] = Tensor<double, 3>("RO K_pvov", nlmo_ijk, ntno_ijk, ntno_ijk);
            cg::einsum("mab <- Qma ; Qb", &K_pvov[p], q_ov_ro_[ijk], *q_pv[p]);
        }

        const auto& K_cache = K_ovov_tno_cache_ro_[ijk];
        const std::array<int, 3> occ = {i, j, k};

        // Build T1-dressed F_pc^sigma for p in {i, j, k} and sigma in {Alpha, Beta}.
        // Includes bare f_{pc}^sigma for general non-Brillouin (ROHF-BCCDT) references.
        std::array<std::array<Tensor<double, 1>, 3>, 2> F_pc_spin;
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            for (int p = 0; p < 3; ++p) {
                F_pc_spin[s][p] = Tensor<double, 1>("RO F_pc", ntno_ijk);
                F_pc_spin[s][p].zero();
                if (sigma == SpinCase::Beta && occ[p] >= nbocc) continue;

                auto F_bare = linalg::doublet(
                    submatrix_rows_and_cols(*F_lmo_pao_spin[s], std::vector<int>{occ[p]}, lmotriplet_to_paos_ro_[ijk]),
                    X_tno_ro_[ijk]);
                ::memcpy(F_pc_spin[s][p].data(), F_bare->get_pointer(), static_cast<size_t>(ntno_ijk) * sizeof(double));
                // Coulomb: alpha + beta T1; Exchange: same-spin sigma only
                cg::einsum("c <- ldc ; ld", 1.0, &F_pc_spin[s][p],  1.0, K_pvov[p], T_n_ijk_spin_[0][ijk]);
                cg::einsum("c <- ldc ; ld", 1.0, &F_pc_spin[s][p],  1.0, K_pvov[p], T_n_ijk_spin_[1][ijk]);
                cg::einsum("c <- lcd ; ld", 1.0, &F_pc_spin[s][p], -1.0, K_pvov[p], T_n_ijk_spin_[s][ijk]);
                enforce_tno_vec_v(F_pc_spin[s][p], sigma, ntno_ijk, nsomo);
            }
        }

        // Semi-direct TNO -> PNO overlap table shared across all spin cases of triplet ijk
        std::vector<int> triplet_ext_domain =
            merge_lists(merge_lists(lmopair_to_paos_[ij], lmopair_to_paos_[jk]), lmopair_to_paos_[ik]);
        if (Z_iajbkc) {
            for (const int o : occ) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[o][o]]);
        }
        for (const int l : lmotriplet_to_lmos_ro_[ijk]) {
            const int il = i_j_to_ij_[i][l], jl = i_j_to_ij_[j][l], kl = i_j_to_ij_[k][l];
            if (il != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[il]);
            if (jl != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[jl]);
            if (kl != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[kl]);
        }
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], triplet_ext_domain);
        S_ijk = linalg::doublet(X_tno_ro_[ijk], S_ijk, true, false);
        std::unordered_map<int, SharedMatrix> tno_to_pno_overlap;

        auto get_S_tno_pno = [&](int pq) -> SharedMatrix {
            SharedMatrix& S_pq = tno_to_pno_overlap[pq];
            if (!S_pq) {
                const auto paos_pq = index_list(triplet_ext_domain, lmopair_to_paos_[pq]);
                S_pq = linalg::doublet(submatrix_cols(*S_ijk, paos_pq), X_pno_[pq]);
            }
            return S_pq;
        };

        auto accumulate_ss_asym = [&](int ds, int p_lmo, int q_lmo, const SharedMatrix& mat_tno) {
            if (p_lmo == q_lmo) return;
            const int pq = i_j_to_ij_[p_lmo][q_lmo];
            const int qp = i_j_to_ij_[q_lmo][p_lmo];
            if (pq == -1 || i_j_to_ij_strong_[p_lmo][q_lmo] == -1) return;
            SharedMatrix S_pq = get_S_tno_pno(pq);
            auto proj = linalg::triplet(S_pq, mat_tno, S_pq, true, false, false);
            (*R_iajb_buffer)[ds][thread][pq]->add(proj);
            if (qp != -1 && i_j_to_ij_strong_[q_lmo][p_lmo] != -1) {
                (*R_iajb_buffer)[ds][thread][qp]->subtract(proj);
            }
        };

        auto accumulate_ab = [&](int p_lmo, int q_lmo, bool transpose_for_ab, const SharedMatrix& mat_tno) {
            const int a_occ = transpose_for_ab ? q_lmo : p_lmo;
            const int b_occ = transpose_for_ab ? p_lmo : q_lmo;
            if (b_occ >= nbocc) return;
            const int ab_pair = i_j_to_ij_[a_occ][b_occ];
            if (ab_pair == -1 || i_j_to_ij_strong_[a_occ][b_occ] == -1) return;
            SharedMatrix S_ab = get_S_tno_pno(ab_pair);
            auto proj = linalg::triplet(S_ab, transpose_for_ab ? mat_tno->transpose() : mat_tno, S_ab,
                                        true, false, false);
            (*R_iajb_buffer)[static_cast<int>(DoubleSpinCase::AB)][thread][ab_pair]->add(proj);
        };

        // Helper for building g_qmr_t1(m, c) = (q^dag m | r^dag c)_t1^{s_q, s_r} = K_poqv[q][r] + K_ovov(q,r) * T1[s_q]
        auto build_g_qmr_t1 = [&](int q_pos, int r_pos, int s_q) {
            Tensor<double, 2> g_qmr = K_poqv[q_pos][r_pos];
            // Map unordered pair {q_pos, r_pos} into K_cache = {(0,1), (0,2), (1,2)}
            int cache_idx = 0;
            bool transposed = false;
            if (q_pos == 0 && r_pos == 1) { cache_idx = 0; transposed = false; }
            else if (q_pos == 1 && r_pos == 0) { cache_idx = 0; transposed = true; }
            else if (q_pos == 0 && r_pos == 2) { cache_idx = 1; transposed = false; }
            else if (q_pos == 2 && r_pos == 0) { cache_idx = 1; transposed = true; }
            else if (q_pos == 1 && r_pos == 2) { cache_idx = 2; transposed = false; }
            else { cache_idx = 2; transposed = true; }
            cg::einsum(transposed ? cg::EinsumFormatString("mc <- cd ; md")
                                  : cg::EinsumFormatString("mc <- dc ; md"),
                       1.0, &g_qmr, 1.0, K_cache[cache_idx], T_n_ijk_spin_[s_q][ijk]);
            return g_qmr;
        };

        if (Z_iajbkc) {
            // L2.d(Delta R2)/dT1 in the spin-integrated spatial coordinates.
            // Jiang et al. (2025), doi:10.1021/acs.jctc.4c01716, Eqs. (87)-(90).
            for (auto& dT : dT_n_ijk_) {
                dT[ijk] = Tensor<double, 2>("dT_n", nlmo_ijk, ntno_ijk);
                dT[ijk].zero();
            }
            // J_13^T L1 and J_23^T L2. All four blocks use the same three
            // surviving pairs and six ordered OOOV contractions, Eqs. (80), (87)-(90).
            constexpr std::array<const char*, 3> singles = {"abc <- a ; bc", "abc <- b ; ac", "abc <- c ; ab"};
            constexpr std::array<const char*, 6> labels = {"abc", "acb", "bac", "cab", "bca", "cba"};
            constexpr std::array<std::array<int, 3>, 6> perms = {{
                {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
            Tensor<double, 3> L_mab("L_mab", nlmo_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> L_Qad("L_Qad", naux_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 2> L_al("L_al", ntno_ijk, nlmo_ijk);
            for (const auto spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                const auto spins = get_spin_triple(spin);
                TensorView<double, 3> Z((*Z_iajbkc)[ts][ijk]->get_pointer(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});
                for (int p = 0; p < 3; ++p) {
                    const int o = occ[p], s = static_cast<int>(spins[p]);
                    auto L_o = linalg::doublet(get_S_tno_pno(i_j_to_ij_[o][o]), lambda_ia[s][o]);
                    TensorView<double, 1> L_a(L_o->get_pointer(), Dim<1>{ntno_ijk});
                    cg::einsum(cg::EinsumFormatString(singles[p]), p == 0 ? 0.0 : 1.0, &Z, 1.0, L_a, K_cache[2 - p]);
                }
                for (int idx = 0; idx < 6; ++idx) {
                    const auto [p, q, r] = perms[idx];
                    const int sp = static_cast<int>(spins[p]), sq = static_cast<int>(spins[q]);
                    const int sr = static_cast<int>(spins[r]);
                    const int ds = static_cast<int>(to_double_spin(spins[p], spins[q]));
                    const std::string abc(labels[idx]);
                    // Gather the dual of the occupied antisymmetrizer, or orient AB as BA.
                    // m = -1 selects the external pair pq used for F and OVVV.
                    L_mab.zero();
                    for (int m = p < q ? -1 : 0; m < nlmo_ijk; ++m) {
                        const int u = occ[p], v = m < 0 ? occ[q] : lmotriplet_to_lmos_ro_[ijk][m];
                        if ((sq == 1 && v >= nbocc) || (sp == sq && u == v)) continue;
                        const int a = sp > sq ? v : u, b = sp > sq ? u : v;
                        const int ab = i_j_to_ij_[a][b];
                        if (ab == -1 || i_j_to_ij_strong_[a][b] == -1) continue;
                        const auto S = get_S_tno_pno(ab);
                        auto L = linalg::triplet(S, lambda_iajb[ds][ab], S, false, sp > sq, true);
                        if (sp == sq && i_j_to_ij_strong_[b][a] != -1) L->scale(2.0);
                        if (m >= 0) {
                            ::memcpy(&L_mab(m, 0, 0), L->get_pointer(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                            continue;
                        }
                        TensorView<double, 2> L_ab(L->get_pointer(), Dim<2>{ntno_ijk, ntno_ijk});
                        cg::einsum(cg::EinsumFormatString(abc + " <- ab ; c"), 1.0, &Z, 1.0, L_ab, F_pc_spin[sr][r]);
                        const auto& T3 = T_iajbkc_clone_spin_[ts][ijk];
                        Tensor<double, 1> dF("dF_c", ntno_ijk);
                        cg::einsum(cg::EinsumFormatString("c <- ab ; " + abc), &dF, L_ab, T3);
                        for (auto& dT : dT_n_ijk_)
                            cg::einsum("ld <- c ; ldc", 1.0, &dT[ijk], 1.0, dF, K_pvov[r]);
                        cg::einsum("ld <- c ; lcd", 1.0, &dT_n_ijk_[sr][ijk], -1.0, dF, K_pvov[r]);
                        // P(ab) L = 2 L for AA/BB. AB has two different T1 dressings.
                        const double factor = sp == sq ? 2.0 : 1.0;
                        cg::einsum("Qad <- ab ; Qdb", 0.0, &L_Qad, factor, L_ab, q_vv_ro_[ijk]);
                        cg::einsum("al <- ab ; lb", &L_al, L_ab, T_n_ijk_spin_[sq][ijk]);
                        cg::einsum(cg::EinsumFormatString(abc + " <- al ; lbc"), 1.0, &Z, -factor, L_al, K_pvov[r]);
                        cg::einsum(cg::EinsumFormatString("al <- lbc ; " + abc), &L_al, K_pvov[r], T3);
                        cg::einsum("lb <- ab ; al", 1.0, &dT_n_ijk_[sq][ijk], -factor, L_ab, L_al);
                        if (sp != sq) {
                            cg::einsum("Qdb <- ab ; Qda", 1.0, &L_Qad, 1.0, L_ab, q_vv_ro_[ijk]);
                            cg::einsum("bl <- ab ; la", &L_al, L_ab, T_n_ijk_spin_[sp][ijk]);
                            cg::einsum(cg::EinsumFormatString(abc + " <- bl ; lac"), 1.0, &Z, -1.0, L_al, K_pvov[r]);
                            cg::einsum(cg::EinsumFormatString("bl <- lac ; " + abc), &L_al, K_pvov[r], T3);
                            cg::einsum("la <- ab ; bl", 1.0, &dT_n_ijk_[sp][ijk], -1.0, L_ab, L_al);
                        }
                        cg::einsum(cg::EinsumFormatString(abc + " <- Qab ; Qc"), 1.0, &Z, 1.0, L_Qad, *q_pv[r]);
                    }
                    const auto g_qmr = build_g_qmr_t1(q, r, sq);
                    cg::einsum(cg::EinsumFormatString(abc + " <- mab ; mc"), 1.0, &Z, -1.0, L_mab, g_qmr);
                    Tensor<double, 2> D_mc("D_mc", nlmo_ijk, ntno_ijk);
                    cg::einsum(cg::EinsumFormatString("mc <- mab ; " + abc), &D_mc, L_mab, T_iajbkc_clone_spin_[ts][ijk]);
                    cg::einsum(q < r ? cg::EinsumFormatString("md <- mc ; dc") : cg::EinsumFormatString("md <- mc ; cd"),
                               1.0, &dT_n_ijk_[sq][ijk], -1.0, D_mc, K_cache[2 - p]);
                }
            }
            if (disk_ints_ro_) {
                q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
                q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
            }
            continue;
        }
        Tensor<double, 2> R_cont_a("RO R_cont_a", ntno_ijk, ntno_ijk);
        Tensor<double, 2> T_am("RO T_am", ntno_ijk, nlmo_ijk);
        Tensor<double, 3> R_cont_b("RO R_cont_b", nlmo_ijk, ntno_ijk, ntno_ijk);
        auto psi_buffer = std::make_shared<Matrix>(ntno_ijk, ntno_ijk);

        // --- Template 1: Same-spin AAA (ts=0, s=0, ds=AA) and BBB (ts=3, s=1, ds=BB) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAA, TripleSpinCase::BBB}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAA) ? 0 : 1;
            const int ds = (spin == TripleSpinCase::AAA) ? static_cast<int>(DoubleSpinCase::AA)
                                                         : static_cast<int>(DoubleSpinCase::BB);
            const auto& T3 = T_iajbkc_clone_spin_[ts][ijk];

            // Pre-contract T3 with q_iv, q_jv, q_kv once for the three OVVV pair terms.
            // Indices of T_q[p](Q, x, y) match the surviving (p, q) ordering with sign +1:
            //   p=0 (contract i -> a, surviving j,k -> b,c): T3(a,b,c) q_iv(Q,a) -> T_q[0](Q,b,c)
            //   p=1 (contract j -> b, surviving i,k -> a,c): T3(a,b,c) q_jv(Q,b) -> T_q[1](Q,a,c)
            //   p=2 (contract k -> c, surviving i,j -> a,b): T3(a,b,c) q_kv(Q,c) -> T_q[2](Q,a,b)
            std::array<Tensor<double, 3>, 3> T_q = {
                Tensor<double, 3>("RO T_q_0", naux_ijk, ntno_ijk, ntno_ijk),
                Tensor<double, 3>("RO T_q_1", naux_ijk, ntno_ijk, ntno_ijk),
                Tensor<double, 3>("RO T_q_2", naux_ijk, ntno_ijk, ntno_ijk),
            };
            cg::einsum("Qbc <- abc ; Qa", &T_q[0], T3, *q_pv[0]);
            cg::einsum("Qac <- abc ; Qb", &T_q[1], T3, *q_pv[1]);
            cg::einsum("Qab <- abc ; Qc", &T_q[2], T3, *q_pv[2]);

            // Fock + OVVV over the 3 unique pairs: (0,1; 2), (0,2; 1), (1,2; 0)
            constexpr std::array<std::array<int, 3>, 3> ss_pairs = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 2, 0}};
            constexpr std::array<const char*, 3> fock_specs = {"ab <- abc ; c", "ac <- abc ; b", "bc <- abc ; a"};
            // Note for (1,2; 0): t_{jki}^{adc} = +t_{ijk}^{cad}:
            //   (0,1; 2): t_{ijk}^{adc} * K_kvov(l,d,c) -> T3(a,d,c) * K(l,d,c) -> "al <- adc ; ldc"
            //   (0,2; 1): t_{ikj}^{adc} = +t_{ijk}^{acd} -> T3(a,c,d) * K_jvov(l,d,c) -> "al <- acd ; ldc"
            //   (1,2; 0): t_{jki}^{adc} = +t_{ijk}^{cad} -> T3(c,a,d) * K_ivov(l,d,c) -> "al <- cad ; ldc"
            constexpr std::array<const char*, 3> ovvv_al_specs = {"al <- adc ; ldc", "al <- acd ; ldc", "al <- cad ; ldc"};
            // Check T_q for (0,1;2), (0,2;1), (1,2;0):
            //   (0,1;2): T_q[2](Q,a,d) = T3(a,d,c) q_kv(Q,c)  -> "ab <- Qad ; Qdb"
            //   (0,2;1): T_q[1](Q,a,d) = T3(a,c,d) q_jv(Q,c)  -> "ab <- Qad ; Qdb"
            //   (1,2;0): T_q[0](Q,a,d) = T3(c,a,d) q_iv(Q,c)  -> "ab <- Qad ; Qdb"
            // All three contract with identical "ab <- Qad ; Qdb"!!
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = ss_pairs[idx][0], p1 = ss_pairs[idx][1], r = ss_pairs[idx][2];

                // Fock: M_fock(a, b) = sum_c t_{p0 p1 r}^{abc} F_rc^s (already antisymmetric in a,b)
                cg::einsum(cg::EinsumFormatString(fock_specs[idx]), 0.0, &R_cont_a, 1.0, T3, F_pc_spin[s][r]);
                ::memcpy(psi_buffer->get_pointer(), R_cont_a.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                accumulate_ss_asym(ds, occ[p0], occ[p1], psi_buffer);

                // OVVV: M(a, b) = sum_{dc} t_{p0 p1 r}^{adc} (b^dag d | r^dag c)_t1^{s,s}, then P(ab) = M - M^T
                cg::einsum("ab <- Qad ; Qdb", 0.0, &R_cont_a, 1.0, T_q[r], q_vv_ro_[ijk]);
                cg::einsum(cg::EinsumFormatString(ovvv_al_specs[idx]), &T_am, T3, K_pvov[r]);
                cg::einsum("ab <- al ; lb", 1.0, &R_cont_a, -1.0, T_am, T_n_ijk_spin_[s][ijk]);
                ::memcpy(psi_buffer->get_pointer(), R_cont_a.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                auto psi_asym = psi_buffer->clone();
                psi_asym->subtract(psi_buffer->transpose());
                accumulate_ss_asym(ds, occ[p0], occ[p1], psi_asym);
            }

            // OOOV: 6 ordered permutations (p, q, r) of {0, 1, 2}, mirroring triples.cc:2886-2965
            constexpr std::array<std::array<int, 3>, 6> ooov_perms = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2},
                std::array<int, 3>{1, 2, 0}, std::array<int, 3>{2, 0, 1}, std::array<int, 3>{2, 1, 0}};
            constexpr std::array<const char*, 6> ooov_specs = {
                "mab <- abc ; mc", "mab <- acb ; mc", "mab <- bac ; mc",
                "mab <- cab ; mc", "mab <- bca ; mc", "mab <- cba ; mc"};
            for (int idx = 0; idx < 6; ++idx) {
                const int p = ooov_perms[idx][0], q = ooov_perms[idx][1], r = ooov_perms[idx][2];
                Tensor<double, 2> g_qmr = build_g_qmr_t1(q, r, s);
                cg::einsum(cg::EinsumFormatString(ooov_specs[idx]), 0.0, &R_cont_b, 1.0, T3, g_qmr);

                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (s == 1 && m >= nbocc) continue;
                    if (m == occ[p]) continue;
                    ::memcpy(psi_buffer->get_pointer(), &R_cont_b(m_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    // -P(p, m) B_{pm}^{ab}: subtract from (p, m) and add to (m, p)
                    psi_buffer->scale(-1.0);
                    accumulate_ss_asym(ds, occ[p], m, psi_buffer);
                }
            }
        }

        // --- Template 2: Mixed-spin AAB (ts=1, s=0, sb=1) and BBA (ts=2, s=1, sb=0) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAB, TripleSpinCase::BBA}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAB) ? 0 : 1;
            const int sb = 1 - s;
            const int ds_ss = (s == 0) ? static_cast<int>(DoubleSpinCase::AA) : static_cast<int>(DoubleSpinCase::BB);
            const bool transpose_ab = (spin == TripleSpinCase::BBA);
            const auto& T3 = T_iajbkc_clone_spin_[ts][ijk];

            // Pre-contract T3 with q_iv, q_jv, q_kv once
            std::array<Tensor<double, 3>, 3> T_q = {
                Tensor<double, 3>("RO T_q_0", naux_ijk, ntno_ijk, ntno_ijk),
                Tensor<double, 3>("RO T_q_1", naux_ijk, ntno_ijk, ntno_ijk),
                Tensor<double, 3>("RO T_q_2", naux_ijk, ntno_ijk, ntno_ijk),
            };
            cg::einsum("Qbc <- abc ; Qa", &T_q[0], T3, *q_pv[0]);
            cg::einsum("Qac <- abc ; Qb", &T_q[1], T3, *q_pv[1]);
            cg::einsum("Qab <- abc ; Qc", &T_q[2], T3, *q_pv[2]);

            // (A) Contributions to same-spin R2[ds_ss] (pair (i, j), contracting k):
            //   1. Fock: M(a,b) = sum_c T3(a,b,c) F_kc^{sb}
            cg::einsum("ab <- abc ; c", 0.0, &R_cont_a, 1.0, T3, F_pc_spin[sb][2]);
            ::memcpy(psi_buffer->get_pointer(), R_cont_a.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
            accumulate_ss_asym(ds_ss, i, j, psi_buffer);

            //   2. OVVV: M(a,b) = sum_{dc} T3(a,d,c) (b^dag d | k^dag c)_t1^{s,sb}, then P(ab)
            cg::einsum("ab <- Qad ; Qdb", 0.0, &R_cont_a, 1.0, T_q[2], q_vv_ro_[ijk]);
            cg::einsum("al <- adc ; ldc", &T_am, T3, K_pvov[2]);
            cg::einsum("ab <- al ; lb", 1.0, &R_cont_a, -1.0, T_am, T_n_ijk_spin_[s][ijk]);
            ::memcpy(psi_buffer->get_pointer(), R_cont_a.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
            auto psi_asym = psi_buffer->clone();
            psi_asym->subtract(psi_buffer->transpose());
            accumulate_ss_asym(ds_ss, i, j, psi_asym);

            //   3. OOOV: (p=0, q=1, r=2) -> "mab <- abc ; mc" and (p=1, q=0, r=2) -> "mab <- bac ; mc"
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                Tensor<double, 2> g_qmk = build_g_qmr_t1(q, 2, s);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mab <- abc ; mc")
                                  : cg::EinsumFormatString("mab <- bac ; mc"),
                           0.0, &R_cont_b, 1.0, T3, g_qmk);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (s == 1 && m >= nbocc) continue;
                    if (m == occ[p]) continue;
                    ::memcpy(psi_buffer->get_pointer(), &R_cont_b(m_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    psi_buffer->scale(-1.0);
                    accumulate_ss_asym(ds_ss, occ[p], m, psi_buffer);
                }
            }

            // (B) Contributions to mixed-spin R2[AB] (output pairs (occ[p], k) for p=0,1):
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                // 1. Fock: M(a,c) = sum_b T3(a,b,c) F_qb^s (p=0) or T3(b,a,c) F_pb^s (p=1)
                cg::einsum(p == 0 ? cg::EinsumFormatString("ac <- abc ; b")
                                  : cg::EinsumFormatString("ac <- bac ; b"),
                           0.0, &R_cont_a, 1.0, T3, F_pc_spin[s][q]);

                // 2a. OVVV (c dressed by sb): + sum_{db} (c^dag d | q^dag b)_t1^{sb,s} T3(a,b,d) [p=0] / T3(b,a,d) [p=1]
                //     Using T_q[q](Q, a, d) = sum_b T3(a,b,d) q_qv(Q,b) (p=0) or T3(b,a,d) q_pv(Q,b) (p=1)
                cg::einsum("ac <- Qad ; Qdc", 1.0, &R_cont_a, 1.0, T_q[q], q_vv_ro_[ijk]);
                cg::einsum(p == 0 ? cg::EinsumFormatString("al <- abd ; ldb")
                                  : cg::EinsumFormatString("al <- bad ; ldb"),
                           &T_am, T3, K_pvov[q]);
                cg::einsum("ac <- al ; lc", 1.0, &R_cont_a, -1.0, T_am, T_n_ijk_spin_[sb][ijk]);

                // 2b. OVVV (a dressed by s): + sum_{db} (a^dag d | q^dag b)_t1^{s,s} T3(d,b,c) [p=0] / T3(b,d,c) [p=1]
                //     Using T_q[q](Q, d, c): "ac <- Qdc ; Qda"
                cg::einsum("ac <- Qdc ; Qda", 1.0, &R_cont_a, 1.0, T_q[q], q_vv_ro_[ijk]);
                cg::einsum(p == 0 ? cg::EinsumFormatString("cl <- dbc ; ldb")
                                  : cg::EinsumFormatString("cl <- bdc ; ldb"),
                           &T_am, T3, K_pvov[q]);
                cg::einsum("ac <- cl ; la", 1.0, &R_cont_a, -1.0, T_am, T_n_ijk_spin_[s][ijk]);

                ::memcpy(psi_buffer->get_pointer(), R_cont_a.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                accumulate_ab(occ[p], k, transpose_ab, psi_buffer);

                // 3a. OOOV (output (occ[p], m_sb)): - sum_b (k^dag m | q^dag b)_t1^{sb,s} T3(a,b,c) [p=0] / T3(b,a,c) [p=1]
                Tensor<double, 2> g_kmqb = build_g_qmr_t1(2, q, sb);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mac <- abc ; mb")
                                  : cg::EinsumFormatString("mac <- bac ; mb"),
                           0.0, &R_cont_b, -1.0, T3, g_kmqb);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (sb == 1 && m >= nbocc) continue;
                    ::memcpy(psi_buffer->get_pointer(), &R_cont_b(m_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    accumulate_ab(occ[p], m, transpose_ab, psi_buffer);
                }

                // 3b. OOOV (output (m_s, k)): - sum_b (occ[p]^dag m | q^dag b)_t1^{s,s} T3(a,b,c) [p=0] / T3(b,a,c) [p=1]
                Tensor<double, 2> g_pmqb = build_g_qmr_t1(p, q, s);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mac <- abc ; mb")
                                  : cg::EinsumFormatString("mac <- bac ; mb"),
                           0.0, &R_cont_b, -1.0, T3, g_pmqb);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (s == 1 && m >= nbocc) continue;
                    ::memcpy(psi_buffer->get_pointer(), &R_cont_b(m_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    accumulate_ab(m, k, transpose_ab, psi_buffer);
                }
            }
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
    }

}

void RO_DLPNOCCSDT::ro_ccsdt_rho_dbck_contribution(ROTriplesDensity& rho_cont,
                                                   std::array<std::vector<SharedMatrix>, 4>* Z_iajbkc) {
    // Factorized cross-domain T3 contribution to rho_dbck[s1][s2][k](d, b, c) evaluated
    // once in each diagonal PNO domain kk, matching closed-shell DLPNOCCSDT::rho_dbck_contribution():
    //   Same-spin (s, s):   +(ld|me)^{s,s} t_{lmk}^{ebc,sss} - (ld|me)^{s,sb} t_{lkm}^{bce,ssb}
    //   Mixed-spin (s, sb): +(ld|me)^{s,s} t_{lmk}^{ebc,ssb} - (ld|me)^{s,sb} t_{mkl}^{ecb,sbsbs}
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;

#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < naocc; ++k) {
        const int kk = i_j_to_ij_[k][k];
        const int nlmo_k = lmopair_to_lmos_[kk].size();
        const int naux_k = lmopair_to_ribfs_[kk].size();
        const int npno_k = n_pno_[kk];

        if (Z_iajbkc) {
            for (int s1 = 0; s1 < 2; ++s1) {
                const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                for (int s2 = 0; s2 < 2; ++s2) {
                    const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    enforce_tno_cube_vvv(rho_cont[s1][s2][k], sp1, sp1, sp2, npno_k, nsomo);
                }
            }
        }

        std::vector<SharedMatrix> q_ov_k = QIA_PNO(kk);
        Tensor<double, 3> q_mqe("RO q_mqe", nlmo_k, naux_k, npno_k);
        for (int q_k = 0; q_k < naux_k; ++q_k) {
            for (int m_k = 0; m_k < nlmo_k; ++m_k) {
                ::memcpy(&q_mqe(m_k, q_k, 0), q_ov_k[q_k]->pointer()[m_k],
                         static_cast<size_t>(npno_k) * sizeof(double));
            }
        }
        q_ov_k.clear();

        std::unordered_map<int, SharedMatrix> pno_tno_overlap;
        auto get_S_kk_lmn = [&](int lmn) -> SharedMatrix {
            SharedMatrix& S_mat = pno_tno_overlap[lmn];
            if (!S_mat) {
                auto S_pao_sub = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[kk], lmotriplet_to_paos_ro_[lmn]);
                S_mat = linalg::triplet(X_pno_[kk], S_pao_sub, X_tno_ro_[lmn], true, false, false);
            }
            return S_mat;
        };

        Tensor<double, 2> g_de("(ld|me)", npno_k, npno_k);
        for (int l_k = 0; l_k < nlmo_k; ++l_k) {
            const int l = lmopair_to_lmos_[kk][l_k];
            TensorView<double, 2> q_l = q_mqe(l_k, All, All);
            for (int m_k = 0; m_k < nlmo_k; ++m_k) {
                const int m = lmopair_to_lmos_[kk][m_k];
                TensorView<double, 2> q_m = q_mqe(m_k, All, All);
                bool g_ready = false;
                auto ensure_g = [&]() {
                    if (!g_ready) {
                        cg::einsum("de <- Qd ; Qe", &g_de, q_l, q_m);
                        g_ready = true;
                    }
                };

                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    if (s == 1 && l >= nbocc) continue;

                    const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                    const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                    const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

                    // Same-spin rho_cont[s][s][k] (requires k valid for spin s)
                    if (!(s == 1 && k >= nbocc)) {
                        if (!(s == 1 && m >= nbocc)) {
                            const int lmk = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                         triplet_key(l, m, k, naocc));
                            if (lmk != -1 && n_tno_ro_[lmk] > 0) {
                                ensure_g();
                                if (Z_iajbkc) {
                                    Tensor<double, 3> D("D_lmk", npno_k, npno_k, npno_k);
                                    cg::einsum("ebc <- de ; dbc", &D, g_de, rho_cont[s][s][k]);
                                    auto& Z = (*Z_iajbkc)[static_cast<int>(spin_sss)][lmk];
                                    DLPNOCCSDT::accumulate_lambda3(Z, D, get_S_kk_lmn(lmk), l, m, k, 1.0, false);
                                } else {
                                    Tensor<double, 3> T_lmk =
                                        transform_ro_t3_neighbor(spin_sss, lmk, get_S_kk_lmn(lmk), npno_k, l, m, k);
                                    cg::einsum("dbc <- de ; ebc", 1.0, &rho_cont[s][s][k], 1.0, g_de, T_lmk);
                                }
                            }
                        }
                        if (!(sb == 1 && m >= nbocc)) {
                            const int lkm = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                         triplet_key(l, k, m, naocc));
                            if (lkm != -1 && n_tno_ro_[lkm] > 0) {
                                ensure_g();
                                if (Z_iajbkc) {
                                    Tensor<double, 3> D("D_lkm", npno_k, npno_k, npno_k);
                                    cg::einsum("bce <- de ; dbc", &D, g_de, rho_cont[s][s][k]);
                                    auto& Z = (*Z_iajbkc)[static_cast<int>(spin_ssb)][lkm];
                                    DLPNOCCSDT::accumulate_lambda3(Z, D, get_S_kk_lmn(lkm), l, k, m, -1.0, true);
                                } else {
                                    Tensor<double, 3> T_lkm =
                                        transform_ro_t3_neighbor(spin_ssb, lkm, get_S_kk_lmn(lkm), npno_k, l, k, m);
                                    cg::einsum("dbc <- de ; bce", 1.0, &rho_cont[s][s][k], -1.0, g_de, T_lkm);
                                }
                            }
                        }
                    }

                    // Mixed-spin rho_cont[s][sb][k] (requires k valid for spin sb)
                    if (!(sb == 1 && k >= nbocc)) {
                        if (!(s == 1 && m >= nbocc)) {
                            const int lmk = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                         triplet_key(l, m, k, naocc));
                            if (lmk != -1 && n_tno_ro_[lmk] > 0) {
                                ensure_g();
                                if (Z_iajbkc) {
                                    Tensor<double, 3> D("D_lmk", npno_k, npno_k, npno_k);
                                    cg::einsum("ebc <- de ; dbc", &D, g_de, rho_cont[s][sb][k]);
                                    auto& Z = (*Z_iajbkc)[static_cast<int>(spin_ssb)][lmk];
                                    DLPNOCCSDT::accumulate_lambda3(Z, D, get_S_kk_lmn(lmk), l, m, k, 1.0, true);
                                } else {
                                    Tensor<double, 3> T_lmk =
                                        transform_ro_t3_neighbor(spin_ssb, lmk, get_S_kk_lmn(lmk), npno_k, l, m, k);
                                    cg::einsum("dbc <- de ; ebc", 1.0, &rho_cont[s][sb][k], 1.0, g_de, T_lmk);
                                }
                            }
                        }
                        if (!(sb == 1 && m >= nbocc)) {
                            const int mkl = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                         triplet_key(m, k, l, naocc));
                            if (mkl != -1 && n_tno_ro_[mkl] > 0) {
                                ensure_g();
                                if (Z_iajbkc) {
                                    Tensor<double, 3> D("D_mkl", npno_k, npno_k, npno_k);
                                    cg::einsum("ecb <- de ; dbc", &D, g_de, rho_cont[s][sb][k]);
                                    auto& Z = (*Z_iajbkc)[static_cast<int>(spin_sbsbs)][mkl];
                                    DLPNOCCSDT::accumulate_lambda3(Z, D, get_S_kk_lmn(mkl), m, k, l, -1.0, true);
                                } else {
                                    Tensor<double, 3> T_mkl =
                                        transform_ro_t3_neighbor(spin_sbsbs, mkl, get_S_kk_lmn(mkl), npno_k, m, k, l);
                                    cg::einsum("dbc <- de ; ecb", 1.0, &rho_cont[s][sb][k], -1.0, g_de, T_mkl);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (Z_iajbkc) continue;
        for (int s1 = 0; s1 < 2; ++s1) {
            const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
            for (int s2 = 0; s2 < 2; ++s2) {
                const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                enforce_tno_cube_vvv(rho_cont[s1][s2][k], sp1, sp1, sp2, npno_k, nsomo);
            }
        }
    }

}

#ifdef _OPENMP
namespace {
struct ROTriplesStripedLocks {
    static constexpr size_t kNumLocks = 64;
    std::array<omp_lock_t, kNumLocks> locks;
    ROTriplesStripedLocks() {
        for (auto& lock : locks) omp_init_lock(&lock);
    }
    ~ROTriplesStripedLocks() {
        for (auto& lock : locks) omp_destroy_lock(&lock);
    }
    omp_lock_t* for_ptr(const void* ptr) {
        return &locks[(reinterpret_cast<std::uintptr_t>(ptr) >> 6) % kNumLocks];
    }
};
ROTriplesStripedLocks& ro_triples_striped_locks() {
    static ROTriplesStripedLocks pool;
    return pool;
}
}  // namespace
#endif

void RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajbkc(std::array<std::vector<SharedMatrix>, 4>& R_iajbkc,
                                              const std::array<std::vector<SharedMatrix>, 4>* lambda_iajbkc) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();

    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    // Precompute factorized cross-domain T3 contribution to rho_dbck[s1][s2][k].
    // During Lambda iterations T2 and T3 are stationary, so reuse rho_dbck_cont_lambda_ro_
    // built once in initialize_lambda3() instead of recomputing it every iteration.
    ROTriplesDensity rho_dbck_cont_local;
    ROTriplesDensity D_dbck_cont;
    auto& density_to_init = lambda_iajbkc ? D_dbck_cont : rho_dbck_cont_local;
    for (auto& row : density_to_init) {
        for (auto& block : row) {
            block.resize(naocc);
#pragma omp parallel for
            for (int k = 0; k < naocc; ++k) {
                const int n = n_pno_[i_j_to_ij_[k][k]];
                block[k] = Tensor<double, 3>("RO rho_dbck_cont", n, n, n);
                block[k].zero();
            }
        }
    }
    if (!lambda_iajbkc) ro_ccsdt_rho_dbck_contribution(rho_dbck_cont_local, nullptr);
    const auto& rho_dbck_cont = lambda_iajbkc ? rho_dbck_cont_lambda_ro_ : rho_dbck_cont_local;

    // Six ordered pairs (p, q) of the triplet slots {0, 1, 2}.
    constexpr std::array<std::pair<int, int>, 6> ordered_pairs = {
        std::pair{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    // Lookup table pair_id[p][q] -> index in ordered_pairs (-1 if p == q)
    constexpr std::array<std::array<int, 3>, 3> pair_id = {
        std::array<int, 3>{-1, 0, 1}, std::array<int, 3>{2, -1, 3}, std::array<int, 3>{4, 5, -1}};

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];
        if (ntno_ijk == 0) continue;

        bool any_active = false;
        for (int ts = 0; ts < 4; ++ts) {
            if (active_ijk_spin_[ts][ijk]) {
                if (!lambda_iajbkc) R_iajbkc[ts][ijk]->zero();
                any_active = true;
            }
        }
        if (!any_active) continue;

        const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        const auto& lmos_ijk = lmotriplet_to_lmos_ro_[ijk];
        const std::array<int, 3> occ = {i, j, k};

        if (disk_ints_ro_) {
            load_qia_tno_ro(ijk);
            load_qab_tno_ro(ijk);
        }

        // Build semi-direct extended PAO domain covering all needed pair and neighbor-triplet overlaps.
        const int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];
        std::vector<int> triplet_ext_domain =
            merge_lists(merge_lists(lmopair_to_paos_[ij], lmopair_to_paos_[jk]), lmopair_to_paos_[ik]);
        for (int p = 0; p < 3; ++p) {
            const int pp = i_j_to_ij_[occ[p]][occ[p]];
            triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[pp]);
        }
        for (const int m : lmos_ijk) {
            for (int p = 0; p < 3; ++p) {
                const int mp = i_j_to_ij_[m][occ[p]];
                if (mp != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mp]);
            }
            for (int ts = 0; ts < 4; ++ts) {
                const auto& tmap = i_j_k_to_ijk_spin_[ts];
                const std::array<int, 6> nbrs = {
                    domain_index(tmap, triplet_key(m, j, k, naocc)), domain_index(tmap, triplet_key(i, m, k, naocc)),
                    domain_index(tmap, triplet_key(i, j, m, naocc)), domain_index(tmap, triplet_key(j, k, m, naocc)),
                    domain_index(tmap, triplet_key(i, k, m, naocc)), domain_index(tmap, triplet_key(m, k, j, naocc))};
                for (const int n_idx : nbrs) {
                    if (n_idx != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_ro_[n_idx]);
                }
            }
            for (const int l : lmos_ijk) {
                const int ml = i_j_to_ij_[m][l];
                if (ml != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[ml]);
                for (int ts = 0; ts < 4; ++ts) {
                    const auto& tmap = i_j_k_to_ijk_spin_[ts];
                    const std::array<int, 6> nbrs = {
                        domain_index(tmap, triplet_key(i, l, m, naocc)), domain_index(tmap, triplet_key(j, l, m, naocc)),
                        domain_index(tmap, triplet_key(k, l, m, naocc)), domain_index(tmap, triplet_key(l, m, i, naocc)),
                        domain_index(tmap, triplet_key(l, m, j, naocc)), domain_index(tmap, triplet_key(l, m, k, naocc))};
                    for (const int n_idx : nbrs) {
                        if (n_idx != -1)
                            triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_ro_[n_idx]);
                    }
                }
            }
        }

        auto S_ijk = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], triplet_ext_domain);
        S_ijk = linalg::doublet(X_tno_ro_[ijk], S_ijk, true, false);
        std::unordered_map<int, SharedMatrix> pno_overlap_cache;
        std::unordered_map<int, SharedMatrix> tno_overlap_cache;

        auto get_S_pno = [&](int pq) -> SharedMatrix {
            SharedMatrix& S_mat = pno_overlap_cache[pq];
            if (!S_mat) {
                S_mat = linalg::doublet(submatrix_cols(*S_ijk, index_list(triplet_ext_domain, lmopair_to_paos_[pq])),
                                        X_pno_[pq], false, false);
            }
            return S_mat;
        };

        auto get_S_tno = [&](int lmn) -> SharedMatrix {
            SharedMatrix& S_mat = tno_overlap_cache[lmn];
            if (!S_mat) {
                auto paos_lmn = lmotriplet_to_paos_ro_[lmn];
                auto idx_vec = index_list(triplet_ext_domain, paos_lmn);
                if (idx_vec.size() == paos_lmn.size()) {
                    S_mat = linalg::doublet(submatrix_cols(*S_ijk, idx_vec), X_tno_ro_[lmn], false, false);
                } else {
                    auto S_direct = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], paos_lmn);
                    S_mat = linalg::triplet(X_tno_ro_[ijk], S_direct, X_tno_ro_[lmn], true, false, false);
                }
            }
            return S_mat;
        };

        // => Step 1: Spin-enforced bare DF blocks, bare Fock blocks, and T1-dressing Compute Graph <= //
        // Exact open-shell analogue of triples.cc:3151-3232:
        //   q_io_t1[s][p](Q, l) = B_{Q, l^dag occ[p]}^s = B(Q, l, occ[p]) + B(Q, l, a) t_{occ[p]}^{a,s}
        //   q_vv_t1[s](Q, d, b) = B_{Q, b^dag d}^s      = B(Q, d, b)      - B(Q, l, d) t_l^{b,s}
        //   q_iv_t1[s][p](Q, a) = B_{Q, a^dag occ[p]}^s = B(Q, occ[p], a) - q_io_t1[s][p](Q, l) t_l^{a,s}
        //                                                                 + B(Q, a, b) t_{occ[p]}^{b,s}
        std::array<const Tensor<double, 2>*, 3> q_io_bare = {&q_io_ro_[ijk], &q_jo_ro_[ijk], &q_ko_ro_[ijk]};
        std::array<const Tensor<double, 2>*, 3> q_iv_bare = {&q_iv_ro_[ijk], &q_jv_ro_[ijk], &q_kv_ro_[ijk]};

        std::array<Tensor<double, 3>, 2> q_ov_s;
        std::array<Tensor<double, 3>, 2> q_vv_s;
        std::array<Tensor<double, 3>, 2> q_vv_t1;
        std::array<std::array<Tensor<double, 2>, 3>, 2> q_io_s;
        std::array<std::array<Tensor<double, 2>, 3>, 2> q_io_t1;
        std::array<std::array<Tensor<double, 2>, 3>, 2> q_iv_t1;
        std::array<std::array<Tensor<double, 1>, 3>, 2> T_o_s;

        std::array<Tensor<double, 2>, 2> F_ld;
        std::array<Tensor<double, 2>, 2> F_ad;
        std::array<std::array<Tensor<double, 1>, 3>, 2> F_li;
        std::array<Tensor<double, 1>, 2> gamma_Q_s;
        Tensor<double, 1> gamma_Q_tot("RO gamma_Q_tot", naux_ijk);

        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            q_ov_s[s] = q_ov_ro_[ijk];
            enforce_tno_df_qov(q_ov_s[s], lmos_ijk, sigma, nbocc, ntno_ijk, nsomo);

            q_vv_s[s] = q_vv_ro_[ijk];
            enforce_tno_df_qvv(q_vv_s[s], sigma, ntno_ijk, nsomo);
            q_vv_t1[s] = q_vv_s[s];

            // Bare F_ld^s (retains off-diagonal f_{ld}^s for non-Brillouin references)
            F_ld[s] = Tensor<double, 2>("RO F_ld", nlmo_ijk, ntno_ijk);
            auto F_ld_bare = linalg::doublet(
                submatrix_rows_and_cols(*F_lmo_pao_spin[s], lmos_ijk, lmotriplet_to_paos_ro_[ijk]), X_tno_ro_[ijk]);
            ::memcpy(F_ld[s].data(), F_ld_bare->get_pointer(),
                     static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double));
            enforce_tno_mat_ov(F_ld[s], lmos_ijk, sigma, sigma, nbocc, ntno_ijk, nsomo);

            // Bare F_ad^s: MUST copy full spin-dependent F_tno_spin_[s][ijk] (not just diagonal!)
            // because the common spatial TNOs diagonalize (F^a + F^b)/2 and append SOMOs.
            F_ad[s] = Tensor<double, 2>("RO F_ad", ntno_ijk, ntno_ijk);
            ::memcpy(F_ad[s].data(), F_tno_spin_[s][ijk]->get_pointer(),
                     static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
            enforce_tno_mat_vv(F_ad[s], sigma, sigma, ntno_ijk, nsomo);

            gamma_Q_s[s] = Tensor<double, 1>("RO gamma_Q_s", naux_ijk);

            for (int p = 0; p < 3; ++p) {
                const int o = occ[p];
                const int o_pos = std::find(lmos_ijk.begin(), lmos_ijk.end(), o) - lmos_ijk.begin();
                T_o_s[s][p] = Tensor<double, 1>("RO T_o_s", ntno_ijk);
                T_o_s[s][p].zero();
                if (o_pos < nlmo_ijk && !(sigma == SpinCase::Beta && o >= nbocc)) {
                    ::memcpy(T_o_s[s][p].data(), &(T_n_ijk_spin_[s][ijk])(o_pos, 0),
                             static_cast<size_t>(ntno_ijk) * sizeof(double));
                }

                q_io_s[s][p] = *q_io_bare[p];
                q_iv_t1[s][p] = *q_iv_bare[p];
                if (sigma == SpinCase::Beta && o >= nbocc) {
                    q_io_s[s][p].zero();
                    q_iv_t1[s][p].zero();
                } else {
                    enforce_tno_df_qo(q_io_s[s][p], lmos_ijk, sigma, nbocc);
                    enforce_tno_df_qv(q_iv_t1[s][p], sigma, ntno_ijk, nsomo);
                }
                q_io_t1[s][p] = q_io_s[s][p];

                F_li[s][p] = Tensor<double, 1>("RO F_li", nlmo_ijk);
                F_li[s][p].zero();
                if (!(sigma == SpinCase::Beta && o >= nbocc)) {
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const int l = lmos_ijk[l_ijk];
                        if (sigma == SpinCase::Beta && l >= nbocc) continue;
                        F_li[s][p](l_ijk) = (*F_lmo_spin[s])(l, o);
                    }
                }
            }
        }

        // Build all spin-resolved T1-dressed DF factors and T1-dressed Fock blocks in ONE Einsums 2.0 Compute Graph!
        {
            cg::Graph fock_graph;
            {
                cg::CaptureGuard guard(fock_graph);
                for (int s = 0; s < 2; ++s) {
                    const auto& T_n_s = T_n_ijk_spin_[s][ijk];
                    for (int p = 0; p < 3; ++p) {
                        cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1[s][p],  1.0, q_ov_s[s], T_o_s[s][p]);
                        cg::einsum("Qa <- Ql ; la", 1.0, &q_iv_t1[s][p], -1.0, q_io_t1[s][p], T_n_s);
                        cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1[s][p],  1.0, q_vv_s[s], T_o_s[s][p]);
                    }
                    cg::einsum("Qdb <- Qld ; lb", 1.0, &q_vv_t1[s], -1.0, q_ov_s[s], T_n_s);
                    cg::einsum("Q <- Qme ; me", &gamma_Q_s[s], q_ov_s[s], T_n_s);
                }
                // Total Coulomb T1 density: gamma_Q = gamma_Q(Alpha) + gamma_Q(Beta)
                cg::permute("Q <- Q", 0.0, &gamma_Q_tot, 1.0, gamma_Q_s[0]);
                cg::permute("Q <- Q", 1.0, &gamma_Q_tot, 1.0, gamma_Q_s[1]);

                for (int s = 0; s < 2; ++s) {
                    const auto& T_n_s = T_n_ijk_spin_[s][ijk];
                    // F~_ld^s (Coulomb alpha+beta, exchange s only)
                    cg::einsum("ld <- Qld ; Q", 1.0, &F_ld[s], 1.0, q_ov_s[s], gamma_Q_tot);
                    auto& F_ld_K = fock_graph.create_tensor<double, 3>("RO F_ld_K", naux_ijk, nlmo_ijk, nlmo_ijk);
                    cg::einsum("Qlm <- Qle ; me", &F_ld_K, q_ov_s[s], T_n_s);
                    cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld[s], -1.0, F_ld_K, q_ov_s[s]);

                    // F~_li^s, F~_lj^s, F~_lk^s
                    for (int p = 0; p < 3; ++p) {
                        cg::einsum("l <- Ql ; Q", 1.0, &F_li[s][p], 1.0, q_io_s[s][p], gamma_Q_tot);
                        auto& F_li_K = fock_graph.create_tensor<double, 2>("RO F_li_K", naux_ijk, ntno_ijk);
                        cg::einsum("Qa <- Qm ; ma", &F_li_K, q_io_s[s][p], T_n_s);
                        cg::einsum("l <- Qla ; Qa", 1.0, &F_li[s][p], -1.0, q_ov_s[s], F_li_K);
                        cg::einsum("l <- ld ; d", 1.0, &F_li[s][p], 1.0, F_ld[s], T_o_s[s][p]);
                    }

                    // F~_ad^s
                    cg::einsum("ad <- Qad ; Q", 1.0, &F_ad[s], 1.0, q_vv_s[s], gamma_Q_tot);
                    auto& F_ad_K = fock_graph.create_tensor<double, 3>("RO F_ad_K", naux_ijk, ntno_ijk, nlmo_ijk);
                    cg::einsum("Qam <- Qae ; me", &F_ad_K, q_vv_s[s], T_n_s);
                    cg::einsum("ad <- Qam ; Qmd", 1.0, &F_ad[s], -1.0, F_ad_K, q_ov_s[s]);
                    cg::einsum("ad <- ma ; md", 1.0, &F_ad[s], -1.0, T_n_s, F_ld[s]);
                }
            }
            fock_graph.optimize();
            fock_graph.execute();
        }

        // Re-enforce spin masks on all T1-dressed DF and Fock outputs
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            enforce_tno_df_qvv(q_vv_t1[s], sigma, ntno_ijk, nsomo);
            enforce_tno_mat_ov(F_ld[s], lmos_ijk, sigma, sigma, nbocc, ntno_ijk, nsomo);
            enforce_tno_mat_vv(F_ad[s], sigma, sigma, ntno_ijk, nsomo);
            for (int p = 0; p < 3; ++p) {
                if (sigma == SpinCase::Beta && occ[p] >= nbocc) {
                    q_io_t1[s][p].zero();
                    q_iv_t1[s][p].zero();
                    F_li[s][p].zero();
                } else {
                    enforce_tno_df_qo(q_io_t1[s][p], lmos_ijk, sigma, nbocc);
                    enforce_tno_df_qv(q_iv_t1[s][p], sigma, ntno_ijk, nsomo);
                    enforce_tno_vec_o(F_li[s][p], lmos_ijk, sigma, nbocc);
                }
            }
        }

        // => Step 2: Project T2 amplitudes T_lm[s1][s2](l, m, a, b) and form K_ldme[s1][s2] <= //
        std::array<std::array<Tensor<double, 4>, 2>, 2> T_lm_spin;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                T_lm_spin[s1][s2] = Tensor<double, 4>("RO T_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
                T_lm_spin[s1][s2].zero();
            }
        }
        const int ntno_alpha = ntno_ijk - nsomo;
        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            const int l = lmos_ijk[l_ijk];
            for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                const int m = lmos_ijk[m_ijk];
                const int lm = i_j_to_ij_[l][m];
                if (lm == -1) continue;
                SharedMatrix S_ijk_lm = get_S_pno(lm);

                for (int s1 = 0; s1 < 2; ++s1) {
                    if (s1 == 1 && l >= nbocc) continue;
                    const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    for (int s2 = 0; s2 < 2; ++s2) {
                        if (s2 == 1 && m >= nbocc) continue;
                        const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                        auto T_proj = linalg::triplet(S_ijk_lm, T_iajb_spin_helper(lm, sp1, sp2), S_ijk_lm,
                                                      false, false, true);
                        if (s1 == 0 && nsomo > 0) {
                            for (int a = ntno_alpha; a < ntno_ijk; ++a) T_proj->zero_row(0, a);
                        }
                        if (s2 == 0 && nsomo > 0) {
                            for (int b = ntno_alpha; b < ntno_ijk; ++b) T_proj->zero_column(0, b);
                        }
                        ::memcpy(&T_lm_spin[s1][s2](l_ijk, m_ijk, 0, 0), T_proj->get_pointer(),
                                 static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    }
                }
            }
        }

        // Dense positions of i, j, k inside lmos_ijk (for slicing T_lm_spin into T_lp, T_pl, T_pq!)
        std::array<int, 3> occ_pos;
        for (int p = 0; p < 3; ++p) {
            occ_pos[p] = std::find(lmos_ijk.begin(), lmos_ijk.end(), occ[p]) - lmos_ijk.begin();
        }

        // Spatial spin-enforced (l d | m e) tensors (4 spin pairs)
        std::array<std::array<Tensor<double, 4>, 2>, 2> K_ldme;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                K_ldme[s1][s2] = Tensor<double, 4>("RO K_ldme", nlmo_ijk, ntno_ijk, nlmo_ijk, ntno_ijk);
                cg::einsum("ldme <- Qld ; Qme", &K_ldme[s1][s2], q_ov_s[s1], q_ov_s[s2]);
            }
        }

        // => Step 3: Build rho_dbck[s1][s2][p](d, b, c) for p in {0, 1, 2} <= //
        //   Same-spin (s, s):   (d, b, c, occ[p]) all spin s; antisymmetric in (b, c).
        //   Mixed-spin (s, sb): (d, b) spin s, (c, occ[p]) spin sb.
        std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> rho_dbck;
        std::array<std::array<std::array<Tensor<double, 2>, 6>, 2>, 2> rho_ljck;
        {
            Tensor<double, 3> buf_cube("RO buf_cube", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> t_bc_buf("RO t_bc_buf", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 2> q_c_int("RO q_c_int", naux_ijk, ntno_ijk);
            Tensor<double, 3> K_lmd("RO K_lmd", nlmo_ijk, nlmo_ijk, ntno_ijk);

            for (int p = 0; p < 3; ++p) {
                const int o = occ[p];
                const int o_pos = occ_pos[p];
                const int oo = i_j_to_ij_[o][o];
                SharedMatrix S_ijk_oo = get_S_pno(oo);

                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    const SpinCase sp_s = (s == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    const SpinCase sp_sb = (sb == 0) ? SpinCase::Alpha : SpinCase::Beta;

                    // Slice T_lo[s1][s2](l, b, c) = T_lm_spin[s1][s2](l, o_pos, b, c)
                    Tensor<double, 3> T_lo_ss("T_lo_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_lo_sbs("T_lo_sbs", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_lo_ssb("T_lo_ssb", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_lo_sbsb("T_lo_sbsb", nlmo_ijk, ntno_ijk, ntno_ijk);
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const size_t n2b = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                        ::memcpy(&T_lo_ss(l_ijk, 0, 0),   &T_lm_spin[s][s](l_ijk, o_pos, 0, 0),   n2b);
                        ::memcpy(&T_lo_sbs(l_ijk, 0, 0),  &T_lm_spin[sb][s](l_ijk, o_pos, 0, 0),  n2b);
                        ::memcpy(&T_lo_ssb(l_ijk, 0, 0),  &T_lm_spin[s][sb](l_ijk, o_pos, 0, 0),  n2b);
                        ::memcpy(&T_lo_sbsb(l_ijk, 0, 0), &T_lm_spin[sb][sb](l_ijk, o_pos, 0, 0), n2b);
                    }

                    // --- (3a) Same-spin rho_dbck[s][s][p](d, b, c) ---
                    rho_dbck[s][s][p] = Tensor<double, 3>("RO rho_dbck_ss", ntno_ijk, ntno_ijk, ntno_ijk);
                    rho_dbck[s][s][p].zero();
                    if (!(s == 1 && o >= nbocc)) {
                        // <bc||dk>_t1^{s,s} = (b^dag d|c^dag k)_t1 - (b<->c)
                        cg::einsum("dbc <- Qdb ; Qc", &buf_cube, q_vv_t1[s], q_iv_t1[s][p]);
                        cg::permute("dbc <- dbc", 0.0, &rho_dbck[s][s][p],  1.0, buf_cube);
                        cg::permute("dbc <- dcb", 1.0, &rho_dbck[s][s][p], -1.0, buf_cube);
                        // - F~_ld^s t_{lk}^{bc,ss}
                        cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck[s][s][p], -1.0, F_ld[s], T_lo_ss);
                        // + (l^dag d|m^dag k)_t1^{s,s} t_{lm}^{bc,ss}
                        cg::einsum("lmd <- Qld ; Qm", &K_lmd, q_ov_s[s], q_io_t1[s][p]);
                        cg::einsum("dbc <- lmd ; lmbc", 1.0, &rho_dbck[s][s][p], 1.0, K_lmd, T_lm_spin[s][s]);
                        // + P(bc) [ (b^dag d|l^dag e)_t1 (t_{lk}^{ec,ss} + t_{lk}^{ec,sbs}) - (b^dag e|l^dag d)_t1 t_{lk}^{ec,ss} ]
                        cg::einsum("Qc <- Qle ; lec", 0.0, &q_c_int, 1.0, q_ov_s[s],  T_lo_ss);
                        cg::einsum("Qc <- Qle ; lec", 1.0, &q_c_int, 1.0, q_ov_s[sb], T_lo_sbs);
                        cg::einsum("dbc <- Qdb ; Qc", 0.0, &t_bc_buf, 1.0, q_vv_t1[s], q_c_int);
                        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
                            TensorView<double, 2> q_vv_sl = q_vv_t1[s](q_ijk, All, All);
                            TensorView<double, 2> q_ov_sl = q_ov_s[s](q_ijk, All, All);
                            cg::einsum("dec <- ld ; lec", &buf_cube, q_ov_sl, T_lo_ss);
                            cg::einsum("dbc <- dec ; eb", 1.0, &t_bc_buf, -1.0, buf_cube, q_vv_sl);
                        }
                        cg::permute("dbc <- dbc", 1.0, &rho_dbck[s][s][p],  1.0, t_bc_buf);
                        cg::permute("dbc <- dcb", 1.0, &rho_dbck[s][s][p], -1.0, t_bc_buf);
                        // + factorized T3 contribution from diagonal PNO domain oo
                        rho_dbck[s][s][p] +=
                            DLPNOCCSDT::transform_3d_tno(rho_dbck_cont[s][s][o], S_ijk_oo, n_pno_[oo], ntno_ijk);
                        enforce_tno_cube_vvv(rho_dbck[s][s][p], sp_s, sp_s, sp_s, ntno_ijk, nsomo);
                    }

                    // --- (3b) Mixed-spin rho_dbck[s][sb][p](d, b, c) ---
                    rho_dbck[s][sb][p] = Tensor<double, 3>("RO rho_dbck_ab", ntno_ijk, ntno_ijk, ntno_ijk);
                    rho_dbck[s][sb][p].zero();
                    if (!(sb == 1 && o >= nbocc)) {
                        // <b_s c_sb|d_s k_sb>_t1 = (b^dag d|c^dag k)_t1
                        cg::einsum("dbc <- Qdb ; Qc", &rho_dbck[s][sb][p], q_vv_t1[s], q_iv_t1[sb][p]);
                        // - F~_ld^s t_{lk}^{bc,s sb}
                        cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck[s][sb][p], -1.0, F_ld[s], T_lo_ssb);
                        // + (l^dag d|m^dag k)_t1^{s,sb} t_{lm}^{bc,s sb}
                        cg::einsum("lmd <- Qld ; Qm", &K_lmd, q_ov_s[s], q_io_t1[sb][p]);
                        cg::einsum("dbc <- lmd ; lmbc", 1.0, &rho_dbck[s][sb][p], 1.0, K_lmd, T_lm_spin[s][sb]);
                        // + direct (b^dag d|l^dag e)_t1 (t_{lk}^{ec,ssb} + t_{lk}^{ec,sbsb})
                        cg::einsum("Qc <- Qle ; lec", 0.0, &q_c_int, 1.0, q_ov_s[s],  T_lo_ssb);
                        cg::einsum("Qc <- Qle ; lec", 1.0, &q_c_int, 1.0, q_ov_s[sb], T_lo_sbsb);
                        cg::einsum("dbc <- Qdb ; Qc", 1.0, &rho_dbck[s][sb][p], 1.0, q_vv_t1[s], q_c_int);
                        // - exchange (b^dag e|l^dag d)_t1^{s,s} t_{lk}^{ec,ssb} - (c^dag e|l^dag d)_t1^{sb,s} t_{lk}^{be,ssb}
                        // (Exact mirror of closed-shell triples.cc:3305-3314!)
                        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
                            TensorView<double, 2> q_vv_s_sl = q_vv_t1[s](q_ijk, All, All);
                            TensorView<double, 2> q_vv_sb_sl = q_vv_t1[sb](q_ijk, All, All);
                            TensorView<double, 2> q_ov_s_sl = q_ov_s[s](q_ijk, All, All);
                            cg::einsum("dec <- ld ; lec", &buf_cube, q_ov_s_sl, T_lo_ssb);
                            cg::einsum("dbc <- dec ; eb", 1.0, &rho_dbck[s][sb][p], -1.0, buf_cube, q_vv_s_sl);
                            cg::einsum("dbe <- lbe ; ld", &buf_cube, T_lo_ssb, q_ov_s_sl);
                            cg::einsum("dbc <- dbe ; ec", 1.0, &rho_dbck[s][sb][p], -1.0, buf_cube, q_vv_sb_sl);
                        }
                        // + factorized T3 contribution from diagonal PNO domain oo
                        rho_dbck[s][sb][p] +=
                            DLPNOCCSDT::transform_3d_tno(rho_dbck_cont[s][sb][o], S_ijk_oo, n_pno_[oo], ntno_ijk);
                        enforce_tno_cube_vvv(rho_dbck[s][sb][p], sp_s, sp_s, sp_sb, ntno_ijk, nsomo);
                    }
                }
            }

            // => Step 4: Build rho_ljck[s1][s2][pair_idx](l, c) for ordered pairs (p_j, p_k) <= //
            //   Same-spin (s, s):   (l, p_j, c, p_k) all spin s; antisymmetric in (p_j, p_k).
            //   Mixed-spin (s, sb): (l, p_j) spin s, (c, p_k) spin sb.
            Tensor<double, 2> le_int("RO le_int", nlmo_ijk, ntno_ijk);
            Tensor<double, 3> K_ljmd_s("RO K_ljmd_s", nlmo_ijk, nlmo_ijk, ntno_ijk);
            Tensor<double, 3> K_ljmd_sb("RO K_ljmd_sb", nlmo_ijk, nlmo_ijk, ntno_ijk);
            Tensor<double, 3> K_mkld_sb("RO K_mkld_sb", nlmo_ijk, nlmo_ijk, ntno_ijk);

            for (int pid = 0; pid < 6; ++pid) {
                const int pj = ordered_pairs[pid].first;
                const int pk = ordered_pairs[pid].second;
                const int oj = occ[pj], ok = occ[pk];
                const int oj_pos = occ_pos[pj], ok_pos = occ_pos[pk];

                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    const SpinCase sp_s = (s == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    const SpinCase sp_sb = (sb == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                    const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                    const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

                    // Slice T_mk and T_jm needed by rho_ljck
                    Tensor<double, 3> T_mk_ss("T_mk_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_mk_sbs("T_mk_sbs", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_mk_ssb("T_mk_ssb", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_mk_sbsb("T_mk_sbsb", nlmo_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> T_jm_ssb("T_jm_ssb", nlmo_ijk, ntno_ijk, ntno_ijk);
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const size_t n2b = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                        ::memcpy(&T_mk_ss(m_ijk, 0, 0),   &T_lm_spin[s][s](m_ijk, ok_pos, 0, 0),   n2b);
                        ::memcpy(&T_mk_sbs(m_ijk, 0, 0),  &T_lm_spin[sb][s](m_ijk, ok_pos, 0, 0),  n2b);
                        ::memcpy(&T_mk_ssb(m_ijk, 0, 0),  &T_lm_spin[s][sb](m_ijk, ok_pos, 0, 0),  n2b);
                        ::memcpy(&T_mk_sbsb(m_ijk, 0, 0), &T_lm_spin[sb][sb](m_ijk, ok_pos, 0, 0), n2b);
                        ::memcpy(&T_jm_ssb(m_ijk, 0, 0),  &T_lm_spin[s][sb](oj_pos, m_ijk, 0, 0),  n2b);
                    }

                    // --- (4a) Same-spin rho_ljck[s][s][pid](l, c) ---
                    // Compute directly for pj < pk; negate for pj > pk (exact antisymmetry in j, k)!
                    rho_ljck[s][s][pid] = Tensor<double, 2>("RO rho_ljck_ss", nlmo_ijk, ntno_ijk);
                    rho_ljck[s][s][pid].zero();
                    if (pj < pk && oj != ok && !(s == 1 && (oj >= nbocc || ok >= nbocc))) {
                        // <lc||jk>_t1^{s,s} = (l^dag j|c^dag k)_t1 - (l^dag k|c^dag j)_t1
                        cg::einsum("lc <- Ql ; Qc", 0.0, &rho_ljck[s][s][pid],  1.0, q_io_t1[s][pj], q_iv_t1[s][pk]);
                        cg::einsum("lc <- Ql ; Qc", 1.0, &rho_ljck[s][s][pid], -1.0, q_io_t1[s][pk], q_iv_t1[s][pj]);

                        // + (l^dag d|c^dag e)_t1^{s,s} t_{jk}^{de,ss}
                        TensorView<double, 2> T_jk_ss = T_lm_spin[s][s](oj_pos, ok_pos, All, All);
                        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
                            TensorView<double, 2> q_vv_sl = q_vv_t1[s](q_ijk, All, All);
                            TensorView<double, 2> q_ov_sl = q_ov_s[s](q_ijk, All, All);
                            cg::einsum("le <- ld ; de", &le_int, q_ov_sl, T_jk_ss);
                            cg::einsum("lc <- le ; ec", 1.0, &rho_ljck[s][s][pid], 1.0, le_int, q_vv_sl);
                        }

                        // + P(jk) [ ((l^dag j|m^dag d) - (m^dag j|l^dag d)) t_{mk}^{dc,ss} + (l^dag j|m^dag d) t_{mk}^{dc,sbs} ]
                        //   Split into (j, k) minus (k, j):
                        //   For (j, k):
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_s,  q_io_t1[s][pj], q_ov_s[s]);
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_sb, q_io_t1[s][pj], q_ov_s[sb]);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_s,  T_mk_ss);
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_s,  T_mk_ss);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_sb, T_mk_sbs);
                        //   Minus (k, j):
                        Tensor<double, 3> T_mj_ss("T_mj_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                        Tensor<double, 3> T_mj_sbs("T_mj_sbs", nlmo_ijk, ntno_ijk, ntno_ijk);
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const size_t n2b = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                            ::memcpy(&T_mj_ss(m_ijk, 0, 0),  &T_lm_spin[s][s](m_ijk, oj_pos, 0, 0),  n2b);
                            ::memcpy(&T_mj_sbs(m_ijk, 0, 0), &T_lm_spin[sb][s](m_ijk, oj_pos, 0, 0), n2b);
                        }
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_s,  q_io_t1[s][pk], q_ov_s[s]);
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_sb, q_io_t1[s][pk], q_ov_s[sb]);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_s,  T_mj_ss);
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_s,  T_mj_ss);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_sb, T_mj_sbs);

                        // + T3 terms: +(ld|me)^{s,s} t_{mjk}^{edc,sss} + (ld|me)^{s,sb} t_{jkm}^{dce,ssb}
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            if (!(s == 1 && m >= nbocc)) {
                                const int mjk = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                             triplet_key(m, oj, ok, naocc));
                                if (mjk != -1 && n_tno_ro_[mjk] > 0) {
                                    Tensor<double, 3> T_mjk =
                                        transform_ro_t3_neighbor(spin_sss, mjk, get_S_tno(mjk), ntno_ijk, m, oj, ok);
                                    TensorView<double, 3> K_me_ld = K_ldme[s][s](All, All, m_ijk, All);
                                    cg::einsum("lc <- lde ; edc", 1.0, &rho_ljck[s][s][pid], 1.0, K_me_ld, T_mjk);
                                }
                            }
                            if (!(sb == 1 && m >= nbocc)) {
                                const int jkm = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                             triplet_key(oj, ok, m, naocc));
                                if (jkm != -1 && n_tno_ro_[jkm] > 0) {
                                    Tensor<double, 3> T_jkm =
                                        transform_ro_t3_neighbor(spin_ssb, jkm, get_S_tno(jkm), ntno_ijk, oj, ok, m);
                                    TensorView<double, 3> K_me_ld = K_ldme[s][sb](All, All, m_ijk, All);
                                    cg::einsum("lc <- lde ; dce", 1.0, &rho_ljck[s][s][pid], 1.0, K_me_ld, T_jkm);
                                }
                            }
                        }
                        enforce_tno_mat_ov(rho_ljck[s][s][pid], lmos_ijk, sp_s, sp_s, nbocc, ntno_ijk, nsomo);
                    }

                    // --- (4b) Mixed-spin rho_ljck[s][sb][pid](l, c) ---
                    rho_ljck[s][sb][pid] = Tensor<double, 2>("RO rho_ljck_ab", nlmo_ijk, ntno_ijk);
                    rho_ljck[s][sb][pid].zero();
                    if (!(s == 1 && oj >= nbocc) && !(sb == 1 && ok >= nbocc)) {
                        // <l_s c_sb|j_s k_sb>_t1 = (l^dag j|c^dag k)_t1
                        cg::einsum("lc <- Ql ; Qc", &rho_ljck[s][sb][pid], q_io_t1[s][pj], q_iv_t1[sb][pk]);
                        // + (l^dag d|c^dag e)_t1^{s,sb} t_{jk}^{de,s sb}
                        TensorView<double, 2> T_jk_ssb = T_lm_spin[s][sb](oj_pos, ok_pos, All, All);
                        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
                            TensorView<double, 2> q_vv_sb_sl = q_vv_t1[sb](q_ijk, All, All);
                            TensorView<double, 2> q_ov_s_sl = q_ov_s[s](q_ijk, All, All);
                            cg::einsum("le <- ld ; de", &le_int, q_ov_s_sl, T_jk_ssb);
                            cg::einsum("lc <- le ; ec", 1.0, &rho_ljck[s][sb][pid], 1.0, le_int, q_vv_sb_sl);
                        }
                        // + ((l^dag j|m^dag d) - (m^dag j|l^dag d)) t_{mk}^{dc,ssb} + (l^dag j|m^dag d) t_{mk}^{dc,sbsb}
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_s,  q_io_t1[s][pj], q_ov_s[s]);
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_sb, q_io_t1[s][pj], q_ov_s[sb]);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][sb][pid],  1.0, K_ljmd_s,  T_mk_ssb);
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][sb][pid], -1.0, K_ljmd_s,  T_mk_ssb);
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][sb][pid],  1.0, K_ljmd_sb, T_mk_sbsb);
                        // - (m^dag k|l^dag d)_t1^{sb,s} t_{jm}^{dc,s sb}
                        cg::einsum("mld <- Qm ; Qld", &K_mkld_sb, q_io_t1[sb][pk], q_ov_s[s]);
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][sb][pid], -1.0, K_mkld_sb, T_jm_ssb);

                        // + T3 terms: +(ld|me)^{s,s} t_{mjk}^{edc,ssb} + (ld|me)^{s,sb} t_{mkj}^{ecd,sbsbs}
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            if (!(s == 1 && m >= nbocc)) {
                                const int mjk = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                             triplet_key(m, oj, ok, naocc));
                                if (mjk != -1 && n_tno_ro_[mjk] > 0) {
                                    Tensor<double, 3> T_mjk =
                                        transform_ro_t3_neighbor(spin_ssb, mjk, get_S_tno(mjk), ntno_ijk, m, oj, ok);
                                    TensorView<double, 3> K_me_ld = K_ldme[s][s](All, All, m_ijk, All);
                                    cg::einsum("lc <- lde ; edc", 1.0, &rho_ljck[s][sb][pid], 1.0, K_me_ld, T_mjk);
                                }
                            }
                            if (!(sb == 1 && m >= nbocc)) {
                                const int mkj = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                             triplet_key(m, ok, oj, naocc));
                                if (mkj != -1 && n_tno_ro_[mkj] > 0) {
                                    Tensor<double, 3> T_mkj =
                                        transform_ro_t3_neighbor(spin_sbsbs, mkj, get_S_tno(mkj), ntno_ijk, m, ok, oj);
                                    TensorView<double, 3> K_me_ld = K_ldme[s][sb](All, All, m_ijk, All);
                                    cg::einsum("lc <- lde ; ecd", 1.0, &rho_ljck[s][sb][pid], 1.0, K_me_ld, T_mkj);
                                }
                            }
                        }
                        enforce_tno_mat_ov(rho_ljck[s][sb][pid], lmos_ijk, sp_s, sp_sb, nbocc, ntno_ijk, nsomo);
                    }
                }
            }
            // Populate pj > pk same-spin rho_ljck by antisymmetry: rho_ljck(l, k, c, j) = -rho_ljck(l, j, c, k)
            for (int s = 0; s < 2; ++s) {
                for (const auto& [pj, pk] : std::array<std::pair<int, int>, 3>{std::pair{0, 1}, {0, 2}, {1, 2}}) {
                    cg::permute("lc <- lc", 0.0, &rho_ljck[s][s][pair_id[pk][pj]], -1.0, rho_ljck[s][s][pair_id[pj][pk]]);
                }
            }
        }

        // => Step 5: Build spin-resolved chi intermediates (analogue of Jiang Eqs. (45)-(50)/(104)-(109)) <= //
        // 5a. chi_ad[s](a, d) and chi_li[s][p](l)
        std::array<Tensor<double, 2>, 2> chi_ad;
        std::array<std::array<Tensor<double, 1>, 3>, 2> chi_li;
        for (int s = 0; s < 2; ++s) {
            const int sb = 1 - s;
            const SpinCase sp_s = (s == 0) ? SpinCase::Alpha : SpinCase::Beta;
            chi_ad[s] = F_ad[s];
            cg::einsum("ad <- ldme ; lmae", 1.0, &chi_ad[s], -1.0, K_ldme[s][s],  T_lm_spin[s][s]);
            cg::einsum("ad <- ldme ; lmae", 1.0, &chi_ad[s], -1.0, K_ldme[s][sb], T_lm_spin[s][sb]);
            enforce_tno_mat_vv(chi_ad[s], sp_s, sp_s, ntno_ijk, nsomo);

            for (int p = 0; p < 3; ++p) {
                chi_li[s][p] = F_li[s][p];
                if (s == 1 && occ[p] >= nbocc) continue;
                const int o_pos = occ_pos[p];
                Tensor<double, 3> T_om_ss("T_om_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> T_om_ssb("T_om_ssb", nlmo_ijk, ntno_ijk, ntno_ijk);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const size_t n2b = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                    ::memcpy(&T_om_ss(m_ijk, 0, 0),  &T_lm_spin[s][s](o_pos, m_ijk, 0, 0),  n2b);
                    ::memcpy(&T_om_ssb(m_ijk, 0, 0), &T_lm_spin[s][sb](o_pos, m_ijk, 0, 0), n2b);
                }
                Tensor<double, 2> chi_li_tmp("RO chi_li_tmp", naux_ijk, ntno_ijk);
                cg::einsum("Qd <- Qme ; mde", 0.0, &chi_li_tmp, 1.0, q_ov_s[s],  T_om_ss);
                cg::einsum("Qd <- Qme ; mde", 1.0, &chi_li_tmp, 1.0, q_ov_s[sb], T_om_ssb);
                cg::einsum("l <- Qld ; Qd", 1.0, &chi_li[s][p], 1.0, q_ov_s[s], chi_li_tmp);
                enforce_tno_vec_o(chi_li[s][p], lmos_ijk, sp_s, nbocc);
            }
        }

        // 5b. chi_bcde: same-spin chi_bcde_ss[s](b,c,d,e) (contracted with factor 1 against antisym t^{ade})
        //     and mixed-spin chi_bcde_ab(b_a, c_b, d_a, e_b)
        std::array<Tensor<double, 4>, 2> chi_bcde_ss;
        for (int s = 0; s < 2; ++s) {
            chi_bcde_ss[s] = Tensor<double, 4>("RO chi_bcde_ss", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
            cg::einsum("bcde <- Qdb ; Qec", &chi_bcde_ss[s], q_vv_t1[s], q_vv_t1[s]);
            cg::einsum("bcde <- ldme ; lmbc", 1.0, &chi_bcde_ss[s], 0.5, K_ldme[s][s], T_lm_spin[s][s]);
        }
        Tensor<double, 4> chi_bcde_ab("RO chi_bcde_ab", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
        cg::einsum("bcde <- Qdb ; Qec", &chi_bcde_ab, q_vv_t1[0], q_vv_t1[1]);
        cg::einsum("bcde <- ldme ; lmbc", 1.0, &chi_bcde_ab, 1.0, K_ldme[0][1], T_lm_spin[0][1]);

        // 5c. chi_lmjk: same-spin for the 3 pairs (1,2), (0,2), (0,1); mixed-spin for (1,2) and (0,2)
        constexpr std::array<std::pair<int, int>, 3> short_occ_pairs = {
            std::pair{1, 2}, {0, 2}, {0, 1}};
        std::array<std::array<Tensor<double, 2>, 3>, 2> chi_lmjk_ss;
        std::array<std::array<Tensor<double, 2>, 2>, 2> chi_lmjk_mix;  // [s][0=(1,2), 1=(0,2)]
        Tensor<double, 3> chi_jk_tmp("RO chi_jk_tmp", naux_ijk, nlmo_ijk, ntno_ijk);

        for (int s = 0; s < 2; ++s) {
            const int sb = 1 - s;
            for (int p_idx = 0; p_idx < 3; ++p_idx) {
                const int pj = short_occ_pairs[p_idx].first;
                const int pk = short_occ_pairs[p_idx].second;
                chi_lmjk_ss[s][p_idx] = Tensor<double, 2>("RO chi_lmjk_ss", nlmo_ijk, nlmo_ijk);
                chi_lmjk_ss[s][p_idx].zero();
                if (occ[pj] == occ[pk] || (s == 1 && (occ[pj] >= nbocc || occ[pk] >= nbocc))) continue;
                cg::einsum("lm <- Ql ; Qm", &chi_lmjk_ss[s][p_idx], q_io_t1[s][pj], q_io_t1[s][pk]);
                TensorView<double, 2> T_jk = T_lm_spin[s][s](occ_pos[pj], occ_pos[pk], All, All);
                cg::einsum("Qle <- Qld ; de", &chi_jk_tmp, q_ov_s[s], T_jk);
                cg::einsum("lm <- Qle ; Qme", 1.0, &chi_lmjk_ss[s][p_idx], 0.5, chi_jk_tmp, q_ov_s[s]);
            }
            // Mixed-spin chi_lmjk_mix[s][idx]: l,pj have spin s; m,pk have spin sb (idx=0: (1,2), idx=1: (0,2))
            for (int idx = 0; idx < 2; ++idx) {
                const int pj = (idx == 0) ? 1 : 0;
                const int pk = 2;
                chi_lmjk_mix[s][idx] = Tensor<double, 2>("RO chi_lmjk_mix", nlmo_ijk, nlmo_ijk);
                chi_lmjk_mix[s][idx].zero();
                if ((s == 1 && occ[pj] >= nbocc) || (sb == 1 && occ[pk] >= nbocc)) continue;
                cg::einsum("lm <- Ql ; Qm", &chi_lmjk_mix[s][idx], q_io_t1[s][pj], q_io_t1[sb][pk]);
                TensorView<double, 2> T_jk = T_lm_spin[s][sb](occ_pos[pj], occ_pos[pk], All, All);
                cg::einsum("Qle <- Qld ; de", &chi_jk_tmp, q_ov_s[s], T_jk);
                cg::einsum("lm <- Qle ; Qme", 1.0, &chi_lmjk_mix[s][idx], 1.0, chi_jk_tmp, q_ov_s[sb]);
            }
        }

        // 5d. chi_ladi (3 spin types, analogue of closed-shell chi_ldai and chi_lida):
        //   chi_ladi_ss[s][p](l, a, d):     all spin s  (i = occ[p])
        //   chi_ladi_dir[s][sb][p](l, a, d): (l, d)=s, (a, i=occ[p])=sb
        //   chi_lida_exch[s][sb][p](l, d, a): (l, i=occ[p])=s, (d, a)=sb  [stores -chi_{L_s D_sb}^{A_sb I_s}]
        std::array<std::array<Tensor<double, 3>, 3>, 2> chi_ladi_ss;
        std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> chi_ladi_dir;
        std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> chi_lida_exch;

        for (int p = 0; p < 3; ++p) {
            const int o = occ[p];
            const int o_pos = occ_pos[p];
            for (int s = 0; s < 2; ++s) {
                const int sb = 1 - s;
                Tensor<double, 3> T_om_ss("T_om_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> T_om_ssb("T_om_ssb", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> T_om_sbs("T_om_sbs", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> T_om_sbsb("T_om_sbsb", nlmo_ijk, ntno_ijk, ntno_ijk);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const size_t n2b = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                    ::memcpy(&T_om_ss(m_ijk, 0, 0),   &T_lm_spin[s][s](o_pos, m_ijk, 0, 0),   n2b);
                    ::memcpy(&T_om_ssb(m_ijk, 0, 0),  &T_lm_spin[s][sb](o_pos, m_ijk, 0, 0),  n2b);
                    ::memcpy(&T_om_sbs(m_ijk, 0, 0),  &T_lm_spin[sb][s](o_pos, m_ijk, 0, 0),  n2b);
                    ::memcpy(&T_om_sbsb(m_ijk, 0, 0), &T_lm_spin[sb][sb](o_pos, m_ijk, 0, 0), n2b);
                }

                // Same-spin chi_ladi_ss[s][p](l, a, d)
                chi_ladi_ss[s][p] = Tensor<double, 3>("RO chi_ladi_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                chi_ladi_ss[s][p].zero();
                if (!(s == 1 && o >= nbocc)) {
                    cg::einsum("lad <- Qld ; Qa",  0.0, &chi_ladi_ss[s][p],  1.0, q_ov_s[s], q_iv_t1[s][p]);
                    cg::einsum("lad <- Ql ; Qda",  1.0, &chi_ladi_ss[s][p], -1.0, q_io_t1[s][p], q_vv_t1[s]);
                    cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_ss[s][p],  1.0, K_ldme[s][s],  T_om_ss);
                    cg::einsum("lad <- lemd ; mae", 1.0, &chi_ladi_ss[s][p], -1.0, K_ldme[s][s],  T_om_ss);
                    cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_ss[s][p],  1.0, K_ldme[s][sb], T_om_ssb);
                }

                // Mixed-spin direct chi_ladi_dir[s][sb][p](l, a, d): (l, d)=s, (a, o)=sb
                chi_ladi_dir[s][sb][p] = Tensor<double, 3>("RO chi_ladi_dir", nlmo_ijk, ntno_ijk, ntno_ijk);
                chi_ladi_dir[s][sb][p].zero();
                if (!(sb == 1 && o >= nbocc)) {
                    cg::einsum("lad <- Qld ; Qa",  0.0, &chi_ladi_dir[s][sb][p],  1.0, q_ov_s[s], q_iv_t1[sb][p]);
                    cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_dir[s][sb][p],  1.0, K_ldme[s][s],  T_om_sbs);
                    cg::einsum("lad <- lemd ; mae", 1.0, &chi_ladi_dir[s][sb][p], -1.0, K_ldme[s][s],  T_om_sbs);
                    cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_dir[s][sb][p],  1.0, K_ldme[s][sb], T_om_sbsb);
                }

                // Mixed-spin exchange chi_lida_exch[s][sb][p](l, d, a): (l, o)=s, (d, a)=sb
                chi_lida_exch[s][sb][p] = Tensor<double, 3>("RO chi_lida_exch", nlmo_ijk, ntno_ijk, ntno_ijk);
                chi_lida_exch[s][sb][p].zero();
                if (!(s == 1 && o >= nbocc)) {
                    cg::einsum("lda <- Ql ; Qda",  0.0, &chi_lida_exch[s][sb][p],  1.0, q_io_t1[s][p], q_vv_t1[sb]);
                    cg::einsum("lda <- lemd ; mea", 1.0, &chi_lida_exch[s][sb][p], -1.0, K_ldme[s][sb], T_om_ssb);
                }
            }
        }

        // => Step 6: Assemble R_iajbkc[ts][ijk] using TWO structural templates <= //
        Tensor<double, 3> work_cube("RO work_cube", ntno_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 3> v_cube("RO v_cube", ntno_ijk, ntno_ijk, ntno_ijk);

        constexpr std::array<std::array<int, 3>, 3> p_k_ij = {{{0, 1, 2}, {2, 1, 0}, {0, 2, 1}}};
        constexpr std::array<std::array<int, 3>, 3> p_i_jk = {{{0, 1, 2}, {1, 0, 2}, {2, 1, 0}}};

        if (lambda_iajbkc) {
            // d(T2 rho) = dT2 rho + T2 d(rho). Retain the full right rho,
            // including its cross-domain T3 contraction, for the first term.
            const auto rho_p = std::move(rho_dbck);
            const auto rho_h = std::move(rho_ljck);
            std::vector<TriplesAdjoint> density;
            density.reserve(2);
            for (int s = 0; s < 2; ++s) {
                density.emplace_back(s, 2, occ_pos, q_ov_s[s], q_vv_t1[s], F_ld[s],
                    std::array<const Tensor<double, 2>*, 3>{&q_io_t1[s][0], &q_io_t1[s][1], &q_io_t1[s][2]},
                    std::array<const Tensor<double, 2>*, 3>{&q_iv_t1[s][0], &q_iv_t1[s][1], &q_iv_t1[s][2]},
                    std::array<const Tensor<double, 4>*, 2>{&T_lm_spin[s][0], &T_lm_spin[s][1]},
                    std::array<const Tensor<double, 4>*, 2>{&K_ldme[s][0], &K_ldme[s][1]});
            }
            // D. A. Matthews, Ph.D. dissertation, UT Austin (2014), Appendix B,
            // Eqs. (B.1)-(B.3), (B.5). Use the stored dual metric throughout.
            // Reverse Eqs. (41)-(42) of the RO-CCSDT notes in spatial blocks.
            // rho now holds dL/d(rho), the T2-Lambda3 density intermediates
            // of Matthews (2014), Appendix B, Eq. (B.3) at CCSDT.
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 2; ++t) {
                    for (auto& D : rho_dbck[s][t]) {
                        D = Tensor<double, 3>("D_dbck", ntno_ijk, ntno_ijk, ntno_ijk);
                        D.zero();
                    }
                    for (auto& D : rho_ljck[s][t]) {
                        D = Tensor<double, 2>("D_ljck", nlmo_ijk, ntno_ijk);
                        D.zero();
                    }
                }
            }
            for (const auto spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                const int s = static_cast<int>(get_spin_triple(spin)[0]), sb = 1 - s;
                const bool mixed = spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA;
                const auto other = mixed ? (s == 0 ? TripleSpinCase::BBA : TripleSpinCase::AAB)
                                         : (s == 0 ? TripleSpinCase::AAB : TripleSpinCase::BBA);
                const int ts_other = static_cast<int>(other);
                auto L = (*lambda_iajbkc)[ts][ijk]->clone();
                triples_spin_enforcer(L, spin, i, j, k);
                antisymmetrize_ro_t3(L, spin);
                Tensor<double, 3> L_ijk("L_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
                ::memcpy(L_ijk.data(), L->get_pointer(), L_ijk.size() * sizeof(double));
                L.reset();

                // W^T: P(a/bc)^T L = P(c/ab)^T L = 3 L for AAA/BBB,
                // P(ab)^T L = 2 L for AAB/BBA. Keep the occupied signs.
                if (!mixed) {
                    // Retain the forward orientation of each projected pair.
                    for (const auto& [p, q, r] : p_k_ij) {
                        const double sign = r == 2 ? 1.0 : -1.0;
                        auto T_pq = T_lm_spin[s][s](occ_pos[p], occ_pos[q], All, All);
                        cg::einsum("dbc <- ad ; abc", 1.0, &rho_dbck[s][s][r], 3.0 * sign, T_pq, L_ijk);
                        auto dT_pq = density[s].dT[s](occ_pos[p], occ_pos[q], All, All);
                        cg::einsum("ad <- dbc ; abc", 1.0, &dT_pq, 3.0 * sign, rho_p[s][s][r], L_ijk);
                    }
                    for (const auto& [p, q, r] : p_i_jk) {
                        const double sign = p == 0 ? -1.0 : 1.0;
                        auto T_pl = T_lm_spin[s][s](occ_pos[p], All, All, All);
                        cg::einsum("lc <- lab ; abc", 1.0, &rho_ljck[s][s][pair_id[q][r]], 3.0 * sign, T_pl, L_ijk);
                        auto dT_pl = density[s].dT[s](occ_pos[p], All, All, All);
                        cg::einsum("lab <- lc ; abc", 1.0, &dT_pl, 3.0 * sign, rho_h[s][s][pair_id[q][r]], L_ijk);
                    }
                } else {
                    auto T_ij = T_lm_spin[s][s](occ_pos[0], occ_pos[1], All, All);
                    auto T_lk = T_lm_spin[s][sb](All, occ_pos[2], All, All);
                    cg::einsum("dbc <- ad ; abc", 1.0, &rho_dbck[s][sb][2], 2.0, T_ij, L_ijk);
                    auto dT_ij = density[s].dT[s](occ_pos[0], occ_pos[1], All, All);
                    cg::einsum("ad <- dbc ; abc", 1.0, &dT_ij, 2.0, rho_p[s][sb][2], L_ijk);
                    cg::einsum("lb <- lac ; abc", 1.0, &rho_ljck[s][s][pair_id[0][1]], -2.0, T_lk, L_ijk);
                    auto dT_lk = density[s].dT[sb](All, occ_pos[2], All, All);
                    cg::einsum("lac <- lb ; abc", 1.0, &dT_lk, -2.0, rho_h[s][s][pair_id[0][1]], L_ijk);
                    for (int p = 0; p < 2; ++p) {
                        const int q = 1 - p;
                        const double sign = p == 0 ? 1.0 : -1.0;
                        auto T_pk = T_lm_spin[s][sb](occ_pos[p], occ_pos[2], All, All);
                        auto T_pl = T_lm_spin[s][s](occ_pos[p], All, All, All);
                        auto T_pl_mix = T_lm_spin[s][sb](occ_pos[p], All, All, All);
                        cg::einsum("dcb <- ad ; abc", 1.0, &rho_dbck[sb][s][q], 2.0 * sign, T_pk, L_ijk);
                        auto dT_pk = density[s].dT[sb](occ_pos[p], occ_pos[2], All, All);
                        cg::einsum("ad <- dcb ; abc", 1.0, &dT_pk, 2.0 * sign, rho_p[sb][s][q], L_ijk);
                        cg::einsum("dab <- dc ; abc", 1.0, &rho_dbck[s][s][q], sign, T_pk, L_ijk);
                        cg::einsum("dc <- dab ; abc", 1.0, &dT_pk, sign, rho_p[s][s][q], L_ijk);
                        cg::einsum("lc <- lab ; abc", 1.0, &rho_ljck[s][sb][pair_id[q][2]], -sign, T_pl, L_ijk);
                        auto dT_pl = density[s].dT[s](occ_pos[p], All, All, All);
                        cg::einsum("lab <- lc ; abc", 1.0, &dT_pl, -sign, rho_h[s][sb][pair_id[q][2]], L_ijk);
                        cg::einsum("lb <- lac ; abc", 1.0, &rho_ljck[sb][s][pair_id[2][q]], -2.0 * sign, T_pl_mix, L_ijk);
                        auto dT_pl_mix = density[s].dT[sb](occ_pos[p], All, All, All);
                        cg::einsum("lac <- lb ; abc", 1.0, &dT_pl_mix, -2.0 * sign, rho_h[sb][s][pair_id[2][q]], L_ijk);
                    }
                }

                // V^T: particle and particle-particle terms in the home domain.
                const double mult = mixed ? 2.0 : 3.0;
                cg::einsum("dbc <- ad ; abc", 0.0, &work_cube, mult, chi_ad[s], L_ijk);
                if (!mixed) {
                    cg::einsum("ade <- bcde ; abc", 1.0, &work_cube, 3.0, chi_bcde_ss[s], L_ijk);
                } else {
                    cg::einsum("abd <- cd ; abc", 1.0, &work_cube, 1.0, chi_ad[sb], L_ijk);
                    cg::einsum("dec <- abde ; abc", 1.0, &work_cube, 1.0, chi_bcde_ss[s], L_ijk);
                    if (s == 0)
                        cg::einsum("ade <- bcde ; abc", 1.0, &work_cube, 2.0, chi_bcde_ab, L_ijk);
                    else
                        cg::einsum("ade <- cbed ; abc", 1.0, &work_cube, 2.0, chi_bcde_ab, L_ijk);
                }
                const auto& T3 = T_iajbkc_clone_spin_[ts][ijk];
                cg::einsum("ad <- dbc ; abc", 1.0, &density[s].dFad, mult, T3, L_ijk);
                Tensor<double, 4> D_bcde("D_bcde", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                if (!mixed) {
                    cg::einsum("bcde <- ade ; abc", 0.0, &D_bcde, 3.0, T3, L_ijk);
                    density[s].ladder(D_bcde, density[s]);
                } else {
                    cg::einsum("cd <- abd ; abc", 1.0, &density[sb].dFad, 1.0, T3, L_ijk);
                    cg::einsum("abde <- dec ; abc", &D_bcde, T3, L_ijk);
                    density[s].ladder(D_bcde, density[s]);
                    cg::einsum(s == 0 ? cg::EinsumFormatString("bcde <- ade ; abc") : cg::EinsumFormatString("cbed <- ade ; abc"),
                               0.0, &D_bcde, 2.0, T3, L_ijk);
                    density[0].ladder(D_bcde, density[1]);
                }
                DLPNOCCSDT::accumulate_lambda3_local(R_iajbkc[ts][ijk], work_cube, 1.0);

                // Direct and exchange ring densities, accumulated one occupied leg at a time.
                Tensor<double, 3> D_same("D_same", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> D_dir("D_dir", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> D_exch("D_exch", nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 3> D_lida("D_lida", nlmo_ijk, ntno_ijk, ntno_ijk);
                // Replace one hole. The unlike-spin direct ring changes the stored spin block.
                for (int p = 0; p < (mixed ? 2 : 3); ++p) {
                    D_same.zero();
                    D_dir.zero();
                    D_exch.zero();
                    const int j0 = occ[p_i_jk[p][1]], k0 = occ[p_i_jk[p][2]];
                    const double sign = p == 0 ? 1.0 : -1.0;
                    for (int u = 0; u < nlmo_ijk; ++u) {
                        const int l = lmos_ijk[u];
                        const int ljk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(l, j0, k0, naocc));
                        if (ljk != -1 && n_tno_ro_[ljk]) {
                            cg::permute("abc <- abc", 0.0, &v_cube, -chi_li[s][p](u), L_ijk);
                            cg::einsum("dbc <- ad ; abc", 1.0, &v_cube, mult, chi_ladi_ss[s][p](u, All, All), L_ijk);
                            if (mixed)
                                cg::einsum("abd <- dc ; abc", 1.0, &v_cube, -1.0, chi_lida_exch[s][sb][p](u, All, All), L_ijk);
                            const auto T_ljk = transform_ro_t3_neighbor(spin, ljk, get_S_tno(ljk), ntno_ijk, l, j0, k0);
                            density[s].dFli[p](u) -= sign * std::inner_product(
                                T_ljk.data(), T_ljk.data() + T_ljk.size(), L_ijk.data(), 0.0);
                            auto same = D_same(u, All, All);
                            cg::einsum("ad <- dbc ; abc", 0.0, &same, mult * sign, T_ljk, L_ijk);
                            if (mixed) {
                                auto exchange = D_exch(u, All, All);
                                cg::einsum("dc <- abd ; abc", 0.0, &exchange, -sign, T_ljk, L_ijk);
                            }
                            DLPNOCCSDT::accumulate_lambda3(R_iajbkc[ts][ljk], v_cube, get_S_tno(ljk), l, j0, k0, sign, mixed);
                        }
                        const int a = mixed ? l : j0, b = mixed ? j0 : l;
                        const int akb = domain_index(i_j_k_to_ijk_spin_[ts_other], triplet_key(a, k0, b, naocc));
                        if (akb == -1 || !n_tno_ro_[akb]) continue;
                        auto chi = chi_ladi_dir[sb][s][p](u, All, All);
                        if (mixed)
                            cg::einsum("dcb <- ad ; abc", &v_cube, chi, L_ijk);
                        else
                            cg::einsum("bcd <- ad ; abc", &v_cube, chi, L_ijk);
                        const auto T_akb = transform_ro_t3_neighbor(other, akb, get_S_tno(akb), ntno_ijk, a, k0, b);
                        auto direct = D_dir(u, All, All);
                        cg::einsum(mixed ? cg::EinsumFormatString("ad <- dcb ; abc") : cg::EinsumFormatString("ad <- bcd ; abc"),
                                   0.0, &direct, mult * sign, T_akb, L_ijk);
                        DLPNOCCSDT::accumulate_lambda3(R_iajbkc[ts_other][akb], v_cube, get_S_tno(akb), a, k0, b, mult * sign, true);
                    }
                    cg::permute("lda <- lad", 0.0, &D_lida, -1.0, D_same);
                    density[s].direct_ring(p, D_same, density[s]);
                    density[s].exchange_ring(p, D_lida, density[s]);
                    // Direct and exchange have opposite spin order.
                    density[sb].direct_ring(p, D_dir, density[s]);
                    density[s].exchange_ring(p, D_exch, density[sb]);
                }
                if (mixed) {
                    D_same.zero();
                    D_dir.zero();
                    D_exch.zero();
                    const int sss = static_cast<int>(s == 0 ? TripleSpinCase::AAA : TripleSpinCase::BBB);
                    for (int u = 0; u < nlmo_ijk; ++u) {
                        const int l = lmos_ijk[u];
                        const int ijl = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(i, j, l, naocc));
                        if (ijl != -1 && n_tno_ro_[ijl]) {
                            cg::permute("abc <- abc", 0.0, &v_cube, -chi_li[sb][2](u), L_ijk);
                            cg::einsum("abd <- cd ; abc", 1.0, &v_cube, 1.0, chi_ladi_ss[sb][2](u, All, All), L_ijk);
                            cg::einsum("dbc <- da ; abc", 1.0, &v_cube, -2.0, chi_lida_exch[sb][s][2](u, All, All), L_ijk);
                            const auto T_ijl = transform_ro_t3_neighbor(spin, ijl, get_S_tno(ijl), ntno_ijk, i, j, l);
                            density[sb].dFli[2](u) -= std::inner_product(T_ijl.data(), T_ijl.data() + T_ijl.size(), L_ijk.data(), 0.0);
                            auto same = D_same(u, All, All);
                            auto exchange = D_exch(u, All, All);
                            cg::einsum("cd <- abd ; abc", &same, T_ijl, L_ijk);
                            cg::einsum("da <- dbc ; abc", 0.0, &exchange, -2.0, T_ijl, L_ijk);
                            DLPNOCCSDT::accumulate_lambda3(R_iajbkc[ts][ijl], v_cube, get_S_tno(ijl), i, j, l, 1.0, true);
                        }
                        const int same = domain_index(i_j_k_to_ijk_spin_[sss], triplet_key(i, j, l, naocc));
                        if (same == -1 || !n_tno_ro_[same]) continue;
                        cg::einsum("abd <- cd ; abc", &v_cube, chi_ladi_dir[s][sb][2](u, All, All), L_ijk);
                        const auto T_same = transform_ro_t3_neighbor(static_cast<TripleSpinCase>(sss), same, get_S_tno(same),
                                                                     ntno_ijk, i, j, l);
                        auto direct = D_dir(u, All, All);
                        cg::einsum("cd <- abd ; abc", &direct, T_same, L_ijk);
                        DLPNOCCSDT::accumulate_lambda3(R_iajbkc[sss][same], v_cube, get_S_tno(same), i, j, l);
                    }
                    cg::permute("lda <- lad", 0.0, &D_lida, -1.0, D_same);
                    density[sb].direct_ring(2, D_same, density[sb]);
                    density[sb].exchange_ring(2, D_lida, density[sb]);
                    // Direct and exchange have opposite spin order.
                    density[s].direct_ring(2, D_dir, density[sb]);
                    density[sb].exchange_ring(2, D_exch, density[s]);
                }
                // Two holes. For p=2 the reversed same-spin pair cancels the minus sign of P(i/jk).
                for (int p = 0; p < 3; ++p) {
                    const bool ss_pair = mixed && p == 2;
                    Tensor<double, 2> D_lm("D_lm", nlmo_ijk, nlmo_ijk);
                    D_lm.zero();
                    const auto& chi = mixed && p < 2 ? chi_lmjk_mix[s][p] : chi_lmjk_ss[s][p];
                    for (int u = 0; u < nlmo_ijk; ++u) {
                        for (int v = 0; v < nlmo_ijk; ++v) {
                            const double val = (p == 1 ? -1.0 : 1.0) * chi(u, v);
                            const int a = ss_pair ? lmos_ijk[u] : occ[p];
                            const int b = ss_pair ? lmos_ijk[v] : lmos_ijk[u];
                            const int c = ss_pair ? k : lmos_ijk[v];
                            const int abc = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(a, b, c, naocc));
                            if (abc == -1 || !n_tno_ro_[abc]) continue;
                            const auto T_abc = transform_ro_t3_neighbor(spin, abc, get_S_tno(abc), ntno_ijk, a, b, c);
                            D_lm(u, v) = (p == 1 ? -1.0 : 1.0) * std::inner_product(
                                T_abc.data(), T_abc.data() + T_abc.size(), L_ijk.data(), 0.0);
                            DLPNOCCSDT::accumulate_lambda3(R_iajbkc[ts][abc], L_ijk, get_S_tno(abc), a, b, c, val, mixed);
                        }
                    }
                    const auto [pj, pk] = short_occ_pairs[p];
                    density[s].ladder(pj, pk, D_lm, density[mixed && p < 2 ? sb : s]);
                }
            }

            // Reverse the diagonal-PNO factorization of Eq. (101) and the hole term of Eq. (102).
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 2; ++t) {
                    const auto sp = static_cast<SpinCase>(s), tp = static_cast<SpinCase>(t);
                    for (int p = 0; p < 3; ++p) {
                        const int o = occ[p], oo = i_j_to_ij_[o][o];
                        if (t == 1 && o >= nbocc) continue;
                        auto& D = rho_dbck[s][t][p];
                        enforce_tno_cube_vvv(D, sp, sp, tp, ntno_ijk, nsomo);
                        density[s].rho_particle(p, D, density[t], density);
                        const auto D_oo = DLPNOCCSDT::transform_3d_tno(D, get_S_pno(oo)->transpose(), ntno_ijk, n_pno_[oo]);
#ifdef _OPENMP
                        {
                            omp_lock_t* lock = ro_triples_striped_locks().for_ptr(&D_dbck_cont[s][t][o]);
                            omp_set_lock(lock);
                            D_dbck_cont[s][t][o] += D_oo;
                            omp_unset_lock(lock);
                        }
#else
                        D_dbck_cont[s][t][o] += D_oo;
#endif
                    }
                    for (const auto& [p, q] : ordered_pairs) {
                        const int oj = occ[p], ok = occ[q];
                        if ((s == t && (p > q || oj == ok)) || (s == 1 && oj >= nbocc) || (t == 1 && ok >= nbocc)) continue;
                        auto& D = rho_ljck[s][t][pair_id[p][q]];
                        if (s == t) D -= rho_ljck[s][t][pair_id[q][p]];
                        enforce_tno_mat_ov(D, lmos_ijk, sp, tp, nbocc, ntno_ijk, nsomo);
                        density[s].rho_hole(p, q, D, density[t], density);
                        for (int u = 0; u < nlmo_ijk; ++u) {
                            const int m = lmos_ijk[u];
                            for (int sm = 0; sm < 2; ++sm) {
                                if (sm == 1 && m >= nbocc) continue;
                                const bool same = sm == s && s == t;
                                const int majority = s == t ? s : sm;
                                const auto spin = same ? (s == 0 ? TripleSpinCase::AAA : TripleSpinCase::BBB)
                                                       : (majority == 0 ? TripleSpinCase::AAB : TripleSpinCase::BBA);
                                const int ts = static_cast<int>(spin);
                                const int a = sm != s && s == t ? oj : m;
                                const int b = sm == s ? oj : ok;
                                const int c = sm == s ? ok : (s == t ? m : oj);
                                const int abc = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(a, b, c, naocc));
                                if (abc == -1 || !n_tno_ro_[abc]) continue;
                                auto K = K_ldme[s][sm](All, All, u, All);
                                if (sm == s)
                                    cg::einsum("edc <- lde ; lc", &work_cube, K, D);
                                else if (s == t)
                                    cg::einsum("dce <- lde ; lc", &work_cube, K, D);
                                else
                                    cg::einsum("ecd <- lde ; lc", &work_cube, K, D);
                                DLPNOCCSDT::accumulate_lambda3(R_iajbkc[ts][abc], work_cube, get_S_tno(abc), a, b, c, 1.0, !same);
                            }
                        }
                    }
                }
            }
            gamma_Q_tot.zero();
            for (int s = 0; s < 2; ++s) {
                auto& D = density[s];
                const auto spin = static_cast<SpinCase>(s);
                enforce_tno_mat_vv(D.dFad, spin, spin, ntno_ijk, nsomo);
                enforce_tno_mat_ov(D.dFld, lmos_ijk, spin, spin, nbocc, ntno_ijk, nsomo);
                enforce_tno_df_qvv(D.dQvv, spin, ntno_ijk, nsomo);
                for (int p = 0; p < 3; ++p) {
                    enforce_tno_vec_o(D.dFli[p], lmos_ijk, spin, nbocc);
                    enforce_tno_df_qo(D.dQio[p], lmos_ijk, spin, nbocc);
                    enforce_tno_df_qv(D.dQiv[p], spin, ntno_ijk, nsomo);
                }
                D.singles(T_n_ijk_spin_[s][ijk], q_vv_s[s], {&q_io_s[s][0], &q_io_s[s][1], &q_io_s[s][2]},
                          dT_n_ijk_[s][ijk], gamma_Q_tot);
            }
            // Transpose the SOMO masks before the TNO <- PNO transformations.
            auto dt = std::make_shared<Matrix>(ntno_ijk, 1);
            auto dT = std::make_shared<Matrix>(ntno_ijk, ntno_ijk);
            for (int s = 0; s < 2; ++s) {
                auto& dT_n = dT_n_ijk_[s][ijk];
                const auto sigma = static_cast<SpinCase>(s);
                cg::einsum("ld <- Qld ; Q", 1.0, &dT_n, 1.0, q_ov_s[s], gamma_Q_tot);
                enforce_tno_mat_ov(dT_n, lmos_ijk, sigma, sigma, nbocc, ntno_ijk, nsomo);
                for (int l = 0; l < nlmo_ijk; ++l) {
                    const int u = lmos_ijk[l];
                    if (s == 1 && u >= nbocc) continue;
                    ::memcpy(dt->get_pointer(), &dT_n(l, 0), ntno_ijk * sizeof(double));
                    const auto z = linalg::doublet(get_S_pno(i_j_to_ij_[u][u]), dt, true, false);
#ifdef _OPENMP
                    {
                        omp_lock_t* lock = ro_triples_striped_locks().for_ptr(Z_ia_[s][u].get());
                        omp_set_lock(lock);
                        Z_ia_[s][u]->add(z);
                        omp_unset_lock(lock);
                    }
#else
                    Z_ia_[s][u]->add(z);
#endif
                    for (int m = 0; m < nlmo_ijk; ++m) {
                        const int v = lmos_ijk[m], lm = i_j_to_ij_[u][v];
                        if (lm == -1) continue;
                        const auto S = get_S_pno(lm);
                        for (int t = 0; t < 2; ++t) {
                            if (t == 1 && v >= nbocc) continue;
                            const int ds = static_cast<int>(to_double_spin(sigma, static_cast<SpinCase>(t)));
                            ::memcpy(dT->get_pointer(), &density[s].dT[t](l, m, 0, 0),
                                     static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                            for (int a = ntno_alpha; a < ntno_ijk; ++a) {
                                if (s == 0) dT->zero_row(0, a);
                                if (t == 0) dT->zero_column(0, a);
                            }
                            const auto Z = linalg::triplet(S, dT, S, true, s > t, false);
                            const int target_idx = s > t ? ij_to_ji_[lm] : lm;
#ifdef _OPENMP
                            {
                                omp_lock_t* lock = ro_triples_striped_locks().for_ptr(Z_iajb_[ds][target_idx].get());
                                omp_set_lock(lock);
                                Z_iajb_[ds][target_idx]->add(Z);
                                omp_unset_lock(lock);
                            }
#else
                            Z_iajb_[ds][target_idx]->add(Z);
#endif
                        }
                    }
                }
            }
            if (disk_ints_ro_) {
                q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
                q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
            }
            continue;
        }
        Tensor<double, 3> T_ol_buf("RO T_ol_buf", nlmo_ijk, ntno_ijk, ntno_ijk);
        // --- Template 1: Same-spin AAA (ts=0, s=0) and BBB (ts=3, s=1) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAA, TripleSpinCase::BBB}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAA) ? 0 : 1;
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const auto& T3_ijk = T_iajbkc_clone_spin_[ts][ijk];
            TensorView<double, 3> R_view(R_iajbkc[ts][ijk]->get_pointer(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});

            // (1) W3 = P(a/bc) P(k/ij) t_{ij}^{ad} rho_{dk}^{bc} - P(i/jk) P(c/ab) t_{il}^{ab} rho_{ljck}
            //     P(k/ij): (i,j;k) [+1], (k,j;i) [-1], (i,k;j) [-1]
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_k_ij[idx][0], p1 = p_k_ij[idx][1], p2 = p_k_ij[idx][2];
                const double sgn = (idx == 0) ? 1.0 : -1.0;
                TensorView<double, 2> T_p0p1 = T_lm_spin[s][s](occ_pos[p0], occ_pos[p1], All, All);
                cg::einsum("abc <- ad ; dbc", &work_cube, T_p0p1, rho_dbck[s][s][p2]);
                // P(a/bc): +abc - bac - cba
                cg::permute("abc <- abc", 1.0, &R_view,  sgn, work_cube);
                cg::permute("abc <- bac", 1.0, &R_view, -sgn, work_cube);
                cg::permute("abc <- cba", 1.0, &R_view, -sgn, work_cube);
            }

            //     P(i/jk): (i;j,k) [+1], (j;i,k) [-1], (k;j,i) [-1]
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_i_jk[idx][0], p1 = p_i_jk[idx][1], p2 = p_i_jk[idx][2];
                const double sgn = (idx == 0) ? -1.0 : 1.0;  // leading minus sign on W2!
                const int p0_pos = occ_pos[p0];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    ::memcpy(&T_ol_buf(l_ijk, 0, 0), &T_lm_spin[s][s](p0_pos, l_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                cg::einsum("abc <- lab ; lc", &work_cube, T_ol_buf, rho_ljck[s][s][pair_id[p1][p2]]);
                // P(c/ab): +abc - cba - acb
                cg::permute("abc <- abc", 1.0, &R_view,  sgn, work_cube);
                cg::permute("abc <- cba", 1.0, &R_view, -sgn, work_cube);
                cg::permute("abc <- acb", 1.0, &R_view, -sgn, work_cube);
            }

            // (2) V3 (1-body chi_ad, chi_li; 2-body chi_bcde, chi_lmjk, chi_ladi):
            //     Exact mirror of closed-shell triples.cc:3550-3610!
            cg::einsum("abc <- ad ; dbc", &work_cube, chi_ad[s], T3_ijk);
            cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
            cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);
            cg::permute("abc <- cba", 1.0, &R_view, -1.0, work_cube);

            cg::einsum("abc <- bcde ; ade", &work_cube, chi_bcde_ss[s], T3_ijk);
            cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
            cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);
            cg::permute("abc <- cba", 1.0, &R_view, -1.0, work_cube);

            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_i_jk[idx][0], p1 = p_i_jk[idx][1], p2 = p_i_jk[idx][2];
                const double sgn = (idx == 0) ? 1.0 : -1.0;
                const int o1 = occ[p1], o2 = occ[p2];
                v_cube.zero();

                // - chi_li[s][p0](l) t_{l, o1, o2}^{abc} and ring chi_ladi * t_{l, o1, o2}^{dbc}
                work_cube.zero();
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (!(s == 1 && l >= nbocc)) {
                        const int ljk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(l, o1, o2, naocc));
                        if (ljk != -1 && n_tno_ro_[ljk] > 0) {
                            Tensor<double, 3> T_ljk =
                                transform_ro_t3_neighbor(spin, ljk, get_S_tno(ljk), ntno_ijk, l, o1, o2);
                            cg::permute("abc <- abc", 1.0, &v_cube, -chi_li[s][p0](l_ijk), T_ljk);
                            TensorView<double, 2> chi_sl = chi_ladi_ss[s][p0](l_ijk, All, All);
                            cg::einsum("abc <- ad ; dbc", 1.0, &work_cube, 1.0, chi_sl, T_ljk);
                        }
                    }
                    // Opposite-spin ring term: + chi_ladi_dir[sb][s][p0](l, a, d) t_{o1, o2, l}^{b, c, d; ssb}
                    if (!(sb == 1 && l >= nbocc)) {
                        const int jkl = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                     triplet_key(o1, o2, l, naocc));
                        if (jkl != -1 && n_tno_ro_[jkl] > 0) {
                            Tensor<double, 3> T_jkl =
                                transform_ro_t3_neighbor(spin_ssb, jkl, get_S_tno(jkl), ntno_ijk, o1, o2, l);
                            TensorView<double, 2> chi_sl = chi_ladi_dir[sb][s][p0](l_ijk, All, All);
                            cg::einsum("abc <- ad ; bcd", 1.0, &work_cube, 1.0, chi_sl, T_jkl);
                        }
                    }
                }
                // Apply P(a/bc) to ring work_cube
                cg::permute("abc <- abc", 1.0, &v_cube,  1.0, work_cube);
                cg::permute("abc <- bac", 1.0, &v_cube, -1.0, work_cube);
                cg::permute("abc <- cba", 1.0, &v_cube, -1.0, work_cube);

                // + chi_lmjk_ss[s](l, m) t_{o0, l, m}^{abc} (note: for p1>p2, swap sign!)
                const int short_idx = (p0 == 0) ? 0 : (p0 == 1) ? 1 : 2;
                const double lmjk_sgn = (p1 < p2) ? 1.0 : -1.0;
                const auto& chi_jk_mat = chi_lmjk_ss[s][short_idx];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (s == 1 && l >= nbocc) continue;
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        if (s == 1 && m >= nbocc) continue;
                        const int olm = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(occ[p0], l, m, naocc));
                        if (olm == -1 || n_tno_ro_[olm] == 0) continue;
                        const double val = lmjk_sgn * chi_jk_mat(l_ijk, m_ijk);
                        if (std::fabs(val) < 1.0e-15) continue;
                        Tensor<double, 3> T_olm =
                            transform_ro_t3_neighbor(spin, olm, get_S_tno(olm), ntno_ijk, occ[p0], l, m);
                        cg::permute("abc <- abc", 1.0, &v_cube, val, T_olm);
                    }
                }

                cg::permute("abc <- abc", 1.0, &R_view, sgn, v_cube);
            }

            antisymmetrize_ro_t3(R_iajbkc[ts][ijk], spin);
            triples_spin_enforcer(R_iajbkc[ts][ijk], spin, i, j, k);
        }

        // --- Template 2: Mixed-spin AAB (ts=1, s=0, sb=1) and BBA (ts=2, s=1, sb=0) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAB, TripleSpinCase::BBA}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAB) ? 0 : 1;
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            const auto& T3_ijk = T_iajbkc_clone_spin_[ts][ijk];
            TensorView<double, 3> R_view(R_iajbkc[ts][ijk]->get_pointer(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});

            // (1) W3: rho_dbck terms (3 spin channels, verified against spin-orbital oracle)
            //   (a) + P(ab) t_{ij}^{ad,ss} rho_dbck[s][sb][k](d, b, c)
            {
                TensorView<double, 2> T_ij = T_lm_spin[s][s](occ_pos[0], occ_pos[1], All, All);
                cg::einsum("abc <- ad ; dbc", &work_cube, T_ij, rho_dbck[s][sb][2]);
                cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
                cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);
            }
            //   (b) + P(ij) P(ab) t_{ik}^{ad,ssb} rho_dbck[sb][s][j](d, c, b)
            //   (c) + P(ij)       t_{ik}^{dc,ssb} rho_dbck[s][s][j](d, a, b)
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                const double sgn_ij = (p == 0) ? 1.0 : -1.0;
                TensorView<double, 2> T_pk = T_lm_spin[s][sb](occ_pos[p], occ_pos[2], All, All);

                cg::einsum("abc <- ad ; dcb", &work_cube, T_pk, rho_dbck[sb][s][q]);
                cg::permute("abc <- abc", 1.0, &R_view,  sgn_ij, work_cube);
                cg::permute("abc <- bac", 1.0, &R_view, -sgn_ij, work_cube);

                cg::einsum("abc <- dc ; dab", 1.0, &R_view, sgn_ij, T_pk, rho_dbck[s][s][q]);
            }

            // (2) W3: - rho_ljck terms (3 spin channels)
            //   (a) - P(ij)       t_{il}^{ab,ss}  rho_ljck[s][sb][j, k](l, c)
            //   (b) - P(ij) P(ab) t_{il}^{ac,ssb} rho_ljck[sb][s][k, j](l, b)
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                const double sgn_ij = (p == 0) ? -1.0 : 1.0;
                const int p_pos = occ_pos[p];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    ::memcpy(&T_ol_buf(l_ijk, 0, 0), &T_lm_spin[s][s](p_pos, l_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                cg::einsum("abc <- lab ; lc", 1.0, &R_view, sgn_ij, T_ol_buf, rho_ljck[s][sb][pair_id[q][2]]);

                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    ::memcpy(&T_ol_buf(l_ijk, 0, 0), &T_lm_spin[s][sb](p_pos, l_ijk, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                cg::einsum("abc <- lac ; lb", &work_cube, T_ol_buf, rho_ljck[sb][s][pair_id[2][q]]);
                cg::permute("abc <- abc", 1.0, &R_view,  sgn_ij, work_cube);
                cg::permute("abc <- bac", 1.0, &R_view, -sgn_ij, work_cube);
            }
            //   (c) - P(ab) t_{lk}^{ac,ssb} rho_ljck[s][s][i, j](l, b)
            {
                const int k_pos = occ_pos[2];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    ::memcpy(&T_ol_buf(l_ijk, 0, 0), &T_lm_spin[s][sb](l_ijk, k_pos, 0, 0),
                             static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                cg::einsum("abc <- lac ; lb", &work_cube, T_ol_buf, rho_ljck[s][s][pair_id[0][1]]);
                cg::permute("abc <- abc", 1.0, &R_view, -1.0, work_cube);
                cg::permute("abc <- bac", 1.0, &R_view,  1.0, work_cube);
            }

            // (3) V3: 1-body chi_ad and 2-body chi_bcde
            cg::einsum("abc <- ad ; dbc", &work_cube, chi_ad[s], T3_ijk);
            cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
            cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);
            cg::einsum("abc <- cd ; abd", 1.0, &R_view, 1.0, chi_ad[sb], T3_ijk);

            cg::einsum("abc <- abde ; dec", 1.0, &R_view, 1.0, chi_bcde_ss[s], T3_ijk);
            if (s == 0) {
                cg::einsum("abc <- bcde ; ade", &work_cube, chi_bcde_ab, T3_ijk);
            } else {
                // For BBA, chi_bcde_m(b_b, c_a, d_b, e_a) = chi_bcde_ab(c_a, b_b, e_a, d_b)
                cg::einsum("abc <- cbed ; ade", &work_cube, chi_bcde_ab, T3_ijk);
            }
            cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
            cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);

            // (4) V3: 1-body chi_li and 2-body ring chi_ladi / chi_lida
            //   (4a) Replace i or j (P(ij)):
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                const double sgn_ij = (p == 0) ? 1.0 : -1.0;
                const int oq = occ[q];
                v_cube.zero();
                work_cube.zero();
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (!(s == 1 && l >= nbocc)) {
                        const int lqk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(l, oq, k, naocc));
                        if (lqk != -1 && n_tno_ro_[lqk] > 0) {
                            Tensor<double, 3> T_lqk =
                                transform_ro_t3_neighbor(spin, lqk, get_S_tno(lqk), ntno_ijk, l, oq, k);
                            // - chi_li[s][p](l) t_{l q k}^{abc}
                            cg::permute("abc <- abc", 1.0, &v_cube, -chi_li[s][p](l_ijk), T_lqk);
                            // + P(ab) chi_ladi_ss[s][p](l, a, d) t_{l q k}^{dbc}
                            TensorView<double, 2> chi_ss_sl = chi_ladi_ss[s][p](l_ijk, All, All);
                            cg::einsum("abc <- ad ; dbc", 1.0, &work_cube, 1.0, chi_ss_sl, T_lqk);
                            // - chi_lida_exch[s][sb][p](l, d, c) t_{l q k}^{abd}
                            TensorView<double, 2> chi_ex_sl = chi_lida_exch[s][sb][p](l_ijk, All, All);
                            cg::einsum("abc <- dc ; abd", 1.0, &v_cube, -1.0, chi_ex_sl, T_lqk);
                        }
                    }
                    // + P(ab) chi_ladi_dir[sb][s][p](l, a, d) t_{l k q}^{d c b; sbsbs}
                    if (!(sb == 1 && l >= nbocc)) {
                        const int lkq = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                     triplet_key(l, k, oq, naocc));
                        if (lkq != -1 && n_tno_ro_[lkq] > 0) {
                            Tensor<double, 3> T_lkq =
                                transform_ro_t3_neighbor(spin_sbsbs, lkq, get_S_tno(lkq), ntno_ijk, l, k, oq);
                            TensorView<double, 2> chi_dir_sl = chi_ladi_dir[sb][s][p](l_ijk, All, All);
                            cg::einsum("abc <- ad ; dcb", 1.0, &work_cube, 1.0, chi_dir_sl, T_lkq);
                        }
                    }
                }
                cg::permute("abc <- abc", 1.0, &v_cube,  1.0, work_cube);
                cg::permute("abc <- bac", 1.0, &v_cube, -1.0, work_cube);
                cg::permute("abc <- abc", 1.0, &R_view, sgn_ij, v_cube);
            }

            //   (4b) Replace k:
            work_cube.zero();
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmos_ijk[l_ijk];
                if (!(sb == 1 && l >= nbocc)) {
                    const int ijl = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(i, j, l, naocc));
                    if (ijl != -1 && n_tno_ro_[ijl] > 0) {
                        Tensor<double, 3> T_ijl =
                            transform_ro_t3_neighbor(spin, ijl, get_S_tno(ijl), ntno_ijk, i, j, l);
                        // - chi_li[sb][2](l) t_{ijl}^{abc}
                        cg::permute("abc <- abc", 1.0, &R_view, -chi_li[sb][2](l_ijk), T_ijl);
                        // + chi_ladi_ss[sb][2](l, c, d) t_{ijl}^{abd}
                        TensorView<double, 2> chi_ss_sl = chi_ladi_ss[sb][2](l_ijk, All, All);
                        cg::einsum("abc <- cd ; abd", 1.0, &R_view, 1.0, chi_ss_sl, T_ijl);
                        // - P(ab) chi_lida_exch[sb][s][2](l, d, a) t_{ijl}^{dbc}
                        TensorView<double, 2> chi_ex_sl = chi_lida_exch[sb][s][2](l_ijk, All, All);
                        cg::einsum("abc <- da ; dbc", 1.0, &work_cube, -1.0, chi_ex_sl, T_ijl);
                    }
                }
                // + chi_ladi_dir[s][sb][2](l, c, d) t_{ijl}^{abd; sss}
                if (!(s == 1 && l >= nbocc)) {
                    const int ijl = domain_index(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                 triplet_key(i, j, l, naocc));
                    if (ijl != -1 && n_tno_ro_[ijl] > 0) {
                        Tensor<double, 3> T_ijl =
                            transform_ro_t3_neighbor(spin_sss, ijl, get_S_tno(ijl), ntno_ijk, i, j, l);
                        TensorView<double, 2> chi_dir_sl = chi_ladi_dir[s][sb][2](l_ijk, All, All);
                        cg::einsum("abc <- cd ; abd", 1.0, &R_view, 1.0, chi_dir_sl, T_ijl);
                    }
                }
            }
            cg::permute("abc <- abc", 1.0, &R_view,  1.0, work_cube);
            cg::permute("abc <- bac", 1.0, &R_view, -1.0, work_cube);

            // (5) V3: 2-body chi_lmjk
            //   (5a) Same-spin (i, j) pair: + chi_lmjk_ss[s][2](l, m) t_{lmk}^{abc}
            {
                const auto& chi_ij_mat = chi_lmjk_ss[s][2];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (s == 1 && l >= nbocc) continue;
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        if (s == 1 && m >= nbocc) continue;
                        const int lmk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(l, m, k, naocc));
                        if (lmk == -1 || n_tno_ro_[lmk] == 0) continue;
                        const double val = chi_ij_mat(l_ijk, m_ijk);
                        if (std::fabs(val) < 1.0e-15) continue;
                        Tensor<double, 3> T_lmk =
                            transform_ro_t3_neighbor(spin, lmk, get_S_tno(lmk), ntno_ijk, l, m, k);
                        cg::permute("abc <- abc", 1.0, &R_view, val, T_lmk);
                    }
                }
            }
            //   (5b) Mixed-spin (j, k) and (i, k) pairs: + P(ij) chi_lmjk_mix[s][p](l, m) t_{occ[p], l, m}^{abc}
            for (int p = 0; p < 2; ++p) {
                const double sgn_ij = (p == 0) ? 1.0 : -1.0;
                const auto& chi_qk_mat = chi_lmjk_mix[s][p];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (s == 1 && l >= nbocc) continue;
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        if (sb == 1 && m >= nbocc) continue;
                        const int plm = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(occ[p], l, m, naocc));
                        if (plm == -1 || n_tno_ro_[plm] == 0) continue;
                        const double val = sgn_ij * chi_qk_mat(l_ijk, m_ijk);
                        if (std::fabs(val) < 1.0e-15) continue;
                        Tensor<double, 3> T_plm =
                            transform_ro_t3_neighbor(spin, plm, get_S_tno(plm), ntno_ijk, occ[p], l, m);
                        cg::permute("abc <- abc", 1.0, &R_view, val, T_plm);
                    }
                }
            }

            antisymmetrize_ro_t3(R_iajbkc[ts][ijk], spin);
            triples_spin_enforcer(R_iajbkc[ts][ijk], spin, i, j, k);
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
    }
    if (lambda_iajbkc) ro_ccsdt_rho_dbck_contribution(D_dbck_cont, &R_iajbkc);
}

void RO_DLPNOCCSDT::project_triples_amplitudes() {
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const int nbocc = nbeta_ - nfrzc(), nsomo = nalpha_ - nbeta_;
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const int ntno_ijk = n_tno_ro_[ijk];
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        if (ntno_ijk == 0) continue;

        for (int s = 0; s < 2; ++s) {
            T_n_ijk_spin_[s][ijk] = Tensor<double, 2>("RO T_n_ijk", nlmo_ijk, ntno_ijk);
            T_n_ijk_spin_[s][ijk].zero();
        }

        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
            const int ll = i_j_to_ij_[l][l];
            auto S_ijk_ll = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], lmopair_to_paos_[ll]);
            S_ijk_ll = linalg::triplet(X_tno_ro_[ijk], S_ijk_ll, X_pno_[ll], true, false, false);

            for (const SpinCase sigma : kSpins) {
                const int s = static_cast<int>(sigma);
                if (sigma == SpinCase::Beta && l >= nbocc) continue;
                auto T_l_temp = linalg::doublet(S_ijk_ll, T_ia_spin_[s][l]);
                for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                    if (sigma == SpinCase::Alpha && a_ijk >= ntno_ijk - nsomo) continue;
                    T_n_ijk_spin_[s][ijk](l_ijk, a_ijk) = (*T_l_temp)(a_ijk, 0);
                }
            }
        }

        // Sync Einsums T3 clones
        for (int ts = 0; ts < 4; ++ts) {
            if (!active_ijk_spin_[ts][ijk]) continue;
            T_iajbkc_clone_spin_[ts][ijk] = Tensor<double, 3>("RO T3_clone", ntno_ijk, ntno_ijk, ntno_ijk);
            ::memcpy(T_iajbkc_clone_spin_[ts][ijk].data(), T_iajbkc_spin_[ts][ijk]->get_pointer(),
                     static_cast<size_t>(ntno_ijk) * ntno_ijk * ntno_ijk * sizeof(double));
        }
    }
}

// Use the same right iterate and denominators for all three left equations.
// Lambda3 is stored as the dual of each unique occupied triplet, so its
// multiplicity is already absorbed in the unknown and its residual.
void RO_DLPNOCCSDT::initialize_lambda3(std::vector<SharedMatrix>& amplitudes, std::vector<SharedMatrix>& residuals) {
    project_triples_amplitudes();
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    size_t words = 0;
    for (auto& block : dT_n_ijk_) block.resize(ntriplets);
    for (int ts = 0; ts < 4; ++ts) {
        lambda_iajbkc_[ts].assign(ntriplets, nullptr);
        Z_iajbkc_[ts].assign(ntriplets, nullptr);
        for (int ijk = 0; ijk < ntriplets; ++ijk) {
            const int n = n_tno_ro_[ijk];
            if (!active_ijk_spin_[ts][ijk] || !n) continue;
            words += static_cast<size_t>(n) * n * n;
            lambda_iajbkc_[ts][ijk] = std::make_shared<Matrix>(n, n * n);
            Z_iajbkc_[ts][ijk] = std::make_shared<Matrix>(n, n * n);
            amplitudes.push_back(lambda_iajbkc_[ts][ijk]);
            residuals.push_back(Z_iajbkc_[ts][ijk]);
        }
    }
    const int naocc = nalpha_ - nfrzc();
    for (auto& row : rho_dbck_cont_lambda_ro_) {
        for (auto& block : row) {
            block.resize(naocc);
#pragma omp parallel for
            for (int k = 0; k < naocc; ++k) {
                const int n = n_pno_[i_j_to_ij_[k][k]];
                block[k] = Tensor<double, 3>("RO rho_dbck_cont_lambda", n, n, n);
                block[k].zero();
            }
        }
    }
    ro_ccsdt_rho_dbck_contribution(rho_dbck_cont_lambda_ro_, nullptr);
    outfile->Printf("    Lambda3 + residual (on-disk DIIS, excludes scratch): %9.5f [GB]\n",
                    2.0e-9 * sizeof(double) * words);
}

double RO_DLPNOCCSDT::update_lambda3(double step) {
    double max_rms = 0.0;
    const std::array F = {F_lmo_a_, F_lmo_b_};
    const int nsomo = nalpha_ - nbeta_;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : max_rms)
    for (int ijk = 0; ijk < ijk_to_i_j_k_ro_.size(); ++ijk) {
        const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int n = n_tno_ro_[ijk];
        for (const auto spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            const auto& Z = Z_iajbkc_[ts][ijk];
            if (!Z) continue;
            const auto spins = get_spin_triple(spin);
            const int s = static_cast<int>(spins[0]), t = static_cast<int>(spins[1]), u = static_cast<int>(spins[2]);
            const double Fijk = F[s]->get(i, i) + F[t]->get(j, j) + F[u]->get(k, k);
            if (!step) {
                const double rms = Z->rms();
                max_rms = std::isfinite(rms) ? std::max(max_rms, rms) : std::numeric_limits<double>::infinity();
                continue;
            }
            for (int a = 0; a < n - (s ? 0 : nsomo); ++a)
                for (int b = 0; b < n - (t ? 0 : nsomo); ++b)
                    for (int c = 0; c < n - (u ? 0 : nsomo); ++c) {
                        const double D = F_tno_spin_[s][ijk]->get(a, a) + F_tno_spin_[t][ijk]->get(b, b) +
                                         F_tno_spin_[u][ijk]->get(c, c) - Fijk;
                        if (std::abs(D) > 1.e-14) (*lambda_iajbkc_[ts][ijk])(a, b * n + c) -= step * Z->get(a, b * n + c) / D;
                    }
        }
    }
    return max_rms;
}

void RO_DLPNOCCSDT::ro_lccsdt_iterations() {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();

    constexpr std::array<DoubleSpinCase, 3> double_spins = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};

    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    // Bare f_{ia}^sigma in diagonal PNO spaces for the ROHF correlation energy (non-Brillouin)
    std::array<std::vector<SharedMatrix>, 2> Fia_energy_spin;
    for (const SpinCase sigma : kSpins) {
        Fia_energy_spin[static_cast<int>(sigma)].resize(naocc);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            auto Fia_pao = submatrix_rows_and_cols(*F_lmo_pao_spin[s], std::vector<int>(1, i), lmopair_to_paos_[ii]);
            Fia_energy_spin[s][i] = linalg::doublet(Fia_pao, X_pno_[ii]);
            matrix_spin_enforcer_qv(Fia_energy_spin[s][i], sigma);
            if (sigma == SpinCase::Beta && i >= nbocc) Fia_energy_spin[s][i]->zero();
        }
    }

    // Allocate residuals and thread buffers
    std::array<std::vector<SharedMatrix>, 2> R_ia_spin;
    std::array<std::vector<SharedMatrix>, 3> R_iajb_spin;
    std::array<std::vector<SharedMatrix>, 3> Rn_iajb_spin;
    std::array<std::vector<SharedMatrix>, 4> R_iajbkc_spin;

    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
        R_ia_spin[s].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            R_ia_spin[s][i] = std::make_shared<Matrix>(n_pno_[i_j_to_ij_[i][i]], 1);
        }
    }
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
        R_iajb_spin[ds].resize(n_lmo_pairs);
        Rn_iajb_spin[ds].resize(n_lmo_pairs);
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_spin[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            Rn_iajb_spin[ds][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        }
    }

    size_t n_active_t3 = 0;
    for (const TripleSpinCase spin : kTripleSpins) {
        const int ts = static_cast<int>(spin);
        R_iajbkc_spin[ts].assign(n_lmo_triplets, nullptr);
        T_iajbkc_clone_spin_[ts].resize(n_lmo_triplets);
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
            const int ntno = n_tno_ro_[ijk];
            R_iajbkc_spin[ts][ijk] = std::make_shared<Matrix>(ntno, ntno * ntno);
            if (!T_iajbkc_spin_[ts][ijk]) {
                T_iajbkc_spin_[ts][ijk] = std::make_shared<Matrix>(ro_t_amplitude_name(spin, ijk), ntno, ntno * ntno);
            }
            ++n_active_t3;
        }
    }

    std::array<std::vector<std::vector<SharedMatrix>>, 2> R_ia_buffer;
    std::array<std::vector<std::vector<SharedMatrix>>, 3> R_iajb_buffer;
    for (int s = 0; s < 2; ++s) {
        R_ia_buffer[s].resize(nthread_ro_);
        for (int t = 0; t < nthread_ro_; ++t) {
            R_ia_buffer[s][t].resize(naocc);
            for (int i = 0; i < naocc; ++i) R_ia_buffer[s][t][i] = std::make_shared<Matrix>(n_pno_[i_j_to_ij_[i][i]], 1);
        }
    }
    for (int ds = 0; ds < 3; ++ds) {
        R_iajb_buffer[ds].resize(nthread_ro_);
        for (int t = 0; t < nthread_ro_; ++t) {
            R_iajb_buffer[ds][t].resize(n_lmo_pairs);
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                R_iajb_buffer[ds][t][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
            }
        }
    }

    for (int s = 0; s < 2; ++s) T_n_ijk_spin_[s].resize(n_lmo_triplets);

    outfile->Printf("\n  ==> Restricted Open-Shell Local CCSDT <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                          Corr. Energy    Delta E     RMS R1     RMS R2     RMS R3     Time (s)\n");

    int iteration = 1;
    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    const int n_microiterations = options_.get_int("DLPNO_TRIPLES_MICROITERATIONS");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    double r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0;
    bool e_converged = false, r_converged = false;

    // Project initial same-spin T2 and all active T3 onto exact fermionic antisymmetry subspaces.
    for (const DoubleSpinCase ds_enum : {DoubleSpinCase::AA, DoubleSpinCase::BB}) {
        const int ds = static_cast<int>(ds_enum);
        antisymmetrize_same_spin_doubles(T_iajb_spin_[ds]);
        double_spin_enforcer(T_iajb_spin_[ds], ds_enum);
    }
    for (const TripleSpinCase spin : kTripleSpins) {
        const int ts = static_cast<int>(spin);
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
            const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
            antisymmetrize_ro_t3(T_iajbkc_spin_[ts][ijk], spin);
            triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
        }
    }

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "RO-LCCSDT DIIS", DIISManager::RemovalPolicy::LargestError,
                     DIISManager::StoragePolicy::InCore);

    std::array<std::vector<double>, 2> R_ia_rms = {std::vector<double>(naocc, 1.0), std::vector<double>(naocc, 1.0)};
    std::array<std::vector<double>, 3> R_iajb_rms = {std::vector<double>(n_lmo_pairs, 1.0),
                                                     std::vector<double>(n_lmo_pairs, 1.0),
                                                     std::vector<double>(n_lmo_pairs, 1.0)};
    std::array<std::vector<double>, 4> R_iajbkc_rms = {
        std::vector<double>(n_lmo_triplets, 1.0), std::vector<double>(n_lmo_triplets, 1.0),
        std::vector<double>(n_lmo_triplets, 1.0), std::vector<double>(n_lmo_triplets, 1.0)};

    while (!(e_converged && r_converged)) {
        const std::time_t time_start = std::time(nullptr);

        for (int miter = 0; miter < n_microiterations; ++miter) {
            // Project T1 into pair domains and triplet domains
            form_projected_singles();

            project_triples_amplitudes();

            // Update spin-resolved T1-dressed CCSD pair intermediates
            t1_ints_spin();
            t1_fock_spin(F_lmo_pao_spin);

            // (1) Triples residual and Jacobi update (on miter == 0)
            timer_on("RO-DLPNO-CCSDT : R_iajbkc");
            if (miter == 0) {
                ro_ccsdt_compute_R_iajbkc(R_iajbkc_spin);

                r_curr3 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr3)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    const int ijk = sorted_triplets_ro_[ijk_sorted];
                    const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                    const int ntno = n_tno_ro_[ijk];
                    if (ntno == 0) continue;
                    const int ntno_alpha = ntno - nsomo;

                    for (const TripleSpinCase spin : kTripleSpins) {
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        const auto spins = get_spin_triple(spin);
                        const int s0 = static_cast<int>(spins[0]);
                        const int s1 = static_cast<int>(spins[1]);
                        const int s2 = static_cast<int>(spins[2]);
                        const double rms = R_iajbkc_spin[ts][ijk]->rms();
                        const double alpha = (std::fabs(rms) > std::fabs(R_iajbkc_rms[ts][ijk])) ? damping_ratio_ro_ : 0.0;
                        const double F_ijk = F_lmo_spin[s0]->get(i, i) + F_lmo_spin[s1]->get(j, j) + F_lmo_spin[s2]->get(k, k);
                        const auto& Fa = F_tno_spin_[s0][ijk];
                        const auto& Fb = F_tno_spin_[s1][ijk];
                        const auto& Fc = F_tno_spin_[s2][ijk];
                        const int a_end = (spins[0] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int b_end = (spins[1] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int c_end = (spins[2] == SpinCase::Alpha) ? ntno_alpha : ntno;

                        for (int a = 0; a < a_end; ++a) {
                            const double f_a = Fa->get(a, a);
                            for (int b = 0; b < b_end; ++b) {
                                const double f_ab = f_a + Fb->get(b, b);
                                for (int c = 0; c < c_end; ++c) {
                                    const double denom = f_ab + Fc->get(c, c) - F_ijk;
                                    if (std::fabs(denom) > 1.0e-14) {
                                        (*T_iajbkc_spin_[ts][ijk])(a, b * ntno + c) -=
                                            (1.0 - alpha) * (*R_iajbkc_spin[ts][ijk])(a, b * ntno + c) / denom;
                                    }
                                }
                            }
                        }
                        triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
                        ::memcpy(T_iajbkc_clone_spin_[ts][ijk].data(), T_iajbkc_spin_[ts][ijk]->get_pointer(),
                                 static_cast<size_t>(ntno) * ntno * ntno * sizeof(double));
                        R_iajbkc_rms[ts][ijk] = rms;
                        r_curr3 += rms * rms;
                    }
                }
                r_curr3 = (n_active_t3 > 0) ? std::sqrt(r_curr3 / n_active_t3) : 0.0;
            }
            timer_off("RO-DLPNO-CCSDT : R_iajbkc");

            // (2) Doubles residual and Jacobi update (strong pairs only)
            timer_on("RO-DLPNO-CCSDT : R_iajb");
            ro_ccsdt_compute_R_iajb(R_iajb_spin, Rn_iajb_spin, R_iajb_buffer);

            r_curr2 = 0.0;
            size_t n_strong_blocks = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr2, n_strong_blocks)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                const int alpha_virtual_end = n_pno_[ij] - nsomo;

                for (const DoubleSpinCase ds_enum : double_spins) {
                    const int ds = static_cast<int>(ds_enum);
                    const auto spin_pair = get_spin_pair(ds_enum);
                    const SpinCase sigma1 = spin_pair.first;
                    const SpinCase sigma2 = spin_pair.second;
                    const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);
                    if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                    if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

                    const double rms = R_iajb_spin[ds][ij]->rms();
                    const double alpha = (std::fabs(rms) > std::fabs(R_iajb_rms[ds][ij])) ? damping_ratio_ro_ : 0.0;
                    const int a_end = (sigma1 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];
                    const int b_end = (sigma2 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];

                    for (int a = 0; a < a_end; ++a) {
                        for (int b = 0; b < b_end; ++b) {
                            const double denom = (*F_pno_spin_[s1][ij])(a, a) + (*F_pno_spin_[s2][ij])(b, b) -
                                                 (*F_lmo_spin[s1])(i, i) - (*F_lmo_spin[s2])(j, j);
                            if (std::fabs(denom) > 1.0e-14) {
                                (*T_iajb_spin_[ds][ij])(a, b) -= (1.0 - alpha) * (*R_iajb_spin[ds][ij])(a, b) / denom;
                            }
                        }
                    }
                    R_iajb_rms[ds][ij] = rms;
                    r_curr2 += rms * rms;
                    ++n_strong_blocks;
                }
            }
            for (const DoubleSpinCase ds_enum : double_spins) {
                double_spin_enforcer(T_iajb_spin_[static_cast<int>(ds_enum)], ds_enum);
            }
            restore_srolmp2_weak_amplitudes();
            r_curr2 = (n_strong_blocks > 0) ? std::sqrt(r_curr2 / n_strong_blocks) : 0.0;
            timer_off("RO-DLPNO-CCSDT : R_iajb");

            // (3) Singles residual and Jacobi update
            timer_on("RO-DLPNO-CCSDT : R_ia");
            ro_ccsdt_compute_R_ia(R_ia_spin, R_ia_buffer);

            r_curr1 = 0.0;
            size_t n_singles_blocks = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr1, n_singles_blocks)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const int alpha_virtual_end = n_pno_[ii] - nsomo;
                for (const SpinCase sigma : kSpins) {
                    const int s = static_cast<int>(sigma);
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;

                    const double rms = R_ia_spin[s][i]->rms();
                    const double alpha = (std::fabs(rms) > std::fabs(R_ia_rms[s][i])) ? damping_ratio_ro_ : 0.0;
                    const int a_end = (sigma == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ii];
                    for (int a = 0; a < a_end; ++a) {
                        const double denom = (*F_pno_spin_[s][ii])(a, a) - (*F_lmo_spin[s])(i, i);
                        if (std::fabs(denom) > 1.0e-14) {
                            (*T_ia_spin_[s][i])(a, 0) -= (1.0 - alpha) * (*R_ia_spin[s][i])(a, 0) / denom;
                        }
                    }
                    R_ia_rms[s][i] = rms;
                    r_curr1 += rms * rms;
                    ++n_singles_blocks;
                }
            }
            for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
            r_curr1 = (n_singles_blocks > 0) ? std::sqrt(r_curr1 / n_singles_blocks) : 0.0;
            timer_off("RO-DLPNO-CCSDT : R_ia");
        }

        // Chunked DIIS over T1 (Alpha/Beta), strong-pair small-space T2 (AA/AB/BB), and active T3 (AAA/AAB/BBA/BBB).
        // Large-space T2 is lifted after DIIS solely for the completed energy and subsequent perturbative (Q) stage.
        std::vector<SharedMatrix> T_lower, R_lower;
        for (int s = 0; s < 2; ++s) {
            T_lower.insert(T_lower.end(), T_ia_spin_[s].begin(), T_ia_spin_[s].end());
            R_lower.insert(R_lower.end(), R_ia_spin[s].begin(), R_ia_spin[s].end());
        }
        for (int ds = 0; ds < 3; ++ds) {
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                T_lower.push_back(T_iajb_spin_[ds][ij]);
                R_lower.push_back(R_iajb_spin[ds][ij]);
            }
        }
        std::vector<SharedMatrix> T3_active, R3_active;
        T3_active.reserve(n_active_t3);
        R3_active.reserve(n_active_t3);
        for (int ts = 0; ts < 4; ++ts) {
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
                T3_active.push_back(T_iajbkc_spin_[ts][ijk]);
                R3_active.push_back(R_iajbkc_spin[ts][ijk]);
            }
        }

        auto T_lower_flat = flatten_mats(T_lower);
        auto R_lower_flat = flatten_mats(R_lower);
        auto T3_chunks = flatten_mats_chunked(T3_active, "RO-LCCSDT T3 DIIS");
        auto R3_chunks = flatten_mats_chunked(R3_active, "RO-LCCSDT R3 DIIS");

        std::vector<SharedVector> T_diis_items;
        T_diis_items.reserve(1 + T3_chunks.size());
        T_diis_items.push_back(T_lower_flat);
        T_diis_items.insert(T_diis_items.end(), T3_chunks.begin(), T3_chunks.end());

        std::vector<SharedVector> R_diis_items;
        R_diis_items.reserve(1 + R3_chunks.size());
        R_diis_items.push_back(R_lower_flat);
        R_diis_items.insert(R_diis_items.end(), R3_chunks.begin(), R3_chunks.end());

        if (iteration == 1) {
            diis.set_error_vector_size_from_list(R_diis_items);
            diis.set_vector_size_from_list(T_diis_items);
        }
        diis.add_entry_from_lists(R_diis_items, T_diis_items);
        R_diis_items.clear();
        R3_chunks.clear();
        R_lower_flat.reset();
        diis.extrapolate_from_list(T_diis_items);

        copy_flat_mats(T_lower_flat, T_lower);
        copy_flat_mats_chunked(T3_chunks, T3_active);

        // Re-impose all ROHF spin masks, fermionic antisymmetry, and fixed weak-pair amplitudes after DIIS
        for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
        for (const DoubleSpinCase ds_enum : double_spins) {
            const int ds = static_cast<int>(ds_enum);
            if (ds_enum == DoubleSpinCase::AA || ds_enum == DoubleSpinCase::BB) {
                antisymmetrize_same_spin_doubles(T_iajb_spin_[ds]);
            }
            double_spin_enforcer(T_iajb_spin_[ds], ds_enum);
        }
        restore_srolmp2_weak_amplitudes();
        if (schur_) {
            for (int ds = 0; ds < 3; ++ds) lift_doubles(T_iajb_spin_[ds], T_iajb_large_spin_[ds], ds);
        }
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
                const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                antisymmetrize_ro_t3(T_iajbkc_spin_[ts][ijk], spin);
                triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
            }
        }

        // Evaluate ROHF correlation energy (exact match to RO_DLPNOCCSD::lccsd_iterations())
        e_prev = e_curr;
        std::tie(e_curr, e_weak) = ro_correlation_energy(Fia_energy_spin);

        const double r_tol = options_.get_double("R_CONVERGENCE");
        const double e_tol = options_.get_double("E_CONVERGENCE");
        r_converged = (std::fabs(r_curr1) < r_tol) && (std::fabs(r_curr2) < r_tol) && (std::fabs(r_curr3) < r_tol);
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        e_lccsdt_ro_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const std::time_t time_stop = std::time(nullptr);
        outfile->Printf("  @RO-LCCSDT iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8d\n", iteration, e_curr,
                        e_curr - e_prev, r_curr1, r_curr2, r_curr3, static_cast<int>(time_stop - time_start));

        ++iteration;
        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum RO-DLPNO-CCSDT iterations exceeded.");
        }
    }
}

double RO_DLPNOCCSDT::compute_energy() { return DLPNOCCSD::compute_energy(); }

double RO_DLPNOCCSDT::compute_orbital_reference_energy() {
    RO_DLPNOCCSD::compute_orbital_reference_energy();
    if (brueckner_reference_rank_ >= 3) {
        RO_DLPNOCCSD_T::post_ccsd_correction(DLPNOCCSDPhase::SinglePoint);
        compute_ro_full_triples_energy();
    }
    return scalar_variable("CURRENT ENERGY");
}

void RO_DLPNOCCSDT::post_ccsd_correction(DLPNOCCSDPhase phase) {
    if (brueckner_reference_rank_ < 3) {
        RO_DLPNOCCSD_T::post_ccsd_correction(phase);
        compute_ro_full_triples_energy();
    } else if (lambda_requested_ && phase == DLPNOCCSDPhase::FinalBrueckner) {
        if (!options_.get_bool("DLPNO_BRUECKNER_LAMBDA1")) {
            throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
        }
        // BCCDT has already converged T3 in its last orbital iteration.
        if (write_qia_pno_) psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
        if (write_qab_pno_) psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);
        if (disk_ints_ro_) {
            psio_->open(PSIF_DLPNO_QIA_TNO, PSIO_OPEN_OLD);
            psio_->open(PSIF_DLPNO_QAB_TNO, PSIO_OPEN_OLD);
        }
        try {
            solve_lambda(true);
        } catch (...) {
            if (write_qia_pno_ && psio_->open_check(PSIF_DLPNO_QIA_PNO)) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
            if (write_qab_pno_ && psio_->open_check(PSIF_DLPNO_QAB_PNO)) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
            if (disk_ints_ro_ && psio_->open_check(PSIF_DLPNO_QIA_TNO)) psio_->close(PSIF_DLPNO_QIA_TNO, 0);
            if (disk_ints_ro_ && psio_->open_check(PSIF_DLPNO_QAB_TNO)) psio_->close(PSIF_DLPNO_QAB_TNO, 0);
            throw;
        }
        if (write_qia_pno_) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
        if (write_qab_pno_) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
        if (disk_ints_ro_) {
            psio_->close(PSIF_DLPNO_QIA_TNO, 0);
            psio_->close(PSIF_DLPNO_QAB_TNO, 0);
        }
    }
}

double RO_DLPNOCCSDT::compute_ro_full_triples_energy() {
    require_converged_brueckner_reference(3, "RO-CCSDT");
    timer_on("RO-DLPNO-CCSDT");

    disk_ints_ro_ = options_.get_bool("DLPNO_CCSDT_DISK_INTS");
    damping_ratio_ro_ = options_.get_double("TRIPLES_DAMPING_RATIO");
    nthread_ro_ = 1;
#ifdef _OPENMP
    nthread_ro_ = Process::environment.get_n_threads();
#endif

    ro_ccsdt_print_header();

    if (write_qia_pno_) psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
    if (write_qab_pno_) psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);

    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    std::vector<std::pair<int, int>> ijk_tnos(n_lmo_triplets);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) ijk_tnos[ijk] = {ijk, n_tno_ro_[ijk]};
    std::ranges::sort(ijk_tnos, std::greater<>{}, &std::pair<int, int>::second);
    sorted_triplets_ro_.resize(n_lmo_triplets);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) sorted_triplets_ro_[ijk] = ijk_tnos[ijk].first;

    timer_on("RO-DLPNO-CCSDT : Estimate Memory");
    ro_ccsdt_estimate_memory();
    timer_off("RO-DLPNO-CCSDT : Estimate Memory");

    if (disk_ints_ro_) {
        psio_->open(PSIF_DLPNO_QIA_TNO, PSIO_OPEN_NEW);
        psio_->open(PSIF_DLPNO_QAB_TNO, PSIO_OPEN_NEW);
    }

    try {
        timer_on("RO-DLPNO-CCSDT : Compute Integrals");
        ro_ccsdt_compute_integrals();
        if (algorithm_ == DLPNOMethod::CCSDT) release_df_integrals();
        timer_off("RO-DLPNO-CCSDT : Compute Integrals");

        timer_on("RO-DLPNO-CCSDT : RO-LCCSDT iterations");
        ro_lccsdt_iterations();
        timer_off("RO-DLPNO-CCSDT : RO-LCCSDT iterations");
        if (lambda_requested_ && brueckner_reference_rank_ < 3) {
            if (brueckner_orbs_ && !options_.get_bool("DLPNO_BRUECKNER_LAMBDA1")) {
                throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
            }
            solve_lambda(true);
        }
    } catch (...) {
        if (write_qia_pno_ && psio_->open_check(PSIF_DLPNO_QIA_PNO)) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
        if (write_qab_pno_ && psio_->open_check(PSIF_DLPNO_QAB_PNO)) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
        if (disk_ints_ro_ && psio_->open_check(PSIF_DLPNO_QIA_TNO)) psio_->close(PSIF_DLPNO_QIA_TNO, 0);
        if (disk_ints_ro_ && psio_->open_check(PSIF_DLPNO_QAB_TNO)) psio_->close(PSIF_DLPNO_QAB_TNO, 0);
        throw;
    }

    const bool keep = (lambda_requested_ && brueckner_reference_rank_ == 3) || algorithm_ == DLPNOMethod::CCSDTQ;
    if (write_qia_pno_) psio_->close(PSIF_DLPNO_QIA_PNO, keep);
    if (write_qab_pno_) psio_->close(PSIF_DLPNO_QAB_PNO, keep);
    if (disk_ints_ro_) {
        psio_->close(PSIF_DLPNO_QIA_TNO, keep);
        psio_->close(PSIF_DLPNO_QAB_TNO, keep);
    }

    timer_off("RO-DLPNO-CCSDT");

    const double e_ccsdt_corr =
        e_lccsdt_ro_ + de_tno_ro_ + de_lccsd_t_screened_ro_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double e_ccsdt_total = reference_energy_ + e_ccsdt_corr;

    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CCSDT TOTAL ENERGY", e_ccsdt_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdt_total);
    set_scalar_variable("T CORRECTION ENERGY", e_ccsdt_total - variables_["CCSD TOTAL ENERGY"]);
    set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno_ro_);

    ro_ccsdt_print_results();
    return e_ccsdt_total;
}

void RO_DLPNOCCSDT::ro_ccsdt_print_results() {
    // Standard open-shell ROHF T1 diagnostic, now using the converged CCSDT singles.
    const double t1diag = ro_t1_diagnostic();
    outfile->Printf("\n  ROHF T1 Diagnostic: %8.8f\n", t1diag);
    if (t1diag > 0.02) {
        outfile->Printf("    WARNING: ROHF T1 Diagnostic is greater than 0.02; single-reference coupled-cluster "
                        "results may be unreliable.\n");
    }
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);

    const double e_total = scalar_variable("CCSDT CORRELATION ENERGY");
    const double e_ccsdt_total = scalar_variable("CCSDT TOTAL ENERGY");
    const double ccsdt_minus_ccsd = e_ccsdt_total - scalar_variable("CCSD TOTAL ENERGY");
    // Include the change in weak-pair T1 T1 energy when the singles relax in CCSDT.
    const double ccsdt_minus_ccsd_t = e_ccsdt_total - scalar_variable("CCSD(T) TOTAL ENERGY");

    outfile->Printf("\n  Total RO-DLPNO-CCSDT Correlation Energy: %16.12f\n", e_total);
    outfile->Printf("    RO-LCCSDT Correlation Energy:          %16.12f\n", e_lccsdt_ro_);
    outfile->Printf("    RO TNO Truncation Error:               %16.12f\n", de_tno_ro_);
    outfile->Printf("    Screened Triplets Contribution:        %16.12f\n", de_lccsd_t_screened_ro_);
    outfile->Printf("    Weak Pair Contribution:                %16.12f\n", de_weak_);
    outfile->Printf("    Eliminated Pair MP2 Correction:        %16.12f\n", de_lmp2_eliminated_);
    outfile->Printf("    Dipole Pair Correction:                %16.12f\n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:             %16.12f\n", de_pno_total_);
    outfile->Printf("    RO-CCSDT - RO-CCSD Energy:             %16.12f\n", ccsdt_minus_ccsd);
    outfile->Printf("    RO-CCSDT - RO-CCSD(T) Energy:          %16.12f\n", ccsdt_minus_ccsd_t);
    outfile->Printf("\n  @Total RO-DLPNO-CCSDT Energy: %16.12f\n\n", e_ccsdt_total);
}

#endif  // USING_Einsums

}  // namespace dlpno
}  // namespace psi
