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

using einsums::All;
using einsums::Dim;
using einsums::RuntimeTensor;
using einsums::Tensor;
using einsums::TensorView;
namespace cg = einsums::compute_graph;
namespace linear_algebra = einsums::linear_algebra;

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
    print_pno_convergence();
    outfile->Printf("  Detailed DLPNO triples thresholds and cutoffs:\n");
    outfile->Printf("    ALGORITHM                    = %6s\n", triples_algorithm.c_str());
    outfile->Printf("    T_CUT_TNO (T0)              = %6.3e\n", t_cut_tno);
    outfile->Printf("    T_CUT_DO (T0)       = %6.3e\n", T_CUT_DO_);
    outfile->Printf("    T_CUT_MKN (T0)      = %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_TNO_PRE (T0)          = %6.3e\n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO_PRE (T0)   = %6.3e\n", T_CUT_DO_PRE_);
    outfile->Printf("    T_CUT_MKN_PRE (T0)  = %6.3e\n", T_CUT_MKN_PRE_);
    if (!t0_only) {
        outfile->Printf("    T_CUT_TNO_LEADING (T)       = %6.3e\n",
                        iterative_no_cutoff("T_CUT_TNO", EnergyClass::Leading));
        outfile->Printf("    T_CUT_TNO_TAIL (T)          = %6.3e\n",
                        iterative_no_cutoff("T_CUT_TNO", EnergyClass::Tail));
        outfile->Printf("    F_CUT_T (T)                 = %6.3e\n", options_.get_double("F_CUT_T"));
        outfile->Printf("    T_CUT_ITER (T)              = %6.3e\n", options_.get_double("T_CUT_ITER"));
    }
    outfile->Printf("    MIN_TNOS                    = %6d\n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS      = %6d\n\n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
}

void RO_DLPNOCCSD_T::save_ro_triples_tensor(const Tensor<double, 3>& tensor, const std::string& name) {
    const size_t bytes = tensor.size() * sizeof(double);
#pragma omp critical(dlpno_triples_psio)
    psio_->write_entry(PSIF_DLPNO_TRIPLES, name,
                       reinterpret_cast<char*>(const_cast<double*>(tensor.data())), bytes);
}

Tensor<double, 3> RO_DLPNOCCSD_T::load_ro_triples_tensor(const std::string& name, int n) {
    Tensor<double, 3> tensor(name, n, n, n);
    const size_t bytes = tensor.size() * sizeof(double);
#pragma omp critical(dlpno_triples_psio)
    psio_->read_entry(PSIF_DLPNO_TRIPLES, name, reinterpret_cast<char*>(tensor.data()), bytes);
    return tensor;
}

void RO_DLPNOCCSD_T::triples_spin_enforcer(Tensor<double, 3>& X, TripleSpinCase spin, int i, int j, int k) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const auto spins = get_spin_triple(spin);
    const std::array<int, 3> occ = {i, j, k};

    if (i == j || ((spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) && (i == k || j == k))) {
        X.zero();
        return;
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (spins[axis] == SpinCase::Beta && occ[axis] >= nbocc) {
            X.zero();
            return;
        }
    }

    if (nsomo == 0) return;
    const int n = static_cast<int>(X.dim(0));
    const int ntno_alpha = n - nsomo;
    double* X_abc = X.data();
    const size_t nn = static_cast<size_t>(n) * n;
    // Clear only forbidden contiguous slabs/rows/tails; do not scan every
    // allowed element of the cube to discover that it needs no change.
    const int a_end = spins[0] == SpinCase::Alpha ? ntno_alpha : n;
    const int b_end = spins[1] == SpinCase::Alpha ? ntno_alpha : n;
    if (a_end < n) std::fill(X_abc + a_end * nn, X_abc + n * nn, 0.0);
    for (int a = 0; a < a_end; ++a) {
        double* slab = X_abc + a * nn;
        if (b_end < n) std::fill(slab + b_end * n, slab + nn, 0.0);
        if (spins[2] == SpinCase::Alpha) {
            for (int b = 0; b < b_end; ++b)
                std::fill(slab + b * n + ntno_alpha, slab + (b + 1) * n, 0.0);
        }
    }
}

void RO_DLPNOCCSD_T::ro_triples_sparsity() {
    timer_on("RO Triples Sparsity");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();

    ijk_to_i_j_k_ro_.clear();
    weak_triplets_.clear();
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

                const int weak = triplet_weak_pairs(i, j, k);
                if (weak > max_weak_pairs) continue;

                std::array<bool, 4> active = {j < k,                   // AAA: i < j < k
                                              k < nbocc,               // AAB: i < j, k beta occupied
                                              i < nbocc && j < nbocc,  // BBA: i < j beta occupied, k alpha occupied
                                              j < k && k < nbocc};     // BBB: i < j < k beta occupied

                if (std::find(active.begin(), active.end(), true) == active.end()) continue;
                ijk_to_i_j_k_ro_.emplace_back(i, j, k);
                weak_triplets_.push_back(weak != 0);
                for (int ts = 0; ts < 4; ++ts) active_ijk_spin_[ts].push_back(active[ts]);
            }
        }
    }

    for (auto& ijk_map : i_j_k_to_ijk_spin_) ijk_map.clear();
    for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
        if (!triplet_source(ijk)) continue;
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
    tno_cutoff_ro_.clear();

    const size_t frozen = std::count(weak_triplets_.begin(), weak_triplets_.end(), 1);
    outfile->Printf("    Triplet domains: %zu active, %zu frozen\n", weak_triplets_.size() - frozen, frozen);
    set_scalar_variable("DLPNO FROZEN TRIPLETS", frozen);
    const auto final_domains = lmo_domains(T_CUT_MKN_, T_CUT_DO_);
    const auto preliminary = frozen ? lmo_domains(T_CUT_MKN_PRE_, T_CUT_DO_PRE_) : std::pair<SparseMap, SparseMap>{};

    lmotriplet_to_ribfs_ro_.assign(ntriplets, {});
    lmotriplet_to_lmos_ro_.assign(ntriplets, {});
    lmotriplet_to_paos_ro_.assign(ntriplets, {});

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const auto& [lmo_to_ribfs, lmo_to_paos] = weak_triplets_[ijk] ? preliminary : final_domains;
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

    const double leading_cutoff = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Leading);
    const double tail_cutoff = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Tail);
    tno_cutoff_ro_.assign(ntriplets, tail_cutoff);

    double e_curr = 0.0;
    int nleading = 0;
    const double e_target = 0.9 * std::fabs(E_T0);
    for (const auto& [ijk, energy] : ijk_e_pairs) {
        if (weak_triplets_[ijk]) continue;
        tno_cutoff_ro_[ijk] = leading_cutoff;
        e_curr += std::fabs(energy);
        ++nleading;
        if (e_curr >= e_target) break;
    }
    outfile->Printf("    RO triplets in leading energy class: %d of %d\n\n", nleading, ntriplets);
    timer_off("RO Sort Triplets");
}

Tensor<double, 2> RO_DLPNOCCSD::tno_pair_density(int ij) {
    // D_ij = [D(T_ij^aa)/4 + D(T_ij^ab)/2 + D(T_ij^ba)/2 + D(T_ij^bb)/4] / (1 + delta_ij)
    const int npno_ij = n_pno_[ij];
    Tensor<double, 2> D_ij("RO D_ij", npno_ij, npno_ij);
    // The spin trace includes both mixed-spin orientations and exactly recovers the established restricted
    // density D(T) + 1/2 D(T - T^T) when the alpha and beta amplitudes coincide.
    // D(T) = T T^T + T^T T is invariant to transposing T.
    // Use AB(ji) directly for BA(ij), avoiding an amplitude copy.
    const double diag_scale = (ij_to_i_j_[ij].first == ij_to_i_j_[ij].second) ? 0.5 : 1.0;
    const auto& T_aa = T_iajb_spin_[static_cast<int>(DoubleSpinCase::AA)][ij];
    const auto& T_ab = T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)][ij];
    const auto& T_ba = T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)][ij_to_ji_[ij]];
    const auto& T_bb = T_iajb_spin_[static_cast<int>(DoubleSpinCase::BB)][ij];
    cg::gemm<false, true>(0.25 * diag_scale, T_aa, T_aa, 0.0, &D_ij);
    cg::gemm<true, false>(0.25 * diag_scale, T_aa, T_aa, 1.0, &D_ij);
    cg::gemm<false, true>(0.50 * diag_scale, T_ab, T_ab, 1.0, &D_ij);
    cg::gemm<true, false>(0.50 * diag_scale, T_ab, T_ab, 1.0, &D_ij);
    cg::gemm<false, true>(0.50 * diag_scale, T_ba, T_ba, 1.0, &D_ij);
    cg::gemm<true, false>(0.50 * diag_scale, T_ba, T_ba, 1.0, &D_ij);
    cg::gemm<false, true>(0.25 * diag_scale, T_bb, T_bb, 1.0, &D_ij);
    cg::gemm<true, false>(0.25 * diag_scale, T_bb, T_bb, 1.0, &D_ij);
    return D_ij;
}

void RO_DLPNOCCSD_T::ro_tno_transform(double tno_tolerance, TensorOrbitalEigenpairs* tno_cache) {
    timer_on("RO TNO Transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int ntriplets = ijk_to_i_j_k_ro_.size();

    n_tno_ro_.assign(ntriplets, 0);
    for (auto& fock : F_tno_spin_) {
        fock.clear();
        fock.resize(ntriplets);
    }

    const size_t budget = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t fixed = ro_triples_fixed_memory();
    size_t cache_budget = fixed < budget ? std::min(static_cast<size_t>(memory_ / (20 * sizeof(double))),
                                                    (budget - fixed) / 2) : 0;
    Tensor<double, 2> F_pao_avg(F_pao_a_);
    cg::axpy(1.0, F_pao_b_, &F_pao_avg);
    cg::scale(0.5, &F_pao_avg);

    const double preliminary = options_.get_double("T_CUT_TNO_PRE");
    std::vector<double> tno_cutoff(ntriplets);
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const double cutoff = tno_cutoff_ro_.empty() ? tno_tolerance : tno_cutoff_ro_[ijk];
        tno_cutoff[ijk] = weak_triplets_[ijk] ? preliminary : cutoff;
    }
    std::vector<Tensor<double, 1>> e_tno;
    prime_tensor_liveness_tokens(T_iajb_spin_);
    build_tnos(ijk_to_i_j_k_ro_, lmotriplet_to_paos_ro_, F_pao_avg, nsomo, cache_budget, tno_cutoff,
               tno_cache, X_tno_ro_, e_tno);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const auto& paos_ijk = lmotriplet_to_paos_ro_[ijk];
        const int npao = paos_ijk.size();
        const int npao_ext = npao - nsomo;
        const int ntno_ext = static_cast<int>(X_tno_ro_[ijk].dim(1));
        const int ntno = ntno_ext + nsomo;
        Tensor<double, 2> X_tno_ijk("X_tno_ro", npao, ntno);
        X_tno_ijk.zero();
        for (int u = 0; u < npao_ext; ++u) {
            ::memcpy(&X_tno_ijk(u, 0), &X_tno_ro_[ijk](u, 0), static_cast<size_t>(ntno_ext) * sizeof(double));
        }
        // Preserve the SOMO block as explicit trailing orbitals so all existing spin masks remain exact.
        for (int s = 0; s < nsomo; ++s) X_tno_ijk(npao_ext + s, ntno_ext + s) = 1.0;

        n_tno_ro_[ijk] = ntno;
        const std::array<const Tensor<double, 2>*, 2> F_pao_spin = {&F_pao_a_, &F_pao_b_};
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            auto F_pao_ijk = subtensor_rows_and_cols(*F_pao_spin[s], paos_ijk, paos_ijk);
            F_tno_spin_[s][ijk] = tensor_overlap(X_tno_ijk, F_pao_ijk, X_tno_ijk, "F_tno_spin");
            tensor_spin_enforcer_vv(F_tno_spin_[s][ijk], sigma);
        }
        X_tno_ro_[ijk] = std::move(X_tno_ijk);
    }

    if (ntriplets == 0) {
        outfile->Printf("    No RO triples survived screening.\n\n");
        timer_off("RO TNO Transform");
        return;
    }
    int tno_count_total = 0;
    int tno_count_min = static_cast<int>(C_pao_.dim(1));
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

Tensor<double, 2> RO_DLPNOCCSD_T::project_T2(int ijk, int p, int q, SpinCase spin_p, SpinCase spin_q,
                                             std::unordered_map<size_t, Tensor<double, 2>>& T2_tno, bool left) {
    const int naocc = nalpha_ - nfrzc(), nbocc = nbeta_ - nfrzc();
    const int ntno = n_tno_ro_[ijk], nsomo = naocc - nbocc;
    const size_t key = ((static_cast<size_t>(p) * naocc + q) * 2 + static_cast<int>(spin_p)) * 2 +
                       static_cast<int>(spin_q);
    const size_t full_key = 2 * key + (left ? 1 : 0);
    auto it = T2_tno.find(full_key);
    if (it != T2_tno.end()) return it->second;

    const int pq = i_j_to_ij_[p][q];
    const bool weak_left = left && frozen_remainder_ && weak_triplets_[ijk];
    if ((weak_left && i_j_to_ij_weak_[p][q] == -1) || pq == -1 || (spin_p == SpinCase::Beta && p >= nbocc) || (spin_q == SpinCase::Beta && q >= nbocc)) {
        Tensor<double, 2> zero_mat("T_pq_zero", ntno, ntno);
        zero_mat.zero();
        return T2_tno.emplace(full_key, std::move(zero_mat)).first->second;
    }

    auto S_pq_ijk = tensor_overlap(
        X_pno_[pq],
        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pq], lmotriplet_to_paos_ro_[ijk]),
        X_tno_ro_[ijk], "S_pq_ijk");
    const auto& amplitudes = left && !weak_left ? lambda_iajb_spin_ : T_iajb_spin_;
    const int ds = static_cast<int>(to_double_spin(spin_p, spin_q));
    const auto& T = amplitudes[ds][spin_p <= spin_q ? pq : ij_to_ji_[pq]];
    Tensor<double, 2> T_pq;
    if (spin_p <= spin_q) {
        T_pq = tensor_project(S_pq_ijk, T, true, "T_pq");
    } else {
        auto tmp = tensor_gemm<true, true>(S_pq_ijk, T, "T_pq_tmp");
        T_pq = tensor_gemm<false, false>(tmp, S_pq_ijk, "T_pq");
    }
    const int ntno_alpha = ntno - nsomo;
    if (spin_p == SpinCase::Alpha && nsomo > 0) {
        for (int a = ntno_alpha; a < ntno; ++a) std::memset(&T_pq(a, 0), 0, static_cast<size_t>(ntno) * sizeof(double));
    }
    if (spin_q == SpinCase::Alpha && nsomo > 0) {
        for (int a = 0; a < ntno; ++a) std::memset(&T_pq(a, ntno_alpha), 0, static_cast<size_t>(nsomo) * sizeof(double));
    }
    return T2_tno.emplace(full_key, std::move(T_pq)).first->second;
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
            moment_words_[ts].resize(ntriplets);
            W_iajbkc_spin_[ts].clear();
            W_iajbkc_spin_[ts].resize(ntriplets);
            V_iajbkc_spin_[ts].clear();
            V_iajbkc_spin_[ts].resize(ntriplets);
            if (lambda_requested_) {
                L_iajbkc_spin_[ts].clear();
                L_iajbkc_spin_[ts].resize(ntriplets);
            }
            T_iajbkc_spin_[ts].clear();
            T_iajbkc_spin_[ts].resize(ntriplets);
        }
    }
    e_ijk_ro_.assign(ntriplets, 0.0);
    if (lambda_requested_ || frozen_remainder_) e_ijk_lambda_.assign(ntriplets, 0.0);
    // Construct a frozen source exactly once, alongside the iterative seed.
    // A standalone (T0) has no subsequent seed pass.
    const bool defer_frozen = !save_memory && !options_.get_bool("T0_APPROXIMATION") && has_active_triplets();
    std::vector<double> de_tno_left(de_tno_spin && lambda_requested_ ? ntriplets : 0);
    std::vector<std::array<double, 4>> de_tno_ijk(de_tno_spin ? ntriplets : 0);

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};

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
    const auto start_time = std::chrono::steady_clock::now();

    int init_threads = 1;
#ifdef _OPENMP
    init_threads = std::min(omp_get_max_threads(), std::max(1, ntriplets));
#endif
    if (toggle_memory_) {
        size_t resident = ro_triples_fixed_memory() + tno_cache_words +
                          2 * static_cast<size_t>(naocc) * C_pao_.dim(1);
        if (save_memory) {
            resident += 4 * ntriplets * sizeof(std::array<size_t, 3>) / sizeof(double);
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

    // Reusable per-thread symbolic ComputeGraph for RO-(T0)/(T0)_L same-spin (AAA/BBB) W_pqr & V_pqr contractions.
    struct RoT0SameSpinGraph {
        cg::Graph graph{"ro_t0_sss_tpl"};
        Tensor<double, 3> K_ovvv{"K_ovvv", 1, 1, 1};
        Tensor<double, 2> T_qr{"T_qr", 1, 1};
        Tensor<double, 2> K_ooov_qr{"K_ooov_qr", 1, 1};
        Tensor<double, 2> K_ooov_rq{"K_ooov_rq", 1, 1};
        Tensor<double, 3> T_l_ab{"T_l_ab", 1, 1, 1};
        Tensor<double, 1> s_p{"s_p", 1};
        Tensor<double, 1> f_p{"f_p", 1};
        Tensor<double, 2> K_ovov_qr{"K_ovov_qr", 1, 1};
        Tensor<double, 3> W_pqr{"W_pqr", 1, 1, 1};
        Tensor<double, 3> V_pqr{"V_pqr", 1, 1, 1};

        RoT0SameSpinGraph() {
            {
                cg::CaptureGuard const guard(graph);
                // -K_p(c,b,d) T_qr(d,a) - K_p(b,c,d) T_qr(a,d)
                cg::einsum("abc <- cbd ; da", 0.0, &W_pqr, -1.0, K_ovvv, T_qr);
                cg::einsum("abc <- bcd ; ad", 1.0, &W_pqr, -1.0, K_ovvv, T_qr);
                // (jl|kc) t_{il}^{ab}
                cg::einsum("abc <- la ; lcb", 1.0, &W_pqr, 1.0, K_ooov_qr, T_l_ab);
                cg::einsum("abc <- la ; lbc", 1.0, &W_pqr, 1.0, K_ooov_rq, T_l_ab);
                // Disconnected T1/Lambda1 and non-Brillouin F_ov terms
                cg::einsum("abc <- a ; bc", 0.0, &V_pqr,  1.0, s_p, K_ovov_qr);
                cg::einsum("abc <- a ; cb", 1.0, &V_pqr, -1.0, s_p, K_ovov_qr);
                cg::einsum("abc <- a ; bc", 1.0, &V_pqr,  1.0, f_p, T_qr);
            }
            graph.annotate_dims(K_ovvv, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(T_qr, {"ntno", "ntno"});
            graph.annotate_dims(K_ooov_qr, {"nlmo", "ntno"});
            graph.annotate_dims(K_ooov_rq, {"nlmo", "ntno"});
            graph.annotate_dims(T_l_ab, {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(s_p, {"ntno"});
            graph.annotate_dims(f_p, {"ntno"});
            graph.annotate_dims(K_ovov_qr, {"ntno", "ntno"});
            graph.annotate_dims(W_pqr, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(V_pqr, {"ntno", "ntno", "ntno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    // Reusable per-thread symbolic ComputeGraph for RO-(T0)/(T0)_L mixed-spin (AAB/BBA) W_pij & V_pij contractions.
    struct RoT0MixedSpinGraph {
        cg::Graph graph{"ro_t0_ssb_tpl"};
        Tensor<double, 3> K_ovvv_p{"K_ovvv_p", 1, 1, 1};
        Tensor<double, 3> K_ovvv_q{"K_ovvv_q", 1, 1, 1};
        Tensor<double, 2> T_qr{"T_qr", 1, 1};
        Tensor<double, 2> T_pr{"T_pr", 1, 1};
        Tensor<double, 2> K_ooov_qr{"K_ooov_qr", 1, 1};
        Tensor<double, 2> K_ooov_rp{"K_ooov_rp", 1, 1};
        Tensor<double, 2> K_ooov_rq{"K_ooov_rq", 1, 1};
        Tensor<double, 3> T_l_ab{"T_l_ab", 1, 1, 1};
        Tensor<double, 3> T_qm_sk{"T_qm_sk", 1, 1, 1};
        Tensor<double, 3> T_pm_sk{"T_pm_sk", 1, 1, 1};
        Tensor<double, 1> s_p{"s_p", 1};
        Tensor<double, 1> s_q{"s_q", 1};
        Tensor<double, 1> s_r{"s_r", 1};
        Tensor<double, 1> f_p{"f_p", 1};
        Tensor<double, 1> f_q{"f_q", 1};
        Tensor<double, 2> K_ovov_qr{"K_ovov_qr", 1, 1};
        Tensor<double, 2> K_ovov_pr{"K_ovov_pr", 1, 1};
        Tensor<double, 2> K_ovov_pq{"K_ovov_pq", 1, 1};
        Tensor<double, 3> W_pij{"W_pij", 1, 1, 1};
        Tensor<double, 3> V_pij{"V_pij", 1, 1, 1};

        RoT0MixedSpinGraph() {
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum("abc <- abd ; dc", 0.0, &W_pij,  1.0, K_ovvv_p, T_qr);
                cg::einsum("abc <- bcd ; ad", 1.0, &W_pij,  1.0, K_ovvv_q, T_pr);
                cg::einsum("abc <- acd ; bd", 1.0, &W_pij,  1.0, K_ovvv_p, T_qr);
                cg::einsum("abc <- bad ; dc", 1.0, &W_pij,  1.0, K_ovvv_q, T_pr);
                cg::einsum("abc <- lc ; lab", 1.0, &W_pij, -1.0, K_ooov_qr, T_l_ab);
                cg::einsum("abc <- la ; lbc", 1.0, &W_pij, -1.0, K_ooov_rp, T_qm_sk);
                cg::einsum("abc <- lb ; lac", 1.0, &W_pij, -1.0, K_ooov_rq, T_pm_sk);
                cg::einsum("abc <- a ; bc",   0.0, &V_pij,  1.0, s_p, K_ovov_qr);
                cg::einsum("abc <- b ; ac",   1.0, &V_pij,  1.0, s_q, K_ovov_pr);
                cg::einsum("abc <- c ; ab",   1.0, &V_pij,  1.0, s_r, K_ovov_pq);
                cg::einsum("abc <- a ; bc",   1.0, &V_pij,  1.0, f_p, T_qr);
                cg::einsum("abc <- b ; ac",   1.0, &V_pij,  1.0, f_q, T_pr);
            }
            graph.annotate_dims(K_ovvv_p, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(K_ovvv_q, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(T_qr, {"ntno", "ntno"});
            graph.annotate_dims(T_pr, {"ntno", "ntno"});
            graph.annotate_dims(K_ooov_qr, {"nlmo", "ntno"});
            graph.annotate_dims(K_ooov_rp, {"nlmo", "ntno"});
            graph.annotate_dims(K_ooov_rq, {"nlmo", "ntno"});
            graph.annotate_dims(T_l_ab, {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(T_qm_sk, {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(T_pm_sk, {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(s_p, {"ntno"});
            graph.annotate_dims(s_q, {"ntno"});
            graph.annotate_dims(s_r, {"ntno"});
            graph.annotate_dims(f_p, {"ntno"});
            graph.annotate_dims(f_q, {"ntno"});
            graph.annotate_dims(K_ovov_qr, {"ntno", "ntno"});
            graph.annotate_dims(K_ovov_pr, {"ntno", "ntno"});
            graph.annotate_dims(K_ovov_pq, {"ntno", "ntno"});
            graph.annotate_dims(W_pij, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(V_pij, {"ntno", "ntno", "ntno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    std::vector<std::string> solve_errors(ntriplets);
#pragma omp parallel num_threads(init_threads) reduction(+ : E_T0)
    {
        RoT0SameSpinGraph ro_sss_tpl;
        RoT0MixedSpinGraph ro_ssb_tpl;
        DlpnoRoTripletUpdateGraph ro_t0_upd_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int rank = 0; rank < ntriplets; ++rank) {
        const int ijk = ijk_cost_tuple[rank].first;
        if (defer_frozen && weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const std::array<int, 3> occ = {i, j, k};
        const int ntno = n_tno_ro_[ijk];

        const int nlmo = lmotriplet_to_lmos_ro_[ijk].size();
        const int npao = lmotriplet_to_paos_ro_[ijk].size();
        const int naux = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t ntno2 = static_cast<size_t>(ntno) * ntno;

        TripletTensors q_ov_pao, q_oo;
        for (int p = 0; p < 3; ++p) {
            q_ov_pao[p] = Tensor<double, 2>("q_ov_pao", naux, npao);
            q_oo[p] = Tensor<double, 2>("q_oo", naux, nlmo);
        }
        auto q_vv = tno_q_vv(lmotriplet_to_paos_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk], X_tno_ro_[ijk]);
        for (int q_ijk = 0; q_ijk < naux; ++q_ijk) {
            const int q = lmotriplet_to_ribfs_ro_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);
            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            for (int p = 0; p < 3; ++p) {
                gather_df_row(q_oo[p], q_ijk, qij_[q], lmo_dense[occ[p]], lmotriplet_to_lmos_ro_[ijk], lmo_dense);
                gather_df_row(q_ov_pao[p], q_ijk, qia_[q], lmo_dense[occ[p]], lmotriplet_to_paos_ro_[ijk], pao_dense);
            }
        }
        auto J_PQ = subtensor_rows_and_cols(full_metric_, lmotriplet_to_ribfs_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk]);
        CoulombTNO coulomb;
        if (de_tno_spin && !weak_triplets_[ijk]) {
            coulomb = prepare_coulomb_tno(lmotriplet_to_paos_ro_[ijk], X_tno_ro_[ijk], J_PQ, q_ov_pao, q_oo, q_vv, true);
            if (!coulomb.error.empty()) {
                solve_errors[ijk] = "RO_DLPNOCCSD_T::compute_ro_lccsd_t0 failed for triplet (" + std::to_string(i) + "," +
                                    std::to_string(j) + "," + std::to_string(k) + ") [ijk=" + std::to_string(ijk) +
                                    "]: " + coulomb.error;
                continue;
            }
        }

        TripletTensors q_ov;
        for (int p = 0; p < 3; ++p) q_ov[p] = tensor_gemm<false, false>(q_ov_pao[p], X_tno_ro_[ijk], "q_ov");
        if (coulomb.X_pao.size() > 0) coulomb.q_ov = q_ov;
        TripletTensors q_ov_metric = q_ov;
        std::string err;
        if (solve_metric_tensor(J_PQ, {&q_ov_metric[0], &q_ov_metric[1], &q_ov_metric[2]}, &err) != 0) {
            solve_errors[ijk] = "RO_DLPNOCCSD_T::compute_ro_lccsd_t0 J_PQ solve failed for triplet (" +
                                std::to_string(i) + "," + std::to_string(j) + "," + std::to_string(k) +
                                ") [ijk=" + std::to_string(ijk) + "]: " + err;
            continue;
        }

        // These twelve spatial integral blocks are formed once and reused by every spin case.
        // Reuse q_ov_metric = J_PQ^{-1} q_ov directly to avoid O(N_aux^3) J_PQ^{1/2} and a second solve.
        std::array<Tensor<double, 3>, 3> K_ovvv;
        for (int p = 0; p < 3; ++p) {
            if (p > 0 && occ[p] == occ[p - 1]) {
                K_ovvv[p] = K_ovvv[p - 1];
            } else {
                K_ovvv[p] = contract_vv(q_ov_metric[p], q_vv, ntno);
            }
        }

        std::array<std::array<Tensor<double, 2>, 3>, 3> K_ooov;
        std::array<std::array<Tensor<double, 2>, 3>, 3> K_ovov;
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                if (p == q) continue;
                K_ooov[p][q] = Tensor<double, 2>("K_ooov", nlmo, ntno);
                K_ovov[p][q] = Tensor<double, 2>("K_ovov", ntno, ntno);
            }
        }
        cg::gemm<true, false>(1.0, q_oo[0], q_ov_metric[1], 0.0, &K_ooov[0][1]);
        cg::gemm<true, false>(1.0, q_oo[1], q_ov_metric[0], 0.0, &K_ooov[1][0]);
        cg::gemm<true, false>(1.0, q_oo[2], q_ov_metric[1], 0.0, &K_ooov[2][1]);
        cg::gemm<true, false>(1.0, q_oo[1], q_ov_metric[2], 0.0, &K_ooov[1][2]);
        cg::gemm<true, false>(1.0, q_oo[0], q_ov_metric[2], 0.0, &K_ooov[0][2]);
        cg::gemm<true, false>(1.0, q_oo[2], q_ov_metric[0], 0.0, &K_ooov[2][0]);
        cg::gemm<true, false>(1.0, q_ov[0], q_ov_metric[1], 0.0, &K_ovov[0][1]);
        cg::permute("ba <- ab", &K_ovov[1][0], K_ovov[0][1]);
        cg::gemm<true, false>(1.0, q_ov[0], q_ov_metric[2], 0.0, &K_ovov[0][2]);
        cg::permute("ba <- ab", &K_ovov[2][0], K_ovov[0][2]);
        cg::gemm<true, false>(1.0, q_ov[1], q_ov_metric[2], 0.0, &K_ovov[1][2]);
        cg::permute("ba <- ab", &K_ovov[2][1], K_ovov[1][2]);

        // Only the optional mixed-space correction still needs the raw q_vv block.
        q_vv = Tensor<double, 2>();
        for (int p = 0; p < 3; ++p) {
            q_ov[p] = Tensor<double, 2>();
            q_oo[p] = Tensor<double, 2>();
            q_ov_metric[p] = Tensor<double, 2>();
        }

        std::unordered_map<size_t, Tensor<double, 2>> T2_tno;
        // Same spin projections as (T)_L, with zero singles and only weak T2
        // targets. The right moment and every spin permutation stay intact.
        const bool weak_left = frozen_remainder_ && weak_triplets_[ijk];
        std::array<TripletVecs, 2> T_ia, lambda_ia, F_ia;
        Tensor<double, 3> T_l_ab("T_l_ab", nlmo, ntno, ntno);
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            const auto spins = get_spin_triple(spin);

            TripletVecs T1, F_ov;
            TripletTensors Fov;
            for (int p = 0; p < 3; ++p) {
                const int s = static_cast<int>(spins[p]);
                const int ip = occ[p], pp = i_j_to_ij_[ip][ip];
                Fov[p] = subtensor_rows_and_cols(F_lmo_pao_spin[s], {ip}, lmotriplet_to_paos_ro_[ijk]);
                if (T_ia[s][p].size() == 0) {
                    const auto& X_pno_pp = schur_ ? X_pno_large_[pp] : X_pno_[pp];
                    auto S_pp_ijk = tensor_overlap(
                        X_pno_pp,
                        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pp], lmotriplet_to_paos_ro_[ijk]),
                        X_tno_ro_[ijk], "S_pp_ijk");
                    T_ia[s][p] = Tensor<double, 1>("T_ia", ntno);
                    cg::einsum("a <- da ; d", &T_ia[s][p], S_pp_ijk, T_ia_spin_[s][ip]);
                    if (lambda_requested_) {
                        lambda_ia[s][p] = Tensor<double, 1>("lambda_ia", ntno);
                        cg::einsum("a <- da ; d", &lambda_ia[s][p], S_pp_ijk, lambda_ia_spin_[s][ip]);
                    }
                    auto F_ia_mat = tensor_gemm<false, false>(Fov[p], X_tno_ro_[ijk], "F_ia");
                    F_ia[s][p] = Tensor<double, 1>("F_ia", ntno);
                    ::memcpy(F_ia[s][p].data(), F_ia_mat.data(), static_cast<size_t>(ntno) * sizeof(double));
                    if (spins[p] == SpinCase::Alpha && nsomo > 0) {
                        for (int a = ntno - nsomo; a < ntno; ++a) {
                            T_ia[s][p](a) = 0.0;
                            if (lambda_requested_) lambda_ia[s][p](a) = 0.0;
                            F_ia[s][p](a) = 0.0;
                        }
                    }
                }
                T1[p] = T_ia[s][p];
                if (lambda_requested_) coulomb.lambda1[p] = lambda_ia[s][p];
                if (weak_left) {
                    coulomb.lambda1[p] = Tensor<double, 1>("zero singles", ntno);
                    coulomb.lambda1[p].zero();
                }
                F_ov[p] = F_ia[s][p];
            }

            if (coulomb.X_pao.size() > 0) {
                // In the closed-shell limit AB is the spatial T2. AA and BB
                // already contain exchange and would spoil the RHF direct term.
                TripletTensors T2;
                TripletVecs e_tno_spin;
                std::array<int, 3> s_idx, nvir;
                double F_ii_jj_kk = 0.0;
                for (int p = 0; p < 3; ++p) {
                    const int q = (p + 1) % 3;
                    s_idx[p] = static_cast<int>(spins[p]);
                    nvir[p] = spins[p] == SpinCase::Alpha ? ntno - nsomo : ntno;
                    F_ii_jj_kk += (*F_lmo_spin[s_idx[p]])(occ[p], occ[p]);
                    e_tno_spin[p] = Tensor<double, 1>("e_tno_spin", ntno);
                    for (int a = 0; a < ntno; ++a) e_tno_spin[p](a) = F_tno_spin_[s_idx[p]][ijk](a, a);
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
                            lambda_pl.clear();
                            lambda_pl.resize(nlmo);
                            for (int l = 0; l < nlmo; ++l)
                                lambda_pl[l] = project_T2(ijk, occ[p], lmotriplet_to_lmos_ro_[ijk][l], spin_p,
                                                          nsomo ? spins[u] : SpinCase::Beta, T2_tno, true);
                        }
                        T_pl.clear();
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
                    F_ii_jj_kk, T1, T2, {K_ovov[0][1], K_ovov[1][2], K_ovov[2][0]}, Fov, e_tno_spin, s_idx, nvir);
                de_tno_ijk[ijk][ts] = prefactor_tno * right;
                if (lambda_requested_) de_tno_left[ijk] += prefactor_tno * left;
            }

            // As in Toth et al., doi:10.1021/acs.jctc.6c00758.
            // Lambda-CCSD(T): the right driving term remains W(T2).
            // Reuse every spatial permutation for W(Lambda2) + V(Lambda1,Lambda2),
            // including F_ia Lambda2 for a non-Brillouin determinant.
            Tensor<double, 3> W_ijk, V_ijk, L_ijk;
            for (int left = 0; left <= (lambda_requested_ || weak_left); ++left) {
                const auto& singles = left ? coulomb.lambda1 : T1;
                Tensor<double, 3> W("W", ntno, ntno, ntno);
                Tensor<double, 3> V("V", ntno, ntno, ntno);
                W.zero();
                V.zero();
                const auto spin_ij = spins[0], spin_k = spins[2];
                // p, q, r index the occupied slots (i,j,k). AAA and BBB share the same equations.
                if (spin_ij == spin_k) {
                    const int perms[][3] = {{0, 1, 2}, {1, 0, 2}, {2, 1, 0}};
                    Tensor<double, 3> W_pqr("W_pqr", ntno, ntno, ntno);
                    Tensor<double, 3> V_pqr("V_pqr", ntno, ntno, ntno);
                    for (const auto& [p, q, r] : perms) {
                        const double sign = p == 0 ? 1.0 : -1.0;
                        auto T_qr = project_T2(ijk, occ[q], occ[r], spin_ij, spin_ij, T2_tno, left);
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            auto T_pm = project_T2(ijk, occ[p], m, spin_ij, spin_ij, T2_tno, left);
                            ::memcpy(&T_l_ab(l, 0, 0), T_pm.data(), ntno2 * sizeof(double));
                        }
                        // -K_p(c,b,d) T_qr(d,a) - K_p(b,c,d) T_qr(a,d) + (jl|kc) t_{il}^{ab} and V_pqr via symbolic ComputeGraph
                        ro_sss_tpl.graph.clear_bindings();
                        ro_sss_tpl.graph.bind_begin();
                        ro_sss_tpl.graph.bind_add("K_ovvv", K_ovvv[p]);
                        ro_sss_tpl.graph.bind_add("T_qr", T_qr);
                        ro_sss_tpl.graph.bind_add("K_ooov_qr", K_ooov[q][r]);
                        ro_sss_tpl.graph.bind_add("K_ooov_rq", K_ooov[r][q]);
                        ro_sss_tpl.graph.bind_add("T_l_ab", T_l_ab);
                        ro_sss_tpl.graph.bind_add("s_p", singles[p]);
                        ro_sss_tpl.graph.bind_add("f_p", F_ov[p]);
                        ro_sss_tpl.graph.bind_add("K_ovov_qr", K_ovov[q][r]);
                        ro_sss_tpl.graph.bind_add("W_pqr", W_pqr);
                        ro_sss_tpl.graph.bind_add("V_pqr", V_pqr);
                        ro_sss_tpl.graph.bind_commit();
                        ro_sss_tpl.graph.execute();
                        cg::axpy(sign, W_pqr, &W);
                        cg::permute("abc <- bac", 1.0, &W, -sign, W_pqr);
                        cg::permute("abc <- cba", 1.0, &W, -sign, W_pqr);
                        cg::axpy(sign, V_pqr, &V);
                        cg::permute("abc <- bac", 1.0, &V, -sign, V_pqr);
                        cg::permute("abc <- cba", 1.0, &V, -sign, V_pqr);
                    }
                } else {
                    // For AAB and BBA, i and j have the same spin.
                    // W^{abc} = (1 - P_ij) W_pij^{abc} + (1 - P_ab) W_pab^{abc}
                    constexpr int r = 2;
                    Tensor<double, 3> T_qm_sk("T_qm_sk", nlmo, ntno, ntno);
                    Tensor<double, 3> T_pm_sk("T_pm_sk", nlmo, ntno, ntno);
                    Tensor<double, 3> W_pij("W_pij", ntno, ntno, ntno);
                    Tensor<double, 3> V_pij("V_pij", ntno, ntno, ntno);
                    for (int p = 0; p < 2; ++p) {
                        const int q = 1 - p;
                        const double sign = p == 0 ? 1.0 : -1.0;
                        auto T_qr = project_T2(ijk, occ[q], occ[r], spin_ij, spin_k, T2_tno, left);
                        auto T_pr = project_T2(ijk, occ[p], occ[r], spin_ij, spin_k, T2_tno, left);
                        for (int l = 0; l < nlmo; ++l) {
                            const int m = lmotriplet_to_lmos_ro_[ijk][l];
                            auto T_pm_ss = project_T2(ijk, occ[p], m, spin_ij, spin_ij, T2_tno, left);
                            ::memcpy(&T_l_ab(l, 0, 0), T_pm_ss.data(), ntno2 * sizeof(double));
                            auto T_qm = project_T2(ijk, occ[q], m, spin_ij, spin_k, T2_tno, left);
                            ::memcpy(&T_qm_sk(l, 0, 0), T_qm.data(), ntno2 * sizeof(double));
                            auto T_pm = project_T2(ijk, occ[p], m, spin_ij, spin_k, T2_tno, left);
                            ::memcpy(&T_pm_sk(l, 0, 0), T_pm.data(), ntno2 * sizeof(double));
                        }
                        // The direct-minus-exchanged blocks already contain all four
                        // P(ij)P(ab) [t_i^a (jb|kc)] terms. Adding an unpermuted copy
                        // would double count one term and break occupied-orbital invariance.
                        ro_ssb_tpl.graph.clear_bindings();
                        ro_ssb_tpl.graph.bind_begin();
                        ro_ssb_tpl.graph.bind_add("K_ovvv_p", K_ovvv[p]);
                        ro_ssb_tpl.graph.bind_add("K_ovvv_q", K_ovvv[q]);
                        ro_ssb_tpl.graph.bind_add("T_qr", T_qr);
                        ro_ssb_tpl.graph.bind_add("T_pr", T_pr);
                        ro_ssb_tpl.graph.bind_add("K_ooov_qr", K_ooov[q][r]);
                        ro_ssb_tpl.graph.bind_add("K_ooov_rp", K_ooov[r][p]);
                        ro_ssb_tpl.graph.bind_add("K_ooov_rq", K_ooov[r][q]);
                        ro_ssb_tpl.graph.bind_add("T_l_ab", T_l_ab);
                        ro_ssb_tpl.graph.bind_add("T_qm_sk", T_qm_sk);
                        ro_ssb_tpl.graph.bind_add("T_pm_sk", T_pm_sk);
                        ro_ssb_tpl.graph.bind_add("s_p", singles[p]);
                        ro_ssb_tpl.graph.bind_add("s_q", singles[q]);
                        ro_ssb_tpl.graph.bind_add("s_r", singles[r]);
                        ro_ssb_tpl.graph.bind_add("f_p", F_ov[p]);
                        ro_ssb_tpl.graph.bind_add("f_q", F_ov[q]);
                        ro_ssb_tpl.graph.bind_add("K_ovov_qr", K_ovov[q][r]);
                        ro_ssb_tpl.graph.bind_add("K_ovov_pr", K_ovov[p][r]);
                        ro_ssb_tpl.graph.bind_add("K_ovov_pq", K_ovov[p][q]);
                        ro_ssb_tpl.graph.bind_add("W_pij", W_pij);
                        ro_ssb_tpl.graph.bind_add("V_pij", V_pij);
                        ro_ssb_tpl.graph.bind_commit();
                        ro_ssb_tpl.graph.execute();
                        cg::axpy(sign, W_pij, &W);
                        cg::axpy(sign, V_pij, &V);
                    }

                    constexpr int p = 0, q = 1;
                    auto T_pq = project_T2(ijk, i, j, spin_ij, spin_ij, T2_tno, left);
                    for (int l = 0; l < nlmo; ++l) {
                        const int m = lmotriplet_to_lmos_ro_[ijk][l];
                        auto T_mk = project_T2(ijk, m, k, spin_ij, spin_k, T2_tno, left);
                        ::memcpy(&T_l_ab(l, 0, 0), T_mk.data(), ntno2 * sizeof(double));
                    }
                    Tensor<double, 3> W_ab("W_ab", ntno, ntno, ntno);
                    cg::einsum("abc <- cbd ; ad", 0.0, &W_ab, 1.0, K_ovvv[r], T_pq);
                    cg::einsum("abc <- la ; lbc", 1.0, &W_ab, -1.0, K_ooov[q][p], T_l_ab);
                    cg::einsum("abc <- lb ; lac", 1.0, &W_ab, -1.0, K_ooov[p][q], T_l_ab);
                    cg::axpy(1.0, W_ab, &W);
                    cg::permute("abc <- bac", 1.0, &W, -1.0, W_ab);
                    cg::einsum("abc <- c ; ab", 1.0, &V, 1.0, F_ov[r], T_pq);
                }
                if (left) {
                    L_ijk = std::move(W);
                    cg::axpy(1.0, V, &L_ijk);
                    L_ijk.set_name(std::string("RO L ") + triple_spin_label(spin) + " " + std::to_string(ijk));
                    triples_spin_enforcer(L_ijk, spin, i, j, k);
                } else {
                    W_ijk = std::move(W);
                    V_ijk = std::move(V);
                }
            }
            W_ijk.set_name(std::string("RO W ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            V_ijk.set_name(std::string("RO V ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            triples_spin_enforcer(W_ijk, spin, i, j, k);
            triples_spin_enforcer(V_ijk, spin, i, j, k);

            // t_ijk^{abc} = W_ijk^{abc} / (F_ii + F_jj + F_kk - F_aa - F_bb - F_cc)
            //             = -W_ijk^{abc} / (F_aa + F_bb + F_cc - F_ii - F_jj - F_kk) via DenominatorFusion ComputeGraph
            Tensor<double, 3> T_ijk(ro_t_amplitude_name(spin, ijk), ntno, ntno, ntno);
            T_ijk.zero();
            const int s0 = static_cast<int>(spins[0]), s1 = static_cast<int>(spins[1]), s2 = static_cast<int>(spins[2]);
            const double f_occ_sum =
                (*F_lmo_spin[s0])(i, i) + (*F_lmo_spin[s1])(j, j) + (*F_lmo_spin[s2])(k, k);
            const double f_occ_third = f_occ_sum / 3.0;
            const int a_end = (spins[0] == SpinCase::Alpha) ? ntno - nsomo : ntno;
            const int b_end = (spins[1] == SpinCase::Alpha) ? ntno - nsomo : ntno;
            const int c_end = (spins[2] == SpinCase::Alpha) ? ntno - nsomo : ntno;
            RuntimeTensor<double> ea("e0", {static_cast<size_t>(ntno)});
            RuntimeTensor<double> eb("e1", {static_cast<size_t>(ntno)});
            RuntimeTensor<double> ec("e2", {static_cast<size_t>(ntno)});
            double min_a = std::numeric_limits<double>::infinity();
            double min_b = std::numeric_limits<double>::infinity();
            double min_c = std::numeric_limits<double>::infinity();
            for (int a = 0; a < ntno; ++a) {
                ea(a) = (a < a_end) ? (F_tno_spin_[s0][ijk](a, a) - f_occ_third) : 1.0;
                eb(a) = (a < b_end) ? (F_tno_spin_[s1][ijk](a, a) - f_occ_third) : 1.0;
                ec(a) = (a < c_end) ? (F_tno_spin_[s2][ijk](a, a) - f_occ_third) : 1.0;
                min_a = std::min(min_a, ea(a));
                min_b = std::min(min_b, eb(a));
                min_c = std::min(min_c, ec(a));
            }
            if (min_a + min_b + min_c > 1.0e-12) {
                ro_t0_upd_tpl.run(W_ijk, ea, eb, ec, T_ijk);
            } else {
                for (int a = 0; a < a_end; ++a) {
                    const double fa = f_occ_sum - F_tno_spin_[s0][ijk](a, a);
                    for (int b = 0; b < b_end; ++b) {
                        const double fab = fa - F_tno_spin_[s1][ijk](b, b);
                        for (int c = 0; c < c_end; ++c) {
                            const double D_ijk_abc = fab - F_tno_spin_[s2][ijk](c, c);
                            T_ijk(a, b, c) = std::fabs(D_ijk_abc) > 1.0e-14 ? W_ijk(a, b, c) / D_ijk_abc : 0.0;
                        }
                    }
                }
            }
            triples_spin_enforcer(T_ijk, spin, i, j, k);

            const double prefactor =
                (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 1.0 / 6.0 : 1.0 / 2.0;
            // E_ijk = p_ijk sum_{abc} (W_ijk^{abc} + V_ijk^{abc}) t_ijk^{abc}
            e_ijk_spin_[ts][ijk] =
                prefactor * (cg::dot(W_ijk, T_ijk) + cg::dot(V_ijk, T_ijk));
            e_ijk_ro_[ijk] += e_ijk_spin_[ts][ijk];
            E_T0 += e_ijk_spin_[ts][ijk];
            if (lambda_requested_ || weak_left) e_ijk_lambda_[ijk] += prefactor * cg::dot(L_ijk, T_ijk);

            if (!save_memory || !triplet_source(ijk)) continue;
            // Jiang Eqs. (109)-(110) and the asymmetric left moment. Verify
            // W, V and L separately after SOMO masking, before releasing the cubes.
            const ROTriplesSpace space(ts, ntno, nsomo);
            const std::array<Tensor<double, 3>*, 3> moments = {&W_ijk, &V_ijk, &L_ijk};
            for (int m = 0; !weak_triplets_[ijk] && m < 2 + lambda_requested_; ++m) {
                auto& X = *moments[m];
                Tensor<double, 1> packed(X.name(), space.size());
                space.transform<false, true>(X, packed);
                if (!moment_reproduced(X, space.expand(packed))) {
                    const std::string name = X.name();
                    packed = Tensor<double, 1>(std::move(X), name, -1);
                }
                moment_words_[ts][ijk][m] = packed.size();
                if (write_intermediates_ro_) save_triples_moment(packed);
                else if (m == 0) W_iajbkc_spin_[ts][ijk] = std::move(packed);
                else if (m == 1) V_iajbkc_spin_[ts][ijk] = std::move(packed);
                else L_iajbkc_spin_[ts][ijk] = std::move(packed);
            }
            if (write_amplitudes_ro_) {
                save_ro_triples_tensor(T_ijk, T_ijk.name());
            } else {
                T_iajbkc_spin_[ts][ijk] = std::move(T_ijk);
            }
        }
    }
    } // end omp parallel
    check_parallel_errors(solve_errors);

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    if (save_memory) {
        size_t words = 0, dense = 0, total = 0;
        for (int ts = 0; ts < 4; ++ts) {
            for (int ijk = 0; ijk < ntriplets; ++ijk) {
                if (weak_triplets_[ijk]) continue;
                if (!active_ijk_spin_[ts][ijk]) continue;
                const size_t n = n_tno_ro_[ijk];
                for (int m = 0; m < 2 + lambda_requested_; ++m) {
                    const size_t count = moment_words_[ts][ijk][m];
                    words += count;
                    dense += count == n * n * n;
                    ++total;
                }
            }
        }
        outfile->Printf("    RO triples moments (%s): %.3f [GiB], %zu of %zu blocks retained dense.\n",
                         write_intermediates_ro_ ? "disk" : "memory", words * sizeof(double) * BYTES_TO_GIB, dense, total);
        outfile->Printf("    RO iterative triples initialization completed in %.2f s\n\n", elapsed);
    } else {
        outfile->Printf("    RO semicanonical (T0) completed in %.2f s\n\n", elapsed);
    }
    // Frozen blocks enter the energy once. Their right amplitudes remain available
    // to every spin permutation, but they have no iterative energy moment.
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        if (!weak_triplets_[ijk]) continue;
        de_lccsd_t_screened_ro_ += e_ijk_ro_[ijk];
        if (frozen_remainder_) frozen_t3_energy_ += e_ijk_lambda_[ijk];
        E_T0 -= e_ijk_ro_[ijk];
        e_ijk_ro_[ijk] = 0.0;
        for (int ts = 0; ts < 4; ++ts) {
            de_lccsd_t_screened_spin_ro_[ts] += e_ijk_spin_[ts][ijk];
            e_ijk_spin_[ts][ijk] = 0.0;
        }
        if (lambda_requested_) {
            de_screened_lambda_ += e_ijk_lambda_[ijk];
            e_ijk_lambda_[ijk] = 0.0;
        }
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
    size_t words = qij_memory_ + qia_memory_ + qab_memory_ + retained_pair_memory();
    for (const auto& blocks : T_ia_spin_)
        for (const auto& t : blocks) words += t.size();
    for (const auto& blocks : T_iajb_spin_)
        for (const auto& t : blocks) words += t.size();
    if (schur_) {
        for (const auto& blocks : T_iajb_large_spin_)
            for (const auto& t : blocks) words += t.size();
    }
    for (const auto& blocks : lambda_ia_spin_)
        for (const auto& t : blocks) words += t.size();
    for (const auto& blocks : lambda_iajb_spin_)
        for (const auto& t : blocks) words += t.size();
    if (schur_) {
        for (const auto& blocks : lambda_iajb_large_spin_)
            for (const auto& t : blocks) words += t.size();
    }
    for (const auto& blocks : T_iajb_srolmp2_spin_)
        for (const auto& t : blocks) words += t.size();
    words += C_lmo_.size() + C_lmo_previous_.size() + C_pao_.size() + S_pao_.size() +
             F_pao_.size() + F_pao_a_.size() + F_pao_b_.size() +
             F_lmo_.size() + F_lmo_a_.size() + F_lmo_b_.size() + F_lmo_pao_.size() +
             F_ao_.size() + F_reference_a_.size() + F_reference_b_.size() +
             full_metric_.size() + DOI_ij_.size() + DOI_iu_.size() + DOI_uv_.size() +
             dipole_pair_e_.size() + dipole_pair_e_bound_.size();
    std::unordered_set<SharedMatrix> counted;
    counted.insert({er_thc_x_ao_, er_thc_Z_});
    // AO reference data can be shared with the wavefunction above.
    counted.insert({reference_wavefunction_->Ca(), reference_wavefunction_->Cb(),
                    reference_wavefunction_->Fa(), reference_wavefunction_->Fb(),
                    reference_wavefunction_->Da(), reference_wavefunction_->Db(),
                    reference_wavefunction_->S(), reference_wavefunction_->H()});
    for (const auto& matrix : counted)
        if (matrix)
            for (int h = 0; h < matrix->nirrep(); ++h) words += matrix->size(h);
    // The inherited baseline includes CCSD integrals but precedes the TNO build.
    if (is_post_ccsd_t()) words = std::max(words, ccsd_baseline_memory_doubles_);
    for (const auto& X : X_tno_ro_) words += X.size();
    for (const auto& blocks : F_tno_spin_)
        for (const auto& F : blocks) words += F.size();
    return words;
}

size_t RO_DLPNOCCSD_T::ro_triples_init_workspace(bool correct_tno) const {
    size_t maximum = 0;
    for (int ijk = 0; ijk < static_cast<int>(n_tno_ro_.size()); ++ijk) {
        const size_t n = n_tno_ro_[ijk];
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
        // Also allow a packed moment and its dense exchange check.
        const bool left_moment = lambda_requested_ || (frozen_remainder_ && weak_triplets_[ijk]);
        const size_t moments = (left_moment ? 14 : 12) * n * n * n +
                               (left_moment ? 2 : 1) * (13 * l + 36) * n * n +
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
    write_amplitudes_ro_ = !is_post_ccsd_t() && options_.get_bool("WRITE_TRIPLES_AMPLITUDES");
    if (is_post_ccsd_t() && options_.get_bool("WRITE_TRIPLES_AMPLITUDES"))
        outfile->Printf("    Warning: CCSDT and higher require in-core T3. Ignoring WRITE_TRIPLES_AMPLITUDES.\n");

    const size_t integral_memory = qij_memory_ + qia_memory_ + qab_memory_;
    const size_t fixed_memory = ro_triples_fixed_memory()
                                + 4 * n_tno_ro_.size() * sizeof(std::array<size_t, 3>) / sizeof(double);
    // Preflight must cover a dense fallback in every active spin block.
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
    const size_t workers = std::min(nthreads, n_tno_ro_.size());
    const size_t workspace_memory = std::max(checked_mul_size(workers, iteration_workspace),
                                             checked_mul_size(toggle_memory_ ? 1 : workers, init_workspace));
    // The two bare LMO-PAO blocks are local to compute_ro_lccsd_t0().
    const size_t fock_workspace = 2 * static_cast<size_t>(nalpha_ - nfrzc()) * C_pao_.dim(1);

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
    if (toggle_memory_ && !is_post_ccsd_t() && !write_amplitudes_ro_ && resident_memory > max_words) {
        write_amplitudes_ro_ = true;
        resident_memory -= t_memory;
    }
    if ((toggle_memory_ || is_post_ccsd_t()) && resident_memory > max_words)
        throw PSIEXCEPTION("Too little memory for the RO-DLPNO-(T) intermediates");

    outfile->Printf("\n  ==> RO-DLPNO-(T) Memory Requirements <==\n\n");
    outfile->Printf("    Active spin-resolved T cubes : %zu\n", active_spin_blocks);
    outfile->Printf("    Integral storage              : %8.3f [GiB]\n", integral_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Resident orbitals/amplitudes   : %8.3f [GiB]\n",
                    (fixed_memory - integral_memory) * DOUBLES_TO_GIB);
    outfile->Printf("    W (dense upper bound)         : %8.3f [GiB]\n", w_memory * DOUBLES_TO_GIB);
    outfile->Printf("    V and Lambda (upper bound)    : %8.3f [GiB]\n", v_memory * DOUBLES_TO_GIB);
    outfile->Printf("    T amplitudes                  : %8.3f [GiB]\n", t_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Initialization/iteration work : %8.3f [GiB] (%zu iteration threads)\n",
                    (workspace_memory + fock_workspace) * DOUBLES_TO_GIB, workers);
    outfile->Printf("    All-in-core requirement       : %8.3f [GiB]\n", all_in_core_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Selected resident memory      : %8.3f [GiB]\n", resident_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Automatic memory limit (90%%)  : %8.3f [GiB]\n", 0.9 * memory_ * BYTES_TO_GIB);
    outfile->Printf("    Total memory available        : %8.3f [GiB]\n\n", memory_ * BYTES_TO_GIB);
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
    if (lambda_requested_ || frozen_remainder_) e_ijk_lambda_.assign(ntriplets, 0.0);

    double E_T = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : E_T)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        if (weak_triplets_[ijk]) continue;
        const int ntno = n_tno_ro_[ijk];
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            Tensor<double, 3> T_disk;
            auto& T_ijk = write_amplitudes_ro_ ? (T_disk = load_ro_triples_tensor(ro_t_amplitude_name(spin, ijk), ntno))
                                               : T_iajbkc_spin_[ts][ijk];
            // E_ijk = p_ijk (<W,T> + <V,T>), E_ijk^L = p_ijk <L,T>.
            // Project T once for all three moments. Its full residual is unchanged.
            const ROTriplesSpace space(ts, ntno, nalpha_ - nbeta_);
            Tensor<double, 1> T;
            const auto& lengths = moment_words_[ts][ijk];
            if (lengths[0] != T_ijk.size() || lengths[1] != T_ijk.size() ||
                (lambda_requested_ && lengths[2] != T_ijk.size())) {
                T = Tensor<double, 1>("B^T T3", space.size());
                space.transform<false, true>(T_ijk, T);
            }
            const TensorView<double, 1> T_dense(T_ijk.data(), einsums::Dim<1>{T_ijk.size()});
            const std::string label = std::string(triple_spin_label(spin)) + " " + std::to_string(ijk);
            constexpr std::array<const char*, 3> names = {"RO W ", "RO V ", "RO L "};
            std::array<double, 3> energy{};
            for (int m = 0; m < 2 + lambda_requested_; ++m) {
                const size_t words = lengths[m];
                if (!words) continue;
                Tensor<double, 1> disk;
                const auto& X = write_intermediates_ro_ ? (disk = load_triples_moment(names[m] + label, words))
                              : m == 0 ? W_iajbkc_spin_[ts][ijk]
                              : m == 1 ? V_iajbkc_spin_[ts][ijk] : L_iajbkc_spin_[ts][ijk];
                energy[m] = words == T_ijk.size() ? cg::dot(X, T_dense) : cg::dot(X, T);
            }
            const double prefactor = space.same ? 1.0 / 6.0 : 1.0 / 2.0;
            e_ijk_spin_[ts][ijk] = prefactor * (energy[0] + energy[1]);
            e_ijk_ro_[ijk] += e_ijk_spin_[ts][ijk];
            E_T += e_ijk_spin_[ts][ijk];
            if (lambda_requested_) e_ijk_lambda_[ijk] += prefactor * energy[2];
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
    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const double F_cut = options_.get_double("F_CUT_T");
    const std::array<FockNeighbors, 2> fock_neighbors{
        off_diagonal_fock(F_lmo_a_, naocc, F_cut), off_diagonal_fock(F_lmo_b_, nbocc, F_cut)};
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
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        triplets_by_color[(i + j + k) % naocc].push_back(ijk);
    }

    if (!write_amplitudes_ro_) {
        for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T_iajbkc_spin_[ts]);
    }
    for (int s = 0; s < 2; ++s) prime_tensor_liveness_tokens(F_tno_spin_[s]);

    // Reusable per-thread symbolic ComputeGraph for RO-LCCSD(T) spin-dependent virtual Fock action:
    //   R_ijk += F_ad * T + F_bd * T + F_cd * T, keyed by TripleSpinCase so same-spin axes share 1 Fock slot.
    struct RoTripletFockActionGraph {
        cg::Graph graph{"ro_t_fock_tpl"};
        bool mixed = false;
        Tensor<double, 2> Fa{"Fa", 1, 1};
        Tensor<double, 2> Fb{"Fb", 1, 1};
        Tensor<double, 3> T_in{"T_in", 1, 1, 1};
        Tensor<double, 3> R_io{"R_io", 1, 1, 1};

        explicit RoTripletFockActionGraph(TripleSpinCase spin) {
            const auto sp = get_spin_triple(spin);
            mixed = !(sp[0] == sp[1] && sp[1] == sp[2]);
            const Tensor<double, 2>& F0 = (!mixed || sp[0] == SpinCase::Alpha) ? Fa : Fb;
            const Tensor<double, 2>& F1 = (!mixed || sp[1] == SpinCase::Alpha) ? Fa : Fb;
            const Tensor<double, 2>& F2 = (!mixed || sp[2] == SpinCase::Alpha) ? Fa : Fb;
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum("abc <- ad ; dbc", 1.0, &R_io, 1.0, F0, T_in);
                cg::einsum("abc <- bd ; adc", 1.0, &R_io, 1.0, F1, T_in);
                cg::einsum("abc <- cd ; abd", 1.0, &R_io, 1.0, F2, T_in);
            }
            graph.annotate_dims(Fa, {"ntno", "ntno"});
            if (mixed) graph.annotate_dims(Fb, {"ntno", "ntno"});
            graph.annotate_dims(T_in, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(R_io, {"ntno", "ntno", "ntno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    // Shared residual evaluation for RO-LCCSD(T), reused by both the colored sweep and the
    // unscreened fixed-state residual check on tentative convergence.
    auto eval_ro_triplet_residual = [&](int ijk, TripleSpinCase spin, const Tensor<double, 3>& T_ijk,
                                        Tensor<double, 3>& R_ijk,
                                        std::array<std::unique_ptr<RoTripletFockActionGraph>, 4>& fock_tpls) {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const std::array<int, 3> occ = {i, j, k};
        const int ntno = n_tno_ro_[ijk];
        const int ts = static_cast<int>(spin);
        const auto spins = get_spin_triple(spin);

        const ROTriplesSpace space(ts, ntno, nalpha_ - nbeta_);
        const std::string label = std::string("RO W ") + triple_spin_label(spin) + " " + std::to_string(ijk);
        Tensor<double, 1> disk;
        const auto& W = write_intermediates_ro_ ? (disk = load_triples_moment(label, moment_words_[ts][ijk][0]))
                                                : W_iajbkc_spin_[ts][ijk];
        if (W.size() == space.size()) {
            R_ijk = space.expand(W);
        } else {
            R_ijk = Tensor<double, 3>("RO W", ntno, ntno, ntno);
            std::copy_n(W.data(), W.size(), R_ijk.data());
        }
        R_ijk.set_name("RO triples residual");

        // R_ijk^{abc} = W_ijk^{abc} - (F_ii + F_jj + F_kk) t_ijk^{abc}
        //             + sum_d (F_ad t_ijk^{dbc} + F_bd t_ijk^{adc} + F_cd t_ijk^{abd})
        // Full spin-dependent virtual Fock action in the common RO TNO basis, without spin averaging.
        // Its diagonal gives the T0 denominator;
        // retaining the off-diagonal part makes the iterative result invariant to the common spatial basis.
        const double F_ii_jj_kk = (*F_lmo_spin[static_cast<int>(spins[0])])(i, i) +
                                  (*F_lmo_spin[static_cast<int>(spins[1])])(j, j) +
                                  (*F_lmo_spin[static_cast<int>(spins[2])])(k, k);
        if (!fock_tpls[ts]) {
            fock_tpls[ts] = std::make_unique<RoTripletFockActionGraph>(spin);
        }
        auto& ftpl = *fock_tpls[ts];
        ftpl.graph.clear_bindings();
        ftpl.graph.bind_begin();
        if (ftpl.mixed) {
            ftpl.graph.bind_add("Fa", F_tno_spin_[0][ijk]);
            ftpl.graph.bind_add("Fb", F_tno_spin_[1][ijk]);
        } else {
            ftpl.graph.bind_add("Fa", F_tno_spin_[static_cast<int>(spins[0])][ijk]);
        }
        ftpl.graph.bind_add("T_in", T_ijk);
        ftpl.graph.bind_add("R_io", R_ijk);
        ftpl.graph.bind_commit();
        ftpl.graph.execute();
        cg::axpy(-F_ii_jj_kk, T_ijk, &R_ijk);

        // R_ijk^{abc} -= sum_{l != i} F_li t_ljk^{abc} + sum_{l != j} F_lj t_ilk^{abc}
        //              + sum_{l != k} F_lk t_ijl^{abc}
        // S_{ijk,lmn} transforms each neighboring amplitude into the TNOs of ijk.
        const bool is_mixed = (spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA);
        for (int axis = 0; axis < 3; ++axis) {
            const int s = static_cast<int>(spins[axis]);
            for (const auto& [l, F_lp] : fock_neighbors[s][occ[axis]]) {
                auto occ_l = occ;
                occ_l[axis] = l;
                const size_t key = triplet_key(occ_l[0], occ_l[1], occ_l[2], naocc);
                const int lmn = domain_index(i_j_k_to_ijk_spin_[ts], key);
                if (lmn == -1) continue;

                Tensor<double, 3> T_lmn_disk;
                const Tensor<double, 3>& T_lmn =
                    write_amplitudes_ro_
                        ? (T_lmn_disk = load_ro_triples_tensor(ro_t_amplitude_name(spin, lmn), n_tno_ro_[lmn]))
                        : T_iajbkc_spin_[ts][lmn];
                auto S_ijk_lmn = tensor_overlap(
                    X_tno_ro_[ijk],
                    subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], lmotriplet_to_paos_ro_[lmn]),
                    X_tno_ro_[lmn], "S_ijk_lmn");
                auto T_lmn_ijk = is_mixed
                                     ? matmul_3d_permuted(T_lmn, S_ijk_lmn, n_tno_ro_[lmn], ntno,
                                                          occ_l[0] > occ_l[1] ? 1 : 0,
                                                          occ_l[0] > occ_l[1] ? 0 : 1, 2)
                                     : matmul_3d_permuted(T_lmn, S_ijk_lmn, n_tno_ro_[lmn], ntno,
                                                          occ_l[0], occ_l[1], occ_l[2]);
                cg::axpy(-F_lp, T_lmn_ijk, &R_ijk);
            }
        }
        triples_spin_enforcer(R_ijk, spin, i, j, k);
    };

    const double e_tol = options_.get_double("E_CONVERGENCE");
    const double r_tol = options_.get_double("R_CONVERGENCE");
    // OpenMP workers reset distinct flags concurrently. Packed vector<bool> would share words.
    std::array<std::vector<uint8_t>, 4> force_unscreened;
    for (auto& flags : force_unscreened) flags.assign(ntriplets, false);

    while (!(energy_converged && residual_converged)) {
        const auto iteration_start = std::chrono::steady_clock::now();
        std::array<std::vector<double>, 4> R_ijk_rms;
        for (auto& residuals : R_ijk_rms) residuals.assign(ntriplets, 0.0);
        int active_count = 0;
        int skipped_count = 0;
        OmpFirstError omp_err;

#pragma omp parallel reduction(+ : active_count, skipped_count)
        {
            std::array<std::unique_ptr<RoTripletFockActionGraph>, 4> fock_tpls;
            DlpnoRoTripletUpdateGraph upd_tpl;
            for (const auto& triplets : triplets_by_color) {
                // The implicit barrier makes the updated amplitudes available to the next color.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(triplets.size()); ++rank) {
                    if (omp_err.has_error()) continue;
                    const int ijk = triplets[rank];
                    const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                    const int ntno = n_tno_ro_[ijk];

                    for (const TripleSpinCase spin : kTripleSpins) {
                        if (omp_err.has_error()) break;
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        if (iteration > 1 && !force_unscreened[ts][ijk] &&
                            std::fabs(e_ijk_spin_[ts][ijk] - e_ijk_spin_old[ts][ijk]) <
                                std::fabs(e_ijk_spin_old[ts][ijk] * t_cut_iter)) {
                            ++skipped_count;
                            continue;
                        }
                        ++active_count;
                        force_unscreened[ts][ijk] = false;

                        try {
                            Tensor<double, 3> T_disk;
                            Tensor<double, 3>& T_ijk =
                                write_amplitudes_ro_
                                    ? (T_disk = load_ro_triples_tensor(ro_t_amplitude_name(spin, ijk), ntno))
                                    : T_iajbkc_spin_[ts][ijk];

                            Tensor<double, 3> R_ijk;
                            eval_ro_triplet_residual(ijk, spin, T_ijk, R_ijk, fock_tpls);

                            const auto spins = get_spin_triple(spin);
                            const auto& F_ad = F_tno_spin_[static_cast<int>(spins[0])][ijk];
                            const auto& F_bd = F_tno_spin_[static_cast<int>(spins[1])][ijk];
                            const auto& F_cd = F_tno_spin_[static_cast<int>(spins[2])][ijk];
                            const double F_ii_jj_kk = (*F_lmo_spin[static_cast<int>(spins[0])])(i, i) +
                                                      (*F_lmo_spin[static_cast<int>(spins[1])])(j, j) +
                                                      (*F_lmo_spin[static_cast<int>(spins[2])])(k, k);

                            const int a_end = (spins[0] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const int b_end = (spins[1] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const int c_end = (spins[2] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const size_t nabc = static_cast<size_t>(a_end) * b_end * c_end;
                            const double R_ijk_squared = cg::dot(R_ijk, R_ijk);
                            if (!std::isfinite(R_ijk_squared)) {
                                omp_err.record_message("Nonfinite residual in RO-LCCSD(T) for spin " +
                                                       std::string(triple_spin_label(spin)) + " triplet " +
                                                       std::to_string(ijk) + ".");
                                break;
                            }

                            const double f_occ_third = F_ii_jj_kk / 3.0;
                            RuntimeTensor<double> ea("e0", {static_cast<size_t>(ntno)});
                            RuntimeTensor<double> eb("e1", {static_cast<size_t>(ntno)});
                            RuntimeTensor<double> ec("e2", {static_cast<size_t>(ntno)});
                            double min_a = std::numeric_limits<double>::infinity();
                            double min_b = std::numeric_limits<double>::infinity();
                            double min_c = std::numeric_limits<double>::infinity();
                            bool finite_e = std::isfinite(F_ii_jj_kk);
                            for (int a = 0; a < ntno; ++a) {
                                ea(a) = (a < a_end) ? (F_ad(a, a) - f_occ_third) : 1.0;
                                eb(a) = (a < b_end) ? (F_bd(a, a) - f_occ_third) : 1.0;
                                ec(a) = (a < c_end) ? (F_cd(a, a) - f_occ_third) : 1.0;
                                finite_e = finite_e && std::isfinite(ea(a)) && std::isfinite(eb(a)) && std::isfinite(ec(a));
                                min_a = std::min(min_a, ea(a));
                                min_b = std::min(min_b, eb(a));
                                min_c = std::min(min_c, ec(a));
                            }
                            if (finite_e && min_a + min_b + min_c > 1.0e-12) {
                                upd_tpl.run(R_ijk, ea, eb, ec, T_ijk);
                            } else {
                                for (int a = 0; a < a_end; ++a) {
                                    const double fa = F_ad(a, a) - F_ii_jj_kk;
                                    for (int b = 0; b < b_end; ++b) {
                                        const double fab = fa + F_bd(b, b);
                                        for (int c = 0; c < c_end; ++c) {
                                            const double D_abc_ijk = fab + F_cd(c, c);
                                            if (std::isfinite(D_abc_ijk) && std::fabs(D_abc_ijk) > 1.0e-14) {
                                                T_ijk(a, b, c) -= R_ijk(a, b, c) / D_abc_ijk;
                                            }
                                        }
                                    }
                                }
                            }
                            triples_spin_enforcer(T_ijk, spin, i, j, k);
                            R_ijk_rms[ts][ijk] = nabc == 0 ? 0.0 : std::sqrt(R_ijk_squared / nabc);

                            if (write_amplitudes_ro_) {
                                save_ro_triples_tensor(T_ijk, ro_t_amplitude_name(spin, ijk));
                            }
                        } catch (const std::exception& e) {
                            omp_err.record("RO-LCCSD(T) iteration failed for spin " +
                                               std::string(triple_spin_label(spin)) + " triplet " +
                                               std::to_string(ijk) + " (ntno=" + std::to_string(ntno) + ")",
                                           e);
                        } catch (...) {
                            omp_err.record_unknown("RO-LCCSD(T) iteration failed for spin " +
                                                   std::string(triple_spin_label(spin)) + " triplet " +
                                                   std::to_string(ijk));
                        }
                    }
                }
            }
        }
        omp_err.rethrow_if_failed();

        const double E_T_old = E_T;
        e_ijk_spin_old = e_ijk_spin_;
        const double old_lambda = std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        E_T = compute_ro_t_iteration_energy();
        const double new_lambda = std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);

        double max_residual = 0.0;
        for (const auto& residuals : R_ijk_rms)
            for (const double value : residuals) max_residual = std::max(max_residual, value);
        if (!std::isfinite(E_T) || !std::isfinite(new_lambda) || !std::isfinite(max_residual)) {
            throw PSIEXCEPTION("Nonfinite energy or residual encountered in RO-LCCSD(T) iterations.");
        }

        energy_converged = std::fabs(E_T - E_T_old) < e_tol;
        energy_converged &= std::fabs(new_lambda - old_lambda) < e_tol;
        residual_converged = max_residual < r_tol;
        const double iter_elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - iteration_start).count();
        outfile->Printf("  @RO-LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8.2f\n", iteration, E_T,
                        E_T - E_T_old, max_residual, iter_elapsed);

        // On tentative convergence, evaluate an unscreened, read-only residual at this fixed
        // amplitude state across all active spin triplets.
        if (energy_converged && residual_converged && ntriplets > 0) {
            std::array<std::vector<double>, 4> R_check_rms;
            for (auto& residuals : R_check_rms) residuals.assign(ntriplets, 0.0);
            OmpFirstError check_err;
#pragma omp parallel
            {
                std::array<std::unique_ptr<RoTripletFockActionGraph>, 4> fock_tpls;
#pragma omp for schedule(dynamic, 1)
                for (int ijk = 0; ijk < ntriplets; ++ijk) {
                    if (weak_triplets_[ijk]) continue;
                    if (check_err.has_error()) continue;
                    const int ntno = n_tno_ro_[ijk];
                    for (const TripleSpinCase spin : kTripleSpins) {
                        if (check_err.has_error()) break;
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        try {
                            Tensor<double, 3> T_disk;
                            const Tensor<double, 3>& T_ijk =
                                write_amplitudes_ro_
                                    ? (T_disk = load_ro_triples_tensor(ro_t_amplitude_name(spin, ijk), ntno))
                                    : T_iajbkc_spin_[ts][ijk];
                            Tensor<double, 3> R_ijk;
                            eval_ro_triplet_residual(ijk, spin, T_ijk, R_ijk, fock_tpls);
                            const auto spins = get_spin_triple(spin);
                            const int a_end = (spins[0] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const int b_end = (spins[1] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const int c_end = (spins[2] == SpinCase::Alpha) ? ntno - nsomo : ntno;
                            const size_t nabc = static_cast<size_t>(a_end) * b_end * c_end;
                            const double r_sq = cg::dot(R_ijk, R_ijk);
                            if (!std::isfinite(r_sq)) {
                                check_err.record_message("Nonfinite unscreened residual in RO-LCCSD(T) for spin " +
                                                         std::string(triple_spin_label(spin)) + " triplet " +
                                                         std::to_string(ijk) + ".");
                                break;
                            }
                            R_check_rms[ts][ijk] = nabc == 0 ? 0.0 : std::sqrt(r_sq / nabc);
                        } catch (const std::exception& e) {
                            check_err.record("RO-LCCSD(T) unscreened check failed for spin " +
                                                 std::string(triple_spin_label(spin)) + " triplet " +
                                                 std::to_string(ijk),
                                             e);
                        } catch (...) {
                            check_err.record_unknown("RO-LCCSD(T) unscreened check failed for triplet " +
                                                     std::to_string(ijk));
                        }
                    }
                }
            }
            check_err.rethrow_if_failed();

            double max_checked_rms = 0.0;
            int worst_ijk = 0;
            TripleSpinCase worst_spin = TripleSpinCase::AAA;
            int reactivated = 0;
            for (const TripleSpinCase spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                const auto spins = get_spin_triple(spin);
                for (int ijk = 0; ijk < ntriplets; ++ijk) {
                    if (weak_triplets_[ijk]) continue;
                    if (!active_ijk_spin_[ts][ijk]) continue;
                    if (R_check_rms[ts][ijk] > max_checked_rms) {
                        max_checked_rms = R_check_rms[ts][ijk];
                        worst_ijk = ijk;
                        worst_spin = spin;
                    }
                    if (R_check_rms[ts][ijk] >= r_tol) {
                        ++reactivated;
                        force_unscreened[ts][ijk] = true;
                        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                        const std::array<int, 3> occ = {i, j, k};
                        for (int axis = 0; axis < 3; ++axis) {
                            const int s = static_cast<int>(spins[axis]);
                            for (const auto& [l, f] : fock_neighbors[s][occ[axis]]) {
                                auto occ_l = occ;
                                occ_l[axis] = l;
                                const int lmn = domain_index(i_j_k_to_ijk_spin_[ts],
                                                             triplet_key(occ_l[0], occ_l[1], occ_l[2], naocc));
                                if (lmn != -1) force_unscreened[ts][lmn] = true;
                            }
                        }
                    }
                }
            }
            if (reactivated > 0) {
                max_residual = max_checked_rms;
                residual_converged = false;
                outfile->Printf(
                    "    Unscreened residual check: active=%d skipped=%d reactivated=%d max_R=%.3e (%s triplet %d) -> resuming\n",
                    active_count, skipped_count, reactivated, max_checked_rms, triple_spin_label(worst_spin),
                    worst_ijk);
            } else {
                outfile->Printf(
                    "    Unscreened residual check passed: active=%d skipped=%d reactivated=0 max_R=%.3e (%s triplet %d)\n",
                    active_count, skipped_count, max_checked_rms, triple_spin_label(worst_spin), worst_ijk);
            }
        }

        if (!(energy_converged && residual_converged) && iteration >= max_iterations) {
            throw ConvergenceError<int>("RO-DLPNO-CCSD(T)", max_iterations, residual_converged ? e_tol : r_tol,
                                        residual_converged ? std::max(std::abs(E_T - E_T_old), std::abs(new_lambda - old_lambda)) : max_residual,
                                        __FILE__, __LINE__);
        }
        ++iteration;
    }

    timer_off("RO LCCSD(T) Iterations");
    return E_T;
}


// Use large pair densities, doubles, and (when active) left doubles for (T) and (Q).
// Diagonal singles and iterative CCSDT/CCSDTQ residuals remain in their original small PNO spaces.
void RO_DLPNOCCSD_T::swap_ro_pair_space() {
    if (!schur_) return;
    X_pno_.swap(X_pno_large_);
    T_iajb_spin_.swap(T_iajb_large_spin_);
    if (lambda_requested_) lambda_iajb_spin_.swap(lambda_iajb_large_spin_);
    for (size_t ij = 0; ij < n_pno_.size(); ++ij) n_pno_[ij] = static_cast<int>(X_pno_[ij].dim(1));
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
        diagonal_fock_.clear();
        diagonal_sources_.clear();
        rho_Q_.clear();
        triplet_density_.clear();
        quadruplet_density_.clear();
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
        for (auto& block : Fki_tilde_spin_) block = Tensor<double, 2>();
        K_iajb_.clear();
        T_iajb_.clear();
        Tt_iajb_.clear();
        T_ia_.clear();
        for (auto& block : T_iajb_srolmp2_spin_) block.clear();
        Fkj_ = Tensor<double, 2>();
    }

    ScopedPsioFile triples_psio(psio_, PSIF_DLPNO_TRIPLES, PSIO_OPEN_NEW, false);
    ro_print_header();

    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    frozen_t3_energy_ = 0.0;
    de_lccsd_t_screened_ro_ = de_screened_lambda_ = 0.0;
    de_lccsd_t_screened_spin_ro_.fill(0.0);
    ro_triples_sparsity();
    const bool t0_only = !full_triples_follow && options_.get_bool("T0_APPROXIMATION");
    const bool correct_tno = !full_triples_follow && options_.get_bool("DLPNO_TNO_CORRECTION");
    std::array<double, 4> de_tno_spin{};
    std::array<double, 4> E_T_final_spin{};
    double E_T0 = 0.0;
    double E_lambda = 0.0;

    if (full_triples_follow) {
        // Full open-shell triples iterate directly in the T_CUT_TNO_FULL space without
        // evaluating a separate tight-TNO (T0) truncation-error pass.
        const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");
        outfile->Printf("\n  ==> Computing Iterative RO-DLPNO-(T) Initial Guess for Full Triples <==\n\n");
        outfile->Printf("     T_CUT_TNO set to %6.3e for iterative RO-CCSDT triplets\n\n", t_cut_tno_full);
        ro_tno_transform(t_cut_tno_full);
        timer_on("RO-DLPNO-CCSDT : Estimate Memory");
        estimate_ccsdt_memory();
        timer_off("RO-DLPNO-CCSDT : Estimate Memory");
        ro_estimate_memory();

        E_T0 = compute_ro_lccsd_t0(true);
        E_T_ro_ = ro_lccsd_t_iterations();
        if (lambda_requested_)
            E_lambda = de_screened_lambda_ + std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        e_lccsd_t_ro_ = e_lccsd_ + E_T_ro_ + de_lccsd_t_screened_ro_;
        for (int ts = 0; ts < 4; ++ts) {
            E_T_final_spin[ts] = de_lccsd_t_screened_spin_ro_[ts];
            for (const double energy : e_ijk_spin_[ts]) E_T_final_spin[ts] += energy;
        }
        outfile->Printf("    RO-DLPNO-(T0) at T_CUT_TNO_FULL:    %16.12f\n", E_T0);
        outfile->Printf("    RO-DLPNO-(T)  at T_CUT_TNO_FULL:    %16.12f\n", E_T_ro_);
        outfile->Printf("    Net iterative triples increment:    %16.12f\n\n", E_T_ro_ - E_T0);
    } else {
        TensorOrbitalEigenpairs tno_cache;
        ro_tno_transform(t_cut_tno, t0_only ? nullptr : &tno_cache);
        size_t tno_cache_words = 0;
        for (const auto& [X_tno_ijk, tno_occ] : tno_cache)
            if (X_tno_ijk) tno_cache_words += X_tno_ijk->size() + tno_occ->size();
        E_T0 = compute_ro_lccsd_t0(false, correct_tno ? &de_tno_spin : nullptr, tno_cache_words);

        E_lambda = de_screened_lambda_ + std::accumulate(e_ijk_lambda_.begin(), e_ijk_lambda_.end(), 0.0);
        for (int ts = 0; ts < 4; ++ts) {
            E_T_final_spin[ts] = de_lccsd_t_screened_spin_ro_[ts];
            for (const double energy : e_ijk_spin_[ts]) E_T_final_spin[ts] += energy;
        }
        e_lccsd_t_ro_ = e_lccsd_ + E_T0 + de_lccsd_t_screened_ro_;

        if (!t0_only && has_active_triplets()) {
            outfile->Printf("\n  ==> Computing Full Iterative RO-DLPNO-(T) <==\n\n");
            ro_sort_triplets(E_T0);
            ro_tno_transform(t_cut_tno, &tno_cache);
            ro_estimate_memory();

            const double E_T0_crude = compute_ro_lccsd_t0(true);
            e_lccsd_t_ro_ += de_lccsd_t_screened_ro_;
            E_lambda += de_screened_lambda_;
            for (int ts = 0; ts < 4; ++ts) E_T_final_spin[ts] += de_lccsd_t_screened_spin_ro_[ts];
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
    }

    // Keep the converged spin blocks in memory and release the perturbative intermediates.
    if (full_triples_follow) {
        for (int ts = 0; ts < 4; ++ts) {
            W_iajbkc_spin_[ts].clear();
            V_iajbkc_spin_[ts].clear();
            L_iajbkc_spin_[ts].clear();
            moment_words_[ts].clear();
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
    if (frozen_remainder_) set_scalar_variable("DLPNO FROZEN TRIPLES REMAINDER ENERGY", frozen_t3_energy_);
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
    triples_psio.close(false);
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

constexpr std::array<const char*, 6> kROTriplesPermStrs = {"abc", "acb", "bac", "bca", "cab", "cba"};

const char* ro_triples_perm_order(TripleSpinCase spin, int p, int q, int r) {
    if (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) {
        return DLPNOCCSDT::triples_perm_order(p, q, r);
    }
    return (p > q) ? "bac" : "abc";
}

int ro_perm_to_idx(const char* s) {
    if (s[0] == 'a') return (s[1] == 'b') ? 0 : 1;
    if (s[0] == 'b') return (s[1] == 'a') ? 2 : 3;
    return (s[1] == 'a') ? 4 : 5;
}

}  // namespace

// Fermionic antisymmetry projector for spin-resolved triples tensors (open-shell analogue of
// closed-shell triples_spin_desummation(triples_spin_summation(...)) in triples.cc):
//   AAA / BBB: A_{abc} X = (1/6)(X_abc - X_acb - X_bac + X_bca + X_cab - X_cba)
//   AAB / BBA: A_{ab}  X = (1/2)(X_abc - X_bac)
// Exact identity on canonical tensors; suppresses Pauli-forbidden symmetric PNO/TNO truncation
// artifacts that otherwise flip the sign of the 1-body Fock operator under the 3-term P(a/bc).
void RO_DLPNOCCSDT::antisymmetrize_ro_t3(Tensor<double, 3>& X, TripleSpinCase spin) const {
    const size_t n = X.dim(0);
    Tensor<double, 3> X_asym("RO T3 asym", n, n, n);
    if (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) {
        constexpr double inv6 = 1.0 / 6.0;
        cg::permute("abc <- abc", 0.0, &X_asym,  inv6, X);
        cg::permute("abc <- acb", 1.0, &X_asym, -inv6, X);
        cg::permute("abc <- bac", 1.0, &X_asym, -inv6, X);
        cg::permute("abc <- bca", 1.0, &X_asym,  inv6, X);
        cg::permute("abc <- cab", 1.0, &X_asym,  inv6, X);
        cg::permute("abc <- cba", 1.0, &X_asym, -inv6, X);
    } else {
        cg::permute("abc <- abc", 0.0, &X_asym,  0.5, X);
        cg::permute("abc <- bac", 1.0, &X_asym, -0.5, X);
    }
    // Copy in-place so DIIS-bound tensor storage addresses remain stable across iterations.
    cg::axpby(1.0, X_asym, 0.0, &X);
}

// Fermionic antisymmetry projector for same-spin (AA / BB) strong-pair doubles:
//   X_{ii}^{ab} = 0,  X_{ij}^{ab} = -X_{ij}^{ba} = -X_{ji}^{ab}
void RO_DLPNOCCSDT::antisymmetrize_same_spin_doubles(std::vector<Tensor<double, 2>>& X_iajb) const {
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1 || X_iajb[ij].size() == 0) continue;
        if (i == j) {
            X_iajb[ij].zero();
        } else if (i < j) {
            const int ji = i_j_to_ij_[j][i];
            const int npno = n_pno_[ij];
            Tensor<double, 2> X_asym("X_asym", npno, npno);
            cg::permute("ab <- ab", 0.0, &X_asym, 1.0, X_iajb[ij]);
            cg::permute("ab <- ba", 1.0, &X_asym, -1.0, X_iajb[ij]);
            if (ji != -1 && i_j_to_ij_strong_[j][i] != -1 && X_iajb[ji].size() > 0) {
                cg::permute("ab <- ab", 1.0, &X_asym, -1.0, X_iajb[ji]);
                cg::permute("ab <- ba", 1.0, &X_asym, 1.0, X_iajb[ji]);
                cg::scale(0.25, &X_asym);
                cg::permute("ab <- ab", 0.0, &X_iajb[ij], 1.0, X_asym);
                cg::permute("ab <- ab", 0.0, &X_iajb[ji], -1.0, X_asym);
            } else {
                cg::scale(0.5, &X_asym);
                cg::permute("ab <- ab", 0.0, &X_iajb[ij], 1.0, X_asym);
            }
        }
    }
}

RO_DLPNOCCSDT::RO_DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options)
    : RO_DLPNOCCSD_T(ref_wfn, options), disk_ints_ro_(options["DLPNO_CCSDT_DISK_INTS"].has_changed()
          ? options.get_bool("DLPNO_CCSDT_DISK_INTS") : algorithm_ == DLPNOMethod::CCSDTQ) {}

RO_DLPNOCCSDT::~RO_DLPNOCCSDT() = default;

void RO_DLPNOCCSDT::ro_ccsdt_print_header() {
    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                RO-DLPNO-CCSDT                 \n");
    outfile->Printf("     Spin-Integrated T1-Dressed Formalism      \n");
    outfile->Printf("   --------------------------------------------\n\n");
    print_pno_convergence();
    outfile->Printf("  Full-triples and inherited triples parameters:\n");
    outfile->Printf("    T_CUT_TNO                  = %6.3e\n", t_cut_tno);
    outfile->Printf("    T_CUT_TNO_FULL             = %6.3e\n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_PRE              = %6.3e\n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO           = %6.3e\n", T_CUT_DO_);
    outfile->Printf("    T_CUT_MKN          = %6.3e\n", T_CUT_MKN_);
    outfile->Printf("    TRIPLES_MICROITERATIONS    = %6d\n", ccsdt_microiterations_);
    outfile->Printf("    DLPNO_CCSDT_DAMPING      = %6.3e\n", ccsdt_damping_);
    outfile->Printf("    E_CONVERGENCE              = %6.3e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE              = %6.3e\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER              = %6d\n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    DIIS_MAX_VECS              = %6d\n", options_.get_int("DIIS_MAX_VECS"));
    outfile->Printf("    DLPNO_TOGGLE_MEMORY        = %6s\n",
                    options_.get_bool("DLPNO_TOGGLE_MEMORY") ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_CCSDT_DISK_INTS      = %6s\n\n", disk_ints_ro_ ? "TRUE" : "FALSE");
}

void RO_DLPNOCCSDT::estimate_ccsdt_memory() {
    const auto density_words = plan_densities(3, lmotriplet_to_ribfs_ro_, lmotriplet_to_lmos_ro_);
    nthread_ro_ = 1;
#ifdef _OPENMP
    nthread_ro_ = Process::environment.get_n_threads();
#endif
    // The iterative (T) guess temporarily suppresses Lambda. Budget the later Lambda3 solve here.
    const bool solve_left = options_.get_bool("DLPNO_DO_LAMBDA") || onepdm_requested_;
    const size_t n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t naocc = nalpha_ - nfrzc();
    const size_t nthreads = static_cast<size_t>(nthread_ro_);

    size_t triples_amplitude_memory = 0, dense_triples = 0, max_tno3 = 0;
    size_t inexpensive_df_memory = 0;
    size_t k_ovov_cache_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t triples_iteration_memory = 0;
    size_t integral_workspace_per_thread = 0;
    size_t contraction_workspace_per_thread = 0;
    size_t lambda_qc_per_thread = 0;

    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t naux = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t nlmo = lmotriplet_to_lmos_ro_[ijk].size();
        const size_t npao = lmotriplet_to_paos_ro_[ijk].size();
        const size_t ntno = n_tno_ro_[ijk];
        const size_t ntno2 = ntno * ntno;
        const size_t ntno3 = ntno2 * ntno;
        const size_t ntno4 = ntno3 * ntno;
        const size_t nlmo2 = nlmo * nlmo;

        max_tno3 = std::max(max_tno3, ntno3);
        for (int ts = 0; ts < 4; ++ts) {
            if (!active_ijk_spin_[ts][ijk]) continue;
            dense_triples += ntno3;
            triples_amplitude_memory += ROTriplesSpace(ts, ntno, nalpha_ - nbeta_).size();
        }
        inexpensive_df_memory += 3 * naux * (nlmo + ntno);
        k_ovov_cache_memory += 3 * ntno2;
        disk_eligible_df_memory += naux * nlmo * ntno + naux * ntno2;
        // T_n_ijk (two spins). R3 uses the same ordered coordinates as T3.
        triples_iteration_memory += 2 * nlmo * ntno;

        const size_t integral_workspace =
            3 * naux * nlmo + 3 * naux * npao + naux * nlmo * ntno + naux * ntno2 +
            2 * naux * naux + nlmo * ntno + npao * npao +
            std::max(naux * nlmo * ntno, naux * ntno2);
        integral_workspace_per_thread = std::max(integral_workspace_per_thread, integral_workspace);

        lambda_qc_per_thread = std::max(lambda_qc_per_thread, 6 * naux * ntno);
        const size_t r3_workspace =
            4 * ntno4 + 8 * nlmo2 * ntno2 + (28 + 4 * (1 + t3_neighbor_slots) + 1) * ntno3 + 24 * nlmo * ntno2 +
            12 * nlmo2 * ntno + 6 * naux * ntno2 + 6 * naux * nlmo * ntno + 12 * naux * (nlmo + ntno);
        contraction_workspace_per_thread = std::max(contraction_workspace_per_thread, r3_workspace);
    }

    // The right solve allocates both spins and all three pair blocks even
    // for frozen pairs. Only strong pairs enter the Pulay vector.
    size_t singles = 0, doubles = 0, strong_doubles = 0, projected = 0;
    size_t lambda_words = lambda_diis_max_rank_ >= 3 ? triples_amplitude_memory : 0;
    const int nbocc = nbeta_ - nfrzc();
    for (size_t i = 0; i < naocc; ++i) {
        const size_t v = n_pno_[i_j_to_ij_[i][i]];
        singles += 2 * v;
        lambda_words += (i < static_cast<size_t>(nbocc) ? 2 : 1) * v;
    }
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t v = n_pno_[ij];
        doubles += 3 * v * v;
        projected += 2 * lmopair_to_lmos_[ij].size() * v;
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        strong_doubles += 3 * v * v;
        // Lambda2 excludes ii for AA/BB and beta holes in the SOMO space.
        const size_t blocks = (i != j) + (j < nbocc) + (i != j && i < nbocc && j < nbocc);
        lambda_words += blocks * v * v;
    }
    // R1, R2, Rn2, T_n_ij and one private R1/R2 accumulator per worker.
    const size_t lower_rank = singles + 2 * doubles + projected + nthreads * (singles + doubles);
    const size_t projected_triples = triples_iteration_memory;
    triples_iteration_memory += triples_amplitude_memory + lower_rank;
    // Current T3/R3 blocks, the local cache and one expanded neighbor per worker.
    contraction_workspace_per_thread += 9 * max_tno3;
    const int max_vecs = options_.get_int("DIIS_MAX_VECS");
    const size_t diis_words = singles + strong_doubles + (diis_max_rank_ >= 3 ? triples_amplitude_memory : 0);
    const size_t diis_memory = diis_memory_words(diis_words, max_vecs);
    const size_t disk_workspace = diis_memory_words(diis_words, max_vecs, true);
    const size_t lambda_history = solve_left ? diis_memory_words(lambda_words, max_vecs) : 0;
    const size_t lambda_disk = solve_left ? diis_memory_words(lambda_words, max_vecs, true) : 0;

    size_t rho_intermediate_memory = 0;
    for (size_t i = 0; i < naocc; ++i) {
        const size_t npno = n_pno_[i_j_to_ij_[i][i]];
        rho_intermediate_memory += 4 * npno * npno * npno;
    }

    size_t in_core_disk_eligible_df_memory = disk_ints_ro_ ? 0 : disk_eligible_df_memory;
    const size_t base_memory = density_words + ro_triples_fixed_memory();
    ccsdt_disk_diis_ = false;
    const size_t contraction = nthreads * contraction_workspace_per_thread;
    const size_t right_workspace = std::max(ccsd_iteration_workspace_doubles_, rho_intermediate_memory + contraction);
    lambda_disk_diis_ro_ = false;

    const char* title = "RO-DLPNO-CCSDT Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        const size_t common_memory = base_memory + triples_amplitude_memory +
                                     inexpensive_df_memory + k_ovov_cache_memory + in_core_disk_eligible_df_memory;
        const size_t integral_peak = common_memory - triples_amplitude_memory + dense_triples +
            std::max(nthreads * integral_workspace_per_thread, triples_iteration_memory + 2 * max_tno3);
        const size_t right_iteration_peak = checked_add_size(common_memory + triples_iteration_memory + singles +
            (dynamic_damping_ ? singles : 0),
            ccsdt_disk_diis_ ? std::max(disk_workspace, right_workspace) : checked_add_size(diis_memory, right_workspace));
        // R3 and the right worker buffers are released before Lambda. Reverse
        // accumulation uses dense Z3, packed Lambda3/Z3 and T_n_ijk/dT_n_ijk.
        const size_t lambda_amp_res_memory = dense_triples + 2 * (triples_amplitude_memory +
            rho_intermediate_memory + projected_triples) + 2 * (singles + doubles) + ro_lambda_workspace_doubles_;
        const size_t lambda_diis_memory = lambda_disk_diis_ro_ ? lambda_disk : lambda_history;
        const size_t lambda_contraction = contraction + nthreads * lambda_qc_per_thread;
        const size_t lambda_peak = solve_left ? checked_add_size(common_memory + lambda_amp_res_memory +
            (lambda_dynamic_damping_ ? triples_amplitude_memory + 2 * singles : 0),
            lambda_disk_diis_ro_ ? std::max(lambda_disk, lambda_contraction) : checked_add_size(lambda_history, lambda_contraction)) : 0;
        lambda_peak_words_ro_ = lambda_peak;
        const size_t iteration_peak = std::max(right_iteration_peak, lambda_peak);
        required_memory = std::max(integral_peak, iteration_peak);

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-52s : %8.3f [GiB]\n", "Inherited RO-DLPNO-CCSD/TNO resident memory",
                        base_memory * DOUBLES_TO_GIB);
        outfile->Printf("    %-52s : %8.3f [GiB]\n", "Ordered T3 amplitudes (AAA/AAB/BBA/BBB)",
                        triples_amplitude_memory * DOUBLES_TO_GIB);
        outfile->Printf("    %-52s : %8.3f [GiB]\n", "In-core disk-eligible TNO DF integrals",
                        in_core_disk_eligible_df_memory * DOUBLES_TO_GIB);
        print_memory_line("Lower-rank projections and residual buffers", lower_rank);
        print_memory_line("One DIIS vector (dense doubles bound)", diis_words);
        outfile->Printf("    %-52s : %8.3f [GiB]\n", ccsdt_disk_diis_ ? "Disk DIIS workspace" : "ComputeGraph DIIS upper bound",
                        (ccsdt_disk_diis_ ? disk_workspace : diis_memory) * DOUBLES_TO_GIB);
        if (solve_left) {
            outfile->Printf("    %-52s : %8.3f [GiB]\n", "Lambda1/2/3 amplitudes, residuals and workspace",
                            lambda_amp_res_memory * DOUBLES_TO_GIB);
            outfile->Printf("    %-52s : %8.3f [GiB]\n",
                            lambda_disk_diis_ro_ ? "Lambda3 DIIS working buffer (on-disk)"
                                                 : "Lambda3 DIIS upper bound (in-core)",
                            lambda_diis_memory * DOUBLES_TO_GIB);
        }
        outfile->Printf("    %-52s : %8.3f [GiB]\n", "Estimated integral-build peak", integral_peak * DOUBLES_TO_GIB);
        outfile->Printf("    %-52s : %8.3f [GiB]\n", "Estimated RO-CCSDT-iteration peak",
                        right_iteration_peak * DOUBLES_TO_GIB);
        if (solve_left) {
            outfile->Printf("    %-52s : %8.3f [GiB]\n", "Estimated RO-Lambda-CCSDT peak",
                            lambda_peak * DOUBLES_TO_GIB);
        }
        outfile->Printf("    %-52s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);

        if (!toggle_memory_ || required_memory <= 0.9 * memory_ / sizeof(double)) break;
        if (!lambda_disk_diis_ro_ && lambda_disk < lambda_history && lambda_peak > 0.9 * memory_ / sizeof(double)) {
            outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
            outfile->Printf("    Switching RO Lambda3 DIIS history to disk...\n");
            lambda_disk_diis_ro_ = true;
            title = "Updated RO-DLPNO-CCSDT Memory Requirements";
            continue;
        }
        if (!ccsdt_disk_diis_ && disk_workspace < diis_memory) {
            outfile->Printf("    Switching CCSDT DIIS history to disk...\n");
            ccsdt_disk_diis_ = true;
            continue;
        }
        if (!disk_ints_ro_) {
            outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
            outfile->Printf("    Switching RO (Q_{ijk}|m_{ijk} a_{ijk}) and (Q_{ijk}|a_{ijk} b_{ijk}) to disk...\n");
            disk_ints_ro_ = true;
            in_core_disk_eligible_df_memory = 0;
            title = "Updated RO-DLPNO-CCSDT Memory Requirements";
            continue;
        }
        break;
    }

    if (required_memory > 0.9 * memory_ / sizeof(double))
        throw PSIEXCEPTION("Too little memory given for the RO-DLPNO-CCSDT algorithm.");

    ro_ccsdt_resident_memory_doubles_ = base_memory + triples_amplitude_memory +
                                        inexpensive_df_memory + k_ovov_cache_memory + in_core_disk_eligible_df_memory;
    // The coupled T4 solver prices its persistent DIIS history separately.
    ro_ccsdt_iteration_workspace_doubles_ = triples_iteration_memory;
    ro_ccsdt_residual_workspace_doubles_ = right_workspace;

    if (disk_ints_ro_) {
        outfile->Printf("    Writing the largest RO TNO-basis DF integrals to disk.\n\n");
    } else {
        outfile->Printf("    Keeping all RO TNO-basis DF integrals in core.\n\n");
    }
}

void RO_DLPNOCCSDT::ro_ccsdt_compute_integrals() {
    build_density_sources();
    const size_t n_lmo_triplets = ijk_to_i_j_k_ro_.size();

    q_io_ro_.clear();
    q_io_ro_.resize(n_lmo_triplets);
    q_jo_ro_.clear();
    q_jo_ro_.resize(n_lmo_triplets);
    q_ko_ro_.clear();
    q_ko_ro_.resize(n_lmo_triplets);
    q_iv_ro_.clear();
    q_iv_ro_.resize(n_lmo_triplets);
    q_jv_ro_.clear();
    q_jv_ro_.resize(n_lmo_triplets);
    q_kv_ro_.clear();
    q_kv_ro_.resize(n_lmo_triplets);
    q_ov_ro_.clear();
    q_ov_ro_.resize(n_lmo_triplets);
    q_vv_ro_.clear();
    q_vv_ro_.resize(n_lmo_triplets);
    K_ovov_tno_cache_ro_.clear();
    K_ovov_tno_cache_ro_.resize(n_lmo_triplets);

    // Build shared spin-independent spatial DF factors in each common RO TNO domain,
    // matching DLPNOCCSDT::compute_integrals() identically.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        if (!triplet_source(ijk)) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];

        const int naux_ijk = lmotriplet_to_ribfs_ro_[ijk].size();
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        const int npao_ijk = lmotriplet_to_paos_ro_[ijk].size();

        Tensor<double, 2> q_io_raw("RO (Q_ijk | m i) raw", naux_ijk, nlmo_ijk);
        Tensor<double, 2> q_jo_raw("RO (Q_ijk | m j) raw", naux_ijk, nlmo_ijk);
        Tensor<double, 2> q_ko_raw("RO (Q_ijk | m k) raw", naux_ijk, nlmo_ijk);

        Tensor<double, 2> q_iv_pao("RO (Q_ijk | i u) raw", naux_ijk, npao_ijk);
        Tensor<double, 2> q_jv_pao("RO (Q_ijk | j u) raw", naux_ijk, npao_ijk);
        Tensor<double, 2> q_kv_pao("RO (Q_ijk | k u) raw", naux_ijk, npao_ijk);

        const std::string q_ov_name = "RO (Q_ijk | m a) " + std::to_string(ijk);
        const std::string q_vv_name = "RO (Q_ijk | a b) " + std::to_string(ijk);

        Tensor<double, 3> q_ov_raw(q_ov_name + " raw", naux_ijk, nlmo_ijk, ntno_ijk);
        Tensor<double, 3> q_vv_raw(q_vv_name + " raw", naux_ijk, ntno_ijk, ntno_ijk);

        Tensor<double, 2> q_ov_tmp("RO q_ov_tmp", nlmo_ijk, npao_ijk);
        Tensor<double, 2> q_vv_tmp("RO q_vv_tmp", npao_ijk, npao_ijk);
        const size_t ov_slice_bytes = static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double);
        const size_t vv_slice_bytes = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);

        for (int q_ijk = 0; q_ijk < naux_ijk; ++q_ijk) {
            const int q = lmotriplet_to_ribfs_ro_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(q_io_raw, q_ijk, qij_[q], lmo_dense[i], lmotriplet_to_lmos_ro_[ijk], lmo_dense);
            gather_df_row(q_iv_pao, q_ijk, qia_[q], lmo_dense[i], lmotriplet_to_paos_ro_[ijk], pao_dense);
            gather_df_row(q_jo_raw, q_ijk, qij_[q], lmo_dense[j], lmotriplet_to_lmos_ro_[ijk], lmo_dense);
            gather_df_row(q_jv_pao, q_ijk, qia_[q], lmo_dense[j], lmotriplet_to_paos_ro_[ijk], pao_dense);
            gather_df_row(q_ko_raw, q_ijk, qij_[q], lmo_dense[k], lmotriplet_to_lmos_ro_[ijk], lmo_dense);
            gather_df_row(q_kv_pao, q_ijk, qia_[q], lmo_dense[k], lmotriplet_to_paos_ro_[ijk], pao_dense);

            // More expensive integrals
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
                gather_df_row(q_ov_tmp, l_ijk, qia_[q], lmo_dense[l], lmotriplet_to_paos_ro_[ijk], pao_dense);
            }
            auto q_ov_tno = tensor_gemm<false, false>(q_ov_tmp, X_tno_ro_[ijk], "RO q_ov_tno");
            ::memcpy(&q_ov_raw(q_ijk, 0, 0), q_ov_tno.data(), ov_slice_bytes);

            gather_df_uv(q_vv_tmp, qab_[q], riatom_to_pao_pairs_dense_[centerq], riatom_to_paos_ext_dense_[centerq],
                         lmotriplet_to_paos_ro_[ijk], lmotriplet_to_paos_ro_[ijk]);
            auto q_vv_tno = tensor_overlap(X_tno_ro_[ijk], q_vv_tmp, X_tno_ro_[ijk], "RO q_vv_tno");
            ::memcpy(&q_vv_raw(q_ijk, 0, 0), q_vv_tno.data(), vv_slice_bytes);
        }

        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmotriplet_to_ribfs_ro_[ijk], lmotriplet_to_ribfs_ro_[ijk]);

        auto q_iv_tno = tensor_gemm<false, false>(q_iv_pao, X_tno_ro_[ijk], "RO q_iv_tno");
        auto q_jv_tno = tensor_gemm<false, false>(q_jv_pao, X_tno_ro_[ijk], "RO q_jv_tno");
        auto q_kv_tno = tensor_gemm<false, false>(q_kv_pao, X_tno_ro_[ijk], "RO q_kv_tno");

        auto* df = tuple_density_block(3, ijk);
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inverse_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            if (df && df->metric) df->metric->factor = metric_inverse_sqrt;
            q_io_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m i)", naux_ijk, nlmo_ijk);
            q_jo_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m j)", naux_ijk, nlmo_ijk);
            q_ko_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | m k)", naux_ijk, nlmo_ijk);
            q_iv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | i a)", naux_ijk, ntno_ijk);
            q_jv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | j b)", naux_ijk, ntno_ijk);
            q_kv_ro_[ijk] = Tensor<double, 2>("RO (Q_ijk | k c)", naux_ijk, ntno_ijk);
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_name, naux_ijk, nlmo_ijk, ntno_ijk);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_name, naux_ijk, ntno_ijk, ntno_ijk);

            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_io_raw, 0.0, &q_io_ro_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_jo_raw, 0.0, &q_jo_ro_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_ko_raw, 0.0, &q_ko_ro_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_iv_tno, 0.0, &q_iv_ro_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_jv_tno, 0.0, &q_jv_ro_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_kv_tno, 0.0, &q_kv_ro_[ijk]);

            const TensorView<double, 2> q_ov_raw_2d(
                const_cast<double*>(q_ov_raw.data()),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(nlmo_ijk) * ntno_ijk});
            TensorView<double, 2> q_ov_2d(
                q_ov_ro_[ijk].data(),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(nlmo_ijk) * ntno_ijk});
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_ov_raw_2d, 0.0, &q_ov_2d);

            const TensorView<double, 2> q_vv_raw_2d(
                const_cast<double*>(q_vv_raw.data()),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(ntno_ijk) * ntno_ijk});
            TensorView<double, 2> q_vv_2d(
                q_vv_ro_[ijk].data(),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(ntno_ijk) * ntno_ijk});
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_vv_raw_2d, 0.0, &q_vv_2d);
        } else {
            const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
            fac.whiten_2d_inplace(q_io_raw);
            fac.whiten_2d_inplace(q_jo_raw);
            fac.whiten_2d_inplace(q_ko_raw);
            fac.whiten_2d_inplace(q_iv_tno);
            fac.whiten_2d_inplace(q_jv_tno);
            fac.whiten_2d_inplace(q_kv_tno);
            if (df && df->metric) *df->metric = fac;
            fac.whiten_3d_inplace(q_ov_raw);
            fac.whiten_3d_inplace(q_vv_raw);
            q_io_ro_[ijk] = std::move(q_io_raw);
            q_jo_ro_[ijk] = std::move(q_jo_raw);
            q_ko_ro_[ijk] = std::move(q_ko_raw);
            q_iv_ro_[ijk] = std::move(q_iv_tno);
            q_jv_ro_[ijk] = std::move(q_jv_tno);
            q_kv_ro_[ijk] = std::move(q_kv_tno);
            q_ov_ro_[ijk] = std::move(q_ov_raw);
            q_vv_ro_[ijk] = std::move(q_vv_raw);
        }

        if (use_naf) {
            std::vector<Tensor<double, 1>*> b1;
            std::vector<Tensor<double, 2>*> b2 = {&q_io_ro_[ijk], &q_jo_ro_[ijk], &q_ko_ro_[ijk],
                                                  &q_iv_ro_[ijk], &q_jv_ro_[ijk], &q_kv_ro_[ijk]};
            std::vector<Tensor<double, 3>*> b3 = {&q_ov_ro_[ijk], &q_vv_ro_[ijk]};
            Tensor<double, 2> retained;
            (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf, df ? &retained : nullptr);
            if (df) df->naf = std::move(retained);
        }

        // Shared spatial exchange matrices (ia|jb), (ia|kb), (ja|kb)
        auto& K_cache = K_ovov_tno_cache_ro_[ijk];
        K_cache[0] = Tensor<double, 2>("RO K_ivjv", ntno_ijk, ntno_ijk);
        K_cache[1] = Tensor<double, 2>("RO K_ivkv", ntno_ijk, ntno_ijk);
        K_cache[2] = Tensor<double, 2>("RO K_jvkv", ntno_ijk, ntno_ijk);
        cg::gemm<true, false>(1.0, q_iv_ro_[ijk], q_jv_ro_[ijk], 0.0, &K_cache[0]);
        cg::gemm<true, false>(1.0, q_iv_ro_[ijk], q_kv_ro_[ijk], 0.0, &K_cache[1]);
        cg::gemm<true, false>(1.0, q_jv_ro_[ijk], q_kv_ro_[ijk], 0.0, &K_cache[2]);

        if (disk_ints_ro_) {
            tno_ints_etn_ro_.write("qov_" + std::to_string(ijk), q_ov_ro_[ijk]);
            tno_ints_etn_ro_.write("qvv_" + std::to_string(ijk), q_vv_ro_[ijk]);
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_name, 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_name, 0, 0, 0);
        }
    }

    if (disk_ints_ro_) {
        tno_ints_etn_ro_.finish_writes_and_open_readers(nthread_ro_);
    }
}

void RO_DLPNOCCSDT::load_qia_tno_ro(int ijk) {
    if (!disk_ints_ro_) return;
    tno_ints_etn_ro_.read("qov_" + std::to_string(ijk), q_ov_ro_[ijk]);
}

void RO_DLPNOCCSDT::load_qab_tno_ro(int ijk) {
    if (!disk_ints_ro_) return;
    tno_ints_etn_ro_.read("qvv_" + std::to_string(ijk), q_vv_ro_[ijk]);
}

// Jiang (2025), Eqs. (99)-(110). Expand only the source of the current
// contraction. For (Q)_L restore the physical Lambda3 from its unique-triplet
// dual: the energy expression already contains the 1/3! or 1/2! prefactor.
Tensor<double, 3> RO_DLPNOCCSDT::ro_triples_block(int ts, int ijk, bool left) const {
    const ROTriplesSpace space(ts, n_tno_ro_[ijk], nalpha_ - nbeta_);
    // Frozen triples supply the unrelaxed bra for (Q)_L. They have no Lambda3 unknown.
    if (weak_triplets_[ijk]) left = false;
    auto X = space.expand(left ? lambda_iajbkc_[ts][ijk] : T3_packed_[ts][ijk]);
    if (left) X *= space.same ? 6.0 : 2.0;
    return X;
}

Tensor<double, 3> RO_DLPNOCCSDT::transform_ro_t3_neighbor(TripleSpinCase spin, int lmn,
                                                          const Tensor<double, 2>& S_target_lmn, int dim_target,
                                                          int p, int q, int r, bool left) const {
    const int ts = static_cast<int>(spin);
    const auto T_lmn = ro_triples_block(ts, lmn, left);
    const int dim_src = n_tno_ro_[lmn];
    // For AAA/BBB, stored order is i < j < k (all 6 permutations carry sign +1 under
    // simultaneous occupied/virtual permutation). For AAB/BBA, stored order is i < j
    // with arbitrary k, so only swapping axes 0 and 1 is possible when p > q.
    if (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) {
        return DLPNOCCSDT::transform_3d_tno_permuted(
            T_lmn, S_target_lmn, dim_src, dim_target, p, q, r);
    }
    return DLPNOCCSDT::transform_3d_tno_permuted(
        T_lmn, S_target_lmn, dim_src, dim_target,
        (p > q) ? 1 : 0, (p > q) ? 0 : 1, 2);
}

void RO_DLPNOCCSDT::ro_ccsdt_compute_R_ia(std::array<std::vector<Tensor<double, 1>>, 2>& R_ia,
                                          std::array<std::vector<std::vector<Tensor<double, 1>>>, 2>& R_ia_buffer) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);


    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for
        for (int thread = 0; thread < nthread_ro_; ++thread) {
            for (int i = 0; i < naocc; ++i) R_ia_buffer[s][thread][i].zero();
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
        // The damping trial supplies only the active D3^-1 R3[T4] rows.
        if (weak_triplets_[ijk] && !T3_packed_[0][ijk].size() && !T3_packed_[1][ijk].size() &&
            !T3_packed_[2][ijk].size() && !T3_packed_[3][ijk].size()) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        const auto& K_cache = K_ovov_tno_cache_ro_[ijk];
        const std::array<int, 3> output_lmos = {i, j, k};

        // Precompute the three TNO -> diagonal-PNO overlaps once per shared triplet domain.
        TripletTensors S_ijk_oo;
        for (int p = 0; p < 3; ++p) {
            const int out_i = output_lmos[p];
            const int ii = i_j_to_ij_[out_i][out_i];
            S_ijk_oo[p] = tensor_overlap(
                X_tno_ro_[ijk],
                subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], lmopair_to_paos_[ii]),
                X_pno_[ii], "S_ijk_oo");
        }

        std::array<Tensor<double, 1>, 3> R_ia_cont = {
            Tensor<double, 1>("RO R_ia_cont_0", ntno_ijk),
            Tensor<double, 1>("RO R_ia_cont_1", ntno_ijk),
            Tensor<double, 1>("RO R_ia_cont_2", ntno_ijk),
        };

        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const auto spins = get_spin_triple(spin);
            const auto T3_ijk = ro_triples_block(ts, ijk);

            cg::einsum("a <- abc ; bc", 0.0, &R_ia_cont[0], 1.0, T3_ijk, K_cache[2]);
            cg::einsum("b <- abc ; ac", 0.0, &R_ia_cont[1], 1.0, T3_ijk, K_cache[1]);
            cg::einsum("c <- abc ; ab", 0.0, &R_ia_cont[2], 1.0, T3_ijk, K_cache[0]);

            for (int p = 0; p < 3; ++p) {
                const SpinCase out_spin = spins[p];
                const int s = static_cast<int>(out_spin);
                const int out_i = output_lmos[p];
                if (out_spin == SpinCase::Beta && out_i >= nbocc) continue;

                cg::einsum("p <- ap ; a", 1.0, &R_ia_buffer[s][thread][out_i], 1.0, S_ijk_oo[p], R_ia_cont[p]);
            }
        }
    }

    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            R_ia[s][i].zero();
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                cg::axpy(1.0, R_ia_buffer[s][thread][i], &R_ia[s][i]);
            }
        }
        spin_enforcer(R_ia[s], sigma);
    }
}

void RO_DLPNOCCSDT::compute_lambda3(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                    const std::array<std::vector<Tensor<double, 1>>, 2>& lambda_ia,
                                    const std::array<std::vector<Tensor<double, 2>>, 3>& lambda_iajb,
                                    const std::array<std::vector<Tensor<double, 1>>, 4>& lambda_iajbkc,
                                    std::array<std::vector<Tensor<double, 3>>, 4>& Z_iajbkc, Lambda3Intermediates<2>* lambda3_ints) {
    // Transpose the residual masks before projecting to the triplet domain.
    std::array<std::vector<Tensor<double, 1>>, 2> L_ia;
    std::array<std::vector<Tensor<double, 2>>, 3> L_iajb;
    for (const auto spin : kSpins) {
        const int s = static_cast<int>(spin);
        L_ia[s].resize(lambda_ia[s].size());
        for (size_t i = 0; i < lambda_ia[s].size(); ++i) {
            if (lambda_ia[s][i].size() > 0) L_ia[s][i] = lambda_ia[s][i];
        }
        spin_enforcer(L_ia[s], spin);
    }
    for (const auto spin : {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB}) {
        const int ds = static_cast<int>(spin);
        L_iajb[ds].resize(lambda_iajb[ds].size());
        for (size_t ij = 0; ij < lambda_iajb[ds].size(); ++ij) {
            if (lambda_iajb[ds][ij].size() > 0) L_iajb[ds][ij] = lambda_iajb[ds][ij];
        }
        double_spin_enforcer(L_iajb[ds], spin);
        if (spin != DoubleSpinCase::AB)
            antisymmetrize_same_spin_doubles(L_iajb[ds]);
    }
    timer_on("RO-DLPNO Lambda : L3 from L1/L2");
    contract_triples_doubles(F_lmo_pao_spin, nullptr, L_ia, L_iajb, &Z_iajbkc);
    timer_off("RO-DLPNO Lambda : L3 from L1/L2");
    timer_on("RO-DLPNO Lambda : R3 adjoint");
    ro_ccsdt_compute_R_iajbkc(F_lmo_pao_spin, Z_iajbkc, {}, &lambda_iajbkc, lambda3_ints);
    timer_off("RO-DLPNO Lambda : R3 adjoint");

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        for (const auto spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            antisymmetrize_ro_t3(Z_iajbkc[ts][ijk], spin);
            triples_spin_enforcer(Z_iajbkc[ts][ijk], spin, i, j, k);
        }
    }
}

void RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajb(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                            std::array<std::vector<Tensor<double, 2>>, 3>& R_iajb,
                                            std::array<std::vector<Tensor<double, 2>>, 3>& Rn_iajb,
                                            std::array<std::vector<std::vector<Tensor<double, 2>>>, 3>& R_iajb_buffer, bool source_only) {
    const int n_lmo_pairs = ij_to_i_j_.size();

    // Start from the full non-Brillouin ROHF CCSD doubles residual.
    // Matthews (2020), Eqs. (27),(30): isolate the linear T3 contribution
    // at fixed T1. Never subtract two nearly equal full CCSDT residuals.
    if (source_only) {
        for (auto& spin : R_iajb)
            for (auto& R : spin) R.zero();
    } else {
        RO_DLPNOCCSD::compute_R_iajb(R_iajb, Rn_iajb);
    }

    constexpr std::array<DoubleSpinCase, 3> double_spins = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
#pragma omp parallel for
        for (int thread = 0; thread < nthread_ro_; ++thread) {
            for (int ij = 0; ij < n_lmo_pairs; ++ij) R_iajb_buffer[ds][thread][ij].zero();
        }
    }

    contract_triples_doubles(F_lmo_pao_spin, &R_iajb_buffer, {}, {}, nullptr);
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                cg::axpy(1.0, R_iajb_buffer[ds][thread][ij], &R_iajb[ds][ij]);
            }
        }
        if (ds_enum == DoubleSpinCase::AA || ds_enum == DoubleSpinCase::BB) {
            antisymmetrize_same_spin_doubles(R_iajb[ds]);
        }
        double_spin_enforcer(R_iajb[ds], ds_enum);
    }
}

void RO_DLPNOCCSDT::contract_triples_doubles(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                             std::array<std::vector<std::vector<Tensor<double, 2>>>, 3>* R_iajb_buffer,
                                             const std::array<std::vector<Tensor<double, 1>>, 2>& lambda_ia,
                                             const std::array<std::vector<Tensor<double, 2>>, 3>& lambda_iajb,
                                             std::array<std::vector<Tensor<double, 3>>, 4>* Z_iajbkc) {
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);
    prime_tensor_liveness_tokens(q_io_ro_);
    prime_tensor_liveness_tokens(q_jo_ro_);
    prime_tensor_liveness_tokens(q_ko_ro_);
    prime_tensor_liveness_tokens(q_iv_ro_);
    prime_tensor_liveness_tokens(q_jv_ro_);
    prime_tensor_liveness_tokens(q_kv_ro_);
    prime_tensor_liveness_tokens(q_ov_ro_);
    prime_tensor_liveness_tokens(q_vv_ro_);
    for (int s = 0; s < 2; ++s) prime_tensor_liveness_tokens(T_n_ijk_spin_[s]);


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
#pragma omp parallel
    {
    TripletDoublesDfIntGraph df_int_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        // The damping trial supplies only the active D3^-1 R3[T4] rows.
        if (weak_triplets_[ijk] && !T3_packed_[0][ijk].size() && !T3_packed_[1][ijk].size() &&
            !T3_packed_[2][ijk].size() && !T3_packed_[3][ijk].size()) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];

        const int ij = i_j_to_ij_[i][j];
        const int jk = i_j_to_ij_[j][k];
        const int ik = i_j_to_ij_[i][k];
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();
        const int naux_ijk = static_cast<int>(q_io_ro_[ijk].dim(0));

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        if (disk_ints_ro_) {
            load_qia_tno_ro(ijk);
            load_qab_tno_ro(ijk);
        }

        // Spatial (i l | j b) and (m a | p b) integrals + T1-dressed F_pc^sigma built in ONE compute graph.
        std::array<std::array<Tensor<double, 2>, 3>, 3> K_poqv;
        std::array<const Tensor<double, 2>*, 3> q_po = {&q_io_ro_[ijk], &q_jo_ro_[ijk], &q_ko_ro_[ijk]};
        std::array<const Tensor<double, 2>*, 3> q_pv = {&q_iv_ro_[ijk], &q_jv_ro_[ijk], &q_kv_ro_[ijk]};
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                if (p == q) continue;
                K_poqv[p][q] = Tensor<double, 2>("RO K_poqv", nlmo_ijk, ntno_ijk);
            }
        }
        std::array<Tensor<double, 3>, 3> K_pvov;
        for (int p = 0; p < 3; ++p) {
            K_pvov[p] = Tensor<double, 3>("RO K_pvov", nlmo_ijk, ntno_ijk, ntno_ijk);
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

                auto F_bare = tensor_gemm<false, false>(
                    subtensor_rows_and_cols(F_lmo_pao_spin[s], std::vector<int>{occ[p]}, lmotriplet_to_paos_ro_[ijk]),
                    X_tno_ro_[ijk], "F_bare");
                ::memcpy(F_pc_spin[s][p].data(), F_bare.data(), static_cast<size_t>(ntno_ijk) * sizeof(double));
            }
        }
        df_int_tpl.execute_bound("q_io", q_io_ro_[ijk], "q_jo", q_jo_ro_[ijk], "q_ko", q_ko_ro_[ijk],
                                 "q_iv", q_iv_ro_[ijk], "q_jv", q_jv_ro_[ijk], "q_kv", q_kv_ro_[ijk],
                                 "q_ov", q_ov_ro_[ijk],
                                 "K_iojv", K_poqv[0][1], "K_joiv", K_poqv[1][0],
                                 "K_jokv", K_poqv[1][2], "K_kojv", K_poqv[2][1],
                                 "K_iokv", K_poqv[0][2], "K_koiv", K_poqv[2][0],
                                 "K_ivov", K_pvov[0], "K_jvov", K_pvov[1], "K_kvov", K_pvov[2]);
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            for (int p = 0; p < 3; ++p) {
                if (sigma == SpinCase::Beta && occ[p] >= nbocc) continue;
                // Coulomb: alpha + beta T1; Exchange: same-spin sigma only
                cg::einsum("c <- ldc ; ld", 1.0, &F_pc_spin[s][p],  1.0, K_pvov[p], T_n_ijk_spin_[0][ijk]);
                cg::einsum("c <- ldc ; ld", 1.0, &F_pc_spin[s][p],  1.0, K_pvov[p], T_n_ijk_spin_[1][ijk]);
                cg::einsum("c <- lcd ; ld", 1.0, &F_pc_spin[s][p], -1.0, K_pvov[p], T_n_ijk_spin_[s][ijk]);
            }
        }
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            for (int p = 0; p < 3; ++p) {
                if (sigma == SpinCase::Beta && occ[p] >= nbocc) continue;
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
        auto S_ijk = tensor_gemm<true, false>(
            X_tno_ro_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], triplet_ext_domain), "S_ijk");
        std::unordered_map<int, Tensor<double, 2>> tno_to_pno_overlap;

        auto get_S_tno_pno = [&](int pq) -> const Tensor<double, 2>& {
            auto it = tno_to_pno_overlap.find(pq);
            if (it == tno_to_pno_overlap.end()) {
                const auto paos_pq = index_list(triplet_ext_domain, lmopair_to_paos_[pq]);
                it = tno_to_pno_overlap.emplace(
                    pq, tensor_gemm<false, false>(subtensor_cols(S_ijk, paos_pq), X_pno_[pq], "S_pq")).first;
            }
            return it->second;
        };

        auto accumulate_ss_asym = [&](int ds, int p_lmo, int q_lmo, const auto& mat_tno) {
            if (p_lmo == q_lmo) return;
            const int pq = i_j_to_ij_[p_lmo][q_lmo];
            const int qp = i_j_to_ij_[q_lmo][p_lmo];
            if (pq == -1 || i_j_to_ij_strong_[p_lmo][q_lmo] == -1) return;
            const auto& S_pq = get_S_tno_pno(pq);
            auto proj = tensor_project(S_pq, mat_tno, true, "proj_ss");
            cg::axpy(1.0, proj, &(*R_iajb_buffer)[ds][thread][pq]);
            if (qp != -1 && i_j_to_ij_strong_[q_lmo][p_lmo] != -1) {
                cg::axpy(-1.0, proj, &(*R_iajb_buffer)[ds][thread][qp]);
            }
        };

        auto accumulate_ab = [&](int p_lmo, int q_lmo, bool transpose_for_ab, const auto& mat_tno) {
            const int a_occ = transpose_for_ab ? q_lmo : p_lmo;
            const int b_occ = transpose_for_ab ? p_lmo : q_lmo;
            if (b_occ >= nbocc) return;
            const int ab_pair = i_j_to_ij_[a_occ][b_occ];
            if (ab_pair == -1 || i_j_to_ij_strong_[a_occ][b_occ] == -1) return;
            const auto& S_ab = get_S_tno_pno(ab_pair);
            Tensor<double, 2> proj;
            if (transpose_for_ab) {
                auto tmp = tensor_gemm<true, true>(S_ab, mat_tno, "proj_ab_tmp");
                proj = tensor_gemm<false, false>(tmp, S_ab, "proj_ab");
            } else {
                proj = tensor_project(S_ab, mat_tno, true, "proj_ab");
            }
            cg::axpy(1.0, proj, &(*R_iajb_buffer)[static_cast<int>(DoubleSpinCase::AB)][thread][ab_pair]);
        };

        // Helper for computing g_qmr_t1(m, c) = (q^dag m | r^dag c)_t1^{s_q, s_r} = K_poqv[q][r] + K_ovov(q,r) * T1[s_q].
        auto build_g_qmr_t1 = [&](int q_pos, int r_pos, int s_q) -> Tensor<double, 2> {
            Tensor<double, 2> g_qmr(K_poqv[q_pos][r_pos]);
            // Map unordered pair {q_pos, r_pos} into K_cache = {(0,1), (0,2), (1,2)}
            int cache_idx = 0;
            bool transposed = false;
            if (q_pos == 0 && r_pos == 1) { cache_idx = 0; transposed = false; }
            else if (q_pos == 1 && r_pos == 0) { cache_idx = 0; transposed = true; }
            else if (q_pos == 0 && r_pos == 2) { cache_idx = 1; transposed = false; }
            else if (q_pos == 2 && r_pos == 0) { cache_idx = 1; transposed = true; }
            else if (q_pos == 1 && r_pos == 2) { cache_idx = 2; transposed = false; }
            else { cache_idx = 2; transposed = true; }
            if (transposed) {
                cg::gemm<false, true>(1.0, T_n_ijk_spin_[s_q][ijk], K_cache[cache_idx], 1.0, &g_qmr);
            } else {
                cg::gemm<false, false>(1.0, T_n_ijk_spin_[s_q][ijk], K_cache[cache_idx], 1.0, &g_qmr);
            }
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
            Tensor<double, 1> dF("dF_c", ntno_ijk);
            Tensor<double, 3> L_Qad("L_Qad", naux_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 2> L_al_q("L_al_q", ntno_ijk, nlmo_ijk);
            Tensor<double, 2> L_al_t3_q("L_al_t3_q", ntno_ijk, nlmo_ijk);
            Tensor<double, 2> L_bl_p("L_bl_p", ntno_ijk, nlmo_ijk);
            Tensor<double, 2> L_bl_t3_p("L_bl_t3_p", ntno_ijk, nlmo_ijk);
            Tensor<double, 2> D_mc("D_mc", nlmo_ijk, ntno_ijk);
            for (const auto spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                const auto spins = get_spin_triple(spin);
                const auto T3 = ro_triples_block(ts, ijk);
                Tensor<double, 3> scratch;
                auto& Z = weak_triplets_[ijk] ? scratch : (*Z_iajbkc)[ts][ijk];
                Z = Tensor<double, 3>("RO Z3", ntno_ijk, ntno_ijk, ntno_ijk);
                for (int p = 0; p < 3; ++p) {
                    const int o = occ[p], s = static_cast<int>(spins[p]);
                    const int oo = i_j_to_ij_[o][o];
                    Tensor<double, 1> L_o("L_o", ntno_ijk);
                    cg::einsum("a <- ap ; p", &L_o, get_S_tno_pno(oo), lambda_ia[s][o]);
                    cg::einsum(cg::EinsumFormatString(singles[p]), p == 0 ? 0.0 : 1.0, &Z, 1.0, L_o, K_cache[2 - p]);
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
                        const auto& S = get_S_tno_pno(ab);
                        Tensor<double, 2> L_ab;
                        if (sp > sq) {
                            auto tmp = tensor_gemm<false, true>(S, lambda_iajb[ds][ab], "L_tmp");
                            L_ab = tensor_gemm<false, true>(tmp, S, "L_ab");
                        } else {
                            L_ab = tensor_project(S, lambda_iajb[ds][ab], false, "L_ab");
                        }
                        if (sp == sq && i_j_to_ij_strong_[b][a] != -1) cg::scale(2.0, &L_ab);
                        if (m >= 0) {
                            ::memcpy(&L_mab(m, 0, 0), L_ab.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                            continue;
                        }
                        // P(ab) L = 2 L for AA/BB. AB has two different T1 dressings.
                        const double factor = sp == sq ? 2.0 : 1.0;
                        cg::einsum(cg::EinsumFormatString(abc + " <- ab ; c"), 1.0, &Z, 1.0, L_ab, F_pc_spin[sr][r]);
                        cg::einsum(cg::EinsumFormatString("c <- ab ; " + abc), &dF, L_ab, T3);
                        for (auto& dT : dT_n_ijk_)
                            cg::einsum("ld <- c ; ldc", 1.0, &dT[ijk], 1.0, dF, K_pvov[r]);
                        cg::einsum("ld <- c ; lcd", 1.0, &dT_n_ijk_[sr][ijk], -1.0, dF, K_pvov[r]);
                        cg::einsum("Qad <- ab ; Qdb", 0.0, &L_Qad, factor, L_ab, q_vv_ro_[ijk]);
                        cg::gemm<false, true>(1.0, L_ab, T_n_ijk_spin_[sq][ijk], 0.0, &L_al_q);
                        cg::einsum(cg::EinsumFormatString(abc + " <- al ; lbc"), 1.0, &Z, -factor, L_al_q, K_pvov[r]);
                        cg::einsum(cg::EinsumFormatString("al <- lbc ; " + abc), &L_al_t3_q, K_pvov[r], T3);
                        cg::gemm<true, false>(-factor, L_al_t3_q, L_ab, 1.0, &dT_n_ijk_[sq][ijk]);
                        if (sp != sq) {
                            cg::einsum("Qdb <- ab ; Qda", 1.0, &L_Qad, 1.0, L_ab, q_vv_ro_[ijk]);
                            cg::gemm<true, true>(1.0, L_ab, T_n_ijk_spin_[sp][ijk], 0.0, &L_bl_p);
                            cg::einsum(cg::EinsumFormatString(abc + " <- bl ; lac"), 1.0, &Z, -1.0, L_bl_p, K_pvov[r]);
                            cg::einsum(cg::EinsumFormatString("bl <- lac ; " + abc), &L_bl_t3_p, K_pvov[r], T3);
                            cg::gemm<true, true>(-1.0, L_bl_t3_p, L_ab, 1.0, &dT_n_ijk_[sp][ijk]);
                        }
                        cg::einsum(cg::EinsumFormatString(abc + " <- Qab ; Qc"), 1.0, &Z, 1.0, L_Qad, *q_pv[r]);
                    }
                    auto g_qmr = build_g_qmr_t1(q, r, sq);
                    cg::einsum(cg::EinsumFormatString(abc + " <- mab ; mc"), 1.0, &Z, -1.0, L_mab, g_qmr);
                    cg::einsum(cg::EinsumFormatString("mc <- mab ; " + abc), &D_mc, L_mab, T3);
                    if (q < r) {
                        cg::gemm<false, true>(-1.0, D_mc, K_cache[2 - p], 1.0, &dT_n_ijk_[sq][ijk]);
                    } else {
                        cg::gemm<false, false>(-1.0, D_mc, K_cache[2 - p], 1.0, &dT_n_ijk_[sq][ijk]);
                    }
                }
            }
            if (weak_triplets_[ijk]) {
                const auto& lmos = lmotriplet_to_lmos_ro_[ijk];
                for (int s = 0; s < 2; ++s) {
                    auto& dT_n = dT_n_ijk_[s][ijk];
                    const auto sigma = static_cast<SpinCase>(s);
                    enforce_tno_mat_ov(dT_n, lmos, sigma, sigma, nbocc, ntno_ijk, nsomo);
                    add_frozen_triplet_singles(lmos, lmotriplet_to_paos_ro_[ijk], X_tno_ro_[ijk], dT_n, Z_ia_[s]);
                }
            }
            if (disk_ints_ro_) {
                q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
                q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
            }
            continue;
        }

        std::array<Tensor<double, 3>, 3> T_q = {
            Tensor<double, 3>("RO T_q_0", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("RO T_q_1", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("RO T_q_2", naux_ijk, ntno_ijk, ntno_ijk),
        };
        Tensor<double, 2> M_ovvv("RO M_ovvv", ntno_ijk, ntno_ijk);
        Tensor<double, 2> T_am("RO T_am", ntno_ijk, nlmo_ijk);
        Tensor<double, 3> R_ooov_buf("RO R_ooov_buf", nlmo_ijk, ntno_ijk, ntno_ijk);

        // --- Template 1: Same-spin AAA (ts=0, s=0, ds=AA) and BBB (ts=3, s=1, ds=BB) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAA, TripleSpinCase::BBB}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAA) ? 0 : 1;
            const int ds = (spin == TripleSpinCase::AAA) ? static_cast<int>(DoubleSpinCase::AA)
                                                         : static_cast<int>(DoubleSpinCase::BB);
            const auto& T3 = ro_triples_block(ts, ijk);

            // Pre-contract T3 with q_iv, q_jv, q_kv once for the three OVVV pair terms.
            // Indices of T_q[p](Q, x, y) match the surviving (p, q) ordering with sign +1:
            //   p=0 (contract i -> a, surviving j,k -> b,c): T3(a,b,c) q_iv(Q,a) -> T_q[0](Q,b,c)
            //   p=1 (contract j -> b, surviving i,k -> a,c): T3(a,b,c) q_jv(Q,b) -> T_q[1](Q,a,c)
            //   p=2 (contract k -> c, surviving i,j -> a,b): T3(a,b,c) q_kv(Q,c) -> T_q[2](Q,a,b)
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
            cg::einsum("Qbc <- abc ; Qa", &T_q[0], T3, *q_pv[0]);
            cg::einsum("Qac <- abc ; Qb", &T_q[1], T3, *q_pv[1]);
            cg::einsum("Qab <- abc ; Qc", &T_q[2], T3, *q_pv[2]);

            Tensor<double, 2> R_pair("RO R_pair", ntno_ijk, ntno_ijk);
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = ss_pairs[idx][0], p1 = ss_pairs[idx][1], r = ss_pairs[idx][2];
                // Fock: M_fock(a, b) = sum_c t_{p0 p1 r}^{abc} F_rc^s (already antisymmetric in a,b)
                cg::einsum(cg::EinsumFormatString(fock_specs[idx]), 0.0, &R_pair, 1.0, T3, F_pc_spin[s][r]);

                // OVVV: M(a, b) = sum_{dc} t_{p0 p1 r}^{adc} (b^dag d | r^dag c)_t1^{s,s}, then P(ab) = M - M^T
                cg::einsum("ab <- Qad ; Qdb", 0.0, &M_ovvv, 1.0, T_q[r], q_vv_ro_[ijk]);
                cg::einsum(cg::EinsumFormatString(ovvv_al_specs[idx]), &T_am, T3, K_pvov[r]);
                cg::gemm<false, false>(-1.0, T_am, T_n_ijk_spin_[s][ijk], 1.0, &M_ovvv);
                cg::axpy(1.0, M_ovvv, &R_pair);
                cg::permute("ab <- ba", 1.0, &R_pair, -1.0, M_ovvv);
                accumulate_ss_asym(ds, occ[p0], occ[p1], R_pair);
            }

            // OOOV: 6 ordered permutations (p, q, r) of {0, 1, 2}, mirroring triples.cc
            constexpr std::array<std::array<int, 3>, 6> ooov_perms = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2},
                std::array<int, 3>{1, 2, 0}, std::array<int, 3>{2, 0, 1}, std::array<int, 3>{2, 1, 0}};
            constexpr std::array<const char*, 6> ooov_specs = {
                "mab <- abc ; mc", "mab <- acb ; mc", "mab <- bac ; mc",
                "mab <- cab ; mc", "mab <- bca ; mc", "mab <- cba ; mc"};
            for (int idx = 0; idx < 6; ++idx) {
                const int p = ooov_perms[idx][0], q = ooov_perms[idx][1], r = ooov_perms[idx][2];
                auto g_qmr = build_g_qmr_t1(q, r, s);
                cg::einsum(cg::EinsumFormatString(ooov_specs[idx]), 0.0, &R_ooov_buf, -1.0, T3, g_qmr);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (s == 1 && m >= nbocc) continue;
                    if (m == occ[p]) continue;
                    // -P(p, m) B_{pm}^{ab}: subtract from (p, m) and add to (m, p) (sign -1 absorbed above)
                    accumulate_ss_asym(ds, occ[p], m, R_ooov_buf(m_ijk, All, All));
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
            const auto& T3 = ro_triples_block(ts, ijk);

            // Pre-contract T3 with q_iv, q_jv, q_kv once
            cg::einsum("Qbc <- abc ; Qa", &T_q[0], T3, *q_pv[0]);
            cg::einsum("Qac <- abc ; Qb", &T_q[1], T3, *q_pv[1]);
            cg::einsum("Qab <- abc ; Qc", &T_q[2], T3, *q_pv[2]);

            // (A) Contributions to same-spin R2[ds_ss] (pair (i, j), contracting k):
            //   1. Fock: M(a,b) = sum_c T3(a,b,c) F_kc^{sb}
            Tensor<double, 2> R_ss_pair("RO R_ss_pair", ntno_ijk, ntno_ijk);
            cg::einsum("ab <- abc ; c", 0.0, &R_ss_pair, 1.0, T3, F_pc_spin[sb][2]);

            //   2. OVVV: M(a,b) = sum_{dc} T3(a,d,c) (b^dag d | k^dag c)_t1^{s,sb}, then P(ab)
            cg::einsum("ab <- Qad ; Qdb", 0.0, &M_ovvv, 1.0, T_q[2], q_vv_ro_[ijk]);
            cg::einsum("al <- adc ; ldc", &T_am, T3, K_pvov[2]);
            cg::gemm<false, false>(-1.0, T_am, T_n_ijk_spin_[s][ijk], 1.0, &M_ovvv);
            cg::axpy(1.0, M_ovvv, &R_ss_pair);
            cg::permute("ab <- ba", 1.0, &R_ss_pair, -1.0, M_ovvv);
            accumulate_ss_asym(ds_ss, i, j, R_ss_pair);

            // (B) Contributions to mixed-spin R2[AB] (output pairs (occ[p], k) for p=0,1):
            Tensor<double, 2> R_ab_pair("RO R_ab_pair", ntno_ijk, ntno_ijk);
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                // 1. Fock: M(a,c) = sum_b T3(a,b,c) F_qb^s (p=0) or T3(b,a,c) F_pb^s (p=1)
                cg::einsum(p == 0 ? cg::EinsumFormatString("ac <- abc ; b")
                                  : cg::EinsumFormatString("ac <- bac ; b"),
                           0.0, &R_ab_pair, 1.0, T3, F_pc_spin[s][q]);

                // 2a. OVVV (c dressed by sb): + sum_{db} (c^dag d | q^dag b)_t1^{sb,s} T3(a,b,d) [p=0] / T3(b,a,d) [p=1]
                //     Using T_q[q](Q, a, d) = sum_b T3(a,b,d) q_qv(Q,b) (p=0) or T3(b,a,d) q_pv(Q,b) (p=1)
                cg::einsum("ac <- Qad ; Qdc", 1.0, &R_ab_pair, 1.0, T_q[q], q_vv_ro_[ijk]);
                cg::einsum(p == 0 ? cg::EinsumFormatString("al <- abd ; ldb")
                                  : cg::EinsumFormatString("al <- bad ; ldb"),
                           &T_am, T3, K_pvov[q]);
                cg::gemm<false, false>(-1.0, T_am, T_n_ijk_spin_[sb][ijk], 1.0, &R_ab_pair);

                // 2b. OVVV (a dressed by s): + sum_{db} (a^dag d | q^dag b)_t1^{s,s} T3(d,b,c) [p=0] / T3(b,d,c) [p=1]
                //     Using T_q[q](Q, d, c): "ac <- Qda ; Qdc"
                cg::einsum("ac <- Qda ; Qdc", 1.0, &R_ab_pair, 1.0, q_vv_ro_[ijk], T_q[q]);
                cg::einsum(p == 0 ? cg::EinsumFormatString("cl <- dbc ; ldb")
                                  : cg::EinsumFormatString("cl <- bdc ; ldb"),
                           &T_am, T3, K_pvov[q]);
                cg::gemm<true, true>(-1.0, T_n_ijk_spin_[s][ijk], T_am, 1.0, &R_ab_pair);
                accumulate_ab(occ[p], k, transpose_ab, R_ab_pair);
            }

            // (A.3) + (B.3a, 3b) Mixed-spin OOOV contractions:
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                //   3. OOOV (same-spin): (p=0, q=1, r=2) -> "mab <- abc ; mc" and (p=1, q=0, r=2) -> "mab <- bac ; mc"
                auto g_qmk = build_g_qmr_t1(q, 2, s);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mab <- abc ; mc")
                                  : cg::EinsumFormatString("mab <- bac ; mc"),
                           0.0, &R_ooov_buf, -1.0, T3, g_qmk);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (!(s == 1 && m >= nbocc) && m != occ[p]) {
                        accumulate_ss_asym(ds_ss, occ[p], m, R_ooov_buf(m_ijk, All, All));
                    }
                }

                //   3a. OOOV (output (occ[p], m_sb)): - sum_b (k^dag m | q^dag b)_t1^{sb,s} T3(a,b,c) [p=0] / T3(b,a,c) [p=1]
                auto g_kmqb = build_g_qmr_t1(2, q, sb);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mac <- abc ; mb")
                                  : cg::EinsumFormatString("mac <- bac ; mb"),
                           0.0, &R_ooov_buf, -1.0, T3, g_kmqb);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (!(sb == 1 && m >= nbocc)) {
                        accumulate_ab(occ[p], m, transpose_ab, R_ooov_buf(m_ijk, All, All));
                    }
                }

                //   3b. OOOV (output (m_s, k)): - sum_b (occ[p]^dag m | q^dag b)_t1^{s,s} T3(a,b,c) [p=0] / T3(b,a,c) [p=1]
                auto g_pmqb = build_g_qmr_t1(p, q, s);
                cg::einsum(p == 0 ? cg::EinsumFormatString("mac <- abc ; mb")
                                  : cg::EinsumFormatString("mac <- bac ; mb"),
                           0.0, &R_ooov_buf, -1.0, T3, g_pmqb);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    const int m = lmotriplet_to_lmos_ro_[ijk][m_ijk];
                    if (!(s == 1 && m >= nbocc)) {
                        accumulate_ab(m, k, transpose_ab, R_ooov_buf(m_ijk, All, All));
                    }
                }
            }
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
    }
    } // end omp parallel

}

void RO_DLPNOCCSDT::ro_ccsdt_rho_dbck_contribution(ROTriplesDensity& rho_cont,
                                                   std::array<std::vector<Tensor<double, 3>>, 4>* Z_iajbkc) {
    // Factorized cross-domain T3 contribution to rho_dbck[s1][s2][k](d, b, c) evaluated
    // once in each diagonal PNO domain kk, matching closed-shell DLPNOCCSDT::rho_dbck_contribution():
    //   Same-spin (s, s):   +(ld|me)^{s,s} t_{lmk}^{ebc,sss} - (ld|me)^{s,sb} t_{lkm}^{bce,ssb}
    //   Mixed-spin (s, sb): +(ld|me)^{s,s} t_{lmk}^{ebc,ssb} - (ld|me)^{s,sb} t_{mkl}^{ecb,sbsbs}
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);

#pragma omp parallel
    {
    std::optional<Lambda3Projection> projection;
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < naocc; ++k) {
        const int kk = i_j_to_ij_[k][k];
        const int nlmo_k = lmopair_to_lmos_[kk].size();
        const int naux_k = static_cast<int>(naux_pno(kk));
        const int npno_k = n_pno_[kk];

        Tensor<double, 3> T_buf("RO T_rho_buf", npno_k, npno_k, npno_k);
        if (Z_iajbkc) {
            for (int s1 = 0; s1 < 2; ++s1) {
                const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                for (int s2 = 0; s2 < 2; ++s2) {
                    const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    enforce_tno_cube_vvv(rho_cont[s1][s2][k], sp1, sp1, sp2, npno_k, nsomo);
                }
            }
        }

        Tensor<double, 3> q_ov_buf;
        const auto& q_ov_k = QIA_PNO(kk, q_ov_buf);
        Tensor<double, 3> q_mqe("RO q_mqe", nlmo_k, naux_k, npno_k);
        cg::permute("mQe <- Qme", &q_mqe, q_ov_k);

        std::unordered_map<int, Tensor<double, 2>> pno_tno_overlap;
        auto get_S_kk_lmn = [&](int lmn) -> const Tensor<double, 2>& {
            auto it = pno_tno_overlap.find(lmn);
            if (it == pno_tno_overlap.end()) {
                it = pno_tno_overlap.emplace(
                    lmn, tensor_overlap(
                        X_pno_[kk],
                        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[kk], lmotriplet_to_paos_ro_[lmn]),
                        X_tno_ro_[lmn], "S_kk_lmn")).first;
            }
            return it->second;
        };

        for (int l_k = 0; l_k < nlmo_k; ++l_k) {
            const int l = lmopair_to_lmos_[kk][l_k];
            TensorView<double, 2> q_l = q_mqe(l_k, All, All);
            for (int m_k = 0; m_k < nlmo_k; ++m_k) {
                const int m = lmopair_to_lmos_[kk][m_k];
                TensorView<double, 2> q_m = q_mqe(m_k, All, All);

                struct ActiveChannel {
                    int s1;
                    int s2;
                    TripleSpinCase spin;
                    int idx;
                    int o0;
                    int o1;
                    int o2;
                    double alpha;
                    bool mixed;
                    const char* fwd_spec;
                    const char* adj_spec;
                };
                std::vector<ActiveChannel> channels;
                channels.reserve(8);
                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    if (s == 1 && l >= nbocc) continue;

                    const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                    const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                    const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

                    // Same-spin rho_cont[s][s][k] (requires k valid for spin s)
                    if (!(s == 1 && k >= nbocc)) {
                        if (!(s == 1 && m >= nbocc)) {
                            const int lmk = connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                         triplet_key(l, m, k, naocc));
                            if (lmk != -1)
                                channels.push_back({s, s, spin_sss, lmk, l, m, k, 1.0, false, "dbc <- de ; ebc", "ebc <- de ; dbc"});
                        }
                        if (!(sb == 1 && m >= nbocc)) {
                            const int lkm = connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                         triplet_key(l, k, m, naocc));
                            if (lkm != -1)
                                channels.push_back({s, s, spin_ssb, lkm, l, k, m, -1.0, true, "dbc <- de ; bce", "bce <- de ; dbc"});
                        }
                    }

                    // Mixed-spin rho_cont[s][sb][k] (requires k valid for spin sb)
                    if (!(sb == 1 && k >= nbocc)) {
                        if (!(s == 1 && m >= nbocc)) {
                            const int lmk = connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                         triplet_key(l, m, k, naocc));
                            if (lmk != -1)
                                channels.push_back({s, sb, spin_ssb, lmk, l, m, k, 1.0, true, "dbc <- de ; ebc", "ebc <- de ; dbc"});
                        }
                        if (!(sb == 1 && m >= nbocc)) {
                            const int mkl = connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                         triplet_key(m, k, l, naocc));
                            if (mkl != -1)
                                channels.push_back({s, sb, spin_sbsbs, mkl, m, k, l, -1.0, true, "dbc <- de ; ecb", "ecb <- de ; dbc"});
                        }
                    }
                }
                if (channels.empty()) continue;

                Tensor<double, 2> g_de("(ld|me)", npno_k, npno_k);
                cg::gemm<true, false>(1.0, q_l, q_m, 0.0, &g_de);
                if (Z_iajbkc) {
                    for (const auto& ch : channels) {
                        cg::einsum(cg::EinsumFormatString(ch.adj_spec), &T_buf, g_de, rho_cont[ch.s1][ch.s2][k]);
                        auto& Z = (*Z_iajbkc)[static_cast<int>(ch.spin)][ch.idx];
                        DLPNOCCSDT::accumulate_lambda3(projection, Z, T_buf, get_S_kk_lmn(ch.idx), ch.o0, ch.o1, ch.o2, ch.alpha, ch.mixed);
                    }
                } else {
                    for (const auto& ch : channels) {
                        const int ts = static_cast<int>(ch.spin);
                        project_3d_tno_permuted_into(ro_triples_block(ts, ch.idx), get_S_kk_lmn(ch.idx),
                                                    n_tno_ro_[ch.idx], npno_k,
                                                    ro_triples_perm_order(ch.spin, ch.o0, ch.o1, ch.o2), T_buf);
                        cg::einsum(cg::EinsumFormatString(ch.fwd_spec), 1.0, &rho_cont[ch.s1][ch.s2][k], ch.alpha, g_de, T_buf);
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
    } // end omp parallel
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

void RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajbkc(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                              std::array<std::vector<Tensor<double, 3>>, 4>& R_iajbkc,
                                              const SpinFockNeighbors& weak_fock,
                                              const std::array<std::vector<Tensor<double, 1>>, 4>* lambda_iajbkc, Lambda3Intermediates<2>* lambda3_ints) {
    auto drho = lambda_iajbkc && !triplet_density_.empty() ? diagonal_density() : SinglesList{};
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);
    if (lambda_iajbkc) {
        for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens((*lambda_iajbkc)[ts]);
    }
    prime_tensor_liveness_tokens(q_io_ro_);
    prime_tensor_liveness_tokens(q_jo_ro_);
    prime_tensor_liveness_tokens(q_ko_ro_);
    prime_tensor_liveness_tokens(q_iv_ro_);
    prime_tensor_liveness_tokens(q_jv_ro_);
    prime_tensor_liveness_tokens(q_kv_ro_);
    prime_tensor_liveness_tokens(q_ov_ro_);
    prime_tensor_liveness_tokens(q_vv_ro_);
    for (int s = 0; s < 2; ++s) prime_tensor_liveness_tokens(T_n_ijk_spin_[s]);

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};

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

    // Jiang Eqs. (45)-(50)/(104)-(109). The adjoint always needs K_ldme,
    // even when all three virtual ladders are stationary and already built.
    struct RoTripletChiGraph {
        cg::Graph integrals{"ro_ccsdt_K_ldme"};
        cg::Graph graph{"ro_ccsdt_chi_tpl"};
        std::array<Tensor<double, 3>, 2> q_ov;
        std::array<Tensor<double, 3>, 2> q_vv;
        std::array<std::array<Tensor<double, 4>, 2>, 2> T_lm;
        std::array<std::array<Tensor<double, 4>, 2>, 2> K_ldme;
        std::array<Tensor<double, 4>, 2> chi_bcde_ss;
        Tensor<double, 4> chi_bcde_ab{"chi_bcde_ab", 1, 1, 1, 1};

        RoTripletChiGraph() {
            for (int s = 0; s < 2; ++s) {
                const std::string ss = std::to_string(s);
                q_ov[s] = Tensor<double, 3>("q_ov_" + ss, 1, 1, 1);
                q_vv[s] = Tensor<double, 3>("q_vv_" + ss, 1, 1, 1);
                chi_bcde_ss[s] = Tensor<double, 4>("chi_bcde_ss_" + ss, 1, 1, 1, 1);
                for (int s2 = 0; s2 < 2; ++s2) {
                    const std::string tag = ss + std::to_string(s2);
                    T_lm[s][s2] = Tensor<double, 4>("T_lm_" + tag, 1, 1, 1, 1);
                    K_ldme[s][s2] = Tensor<double, 4>("K_ldme_" + tag, 1, 1, 1, 1);
                }
            }
            auto& chi_tmp = graph.scratch<double, 4>("ro_chi_tmp", 1, 1, 1, 1);
            auto& K_lmde = graph.scratch<double, 4>("ro_K_lmde", 1, 1, 1, 1);
            {
                cg::CaptureGuard const guard(integrals);
                for (int s1 = 0; s1 < 2; ++s1) {
                    for (int s2 = 0; s2 < 2; ++s2) {
                        cg::einsum("ldme <- Qld ; Qme", 0.0, &K_ldme[s1][s2], 1.0, q_ov[s1], q_ov[s2]);
                    }
                }
            }
            {
                cg::CaptureGuard const guard(graph);
                for (int s = 0; s < 2; ++s) {
                    cg::einsum("dbec <- Qdb ; Qec", 0.0, &chi_tmp, 1.0, q_vv[s], q_vv[s]);
                    cg::permute("bcde <- dbec", 0.0, &chi_bcde_ss[s], 1.0, chi_tmp);
                    cg::permute("lmde <- ldme", 0.0, &K_lmde, 1.0, K_ldme[s][s]);
                    cg::einsum("bcde <- lmbc ; lmde", 1.0, &chi_bcde_ss[s], 0.5, T_lm[s][s], K_lmde);
                }
                cg::einsum("dbec <- Qdb ; Qec", 0.0, &chi_tmp, 1.0, q_vv[0], q_vv[1]);
                cg::permute("bcde <- dbec", 0.0, &chi_bcde_ab, 1.0, chi_tmp);
                cg::permute("lmde <- ldme", 0.0, &K_lmde, 1.0, K_ldme[0][1]);
                cg::einsum("bcde <- lmbc ; lmde", 1.0, &chi_bcde_ab, 1.0, T_lm[0][1], K_lmde);
            }
            for (int s = 0; s < 2; ++s) {
                integrals.annotate_dims(q_ov[s], {"naux", "nlmo", "ntno"});
                graph.annotate_dims(q_vv[s], {"naux", "ntno", "ntno"});
                graph.annotate_dims(chi_bcde_ss[s], {"ntno", "ntno", "ntno", "ntno"});
                for (int s2 = 0; s2 < 2; ++s2) {
                    integrals.annotate_dims(K_ldme[s][s2], {"nlmo", "ntno", "nlmo", "ntno"});
                    if (s > s2) continue;  // BA is obtained by permuting AB.
                    graph.annotate_dims(T_lm[s][s2], {"nlmo", "nlmo", "ntno", "ntno"});
                    graph.annotate_dims(K_ldme[s][s2], {"nlmo", "ntno", "nlmo", "ntno"});
                }
            }
            graph.annotate_dims(chi_bcde_ab, {"ntno", "ntno", "ntno", "ntno"});
            integrals.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::ScaleAbsorption>();
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    OmpFirstError triplet_error;
#pragma omp parallel
    {
        RoTripletChiGraph chi_tpl;
        std::optional<Lambda3Projection> projection;
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        if (triplet_error.has_error()) continue;
        try {
        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const int ntno_ijk = n_tno_ro_[ijk];

        bool any_active = false;
        for (int ts = 0; ts < 4; ++ts) {
            if (active_ijk_spin_[ts][ijk]) {
                if (!lambda_iajbkc) {
                    R_iajbkc[ts][ijk] = Tensor<double, 3>("R3", ntno_ijk, ntno_ijk, ntno_ijk);
                    R_iajbkc[ts][ijk].zero();
                }
                any_active = true;
            }
        }
        if (!any_active) continue;

        const int naux_ijk = static_cast<int>(q_io_ro_[ijk].dim(0));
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
                    connected_triplet(tmap, triplet_key(m, j, k, naocc)), connected_triplet(tmap, triplet_key(i, m, k, naocc)),
                    connected_triplet(tmap, triplet_key(i, j, m, naocc)), connected_triplet(tmap, triplet_key(j, k, m, naocc)),
                    connected_triplet(tmap, triplet_key(i, k, m, naocc)), connected_triplet(tmap, triplet_key(m, k, j, naocc))};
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
                        connected_triplet(tmap, triplet_key(i, l, m, naocc)), connected_triplet(tmap, triplet_key(j, l, m, naocc)),
                        connected_triplet(tmap, triplet_key(k, l, m, naocc)), connected_triplet(tmap, triplet_key(l, m, i, naocc)),
                        connected_triplet(tmap, triplet_key(l, m, j, naocc)), connected_triplet(tmap, triplet_key(l, m, k, naocc))};
                    for (const int n_idx : nbrs) {
                        if (n_idx != -1)
                            triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_ro_[n_idx]);
                    }
                }
            }
        }

        auto S_ijk = tensor_gemm<true, false>(
            X_tno_ro_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], triplet_ext_domain),
            "S_ijk_ext");
        std::unordered_map<int, Tensor<double, 2>> pno_overlap_cache;
        std::unordered_map<int, Tensor<double, 2>> tno_overlap_cache;

        auto get_S_pno = [&](int pq) -> const Tensor<double, 2>& {
            auto it = pno_overlap_cache.find(pq);
            if (it == pno_overlap_cache.end()) {
                it = pno_overlap_cache.emplace(
                    pq, tensor_gemm<false, false>(
                        subtensor_cols(S_ijk, index_list(triplet_ext_domain, lmopair_to_paos_[pq])),
                        X_pno_[pq], "S_ijk_pq")).first;
            }
            return it->second;
        };

        auto get_S_tno = [&](int lmn) -> const Tensor<double, 2>& {
            auto it = tno_overlap_cache.find(lmn);
            if (it == tno_overlap_cache.end()) {
                const auto& paos_lmn = lmotriplet_to_paos_ro_[lmn];
                const auto idx_vec = index_list(triplet_ext_domain, paos_lmn);
                if (idx_vec.size() == paos_lmn.size()) {
                    it = tno_overlap_cache.emplace(
                        lmn, tensor_gemm<false, false>(subtensor_cols(S_ijk, idx_vec), X_tno_ro_[lmn], "S_ijk_lmn")).first;
                } else {
                    it = tno_overlap_cache.emplace(
                        lmn, tensor_overlap(
                            X_tno_ro_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], paos_lmn),
                            X_tno_ro_[lmn], "S_ijk_lmn")).first;
                }
            }
            return it->second;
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
        Tensor<double, 1> gamma_Q_tot("RO gamma_Q_tot", naux_ijk);

        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            q_ov_s[s] = q_ov_ro_[ijk];
            enforce_tno_df_qov(q_ov_s[s], lmos_ijk, sigma, nbocc, ntno_ijk, nsomo);

            q_vv_s[s] = q_vv_ro_[ijk];
            enforce_tno_df_qvv(q_vv_s[s], sigma, ntno_ijk, nsomo);
            q_vv_t1[s] = q_vv_s[s];

            // Bare F_ld^s (retains off-diagonal f_{ld}^s for non-Brillouin references)
            F_ld[s] = tensor_gemm<false, false>(
                subtensor_rows_and_cols(F_lmo_pao_spin[s], lmos_ijk, lmotriplet_to_paos_ro_[ijk]), X_tno_ro_[ijk],
                "RO F_ld");
            enforce_tno_mat_ov(F_ld[s], lmos_ijk, sigma, sigma, nbocc, ntno_ijk, nsomo);

            // Bare F_ad^s: MUST copy full spin-dependent F_tno_spin_[s][ijk] (not just diagonal!)
            // because the common spatial TNOs diagonalize (F^a + F^b)/2 and append SOMOs.
            F_ad[s] = F_tno_spin_[s][ijk];
            enforce_tno_mat_vv(F_ad[s], sigma, sigma, ntno_ijk, nsomo);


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

        // Build all spin-resolved T1-dressed DF factors and T1-dressed Fock blocks
        {
            for (int s = 0; s < 2; ++s) {
                const auto& T_n_s = T_n_ijk_spin_[s][ijk];
                for (int p = 0; p < 3; ++p) {
                    cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1[s][p],  1.0, q_ov_s[s], T_o_s[s][p]);
                    cg::gemm<false, false>(-1.0, q_io_t1[s][p], T_n_s, 1.0, &q_iv_t1[s][p]);
                    cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1[s][p],  1.0, q_vv_s[s], T_o_s[s][p]);
                }
                cg::einsum("Qdb <- Qld ; lb", 1.0, &q_vv_t1[s], -1.0, q_ov_s[s], T_n_s);
                if (triplet_density_.empty())
                    cg::einsum("Q <- Qme ; me", static_cast<double>(s), &gamma_Q_tot, 1.0, q_ov_s[s], T_n_s);
            }
            // Total Coulomb T1 density: gamma_Q = gamma_Q(Alpha) + gamma_Q(Beta)
            if (!triplet_density_.empty()) gamma_Q_tot = rho_Q_[triplet_density_[ijk]];

            Tensor<double, 3> F_ld_K("RO F_ld_K", naux_ijk, nlmo_ijk, nlmo_ijk);
            Tensor<double, 2> F_li_K("RO F_li_K", naux_ijk, ntno_ijk);
            Tensor<double, 3> F_ad_K("RO F_ad_K", naux_ijk, ntno_ijk, nlmo_ijk);
            for (int s = 0; s < 2; ++s) {
                const auto& T_n_s = T_n_ijk_spin_[s][ijk];
                // F~_ld^s (Coulomb alpha+beta, exchange s only)
                cg::einsum("ld <- Qld ; Q", 1.0, &F_ld[s], 1.0, q_ov_s[s], gamma_Q_tot);
                cg::einsum("Qlm <- Qle ; me", &F_ld_K, q_ov_s[s], T_n_s);
                cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld[s], -1.0, F_ld_K, q_ov_s[s]);

                // F~_li^s, F~_lj^s, F~_lk^s
                for (int p = 0; p < 3; ++p) {
                    cg::einsum("l <- Ql ; Q", 1.0, &F_li[s][p], 1.0, q_io_s[s][p], gamma_Q_tot);
                    cg::gemm<false, false>(1.0, q_io_s[s][p], T_n_s, 0.0, &F_li_K);
                    cg::einsum("l <- Qla ; Qa", 1.0, &F_li[s][p], -1.0, q_ov_s[s], F_li_K);
                    cg::einsum("l <- ld ; d", 1.0, &F_li[s][p], 1.0, F_ld[s], T_o_s[s][p]);
                }

                // F~_ad^s
                cg::einsum("ad <- Qad ; Q", 1.0, &F_ad[s], 1.0, q_vv_s[s], gamma_Q_tot);
                cg::einsum("Qam <- Qae ; me", &F_ad_K, q_vv_s[s], T_n_s);
                cg::einsum("ad <- Qam ; Qmd", 1.0, &F_ad[s], -1.0, F_ad_K, q_ov_s[s]);
                cg::gemm<true, false>(-1.0, T_n_s, F_ld[s], 1.0, &F_ad[s]);
            }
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
                const int lm = connected_pair(l, m);
                if (lm == -1) continue;
                const auto& S_ijk_lm = get_S_pno(lm);

                for (int s1 = 0; s1 < 2; ++s1) {
                    if (s1 == 1 && l >= nbocc) continue;
                    const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    for (int s2 = 0; s2 < 2; ++s2) {
                        if (s2 == 1 && m >= nbocc) continue;
                        const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
                        auto T_proj = tensor_project(S_ijk_lm, T_iajb_spin_helper(lm, sp1, sp2), false,
                                                     "RO T_proj");
                        if (s1 == 0 && nsomo > 0) {
                            for (int a = ntno_alpha; a < ntno_ijk; ++a) {
                                for (int b = 0; b < ntno_ijk; ++b) T_proj(a, b) = 0.0;
                            }
                        }
                        if (s2 == 0 && nsomo > 0) {
                            for (int a = 0; a < ntno_ijk; ++a) {
                                for (int b = ntno_alpha; b < ntno_ijk; ++b) T_proj(a, b) = 0.0;
                            }
                        }
                        ::memcpy(&T_lm_spin[s1][s2](l_ijk, m_ijk, 0, 0), T_proj.data(),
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


        // Only right-hand blocks can survive a Lambda sweep. Missing blocks
        // and all forward intermediates have triplet-local lifetimes.
        using Intermediates = Lambda3Intermediates<2>;
        Intermediates::Block local;
        Intermediates::Particle local_particle;
        Intermediates::Ring local_ring;
        Intermediates::Ladder local_ladder;
        auto& fixed = lambda3_ints ? lambda3_ints->get(ijk, local) : local;
        auto& rho_ljck = fixed.ljck;
        auto& chi_li = fixed.li;
        auto& chi_ad = fixed.ad;
        auto& chi_lmjk_ss = fixed.lmjk;
        auto& chi_lmjk_mix = fixed.lmjk_mix;
        auto& rho_dbck = fixed.dbck ? *fixed.dbck : local_particle;
        auto& ring_chi = fixed.ring ? *fixed.ring : local_ring;
        auto& chi_ladi_ss = ring_chi.same_spin;
        // Mixed blocks are indexed by the first spin. The other spin is always 1-s.
        auto& chi_ladi_dir = ring_chi.direct;
        auto& chi_lida_exch = ring_chi.exchange;
        auto& chi_bcde = fixed.ladder ? *fixed.ladder : local_ladder;
        auto& chi_bcde_ab = chi_bcde[2];  // BA uses the permuted AB block.
        const bool build_particle = !fixed.ready || !fixed.dbck;
        const bool build_ring = !fixed.ready || !fixed.ring;
        const bool build_ladder = !fixed.ready || (!fixed.ladder && !fixed.chi_rank);
        if (fixed.ready && fixed.chi_rank) lambda3_ints->read_chi(ijk, ntno_ijk, local_ladder);
        std::array<std::array<Tensor<double, 4>, 2>, 2> K_ldme;
        constexpr std::array<std::pair<int, int>, 3> short_occ_pairs = {
            std::pair{1, 2}, {0, 2}, {0, 1}};

        if (build_ladder) {
            for (int s = 0; s < 2; ++s)
                chi_bcde[s] = Tensor<double, 4>("RO chi_bcde_ss", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
            chi_bcde_ab = Tensor<double, 4>("RO chi_bcde_ab", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
        }
        for (int s1 = 0; s1 < 2; ++s1) {
            if (!fixed.ready) {
                chi_ad[s1] = F_ad[s1];
                for (int p = 0; p < 3; ++p) {
                    chi_li[s1][p] = F_li[s1][p];
                    chi_lmjk_ss[s1][p] = Tensor<double, 2>("RO chi_lmjk_ss", nlmo_ijk, nlmo_ijk);
                    chi_lmjk_ss[s1][p].zero();
                }
                for (int idx = 0; idx < 2; ++idx) {
                    chi_lmjk_mix[s1][idx] = Tensor<double, 2>("RO chi_lmjk_mix", nlmo_ijk, nlmo_ijk);
                    chi_lmjk_mix[s1][idx].zero();
                }
            }
            if (build_ring) {
                for (int p = 0; p < 3; ++p) {
                    chi_ladi_ss[s1][p] = Tensor<double, 3>("RO chi_ladi_ss", nlmo_ijk, ntno_ijk, ntno_ijk);
                    chi_ladi_ss[s1][p].zero();
                    chi_ladi_dir[s1][p] = Tensor<double, 3>("RO chi_ladi_dir", nlmo_ijk, ntno_ijk, ntno_ijk);
                    chi_ladi_dir[s1][p].zero();
                    chi_lida_exch[s1][p] = Tensor<double, 3>("RO chi_lida_exch", nlmo_ijk, ntno_ijk, ntno_ijk);
                    chi_lida_exch[s1][p].zero();
                }
            }
            for (int s2 = 0; s2 < 2; ++s2) {
                K_ldme[s1][s2] = Tensor<double, 4>("RO K_ldme", nlmo_ijk, ntno_ijk, nlmo_ijk, ntno_ijk);
                if (build_particle) {
                    for (int p = 0; p < 3; ++p) {
                        rho_dbck[s1][s2][p] = Tensor<double, 3>(s1 == s2 ? "RO rho_dbck_ss" : "RO rho_dbck_ab",
                                                               ntno_ijk, ntno_ijk, ntno_ijk);
                        rho_dbck[s1][s2][p].zero();
                    }
                }
                if (fixed.ready) continue;
                for (int pid = 0; pid < 6; ++pid) {
                    rho_ljck[s1][s2][pid] = Tensor<double, 2>(s1 == s2 ? "RO rho_ljck_ss" : "RO rho_ljck_ab",
                                                              nlmo_ijk, ntno_ijk);
                    rho_ljck[s1][s2][pid].zero();
                }
            }
        }

        // Pre-construct read-only TensorViews for T_lm_spin and q_ov_s slices (alive through execute()).
        // Index helpers: lo/om_idx(s1, s2, p) = (s1 * 2 + s2) * 3 + p; pq_idx(s1, s2, p, q) = (s1 * 2 + s2) * 9 + p * 3 + q.
        std::vector<TensorView<double, 3>> T_lo_views;
        std::vector<TensorView<double, 3>> T_om_views;
        std::vector<TensorView<double, 2>> T_pq_views;
        T_lo_views.reserve(12);
        T_om_views.reserve(12);
        T_pq_views.reserve(36);
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int p = 0; p < 3; ++p) {
                    T_lo_views.push_back(T_lm_spin[s1][s2](All, occ_pos[p], All, All));
                    T_om_views.push_back(T_lm_spin[s1][s2](occ_pos[p], All, All, All));
                    for (int q = 0; q < 3; ++q) {
                        T_pq_views.push_back(T_lm_spin[s1][s2](occ_pos[p], occ_pos[q], All, All));
                    }
                }
            }
        }
        auto get_T_lo = [&](int s1, int s2, int p) -> const TensorView<double, 3>& {
            return T_lo_views[(s1 * 2 + s2) * 3 + p];
        };
        auto get_T_om = [&](int s1, int s2, int p) -> const TensorView<double, 3>& {
            return T_om_views[(s1 * 2 + s2) * 3 + p];
        };
        auto get_T_pq = [&](int s1, int s2, int p, int q) -> const TensorView<double, 2>& {
            return T_pq_views[(s1 * 2 + s2) * 9 + p * 3 + q];
        };

        // K participates in the ring, hole and reverse contractions.
        auto& integrals = chi_tpl.integrals;
        integrals.clear_bindings();
        integrals.bind_begin();
        for (int s = 0; s < 2; ++s) {
            const std::string ss = std::to_string(s);
            integrals.bind_add("q_ov_" + ss, q_ov_s[s]);
            for (int t = 0; t < 2; ++t)
                integrals.bind_add("K_ldme_" + ss + std::to_string(t), K_ldme[s][t]);
        }
        integrals.bind_commit();
        integrals.execute();

        if (!fixed.ready) {
            for (int s = 0; s < 2; ++s) {
                const int sb = 1 - s;
                cg::einsum("ad <- ldme ; lmae", 1.0, &chi_ad[s], -1.0, K_ldme[s][s], T_lm_spin[s][s]);
                cg::einsum("ad <- ldme ; lmae", 1.0, &chi_ad[s], -1.0, K_ldme[s][sb], T_lm_spin[s][sb]);
            }
        }
        if (build_ladder) {
            chi_tpl.graph.clear_bindings();
            chi_tpl.graph.bind_begin();
            for (int s = 0; s < 2; ++s) {
                const std::string ss = std::to_string(s);
                chi_tpl.graph.bind_add("q_vv_" + ss, q_vv_t1[s]);
                chi_tpl.graph.bind_add("chi_bcde_ss_" + ss, chi_bcde[s]);
                for (int s2 = s; s2 < 2; ++s2) {
                    const std::string tag = ss + std::to_string(s2);
                    chi_tpl.graph.bind_add("T_lm_" + tag, T_lm_spin[s][s2]);
                    chi_tpl.graph.bind_add("K_ldme_" + tag, K_ldme[s][s2]);
                }
            }
            chi_tpl.graph.bind_add("chi_bcde_ab", chi_bcde_ab);
            chi_tpl.graph.bind_commit();
            chi_tpl.graph.execute();
            if (fixed.chi_rank) lambda3_ints->write_chi(ijk, local_ladder);
        }

        if (build_particle) {
            Tensor<double, 3> buf_cube("RO buf_cube", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> t_bc_buf("RO t_bc_buf", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> K_lmd("RO K_lmd", nlmo_ijk, nlmo_ijk, ntno_ijk);
            Tensor<double, 2> q_c_int("RO q_c_int", naux_ijk, ntno_ijk);

            // => Step 3: Build rho_dbck[s1][s2][p](d, b, c) for p in {0, 1, 2} <= //
            //   Same-spin (s, s):   (d, b, c, occ[p]) all spin s; antisymmetric in (b, c).
            //   Mixed-spin (s, sb): (d, b) spin s, (c, occ[p]) spin sb.
            for (int p = 0; p < 3; ++p) {
                const int o = occ[p];
                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;

                    // --- (3a) Same-spin rho_dbck[s][s][p](d, b, c) ---
                    if (!(s == 1 && o >= nbocc)) {
                        // <bc||dk>_t1^{s,s} = (b^dag d|c^dag k)_t1 - (b<->c)
                        cg::einsum("dbc <- Qdb ; Qc", &buf_cube, q_vv_t1[s], q_iv_t1[s][p]);
                        cg::permute("dbc <- dbc", 0.0, &rho_dbck[s][s][p],  1.0, buf_cube);
                        cg::permute("dbc <- dcb", 1.0, &rho_dbck[s][s][p], -1.0, buf_cube);
                        // - F~_ld^s t_{lk}^{bc,ss}
                        cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck[s][s][p], -1.0, F_ld[s], get_T_lo(s, s, p));
                        // + (l^dag d|m^dag k)_t1^{s,s} t_{lm}^{bc,ss}
                        cg::einsum("lmd <- Qld ; Qm", &K_lmd, q_ov_s[s], q_io_t1[s][p]);
                        cg::einsum("dbc <- lmd ; lmbc", 1.0, &rho_dbck[s][s][p], 1.0, K_lmd, T_lm_spin[s][s]);
                        // + P(bc) [ (b^dag d|l^dag e)_t1 (t_{lk}^{ec,ss} + t_{lk}^{ec,sbs}) - (b^dag e|l^dag d)_t1 t_{lk}^{ec,ss} ]
                        cg::einsum("Qc <- Qle ; lec", 0.0, &q_c_int, 1.0, q_ov_s[s],  get_T_lo(s, s, p));
                        cg::einsum("Qc <- Qle ; lec", 1.0, &q_c_int, 1.0, q_ov_s[sb], get_T_lo(sb, s, p));
                        cg::einsum("dbc <- Qdb ; Qc", 0.0, &t_bc_buf, 1.0, q_vv_t1[s], q_c_int);
                        cg::axpy(1.0, t_bc_buf, &rho_dbck[s][s][p]);
                        cg::permute("dbc <- dcb", 1.0, &rho_dbck[s][s][p], -1.0, t_bc_buf);
                    }

                    // --- (3b) Mixed-spin rho_dbck[s][sb][p](d, b, c) ---
                    if (!(sb == 1 && o >= nbocc)) {
                        // <b_s c_sb|d_s k_sb>_t1 = (b^dag d|c^dag k)_t1
                        cg::einsum("dbc <- Qdb ; Qc", &rho_dbck[s][sb][p], q_vv_t1[s], q_iv_t1[sb][p]);
                        // - F~_ld^s t_{lk}^{bc,s sb}
                        cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck[s][sb][p], -1.0, F_ld[s], get_T_lo(s, sb, p));
                        // + (l^dag d|m^dag k)_t1^{s,sb} t_{lm}^{bc,s sb}
                        cg::einsum("lmd <- Qld ; Qm", &K_lmd, q_ov_s[s], q_io_t1[sb][p]);
                        cg::einsum("dbc <- lmd ; lmbc", 1.0, &rho_dbck[s][sb][p], 1.0, K_lmd, T_lm_spin[s][sb]);
                        // + direct (b^dag d|l^dag e)_t1 (t_{lk}^{ec,ssb} + t_{lk}^{ec,sbsb})
                        cg::einsum("Qc <- Qle ; lec", 0.0, &q_c_int, 1.0, q_ov_s[s],  get_T_lo(s, sb, p));
                        cg::einsum("Qc <- Qle ; lec", 1.0, &q_c_int, 1.0, q_ov_s[sb], get_T_lo(sb, sb, p));
                        cg::einsum("dbc <- Qdb ; Qc", 1.0, &rho_dbck[s][sb][p], 1.0, q_vv_t1[s], q_c_int);
                    }
                }
            }

            // Eq. (101), as in TripletMainGraph. Build (l d | e b) once per
            // local tile and spin channel. Qov already masks unoccupied beta rows.
            // The ss block needs A(bc), while the mixed block has two distinct
            // exchange integrals, (l d | e b) and (l d | e c).
            constexpr int block = 4;
            Tensor<double, 4> K_dble("RO K_dble", ntno_ijk, ntno_ijk, std::min(block, nlmo_ijk), ntno_ijk);
            for (int s = 0; s < 2; ++s) {
                const int sb = 1 - s;
                for (int l = 0; l < nlmo_ijk; l += block) {
                    const int end = std::min(l + block, nlmo_ijk);
                    const einsums::Range rows{l, end};
                    const auto Qld = q_ov_s[s](All, rows, All);
                    K_dble.resize(ntno_ijk, ntno_ijk, end - l, ntno_ijk);
                    cg::einsum("dble <- Qld ; Qeb", &K_dble, Qld, q_vv_t1[s]);
                    for (int p = 0; p < 3; ++p) {
                        if (s == 0 || occ[p] < nbocc) {
                            const auto T_ss = T_lm_spin[s][s](rows, occ_pos[p], All, All);
                            cg::einsum("dbc <- dble ; lec", &t_bc_buf, K_dble, T_ss);
                            cg::axpy(-1.0, t_bc_buf, &rho_dbck[s][s][p]);
                            cg::permute("dbc <- dcb", 1.0, &rho_dbck[s][s][p], 1.0, t_bc_buf);
                        }
                        if (sb == 1 && occ[p] >= nbocc) continue;
                        const auto T_ab = T_lm_spin[s][sb](rows, occ_pos[p], All, All);
                        cg::einsum("dbc <- dble ; lec", 1.0, &rho_dbck[s][sb][p], -1.0, K_dble, T_ab);
                    }
                    cg::einsum("dcle <- Qld ; Qec", &K_dble, Qld, q_vv_t1[sb]);
                    for (int p = 0; p < 3; ++p) {
                        if (sb == 1 && occ[p] >= nbocc) continue;
                        const auto T_ab = T_lm_spin[s][sb](rows, occ_pos[p], All, All);
                        cg::einsum("dbc <- dcle ; lbe", 1.0, &rho_dbck[s][sb][p], -1.0, K_dble, T_ab);
                    }
                }
            }
        }
        if (!fixed.ready) {
            Tensor<double, 3> q_le_int("RO q_le_int", naux_ijk, nlmo_ijk, ntno_ijk);
            // => Step 4: Build rho_ljck[s1][s2][pair_idx](l, c) (T2 terms) for ordered pairs (p_j, p_k) <= //
            //   Same-spin (s, s):   (l, p_j, c, p_k) all spin s; antisymmetric in (p_j, p_k).
            //   Mixed-spin (s, sb): (l, p_j) spin s, (c, p_k) spin sb.
            // Share K_ljmd[s_j][s_m][pj](l, m, d) = (l^dag occ[pj] | m^dag d) across all pids!
            std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> K_ljmd_shared;
            for (int s1 = 0; s1 < 2; ++s1) {
                for (int s2 = 0; s2 < 2; ++s2) {
                    for (int pj = 0; pj < 3; ++pj) {
                        K_ljmd_shared[s1][s2][pj] = Tensor<double, 3>("RO K_ljmd", nlmo_ijk, nlmo_ijk, ntno_ijk);
                        cg::einsum("lmd <- Ql ; Qmd", &K_ljmd_shared[s1][s2][pj], q_io_t1[s1][pj], q_ov_s[s2]);
                    }
                }
            }

            for (int pid = 0; pid < 6; ++pid) {
                const int pj = ordered_pairs[pid].first;
                const int pk = ordered_pairs[pid].second;
                const int oj = occ[pj], ok = occ[pk];

                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;

                    // --- (4a) Same-spin rho_ljck[s][s][pid](l, c) ---
                    // Compute directly for pj < pk; negate for pj > pk after T3 terms (exact antisymmetry in j, k)!
                    if (pj < pk && oj != ok && !(s == 1 && (oj >= nbocc || ok >= nbocc))) {
                        // <lc||jk>_t1^{s,s} = (l^dag j|c^dag k)_t1 - (l^dag k|c^dag j)_t1
                        cg::gemm<true, false>(1.0, q_io_t1[s][pj], q_iv_t1[s][pk], 0.0, &rho_ljck[s][s][pid]);
                        cg::gemm<true, false>(-1.0, q_io_t1[s][pk], q_iv_t1[s][pj], 1.0, &rho_ljck[s][s][pid]);

                        // + (l^dag d|c^dag e)_t1^{s,s} t_{jk}^{de,ss}
                        cg::einsum("Qle <- Qld ; de", &q_le_int, q_ov_s[s], get_T_pq(s, s, pj, pk));
                        cg::einsum("lc <- Qle ; Qec", 1.0, &rho_ljck[s][s][pid], 1.0, q_le_int, q_vv_t1[s]);

                        // + P(jk) [ ((l^dag j|m^dag d) - (m^dag j|l^dag d)) t_{mk}^{dc,ss} + (l^dag j|m^dag d) t_{mk}^{dc,sbs} ]
                        //   Split into (j, k) minus (k, j):
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_shared[s][s][pj],  get_T_lo(s, s, pk));
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_shared[s][s][pj],  get_T_lo(s, s, pk));
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_shared[s][sb][pj], get_T_lo(sb, s, pk));
                        //   Minus (k, j):
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_shared[s][s][pk],  get_T_lo(s, s, pj));
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][s][pid],  1.0, K_ljmd_shared[s][s][pk],  get_T_lo(s, s, pj));
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][s][pid], -1.0, K_ljmd_shared[s][sb][pk], get_T_lo(sb, s, pj));
                    }

                    // --- (4b) Mixed-spin rho_ljck[s][sb][pid](l, c) ---
                    if (!(s == 1 && oj >= nbocc) && !(sb == 1 && ok >= nbocc)) {
                        // <l_s c_sb|j_s k_sb>_t1 = (l^dag j|c^dag k)_t1
                        cg::gemm<true, false>(1.0, q_io_t1[s][pj], q_iv_t1[sb][pk], 0.0, &rho_ljck[s][sb][pid]);
                        // + (l^dag d|c^dag e)_t1^{s,sb} t_{jk}^{de,s sb}
                        cg::einsum("Qle <- Qld ; de", &q_le_int, q_ov_s[s], get_T_pq(s, sb, pj, pk));
                        cg::einsum("lc <- Qle ; Qec", 1.0, &rho_ljck[s][sb][pid], 1.0, q_le_int, q_vv_t1[sb]);
                        // + ((l^dag j|m^dag d) - (m^dag j|l^dag d)) t_{mk}^{dc,ssb} + (l^dag j|m^dag d) t_{mk}^{dc,sbsb}
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][sb][pid],  1.0, K_ljmd_shared[s][s][pj],  get_T_lo(s, sb, pk));
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][sb][pid], -1.0, K_ljmd_shared[s][s][pj],  get_T_lo(s, sb, pk));
                        cg::einsum("lc <- lmd ; mdc", 1.0, &rho_ljck[s][sb][pid],  1.0, K_ljmd_shared[s][sb][pj], get_T_lo(sb, sb, pk));
                        // - (m^dag k|l^dag d)_t1^{sb,s} t_{jm}^{dc,s sb}
                        cg::einsum("lc <- mld ; mdc", 1.0, &rho_ljck[s][sb][pid], -1.0, K_ljmd_shared[sb][s][pk], get_T_om(s, sb, pj));
                    }
                }
            }
        }
        if (!fixed.ready) {
            Tensor<double, 3> q_le_int("RO q_le_int", naux_ijk, nlmo_ijk, ntno_ijk);
            // => Step 5: Build remaining spin-resolved chi intermediates (analogue of Jiang Eqs. (45)-(50)/(104)-(109)) <= //
            // 5a. chi_li[s][p](l)
            Tensor<double, 2> chi_li_tmp("RO chi_li_tmp", naux_ijk, ntno_ijk);
            for (int s = 0; s < 2; ++s) {
                const int sb = 1 - s;
                for (int p = 0; p < 3; ++p) {
                    if (s == 1 && occ[p] >= nbocc) continue;
                    cg::einsum("Qd <- Qme ; mde", 0.0, &chi_li_tmp, 1.0, q_ov_s[s],  get_T_om(s, s, p));
                    cg::einsum("Qd <- Qme ; mde", 1.0, &chi_li_tmp, 1.0, q_ov_s[sb], get_T_om(s, sb, p));
                    cg::einsum("l <- Qld ; Qd", 1.0, &chi_li[s][p], 1.0, q_ov_s[s], chi_li_tmp);
                }
            }

            // 5c. chi_lmjk: same-spin for the 3 pairs (1,2), (0,2), (0,1); mixed-spin for (1,2) and (0,2)
            for (int s = 0; s < 2; ++s) {
                const int sb = 1 - s;
                for (int p_idx = 0; p_idx < 3; ++p_idx) {
                    const int pj = short_occ_pairs[p_idx].first;
                    const int pk = short_occ_pairs[p_idx].second;
                    if (occ[pj] == occ[pk] || (s == 1 && (occ[pj] >= nbocc || occ[pk] >= nbocc))) continue;
                    cg::gemm<true, false>(1.0, q_io_t1[s][pj], q_io_t1[s][pk], 0.0, &chi_lmjk_ss[s][p_idx]);
                    cg::einsum("Qle <- Qld ; de", &q_le_int, q_ov_s[s], get_T_pq(s, s, pj, pk));
                    cg::einsum("lm <- Qle ; Qme", 1.0, &chi_lmjk_ss[s][p_idx], 0.5, q_le_int, q_ov_s[s]);
                }
                // Mixed-spin chi_lmjk_mix[s][idx]: l,pj have spin s; m,pk have spin sb (idx=0: (1,2), idx=1: (0,2))
                for (int idx = 0; idx < 2; ++idx) {
                    const int pj = (idx == 0) ? 1 : 0;
                    const int pk = 2;
                    if ((s == 1 && occ[pj] >= nbocc) || (sb == 1 && occ[pk] >= nbocc)) continue;
                    cg::gemm<true, false>(1.0, q_io_t1[s][pj], q_io_t1[sb][pk], 0.0, &chi_lmjk_mix[s][idx]);
                    cg::einsum("Qle <- Qld ; de", &q_le_int, q_ov_s[s], get_T_pq(s, sb, pj, pk));
                    cg::einsum("lm <- Qle ; Qme", 1.0, &chi_lmjk_mix[s][idx], 1.0, q_le_int, q_ov_s[sb]);
                }
            }
        }
        if (build_ring) {
            // 5d. chi_ladi (3 spin types, analogue of closed-shell chi_ldai and chi_lida):
            //   chi_ladi_ss[s][p](l, a, d):     all spin s  (i = occ[p])
            //   chi_ladi_dir[s][p](l, a, d): (l, d)=s, (a, i=occ[p])=sb
            //   chi_lida_exch[s][p](l, d, a): (l, i=occ[p])=s, (d, a)=sb  [stores -chi_{L_s D_sb}^{A_sb I_s}]
            for (int p = 0; p < 3; ++p) {
                const int o = occ[p];
                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    // Same-spin chi_ladi_ss[s][p](l, a, d)
                    if (!(s == 1 && o >= nbocc)) {
                        cg::einsum("lad <- Qld ; Qa",  0.0, &chi_ladi_ss[s][p],  1.0, q_ov_s[s], q_iv_t1[s][p]);
                        cg::einsum("lad <- Ql ; Qda",  1.0, &chi_ladi_ss[s][p], -1.0, q_io_t1[s][p], q_vv_t1[s]);
                        cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_ss[s][p],  1.0, K_ldme[s][s],  get_T_om(s, s, p));
                        cg::einsum("lad <- lemd ; mae", 1.0, &chi_ladi_ss[s][p], -1.0, K_ldme[s][s],  get_T_om(s, s, p));
                        cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_ss[s][p],  1.0, K_ldme[s][sb], get_T_om(s, sb, p));
                    }

                    // Mixed-spin direct chi_ladi_dir[s][p](l, a, d): (l, d)=s, (a, o)=sb
                    if (!(sb == 1 && o >= nbocc)) {
                        cg::einsum("lad <- Qld ; Qa",  0.0, &chi_ladi_dir[s][p],  1.0, q_ov_s[s], q_iv_t1[sb][p]);
                        cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_dir[s][p],  1.0, K_ldme[s][s],  get_T_om(sb, s, p));
                        cg::einsum("lad <- lemd ; mae", 1.0, &chi_ladi_dir[s][p], -1.0, K_ldme[s][s],  get_T_om(sb, s, p));
                        cg::einsum("lad <- ldme ; mae", 1.0, &chi_ladi_dir[s][p],  1.0, K_ldme[s][sb], get_T_om(sb, sb, p));
                    }

                    // Mixed-spin exchange chi_lida_exch[s][p](l, d, a): (l, o)=s, (d, a)=sb
                    if (!(s == 1 && o >= nbocc)) {
                        cg::einsum("lda <- Ql ; Qda",  0.0, &chi_lida_exch[s][p],  1.0, q_io_t1[s][p], q_vv_t1[sb]);
                        cg::einsum("lda <- lemd ; mea", 1.0, &chi_lida_exch[s][p], -1.0, K_ldme[s][sb], get_T_om(s, sb, p));
                    }
                }
            }
        }

        // Complete rho_dbck (+ factorized diagonal-PNO T3 contribution + spin enforcement) and enforce chi_ad / chi_li.
        const Dim<3> tno3_dim{static_cast<size_t>(ntno_ijk),
                              static_cast<size_t>(ntno_ijk),
                              static_cast<size_t>(ntno_ijk)};
        for (int s = 0; s < 2; ++s) {
            const int sb = 1 - s;
            const SpinCase sp_s = (s == 0) ? SpinCase::Alpha : SpinCase::Beta;
            const SpinCase sp_sb = (sb == 0) ? SpinCase::Alpha : SpinCase::Beta;
            if (!fixed.ready) enforce_tno_mat_vv(chi_ad[s], sp_s, sp_s, ntno_ijk, nsomo);
            for (int p = 0; p < 3; ++p) {
                const int o = occ[p];
                if (!fixed.ready && (s == 0 || o < nbocc)) enforce_tno_vec_o(chi_li[s][p], lmos_ijk, sp_s, nbocc);
                if (!build_particle) continue;
                const int oo = i_j_to_ij_[o][o];
                const auto& S_ijk_oo = get_S_pno(oo);
                if (!(s == 1 && o >= nbocc)) {
                    // + factorized T3 contribution from diagonal PNO domain oo
                    project_3d_tno_into(rho_dbck_cont[s][s][o], S_ijk_oo, n_pno_[oo], ntno_ijk, 1.0, 1.0,
                                       TensorView<double, 3>(rho_dbck[s][s][p].data(), tno3_dim));
                    enforce_tno_cube_vvv(rho_dbck[s][s][p], sp_s, sp_s, sp_s, ntno_ijk, nsomo);
                }
                if (!(sb == 1 && o >= nbocc)) {
                    project_3d_tno_into(rho_dbck_cont[s][sb][o], S_ijk_oo, n_pno_[oo], ntno_ijk, 1.0, 1.0,
                                       TensorView<double, 3>(rho_dbck[s][sb][p].data(), tno3_dim));
                    enforce_tno_cube_vvv(rho_dbck[s][sb][p], sp_s, sp_s, sp_sb, ntno_ijk, nsomo);
                }
            }
        }

        // Neighbor references are consumed in one contraction. Keep the self blocks
        // pinned and stream excess neighbors, including the two-hole ladder.
        Tensor<double, 3> streamed_t3;
        std::array<std::unordered_map<int, Tensor<double, 3>>, 4> T_tno_proj_cache;
        auto get_proj_t3_canon = [&](TripleSpinCase spin, int nbr) -> const Tensor<double, 3>& {
            const int ts_c = static_cast<int>(spin);
            auto it = T_tno_proj_cache[ts_c].find(nbr);
            if (it != T_tno_proj_cache[ts_c].end()) return it->second;
            if (nbr == ijk) return T_tno_proj_cache[ts_c].emplace(nbr, ro_triples_block(ts_c, nbr)).first->second;
            auto& cache = T_tno_proj_cache[ts_c];
            auto& proj = cache.size() - cache.count(ijk) < t3_neighbor_slots ? cache[nbr] : streamed_t3;
            if (!proj.data()) proj = Tensor<double, 3>("RO T_proj_canon", ntno_ijk, ntno_ijk, ntno_ijk);
            project_3d_tno_into(ro_triples_block(ts_c, nbr), get_S_tno(nbr), n_tno_ro_[nbr], ntno_ijk, 1.0, 0.0,
                                TensorView<double, 3>(proj.data(), tno3_dim));
            return proj;
        };
        auto get_proj_t3_permuted = [&](TripleSpinCase spin, int nbr, int o0, int o1, int o2,
                                        Tensor<double, 3>& scratch) -> const Tensor<double, 3>& {
            const auto& canon = get_proj_t3_canon(spin, nbr);
            const char* order = ro_triples_perm_order(spin, o0, o1, o2);
            if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') return canon;
            cg::permute(cg::PermuteFormatString(std::string("abc <- ") + order), 0.0, &scratch, 1.0, canon);
            return scratch;
        };

        // Complete rho_ljck (+ cross-domain T3 neighbor contractions, spin enforcement, and pj > pk antisymmetry).
        Tensor<double, 3> T_proj_buf("RO T_proj_buf", ntno_ijk, ntno_ijk, ntno_ijk);
        if (!fixed.ready) {
            for (int pid = 0; pid < 6; ++pid) {
                const int pj = ordered_pairs[pid].first;
                const int pk = ordered_pairs[pid].second;
                const int oj = occ[pj], ok = occ[pk];

                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    const SpinCase sp_s = (s == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    const SpinCase sp_sb = (sb == 0) ? SpinCase::Alpha : SpinCase::Beta;
                    const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                    const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                    const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

                    // Same-spin T3 terms: +(ld|me)^{s,s} t_{mjk}^{edc,sss} + (ld|me)^{s,sb} t_{jkm}^{dce,ssb}
                    if (pj < pk && oj != ok && !(s == 1 && (oj >= nbocc || ok >= nbocc))) {
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            const int mjk = !(s == 1 && m >= nbocc)
                                                ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                               triplet_key(m, oj, ok, naocc))
                                                : -1;
                            const int jkm = !(sb == 1 && m >= nbocc)
                                                ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                               triplet_key(oj, ok, m, naocc))
                                                : -1;
                            if (mjk != -1) {
                                TensorView<double, 3> K_ss = K_ldme[s][s](All, All, m_ijk, All);
                                const auto& T_mjk = get_proj_t3_permuted(spin_sss, mjk, m, oj, ok, T_proj_buf);
                                cg::einsum("lc <- lde ; edc", 1.0, &rho_ljck[s][s][pid], 1.0, K_ss, T_mjk);
                            }
                            if (jkm != -1) {
                                TensorView<double, 3> K_sb = K_ldme[s][sb](All, All, m_ijk, All);
                                const auto& T_jkm = get_proj_t3_permuted(spin_ssb, jkm, oj, ok, m, T_proj_buf);
                                cg::einsum("lc <- lde ; dce", 1.0, &rho_ljck[s][s][pid], 1.0, K_sb, T_jkm);
                            }
                        }
                        enforce_tno_mat_ov(rho_ljck[s][s][pid], lmos_ijk, sp_s, sp_s, nbocc, ntno_ijk, nsomo);
                    }

                    // Mixed-spin T3 terms: +(ld|me)^{s,s} t_{mjk}^{edc,ssb} + (ld|me)^{s,sb} t_{mkj}^{ecd,sbsbs}
                    if (!(s == 1 && oj >= nbocc) && !(sb == 1 && ok >= nbocc)) {
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            const int mjk = !(s == 1 && m >= nbocc)
                                                ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                               triplet_key(m, oj, ok, naocc))
                                                : -1;
                            const int mkj = !(sb == 1 && m >= nbocc)
                                                ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                               triplet_key(m, ok, oj, naocc))
                                                : -1;
                            if (mjk != -1) {
                                TensorView<double, 3> K_ss = K_ldme[s][s](All, All, m_ijk, All);
                                const auto& T_mjk = get_proj_t3_permuted(spin_ssb, mjk, m, oj, ok, T_proj_buf);
                                cg::einsum("lc <- lde ; edc", 1.0, &rho_ljck[s][sb][pid], 1.0, K_ss, T_mjk);
                            }
                            if (mkj != -1) {
                                TensorView<double, 3> K_sb = K_ldme[s][sb](All, All, m_ijk, All);
                                const auto& T_mkj = get_proj_t3_permuted(spin_sbsbs, mkj, m, ok, oj, T_proj_buf);
                                cg::einsum("lc <- lde ; ecd", 1.0, &rho_ljck[s][sb][pid], 1.0, K_sb, T_mkj);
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

        // => Step 6: Assemble R_iajbkc[ts][ijk] using TWO structural templates <= //
        Tensor<double, 3> work_cube("RO work_cube", ntno_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 3> v_cube("RO v_cube", ntno_ijk, ntno_ijk, ntno_ijk);

        constexpr std::array<std::array<int, 3>, 3> p_k_ij = {{{0, 1, 2}, {2, 1, 0}, {0, 2, 1}}};
        constexpr std::array<std::array<int, 3>, 3> p_i_jk = {{{0, 1, 2}, {1, 0, 2}, {2, 1, 0}}};

        if (lambda_iajbkc) {
            if (!projection) projection.emplace();
            // d(T2 rho) = dT2 rho + T2 d(rho). Retain the full right rho,
            // including its cross-domain T3 contraction, for the first term.
            fixed.ready = true;
            const auto& rho_p = rho_dbck;
            const auto& rho_h = rho_ljck;
            Lambda3Intermediates<2>::Particle D_dbck;
            Lambda3Intermediates<2>::Hole D_ljck;
            std::vector<TriplesAdjoint> density;
            density.reserve(2);
            for (int s = 0; s < 2; ++s) {
                // After the chi build Qiv can hold Qc for both rho adjoints.
                // Sum the two allowed spin channels once per occupied position.
                for (int p = 0; p < 3; ++p) {
                    if (s == 1 && occ[p] >= nbocc) continue;
                    for (int u = 0; u < 2; ++u)
                        cg::einsum("Qc <- Qme ; mec", 1.0, &q_iv_t1[s][p], 1.0, q_ov_s[u], get_T_lo(u, s, p));
                }
                density.emplace_back(s, 2, occ_pos, q_ov_s[s], q_vv_t1[s], F_ld[s],
                    std::array<const Tensor<double, 2>*, 3>{&q_io_t1[s][0], &q_io_t1[s][1], &q_io_t1[s][2]},
                    std::array<const Tensor<double, 2>*, 3>{&q_iv_t1[s][0], &q_iv_t1[s][1], &q_iv_t1[s][2]},
                    std::array<const Tensor<double, 4>*, 2>{&T_lm_spin[s][0], &T_lm_spin[s][1]},
                    std::array<const Tensor<double, 4>*, 2>{&K_ldme[s][0], &K_ldme[s][1]});
            }
            // D. A. Matthews, Ph.D. dissertation, UT Austin (2014), Appendix B,
            // Eqs. (B.1)-(B.3), (B.5). Use the stored dual metric throughout.
            // Reverse Eqs. (41)-(42) of the RO-CCSDT notes in spatial blocks.
            // Separate scratch holds dL/d(rho), the T2-Lambda3 density intermediates
            // of Matthews (2014), Appendix B, Eq. (B.3) at CCSDT.
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 2; ++t) {
                    for (auto& D : D_dbck[s][t]) {
                        D = Tensor<double, 3>("D_dbck", ntno_ijk, ntno_ijk, ntno_ijk);
                        D.zero();
                    }
                    for (auto& D : D_ljck[s][t]) {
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
                auto L_ijk = ROTriplesSpace(ts, ntno_ijk, nsomo).expand((*lambda_iajbkc)[ts][ijk]);
                triples_spin_enforcer(L_ijk, spin, i, j, k);
                antisymmetrize_ro_t3(L_ijk, spin);

                // W^T + V^T local: P(a/bc)^T L = P(c/ab)^T L = 3 L for AAA/BBB,
                // P(ab)^T L = 2 L for AAB/BBA. Keep the occupied signs.
                // Split particle (disjoint dT_pq slices) and hole (disjoint dT_pl slices) into
                // separate compute graphs so no two write targets alias the same dT memory.
                const double mult = mixed ? 2.0 : 3.0;
                const auto& T3 = get_proj_t3_canon(spin, ijk);
                Tensor<double, 4> D_bcde_ss("D_bcde_ss", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 4> D_bcde_ab;
                if (mixed) D_bcde_ab = Tensor<double, 4>("D_bcde_ab", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                if (!mixed) {
                    // Retain the forward orientation of each projected pair.
                    for (int idx = 0; idx < 3; ++idx) {
                        const auto [p, q, r] = p_k_ij[idx];
                        const double sign = r == 2 ? 1.0 : -1.0;
                        auto dT_pq = density[s].dT[s](occ_pos[p], occ_pos[q], All, All);
                        cg::einsum("dbc <- ad ; abc", 1.0, &D_dbck[s][s][r], 3.0 * sign, get_T_pq(s, s, p, q), L_ijk);
                        cg::einsum("ad <- dbc ; abc", 1.0, &dT_pq, 3.0 * sign, rho_p[s][s][r], L_ijk);
                    }
                    // V^T: particle and particle-particle terms in the home domain via Einsums cg::einsum.
                    cg::einsum("dbc <- ad ; abc", 0.0, &work_cube, mult, chi_ad[s], L_ijk);
                    cg::einsum("ade <- bcde ; abc", 1.0, &work_cube, 3.0, chi_bcde[s], L_ijk);
                    cg::einsum("ad <- dbc ; abc", 1.0, &density[s].dFad, mult, T3, L_ijk);
                    cg::einsum("bcde <- ade ; abc", 0.0, &D_bcde_ss, 3.0, T3, L_ijk);
                    for (int idx = 0; idx < 3; ++idx) {
                        const auto [p, q, r] = p_i_jk[idx];
                        const double sign = p == 0 ? -1.0 : 1.0;
                        auto dT_pl = density[s].dT[s](occ_pos[p], All, All, All);
                        cg::einsum("lc <- lab ; abc", 1.0, &D_ljck[s][s][pair_id[q][r]], 3.0 * sign, get_T_om(s, s, p), L_ijk);
                        cg::einsum("lab <- lc ; abc", 1.0, &dT_pl, 3.0 * sign, rho_h[s][s][pair_id[q][r]], L_ijk);
                    }
                    density[s].ladder(D_bcde_ss, density[s]);
                } else {
                    auto dT_ij = density[s].dT[s](occ_pos[0], occ_pos[1], All, All);
                    cg::einsum("dbc <- ad ; abc", 1.0, &D_dbck[s][sb][2], 2.0, get_T_pq(s, s, 0, 1), L_ijk);
                    cg::einsum("ad <- dbc ; abc", 1.0, &dT_ij, 2.0, rho_p[s][sb][2], L_ijk);
                    for (int p = 0; p < 2; ++p) {
                        const int q = 1 - p;
                        const double sign = p == 0 ? 1.0 : -1.0;
                        auto dT_pk = density[s].dT[sb](occ_pos[p], occ_pos[2], All, All);
                        cg::einsum("dcb <- ad ; abc", 1.0, &D_dbck[sb][s][q], 2.0 * sign, get_T_pq(s, sb, p, 2), L_ijk);
                        cg::einsum("ad <- dcb ; abc", 1.0, &dT_pk, 2.0 * sign, rho_p[sb][s][q], L_ijk);
                        cg::einsum("dab <- dc ; abc", 1.0, &D_dbck[s][s][q], sign, get_T_pq(s, sb, p, 2), L_ijk);
                        cg::einsum("dc <- dab ; abc", 1.0, &dT_pk, sign, rho_p[s][s][q], L_ijk);
                    }
                    // V^T: particle and particle-particle terms in the home domain via Einsums cg::einsum.
                    cg::einsum("dbc <- ad ; abc", 0.0, &work_cube, mult, chi_ad[s], L_ijk);
                    cg::einsum("abd <- cd ; abc", 1.0, &work_cube, 1.0, chi_ad[sb], L_ijk);
                    cg::einsum("dec <- abde ; abc", 1.0, &work_cube, 1.0, chi_bcde[s], L_ijk);
                    cg::einsum("ad <- dbc ; abc", 1.0, &density[s].dFad, mult, T3, L_ijk);
                    cg::einsum("cd <- abd ; abc", 1.0, &density[sb].dFad, 1.0, T3, L_ijk);
                    cg::einsum("abde <- dec ; abc", &D_bcde_ss, T3, L_ijk);
                    if (s == 0) {
                        cg::einsum("ade <- bcde ; abc", 1.0, &work_cube, 2.0, chi_bcde_ab, L_ijk);
                        cg::einsum("bcde <- ade ; abc", 0.0, &D_bcde_ab, 2.0, T3, L_ijk);
                    } else {
                        // Pre-permute chi_bcde_ba(b,c,d,e) = chi_bcde_ab(c,b,e,d) for contiguous cg::einsum.
                        Tensor<double, 4> chi_bcde_ba("RO chi_bcde_ba", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                        cg::permute("bcde <- cbed", 0.0, &chi_bcde_ba, 1.0, chi_bcde_ab);
                        cg::einsum("ade <- bcde ; abc", 1.0, &work_cube, 2.0, chi_bcde_ba, L_ijk);
                        Tensor<double, 4> D_ba("RO D_ba", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                        cg::einsum("bcde <- ade ; abc", 0.0, &D_ba, 2.0, T3, L_ijk);
                        cg::permute("cbed <- bcde", 0.0, &D_bcde_ab, 1.0, D_ba);
                    }

                    auto dT_lk = density[s].dT[sb](All, occ_pos[2], All, All);
                    cg::einsum("lb <- lac ; abc", 1.0, &D_ljck[s][s][pair_id[0][1]], -2.0, get_T_lo(s, sb, 2), L_ijk);
                    cg::einsum("lac <- lb ; abc", 1.0, &dT_lk, -2.0, rho_h[s][s][pair_id[0][1]], L_ijk);

                    for (int p = 0; p < 2; ++p) {
                        const int q = 1 - p;
                        const double sign = p == 0 ? 1.0 : -1.0;
                        auto dT_pl = density[s].dT[s](occ_pos[p], All, All, All);
                        auto dT_pl_mix = density[s].dT[sb](occ_pos[p], All, All, All);
                        cg::einsum("lc <- lab ; abc", 1.0, &D_ljck[s][sb][pair_id[q][2]], -sign, get_T_om(s, s, p), L_ijk);
                        cg::einsum("lab <- lc ; abc", 1.0, &dT_pl, -sign, rho_h[s][sb][pair_id[q][2]], L_ijk);
                        cg::einsum("lb <- lac ; abc", 1.0, &D_ljck[sb][s][pair_id[2][q]], -2.0 * sign, get_T_om(s, sb, p), L_ijk);
                        cg::einsum("lac <- lb ; abc", 1.0, &dT_pl_mix, -2.0 * sign, rho_h[sb][s][pair_id[2][q]], L_ijk);
                    }
                    density[s].ladder(D_bcde_ss, density[s]);
                    density[0].ladder(D_bcde_ab, density[1]);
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
                        const int ljk = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(l, j0, k0, naocc));
                        if (ljk != -1) {
                            const auto& T_ljk = get_proj_t3_permuted(spin, ljk, l, j0, k0, T_proj_buf);
                            density[s].dFli[p](u) -= sign * cg::dot(T_ljk, L_ijk);
                            auto chi_ss_u = chi_ladi_ss[s][p](u, All, All);
                            auto chi_ex_u = chi_lida_exch[s][p](u, All, All);
                            auto same = D_same(u, All, All);
                            auto exchange = D_exch(u, All, All);
                            cg::permute("abc <- abc", 0.0, &v_cube, -chi_li[s][p](u), L_ijk);
                            cg::einsum("dbc <- ad ; abc", 1.0, &v_cube, mult, chi_ss_u, L_ijk);
                            if (mixed)
                                cg::einsum("abd <- dc ; abc", 1.0, &v_cube, -1.0, chi_ex_u, L_ijk);
                            cg::einsum("ad <- dbc ; abc", 0.0, &same, mult * sign, T_ljk, L_ijk);
                            if (mixed)
                                cg::einsum("dc <- abd ; abc", 0.0, &exchange, -sign, T_ljk, L_ijk);
                            DLPNOCCSDT::accumulate_lambda3(projection, R_iajbkc[ts][ljk], v_cube, get_S_tno(ljk), l, j0, k0, sign, mixed);
                        }
                        const int a = mixed ? l : j0, b = mixed ? j0 : l;
                        const int akb = connected_triplet(i_j_k_to_ijk_spin_[ts_other], triplet_key(a, k0, b, naocc));
                        if (akb == -1) continue;
                        const auto& T_akb = get_proj_t3_permuted(other, akb, a, k0, b, T_proj_buf);
                        auto chi = chi_ladi_dir[sb][p](u, All, All);
                        auto direct = D_dir(u, All, All);
                        if (mixed)
                            cg::einsum("dcb <- ad ; abc", &v_cube, chi, L_ijk);
                        else
                            cg::einsum("bcd <- ad ; abc", &v_cube, chi, L_ijk);
                        cg::einsum(mixed ? cg::EinsumFormatString("ad <- dcb ; abc") : cg::EinsumFormatString("ad <- bcd ; abc"),
                                   0.0, &direct, mult * sign, T_akb, L_ijk);
                        DLPNOCCSDT::accumulate_lambda3(projection, R_iajbkc[ts_other][akb], v_cube, get_S_tno(akb), a, k0, b, mult * sign, true);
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
                    const auto spin_sss_enum = static_cast<TripleSpinCase>(sss);
                    for (int u = 0; u < nlmo_ijk; ++u) {
                        const int l = lmos_ijk[u];
                        const int ijl = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(i, j, l, naocc));
                        if (ijl != -1) {
                            const auto& T_ijl = get_proj_t3_permuted(spin, ijl, i, j, l, T_proj_buf);
                            density[sb].dFli[2](u) -= cg::dot(T_ijl, L_ijk);
                            auto chi_ss_u = chi_ladi_ss[sb][2](u, All, All);
                            auto chi_ex_u = chi_lida_exch[sb][2](u, All, All);
                            auto same = D_same(u, All, All);
                            auto exchange = D_exch(u, All, All);
                            cg::permute("abc <- abc", 0.0, &v_cube, -chi_li[sb][2](u), L_ijk);
                            cg::einsum("abd <- cd ; abc", 1.0, &v_cube, 1.0, chi_ss_u, L_ijk);
                            cg::einsum("dbc <- da ; abc", 1.0, &v_cube, -2.0, chi_ex_u, L_ijk);
                            cg::einsum("cd <- abd ; abc", &same, T_ijl, L_ijk);
                            cg::einsum("da <- dbc ; abc", 0.0, &exchange, -2.0, T_ijl, L_ijk);
                            DLPNOCCSDT::accumulate_lambda3(projection, R_iajbkc[ts][ijl], v_cube, get_S_tno(ijl), i, j, l, 1.0, true);
                        }
                        const int same = connected_triplet(i_j_k_to_ijk_spin_[sss], triplet_key(i, j, l, naocc));
                        if (same == -1) continue;
                        const auto& T_same = get_proj_t3_permuted(spin_sss_enum, same, i, j, l, T_proj_buf);
                        auto chi_dir_u = chi_ladi_dir[s][2](u, All, All);
                        auto direct = D_dir(u, All, All);
                        cg::einsum("abd <- cd ; abc", &v_cube, chi_dir_u, L_ijk);
                        cg::einsum("cd <- abd ; abc", &direct, T_same, L_ijk);
                        DLPNOCCSDT::accumulate_lambda3(projection, R_iajbkc[sss][same], v_cube, get_S_tno(same), i, j, l);
                    }
                    cg::permute("lda <- lad", 0.0, &D_lida, -1.0, D_same);
                    density[sb].direct_ring(2, D_same, density[sb]);
                    density[sb].exchange_ring(2, D_lida, density[sb]);
                    // Direct and exchange have opposite spin order.
                    density[s].direct_ring(2, D_dir, density[sb]);
                    density[sb].exchange_ring(2, D_exch, density[s]);
                }
                // Two holes (hole-hole ladder adjoint): deduplicate by unique neighbor domain abc so each
                // S^{\otimes 3} T_abc and (S^T)^{\otimes 3} L_sum are each projected once per unique domain with Einsums.
                // For p=2 the reversed same-spin pair cancels the minus sign of P(i/jk).
                const int n_perms = mixed ? 2 : 6;
                constexpr std::array<const char*, 2> kMixPermStrs = {"abc", "bac"};
                std::vector<Tensor<double, 3>> L_inv;
                L_inv.reserve(n_perms);
                for (int pi = 0; pi < n_perms; ++pi) {
                    L_inv.emplace_back("RO L_inv", ntno_ijk, ntno_ijk, ntno_ijk);
                    const char* pstr = mixed ? kMixPermStrs[pi] : kROTriplesPermStrs[pi];
                    cg::permute(cg::PermuteFormatString(std::string(pstr) + " <- abc"), 0.0, &L_inv[pi], 1.0, L_ijk);
                }
                Tensor<double, 3> L_sum("L_sum", ntno_ijk, ntno_ijk, ntno_ijk);
                for (int p = 0; p < 3; ++p) {
                    const bool ss_pair = mixed && p == 2;
                    Tensor<double, 2> D_lm("D_lm", nlmo_ijk, nlmo_ijk);
                    D_lm.zero();
                    const auto& chi = mixed && p < 2 ? chi_lmjk_mix[s][p] : chi_lmjk_ss[s][p];
                    struct ROHHAdjEntry {
                        int u;
                        int v;
                        int perm_id;
                        double weight;
                    };
                    std::unordered_map<int, std::vector<ROHHAdjEntry>> abc_groups;
                    for (int u = 0; u < nlmo_ijk; ++u) {
                        for (int v = 0; v < nlmo_ijk; ++v) {
                            const double val = (p == 1 ? -1.0 : 1.0) * chi(u, v);
                            const int a = ss_pair ? lmos_ijk[u] : occ[p];
                            const int b = ss_pair ? lmos_ijk[v] : lmos_ijk[u];
                            const int c = ss_pair ? k : lmos_ijk[v];
                            const int abc = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(a, b, c, naocc));
                            if (abc == -1) continue;
                            const int pid = mixed ? (a > b ? 1 : 0) : ro_perm_to_idx(DLPNOCCSDT::triples_perm_order(a, b, c));
                            abc_groups[abc].push_back({u, v, pid, val});
                        }
                    }
                    const double d_sgn = (p == 1 ? -1.0 : 1.0);
                    for (const auto& [abc, entries] : abc_groups) {
                        const auto& S_abc = get_S_tno(abc);
                        const auto& T_abc = get_proj_t3_canon(spin, abc);

                        for (size_t e = 0; e < entries.size(); ++e) {
                            if (e == 0) {
                                cg::permute("abc <- abc", 0.0, &L_sum, entries[e].weight, L_inv[entries[e].perm_id]);
                            } else {
                                cg::axpy(entries[e].weight, L_inv[entries[e].perm_id], &L_sum);
                            }
                        }
                        const auto& Z_abc = projection->run(L_sum, S_abc);
                        for (const auto& entry : entries) {
                            D_lm(entry.u, entry.v) = d_sgn * cg::dot(L_inv[entry.perm_id], T_abc);
                        }
                        DLPNOCCSDT::accumulate_lambda3_local(R_iajbkc[ts][abc], Z_abc, 1.0);
                    }
                    const auto [pj, pk] = short_occ_pairs[p];
                    density[s].ladder(pj, pk, D_lm, density[mixed && p < 2 ? sb : s]);
                }
            }

            // Reverse the diagonal-PNO factorization of Eq. (101) and the hole term of Eq. (102).
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 2; ++t) {
                    const auto sp = static_cast<SpinCase>(s), tp = static_cast<SpinCase>(t);
                    std::array<const Tensor<double, 3>*, 3> exchange_sources{};
                    for (int p = 0; p < 3; ++p) {
                        const int o = occ[p], oo = i_j_to_ij_[o][o];
                        if (t == 1 && o >= nbocc) continue;
                        auto& D = D_dbck[s][t][p];
                        enforce_tno_cube_vvv(D, sp, sp, tp, ntno_ijk, nsomo);
                        const auto& D_oo = projection->run(D, get_S_pno(oo));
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
                        density[s].rho_particle(p, D, density[t]);
                        exchange_sources[p] = &D;
                    }
                    TriplesAdjoint::HoleSources holes{};
                    for (const auto& [p, q] : ordered_pairs) {
                        const int oj = occ[p], ok = occ[q];
                        if ((s == t && (p > q || oj == ok)) || (s == 1 && oj >= nbocc) || (t == 1 && ok >= nbocc)) continue;
                        auto& D = D_ljck[s][t][pair_id[p][q]];
                        if (s == t) D -= D_ljck[s][t][pair_id[q][p]];
                        enforce_tno_mat_ov(D, lmos_ijk, sp, tp, nbocc, ntno_ijk, nsomo);
                        holes[p][q] = &D;
                        density[s].rho_hole(p, q, D, density[t]);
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
                                const int abc = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(a, b, c, naocc));
                                if (abc == -1) continue;
                                auto K = K_ldme[s][sm](All, All, u, All);
                                if (sm == s)
                                    cg::einsum("edc <- lde ; lc", &work_cube, K, D);
                                else if (s == t)
                                    cg::einsum("dce <- lde ; lc", &work_cube, K, D);
                                else
                                    cg::einsum("ecd <- lde ; lc", &work_cube, K, D);
                                DLPNOCCSDT::accumulate_lambda3(projection, R_iajbkc[ts][abc], work_cube, get_S_tno(abc), a, b, c, 1.0, !same);
                            }
                        }
                    }
                    density[s].rho_exchange(exchange_sources, holes, density[t]);
                }
            }
            gamma_Q_tot.zero();
            for (int s = 0; s < 2; ++s) {
                auto& D = density[s];
                const auto spin = static_cast<SpinCase>(s);
                D.reverse_dressed_virtual(density);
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
            if (drho.empty()) {
                for (int s = 0; s < 2; ++s)
                    cg::einsum("ld <- Qld ; Q", 1.0, &dT_n_ijk_[s][ijk], 1.0, q_ov_s[s], gamma_Q_tot);
            } else {
                add_triplet_density_adjoint(ijk, gamma_Q_tot, drho, 1.0);
            }
            for (int s = 0; s < 2; ++s) {
                auto& dT_n = dT_n_ijk_[s][ijk];
                const auto sigma = static_cast<SpinCase>(s);
                enforce_tno_mat_ov(dT_n, lmos_ijk, sigma, sigma, nbocc, ntno_ijk, nsomo);
                for (int l = 0; l < nlmo_ijk; ++l) {
                    const int u = lmos_ijk[l];
                    if (s == 1 && u >= nbocc) continue;
                    const int uu = i_j_to_ij_[u][u];
                    const auto& S_uu = get_S_pno(uu);
                    add_triplet_singles_row(S_uu, dT_n, l, Z_ia_[s][u]);
                    for (int m = 0; m < nlmo_ijk; ++m) {
                        const int v = lmos_ijk[m], lm = connected_pair(u, v);
                        if (lm == -1) continue;
                        const auto& S = get_S_pno(lm);
                        for (int t = 0; t < 2; ++t) {
                            if (t == 1 && v >= nbocc) continue;
                            const int ds = static_cast<int>(to_double_spin(sigma, static_cast<SpinCase>(t)));
                            Tensor<double, 2> dT("RO dT", ntno_ijk, ntno_ijk);
                            dT = density[s].dT[t](l, m, All, All);
                            for (int a = ntno_alpha; a < ntno_ijk; ++a) {
                                if (s == 0) {
                                    for (int b = 0; b < ntno_ijk; ++b) dT(a, b) = 0.0;
                                }
                                if (t == 0) {
                                    for (int b = 0; b < ntno_ijk; ++b) dT(b, a) = 0.0;
                                }
                            }
                            const auto Z = (s > t)
                                ? tensor_gemm<false, false>(tensor_gemm<true, true>(S, dT), S, "RO Z_lm")
                                : tensor_project(S, dT, true, "RO Z_lm");
                            const int target_idx = s > t ? ij_to_ji_[lm] : lm;
#ifdef _OPENMP
                            {
                                omp_lock_t* lock = ro_triples_striped_locks().for_ptr(Z_iajb_[ds][target_idx].data());
                                omp_set_lock(lock);
                                cg::axpy(1.0, Z, &Z_iajb_[ds][target_idx]);
                                omp_unset_lock(lock);
                            }
#else
                            cg::axpy(1.0, Z, &Z_iajb_[ds][target_idx]);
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

        // Eq. (111) in the target spin order, before the common antisymmetrizer.
        if (!weak_fock[0].empty()) {
            const std::array<int, 3> target{i, j, k};
            for (const auto spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                const auto spins = get_spin_triple(spin);
                for (int p = 0; p < 3; ++p) {
                    const int s = static_cast<int>(spins[p]);
                    for (const auto& [m, f] : weak_fock[s][target[p]]) {
                        auto src = target;
                        src[p] = m;
                        const auto [u, v, w] = src;
                        const int uvw = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(u, v, w, naocc));
                        if (uvw < 0 || !weak_triplets_[uvw]) continue;
                        const auto S = tensor_overlap(X_tno_ro_[ijk],
                            subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], lmotriplet_to_paos_ro_[uvw]),
                            X_tno_ro_[uvw]);
                        cg::axpy(-f, transform_ro_t3_neighbor(spin, uvw, S, ntno_ijk, u, v, w), &R_iajbkc[ts][ijk]);
                    }
                }
            }
        }

        // --- Template 1: Same-spin AAA (ts=0, s=0) and BBB (ts=3, s=1) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAA, TripleSpinCase::BBB}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAA) ? 0 : 1;
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const auto& T3_ijk = get_proj_t3_canon(spin, ijk);
            auto& R_cur = R_iajbkc[ts][ijk];

            // (1) W3 = P(a/bc) P(k/ij) t_{ij}^{ad} rho_{dk}^{bc} - P(i/jk) P(c/ab) t_{il}^{ab} rho_{ljck}
            // (2) Local V3 (1-body chi_ad; 2-body chi_bcde) — exact mirror of closed-shell triples.cc!
            // P(k/ij): (i,j;k) [+1], (k,j;i) [-1], (i,k;j) [-1]
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_k_ij[idx][0], p1 = p_k_ij[idx][1], p2 = p_k_ij[idx][2];
                const double sgn = (idx == 0) ? 1.0 : -1.0;
                cg::einsum("abc <- ad ; dbc", &work_cube, get_T_pq(s, s, p0, p1), rho_dbck[s][s][p2]);
                // P(a/bc): +abc - bac - cba
                cg::axpy(sgn, work_cube, &R_cur);
                cg::permute("abc <- bac", 1.0, &R_cur, -sgn, work_cube);
                cg::permute("abc <- cba", 1.0, &R_cur, -sgn, work_cube);
            }

            // P(i/jk): (i;j,k) [+1], (j;i,k) [-1], (k;j,i) [-1]
            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_i_jk[idx][0], p1 = p_i_jk[idx][1], p2 = p_i_jk[idx][2];
                const double sgn = (idx == 0) ? -1.0 : 1.0;  // leading minus sign on W2!
                cg::einsum("abc <- lab ; lc", &work_cube, get_T_om(s, s, p0), rho_ljck[s][s][pair_id[p1][p2]]);
                // P(c/ab): +abc - cba - acb
                cg::axpy(sgn, work_cube, &R_cur);
                cg::permute("abc <- cba", 1.0, &R_cur, -sgn, work_cube);
                cg::permute("abc <- acb", 1.0, &R_cur, -sgn, work_cube);
            }

            // V3 local: 1-body chi_ad and 2-body chi_bcde
            cg::einsum("abc <- ad ; dbc", 0.0, &work_cube, 1.0, chi_ad[s], T3_ijk);
            cg::einsum("abc <- bcde ; ade", 1.0, &work_cube, 1.0, chi_bcde[s], T3_ijk);
            cg::axpy(1.0, work_cube, &R_cur);
            cg::permute("abc <- bac", 1.0, &R_cur, -1.0, work_cube);
            cg::permute("abc <- cba", 1.0, &R_cur, -1.0, work_cube);

            for (int idx = 0; idx < 3; ++idx) {
                const int p0 = p_i_jk[idx][0], p1 = p_i_jk[idx][1], p2 = p_i_jk[idx][2];
                const double sgn = (idx == 0) ? 1.0 : -1.0;
                const int o1 = occ[p1], o2 = occ[p2];
                v_cube.zero();

                // - chi_li[s][p0](l) t_{l, o1, o2}^{abc} and ring chi_ladi * t_{l, o1, o2}^{dbc}
                // using three-index overlap projections.
                work_cube.zero();
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    const int ljk = !(s == 1 && l >= nbocc)
                                        ? connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(l, o1, o2, naocc))
                                        : -1;
                    const int jkl = !(sb == 1 && l >= nbocc)
                                        ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_ssb)],
                                                       triplet_key(o1, o2, l, naocc))
                                        : -1;
                    if (ljk != -1) {
                        TensorView<double, 2> chi_ss_sl = chi_ladi_ss[s][p0](l_ijk, All, All);
                        const auto& T_ljk = get_proj_t3_permuted(spin, ljk, l, o1, o2, T_proj_buf);
                        cg::axpy(-chi_li[s][p0](l_ijk), T_ljk, &v_cube);
                        cg::einsum("abc <- ad ; dbc", 1.0, &work_cube, 1.0, chi_ss_sl, T_ljk);
                    }
                    // Opposite-spin ring term: + chi_ladi_dir[sb][p0](l, a, d) t_{o1, o2, l}^{b, c, d; ssb}
                    if (jkl != -1) {
                        TensorView<double, 2> chi_dir_sl = chi_ladi_dir[sb][p0](l_ijk, All, All);
                        const auto& T_jkl = get_proj_t3_permuted(spin_ssb, jkl, o1, o2, l, T_proj_buf);
                        cg::einsum("abc <- ad ; bcd", 1.0, &work_cube, 1.0, chi_dir_sl, T_jkl);
                    }
                }

                // Apply P(a/bc) to ring work_cube and accumulate into R_cur
                cg::axpy(1.0, work_cube, &v_cube);
                cg::permute("abc <- bac", 1.0, &v_cube, -1.0, work_cube);
                cg::permute("abc <- cba", 1.0, &v_cube, -1.0, work_cube);
                cg::axpy(sgn, v_cube, &R_cur);
            }

            // + chi_lmjk_ss[s](l, m) t_{o0, l, m}^{abc} (hole-hole ladder across all 3 idx):
            // Deduplicate by unique neighbor domain olm and project once per domain with Einsums.
            {
                std::unordered_map<int, std::array<double, 6>> hh_domain_coeffs;
                for (int idx = 0; idx < 3; ++idx) {
                    const int p0 = p_i_jk[idx][0], p1 = p_i_jk[idx][1], p2 = p_i_jk[idx][2];
                    const double sgn = (idx == 0) ? 1.0 : -1.0;
                    const int short_idx = (p0 == 0) ? 0 : (p0 == 1) ? 1 : 2;
                    const double lmjk_sgn = (p1 < p2) ? 1.0 : -1.0;
                    const auto& chi_jk_mat = chi_lmjk_ss[s][short_idx];
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const int l = lmos_ijk[l_ijk];
                        if (s == 1 && l >= nbocc) continue;
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            if (s == 1 && m >= nbocc) continue;
                            const double val = sgn * lmjk_sgn * chi_jk_mat(l_ijk, m_ijk);
                            if (std::fabs(val) < 1.0e-15) continue;
                            const int olm = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(occ[p0], l, m, naocc));
                            if (olm == -1) continue;
                            const int pid = ro_perm_to_idx(DLPNOCCSDT::triples_perm_order(occ[p0], l, m));
                            auto it = hh_domain_coeffs.find(olm);
                            if (it == hh_domain_coeffs.end()) {
                                it = hh_domain_coeffs.emplace(olm, std::array<double, 6>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}).first;
                            }
                            it->second[pid] += val;
                        }
                    }
                }
                for (const auto& [olm, coeffs] : hh_domain_coeffs) {
                    bool any_nz = false;
                    for (double c : coeffs) {
                        if (std::fabs(c) >= 1.0e-15) { any_nz = true; break; }
                    }
                    if (!any_nz) continue;
                    const auto& T_olm = get_proj_t3_canon(spin, olm);
                    if (std::fabs(coeffs[0]) >= 1.0e-15) cg::axpy(coeffs[0], T_olm, &R_cur);
                    for (int pi = 1; pi < 6; ++pi) {
                        if (std::fabs(coeffs[pi]) < 1.0e-15) continue;
                        cg::permute(cg::PermuteFormatString(std::string("abc <- ") + kROTriplesPermStrs[pi]),
                                    1.0, &R_cur, coeffs[pi], T_olm);
                    }
                }
            }

            antisymmetrize_ro_t3(R_cur, spin);
            triples_spin_enforcer(R_cur, spin, i, j, k);
            ROTriplesSpace(ts, ntno_ijk, nsomo).transform<false>(R_cur, R3_packed_[ts][ijk]);
            R_cur = Tensor<double, 3>();
        }

        // --- Template 2: Mixed-spin AAB (ts=1, s=0, sb=1) and BBA (ts=2, s=1, sb=0) ---
        for (const TripleSpinCase spin : {TripleSpinCase::AAB, TripleSpinCase::BBA}) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int s = (spin == TripleSpinCase::AAB) ? 0 : 1;
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            const auto& T3_ijk = get_proj_t3_canon(spin, ijk);
            auto& R_cur = R_iajbkc[ts][ijk];

            // (1) W3: rho_dbck terms (3 spin channels, verified against spin-orbital oracle)
            //   (a) + P(ab) t_{ij}^{ad,ss} rho_dbck[s][sb][k](d, b, c)
            cg::einsum("abc <- ad ; dbc", &work_cube, get_T_pq(s, s, 0, 1), rho_dbck[s][sb][2]);
            cg::axpy(1.0, work_cube, &R_cur);
            cg::permute("abc <- bac", 1.0, &R_cur, -1.0, work_cube);

            //   (b) + P(ij) P(ab) t_{ik}^{ad,ssb} rho_dbck[sb][s][j](d, c, b)
            //   (c) + P(ij)       t_{ik}^{dc,ssb} rho_dbck[s][s][j](d, a, b)
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                const double sgn_ij = (p == 0) ? 1.0 : -1.0;
                cg::einsum("abc <- ad ; dcb", &work_cube, get_T_pq(s, sb, p, 2), rho_dbck[sb][s][q]);
                cg::axpy(sgn_ij, work_cube, &R_cur);
                cg::permute("abc <- bac", 1.0, &R_cur, -sgn_ij, work_cube);

                cg::einsum("abc <- dc ; dab", 1.0, &R_cur, sgn_ij, get_T_pq(s, sb, p, 2), rho_dbck[s][s][q]);
            }

            // (2) W3: - rho_ljck terms (3 spin channels)
            //   (a) - P(ij)       t_{il}^{ab,ss}  rho_ljck[s][sb][j, k](l, c)
            //   (b) - P(ij) P(ab) t_{il}^{ac,ssb} rho_ljck[sb][s][k, j](l, b)
            for (int p = 0; p < 2; ++p) {
                const int q = 1 - p;
                const double sgn_ij = (p == 0) ? -1.0 : 1.0;
                cg::einsum("abc <- lab ; lc", 1.0, &R_cur, sgn_ij, get_T_om(s, s, p), rho_ljck[s][sb][pair_id[q][2]]);

                cg::einsum("abc <- lac ; lb", &work_cube, get_T_om(s, sb, p), rho_ljck[sb][s][pair_id[2][q]]);
                cg::axpy(sgn_ij, work_cube, &R_cur);
                cg::permute("abc <- bac", 1.0, &R_cur, -sgn_ij, work_cube);
            }
            //   (c) - P(ab) t_{lk}^{ac,ssb} rho_ljck[s][s][i, j](l, b)
            cg::einsum("abc <- lac ; lb", &work_cube, get_T_lo(s, sb, 2), rho_ljck[s][s][pair_id[0][1]]);
            cg::axpy(-1.0, work_cube, &R_cur);
            cg::permute("abc <- bac", 1.0, &R_cur, 1.0, work_cube);

            // (3) V3: 1-body chi_ad and 2-body chi_bcde
            cg::einsum("abc <- ad ; dbc", 0.0, &work_cube, 1.0, chi_ad[s], T3_ijk);
            if (s == 0) {
                cg::einsum("abc <- bcde ; ade", 1.0, &work_cube, 1.0, chi_bcde_ab, T3_ijk);
            } else {
                // For BBA, chi_bcde_m(b_b, c_a, d_b, e_a) = chi_bcde_ab(c_a, b_b, e_a, d_b)
                cg::einsum("abc <- cbed ; ade", 1.0, &work_cube, 1.0, chi_bcde_ab, T3_ijk);
            }
            cg::axpy(1.0, work_cube, &R_cur);
            cg::permute("abc <- bac", 1.0, &R_cur, -1.0, work_cube);
            cg::einsum("abc <- cd ; abd", 1.0, &R_cur, 1.0, chi_ad[sb], T3_ijk);
            cg::einsum("abc <- abde ; dec", 1.0, &R_cur, 1.0, chi_bcde[s], T3_ijk);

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
                    const int lqk = !(s == 1 && l >= nbocc)
                                        ? connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(l, oq, k, naocc))
                                        : -1;
                    const int lkq = !(sb == 1 && l >= nbocc)
                                        ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sbsbs)],
                                                       triplet_key(l, k, oq, naocc))
                                        : -1;
                    if (lqk != -1) {
                        TensorView<double, 2> chi_ss_sl = chi_ladi_ss[s][p](l_ijk, All, All);
                        TensorView<double, 2> chi_ex_sl = chi_lida_exch[s][p](l_ijk, All, All);
                        const auto& T_lqk = get_proj_t3_permuted(spin, lqk, l, oq, k, T_proj_buf);
                        // - chi_li[s][p](l) t_{l q k}^{abc}
                        cg::axpy(-chi_li[s][p](l_ijk), T_lqk, &v_cube);
                        // + P(ab) chi_ladi_ss[s][p](l, a, d) t_{l q k}^{dbc}
                        cg::einsum("abc <- ad ; dbc", 1.0, &work_cube, 1.0, chi_ss_sl, T_lqk);
                        // - chi_lida_exch[s][p](l, d, c) t_{l q k}^{abd}
                        cg::einsum("abc <- dc ; abd", 1.0, &v_cube, -1.0, chi_ex_sl, T_lqk);
                    }
                    // + P(ab) chi_ladi_dir[sb][p](l, a, d) t_{l k q}^{d c b; sbsbs}
                    if (lkq != -1) {
                        TensorView<double, 2> chi_dir_sl = chi_ladi_dir[sb][p](l_ijk, All, All);
                        const auto& T_lkq = get_proj_t3_permuted(spin_sbsbs, lkq, l, k, oq, T_proj_buf);
                        cg::einsum("abc <- ad ; dcb", 1.0, &work_cube, 1.0, chi_dir_sl, T_lkq);
                    }
                }
                cg::axpy(1.0, work_cube, &v_cube);
                cg::permute("abc <- bac", 1.0, &v_cube, -1.0, work_cube);
                cg::axpy(sgn_ij, v_cube, &R_cur);
            }

            //   (4b) Replace k:
            work_cube.zero();
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmos_ijk[l_ijk];
                const int ijl_mix = !(sb == 1 && l >= nbocc)
                                        ? connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(i, j, l, naocc))
                                        : -1;
                const int ijl_ss = !(s == 1 && l >= nbocc)
                                       ? connected_triplet(i_j_k_to_ijk_spin_[static_cast<int>(spin_sss)],
                                                      triplet_key(i, j, l, naocc))
                                       : -1;
                if (ijl_mix != -1) {
                    TensorView<double, 2> chi_ss_sl = chi_ladi_ss[sb][2](l_ijk, All, All);
                    TensorView<double, 2> chi_ex_sl = chi_lida_exch[sb][2](l_ijk, All, All);
                    const auto& T_ijl = get_proj_t3_permuted(spin, ijl_mix, i, j, l, T_proj_buf);
                    // - chi_li[sb][2](l) t_{ijl}^{abc}
                    cg::axpy(-chi_li[sb][2](l_ijk), T_ijl, &R_cur);
                    // + chi_ladi_ss[sb][2](l, c, d) t_{ijl}^{abd}
                    cg::einsum("abc <- cd ; abd", 1.0, &R_cur, 1.0, chi_ss_sl, T_ijl);
                    // - P(ab) chi_lida_exch[sb][2](l, d, a) t_{ijl}^{dbc}
                    cg::einsum("abc <- da ; dbc", 1.0, &work_cube, -1.0, chi_ex_sl, T_ijl);
                }
                // + chi_ladi_dir[s][2](l, c, d) t_{ijl}^{abd; sss}
                if (ijl_ss != -1) {
                    TensorView<double, 2> chi_dir_sl = chi_ladi_dir[s][2](l_ijk, All, All);
                    const auto& T_ijl_ss = get_proj_t3_permuted(spin_sss, ijl_ss, i, j, l, T_proj_buf);
                    cg::einsum("abc <- cd ; abd", 1.0, &R_cur, 1.0, chi_dir_sl, T_ijl_ss);
                }
            }
            cg::axpy(1.0, work_cube, &R_cur);
            cg::permute("abc <- bac", 1.0, &R_cur, -1.0, work_cube);

            // (5) V3: 2-body chi_lmjk (hole-hole ladder):
            //   (5a) Same-spin (i, j) pair: + chi_lmjk_ss[s][2](l, m) t_{lmk}^{abc}
            //   (5b) Mixed-spin (j, k) and (i, k) pairs: + P(ij) chi_lmjk_mix[s][p](l, m) t_{occ[p], l, m}^{abc}
            // Deduplicate ALL (5a)+(5b) entries by unique neighbor domain lmn and project once per domain with Einsums.
            {
                std::unordered_map<int, std::array<double, 2>> hh_domain_coeffs;
                const auto& chi_ij_mat = chi_lmjk_ss[s][2];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    if (s == 1 && l >= nbocc) continue;
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        if (s == 1 && m >= nbocc) continue;
                        const double val = chi_ij_mat(l_ijk, m_ijk);
                        if (std::fabs(val) < 1.0e-15) continue;
                        const int lmk = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(l, m, k, naocc));
                        if (lmk == -1) continue;
                        auto it = hh_domain_coeffs.find(lmk);
                        if (it == hh_domain_coeffs.end()) it = hh_domain_coeffs.emplace(lmk, std::array<double, 2>{0.0, 0.0}).first;
                        it->second[l > m ? 1 : 0] += val;
                    }
                }
                for (int p = 0; p < 2; ++p) {
                    const double sgn_ij = (p == 0) ? 1.0 : -1.0;
                    const auto& chi_qk_mat = chi_lmjk_mix[s][p];
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const int l = lmos_ijk[l_ijk];
                        if (s == 1 && l >= nbocc) continue;
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            if (sb == 1 && m >= nbocc) continue;
                            const double val = sgn_ij * chi_qk_mat(l_ijk, m_ijk);
                            if (std::fabs(val) < 1.0e-15) continue;
                            const int plm = connected_triplet(i_j_k_to_ijk_spin_[ts], triplet_key(occ[p], l, m, naocc));
                            if (plm == -1) continue;
                            auto it = hh_domain_coeffs.find(plm);
                            if (it == hh_domain_coeffs.end()) it = hh_domain_coeffs.emplace(plm, std::array<double, 2>{0.0, 0.0}).first;
                            it->second[occ[p] > l ? 1 : 0] += val;
                        }
                    }
                }
                for (const auto& [lmn, coeffs] : hh_domain_coeffs) {
                    if (std::fabs(coeffs[0]) < 1.0e-15 && std::fabs(coeffs[1]) < 1.0e-15) continue;
                    const auto& T_lmn = get_proj_t3_canon(spin, lmn);
                    if (std::fabs(coeffs[0]) >= 1.0e-15) cg::axpy(coeffs[0], T_lmn, &R_cur);
                    if (std::fabs(coeffs[1]) >= 1.0e-15) cg::permute("abc <- bac", 1.0, &R_cur, coeffs[1], T_lmn);
                }
            }

            antisymmetrize_ro_t3(R_cur, spin);
            triples_spin_enforcer(R_cur, spin, i, j, k);
            ROTriplesSpace(ts, ntno_ijk, nsomo).transform<false>(R_cur, R3_packed_[ts][ijk]);
            R_cur = Tensor<double, 3>();
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
        } catch (const std::exception& e) {
            triplet_error.record("RO-CCSDT R3 triplet " + std::to_string(ijk), e);
        } catch (...) {
            triplet_error.record_unknown("RO-CCSDT R3 triplet " + std::to_string(ijk));
        }
    }
    } // end omp parallel
    triplet_error.rethrow_if_failed();
    if (lambda3_ints) lambda3_ints->finish_chi(nthread_ro_);
    if (!drho.empty()) diagonal_density_adjoint(drho, Z_ia_[0], &Z_ia_[1]);
    if (lambda_iajbkc) ro_ccsdt_rho_dbck_contribution(D_dbck_cont, &R_iajbkc);
}

void RO_DLPNOCCSDT::project_triples_amplitudes() {
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const int nbocc = nbeta_ - nfrzc(), nsomo = nalpha_ - nbeta_;
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        if (!triplet_source(ijk)) continue;
        const int ntno_ijk = n_tno_ro_[ijk];
        const int nlmo_ijk = lmotriplet_to_lmos_ro_[ijk].size();

        for (int s = 0; s < 2; ++s) {
            T_n_ijk_spin_[s][ijk] = Tensor<double, 2>("RO T_n_ijk", nlmo_ijk, ntno_ijk);
            T_n_ijk_spin_[s][ijk].zero();
        }

        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
            const int ll = i_j_to_ij_[l][l];
            const auto S_ijk_ll = tensor_overlap(
                X_tno_ro_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], lmopair_to_paos_[ll]),
                X_pno_[ll], "S_ijk_ll");

            for (const SpinCase sigma : kSpins) {
                const int s = static_cast<int>(sigma);
                if (sigma == SpinCase::Beta && l >= nbocc) continue;
                auto row_view = T_n_ijk_spin_[s][ijk](l_ijk, All);
                cg::einsum("a <- ap ; p", &row_view, S_ijk_ll, T_ia_spin_[s][l]);
                if (sigma == SpinCase::Alpha && nsomo > 0) {
                    for (int a_ijk = ntno_ijk - nsomo; a_ijk < ntno_ijk; ++a_ijk) {
                        T_n_ijk_spin_[s][ijk](l_ijk, a_ijk) = 0.0;
                    }
                }
            }
        }
    }
}

// Use the same right iterate and denominators for all three left equations.
// Lambda3 is stored as the dual of each unique occupied triplet, so its
// multiplicity is already absorbed in the unknown and its residual.
void RO_DLPNOCCSDT::initialize_lambda3(std::vector<Tensor<double, 1>*>& amplitudes,
                                       std::vector<const Tensor<double, 1>*>& residuals) {
    project_triples_amplitudes();
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    size_t words = 0;
    for (auto& block : dT_n_ijk_) {
        block.clear();
        block.resize(ntriplets);
    }
    for (int ts = 0; ts < 4; ++ts) {
        lambda_iajbkc_[ts].clear();
        lambda_iajbkc_[ts].resize(ntriplets);
        Z_iajbkc_[ts].clear();
        Z_iajbkc_[ts].resize(ntriplets);
        Z3_packed_[ts].resize(ntriplets);
        for (int ijk = 0; ijk < ntriplets; ++ijk) {
            if (weak_triplets_[ijk]) continue;
            const int n = n_tno_ro_[ijk];
            if (!active_ijk_spin_[ts][ijk]) continue;
            const size_t count = ROTriplesSpace(ts, n, nalpha_ - nbeta_).size();
            words += count;
            lambda_iajbkc_[ts][ijk] = Tensor<double, 1>("Lambda3", count);
            if (count) lambda_iajbkc_[ts][ijk].zero();
            Z3_packed_[ts][ijk] = Tensor<double, 1>("Z3", count);
            amplitudes.push_back(&lambda_iajbkc_[ts][ijk]);
            residuals.push_back(&Z3_packed_[ts][ijk]);
        }
    }
    const int naocc = nalpha_ - nfrzc();
    for (auto& row : rho_dbck_cont_lambda_ro_) {
        for (auto& block : row) {
            block.clear();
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
    outfile->Printf("    Lambda3 + residual (%s DIIS): %8.3f [GiB]\n",
                    lambda_disk_diis_ro_ ? "on-disk" : "in-core",
                    2.0 * BYTES_TO_GIB * sizeof(double) * words);
}

double RO_DLPNOCCSDT::update_lambda3(double step, std::array<std::vector<Tensor<double, 1>>, 4>* increment) {
    double max_rms = 0.0;
    const std::array<const Tensor<double, 2>*, 2> F = {&F_lmo_a_, &F_lmo_b_};
    const int nsomo = nalpha_ - nbeta_;
#pragma omp parallel reduction(max : max_rms)
    {
        DlpnoRoTripletUpdateGraph upd_tpl;
#pragma omp for schedule(dynamic, 1)
        for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
            if (weak_triplets_[ijk]) continue;
            const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
            const int n = n_tno_ro_[ijk];
            if (increment)
                for (auto& dT : dT_n_ijk_)
                    if (dT[ijk].size()) dT[ijk].zero();
            for (const auto spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                auto& Z = Z_iajbkc_[ts][ijk];
                if (Z.size() == 0) continue;
                const auto spins = get_spin_triple(spin);
                const int s = static_cast<int>(spins[0]), t = static_cast<int>(spins[1]), u = static_cast<int>(spins[2]);
                const double Fijk = (*F[s])(i, i) + (*F[t])(j, j) + (*F[u])(k, k);
                if (!step) {
                    const double rms = tensor_rms(Z);
                    max_rms = std::isfinite(rms) ? std::max(max_rms, rms) : std::numeric_limits<double>::infinity();
                    continue;
                }
                const auto& Fa = F_tno_spin_[s][ijk];
                const auto& Fb = F_tno_spin_[t][ijk];
                const auto& Fc = F_tno_spin_[u][ijk];
                const ROTriplesSpace space(ts, n, nsomo);
                auto L = increment ? Tensor<double, 3>("dLambda3", n, n, n) : space.expand(lambda_iajbkc_[ts][ijk]);
                if (increment) L.zero();
                const int a_end = n - (s ? 0 : nsomo);
                const int b_end = n - (t ? 0 : nsomo);
                const int c_end = n - (u ? 0 : nsomo);
                const double f_occ_third = Fijk / 3.0;
                const double inv_step = 1.0 / step;
                RuntimeTensor<double> ea("e0", {static_cast<size_t>(n)});
                RuntimeTensor<double> eb("e1", {static_cast<size_t>(n)});
                RuntimeTensor<double> ec("e2", {static_cast<size_t>(n)});
                bool finite_e = std::isfinite(inv_step);
                double min_a = std::numeric_limits<double>::infinity();
                double min_b = std::numeric_limits<double>::infinity();
                double min_c = std::numeric_limits<double>::infinity();
                for (int a = 0; a < n; ++a) {
                    const double da = (a < a_end) ? (Fa(a, a) - f_occ_third) : 1.0;
                    const double db = (a < b_end) ? (Fb(a, a) - f_occ_third) : 1.0;
                    const double dc = (a < c_end) ? (Fc(a, a) - f_occ_third) : 1.0;
                    finite_e = finite_e && std::isfinite(da) && std::isfinite(db) && std::isfinite(dc);
                    min_a = std::min(min_a, da);
                    min_b = std::min(min_b, db);
                    min_c = std::min(min_c, dc);
                    ea(a) = da * inv_step;
                    eb(a) = db * inv_step;
                    ec(a) = dc * inv_step;
                }
                if (!finite_e) {
                    max_rms = std::numeric_limits<double>::infinity();
                    continue;
                }
                if (min_a + min_b + min_c > 1.0e-12) {
                    upd_tpl.run(Z, ea, eb, ec, L);
                    triples_spin_enforcer(L, spin, i, j, k);
                } else {
                    for (int a = 0; a < a_end; ++a)
                        for (int b = 0; b < b_end; ++b)
                            for (int c = 0; c < c_end; ++c) {
                                const double D = Fa(a, a) + Fb(b, b) + Fc(c, c) - Fijk;
                                if (std::abs(D) > 1.e-14) L(a, b, c) -= step * Z(a, b, c) / D;
                            }
                }
                auto& result = increment ? (*increment)[ts][ijk] : lambda_iajbkc_[ts][ijk];
                if (increment) result = Tensor<double, 1>("dLambda3", lambda_iajbkc_[ts][ijk].size());
                space.transform<false>(L, result);
                space.transform<false>(Z, Z3_packed_[ts][ijk]);
                if (increment) Z.zero();
                else Z = Tensor<double, 3>();
            }
        }
    }
    if (!std::isfinite(max_rms)) throw PSIEXCEPTION("Nonfinite RO Lambda3 residual or denominator.");
    return max_rms;
}

void RO_DLPNOCCSDT::ro_lccsdt_iterations() {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    const auto t3_fock = frozen_fock_neighbors(weak_triplets_, options_.get_double("F_CUT_T"));

    constexpr std::array<DoubleSpinCase, 3> double_spins = {DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "RO F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "RO F_lmo_pao_b")};

    // Bare f_{ia}^sigma in diagonal PNO spaces for the ROHF correlation energy (non-Brillouin)
    std::array<std::vector<Tensor<double, 1>>, 2> Fia_energy_spin;
    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
        Fia_energy_spin[s] = projected_fock(F_lmo_pao_spin[s]);
        spin_enforcer(Fia_energy_spin[s], sigma);
    }

    // Allocate residuals and thread buffers
    std::array<std::vector<Tensor<double, 1>>, 2> R_ia_spin;
    std::array<std::vector<Tensor<double, 2>>, 3> R_iajb_spin;
    std::array<std::vector<Tensor<double, 2>>, 3> Rn_iajb_spin;
    std::array<std::vector<Tensor<double, 3>>, 4> R_iajbkc_spin;

    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
        R_ia_spin[s].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            R_ia_spin[s][i] = Tensor<double, 1>("RO R_ia", n_pno_[i_j_to_ij_[i][i]]);
            R_ia_spin[s][i].zero();
        }
    }
    for (const DoubleSpinCase ds_enum : double_spins) {
        const int ds = static_cast<int>(ds_enum);
        R_iajb_spin[ds].resize(n_lmo_pairs);
        Rn_iajb_spin[ds].resize(n_lmo_pairs);
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_spin[ds][ij] = Tensor<double, 2>("RO R_iajb", n_pno_[ij], n_pno_[ij]);
            R_iajb_spin[ds][ij].zero();
            Rn_iajb_spin[ds][ij] = Tensor<double, 2>("RO Rn_iajb", n_pno_[ij], n_pno_[ij]);
            Rn_iajb_spin[ds][ij].zero();
        }
    }

    for (const TripleSpinCase spin : kTripleSpins) {
        const int ts = static_cast<int>(spin);
        R_iajbkc_spin[ts].resize(n_lmo_triplets);
        T3_packed_[ts].resize(n_lmo_triplets);
        R3_packed_[ts].resize(n_lmo_triplets);
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk]) continue;
            const int ntno = n_tno_ro_[ijk];
            if (T_iajbkc_spin_[ts][ijk].size() == 0) {
                T_iajbkc_spin_[ts][ijk] = Tensor<double, 3>(ro_t_amplitude_name(spin, ijk), ntno, ntno, ntno);
                T_iajbkc_spin_[ts][ijk].zero();
            }
        }
    }

    std::array<std::vector<std::vector<Tensor<double, 1>>>, 2> R_ia_buffer;
    std::array<std::vector<std::vector<Tensor<double, 2>>>, 3> R_iajb_buffer;
    for (int s = 0; s < 2; ++s) {
        R_ia_buffer[s].resize(nthread_ro_);
        for (int t = 0; t < nthread_ro_; ++t) {
            R_ia_buffer[s][t].resize(naocc);
            for (int i = 0; i < naocc; ++i) {
                R_ia_buffer[s][t][i] = Tensor<double, 1>("RO R_ia_buf", n_pno_[i_j_to_ij_[i][i]]);
                R_ia_buffer[s][t][i].zero();
            }
        }
    }
    for (int ds = 0; ds < 3; ++ds) {
        R_iajb_buffer[ds].resize(nthread_ro_);
        for (int t = 0; t < nthread_ro_; ++t) {
            R_iajb_buffer[ds][t].resize(n_lmo_pairs);
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                R_iajb_buffer[ds][t][ij] = Tensor<double, 2>("RO R_iajb_buf", n_pno_[ij], n_pno_[ij]);
                R_iajb_buffer[ds][t][ij].zero();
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
    // Eric Fowler (Georgia Tech) suggested 3:1 T1/T2. Generalize the
    // staggering of Matthews & Stanton (2015), Figs. 3-4, with the full
    // step last per Matthews, Mol. Phys. (2020), Sec. 2.4. One DIIS per cycle.
    JacobiSecant history;
    // Jiang Eq. (80) contains bare integrals and T3 only. Refresh this
    // source after DIIS and every T3 update (Matthews & Stanton 2015, Figs. 3-4).
    auto R1_from_T3 = R_ia_spin;
    const int singles_per_triple = t1_per_t2_ * ccsdt_microiterations_;
    const int n_microiterations = singles_per_triple;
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
            if (!active_ijk_spin_[ts][ijk] || !triplet_source(ijk)) continue;
            const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
            antisymmetrize_ro_t3(T_iajbkc_spin_[ts][ijk], spin);
            triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
            // Convert the (T) guess one block at a time. Both Pulay backends
            // share the resulting T3/R3 layout throughout the CCSDT iterations.
            const ROTriplesSpace space(ts, n_tno_ro_[ijk], nsomo);
            T3_packed_[ts][ijk] = Tensor<double, 1>("T3", space.size());
            if (!weak_triplets_[ijk]) R3_packed_[ts][ijk] = Tensor<double, 1>("R3", space.size());
            space.transform<false>(T_iajbkc_spin_[ts][ijk], T3_packed_[ts][ijk]);
            T_iajbkc_spin_[ts][ijk] = Tensor<double, 3>();
        }
    }

    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_ro_lccsdt_diis");
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < naocc; ++i) diis.add_pair(T_ia_spin_[s][i], R_ia_spin[s][i]);
    }
    for (int ds = 0; ds < 3; ++ds) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            add_spin_doubles(diis, static_cast<DoubleSpinCase>(ds), ij, T_iajb_spin_[ds], R_iajb_spin[ds]);
        }
    }
    // Matthews, Mol. Phys. (2020), Sec. 2.4: lower-rank DIIS leaves the full equations intact.
    if (diis_max_rank_ >= 3) {
        for (int ts = 0; ts < 4; ++ts) {
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
                if (weak_triplets_[ijk]) continue;
                if (!active_ijk_spin_[ts][ijk]) continue;
                diis.add_pair(T3_packed_[ts][ijk], R3_packed_[ts][ijk]);
            }
        }
    }
    ScopedPsioFile diis_file;
    std::unique_ptr<DIISManager> disk_diis;
    if (ccsdt_disk_diis_ && diis.enabled()) {
        if (!psio_->open_check(PSIF_LIBDIIS)) diis_file.open(psio_, PSIF_LIBDIIS, PSIO_OPEN_NEW, false);
        disk_diis = std::make_unique<DIISManager>(diis.max_vecs_, diis.name_, DIISManager::RemovalPolicy::LargestError,
                                                  DIISManager::StoragePolicy::OnDisk);
    } else {
        diis.finalize();
    }

    // Adaptive damping history persisted across macroiterations for each spin orbital/pair/triplet.
    // Initialized to +inf so iteration 1 takes an undamped step; subsequent updates damp a block
    // only when its RMS residual increases relative to its previous update.
    constexpr double kInfRms = std::numeric_limits<double>::infinity();
    std::array<std::vector<double>, 2> R_ia_rms = {std::vector<double>(naocc, kInfRms),
                                                   std::vector<double>(naocc, kInfRms)};
    std::array<std::vector<double>, 3> R_iajb_rms = {std::vector<double>(n_lmo_pairs, kInfRms),
                                                     std::vector<double>(n_lmo_pairs, kInfRms),
                                                     std::vector<double>(n_lmo_pairs, kInfRms)};
    std::array<std::vector<double>, 4> R_iajbkc_rms = {
        std::vector<double>(n_lmo_triplets, kInfRms), std::vector<double>(n_lmo_triplets, kInfRms),
        std::vector<double>(n_lmo_triplets, kInfRms), std::vector<double>(n_lmo_triplets, kInfRms)};

    const bool check_extrapolate = nested_triples_ || dynamic_damping_ || diis_max_rank_ < 3;
    while (true) {
        // One complete, undamped residual evaluation at the accepted state.
        // Do not advance the Jacobi, damping or Pulay history during this check.
        const bool verify = e_converged && r_converged;
        if (verify && !check_extrapolate) break;
        const auto time_start = std::chrono::steady_clock::now();

        for (int miter = verify ? n_microiterations - 1 : 0; miter < n_microiterations; ++miter) {
            bool reuse_trial = false;
            const bool update_t3 = verify || (nested_triples_ ? miter + 1 == n_microiterations : miter == 0);
            // Project T1 into pair domains and triplet domains
            form_projected_singles();

            if (update_t3 || (miter + 1) % t1_per_t2_ == 0) project_triples_amplitudes();

            // Update spin-resolved T1-dressed CCSD pair intermediates
            t1_ints_spin();
            t1_fock_spin(F_lmo_pao_spin);

            // (1) Triples residual and Jacobi update
            if (update_t3) {
                timer_on("RO-DLPNO-CCSDT : R_iajbkc");
                ro_ccsdt_compute_R_iajbkc(F_lmo_pao_spin, R_iajbkc_spin, t3_fock);

                // Matthews (2020), Eqs. (20)-(26), (27). Measure the
                // undamped output before DIIS. Replaying -alpha times the same
                // Jacobi increment avoids a second bank of high-rank amplitudes.
                const bool damp = dynamic_damping_ && !verify;
                double input = 0.0, fraction = 0.0;
                for (int trial = 0; trial <= int(damp); ++trial) {
                    if (damp) {
                        // Eq. (27): Q3,1 is independent of the singles dressing.
                        if (trial || miter == 0) ro_ccsdt_compute_R_ia(R1_from_T3, R_ia_buffer);
                        ro_ccsdt_compute_R_iajb(F_lmo_pao_spin, R_iajb_spin, Rn_iajb_spin, R_iajb_buffer, true);
                        const double A = partial_energy(R1_from_T3, R_iajb_spin, Fia_energy_spin);
                        if (!trial) {
                            input = A;
                        } else {
                            fraction = history.damping(input, A);
                            if (fraction <= std::numeric_limits<double>::epsilon()) {
                                reuse_trial = true;
                                break;
                            }
                        }
                    }
                    r_curr3 = 0.0;
    #pragma omp parallel reduction(max : r_curr3)
                    {
                        DlpnoRoTripletUpdateGraph t3_upd_tpl;
    #pragma omp for schedule(dynamic, 1)
                    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                        const int ijk = sorted_triplets_ro_[ijk_sorted];
                        if (weak_triplets_[ijk]) continue;
                        const auto& [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                        const int ntno = n_tno_ro_[ijk];
                        const int ntno_alpha = ntno - nsomo;

                        for (const TripleSpinCase spin : kTripleSpins) {
                            const int ts = static_cast<int>(spin);
                            if (!active_ijk_spin_[ts][ijk]) continue;
                            const auto spins = get_spin_triple(spin);
                            const int s0 = static_cast<int>(spins[0]);
                            const int s1 = static_cast<int>(spins[1]);
                            const int s2 = static_cast<int>(spins[2]);
                            const ROTriplesSpace space(ts, ntno, nsomo);
                            auto R3 = space.expand(R3_packed_[ts][ijk]);
                            auto T3 = ro_triples_block(ts, ijk);
                            const double rms = tensor_rms(R3);
                            if (verify) {
                                r_curr3 = std::max(r_curr3, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                                continue;
                            }
                            const double F_ijk = (*F_lmo_spin[s0])(i, i) + (*F_lmo_spin[s1])(j, j) + (*F_lmo_spin[s2])(k, k);
                            const double f_occ_third = F_ijk / 3.0;
                            const auto& Fa = F_tno_spin_[s0][ijk];
                            const auto& Fb = F_tno_spin_[s1][ijk];
                            const auto& Fc = F_tno_spin_[s2][ijk];
                            const double alpha = (std::fabs(rms) > std::fabs(R_iajbkc_rms[ts][ijk])) ? damping_ratio_ro_ : 0.0;
                            const double step = damp ? (trial ? -fraction : 1.0) : 1.0 - alpha;
                            const double inv_scale = 1.0 / step;
                            const int a_end = (spins[0] == SpinCase::Alpha) ? ntno_alpha : ntno;
                            const int b_end = (spins[1] == SpinCase::Alpha) ? ntno_alpha : ntno;
                            const int c_end = (spins[2] == SpinCase::Alpha) ? ntno_alpha : ntno;

                            RuntimeTensor<double> ea("e0", {static_cast<size_t>(ntno)});
                            RuntimeTensor<double> eb("e1", {static_cast<size_t>(ntno)});
                            RuntimeTensor<double> ec("e2", {static_cast<size_t>(ntno)});
                            bool finite_e = std::isfinite(rms) && std::isfinite(inv_scale);
                            double min_a = std::numeric_limits<double>::infinity();
                            double min_b = std::numeric_limits<double>::infinity();
                            double min_c = std::numeric_limits<double>::infinity();
                            for (int a = 0; a < ntno; ++a) {
                                const double da = (a < a_end) ? (Fa(a, a) - f_occ_third) : 1.0;
                                const double db = (a < b_end) ? (Fb(a, a) - f_occ_third) : 1.0;
                                const double dc = (a < c_end) ? (Fc(a, a) - f_occ_third) : 1.0;
                                finite_e = finite_e && std::isfinite(da) && std::isfinite(db) && std::isfinite(dc);
                                min_a = std::min(min_a, da);
                                min_b = std::min(min_b, db);
                                min_c = std::min(min_c, dc);
                                ea(a) = da * inv_scale;
                                eb(a) = db * inv_scale;
                                ec(a) = dc * inv_scale;
                            }
                            if (!finite_e) {
                                r_curr3 = std::numeric_limits<double>::infinity();
                                continue;
                            }
                            if (min_a + min_b + min_c > 1.0e-12) {
                                t3_upd_tpl.run(R3, ea, eb, ec, T3);
                            } else {
                                for (int a = 0; a < a_end; ++a) {
                                    const double f_a = Fa(a, a);
                                    for (int b = 0; b < b_end; ++b) {
                                        const double f_ab = f_a + Fb(b, b);
                                        for (int c = 0; c < c_end; ++c) {
                                            const double denom = f_ab + Fc(c, c) - F_ijk;
                                            if (std::fabs(denom) > 1.0e-14) {
                                                T3(a, b, c) -= step * R3(a, b, c) / denom;
                                            }
                                        }
                                    }
                                }
                            }
                            triples_spin_enforcer(T3, spin, i, j, k);
                            space.transform<false>(T3, T3_packed_[ts][ijk]);
                            R_iajbkc_rms[ts][ijk] = rms;
                            r_curr3 = std::max(r_curr3, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                        }
                    }
                    } // end omp parallel
                }
                timer_off("RO-DLPNO-CCSDT : R_iajbkc");
            }
            if (!std::isfinite(r_curr3)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDT R_iajbkc residual or update.");

            // (2) Doubles residual and Jacobi update (strong pairs only)
            if ((miter + 1) % t1_per_t2_ == 0) {
                timer_on("RO-DLPNO-CCSDT : R_iajb");
                if (reuse_trial) {
                    // Q3,2 already has the accepted T3 and the current T1. Save
                    // its numerator in the idle first worker buffer across CCSD.
                    for (int ds = 0; ds < 3; ++ds) R_iajb_spin[ds].swap(R_iajb_buffer[ds][0]);
                    RO_DLPNOCCSD::compute_R_iajb(R_iajb_spin, Rn_iajb_spin);
                    for (int ds = 0; ds < 3; ++ds) {
                        R_iajb_spin[ds].swap(R_iajb_buffer[ds][0]);
                        for (int ij = 0; ij < n_lmo_pairs; ++ij)
                            cg::axpy(1.0, R_iajb_buffer[ds][0][ij], &R_iajb_spin[ds][ij]);
                        const auto spin = static_cast<DoubleSpinCase>(ds);
                        if (spin != DoubleSpinCase::AB) antisymmetrize_same_spin_doubles(R_iajb_spin[ds]);
                        double_spin_enforcer(R_iajb_spin[ds], spin);
                    }
                } else {
                    ro_ccsdt_compute_R_iajb(F_lmo_pao_spin, R_iajb_spin, Rn_iajb_spin, R_iajb_buffer);
                }

                r_curr2 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr2)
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

                        const double rms = tensor_rms(R_iajb_spin[ds][ij]);
                        if (verify) {
                            r_curr2 = std::max(r_curr2, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                            continue;
                        }
                        const double alpha = (std::fabs(rms) > std::fabs(R_iajb_rms[ds][ij])) ? damping_ratio_ro_ : 0.0;
                        const int a_end = (sigma1 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];
                        const int b_end = (sigma2 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];

                        for (int a = 0; a < a_end; ++a) {
                            for (int b = 0; b < b_end; ++b) {
                                const double denom = F_pno_spin_[s1][ij](a, a) + F_pno_spin_[s2][ij](b, b) -
                                                     (*F_lmo_spin[s1])(i, i) - (*F_lmo_spin[s2])(j, j);
                                if (std::fabs(denom) > 1.0e-14) {
                                    T_iajb_spin_[ds][ij](a, b) -= (1.0 - alpha) * R_iajb_spin[ds][ij](a, b) / denom;
                                }
                            }
                        }
                        R_iajb_rms[ds][ij] = rms;
                        r_curr2 = std::max(r_curr2, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                    }
                }
                for (const DoubleSpinCase ds_enum : double_spins) {
                    double_spin_enforcer(T_iajb_spin_[static_cast<int>(ds_enum)], ds_enum);
                }
                restore_srolmp2_weak_amplitudes();
                timer_off("RO-DLPNO-CCSDT : R_iajb");
                if (!std::isfinite(r_curr2)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDT R_iajb residual or update.");
            }

            // (3) Singles residual and Jacobi update
            timer_on("RO-DLPNO-CCSDT : R_ia");
            RO_DLPNOCCSD::compute_R_ia(R_ia_spin, R_ia_buffer);
            if (!reuse_trial && (miter == 0 || update_t3)) ro_ccsdt_compute_R_ia(R1_from_T3, R_ia_buffer);
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < naocc; ++i) cg::axpy(1.0, R1_from_T3[s][i], &R_ia_spin[s][i]);

            r_curr1 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const int alpha_virtual_end = n_pno_[ii] - nsomo;
                for (const SpinCase sigma : kSpins) {
                    const int s = static_cast<int>(sigma);
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;

                    const double rms = tensor_rms(R_ia_spin[s][i]);
                    if (verify) {
                        r_curr1 = std::max(r_curr1, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                        continue;
                    }
                    const double alpha = (std::fabs(rms) > std::fabs(R_ia_rms[s][i])) ? damping_ratio_ro_ : 0.0;
                    const int a_end = (sigma == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ii];
                    for (int a = 0; a < a_end; ++a) {
                        const double denom = F_pno_spin_[s][ii](a, a) - (*F_lmo_spin[s])(i, i);
                        if (std::fabs(denom) > 1.0e-14) {
                            T_ia_spin_[s][i](a) -= (1.0 - alpha) * R_ia_spin[s][i](a) / denom;
                        }
                    }
                    R_ia_rms[s][i] = rms;
                    r_curr1 = std::max(r_curr1, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                }
            }
            for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
            timer_off("RO-DLPNO-CCSDT : R_ia");
            if (!std::isfinite(r_curr1)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDT R_ia residual or update.");
        }

        if (verify) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3});
            const double tolerance = options_.get_double("R_CONVERGENCE");
            outfile->Printf("    RO-DLPNO-CCSDT final-state maximum RMS = %.3e\n", residual);
            if (residual < tolerance) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("RO-DLPNO-CCSDT", max_iteration, tolerance, residual, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        // ComputeGraph Pulay DIIS directly in-place over T1 (Alpha/Beta), strong-pair small-space
        // T2 (AA/AB/BB), and active T3 (AAA/AAB/BBA/BBB).
        if (disk_diis)
            ccsdt_diis_step(diis, disk_diis, iteration);
        else
            diis.step();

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
        // The ordered triples representation enforces the spin masks after DIIS.

        // Evaluate ROHF correlation energy (exact match to RO_DLPNOCCSD::lccsd_iterations())
        e_prev = e_curr;
        std::tie(e_curr, e_weak) = ro_correlation_energy(Fia_energy_spin);

        const double r_tol = options_.get_double("R_CONVERGENCE");
        const double e_tol = options_.get_double("E_CONVERGENCE");
        r_converged = (std::fabs(r_curr1) < r_tol) && (std::fabs(r_curr2) < r_tol) && (std::fabs(r_curr3) < r_tol);
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        e_lccsdt_ro_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
        outfile->Printf("  @RO-LCCSDT iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8.2f\n", iteration, e_curr,
                        e_curr - e_prev, r_curr1, r_curr2, r_curr3, iter_elapsed);

        ++iteration;
        if (!(e_converged && r_converged) && iteration > max_iteration) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3});
            throw ConvergenceError<int>("RO-DLPNO-CCSDT", max_iteration,
                                        options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : residual, __FILE__, __LINE__);
        }
    }
}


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
        try {
            solve_lambda(true);
        } catch (...) {
            pno_qia_etn_.cleanup();
            pno_qab_etn_.cleanup();
            tno_ints_etn_ro_.cleanup();
            throw;
        }
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_ro_.cleanup();
    }
}

double RO_DLPNOCCSDT::compute_ro_full_triples_energy() {
    require_converged_brueckner_reference(3, "RO-CCSDT");
    timer_on("RO-DLPNO-CCSDT");

    for (auto& T : T3_packed_) T.clear();
    damping_ratio_ro_ = ccsdt_damping_;
    ro_ccsdt_print_header();

    const int n_lmo_triplets = ijk_to_i_j_k_ro_.size();
    std::vector<std::pair<int, int>> ijk_tnos(n_lmo_triplets);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) ijk_tnos[ijk] = {ijk, n_tno_ro_[ijk]};
    std::ranges::sort(ijk_tnos, std::greater<>{}, &std::pair<int, int>::second);
    sorted_triplets_ro_.resize(n_lmo_triplets);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) sorted_triplets_ro_[ijk] = ijk_tnos[ijk].first;

    if (disk_ints_ro_) {
        tno_ints_etn_ro_.open_write(dlpno_etn_scratch_path("ro_dlpno_tno_ints", PSIF_DLPNO_QIA_TNO, this));
    }

    try {
        timer_on("RO-DLPNO-CCSDT : Compute Integrals");
        ro_ccsdt_compute_integrals();
        if (algorithm_ == DLPNOMethod::CCSDT) release_df_integrals();
        timer_off("RO-DLPNO-CCSDT : Compute Integrals");

        timer_on("RO-DLPNO-CCSDT : RO-LCCSDT iterations");
        ro_lccsdt_iterations();
        for (auto& R : R3_packed_) R.clear();
        timer_off("RO-DLPNO-CCSDT : RO-LCCSDT iterations");
        if (lambda_requested_ && brueckner_reference_rank_ < 3) {
            if (brueckner_orbs_ && !options_.get_bool("DLPNO_BRUECKNER_LAMBDA1")) {
                throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
            }
            solve_lambda(true);
        }
    } catch (...) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_ro_.cleanup();
        throw;
    }

    const bool keep = (lambda_requested_ && brueckner_reference_rank_ == 3) || algorithm_ == DLPNOMethod::CCSDTQ;
    if (!keep) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
    }
    if (disk_ints_ro_ && !keep) {
        tno_ints_etn_ro_.cleanup();
    }

    timer_off("RO-DLPNO-CCSDT");

    const double e_ccsdt_corr =
        e_lccsdt_ro_ + screened_cc_contribution(de_lccsd_t_screened_ro_, frozen_t3_energy_) + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double e_ccsdt_total = reference_energy_ + e_ccsdt_corr;

    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CCSDT TOTAL ENERGY", e_ccsdt_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdt_total);
    set_scalar_variable("T CORRECTION ENERGY", e_ccsdt_total - variables_.at("CCSD TOTAL ENERGY"));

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
    outfile->Printf("    Applied screened triplets:            %16.12f\n", screened_cc_contribution(de_lccsd_t_screened_ro_, frozen_t3_energy_));
    outfile->Printf("    Weak Pair Contribution:                %16.12f\n", de_weak_);
    outfile->Printf("    Eliminated Pair MP2 Correction:        %16.12f\n", de_lmp2_eliminated_);
    outfile->Printf("    Dipole Pair Correction:                %16.12f\n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:             %16.12f\n", de_pno_total_);
    outfile->Printf("    RO-CCSDT - RO-CCSD Energy:             %16.12f\n", ccsdt_minus_ccsd);
    outfile->Printf("    RO-CCSDT - RO-CCSD(T) Energy:          %16.12f\n", ccsdt_minus_ccsd_t);
    outfile->Printf("\n  @Total RO-DLPNO-CCSDT Energy: %16.12f\n\n", e_ccsdt_total);
}


}  // namespace dlpno
}  // namespace psi
