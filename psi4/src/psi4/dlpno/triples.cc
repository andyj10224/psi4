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

#include <ctime>
#include <cstdint>
#include <cstring>
#include <limits>
#include <algorithm>
#include <numeric>
#include <array>
#include <unordered_map>
#include <utility>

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
namespace linear_algebra = einsums::linear_algebra;
#endif

namespace {

double iterative_tno_cutoff(Options& options, const char* absolute_option,
                            const char* legacy_scale_option) {
    if (options[absolute_option].has_changed()) {
        return options.get_double(absolute_option);
    }
    return options.get_double("T_CUT_TNO") * options.get_double(legacy_scale_option);
}

}  // namespace
// The right-hand W/V/T construction follows Jiang et al., J. Chem. Phys. 161,
// 082502 (2024), DOI: 10.1063/5.0219963. The left moment and asymmetric energy
// contraction follow Toth, Jiang, and Schaefer, J. Chem. Theory Comput. 22,
// 7667--7681 (2026), DOI: 10.1021/acs.jctc.6c00758. Triples tensors are stored
// as matrices with row a and flattened column (b * ntno + c).

DLPNOCCSD_T::DLPNOCCSD_T(SharedWavefunction ref_wfn, Options &options) : DLPNOCCSD(ref_wfn, options) {}
DLPNOCCSD_T::~DLPNOCCSD_T() {}

void DLPNOCCSD_T::print_header(DLPNOCCSDPhase phase) {
    const bool full_triples_follow = algorithm_ != DLPNOMethod::CCSD_T;
    const bool t0_only = !full_triples_follow && options_.get_bool("T0_APPROXIMATION");
    std::string triples_algorithm = (t0_only) ? "SEMICANONICAL (T0)" : "ITERATIVE (T)";
    const bool bccd_result = brueckner_orbs_ && phase == DLPNOCCSDPhase::FinalBrueckner;
    std::string method = bccd_result ? "DLPNO-BCCD" : "DLPNO-CCSD";
    method += t0_only ? "(T0)" : (lambda_requested_ ? "(T)_L" : "(T)");
    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");
    const double t_cut_tno_strong =
        full_triples_follow
            ? t_cut_tno_full
            : iterative_tno_cutoff(options_, "T_CUT_TNO_STRONG", "T_CUT_TNO_STRONG_SCALE");
    const double t_cut_tno_weak =
        full_triples_follow
            ? t_cut_tno_full
            : iterative_tno_cutoff(options_, "T_CUT_TNO_WEAK", "T_CUT_TNO_WEAK_SCALE");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                 %-27s\n", method.c_str());
    outfile->Printf("                    by Andy Jiang              \n");
    outfile->Printf("               DOI: 10.1063/5.0219963          \n");
    if (lambda_requested_) {
        outfile->Printf("          DOI: 10.1021/acs.jctc.6c00758        \n");
    }
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Detailed DLPNO thresholds and cutoffs:\n");
    outfile->Printf("    ALGORITHM    = %6s   \n", triples_algorithm.c_str());
    outfile->Printf("    T_CUT_TNO (T0)             = %6.3e \n", t_cut_tno);
    outfile->Printf("    T_CUT_DO_TRIPLES (T0)      = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("    T_CUT_MKN_TRIPLES (T0)     = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES"));
    outfile->Printf("    T_CUT_TRIPLES_WEAK (T0)    = %6.3e \n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    outfile->Printf("    T_CUT_TNO_PRE (T0)         = %6.3e \n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO_TRIPLES_PRE (T0)  = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("    T_CUT_MKN_TRIPLES_PRE (T0) = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));
    if (!t0_only) {
        outfile->Printf("    T_CUT_TNO_STRONG (T)       = %6.3e \n", t_cut_tno_strong);
        outfile->Printf("    T_CUT_TNO_WEAK (T)         = %6.3e \n", t_cut_tno_weak);
        outfile->Printf("    F_CUT_T (T)                = %6.3e \n", options_.get_double("F_CUT_T"));
        outfile->Printf("    T_CUT_ITER (T)             = %6.3e \n", options_.get_double("T_CUT_ITER"));
    }
    outfile->Printf("    MIN_TNOS                   = %6d   \n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS     = %6d   \n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
    if (full_triples_follow &&
        (options_["T_CUT_TNO_STRONG"].has_changed() || options_["T_CUT_TNO_WEAK"].has_changed() ||
         options_["T_CUT_TNO_STRONG_SCALE"].has_changed() || options_["T_CUT_TNO_WEAK_SCALE"].has_changed())) {
        outfile->Printf(
            "\n    WARNING: Iterative-(T) strong/weak TNO cutoff options apply only when DLPNO-CCSD(T)\n"
            "             is the final method. Full triples were requested, so both iterative-(T)\n"
            "             cutoffs are overridden by T_CUT_TNO_FULL = %6.3e.\n",
            t_cut_tno_full);
    }
    outfile->Printf("\n\n");
}

SharedMatrix DLPNOCCSD::matmul_3d(SharedMatrix A, SharedMatrix X, int dim_old, int dim_new) {
    // Performs the operation A'[i,j,k] = A[I,J,K] * X[i,I] * X[j,J] * X[k,K] for cube 3d tensors
    // X(new,old); A'[a,b,c] = X(a,I) X(b,J) X(c,K) A[I,J,K].
    SharedMatrix A_new = linalg::doublet(X, A, false, false);
    A_new->reshape(dim_new * dim_old, dim_old);
    A_new = linalg::doublet(A_new, X, false, true);

    // A_new is now (a,J,c). Contract J in fixed-a slices to produce
    // (a,b,c) directly, avoiding two full-cube permutations and their buffers.
    SharedMatrix A_ijk = std::make_shared<Matrix>(dim_new, dim_new * dim_new);
    for (int a = 0; a < dim_new; ++a) {
        const size_t offset = static_cast<size_t>(a) * dim_new;
        A_ijk->gemm('N', 'N', dim_new, dim_new, dim_old, 1.0, X, dim_old, A_new, dim_new, 0.0, dim_new,
                    0, offset * dim_old, offset * dim_new);
    }
    return A_ijk;
}

void DLPNOCCSD_T::triples_sparsity(bool prescreening) {
    /*
    In the prescreening step, this generates the initial list of triplets from
    strong and weak pairs ijk from strong and weak pairs ij, jk, and ik
    (weak pairs set by TRIPLES_MAX_WEAK_PAIRS).

    In the second prescreening step, screened triplets are determined and removed
    from the rest of the computation. Ordinary and asymmetric screened energies are
    accumulated separately.
    */

    timer_on("Triples Sparsity");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int MAX_WEAK_PAIRS = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");

    if (prescreening) {
        int ijk = 0;
        for (int ij = 0; ij < n_lmo_pairs; ij++) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i > j) continue;
            for (const int k : lmopair_to_lmos_[ij]) {
                if (i > k || j > k) continue;
                if (i == j && j == k) continue;
                int ij_weak = i_j_to_ij_weak_[i][j], ik_weak = i_j_to_ij_weak_[i][k], kj_weak = i_j_to_ij_weak_[k][j];

                int weak_pair_count = 0;
                if (ij_weak != -1) weak_pair_count += 1;
                if (ik_weak != -1) weak_pair_count += 1;
                if (kj_weak != -1) weak_pair_count += 1;

                if (weak_pair_count > MAX_WEAK_PAIRS) continue;

                ijk_to_i_j_k_.push_back(std::make_tuple(i, j, k));
                i_j_k_to_ijk_[triplet_key(i, j, k, naocc)] = ijk;
                i_j_k_to_ijk_[triplet_key(i, k, j, naocc)] = ijk;
                i_j_k_to_ijk_[triplet_key(j, i, k, naocc)] = ijk;
                i_j_k_to_ijk_[triplet_key(j, k, i, naocc)] = ijk;
                i_j_k_to_ijk_[triplet_key(k, i, j, naocc)] = ijk;
                i_j_k_to_ijk_[triplet_key(k, j, i, naocc)] = ijk;
                ++ijk;
            }
        }
    } else {
        std::unordered_map<size_t, int> i_j_k_to_ijk_new;
        std::vector<std::tuple<int, int, int>> ijk_to_i_j_k_new;

        const double t_cut_triples_weak = options_.get_double("T_CUT_TRIPLES_WEAK");
        de_lccsd_t_screened_ = 0.0;
        de_lccsd_t_l_screened_ = 0.0;

        int ijk_new = 0;
        for (int ijk = 0; ijk < ijk_to_i_j_k_.size(); ++ijk) {
            const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

            const bool right_significant = std::fabs(e_ijk_right_[ijk]) >= t_cut_triples_weak;
            const bool target_significant = std::fabs(e_ijk_[ijk]) >= t_cut_triples_weak;
            // For an asymmetric calculation retain the union of triplets
            // significant to ordinary (T) and (T)_L. This lets one run publish
            // both corrections without biasing either screened contribution.
            if (right_significant || target_significant) {
                ijk_to_i_j_k_new.push_back(std::make_tuple(i, j, k));
                i_j_k_to_ijk_new[triplet_key(i, j, k, naocc)] = ijk_new;
                i_j_k_to_ijk_new[triplet_key(i, k, j, naocc)] = ijk_new;
                i_j_k_to_ijk_new[triplet_key(j, i, k, naocc)] = ijk_new;
                i_j_k_to_ijk_new[triplet_key(j, k, i, naocc)] = ijk_new;
                i_j_k_to_ijk_new[triplet_key(k, i, j, naocc)] = ijk_new;
                i_j_k_to_ijk_new[triplet_key(k, j, i, naocc)] = ijk_new;
                ++ijk_new;
            } else {
                de_lccsd_t_screened_ += e_ijk_right_[ijk];
                if (lambda_requested_) de_lccsd_t_l_screened_ += e_ijk_[ijk];
            }
        }
        i_j_k_to_ijk_ = std::move(i_j_k_to_ijk_new);
        ijk_to_i_j_k_ = std::move(ijk_to_i_j_k_new);
    }

    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    const double t_cut_mkn = options_.get_double(prescreening ? "T_CUT_MKN_TRIPLES_PRE" : "T_CUT_MKN_TRIPLES");
    const double t_cut_do = options_.get_double(prescreening ? "T_CUT_DO_TRIPLES_PRE" : "T_CUT_DO_TRIPLES");
    const auto lmo_doms = lmo_domains(t_cut_mkn, t_cut_do);
    const SparseMap& lmo_to_ribfs = lmo_doms.first;
    const SparseMap& lmo_to_paos = lmo_doms.second;

    if (!prescreening) {
        lmotriplet_to_ribfs_.clear();
        lmotriplet_to_lmos_.clear();
        lmotriplet_to_paos_.clear();
    }

    lmotriplet_to_ribfs_.resize(n_lmo_triplets);
    lmotriplet_to_lmos_.resize(n_lmo_triplets);
    lmotriplet_to_paos_.resize(n_lmo_triplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        lmotriplet_to_ribfs_[ijk] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], lmo_to_ribfs[k]));
        for (const int l : lmopair_to_lmos_[i_j_to_ij_[i][j]]) {
            if (i_j_to_ij_[k][l] != -1) lmotriplet_to_lmos_[ijk].push_back(l);
        }
        lmotriplet_to_paos_[ijk] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], lmo_to_paos[k]));
    }


    timer_off("Triples Sparsity");
}

void DLPNOCCSD_T::sort_triplets(double e_total) {
    /* Sorting triplets by energy values to determine strong and weak
       triplets for the iterative (T) portion of the computation */

    timer_on("Sort Triplets");

    outfile->Printf("  ==> Sorting Triplets <== \n\n");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    if (n_lmo_triplets == 0) {
        outfile->Printf("    No surviving LMO triplets.\n\n");
        timer_off("Sort Triplets");
        return;
    }

    std::vector<std::pair<int, double>> ijk_e_pairs(n_lmo_triplets);

#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        ijk_e_pairs[ijk] = std::make_pair(ijk, e_ijk_[ijk]);
    }

    std::sort(ijk_e_pairs.begin(), ijk_e_pairs.end(), compare_pair_energy);

    double e_curr = 0.0;
    const bool full_triples_follow = algorithm_ != DLPNOMethod::CCSD_T;
    const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");
    const double strong_cutoff =
        full_triples_follow
            ? t_cut_tno_full
            : iterative_tno_cutoff(options_, "T_CUT_TNO_STRONG", "T_CUT_TNO_STRONG_SCALE");
    const double weak_cutoff =
        full_triples_follow
            ? t_cut_tno_full
            : iterative_tno_cutoff(options_, "T_CUT_TNO_WEAK", "T_CUT_TNO_WEAK_SCALE");
    is_strong_triplet_.assign(n_lmo_triplets, false);
    tno_cutoff_.assign(n_lmo_triplets, weak_cutoff);

    int strong_count = 0;
    for (const auto& [ijk, energy] : ijk_e_pairs) {
        is_strong_triplet_[ijk] = true;
        tno_cutoff_[ijk] = strong_cutoff;
        e_curr += energy;
        ++strong_count;
        if (std::fabs(e_total) > 0.0 && std::fabs(e_curr / e_total) > 0.9) break;
    }

    outfile->Printf("    Number of Strong Triplets: %6d, Total Triplets: %6d, Ratio: %.4f\n\n", strong_count, n_lmo_triplets,
                            (double) strong_count / n_lmo_triplets);

    timer_off("Sort Triplets");
}

// The external triplet density lives in the span of the three projected pair spaces.
SharedMatrix DLPNOCCSD::tno_pair_density(int ij) {
    // D_ij = (Tt_ij T_ij^T + Tt_ij^T T_ij) / (1 + delta_ij)
    SharedMatrix D_ij = linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], false, true);
    D_ij->add(linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], true, false));
    if (ij_to_i_j_[ij].first == ij_to_i_j_[ij].second) D_ij->scale(0.5);
    return D_ij;
}

// Keep the same PAO parent (including S_CUT) for both (T) and the Coulomb correction.
void DLPNOCCSD::build_tnos(const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k,
                           const SparseMap& lmotriplet_to_paos, const SharedMatrix& F_pao, int nsomo, size_t words,
                           const std::vector<double>& tno_cutoff, OrbitalEigenpairs* tno_cache,
                           std::vector<SharedMatrix>& X_tno, std::vector<SharedVector>& e_tno) {
    const int min_tnos = std::max(1, options_.get_int("MIN_TNOS") - nsomo);
    const int n_lmo_triplets = ijk_to_i_j_k.size();
    X_tno.assign(n_lmo_triplets, nullptr);
    e_tno.assign(n_lmo_triplets, nullptr);

    // The accurate and iterative passes differ only in the occupation cutoff.
    // Keep the leading natural orbitals before the rank-dependent Fock rotation.
    const bool save_tnos = tno_cache && tno_cache->empty();
    const size_t tno_words = save_tnos && n_lmo_triplets ? words / 2 / n_lmo_triplets : 0;
    if (save_tnos) {
        tno_cache->resize(n_lmo_triplets);
        words /= 2;
    } else if (tno_cache) {
        const double t_cut_tno_tight = options_.get_double("T_CUT_TNO");
#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            const auto& [X_tno_ijk, tno_occ] = (*tno_cache)[ijk];
            const double t_cut_tno = tno_cutoff[ijk];
            if (!X_tno_ijk || t_cut_tno < t_cut_tno_tight) continue;
            int ntno_ijk = 0;
            for (int a = 0; a < tno_occ->dim(); ++a)
                if (a < min_tnos || std::abs(tno_occ->get(a)) >= t_cut_tno) ++ntno_ijk;
            Dimension zero(1), dim_final(1);
            dim_final.fill(ntno_ijk);
            X_tno[ijk] = X_tno_ijk->get_block({zero, X_tno_ijk->rowspi()}, {zero, dim_final});
        }
        tno_cache->clear();
    }

    // Reuse frequently requested pair densities across triplets. Bound this
    // cache and build the remaining densities on demand.
    const int n_lmo_pairs = ij_to_i_j_.size();
    std::vector<size_t> pair_count(n_lmo_pairs, 0);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (X_tno[ijk]) continue;
        const auto [i, j, k] = ijk_to_i_j_k[ijk];
        ++pair_count[i_j_to_ij_[i][j]];
        ++pair_count[i_j_to_ij_[j][k]];
        ++pair_count[i_j_to_ij_[i][k]];
    }
    std::vector<std::pair<int, size_t>> ranked_pairs;
    for (int ij = 0; ij < n_lmo_pairs; ++ij)
        if (pair_count[ij] > 1) ranked_pairs.emplace_back(ij, pair_count[ij]);
    std::ranges::stable_sort(ranked_pairs, std::greater<>{}, &std::pair<int, size_t>::second);
    size_t cache_budget = words / 2;
    std::vector<int> cached_pairs;
    for (const auto& [ij, count] : ranked_pairs) {
        const size_t words = static_cast<size_t>(n_pno_[ij]) * n_pno_[ij];
        if (words > cache_budget) continue;
        cached_pairs.push_back(ij);
        cache_budget -= words;
    }
    std::vector<SharedMatrix> D_pno(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int index = 0; index < static_cast<int>(cached_pairs.size()); ++index) {
        const int ij = cached_pairs[index];
        D_pno[ij] = tno_pair_density(ij);
    }

    // ==> Canonicalize PAOs of triplet ijk <== //
    const auto repeated = repeated_domains(lmotriplet_to_paos, words / 2, false);
    std::vector<SharedMatrix> canonical_pao(n_lmo_triplets);
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        bool needed = false;
        for (const int ijk : repeated[g]) if (!X_tno[ijk]) needed = true;
        if (!needed) continue;
        auto paos = lmotriplet_to_paos[repeated[g].front()];
        if (paos.size() <= nsomo) continue;
        paos.resize(paos.size() - nsomo);
        SharedMatrix X_pao = canonical_paos(paos, F_pao).first;
        for (const int ijk : repeated[g]) canonical_pao[ijk] = X_pao;
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (X_tno[ijk]) continue;
        auto paos_ijk = lmotriplet_to_paos[ijk];
        if (paos_ijk.size() <= nsomo) continue;
        paos_ijk.resize(paos_ijk.size() - nsomo);
        SharedMatrix X_pao_ijk = canonical_pao[ijk];
        if (!X_pao_ijk) X_pao_ijk = canonical_paos(paos_ijk, F_pao).first;
        if (!X_pao_ijk->ncol()) continue;
        const auto [i, j, k] = ijk_to_i_j_k[ijk];
        const std::array<int, 3> ij_jk_ik = {i_j_to_ij_[i][j], i_j_to_ij_[j][k], i_j_to_ij_[i][k]};
        // ==> Canonical PAOs to Canonical TNOs <== //
        // S_{ij,ijk} = (X_pno^{ij})^T S_pao^{ij,ijk} X_pao^{ijk}
        // D_ijk = (1/3) sum_{pq = ij,jk,ik} S_{pq,ijk}^T D_pq S_{pq,ijk}
        TripletMatrices S_pno_ijk, D_pq;
        int npno_sum = 0;
        for (int p = 0; p < 3; ++p) {
            const int pq = ij_jk_ik[p];
            D_pq[p] = D_pno[pq] ? D_pno[pq] : tno_pair_density(pq);
            SharedMatrix S_pao_pq_ijk = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pq], paos_ijk);
            SharedMatrix S_pno_pao = linalg::doublet(X_pno_[pq], S_pao_pq_ijk, true, false);
            S_pno_ijk[p] = linalg::doublet(S_pno_pao, X_pao_ijk);
            npno_sum += S_pno_ijk[p]->nrow();
        }

        // [S_{pq,ijk}^T S_{jk,ijk}^T S_{ik,ijk}^T] = Q R
        // Diagonalize Q^T D_ijk Q when the projected PNO span is smaller.
        // The row-major stack is the column-major transpose required by LAPACK.
        const int npao_can_ijk = X_pao_ijk->ncol();
        const double t_cut_tno = tno_cutoff[ijk];
        SharedMatrix Q_t;
        if (npno_sum >= min_tnos && npno_sum < npao_can_ijk && t_cut_tno > 0.0) {
            Q_t = linalg::vertcat({S_pno_ijk[0], S_pno_ijk[1], S_pno_ijk[2]});
            std::vector<double> tau(npno_sum), work(64 * npno_sum);
            if (C_DGEQRF(npao_can_ijk, npno_sum, Q_t->get_pointer(), npao_can_ijk,
                         tau.data(), work.data(), work.size()) ||
                C_DORGQR(npao_can_ijk, npno_sum, npno_sum, Q_t->get_pointer(), npao_can_ijk,
                         tau.data(), work.data(), work.size()))
                Q_t.reset();
        }

        for (;;) {
            const int nvir_ijk = Q_t ? npno_sum : npao_can_ijk;
            SharedMatrix D_ijk = std::make_shared<Matrix>(nvir_ijk, nvir_ijk);
            for (int p = 0; p < 3; ++p) {
                SharedMatrix S_pq = Q_t ? linalg::doublet(S_pno_ijk[p], Q_t, false, true) : S_pno_ijk[p];
                D_ijk->add(linalg::triplet(S_pq, D_pq[p], S_pq, true, false, false));
            }
            D_ijk->scale(1.0 / 3.0);
            SharedMatrix U_tno = std::make_shared<Matrix>(nvir_ijk, nvir_ijk);
            Vector tno_occ(nvir_ijk);
            D_ijk->diagonalize(*U_tno, tno_occ, descending);
            int ntno_ijk = 0;
            const double occ_tol =
                64 * npao_can_ijk * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(tno_occ.get(0)));
            bool rank_resolved = t_cut_tno > occ_tol && tno_occ.get(nvir_ijk - 1) >= -occ_tol;
            for (int a = 0; a < nvir_ijk; ++a) {
                if (a < min_tnos || std::abs(tno_occ.get(a)) >= t_cut_tno) ++ntno_ijk;
                if (std::abs(tno_occ.get(a) - t_cut_tno) <= occ_tol) rank_resolved = false;
            }
            // A forced null-space vector or an unresolved boundary needs the full parent.
            const double next_occ = ntno_ijk < nvir_ijk ? tno_occ.get(ntno_ijk) : 0.0;
            if (Q_t && (!rank_resolved || tno_occ.get(ntno_ijk - 1) - next_occ <= occ_tol)) {
                Q_t.reset();
                continue;
            }
            Dimension zero(1), dim_final(1);
            dim_final.fill(ntno_ijk);
            U_tno = U_tno->get_block({zero, U_tno->rowspi()}, {zero, dim_final});
            if (Q_t) U_tno = linalg::doublet(Q_t, U_tno, true, false);
            SharedMatrix X_tno_ijk = linalg::doublet(X_pao_ijk, U_tno);
            if (save_tnos && paos_ijk.size() * ntno_ijk + nvir_ijk <= tno_words)
                (*tno_cache)[ijk] = {X_tno_ijk, std::make_shared<Vector>(tno_occ)};
            X_tno[ijk] = X_tno_ijk;
            break;
        }
    }
    // Diagonalize the Fock matrix at the selected rank, also for cached triplets.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (!X_tno[ijk]) continue;
        auto paos_ijk = lmotriplet_to_paos[ijk];
        paos_ijk.resize(paos_ijk.size() - nsomo);
        auto [tno_canon, e_tno_ijk] = canonicalizer(X_tno[ijk], submatrix_rows_and_cols(*F_pao, paos_ijk, paos_ijk));
        X_tno[ijk] = linalg::doublet(X_tno[ijk], tno_canon);
        e_tno[ijk] = e_tno_ijk;
    }
}

void DLPNOCCSD_T::tno_transform(double t_cut_tno, bool use_tuple_cutoffs, OrbitalEigenpairs* tno_cache) {
    // Computes TNOs from converged LCCSD densities of triplets ij, jk, and ik

    timer_on("TNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    if (use_tuple_cutoffs && tno_cutoff_.size() != n_lmo_triplets) {
        throw PSIEXCEPTION("Triplet-specific TNO cutoffs were not initialized before the iterative (T) transform.");
    }

    std::vector<double> cutoffs;
    if (!use_tuple_cutoffs) cutoffs.assign(n_lmo_triplets, t_cut_tno);
    build_tnos(ijk_to_i_j_k_, lmotriplet_to_paos_, F_pao_, 0, memory_ / (20 * sizeof(double)),
               use_tuple_cutoffs ? tno_cutoff_ : cutoffs, tno_cache, X_tno_, e_tno_);
    n_tno_.resize(n_lmo_triplets);

    if (n_lmo_triplets == 0) {
        outfile->Printf("    Number of (Unique) Local MO triplets: 0\n\n");
        timer_off("TNO transform");
        return;
    }

    int tno_count_total = 0, tno_count_min = C_pao_->ncol(), tno_count_max = 0;
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        n_tno_[ijk] = X_tno_[ijk] ? X_tno_[ijk]->ncol() : 0;
        tno_count_total += n_tno_[ijk];
        tno_count_min = std::min(tno_count_min, n_tno_[ijk]);
        tno_count_max = std::max(tno_count_max, n_tno_[ijk]);
    }

    // (n + 3 choose 3) minus triples from the same orbital (iii)
    size_t n_total_possible = static_cast<size_t>(naocc + 2) * (naocc + 1) * naocc / 6 - naocc;

    outfile->Printf("  \n");
    outfile->Printf("    Number of (Unique) Local MO triplets: %d\n", n_lmo_triplets);
    outfile->Printf("    Max Number of Possible (Unique) LMO Triplets: %zu (Ratio: %.4f)\n", n_total_possible,
                    (double)n_lmo_triplets / n_total_possible);
    outfile->Printf("    Natural Orbitals per Local MO triplet:\n");
    outfile->Printf("      Avg: %3d NOs \n", tno_count_total / n_lmo_triplets);
    outfile->Printf("      Min: %3d NOs \n", tno_count_min);
    outfile->Printf("      Max: %3d NOs \n", tno_count_max);
    outfile->Printf("  \n");

    timer_off("TNO transform");
}

void DLPNOCCSD_T::estimate_triples_memory() {
    outfile->Printf("\n  ==> DLPNO-(T) Memory Requirements <== \n\n");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    size_t tno_total_memory = 0;
#pragma omp parallel for reduction(+ : tno_total_memory)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        tno_total_memory += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk];
    }

    // Depending on which intermediates are written to disk, the RAM usage varies
    double W3_memory = tno_total_memory;
    double V3_memory = tno_total_memory;
    double L3_memory = lambda_requested_ ? tno_total_memory : 0.0;
    double T3_memory = tno_total_memory;

    // Write W and V intermediates to disk (this is more efficient than writing amplitudes)
    write_intermediates_ = options_.get_bool("WRITE_TRIPLES_INTERMEDIATES");
    if (write_intermediates_) W3_memory = 0.0, V3_memory = 0.0, L3_memory = 0.0;

    // Write T3 amplitudes to disk (this should only be turned on as a last resort)
    write_amplitudes_ = options_.get_bool("WRITE_TRIPLES_AMPLITUDES");
    if (write_amplitudes_) T3_memory = 0.0;

    size_t total_memory = qij_memory_ + qia_memory_ + qab_memory_ + W3_memory + V3_memory + L3_memory + T3_memory;

    // 1 GB = 1000^3 = 10^9 Bytes
    const double DOUBLES_TO_GB = pow(10.0, -9) * sizeof(double);
    const double WORDS_TO_GB = pow(10.0, -9);

    outfile->Printf("    (q | i j) integrals    : %.3f [GB]\n", qij_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    (q | i a) integrals    : %.3f [GB]\n", qia_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    (q | a b) integrals    : %.3f [GB]\n", qab_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    W_{ijk}^{abc}          : %.3f [GB]\n", W3_memory * DOUBLES_TO_GB);
    outfile->Printf("    V_{ijk}^{abc}          : %.3f [GB]\n", V3_memory * DOUBLES_TO_GB);
    outfile->Printf("    L_{ijk}^{abc}          : %.3f [GB]\n", L3_memory * DOUBLES_TO_GB);
    outfile->Printf("    T_{ijk}^{abc}          : %.3f [GB]\n", T3_memory * DOUBLES_TO_GB);
    outfile->Printf("    Total Memory Required  : %.3f [GB]\n", total_memory * DOUBLES_TO_GB);
    outfile->Printf("    Total Memory Given     : %.3f [GB]\n\n", memory_ * WORDS_TO_GB);


    // Memory checks!!!
    bool memory_changed = false;

    if (toggle_memory_ && !write_intermediates_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for W and V intermediates...\n");

        total_memory -= (W3_memory + V3_memory + L3_memory);
        W3_memory = 0.0, V3_memory = 0.0, L3_memory = 0.0;
        write_intermediates_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GB]\n\n", total_memory * DOUBLES_TO_GB);
    }

    if (toggle_memory_ && !write_amplitudes_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for T3 amplitudes...\n");

        total_memory -= T3_memory;
        T3_memory = 0.0;
        write_amplitudes_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GB]\n\n", total_memory * DOUBLES_TO_GB);
    }

    // This will likely never be executed, barring a pathological case
    // (as the memory here is less than what is needed for CCSD)
    if (toggle_memory_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        throw PSIEXCEPTION("   Too little memory given for DLPNO-(T) Algorithm!");
    }

    if (memory_changed) {
        outfile->Printf("\n  ==> (Updated) DLPNO-(T) Memory Requirements <== \n\n");
        outfile->Printf("    (q | i j) integrals    : %.3f [GB]\n", qij_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    (q | i a) integrals    : %.3f [GB]\n", qia_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    (q | a b) integrals    : %.3f [GB]\n", qab_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    W_{ijk}^{abc}          : %.3f [GB]\n", W3_memory * DOUBLES_TO_GB);
        outfile->Printf("    V_{ijk}^{abc}          : %.3f [GB]\n", V3_memory * DOUBLES_TO_GB);
        outfile->Printf("    L_{ijk}^{abc}          : %.3f [GB]\n", L3_memory * DOUBLES_TO_GB);
        outfile->Printf("    T_{ijk}^{abc}          : %.3f [GB]\n", T3_memory * DOUBLES_TO_GB);
        outfile->Printf("    Total Memory Required  : %.3f [GB]\n", total_memory * DOUBLES_TO_GB);
        outfile->Printf("    Total Memory Given     : %.3f [GB]\n\n", memory_ * WORDS_TO_GB);

    }

    if (write_intermediates_) {
        if (lambda_requested_) {
            outfile->Printf("    Writing W_{ijk}^{abc}, V_{ijk}^{abc}, and L_{ijk}^{abc} to disk...\n\n");
        } else {
            outfile->Printf("    Writing W_{ijk}^{abc} and V_{ijk}^{abc} to disk...\n\n");
        }
    }

    if (write_amplitudes_) {
        outfile->Printf("    Writing T_{ijk}^{abc} to disk...\n\n");
    }

    if (!write_intermediates_ && !write_amplitudes_) {
        outfile->Printf("    Storing all X_{ijk}^{abc} quantities in RAM...\n\n");
    }
}

// The iterative energy uses stored moments. Higher-rank methods still need the DF blocks.
void DLPNOCCSD::release_df_integrals() {
    qij_.clear();
    qia_.clear();
    qab_.clear();
    riatom_to_pao_pairs_dense_.clear();
    full_metric_.reset();
}

// (Q|bc) is symmetric even when the other leg (Q|ia) uses the larger PAO space.
// Keep one triangle through the auxiliary contraction, with no multiplicity factor.
SharedMatrix DLPNOCCSD::tno_q_vv(const std::vector<int>& paos_ijk, const std::vector<int>& ribfs_ijk,
                                    const SharedMatrix& X_tno_ijk) {
    const int npao_ijk = X_tno_ijk->nrow(), ntno_ijk = X_tno_ijk->ncol();
    SharedMatrix q_vv = std::make_shared<Matrix>(ribfs_ijk.size(), ntno_ijk * (ntno_ijk + 1) / 2);
    SharedMatrix Q_uv = std::make_shared<Matrix>(npao_ijk, npao_ijk);
    for (int q_ijk = 0; q_ijk < ribfs_ijk.size(); ++q_ijk) {
        const auto& pao_pairs = riatom_to_pao_pairs_dense_[ribasis_->function_to_center(ribfs_ijk[q_ijk])];
        for (int u = 0; u < npao_ijk; ++u) {
            const auto& row = pao_pairs[paos_ijk[u]];
            for (int v = 0; v <= u; ++v) {
                const int uv = row[paos_ijk[v]];
                (*Q_uv)(u, v) = (*Q_uv)(v, u) = uv < 0 ? 0.0 : (*qab_[ribfs_ijk[q_ijk]])(uv, 0);
            }
        }
        // (Q_{ijk} | a_{ijk} b_{ijk}) = sum_{uv} X_{ua}^{ijk} (Q_{ijk}|uv) X_{vb}^{ijk}
        // Leading cost: naux_{ijk} * npao_{ijk}^{2} * ntno_{ijk}
        SharedMatrix Q_bc = linalg::triplet(X_tno_ijk, Q_uv, X_tno_ijk, true, false, false);
        for (int b = 0; b < ntno_ijk; ++b)
            std::copy_n(Q_bc->pointer()[b], b + 1, q_vv->pointer()[q_ijk] + b * (b + 1) / 2);
    }
    return q_vv;
}

SharedMatrix DLPNOCCSD::contract_vv(const SharedMatrix& q_ov, const SharedMatrix& q_vv, int ntno_ijk) {
    SharedMatrix K_ovvv_packed = linalg::doublet(q_ov, q_vv, true, false);
    SharedMatrix K_ovvv = std::make_shared<Matrix>(K_ovvv_packed->nrow(), ntno_ijk * ntno_ijk);
    for (int a = 0; a < K_ovvv_packed->nrow(); ++a) {
        int bc = 0;
        for (int b = 0; b < ntno_ijk; ++b)
            for (int c = 0; c <= b; ++c)
                (*K_ovvv)(a, b * ntno_ijk + c) = (*K_ovvv)(a, c * ntno_ijk + b) = (*K_ovvv_packed)(a, bc++);
    }
    return K_ovvv;
}

// Only the unexchanged (i alpha| leg of Jiang Eq. 109 needs the larger space.
// Rebuild the parent locally to avoid retaining an npao^2 matrix per triplet.
DLPNOCCSD::CoulombTNO DLPNOCCSD::prepare_coulomb_tno(
    const std::vector<int>& domain, const SharedMatrix& X_tno, const SharedMatrix& metric,
    const TripletMatrices& q_pao, const TripletMatrices& q_oo, const SharedMatrix& q_vv, bool ro) {
    CoulombTNO coulomb;
    const int nsomo = ro ? nalpha_ - nbeta_ : 0;
    const std::vector<int> external_paos(domain.begin(), domain.end() - nsomo);
    if (external_paos.empty()) return coulomb;

    SharedMatrix S_pao_ijk = submatrix_rows_and_cols(*S_pao_, external_paos, external_paos);
    SharedMatrix F_pao_ijk = submatrix_rows_and_cols(*(ro ? F_pao_a_ : F_pao_), external_paos, external_paos);
    if (ro) {
        F_pao_ijk->add(submatrix_rows_and_cols(*F_pao_b_, external_paos, external_paos));
        F_pao_ijk->scale(0.5);
    }
    auto [X_pao_ijk, e_pao_ijk] = orthocanonicalizer(S_pao_ijk, F_pao_ijk);
    const int npao_can_ijk = X_pao_ijk->ncol();
    if (npao_can_ijk + nsomo == X_tno->ncol()) return coulomb;

    // The trailing beta SOMOs occur unchanged on both sides of the difference.
    // Keep them on the two spectator axes, omit them on the expanded axis.
    if (nsomo) X_pao_ijk = linalg::vertcat({X_pao_ijk, std::make_shared<Matrix>(nsomo, npao_can_ijk)});
    coulomb.S_pao_tno =
        linalg::triplet(X_pao_ijk, submatrix_rows_and_cols(*S_pao_, domain, domain), X_tno, true, false, false);
    for (int a = X_tno->ncol() - nsomo; a < X_tno->ncol(); ++a) coulomb.S_pao_tno->zero_column(0, a);
    coulomb.X_pao = X_pao_ijk;
    coulomb.X_tno = X_tno;
    coulomb.q_vv = q_vv;
    coulomb.e_pao[0] = e_pao_ijk;
    if (ro) {
        for (int s = 0; s < 2; ++s) {
            SharedMatrix F_pao_spin = submatrix_rows_and_cols(*(s ? F_pao_b_ : F_pao_a_), domain, domain);
            SharedMatrix F_can_spin = linalg::triplet(X_pao_ijk, F_pao_spin, X_pao_ijk, true, false, false);
            coulomb.e_pao[s] = std::make_shared<Vector>(npao_can_ijk);
            for (int a = 0; a < npao_can_ijk; ++a) coulomb.e_pao[s]->set(a, F_can_spin->get(a, a));
        }
    }

    // Put the entire inverse metric on the expanded leg. Solve all three at once.
    for (int p = 0; p < 3; ++p) {
        coulomb.q_oo[p] = ro ? q_oo[p]->clone() : q_oo[p];
        coulomb.q_ov_metric[p] = linalg::doublet(q_pao[p], X_pao_ijk);
    }
    solve_metric(metric, {&coulomb.q_ov_metric[0], &coulomb.q_ov_metric[1], &coulomb.q_ov_metric[2]});
    return coulomb;
}

// T2 and K are ordered ij, jk, ki. Each cyclic term has only one large virtual index.
std::pair<double, double> DLPNOCCSD::CoulombTNO::energy(
    double focc, const TripletMatrices& T1, const TripletMatrices& T2, const TripletMatrices& K,
    const TripletMatrices& Fov, const std::array<SharedVector, 3>& eps, const std::array<int, 3>& spin,
    const std::array<int, 3>& nvir) const {
    const int npao_can = X_pao->ncol(), ntno = X_tno->ncol(), nlmo = q_oo[0]->ncol();
    double de_tno = 0.0, de_tno_l = 0.0;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;

        // Jiang Eq. 109 with a in the PAO space. Share the integrals between W(T2) and W(Lambda2).
        SharedMatrix K_ivvv = contract_vv(q_ov_metric[i], q_vv, ntno);
        K_ivvv->reshape(npao_can * ntno, ntno);
        SharedMatrix K_iajl = linalg::doublet(q_ov_metric[i], q_oo[j], true, false);
        SharedMatrix K_iakl = linalg::doublet(q_ov_metric[i], q_oo[k], true, false);
        SharedMatrix W_ijk, L_ijk;
        const int nmoments = lambda2[j] ? 2 : 1;
        for (int left = 0; left < nmoments; ++left) {
            const auto& T_jk = left ? lambda2[j] : T2[j];
            const auto& T_kl_list = left ? lambda_pl[k][spin[j]] : T_pl[k][spin[j]];
            const auto& T_jl_list = left ? lambda_pl[j][spin[k]] : T_pl[j][spin[k]];
            SharedMatrix& W = left ? L_ijk : W_ijk;
            W = linalg::doublet(K_ivvv, T_jk);
            SharedMatrix W_ikj = linalg::doublet(K_ivvv, T_jk, false, true);
            W->reshape(npao_can, ntno * ntno);
            for (int a = 0; a < npao_can; ++a)
                for (int b = 0; b < nvir[j]; ++b)
                    for (int c = 0; c < nvir[k]; ++c)
                        (*W)(a, b * ntno + c) += (*W_ikj)(a * ntno + c, b);
            W_ikj.reset();

            for (int l = 0; l < nlmo; ++l) {
                SharedMatrix T_kl = T_kl_list[l];
                SharedMatrix T_jl = T_jl_list[l];
                for (int a = 0; a < npao_can; ++a)
                    for (int b = 0; b < nvir[j]; ++b)
                        for (int c = 0; c < nvir[k]; ++c)
                            (*W)(a, b * ntno + c) -=
                                (*K_iajl)(a, l) * (*T_kl)(c, b) + (*K_iakl)(a, l) * (*T_jl)(b, c);
            }
        }
        K_ivvv.reset();

        SharedMatrix K_ij = linalg::doublet(q_ov_metric[i], q_ov[j], true, false);
        SharedMatrix K_ik = linalg::doublet(q_ov_metric[i], q_ov[k], true, false);
        SharedMatrix F_ia = linalg::doublet(Fov[i], X_pao);
        SharedMatrix F_jb = linalg::doublet(Fov[j], X_tno);
        SharedMatrix F_kc = linalg::doublet(Fov[k], X_tno);
        // Delta E_ijk = sum_{A b c} W_ijk^{Abc} V_ijk^{Abc} / D_ijk^{Abc}
        //             - sum_{a b c} W_ijk^{abc} V_ijk^{abc} / D_ijk^{abc}
        // A spans the canonical PAOs. a, b and c span the retained TNOs.
        // Project BOTH moments before dividing. S^T (W/D) is not (S^T W)/D_TNO.
        SharedMatrix W_tno = linalg::doublet(S_pao_tno, W_ijk, true, false);
        // Only the energy moment changes for (T)_L. Both contractions use the same right W/D.
        for (int left = nmoments - 1; left >= 0; --left) {
            SharedMatrix V_ijk = left ? std::move(L_ijk) : W_ijk->clone();
            const auto& singles = left ? lambda1 : T1;
            const auto& doubles = left ? lambda2 : T2;
            SharedMatrix T_i = linalg::doublet(S_pao_tno, singles[i]);
            SharedMatrix T_ij = linalg::doublet(S_pao_tno, doubles[i]);
            SharedMatrix T_ik = linalg::doublet(S_pao_tno, doubles[k], false, true);
            for (int a = 0; a < npao_can; ++a)
                for (int b = 0; b < nvir[j]; ++b)
                    for (int c = 0; c < nvir[k]; ++c)
                        (*V_ijk)(a, b * ntno + c) +=
                            (*K_ij)(a, b) * (*singles[k])(c, 0) + (*K_ik)(a, c) * (*singles[j])(b, 0) +
                            (*K[j])(b, c) * (*T_i)(a, 0) + (*F_ia)(0, a) * (*doubles[j])(b, c) +
                            (*F_jb)(0, b) * (*T_ik)(a, c) + (*F_kc)(0, c) * (*T_ij)(a, b);
            SharedMatrix V_tno = linalg::doublet(S_pao_tno, V_ijk, true, false);
            double e_pao_tno[2] = {};
            for (int retained = 0; retained < 2; ++retained) {
                const auto& W_abc = retained ? W_tno : W_ijk;
                const auto& V_abc = retained ? V_tno : V_ijk;
                const auto& e_a = retained ? eps[i] : e_pao[spin[i]];
                const int na = retained ? nvir[i] : npao_can;
                for (int a = 0; a < na; ++a)
                    for (int b = 0; b < nvir[j]; ++b)
                        for (int c = 0; c < nvir[k]; ++c) {
                            const double D_ijk_abc = focc - e_a->get(a) - eps[j]->get(b) - eps[k]->get(c);
                            if (std::fabs(D_ijk_abc) > 1.0e-14)
                                e_pao_tno[retained] +=
                                    (*W_abc)(a, b * ntno + c) * (*V_abc)(a, b * ntno + c) / D_ijk_abc;
                        }
            }
            (left ? de_tno_l : de_tno) += e_pao_tno[0] - e_pao_tno[1];
        }
    }
    return {de_tno, de_tno_l};
}

// Jiang Eq. 53. Fold the spin sum into the fixed energy moment once, leaving W
// untouched for the residual. Tied occupied indices follow triples_permuter.
static SharedMatrix spin_sum(const SharedMatrix& V_ijk, int i, int j, int k) {
    const int ntno_ijk = V_ijk->nrow();
    SharedMatrix V_ijk_spin = std::make_shared<Matrix>(V_ijk->name(), ntno_ijk, ntno_ijk * ntno_ijk);
    auto V = V_ijk->pointer();
    for (int a = 0; a < ntno_ijk; ++a) {
        for (int b = 0; b < ntno_ijk; ++b) {
            for (int c = 0; c < ntno_ijk; ++c) {
                const int ab = a * ntno_ijk + b, ba = b * ntno_ijk + a;
                const int ac = a * ntno_ijk + c, ca = c * ntno_ijk + a;
                const int bc = b * ntno_ijk + c, cb = c * ntno_ijk + b;
                double& V_abc = (*V_ijk_spin)(a, bc);
                if (i == j && j == k)
                    V_abc = 0.0;
                else if (i == j)
                    V_abc = 4 * V[a][bc] - 2 * (V[b][ca] + V[a][cb]);
                else if (j == k)
                    V_abc = 4 * V[a][bc] - 2 * (V[c][ab] + V[b][ac]);
                else
                    V_abc = 8 * V[a][bc] - 4 * (V[c][ba] + V[a][cb] + V[b][ac]) +
                            2 * (V[b][ca] + V[c][ab]);
            }
        }
    }
    return V_ijk_spin;
}

std::pair<double, double> DLPNOCCSD_T::compute_lccsd_t0(bool save_memory, bool correct_tno) {
    // The asymmetric correction contracts L with the same right-hand T3 as ordinary (T).
    timer_on("LCCSD(T0)");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T0 = 0.0, E_T_L0 = 0.0, de_tno = 0.0, de_tno_l = 0.0;

    if (save_memory) {
        W_iajbkc_.resize(n_lmo_triplets);
        V_iajbkc_.resize(n_lmo_triplets);
        T_iajbkc_.resize(n_lmo_triplets);
        if (lambda_requested_) L_iajbkc_.resize(n_lmo_triplets);
    }

    e_ijk_.clear();
    e_ijk_.resize(n_lmo_triplets, 0.0);
    e_ijk_right_.clear();
    e_ijk_right_.resize(n_lmo_triplets, 0.0);

    const auto time_start = std::chrono::steady_clock::now();
    auto time_lap = time_start;

    // Sort Triplets by the approximate number of operations (for maximal parallel efficiency)
    std::vector<std::pair<int, size_t>> ijk_cost_tuple(n_lmo_triplets);

#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const int npao_ijk = lmotriplet_to_paos_[ijk].size();
        const size_t naux_ijk = lmotriplet_to_ribfs_[ijk].size();

        // Cost of transforming q_vv from PAO to TNO basis
        size_t cost = naux_ijk * n_tno_[ijk] * npao_ijk * npao_ijk;
        cost += naux_ijk * n_tno_[ijk] * n_tno_[ijk] * npao_ijk;

        ijk_cost_tuple[ijk] = std::make_pair(ijk, cost);
    }

    std::ranges::sort(ijk_cost_tuple, std::greater<>{}, &std::pair<int, size_t>::second);

    auto J_mhalf_ijk = metric_cache(lmotriplet_to_ribfs_, false);
#pragma omp parallel for schedule(dynamic) reduction(+ : E_T0, E_T_L0, de_tno, de_tno_l)
    for (int ijk_idx = 0; ijk_idx < n_lmo_triplets; ++ijk_idx) {
        // Triplets assigned to threads dynamically, sorted in descending order of cost
        // This maximizes parallel efficiency
        const int ijk = ijk_cost_tuple[ijk_idx].first;

        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int ntno_ijk = n_tno_[ijk];

        if (ntno_ijk == 0) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        if (thread == 0) timer_on("LCCSD(T0): Setup Integrals");

        // => Step 1: Compute all necessary integrals

        // number of LMOs in the triplet domain
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        // number of PAOs in the triplet domain (before removing linear dependencies)
        const int npao_ijk = lmotriplet_to_paos_[ijk].size();
        // number of auxiliary functions in the triplet domain
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();

        /// => Build (i a_ijk | b_ijk d_jk) and (k c_ijk | j l) integrals <= ///

        auto q_iv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | i u_{ijk})
        auto q_jv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | j u_{ijk})
        auto q_kv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | k u_{ijk})

        auto q_io = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} i)
        auto q_jo = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} j)
        auto q_ko = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} k)

        SharedMatrix q_vv = tno_q_vv(lmotriplet_to_paos_[ijk], lmotriplet_to_ribfs_[ijk], X_tno_[ijk]);

        for (int q_ijk = 0; q_ijk < naux_ijk; q_ijk++) {
            const int q = lmotriplet_to_ribfs_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmotriplet_to_lmos_[ijk][l_ijk];
                (*q_io)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_jo)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_ko)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_lmos_ext_dense_[centerq][l]);
            }

            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                int u = lmotriplet_to_paos_[ijk][u_ijk];
                (*q_iv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_jv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_kv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_paos_ext_dense_[centerq][u]);
            }
        } // end q_ijk

        auto A_solve = submatrix_rows_and_cols(*full_metric_, lmotriplet_to_ribfs_[ijk], lmotriplet_to_ribfs_[ijk]);
        CoulombTNO coulomb;
        if (correct_tno)
            coulomb = prepare_coulomb_tno(lmotriplet_to_paos_[ijk], X_tno_[ijk], A_solve, {q_iv, q_jv, q_kv},
                                          {q_io, q_jo, q_ko}, q_vv, false);

        q_iv = linalg::doublet(q_iv, X_tno_[ijk]); // (Q_{ijk} | i u_{ijk}) -> (Q_{ijk} | i a_{ijk})
        q_jv = linalg::doublet(q_jv, X_tno_[ijk]); // (Q_{ijk} | j u_{ijk}) -> (Q_{ijk} | j a_{ijk})
        q_kv = linalg::doublet(q_kv, X_tno_[ijk]); // (Q_{ijk} | k u_{ijk}) -> (Q_{ijk} | k a_{ijk})

        if (coulomb.X_pao) coulomb.q_ov = {q_iv, q_jv, q_kv};
        SharedMatrix q_iv_metric = q_iv, q_jv_metric = q_jv, q_kv_metric = q_kv;
        solve_metric(A_solve, {&q_iv_metric, &q_jv_metric, &q_kv_metric});
        if (J_mhalf_ijk[ijk])
            A_solve = J_mhalf_ijk[ijk];
        else
            A_solve->power(-0.5, 1.0e-14);

        q_iv = linalg::doublet(A_solve, q_iv);
        q_jv = linalg::doublet(A_solve, q_jv);
        q_kv = linalg::doublet(A_solve, q_kv);
        q_io = linalg::doublet(A_solve, q_io);
        q_jo = linalg::doublet(A_solve, q_jo);
        q_ko = linalg::doublet(A_solve, q_ko);
        A_solve.reset();

        if (thread == 0) timer_off("LCCSD(T0): Setup Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Contract Integrals");

        // W integrals
        SharedMatrix K_ivvv = contract_vv(q_iv_metric, q_vv, ntno_ijk); // (i a_{ijk} | b_{ijk} d_{ijk})
        SharedMatrix K_jvvv = contract_vv(q_jv_metric, q_vv, ntno_ijk); // (j b_{ijk} | c_{ijk} d_{ijk})
        SharedMatrix K_kvvv = contract_vv(q_kv_metric, q_vv, ntno_ijk); // (k c_{ijk} | a_{ijk} d_{ijk})
        q_vv.reset();

        auto K_iojv = linalg::doublet(q_io, q_jv, true, false); // (i l_{ijk} | j b_{ijk})
        auto K_joiv = linalg::doublet(q_jo, q_iv, true, false); // (j l_{ijk} | i a_{ijk})
        auto K_kojv = linalg::doublet(q_ko, q_jv, true, false); // (k l_{ijk} | j b_{ijk})
        auto K_jokv = linalg::doublet(q_jo, q_kv, true, false); // (j l_{ijk} | k c_{ijk})
        auto K_iokv = linalg::doublet(q_io, q_kv, true, false); // (i l_{ijk} | k c_{ijk})
        auto K_koiv = linalg::doublet(q_ko, q_iv, true, false); // (k l_{ijk} | i a_{ijk})

        // V integrals
        auto K_jk = linalg::doublet(q_jv, q_kv, true, false); // (j b_{ijk} | k c_{ijk})
        auto K_ik = linalg::doublet(q_iv, q_kv, true, false); // (i a_{ijk} | k c_{ijk})
        auto K_ij = linalg::doublet(q_iv, q_jv, true, false); // (i a_{ijk} | j b_{ijk})

        // S integrals (semi-direct algorithm)
        std::vector<int> triples_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], lmo_to_paos_[k]));
        for (const int l : lmotriplet_to_lmos_[ijk]) {
            triples_ext_domain = merge_lists(triples_ext_domain, lmo_to_paos_[l]);
        }
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, triples_ext_domain, lmotriplet_to_paos_[ijk]);
        S_ijk = linalg::doublet(S_ijk, X_tno_[ijk], false, false);

        // => Step 1: Compute W_ijk (Jiang Eq. 109) <= //
        // W_{ijk}^{abc} = P_{ijk}^{abc}[(ia|bd)t_{kj}^{cd} - t_{il}^{ab}(jl|kc)]
        // P_{ijk}^{abc} is explicitly applied through the perms

        std::stringstream w_name;
        w_name << "W " << (ijk);
        auto W_ijk = std::make_shared<Matrix>(w_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
        W_ijk->zero();

        SharedMatrix L_ijk;
        if (lambda_requested_) {
            // L_ijk mirrors the W/V construction with converged Lambda1/2 in
            // place of the corresponding right-hand CCSD amplitudes.
            std::stringstream l_name;
            l_name << "L " << (ijk);
            L_ijk = std::make_shared<Matrix>(l_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
            L_ijk->zero();
        }

        std::vector<std::tuple<int, int, int>> perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                        std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                        std::make_tuple(k, i, j), std::make_tuple(k, j, i)};
        std::vector<SharedMatrix> Wperms(perms.size());
        if (coulomb.X_pao) {
            for (auto& block : coulomb.T_pl) block[0].reserve(nlmo_ijk);
        }
        std::vector<SharedMatrix> Lperms;
        if (lambda_requested_) Lperms.resize(perms.size());

        std::vector<SharedMatrix> K_ovvv_list = {K_ivvv, K_ivvv, K_jvvv, K_jvvv, K_kvvv, K_kvvv};
        std::vector<SharedMatrix> K_ooov_list = {K_jokv, K_kojv, K_iokv, K_koiv, K_iojv, K_joiv};

        if (thread == 0) timer_off("LCCSD(T0): Contract Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Form W");

        const int ntno2 = ntno_ijk * ntno_ijk;
        SharedMatrix T_il_ab = std::make_shared<Matrix>(nlmo_ijk, ntno2);
        SharedMatrix lambda_il_ab;
        if (lambda_requested_) lambda_il_ab = std::make_shared<Matrix>(nlmo_ijk, ntno2);
        for (int idx = 0; idx < perms.size(); ++idx) {
            const auto& [i, j, k] = perms[idx];
            // Repeated occupied labels give the same unpermuted moment.
            const int prev_perm = std::find(perms.begin(), perms.begin() + idx, perms[idx]) - perms.begin();
            if (prev_perm < idx) {
                Wperms[idx] = Wperms[prev_perm];
                if (lambda_requested_) Lperms[idx] = Lperms[prev_perm];
                if (coulomb.X_pao && idx % 2 == 0) {
                    coulomb.T_pl[idx / 2][0] = coulomb.T_pl[prev_perm / 2][0];
                    if (lambda_requested_) coulomb.lambda_pl[idx / 2][0] = coulomb.lambda_pl[prev_perm / 2][0];
                }
                continue;
            }

            int jk = i_j_to_ij_[j][k];
            int kj = ij_to_ji_[jk];

            // Compute overlap between TNOs of triplet ijk and PNOs of pair kj
            std::vector<int> kj_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[kj]);
            auto S_kj_ijk = linalg::doublet(X_pno_[kj], submatrix_rows(*S_ijk, kj_idx_list), true, false);
            // (c_{kj}, d_{kj}) -> (c_{ijk}, d_{ijk})
            auto T_kj = linalg::triplet(S_kj_ijk, T_iajb_[kj], S_kj_ijk, true, false, false);

            SharedMatrix lambda_kj;
            if (lambda_requested_) {
                // Project Lambda2 from its pair PNO space into the common TNO
                // space before forming this permutation of the left moment.
                lambda_kj = linalg::triplet(S_kj_ijk, lambda_iajb_[kj], S_kj_ijk, true, false, false);
            }

            // Jiang Eq. 109a
            // W_{ijk}^{abc} += (ia|bd)t_{kj}^{cd}
            // Left analogue of Jiang Eq. 109a
            // L_{ijk}^{abc} += (ia|bd)lambda_{kj}^{cd}
            // (i a | b d) stored as (a, b * d) -> (a * b, d) for both T2 and Lambda2.
            // (a * b, d) (c, d) -> (a * b, c)
            SharedMatrix K_ovvv = K_ovvv_list[idx];
            K_ovvv->reshape(ntno_ijk * ntno_ijk, ntno_ijk);
            Wperms[idx] = linalg::doublet(K_ovvv, T_kj, false, true);
            if (lambda_requested_) Lperms[idx] = linalg::doublet(K_ovvv, lambda_kj, false, true);
            K_ovvv->reshape(ntno_ijk, ntno2);

            // Jiang Eq. 109b
            // W_{ijk}^{abc} -= t_{il}^{ab}(jl|kc)
            // Left analogue of Jiang Eq. 109b
            // L_{ijk}^{abc} -= lambda_{il}^{ab}(jl|kc)
            // (a_{il}, b_{il}) -> (a_{ijk}, b_{ijk})
            // Consecutive permutations share the projected (l, a * b) rows.
            if (idx % 2 == 0) {
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    int il = i_j_to_ij_[i][lmotriplet_to_lmos_[ijk][l_ijk]];
                    auto il_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[il]);
                    SharedMatrix S_il_ijk =
                        linalg::doublet(X_pno_[il], submatrix_rows(*S_ijk, il_idx_list), true, false);
                    SharedMatrix T_il = linalg::triplet(S_il_ijk, T_iajb_[il], S_il_ijk, true, false, false);
                    std::copy_n(T_il->get_pointer(), ntno2, T_il_ab->pointer()[l_ijk]);
                    if (coulomb.X_pao) coulomb.T_pl[idx / 2][0].push_back(T_il);
                    if (lambda_requested_) {
                        SharedMatrix lambda_il =
                            linalg::triplet(S_il_ijk, lambda_iajb_[il], S_il_ijk, true, false, false);
                        std::copy_n(lambda_il->get_pointer(), ntno2, lambda_il_ab->pointer()[l_ijk]);
                        if (coulomb.X_pao) coulomb.lambda_pl[idx / 2][0].push_back(lambda_il);
                    }
                }
            }
            // Sum the outer products (a, b) * (c) -> (a, b * c) over l in one contraction.
            // (l, a * b)^T (l, c) -> (a * b, c) -> (a, b * c)
            // Accumulate directly into W and L to avoid another ntno_ijk^3 work array.
            Wperms[idx]->gemm(true, false, -1.0, T_il_ab, K_ooov_list[idx], 1.0);
            Wperms[idx]->reshape(ntno_ijk, ntno2);
            if (lambda_requested_) {
                Lperms[idx]->gemm(true, false, -1.0, lambda_il_ab, K_ooov_list[idx], 1.0);
                Lperms[idx]->reshape(ntno_ijk, ntno2);
            }
        }

        // Apply P_{ijk}^{abc} to both the right numerator W and, when present,
        // the left moment L.
        // Reminder: P_{ijk}^{abc}X_{ijk}^{abc} =>
        // X_{ijk}^{abc} + X_{ikj}^{acb} + X_{jik}^{bac} + X_{jki}^{bca} + X_{kij}^{cab} + X_{kji}^{cba}
        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    (*W_ijk)(a_ijk, b_ijk *ntno_ijk + c_ijk) =
                        (*Wperms[0])(a_ijk, b_ijk * ntno_ijk + c_ijk) + (*Wperms[1])(a_ijk, c_ijk * ntno_ijk + b_ijk) +
                        (*Wperms[2])(b_ijk, a_ijk * ntno_ijk + c_ijk) + (*Wperms[3])(b_ijk, c_ijk * ntno_ijk + a_ijk) +
                        (*Wperms[4])(c_ijk, a_ijk * ntno_ijk + b_ijk) + (*Wperms[5])(c_ijk, b_ijk * ntno_ijk + a_ijk);

                    if (lambda_requested_) {
                        (*L_ijk)(a_ijk, b_ijk *ntno_ijk + c_ijk) =
                            (*Lperms[0])(a_ijk, b_ijk * ntno_ijk + c_ijk) + (*Lperms[1])(a_ijk, c_ijk * ntno_ijk + b_ijk) +
                            (*Lperms[2])(b_ijk, a_ijk * ntno_ijk + c_ijk) + (*Lperms[3])(b_ijk, c_ijk * ntno_ijk + a_ijk) +
                            (*Lperms[4])(c_ijk, a_ijk * ntno_ijk + b_ijk) + (*Lperms[5])(c_ijk, b_ijk * ntno_ijk + a_ijk);
                    }
                }
            }
        }

        if (thread == 0) timer_off("LCCSD(T0): Form W");

        if (thread == 0) timer_on("LCCSD(T0): Form V");

        // => Step 2: Compute V_ijk (Jiang Eq. 110) <= //
        // V_{ijk}^{abc} = W_{ijk}^{abc} + T_{i}^{a}(jb|kc) + T_{j}^{b}(ia|kc) + T_{k}^{c}(ia|jb)

        auto V_ijk = W_ijk->clone();
        std::stringstream v_name;
        v_name << "V " << (ijk);
        V_ijk->set_name(v_name.str());

        // Compute overlap between TNOs of triplet ijk and PNOs of pair ii, jj, and kk
        int ii = i_j_to_ij_[i][i];
        std::vector<int> ii_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[ii]);
        auto S_ii_ijk = linalg::doublet(X_pno_[ii], submatrix_rows(*S_ijk, ii_idx_list), true, false);

        int jj = i_j_to_ij_[j][j];
        std::vector<int> jj_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[jj]);
        auto S_jj_ijk = linalg::doublet(X_pno_[jj], submatrix_rows(*S_ijk, jj_idx_list), true, false);

        int kk = i_j_to_ij_[k][k];
        std::vector<int> kk_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[kk]);
        auto S_kk_ijk = linalg::doublet(X_pno_[kk], submatrix_rows(*S_ijk, kk_idx_list), true, false);

        // Transform singles amplitude to TNO space
        auto T_i = linalg::doublet(S_ii_ijk, T_ia_[i], true, false); // (i, a_{ii}) -> (i, a_{ijk})
        auto T_j = linalg::doublet(S_jj_ijk, T_ia_[j], true, false); // (j, b_{ii}) -> (j, b_{ijk})
        auto T_k = linalg::doublet(S_kk_ijk, T_ia_[k], true, false); // (k, c_{ii}) -> (k, c_{ijk})

        SharedMatrix lambda_i, lambda_j, lambda_k;
        if (lambda_requested_) {
            // Lambda1 projections supply the left counterparts of the T1
            // terms in the V moment.
            lambda_i = linalg::doublet(S_ii_ijk, lambda_ia_[i], true, false); // (i, a_{ii}) -> (i, a_{ijk})
            lambda_j = linalg::doublet(S_jj_ijk, lambda_ia_[j], true, false); // (j, b_{ii}) -> (j, b_{ijk})
            lambda_k = linalg::doublet(S_kk_ijk, lambda_ia_[k], true, false); // (k, c_{ii}) -> (k, c_{ijk})
        }

        // Compute Fia couplings (in case non-HF or Brueckner orbitals are used)
        auto Fia = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>(1, i), lmotriplet_to_paos_[ijk]);
        Fia = linalg::doublet(Fia, X_tno_[ijk])->transpose();
        auto Fjb = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>(1, j), lmotriplet_to_paos_[ijk]);
        Fjb = linalg::doublet(Fjb, X_tno_[ijk])->transpose();
        auto Fkc = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>(1, k), lmotriplet_to_paos_[ijk]);
        Fkc = linalg::doublet(Fkc, X_tno_[ijk])->transpose();

        // TODO: Compute projected doubles amplitudes
        std::vector<int> ij_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[ij]);
        auto S_ij_ijk = linalg::doublet(X_pno_[ij], submatrix_rows(*S_ijk, ij_idx_list), true, false);
        auto T_ij = linalg::triplet(S_ij_ijk, T_iajb_[ij], S_ij_ijk, true, false, false);

        std::vector<int> jk_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[jk]);
        auto S_jk_ijk = linalg::doublet(X_pno_[jk], submatrix_rows(*S_ijk, jk_idx_list), true, false);
        auto T_jk = linalg::triplet(S_jk_ijk, T_iajb_[jk], S_jk_ijk, true, false, false);

        std::vector<int> ik_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[ik]);
        auto S_ik_ijk = linalg::doublet(X_pno_[ik], submatrix_rows(*S_ijk, ik_idx_list), true, false);
        auto T_ik = linalg::triplet(S_ik_ijk, T_iajb_[ik], S_ik_ijk, true, false, false);

        SharedMatrix lambda_ij, lambda_jk, lambda_ik;
        if (lambda_requested_) {
            // The occupied-virtual Fock couplings multiply Lambda2 in the left
            // moment, just as they multiply T2 in the ordinary V moment.
            lambda_ij = linalg::triplet(S_ij_ijk, lambda_iajb_[ij], S_ij_ijk, true, false, false);
            lambda_jk = linalg::triplet(S_jk_ijk, lambda_iajb_[jk], S_jk_ijk, true, false, false);
            lambda_ik = linalg::triplet(S_ik_ijk, lambda_iajb_[ik], S_ik_ijk, true, false, false);
        }

        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    // Now including the Fock terms
                    (*V_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) += (*T_i)(a_ijk, 0) * (*K_jk)(b_ijk, c_ijk) +
                        (*T_j)(b_ijk, 0) * (*K_ik)(a_ijk, c_ijk) + (*T_k)(c_ijk, 0) * (*K_ij)(a_ijk, b_ijk) +
                        (*Fia)(a_ijk, 0) * (*T_jk)(b_ijk, c_ijk) + (*Fjb)(b_ijk, 0) * (*T_ik)(a_ijk, c_ijk) + (*Fkc)(c_ijk, 0) * (*T_ij)(a_ijk, b_ijk);

                    if (lambda_requested_) {
                        // Complete the asymmetric left triples moment with its
                        // Lambda1-integral and F_ov-Lambda2 contributions.
                        (*L_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) += (*lambda_i)(a_ijk, 0) * (*K_jk)(b_ijk, c_ijk) +
                            (*lambda_j)(b_ijk, 0) * (*K_ik)(a_ijk, c_ijk) + (*lambda_k)(c_ijk, 0) * (*K_ij)(a_ijk, b_ijk) +
                            (*Fia)(a_ijk, 0) * (*lambda_jk)(b_ijk, c_ijk) + (*Fjb)(b_ijk, 0) * (*lambda_ik)(a_ijk, c_ijk)
                            + (*Fkc)(c_ijk, 0) * (*lambda_ij)(a_ijk, b_ijk);
                    }
                } // end c_ijk
            } // end b_ijk
        } // end a_ijk

        if (thread == 0) timer_off("LCCSD(T0): Form V");

        // Step 3: Compute T0 energy through amplitudes (Jiang Eq. 53)

        // T_{ijk}^{abc} = W_{ijk}^{abc} (\eps_{ijk}^{abc})^{-1}
        // (initial semicanonical T3 amplitudes)
        auto T_ijk = W_ijk->clone();
        std::stringstream t_name;
        t_name << "T " << (ijk);
        T_ijk->set_name(t_name.str());

        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    (*T_ijk)(a_ijk, b_ijk *ntno_ijk + c_ijk) =
                        -(*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) /
                        (e_tno_[ijk]->get(a_ijk) + e_tno_[ijk]->get(b_ijk) + e_tno_[ijk]->get(c_ijk) - (*F_lmo_)(i, i) -
                         (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                }
            }
        }

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        if (coulomb.X_pao) {
            const auto& domain = lmotriplet_to_paos_[ijk];
            TripletMatrices Fov;
            const int occ[] = {i, j, k};
            for (int p = 0; p < 3; ++p) Fov[p] = submatrix_rows_and_cols(*F_lmo_pao_, {occ[p]}, domain);
            const auto& e = e_tno_[ijk];
            const double focc = F_lmo_->get(i, i) + F_lmo_->get(j, j) + F_lmo_->get(k, k);
            if (lambda_requested_) {
                coulomb.lambda1 = {lambda_i, lambda_j, lambda_k};
                coulomb.lambda2 = {lambda_ij, lambda_jk, lambda_ik->transpose()};
            }
            const auto [de_tno_ijk, de_tno_l_ijk] = coulomb.energy(
                focc, {T_i, T_j, T_k}, {T_ij, T_jk, T_ik->transpose()}, {K_ij, K_jk, K_ik->transpose()},
                Fov, {e, e, e}, {0, 0, 0}, {ntno_ijk, ntno_ijk, ntno_ijk});
            de_tno += 8.0 * prefactor * de_tno_ijk;
            de_tno_l += 8.0 * prefactor * de_tno_l_ijk;
        }

        // Jiang Eq. 53
        // E_{(T)} = prefactor * T_{ijk}^{abc} * (8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
        //                                       - 4 V_{ijk}^{cba} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab})
        V_ijk = spin_sum(V_ijk, i, j, k);
        const double e_t0_ijk = prefactor * V_ijk->vector_dot(T_ijk);
        E_T0 += e_t0_ijk;
        e_ijk_right_[ijk] = e_t0_ijk;

        if (lambda_requested_) {
            // Asymmetric triples contraction of Toth et al.
            // E_(T)_L(ijk) = p_ijk <T_ijk, 8 L_ijk - 4 L_kji - 4 L_ikj
            //                                  - 4 L_jik + 2 L_jki + 2 L_kij>.
            L_ijk = spin_sum(L_ijk, i, j, k);
            e_ijk_[ijk] = prefactor * L_ijk->vector_dot(T_ijk);
            E_T_L0 += e_ijk_[ijk];
        } else {
            e_ijk_[ijk] = e_t0_ijk;
        }

        // Step 4: Save Matrices (if doing full (T))

        if (save_memory && !write_intermediates_) {
            W_iajbkc_[ijk] = W_ijk;
            V_iajbkc_[ijk] = V_ijk;
            if (lambda_requested_) L_iajbkc_[ijk] = L_ijk;
        } else if (save_memory && write_intermediates_) {
#pragma omp critical
            W_ijk->save(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
#pragma omp critical
            V_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            if (lambda_requested_) {
#pragma omp critical
                L_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            }
        }

        if (save_memory && !write_amplitudes_) {
            T_iajbkc_[ijk] = T_ijk;
        } else if (save_memory && write_amplitudes_) {
#pragma omp critical
            T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
        }

        if (thread == 0) {
            const auto time_curr = std::chrono::steady_clock::now();
            const double time_elapsed = std::chrono::duration<double>(time_curr - time_lap).count();
            if (time_elapsed > 60.0) {
                outfile->Printf("  Time Elapsed from last checkpoint %6.2f (s), Progress %2d %%, Amplitudes for (%6d / %6d) Triplets Computed\n", time_elapsed,
                                    (100 * ijk_idx) / n_lmo_triplets, ijk_idx, n_lmo_triplets);
                time_lap = time_curr;
            }
        }
    }

    timer_off("LCCSD(T0)");

    const double time_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
    outfile->Printf(
        "    (Relevant) Semicanonical LCCSD(T0) Computation Complete!!! Time Elapsed: %.2f seconds\n\n",
        time_elapsed);

    if (correct_tno) {
        de_tno_ = de_tno;
        de_tno_l_ = de_tno_l;
    }
    return std::make_pair(E_T0, E_T_L0);
}

double DLPNOCCSD_T::compute_t_iteration_energy() {
    // Jiang Eq. 53. V_ijk already contains the spin sum.
    // E_{(T)} = prefactor * T_{ijk}^{abc} * (8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
    //                                       - 4 V_{ijk}^{cba} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab})
    timer_on("Compute (T) Energy");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T = 0.0;

#pragma omp parallel for schedule(dynamic) reduction(+ : E_T)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];
        if (ntno_ijk == 0) continue;

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        SharedMatrix V_ijk;
        SharedMatrix T_ijk;

        // Grab V3 and T3 as needed
        if (write_intermediates_) {
            std::stringstream v_name;
            v_name << "V " << (ijk);
            V_ijk = std::make_shared<Matrix>(v_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            V_ijk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
        } else {
            V_ijk = V_iajbkc_[ijk];
        }

        if (write_amplitudes_) {
            std::stringstream t_name;
            t_name << "T " << (ijk);
            T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
        } else {
            T_ijk = T_iajbkc_[ijk];
        }

        const double e_triplet = prefactor * V_ijk->vector_dot(T_ijk);
        e_ijk_[ijk] = e_triplet;
        E_T += e_triplet;
    }

    timer_off("Compute (T) Energy");

    return E_T;
}

double DLPNOCCSD_T::compute_t_l_iteration_energy() {
    // Iterative asymmetric-triples energy of Toth et al. The spin-adapted
    // permutation functional is identical to the ordinary Jiang Eq. 53
    // contraction, but the right energy moment V is replaced by the left
    // Lambda-dependent moment L:
    // E_(T)_L = sum_ijk p_ijk <T_ijk, 8 L_ijk - 4 L_kji - 4 L_ikj
    //                                      - 4 L_jik + 2 L_jki + 2 L_kij>.

    timer_on("Compute (T)_L Energy");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T_L = 0.0;

#pragma omp parallel for schedule(dynamic) reduction(+ : E_T_L)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];
        if (ntno_ijk == 0) continue;

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        SharedMatrix L_ijk;
        SharedMatrix T_ijk;

        // Grab L3 and T3 as needed
        if (write_intermediates_) {
            std::stringstream l_name;
            l_name << "L " << (ijk);
            L_ijk = std::make_shared<Matrix>(l_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            L_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        } else {
            L_ijk = L_iajbkc_[ijk];
        }

        if (write_amplitudes_) {
            std::stringstream t_name;
            t_name << "T " << (ijk);
            T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        } else {
            T_ijk = T_iajbkc_[ijk];
        }

        e_ijk_[ijk] = prefactor * L_ijk->vector_dot(T_ijk);
        E_T_L += e_ijk_[ijk];
    }

    timer_off("Compute (T)_L Energy");

    return E_T_L;
}

SharedMatrix DLPNOCCSD_T::triples_permuter(const SharedMatrix &X, int i, int j, int k, bool reverse) {
    /* A helper function that permutes the indices of a triples amplitude based on ordering i, j, k.
        This is helpful for getting the true permutation of the virtual indices for triples that are
        not in i <= j <= k ordering */

    if (i <= j && j <= k) return X->clone();
    auto Xperm = std::make_shared<Matrix>(X->name(), X->nrow(), X->ncol());
    int ntno_ijk = X->nrow();

    int perm_idx;
    if (i <= k && k <= j && i <= j) {
        perm_idx = 1;
    } else if (j <= i && i <= k && j <= k) {
        perm_idx = 2;
    } else if (j <= k && k <= i && j <= i) {
        perm_idx = 3;
    } else if (k <= i && i <= j && k <= j) {
        perm_idx = 4;
    } else {
        perm_idx = 5;
    }

    for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
        for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
            for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                if (perm_idx == 1)
                    (*Xperm)(a_ijk, b_ijk * ntno_ijk + c_ijk) = (*X)(a_ijk, c_ijk * ntno_ijk + b_ijk);
                else if (perm_idx == 2)
                    (*Xperm)(a_ijk, b_ijk * ntno_ijk + c_ijk) = (*X)(b_ijk, a_ijk * ntno_ijk + c_ijk);
                else if ((perm_idx == 3 && !reverse) || (perm_idx == 4 && reverse))
                    (*Xperm)(a_ijk, b_ijk * ntno_ijk + c_ijk) = (*X)(b_ijk, c_ijk * ntno_ijk + a_ijk);
                else if ((perm_idx == 4 && !reverse) || (perm_idx == 3 && reverse))
                    (*Xperm)(a_ijk, b_ijk * ntno_ijk + c_ijk) = (*X)(c_ijk, a_ijk * ntno_ijk + b_ijk);
                else
                    (*Xperm)(a_ijk, b_ijk * ntno_ijk + c_ijk) = (*X)(c_ijk, b_ijk * ntno_ijk + a_ijk);
            }
        }
    }

    return Xperm;
}

std::pair<double, double> DLPNOCCSD_T::lccsd_t_iterations() {
    timer_on("LCCSD(T) Iterations");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    if (n_lmo_triplets == 0) {
        timer_off("LCCSD(T) Iterations");
        return std::make_pair(0.0, 0.0);
    }

    outfile->Printf("\n  ==> Local CCSD(T) <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    if (lambda_requested_) {
        outfile->Printf("                         Corr. Energy    Lambda   Delta E     Max R     Time (s)\n");
    } else {
        outfile->Printf("                         Corr. Energy   Delta E     Max R     Time (s)\n");
    }

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_t = 0.0, e_t_lambda = 0.0, e_prev = 0.0;
    bool e_converged = false, r_converged = false;

    const double F_CUT = options_.get_double("F_CUT_T");
    const double T_CUT_ITER = options_.get_double("T_CUT_ITER");

    std::vector<double> e_ijk_old(n_lmo_triplets, 0.0);

    // Sort Triplets by the approximate number of operations (for maximal parallel efficiency)
    SparseMap neighbors(n_lmo_triplets);
    std::vector<std::pair<int, size_t>> ijk_cost_tuple(n_lmo_triplets);

#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        size_t cost = 0;

        // A replacement must complete at least one of the three pairs.
        neighbors[ijk] = merge_lists(lmopair_to_lmos_[i_j_to_ij_[i][j]],
                                    merge_lists(lmopair_to_lmos_[i_j_to_ij_[i][k]],
                                                lmopair_to_lmos_[i_j_to_ij_[j][k]]));
        // Compute the cost of the TNO projections per triple
        for (const int l : neighbors[ijk]) {
            const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
            const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
            const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));

            if (l != k && ijl != -1 && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijl];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijl] * n_tno_[ijl];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijl] * n_tno_[ijl] * n_tno_[ijl];
            }

            if (l != j && ilk != -1 && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ilk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ilk] * n_tno_[ilk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ilk] * n_tno_[ilk] * n_tno_[ilk];
            }

            if (l != i && ljk != -1 && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ljk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ljk] * n_tno_[ljk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ljk] * n_tno_[ljk] * n_tno_[ljk];
            }
        }

        ijk_cost_tuple[ijk] = std::make_pair(ijk, cost);
    }

    std::ranges::sort(ijk_cost_tuple, std::greater<>{}, &std::pair<int, size_t>::second);

    // Jiang Eq. 111 couples triplets differing in just one occupied index.
    // Replacing k by l != k changes (i + j + k) mod naocc, even after permutation.
    // Thus all triplets of one color can update T3 in place (Eq. 112).
    SparseMap triplets_by_color(naocc);
    for (const auto& [ijk, cost] : ijk_cost_tuple) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        triplets_by_color[(i + j + k) % naocc].push_back(ijk);
    }

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO triplet, for assessing convergence
        std::vector<double> R_iajbkc_rms(n_lmo_triplets, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

#pragma omp parallel
        {
            for (const auto& triplets : triplets_by_color) {
                // Triplets assigned to threads dynamically, sorted in descending order of cost.
                // The implicit barrier completes all writes before the next color reads T3.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(triplets.size()); ++rank) {
                    const int ijk = triplets[rank];
                    const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

                    const int ntno_ijk = n_tno_[ijk];

                    if (std::fabs(e_ijk_[ijk] - e_ijk_old[ijk]) < std::fabs(e_ijk_old[ijk] * T_CUT_ITER)) continue;

                    // S integrals
                    std::vector<int> triplet_ext_domain;
                    for (const int l : neighbors[ijk]) {
                        const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
                        const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
                        const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));

                        if (l != k && ijl != -1 && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {
                            triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ijl]);
                        }

                        if (l != j && ilk != -1 && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {
                            triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ilk]);
                        }

                        if (l != i && ljk != -1 && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {
                            triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ljk]);

                        }
                    }

                    // Overlap integrals are formed using semi-direct algorithm
                    auto S_ijk = submatrix_rows_and_cols(*S_pao_, triplet_ext_domain, lmotriplet_to_paos_[ijk]);
                    S_ijk = linalg::doublet(S_ijk, X_tno_[ijk], false, false);

                    auto R_ijk = std::make_shared<Matrix>("R_ijk", ntno_ijk, ntno_ijk * ntno_ijk);

                    SharedMatrix W_ijk;
                    SharedMatrix T_ijk;

                    // Grab W3 and T3 as needed
                    if (write_intermediates_) {
                        std::stringstream w_name;
                        w_name << "W " << (ijk);
                        W_ijk = std::make_shared<Matrix>(w_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
                        W_ijk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                    } else {
                        W_ijk = W_iajbkc_[ijk];
                    }

                    if (write_amplitudes_) {
                        std::stringstream t_name;
                        t_name << "T " << (ijk);
                        T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
                        T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                    } else {
                        T_ijk = T_iajbkc_[ijk];
                    }

                    // => Jiang Eq. 111 <= //
                    // R_{ijk}^{abc} = W_{ijk}^{abc} + (typo in original work, plus, not minus)
                    // T_{ijk}^{abc} (e_{a} + e_{b} + e_{c} - f_{ii} - f_{jj} - f_{kk})
                    // - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
                    R_ijk->copy(W_ijk);

                    for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                        for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                            for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                                (*R_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) += (*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) *
                                    ((*e_tno_[ijk])(a_ijk) + (*e_tno_[ijk])(b_ijk) + (*e_tno_[ijk])(c_ijk)
                                        - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                            }
                        }
                    }

                    // This inner loop performs the operation
                    // R_{ijk}^{abc} += - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
                    for (const int l : neighbors[ijk]) {
                        const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
                        if (l != k && ijl != -1 && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {

                            // S(a_{ijk}, a_{ijl})
                            std::vector<int> ijl_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ijl]);
                            auto S_ijk_ijl = linalg::doublet(submatrix_rows(*S_ijk, ijl_idx_list), X_tno_[ijl], true, false);

                            SharedMatrix T_ijl;
                            if (write_amplitudes_) {
                                std::stringstream t_name;
                                t_name << "T " << (ijl);
                                T_ijl = std::make_shared<Matrix>(t_name.str(), n_tno_[ijl], n_tno_[ijl] * n_tno_[ijl]);
#pragma omp critical
                                T_ijl->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                            } else {
                                T_ijl = T_iajbkc_[ijl];
                            }

                            // (a_{ijl}, b_{ijl}, c_{ijl}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                            auto T_temp1 =
                                matmul_3d(triples_permuter(T_ijl, i, j, l), S_ijk_ijl, n_tno_[ijl], n_tno_[ijk]);
                            C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, k), &(*T_temp1)(0, 0), 1,
                                    &(*R_ijk)(0, 0), 1);
                        }

                        const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
                        if (l != j && ilk != -1 && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {

                            // S(a_{ijk}, a_{ilk})
                            std::vector<int> ilk_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ilk]);
                            auto S_ijk_ilk = linalg::doublet(submatrix_rows(*S_ijk, ilk_idx_list), X_tno_[ilk], true, false);

                            SharedMatrix T_ilk;
                            if (write_amplitudes_) {
                                std::stringstream t_name;
                                t_name << "T " << (ilk);
                                T_ilk = std::make_shared<Matrix>(t_name.str(), n_tno_[ilk], n_tno_[ilk] * n_tno_[ilk]);
#pragma omp critical
                                T_ilk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                            } else {
                                T_ilk = T_iajbkc_[ilk];
                            }

                            // (a_{ilk}, b_{ilk}, c_{ilk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                            auto T_temp1 =
                                matmul_3d(triples_permuter(T_ilk, i, l, k), S_ijk_ilk, n_tno_[ilk], n_tno_[ijk]);
                            C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, j), &(*T_temp1)(0, 0), 1,
                                    &(*R_ijk)(0, 0), 1);
                        }

                        const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));
                        if (l != i && ljk != -1 && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {

                            // S(a_{ijk}, a_{ljk})
                            std::vector<int> ljk_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ljk]);
                            auto S_ijk_ljk = linalg::doublet(submatrix_rows(*S_ijk, ljk_idx_list), X_tno_[ljk], true, false);

                            SharedMatrix T_ljk;
                            if (write_amplitudes_) {
                                std::stringstream t_name;
                                t_name << "T " << (ljk);
                                T_ljk = std::make_shared<Matrix>(t_name.str(), n_tno_[ljk], n_tno_[ljk] * n_tno_[ljk]);
#pragma omp critical
                                T_ljk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                            } else {
                                T_ljk = T_iajbkc_[ljk];
                            }

                            // (a_{ljk}, b_{ljk}, c_{ljk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                            auto T_temp1 =
                                matmul_3d(triples_permuter(T_ljk, l, j, k), S_ijk_ljk, n_tno_[ljk], n_tno_[ijk]);
                            C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, i), &(*T_temp1)(0, 0), 1,
                                    &(*R_ijk)(0, 0), 1);
                        }
                    }

                    // => Update T3 Amplitudes (Jiang Eq. 112) <= //
                    for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                        for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                            for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                                (*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) -= (*R_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) /
                                    ((*e_tno_[ijk])(a_ijk) + (*e_tno_[ijk])(b_ijk) + (*e_tno_[ijk])(c_ijk)
                                        - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                            }
                        }
                    }

                    if (write_amplitudes_) {
#pragma omp critical
                        T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
                    }

                    R_iajbkc_rms[ijk] = R_ijk->rms();
                }
            }
        }

        // evaluate convergence
        e_prev = e_curr;
        e_ijk_old = e_ijk_;
        // Compute LCCSD(T) energy
        e_t = compute_t_iteration_energy();
        if (lambda_requested_) e_t_lambda = compute_t_l_iteration_energy();
        e_curr = lambda_requested_ ? e_t_lambda : e_t;

        double r_curr = *max_element(R_iajbkc_rms.begin(), R_iajbkc_rms.end());

        r_converged = fabs(r_curr) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        if (lambda_requested_) {
            outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %16.12f %10.3e %10.3e %8.2f\n", iteration, e_t,
                            e_t_lambda, e_curr - e_prev, r_curr, iter_elapsed);
        } else {
            outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8.2f\n", iteration, e_t,
                            e_curr - e_prev, r_curr, iter_elapsed);
        }

        iteration++;

        if (iteration > max_iteration + 1) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    timer_off("LCCSD(T) Iterations");

    return std::make_pair(e_t, e_t_lambda);
}

void DLPNOCCSD_T::compute_triples_correction(DLPNOCCSDPhase phase) {
    require_converged_brueckner_reference(3, "CCSD(T)");
    timer_on("DLPNO-CCSD(T)");

    if (lambda_requested_ && !lambda_solved_) {
        throw PSIEXCEPTION("DLPNO-CCSD(T)_L requires converged Lambda amplitudes.");
    }

    const bool bccd_result = brueckner_orbs_ && phase == DLPNOCCSDPhase::FinalBrueckner;
    const std::string reference_method = bccd_result ? "BCCD" : "CCSD";
    const std::string right_method = reference_method + "(T)";
    const std::string left_method = "A-" + reference_method + "(T)";

    print_header(phase);

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    // Convert the solver's spin-adapted Lambda convention to the amplitudes
    // used in the Toth et al. asymmetric triples moment:
    //     Lambda1 <- Lambda1 / 2
    //     Lambda2_ij <- Lambda2_ij / 3 + (Lambda2_ij)^T / 6.
    // No Lambda objects exist for ordinary (T), so this work and its memory
    // cost are completely avoided there.
    if (lambda_requested_) {
#pragma omp parallel for
        for (int i = 0; i < naocc; ++i) {
            lambda_ia_[i]->scale(0.5);
        }

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            auto& lambda2 = schur_ ? lambda_iajb_large_[ij] : lambda_iajb_[ij];
            auto lambda_buffer_a = lambda2->clone();
            lambda_buffer_a->scale(1.0 / 3.0);
            auto lambda_buffer_b = lambda2->transpose();
            lambda_buffer_b->scale(1.0 / 6.0);

            lambda2 = lambda_buffer_a;
            lambda2->add(lambda_buffer_b);
        }
    }

    swap_pair_space();

    // Clear CCSD integrals if CCSD(T) is last step
    if (algorithm_ == DLPNOMethod::CCSD_T) {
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
    }

    // A Brueckner calculation evaluates triples twice, so discard every
    // triplet-dependent object before constructing the next orbital phase.
    lmotriplet_to_ribfs_.clear();
    lmotriplet_to_lmos_.clear();
    lmotriplet_to_paos_.clear();
    i_j_k_to_ijk_.clear();
    ijk_to_i_j_k_.clear();
    W_iajbkc_.clear();
    V_iajbkc_.clear();
    L_iajbkc_.clear();
    T_iajbkc_.clear();
    X_tno_.clear();
    e_tno_.clear();
    n_tno_.clear();
    e_ijk_.clear();
    e_ijk_right_.clear();
    tno_cutoff_.clear();
    is_strong_triplet_.clear();
    de_lccsd_t_screened_ = 0.0;
    de_lccsd_t_l_screened_ = 0.0;
    e_lccsd_t_ = 0.0;
    E_T_ = 0.0;
    e_lccsd_t_l_ = 0.0;
    E_T_L_ = 0.0;

    psio_->open(PSIF_DLPNO_TRIPLES, PSIO_OPEN_NEW);

    const double t_cut_tno_pre = options_.get_double("T_CUT_TNO_PRE");
    const double t_cut_tno = options_.get_double("T_CUT_TNO");

    // Step 1: Perform triplet prescreening.
    outfile->Printf("\n   Starting Triplet Prescreening...\n");
    outfile->Printf("     T_CUT_TNO set to %6.3e \n", t_cut_tno_pre);
    outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));

    triples_sparsity(true);
    tno_transform(t_cut_tno_pre);
    compute_lccsd_t0();

    // Step 2: Compute DLPNO-CCSD(T0) with the surviving triplets.
    outfile->Printf("\n   Continuing computation with surviving triplets...\n");
    outfile->Printf("     Eliminated all triples with energy less than %6.3e Eh... \n\n",
                    options_.get_double("T_CUT_TRIPLES_WEAK"));
    triples_sparsity(false);
    outfile->Printf("    * Ordinary Energy From Screened Triplets:   %.12f \n", de_lccsd_t_screened_);
    if (lambda_requested_) {
        outfile->Printf("    * Asymmetric Energy From Screened Triplets: %.12f \n", de_lccsd_t_l_screened_);
    }
    outfile->Printf("\n");

    const bool full_triples_follow = algorithm_ != DLPNOMethod::CCSD_T;
    const bool correct_tno = !full_triples_follow && options_.get_bool("DLPNO_TNO_CORRECTION");
    const bool t0_only = !full_triples_follow && options_.get_bool("T0_APPROXIMATION");
    de_tno_ = 0.0;
    de_tno_l_ = 0.0;

    double E_T0 = 0.0, E_T_L0 = 0.0;
    if (full_triples_follow) {
        // Full triples (CCSDT and higher) iterate directly in the T_CUT_TNO_FULL space
        // without computing a separate tight-TNO (T0) truncation-error pass.
        const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");
        outfile->Printf("\n\n  ==> Computing Iterative (T) Initial Guess for Full Triples <==\n\n");
        outfile->Printf("     T_CUT_TNO set to %6.3e \n", t_cut_tno_full);
        outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
        outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_TRIPLES"));

        const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
        is_strong_triplet_.assign(n_lmo_triplets, true);
        tno_cutoff_.assign(n_lmo_triplets, t_cut_tno_full);
        tno_transform(t_cut_tno_full, false);
        estimate_triples_memory();

        std::tie(E_T0, E_T_L0) = compute_lccsd_t0(true);
        auto [E_T, E_T_L] = lccsd_t_iterations();
        E_T_ = E_T;
        E_T_L_ = E_T_L;
        e_lccsd_t_ = e_lccsd_ + E_T_ + de_lccsd_t_screened_;
        if (lambda_requested_) e_lccsd_t_l_ = e_lccsd_ + E_T_L_ + de_lccsd_t_l_screened_;

        outfile->Printf("\n");
        outfile->Printf("    DLPNO-CCSD(T0) energy at T_CUT_TNO_FULL:   %16.12f\n", E_T0);
        outfile->Printf("    DLPNO-CCSD(T)  energy at T_CUT_TNO_FULL:   %16.12f\n", E_T_);
        outfile->Printf("    * Net Iterative (T) contribution:          %16.12f\n\n", E_T_ - E_T0);
    } else {
        outfile->Printf("     T_CUT_TNO (re)set to %6.3e \n", t_cut_tno);
        outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
        outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", options_.get_double("T_CUT_MKN_TRIPLES"));

        OrbitalEigenpairs tno_cache;
        tno_transform(t_cut_tno, false, t0_only ? nullptr : &tno_cache);
        // Only the accurate pass uses the mixed space. Leave screening and sorting unchanged.
        std::tie(E_T0, E_T_L0) = compute_lccsd_t0(false, correct_tno);
        e_lccsd_t_ = e_lccsd_ + E_T0 + de_lccsd_t_screened_;
        if (lambda_requested_) e_lccsd_t_l_ = e_lccsd_ + E_T_L0 + de_lccsd_t_l_screened_;

        outfile->Printf("    DLPNO-%s(T0) Correlation Energy: %16.12f \n", reference_method.c_str(), e_lccsd_t_);
        outfile->Printf("    * DLPNO-%s Contribution:         %16.12f \n", reference_method.c_str(), e_lccsd_);
        outfile->Printf("    * DLPNO-(T0) Contribution:       %16.12f \n", E_T0);
        outfile->Printf("    * Screened Triplets Contribution:%16.12f \n\n", de_lccsd_t_screened_);

        if (lambda_requested_) {
            outfile->Printf("    DLPNO-%s(T0)_L Correlation Energy: %16.12f \n", reference_method.c_str(), e_lccsd_t_l_);
            outfile->Printf("    * DLPNO-%s Contribution:           %16.12f \n", reference_method.c_str(), e_lccsd_);
            outfile->Printf("    * DLPNO-(T0)_L Contribution:       %16.12f \n", E_T_L0);
            outfile->Printf("    * Screened Triplets Contribution:  %16.12f \n\n", de_lccsd_t_l_screened_);
        }

        // Step 3: Compute full DLPNO-CCSD(T) energy if NOT using T0 approximation
        if (!t0_only) {
            outfile->Printf("\n\n  ==> Computing Full Iterative (T) <==\n\n");

            sort_triplets(lambda_requested_ ? E_T_L0 : E_T0);

            const double t_cut_tno_strong =
                iterative_tno_cutoff(options_, "T_CUT_TNO_STRONG", "T_CUT_TNO_STRONG_SCALE");
            const double t_cut_tno_weak =
                iterative_tno_cutoff(options_, "T_CUT_TNO_WEAK", "T_CUT_TNO_WEAK_SCALE");
            outfile->Printf("     T_CUT_TNO set to %6.3e for strong triplets \n", t_cut_tno_strong);
            outfile->Printf("     T_CUT_TNO set to %6.3e for weak triplets   \n\n", t_cut_tno_weak);

            tno_transform(t_cut_tno, true, tno_cache.empty() ? nullptr : &tno_cache);
            estimate_triples_memory();

            auto [E_T0_crude, E_T_L0_crude] = compute_lccsd_t0(true);
            release_df_integrals();
            auto [E_T, E_T_L] = lccsd_t_iterations();
            E_T_ = E_T;
            E_T_L_ = E_T_L;

            const double dE_T = E_T_ - E_T0_crude;
            const double dE_T_L = E_T_L_ - E_T_L0_crude;

            outfile->Printf("\n");
            outfile->Printf("    DLPNO-CCSD(T0) energy at looser tolerance: %16.12f\n", E_T0_crude);
            outfile->Printf("    DLPNO-CCSD(T)  energy at looser tolerance: %16.12f\n", E_T_);
            outfile->Printf("    * Net Iterative (T) contribution:          %16.12f\n\n", dE_T);

            e_lccsd_t_ += dE_T;

            if (lambda_requested_) {
                outfile->Printf("\n");
                outfile->Printf("    DLPNO-%s(T0)_L energy at looser tolerance: %16.12f\n",
                                reference_method.c_str(), E_T_L0_crude);
                outfile->Printf("    DLPNO-%s(T)_L  energy at looser tolerance: %16.12f\n", reference_method.c_str(),
                                E_T_L_);
                outfile->Printf("    * Net Iterative (T)_L contribution:       %16.12f\n\n", dE_T_L);
                e_lccsd_t_l_ += dE_T_L;
            }
        }
    }

    if (correct_tno) {
        e_lccsd_t_ += de_tno_;
        if (lambda_requested_) e_lccsd_t_l_ += de_tno_l_;
    }
    const double e_scf = reference_energy_;
    swap_pair_space();
    const double right_corr = e_lccsd_t_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double right_total = e_scf + right_corr;
    const double right_correction = e_lccsd_t_ - e_lccsd_;

    set_scalar_variable(right_method + " CORRELATION ENERGY", right_corr);
    set_scalar_variable(right_method + " TOTAL ENERGY", right_total);
    // Ordinary method labels refer to the current orbital frame. Preserve
    // them alongside the BCCD aliases for explicit-reference and CBS routes.
    set_scalar_variable("CCSD(T) CORRELATION ENERGY", right_corr);
    set_scalar_variable("CCSD(T) TOTAL ENERGY", right_total);
    set_scalar_variable("DLPNO-" + right_method + " CORRELATION ENERGY", right_corr);
    set_scalar_variable("DLPNO-" + right_method + " TOTAL ENERGY", right_total);
    set_scalar_variable("(T) CORRECTION ENERGY", right_correction);
    if (bccd_result) set_scalar_variable("B(T) CORRECTION ENERGY", right_correction);

    set_scalar_variable("DLPNO SEMICANONICAL (T0) ENERGY", E_T0 + de_lccsd_t_screened_);
    set_scalar_variable("DLPNO SCREENED TRIPLETS ENERGY", de_lccsd_t_screened_);
    if (t0_only) {
        set_scalar_variable(reference_method + "(T0) CORRELATION ENERGY", right_corr);
        set_scalar_variable(reference_method + "(T0) TOTAL ENERGY", right_total);
        set_scalar_variable("CCSD(T0) CORRELATION ENERGY", right_corr);
        set_scalar_variable("CCSD(T0) TOTAL ENERGY", right_total);
        set_scalar_variable("(T0) CORRECTION ENERGY", right_correction);
    }
    if (correct_tno) set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno_);
    if (lambda_requested_) {
        set_scalar_variable("DLPNO ASYMMETRIC SCREENED TRIPLETS ENERGY", de_lccsd_t_l_screened_);
        if (correct_tno) set_scalar_variable("DLPNO ASYMMETRIC TNO TRUNCATION ERROR", de_tno_l_);
    }

    // Iterative CCSDT needs the converged T3 amplitudes in memory. If the
    // preceding (T) stage used disk storage, hydrate that final generation
    // before deleting its PSIO file.
    if (full_triples_follow && write_amplitudes_) {
        const int n_lmo_triplets = ijk_to_i_j_k_.size();
#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            const int ntno_ijk = n_tno_[ijk];
            std::stringstream t_name;
            t_name << "T " << ijk;
            auto T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, Matrix::SubBlocks);
            T_iajbkc_[ijk] = std::move(T_ijk);
        }
    }

    if (lambda_requested_) {
        const double left_corr = e_lccsd_t_l_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
        const double left_total = e_scf + left_corr;
        const double left_correction = e_lccsd_t_l_ - e_lccsd_;
        const std::string dlpno_left_method = "DLPNO-" + reference_method + "(T)_L";
        const std::string at_method = reference_method + "(AT)";

        set_scalar_variable(left_method + " CORRELATION ENERGY", left_corr);
        set_scalar_variable(left_method + " TOTAL ENERGY", left_total);
        set_scalar_variable(at_method + " CORRELATION ENERGY", left_corr);
        set_scalar_variable(at_method + " TOTAL ENERGY", left_total);
        set_scalar_variable(dlpno_left_method + " CORRELATION ENERGY", left_corr);
        set_scalar_variable(dlpno_left_method + " TOTAL ENERGY", left_total);
        set_scalar_variable("DLPNO-" + at_method + " CORRELATION ENERGY", left_corr);
        set_scalar_variable("DLPNO-" + at_method + " TOTAL ENERGY", left_total);
        set_scalar_variable("A-(T) CORRECTION ENERGY", left_correction);

        set_scalar_variable("A-CCSD(T) CORRELATION ENERGY", left_corr);
        set_scalar_variable("A-CCSD(T) TOTAL ENERGY", left_total);
        set_scalar_variable("CCSD(AT) CORRELATION ENERGY", left_corr);
        set_scalar_variable("CCSD(AT) TOTAL ENERGY", left_total);

        set_scalar_variable("CURRENT CORRELATION ENERGY", left_corr);
        set_scalar_variable("CURRENT ENERGY", left_total);
    } else {
        set_scalar_variable("CURRENT CORRELATION ENERGY", right_corr);
        set_scalar_variable("CURRENT ENERGY", right_total);
    }

    print_results(phase);
    psio_->close(PSIF_DLPNO_TRIPLES, 0);
    timer_off("DLPNO-CCSD(T)");
}

void DLPNOCCSD_T::post_ccsd_correction(DLPNOCCSDPhase phase) {
    // CCSDT uses ordinary (T) for its initial guess. Solve Lambda only after T3 converges.
    const bool solve_left = lambda_requested_;
    if (lambda_includes_triples()) lambda_requested_ = false;
    DLPNOCCSD::post_ccsd_correction(phase);
    compute_triples_correction(phase);
    lambda_requested_ = solve_left;
}

double DLPNOCCSD_T::compute_energy() {
    DLPNOCCSD::compute_energy();
    return scalar_variable("CURRENT ENERGY");
}

void DLPNOCCSD_T::print_results(DLPNOCCSDPhase phase) {
    const bool correct_tno = algorithm_ == DLPNOMethod::CCSD_T && options_.get_bool("DLPNO_TNO_CORRECTION");
    const double de_tno = correct_tno ? de_tno_ : 0.0;
    const bool bccd_result = brueckner_orbs_ && phase == DLPNOCCSDPhase::FinalBrueckner;
    const std::string reference_method = bccd_result ? "BCCD" : "CCSD";
    const std::string triples_suffix = options_.get_bool("T0_APPROXIMATION") ? "(T0)" : "(T)";
    const std::string right_method = "DLPNO-" + reference_method + triples_suffix;
    const double reference_corr = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    const double right_corr = e_lccsd_t_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    const double right_total = reference_energy_ + right_corr;

    outfile->Printf("  \n");
    outfile->Printf("  Total %s Correlation Energy: %16.12f \n", right_method.c_str(), right_corr);
    outfile->Printf("    DLPNO-%s Contribution:       %16.12f \n", reference_method.c_str(), reference_corr);
    outfile->Printf("    DLPNO-%s Contribution:          %16.12f \n", triples_suffix.c_str(),
                    e_lccsd_t_ - e_lccsd_ - de_lccsd_t_screened_ - de_tno);
    if (correct_tno) outfile->Printf("    TNO Truncation Error:           %16.12f \n", de_tno);
    outfile->Printf("    Screened Triplets Contribution: %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("\n\n  @Total %s Energy: %16.12f \n", right_method.c_str(), right_total);
    outfile->Printf("    *** Andy Jiang... FOR THREEEEEEEEEEE!!!\n\n");

    if (lambda_requested_) {
        const std::string left_method = "DLPNO-" + reference_method + "(T)_L";
        const double left_corr = e_lccsd_t_l_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
        const double left_total = reference_energy_ + left_corr;

        outfile->Printf("  \n");
        outfile->Printf("  Total %s Correlation Energy: %16.12f \n", left_method.c_str(), left_corr);
        outfile->Printf("    DLPNO-%s Contribution:         %16.12f \n", reference_method.c_str(), reference_corr);
        outfile->Printf("    DLPNO-(T)_L Contribution:      %16.12f \n",
                        e_lccsd_t_l_ - e_lccsd_ - de_lccsd_t_l_screened_ - (correct_tno ? de_tno_l_ : 0.0));
        if (correct_tno) outfile->Printf("    TNO Truncation Error (Lambda): %16.12f \n", de_tno_l_);
        outfile->Printf("    Screened Triplets Contribution:%16.12f \n", de_lccsd_t_l_screened_);
        outfile->Printf("\n\n  @Total %s Energy: %16.12f \n", left_method.c_str(), left_total);
        outfile->Printf("    *** Oh yeah... it's all coming together -Zizi\n\n");
    }
}

#ifdef USING_Einsums

DLPNOCCSDT::DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options)
    : DLPNOCCSD_T(ref_wfn, options), disk_ints_(options.get_bool("DLPNO_CCSDT_DISK_INTS")) {}
DLPNOCCSDT::~DLPNOCCSDT() {}

const char* DLPNOCCSDT::triples_perm_order(int i, int j, int k) {
    if (i <= j && j <= k) return "abc";
    if (i <= k && k <= j) return "acb";
    if (j <= i && i <= k) return "bac";
    if (j <= k && k <= i) return "bca";
    if (k <= i && i <= j) return "cab";
    return "cba";
}

Tensor<double, 3> DLPNOCCSDT::matmul_3d_einsums(const Tensor<double, 3>& A, const SharedMatrix& X, int dim_old, int dim_new) {
    return matmul_3d_permuted(A, X, dim_old, dim_new, 0, 1, 2);
}

Tensor<double, 3> DLPNOCCSDT::matmul_3d_permuted(const Tensor<double, 3>& A, const SharedMatrix& X, int dim_old,
                                                 int dim_new, int i, int j, int k) {
    // Transform A'[a,b,c] = A[I,J,K] X[a,I] X[b,J] X[c,K] via cyclic left-shifts so every
    // contraction dispatches to a single contiguous BLAS DGEMM (X * T^T), then apply P_(i,j,k).
    TensorView<double, 2> Xview(X->get_pointer(), Dim<2>{dim_new, dim_old});

    Tensor<double, 3> t1("rank3_transform_1", dim_new, dim_old, dim_old);
    cg::einsum("cIJ <- cK ; IJK", &t1, Xview, A);

    Tensor<double, 3> t2("rank3_transform_2", dim_new, dim_new, dim_old);
    cg::einsum("bcI <- bJ ; cIJ", &t2, Xview, t1);
    t1 = Tensor<double, 3>("released", 0, 0, 0);

    Tensor<double, 3> result("rank3_transform_result", dim_new, dim_new, dim_new);
    cg::einsum("abc <- aI ; bcI", &result, Xview, t2);
    t2 = Tensor<double, 3>("released", 0, 0, 0);

    const char* src = triples_perm_order(i, j, k);
    if (src[0] == 'a' && src[1] == 'b' && src[2] == 'c') return result;
    Tensor<double, 3> permuted("rank3_transform_perm", dim_new, dim_new, dim_new);
    cg::permute(cg::PermuteFormatString(std::string("abc <- ") + src), &permuted, result);
    return permuted;
}

Tensor<double, 3> DLPNOCCSDT::triples_permuter_einsums(const Tensor<double, 3>& X, int i, int j, int k, bool reverse) {
    // Generate an occupied/virtual-column permutation from the stored i <= j <= k tensor.
    // The direct permutation operator is defined by manuscript Eqs. (81)-(86); reverse=true
    // applies the conjugate operator of Eqs. (91)-(96).
    const char* order = triples_perm_order(i, j, k);
    if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') return X;

    Tensor<double, 3> Xperm("Xperm", X.dim(0), X.dim(1), X.dim(2));
    const std::string spec = reverse ? (std::string(order) + " <- abc") : (std::string("abc <- ") + order);
    cg::permute(cg::PermuteFormatString(spec), &Xperm, X);
    return Xperm;
}

Tensor<double, 3> DLPNOCCSDT::triples_spin_summation(const Tensor<double, 3>& X) {
    // Successive spin summation of an orbital triples tensor. This is the six-permutation
    // specialization of the procedure described by Matthews and Stanton immediately before
    // their Eqs. (23)-(25), J. Chem. Phys. 142, 064108 (2015), DOI: 10.1063/1.4907278.
    Tensor<double, 3> Xnew("X_spin_sum", X.dim(0), X.dim(1), X.dim(2));
    cg::permute("abc <- abc", 0.0, &Xnew,  4.0, X);
    cg::permute("abc <- acb", 1.0, &Xnew, -2.0, X);
    cg::permute("abc <- cba", 1.0, &Xnew, -2.0, X);
    cg::permute("abc <- bac", 1.0, &Xnew, -2.0, X);
    cg::permute("abc <- bca", 1.0, &Xnew,  1.0, X);
    cg::permute("abc <- cab", 1.0, &Xnew,  1.0, X);
    return Xnew;
}

Tensor<double, 3> DLPNOCCSDT::triples_spin_desummation(const Tensor<double, 3>& X) {
    // Matthews and Stanton Eq. (27), using their fully spin-summed three-body form:
    // t = (1/4) X - (1/12) P_(jki) X - (1/12) P_(kij) X.
    Tensor<double, 3> Xnew("X_spin_desum", X.dim(0), X.dim(1), X.dim(2));
    cg::permute("abc <- abc", 0.0, &Xnew,  3.0 / 12.0, X);
    cg::permute("abc <- bca", 1.0, &Xnew, -1.0 / 12.0, X);
    cg::permute("abc <- cab", 1.0, &Xnew, -1.0 / 12.0, X);
    return Xnew;
}

void DLPNOCCSDT::print_header() {
    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    const double t_cut_tno_full = options_.get_double("T_CUT_TNO_FULL");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                    DLPNO-CCSDT                \n");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("              DOI: 10.1021/acs.jctc.4c01716   \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Inherited CCSD parameters are reported in the preceding DLPNO-CCSD header.\n");
    outfile->Printf("  Full-triples and inherited triples parameters:\n");
    outfile->Printf("    T_CUT_TNO                  = %6.3e \n", t_cut_tno);
    outfile->Printf("    T_CUT_TNO_FULL             = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_STRONG           = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_WEAK             = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_PRE              = %6.3e \n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_TRIPLES_WEAK         = %6.3e \n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    outfile->Printf("    T_CUT_DO_TRIPLES           = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("    T_CUT_DO_TRIPLES_PRE       = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("    T_CUT_MKN_TRIPLES          = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES"));
    outfile->Printf("    T_CUT_MKN_TRIPLES_PRE      = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));
    outfile->Printf("    F_CUT_T                    = %6.3e \n", options_.get_double("F_CUT_T"));
    outfile->Printf("    T_CUT_ITER                 = %6.3e \n", options_.get_double("T_CUT_ITER"));
    outfile->Printf("    MIN_TNOS                   = %6d   \n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS     = %6d   \n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
    outfile->Printf("    TRIPLES_MICROITERATIONS    = %6d   \n", options_.get_int("DLPNO_TRIPLES_MICROITERATIONS"));
    outfile->Printf("    TRIPLES_DAMPING_RATIO      = %6.3e \n", options_.get_double("TRIPLES_DAMPING_RATIO"));
    outfile->Printf("    E_CONVERGENCE              = %6.3e \n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE              = %6.3e \n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER              = %6d   \n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    DIIS_MAX_VECS              = %6d   \n", options_.get_int("DIIS_MAX_VECS"));
    outfile->Printf("    DLPNO_TOGGLE_MEMORY        = %6s   \n",
                    options_.get_bool("DLPNO_TOGGLE_MEMORY") ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_CCSDT_DISK_INTS      = %6s   \n", disk_ints_ ? "TRUE" : "FALSE");
    outfile->Printf("    WRITE_TRIPLES_INTERMEDIATES= %6s   \n", write_intermediates_ ? "TRUE" : "FALSE");
    outfile->Printf("    WRITE_TRIPLES_AMPLITUDES   = %6s   \n\n", write_amplitudes_ ? "TRUE" : "FALSE");
}

void DLPNOCCSDT::estimate_memory() {
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t nthreads = static_cast<size_t>(nthread_);

    size_t tno_basis_memory = 0;
    size_t triples_amplitude_memory = 0;
    size_t perturbative_triples_memory = 0;
    size_t inexpensive_df_memory = 0;
    size_t k_ovov_cache_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t triples_iteration_memory = 0;
    size_t triples_iteration_resident_memory = 0;
    size_t integral_workspace_per_thread = 0;
    size_t contraction_workspace_per_thread = 0;

    // The per-thread expressions below are conservative upper bounds built from the tensors
    // simultaneously scoped in compute_integrals() and the R1/R2/R3 residual builders. They
    // intentionally favor a safe estimate over relying only on the leading asymptotic term.
    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t naux = lmotriplet_to_ribfs_[ijk].size();
        const size_t nlmo = lmotriplet_to_lmos_[ijk].size();
        const size_t npao = lmotriplet_to_paos_[ijk].size();
        const size_t ntno = n_tno_[ijk];
        const size_t ntno2 = ntno * ntno;
        const size_t ntno3 = ntno2 * ntno;
        const size_t ntno4 = ntno3 * ntno;
        const size_t nlmo2 = nlmo * nlmo;

        // X_tno, e_tno, and the triples amplitude produced by the preceding (T) calculation.
        tno_basis_memory += npao * ntno + ntno;
        triples_amplitude_memory += ntno3;

        // W and V remain resident after the initial (T) calculation unless disk-backed.
        if (!write_intermediates_) perturbative_triples_memory += 2 * ntno3;

        // q_io/q_jo/q_ko and q_iv/q_jv/q_kv are always retained in core. q_ov and q_vv
        // are the two tensors controlled by DLPNO_CCSDT_DISK_INTS.
        inexpensive_df_memory += 3 * naux * (nlmo + ntno);
        k_ovov_cache_memory += 3 * ntno2;
        disk_eligible_df_memory += naux * nlmo * ntno + naux * ntno2;

        // T_n_ijk, the Einsums T3 clone, contravariant T3, and the R3 matrix.
        triples_iteration_memory += nlmo * ntno + 3 * ntno3;
        // R3 is iteration-local; the other three quantities persist into a following
        // CCSDT(Q)/CCSDTQ stage and therefore belong in the inherited resident estimate.
        triples_iteration_resident_memory += nlmo * ntno + 2 * ntno3;

        const size_t integral_workspace =
            3 * naux * nlmo + 3 * naux * npao + naux * nlmo * ntno + naux * ntno2 +
            2 * naux * naux + nlmo * ntno + npao * npao +
            std::max(naux * nlmo * ntno, naux * ntno2);
        integral_workspace_per_thread = std::max(integral_workspace_per_thread, integral_workspace);

        // One contiguous U3 column permutation is formed at a time so the
        // subsequent contraction is always a GEMV.
        const size_t r1_workspace = ntno3 + 3 * ntno2 + 2 * ntno;
        const size_t r2_workspace =
            ntno3 + 14 * nlmo * ntno + 14 * ntno2 +
            6 * nlmo * ntno2;

        // R3 includes the long-permutation W tensors, short-permutation V tensors,
        // rho/chi intermediates, T_lm/K_ldme blocks, and T1-dressed DF work arrays.
        const size_t r3_workspace =
            3 * ntno4 + 5 * nlmo2 * ntno2 + 24 * ntno3 + 14 * nlmo * ntno2 +
            6 * nlmo2 * ntno + 3 * nlmo2 + 3 * naux * ntno2 +
            4 * naux * nlmo * ntno + 2 * naux * nlmo2 + 6 * naux * (nlmo + ntno) +
            static_cast<size_t>(basisset_->nbf()) * ntno;
        contraction_workspace_per_thread =
            std::max(contraction_workspace_per_thread, std::max(r1_workspace, std::max(r2_workspace, r3_workspace)));
    }

    size_t singles_words = 0;
    size_t doubles_words = 0;
    size_t projected_pair_singles_memory = 0;
    for (size_t i = 0; i < i_j_to_ij_.size(); ++i) {
        const int ii = i_j_to_ij_[i][i];
        singles_words += n_pno_[ii];
    }
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t npno = n_pno_[ij];
        doubles_words += npno * npno;
        projected_pair_singles_memory += lmopair_to_lmos_[ij].size() * npno;
    }

    // T1, R1, R2, Rn2, T_n_ij, and the thread-private R1/R2 accumulation buffers.
    const size_t lower_rank_iteration_memory =
        2 * singles_words + 2 * doubles_words + projected_pair_singles_memory +
        nthreads * (singles_words + doubles_words);

    // The in-core DIIS manager retains a solution and error vector for every slot. T1/T2
    // form one item and T3 is split into bounded chunks. Include one caller-owned
    // solution/error pair and the two largest cloned items used by a dot product.
    const size_t lower_rank_diis_words = singles_words + doubles_words;
    if (lower_rank_diis_words > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw PSIEXCEPTION("The combined DLPNO-CCSDT T1/T2 DIIS item exceeds the Psi4 Vector dimension limit.");
    }
    const size_t iteration_vector_words = lower_rank_diis_words + triples_amplitude_memory;
    const size_t largest_diis_item_words =
        std::max(lower_rank_diis_words, std::min(triples_amplitude_memory, DLPNO_DIIS_CHUNK_WORDS));
    const size_t diis_memory =
        2 * (static_cast<size_t>(options_.get_int("DIIS_MAX_VECS")) + 1) * iteration_vector_words +
        2 * largest_diis_item_words;

    // rho_dbck_contribution() uses one diagonal-PNO cube per occupied orbital.
    // It packs B_Q^{me} once and streams one npno^2 integral slice, rather than
    // retaining the former nlmo^2*npno^2 g_menf tensor.
    size_t rho_intermediate_memory = 0;
    size_t rho_workspace_per_thread = 0;
    for (size_t i = 0; i < i_j_to_ij_.size(); ++i) {
        const int ii = i_j_to_ij_[i][i];
        const size_t npno = n_pno_[ii];
        const size_t nlmo = lmopair_to_lmos_[ii].size();
        const size_t naux = lmopair_to_ribfs_[ii].size();
        const size_t npno2 = npno * npno;
        const size_t npno3 = npno2 * npno;
        rho_intermediate_memory += npno3;
        const size_t packed_df = naux * nlmo * npno;
        const size_t packing_peak = 2 * packed_df;
        const size_t contraction_peak = packed_df + 3 * npno3 + npno2;
        rho_workspace_per_thread = std::max(
            rho_workspace_per_thread, std::max(packing_peak, contraction_peak));
    }
    contraction_workspace_per_thread = std::max(contraction_workspace_per_thread, rho_workspace_per_thread);

    size_t in_core_disk_eligible_df_memory = disk_ints_ ? 0 : disk_eligible_df_memory;
    lambda_disk_diis_ = false;

    const double BYTES_TO_GB = 1.0e-9;
    const char* title = "DLPNO-CCSDT Memory Requirements";
    size_t required_memory;
    while (true) {
        const size_t common_memory = ccsd_baseline_memory_doubles_ + tno_basis_memory +
                                     triples_amplitude_memory + perturbative_triples_memory +
                                     inexpensive_df_memory + k_ovov_cache_memory +
                                     in_core_disk_eligible_df_memory;
        const size_t integral_peak = common_memory + nthreads * integral_workspace_per_thread;
        const size_t iteration_resident = common_memory + triples_iteration_memory +
                                          lower_rank_iteration_memory + diis_memory;
        const size_t ccsd_residual_peak = iteration_resident + ccsd_iteration_workspace_doubles_;
        const size_t triples_residual_peak = iteration_resident + rho_intermediate_memory +
                                             nthreads * contraction_workspace_per_thread;
        const size_t lambda_amp_res_memory =
            lambda_requested_
                ? 2 * triples_amplitude_memory + 2 * lower_rank_diis_words + 2 * rho_intermediate_memory
                : 0;
        const size_t lambda_diis_memory =
            lambda_requested_
                ? (lambda_disk_diis_
                       ? 2 * triples_amplitude_memory + 2 * largest_diis_item_words
                       : diis_memory)
                : 0;
        const size_t lambda_peak =
            lambda_requested_
                ? common_memory + triples_iteration_resident_memory + lambda_amp_res_memory +
                      lambda_diis_memory + nthreads * contraction_workspace_per_thread
                : 0;
        const size_t iteration_peak = std::max({ccsd_residual_peak, triples_residual_peak, lambda_peak});
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line("Inherited DLPNO-CCSD baseline estimate", ccsd_baseline_memory_doubles_);
        print_memory_line("Inherited CCSD iteration workspace", ccsd_iteration_workspace_doubles_);
        print_memory_line("Inherited DLPNO-CCSD peak estimate", ccsd_peak_memory_doubles_);
        print_memory_line("TNO transforms and orbital energies", tno_basis_memory);
        print_memory_line("(T) triples amplitudes", triples_amplitude_memory);
        print_memory_line("Retained (T) W/V intermediates", perturbative_triples_memory);
        print_memory_line("Always-in-core CCSDT DF integrals", inexpensive_df_memory);
        print_memory_line("Shared T3-to-R1/R2 exchange cache", k_ovov_cache_memory);
        print_memory_line("In-core disk-eligible CCSDT integrals", in_core_disk_eligible_df_memory);
        print_memory_line("CCSDT amplitudes/intermediates", triples_iteration_memory);
        print_memory_line("Lower-rank amplitudes/residual buffers", lower_rank_iteration_memory);
        print_memory_line("Largest T1/T2-or-chunk DIIS item", largest_diis_item_words);
        print_memory_line("Chunked in-core DIIS upper bound", diis_memory);
        if (lambda_requested_) {
            print_memory_line("Lambda3 amplitudes/residual/densities", lambda_amp_res_memory);
            print_memory_line(lambda_disk_diis_ ? "Lambda3 DIIS working buffer (on-disk)"
                                                : "Lambda3 DIIS upper bound (in-core)",
                              lambda_diis_memory);
        }
        print_memory_line("rho_dbck cross-domain intermediates", rho_intermediate_memory);
        print_memory_line("Integral workspace per thread (" + std::to_string(nthreads) + ")",
                          integral_workspace_per_thread);
        print_memory_line("Contraction workspace per thread (" + std::to_string(nthreads) + ")",
                          contraction_workspace_per_thread);
        print_memory_line("Estimated integral-build peak", integral_peak);
        print_memory_line("Estimated CCSDT-iteration peak", std::max(ccsd_residual_peak, triples_residual_peak));
        if (lambda_requested_) {
            print_memory_line("Estimated Lambda-CCSDT peak", lambda_peak);
        }
        outfile->Printf("    %-52s : %8.3f [GB]\n\n", "Total memory given", memory_ * BYTES_TO_GB);
        required_memory = std::max(integral_peak, iteration_peak);
        if (!toggle_memory_ || required_memory * sizeof(double) <= 0.9 * memory_) break;
        if (lambda_requested_ && !lambda_disk_diis_ && lambda_peak * sizeof(double) > 0.9 * memory_) {
            outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
            outfile->Printf("    Switching Lambda3 DIIS history to disk...\n");
            lambda_disk_diis_ = true;
            title = "Updated DLPNO-CCSDT Memory Requirements";
            continue;
        }
        if (!disk_ints_) {
            outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
            outfile->Printf("    Switching (Q_{ijk}|m_{ijk} a_{ijk}) and (Q_{ijk}|a_{ijk} b_{ijk}) to disk...\n");
            disk_ints_ = true;
            in_core_disk_eligible_df_memory = 0;
            title = "Updated DLPNO-CCSDT Memory Requirements";
            continue;
        }
        break;
    }

    if (toggle_memory_ && required_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDT algorithm.");
    }

    ccsdt_resident_memory_doubles_ =
        ccsd_baseline_memory_doubles_ + tno_basis_memory + triples_amplitude_memory +
        perturbative_triples_memory + inexpensive_df_memory + k_ovov_cache_memory +
        in_core_disk_eligible_df_memory +
        triples_iteration_resident_memory;
    ccsdt_iteration_workspace_doubles_ =
        std::max(ccsd_iteration_workspace_doubles_,
                 rho_intermediate_memory + nthreads * contraction_workspace_per_thread);

    if (disk_ints_) {
        outfile->Printf("    Writing the largest TNO-basis DF integrals to disk.\n\n");
    } else {
        outfile->Printf("    Keeping all TNO-basis DF integrals in core.\n\n");
    }
}

void DLPNOCCSDT::compute_integrals() {

    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Three-center quantities
    q_io_.resize(n_lmo_triplets);
    q_jo_.resize(n_lmo_triplets);
    q_ko_.resize(n_lmo_triplets);

    q_iv_.resize(n_lmo_triplets);
    q_jv_.resize(n_lmo_triplets);
    q_kv_.resize(n_lmo_triplets);

    q_ov_.resize(n_lmo_triplets);
    q_vv_.resize(n_lmo_triplets);
    K_ovov_tno_cache_.resize(n_lmo_triplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];

        if (ntno_ijk == 0) continue;

        // => Compute all necessary integrals <= //

        // number of auxiliary functions in the triplet domain
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();
        // number of LMOs in the triplet domain
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        // number of PAOs in the triplet domain (before removing linear dependencies)
        const int npao_ijk = lmotriplet_to_paos_[ijk].size();

        auto q_io = std::make_shared<Matrix>("(Q_ijk | m i)", naux_ijk, nlmo_ijk);
        auto q_jo = std::make_shared<Matrix>("(Q_ijk | m j)", naux_ijk, nlmo_ijk);
        auto q_ko = std::make_shared<Matrix>("(Q_ijk | m k)", naux_ijk, nlmo_ijk);

        auto q_iv = std::make_shared<Matrix>("(Q_ijk | i a)", naux_ijk, npao_ijk);
        auto q_jv = std::make_shared<Matrix>("(Q_ijk | j b)", naux_ijk, npao_ijk);
        auto q_kv = std::make_shared<Matrix>("(Q_ijk | k c)", naux_ijk, npao_ijk);

        std::stringstream q_ov_name;
        q_ov_name << "(Q_ijk | m a) " << (ijk);
        std::stringstream q_vv_name;
        q_vv_name << "(Q_ijk | a b) " << (ijk);

        auto q_ov = std::make_shared<Matrix>(q_ov_name.str(), naux_ijk, nlmo_ijk * ntno_ijk);
        auto q_vv = std::make_shared<Matrix>(q_vv_name.str(), naux_ijk, ntno_ijk * ntno_ijk);

        for (int q_ijk = 0; q_ijk < naux_ijk; q_ijk++) {
            const int q = lmotriplet_to_ribfs_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            // Cheaper Integrals
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmotriplet_to_lmos_[ijk][l_ijk];
                (*q_io)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_jo)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_lmos_ext_dense_[centerq][l]);
                (*q_ko)(q_ijk, l_ijk) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_lmos_ext_dense_[centerq][l]);
            }


            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                int u = lmotriplet_to_paos_[ijk][u_ijk];
                (*q_iv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_jv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_kv)(q_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_paos_ext_dense_[centerq][u]);
            }

            // More expensive integrals
            auto q_ov_tmp = std::make_shared<Matrix>(nlmo_ijk, npao_ijk);

            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmotriplet_to_lmos_[ijk][l_ijk];
                for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                    int u = lmotriplet_to_paos_[ijk][u_ijk];
                    (*q_ov_tmp)(l_ijk, u_ijk) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_paos_ext_dense_[centerq][u]);
                }
            }
            q_ov_tmp = linalg::doublet(q_ov_tmp, X_tno_[ijk], false, false);
            ::memcpy(&(*q_ov)(q_ijk, 0), &(*q_ov_tmp)(0, 0), nlmo_ijk * ntno_ijk * sizeof(double));

            auto q_vv_tmp = std::make_shared<Matrix>(npao_ijk, npao_ijk);

            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                int u = lmotriplet_to_paos_[ijk][u_ijk];
                for (int v_ijk = 0; v_ijk < npao_ijk; ++v_ijk) {
                    int v = lmotriplet_to_paos_[ijk][v_ijk];
                    int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx == -1) continue;
                    (*q_vv_tmp)(u_ijk, v_ijk) = (*qab_[q])(uv_idx, 0);
                } // end v_ijk
            } // end u_ijk
            q_vv_tmp = linalg::triplet(X_tno_[ijk], q_vv_tmp, X_tno_[ijk], true, false, false);
            ::memcpy(&(*q_vv)(q_ijk, 0), &(*q_vv_tmp)(0, 0), ntno_ijk * ntno_ijk * sizeof(double));

        } // end q_ijk

        // Contract Intermediates
        q_iv = linalg::doublet(q_iv, X_tno_[ijk]);
        q_jv = linalg::doublet(q_jv, X_tno_[ijk]);
        q_kv = linalg::doublet(q_kv, X_tno_[ijk]);

        // Multiply by (P|Q)^{-1/2}
        auto metric_inverse_sqrt =
            submatrix_rows_and_cols(*full_metric_, lmotriplet_to_ribfs_[ijk], lmotriplet_to_ribfs_[ijk]);
        metric_inverse_sqrt->power(-0.5, 1.0e-14);

        q_io = linalg::doublet(metric_inverse_sqrt, q_io);
        q_jo = linalg::doublet(metric_inverse_sqrt, q_jo);
        q_ko = linalg::doublet(metric_inverse_sqrt, q_ko);
        q_iv = linalg::doublet(metric_inverse_sqrt, q_iv);
        q_jv = linalg::doublet(metric_inverse_sqrt, q_jv);
        q_kv = linalg::doublet(metric_inverse_sqrt, q_kv);
        q_ov = linalg::doublet(metric_inverse_sqrt, q_ov);
        q_vv = linalg::doublet(metric_inverse_sqrt, q_vv);

        // linalg::doublet() names its result "T". Restore the unique names used
        // as PSIO keys before the disk-backed integral tensors are saved.
        q_ov->set_name(q_ov_name.str());
        q_vv->set_name(q_vv_name.str());
        metric_inverse_sqrt.reset();

        q_io_[ijk] = Tensor<double, 2>("(Q_ijk | m i)", naux_ijk, nlmo_ijk);
        q_jo_[ijk] = Tensor<double, 2>("(Q_ijk | m j)", naux_ijk, nlmo_ijk);
        q_ko_[ijk] = Tensor<double, 2>("(Q_ijk | m k)", naux_ijk, nlmo_ijk);

        q_iv_[ijk] = Tensor<double, 2>("(Q_ijk | i a)", naux_ijk, ntno_ijk);
        q_jv_[ijk] = Tensor<double, 2>("(Q_ijk | j b)", naux_ijk, ntno_ijk);
        q_kv_[ijk] = Tensor<double, 2>("(Q_ijk | k c)", naux_ijk, ntno_ijk);

        q_ov_[ijk] = Tensor<double, 3>(q_ov->name(), naux_ijk, nlmo_ijk, ntno_ijk);
        q_vv_[ijk] = Tensor<double, 3>(q_vv->name(), naux_ijk, ntno_ijk, ntno_ijk);

        ::memcpy(q_io_[ijk].data(), q_io->get_pointer(), naux_ijk * nlmo_ijk * sizeof(double));
        ::memcpy(q_jo_[ijk].data(), q_jo->get_pointer(), naux_ijk * nlmo_ijk * sizeof(double));
        ::memcpy(q_ko_[ijk].data(), q_ko->get_pointer(), naux_ijk * nlmo_ijk * sizeof(double));
        ::memcpy(q_iv_[ijk].data(), q_iv->get_pointer(), naux_ijk * ntno_ijk * sizeof(double));
        ::memcpy(q_jv_[ijk].data(), q_jv->get_pointer(), naux_ijk * ntno_ijk * sizeof(double));
        ::memcpy(q_kv_[ijk].data(), q_kv->get_pointer(), naux_ijk * ntno_ijk * sizeof(double));
        ::memcpy(q_ov_[ijk].data(), q_ov->get_pointer(), naux_ijk * nlmo_ijk * ntno_ijk * sizeof(double));
        ::memcpy(q_vv_[ijk].data(), q_vv->get_pointer(), naux_ijk * ntno_ijk * ntno_ijk * sizeof(double));

        // These three exchange matrices are used independently by the T3 -> R1
        // and T3 -> R2 passes, but neither the DF factors nor the TNO basis changes
        // during an iteration. Build them once here and share the cache.
        auto& K_cache = K_ovov_tno_cache_[ijk];
        K_cache[0] = Tensor<double, 2>("K_ivjv", ntno_ijk, ntno_ijk);
        K_cache[1] = Tensor<double, 2>("K_ivkv", ntno_ijk, ntno_ijk);
        K_cache[2] = Tensor<double, 2>("K_jvkv", ntno_ijk, ntno_ijk);
        cg::einsum("ab <- Qa ; Qb", &K_cache[0], q_iv_[ijk], q_jv_[ijk]);
        cg::einsum("ab <- Qa ; Qb", &K_cache[1], q_iv_[ijk], q_kv_[ijk]);
        cg::einsum("ab <- Qa ; Qb", &K_cache[2], q_jv_[ijk], q_kv_[ijk]);

        if (disk_ints_) {
            tno_ints_etn_.write("qov_" + std::to_string(ijk), q_ov_[ijk]);
            tno_ints_etn_.write("qvv_" + std::to_string(ijk), q_vv_[ijk]);
            q_ov_[ijk] = Tensor<double, 3>(q_ov->name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv->name(), 0, 0, 0);
        }
    } // end ijk

    if (disk_ints_) {
        tno_ints_etn_.finish_writes_and_open_readers(nthread_);
    }
}

void DLPNOCCSDT::load_qia_tno(int ijk) {
    if (disk_ints_) {
        tno_ints_etn_.read("qov_" + std::to_string(ijk), q_ov_[ijk]);
    }
}

void DLPNOCCSDT::load_qab_tno(int ijk) {
    if (disk_ints_) {
        tno_ints_etn_.read("qvv_" + std::to_string(ijk), q_vv_[ijk]);
    }
}

// Reverse each edge in the actual domain graph. P_ijk commutes with the three
// identical S factors. For AAB/BBA only the two like-spin columns are ordered.
#ifdef _OPENMP
namespace {
struct TriplesStripedLocks {
    static constexpr size_t kNumLocks = 64;
    std::array<omp_lock_t, kNumLocks> locks;
    TriplesStripedLocks() {
        for (auto& lock : locks) omp_init_lock(&lock);
    }
    ~TriplesStripedLocks() {
        for (auto& lock : locks) omp_destroy_lock(&lock);
    }
    omp_lock_t* for_ptr(const void* ptr) {
        return &locks[(reinterpret_cast<std::uintptr_t>(ptr) >> 6) % kNumLocks];
    }
};
TriplesStripedLocks& triples_striped_locks() {
    static TriplesStripedLocks pool;
    return pool;
}
}  // namespace
#endif

void DLPNOCCSDT::accumulate_lambda3_local(const SharedMatrix& Z, const Tensor<double, 3>& contribution, double scale) {
    const size_t total = contribution.size();
    double* dst = Z->get_pointer();
    const double* src = contribution.data();
#ifdef _OPENMP
    omp_lock_t* lock = triples_striped_locks().for_ptr(Z.get());
    omp_set_lock(lock);
    C_DAXPY(total, scale, src, 1, dst, 1);
    omp_unset_lock(lock);
#else
    C_DAXPY(total, scale, src, 1, dst, 1);
#endif
}

void DLPNOCCSDT::accumulate_lambda3(const SharedMatrix& Z, const Tensor<double, 3>& density,
                                   const SharedMatrix& overlap, int i, int j, int k, double scale, bool mixed_spin) {
    const int n = Z->nrow();
    const auto contribution = matmul_3d_einsums(density, overlap->transpose(), density.dim(0), n);
    const char* order = mixed_spin ? (i > j ? "bac" : "abc") : triples_perm_order(i, j, k);
    if (std::strcmp(order, "abc") == 0) {
        accumulate_lambda3_local(Z, contribution, scale);
        return;
    }
    // Perform the O(n^3) permutation outside the lock so threads do not serialize.
    Tensor<double, 3> permuted("L3_perm", n, n, n);
    cg::permute(cg::PermuteFormatString(std::string(order) + " <- abc"), 0.0, &permuted, scale, contribution);
    accumulate_lambda3_local(Z, permuted, 1.0);
}

// For the CCSDT Lagrangian see D. A. Matthews, Ph.D. dissertation, University
// of Texas at Austin (2014), Appendix B, Eqs. (B.1)-(B.3), (B.5).
// Differentiate the *local* right equations of Jiang et al. (2025),
// doi:10.1021/acs.jctc.4c01716, Eqs. (80), (87)-(90), (99)-(110).
// With fixed domains and metric-weighted L, the missing lower-rank terms are
//   d/dT1 [L2.Delta R2 + L3.(W + V)] and d/dT2 [L3.(W + V)].
// Delta R1 is independent of T1,T2. W = P(T2 rho_p - T2 rho_h), V = P(chi T3).
// Retain BOTH rho dT2 and T2 d(rho), including the T3 part of the former.
// D below denotes the derivative of L3.R3 with respect to a rho or chi block.
TriplesAdjoint::TriplesAdjoint(int spin, int spins, const std::array<int, 3>& positions, const Cube& Q_ov,
                               const Cube& Q_vv, const Matrix& F_ld, std::array<const Matrix*, 3> Q_io,
                               std::array<const Matrix*, 3> Q_iv, std::array<const Quartet*, 2> T_lm,
                               std::array<const Quartet*, 2> K_ldme)
    : s(spin), nspin(spins), o(F_ld.dim(0)), v(F_ld.dim(1)), naux(Q_ov.dim(0)), pos(positions),
      Qov(Q_ov), Qvv(Q_vv), Fld(F_ld), Qio(Q_io), Qiv(Q_iv), T(T_lm), K(K_ldme),
      dFld("dF_ld", o, v), dFad("dF_ad", v, v), dQvv("dQ_vv", naux, v, v) {
    dFld.zero();
    dFad.zero();
    dQvv.zero();
    for (int p = 0; p < 3; ++p) {
        dQio[p] = Matrix("dQ_io", naux, o);
        dQiv[p] = Matrix("dQ_iv", naux, v);
        dFli[p] = Vector("dF_li", o);
        dQio[p].zero();
        dQiv[p].zero();
        dFli[p].zero();
    }
    for (int t = 0; t < nspin; ++t) {
        dT[t] = Quartet("dT_lm", o, o, v, v);
        dT[t].zero();
    }
}

// Qc = Qiv(k) + sum_u Qov(u) T_mk(ut) occurs in both rho blocks.
// RHF replaces the spin sum with U_mk = 2 T_mk - T_mk^T.
TriplesAdjoint::Matrix TriplesAdjoint::dressed_virtual(int k, const Matrix& dQc, std::vector<TriplesAdjoint>& spins) {
    Matrix Qc = *Qiv[k];
    dQiv[k] += dQc;
    for (auto& u : spins) {
        const auto T_mk = (*u.T[s])(All, pos[k], All, All);
        auto dT_mk = u.dT[s](All, pos[k], All, All);
        const double weight = nspin == 1 ? 2.0 : 1.0;
        cg::einsum("Qc <- Qme ; mec", 1.0, &Qc, weight, u.Qov, T_mk);
        cg::einsum("mec <- Qme ; Qc", 1.0, &dT_mk, weight, u.Qov, dQc);
        if (nspin == 1) {
            cg::einsum("Qc <- Qme ; mce", 1.0, &Qc, -1.0, Qov, T_mk);
            cg::einsum("mce <- Qme ; Qc", 1.0, &dT_mk, -1.0, Qov, dQc);
        }
    }
    return Qc;
}

// Eq. (101). Only the direct and first exchange terms carry A(bc).
void TriplesAdjoint::rho_particle(int k, const Cube& D, TriplesAdjoint& t, std::vector<TriplesAdjoint>& spins) {
    const bool same = nspin == 2 && s == t.s;
    const auto T_lk = (*T[t.s])(All, pos[k], All, All);
    auto dT_lk = dT[t.s](All, pos[k], All, All);
    cg::einsum("ld <- dbc ; lbc", 1.0, &dFld, -1.0, D, T_lk);
    cg::einsum("lbc <- dbc ; ld", 1.0, &dT_lk, -1.0, D, Fld);
    Cube K_lmd("K_lmd", o, o, v);
    cg::einsum("lmd <- Qld ; Qm", &K_lmd, Qov, *t.Qio[k]);
    cg::einsum("lmbc <- lmd ; dbc", 1.0, &dT[t.s], 1.0, K_lmd, D);
    cg::einsum("lmd <- dbc ; lmbc", &K_lmd, D, *T[t.s]);
    cg::einsum("Qm <- lmd ; Qld", 1.0, &t.dQio[k], 1.0, K_lmd, Qov);

    Cube D_bc = D;
    if (same) cg::permute("dbc <- dcb", 1.0, &D_bc, -1.0, D);
    Matrix dQc("dQ_c", naux, v);
    cg::einsum("Qc <- dbc ; Qdb", &dQc, D_bc, Qvv);
    const auto Qc = t.dressed_virtual(k, dQc, spins);
    cg::einsum("Qdb <- dbc ; Qc", 1.0, &dQvv, 1.0, D_bc, Qc);
    Cube exchange("D_lbc", o, v, v);
    for (int Q = 0; Q < naux; ++Q) {
        const auto ov = Qov(Q, All, All);
        auto dV = dQvv(Q, All, All);
        cg::einsum("lbc <- ld ; dbc", &exchange, ov, D_bc);
        cg::einsum("eb <- lbc ; lec", 1.0, &dV, -1.0, exchange, T_lk);
        cg::einsum("lec <- lbc ; eb", 1.0, &dT_lk, -1.0, exchange, Qvv(Q, All, All));
        if (!same) {
            auto dVt = t.dQvv(Q, All, All);
            cg::einsum("ec <- lbc ; lbe", 1.0, &dVt, -1.0, exchange, T_lk);
            cg::einsum("lbe <- lbc ; ec", 1.0, &dT_lk, -1.0, exchange, t.Qvv(Q, All, All));
        }
    }
}

// Eq. (102). For equal spins the direct and exchange terms are antisymmetric in j,k.
void TriplesAdjoint::rho_hole(int j, int k, const Matrix& D, TriplesAdjoint& t, std::vector<TriplesAdjoint>& spins) {
    const bool same = nspin == 2 && s == t.s;
    const auto T_jk = (*T[t.s])(pos[j], pos[k], All, All);
    auto dT_jk = dT[t.s](pos[j], pos[k], All, All);
    Matrix D_ec("D_ec", v, v);
    for (int Q = 0; Q < naux; ++Q) {
        auto dV = t.dQvv(Q, All, All);
        cg::einsum("ec <- le ; lc", &D_ec, Qov(Q, All, All), D);
        cg::einsum("ed <- ec ; dc", 1.0, &dT_jk, 1.0, D_ec, t.Qvv(Q, All, All));
        cg::einsum("dc <- ec ; ed", 1.0, &dV, 1.0, D_ec, T_jk);
    }
    Cube D_Qdc("D_Qdc", naux, v, v);
    cg::einsum("Qdc <- Qld ; lc", &D_Qdc, Qov, D);
    for (int swap = 0; swap <= same; ++swap) {
        const int p = swap ? k : j, q = swap ? j : k;
        const double sign = swap ? -1.0 : 1.0;
        Matrix dQc("dQ_c", naux, v);
        cg::einsum("Qc <- Ql ; lc", 0.0, &dQc, sign, *Qio[p], D);
        const auto Qc = t.dressed_virtual(q, dQc, spins);
        cg::einsum("Ql <- lc ; Qc", 1.0, &dQio[p], sign, D, Qc);
        auto dT_mq = dT[t.s](All, pos[q], All, All);
        cg::einsum("Qm <- Qdc ; mdc", 1.0, &dQio[p], -sign, D_Qdc, (*T[t.s])(All, pos[q], All, All));
        cg::einsum("mdc <- Qdc ; Qm", 1.0, &dT_mq, -sign, D_Qdc, *Qio[p]);
        if (!same) {
            auto dT_jm = dT[t.s](pos[j], All, All, All);
            cg::einsum("Qm <- Qdc ; mdc", 1.0, &t.dQio[k], -1.0, D_Qdc, (*T[t.s])(pos[j], All, All, All));
            cg::einsum("mdc <- Qdc ; Qm", 1.0, &dT_jm, -1.0, D_Qdc, *t.Qio[k]);
        }
    }
}

// Particle-particle and hole-hole ladders. Like-spin T2 already includes exchange.
void TriplesAdjoint::ladder(const Quartet& D, TriplesAdjoint& t) {
    const double factor = nspin == 2 && s == t.s ? 0.5 : 1.0;
    cg::einsum("Qdb <- bcde ; Qec", 1.0, &dQvv, 1.0, D, t.Qvv);
    cg::einsum("Qec <- bcde ; Qdb", 1.0, &t.dQvv, 1.0, D, Qvv);
    cg::einsum("lmbc <- bcde ; ldme", 1.0, &dT[t.s], factor, D, *K[t.s]);
}

void TriplesAdjoint::ladder(int j, int k, const Matrix& D, TriplesAdjoint& t) {
    const double factor = nspin == 2 && s == t.s ? 0.5 : 1.0;
    auto dT_jk = dT[t.s](pos[j], pos[k], All, All);
    cg::einsum("Ql <- lm ; Qm", 1.0, &dQio[j], 1.0, D, *t.Qio[k]);
    cg::einsum("Qm <- lm ; Ql", 1.0, &t.dQio[k], 1.0, D, *Qio[j]);
    cg::einsum("de <- lm ; ldme", 1.0, &dT_jk, factor, D, *K[t.s]);
}

// Ring densities are ordered (l,a,d) for the direct term and (l,d,a) for exchange.
void TriplesAdjoint::exchange_ring(int i, const Cube& exchange, TriplesAdjoint& t) {
    cg::einsum("Ql <- lda ; Qda", 1.0, &dQio[i], 1.0, exchange, t.Qvv);
    cg::einsum("Qda <- lda ; Ql", 1.0, &t.dQvv, 1.0, exchange, *Qio[i]);
    // The same-spin RO ring already contains this exchange in the direct block.
    if (nspin == 2 && s == t.s) return;
    auto dT_im = dT[t.s](pos[i], All, All, All);
    cg::einsum("mea <- lda ; lemd", 1.0, &dT_im, -1.0, exchange, *K[t.s]);
}

void TriplesAdjoint::direct_ring(int i, const Cube& direct, TriplesAdjoint& t) {
    cg::einsum("Qa <- lad ; Qld", 1.0, &t.dQiv[i], 1.0, direct, Qov);
    if (nspin == 1) {
        auto dT_mi = dT[0](All, pos[i], All, All);
        cg::einsum("mea <- lad ; lemd", 1.0, &dT_mi, -1.0, direct, *K[0]);
        cg::einsum("mea <- lad ; ldme", 1.0, &dT_mi,  2.0, direct, *K[0]);
        cg::einsum("mae <- lad ; ldme", 1.0, &dT_mi, -1.0, direct, *K[0]);
    } else {
        auto dT_is = t.dT[s](pos[i], All, All, All);
        auto dT_ib = t.dT[1 - s](pos[i], All, All, All);
        cg::einsum("mae <- lad ; ldme", 1.0, &dT_is,  1.0, direct, *K[s]);
        cg::einsum("mae <- lad ; lemd", 1.0, &dT_is, -1.0, direct, *K[s]);
        cg::einsum("mae <- lad ; ldme", 1.0, &dT_ib,  1.0, direct, *K[1 - s]);
    }
}

// Reverse the one-body chi blocks and then the T1 dressing. Both RO spins
// contribute to gamma_Q, so apply its derivative after processing both blocks.
void TriplesAdjoint::singles(const Matrix& Tn, const Cube& Qvv_bare, const std::array<const Matrix*, 3>& Qio_bare,
                              Matrix& dTn, Vector& dGamma) {
    const double weight = nspin == 1 ? 2.0 : 1.0;
    for (int t = 0; t < nspin; ++t) {
        cg::einsum("lmae <- ad ; ldme", 1.0, &dT[t], -weight, dFad, *K[t]);
        if (nspin == 1) cg::einsum("lmea <- ad ; ldme", 1.0, &dT[t], 1.0, dFad, *K[t]);
    }
    for (int p = 0; p < 3; ++p) {
        for (int t = 0; t < nspin; ++t) {
            auto dT_im = dT[t](pos[p], All, All, All);
            cg::einsum("mde <- l ; ldme", 1.0, &dT_im, weight, dFli[p], *K[t]);
            if (nspin == 1) cg::einsum("med <- l ; ldme", 1.0, &dT_im, -1.0, dFli[p], *K[t]);
        }
        auto dTi = dTn(pos[p], All);
        cg::einsum("ld <- l ; d", 1.0, &dFld, 1.0, dFli[p], Tn(pos[p], All));
        cg::einsum("d <- l ; ld", 1.0, &dTi, 1.0, dFli[p], Fld);
        cg::einsum("Q <- Ql ; l", 1.0, &dGamma, weight, *Qio_bare[p], dFli[p]);
        Matrix dQa("dQ_a", naux, v);
        cg::einsum("Qa <- Qla ; l", &dQa, Qov, dFli[p]);
        cg::einsum("ma <- Qm ; Qa", 1.0, &dTn, -1.0, *Qio_bare[p], dQa);

        cg::einsum("la <- Qa ; Ql", 1.0, &dTn, -1.0, dQiv[p], *Qio[p]);
        cg::einsum("Ql <- Qa ; la", 1.0, &dQio[p], -1.0, dQiv[p], Tn);
        cg::einsum("b <- Qa ; Qab", 1.0, &dTi, 1.0, dQiv[p], Qvv_bare);
        cg::einsum("b <- Ql ; Qlb", 1.0, &dTi, 1.0, dQio[p], Qov);
    }
    cg::einsum("lb <- Qab ; Qla", 1.0, &dTn, -1.0, dQvv, Qov);
    cg::einsum("ma <- ad ; md", 1.0, &dTn, -1.0, dFad, Fld);
    cg::einsum("md <- ad ; ma", 1.0, &dFld, -1.0, dFad, Tn);
    cg::einsum("Q <- Qad ; ad", 1.0, &dGamma, weight, Qvv_bare, dFad);
    cg::einsum("Q <- Qld ; ld", 1.0, &dGamma, weight, Qov, dFld);
    Cube dQam("dQ_am", naux, v, o), dQlm("dQ_lm", naux, o, o);
    cg::einsum("Qam <- ad ; Qmd", &dQam, dFad, Qov);
    cg::einsum("Qlm <- ld ; Qmd", &dQlm, dFld, Qov);
    cg::einsum("me <- Qam ; Qae", 1.0, &dTn, -1.0, dQam, Qvv_bare);
    cg::einsum("me <- Qlm ; Qle", 1.0, &dTn, -1.0, dQlm, Qov);
}

void DLPNOCCSDT::compute_lambda3(const std::vector<SharedMatrix>& lambda_ia,
                                 const std::vector<SharedMatrix>& lambda_iajb,
                                 const std::vector<SharedMatrix>& lambda_iajbkc,
                                 std::vector<SharedMatrix>& Z_iajbkc) {
    // Eq. (90) is self-adjoint. Apply it once per pair before the TNO projections.
    std::vector<SharedMatrix> L_iajb(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const int ji = ij_to_ji_[ij];
        auto L = lambda_iajb[ij]->clone();
        L->add(lambda_iajb[ji]->transpose());
        auto Lt = L->transpose();
        L->scale(2.0 / 3.0);
        L->axpy(1.0 / 3.0, Lt);
        L_iajb[ij] = L;
    }
    contract_triples_doubles(nullptr, lambda_ia, L_iajb, &Z_iajbkc);
    compute_R_iajbkc(Z_iajbkc, &lambda_iajbkc);

    // Same redundant-direction removal as for the right triples, plus
    // projection onto the symmetric subspace (a <-> b for i == j, b <-> c for
    // j == k) so reverse-mode accumulation on unique triplets stays exact.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ijk_to_i_j_k_.size(); ++ijk) {
        const auto [i, j, k] = ijk_to_i_j_k_[ijk];
        const int n = n_tno_[ijk];
        if (!n) continue;
        Tensor<double, 3> Z("Z_iajbkc", n, n, n);
        const size_t bytes = static_cast<size_t>(n) * n * n * sizeof(double);
        ::memcpy(Z.data(), Z_iajbkc[ijk]->get_pointer(), bytes);
        if (i == j || j == k) {
            Tensor<double, 3> Z_sym("Z_sym", n, n, n);
            cg::permute("abc <- abc", 0.0, &Z_sym, 0.5, Z);
            if (i == j) {
                cg::permute("abc <- bac", 1.0, &Z_sym, 0.5, Z);
            } else {
                cg::permute("abc <- acb", 1.0, &Z_sym, 0.5, Z);
            }
            Z = std::move(Z_sym);
        }
        Z = triples_spin_desummation(triples_spin_summation(Z));
        ::memcpy(Z_iajbkc[ijk]->get_pointer(), Z.data(), bytes);
    }
}
void DLPNOCCSDT::compute_R_ia_triples(std::vector<SharedMatrix>& R_ia, std::vector<std::vector<SharedMatrix>>& R_ia_buffer) {

    const size_t naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Start from the CCSD part, then add the canonical T3 term of manuscript Eq. (32)
    // in its domain-projected form, Eq. (80) and Algorithm 1.
    DLPNOCCSD::compute_R_ia(R_ia, R_ia_buffer);

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (int i = 0; i < naocc; ++i) {
            R_ia_buffer[thread][i]->zero();
        } // end thread
    } // end i

    // Loop over unique triplets as prescribed by DLPNO-CCSDT Algorithm 1.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        double prefactor = 1.0;
        if (i == j || j == k) {
            prefactor = 0.5;
        }

        const auto& K_cache = K_ovov_tno_cache_[ijk];
        const std::array<int, 3> output_lmos = {i, j, k};

        std::array<Tensor<double, 1>, 3> R_ia_cont;
        for (int p = 0; p < 3; ++p) {
            R_ia_cont[p] = Tensor<double, 1>("R_ia_cont", ntno_ijk);
        }
        cg::einsum("a <- abc ; bc", 0.0, &R_ia_cont[0], prefactor, U_iajbkc_[ijk], K_cache[2]);
        cg::einsum("b <- abc ; ac", 0.0, &R_ia_cont[1], prefactor, U_iajbkc_[ijk], K_cache[1]);
        cg::einsum("c <- abc ; ab", 0.0, &R_ia_cont[2], prefactor, U_iajbkc_[ijk], K_cache[0]);

        for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
            const int out_i = output_lmos[perm_idx];
            const int ii = i_j_to_ij_[out_i][out_i];
            auto S = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[ii]);
            auto S_ijk_ii = linalg::triplet(X_tno_[ijk], S, X_pno_[ii], true, false, false);

            auto R_ia_psi = std::make_shared<Matrix>(ntno_ijk, 1);
            ::memcpy(R_ia_psi->get_pointer(), R_ia_cont[perm_idx].data(), ntno_ijk * sizeof(double));
            R_ia_buffer[thread][out_i]->add(linalg::doublet(S_ijk_ii, R_ia_psi, true, false));
        }

    } // end ijk

    // Flush buffers
#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        for (int thread = 0; thread < nthread_; ++thread) {
            R_ia[i]->add(R_ia_buffer[thread][i]);
        } // end thread
    } // end i
}

void DLPNOCCSDT::compute_R_iajb_triples(std::vector<SharedMatrix>& R_iajb, std::vector<SharedMatrix>& Rn_iajb,
                                        std::vector<std::vector<SharedMatrix>>& R_iajb_buffer) {

    const size_t n_lmo_pairs = ij_to_i_j_.size();

    // Start from the CCSD part, then add the canonical T3 terms of manuscript Eq. (33)
    // and apply Eq. (34) through the local contractions in Eqs. (87)-(90), Algorithm 2.
    DLPNOCCSD::compute_R_iajb(R_iajb, Rn_iajb);

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij]->zero();
        } // end thread
    } // end i

    contract_triples_doubles(&R_iajb_buffer, {}, {}, nullptr);
    // Apply the spin-adapted pair permutation of DLPNO Eq. (90), corresponding to
    // the canonical permutation operator in Eq. (34), while flushing the buffers.
#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        int ji = ij_to_ji_[ij];
        for (int thread = 0; thread < nthread_; ++thread) {
            auto cont_a = R_iajb_buffer[thread][ij]->clone();
            cont_a->scale(2.0 / 3.0);
            auto cont_b = R_iajb_buffer[thread][ji]->transpose();
            cont_b->scale(2.0 / 3.0);
            auto cont_c = R_iajb_buffer[thread][ij]->transpose();
            cont_c->scale(1.0 / 3.0);
            auto cont_d = R_iajb_buffer[thread][ji]->clone();
            cont_d->scale(1.0 / 3.0);

            // Add all contributions
            R_iajb[ij]->add(cont_a);
            R_iajb[ij]->add(cont_b);
            R_iajb[ij]->add(cont_c);
            R_iajb[ij]->add(cont_d);
        } // end thread
    } // end ij
}

// Share the T1-dressed integrals and overlap construction in both directions.
void DLPNOCCSDT::contract_triples_doubles(std::vector<std::vector<SharedMatrix>>* R_iajb_buffer,
                                          const std::vector<SharedMatrix>& lambda_ia,
                                          const std::vector<SharedMatrix>& lambda_iajb,
                                          std::vector<SharedMatrix>* Z_iajbkc) {
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    // Loop over unique triplets as prescribed by DLPNO-CCSDT Algorithm 2.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();
        const int ntno_ijk = n_tno_[ijk];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Buffers
        Tensor<double, 2> R_iajb_cont_a("R_iajb_cont_a", n_tno_[ijk], n_tno_[ijk]);
        Tensor<double, 3> R_iajb_cont_b("R_iajb_cont_b", nlmo_ijk, n_tno_[ijk], n_tno_[ijk]);
        SharedMatrix psi_buffer = std::make_shared<Matrix>(n_tno_[ijk], n_tno_[ijk]);

        double prefactor = 1.0;
        if (i == j || j == k) {
            prefactor = 0.5;
        }

        // Read integrals when disk-backed storage is enabled.
        if (disk_ints_) {
            load_qia_tno(ijk);
            load_qab_tno(ijk);
        }

        // => (i l_{ijk} | j b_{ijk}) and (i a_{ijk} | l_{ijk} d_{ijk}) integrals <= //
        Tensor<double, 2> K_iojv("K_iojv", nlmo_ijk, ntno_ijk);
        Tensor<double, 2> K_joiv("K_joiv", nlmo_ijk, ntno_ijk);
        Tensor<double, 2> K_jokv("K_jokv", nlmo_ijk, ntno_ijk);
        Tensor<double, 2> K_kojv("K_kojv", nlmo_ijk, ntno_ijk);
        Tensor<double, 2> K_iokv("K_iokv", nlmo_ijk, ntno_ijk);
        Tensor<double, 2> K_koiv("K_koiv", nlmo_ijk, ntno_ijk);
        Tensor<double, 3> K_ivov("K_ivov", nlmo_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 3> K_jvov("K_jvov", nlmo_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 3> K_kvov("K_kvov", nlmo_ijk, ntno_ijk, ntno_ijk);
        cg::einsum("la <- Ql ; Qa", &K_iojv, q_io_[ijk], q_jv_[ijk]);
        cg::einsum("la <- Ql ; Qa", &K_joiv, q_jo_[ijk], q_iv_[ijk]);
        cg::einsum("la <- Ql ; Qa", &K_jokv, q_jo_[ijk], q_kv_[ijk]);
        cg::einsum("la <- Ql ; Qa", &K_kojv, q_ko_[ijk], q_jv_[ijk]);
        cg::einsum("la <- Ql ; Qa", &K_iokv, q_io_[ijk], q_kv_[ijk]);
        cg::einsum("la <- Ql ; Qa", &K_koiv, q_ko_[ijk], q_iv_[ijk]);
        cg::einsum("mab <- Qma ; Qb", &K_ivov, q_ov_[ijk], q_iv_[ijk]);
        cg::einsum("mab <- Qma ; Qb", &K_jvov, q_ov_[ijk], q_jv_[ijk]);
        cg::einsum("mab <- Qma ; Qb", &K_kvov, q_ov_[ijk], q_kv_[ijk]);

        // => (i a_{ijk} | j b_{ijk}) integrals <= //
        // Reuse the iteration-invariant cache shared with the T3 -> R1 pass.
        const auto& K_cache = K_ovov_tno_cache_[ijk];

        // The (ia|bc), (ja|bc), and (ka|bc) contributions are consumed in
        // streamed DF form below.  Avoid three resident ntno^3 integral cubes.

        // Form the extended domain used for TNO overlaps.
        std::vector<int> triplet_ext_domain = merge_lists(merge_lists(lmopair_to_paos_[ij], lmopair_to_paos_[jk]), lmopair_to_paos_[ik]);

        for (const int l : lmotriplet_to_lmos_[ijk]) {
            int il = i_j_to_ij_[i][l], jl = i_j_to_ij_[j][l], kl = i_j_to_ij_[k][l];
            triplet_ext_domain = merge_lists(triplet_ext_domain, merge_lists(merge_lists(lmopair_to_paos_[il],
                                    lmopair_to_paos_[jl]), lmopair_to_paos_[kl]));

        } // end l

        // Semi-direct TNO overlap algorithm
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], triplet_ext_domain);
        S_ijk = linalg::doublet(X_tno_[ijk], S_ijk, true, false);

        std::unordered_map<int, SharedMatrix> tno_to_pno_overlap;

        Tensor<double, 3> L_ijk;
        if (Z_iajbkc) {
            // J_13^T lambda_1, Jiang Eq. (80). U = M T and M^T = M.
            L_ijk = Tensor<double, 3>("dL/dU_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
            constexpr std::array<const char*, 3> singles = {"abc <- a ; bc", "abc <- b ; ac", "abc <- c ; ab"};
            const std::array<int, 3> occ = {i, j, k};
            for (int p = 0; p < 3; ++p) {
                const int o = occ[p], oo = i_j_to_ij_[o][o];
                auto S = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[oo]);
                auto S_ijk_oo = linalg::triplet(X_tno_[ijk], S, X_pno_[oo], true, false, false);
                auto L_o = linalg::doublet(S_ijk_oo, lambda_ia[o]);
                TensorView<double, 1> L_a(L_o->get_pointer(), Dim<1>{ntno_ijk});
                cg::einsum(cg::EinsumFormatString(singles[p]), p == 0 ? 0.0 : 1.0, &L_ijk, prefactor, L_a, K_cache[2 - p]);
            }
        }
        if (Z_iajbkc) {
            dT_n_ijk_[ijk] = Tensor<double, 2>("dT_n", nlmo_ijk, ntno_ijk);
            dT_n_ijk_[ijk].zero();
        }
        // => F_kc contribution: DLPNO Eq. (87), from canonical Eq. (33) <= //

        std::vector<std::tuple<int, int, int>> P_S = {std::make_tuple(i, j, k), std::make_tuple(i, k, j), std::make_tuple(j, k, i)};
        std::array<const Tensor<double, 3>*, 3> K_kvov_fock = {&K_kvov, &K_jvov, &K_ivov};
        constexpr std::array<const char*, 3> fock_u_specs = {"ab <- abc ; c", "ab <- acb ; c", "ab <- cab ; c"};

        for (int idx = 0; idx < P_S.size(); ++idx) {
            auto &[i, j, k] = P_S[idx];
            int ij = i_j_to_ij_[i][j];

            // F_kc = f_kc + [2(kc|ld) - (kd|lc)] t_l^d, including the bare
            // occupied-virtual term required away from Hartree-Fock orbitals.
            Tensor<double, 1> Fkc("Fkc", ntno_ijk);
            auto F_bare = linalg::doublet(submatrix_rows_and_cols(
                *F_lmo_pao_, std::vector<int>{k}, lmotriplet_to_paos_[ijk]), X_tno_[ijk]);
            ::memcpy(Fkc.data(), F_bare->get_pointer(), static_cast<size_t>(ntno_ijk) * sizeof(double));
            cg::einsum("c <- ldc ; ld", 1.0, &Fkc,  2.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);
            cg::einsum("c <- lcd ; ld", 1.0, &Fkc, -1.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);

            SharedMatrix& S_ijk_ij = tno_to_pno_overlap[ij];
            if (!S_ijk_ij) {
                const auto paos_ij = index_list(triplet_ext_domain, lmopair_to_paos_[ij]);
                S_ijk_ij = linalg::doublet(submatrix_cols(*S_ijk, paos_ij), X_pno_[ij]);
            }
            if (Z_iajbkc) {
                constexpr std::array<const char*, 3> fock = {"abc <- ab ; c", "acb <- ab ; c", "cab <- ab ; c"};
                auto L_ij = linalg::triplet(S_ijk_ij, lambda_iajb[ij], S_ijk_ij, false, false, true);
                TensorView<double, 2> L_ab(L_ij->get_pointer(), Dim<2>{ntno_ijk, ntno_ijk});
                cg::einsum(cg::EinsumFormatString(fock[idx]), 1.0, &L_ijk, prefactor, L_ab, Fkc);
                // L2.d(Delta R2)/dT1, Eq. (87). U3 is held fixed.
                constexpr std::array<const char*, 3> density = {"c <- ab ; abc", "c <- ab ; acb", "c <- ab ; cab"};
                Tensor<double, 1> dFkc("dF_kc", ntno_ijk);
                cg::einsum(cg::EinsumFormatString(density[idx]), &dFkc, L_ab, U_iajbkc_[ijk]);
                cg::einsum("ld <- c ; ldc", 1.0, &dT_n_ijk_[ijk], 2.0 * prefactor, dFkc, *K_kvov_fock[idx]);
                cg::einsum("ld <- c ; lcd", 1.0, &dT_n_ijk_[ijk], -prefactor, dFkc, *K_kvov_fock[idx]);
                continue;
            }
            cg::einsum(cg::EinsumFormatString(fock_u_specs[idx]), 0.0, &R_iajb_cont_a, prefactor, U_iajbkc_[ijk], Fkc);
            ::memcpy(psi_buffer->get_pointer(), R_iajb_cont_a.data(), n_tno_[ijk] * n_tno_[ijk] * sizeof(double));
            (*R_iajb_buffer)[thread][ij]->add(linalg::triplet(S_ijk_ij, psi_buffer, S_ijk_ij, true, false, false));
        }

        // => (db|kc) and (jl|kc) contributions: DLPNO Eqs. (88)-(89), canonical Eq. (33) <= //
        std::vector<std::tuple<int, int, int>> perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                        std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                        std::make_tuple(k, i, j), std::make_tuple(k, j, i)};

        std::array<const Tensor<double, 2>*, 6> K_jokv_list = {
            &K_jokv, &K_kojv, &K_iokv, &K_koiv, &K_iojv, &K_joiv};
        constexpr std::array<int, 6> K_cache_component = {2, 2, 1, 1, 0, 0};
        constexpr std::array<bool, 6> K_cache_transposed = {false, true, false, true, false, true};
        std::array<const Tensor<double, 3>*, 6> K_kvov_list = {
            &K_kvov, &K_jvov, &K_kvov, &K_ivov, &K_jvov, &K_ivov};
        constexpr std::array<const char*, 6> U_perm_labels = {"abc", "acb", "bac", "cab", "bca", "cba"};
        constexpr std::array<int, 6> U_q_component = {2, 1, 2, 0, 1, 0};
        constexpr std::array<bool, 6> U_q_transposed = {false, false, true, false, true, true};

        // Pre-contract U_iajbkc_[ijk] with q_iv/q_jv/q_kv once so U3 is streamed
        // once for all 6 permutations instead of 6 separate auxiliary loops.
        std::array<Tensor<double, 3>, 3> U_q = {
            Tensor<double, 3>("U_q_i", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("U_q_j", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("U_q_k", naux_ijk, ntno_ijk, ntno_ijk),
        };
        if (Z_iajbkc) {
            for (auto& L_q : U_q) L_q.zero();
        } else {
            cg::einsum("Qab <- cab ; Qc", &U_q[0], U_iajbkc_[ijk], q_iv_[ijk]);
            cg::einsum("Qab <- acb ; Qc", &U_q[1], U_iajbkc_[ijk], q_jv_[ijk]);
            cg::einsum("Qab <- abc ; Qc", &U_q[2], U_iajbkc_[ijk], q_kv_[ijk]);
        }

        for (int idx = 0; idx < perms.size(); ++idx) {
            auto &[i, j, k] = perms[idx];
            int ij = i_j_to_ij_[i][j];
            const char* u_lbl = U_perm_labels[idx];

            // (T1-dressed integral g_jlkc): (jl|kc)_t1 = (jl|kc) + (jd|kc)t_{l}^{d}
            Tensor<double, 2> g_jlkc = *K_jokv_list[idx];
            const auto& K_ovov = K_cache[K_cache_component[idx]];
            cg::einsum(K_cache_transposed[idx] ? cg::EinsumFormatString("lc <- cd ; ld")
                                               : cg::EinsumFormatString("lc <- dc ; ld"),
                       1.0, &g_jlkc, 1.0, K_ovov, T_n_ijk_[ijk]);

            if (Z_iajbkc) {
                // Reverse the OVVV and OOOV terms of Eqs. (88)-(89).
                const std::string abc(u_lbl);
                auto& S_ij = tno_to_pno_overlap[ij];
                if (!S_ij) {
                    const auto paos_ij = index_list(triplet_ext_domain, lmopair_to_paos_[ij]);
                    S_ij = linalg::doublet(submatrix_cols(*S_ijk, paos_ij), X_pno_[ij]);
                }
                auto L_ij = linalg::triplet(S_ij, lambda_iajb[ij], S_ij, false, false, true);
                TensorView<double, 2> L_ad(L_ij->get_pointer(), Dim<2>{ntno_ijk, ntno_ijk});
                cg::einsum(U_q_transposed[idx] ? cg::EinsumFormatString("Qba <- ad ; Qdb") : cg::EinsumFormatString("Qab <- ad ; Qdb"),
                           1.0, &U_q[U_q_component[idx]], prefactor, L_ad, q_vv_[ijk]);
                Tensor<double, 2> L_al("L_al", ntno_ijk, nlmo_ijk);
                cg::einsum("al <- ad ; ld", &L_al, L_ad, T_n_ijk_[ijk]);
                cg::einsum(cg::EinsumFormatString(abc + " <- al ; lbc"), 1.0, &L_ijk, -prefactor, L_al, *K_kvov_list[idx]);
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int il = i_j_to_ij_[i][lmotriplet_to_lmos_[ijk][l_ijk]];
                    auto& S_il = tno_to_pno_overlap[il];
                    if (!S_il) {
                        const auto paos_il = index_list(triplet_ext_domain, lmopair_to_paos_[il]);
                        S_il = linalg::doublet(submatrix_cols(*S_ijk, paos_il), X_pno_[il]);
                    }
                    auto L_il = linalg::triplet(S_il, lambda_iajb[il], S_il, false, false, true);
                    ::memcpy(&R_iajb_cont_b(l_ijk, 0, 0), L_il->get_pointer(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                cg::einsum(cg::EinsumFormatString(abc + " <- lab ; lc"), 1.0, &L_ijk, -prefactor, R_iajb_cont_b, g_jlkc);
                cg::einsum(cg::EinsumFormatString("al <- " + abc + " ; lbc"), &L_al, U_iajbkc_[ijk], *K_kvov_list[idx]);
                cg::einsum("ld <- ad ; al", 1.0, &dT_n_ijk_[ijk], -prefactor, L_ad, L_al);
                cg::einsum(cg::EinsumFormatString("lc <- " + abc + " ; lab"), &g_jlkc, U_iajbkc_[ijk], R_iajb_cont_b);
                cg::einsum(K_cache_transposed[idx] ? cg::EinsumFormatString("ld <- lc ; cd")
                                                   : cg::EinsumFormatString("ld <- lc ; dc"),
                           1.0, &dT_n_ijk_[ijk], -prefactor, g_jlkc, K_ovov);
                continue;
            }
            // (jl|kc) contribution directly from unpermuted U_iajbkc_[ijk]
            cg::einsum(cg::EinsumFormatString(std::string("lab <- ") + u_lbl + " ; lc"),
                       0.0, &R_iajb_cont_b, prefactor, U_iajbkc_[ijk], g_jlkc);

            // Bare DF (db|kc) contribution from pre-contracted U_q
            cg::einsum(U_q_transposed[idx] ? cg::EinsumFormatString("ad <- Qba ; Qdb")
                                           : cg::EinsumFormatString("ad <- Qab ; Qdb"),
                       0.0, &R_iajb_cont_a, prefactor, U_q[U_q_component[idx]], q_vv_[ijk]);

            // T1 dressing of the first virtual integral index, as in manuscript
            // Eq. (26) and DLPNO Algorithm 2: (db|kc)_t1 = (db|kc) - (lb|kc)t_l^d.
            // This is intentionally different from the second-index q_vv_t1
            // convention used later in the R3 implementation. Contract (b,c) first
            // and finish with one GEMM over l.
            Tensor<double, 2> U_al("U_al", ntno_ijk, nlmo_ijk);
            cg::einsum(cg::EinsumFormatString(std::string("al <- ") + u_lbl + " ; lbc"),
                       &U_al, U_iajbkc_[ijk], *K_kvov_list[idx]);
            cg::einsum("ad <- al ; ld", 1.0, &R_iajb_cont_a, -prefactor, U_al, T_n_ijk_[ijk]);

            // Copy into a Psi4 Matrix for the subsequent Matrix-based basis transformation.
            ::memcpy(psi_buffer->get_pointer(), R_iajb_cont_a.data(), n_tno_[ijk] * n_tno_[ijk] * sizeof(double));

            SharedMatrix& S_ijk_ij = tno_to_pno_overlap[ij];
            if (!S_ijk_ij) {
                const auto paos_ij = index_list(triplet_ext_domain, lmopair_to_paos_[ij]);
                S_ijk_ij = linalg::doublet(submatrix_cols(*S_ijk, paos_ij), X_pno_[ij]);
            }
            (*R_iajb_buffer)[thread][ij]->add(linalg::triplet(S_ijk_ij, psi_buffer, S_ijk_ij, true, false, false));

            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmotriplet_to_lmos_[ijk][l_ijk];
                int il = i_j_to_ij_[i][l];
                // Flush il buffer
                ::memcpy(psi_buffer->get_pointer(), &(R_iajb_cont_b)(l_ijk, 0, 0), n_tno_[ijk] * n_tno_[ijk] * sizeof(double));

                SharedMatrix& S_ijk_il = tno_to_pno_overlap[il];
                if (!S_ijk_il) {
                    const auto paos_il = index_list(triplet_ext_domain, lmopair_to_paos_[il]);
                    S_ijk_il = linalg::doublet(submatrix_cols(*S_ijk, paos_il), X_pno_[il]);
                }
                (*R_iajb_buffer)[thread][il]->subtract(linalg::triplet(S_ijk_il, psi_buffer, S_ijk_il, true, false, false));
            } // end l_ijk
        } // end perms

        if (Z_iajbkc) {
            cg::einsum("cab <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[0], q_iv_[ijk]);
            cg::einsum("acb <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[1], q_jv_[ijk]);
            cg::einsum("abc <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[2], q_kv_[ijk]);
            const auto Z = triples_spin_summation(L_ijk);
            ::memcpy((*Z_iajbkc)[ijk]->get_pointer(), Z.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * ntno_ijk * sizeof(double));
        }
        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }

    } // end ijk

}

void DLPNOCCSDT::rho_dbck_contribution(std::vector<Tensor<double, 3>>& rho_dbck_cont,
                                       std::vector<SharedMatrix>* Z_iajbkc) {

    // This helper extracts the most expensive cross-domain term implied by rho_k(d,b,c),
    // manuscript Eq. (101) (canonical counterpart: Eqs. (41)-(42)). In SI Algorithm S3,
    // it is the triples-amplitude contraction in the final update of rho_k. Forming that
    // contribution once in the diagonal PNO domain of k and projecting it into each TNO
    // domain avoids repeating the same contraction for every target triplet. This is an
    // algebraic factorization of the published term, not a separate approximation.

    const int naocc = i_j_to_ij_.size();


#pragma omp parallel for
    for (int k = 0; k < naocc; ++k) {
        int kk = i_j_to_ij_[k][k];
        const int nlmo_k = lmopair_to_lmos_[kk].size();
        const int naux_k = lmopair_to_ribfs_[kk].size();
        const int npno_k = n_pno_[kk];


        std::vector<SharedMatrix> q_ov_k = QIA_PNO(kk);

        // Pack B_Q^{me} once with (Q,e) contiguous for every m.  The old
        // implementation materialized every (me|nf) block at once, requiring
        // nlmo^2*npno^2 doubles.  Each (m,l) slice below is instead one GEMM
        // B_m^T B_l and is consumed immediately.
        Tensor<double, 3> q_mqe("q_mqe", nlmo_k, naux_k, npno_k);
        for (int q_k = 0; q_k < naux_k; ++q_k) {
            for (int m_k = 0; m_k < nlmo_k; ++m_k) {
                ::memcpy(&q_mqe(m_k, q_k, 0), q_ov_k[q_k]->pointer()[m_k],
                         static_cast<size_t>(npno_k) * sizeof(double));
            }
        }
        q_ov_k.clear();

        for (int m_k = 0; m_k < nlmo_k; ++m_k) {
            int m = lmopair_to_lmos_[kk][m_k];
            for (int l_k = 0; l_k < nlmo_k; ++l_k) {
                int l = lmopair_to_lmos_[kk][l_k];

                const int mlk = domain_index(i_j_k_to_ijk_, triplet_key(m, l, k, naocc));
                if (mlk == -1) continue;

                // (2 t_{mlk}^{ebc} - t_{mlk}^{cbe} - t_{mlk}^{bec})
                auto S_mlk_k = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[mlk], lmopair_to_paos_[kk]);
                S_mlk_k = linalg::triplet(X_tno_[mlk], S_mlk_k, X_pno_[kk], true, false, false);

                Tensor<double, 2> g_ed("(me|ld)", npno_k, npno_k);
                TensorView<double, 2> q_m = q_mqe(m_k, All, All);
                TensorView<double, 2> q_l = q_mqe(l_k, All, All);
                cg::einsum("ed <- Qe ; Qd", &g_ed, q_m, q_l);
                if (Z_iajbkc) {
                    Tensor<double, 3> D_ebc("D_ebc", npno_k, npno_k, npno_k);
                    cg::einsum("ebc <- ed ; dbc", &D_ebc, g_ed, rho_dbck_cont[k]);
                    Tensor<double, 3> L_mlk("L_mlk", npno_k, npno_k, npno_k);
                    cg::permute("abc <- abc", 0.0, &L_mlk, -2.0, D_ebc);
                    cg::permute("abc <- bac", 1.0, &L_mlk,  1.0, D_ebc);
                    cg::permute("abc <- cba", 1.0, &L_mlk,  1.0, D_ebc);
                    accumulate_lambda3((*Z_iajbkc)[mlk], L_mlk, S_mlk_k->transpose(), m, l, k);
                    continue;
                }
                Tensor<double, 3> T_mlk = matmul_3d_permuted(
                    T_iajbkc_clone_[mlk], S_mlk_k->transpose(), n_tno_[mlk], n_pno_[kk], m, l, k);
                Tensor<double, 3> Z_mlk("Z_mlk", npno_k, npno_k, npno_k);
                cg::permute("abc <- abc", 0.0, &Z_mlk,  2.0, T_mlk);
                cg::permute("abc <- bac", 1.0, &Z_mlk, -1.0, T_mlk);
                cg::permute("abc <- cba", 1.0, &Z_mlk, -1.0, T_mlk);

                cg::einsum("dbc <- ed ; ebc", 1.0, &rho_dbck_cont[k], -1.0, g_ed, Z_mlk);
            } // end m_ijk
        } // end l_ijk
    } // end k

}

void DLPNOCCSDT::compute_R_iajbkc(std::vector<SharedMatrix>& R_iajbkc,
                                  const std::vector<SharedMatrix>* lambda_iajbkc) {

    const size_t naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Compute the reusable part of rho_k(d,b,c), manuscript Eq. (101) / SI Algorithm S3.
    // During Lambda iterations T2 and T3 are stationary, so reuse rho_dbck_cont_lambda_
    // built once in initialize_lambda3() instead of recomputing it every iteration.
    std::vector<Tensor<double, 3>> rho_dbck_cont_local;
    std::vector<Tensor<double, 3>> D_dbck_cont;
    if (lambda_iajbkc) {
        D_dbck_cont.resize(naocc);
#pragma omp parallel for
        for (int k = 0; k < naocc; ++k) {
            const int n = n_pno_[i_j_to_ij_[k][k]];
            D_dbck_cont[k] = Tensor<double, 3>("D_dbck_cont", n, n, n);
            D_dbck_cont[k].zero();
        }
    } else {
        rho_dbck_cont_local.resize(naocc);
#pragma omp parallel for
        for (int k = 0; k < naocc; ++k) {
            const int n = n_pno_[i_j_to_ij_[k][k]];
            rho_dbck_cont_local[k] = Tensor<double, 3>("rho_dbck_cont", n, n, n);
            rho_dbck_cont_local[k].zero();
        }
        rho_dbck_contribution(rho_dbck_cont_local, nullptr);
    }
    const auto& rho_dbck_cont = lambda_iajbkc ? rho_dbck_cont_lambda_ : rho_dbck_cont_local;

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int ntno_ijk = n_tno_[ijk];
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();

        const auto& R_ijk = R_iajbkc[ijk];
        if (!lambda_iajbkc) R_ijk->zero();

        // Read integrals when disk-backed storage is enabled.
        if (disk_ints_) {
            load_qia_tno(ijk);
            load_qab_tno(ijk);
        }

        // Form extended domain for overlap integrals
        std::vector<int> triplet_ext_domain = merge_lists(merge_lists(lmopair_to_paos_[ij], lmopair_to_paos_[jk]), lmopair_to_paos_[ik]);

        for (const int m : lmotriplet_to_lmos_[ijk]) {
            int mi = i_j_to_ij_[m][i], mj = i_j_to_ij_[m][j], mk = i_j_to_ij_[m][k];

            triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mi]);
            triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mj]);
            triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mk]);

            const int mjk = domain_index(i_j_k_to_ijk_, triplet_key(m, j, k, naocc));
            if (mjk != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mjk]);
            } // end if

            const int imk = domain_index(i_j_k_to_ijk_, triplet_key(i, m, k, naocc));
            if (imk != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[imk]);
            } // end if

            const int ijm = domain_index(i_j_k_to_ijk_, triplet_key(i, j, m, naocc));
            if (ijm != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ijm]);
            } // end if

            for (const int l : lmotriplet_to_lmos_[ijk]) {
                int li = i_j_to_ij_[l][i], lj = i_j_to_ij_[l][j], lk = i_j_to_ij_[l][k], ml = i_j_to_ij_[m][l];
                if (ml == -1) continue;

                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[li]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[lj]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[lk]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[ml]);

                const int mli = domain_index(i_j_k_to_ijk_, triplet_key(m, l, i, naocc));
                if (mli != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mli]);
                } // end if

                const int mlj = domain_index(i_j_k_to_ijk_, triplet_key(m, l, j, naocc));
                if (mlj != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mlj]);
                } // end if

                const int mlk = domain_index(i_j_k_to_ijk_, triplet_key(m, l, k, naocc));
                if (mlk != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mlk]);
                }
            } // end l
        } // end m

        // Semi-direct computation of TNOs
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], triplet_ext_domain);
        S_ijk = linalg::doublet(X_tno_[ijk], S_ijk, true, false);

        std::array<int, 3> ijk_idx = {i, j, k};
        std::array<const Tensor<double, 2>*, 3> q_io_list = {&q_io_[ijk], &q_jo_[ijk], &q_ko_[ijk]};
        std::array<const Tensor<double, 2>*, 3> q_iv_list = {&q_iv_[ijk], &q_jv_[ijk], &q_kv_[ijk]};

        std::vector<Tensor<double, 1>> T_i_list(3);
        std::vector<Tensor<double, 2>> q_io_t1_list(3);
        std::vector<Tensor<double, 2>> q_iv_t1_list(3);
        std::vector<Tensor<double, 1>> F_li_list(3); // F_li, F_lj, F_lk

        for (int idx = 0; idx < 3; ++idx) {
            int o = ijk_idx[idx];
            auto o_ijk = std::find(lmotriplet_to_lmos_[ijk].begin(), lmotriplet_to_lmos_[ijk].end(), o) - lmotriplet_to_lmos_[ijk].begin();
            T_i_list[idx] = Tensor<double, 1>("T_i", ntno_ijk);
            ::memcpy(T_i_list[idx].data(), &(T_n_ijk_[ijk])(o_ijk, 0), ntno_ijk * sizeof(double));
            q_iv_t1_list[idx] = *q_iv_list[idx];
            q_io_t1_list[idx] = *q_io_list[idx];

            F_li_list[idx] = Tensor<double, 1>("F_li", nlmo_ijk);
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                F_li_list[idx](l_ijk) = (*F_lmo_)(lmotriplet_to_lmos_[ijk][l_ijk], o);
            }
        }

        // Bare F_ld and F_ad before T1-dressing
        Tensor<double, 3> q_vv_t1 = q_vv_[ijk];
        Tensor<double, 1> gamma_Q("gamma_Q", naux_ijk);
        Tensor<double, 2> F_ld("F_ld", nlmo_ijk, ntno_ijk);
        {
            auto F_bare = linalg::doublet(submatrix_rows_and_cols(
                *F_lmo_pao_, lmotriplet_to_lmos_[ijk], lmotriplet_to_paos_[ijk]), X_tno_[ijk]);
            ::memcpy(F_ld.data(), F_bare->get_pointer(), static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double));
        }
        Tensor<double, 2> F_ad("F_ad", ntno_ijk, ntno_ijk);
        F_ad.zero();
        for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
            F_ad(a_ijk, a_ijk) = (*e_tno_[ijk])(a_ijk);
        }

        // => DF T1-dressing (Eqs. (20)-(26), Alg. S1) and dressed Fock build (Eqs. (27)-(31), Alg. S2) <= //
        {
            cg::Graph fock_graph;
            {
                cg::CaptureGuard guard(fock_graph);
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("Qa <- Ql ; la", 1.0, &q_iv_t1_list[idx], -1.0, *q_io_list[idx], T_n_ijk_[ijk]);
                    cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1_list[idx],  1.0, q_vv_[ijk], T_i_list[idx]);
                    auto& q_iv_t1_temp = fock_graph.create_tensor<double, 2>("q_iv_t1_temp", naux_ijk, nlmo_ijk);
                    cg::einsum("Ql <- Qlb ; b", &q_iv_t1_temp, q_ov_[ijk], T_i_list[idx]);
                    cg::einsum("Qa <- Ql ; la", 1.0, &q_iv_t1_list[idx], -1.0, q_iv_t1_temp, T_n_ijk_[ijk]);
                    cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1_list[idx],  1.0, q_ov_[ijk], T_i_list[idx]);
                }
                // Second virtual index dressed (per convention) directly from q_ov_[ijk]
                cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov_[ijk], T_n_ijk_[ijk]);

                // Gamma_Q for Coulomb contractions
                cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov_[ijk], T_n_ijk_[ijk]);

                // F_ld
                cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, 2.0, q_ov_[ijk], gamma_Q);
                auto& F_ld_K_temp = fock_graph.create_tensor<double, 3>("F_ld_K_temp", naux_ijk, nlmo_ijk, nlmo_ijk);
                cg::einsum("Qlm <- Qle ; me", &F_ld_K_temp, q_ov_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K_temp, q_ov_[ijk]);

                // F_li, F_lj, F_lk
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("l <- Ql ; Q", 1.0, &F_li_list[idx], 2.0, *q_io_list[idx], gamma_Q);
                    auto& F_li_K_temp = fock_graph.create_tensor<double, 2>("F_li_K_temp", naux_ijk, ntno_ijk);
                    cg::einsum("Qa <- Qm ; ma", &F_li_K_temp, *q_io_list[idx], T_n_ijk_[ijk]);
                    cg::einsum("l <- Qla ; Qa", 1.0, &F_li_list[idx], -1.0, q_ov_[ijk], F_li_K_temp);
                    cg::einsum("l <- ld ; d", 1.0, &F_li_list[idx], 1.0, F_ld, T_i_list[idx]);
                }

                // F_ad
                cg::einsum("ad <- Qad ; Q", 1.0, &F_ad, 2.0, q_vv_[ijk], gamma_Q);
                auto& F_ad_K_temp = fock_graph.create_tensor<double, 3>("F_ad_K_temp", naux_ijk, ntno_ijk, nlmo_ijk);
                cg::einsum("Qam <- Qae ; me", &F_ad_K_temp, q_vv_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ad <- Qam ; Qmd", 1.0, &F_ad, -1.0, F_ad_K_temp, q_ov_[ijk]);
                cg::einsum("ad <- ma ; md", 1.0, &F_ad, -1.0, T_n_ijk_[ijk], F_ld);
            }
            fock_graph.optimize();
            fock_graph.execute();
        }

        // rho_i/rho_j/rho_k(d,b,c): manuscript Eq. (101), canonical Eqs. (41)-(42),
        // SI Eq. (S5) and Algorithm S3.
        std::vector<Tensor<double, 3>> rho_dbck_list(ijk_idx.size());

        // T_lm and U_lm = 2 T_lm - T_lm^T amplitudes projected once per triplet domain.
        // All downstream pair slices (T_li, U_li, T_jm, T_mk, U_mk, T_jk, T_ij, T_il, T_im, T_mi, U_mi)
        // are read directly from T_lm and U_lm without redundant PAO->PNO->TNO projections.
        const auto& lmos_ijk = lmotriplet_to_lmos_[ijk];
        std::array<int, 3> occ_pos;
        for (int p = 0; p < 3; ++p) {
            occ_pos[p] = static_cast<int>(std::find(lmos_ijk.begin(), lmos_ijk.end(), ijk_idx[p]) - lmos_ijk.begin());
        }
        Tensor<double, 4> T_lm("T_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 4> U_lm("U_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
        T_lm.zero();
        U_lm.zero();
        std::unordered_map<int, SharedMatrix> pno_overlap_cache;
        std::unordered_map<int, SharedMatrix> tno_overlap_cache;
        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            const int l = lmos_ijk[l_ijk];

            for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                const int m = lmos_ijk[m_ijk];
                const int lm = i_j_to_ij_[l][m];
                if (lm == -1) continue;

                SharedMatrix& S_ijk_lm = pno_overlap_cache[lm];
                if (!S_ijk_lm) {
                    S_ijk_lm = linalg::doublet(
                        submatrix_cols(*S_ijk, index_list(triplet_ext_domain, lmopair_to_paos_[lm])),
                        X_pno_[lm], false, false);
                }

                auto T_lm_ijk = linalg::triplet(S_ijk_lm, T_iajb_[lm], S_ijk_lm, false, false, true);
                const double* t_src = T_lm_ijk->get_pointer();
                ::memcpy(&T_lm(l_ijk, m_ijk, 0, 0), t_src, static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                double* u_dst = &U_lm(l_ijk, m_ijk, 0, 0);
                for (int a = 0; a < ntno_ijk; ++a) {
                    for (int b = 0; b < ntno_ijk; ++b) {
                        u_dst[a * ntno_ijk + b] = 2.0 * t_src[a * ntno_ijk + b] - t_src[b * ntno_ijk + a];
                    }
                }
            }
        }

        // Erase overlap matrices from RAM

        // Factorize the contractions below to avoid storing four-index K_dble intermediates.

        // Single (l,d,m,e) density-fitting integral tensor reused directly across all
        // downstream contractions without permuted copies.
        Tensor<double, 4> K_ldme("K_ldme", nlmo_ijk, ntno_ijk, nlmo_ijk, ntno_ijk);
        cg::einsum("ldme <- Qld ; Qme", &K_ldme, q_ov_[ijk], q_ov_[ijk]);

        // At fixed T1,T2 only the last terms of Eqs. (101)-(102) depend on T3.
        // The adjoint builds their density intermediates directly from W.
        {
            // Loop over occupied index l_ijk (~20) instead of auxiliary index q_ijk (~400):
            // contracts O(N_Q N_o N_v^3) instead of O(N_Q N_v^4) using big contiguous BLAS DGEMMs
            // and fuses both exchange contractions into one q_bc_buf -> rho_dbck update.
            Tensor<double, 3> q_bc_buf("q_bc_buf", naux_ijk, ntno_ijk, ntno_ijk);
            for (int idx = 0; idx < ijk_idx.size(); ++idx) {
                int i = ijk_idx[idx];
                int ii = i_j_to_ij_[i][i];

                rho_dbck_list[idx] = Tensor<double, 3>("rho_dbck_list", ntno_ijk, ntno_ijk, ntno_ijk);
                auto T_li = T_lm(All, occ_pos[idx], All, All);
                auto U_li = U_lm(All, occ_pos[idx], All, All);

                {
                    cg::Graph rho_graph;
                    {
                        cg::CaptureGuard guard(rho_graph);
                        cg::einsum("dbc <- Qdb ; Qc", &rho_dbck_list[idx], q_vv_t1, q_iv_t1_list[idx]);
                        cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck_list[idx], -1.0, F_ld, T_li);

                        auto& K_limd = rho_graph.create_tensor<double, 3>("K_limd", nlmo_ijk, nlmo_ijk, ntno_ijk);
                        cg::einsum("lmd <- Ql ; Qmd", &K_limd, q_io_t1_list[idx], q_ov_[ijk]);
                        cg::einsum("dbc <- lmd ; mlbc", 1.0, &rho_dbck_list[idx], 1.0, K_limd, T_lm);

                        // Factorized direct term: (d,b,c) <- (Q,d,b) * [(Q,l,e) * (l,e,c)]
                        auto& q_c_intermediate = rho_graph.create_tensor<double, 2>("q_c_intermediate", naux_ijk, ntno_ijk);
                        cg::einsum("Qc <- Qle ; lec", &q_c_intermediate, q_ov_[ijk], U_li);
                        cg::einsum("dbc <- Qdb ; Qc", 1.0, &rho_dbck_list[idx], 1.0, q_vv_t1, q_c_intermediate);
                    }
                    rho_graph.optimize();
                    rho_graph.execute();
                }

                // Factorized exchange-like terms sliced over l_ijk:
                //   rho_dbck(d,b,c) -= sum_{Q,l} B_ov(Q,l,d) * [sum_e B_vv(Q,e,b) T_li(l,e,c) + sum_e T_li(l,b,e) B_vv(Q,e,c)]
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    TensorView<double, 2> q_ov_l = q_ov_[ijk](All, l_ijk, All);
                    TensorView<double, 2> T_li_l = T_li(l_ijk, All, All);
                    cg::einsum("Qbc <- Qeb ; ec", 0.0, &q_bc_buf, 1.0, q_vv_t1, T_li_l);
                    cg::einsum("Qbc <- be ; Qec", 1.0, &q_bc_buf, 1.0, T_li_l, q_vv_t1);
                    cg::einsum("dbc <- Qd ; Qbc", 1.0, &rho_dbck_list[idx], -1.0, q_ov_l, q_bc_buf);
                }

                // Remaining triples contributions
                const auto& S_ijk_ii = pno_overlap_cache.at(ii);
                rho_dbck_list[idx] += matmul_3d_einsums(rho_dbck_cont[i], S_ijk_ii, n_pno_[ii], n_tno_[ijk]);
            } // end idx
        }

        std::vector<std::tuple<int, int, int>> long_perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                                std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                                std::make_tuple(k, i, j), std::make_tuple(k, j, i)};

        std::vector<std::tuple<int, int, int>> long_perms_idx = {std::make_tuple(0, 1, 2), std::make_tuple(0, 2, 1),
                                                                    std::make_tuple(1, 0, 2), std::make_tuple(1, 2, 0),
                                                                    std::make_tuple(2, 0, 1), std::make_tuple(2, 1, 0)};

        // rho_jk(l,c): manuscript Eq. (102), canonical Eqs. (39)-(40),
        // SI Eq. (S6) and Algorithm S4.
        std::vector<Tensor<double, 2>> rho_ljck_list(long_perms.size());

        {
            for (int idx = 0; idx < long_perms.size(); ++idx) {
                auto &[i, j, k] = long_perms[idx];
                auto &[i_idx, j_idx, k_idx] = long_perms_idx[idx];

                rho_ljck_list[idx] = Tensor<double, 2>("rho_ljck", nlmo_ijk, ntno_ijk);
                cg::einsum("lc <- Ql ; Qc", &rho_ljck_list[idx], q_io_t1_list[j_idx], q_iv_t1_list[k_idx]);

                auto T_jm = T_lm(occ_pos[j_idx], All, All, All);
                auto T_mk = T_lm(All, occ_pos[k_idx], All, All);
                auto U_mk = U_lm(All, occ_pos[k_idx], All, All);

                Tensor<double, 3> K_mdlj("K_mdlj", nlmo_ijk, ntno_ijk, nlmo_ijk);
                cg::einsum("mdl <- Qmd ; Ql", &K_mdlj, q_ov_[ijk], q_io_t1_list[j_idx]);
                cg::einsum("lc <- mdl ; mdc", 1.0, &rho_ljck_list[idx],  1.0, K_mdlj, U_mk);
                cg::einsum("lc <- ldm ; mdc", 1.0, &rho_ljck_list[idx], -1.0, K_mdlj, T_mk);

                Tensor<double, 3> K_ldmk("K_ldmk", nlmo_ijk, ntno_ijk, nlmo_ijk);
                cg::einsum("ldm <- Qld ; Qm", &K_ldmk, q_ov_[ijk], q_io_t1_list[k_idx]);
                cg::einsum("lc <- ldm ; mdc", 1.0, &rho_ljck_list[idx], -1.0, K_ldmk, T_jm);

                auto T_jk = T_lm(occ_pos[j_idx], occ_pos[k_idx], All, All);

                // (l, c) [rho_ljck] <- (Q, d, c) [q_vv_t1] * (Q, l, e) [q_ov] * (e, d) [T_jk]
                Tensor<double, 3> q_ld_int("q_ld_int", naux_ijk, nlmo_ijk, ntno_ijk);
                cg::einsum("Qld <- Qle ; ed", &q_ld_int, q_ov_[ijk], T_jk);
                cg::einsum("lc <- Qld ; Qdc", 1.0, &rho_ljck_list[idx], 1.0, q_ld_int, q_vv_t1);

                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    int m = lmos_ijk[m_ijk];
                    const int mjk = domain_index(i_j_k_to_ijk_, triplet_key(m, j, k, naocc));
                    if (mjk == -1) continue;

                    SharedMatrix& S_ijk_mjk = tno_overlap_cache[mjk];
                    if (!S_ijk_mjk) {
                        S_ijk_mjk = linalg::doublet(
                            submatrix_cols(*S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[mjk])),
                            X_tno_[mjk], false, false);
                    }

                    // (2 t_{mjk}^{edc} - t_{mjk}^{cde} - t_{mjk}^{dec})
                    Tensor<double, 3> T_mjk = matmul_3d_permuted(
                        T_iajbkc_clone_[mjk], S_ijk_mjk, n_tno_[mjk], n_tno_[ijk], m, j, k);
                    Tensor<double, 3> Z_mjk("Z_mjk", ntno_ijk, ntno_ijk, ntno_ijk);
                    cg::permute("abc <- abc", 0.0, &Z_mjk,  2.0, T_mjk);
                    cg::permute("abc <- cba", 1.0, &Z_mjk, -1.0, T_mjk);
                    cg::permute("abc <- bac", 1.0, &Z_mjk, -1.0, T_mjk);

                    TensorView<double, 3> K_meld_slice = K_ldme(m_ijk, All, All, All);
                    cg::einsum("lc <- eld ; edc", 1.0, &rho_ljck_list[idx], 1.0, K_meld_slice, Z_mjk);
                }
            }
        }

        // Long-permutation W contribution: manuscript Eq. (100), canonical Eqs. (38)-(42),
        // and Algorithm 3. Accumulate directly into R_ijk_view without 6 intermediate cubes.
        TensorView<double, 3> R_ijk_view(R_ijk->get_pointer(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});
        constexpr std::array<const char*, 6> W_target_labels = {"abc", "acb", "bac", "cab", "bca", "cba"};

        std::array<Tensor<double, 3>, 3> D_dbck;
        std::vector<TriplesAdjoint> densities;
        if (lambda_iajbkc) {
            for (auto& D : D_dbck) {
                D = Tensor<double, 3>("D_dbck", ntno_ijk, ntno_ijk, ntno_ijk);
                D.zero();
            }
            densities.emplace_back(0, 1, occ_pos, q_ov_[ijk], q_vv_t1, F_ld,
                std::array<const Tensor<double, 2>*, 3>{&q_io_t1_list[0], &q_io_t1_list[1], &q_io_t1_list[2]},
                std::array<const Tensor<double, 2>*, 3>{&q_iv_t1_list[0], &q_iv_t1_list[1], &q_iv_t1_list[2]},
                std::array<const Tensor<double, 4>*, 2>{&T_lm}, std::array<const Tensor<double, 4>*, 2>{&K_ldme});
        }
        Tensor<double, 3> L_ijk;
        if (lambda_iajbkc) {
            L_ijk = Tensor<double, 3>("lambda_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
            ::memcpy(L_ijk.data(), (*lambda_iajbkc)[ijk]->get_pointer(), static_cast<size_t>(ntno_ijk) * ntno_ijk * ntno_ijk * sizeof(double));
            if (i == j || j == k) {
                Tensor<double, 3> L_sym("L_sym", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::permute("abc <- abc", 0.0, &L_sym, 0.5, L_ijk);
                if (i == j) {
                    cg::permute("abc <- bac", 1.0, &L_sym, 0.5, L_ijk);
                } else {
                    cg::permute("abc <- acb", 1.0, &L_sym, 0.5, L_ijk);
                }
                L_ijk = std::move(L_sym);
            }
            L_ijk = triples_spin_desummation(triples_spin_summation(L_ijk));
        }
        for (int idx = 0; idx < long_perms.size(); ++idx) {
            auto &[i, j, k] = long_perms[idx];
            auto &[i_idx, j_idx, k_idx] = long_perms_idx[idx];
            const char* w_lbl = W_target_labels[idx];

            // rho_dbck and rho_ljck contributions directly from pre-projected T_lm slices
            auto T_ij_view = T_lm(occ_pos[i_idx], occ_pos[j_idx], All, All);
            auto T_il_view = T_lm(occ_pos[i_idx], All, All, All);
            if (!lambda_iajbkc) {
                cg::einsum(cg::EinsumFormatString(std::string(w_lbl) + " <- ad ; dbc"),
                           1.0, &R_ijk_view, 1.0, T_ij_view, rho_dbck_list[k_idx]);
                cg::einsum(cg::EinsumFormatString(std::string(w_lbl) + " <- lab ; lc"),
                           1.0, &R_ijk_view, -1.0, T_il_view, rho_ljck_list[idx]);
                continue;
            }
            // Matthews (2014), App. B, Eq. (B.3), Lambda_4 = 0.
            // D_k(d,b,c) = sum_a t_ij(a,d) lambda_ijk(a,b,c).
            cg::einsum(cg::EinsumFormatString(std::string("dbc <- ad ; ") + w_lbl),
                       1.0, &D_dbck[k_idx], 1.0, T_ij_view, L_ijk);
            auto& D = densities[0];
            auto dT_ij = D.dT[0](occ_pos[i_idx], occ_pos[j_idx], All, All);
            auto dT_il = D.dT[0](occ_pos[i_idx], All, All, All);
            cg::einsum(cg::EinsumFormatString(std::string("ad <- dbc ; ") + w_lbl),
                       1.0, &dT_ij, 1.0, rho_dbck_list[k_idx], L_ijk);
            cg::einsum(cg::EinsumFormatString(std::string("lab <- lc ; ") + w_lbl),
                       1.0, &dT_il, -1.0, rho_ljck_list[idx], L_ijk);
            Tensor<double, 2> D_jk("D_jk", nlmo_ijk, ntno_ijk);
            cg::einsum(cg::EinsumFormatString(std::string("lc <- lab ; ") + w_lbl), &D_jk, T_il_view, L_ijk);
            D_jk *= -1.0;
            D.rho_hole(j_idx, k_idx, D_jk, D, densities);
            for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                int m = lmos_ijk[m_ijk];
                const int mjk = domain_index(i_j_k_to_ijk_, triplet_key(m, j, k, naocc));
                if (mjk == -1) continue;

                const auto& S_ijk_mjk = tno_overlap_cache.at(mjk);

                TensorView<double, 3> K_meld = K_ldme(m_ijk, All, All, All);
                Tensor<double, 3> D_edc("D_edc", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::einsum("edc <- eld ; lc", &D_edc, K_meld, D_jk);
                Tensor<double, 3> L_mjk("L_mjk", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::permute("abc <- abc", 0.0, &L_mjk, 2.0, D_edc);
                cg::permute("abc <- bac", 1.0, &L_mjk, -1.0, D_edc);
                cg::permute("abc <- cba", 1.0, &L_mjk, -1.0, D_edc);
                accumulate_lambda3(R_iajbkc[mjk], L_mjk, S_ijk_mjk, m, j, k);
            }
        }

        // => Short-permutation V contribution: manuscript Eq. (103), canonical Eqs. (43)-(50),
        //    and Algorithm 4 <= //
        std::vector<std::tuple<int, int, int>> short_perms = {std::make_tuple(i, j, k), std::make_tuple(j, i, k), std::make_tuple(k, j, i)};
        std::vector<std::tuple<int, int, int>> short_perms_idx = {std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};

        // chi_i(l), chi_j(l), chi_k(l): manuscript Eq. (106), canonical Eq. (45),
        // SI Eq. (S12) and Algorithm S7.
        std::vector<Tensor<double, 1>> chi_li_list(ijk_idx.size());

        for (int idx = 0; idx < ijk_idx.size(); ++idx) {
            chi_li_list[idx] = F_li_list[idx];
            auto U_mi = U_lm(All, occ_pos[idx], All, All);

            Tensor<double, 2> chi_li_temp("chi_li_temp", naux_ijk, ntno_ijk);
            cg::einsum("Qd <- Qme ; med", &chi_li_temp, q_ov_[ijk], U_mi);
            cg::einsum("l <- Qld ; Qd", 1.0, &chi_li_list[idx], 1.0, q_ov_[ijk], chi_li_temp);
        }

        // chi(a,d): manuscript Eq. (104), canonical Eq. (46), SI Eq. (S10) and Algorithm S5.
        Tensor<double, 2> chi_ad = F_ad;
        cg::einsum("ad <- mlea ; meld", 1.0, &chi_ad, -2.0, T_lm, K_ldme);
        cg::einsum("ad <- mlae ; meld", 1.0, &chi_ad,  1.0, T_lm, K_ldme);

        // chi_jk(l,m), chi_ik(l,m), chi_ji(l,m): manuscript Eq. (109), canonical Eq. (47),
        // SI Eq. (S15) and Algorithm S10.
        std::vector<Tensor<double, 2>> chi_jk_list(short_perms.size());

        for (int idx = 0; idx < short_perms.size(); ++idx) {
            auto &[i_idx, j_idx, k_idx] = short_perms_idx[idx];

            chi_jk_list[idx] = Tensor<double, 2>("chi_jk", nlmo_ijk, nlmo_ijk);
            cg::einsum("lm <- Ql ; Qm", &chi_jk_list[idx], q_io_t1_list[j_idx], q_io_t1_list[k_idx]);

            auto T_jk = T_lm(occ_pos[j_idx], occ_pos[k_idx], All, All);

            Tensor<double, 3> chi_jk_temp("chi_jk_temp", naux_ijk, nlmo_ijk, ntno_ijk);
            cg::einsum("Qle <- Qld ; de", &chi_jk_temp, q_ov_[ijk], T_jk);
            cg::einsum("lm <- Qle ; Qme", 1.0, &chi_jk_list[idx], 1.0, chi_jk_temp, q_ov_[ijk]);
        }

        // chi(d,e,b,c): manuscript Eq. (105), canonical Eq. (48), SI Eq. (S11) and Algorithm S6.
        Tensor<double, 4> chi_dbec("chi_dbec", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
        cg::einsum("debc <- Qdb ; Qec", &chi_dbec, q_vv_t1, q_vv_t1);
        cg::einsum("debc <- ldme ; lmbc", 1.0, &chi_dbec, 1.0, K_ldme, T_lm);

        // chi_i(l,d,a), chi_j(l,d,a), chi_k(l,d,a): manuscript Eq. (107), canonical Eq. (49),
        // SI Eq. (S13) and Algorithm S8.
        std::vector<Tensor<double, 3>> chi_lida_list(short_perms.size());
        for (int idx = 0; idx < ijk_idx.size(); ++idx) {
            chi_lida_list[idx] = Tensor<double, 3>("chi_lida", nlmo_ijk, ntno_ijk, ntno_ijk);
            cg::einsum("lda <- Ql ; Qda", &chi_lida_list[idx], q_io_t1_list[idx], q_vv_t1);

            auto T_im = T_lm(occ_pos[idx], All, All, All);
            cg::einsum("lda <- mdle ; mea", 1.0, &chi_lida_list[idx], -1.0, K_ldme, T_im);
        }

        // tilde-chi_i(l,d,a), tilde-chi_j(l,d,a), tilde-chi_k(l,d,a): manuscript Eq. (108),
        // canonical Eq. (50), SI Eq. (S14) and Algorithm S9.
        std::vector<Tensor<double, 3>> chi_ldai_list(short_perms.size());
        for (int idx = 0; idx < ijk_idx.size(); ++idx) {
            chi_ldai_list[idx] = Tensor<double, 3>("chi_ldai", nlmo_ijk, ntno_ijk, ntno_ijk);
            cg::einsum("lda <- Qld ; Qa", &chi_ldai_list[idx], q_ov_[ijk], q_iv_t1_list[idx]);

            auto T_mi = T_lm(All, occ_pos[idx], All, All);
            auto U_mi = U_lm(All, occ_pos[idx], All, All);
            cg::einsum("lda <- lemd ; mea", 1.0, &chi_ldai_list[idx], -1.0, K_ldme, T_mi);
            cg::einsum("lda <- ldme ; mea", 1.0, &chi_ldai_list[idx],  1.0, K_ldme, U_mi);
        }

        constexpr std::array<const char*, 3> V_chi_ad_specs = {"abc <- ad ; dbc", "abc <- ad ; bdc", "abc <- ad ; cbd"};
        constexpr std::array<const char*, 3> V_chi_dbec_specs = {"abc <- ade ; debc", "abc <- dae ; debc", "abc <- eda ; debc"};
        constexpr std::array<const char*, 3> V_flush_specs = {"abc <- abc", "abc <- bac", "abc <- cba"};
        Tensor<double, 3> Vperm("V_iajbkc", ntno_ijk, ntno_ijk, ntno_ijk);

        for (int idx = 0; idx < short_perms.size(); ++idx) {
            auto &[i, j, k] = short_perms[idx];
            auto &[i_idx, j_idx, k_idx] = short_perms_idx[idx];

            Tensor<double, 3> D_ladi, D_lida;
            Tensor<double, 2> D_lm;
            if (lambda_iajbkc) {
                // Transpose Eq. (103) after undoing its short permutation.
                cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), &Vperm, L_ijk);
                constexpr std::array<const char*, 3> particle = {"dbc <- ad ; abc", "bdc <- ad ; abc", "cbd <- ad ; abc"};
                constexpr std::array<const char*, 3> ladder = {"ade <- abc ; debc", "dae <- abc ; debc", "eda <- abc ; debc"};
                Tensor<double, 3> Z("Z_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::einsum(cg::EinsumFormatString(particle[idx]), &Z, chi_ad, Vperm);
                cg::einsum(cg::EinsumFormatString(ladder[idx]), 1.0, &Z, 1.0, Vperm, chi_dbec);
                constexpr std::array<const char*, 3> dF = {"ad <- abc ; dbc", "ad <- abc ; bdc", "ad <- abc ; cbd"};
                constexpr std::array<const char*, 3> dV = {"bcde <- abc ; ade", "bcde <- abc ; dae", "bcde <- abc ; eda"};
                auto& D = densities[0];
                cg::einsum(cg::EinsumFormatString(dF[idx]), 1.0, &D.dFad, 1.0, Vperm, T_iajbkc_clone_[ijk]);
                Tensor<double, 4> D_bcde("D_bcde", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                cg::einsum(cg::EinsumFormatString(dV[idx]), &D_bcde, Vperm, T_iajbkc_clone_[ijk]);
                D.ladder(D_bcde, D);
                D_ladi = Tensor<double, 3>("D_ladi", nlmo_ijk, ntno_ijk, ntno_ijk);
                D_lida = Tensor<double, 3>("D_lida", nlmo_ijk, ntno_ijk, ntno_ijk);
                D_lm = Tensor<double, 2>("D_lm", nlmo_ijk, nlmo_ijk);
                D_ladi.zero();
                D_lida.zero();
                D_lm.zero();
                accumulate_lambda3_local(R_ijk, Z, 1.0);
            } else {
                // T_ijk contributions directly from unpermuted T_iajbkc_clone_[ijk]
                cg::einsum(cg::EinsumFormatString(V_chi_ad_specs[idx]), &Vperm, chi_ad, T_iajbkc_clone_[ijk]);
                cg::einsum(cg::EinsumFormatString(V_chi_dbec_specs[idx]), 1.0, &Vperm, 1.0, T_iajbkc_clone_[ijk], chi_dbec);
            }

            // T_ljk contributions
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmos_ijk[l_ijk];
                const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));
                if (ljk == -1) continue;

                SharedMatrix& S_ijk_ljk = tno_overlap_cache[ljk];
                if (!S_ijk_ljk) {
                    S_ijk_ljk = linalg::doublet(
                        submatrix_cols(*S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[ljk])),
                        X_tno_[ljk], false, false);
                }

                Tensor<double, 3> T_ljk = matmul_3d_permuted(
                    T_iajbkc_clone_[ljk], S_ijk_ljk, n_tno_[ljk], n_tno_[ijk], l, j, k);
                if (lambda_iajbkc) {
                    TensorView<double, 2> chi_lida = chi_lida_list[i_idx](l_ijk, All, All);
                    TensorView<double, 2> chi_ldai = chi_ldai_list[i_idx](l_ijk, All, All);
                    Tensor<double, 3> L_ljk("L_ljk", ntno_ijk, ntno_ijk, ntno_ijk);
                    Tensor<double, 3> L_dbc("L_dbc", ntno_ijk, ntno_ijk, ntno_ijk);
                    cg::permute("abc <- abc", 0.0, &L_ljk, -chi_li_list[i_idx](l_ijk), Vperm);
                    cg::einsum("dbc <- da ; abc", 1.0, &L_ljk, -1.0, chi_lida, Vperm);
                    cg::einsum("adc <- db ; abc", 1.0, &L_ljk, -1.0, chi_lida, Vperm);
                    cg::einsum("abd <- dc ; abc", 1.0, &L_ljk, -1.0, chi_lida, Vperm);
                    cg::einsum("dbc <- da ; abc", &L_dbc, chi_ldai, Vperm);
                    cg::permute("abc <- abc", 1.0, &L_ljk,  2.0, L_dbc);
                    cg::permute("abc <- bac", 1.0, &L_ljk, -1.0, L_dbc);
                    cg::permute("abc <- cba", 1.0, &L_ljk, -1.0, L_dbc);
                    densities[0].dFli[i_idx](l_ijk) -= std::inner_product(
                        Vperm.data(), Vperm.data() + Vperm.size(), T_ljk.data(), 0.0);
                    auto direct = D_ladi(l_ijk, All, All);
                    auto exchange = D_lida(l_ijk, All, All);
                    cg::einsum("da <- abc ; dbc", 0.0, &exchange, -1.0, Vperm, T_ljk);
                    cg::einsum("db <- abc ; adc", 1.0, &exchange, -1.0, Vperm, T_ljk);
                    cg::einsum("dc <- abc ; abd", 1.0, &exchange, -1.0, Vperm, T_ljk);
                    cg::einsum("ad <- abc ; dbc", 0.0, &direct, 2.0, Vperm, T_ljk);
                    cg::einsum("ad <- abc ; bdc", 1.0, &direct, -1.0, Vperm, T_ljk);
                    cg::einsum("ad <- abc ; cbd", 1.0, &direct, -1.0, Vperm, T_ljk);
                    accumulate_lambda3(R_iajbkc[ljk], L_ljk, S_ijk_ljk, l, j, k);
                    continue;
                }
                cg::permute("abc <- abc", 1.0, &Vperm, -(chi_li_list[i_idx])(l_ijk), T_ljk);

                // chi_lida contributions directly without permuting T_ljk
                TensorView<double, 2> chi_lida_slice = chi_lida_list[i_idx](l_ijk, All, All);
                cg::einsum("abc <- da ; dbc", 1.0, &Vperm, -1.0, chi_lida_slice, T_ljk);
                cg::einsum("abc <- db ; adc", 1.0, &Vperm, -1.0, chi_lida_slice, T_ljk);
                cg::einsum("abc <- dc ; abd", 1.0, &Vperm, -1.0, chi_lida_slice, T_ljk);

                // chi_ldai contribution
                Tensor<double, 3> Z_ljk("Z_ljk", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::permute("abc <- abc", 0.0, &Z_ljk,  2.0, T_ljk);
                cg::permute("abc <- bac", 1.0, &Z_ljk, -1.0, T_ljk);
                cg::permute("abc <- cba", 1.0, &Z_ljk, -1.0, T_ljk);
                TensorView<double, 2> chi_ldai_slice = chi_ldai_list[i_idx](l_ijk, All, All);
                cg::einsum("abc <- da ; dbc", 1.0, &Vperm, 1.0, chi_ldai_slice, Z_ljk);
            }

            // T_ilm contributions
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmos_ijk[l_ijk];

                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    int m = lmos_ijk[m_ijk];
                    const int ilm = domain_index(i_j_k_to_ijk_, triplet_key(i, l, m, naocc));
                    if (ilm == -1) continue;

                    SharedMatrix& S_ijk_ilm = tno_overlap_cache[ilm];
                    if (!S_ijk_ilm) {
                        S_ijk_ilm = linalg::doublet(
                            submatrix_cols(*S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[ilm])),
                            X_tno_[ilm], false, false);
                    }

                    Tensor<double, 3> T_ilm = matmul_3d_permuted(
                        T_iajbkc_clone_[ilm], S_ijk_ilm, n_tno_[ilm], n_tno_[ijk], i, l, m);
                    if (lambda_iajbkc) {
                        D_lm(l_ijk, m_ijk) = std::inner_product(Vperm.data(), Vperm.data() + Vperm.size(), T_ilm.data(), 0.0);
                        accumulate_lambda3(R_iajbkc[ilm], Vperm, S_ijk_ilm, i, l, m, chi_jk_list[idx](l_ijk, m_ijk));
                        continue;
                    }
                    cg::permute("abc <- abc", 1.0, &Vperm, (chi_jk_list[idx])(l_ijk, m_ijk), T_ilm);
                } // end m_ijk
            } // end l_ijk

            if (lambda_iajbkc) {
                auto& D = densities[0];
                D.direct_ring(i_idx, D_ladi, D);
                D.exchange_ring(i_idx, D_lida, D);
                D.ladder(j_idx, k_idx, D_lm, D);
                continue;
            }
            cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), 1.0, &R_ijk_view, 1.0, Vperm);
        } // end idx

        if (lambda_iajbkc) {
            auto& D = densities[0];
            for (int p = 0; p < 3; ++p) {
                const int k = ijk_idx[p];
                D.rho_particle(p, D_dbck[p], D, densities);
                const int kk = i_j_to_ij_[k][k];
                const auto& S_ijk_kk = pno_overlap_cache.at(kk);
                const auto D_kk = matmul_3d_einsums(D_dbck[p], S_ijk_kk->transpose(), ntno_ijk, n_pno_[kk]);
#ifdef _OPENMP
                omp_lock_t* lock = triples_striped_locks().for_ptr(&D_dbck_cont[k]);
                omp_set_lock(lock);
                D_dbck_cont[k] += D_kk;
                omp_unset_lock(lock);
#else
                D_dbck_cont[k] += D_kk;
#endif

                // D_jk(l,c) = -sum_ab t_il(a,b) lambda_ijk(a,b,c).
            }
            auto& dT_n = dT_n_ijk_[ijk];
            gamma_Q.zero();
            D.singles(T_n_ijk_[ijk], q_vv_[ijk], q_io_list, dT_n, gamma_Q);
            cg::einsum("ld <- Qld ; Q", 1.0, &dT_n, 1.0, q_ov_[ijk], gamma_Q);
            // Transpose the TNO <- PNO projections, including non-square overlaps.
            auto dT = std::make_shared<Matrix>(ntno_ijk, ntno_ijk);
            auto dt = std::make_shared<Matrix>(ntno_ijk, 1);
            for (int l = 0; l < nlmo_ijk; ++l) {
                for (int m = 0; m < nlmo_ijk; ++m) {
                    const int lm = i_j_to_ij_[lmos_ijk[l]][lmos_ijk[m]];
                    if (lm == -1) continue;
                    const auto& S = pno_overlap_cache.at(lm);
                    ::memcpy(dT->get_pointer(), &D.dT[0](l, m, 0, 0), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                    const auto Z = linalg::triplet(S, dT, S, true, false, false);
#ifdef _OPENMP
                    {
                        omp_lock_t* lock = triples_striped_locks().for_ptr(Z_iajb_[lm].get());
                        omp_set_lock(lock);
                        Z_iajb_[lm]->add(Z);
                        omp_unset_lock(lock);
                    }
#else
                    Z_iajb_[lm]->add(Z);
#endif
                    if (l == m) {
                        ::memcpy(dt->get_pointer(), &dT_n(l, 0), ntno_ijk * sizeof(double));
                        const auto z = linalg::doublet(S, dt, true, false);
                        const int occ_l = lmos_ijk[l];
#ifdef _OPENMP
                        {
                            omp_lock_t* lock = triples_striped_locks().for_ptr(Z_ia_[occ_l].get());
                            omp_set_lock(lock);
                            Z_ia_[occ_l]->add(z);
                            omp_unset_lock(lock);
                        }
#else
                        Z_ia_[occ_l]->add(z);
#endif
                    }
                }
            }
        }
        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }

    } // end ijk
    if (lambda_iajbkc) rho_dbck_contribution(D_dbck_cont, &R_iajbkc);
}

void DLPNOCCSDT::project_triples_amplitudes() {
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();

        T_n_ijk_[ijk] = Tensor<double, 2>("T_n_ijk", nlmo_ijk, n_tno_[ijk]);

        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            int l = lmotriplet_to_lmos_[ijk][l_ijk];
            int ll = i_j_to_ij_[l][l];

            auto S_ijk_ll = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[ll]);
            S_ijk_ll = linalg::triplet(X_tno_[ijk], S_ijk_ll, X_pno_[ll], true, false, false);

            auto T_l_temp = linalg::doublet(S_ijk_ll, T_ia_[l]);

            for (int a_ijk = 0; a_ijk < n_tno_[ijk]; ++a_ijk) {
                (T_n_ijk_[ijk])(l_ijk, a_ijk) = (*T_l_temp)(a_ijk, 0);
            }
        } // end l_ijk

        // Create T_iajbkc_clone intermediate
        T_iajbkc_clone_[ijk] = Tensor<double, 3>("T_ijk", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
        ::memcpy(T_iajbkc_clone_[ijk].data(), T_iajbkc_[ijk]->get_pointer(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));

        // Project the orbital triples tensor through the spin-summed representation
        // using Matthews and Stanton's spin-summation procedure and Eq. (27).
        T_iajbkc_clone_[ijk] = triples_spin_desummation(triples_spin_summation(T_iajbkc_clone_[ijk]));
        U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_clone_[ijk]);
        ::memcpy(T_iajbkc_[ijk]->get_pointer(), T_iajbkc_clone_[ijk].data(), T_iajbkc_clone_[ijk].size() * sizeof(double));
    } // end ijk
}

// Use the same right iterate and denominators for all three left equations.
// Lambda3 is stored as the dual of each unique occupied triplet, so its
// multiplicity is already absorbed in the unknown and its residual.
void DLPNOCCSDT::initialize_lambda3(std::vector<SharedMatrix>& amplitudes, std::vector<SharedMatrix>& residuals) {
    project_triples_amplitudes();
    const int ntriplets = ijk_to_i_j_k_.size();
    size_t words = 0;
    dT_n_ijk_.resize(ntriplets);
    lambda_iajbkc_.resize(ntriplets);
    Z_iajbkc_.resize(ntriplets);
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const int n = n_tno_[ijk];
        words += static_cast<size_t>(n) * n * n;
        lambda_iajbkc_[ijk] = std::make_shared<Matrix>(n, n * n);
        Z_iajbkc_[ijk] = std::make_shared<Matrix>(n, n * n);
        amplitudes.push_back(lambda_iajbkc_[ijk]);
        residuals.push_back(Z_iajbkc_[ijk]);
    }
    const size_t naocc = i_j_to_ij_.size();
    rho_dbck_cont_lambda_.resize(naocc);
#pragma omp parallel for
    for (int k = 0; k < naocc; ++k) {
        const int n = n_pno_[i_j_to_ij_[k][k]];
        rho_dbck_cont_lambda_[k] = Tensor<double, 3>("rho_dbck_cont_lambda", n, n, n);
        rho_dbck_cont_lambda_[k].zero();
    }
    rho_dbck_contribution(rho_dbck_cont_lambda_, nullptr);
    outfile->Printf("    Lambda3 + residual (%s DIIS): %8.3f [GB]\n",
                    lambda_disk_diis_ ? "on-disk" : "in-core",
                    2.0e-9 * sizeof(double) * words);
}

double DLPNOCCSDT::update_lambda3(double step) {
    double max_rms = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : max_rms)
    for (int ijk = 0; ijk < ijk_to_i_j_k_.size(); ++ijk) {
        const auto [i, j, k] = ijk_to_i_j_k_[ijk];
        const int n = n_tno_[ijk];
        if (!n) continue;
        const auto& Z = Z_iajbkc_[ijk];
        const auto& e = e_tno_[ijk];
        const double Fijk = F_lmo_->get(i, i) + F_lmo_->get(j, j) + F_lmo_->get(k, k);
        if (!step) {
            const double rms = Z->rms();
            max_rms = std::isfinite(rms) ? std::max(max_rms, rms) : std::numeric_limits<double>::infinity();
            continue;
        }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
                for (int c = 0; c < n; ++c) {
                    const double D = e->get(a) + e->get(b) + e->get(c) - Fijk;
                    if (std::abs(D) > 1.0e-14)
                        (*lambda_iajbkc_[ijk])(a, b * n + c) -= step * Z->get(a, b * n + c) / D;
                }
    }
    return max_rms;
}

void DLPNOCCSDT::lccsdt_iterations() {

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    // Thread and OMP Parallel Info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // => Initialize Residuals and Amplitude <= //

    std::vector<SharedMatrix> R_ia(naocc);
    std::vector<SharedMatrix> Rn_iajb(n_lmo_pairs);
    std::vector<SharedMatrix> R_iajb(n_lmo_pairs);
    std::vector<SharedMatrix> R_iajbkc(n_lmo_triplets);

#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        R_ia[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
    }

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
    }

#pragma omp parallel for
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        R_iajbkc[ijk] = std::make_shared<Matrix>(n_tno_[ijk], n_tno_[ijk] * n_tno_[ijk]);
    }

    std::vector<std::vector<SharedMatrix>> R_ia_buffer(nthreads);
    std::vector<std::vector<SharedMatrix>> R_iajb_buffer(nthreads);

#pragma omp parallel for
    for (int thread = 0; thread < nthreads; ++thread) {
        R_ia_buffer[thread].resize(naocc);
        R_iajb_buffer[thread].resize(n_lmo_pairs);

        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            R_ia_buffer[thread][i] = std::make_shared<Matrix>(n_pno_[ii], 1);
        }

        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        }
    }

    // Amplitude intermediates
    T_n_ijk_.resize(n_lmo_triplets);
    T_iajbkc_clone_.resize(n_lmo_triplets);
    U_iajbkc_.resize(n_lmo_triplets);

    // LCCSDT iterations

    outfile->Printf("\n  ==> Local CCSDT <==\n\n");

    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                       Corr. Energy    Delta E     RMS R1     RMS R2     RMS R3     Time (s)\n");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0, r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0;
    bool e_converged = false, r_converged = false;
    const int n_microiterations = options_.get_int("DLPNO_TRIPLES_MICROITERATIONS");

    DIISManager diis = DIISManager(options_.get_int("DIIS_MAX_VECS"), "LCCSDT DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::InCore);

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO orbital, for assessing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);
        // RMS of residual per LMO triplet, for assessing convergence
        std::vector<double> R_iajbkc_rms(n_lmo_triplets, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

        for (int miter = 0; miter < n_microiterations; ++miter) {

            // Create T_n_ij and T_n_ijk intermediates
    #pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];

                const int nlmo_ij = lmopair_to_lmos_[ij].size();
                const int npno_ij = n_pno_[ij];
                int ij_idx = (i <= j) ? ij : ij_to_ji_[ij];

                T_n_ij_[ij] = std::make_shared<Matrix>(nlmo_ij, npno_ij);

                for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
                    int n = lmopair_to_lmos_[ij][n_ij];
                    auto T_n_temp = linalg::doublet(S_pno_ij_nn_[ij_idx][n], T_ia_[n], false, false);

                    for (int a_ij = 0; a_ij < npno_ij; ++a_ij) {
                        (*T_n_ij_[ij])(n_ij, a_ij) = (*T_n_temp)(a_ij, 0);
                    } // end a_ij
                } // end n_ij
            }

            project_triples_amplitudes();

            // Canonical t1 dressing and its DF factorization, manuscript Eqs. (20)-(31); the local forms are
            // detailed in SI Algorithms S1-S2.
            t1_ints();
            t1_fock();

            // Triples residual: canonical Eqs. (37)-(50), DLPNO Eqs. (99)-(110).
            timer_on("DLPNO-CCSDT : R_iajbkc");
            if (miter == 0) {
                compute_R_iajbkc(R_iajbkc);

                // spin adapt and then de-adapt triples residual
        #pragma omp parallel for schedule(dynamic, 1)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];

                    Tensor<double, 3> R3_spinad("R3_spinad", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
                    ::memcpy(R3_spinad.data(), R_iajbkc[ijk]->get_pointer(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));
                    R3_spinad = triples_spin_desummation(triples_spin_summation(R3_spinad));
                    ::memcpy(R_iajbkc[ijk]->get_pointer(), R3_spinad.data(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));
                }

                // Update triples amplitude
                r_curr3 = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr3)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];
                    const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                    double alpha = (fabs(R_iajbkc[ijk]->rms()) > fabs(R_iajbkc_rms[ijk])) ? damping_ratio_ : 0.0;

                    for (int a_ijk = 0; a_ijk < n_tno_[ijk]; ++a_ijk) {
                        for (int b_ijk = 0; b_ijk < n_tno_[ijk]; ++b_ijk) {
                            for (int c_ijk = 0; c_ijk < n_tno_[ijk]; ++c_ijk) {
                                (*T_iajbkc_[ijk])(a_ijk, b_ijk * n_tno_[ijk] + c_ijk) -= (1.0 - alpha) * (*R_iajbkc[ijk])(a_ijk, b_ijk * n_tno_[ijk] + c_ijk) /
                                                    (e_tno_[ijk]->get(a_ijk) + e_tno_[ijk]->get(b_ijk) + e_tno_[ijk]->get(c_ijk) - F_lmo_->get(i,i) - F_lmo_->get(j,j) - F_lmo_->get(k,k));
                            }
                        }
                    }
                    // Copy information
                    ::memcpy(T_iajbkc_clone_[ijk].data(), T_iajbkc_[ijk]->get_pointer(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));
                    U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_clone_[ijk]);

                    R_iajbkc_rms[ijk] = R_iajbkc[ijk]->rms();
                    r_curr3 += R_iajbkc_rms[ijk] * R_iajbkc_rms[ijk];
                }
                r_curr3 = n_lmo_triplets ? std::sqrt(r_curr3 / n_lmo_triplets) : 0.0;
            } // end if
            timer_off("DLPNO-CCSDT : R_iajbkc");

            // Doubles residual: canonical Eqs. (33)-(34), DLPNO Eqs. (87)-(90).
            timer_on("DLPNO-CCSDT : R_iajb");
            compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer);

            // Update doubles amplitude
            r_curr2 = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr2)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];
                // Higher-rank feedback relaxes only the strong small-space doubles.
                if (schur_ && i_j_to_ij_weak_[i][j] != -1) {
                    R_iajb[ij]->zero();
                    continue;
                }
                double alpha = (fabs(R_iajb[ij]->rms()) > fabs(R_iajb_rms[ij])) ? damping_ratio_ : 0.0;

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        (*T_iajb_[ij])(a_ij, b_ij) -= (1.0 - alpha) * (*R_iajb[ij])(a_ij, b_ij) /
                                        (e_pno_[ij]->get(a_ij) + e_pno_[ij]->get(b_ij) - F_lmo_->get(i,i) - F_lmo_->get(j,j));
                    }
                }
                Tt_iajb_[ij] = T_iajb_[ij]->clone();
                Tt_iajb_[ij]->scale(2.0);
                Tt_iajb_[ij]->subtract(T_iajb_[ij]->transpose());

                R_iajb_rms[ij] = R_iajb[ij]->rms();
                r_curr2 += R_iajb_rms[ij] * R_iajb_rms[ij];
            }
            r_curr2 = std::sqrt(r_curr2 / n_lmo_pairs);
            timer_off("DLPNO-CCSDT : R_iajb");

            // Singles residual: canonical Eq. (32), DLPNO Eq. (80).
            timer_on("DLPNO-CCSDT : R_ia");
            compute_R_ia_triples(R_ia, R_ia_buffer);

            // Update singles amplitude
            r_curr1 = 0.0;
    #pragma omp parallel for reduction(+ : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                double alpha = (fabs(R_ia[i]->rms()) > fabs(R_ia_rms[i])) ? damping_ratio_ : 0.0;

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    (*T_ia_[i])(a_ii, 0) -= (1.0 - alpha) * (*R_ia[i])(a_ii, 0) / (e_pno_[ii]->get(a_ii) - F_lmo_->get(i,i));
                }
                R_ia_rms[i] = R_ia[i]->rms();
                r_curr1 += R_ia_rms[i] * R_ia_rms[i];
            }
            r_curr1 = std::sqrt(r_curr1 / naocc);
            timer_off("DLPNO-CCSDT : R_ia");
        } // end miter

        // DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy and subsequent perturbative (Q) stage).
        std::vector<SharedMatrix> T_lower;
        T_lower.reserve(T_ia_.size() + T_iajb_.size());
        T_lower.insert(T_lower.end(), T_ia_.begin(), T_ia_.end());

        std::vector<SharedMatrix> R_lower;
        R_lower.reserve(R_ia.size() + R_iajb.size());
        R_lower.insert(R_lower.end(), R_ia.begin(), R_ia.end());
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (schur_ && i_j_to_ij_weak_[i][j] != -1) continue;
            T_lower.push_back(T_iajb_[ij]);
            R_lower.push_back(R_iajb[ij]);
        }

        auto T_lower_flat = flatten_mats(T_lower);
        auto R_lower_flat = flatten_mats(R_lower);
        auto T3_chunks = flatten_mats_chunked(T_iajbkc_, "LCCSDT T3 DIIS");
        auto R3_chunks = flatten_mats_chunked(R_iajbkc, "LCCSDT R3 DIIS");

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
        // The DIIS manager owns its copy now; do not retain a full flattened R1--R3
        // vector while it constructs dot products and extrapolates the amplitudes.
        R_diis_items.clear();
        R3_chunks.clear();
        R_lower_flat.reset();
        diis.extrapolate_from_list(T_diis_items);

        copy_flat_mats(T_lower_flat, T_lower);
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);
        copy_flat_mats_chunked(T3_chunks, T_iajbkc_);

        // Evaluate the canonical CCSDT energy of Eq. (51) in the local representation;
        // the final DLPNO energy assembly is given by manuscript Eqs. (111)-(113).
        e_prev = e_curr;
        e_curr = 0.0;
        e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            int ij_idx = (i < j) ? ij : ij_to_ji_[ij];

            // Update anti-symmetrized amplitudes
            Tt_iajb_[ij] = T_iajb_[ij]->clone();
            Tt_iajb_[ij]->scale(2.0);
            Tt_iajb_[ij]->subtract(T_iajb_[ij]->transpose());

            if (schur_) {
                const double e_ij = large_pair_energy(ij, T_iajb_large_[ij], T_ia_[i], T_ia_[j]);
                e_curr += e_ij;
                if (i_j_to_ij_weak_[i][j] != -1) e_weak += e_ij;
                continue;
            }
            auto tau = T_iajb_[ij]->clone();
            auto S_ij_ii = S_pno_ij_nn_[ij_idx][i];
            auto S_ij_jj = S_pno_ij_nn_[ij_idx][j];
            auto tia_temp = linalg::doublet(S_ij_ii, T_ia_[i]);
            auto tjb_temp = linalg::doublet(S_ij_jj, T_ia_[j]);

            for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                    (*tau)(a_ij, b_ij) += (*tia_temp)(a_ij, 0) * (*tjb_temp)(b_ij, 0);
                } // end b_ij
            } // end a_ij

            double e_ij = tau->vector_dot(L_iajb_[ij]);

            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }

        e_curr += singles_fock_energy();
        r_converged = fabs(r_curr1) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr2) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr3) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        // Full-triples energy in the T_CUT_TNO_FULL space.
        e_lccsdt_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        outfile->Printf("  @LCCSDT iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8.2f\n", iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2, r_curr3, iter_elapsed);

        ++iteration;

        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }
}

double DLPNOCCSDT::compute_energy() { return DLPNOCCSD::compute_energy(); }

double DLPNOCCSDT::compute_orbital_reference_energy() {
    DLPNOCCSD::compute_orbital_reference_energy();
    if (brueckner_reference_rank_ >= 3) {
        DLPNOCCSD_T::post_ccsd_correction(DLPNOCCSDPhase::SinglePoint);
        compute_full_triples_energy();
    }
    return scalar_variable("CURRENT ENERGY");
}

void DLPNOCCSDT::post_ccsd_correction(DLPNOCCSDPhase phase) {
    if (brueckner_reference_rank_ < 3) {
        DLPNOCCSD_T::post_ccsd_correction(phase);
        compute_full_triples_energy();
    } else if (lambda_requested_ && phase == DLPNOCCSDPhase::FinalBrueckner) {
        if (!options_.get_bool("DLPNO_BRUECKNER_LAMBDA1")) {
            throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
        }
        // BCCDT has already converged T3 in its last orbital iteration.
        if (write_qia_pno_) psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
        if (write_qab_pno_) psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);
        try {
            solve_lambda(true);
        } catch (...) {
            if (write_qia_pno_ && psio_->open_check(PSIF_DLPNO_QIA_PNO)) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
            if (write_qab_pno_ && psio_->open_check(PSIF_DLPNO_QAB_PNO)) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
            tno_ints_etn_.cleanup();
            throw;
        }
        if (write_qia_pno_) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
        if (write_qab_pno_) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
        tno_ints_etn_.cleanup();
    }
}

double DLPNOCCSDT::compute_full_triples_energy() {

    require_converged_brueckner_reference(3, "CCSDT");
    timer_on("DLPNO-CCSDT");

    print_header();

    if (write_qia_pno_) {
        psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
    }

    if (write_qab_pno_) {
        psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);
    }

    damping_ratio_ = options_.get_double("TRIPLES_DAMPING_RATIO");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    // Sort list of triplets based on number of TNOs (for parallel efficiency)
    std::vector<std::pair<int, int>> ijk_tnos(n_lmo_triplets);

#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        ijk_tnos[ijk] = std::make_pair(ijk, n_tno_[ijk]);
    }

    std::ranges::sort(ijk_tnos, std::greater<>{}, &std::pair<int, int>::second);

    sorted_triplets_.resize(n_lmo_triplets);
#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        sorted_triplets_[ijk] = ijk_tnos[ijk].first;
    }

    nthread_ = 1;
#ifdef _OPENMP
    nthread_ = Process::environment.get_n_threads();
#endif

    timer_on("DLPNO-CCSDT : Estimate Memory");
    estimate_memory();
    timer_off("DLPNO-CCSDT : Estimate Memory");

    // estimate_memory() may activate disk-backed storage, so open the Einsums 2.0
    // .etn tensor store only after the automatic memory decision has been made.
    if (disk_ints_) {
        tno_ints_etn_.open_write(dlpno_etn_scratch_path("dlpno_tno_ints", PSIF_DLPNO_QIA_TNO, this));
    }

    try {
        timer_on("DLPNO-CCSDT : Compute Integrals");
        compute_integrals();
        timer_off("DLPNO-CCSDT : Compute Integrals");

        // Compute DLPNO-CCSDT energy
        timer_on("DLPNO-CCSDT : LCCSDT iterations");
        lccsdt_iterations();
        timer_off("DLPNO-CCSDT : LCCSDT iterations");
        if (lambda_requested_ && brueckner_reference_rank_ < 3) {
            if (brueckner_orbs_ && !options_.get_bool("DLPNO_BRUECKNER_LAMBDA1")) {
                throw PSIEXCEPTION("DLPNO_BRUECKNER_LAMBDA1 = false is not supported for CCSDT and higher Lambda equations.");
            }
            solve_lambda(true);
        }
    } catch (...) {
        if (write_qia_pno_ && psio_->open_check(PSIF_DLPNO_QIA_PNO)) psio_->close(PSIF_DLPNO_QIA_PNO, 0);
        if (write_qab_pno_ && psio_->open_check(PSIF_DLPNO_QAB_PNO)) psio_->close(PSIF_DLPNO_QAB_PNO, 0);
        tno_ints_etn_.cleanup();
        throw;
    }

    const bool keep = (lambda_requested_ && brueckner_reference_rank_ == 3) || algorithm_ == DLPNOMethod::CCSDTQ;
    if (write_qia_pno_) psio_->close(PSIF_DLPNO_QIA_PNO, keep);
    if (write_qab_pno_) psio_->close(PSIF_DLPNO_QAB_PNO, keep);
    if (disk_ints_ && !keep) {
        tno_ints_etn_.cleanup();
    }

    timer_off("DLPNO-CCSDT");

    // de_lccsd_t_screened_ is the screened-triplet component carried forward from the
    // preceding DLPNO-(T) calculation.
    double e_scf = reference_energy_;
    double e_ccsdt_corr = e_lccsdt_ + de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ +
                          de_dipole_ + de_pno_total_;
    double e_ccsdt_total = e_scf + e_ccsdt_corr;

    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdt_corr);
    set_scalar_variable("CCSDT TOTAL ENERGY", e_ccsdt_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdt_total);
    set_scalar_variable("T CORRECTION ENERGY",
                        e_ccsdt_total - variables_["CCSD TOTAL ENERGY"]);

    print_results();

    return e_ccsdt_total;
}

void DLPNOCCSDT::print_results() {

    const int naocc = i_j_to_ij_.size();
    double t1diag = 0.0;
#pragma omp parallel for reduction(+ : t1diag)
    for (int i = 0; i < naocc; ++i) {
        t1diag += T_ia_[i]->vector_dot(T_ia_[i]);
    }
    t1diag = std::sqrt(t1diag / (2.0 * naocc));
    outfile->Printf("\n  T1 Diagnostic: %8.8f \n", t1diag);
    // Lee and Taylor's conventional 0.02 closed-shell threshold was defined from CCSD
    // singles amplitudes (Int. J. Quantum Chem. 36, 199, 1989; DOI: 10.1002/qua.560360824).
    // No distinct, generally accepted CCSDT-specific cutoff is available, so retain 0.02
    // as a conservative warning about the single-reference description.
    constexpr double closed_shell_t1_warning = 0.02;
    if (t1diag > closed_shell_t1_warning) {
        outfile->Printf("    WARNING: T1 Diagnostic is greater than 0.02; single-reference coupled-cluster "
                        "results may be unreliable.\n");
    }
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);

    double e_total = e_lccsdt_ + de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ +
                     de_pno_total_;
    const double e_ccsdt_total = reference_energy_ + e_total;
    const double ccsdt_minus_ccsd = e_ccsdt_total - variables_["CCSD TOTAL ENERGY"];
    // The weak-pair T1 T1 energy changes when the singles relax in CCSDT.
    const double ccsdt_minus_ccsd_t = e_ccsdt_total - variables_["CCSD(T) TOTAL ENERGY"];

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDT Correlation Energy: %16.12f \n", e_total);
    outfile->Printf("    LCCSDT Correlation Energy:          %16.12f \n", e_lccsdt_);
    outfile->Printf("    Screened Triplets Contribution:     %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("    CCSDT - CCSD Energy:                %16.12f \n", ccsdt_minus_ccsd);
    outfile->Printf("    CCSDT - CCSD(T) Energy:             %16.12f \n", ccsdt_minus_ccsd_t);
    outfile->Printf("\n\n  @Total DLPNO-CCSDT Energy: %16.12f \n", e_ccsdt_total);
}

#endif  // USING_Einsums

}  // namespace dlpno
}  // namespace psi
