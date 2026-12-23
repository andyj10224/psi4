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

inline int triple_key(int i, int j, int k, int naocc) { return i * naocc * naocc + j * naocc + k; }

inline double cube_get(const SharedMatrix& X, int n, int a, int b, int c) { return X->get(a, b * n + c); }

inline void cube_set(const SharedMatrix& X, int n, int a, int b, int c, double value) { X->set(a, b * n + c, value); }

inline void cube_add(const SharedMatrix& X, int n, int a, int b, int c, double value) {
    X->add(0, a, b * n + c, value);
}

// The K and work cubes are local to the current triplet.
void ro_contract_vvv_t2(const SharedMatrix& K_ovvv, const SharedMatrix& T_ij, const SharedMatrix& W_ijk,
                        int n, bool transpose_t) {
    K_ovvv->reshape(n * n, n);
    W_ijk->reshape(n * n, n);
    W_ijk->gemm(false, transpose_t, 1.0, K_ovvv, T_ij, 0.0);
    W_ijk->reshape(n, n * n);
    K_ovvv->reshape(n, n * n);
}

// Only the O(n^3) index permutation remains outside BLAS.  Reuse one work
// cube for successive contractions rather than keeping four products live.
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

// Full spin-dependent virtual Fock action, with no semicanonical or
// spin-averaging approximation.  Fixed-a slices handle the middle index
// without transposing an entire cube or allocating another work tensor.
void ro_add_virtual_fock(const SharedMatrix& residual, const SharedMatrix& T,
                        const std::array<SharedMatrix, 3>& F, double occupied_diagonal, int n) {
    const int nn = n * n;
    auto t = T->get_pointer();
    auto r = residual->get_pointer();
    C_DAXPY(static_cast<size_t>(n) * nn, -occupied_diagonal, t, 1, r, 1);
    C_DGEMM('N', 'N', n, nn, n, 1.0, F[0]->get_pointer(), n, t, nn, 1.0, r, nn);
    C_DGEMM('N', 'T', nn, n, n, 1.0, t, n, F[2]->get_pointer(), n, 1.0, r, n);
    for (int a = 0; a < n; ++a) {
        const size_t offset = static_cast<size_t>(a) * nn;
        C_DGEMM('N', 'N', n, n, n, 1.0, F[1]->get_pointer(), n, t + offset, n, 1.0, r + offset, n);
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

SharedMatrix RO_DLPNOCCSD_T::ro_matmul_3d(SharedMatrix A, SharedMatrix X, int dim_old, int dim_new) {
    // X(new,old); A'[a,b,c] = X(a,I) X(b,J) X(c,K) A[I,J,K].
    auto A_new = linalg::doublet(X, A, false, false);
    A_new->reshape(dim_new * dim_old, dim_old);
    A_new = linalg::doublet(A_new, X, false, true);

    // A_new is now (a,J,c). Contract J in fixed-a slices to produce
    // (a,b,c) directly, avoiding two full-cube permutations and their buffers.
    SharedMatrix A_ijk = std::make_shared<Matrix>(dim_new, dim_new * dim_new);
    for (int a = 0; a < dim_new; ++a) {
        C_DGEMM('N', 'N', dim_new, dim_new, dim_old, 1.0, X->get_pointer(), dim_old,
                A_new->get_pointer() + static_cast<size_t>(a) * dim_old * dim_new, dim_new, 0.0,
                A_ijk->get_pointer() + static_cast<size_t>(a) * dim_new * dim_new, dim_new);
    }
    return A_ijk;
}

SharedMatrix RO_DLPNOCCSD_T::ro_triples_permuter(const SharedMatrix& X, TripleSpinCase spin, int i, int j, int k) {
    const int n = X->nrow();
    // Callers only read the permuted tensor. An identity permutation may
    // safely share the old Jacobi generation, including disk-loaded blocks.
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
    const int nbf = basisset_->nbf();
    const int npao = C_pao_->ncol();
    const int natom = molecule_->natom();

    auto rebuild_maps = [&]() {
        for (auto& ijk_map : i_j_k_to_ijk_spin_) ijk_map.clear();
        for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++ijk) {
            int i, j, k;
            std::tie(i, j, k) = ijk_to_i_j_k_ro_[ijk];
            for (TripleSpinCase spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                auto& ijk_map = i_j_k_to_ijk_spin_[ts];
                if (spin == TripleSpinCase::AAB || spin == TripleSpinCase::BBA) {
                    ijk_map[triple_key(i, j, k, naocc)] = ijk;
                    ijk_map[triple_key(j, i, k, naocc)] = ijk;
                } else {
                    const std::array<std::array<int, 3>, 6> permutations = {
                        std::array<int, 3>{i, j, k}, std::array<int, 3>{i, k, j}, std::array<int, 3>{j, i, k},
                        std::array<int, 3>{j, k, i}, std::array<int, 3>{k, i, j}, std::array<int, 3>{k, j, i}};
                    for (const auto& p : permutations) ijk_map[triple_key(p[0], p[1], p[2], naocc)] = ijk;
                }
            }
        }
    };

    if (prescreening) {
        ijk_to_i_j_k_ro_.clear();
        for (auto& active : active_ijk_spin_) active.clear();

        const int max_weak_pairs = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");
        for (int i = 0; i < naocc; ++i) {
            for (int j = i + 1; j < naocc; ++j) {
                const int ij = i_j_to_ij_[i][j];
                if (ij == -1) continue;
                for (int k : lmopair_to_lmos_[ij]) {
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

                    if (!std::any_of(active.begin(), active.end(), [](bool value) { return value; })) continue;
                    ijk_to_i_j_k_ro_.emplace_back(i, j, k);
                    for (int ts = 0; ts < 4; ++ts) active_ijk_spin_[ts].push_back(active[ts]);
                }
            }
        }
    } else {
        const double t_cut_triples_weak = options_.get_double("T_CUT_TRIPLES_WEAK");
        de_lccsd_t_screened_ro_ = 0.0;
        de_lccsd_t_screened_spin_ro_.fill(0.0);

        std::vector<std::tuple<int, int, int>> retained_triplets;
        std::array<std::vector<bool>, 4> retained_active;
        for (int old_ijk = 0; old_ijk < static_cast<int>(ijk_to_i_j_k_ro_.size()); ++old_ijk) {
            if (std::fabs(e_ijk_ro_[old_ijk]) < t_cut_triples_weak) {
                for (TripleSpinCase spin : kTripleSpins) {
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

    rebuild_maps();

    const int ntriplets = ijk_to_i_j_k_ro_.size();
    tno_scale_ro_.assign(ntriplets, 1.0);

    SparseMap lmo_to_ribfs(naocc);
    SparseMap lmo_to_paos(naocc);
    const double t_cut_mkn = options_.get_double(prescreening ? "T_CUT_MKN_TRIPLES_PRE" : "T_CUT_MKN_TRIPLES");
    const double t_cut_do = options_.get_double(prescreening ? "T_CUT_DO_TRIPLES_PRE" : "T_CUT_DO_TRIPLES");

    if (prescreening) lmo_populations_ = lmo_populations(true);
    for (int i = 0; i < naocc; ++i) {
        const double* mkn_pop = lmo_populations_->pointer()[i];
        for (int atom = 0; atom < natom; ++atom) {
            if (std::fabs(mkn_pop[atom]) <= t_cut_mkn) continue;
            lmo_to_ribfs[i] = merge_lists(lmo_to_ribfs[i], atom_to_ribf_[atom]);
        }

        std::vector<int> paos_i;
        for (int u = 0; u < nbf; ++u) {
            if (std::fabs(DOI_iu_->get(i, u)) > t_cut_do) paos_i.push_back(u);
        }
        lmo_to_paos[i] = contract_lists(paos_i, atom_to_bf_);
        // The appended SOMOs are mandatory beta virtuals and must be present in every triples domain.
        for (int u = nbf; u < npao; ++u) lmo_to_paos[i].push_back(u);
    }

    lmotriplet_to_ribfs_ro_.assign(ntriplets, {});
    lmotriplet_to_lmos_ro_.assign(ntriplets, {});
    lmotriplet_to_paos_ro_.assign(ntriplets, {});

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_ro_[ijk];
        lmotriplet_to_ribfs_ro_[ijk] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], lmo_to_ribfs[k]));
        lmotriplet_to_paos_ro_[ijk] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], lmo_to_paos[k]));
        for (int l : lmopair_to_lmos_[i_j_to_ij_[i][j]]) {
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
    std::sort(ijk_e_pairs.begin(), ijk_e_pairs.end(),
              [](const auto& lhs, const auto& rhs) { return std::fabs(lhs.second) > std::fabs(rhs.second); });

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

void RO_DLPNOCCSD_T::ro_tno_transform(double tno_tolerance, TNOEigenpairs* tno_cache) {
    timer_on("RO TNO Transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int ntriplets = ijk_to_i_j_k_ro_.size();

    n_tno_ro_.assign(ntriplets, 0);
    for (auto& fock : F_tno_spin_) fock.assign(ntriplets, nullptr);

    // D_ij = [D(T_ij^aa)/4 + D(T_ij^ab)/2 + D(T_ij^ba)/2 + D(T_ij^bb)/4] / (1 + delta_ij)
    auto build_pair_density = [&](int ij) {
        const int npno_ij = n_pno_[ij];
        SharedMatrix D_ij = std::make_shared<Matrix>(npno_ij, npno_ij);
        D_ij->zero();

        auto add_density = [&](const SharedMatrix& T_ij, double scale) {
            SharedMatrix D_ij_spin = linalg::doublet(T_ij, T_ij, false, true);
            D_ij_spin->add(linalg::doublet(T_ij, T_ij, true, false));
            D_ij_spin->scale(scale);
            D_ij->add(D_ij_spin);
        };

        // The spin trace includes both mixed-spin orientations and exactly recovers the established restricted
        // density D(T) + 1/2 D(T - T^T) when the alpha and beta amplitudes coincide.
        add_density(T_iajb_spin_[static_cast<int>(DoubleSpinCase::AA)][ij], 0.25);
        add_density(T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)][ij], 0.5);
        // D(T) = T T^T + T^T T is invariant to transposing T.
        // Use AB(ji) directly for BA(ij), avoiding an amplitude copy.
        add_density(T_iajb_spin_[static_cast<int>(DoubleSpinCase::AB)][ij_to_ji_[ij]], 0.5);
        add_density(T_iajb_spin_[static_cast<int>(DoubleSpinCase::BB)][ij], 0.25);
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i == j) D_ij->scale(0.5);
        return D_ij;
    };

    const size_t budget = static_cast<size_t>(0.9 * memory_ / sizeof(double));
    const size_t fixed = ro_triples_fixed_memory();
    size_t cache_budget = fixed < budget ? std::min(static_cast<size_t>(memory_ / (20 * sizeof(double))),
                                                    (budget - fixed) / 2) : 0;
    SharedMatrix F_pao_avg = F_pao_a_->clone();
    F_pao_avg->add(F_pao_b_);
    F_pao_avg->scale(0.5);

    auto tno_cutoff = [&](int ijk) { return tno_scale_ro_[ijk] * tno_tolerance; };
    std::vector<SharedVector> e_tno;
    build_tnos(ijk_to_i_j_k_ro_, lmotriplet_to_paos_ro_, F_pao_avg, nsomo, cache_budget, build_pair_density,
               tno_cutoff, tno_cache, X_tno_ro_, e_tno);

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
        for (SpinCase sigma : kSpins) {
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
    for (int ntno : n_tno_ro_) {
        tno_count_total += ntno;
        tno_count_min = std::min(tno_count_min, ntno);
        tno_count_max = std::max(tno_count_max, ntno);
    }
    outfile->Printf("    RO TNOs per shared triplet domain: avg %d, min %d, max %d\n\n",
                    tno_count_total / ntriplets, tno_count_min, tno_count_max);
    timer_off("RO TNO Transform");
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
            T_iajbkc_spin_[ts].assign(ntriplets, nullptr);
            t_disk_generation_ro_[ts].assign(ntriplets, 0);
        }
    }
    e_ijk_ro_.assign(ntriplets, 0.0);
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
    std::sort(ijk_cost_tuple.begin(), ijk_cost_tuple.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.second > rhs.second; });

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
            const size_t generations = (!write_intermediates_ro_ ? 2 : 0) + (!write_amplitudes_ro_ ? 1 : 0);
            for (int ijk = 0; ijk < ntriplets; ++ijk) {
                const size_t n = n_tno_ro_[ijk];
                for (int ts = 0; ts < 4; ++ts)
                    if (active_ijk_spin_[ts][ijk]) resident += generations * n * n * n;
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
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_ro_[ijk];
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
        for (int p = 0; p < 3; ++p) K_ovvv[p] = contract_vv(q_ov_metric[p], q_vv, ntno);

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

        std::unordered_map<long long, SharedMatrix> T2_tno;
        auto project_T2 = [&](int p, int q, SpinCase spin_p, SpinCase spin_q) -> SharedMatrix {
            const long long key = (((static_cast<long long>(p) * naocc + q) * 2 + static_cast<int>(spin_p)) * 2 +
                                   static_cast<int>(spin_q));
            auto found = T2_tno.find(key);
            if (found != T2_tno.end()) return found->second;

            SharedMatrix T_pq = std::make_shared<Matrix>(ntno, ntno);
            if ((spin_p == SpinCase::Beta && p >= nbocc) || (spin_q == SpinCase::Beta && q >= nbocc)) {
                T2_tno[key] = T_pq;
                return T_pq;
            }
            const int pq = i_j_to_ij_[p][q];
            if (pq == -1) {
                T2_tno[key] = T_pq;
                return T_pq;
            }
            SharedMatrix S_pao_ijk =
                submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pq], lmotriplet_to_paos_ro_[ijk]);
            S_pao_ijk = linalg::doublet(S_pao_ijk, X_tno_ro_[ijk]);
            SharedMatrix S_pq_ijk = linalg::doublet(X_pno_[pq], S_pao_ijk, true, false);
            T_pq = linalg::triplet(S_pq_ijk, T_iajb_spin_helper(pq, spin_p, spin_q), S_pq_ijk, true,
                                        false, false);
            const int ntno_alpha = ntno - nsomo;
            if (spin_p == SpinCase::Alpha) {
                for (int a = ntno_alpha; a < ntno; ++a) T_pq->zero_row(0, a);
            }
            if (spin_q == SpinCase::Alpha) {
                for (int b = ntno_alpha; b < ntno; ++b) T_pq->zero_column(0, b);
            }
            T2_tno[key] = T_pq;
            return T_pq;
        };

        std::unordered_map<long long, SharedMatrix> T1_tno;
        auto project_T1 = [&](int p, SpinCase spin) -> SharedMatrix {
            const long long key = static_cast<long long>(p) * 2 + static_cast<int>(spin);
            auto found = T1_tno.find(key);
            if (found != T1_tno.end()) return found->second;
            SharedMatrix T_p = std::make_shared<Matrix>(ntno, 1);
            if (spin == SpinCase::Beta && p >= nbocc) {
                T1_tno[key] = T_p;
                return T_p;
            }
            const int pp = i_j_to_ij_[p][p];
            SharedMatrix S_pao_ijk =
                submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pp], lmotriplet_to_paos_ro_[ijk]);
            S_pao_ijk = linalg::doublet(S_pao_ijk, X_tno_ro_[ijk]);
            SharedMatrix S_pp_ijk = linalg::doublet(X_pno_[pp], S_pao_ijk, true, false);
            T_p = linalg::doublet(S_pp_ijk, T_ia_spin_[static_cast<int>(spin)][p], true, false);
            if (spin == SpinCase::Alpha) {
                for (int a = ntno - nsomo; a < ntno; ++a) T_p->set(a, 0, 0.0);
            }
            T1_tno[key] = T_p;
            return T_p;
        };

        std::unordered_map<long long, SharedMatrix> Fia_tno;
        auto project_Fia = [&](int p, SpinCase spin) -> SharedMatrix {
            const long long key = static_cast<long long>(p) * 2 + static_cast<int>(spin);
            auto found = Fia_tno.find(key);
            if (found != Fia_tno.end()) return found->second;
            SharedMatrix F_pa = std::make_shared<Matrix>(ntno, 1);
            if (spin == SpinCase::Beta && p >= nbocc) {
                Fia_tno[key] = F_pa;
                return F_pa;
            }
            SharedMatrix F_pu = submatrix_rows_and_cols(*F_lmo_pao_spin[static_cast<int>(spin)], {p},
                                                       lmotriplet_to_paos_ro_[ijk]);
            F_pa = linalg::doublet(F_pu, X_tno_ro_[ijk])->transpose();
            if (spin == SpinCase::Alpha) {
                for (int a = ntno - nsomo; a < ntno; ++a) F_pa->set(a, 0, 0.0);
            }
            Fia_tno[key] = F_pa;
            return F_pa;
        };

        SharedMatrix W_tmp = std::make_shared<Matrix>(ntno, ntno * ntno);
        SharedMatrix T_l_ab = std::make_shared<Matrix>(nlmo, ntno * ntno);
        // (jl|kc) t_{il}^{ab}   (l,c)^T (l,a*b) -> (c,a*b) before permutation.
        auto add_K_ooov_T2 = [&](const SharedMatrix& W_ijk, const SharedMatrix& K_ooov_ijk, int p,
                               SpinCase first_spin, SpinCase second_spin, bool local_first,
                               const std::array<int, 3>& axes, double scale) {
            if (nlmo == 0) return;
            const size_t nn = static_cast<size_t>(ntno) * ntno;
            for (int l_ijk = 0; l_ijk < nlmo; ++l_ijk) {
                const int l = lmotriplet_to_lmos_ro_[ijk][l_ijk];
                const auto T_pl = local_first ? project_T2(l, p, first_spin, second_spin)
                                              : project_T2(p, l, first_spin, second_spin);
                ::memcpy(T_l_ab->get_pointer() + l_ijk * nn, T_pl->get_pointer(), nn * sizeof(double));
            }
            W_tmp->gemm(true, false, 1.0, K_ooov_ijk, T_l_ab, 0.0);
            ro_add_permuted_cube(W_ijk, W_tmp, ntno, axes, scale);
        };

        // p, q, r index the three occupied slots (i,j,k). The same-spin
        // expressions apply to both AAA and BBB.
        auto compute_W_pqr = [&](int p, int q, int r, SpinCase spin) {
            SharedMatrix W_pqr = std::make_shared<Matrix>(ntno, ntno * ntno);
            const auto T_qr = project_T2(occ[q], occ[r], spin, spin);
            // -K_p(c,b,d) T_qr(d,a) - K_p(b,c,d) T_qr(a,d)
            ro_contract_vvv_t2(K_ovvv[p], T_qr, W_tmp, ntno, false);
            ro_add_permuted_cube(W_pqr, W_tmp, ntno, {2, 1, 0}, -1.0);
            ro_contract_vvv_t2(K_ovvv[p], T_qr, W_tmp, ntno, true);
            ro_add_permuted_cube(W_pqr, W_tmp, ntno, {1, 2, 0}, -1.0);
            add_K_ooov_T2(W_pqr, K_ooov[q][r], occ[p], spin, spin, false, {0, 2, 1}, 1.0);
            add_K_ooov_T2(W_pqr, K_ooov[r][q], occ[p], spin, spin, false, {0, 1, 2}, 1.0);
            return W_pqr;
        };

        auto compute_W_aaa = [&](SpinCase spin) {
            const std::array<std::array<int, 3>, 3> perms = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 0, 2}, std::array<int, 3>{2, 1, 0}};
            const std::array<double, 3> signs = {1.0, -1.0, -1.0};
            std::array<SharedMatrix, 3> Wperms;
            for (int p = 0; p < 3; ++p) {
                Wperms[p] = compute_W_pqr(perms[p][0], perms[p][1], perms[p][2], spin);
            }
            SharedMatrix W_ijk = std::make_shared<Matrix>(ntno, ntno * ntno);
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        double W_abc = 0.0;
                        for (int p = 0; p < 3; ++p) {
                            W_abc +=
                                signs[p] * (cube_get(Wperms[p], ntno, a, b, c) - cube_get(Wperms[p], ntno, b, a, c) -
                                            cube_get(Wperms[p], ntno, c, b, a));
                        }
                        cube_set(W_ijk, ntno, a, b, c, W_abc);
                    }
                }
            }
            return W_ijk;
        };

        auto compute_V_pqr = [&](int p, int q, int r, SpinCase spin) {
            SharedMatrix V_pqr = std::make_shared<Matrix>(ntno, ntno * ntno);
            const SharedMatrix T_p = project_T1(occ[p], spin);
            const auto F_p = project_Fia(occ[p], spin);
            const auto T_qr = project_T2(occ[q], occ[r], spin, spin);
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        const double V_abc = (K_ovov[q][r]->get(b, c) - K_ovov[q][r]->get(c, b)) * T_p->get(a, 0) +
                                             F_p->get(a, 0) * T_qr->get(b, c);
                        cube_set(V_pqr, ntno, a, b, c, V_abc);
                    }
                }
            }
            return V_pqr;
        };

        auto compute_V_aaa = [&](SpinCase spin) {
            const std::array<std::array<int, 3>, 3> perms = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 0, 2}, std::array<int, 3>{2, 1, 0}};
            const std::array<double, 3> signs = {1.0, -1.0, -1.0};
            std::array<SharedMatrix, 3> Vperms;
            for (int p = 0; p < 3; ++p) {
                Vperms[p] = compute_V_pqr(perms[p][0], perms[p][1], perms[p][2], spin);
            }
            SharedMatrix V_ijk = std::make_shared<Matrix>(ntno, ntno * ntno);
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        double V_abc = 0.0;
                        for (int p = 0; p < 3; ++p) {
                            V_abc +=
                                signs[p] * (cube_get(Vperms[p], ntno, a, b, c) - cube_get(Vperms[p], ntno, b, a, c) -
                                            cube_get(Vperms[p], ntno, c, b, a));
                        }
                        cube_set(V_ijk, ntno, a, b, c, V_abc);
                    }
                }
            }
            return V_ijk;
        };

        // For AAB and BBA, i and j have the same spin.
        // W_ijk^{abc} = (1 - P_ij) W_pij^{abc} + (1 - P_ab) W_pab^{abc}
        auto W_pij = [&](int p, int q, SpinCase spin_ij, SpinCase spin_k) {
            constexpr int r = 2;
            SharedMatrix W_pq = std::make_shared<Matrix>(ntno, ntno * ntno);
            const auto T_qr = project_T2(occ[q], occ[r], spin_ij, spin_k);
            const auto T_pr = project_T2(occ[p], occ[r], spin_ij, spin_k);
            ro_contract_vvv_t2(K_ovvv[p], T_qr, W_tmp, ntno, false);
            ro_add_permuted_cube(W_pq, W_tmp, ntno, {0, 1, 2}, 1.0);
            ro_contract_vvv_t2(K_ovvv[q], T_pr, W_tmp, ntno, true);
            ro_add_permuted_cube(W_pq, W_tmp, ntno, {1, 2, 0}, 1.0);
            ro_contract_vvv_t2(K_ovvv[p], T_qr, W_tmp, ntno, true);
            ro_add_permuted_cube(W_pq, W_tmp, ntno, {0, 2, 1}, 1.0);
            ro_contract_vvv_t2(K_ovvv[q], T_pr, W_tmp, ntno, false);
            ro_add_permuted_cube(W_pq, W_tmp, ntno, {1, 0, 2}, 1.0);
            add_K_ooov_T2(W_pq, K_ooov[q][r], occ[p], spin_ij, spin_ij, false, {2, 0, 1}, -1.0);
            add_K_ooov_T2(W_pq, K_ooov[r][p], occ[q], spin_ij, spin_k, false, {0, 1, 2}, -1.0);
            add_K_ooov_T2(W_pq, K_ooov[r][q], occ[p], spin_ij, spin_k, false, {1, 0, 2}, -1.0);
            return W_pq;
        };

        auto W_pab = [&](SpinCase spin_ij, SpinCase spin_k) {
            constexpr int p = 0, q = 1, r = 2;
            SharedMatrix W_ab = std::make_shared<Matrix>(ntno, ntno * ntno);
            const SharedMatrix T_pq = project_T2(occ[p], occ[q], spin_ij, spin_ij);
            ro_contract_vvv_t2(K_ovvv[r], T_pq, W_tmp, ntno, true);
            ro_add_permuted_cube(W_ab, W_tmp, ntno, {2, 1, 0}, 1.0);
            add_K_ooov_T2(W_ab, K_ooov[q][p], occ[r], spin_ij, spin_k, true, {0, 1, 2}, -1.0);
            add_K_ooov_T2(W_ab, K_ooov[p][q], occ[r], spin_ij, spin_k, true, {1, 0, 2}, -1.0);
            return W_ab;
        };

        auto compute_W_aab = [&](SpinCase spin_ij, SpinCase spin_k) {
            const auto W_ijk_pij = W_pij(0, 1, spin_ij, spin_k);
            const auto W_jik_pij = W_pij(1, 0, spin_ij, spin_k);
            const auto W_ijk_pab = W_pab(spin_ij, spin_k);
            SharedMatrix W_ijk = std::make_shared<Matrix>(ntno, ntno * ntno);
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        cube_set(W_ijk, ntno, a, b, c,
                                 cube_get(W_ijk_pij, ntno, a, b, c) - cube_get(W_jik_pij, ntno, a, b, c) +
                                     cube_get(W_ijk_pab, ntno, a, b, c) - cube_get(W_ijk_pab, ntno, b, a, c));
                    }
                }
            }
            return W_ijk;
        };

        auto V_pij = [&](int p, int q, SpinCase spin_ij, SpinCase spin_k) {
            constexpr int r = 2;
            SharedMatrix V_pq = std::make_shared<Matrix>(ntno, ntno * ntno);
            const SharedMatrix T_p = project_T1(occ[p], spin_ij);
            const auto T_q = project_T1(occ[q], spin_ij);
            const auto T_r = project_T1(occ[r], spin_k);
            const auto F_p = project_Fia(occ[p], spin_ij);
            const auto F_q = project_Fia(occ[q], spin_ij);
            const auto T_qr = project_T2(occ[q], occ[r], spin_ij, spin_k);
            const auto T_pr = project_T2(occ[p], occ[r], spin_ij, spin_k);
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        const double V_abc = K_ovov[q][r]->get(b, c) * T_p->get(a, 0) +
                                             K_ovov[p][r]->get(a, c) * T_q->get(b, 0) +
                                             K_ovov[p][q]->get(a, b) * T_r->get(c, 0) +
                                             F_p->get(a, 0) * T_qr->get(b, c) + F_q->get(b, 0) * T_pr->get(a, c);
                        cube_set(V_pq, ntno, a, b, c, V_abc);
                    }
                }
            }
            return V_pq;
        };

        auto compute_V_aab = [&](SpinCase spin_ij, SpinCase spin_k) {
            constexpr int p = 0, q = 1, r = 2;
            const auto V_ijk_pij = V_pij(p, q, spin_ij, spin_k);
            const auto V_jik_pij = V_pij(q, p, spin_ij, spin_k);
            const auto F_r = project_Fia(occ[r], spin_k);
            const SharedMatrix T_pq = project_T2(occ[p], occ[q], spin_ij, spin_ij);
            SharedMatrix V_ijk = std::make_shared<Matrix>(ntno, ntno * ntno);
            // The direct-minus-exchanged blocks already contain all four
            // P(ij)P(ab) [t_i^a (jb|kc)] terms. Adding an unpermuted copy
            // would double count one term and break occupied-orbital invariance.
            for (int a = 0; a < ntno; ++a) {
                for (int b = 0; b < ntno; ++b) {
                    for (int c = 0; c < ntno; ++c) {
                        cube_set(V_ijk, ntno, a, b, c,
                                 cube_get(V_ijk_pij, ntno, a, b, c) - cube_get(V_jik_pij, ntno, a, b, c) +
                                     F_r->get(c, 0) * T_pq->get(a, b));
                    }
                }
            }
            return V_ijk;
        };

        for (TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            const auto spins = get_spin_triple(spin);

            if (coulomb.X_pao) {
                // In the closed-shell limit AB is the spatial T2. AA and BB
                // already contain exchange and would spoil the RHF direct term.
                auto T2_direct = [&](int p, int q, int l) {
                    if (!nsomo) return project_T2(occ[p], l, SpinCase::Alpha, SpinCase::Beta);
                    return project_T2(occ[p], l, spins[p], spins[q]);
                };
                TripletMatrices T1, T2, Fov;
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
                    Fov[p] = submatrix_rows_and_cols(*F_lmo_pao_spin[s[p]], {occ[p]}, lmotriplet_to_paos_ro_[ijk]);
                    T1[p] = project_T1(occ[p], spins[p]);
                    T2[p] = T2_direct(p, q, occ[q]);
                }
                // One direct term per active spin assignment. For a closed-shell
                // repeated triplet only AAB and BBA survive, sharing 8 p_ijk = 4.
                const double prefactor_tno = !nsomo && (i == k || j == k) ? 2.0 : 1.0;
                de_tno_ijk[ijk][ts] = prefactor_tno * coulomb.energy(
                    F_ii_jj_kk, T1, T2, {K_ovov[0][1], K_ovov[1][2], K_ovov[2][0]}, Fov, e_tno_spin, s, nvir,
                    [&](int p, int q, int l) { return T2_direct(p, q, lmotriplet_to_lmos_ro_[ijk][l]); }).first;
            }

            SharedMatrix W_ijk;
            SharedMatrix V_ijk;
            if (spin == TripleSpinCase::AAA) {
                W_ijk = compute_W_aaa(SpinCase::Alpha);
                V_ijk = compute_V_aaa(SpinCase::Alpha);
            } else if (spin == TripleSpinCase::BBB) {
                W_ijk = compute_W_aaa(SpinCase::Beta);
                V_ijk = compute_V_aaa(SpinCase::Beta);
            } else {
                const SpinCase spin_ij = spins[0];
                const SpinCase spin_k = spins[2];
                W_ijk = compute_W_aab(spin_ij, spin_k);
                V_ijk = compute_V_aab(spin_ij, spin_k);
            }
            W_ijk->set_name(std::string("RO W ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            V_ijk->set_name(std::string("RO V ") + triple_spin_label(spin) + " " + std::to_string(ijk));
            triples_spin_enforcer(W_ijk, spin, i, j, k);
            triples_spin_enforcer(V_ijk, spin, i, j, k);

            // t_ijk^{abc} = W_ijk^{abc} / (F_ii + F_jj + F_kk - F_aa - F_bb - F_cc)
            SharedMatrix T_ijk = W_ijk->clone();
            T_ijk->set_name(std::string("RO T ") + triple_spin_label(spin) + " " + std::to_string(ijk));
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

            if (!save_memory) continue;
            if (write_intermediates_ro_) {
#pragma omp critical(ro_triples_psio)
                {
                    W_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    V_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                }
            } else {
                W_iajbkc_spin_[ts][ijk] = W_ijk;
                V_iajbkc_spin_[ts][ijk] = V_ijk;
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
    std::unordered_set<const Matrix*> counted;
    auto add = [&](const SharedMatrix& matrix) {
        if (matrix && counted.insert(matrix.get()).second)
            for (int h = 0; h < matrix->nirrep(); ++h) words += matrix->size(h);
    };
    for (const auto& blocks : T_ia_spin_) for (const auto& matrix : blocks) add(matrix);
    for (const auto& blocks : T_iajb_spin_) for (const auto& matrix : blocks) add(matrix);
    for (const auto& matrix : X_pno_) add(matrix);
    for (const auto& matrix : X_tno_ro_) add(matrix);
    for (const auto& blocks : F_tno_spin_) for (const auto& matrix : blocks) add(matrix);
    for (const auto& matrix : {C_lmo_, C_lmo_previous_, C_pao_, S_pao_, F_pao_, F_pao_a_, F_pao_b_,
                               F_lmo_, F_lmo_a_, F_lmo_b_, F_lmo_pao_, F_ao_, F_reference_a_, F_reference_b_,
                               full_metric_, DOI_ij_, DOI_iu_, DOI_uv_, dipole_pair_e_, dipole_pair_e_bound_,
                               er_thc_x_ao_, er_thc_Z_}) add(matrix);
    // AO reference data can be shared with the wavefunction above.
    for (const auto& matrix : {reference_wavefunction_->Ca(), reference_wavefunction_->Cb(),
                               reference_wavefunction_->Fa(), reference_wavefunction_->Fb(),
                               reference_wavefunction_->Da(), reference_wavefunction_->Db(),
                               reference_wavefunction_->S(), reference_wavefunction_->H()}) add(matrix);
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
        const size_t moments = 10 * n * n * n + (13 * l + 36) * n * n +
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
    // An explicit request to write amplitudes places both Jacobi generations
    // on disk.  Automatic memory control may instead select the hybrid mode
    // with current T resident and only next T on disk.
    write_next_amplitudes_ro_ = write_amplitudes_ro_;

    const size_t integral_memory = qij_memory_ + qia_memory_ + qab_memory_;
    const size_t fixed_memory = ro_triples_fixed_memory();
    const size_t w_memory = cube_elements;
    const size_t v_memory = cube_elements;
    const size_t current_t_memory = cube_elements;
    const size_t next_t_memory = cube_elements;

    size_t nthreads = 1;
#ifdef _OPENMP
    nthreads = static_cast<size_t>(omp_get_max_threads());
#endif
    // Per worker, allow room for W, a cloned T, the residual, neighbor
    // permutation/projection buffers, and the transient promoted T block.
    // This is deliberately conservative; persistent generations are counted
    // separately below.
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
        fixed_memory + w_memory + v_memory + current_t_memory + next_t_memory + workspace_memory + fock_workspace;
    size_t resident_memory = fixed_memory + workspace_memory + fock_workspace;
    if (!write_intermediates_ro_) resident_memory += w_memory + v_memory;
    if (!write_amplitudes_ro_) resident_memory += current_t_memory;
    if (!write_next_amplitudes_ro_) resident_memory += next_t_memory;

    const auto exceeds_memory = [&]() {
        return static_cast<double>(resident_memory) * sizeof(double) > 0.9 * static_cast<double>(memory_);
    };

    // Immutable W/V are consumed once per block and are therefore the
    // highest-throughput tensors to spill.  Preserve current T in memory as
    // long as possible because every residual can request several neighbor
    // amplitudes.
    if (toggle_memory_ && !write_intermediates_ro_ && exceeds_memory()) {
        write_intermediates_ro_ = true;
        resident_memory -= w_memory + v_memory;
    }
    if (toggle_memory_ && !write_next_amplitudes_ro_ && exceeds_memory()) {
        write_next_amplitudes_ro_ = true;
        resident_memory -= next_t_memory;
    }
    if (toggle_memory_ && !write_amplitudes_ro_ && exceeds_memory()) {
        write_amplitudes_ro_ = true;
        write_next_amplitudes_ro_ = true;
        resident_memory -= current_t_memory;
    }
    if (toggle_memory_ && exceeds_memory())
        throw PSIEXCEPTION("Too little memory for the RO-DLPNO-(T) intermediates");

    constexpr double bytes_to_gb = 1.0e-9;
    const auto words_to_gb = [&](size_t words) { return words * sizeof(double) * bytes_to_gb; };
    outfile->Printf("\n  ==> RO-DLPNO-(T) Memory Requirements <==\n\n");
    outfile->Printf("    Active spin-resolved T cubes : %zu\n", active_spin_blocks);
    outfile->Printf("    Integral storage              : %8.3f [GB]\n", words_to_gb(integral_memory));
    outfile->Printf("    Resident orbitals/amplitudes   : %8.3f [GB]\n", words_to_gb(fixed_memory - integral_memory));
    outfile->Printf("    W generation                  : %8.3f [GB]\n", words_to_gb(w_memory));
    outfile->Printf("    V generation                  : %8.3f [GB]\n", words_to_gb(v_memory));
    outfile->Printf("    Current T generation          : %8.3f [GB]\n", words_to_gb(current_t_memory));
    outfile->Printf("    Next T generation             : %8.3f [GB]\n", words_to_gb(next_t_memory));
    outfile->Printf("    Initialization/iteration work : %8.3f [GB] (%zu iteration threads)\n",
                    words_to_gb(workspace_memory + fock_workspace), nthreads);
    outfile->Printf("    All-in-core requirement       : %8.3f [GB]\n", words_to_gb(all_in_core_memory));
    outfile->Printf("    Selected resident memory      : %8.3f [GB]\n", words_to_gb(resident_memory));
    outfile->Printf("    Automatic memory limit (90%%)  : %8.3f [GB]\n", 0.9 * memory_ * bytes_to_gb);
    outfile->Printf("    Total memory available        : %8.3f [GB]\n\n", memory_ * bytes_to_gb);
    if (write_intermediates_ro_) outfile->Printf("    Writing RO W and V intermediates to disk.\n");
    if (write_amplitudes_ro_) {
        outfile->Printf("    Writing current and next RO T generations to disk.\n");
    } else if (write_next_amplitudes_ro_) {
        outfile->Printf("    Keeping current RO T amplitudes in memory.\n");
        outfile->Printf("    Writing only the next RO T Jacobi generation to disk.\n");
    } else {
        outfile->Printf("    Keeping both RO T Jacobi generations in memory.\n");
    }
    outfile->Printf("\n");
}

std::string RO_DLPNOCCSD_T::ro_t_amplitude_name(TripleSpinCase spin, int index, bool next) const {
    const int ts = static_cast<int>(spin);
    const bool alternate = write_amplitudes_ro_ && t_disk_generation_ro_[ts][index];
    return std::string("RO T ") + ((alternate != next) ? "next " : "") +
           triple_spin_label(spin) + " " + std::to_string(index);
}

double RO_DLPNOCCSD_T::compute_ro_t_iteration_energy() {
    timer_on("RO Compute (T) Energy");
    const int ntriplets = ijk_to_i_j_k_ro_.size();
    for (auto& energies : e_ijk_spin_) energies.assign(ntriplets, 0.0);
    e_ijk_ro_.assign(ntriplets, 0.0);

    double E_T = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : E_T)
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        const int ntno = n_tno_ro_[ijk];
        if (ntno == 0) continue;
        for (TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;

            auto load_ijk = [&](const char* kind, bool from_disk,
                                   const std::array<std::vector<SharedMatrix>, 4>& matrices) {
                if (!from_disk) return matrices[ts][ijk];
                auto X_ijk = std::make_shared<Matrix>(
                    std::strcmp(kind, "T") == 0 ? ro_t_amplitude_name(spin, ijk) :
                        std::string("RO ") + kind + " " + triple_spin_label(spin) + " " + std::to_string(ijk), ntno,
                    ntno * ntno);
#pragma omp critical(ro_triples_psio)
                X_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                return X_ijk;
            };

            SharedMatrix W_ijk = load_ijk("W", write_intermediates_ro_, W_iajbkc_spin_);
            SharedMatrix V_ijk = load_ijk("V", write_intermediates_ro_, V_iajbkc_spin_);
            SharedMatrix T_ijk = load_ijk("T", write_amplitudes_ro_, T_iajbkc_spin_);
            const double prefactor =
                (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 1.0 / 6.0 : 1.0 / 2.0;
            e_ijk_spin_[ts][ijk] = prefactor * (W_ijk->vector_dot(T_ijk) + V_ijk->vector_dot(T_ijk));
            e_ijk_ro_[ijk] += e_ijk_spin_[ts][ijk];
            E_T += e_ijk_spin_[ts][ijk];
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
        for (double energy : energies) E_T += energy;

    const int max_iterations = options_.get_int("DLPNO_MAXITER");
    bool energy_converged = false;
    bool residual_converged = false;
    int iteration = 1;

    while (!(energy_converged && residual_converged)) {
        const std::time_t iteration_start = std::time(nullptr);
        std::array<std::vector<double>, 4> R_ijk_rms;
        for (auto& residuals : R_ijk_rms) residuals.assign(ntriplets, 0.0);
        std::array<std::vector<SharedMatrix>, 4> T_iajbkc_new;
        if (!write_next_amplitudes_ro_) T_iajbkc_new = T_iajbkc_spin_;
        std::array<std::vector<char>, 4> amplitude_updated;
        for (auto& updated : amplitude_updated) updated.assign(ntriplets, 0);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk = 0; ijk < ntriplets; ++ijk) {
            int i, j, k;
            std::tie(i, j, k) = ijk_to_i_j_k_ro_[ijk];
            const std::array<int, 3> occ = {i, j, k};
            const int ntno = n_tno_ro_[ijk];
            if (ntno == 0) continue;

            for (TripleSpinCase spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                if (!active_ijk_spin_[ts][ijk]) continue;
                if (iteration > 1 && std::fabs(e_ijk_spin_[ts][ijk] - e_ijk_spin_old[ts][ijk]) <
                                         std::fabs(e_ijk_spin_old[ts][ijk] * t_cut_iter))
                    continue;

                auto load_ijk = [&](const char* kind, bool from_disk,
                                       const std::array<std::vector<SharedMatrix>, 4>& matrices, int index) {
                    if (!from_disk) return matrices[ts][index];
                    const int n = n_tno_ro_[index];
                    auto X_lmn = std::make_shared<Matrix>(
                        std::strcmp(kind, "T") == 0 ? ro_t_amplitude_name(spin, index) :
                            std::string("RO ") + kind + " " + triple_spin_label(spin) + " " + std::to_string(index), n,
                        n * n);
#pragma omp critical(ro_triples_psio)
                    X_lmn->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    return X_lmn;
                };

                SharedMatrix W_ijk = load_ijk("W", write_intermediates_ro_, W_iajbkc_spin_, ijk);
                SharedMatrix T_ijk = load_ijk("T", write_amplitudes_ro_, T_iajbkc_spin_, ijk)->clone();
                SharedMatrix R_ijk = W_ijk->clone();
                R_ijk->set_name("RO triples residual");
                const auto spins = get_spin_triple(spin);

                // R_ijk^{abc} = W_ijk^{abc} - (F_ii + F_jj + F_kk) t_ijk^{abc}
                //             + sum_d (F_ad t_ijk^{dbc} + F_bd t_ijk^{adc} + F_cd t_ijk^{abd})
                // Full virtual Fock action in the common RO TNO basis.  Its diagonal gives the T0 denominator;
                // retaining the off-diagonal part makes the iterative result invariant to the common spatial basis.
                const auto F_ad = F_tno_spin_[static_cast<int>(spins[0])][ijk];
                const auto F_bd = F_tno_spin_[static_cast<int>(spins[1])][ijk];
                const auto F_cd = F_tno_spin_[static_cast<int>(spins[2])][ijk];
                const double F_ii_jj_kk = F_lmo_spin[static_cast<int>(spins[0])]->get(i, i) +
                                          F_lmo_spin[static_cast<int>(spins[1])]->get(j, j) +
                                          F_lmo_spin[static_cast<int>(spins[2])]->get(k, k);
                ro_add_virtual_fock(R_ijk, T_ijk, {F_ad, F_bd, F_cd}, F_ii_jj_kk, ntno);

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
                        const int key = triple_key(occ_l[0], occ_l[1], occ_l[2], naocc);
                        const auto lmo_iter = i_j_k_to_ijk_spin_[ts].find(key);
                        if (lmo_iter == i_j_k_to_ijk_spin_[ts].end()) continue;
                        const int lmn = lmo_iter->second;
                        if (n_tno_ro_[lmn] == 0) continue;

                        SharedMatrix T_lmn = load_ijk("T", write_amplitudes_ro_, T_iajbkc_spin_, lmn);
                        T_lmn = ro_triples_permuter(T_lmn, spin, occ_l[0], occ_l[1], occ_l[2]);

                        SharedMatrix S_ijk_lmn =
                            submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_ro_[ijk], lmotriplet_to_paos_ro_[lmn]);
                        S_ijk_lmn = linalg::triplet(X_tno_ro_[ijk], S_ijk_lmn, X_tno_ro_[lmn], true, false, false);
                        SharedMatrix T_lmn_ijk =
                            ro_matmul_3d(T_lmn, S_ijk_lmn, n_tno_ro_[lmn], n_tno_ro_[ijk]);
                        C_DAXPY(static_cast<size_t>(ntno) * ntno * ntno, -F_lp, T_lmn_ijk->get_pointer(), 1,
                                R_ijk->get_pointer(), 1);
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
                amplitude_updated[ts][ijk] = 1;

                if (write_next_amplitudes_ro_) {
                    T_ijk->set_name(ro_t_amplitude_name(spin, ijk, true));
#pragma omp critical(ro_triples_psio)
                    T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                } else {
                    T_iajbkc_new[ts][ijk] = T_ijk;
                }
            }
        }

        // Jacobi semantics require every residual to read the same amplitude generation.  Promote the completed
        // generation only after all triplets have finished reading their neighbors.
        if (write_amplitudes_ro_) {
            // Swap disk slots only after the parallel residual build finishes.
            // This replaces a serial read/rewrite of every updated cube. A
            // skipped block retains its slot, so neighbors never read stale T.
            for (int ts = 0; ts < 4; ++ts)
                for (int ijk = 0; ijk < ntriplets; ++ijk)
                    if (amplitude_updated[ts][ijk]) t_disk_generation_ro_[ts][ijk] ^= 1;
        } else if (write_next_amplitudes_ro_) {
            for (TripleSpinCase spin : kTripleSpins) {
                const int ts = static_cast<int>(spin);
                for (int ijk = 0; ijk < ntriplets; ++ijk) {
                    if (!amplitude_updated[ts][ijk]) continue;
                    const int ntno = n_tno_ro_[ijk];
                    SharedMatrix T_ijk = std::make_shared<Matrix>(
                        ro_t_amplitude_name(spin, ijk, true), ntno,
                        ntno * ntno);
                    T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    T_ijk->set_name(std::string("RO T ") + triple_spin_label(spin) + " " + std::to_string(ijk));
                    // All residuals have completed. Replace one current block
                    // at a time without materializing a second in-core generation.
                    T_iajbkc_spin_[ts][ijk] = T_ijk;
                }
            }
        } else {
            T_iajbkc_spin_ = std::move(T_iajbkc_new);
        }

        const double E_T_old = E_T;
        e_ijk_spin_old = e_ijk_spin_;
        E_T = compute_ro_t_iteration_energy();

        double max_residual = 0.0;
        for (const auto& residuals : R_ijk_rms)
            for (double value : residuals) max_residual = std::max(max_residual, value);

        energy_converged = std::fabs(E_T - E_T_old) < options_.get_double("E_CONVERGENCE");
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
    compute_ro_triples_correction();
    const std::string suffix = options_.get_bool("T0_APPROXIMATION") ? "(T0)" : "(T)";
    if (phase == DLPNOCCSDPhase::FinalBrueckner) {
        set_scalar_variable("B(T) CORRECTION ENERGY", scalar_variable("(T) CORRECTION ENERGY"));
        set_scalar_variable("BCCD" + suffix + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("BCCD" + suffix + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
        set_scalar_variable("DLPNO-BCCD" + suffix + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("DLPNO-BCCD" + suffix + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
        outfile->Printf("\n  @Total RO-DLPNO-BCCD%s Energy: %16.12f\n", suffix.c_str(), scalar_variable("CURRENT ENERGY"));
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
    TNOEigenpairs tno_cache;
    ro_tno_transform(t_cut_tno, options_.get_bool("T0_APPROXIMATION") ? nullptr : &tno_cache);
    size_t tno_cache_words = 0;
    for (const auto& [X_tno_ijk, tno_occ] : tno_cache)
        if (X_tno_ijk) tno_cache_words += X_tno_ijk->size(0) + tno_occ->dim();
    const bool correct_tno = options_.get_bool("DLPNO_TNO_CORRECTION");
    std::array<double, 4> de_tno_spin{};
    const double E_T0 = compute_ro_lccsd_t0(false, correct_tno ? &de_tno_spin : nullptr, tno_cache_words);

    auto sum_current_spin_energies = [&]() {
        std::array<double, 4> E_T0_spin{};
        for (int ts = 0; ts < 4; ++ts) {
            E_T0_spin[ts] = de_lccsd_t_screened_spin_ro_[ts];
            for (double energy : e_ijk_spin_[ts]) E_T0_spin[ts] += energy;
        }
        return E_T0_spin;
    };
    std::array<double, 4> E_T_final_spin = sum_current_spin_energies();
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
            for (double energy : e_ijk_spin_[ts]) E_T0_crude_spin[ts] += energy;

        release_df_integrals();
        E_T_ro_ = ro_lccsd_t_iterations();
        std::array<double, 4> E_T_spin{};
        for (int ts = 0; ts < 4; ++ts)
            for (double energy : e_ijk_spin_[ts]) E_T_spin[ts] += energy;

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
    psio_->close(PSIF_DLPNO_TRIPLES, 0);
    timer_off("RO-DLPNO-CCSD(T)");
    return total_energy;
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
