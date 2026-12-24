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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

using einsums::All;
using einsums::Dim;
using einsums::Tensor;
using einsums::TensorView;
namespace cg = einsums::compute_graph;
namespace linear_algebra = einsums::linear_algebra;

namespace {

std::string quadruples_record_name(const std::string& label, int ijkl, int component = -1) {
    std::string name = label + " " + std::to_string(ijkl);
    if (component >= 0) name += " " + std::to_string(component);
    return name;
}

size_t quadruplet_key(int i, int j, int k, int l, size_t nocc) {
    return (triplet_key(i, j, k, nocc) * nocc) + l;
}

void save_quads_record(const std::shared_ptr<PSIO>& psio, const std::string& name, size_t rows, size_t cols,
                       const double* data) {
    const size_t size = rows * cols * sizeof(double);
    // PSIO's legacy write interface takes a mutable buffer but does not modify it.
#pragma omp critical(dlpno_quads_psio)
    psio->write_entry(PSIF_DLPNO_QUADS, name, reinterpret_cast<char*>(const_cast<double*>(data)), size);
}

void load_quads_record(const std::shared_ptr<PSIO>& psio, const std::string& name, size_t rows, size_t cols,
                       double* data) {
    const size_t size = rows * cols * sizeof(double);
#pragma omp critical(dlpno_quads_psio)
    psio->read_entry(PSIF_DLPNO_QUADS, name, reinterpret_cast<char*>(data), size);
}

}  // namespace

DLPNOCCSDT_Q::DLPNOCCSDT_Q(SharedWavefunction ref_wfn, Options &options)
    : DLPNOCCSDT(ref_wfn, options),
      write_quadruples_intermediates_(options.get_bool("WRITE_QUADRUPLES_INTERMEDIATES")) {}
DLPNOCCSDT_Q::~DLPNOCCSDT_Q() {}

void DLPNOCCSDT_Q::print_header() {
    const double t_cut_qno = options_.get_double("T_CUT_QNO");
    const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
    const bool q0_only = !full_quadruples_follow && options_.get_bool("Q0_APPROXIMATION");
    const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
    const double t_cut_qno_strong =
        full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_STRONG");
    const double t_cut_qno_weak =
        full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_WEAK");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                  DLPNO-CCSDT(Q)%s              \n", lambda_requested_ ? "_L" : "");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("              DOI: 10.1063/5.0257672          \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n",
                    options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Inherited CCSD and CCSDT parameters are reported in the preceding headers.\n");
    outfile->Printf("  Quadruples parameters:\n");
    outfile->Printf("    T_CUT_QNO                       = %6.3e \n", t_cut_qno);
    outfile->Printf("    T_CUT_QNO_DIAG_SCALE            = %6.3e \n",
                    options_.get_double("T_CUT_QNO_DIAG_SCALE"));
    outfile->Printf("    T_CUT_QNO_STRONG                = %6.3e \n", t_cut_qno_strong);
    outfile->Printf("    T_CUT_QNO_WEAK                  = %6.3e \n", t_cut_qno_weak);
    outfile->Printf("    T_CUT_QNO_PRE                   = %6.3e \n",
                    options_.get_double("T_CUT_QNO_PRE"));
    outfile->Printf("    T_CUT_QUADS_WEAK                = %6.3e \n",
                    options_.get_double("T_CUT_QUADS_WEAK"));
    outfile->Printf("    T_CUT_DO_QUADS                  = %6.3e \n",
                    options_.get_double("T_CUT_DO_QUADS"));
    outfile->Printf("    T_CUT_DO_QUADS_PRE              = %6.3e \n",
                    options_.get_double("T_CUT_DO_QUADS_PRE"));
    outfile->Printf("    T_CUT_MKN_QUADS                 = %6.3e \n",
                    options_.get_double("T_CUT_MKN_QUADS"));
    outfile->Printf("    T_CUT_MKN_QUADS_PRE             = %6.3e \n",
                    options_.get_double("T_CUT_MKN_QUADS_PRE"));
    outfile->Printf("    F_CUT_Q                         = %6.3e \n",
                    options_.get_double("F_CUT_Q"));
    outfile->Printf("    T_CUT_ITER_Q                    = %6.3e \n",
                    options_.get_double("T_CUT_ITER_Q"));
    outfile->Printf("    MIN_QNOS                        = %6d   \n",
                    options_.get_int("MIN_QNOS"));
    outfile->Printf("    E_CONVERGENCE                   = %6.3e \n",
                    options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE                   = %6.3e \n",
                    options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER                   = %6d   \n",
                    options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    Q0_APPROXIMATION                = %6s   \n",
                    q0_only ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_TOGGLE_MEMORY             = %6s   \n",
                    toggle_memory_ ? "TRUE" : "FALSE");
    outfile->Printf("    WRITE_QUADRUPLES_INTERMEDIATES  = %6s   \n\n",
                    write_quadruples_intermediates_ ? "TRUE" : "FALSE");
    if (full_quadruples_follow &&
        (options_["T_CUT_QNO_STRONG"].has_changed() || options_["T_CUT_QNO_WEAK"].has_changed())) {
        outfile->Printf(
            "    WARNING: T_CUT_QNO_STRONG/T_CUT_QNO_WEAK apply only when DLPNO-CCSDT(Q)\n"
            "             is the final method. Full quadruples were requested, so both iterative-(Q)\n"
            "             cutoffs are overridden by T_CUT_QNO_FULL = %6.3e.\n\n",
            t_cut_qno_full);
    }
}

void DLPNOCCSDT_Q::save_quadruples_tensor(const Tensor<double, 4>& tensor, const std::string& label,
                                          int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    const size_t nqno2 = nqno * nqno;
    save_quads_record(psio_, quadruples_record_name(label, ijkl), nqno2, nqno2, tensor.data());
}

Tensor<double, 4> DLPNOCCSDT_Q::load_quadruples_tensor(const std::string& label, int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    const size_t nqno2 = nqno * nqno;
    Tensor<double, 4> tensor(label, nqno, nqno, nqno, nqno);
    load_quads_record(psio_, quadruples_record_name(label, ijkl), nqno2, nqno2, tensor.data());
    return tensor;
}

void DLPNOCCSDT_Q::save_quadruplet_energy_intermediates(
    const QuadrupletEnergyIntermediates& intermediates, int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    const size_t nlmo = lmoquadruplet_to_lmos_[ijkl].size();
    for (size_t component = 0; component < intermediates.K_iabe.size(); ++component) {
        save_quads_record(psio_, quadruples_record_name("K_iabe", ijkl, component), nqno, nqno * nqno,
                          intermediates.K_iabe[component].data());
    }
    for (size_t component = 0; component < intermediates.K_iajm.size(); ++component) {
        save_quads_record(psio_, quadruples_record_name("K_iajm", ijkl, component), nqno, nlmo,
                          intermediates.K_iajm[component].data());
    }
    for (size_t component = 0; component < intermediates.K_iajb.size(); ++component) {
        save_quads_record(psio_, quadruples_record_name("K_iajb", ijkl, component), nqno, nqno,
                          intermediates.K_iajb[component].data());
        save_quads_record(psio_, quadruples_record_name("U_iajb", ijkl, component), nqno, nqno,
                          intermediates.U_iajb[component].data());
    }
}

DLPNOCCSDT_Q::QuadrupletEnergyIntermediates DLPNOCCSDT_Q::load_quadruplet_energy_intermediates(
    int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    const size_t nlmo = lmoquadruplet_to_lmos_[ijkl].size();
    QuadrupletEnergyIntermediates intermediates;
    for (size_t component = 0; component < intermediates.K_iabe.size(); ++component) {
        intermediates.K_iabe[component] = Tensor<double, 3>("K_iabe", nqno, nqno, nqno);
        load_quads_record(psio_, quadruples_record_name("K_iabe", ijkl, component), nqno, nqno * nqno,
                          intermediates.K_iabe[component].data());
    }
    for (size_t component = 0; component < intermediates.K_iajm.size(); ++component) {
        intermediates.K_iajm[component] = Tensor<double, 2>("K_iajm", nqno, nlmo);
        load_quads_record(psio_, quadruples_record_name("K_iajm", ijkl, component), nqno, nlmo,
                          intermediates.K_iajm[component].data());
    }
    for (size_t component = 0; component < intermediates.K_iajb.size(); ++component) {
        intermediates.K_iajb[component] = Tensor<double, 2>("K_iajb", nqno, nqno);
        intermediates.U_iajb[component] = Tensor<double, 2>("U_iajb", nqno, nqno);
        load_quads_record(psio_, quadruples_record_name("K_iajb", ijkl, component), nqno, nqno,
                          intermediates.K_iajb[component].data());
        load_quads_record(psio_, quadruples_record_name("U_iajb", ijkl, component), nqno, nqno,
                          intermediates.U_iajb[component].data());
    }
    return intermediates;
}

Tensor<double, 4> DLPNOCCSDT_Q::matmul_4d(const Tensor<double, 4>& A,
                                           const Tensor<double, 2>& X, int dim_old,
                                           int dim_new) {
    return matmul_4d_permuted(A, X, dim_old, dim_new, 0, 1, 2, 3);
}

const char* DLPNOCCSDT_Q::quadruples_perm_order(int i, int j, int k, int l) {
    // Check identity first so already-sorted quadruplets (including repeated
    // indices) return "abcd" without an unnecessary virtual permutation.
    const std::array<int, 4> occ = {i, j, k, l};
    for (size_t idx = 0; idx < quadruple_permutations_.size(); ++idx) {
        const auto [p0, p1, p2, p3] = quadruple_permutations_[idx];
        if (occ[p0] <= occ[p1] && occ[p1] <= occ[p2] && occ[p2] <= occ[p3]) {
            return quadruple_perm_labels_[idx];
        }
    }
    return quadruple_perm_labels_[0];
}

namespace {

// Emit 4-index overlap projection P[a,b,c,d] = A[I,J,K,L] X[a,I] X[b,J] X[c,K] X[d,L] inside an active cg::Graph.
template <typename Mat2D>
Tensor<double, 4>& emit_project_4d(cg::Graph& graph, const Tensor<double, 4>& A, const Mat2D& Xview,
                                   int dim_old, int dim_new, const std::string& tag) {
    auto& t1 = graph.scratch<double, 4>(tag + "_t1", dim_new, dim_old, dim_old, dim_old);
    auto& t2 = graph.scratch<double, 4>(tag + "_t2", dim_new, dim_new, dim_old, dim_old);
    auto& t3 = graph.scratch<double, 4>(tag + "_t3", dim_new, dim_new, dim_new, dim_old);
    auto& out = graph.scratch<double, 4>(tag + "_out", dim_new, dim_new, dim_new, dim_new);
    cg::einsum("dIJK <- dL ; IJKL", &t1, Xview, A);
    cg::einsum("cdIJ <- cK ; dIJK", &t2, Xview, t1);
    cg::einsum("bcdI <- bJ ; cdIJ", &t3, Xview, t2);
    cg::einsum("abcd <- aI ; bcdI", &out, Xview, t3);
    return out;
}

// Emit 3-index TNO->QNO overlap projection + permutation inside an active cg::Graph.
template <typename Mat2D>
Tensor<double, 3>& emit_project_3d_qno(cg::Graph& graph, const Tensor<double, 3>& A, const Mat2D& Xview,
                                       int dim_old, int dim_new, const char* order, const std::string& tag) {
    auto& t1 = graph.scratch<double, 3>(tag + "_t1", dim_new, dim_old, dim_old);
    auto& t2 = graph.scratch<double, 3>(tag + "_t2", dim_new, dim_new, dim_old);
    auto& out = graph.scratch<double, 3>(tag + "_out", dim_new, dim_new, dim_new);
    cg::einsum("cIJ <- cK ; IJK", &t1, Xview, A);
    cg::einsum("bcI <- bJ ; cIJ", &t2, Xview, t1);
    cg::einsum("abc <- aI ; bcI", &out, Xview, t2);
    if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') return out;
    auto& perm = graph.scratch<double, 3>(tag + "_perm", dim_new, dim_new, dim_new);
    cg::permute(cg::PermuteFormatString(std::string("abc <- ") + order), &perm, out);
    return perm;
}

// Emit closed-shell spin adaptation alpha_ijkl (Jiang et al., main-text Eq. (30)) inside an active cg::Graph.
Tensor<double, 4>& emit_alpha_ijkl(cg::Graph& graph, const Tensor<double, 4>& T_ijkl, const std::string& tag) {
    const int n = static_cast<int>(T_ijkl.dim(0));
    auto& alpha = graph.scratch<double, 4>(tag, n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &alpha,  2.0, T_ijkl);
    cg::permute("abcd <- bacd", 1.0, &alpha, -1.0, T_ijkl);
    cg::permute("abcd <- cbad", 1.0, &alpha, -1.0, T_ijkl);
    cg::permute("abcd <- dbca", 1.0, &alpha, -1.0, T_ijkl);
    return alpha;
}

// Emit Z_mij^{abc} = 2 T_mij^{abc} - T_mij^{bac} - T_mij^{cba} inside an active cg::Graph.
Tensor<double, 4>& emit_Z_mij(cg::Graph& graph, const TensorView<double, 4>& T_mij, const std::string& tag) {
    const int nlmo = static_cast<int>(T_mij.dim(0));
    const int nqno = static_cast<int>(T_mij.dim(1));
    auto& Z = graph.scratch<double, 4>(tag, nlmo, nqno, nqno, nqno);
    cg::permute("mabc <- mabc", 0.0, &Z,  2.0, T_mij);
    cg::permute("mabc <- mbac", 1.0, &Z, -1.0, T_mij);
    cg::permute("mabc <- mcba", 1.0, &Z, -1.0, T_mij);
    return Z;
}

}  // namespace

Tensor<double, 4> DLPNOCCSDT_Q::matmul_4d_permuted(
    const Tensor<double, 4>& A, const Tensor<double, 2>& X, int dim_old, int dim_new,
    int i, int j, int k, int l) {
    // Transform A'[a,b,c,d] = A[I,J,K,L] X[a,I] X[b,J] X[c,K] X[d,L] via cyclic
    // left-shifts so every step dispatches to a single contiguous BLAS DGEMM (X * T^T).
    const char* src = quadruples_perm_order(i, j, k, l);
    const bool need_perm = (src != quadruple_perm_labels_[0]);

    Tensor<double, 4> output("rank4_transform_result", dim_new, dim_new, dim_new, dim_new);
    cg::Graph transform_graph("quads_matmul_4d_permuted");
    {
        cg::CaptureGuard guard(transform_graph);
        auto& t1 = transform_graph.scratch<double, 4>("rank4_t1", dim_new, dim_old, dim_old, dim_old);
        auto& t2 = transform_graph.scratch<double, 4>("rank4_t2", dim_new, dim_new, dim_old, dim_old);
        auto& t3 = transform_graph.scratch<double, 4>("rank4_t3", dim_new, dim_new, dim_new, dim_old);
        cg::einsum("dIJK <- dL ; IJKL", &t1, X, A);
        cg::einsum("cdIJ <- cK ; dIJK", &t2, X, t1);
        cg::einsum("bcdI <- bJ ; cdIJ", &t3, X, t2);
        if (need_perm) {
            auto& t4 = transform_graph.scratch<double, 4>("rank4_t4", dim_new, dim_new, dim_new, dim_new);
            cg::einsum("abcd <- aI ; bcdI", &t4, X, t3);
            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + src), &output, t4);
        } else {
            cg::einsum("abcd <- aI ; bcdI", &output, X, t3);
        }
    }
    run_dlpno_graph(transform_graph);
    return output;
}

Tensor<double, 4> DLPNOCCSDT_Q::quadruples_permuter(const Tensor<double, 4>& X, int i, int j, int k, int l) {
    // Direct occupied/QNO permutation map P_(i,j,k,l), manuscript Eqs. (51)-(55).
    const char* src = quadruples_perm_order(i, j, k, l);
    if (src == quadruple_perm_labels_[0]) return X;
    Tensor<double, 4> Xperm("Xperm", X.dim(0), X.dim(1), X.dim(2), X.dim(3));
    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + src), &Xperm, X);
    return Xperm;
}

// The adjoint permutation scatters the occupied columns back into (a,b,c,d) order.
void DLPNOCCSDT_Q::add_quadruple_permutations(Tensor<double, 4>& result, const Tensor<double, 4>& X,
                                              const std::array<int, 4>& ijkl_list,
                                              size_t occupied_key, int term) {
    const int naocc = nalpha_ - nfrzc();
    const double scale = (term == 1 || term == 3 || term == 6) ? 2.0 : 1.0;
    for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
        const auto& [i, j, k, l] = quadruple_permutations_[perm_idx];
        // Canonical Eq. (19). Terms 4/5 and the J contribution to R4 have no column restriction.
        if ((term == 1 && k > l) || (term == 3 && i > j) || (term == 6 && i > k)) continue;
        if (quadruplet_key(ijkl_list[i], ijkl_list[j], ijkl_list[k], ijkl_list[l], naocc) != occupied_key) continue;
        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + quadruple_perm_labels_[perm_idx]),
                    1.0, &result, scale, X);
    }
}

void DLPNOCCSDT_Q::quadruples_sparsity(bool prescreening) {
    timer_on("Quadruples Sparsity");

    // By default, post-CCSD(T) methods collapse T_CUT_PAIRS_MP2 onto T_CUT_PAIRS, so every
    // pair retained after MP2 prescreening must be a strong pair. Keep this
    // invariant explicit rather than maintaining an unreachable weak-pair path.
    if (!schur_ && !ij_to_i_j_weak_.empty()) {
        throw PSIEXCEPTION(
            "Post-CCSD(T) quadruplet construction requires all retained LMO pairs to be strong.");
    }

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    if (prescreening) {
        ijkl_to_i_j_k_l_.clear();
        i_j_k_l_to_ijkl_.clear();
        lmoquadruplet_to_lmos_.clear();
        lmoquadruplet_to_paos_.clear();
        lmoquadruplet_to_ribfs_.clear();
        int ijkl = 0;
        // Count occupied pair positions as in TRIPLES_MAX_WEAK_PAIRS.
        const int max_weak = options_.get_int("QUADS_MAX_WEAK_PAIRS");
        for (int ij = 0; ij < n_lmo_pairs; ij++) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (i > j) continue;
            for (const int k : lmopair_to_lmos_[ij]) {
                if (i > k || j > k) continue;
                if (i == j && j == k) continue;

                for (const int l : lmopair_to_lmos_[ij]) {
                    int kl = i_j_to_ij_[k][l];
                    if (kl == -1) continue;
                    if (i > l || j > l || k > l) continue;
                    if ((i == j && j == l) || (j == k && k == l) || (i == k && k == l)) continue;

                    if (schur_) {
                        const int weak = (i_j_to_ij_weak_[i][j] >= 0) + (i_j_to_ij_weak_[i][k] >= 0) +
                                         (i_j_to_ij_weak_[i][l] >= 0) + (i_j_to_ij_weak_[j][k] >= 0) +
                                         (i_j_to_ij_weak_[j][l] >= 0) + (i_j_to_ij_weak_[k][l] >= 0);
                        if (weak > max_weak) continue;
                    }
                    ijkl_to_i_j_k_l_.push_back(std::make_tuple(i, j, k, l));

                    std::vector<int> ijkl_list = {i, j, k, l};
                    for (const auto &perm : quadruple_permutations_) {
                        auto &[i_idx, j_idx, k_idx, l_idx] = perm;
                        int ip = ijkl_list[i_idx], jp = ijkl_list[j_idx], kp = ijkl_list[k_idx], lp = ijkl_list[l_idx];
                        i_j_k_l_to_ijkl_[quadruplet_key(ip, jp, kp, lp, naocc)] = ijkl;
                    } // end for
                    ++ijkl;
                } // end l
            } // end k
        } // end ij
    } else {
        std::unordered_map<size_t, int> i_j_k_l_to_ijkl_new;
        std::vector<std::tuple<int, int, int, int>> ijkl_to_i_j_k_l_new;
        std::vector<double> e_ijkl_new;

        const double t_cut_quadruples_weak = options_.get_double("T_CUT_QUADS_WEAK");
        de_lccsdt_q_screened_ = 0.0;

        int ijkl_new = 0;
        for (int ijkl = 0; ijkl < ijkl_to_i_j_k_l_.size(); ++ijkl) {
            const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];

            if (std::fabs(e_ijkl_[ijkl]) >= t_cut_quadruples_weak) {
                ijkl_to_i_j_k_l_new.push_back(std::make_tuple(i, j, k, l));
                e_ijkl_new.push_back(e_ijkl_[ijkl]);
                std::vector<int> ijkl_list = {i, j, k, l};
                for (const auto &perm : quadruple_permutations_) {
                    auto &[i_idx, j_idx, k_idx, l_idx] = perm;
                    int ip = ijkl_list[i_idx], jp = ijkl_list[j_idx], kp = ijkl_list[k_idx], lp = ijkl_list[l_idx];
                    i_j_k_l_to_ijkl_new[quadruplet_key(ip, jp, kp, lp, naocc)] = ijkl_new;
                } // end for
                ++ijkl_new;
            } else {
                de_lccsdt_q_screened_ += e_ijkl_[ijkl];
            }
        }
        i_j_k_l_to_ijkl_ = std::move(i_j_k_l_to_ijkl_new);
        ijkl_to_i_j_k_l_ = std::move(ijkl_to_i_j_k_l_new);
        e_ijkl_ = std::move(e_ijkl_new);
    }

    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const double t_cut_mkn = options_.get_double(prescreening ? "T_CUT_MKN_QUADS_PRE" : "T_CUT_MKN_QUADS");
    const double t_cut_do = options_.get_double(prescreening ? "T_CUT_DO_QUADS_PRE" : "T_CUT_DO_QUADS");
    const auto lmo_doms = lmo_domains(t_cut_mkn, t_cut_do);
    const SparseMap& lmo_to_ribfs = lmo_doms.first;
    const SparseMap& lmo_to_paos = lmo_doms.second;

    if (!prescreening) {
        lmoquadruplet_to_ribfs_.clear();
        lmoquadruplet_to_lmos_.clear();
        lmoquadruplet_to_paos_.clear();
        // lmoquadruplet_to_paos_ext_.clear();
    }

    lmoquadruplet_to_ribfs_.resize(n_lmo_quadruplets);
    lmoquadruplet_to_lmos_.resize(n_lmo_quadruplets);
    lmoquadruplet_to_paos_.resize(n_lmo_quadruplets);
    // lmoquadruplet_to_paos_ext_.resize(n_lmo_quadruplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];

        lmoquadruplet_to_ribfs_[ijkl] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], merge_lists(lmo_to_ribfs[k], lmo_to_ribfs[l])));
        for (int m = 0; m < naocc; ++m) {
            int im = i_j_to_ij_[i][m], jm = i_j_to_ij_[j][m], km = i_j_to_ij_[k][m], lm = i_j_to_ij_[l][m];
            if (im != -1 && jm != -1 && km != -1 && lm != -1) lmoquadruplet_to_lmos_[ijkl].push_back(m);
        }
        lmoquadruplet_to_paos_[ijkl] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], merge_lists(lmo_to_paos[k], lmo_to_paos[l])));

        // => Make extended domain <= //

        /*
        lmoquadruplet_to_paos_ext_[ijkl] = lmoquadruplet_to_paos_[ijkl];

        for (int m_ijkl = 0; m_ijkl < lmoquadruplet_to_lmos_[ijkl].size(); ++m_ijkl) {
            int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];

            for (int n_ijkl = 0; n_ijkl < lmoquadruplet_to_lmos_[ijkl].size(); ++n_ijkl) {
                int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];

                lmoquadruplet_to_paos_ext_[ijkl] = merge_lists(lmoquadruplet_to_paos_ext_[ijkl], merge_lists(lmo_to_paos[m], lmo_to_paos[n]));

            } // end n_ijkl
        } // end m_ijkl
        */
    }

    // => Make Full Lists <= //
    if (!prescreening) {
        ijkl_to_i_j_k_l_full_.clear();
    }

    for (int ij = 0; ij < n_lmo_pairs; ij++) {
        const auto& [i, j] = ij_to_i_j_[ij];
        for (const int k : lmopair_to_lmos_[ij]) {
            if (i == j && j == k) continue;

            for (const int l : lmopair_to_lmos_[ij]) {
                int kl = i_j_to_ij_[k][l];
                if (kl == -1) continue;
                if ((i == j && j == l) || (j == k && k == l) || (i == k && k == l)) continue;

                // Is any permutation of this a quadruplet?
                const size_t ijkl_dense = quadruplet_key(i, j, k, l, naocc);
                if (i_j_k_l_to_ijkl_.count(ijkl_dense)) {
                    ijkl_to_i_j_k_l_full_.push_back(std::make_tuple(i, j, k, l));
                }
            } // end l
        } // end k
    } // ij

    timer_off("Quadruples Sparsity");
}

void DLPNOCCSDT_Q::sort_quadruplets() {
    timer_on("Sort Quadruplets");

    outfile->Printf("  ==> Sorting Quadruplets <== \n\n");

    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    std::vector<std::pair<int, double>> ijkl_e_pairs(n_lmo_quadruplets);

    if (n_lmo_quadruplets == 0) {
        is_strong_quadruplet_.clear();
        qno_cutoff_.clear();
        outfile->Printf("    Number of Strong Quadruplets: %6d, Total Quadruplets: %6d, Ratio: %.4f\n\n",
                        0, 0, 0.0);
        timer_off("Sort Quadruplets");
        return;
    }

#pragma omp parallel for
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        ijkl_e_pairs[ijkl] = std::make_pair(ijkl, e_ijkl_[ijkl]);
    }

    std::sort(ijkl_e_pairs.begin(), ijkl_e_pairs.end(), compare_pair_energy);

    double e_magnitude_total = 0.0;
    for (const auto& ijkl_e : ijkl_e_pairs) {
        e_magnitude_total += std::fabs(ijkl_e.second);
    }

    double e_magnitude_curr = 0.0;
    const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
    const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
    const double strong_cutoff =
        full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_STRONG");
    const double weak_cutoff =
        full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_WEAK");
    is_strong_quadruplet_.assign(n_lmo_quadruplets, false);
    qno_cutoff_.assign(n_lmo_quadruplets, weak_cutoff);

    int strong_count = 0;
    for (const auto& [ijkl, energy] : ijkl_e_pairs) {
        is_strong_quadruplet_[ijkl] = true;
        qno_cutoff_[ijkl] = strong_cutoff;
        e_magnitude_curr += std::fabs(energy);
        ++strong_count;
        // For an exactly zero energy distribution, retain the previous
        // conservative behavior and classify every quadruplet as strong.
        if (e_magnitude_total > 0.0 && e_magnitude_curr / e_magnitude_total >= 0.9) break;
    }

    outfile->Printf("    Number of Strong Quadruplets: %6d, Total Quadruplets: %6d, Ratio: %.4f\n\n", strong_count, n_lmo_quadruplets, 
                            (double) strong_count / n_lmo_quadruplets);

    timer_off("Sort Quadruplets");
}

void DLPNOCCSDT_Q::qno_transform(double t_cut_qno, bool use_tuple_cutoffs) {
    timer_on("QNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    int min_qnos = options_.get_int("MIN_QNOS");
    const size_t nocc = static_cast<size_t>(std::max(naocc, 0));
    // Allowed unique occupied-index patterns are (1+1+1+1), (2+2), and
    // (2+1+1): C(N,4) + C(N,2) + 3 C(N,3). Triply repeated indices are excluded.
    const size_t n_total_possible = (nocc >= 4 ? nocc * (nocc - 1) * (nocc - 2) * (nocc - 3) / 24 : 0) +
                                    (nocc >= 2 ? nocc * (nocc - 1) / 2 : 0) +
                                    (nocc >= 3 ? nocc * (nocc - 1) * (nocc - 2) / 2 : 0);

    if (use_tuple_cutoffs && qno_cutoff_.size() != n_lmo_quadruplets) {
        throw PSIEXCEPTION(
            "Quadruplet-specific QNO cutoffs were not initialized before the iterative (Q) transform.");
    }

    const double t_cut_qno_diag_scale = options_.get_double("T_CUT_QNO_DIAG_SCALE");

    X_qno_.clear();
    e_qno_.clear();
    n_qno_.clear();

    X_qno_.resize(n_lmo_quadruplets);
    e_qno_.resize(n_lmo_quadruplets);
    n_qno_.resize(n_lmo_quadruplets);

    ijkl_scale_.resize(n_lmo_quadruplets, 1.0);

    if (n_lmo_quadruplets == 0) {
        sorted_quadruplets_.clear();
        outfile->Printf("  \n");
        outfile->Printf("    Number of (Unique) Local MO quadruplets: 0\n");
        outfile->Printf("    Max Number of Possible (Unique) LMO Quadruplets: %zu (Ratio: %.4f)\n",
                        n_total_possible, 0.0);
        outfile->Printf("    No surviving quadruplets; no QNO transformation is required.\n  \n");
        timer_off("QNO transform");
        return;
    }

    std::vector<Tensor<double, 2>> D_ij_list(n_lmo_pairs);
    prime_tensor_liveness_tokens(Tt_iajb_);
    prime_tensor_liveness_tokens(T_iajb_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int np = n_pno_[ij];
        const double factor = (i == j) ? 0.5 : 1.0;
        const auto& Tt_v = Tt_iajb_[ij];
        const auto& T_v = T_iajb_[ij];
        Tensor<double, 2> D_ij("D_ij", np, np);
        cg::Graph pair_dens_graph("ccsdt_q_pair_density");
        {
            cg::CaptureGuard guard(pair_dens_graph);
            cg::einsum("ab <- ac ; bc", 0.0, &D_ij, factor, Tt_v, T_v);
            cg::einsum("ab <- ca ; cb", 1.0, &D_ij, factor, Tt_v, T_v);
        }
        run_dlpno_graph(pair_dens_graph);
        D_ij_list[ij] = std::move(D_ij);
    }
    prime_tensor_liveness_tokens(D_ij_list);
    prime_tensor_liveness_tokens(X_pno_);

    std::vector<double> occ_qno(n_lmo_quadruplets, 0.0);
    std::vector<double> trace_qno(n_lmo_quadruplets, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 6> pair_ids = {
            i_j_to_ij_[i][j], i_j_to_ij_[i][k], i_j_to_ij_[i][l],
            i_j_to_ij_[j][k], i_j_to_ij_[j][l], i_j_to_ij_[k][l]};

        //                                          //
        // ==> Canonicalize PAOs of quadruplet ijkl <== //
        //                                          //

        auto S_pao_ijkl = subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);
        auto F_pao_ijkl = subtensor_rows_and_cols(F_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);

        Tensor<double, 2> X_pao_ijkl;
        Tensor<double, 1> e_pao_ijkl;
        std::tie(X_pao_ijkl, e_pao_ijkl) = orthocanonicalizer_tensor(S_pao_ijkl, F_pao_ijkl);

        F_pao_ijkl = tensor_project(X_pao_ijkl, F_pao_ijkl, true, "F_pao_ijkl");

        // S_ijkl partially transformed overlap matrix
        std::vector<int> pair_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], merge_lists(lmo_to_paos_[k], lmo_to_paos_[l])));
        auto S_ijkl = tensor_gemm<false, false>(
            subtensor_rows_and_cols(S_pao_, pair_ext_domain, lmoquadruplet_to_paos_[ijkl]), X_pao_ijkl, "S_ijkl");

        //                                           //
        // ==> Canonical PAOs  to Canonical QNOs <== //
        //                                           //

        const size_t nvir_ijkl = F_pao_ijkl.dim(0);

        // Project pair densities into combined PAO space of ijkl and construct the six-pair
        // quadruplet density of manuscript Eq. (41) in ONE ComputeGraph.
        std::array<Tensor<double, 2>, 6> S_rows_list;
        for (int p = 0; p < 6; ++p) {
            std::vector<int> p_index = index_list(pair_ext_domain, lmopair_to_paos_[pair_ids[p]]);
            S_rows_list[p] = subtensor_rows(S_ijkl, p_index);
        }

        Tensor<double, 2> D_ijkl("D_ijkl", nvir_ijkl, nvir_ijkl);
        {
            cg::Graph dens_graph("ccsdt_q_six_pair_density");
            {
                cg::CaptureGuard guard(dens_graph);
                for (int p = 0; p < 6; ++p) {
                    const int pq = pair_ids[p];
                    const size_t np = static_cast<size_t>(n_pno_[pq]);
                    const std::string tag = std::to_string(p);
                    auto& S_pq = dens_graph.scratch<double, 2>("S_" + tag, np, nvir_ijkl);
                    auto& tmp = dens_graph.scratch<double, 2>("SD_" + tag, nvir_ijkl, np);
                    cg::einsum("pa <- up ; ua", &S_pq, X_pno_[pq], S_rows_list[p]);
                    cg::einsum("aq <- pa ; pq", &tmp, S_pq, D_ij_list[pq]);
                    cg::einsum("ab <- aq ; qb", p == 0 ? 0.0 : 1.0, &D_ijkl, 1.0 / 6.0, tmp, S_pq);
                }
            }
            run_dlpno_graph(dens_graph);
        }

        // Diagonalization of quadruplet density gives QNOs (in basis of LMO's virtual domain)
        // as well as QNO occ numbers
        Tensor<double, 1> qno_occ;
        Tensor<double, 2> X_qno_ijkl = tensor_syev_descending(D_ijkl, qno_occ);

        // The pair-density sum is positive semidefinite. Treat negative
        // eigenvalues as numerical noise for selection and trace statistics;
        // using their absolute values would retain the wrong leading columns.
        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_ijkl; ++a) {
            occ_total += std::max(0.0, qno_occ(a));
        }

        double qno_cutoff = use_tuple_cutoffs ? qno_cutoff_[ijkl] : t_cut_qno;
        if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

        const size_t minimum_qnos =
            std::min(nvir_ijkl, static_cast<size_t>(std::max(1, min_qnos)));
        size_t nvir_ijkl_final = minimum_qnos;
        while (nvir_ijkl_final < nvir_ijkl && qno_occ(nvir_ijkl_final) >= qno_cutoff) {
            ++nvir_ijkl_final;
        }

        double occ_curr = 0.0;
        for (size_t a = 0; a < nvir_ijkl_final; ++a) {
            occ_curr += std::max(0.0, qno_occ(a));
        }

        // This transformation gives orbitals that are orthonormal but not canonical
        X_qno_ijkl = tensor_subcols(X_qno_ijkl, nvir_ijkl_final, "X_qno_unrot");

        Tensor<double, 2> qno_canon;
        Tensor<double, 1> e_qno_ijkl;
        std::tie(qno_canon, e_qno_ijkl) = canonicalizer_tensor(X_qno_ijkl, F_pao_ijkl);

        X_qno_ijkl = tensor_gemm<false, false>(X_pao_ijkl, tensor_gemm<false, false>(X_qno_ijkl, qno_canon), "X_qno");

        X_qno_[ijkl] = std::move(X_qno_ijkl);
        e_qno_[ijkl] = std::move(e_qno_ijkl);
        n_qno_[ijkl] = static_cast<int>(X_qno_[ijkl].dim(1));
        occ_qno[ijkl] = std::max(0.0, qno_occ(n_qno_[ijkl] - 1));
        trace_qno[ijkl] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;
    }

    int qno_count_total = 0, qno_count_min = static_cast<int>(C_pao_.dim(1)), qno_count_max = 0;
    double occ_number_total = 0.0, occ_number_min = 2.0, occ_number_max = 0.0;
    double trace_total = 0.0, trace_min = 1.0, trace_max = 0.0;
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        qno_count_total += n_qno_[ijkl];
        qno_count_min = std::min(qno_count_min, n_qno_[ijkl]);
        qno_count_max = std::max(qno_count_max, n_qno_[ijkl]);
        occ_number_total += occ_qno[ijkl];
        occ_number_min = std::min(occ_number_min, occ_qno[ijkl]);
        occ_number_max = std::max(occ_number_max, occ_qno[ijkl]);
        trace_total += trace_qno[ijkl];
        trace_min = std::min(trace_min, trace_qno[ijkl]);
        trace_max = std::max(trace_max, trace_qno[ijkl]);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Number of (Unique) Local MO quadruplets: %d\n", n_lmo_quadruplets);
    outfile->Printf("    Max Number of Possible (Unique) LMO Quadruplets: %zu (Ratio: %.4f)\n", n_total_possible,
                    n_total_possible > 0 ? (double)n_lmo_quadruplets / n_total_possible : 0.0);
    outfile->Printf("    Natural Orbitals per Local MO quadruplet:\n");
    outfile->Printf("      Avg: %3d NOs \n", qno_count_total / n_lmo_quadruplets);
    outfile->Printf("      Min: %3d NOs \n", qno_count_min);
    outfile->Printf("      Max: %3d NOs \n", qno_count_max);
    outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_number_total / n_lmo_quadruplets);
    outfile->Printf("      Min Occ Number Tol: %.3e \n", occ_number_min);
    outfile->Printf("      Max Occ Number Tol: %.3e \n", occ_number_max);
    outfile->Printf("      Avg Trace Sum: %.6f \n", trace_total / n_lmo_quadruplets);
    outfile->Printf("      Min Trace Sum: %.6f \n", trace_min);
    outfile->Printf("      Max Trace Sum: %.6f \n", trace_max);
    outfile->Printf("  \n");

    // Sort list of quadruplets based on number of QNOs (for parallel efficiency)
    std::vector<std::pair<int, int>> ijkl_qnos(n_lmo_quadruplets);

#pragma omp parallel for
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        ijkl_qnos[ijkl] = std::make_pair(ijkl, n_qno_[ijkl]);
    }
    
    std::ranges::sort(ijkl_qnos, std::greater<>{}, &std::pair<int, int>::second);

    sorted_quadruplets_.resize(n_lmo_quadruplets);
#pragma omp parallel for
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        sorted_quadruplets_[ijkl] = ijkl_qnos[ijkl].first;
    }

    timer_off("QNO transform");
}

static size_t fock_energy_workspace(size_t nq, size_t npao, size_t max_ntno, size_t max_triplet_npao) {
    const size_t nt2 = max_ntno * max_ntno, nt3 = nt2 * max_ntno;
    const size_t nq2 = nq * nq, nq3 = nq2 * nq, nq4 = nq2 * nq2;
    const size_t transform = std::max({2 * nt2 * nq, nt2 * nq + max_ntno * nq2,
                                      2 * max_ntno * nq2, max_ntno * nq2 + nq3, 2 * nq3});
    return 2 * nq4 + nt3 + transform + 2 * nq3 +
           npao * max_triplet_npao + npao * max_ntno + 2 * nq * max_ntno + 4 * (npao + nq);
}

void DLPNOCCSDT_Q::estimate_memory() {
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t nthreads = static_cast<size_t>(nthread_);

    size_t qno_basis_memory = 0;
    size_t energy_intermediate_memory = 0;
    size_t quadruples_tensor_memory = 0;
    size_t gamma_workspace_per_thread = 0;
    size_t in_core_workspace = 0, disk_workspace = 0;

    size_t max_nqno = 0;
    for (const int nqno : n_qno_) max_nqno = std::max(max_nqno, static_cast<size_t>(nqno));

    // The non-HF left moment projects one T3 into a QNO space. Its source
    // TNO domain may be larger than that QNO domain, so count mixed-size
    // transformation buffers rather than estimating everything as nqno^3.
    size_t max_ntno = 0, max_triplet_npao = 0;
    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        max_ntno = std::max(max_ntno, static_cast<size_t>(n_tno_[ijk]));
        max_triplet_npao = std::max(max_triplet_npao, lmotriplet_to_paos_[ijk].size());
    }

    for (size_t ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const size_t naux = lmoquadruplet_to_ribfs_[ijkl].size();
        const size_t nlmo = lmoquadruplet_to_lmos_[ijkl].size();
        const size_t npao = lmoquadruplet_to_paos_[ijkl].size();
        const size_t nqno = n_qno_[ijkl];
        const size_t nqno2 = nqno * nqno;
        const size_t nqno3 = nqno2 * nqno;
        const size_t nqno4 = nqno2 * nqno2;
        const size_t nlmo2 = nlmo * nlmo;

        // PAO-to-QNO transformations and QNO orbital energies, Eq. (41).
        qno_basis_memory += npao * nqno + nqno;

        // Algorithm 1 quantities reused by Algorithms 3 and 4 in every energy evaluation.
        const size_t energy_intermediates =
            4 * nqno3 + 16 * nqno * nlmo + 20 * nqno2;
        energy_intermediate_memory += energy_intermediates;
        quadruples_tensor_memory += 2 * nqno4;  // Gamma and T4

        // Conservative peak for one Algorithm 2 task.  The four Gamma families
        // are now constructed and released sequentially, so use their maximum
        // lexical lifetime rather than their sum.
        const size_t df_workspace =
            8 * naux * nlmo + 4 * naux * (npao + nqno) +
            2 * naux * nlmo * nqno + 2 * naux * nqno2 + 2 * naux * naux +
            npao * npao;
        const size_t gamma_terms_12_workspace =
            10 * nlmo * nqno3 + 2 * nqno4;
        const size_t gamma_term_3_workspace =
            10 * nlmo2 + 5 * nlmo * nqno2 + 3 * nqno4;
        const size_t gamma_terms_45_workspace =
            15 * nlmo * nqno2 + 10 * nqno2 + 3 * nqno4;
        const size_t gamma_term_6_workspace =
            12 * naux * nqno2 + 10 * nqno2 + 2 * nqno4;
        const size_t gamma_contraction_workspace =
            std::max({gamma_terms_12_workspace, gamma_term_3_workspace,
                      gamma_terms_45_workspace, gamma_term_6_workspace});
        const size_t energy_contraction_workspace = std::max(
            2 * nlmo * nqno3 + 5 * nqno4 + 8 * nlmo * nqno + 8 * nqno3 + 4 * nqno2,
            fock_energy_workspace(nqno, npao, max_ntno, max_triplet_npao));
        gamma_workspace_per_thread =
            std::max(gamma_workspace_per_thread,
                     df_workspace + energy_intermediates +
                         std::max(gamma_contraction_workspace,
                                  energy_contraction_workspace));

        // Algorithm 5 updates T4 in place. Only the disk path loads the target
        // and neighboring T4 blocks into scratch. Both paths need the residual
        // and two mixed-dimension rank-4 buffers for matmul_4d_permuted().
        const size_t old_dim = max_nqno;
        const size_t new_dim = nqno;
        const size_t old2 = old_dim * old_dim;
        const size_t old3 = old2 * old_dim;
        const size_t old4 = old2 * old2;
        const size_t new2 = new_dim * new_dim;
        const size_t new3 = new2 * new_dim;
        const size_t new4 = new2 * new2;
        const size_t transform_buffers = std::max(
            {2 * old3 * new_dim,
             old3 * new_dim + old2 * new2,
             2 * old2 * new2,
             old2 * new2 + old_dim * new3,
             2 * old_dim * new3,
             old_dim * new3 + new4,
             2 * new4});
        const size_t residual_workspace = nqno4 + old_dim * new_dim + transform_buffers;
        in_core_workspace = std::max({in_core_workspace, residual_workspace, energy_contraction_workspace});
        disk_workspace = std::max({disk_workspace, residual_workspace + nqno4 + old4,
                                   energy_contraction_workspace + energy_intermediates + nqno4});
    }

    // Standalone CCSDT(Q) releases the CCSD/CCSDT residual intermediates before this stage.
    // Count only the pair/triplet amplitudes and orbital transforms still needed to build
    // QNOs, Gamma, and the energy. CCSDTQ, in contrast, must retain the complete lower-rank
    // state for its subsequent coupled T1/T2/T3/T4 iterations.
    size_t retained_lower_rank_memory = 0;
    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        retained_lower_rank_memory = ccsdt_resident_memory_doubles_;
    } else {
        retained_lower_rank_memory = qij_memory_ + qia_memory_ + qab_memory_;

        // T1 is retained through print_results() for the diagnostic. K_iajb_,
        // by contrast, is released before this estimate and is not counted.
        for (size_t i = 0; i < i_j_to_ij_.size(); ++i) {
            const int ii = i_j_to_ij_[i][i];
            retained_lower_rank_memory += (1 + lambda_requested_) * n_pno_[ii];
        }
        for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
            const size_t npao = lmopair_to_paos_[ij].size();
            const size_t npno = n_pno_[ij];
            retained_lower_rank_memory += npao * npno + npno + (2 + lambda_requested_) * npno * npno;
            if (schur_ && lambda_requested_) retained_lower_rank_memory += lambda_iajb_large_[ij].size();
        }
        for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            const size_t npao = lmotriplet_to_paos_[ijk].size();
            const size_t ntno = n_tno_[ijk];
            retained_lower_rank_memory += npao * ntno + ntno + (1 + lambda_requested_) * ntno * ntno * ntno;
        }
    }

    const double BYTES_TO_GB = 1.0e-9;
    const char* title = "DLPNO-CCSDT(Q) Memory Requirements";
    size_t required_memory;
    while (true) {
        const size_t disk_eligible_resident =
            write_quadruples_intermediates_ ? 0 : energy_intermediate_memory + quadruples_tensor_memory;
        const size_t resident_memory =
            retained_lower_rank_memory + qno_basis_memory + disk_eligible_resident;
        const size_t build_peak = resident_memory + nthreads * gamma_workspace_per_thread;
        const size_t iteration_workspace_per_thread = write_quadruples_intermediates_ ? disk_workspace : in_core_workspace;
        const size_t iteration_peak = resident_memory + nthreads * iteration_workspace_per_thread;
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line(
            algorithm_ == DLPNOMethod::CCSDTQ
                ? "Retained DLPNO-CCSDT state (for CCSDTQ)"
                : "Retained lower-rank state (standalone CCSDT(Q))",
            retained_lower_rank_memory);
        print_memory_line("QNO transforms and orbital energies", qno_basis_memory);
        print_memory_line("Reusable Algorithm 1 energy intermediates",
                          write_quadruples_intermediates_ ? 0 : energy_intermediate_memory);
        print_memory_line("In-core Gamma and T4 tensors",
                          write_quadruples_intermediates_ ? 0 : quadruples_tensor_memory);
        print_memory_line("Algorithm 2 workspace per thread (" + std::to_string(nthreads) + ")",
                          gamma_workspace_per_thread);
        print_memory_line("Algorithm 5 workspace per thread (" + std::to_string(nthreads) + ")",
                          iteration_workspace_per_thread);
        print_memory_line("Estimated resident memory", resident_memory);
        print_memory_line("Estimated Gamma/(Q0) build peak", build_peak);
        print_memory_line("Estimated iterative-(Q) peak", iteration_peak);
        outfile->Printf("    %-48s : %8.3f [GB]\n\n", "Total memory given", memory_ * BYTES_TO_GB);
        required_memory = std::max(build_peak, iteration_peak);
        if (!toggle_memory_ || write_quadruples_intermediates_ || required_memory * sizeof(double) <= 0.9 * memory_)
            break;
        outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
        outfile->Printf(
            "    Switching Gamma, T4, and reusable iterative-(Q) energy intermediates to disk...\n");
        write_quadruples_intermediates_ = true;

        title = "Updated DLPNO-CCSDT(Q) Memory Requirements";
    }

    if (toggle_memory_ && required_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf(
            "  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDT(Q) algorithm.");
    }

    if (write_quadruples_intermediates_) {
        outfile->Printf(
            "    Writing Gamma, T4, and reusable iterative-(Q) energy intermediates to disk.\n");
        if (algorithm_ == DLPNOMethod::CCSDTQ) {
            outfile->Printf(
                "    T4 amplitudes will be restored to memory before the full CCSDTQ stage.\n");
        }
        outfile->Printf("\n");
    } else {
        outfile->Printf("    Keeping all persistent iterative-(Q) quantities in core.\n\n");
    }
}

double DLPNOCCSDT_Q::compute_gamma_ijkl(bool store_amplitudes) {
    timer_on("gamma ijkl");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);

    // The Algorithm 1 energy tensors are owned by one bundle per quadruplet.
    // For (Q0), each bundle dies with its task. Iterative (Q) retains it either
    // in core or in PSIF_DLPNO_QUADS according to estimate_memory().
    quadruplet_energy_intermediates_.clear();
    e_ijkl_.assign(n_lmo_quadruplets, 0.0);

    gamma_ijkl_.clear();
    T_iajbkcld_.clear();
    if (store_amplitudes && !write_quadruples_intermediates_) {
        quadruplet_energy_intermediates_.resize(n_lmo_quadruplets);
        gamma_ijkl_.resize(n_lmo_quadruplets);
        T_iajbkcld_.resize(n_lmo_quadruplets);
    }

    const auto time_start = std::chrono::steady_clock::now();
    auto time_lap = time_start;

    double E_Q0 = 0.0;

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : E_Q0)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Algorithm 1: form the local DF quantities of manuscript Eqs. (47)-(50).

        // number of LMOs in the quadruplet domain
        const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
        // number of PAOs in the quadruplet domain (before removing linear dependencies)
        const int npao_ijkl = lmoquadruplet_to_paos_[ijkl].size();
        // number of auxiliary functions in the quadruplet domain
        const int naux_ijkl = lmoquadruplet_to_ribfs_[ijkl].size();
        // number of quadruplet natural orbitals in quadruplet domain
        const int nqno_ijkl = n_qno_[ijkl];

        /// => Necessary integrals <= ///

        // (Q_ijkl | i m_ijkl), Eq. (47), and (Q_ijkl | i a_ijkl), Eq. (48)
        std::array<int, 4> ijkl_list = {i, j, k, l};
        std::array<Tensor<double, 2>, 4> q_io_raw, q_iv_pao;
        for (int p = 0; p < 4; ++p) {
            q_io_raw[p] = Tensor<double, 2>("q_io_raw", naux_ijkl, nlmo_ijkl);
            q_iv_pao[p] = Tensor<double, 2>("q_iv_pao", naux_ijkl, npao_ijkl);
        }

        // (Q_ijkl | m_ijkl e_ijkl) and (Q_ijkl | a_ijkl b_ijkl), Eqs. (49)-(50)
        Tensor<double, 3> q_ov_raw("q_ov_raw", naux_ijkl, nlmo_ijkl, nqno_ijkl);
        Tensor<double, 3> q_vv_raw("q_vv_raw", naux_ijkl, nqno_ijkl, nqno_ijkl);
        Tensor<double, 2> q_ov_tmp("q_ov_tmp", nlmo_ijkl, npao_ijkl);
        Tensor<double, 2> q_vv_tmp("q_vv_tmp", npao_ijkl, npao_ijkl);
        Tensor<double, 2> q_vv_half("q_vv_half", npao_ijkl, nqno_ijkl);

        for (int q_ijkl = 0; q_ijkl < naux_ijkl; q_ijkl++) {
            const int q = lmoquadruplet_to_ribfs_[ijkl][q_ijkl];
            const int centerq = ribasis_->function_to_center(q);

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][m];
                for (int p = 0; p < 4; ++p) {
                    q_io_raw[p](q_ijkl, m_ijkl) = qij_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_list[p]], m_dense);
                }
            }

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                const int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                const int u_dense = riatom_to_paos_ext_dense_[centerq][u];
                for (int p = 0; p < 4; ++p) {
                    q_iv_pao[p](q_ijkl, u_ijkl) = qia_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_list[p]], u_dense);
                }
            }

            // More expensive integrals
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmoquadruplet_to_lmos_[ijkl][m_ijkl]];
                for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                    q_ov_tmp(m_ijkl, u_ijkl) =
                        qia_[q](m_dense, riatom_to_paos_ext_dense_[centerq][lmoquadruplet_to_paos_[ijkl][u_ijkl]]);
                }
            }
            auto q_ov_slice = q_ov_raw(q_ijkl, All, All);
            linear_algebra::gemm<false, false>(1.0, q_ov_tmp, X_qno_[ijkl], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                const int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                for (int v_ijkl = 0; v_ijkl < npao_ijkl; ++v_ijkl) {
                    const int v = lmoquadruplet_to_paos_[ijkl][v_ijkl];
                    const int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx != -1) q_vv_tmp(u_ijkl, v_ijkl) = qab_[q](uv_idx);
                }
            }
            auto q_vv_slice = q_vv_raw(q_ijkl, All, All);
            linear_algebra::gemm<false, false>(1.0, q_vv_tmp, X_qno_[ijkl], 0.0, &q_vv_half);
            linear_algebra::gemm<true, false>(1.0, X_qno_[ijkl], q_vv_half, 0.0, &q_vv_slice);
        }

        // Multiply by (P|Q)^{-1/2} and project q_iv into QNO space in ONE ComputeGraph
        auto metric_inverse_sqrt = linear_algebra::pow(
            subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]),
            -0.5, 1.0e-14);

        std::array<Tensor<double, 2>, 4> q_io_list, q_iv_list;
        for (int p = 0; p < 4; ++p) {
            q_io_list[p] = Tensor<double, 2>("q_io", naux_ijkl, nlmo_ijkl);
            q_iv_list[p] = Tensor<double, 2>("q_iv", naux_ijkl, nqno_ijkl);
        }
        Tensor<double, 3> q_ov_ein("q_ov", naux_ijkl, nlmo_ijkl, nqno_ijkl);
        Tensor<double, 3> q_vv_ein("q_vv", naux_ijkl, nqno_ijkl, nqno_ijkl);
        {
            cg::Graph metric_graph("ccsdt_q_df_metric_transform");
            {
                cg::CaptureGuard guard(metric_graph);
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("Pm <- PQ ; Qm", &q_io_list[p], metric_inverse_sqrt, q_io_raw[p]);
                    auto& q_iv_qno = metric_graph.scratch<double, 2>("q_iv_qno_" + std::to_string(p), naux_ijkl, nqno_ijkl);
                    cg::einsum("Qa <- Qu ; ua", &q_iv_qno, q_iv_pao[p], X_qno_[ijkl]);
                    cg::einsum("Pa <- PQ ; Qa", &q_iv_list[p], metric_inverse_sqrt, q_iv_qno);
                }
                cg::einsum("Pma <- PQ ; Qma", &q_ov_ein, metric_inverse_sqrt, q_ov_raw);
                cg::einsum("Pab <- PQ ; Qab", &q_vv_ein, metric_inverse_sqrt, q_vv_raw);
            }
            run_dlpno_graph(metric_graph);
        }

        constexpr int n_occupied_positions = 4;
        QuadrupletEnergyIntermediates energy_intermediates;

        // Algorithm 1 intermediates for canonical Eq. (19) and Eqs. (25)-(26),
        // built together in ONE compute graph.
        for (int idx = 0; idx < n_occupied_positions; ++idx) {
            energy_intermediates.K_iabe[idx] = Tensor<double, 3>("(ia|be)", nqno_ijkl, nqno_ijkl, nqno_ijkl);
        }
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            int i = ijkl_list[i_idx];
            for (int j_idx = 0; j_idx < n_occupied_positions; ++j_idx) {
                energy_intermediates.K_iajm[i_idx * n_occupied_positions + j_idx] =
                    Tensor<double, 2>("(ia|jm)", nqno_ijkl, nlmo_ijkl);
            }
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                int j = ijkl_list[j_idx];
                int ij = i_j_to_ij_[i][j], ij_idx = pair_position(i_idx, j_idx);

                energy_intermediates.K_iajb[ij_idx] = Tensor<double, 2>("K_iajb", nqno_ijkl, nqno_ijkl);

                auto S_ijkl_ij = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]),
                    X_pno_[ij]);
                // The ordered-pair dual is Lambda2/2 in place of U = 2T - T^t.
                const auto& U_ij = lambda_requested_ ? lambda_iajb_[ij] : Tt_iajb_[ij];
                energy_intermediates.U_iajb[ij_idx] = tensor_project(S_ijkl_ij, U_ij, false, "U_iajb");
                if (lambda_requested_) linear_algebra::scale(0.5, &energy_intermediates.U_iajb[ij_idx]);
            }
        }
        {
            cg::Graph base_int_graph("ccsdt_q_gamma_base_integrals");
            {
                cg::CaptureGuard guard(base_int_graph);
                for (int idx = 0; idx < n_occupied_positions; ++idx) {
                    cg::einsum("abe <- Qa ; Qbe", &energy_intermediates.K_iabe[idx], q_iv_list[idx], q_vv_ein);
                }
                for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
                    for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                        const int ij_idx = pair_position(i_idx, j_idx);
                        cg::einsum("ab <- Qa ; Qb", &energy_intermediates.K_iajb[ij_idx], q_iv_list[i_idx], q_iv_list[j_idx]);
                    }
                    for (int j_idx = 0; j_idx < n_occupied_positions; ++j_idx) {
                        const int ij_position = i_idx * n_occupied_positions + j_idx;
                        cg::einsum("am <- Qa ; Qm", &energy_intermediates.K_iajm[ij_position], q_iv_list[i_idx], q_io_list[j_idx]);
                    }
                }
            }
            run_dlpno_graph(base_int_graph);
        }

        // => Form gamma_ijkl for all unique (i, j, k, l) permutations in quadruplet ijkl
        Tensor<double, 4> gamma_ijkl("gamma_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        gamma_ijkl.zero();

        // The six canonical-Eq. (19) families have different column-symmetry
        // stabilizers. Evaluate one representative per orbit, then apply the
        // corresponding adjoint permutation with its exact orbit multiplicity:
        // terms 1/2: (k l), term 3: (i j)(k l), term 6: (i k)(j l).
        // Terms 4/5 have a trivial stabilizer and retain all 24 representatives.

        // Terms 1 and 2: swapping the last two T3 columns leaves each canonicalized
        // contraction invariant, reducing both families from 24 to 12 evaluations.
        // Algorithm 1 intermediates for canonical Eq. (19), term 2
        std::array<Tensor<double, 4>, 10> T_mkl_list;
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            const int k = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                const int l = ijkl_list[j_idx];
                // T_mkl = T_mlk with the last two virtual axes transposed, so only
                // the ten unordered positional pairs need an explicit transform.
                const int kl_position = pair_position(i_idx, j_idx);
                T_mkl_list[kl_position] = Tensor<double, 4>("T_mkl", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                T_mkl_list[kl_position].zero();

                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    const int mkl = domain_index(i_j_k_to_ijk_, triplet_key(m, k, l, naocc));
                    if (mkl != -1) {
                        auto S_ijkl_mkl = tensor_overlap(
                            X_qno_[ijkl],
                            subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[mkl]),
                            X_tno_[mkl]);
                        auto T_mkl = matmul_3d_permuted(T_iajbkc_[mkl], S_ijkl_mkl, n_tno_[mkl], n_qno_[ijkl], m, k, l);
                        ::memcpy(&T_mkl_list[kl_position](m_ijkl, 0, 0, 0), T_mkl.data(),
                                 nqno_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));
                    }
                }
            }
        }
        {
            struct Term12Rep {
                int i_idx, j_idx, k_idx, l_idx, kl_position;
                size_t occupied_permutation;
            };
            std::vector<Term12Rep> reps_12;
            std::vector<TensorView<double, 3>> T_jkl_views;
            std::unordered_set<size_t> computed_terms_12;
            for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
                if (k_idx > l_idx) continue;
                const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
                const size_t occupied_permutation = quadruplet_key(i, j, k, l, naocc);
                if (!computed_terms_12.insert(occupied_permutation).second) continue;
                const int j_ijkl =
                    std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), j) -
                    lmoquadruplet_to_lmos_[ijkl].begin();
                const int kl_position = pair_position(k_idx, l_idx);
                reps_12.push_back({i_idx, j_idx, k_idx, l_idx, kl_position, occupied_permutation});
                T_jkl_views.push_back(T_mkl_list[kl_position](j_ijkl, All, All, All));
            }
            cg::Graph terms_12_graph("ccsdt_q_gamma_terms_1_2");
            {
                cg::CaptureGuard guard(terms_12_graph);
                for (size_t r = 0; r < reps_12.size(); ++r) {
                    const auto& rep = reps_12[r];
                    auto& gamma_perm = terms_12_graph.scratch<double, 4>(
                        "gamma_12_" + std::to_string(r), nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    // Term 1: (i'a|be) t_{j'k'l'}^{ecd} directly from slice of T_mkl_list
                    cg::einsum(rep.k_idx <= rep.l_idx ? cg::EinsumFormatString("abcd <- abe ; ecd")
                                                      : cg::EinsumFormatString("abcd <- abe ; edc"),
                               &gamma_perm, energy_intermediates.K_iabe[rep.i_idx], T_jkl_views[r]);
                    // Term 2: -(i'a|j'm) t_{mk'l'}^{bcd}
                    const int ij_idx = rep.i_idx * n_occupied_positions + rep.j_idx;
                    cg::einsum("abcd <- am ; mbcd", 1.0, &gamma_perm, -1.0,
                               energy_intermediates.K_iajm[ij_idx], T_mkl_list[rep.kl_position]);
                    add_quadruple_permutations(gamma_ijkl, gamma_perm, ijkl_list, rep.occupied_permutation, 1);
                }
            }
            run_dlpno_graph(terms_12_graph);
        }
        for (auto& tensor : T_mkl_list) {
            tensor = Tensor<double, 4>("released", 0, 0, 0, 0);
        }

        // Term 3: +(mi'|nj') t_{mk'}^{ac} t_{nl'}^{bd} (canonical Eq. (19), Algorithm 2).
        // Simultaneous exchange of the two integral/T2 branches accounts for the partner generated by (i j)(k l).
        // Algorithm 1 intermediates for canonical Eq. (19), term 3
        std::array<Tensor<double, 3>, 4> T_mkac_list;
        for (int idx = 0; idx < n_occupied_positions; ++idx) {
            const int i = ijkl_list[idx];
            T_mkac_list[idx] = Tensor<double, 3>("T_mkac", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            T_mkac_list[idx].zero();
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                const int mi = i_j_to_ij_[m][i];
                auto S_ijkl_mi = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mi]),
                    X_pno_[mi]);
                auto T_mi = tensor_project(S_ijkl_mi, T_iajb_[mi]);
                ::memcpy(&T_mkac_list[idx](m_ijkl, 0, 0), T_mi.data(), nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }
        {
            cg::Graph term_3_graph("ccsdt_q_gamma_term_3");
            {
                cg::CaptureGuard guard(term_3_graph);
                std::array<Tensor<double, 2>*, 10> K_minj_ptrs{};
                for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
                    for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                        const int ij_position = pair_position(i_idx, j_idx);
                        auto& K_mat = term_3_graph.scratch<double, 2>(
                            "K_minj_" + std::to_string(ij_position), nlmo_ijkl, nlmo_ijkl);
                        cg::einsum("mn <- Qm ; Qn", &K_mat, q_io_list[i_idx], q_io_list[j_idx]);
                        K_minj_ptrs[ij_position] = &K_mat;
                    }
                }
                std::unordered_set<size_t> computed_term_3;
                int rep_id = 0;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
                    if (i_idx > j_idx) continue;
                    const size_t occupied_permutation =
                        quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                    if (!computed_term_3.insert(occupied_permutation).second) continue;

                    const std::string tag = std::to_string(rep_id++);
                    auto& gamma_term3 = term_3_graph.scratch<double, 3>("gamma_term3_" + tag, nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    auto& gamma_perm = term_3_graph.scratch<double, 4>("gamma_3_" + tag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    const int ij_position = pair_position(i_idx, j_idx);
                    cg::einsum("nac <- mn ; mac", &gamma_term3, *K_minj_ptrs[ij_position], T_mkac_list[k_idx]);
                    cg::einsum("abcd <- nac ; nbd", &gamma_perm, gamma_term3, T_mkac_list[l_idx]);
                    add_quadruple_permutations(gamma_ijkl, gamma_perm, ijkl_list, occupied_permutation, 3);
                }
            }
            run_dlpno_graph(term_3_graph);
        }

        // Terms 4 and 5: -2(i'a|me) t_{k'j'}^{eb} t_{ml'}^{cd} - 2(be|mi') t_{k'j'}^{ce} t_{ml'}^{ad}.
        // Neither has a nontrivial column stabilizer; the packed T2 list avoids six duplicate transforms.
        // Algorithm 1 intermediates for canonical Eq. (19), terms 4 & 5
        std::array<Tensor<double, 2>, 10> T_ijab_list;
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            const int i = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                const int j = ijkl_list[j_idx];
                const int ij = i_j_to_ij_[i][j];
                const int ij_position = pair_position(i_idx, j_idx);
                auto S_ijkl_ij = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]),
                    X_pno_[ij]);
                T_ijab_list[ij_position] = tensor_project(S_ijkl_ij, T_iajb_[ij], false, "T_ijab");
            }
        }
        {
            cg::Graph terms_45_graph("ccsdt_q_gamma_terms_4_5");
            {
                cg::CaptureGuard guard(terms_45_graph);
                std::array<Tensor<double, 3>*, 4> K_iame_ptrs{};
                std::array<Tensor<double, 3>*, 4> K_mibe_ptrs{};
                for (int idx = 0; idx < n_occupied_positions; ++idx) {
                    auto& K_iame = terms_45_graph.scratch<double, 3>(
                        "K_iame_" + std::to_string(idx), nqno_ijkl, nlmo_ijkl, nqno_ijkl);
                    cg::einsum("ame <- Qa ; Qme", &K_iame, q_iv_list[idx], q_ov_ein);
                    K_iame_ptrs[idx] = &K_iame;
                    auto& K_mibe = terms_45_graph.scratch<double, 3>(
                        "K_mibe_" + std::to_string(idx), nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::einsum("mbe <- Qm ; Qbe", &K_mibe, q_io_list[idx], q_vv_ein);
                    K_mibe_ptrs[idx] = &K_mibe;
                }
                std::unordered_set<size_t> computed_terms_45;
                int rep_id = 0;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
                    const size_t occupied_permutation =
                        quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                    if (!computed_terms_45.insert(occupied_permutation).second) continue;

                    const int kj_position = pair_position(k_idx, j_idx);
                    const std::string tag = std::to_string(rep_id++);
                    auto& gamma_term4 = terms_45_graph.scratch<double, 3>("gamma_term4_" + tag, nqno_ijkl, nlmo_ijkl, nqno_ijkl);
                    auto& gamma_term5 = terms_45_graph.scratch<double, 3>("gamma_term5_" + tag, nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    auto& gamma_perm = terms_45_graph.scratch<double, 4>("gamma_45_" + tag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

                    cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("amb <- ame ; eb")
                                              : cg::EinsumFormatString("amb <- ame ; be"),
                               &gamma_term4, *K_iame_ptrs[i_idx], T_ijab_list[kj_position]);
                    cg::einsum("abcd <- amb ; mcd", 0.0, &gamma_perm, -2.0, gamma_term4, T_mkac_list[l_idx]);

                    cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("mbc <- mbe ; ce")
                                              : cg::EinsumFormatString("mbc <- mbe ; ec"),
                               &gamma_term5, *K_mibe_ptrs[i_idx], T_ijab_list[kj_position]);
                    cg::einsum("abcd <- mad ; mbc", 1.0, &gamma_perm, -2.0, T_mkac_list[l_idx], gamma_term5);

                    add_quadruple_permutations(gamma_ijkl, gamma_perm, ijkl_list, occupied_permutation, 4);
                }
            }
            run_dlpno_graph(terms_45_graph);
        }
        for (auto& tensor : T_mkac_list) {
            tensor = Tensor<double, 3>("released", 0, 0, 0);
        }

        // Term 6: +(cf|ae) t_{i'j'}^{eb} t_{k'l'}^{fd} (canonical Eq. (19), Algorithm 2).
        // Graph-managed scratch theta_Qab lets Einsums FreeInsertion + MemoryPlanning
        // automatically release each theta block after its final consumer.
        {
            cg::Graph term_6_graph("ccsdt_q_gamma_term_6");
            {
                cg::CaptureGuard guard(term_6_graph);
                std::array<Tensor<double, 3>*, 16> theta_ptrs{};
                std::unordered_set<size_t> computed_term_6;
                int rep_id = 0;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
                    if (i_idx > k_idx) continue;
                    const size_t occupied_permutation =
                        quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                    if (!computed_term_6.insert(occupied_permutation).second) continue;

                    const int ij_idx = i_idx * n_occupied_positions + j_idx;
                    const int kl_idx = k_idx * n_occupied_positions + l_idx;
                    // Canonical Eq. (19), term 6; DLPNO Algorithm 2:
                    // +(cf|ae) t_{i'j'}^{eb} t_{k'l'}^{fd}.
                    for (const int pq : {ij_idx, kl_idx}) {
                        if (theta_ptrs[pq]) continue;
                        const int p = pq / n_occupied_positions, q = pq % n_occupied_positions;
                        const int ij_position = pair_position(p, q);
                        auto& theta = term_6_graph.scratch<double, 3>(
                            "theta_Qab_" + std::to_string(pq), naux_ijkl, nqno_ijkl, nqno_ijkl);
                        cg::einsum(p <= q ? cg::EinsumFormatString("Qab <- Qae ; eb")
                                          : cg::EinsumFormatString("Qab <- Qae ; be"),
                                   &theta, q_vv_ein, T_ijab_list[ij_position]);
                        theta_ptrs[pq] = &theta;
                    }
                    auto& gamma_perm = term_6_graph.scratch<double, 4>(
                        "gamma_6_" + std::to_string(rep_id++), nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::einsum("abcd <- Qab ; Qcd", &gamma_perm, *theta_ptrs[ij_idx], *theta_ptrs[kl_idx]);
                    add_quadruple_permutations(gamma_ijkl, gamma_perm, ijkl_list, occupied_permutation, 6);
                }
                cg::scale(0.5, &gamma_ijkl);
            }
            run_dlpno_graph(term_6_graph);
        }
        for (auto& tensor : T_ijab_list) {
            tensor = Tensor<double, 2>("released", 0, 0);
        }

        // Initial semicanonical T4 amplitudes, canonical Eq. (20) and Algorithm 2.
        Tensor<double, 4> T_ijkl("T_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        T_ijkl.zero();

        for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
            for (int b_ijkl = 0; b_ijkl < nqno_ijkl; ++b_ijkl) {
                for (int c_ijkl = 0; c_ijkl < nqno_ijkl; ++c_ijkl) {
                    for (int d_ijkl = 0; d_ijkl < nqno_ijkl; ++d_ijkl) {
                        (T_ijkl)(a_ijkl, b_ijkl, c_ijkl, d_ijkl) = (gamma_ijkl)(a_ijkl, b_ijkl, c_ijkl, d_ijkl) / 
                            (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l) - e_qno_[ijkl](a_ijkl) 
                            - e_qno_[ijkl](b_ijkl) - e_qno_[ijkl](c_ijkl) - e_qno_[ijkl](d_ijkl));
                    } // end d_ijkl
                } // end c_ijkl
            } // end b_ijkl
        } // end a_ijkl

        // Compute energy contribution
        double e_quad = compute_quadruplet_energy(ijkl, T_ijkl, energy_intermediates);
        e_ijkl_[ijkl] = e_quad;
        E_Q0 += e_quad;

        if (store_amplitudes) {
            if (write_quadruples_intermediates_) {
                save_quadruples_tensor(gamma_ijkl, "Gamma", ijkl);
                save_quadruples_tensor(T_ijkl, "T4", ijkl);
                save_quadruplet_energy_intermediates(energy_intermediates, ijkl);
            } else {
                gamma_ijkl_[ijkl] = std::move(gamma_ijkl);
                T_iajbkcld_[ijkl] = std::move(T_ijkl);
                quadruplet_energy_intermediates_[ijkl] = std::move(energy_intermediates);
            }
        }

        if (thread == 0) {
            const auto time_curr = std::chrono::steady_clock::now();
            const double time_elapsed = std::chrono::duration<double>(time_curr - time_lap).count();
            if (time_elapsed > 60.0) {
                outfile->Printf("  Time Elapsed from last checkpoint %6.2f (s), Progress %2d %%, Amplitudes for (%6d / %6d) Quadruplets Computed\n", time_elapsed, 
                                    (100 * ijkl_sorted) / n_lmo_quadruplets, ijkl_sorted, n_lmo_quadruplets);
                time_lap = time_curr;
            }
        } // end thread
    } // end [Q0]

    const double time_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
    outfile->Printf("    Computation of T4 amplitudes complete!!! Time Elapsed: %.2f seconds\n\n", time_elapsed);

    timer_off("gamma ijkl");

    return E_Q0;
}

double DLPNOCCSDT_Q::compute_quadruplet_fock_energy(int ijkl, const Tensor<double, 4>& T4) {
    // General-reference (Q) left moment: <0|T3^dagger F_ov T4|0>.
    // For spin-free T_n = (1/n!) t E...E, the spin trace of the four
    // excitation lines is sum_P (-1)^P 2^{cycles(P)} P_virtual T4.
    // The full ordered occupied sum has prefactor 1/3!. Collapsing the
    // first three equivalent occupied-column permutations gives the inverse
    // factorial of their multiplicities below (1 or 1/2 for allowed tuples).
    const auto [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
    const std::array<int, 4> occupied = {i, j, k, l};
    const int nq = n_qno_[ijkl];
    auto F = tensor_gemm<false, false>(
        subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>{i, j, k, l}, lmoquadruplet_to_paos_[ijkl]),
        X_qno_[ijkl], "F_ov_qno");
    if (tensor_absmax(F) == 0.0) return 0.0;

    Tensor<double, 4> spin_trace("Spin trace of T4 for F_ov left moment", nq, nq, nq, nq);
    spin_trace.zero();
    {
        cg::Graph spin_trace_graph("ccsdt_q_fock_spin_trace");
        {
            cg::CaptureGuard guard(spin_trace_graph);
            for (const auto& permutation : quadruple_permutations_) {
                const auto [p0, p1, p2, p3] = permutation;
                const std::array<int, 4> p = {p0, p1, p2, p3};
                std::array<bool, 4> visited{};
                int cycles = 0;
                for (int start = 0; start < 4; ++start) {
                    if (visited[start]) continue;
                    ++cycles;
                    for (int n = start; !visited[n]; n = p[n]) visited[n] = true;
                }
                const double coeff = ((4 - cycles) % 2 ? -1.0 : 1.0) * static_cast<double>(1 << cycles);
                cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + quadruples_perm_order(p0, p1, p2, p3)),
                            1.0, &spin_trace, coeff, T4);
            }
        }
        run_dlpno_graph(spin_trace_graph);
    }
    double energy = 0.0;
    for (int omitted = 0; omitted < 4; ++omitted) {
        if (omitted && occupied[omitted] == occupied[omitted - 1]) continue;
        std::array<int, 3> triple{};
        for (int p = 0, q = 0; p < 4; ++p) if (p != omitted) triple[q++] = occupied[p];
        const size_t key = triplet_key(triple[0], triple[1], triple[2], i_j_to_ij_.size());
        const int ijk = domain_index(i_j_k_to_ijk_, key);
        if (ijk == -1) continue;
        auto S = tensor_overlap(
            X_qno_[ijkl],
            subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ijk]),
            X_tno_[ijk]);
        const auto& L3 = lambda_requested_ ? L_iajbkc_q_ : T_iajbkc_;
        TensorView<double, 1> f = F(omitted, All);
        Tensor<double, 3> T3("F_ov T3", nq, nq, nq);
        Tensor<double, 3> reduced("F_ov T4", nq, nq, nq);
        const char* trace_order = quadruples_perm_order(triple[0], triple[1], triple[2], occupied[omitted]);
        {
            cg::Graph fock_red_graph("ccsdt_q_fock_reduced");
            {
                cg::CaptureGuard guard(fock_red_graph);
                auto& T3_tmp = emit_project_3d_qno(
                    fock_red_graph, L3[ijk], S, n_tno_[ijk], nq,
                    triples_perm_order(triple[0], triple[1], triple[2]), "T3_fock");
                cg::permute("abc <- abc", 0.0, &T3, 1.0, T3_tmp);
                cg::einsum(cg::EinsumFormatString(std::string("abc <- ") + trace_order + " ; d"), &reduced, spin_trace, f);
            }
            run_dlpno_graph(fock_red_graph);
        }
        const double multiplicity = (triple[0] == triple[1] || triple[1] == triple[2]) ? 0.5 : 1.0;
        energy += multiplicity * linear_algebra::dot(T3, reduced);
    }
    return energy;
}

double DLPNOCCSDT_Q::compute_quadruplet_energy(
    int ijkl, const Tensor<double, 4>& T4,
    const QuadrupletEnergyIntermediates& intermediates) {

    const int naocc = i_j_to_ij_.size();

    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
    std::vector<int> ijkl_list = {i, j, k, l};
    constexpr int n_occupied_positions = 4;

    // number of LMOs in the quadruplet domain
    const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
    // number of quadruplet natural orbitals in quadruplet domain
    const int nqno_ijkl = n_qno_[ijkl];

    double quadruplet_energy = compute_quadruplet_fock_energy(ijkl, T4);
    std::unordered_map<size_t, double> e_perm_energy;

    // Assign each distinct occupied permutation to the first positional-pair
    // representative encountered in the historical 24-permutation order.
    std::array<std::vector<size_t>, 10> pair_permutation_schedule;
    std::unordered_set<size_t> scheduled_permutations;
    for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
        const size_t occupied_permutation =
            quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx],
                            ijkl_list[l_idx], naocc);
        if (!scheduled_permutations.insert(occupied_permutation).second) continue;
        pair_permutation_schedule[pair_position(i_idx, j_idx)].push_back(perm_idx);
    }

    Tensor<double, 2> L_ij("L_ij", nqno_ijkl, nqno_ijkl);
    Tensor<double, 2> q5_main("q5_main", nqno_ijkl, nqno_ijkl);
    Tensor<double, 2> q5_cross("q5_cross", nqno_ijkl, nqno_ijkl);
    Tensor<double, 2> q5_pair("q5_pair", nqno_ijkl, nqno_ijkl);
    Tensor<double, 2> alpha_ijm_buffer("alpha_ijm_buffer", nqno_ijkl, nlmo_ijkl);
    Tensor<double, 2> beta_ijm_buffer("beta_ijm_buffer", nqno_ijkl, nlmo_ijkl);
    Tensor<double, 3> T_dce_l("T_dce_l", nqno_ijkl, nqno_ijkl, nqno_ijkl);
    Tensor<double, 3> T_dce_k("T_dce_k", nqno_ijkl, nqno_ijkl, nqno_ijkl);

    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        if (pair_permutation_schedule[scheduled_pair].empty()) continue;

        const auto& first_permutation =
            quadruple_permutations_[pair_permutation_schedule[scheduled_pair].front()];
        const int pair_i_idx = std::min(std::get<0>(first_permutation), std::get<1>(first_permutation));
        const int pair_j_idx = std::max(std::get<0>(first_permutation), std::get<1>(first_permutation));
        const int pair_i = ijkl_list[pair_i_idx];
        const int pair_j = ijkl_list[pair_j_idx];

        Tensor<double, 4> T_ijm_pair("T_ijm", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        T_ijm_pair.zero();
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
            const int ijm = domain_index(i_j_k_to_ijk_, triplet_key(pair_i, pair_j, m, naocc));
            if (ijm == -1) continue;
            auto S_ijkl_ijm = tensor_overlap(
                X_qno_[ijkl],
                subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ijm]),
                X_tno_[ijm]);
            const auto& L3 = lambda_requested_ ? L_iajbkc_q_ : T_iajbkc_;
            auto T_ijm = matmul_3d_permuted(L3[ijm], S_ijkl_ijm, n_tno_[ijm], nqno_ijkl, pair_i, pair_j, m);
            ::memcpy(&T_ijm_pair(m_ijkl, 0, 0, 0), T_ijm.data(),
                     static_cast<size_t>(nqno_ijkl) * nqno_ijkl * nqno_ijkl * sizeof(double));
        }

        for (const size_t perm_idx : pair_permutation_schedule[scheduled_pair]) {
        auto &[i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
        int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
        const size_t ijkl_idx = quadruplet_key(i, j, k, l, naocc);

        if (!e_perm_energy.count(ijkl_idx)) {
            e_perm_energy[ijkl_idx] = 0.0;

            const bool ij_rev = i_idx > j_idx;
            const bool kl_rev = k_idx > l_idx;
            const Tensor<double, 2>& K_ij_stored = intermediates.K_iajb[pair_position(i_idx, j_idx)];
            const Tensor<double, 2>& U_kl_stored = intermediates.U_iajb[pair_position(k_idx, l_idx)];

            // Fifth-order [Q] contribution: canonical Eq. (25), DLPNO Algorithm 3.
            // Column symmetry gives stabilizers of order 2, 1, and 4 for the
            // three displayed contractions, respectively. For a distinct-index
            // quadruplet this reduces 72 primitive evaluations to 12 + 24 + 6 = 42.
            const size_t q5_cross_partner = quadruplet_key(j, i, l, k, naocc);
            const bool evaluate_q5_cross = ijkl_idx <= q5_cross_partner;
            const double q5_cross_multiplicity = (ijkl_idx == q5_cross_partner) ? 1.0 : 2.0;

            const std::array<size_t, 4> q5_pair_orbit = {
                ijkl_idx, quadruplet_key(j, i, k, l, naocc),
                quadruplet_key(i, j, l, k, naocc), q5_cross_partner};
            size_t q5_pair_representative = q5_pair_orbit[0];
            int q5_pair_multiplicity = 0;
            for (size_t orbit_idx = 0; orbit_idx < q5_pair_orbit.size(); ++orbit_idx) {
                q5_pair_representative = std::min(q5_pair_representative, q5_pair_orbit[orbit_idx]);
                bool first_occurrence = true;
                for (size_t previous = 0; previous < orbit_idx; ++previous) {
                    if (q5_pair_orbit[previous] == q5_pair_orbit[orbit_idx]) {
                        first_occurrence = false;
                        break;
                    }
                }
                if (first_occurrence) ++q5_pair_multiplicity;
            }
            const bool evaluate_q5_pair = ijkl_idx == q5_pair_representative;

            const int k_ijkl = std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), k) - lmoquadruplet_to_lmos_[ijkl].begin();
            const int l_ijkl = std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), l) - lmoquadruplet_to_lmos_[ijkl].begin();
            TensorView<double, 3> T_ijk_view = T_ijm_pair(k_ijkl, All, All, All);
            TensorView<double, 3> T_ijl_view = T_ijm_pair(l_ijkl, All, All, All);

            const char* t4_src = quadruples_perm_order(i, j, k, l);
            const bool need_t4_perm = (t4_src != quadruple_perm_labels_[0]);

            // Fuse [Q] (Algorithm 3) and (Q) (Algorithm 4) permutations + contractions into ONE compute graph.
            {
                cg::Graph energy_perm_graph("ccsdt_q_quadruplet_energy_perm");
                {
                    cg::CaptureGuard guard(energy_perm_graph);
                    const Tensor<double, 4>* T_ijkl_ptr = &T4;
                    if (need_t4_perm) {
                        auto& T_perm = energy_perm_graph.scratch<double, 4>(
                            "T_ijkl_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + t4_src), &T_perm, T4);
                        T_ijkl_ptr = &T_perm;
                    }
                    const Tensor<double, 4>& T_ijkl = *T_ijkl_ptr;

                    cg::permute(ij_rev ? cg::PermuteFormatString("ab <- ba") : cg::PermuteFormatString("ab <- ab"), 0.0, &L_ij,  2.0, K_ij_stored);
                    cg::permute(ij_rev ? cg::PermuteFormatString("ab <- ab") : cg::PermuteFormatString("ab <- ba"), 1.0, &L_ij, -1.0, K_ij_stored);

                    cg::einsum(kl_rev ? cg::EinsumFormatString("ac <- abcd ; db") : cg::EinsumFormatString("ac <- abcd ; bd"),
                               &q5_main, T_ijkl, U_kl_stored);

                    if (evaluate_q5_cross) {
                        const cg::EinsumFormatString cross_spec =
                            ij_rev ? (kl_rev ? cg::EinsumFormatString("dc <- abcd ; ba") : cg::EinsumFormatString("dc <- abcd ; ab"))
                                   : (kl_rev ? cg::EinsumFormatString("cd <- abcd ; ba") : cg::EinsumFormatString("cd <- abcd ; ab"));
                        cg::einsum(cross_spec, &q5_cross, T_ijkl, U_kl_stored);
                    }

                    if (evaluate_q5_pair) {
                        cg::einsum(kl_rev ? cg::EinsumFormatString("ab <- abcd ; dc") : cg::EinsumFormatString("ab <- abcd ; cd"),
                                   &q5_pair, T_ijkl, U_kl_stored);
                    }

                    // Canonical Eqs. (27)-(28), DLPNO Algorithm 4: form T_bar and T_tilde as graph scratch.
                    // bar{t}_{ijkl}^{abcd} = -2t_{ijkl}^{abcd} - t_{ijkl}^{cdab} + t_{ijkl}^{bacd}
                    auto& T_bar = energy_perm_graph.scratch<double, 4>("T_bar", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- abcd", 0.0, &T_bar, -2.0, T_ijkl);
                    cg::permute("abcd <- cdab", 1.0, &T_bar, -1.0, T_ijkl);
                    cg::permute("abcd <- bacd", 1.0, &T_bar,  1.0, T_ijkl);

                    // tilde{t}_{ijkl}^{abcd} = 2t_{ijkl}^{dbac} - t_{ijkl}^{bdac} + 2t_{ijkl}^{cbda} - t_{ijkl}^{bcda}
                    auto& T_tilde = energy_perm_graph.scratch<double, 4>("T_tilde", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- dbac", 0.0, &T_tilde,  2.0, T_ijkl);
                    cg::permute("abcd <- cbda", 1.0, &T_tilde,  2.0, T_ijkl);
                    cg::permute("abcd <- bdac", 1.0, &T_tilde, -1.0, T_ijkl);
                    cg::permute("abcd <- bcda", 1.0, &T_tilde, -1.0, T_ijkl);

                    // Alpha and beta contractions (canonical Eqs. (29)-(30), Algorithm 4):
                    // 2 - P_{cd} contributions directly in K_iajm's (d, m) layout.
                    const cg::EinsumFormatString ijm_spec = ij_rev ? cg::EinsumFormatString("dm <- mbac ; abcd")
                                                                   : cg::EinsumFormatString("dm <- mabc ; abcd");
                    auto& T_work_alpha = energy_perm_graph.scratch<double, 4>("T_work_alpha", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- abcd", 0.0, &T_work_alpha,  2.0, T_bar);
                    cg::permute("abcd <- abdc", 1.0, &T_work_alpha, -1.0, T_bar);
                    cg::einsum(ijm_spec, &alpha_ijm_buffer, T_ijm_pair, T_work_alpha);

                    auto& T_work_beta = energy_perm_graph.scratch<double, 4>("T_work_beta", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- abcd", 0.0, &T_work_beta,  2.0, T_tilde);
                    cg::permute("abcd <- abdc", 1.0, &T_work_beta, -1.0, T_tilde);
                    cg::einsum(ijm_spec, &beta_ijm_buffer, T_ijm_pair, T_work_beta);

                    // 2 - P_{kl} contributions: combine (-4 T_bar + 2 T_tilde) and (2 T_bar - 4 T_tilde)
                    // before contracting with T_ijk and T_ijl, halving the O(v^5) work and contracting
                    // directly into K_iabe's (d, c, e) layout.
                    const cg::EinsumFormatString dce_spec = ij_rev ? cg::EinsumFormatString("dce <- abcd ; bae")
                                                                   : cg::EinsumFormatString("dce <- abcd ; abe");

                    auto& T_work_l = energy_perm_graph.scratch<double, 4>("T_work_l", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- abcd", 0.0, &T_work_l, -4.0, T_bar);
                    cg::permute("abcd <- abcd", 1.0, &T_work_l,  2.0, T_tilde);
                    cg::einsum(dce_spec, &T_dce_l, T_work_l, T_ijk_view);

                    auto& T_work_k = energy_perm_graph.scratch<double, 4>("T_work_k", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abcd <- abcd", 0.0, &T_work_k,  2.0, T_bar);
                    cg::permute("abcd <- abcd", 1.0, &T_work_k, -4.0, T_tilde);
                    cg::einsum(dce_spec, &T_dce_k, T_work_k, T_ijl_view);
                }
                run_dlpno_graph(energy_perm_graph);
            }

            e_perm_energy[ijkl_idx] -= 2.0 * linear_algebra::dot(q5_main, L_ij);
            if (evaluate_q5_cross) {
                e_perm_energy[ijkl_idx] += q5_cross_multiplicity * linear_algebra::dot(q5_cross, K_ij_stored);
            }
            if (evaluate_q5_pair) {
                e_perm_energy[ijkl_idx] += q5_pair_multiplicity * linear_algebra::dot(q5_pair, L_ij);
            }
            e_perm_energy[ijkl_idx] += 2.0 * (
                linear_algebra::dot(alpha_ijm_buffer, intermediates.K_iajm[l_idx * n_occupied_positions + k_idx]) +
                linear_algebra::dot(beta_ijm_buffer,  intermediates.K_iajm[k_idx * n_occupied_positions + l_idx]));
            e_perm_energy[ijkl_idx] += linear_algebra::dot(T_dce_l, intermediates.K_iabe[l_idx]);
            e_perm_energy[ijkl_idx] += linear_algebra::dot(T_dce_k, intermediates.K_iabe[k_idx]);

            quadruplet_energy += e_perm_energy[ijkl_idx];
        }
        }
    }
        
    return quadruplet_energy;
}

double DLPNOCCSDT_Q::lccsdt_q_iterations() {
    timer_on("LCCSDT(Q) Iterations");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);

    outfile->Printf("\n  ==> Local CCSDT(Q)%s <==\n\n", lambda_requested_ ? "_L" : "");
    if (n_lmo_quadruplets == 0) {
        outfile->Printf("    No surviving quadruplets; the iterative (Q) correction is zero.\n\n");
        timer_off("LCCSDT(Q) Iterations");
        return 0.0;
    }

    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                         Corr. Energy    Delta E     Max R     Time (s)\n");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, r_converged = false;

    const double f_cut = options_.get_double("F_CUT_Q");
    const double t_cut_iter = options_.get_double("T_CUT_ITER_Q");

    std::vector<double> e_ijkl_old(n_lmo_quadruplets, 0.0);

    // Algorithm 5, Eq. (62): every off-diagonal Fock term replaces one
    // occupied index. Permutations preserve the color, so coupled T4 blocks
    // always have different colors. Keep the QNO size ordering within each color.
    SparseMap quadruplets_by_color(naocc);
    for (const int ijkl : sorted_quadruplets_) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        quadruplets_by_color[(i + j + k + l) % naocc].push_back(ijkl);
    }

    while (!(e_converged && r_converged)) {
        if (!write_quadruples_intermediates_) {
            prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);
            prime_tensor_liveness_tokens(gamma_ijkl_);
        }
        // RMS residual for each LMO quadruplet, used to assess convergence.
        std::vector<double> R_iajbkcld_rms(n_lmo_quadruplets, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

#pragma omp parallel
        {
            for (const auto& quadruplets : quadruplets_by_color) {
                // Finish all writes, including PSIO records, before the next color.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(quadruplets.size()); ++rank) {
                    const int ijkl = quadruplets[rank];
                    if (std::fabs(e_ijkl_[ijkl] - e_ijkl_old[ijkl]) < std::fabs(e_ijkl_old[ijkl] * t_cut_iter))
                        continue;

                    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                    const int nqno_ijkl = n_qno_[ijkl];

                    // S integrals
                    std::vector<int> quadruplet_ext_domain;
                    for (int m = 0; m < naocc; ++m) {
                        const int ijkm = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(i, j, k, m, naocc));
                        const int ijml = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(i, j, m, l, naocc));
                        const int imkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(i, m, k, l, naocc));
                        const int mjkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, j, k, l, naocc));

                        if (l != m && ijkm != -1 && std::fabs(F_lmo_(l, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[ijkm]);
                        }

                        if (k != m && ijml != -1 && std::fabs(F_lmo_(k, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[ijml]);
                        }

                        if (j != m && imkl != -1 && std::fabs(F_lmo_(j, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[imkl]);
                        }

                        if (i != m && mjkl != -1 && std::fabs(F_lmo_(i, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[mjkl]);
                        }
                    }
                    auto S_ijkl = tensor_gemm<false, false>(
                        subtensor_rows_and_cols(S_pao_, quadruplet_ext_domain, lmoquadruplet_to_paos_[ijkl]),
                        X_qno_[ijkl], "S_ijkl");

                    // Algorithm 5 implements canonical Eqs. (23)-(24). Keep only the current
                    // source and amplitude in a thread when the persistent tensors are on disk.
                    Tensor<double, 4> R_ijkl =
                        write_quadruples_intermediates_ ? load_quadruples_tensor("Gamma", ijkl) : gamma_ijkl_[ijkl];
                    Tensor<double, 4> T_ijkl_disk;
                    if (write_quadruples_intermediates_) T_ijkl_disk = load_quadruples_tensor("T4", ijkl);
                    auto& T_ijkl = write_quadruples_intermediates_ ? T_ijkl_disk : T_iajbkcld_[ijkl];

                    for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
                        for (int b_ijkl = 0; b_ijkl < nqno_ijkl; ++b_ijkl) {
                            for (int c_ijkl = 0; c_ijkl < nqno_ijkl; ++c_ijkl) {
                                for (int d_ijkl = 0; d_ijkl < nqno_ijkl; ++d_ijkl) {
                                    (R_ijkl)(a_ijkl, b_ijkl, c_ijkl, d_ijkl) += T_ijkl(a_ijkl, b_ijkl, c_ijkl, d_ijkl) *
                                        (e_qno_[ijkl](a_ijkl) + e_qno_[ijkl](b_ijkl) + e_qno_[ijkl](c_ijkl) + e_qno_[ijkl](d_ijkl)
                                            - F_lmo_(i, i) - F_lmo_(j, j) - F_lmo_(k, k) - F_lmo_(l, l));
                                } // end d_ijkl
                            } // end c_ijkl
                        } // end b_ijkl
                    } // end a_ijkl

                    for (int m = 0; m < naocc; ++m) {
                        // -F_lm T_ijkm - F_km T_ijml - F_jm T_imkl - F_im T_mjkl
                        for (int p = 3; p >= 0; --p) {
                            std::array<int, 4> occ = {i, j, k, l};
                            const int ip = occ[p];
                            if (ip == m || std::fabs(F_lmo_(ip, m)) < f_cut) continue;
                            occ[p] = m;
                            const auto& [u, v, w, x] = occ;
                            const int uvwx = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(u, v, w, x, naocc));
                            if (uvwx == -1) continue;
                            auto paos_uvwx = index_list(quadruplet_ext_domain, lmoquadruplet_to_paos_[uvwx]);
                            auto S_ijkl_uvwx = tensor_gemm<true, false>(
                                subtensor_rows(S_ijkl, paos_uvwx), X_qno_[uvwx], "S_ijkl_uvwx");
                            // A neighboring color is read-only throughout this step.
                            Tensor<double, 4> T_disk;
                            if (write_quadruples_intermediates_) T_disk = load_quadruples_tensor("T4", uvwx);
                            const auto& T_uvwx = write_quadruples_intermediates_ ? T_disk : T_iajbkcld_[uvwx];
                            const char* perm_src = quadruples_perm_order(u, v, w, x);
                            const double f_val = -F_lmo_(ip, m);
                            cg::Graph fock_offdiag_graph("ccsdt_q_fock_offdiag_term");
                            {
                                cg::CaptureGuard guard(fock_offdiag_graph);
                                if (perm_src == quadruple_perm_labels_[0]) {
                                    auto& t1 = fock_offdiag_graph.scratch<double, 4>("f_t1", nqno_ijkl, n_qno_[uvwx], n_qno_[uvwx], n_qno_[uvwx]);
                                    auto& t2 = fock_offdiag_graph.scratch<double, 4>("f_t2", nqno_ijkl, nqno_ijkl, n_qno_[uvwx], n_qno_[uvwx]);
                                    auto& t3 = fock_offdiag_graph.scratch<double, 4>("f_t3", nqno_ijkl, nqno_ijkl, nqno_ijkl, n_qno_[uvwx]);
                                    cg::einsum("dIJK <- dL ; IJKL", &t1, S_ijkl_uvwx, T_uvwx);
                                    cg::einsum("cdIJ <- cK ; dIJK", &t2, S_ijkl_uvwx, t1);
                                    cg::einsum("bcdI <- bJ ; cdIJ", &t3, S_ijkl_uvwx, t2);
                                    cg::einsum("abcd <- aI ; bcdI", 1.0, &R_ijkl, f_val, S_ijkl_uvwx, t3);
                                } else {
                                    auto& T_proj = emit_project_4d(fock_offdiag_graph, T_uvwx, S_ijkl_uvwx, n_qno_[uvwx], nqno_ijkl, "f_proj");
                                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + perm_src),
                                                1.0, &R_ijkl, f_val, T_proj);
                                }
                            }
                            run_dlpno_graph(fock_offdiag_graph);
                        }
                    }

                    // => Update T4 Amplitudes <= //
                    for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
                        for (int b_ijkl = 0; b_ijkl < nqno_ijkl; ++b_ijkl) {
                            for (int c_ijkl = 0; c_ijkl < nqno_ijkl; ++c_ijkl) {
                                for (int d_ijkl = 0; d_ijkl < nqno_ijkl; ++d_ijkl) {
                                    T_ijkl(a_ijkl, b_ijkl, c_ijkl, d_ijkl) -= R_ijkl(a_ijkl, b_ijkl, c_ijkl, d_ijkl) /
                                        (e_qno_[ijkl](a_ijkl) + e_qno_[ijkl](b_ijkl) + e_qno_[ijkl](c_ijkl) + e_qno_[ijkl](d_ijkl)
                                            - F_lmo_(i, i) - F_lmo_(j, j) - F_lmo_(k, k) - F_lmo_(l, l));
                                } // end d_ijkl
                            } // end c_ijkl
                        } // end b_ijkl
                    } // end a_ijkl

                    if (write_quadruples_intermediates_) save_quadruples_tensor(T_ijkl, "T4", ijkl);
                    R_iajbkcld_rms[ijkl] = std::sqrt(linear_algebra::dot(R_ijkl, R_ijkl)) / (nqno_ijkl * nqno_ijkl);
                }
            }
        }

        // evaluate convergence
        e_prev = e_curr;
        e_ijkl_old = e_ijkl_;

        // Compute LCCSDT(Q) energy
        timer_on("Compute (Q) Energy");
        e_curr = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
            int ijkl = sorted_quadruplets_[ijkl_sorted];
            double e_ijkl = 0.0;
            if (write_quadruples_intermediates_) {
                auto T_ijkl = load_quadruples_tensor("T4", ijkl);
                auto energy_intermediates = load_quadruplet_energy_intermediates(ijkl);
                e_ijkl = compute_quadruplet_energy(ijkl, T_ijkl, energy_intermediates);
            } else {
                e_ijkl = compute_quadruplet_energy(
                    ijkl, T_iajbkcld_[ijkl], quadruplet_energy_intermediates_[ijkl]);
            }
            e_ijkl_[ijkl] = e_ijkl;
            e_curr += e_ijkl;
        }
        timer_off("Compute (Q) Energy");

        double r_curr = *max_element(R_iajbkcld_rms.begin(), R_iajbkcld_rms.end());

        r_converged = fabs(r_curr) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        outfile->Printf("  @LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n", lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, iter_elapsed);

        iteration++;

        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    timer_off("LCCSDT(Q) Iterations");

    return e_curr;
}

double DLPNOCCSDT_Q::compute_energy() { return DLPNOCCSD::compute_energy(); }

void DLPNOCCSDT_Q::post_ccsd_correction(DLPNOCCSDPhase phase) {
    DLPNOCCSDT::post_ccsd_correction(phase);
    compute_quadruples_correction_energy();
    if (phase == DLPNOCCSDPhase::FinalBrueckner && brueckner_reference_rank_ == 3) {
        const std::string label = std::string(options_.get_bool("Q0_APPROXIMATION") ? "BCCDT(Q0)" : "BCCDT(Q)") +
                                  (lambda_requested_ ? "_L" : "");
        set_scalar_variable(label + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable(label + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
        set_scalar_variable("DLPNO-" + label + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("DLPNO-" + label + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
    }
}

double DLPNOCCSDT_Q::compute_quadruples_correction_energy() {
    const char* left = lambda_requested_ ? "_L" : "";
    require_converged_brueckner_reference(4, "CCSDT(Q)");
    timer_on("DLPNO-CCSDT(Q)");

    print_header();

    swap_pair_space();

    // A standalone CCSDT(Q) calculation can release lower-rank integral
    // intermediates that a subsequent full-CCSDTQ iteration would still need.
    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        // Clear CCSD integrals
        K_mibj_.clear();
        K_iajb_.clear();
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

        // Clear CCSDT integrals
        q_io_.clear();
        q_jo_.clear();
        q_ko_.clear();
        q_iv_.clear();
        q_jv_.clear();
        q_kv_.clear();
        q_ov_.clear();
        q_vv_.clear();
        K_ovov_tno_cache_.clear();
    }

    // D. A. Matthews, Ph.D. dissertation, UT Austin (2014), Sec. 3.3, Eqs. (3.61)-(3.66).
    // Keep Gamma = [V(T3 + T2^2/2)]_C. Only the left moment changes:
    // E_(Q)_L = <0| Lambda2 V + Lambda3 (F_ov + V) |T4(C)>.
    // Undo the RHF spin metric once, before the QNO projections. The
    // energy contractions perform the spin trace. S3 = triples_spin_summation.
    if (lambda_requested_) {
        Z_ia_.clear();
        Z_iajb_.clear();
        Z_iajbkc_.clear();
        L_iajbkc_q_.resize(ijk_to_i_j_k_.size());
        if (schur_) {
            // Schur I: L_large = 2 Tt_large + U (L_small - 2 Tt_small) U^t.
            // This retains the MP2 complement and cancels the right CC update.
            // After swap_pair_space the _large_ vectors hold the small blocks.
            lambda_iajb_.clear();
            lambda_iajb_.resize(n_pno_.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < n_pno_.size(); ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                auto& L = lambda_iajb_[ij];
                if (Tt_iajb_[ij].size() == 0) continue;
                L = Tt_iajb_[ij];
                linear_algebra::scale(2.0, &L);
                if (i_j_to_ij_strong_[i][j] < 0) continue;
                if (lambda_iajb_large_[ij].size() == 0) continue;
                auto delta = lambda_iajb_large_[ij];
                linear_algebra::axpy(-2.0, Tt_iajb_large_[ij], &delta);
                auto lifted = tensor_project(U_ij_[ij], delta, false, "schur_l2_lift");
                linear_algebra::axpy(1.0, lifted, &L);
            }
        }
    }

    if (lambda_requested_) {
        // Prepare spin-desummed left triples L_iajbkc_q_ directly from native Tensor<double, 3> lambda_iajbkc_.
        const int n_lmo_triplets = ijk_to_i_j_k_.size();
#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
            int ijk = sorted_triplets_[ijk_sorted];
            const int n = n_tno_[ijk];
            if (n == 0) continue;
            const auto [i, j, k] = ijk_to_i_j_k_[ijk];
            // A unique-triplet dual acts only on column-symmetric variations.
            // Sum its equivalent orientations before undoing the spin trace:
            // L3 = S3^+ (1 + delta_ij P_ab + delta_jk P_bc) Lambda3 / 2.
            auto& L3 = L_iajbkc_q_[ijk];
            L3 = triples_spin_desummation(lambda_iajbkc_[ijk]);
            L3 *= 0.5;
            if (i == j || j == k) {
                Tensor<double, 3> L_perm("L_perm", n, n, n);
                cg::permute(i == j ? cg::PermuteFormatString("abc <- bac") : cg::PermuteFormatString("abc <- acb"),
                            &L_perm, L3);
                L3 += L_perm;
            }
        }
        lambda_iajbkc_.clear();
    }

    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        // Standalone (Q) and (Q)_L retain T_iajbkc_ (native Einsums Tensor<double, 3>);
        // release only W/V/T1_ijk/U3 intermediates not needed by (Q).
        W_iajbkc_.clear();
        V_iajbkc_.clear();
        T_n_ijk_.clear();
        U_iajbkc_.clear();
    }

    const double t_cut_qno_pre = options_.get_double("T_CUT_QNO_PRE");
    const double t_cut_qno = options_.get_double("T_CUT_QNO");

    // Step 1: loose-QNO prescreening and screened-quadruplet correction, Eq. (56).
    outfile->Printf("\n   Starting Quadruplet Prescreening...\n");
    outfile->Printf("     T_CUT_QNO set to %6.3e \n", t_cut_qno_pre);
    outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS_PRE"));
    outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS_PRE"));

    quadruples_sparsity(true);
    qno_transform(t_cut_qno_pre);
    double E_Q0_pre = compute_gamma_ijkl(false);
    outfile->Printf("    (Initial) DLPNO-(Q0)%s Correlation Energy: %16.12f\n\n", left, E_Q0_pre);

    // Step 2: semicanonical (Q0) energy for the surviving quadruplets, Eq. (57).
    outfile->Printf("\n   Continuing computation with surviving quadruplets...\n");
    outfile->Printf("     Eliminated all quadruplets with energy less than %6.3e Eh... \n\n", options_.get_double("T_CUT_QUADS_WEAK"));
    quadruples_sparsity(false);
    outfile->Printf("    * Energy Contribution From Screened Quadruplets: %.12f \n\n", de_lccsdt_q_screened_);
    
    const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    const double e_scf = reference_energy_;
    const double lower_rank_corr = e_lccsdt_ + de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsdt_q_corr = 0.0;
    double e_ccsdt_q_total = 0.0;
    double e_total = 0.0;
    de_qno_ = 0.0;

    if (full_quadruples_follow) {
        // Full quadruples iterate directly in the T_CUT_QNO_FULL space without
        // evaluating a separate tight-QNO (Q0) truncation-error pass.
        const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
        outfile->Printf("\n\n  ==> Computing Iterative (Q) Initial Guess for Full Quadruples <==\n\n");
        outfile->Printf("     T_CUT_QNO set to %6.3e \n", t_cut_qno_full);
        outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
        outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS"));

        const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
        is_strong_quadruplet_.assign(n_lmo_quadruplets, true);
        qno_cutoff_.assign(n_lmo_quadruplets, t_cut_qno_full);
        qno_transform(t_cut_qno_full, false);
        estimate_memory();

        if (write_quadruples_intermediates_) {
            psio_->open(PSIF_DLPNO_QUADS, PSIO_OPEN_NEW);
        }

        const double E_Q0_iter = compute_gamma_ijkl(true);
        const double E_Q = lccsdt_q_iterations();
        E_Q_ = E_Q;
        e_lccsdt_q_ = E_Q;

        if (write_quadruples_intermediates_) {
            // The full-quadruples stage directly consumes T_iajbkcld_. Rehydrate only
            // T4; Gamma and the perturbative energy tensors are no longer needed.
            T_iajbkcld_.resize(ijkl_to_i_j_k_l_.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl = 0; ijkl < static_cast<int>(ijkl_to_i_j_k_l_.size()); ++ijkl) {
                T_iajbkcld_[ijkl] = load_quadruples_tensor("T4", ijkl);
            }
            psio_->close(PSIF_DLPNO_QUADS, 0);
        }

        gamma_ijkl_.clear();
        quadruplet_energy_intermediates_.clear();

        outfile->Printf("\n");
        outfile->Printf("    DLPNO-(Q0)%s energy at T_CUT_QNO_FULL:      %16.12f\n", left, E_Q0_iter);
        outfile->Printf("    DLPNO-(Q)%s  energy at T_CUT_QNO_FULL:      %16.12f\n", left, E_Q);
        outfile->Printf("    * Net Iterative (Q) contribution:           %16.12f\n\n", E_Q - E_Q0_iter);

        e_ccsdt_q_corr = E_Q + de_lccsdt_q_screened_ + lower_rank_corr;
        e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;
        e_total = e_ccsdt_q_total;

        outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
    } else {
        outfile->Printf("     T_CUT_QNO (re)set to %6.3e \n", options_.get_double("T_CUT_QNO"));
        outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
        outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS"));

        qno_transform(t_cut_qno);
        double E_Q0 = compute_gamma_ijkl(false);
        e_lccsdt_q_ = E_Q0;
        E_Q_ = E_Q0;
        outfile->Printf("    (Total) DLPNO-(Q0)%s Correlation Energy:      %16.12f\n", left, E_Q0 + de_lccsdt_q_screened_);
        outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_);

        e_ccsdt_q_corr = E_Q0 + de_lccsdt_q_screened_ + lower_rank_corr;
        e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;

        outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q0)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
        e_total = e_ccsdt_q_total;

        if (!q0_only) {
            // Step 3: iterative non-semicanonical (Q), Algorithm 5 and Eq. (62).
            outfile->Printf("\n\n  ==> Computing Full Iterative (Q) <==\n\n");

            const double t_cut_qno_strong = options_.get_double("T_CUT_QNO_STRONG");
            const double t_cut_qno_weak = options_.get_double("T_CUT_QNO_WEAK");
            outfile->Printf("     T_CUT_QNO set to %6.3e for strong quadruplets \n", t_cut_qno_strong);
            outfile->Printf("     T_CUT_QNO set to %6.3e for weak quadruplets   \n\n", t_cut_qno_weak);

            // Sort quadruplets into "strong" and "weak" quadruplets
            sort_quadruplets();
            qno_transform(t_cut_qno, true);
            estimate_memory();

            if (write_quadruples_intermediates_) {
                psio_->open(PSIF_DLPNO_QUADS, PSIO_OPEN_NEW);
            }

            double E_Q0_iteration_domains = compute_gamma_ijkl(true);
            double E_Q = lccsdt_q_iterations();
            double dE_Q = E_Q - E_Q0_iteration_domains;
            E_Q_ = E_Q;
            e_lccsdt_q_ = E_Q0 + dE_Q;

            if (write_quadruples_intermediates_) {
                psio_->close(PSIF_DLPNO_QUADS, 0);
            }

            gamma_ijkl_.clear();
            quadruplet_energy_intermediates_.clear();
            T_iajbkcld_.clear();

            outfile->Printf("\n");
            outfile->Printf("    DLPNO-(Q0)%s energy at looser tolerance:      %16.12f\n", left,
                            E_Q0_iteration_domains);
            outfile->Printf("    DLPNO-(Q)%s  energy at looser tolerance:      %16.12f\n", left, E_Q);
            outfile->Printf("    * Net Iterative (Q) contribution:           %16.12f\n\n", dE_Q);

            outfile->Printf("    (Total) DLPNO-(Q)%s Correlation Energy:       %16.12f\n", left, E_Q0 + dE_Q + de_lccsdt_q_screened_);
            outfile->Printf("    * DLPNO-(Q0) Contribution:                  %16.12f\n", E_Q0);
            outfile->Printf("    * DLPNO-(Q) Contribution:                   %16.12f\n", dE_Q);
            outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_);

            // Overall DLPNO-CCSDT(Q) assembly, Eq. (63), including the preceding
            // local-pair/triplet truncation corrections.
            e_ccsdt_q_corr = E_Q0 + dE_Q + de_lccsdt_q_screened_ + lower_rank_corr;
            e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;
            e_total = e_ccsdt_q_total;

            outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
        }
    }
    outfile->Printf("  DLPNO-CCSDT(Q)%s computation complete.\n\n", left);

    std::string quadruples_correction_label = q0_only ? "(Q0)" : "(Q)";
    if (lambda_requested_) quadruples_correction_label += "_L";
    const std::string quadruples_energy_label = "CCSDT" + quadruples_correction_label;

    set_scalar_variable(quadruples_energy_label + " CORRELATION ENERGY", e_ccsdt_q_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdt_q_corr);
    set_scalar_variable(quadruples_energy_label + " TOTAL ENERGY", e_ccsdt_q_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdt_q_total);
    set_scalar_variable(quadruples_correction_label + " CORRECTION ENERGY",
                        e_ccsdt_q_total - variables_["CCSDT TOTAL ENERGY"]);

    if (lambda_requested_) L_iajbkc_q_.clear();
    print_results();

    swap_pair_space();
    timer_off("DLPNO-CCSDT(Q)");

    return e_total;
}

void DLPNOCCSDT_Q::print_results() {
    const int naocc = i_j_to_ij_.size();
    double t1_diagnostic = 0.0;
#pragma omp parallel for reduction(+ : t1_diagnostic)
    for (int i = 0; i < naocc; ++i) {
        t1_diagnostic += linear_algebra::dot(T_ia_[i], T_ia_[i]);
    }
    t1_diagnostic = std::sqrt(t1_diagnostic / (2.0 * naocc));
    outfile->Printf("\n  T1 Diagnostic: %8.8f \n", t1_diagnostic);
    // Lee and Taylor's conventional 0.02 closed-shell threshold was defined from CCSD
    // singles amplitudes (Int. J. Quantum Chem. 36, 199, 1989; DOI: 10.1002/qua.560360824).
    // Retain it here as a conservative warning about the single-reference description.
    constexpr double closed_shell_t1_warning = 0.02;
    if (t1_diagnostic > closed_shell_t1_warning) {
        outfile->Printf("    WARNING: T1 Diagnostic is greater than 0.02; single-reference "
                        "coupled-cluster results may be unreliable.\n");
    }
    set_scalar_variable("CC T1 DIAGNOSTIC", t1_diagnostic);

    const bool q0_approximation =
        algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    const std::string suffix = std::string(q0_approximation ? "(Q0)" : "(Q)") + (lambda_requested_ ? "_L" : "");
    const std::string quadruples_label = "DLPNO-" + suffix + " Contribution";
    const double lower_rank_correlation =
        e_lccsdt_ + de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ +
        de_pno_total_;
    const double quadruples_correlation = e_lccsdt_q_ + de_lccsdt_q_screened_;
    const double total_correlation = lower_rank_correlation + quadruples_correlation;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdt_q_minus_ccsdt = total_energy - variables_["CCSDT TOTAL ENERGY"];

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDT%s Correlation Energy: %16.12f \n", suffix.c_str(), total_correlation);
    outfile->Printf("    LCCSDT Correlation Energy:             %16.12f \n", e_lccsdt_);
    outfile->Printf("    %-38s %16.12f \n", quadruples_label.c_str(), e_lccsdt_q_);
    outfile->Printf("    Screened Quadruplets Contribution:     %16.12f \n", de_lccsdt_q_screened_);
    outfile->Printf("    Screened Triplets Contribution:        %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("    Weak Pair Contribution:                %16.12f \n", de_weak_);
    outfile->Printf("    Eliminated Pair MP2 Correction:        %16.12f \n", de_lmp2_eliminated_);
    outfile->Printf("    Dipole Pair Correction:                %16.12f \n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:             %16.12f \n", de_pno_total_);
    outfile->Printf("    CCSDT%s - CCSDT Energy:               %16.12f \n", suffix.c_str(), ccsdt_q_minus_ccsdt);
    outfile->Printf("\n\n  @Total DLPNO-CCSDT%s Energy: %16.12f \n", suffix.c_str(), total_energy);
}

DLPNOCCSDTQ::DLPNOCCSDTQ(SharedWavefunction ref_wfn, Options& options)
    : DLPNOCCSDT_Q(ref_wfn, options),
      disk_qno_integrals_(options.get_bool("DLPNO_CCSDTQ_DISK_INTS")),
      extrapolate_t4_(options.get_bool("EXTRAPOLATE_T4")),
      quadruples_damping_ratio_(options.get_double("QUADRUPLES_DAMPING_RATIO")) {}
DLPNOCCSDTQ::~DLPNOCCSDTQ() {}

void DLPNOCCSDTQ::print_header() {
    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                   DLPNO-CCSDTQ                \n");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  Reference: J. Chem. Theory Comput. 22, 2825--2845 (2026)\n");
    outfile->Printf("             DOI: 10.1021/acs.jctc.5c01910\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Full-quadruples orbital thresholds:\n");
    outfile->Printf("    T_CUT_QNO_FULL              = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    T_CUT_QNO_STRONG            = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    T_CUT_QNO_WEAK              = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    MIN_QNOS                    = %6d   \n", options_.get_int("MIN_QNOS"));
    outfile->Printf("    T_CUT_XPNO                  = %6.3e \n", options_.get_double("T_CUT_XPNO"));
    outfile->Printf("    T_CUT_XPNO_DIAG_SCALE       = %6.3e \n", options_.get_double("T_CUT_XPNO_DIAG_SCALE"));
    outfile->Printf("    T_CUT_TRACE_XPNO            = %6.3e \n", options_.get_double("T_CUT_TRACE_XPNO"));
    outfile->Printf("    MIN_PNOS                    = %6d   \n", options_.get_int("MIN_PNOS"));
    outfile->Printf("\n  Quadruplet domains and local density fitting:\n");
    outfile->Printf("    T_CUT_DO_QUADS              = %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
    outfile->Printf("    T_CUT_MKN_QUADS             = %6.3e \n", options_.get_double("T_CUT_MKN_QUADS"));
    outfile->Printf("\n  Iterative solver settings:\n");
    outfile->Printf("    E_CONVERGENCE               = %6.3e \n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE               = %6.3e \n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER               = %6d   \n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    DIIS_MAX_VECS               = %6d   \n", options_.get_int("DIIS_MAX_VECS"));
    outfile->Printf("    DLPNO_QUADS_MICROITERATIONS = %6d   \n", options_.get_int("DLPNO_QUADS_MICROITERATIONS"));
    outfile->Printf("    QUADRUPLES_DAMPING_RATIO     = %6.3e \n", quadruples_damping_ratio_);
    outfile->Printf("\n  Memory controls:\n");
    outfile->Printf("    DLPNO_TOGGLE_MEMORY         = %6s   \n", toggle_memory_ ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_CCSDTQ_DISK_INTS      = %6s   \n", disk_qno_integrals_ ? "TRUE" : "FALSE");
    outfile->Printf("    EXTRAPOLATE_T4              = %6s   \n\n", extrapolate_t4_ ? "TRUE" : "FALSE");
    outfile->Printf("  These are the requested memory controls; the memory estimator may\n");
    outfile->Printf("  enable disk-backed QNO integrals or disable T4 DIIS below.\n\n");
    outfile->Printf("  Lower-rank PNO/TNO thresholds and disk settings were reported by\n");
    outfile->Printf("  the preceding DLPNO-CCSD and DLPNO-CCSDT stages.\n\n");
}

void DLPNOCCSDTQ::estimate_memory() {
    const size_t naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const size_t nthreads = std::max<size_t>(1, static_cast<size_t>(nthread_));

    size_t max_nqno = 0;
    size_t max_npno = 0;
    size_t max_xpno = 0;
    for (const int nqno : n_qno_) max_nqno = std::max(max_nqno, static_cast<size_t>(nqno));
    for (const int npno : n_pno_) max_npno = std::max(max_npno, static_cast<size_t>(npno));
    for (const int nxpno : n_xpno_) max_xpno = std::max(max_xpno, static_cast<size_t>(nxpno));
    const size_t max_npno2 = max_npno * max_npno;
    const size_t max_xpno2 = max_xpno * max_xpno;
    const size_t max_xpno4 = max_xpno2 * max_xpno2;

    size_t pno_basis_memory = 0;
    size_t singles_words = 0;
    size_t projected_pair_singles_memory = 0;
    size_t doubles_words = 0;
    size_t triples_words = 0;
    for (size_t i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        singles_words += static_cast<size_t>(n_pno_[ii]);
    }
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t npao = lmopair_to_paos_[ij].size();
        const size_t npno = n_pno_[ij];
        doubles_words += npno * npno;
        projected_pair_singles_memory += lmopair_to_lmos_[ij].size() * npno;
        // Opposite pair orientations share the same transformation and energy vector.
        if (i <= j) pno_basis_memory += npao * npno + npno;
    }
    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t ntno = n_tno_[ijk];
        triples_words += ntno * ntno * ntno;
    }

    size_t qno_basis_memory = 0;
    size_t quadruples_amplitude_memory = 0;
    size_t xpno_basis_memory = 0;
    size_t always_in_core_df_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t projected_quadruplet_singles_memory = 0;
    size_t quadruples_residual_memory = 0;
    size_t xpno_pair_bank_max = 0;
    size_t delta_l_memory = 0;
    size_t delta_m_memory = 0;

    size_t integral_workspace_per_thread = 0;
    size_t delta_lm_workspace_per_thread = 0;
    size_t doubles_t4_workspace_per_thread = 0;
    size_t triples_t4_workspace_per_thread = 0;
    size_t quadruples_workspace_per_thread = 0;
    size_t spin_workspace_per_thread = 0;
    size_t xpno_transform_workspace_per_thread = 0;
    size_t disk_integral_workspace_per_thread = 0;

    // XPNO transforms are shared by the two orientations of each pair. The
    // kl-batched ladder pass (Eqs. (83)--(85)) holds only one pair's projected
    // T_mnkl blocks per active thread at a time.
    for (size_t kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        const size_t npno = n_pno_[kl];
        const size_t nlmo = lmopair_to_lmos_[kl].size();
        const size_t naux = lmopair_to_ribfs_[kl].size();
        const size_t npno2 = npno * npno;
        const size_t npno4 = npno2 * npno2;

        delta_l_memory += nlmo * nlmo * npno2;
        delta_m_memory += npno4;
        const size_t pair_df_words = naux * nlmo * npno;
        const size_t old_dim = max_nqno;
        const size_t new_dim = npno;
        const size_t old2 = old_dim * old_dim;
        const size_t old3 = old2 * old_dim;
        const size_t new2 = new_dim * new_dim;
        const size_t new3 = new2 * new_dim;
        const size_t new4 = new2 * new2;
        const size_t transform_buffers = std::max(
            {2 * old3 * new_dim,
             old3 * new_dim + old2 * new2,
             2 * old2 * new2,
             old2 * new2 + old_dim * new3,
             2 * old_dim * new3,
             old_dim * new3 + new4,
             2 * new4});
        // The fused routine retains one packed DF tensor and one streamed
        // g_m^{ef} slice. Delta-L and delta-M share both before advancing n.
        const size_t delta_lm_workspace =
            pair_df_words + naux * npno + nlmo * npno2 +
            max_nqno * npno + transform_buffers + 5 * npno4;
        delta_lm_workspace_per_thread =
            std::max(delta_lm_workspace_per_thread, delta_lm_workspace);

        if (k > l || n_xpno_[kl] == 0) continue;
        const size_t npao_ext = lmopair_to_paos_ext_[kl].size();
        const size_t nxpno = n_xpno_[kl];
        xpno_basis_memory += npao_ext * nxpno + nxpno;

        // Conservative peak for matrices simultaneously scoped in xpno_transform().
        const size_t xpno_transform_workspace =
            10 * npao_ext * npao_ext + 4 * npao_ext * max_nqno + 4 * max_nqno * max_nqno;
        xpno_transform_workspace_per_thread =
            std::max(xpno_transform_workspace_per_thread, xpno_transform_workspace);

        const size_t nxpno2 = nxpno * nxpno;
        const size_t nxpno4 = nxpno2 * nxpno2;
        size_t pair_bank_words = 2 * nxpno4;  // R_xpno + transform scratch
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n) continue;
                const int mn = i_j_to_ij_[m][n];
                const size_t mnkl_index = quadruplet_key(m, n, k, l, naocc);
                if (mn == -1 || i_j_k_l_to_ijkl_.count(mnkl_index) == 0) continue;
                pair_bank_words += nxpno4;
            }
        }
        xpno_pair_bank_max = std::max(xpno_pair_bank_max, pair_bank_words);
    }

    // T4-dependent triples work is separate from the inherited CCSDT residual
    // workspace because the two phases execute sequentially.
    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t naux = lmotriplet_to_ribfs_[ijk].size();
        const size_t nlmo = lmotriplet_to_lmos_[ijk].size();
        const size_t ntno = n_tno_[ijk];
        const size_t ntno2 = ntno * ntno;
        const size_t ntno3 = ntno2 * ntno;
        const size_t t1_dressed_df =
            3 * ntno + 6 * naux * (nlmo + ntno) + 2 * naux * nlmo * ntno +
            naux * ntno2 + naux + 2 * naux * nlmo * nlmo;
        const size_t local_integrals = 3 * ntno * nlmo * nlmo + nlmo * ntno3;
        const size_t old_dim = max_nqno;
        const size_t new_dim = ntno;
        const size_t old2 = old_dim * old_dim;
        const size_t old3 = old2 * old_dim;
        const size_t new2 = new_dim * new_dim;
        const size_t new3 = new2 * new_dim;
        const size_t new4 = new2 * new2;
        const size_t transform_buffers = std::max(
            {2 * old3 * new_dim,
             old3 * new_dim + old2 * new2,
             2 * old2 * new2,
             old2 * new2 + old_dim * new3,
             2 * old_dim * new3,
             old_dim * new3 + new4,
             2 * new4});
        const size_t cross_domain_t4 =
            old_dim * new_dim + transform_buffers + 3 * new4 + 5 * ntno3;
        triples_t4_workspace_per_thread =
            std::max(triples_t4_workspace_per_thread, t1_dressed_df + local_integrals + cross_domain_t4);
    }

    for (size_t ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const size_t naux = lmoquadruplet_to_ribfs_[ijkl].size();
        const size_t nlmo = lmoquadruplet_to_lmos_[ijkl].size();
        const size_t npao = lmoquadruplet_to_paos_[ijkl].size();
        const size_t nqno = n_qno_[ijkl];
        const size_t nlmo2 = nlmo * nlmo;
        const size_t nqno2 = nqno * nqno;
        const size_t nqno3 = nqno2 * nqno;
        const size_t nqno4 = nqno2 * nqno2;

        qno_basis_memory += npao * nqno + nqno;
        quadruples_amplitude_memory += nqno4;
        quadruples_residual_memory += nqno4;
        projected_quadruplet_singles_memory += nlmo * nqno;
        always_in_core_df_memory += 4 * naux * (nlmo + nqno);
        disk_eligible_df_memory += naux * nlmo * nqno + naux * nqno2;

        // Local Matrix objects coexist briefly with the destination tensors in
        // compute_integrals(); include both PAO- and QNO-basis transforms.
        const size_t largest_solve_rhs =
            std::max({naux * nlmo, naux * nqno, naux * nlmo * nqno,
                      naux * nqno2});
        const size_t integral_workspace =
            4 * naux * (nlmo + std::max(npao, nqno)) + naux * nlmo * nqno +
            naux * nqno2 + 2 * naux * naux + nlmo * npao + npao * npao +
            npao * nqno + nqno2 + largest_solve_rhs;
        integral_workspace_per_thread = std::max(integral_workspace_per_thread, integral_workspace);
        // With disk-backed QNO integrals, the Matrix and destination Einsums
        // tensor coexist while the record is copied and saved. In-core storage
        // already includes the destination tensors in the resident count.
        const size_t disk_staging_workspace = naux * nlmo * nqno + naux * nqno2;
        disk_integral_workspace_per_thread =
            std::max(disk_integral_workspace_per_thread,
                     integral_workspace + disk_staging_workspace);

        doubles_t4_workspace_per_thread =
            std::max(doubles_t4_workspace_per_thread,
                     3 * nqno4 + 4 * nqno2 + nqno * max_npno);
        spin_workspace_per_thread = std::max(spin_workspace_per_thread, 8 * nqno4);

        // Conservative upper bound for the simultaneously live tensors in the
        // A--M construction and residual assembly (canonical Eqs. (37)--(50);
        // local SI Eqs. (S1)--(S34)). The largest groups are named after their role
        // so additions to the contraction code can be mirrored here directly.
        const size_t dressed_df_workspace =
            4 * nqno + 8 * naux * (nlmo + nqno) + 4 * naux * nlmo * nqno +
            2 * naux * nqno2 + naux + 4 * naux * nlmo2;
        const size_t projected_amplitude_workspace =
            16 * nqno2 + 8 * nlmo * nqno2 + nlmo2 * nqno2 +
            4 * nlmo2 * nqno3 + 4 * nlmo * nqno4;
        const size_t four_index_integral_workspace =
            16 * nqno * nlmo2 + 4 * nlmo2 * nqno2 + 8 * nlmo * nqno2 +
            5 * nlmo * nqno3;
        const size_t a_through_m_workspace =
            4 * nqno3 + 16 * nlmo * nqno + 2 * nqno2 +
            34 * nlmo * nqno2 + 16 * nlmo2 + 9 * nlmo * nqno3 +
            26 * nqno * nlmo2 + 10 * nqno4;
        const size_t residual_permutation_workspace = 8 * nqno4 + max_xpno4;
        quadruples_workspace_per_thread =
            std::max(quadruples_workspace_per_thread,
                     dressed_df_workspace + projected_amplitude_workspace +
                         four_index_integral_workspace + a_through_m_workspace +
                         residual_permutation_workspace);
    }

    const size_t lower_rank_residual_memory =
        singles_words + 2 * doubles_words + triples_words;
    const size_t thread_accumulation_buffers = nthreads * (singles_words + doubles_words);
    // The legacy CCSD estimate does not explicitly include PNO transforms,
    // T1 amplitudes, or the pair-domain T1 projections retained by CCSDTQ.
    const size_t inherited_supplemental_memory =
        pno_basis_memory + singles_words + projected_pair_singles_memory;
    const size_t lower_rank_diis_words = singles_words + doubles_words;
    if (lower_rank_diis_words > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw PSIEXCEPTION("The combined DLPNO-CCSDTQ T1/T2 DIIS item exceeds the Psi4 Vector dimension limit.");
    }
    const double BYTES_TO_GB = 1.0e-9;
    const char* title = "DLPNO-CCSDTQ Memory Requirements";
    size_t in_core_disk_eligible_df_memory = disk_qno_integrals_ ? 0 : disk_eligible_df_memory;
    xpno_threads_ = static_cast<int>(nthreads);
    size_t required_memory;
    while (true) {
        const size_t iteration_vector_words = lower_rank_diis_words + triples_words +
            (extrapolate_t4_ ? quadruples_amplitude_memory : 0);
        const size_t largest_diis_item_words =
            std::max({lower_rank_diis_words, std::min(triples_words, DLPNO_DIIS_CHUNK_WORDS),
                      extrapolate_t4_ ? std::min(quadruples_amplitude_memory, DLPNO_DIIS_CHUNK_WORDS) : size_t{0}});
        const size_t common_resident =
            ccsdt_resident_memory_doubles_ + inherited_supplemental_memory +
            qno_basis_memory + quadruples_amplitude_memory + xpno_basis_memory +
            always_in_core_df_memory + in_core_disk_eligible_df_memory;
        // XPNOs are built before the full-quadruples DF integrals. Include the
        // completed XPNO storage as a conservative upper bound for parallel tasks.
        const size_t xpno_peak =
            ccsdt_resident_memory_doubles_ + inherited_supplemental_memory +
            qno_basis_memory + quadruples_amplitude_memory + xpno_basis_memory +
            nthreads * xpno_transform_workspace_per_thread;
        const size_t iteration_resident =
            common_resident + projected_quadruplet_singles_memory + lower_rank_residual_memory +
            quadruples_residual_memory + thread_accumulation_buffers;
        const size_t effective_integral_workspace =
            disk_qno_integrals_ ? disk_integral_workspace_per_thread
                                : integral_workspace_per_thread;
        const size_t integral_peak =
            common_resident + nthreads * effective_integral_workspace;
        const size_t spin_peak = iteration_resident + nthreads * spin_workspace_per_thread;
        const size_t xpno_ladder_peak =
            iteration_resident + static_cast<size_t>(xpno_threads_) * xpno_pair_bank_max;
        const size_t r4_body_peak =
            iteration_resident + delta_l_memory + delta_m_memory +
            nthreads * std::max(delta_lm_workspace_per_thread, quadruples_workspace_per_thread);
        const size_t r4_peak = std::max(r4_body_peak, xpno_ladder_peak);
        const size_t r3_peak =
            iteration_resident +
            std::max(ccsdt_iteration_workspace_doubles_, nthreads * triples_t4_workspace_per_thread);
        const size_t r2_peak =
            iteration_resident +
            std::max(ccsd_iteration_workspace_doubles_, nthreads * doubles_t4_workspace_per_thread);
        // The caller owns one complete chunked solution/error pair. On-disk
        // PyDIIS loads only two individual stored chunks for each dot product.
        const size_t diis_peak = iteration_resident + 2 * iteration_vector_words +
                                 2 * largest_diis_item_words;
        const size_t iteration_peak =
            std::max({spin_peak, r4_peak, r3_peak, r2_peak, diis_peak});
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line("Retained DLPNO-CCSDT state", ccsdt_resident_memory_doubles_);
        print_memory_line("Inherited PNO/T1 storage supplement", inherited_supplemental_memory);
        print_memory_line("Inherited CCSDT residual workspace", ccsdt_iteration_workspace_doubles_);
        print_memory_line("QNO transforms and orbital energies", qno_basis_memory);
        print_memory_line("T4 amplitudes", quadruples_amplitude_memory);
        print_memory_line("XPNO transforms and orbital energies", xpno_basis_memory);
        print_memory_line("Always-in-core QNO DF integrals", always_in_core_df_memory);
        print_memory_line("In-core disk-eligible QNO DF integrals", in_core_disk_eligible_df_memory);
        print_memory_line("Projected T1 and all residual tensors",
                          projected_quadruplet_singles_memory + lower_rank_residual_memory +
                              quadruples_residual_memory);
        print_memory_line("Thread-private R1/R2 accumulation buffers", thread_accumulation_buffers);
        print_memory_line("kl-batched XPNO ladder peak (" + std::to_string(xpno_threads_) + " threads)",
                          static_cast<size_t>(xpno_threads_) * xpno_pair_bank_max);
        print_memory_line("Pair-domain delta-L/delta-M intermediates", delta_l_memory + delta_m_memory);
        print_memory_line("XPNO-build workspace per thread (" + std::to_string(nthreads) + ")",
                          xpno_transform_workspace_per_thread);
        print_memory_line("Integral workspace per thread (" + std::to_string(nthreads) + ")",
                          disk_qno_integrals_ ? disk_integral_workspace_per_thread
                                              : integral_workspace_per_thread);
        print_memory_line("A--M/R4 workspace per thread (" + std::to_string(nthreads) + ")",
                          std::max(delta_lm_workspace_per_thread, quadruples_workspace_per_thread));
        print_memory_line("T4-to-R3 workspace per thread (" + std::to_string(nthreads) + ")",
                          triples_t4_workspace_per_thread);
        print_memory_line("T4-to-R2 workspace per thread (" + std::to_string(nthreads) + ")",
                          doubles_t4_workspace_per_thread);
        print_memory_line("Spin transform workspace per thread (" + std::to_string(nthreads) + ")",
                          spin_workspace_per_thread);
        print_memory_line("Caller-owned chunked DIIS vectors", 2 * iteration_vector_words);
        print_memory_line("Largest T1/T2-or-chunk DIIS item", largest_diis_item_words);
        print_memory_line("Peak chunked/on-disk DIIS working data",
                          2 * iteration_vector_words + 2 * largest_diis_item_words);
        print_memory_line("Estimated common resident memory", common_resident);
        print_memory_line("Estimated XPNO-construction peak", xpno_peak);
        print_memory_line("Estimated integral-build peak", integral_peak);
        print_memory_line("Estimated iteration-resident memory", iteration_resident);
        print_memory_line("Estimated spin-transform peak", spin_peak);
        print_memory_line("Estimated R4-construction peak", r4_peak);
        print_memory_line("Estimated R3-construction peak", r3_peak);
        print_memory_line("Estimated R2-construction peak", r2_peak);
        print_memory_line("Estimated DIIS peak", diis_peak);
        print_memory_line("Estimated DLPNO-CCSDTQ peak", iteration_peak);
        outfile->Printf("    %-52s : %8.3f [GB]\n\n", "Total memory given", memory_ * BYTES_TO_GB);
        required_memory = std::max({xpno_peak, integral_peak, iteration_peak});
        if (!toggle_memory_ || required_memory * sizeof(double) <= 0.9 * memory_) break;
        if (!disk_qno_integrals_) {
            outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
            outfile->Printf(
                "    Switching (Q_{ijkl}|m_{ijkl} a_{ijkl}) and "
                "(Q_{ijkl}|a_{ijkl} b_{ijkl}) to disk...\n");
            disk_qno_integrals_ = true;
            in_core_disk_eligible_df_memory = 0;
        } else if (xpno_threads_ > 1 && xpno_ladder_peak * sizeof(double) > 0.9 * memory_ && xpno_pair_bank_max > 0) {
            const double budget_words = 0.9 * memory_ / sizeof(double);
            const int reduced = (budget_words > static_cast<double>(iteration_resident))
                                    ? std::max(1, static_cast<int>((budget_words - iteration_resident) / xpno_pair_bank_max))
                                    : 1;
            xpno_threads_ = std::min(xpno_threads_ - 1, reduced);
            outfile->Printf("  Total required memory remains more than 90%% of available memory.\n");
            outfile->Printf("    Capping kl-batched XPNO ladder concurrency to %d threads...\n", xpno_threads_);
        } else if (extrapolate_t4_) {
            outfile->Printf("  Total required memory remains more than 90%% of available memory.\n");
            outfile->Printf("    Removing T4/R4 blocks from the chunked DIIS entry...\n");
            extrapolate_t4_ = false;
        } else {
            break;
        }
        title = "Updated DLPNO-CCSDTQ Memory Requirements";
    }

    if (toggle_memory_ && required_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf(
            "  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDTQ algorithm.");
    }

    if (disk_qno_integrals_) {
        outfile->Printf("    Writing the largest QNO-basis DF integrals to disk.\n");
    } else {
        outfile->Printf("    Keeping all QNO-basis DF integrals in core.\n");
    }
    outfile->Printf("    XPNO hole-hole ladder runs in kl-batched mode (%d threads).\n", xpno_threads_);
    outfile->Printf("    T4 amplitudes are %sincluded in DIIS extrapolation.\n\n",
                    extrapolate_t4_ ? "" : "not ");
}

void DLPNOCCSDTQ::xpno_transform(double xpno_tolerance) {
    timer_on("XPNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_lmo_quads = static_cast<int>(ijkl_to_i_j_k_l_.size());
    const int min_pnos = options_.get_int("MIN_PNOS");
    const double xpno_diag_scale = options_.get_double("T_CUT_XPNO_DIAG_SCALE");
    const double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    // Form the exact mode-averaged 1-particle virtual density (HOSVD Gram matrix)
    // Gamma_q(a, b) = (1/4) sum_{axis r} sum_{other 3} T_q(..., a_r, ...) T_q(..., b_r, ...)
    // for every surviving quadruplet from the converged iterative-(Q) T4 amplitudes.
    // Because T4 lacks the r_12^-1 cusp of T2, its virtual 1-RDM spectrum decays
    // much faster than pair T2 densities and targets only virtuals active in T_mnkl.
    std::vector<Tensor<double, 2>> Gamma_q_list(n_lmo_quads);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < n_lmo_quads; ++q) {
        const int nq = n_qno_[q];
        if (nq == 0) continue;
        Tensor<double, 2> G("Gamma_q", nq, nq);
        const auto& T = T_iajbkcld_[q];
        {
            cg::Graph hosvd_graph("ccsdtq_xpno_t4_hosvd_1rdm");
            {
                cg::CaptureGuard guard(hosvd_graph);
                cg::einsum("ab <- acde ; bcde", 0.0, &G, 0.25, T, T);
                cg::einsum("ab <- cade ; cbde", 1.0, &G, 0.25, T, T);
                cg::einsum("ab <- cdae ; cdbe", 1.0, &G, 0.25, T, T);
                cg::einsum("ab <- cdea ; cdeb", 1.0, &G, 0.25, T, T);
            }
            run_dlpno_graph(hosvd_graph);
        }
        Gamma_q_list[q] = std::move(G);
    }
    prime_tensor_liveness_tokens(Gamma_q_list);
    prime_tensor_liveness_tokens(X_qno_);

    lmopair_to_paos_ext_.assign(n_lmo_pairs, {});
    X_xpno_.clear();
    X_xpno_.resize(n_lmo_pairs);
    e_xpno_.clear();
    e_xpno_.resize(n_lmo_pairs);
    n_xpno_.assign(n_lmo_pairs, 0);

    std::vector<Tensor<double, 2>> X_pao_ext_list(n_lmo_pairs);
    std::vector<Tensor<double, 2>> F_pao_ext_list(n_lmo_pairs);
    std::vector<Tensor<double, 2>> U_xpno_list(n_lmo_pairs);
    std::vector<Tensor<double, 1>> occ_vec_list(n_lmo_pairs);
    std::vector<double> pair_trace(n_lmo_pairs, 0.0);
    std::vector<uint8_t> pair_active(n_lmo_pairs, 0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;

        std::vector<int> unique_quads;
        std::unordered_set<int> seen_q;
        std::vector<int> ext_paos = lmopair_to_paos_[kl];
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n) continue;
                const int mn = i_j_to_ij_[m][n];
                if (mn == -1) continue;
                const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));
                if (mnkl == -1 || n_qno_[mnkl] == 0) continue;
                if (seen_q.insert(mnkl).second) {
                    unique_quads.push_back(mnkl);
                    ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_[mnkl]);
                }
            }
        }
        if (unique_quads.empty()) continue;

        pair_active[kl] = 1;
        lmopair_to_paos_ext_[kl] = std::move(ext_paos);

        auto S_pao_kl_ext = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);
        auto F_pao_kl_ext = subtensor_rows_and_cols(F_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);

        Tensor<double, 2> X_pao_kl_ext;
        Tensor<double, 1> e_pao_kl_ext;
        std::tie(X_pao_kl_ext, e_pao_kl_ext) = orthocanonicalizer_tensor(S_pao_kl_ext, F_pao_kl_ext);
        F_pao_kl_ext = tensor_project(X_pao_kl_ext, F_pao_kl_ext, true, "F_pao_kl_ext");

        const int nvir_kl_ext = static_cast<int>(F_pao_kl_ext.dim(0));
        Tensor<double, 2> D_kl_sum("D_kl_T4", nvir_kl_ext, nvir_kl_ext);
        D_kl_sum.zero();
        for (const int q : unique_quads) {
            auto S_q = tensor_overlap(
                X_pao_kl_ext,
                subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl], lmoquadruplet_to_paos_[q]),
                X_qno_[q]);
            auto D_q = tensor_project(S_q, Gamma_q_list[q]);
            linear_algebra::axpy(1.0, D_q, &D_kl_sum);
        }

        Tensor<double, 1> occ_kl;
        Tensor<double, 2> U_kl = tensor_syev_descending(D_kl_sum, occ_kl);

        double tr = 0.0;
        for (int a = 0; a < nvir_kl_ext; ++a) tr += std::max(0.0, occ_kl(a));
        pair_trace[kl] = tr;
        X_pao_ext_list[kl] = std::move(X_pao_kl_ext);
        F_pao_ext_list[kl] = std::move(F_pao_kl_ext);
        U_xpno_list[kl] = std::move(U_kl);
        occ_vec_list[kl] = std::move(occ_kl);
    }

    // Size-intensive global mean active-pair T4 trace for dimensionless eigenvalue selection.
    int n_active = 0;
    double total_trace_all = 0.0;
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        ++n_active;
        total_trace_all += pair_trace[kl];
    }
    const double mean_trace = (n_active > 0) ? (total_trace_all / n_active) : 0.0;
    constexpr double kT4RelativeScale = 100.0;

    std::vector<double> occ_xpno(n_lmo_pairs, 0.0);
    std::vector<double> trace_xpno(n_lmo_pairs, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        const auto& [k, l] = ij_to_i_j_[kl];
        const int lk = ij_to_ji_[kl];
        const auto& X_pao_kl_ext = X_pao_ext_list[kl];
        const auto& F_pao_kl_ext = F_pao_ext_list[kl];
        const auto& U_kl = U_xpno_list[kl];
        const auto& occ_kl = occ_vec_list[kl];
        const size_t nvir_kl_ext = F_pao_kl_ext.dim(0);
        const double occ_total = pair_trace[kl];

        const size_t minimum_pnos = std::min(nvir_kl_ext, static_cast<size_t>(std::max(1, min_pnos)));
        const double xpno_scale = (k == l) ? xpno_diag_scale : 1.0;
        const double abs_threshold = xpno_scale * xpno_tolerance * kT4RelativeScale * mean_trace;

        size_t nxpno_kl = 0;
        double occ_curr = 0.0;
        if (xpno_tolerance <= 0.0) {
            nxpno_kl = nvir_kl_ext;
            occ_curr = occ_total;
        } else if (mean_trace <= 0.0) {
            nxpno_kl = minimum_pnos;
            occ_curr = 0.0;
        } else {
            for (size_t a = 0; a < nvir_kl_ext; ++a) {
                const bool below_trace_target =
                    occ_total > 0.0 && occ_curr / occ_total < xpno_occ_tolerance;
                if (a < minimum_pnos || occ_kl(a) >= abs_threshold || below_trace_target) {
                    occ_curr += std::max(0.0, occ_kl(a));
                    ++nxpno_kl;
                } else {
                    break;
                }
            }
        }

        auto X_xpno_kl = tensor_subcols(U_kl, nxpno_kl, "X_xpno_unrot");

        Tensor<double, 2> xpno_canonicalizer;
        Tensor<double, 1> e_xpno_kl;
        std::tie(xpno_canonicalizer, e_xpno_kl) = canonicalizer_tensor(X_xpno_kl, F_pao_kl_ext);

        X_xpno_kl = tensor_gemm<false, false>(X_pao_kl_ext, tensor_gemm<false, false>(X_xpno_kl, xpno_canonicalizer), "X_xpno");

        X_xpno_[kl] = X_xpno_kl;
        e_xpno_[kl] = e_xpno_kl;
        n_xpno_[kl] = static_cast<int>(X_xpno_kl.dim(1));
        occ_xpno[kl] = (mean_trace > 0.0) ? (std::max(0.0, occ_kl(nxpno_kl - 1)) / mean_trace) : 0.0;
        trace_xpno[kl] = (occ_total > 0.0) ? (occ_curr / occ_total) : 1.0;

        if (k < l) {
            lmopair_to_paos_ext_[lk] = lmopair_to_paos_ext_[kl];
            X_xpno_[lk] = X_xpno_kl;
            e_xpno_[lk] = e_xpno_kl;
            n_xpno_[lk] = n_xpno_[kl];
            occ_xpno[lk] = occ_xpno[kl];
            trace_xpno[lk] = trace_xpno[kl];
        }
    }

    int xpno_count_total = 0, xpno_count_min = static_cast<int>(C_pao_.dim(1)), xpno_count_max = 0;
    double occ_xpno_avg = 0.0, occ_xpno_min = 1.0, occ_xpno_max = 0.0;
    double trace_xpno_avg = 0.0, trace_xpno_min = 1.0, trace_xpno_max = 0.0;

    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        xpno_count_total += n_xpno_[kl];
        xpno_count_min = std::min(xpno_count_min, n_xpno_[kl]);
        xpno_count_max = std::max(xpno_count_max, n_xpno_[kl]);
        occ_xpno_avg += occ_xpno[kl];
        occ_xpno_min = std::min(occ_xpno_min, occ_xpno[kl]);
        occ_xpno_max = std::max(occ_xpno_max, occ_xpno[kl]);
        trace_xpno_avg += trace_xpno[kl];
        trace_xpno_min = std::min(trace_xpno_min, trace_xpno[kl]);
        trace_xpno_max = std::max(trace_xpno_max, trace_xpno[kl]);
    }

    if (n_active > 0) {
        outfile->Printf("  \n");
        outfile->Printf("    Extended pair natural orbitals (T4-HOSVD XPNOs) per active canonical pair (%d pairs):\n",
                        n_active);
        outfile->Printf("      Avg: %3d XPNOs \n", xpno_count_total / n_active);
        outfile->Printf("      Min: %3d XPNOs \n", xpno_count_min);
        outfile->Printf("      Max: %3d XPNOs \n", xpno_count_max);
        outfile->Printf("      Avg Norm Occ Tol: %.3e \n", occ_xpno_avg / n_active);
        outfile->Printf("      Min Norm Occ Tol: %.3e \n", occ_xpno_min);
        outfile->Printf("      Max Norm Occ Tol: %.3e \n", occ_xpno_max);
        outfile->Printf("      Avg T4 Trace Sum: %.6f \n", trace_xpno_avg / n_active);
        outfile->Printf("      Min T4 Trace Sum: %.6f \n", trace_xpno_min);
        outfile->Printf("      Max T4 Trace Sum: %.6f \n", trace_xpno_max);
        outfile->Printf("  \n");
    }

    timer_off("XPNO transform");
}

void DLPNOCCSDTQ::compute_integrals() {

    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Four-center quantities
    q_io_list_.resize(n_lmo_quadruplets);
    q_iv_list_.resize(n_lmo_quadruplets);
    q_ov_ijkl_.resize(n_lmo_quadruplets);
    q_vv_ijkl_.resize(n_lmo_quadruplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];

        const int nqno_ijkl = n_qno_[ijkl];

        // number of auxiliary functions in the quadruplet domain
        const int naux_ijkl = lmoquadruplet_to_ribfs_[ijkl].size();
        // number of LMOs in the quadruplet domain
        const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
        // number of PAOs in the quadruplet domain
        const int npao_ijkl = lmoquadruplet_to_paos_[ijkl].size();

        std::stringstream q_ov_name;
        q_ov_name << "(Q_ijkl | m a) " << (ijkl);
        std::stringstream q_vv_name;
        q_vv_name << "(Q_ijkl | a b) " << (ijkl);

        // (Q_{ijkl} | [i, j, k, l] m_{ijkl}) and (Q_{ijkl} | [i, j, k, l] a_{ijkl})
        const std::array<int, 4> ijkl_occ = {i, j, k, l};
        std::array<Tensor<double, 2>, 4> q_io_raw, q_iv_pao;
        for (int p = 0; p < 4; ++p) {
            q_io_raw[p] = Tensor<double, 2>("q_io_raw", naux_ijkl, nlmo_ijkl);
            q_iv_pao[p] = Tensor<double, 2>("q_iv_pao", naux_ijkl, npao_ijkl);
        }

        Tensor<double, 3> q_ov_raw("q_ov_raw", naux_ijkl, nlmo_ijkl, nqno_ijkl);
        Tensor<double, 3> q_vv_raw("q_vv_raw", naux_ijkl, nqno_ijkl, nqno_ijkl);
        Tensor<double, 2> q_ov_tmp("q_ov_tmp", nlmo_ijkl, npao_ijkl);
        Tensor<double, 2> q_vv_tmp("q_vv_tmp", npao_ijkl, npao_ijkl);
        Tensor<double, 2> q_vv_half("q_vv_half", npao_ijkl, nqno_ijkl);

        for (int q_ijkl = 0; q_ijkl < naux_ijkl; ++q_ijkl) {
            const int q = lmoquadruplet_to_ribfs_[ijkl][q_ijkl];
            const int centerq = ribasis_->function_to_center(q);

            // Cheaper integrals
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmoquadruplet_to_lmos_[ijkl][m_ijkl]];
                for (int p = 0; p < 4; ++p) {
                    q_io_raw[p](q_ijkl, m_ijkl) = qij_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_occ[p]], m_dense);
                }
            }

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                const int u_dense = riatom_to_paos_ext_dense_[centerq][lmoquadruplet_to_paos_[ijkl][u_ijkl]];
                for (int p = 0; p < 4; ++p) {
                    q_iv_pao[p](q_ijkl, u_ijkl) = qia_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_occ[p]], u_dense);
                }
            }

            // More expensive integrals
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmoquadruplet_to_lmos_[ijkl][m_ijkl]];
                for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                    q_ov_tmp(m_ijkl, u_ijkl) =
                        qia_[q](m_dense, riatom_to_paos_ext_dense_[centerq][lmoquadruplet_to_paos_[ijkl][u_ijkl]]);
                }
            }
            auto q_ov_slice = q_ov_raw(q_ijkl, All, All);
            linear_algebra::gemm<false, false>(1.0, q_ov_tmp, X_qno_[ijkl], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                const int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                for (int v_ijkl = 0; v_ijkl < npao_ijkl; ++v_ijkl) {
                    const int v = lmoquadruplet_to_paos_[ijkl][v_ijkl];
                    const int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx != -1) q_vv_tmp(u_ijkl, v_ijkl) = qab_[q](uv_idx);
                }
            }
            auto q_vv_slice = q_vv_raw(q_ijkl, All, All);
            linear_algebra::gemm<false, false>(1.0, q_vv_tmp, X_qno_[ijkl], 0.0, &q_vv_half);
            linear_algebra::gemm<true, false>(1.0, X_qno_[ijkl], q_vv_half, 0.0, &q_vv_slice);
        } // end q_ijkl

        // Multiply by (P|Q)^{-1/2} and transform q_iv directly into destination tensors in ONE ComputeGraph
        auto metric_inverse_sqrt = linear_algebra::pow(
            subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]),
            -0.5, 1.0e-14);

        for (int p = 0; p < 4; ++p) {
            q_io_list_[ijkl][p] = Tensor<double, 2>("(Q_ijkl | m o)", naux_ijkl, nlmo_ijkl);
            q_iv_list_[ijkl][p] = Tensor<double, 2>("(Q_ijkl | o a)", naux_ijkl, nqno_ijkl);
        }
        q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_name.str(), naux_ijkl, nlmo_ijkl, nqno_ijkl);
        q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_name.str(), naux_ijkl, nqno_ijkl, nqno_ijkl);

        {
            cg::Graph metric_graph("ccsdtq_df_metric_transform");
            {
                cg::CaptureGuard guard(metric_graph);
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("Pm <- PQ ; Qm", &q_io_list_[ijkl][p], metric_inverse_sqrt, q_io_raw[p]);
                    auto& q_iv_qno = metric_graph.scratch<double, 2>("q_iv_qno_" + std::to_string(p), naux_ijkl, nqno_ijkl);
                    cg::einsum("Qa <- Qu ; ua", &q_iv_qno, q_iv_pao[p], X_qno_[ijkl]);
                    cg::einsum("Pa <- PQ ; Qa", &q_iv_list_[ijkl][p], metric_inverse_sqrt, q_iv_qno);
                }
                cg::einsum("Pma <- PQ ; Qma", &q_ov_ijkl_[ijkl], metric_inverse_sqrt, q_ov_raw);
                cg::einsum("Pab <- PQ ; Qab", &q_vv_ijkl_[ijkl], metric_inverse_sqrt, q_vv_raw);
            }
            run_dlpno_graph(metric_graph);
        }

        if (disk_qno_integrals_) {
            qno_ints_etn_.write("qov_" + std::to_string(ijkl), q_ov_ijkl_[ijkl]);
            qno_ints_etn_.write("qvv_" + std::to_string(ijkl), q_vv_ijkl_[ijkl]);
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_name.str(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_name.str(), 0, 0, 0);
        }
    }

    if (disk_qno_integrals_) {
        qno_ints_etn_.finish_writes_and_open_readers(nthread_);
    }
}

void DLPNOCCSDTQ::load_qia_qno(int ijkl) {
    if (disk_qno_integrals_) {
        qno_ints_etn_.read("qov_" + std::to_string(ijkl), q_ov_ijkl_[ijkl]);
    }
}

void DLPNOCCSDTQ::load_qab_qno(int ijkl) {
    if (disk_qno_integrals_) {
        qno_ints_etn_.read("qvv_" + std::to_string(ijkl), q_vv_ijkl_[ijkl]);
    }
}

inline Tensor<double, 4> DLPNOCCSDTQ::form_alpha_ijkl(const Tensor<double, 4>& T_ijkl) {
    // Closed-shell spin adaptation of T4; Jiang et al., main-text Eq. (30).
    const auto n = T_ijkl.dim(0);
    Tensor<double, 4> alpha_ijkl("alpha_ijkl", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &alpha_ijkl,  2.0, T_ijkl);
    cg::permute("abcd <- bacd", 1.0, &alpha_ijkl, -1.0, T_ijkl);
    cg::permute("abcd <- cbad", 1.0, &alpha_ijkl, -1.0, T_ijkl);
    cg::permute("abcd <- dbca", 1.0, &alpha_ijkl, -1.0, T_ijkl);
    return alpha_ijkl;
}

inline Tensor<double, 4> DLPNOCCSDTQ::form_beta_ijkl(const Tensor<double, 4>& alpha_ijkl) {
    // Second spin-adapted T4 combination; Jiang et al., main-text Eq. (31).
    const auto n = alpha_ijkl.dim(0);
    Tensor<double, 4> beta_ijkl("beta_ijkl", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &beta_ijkl,  2.0, alpha_ijkl);
    cg::permute("abcd <- acbd", 1.0, &beta_ijkl, -1.0, alpha_ijkl);
    cg::permute("abcd <- adcb", 1.0, &beta_ijkl, -1.0, alpha_ijkl);
    return beta_ijkl;
}

Tensor<double, 4> DLPNOCCSDTQ::quadruples_spin_summation(const Tensor<double, 4> &X) {
    // Compose the alpha and beta tensors of main-text Eqs. (30)--(31), then
    // apply the final pair permutation needed by the closed-shell T4 equations.
    const int n = static_cast<int>(X.dim(0));
    Tensor<double, 4> gamma("gamma_ijkl", n, n, n, n);
    {
        cg::Graph spin_sum_graph("quads_spin_summation");
        {
            cg::CaptureGuard guard(spin_sum_graph);
            auto& alpha = emit_alpha_ijkl(spin_sum_graph, X, "alpha_ijkl");
            auto& beta = spin_sum_graph.scratch<double, 4>("beta_ijkl", n, n, n, n);
            cg::permute("abcd <- abcd", 0.0, &beta,  2.0, alpha);
            cg::permute("abcd <- acbd", 1.0, &beta, -1.0, alpha);
            cg::permute("abcd <- adcb", 1.0, &beta, -1.0, alpha);
            cg::permute("abcd <- abcd", 0.0, &gamma,  2.0, beta);
            cg::permute("abcd <- abdc", 1.0, &gamma, -1.0, beta);
        }
        run_dlpno_graph(spin_sum_graph);
    }
    return gamma;
}

Tensor<double, 4> DLPNOCCSDTQ::quadruples_spin_desummation(const Tensor<double, 4> &X) {
    // Minimum-norm pseudoinverse for the linearly dependent spin-adapted T4
    // manifold: Matthews and Stanton, JCP 142, 064108 (2015), Eq. (28).
    const auto n = X.dim(0);
    Tensor<double, 4> desummed("desummed", n, n, n, n);
    {
        cg::Graph spin_desum_graph("quads_spin_desummation");
        {
            cg::CaptureGuard guard(spin_desum_graph);
            cg::permute("abcd <- abcd", 0.0, &desummed, 35.0 / 480.0, X);

            constexpr std::array<const char*, 6> w1_specs = {
                "abcd <- bacd", "abcd <- cbad", "abcd <- dbca",
                "abcd <- acbd", "abcd <- adcb", "abcd <- abdc"};
            for (const char* spec : w1_specs) {
                cg::permute(cg::PermuteFormatString(spec), 1.0, &desummed, 1.0 / 480.0, X);
            }

            constexpr std::array<const char*, 6> w11_specs = {
                "abcd <- bdac", "abcd <- bcda", "abcd <- cadb",
                "abcd <- cdba", "abcd <- dabc", "abcd <- dcab"};
            for (const char* spec : w11_specs) {
                cg::permute(cg::PermuteFormatString(spec), 1.0, &desummed, 11.0 / 480.0, X);
            }

            constexpr std::array<const char*, 3> w15_specs = {
                "abcd <- badc", "abcd <- cdab", "abcd <- dcba"};
            for (const char* spec : w15_specs) {
                cg::permute(cg::PermuteFormatString(spec), 1.0, &desummed, 15.0 / 480.0, X);
            }
        }
        run_dlpno_graph(spin_desum_graph);
    }
    return desummed;
}

void DLPNOCCSDTQ::add_t4_to_doubles_residual(std::vector<Tensor<double, 2>>& R_iajb,
                                             std::vector<Tensor<double, 2>>& Rn_iajb,
                                             std::vector<std::vector<Tensor<double, 2>>>& R_iajb_buffer) {
    
    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Compute residual from CCSDT
    DLPNOCCSDT::compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer);

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij].zero();
        } // end ij
    } // end thread

    // Loop over unique quadruplets
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        std::vector<int> ijkl_list = {i, j, k, l};

        // number of quadruplet natural orbitals in quadruplet domain
        const int nqno_ijkl = n_qno_[ijkl];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        std::unordered_set<size_t> computed_perms;

        // Loop over all possible quadruplet permutations
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
            const size_t ijkl_idx = quadruplet_key(i, j, k, l, naocc);
            int kl = i_j_to_ij_[k][l];

            if (!computed_perms.count(ijkl_idx)) {
                std::unordered_set<size_t> orbit_keys = {
                    quadruplet_key(i, j, k, l, naocc),
                    quadruplet_key(j, i, k, l, naocc),
                    quadruplet_key(i, j, l, k, naocc),
                    quadruplet_key(j, i, l, k, naocc)};
                for (const size_t orbit_key : orbit_keys) {
                    computed_perms.emplace(orbit_key);
                }

                // T4 contribution to R_kl^{cd}: canonical Eq. (33), local
                // main-text Eq. (93), and SI Eq. (S16), fused in ONE compute graph.
                auto S_ijkl_kl = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[kl]),
                    X_pno_[kl]);
                auto& R_kl_view = R_iajb_buffer[thread][kl];
                const char* t4_src = quadruples_perm_order(i, j, k, l);
                const bool need_perm = (t4_src != quadruple_perm_labels_[0]);
                {
                    cg::Graph t4_r2_graph("ccsdtq_t4_to_r2");
                    {
                        cg::CaptureGuard guard(t4_r2_graph);
                        const Tensor<double, 4>* T_ptr = &T_iajbkcld_[ijkl];
                        if (need_perm) {
                            auto& T_perm = t4_r2_graph.scratch<double, 4>(
                                "T_ijkl_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + t4_src), &T_perm, T_iajbkcld_[ijkl]);
                            T_ptr = &T_perm;
                        }
                        auto& alpha = emit_alpha_ijkl(t4_r2_graph, *T_ptr, "alpha_ijkl");
                        auto& beta = t4_r2_graph.scratch<double, 4>("beta_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        cg::permute("abcd <- abcd", 0.0, &beta,  2.0, alpha);
                        cg::permute("abcd <- acbd", 1.0, &beta, -1.0, alpha);
                        cg::permute("abcd <- adcb", 1.0, &beta, -1.0, alpha);

                        auto& K_iajb = t4_r2_graph.scratch<double, 2>("K_iajb", nqno_ijkl, nqno_ijkl);
                        auto& R_qno = t4_r2_graph.scratch<double, 2>("R_qno", nqno_ijkl, nqno_ijkl);
                        auto& R_half = t4_r2_graph.scratch<double, 2>("R_half", n_pno_[kl], nqno_ijkl);
                        cg::einsum("ab <- Qa ; Qb", &K_iajb, q_iv_list_[ijkl][i_idx], q_iv_list_[ijkl][j_idx]);
                        cg::einsum("cd <- abcd ; ab", 0.0, &R_qno,
                                   0.25 * static_cast<double>(orbit_keys.size()), beta, K_iajb);
                        cg::einsum("pd <- cp ; cd", &R_half, S_ijkl_kl, R_qno);
                        cg::einsum("pq <- pd ; dq", 1.0, &R_kl_view, 1.0, R_half, S_ijkl_kl);
                    }
                    run_dlpno_graph(t4_r2_graph);
                }
            }
        }
    }

    // Flush buffers
#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        int ji = ij_to_ji_[ij];
        for (int thread = 0; thread < nthread_; ++thread) {
            linear_algebra::axpy(1.0, R_iajb_buffer[thread][ij], &R_iajb[ij]);
            cg::permute("ab <- ba", 1.0, &R_iajb[ij], 1.0, R_iajb_buffer[thread][ji]);
        } // end thread
    } // end ij
}

void DLPNOCCSDTQ::add_t4_to_triples_residual(std::vector<Tensor<double, 3>>& R_iajbkc) {

    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Compute residual from CCSDT
    DLPNOCCSDT::compute_R_iajbkc(R_iajbkc);
    prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();

        // Read integrals when disk-backed storage is enabled.
        if (disk_ints_) {
            load_qia_tno(ijk);
            load_qab_tno(ijk);
        }

        // => STEP 0: T1-dress DF integrals and build F_ld, K_menj, K_ledb in one graph <= //
        const std::array<int, 3> ijk_idx = {i, j, k};
        const std::array<const Tensor<double, 2>*, 3> q_io_src = {&q_io_[ijk], &q_jo_[ijk], &q_ko_[ijk]};
        std::array<Tensor<double, 1>, 3> T_o_list;
        std::array<Tensor<double, 2>, 3> q_io_t1_list;
        for (int idx = 0; idx < 3; ++idx) {
            auto o_ijk = std::find(lmotriplet_to_lmos_[ijk].begin(), lmotriplet_to_lmos_[ijk].end(), ijk_idx[idx]) -
                         lmotriplet_to_lmos_[ijk].begin();
            T_o_list[idx] = Tensor<double, 1>("T_o", ntno_ijk);
            ::memcpy(T_o_list[idx].data(), &(T_n_ijk_[ijk])(o_ijk, 0), ntno_ijk * sizeof(double));
            q_io_t1_list[idx] = *q_io_src[idx];
        }

        Tensor<double, 3> q_vv_t1 = q_vv_[ijk];
        Tensor<double, 2> F_ld = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, lmotriplet_to_lmos_[ijk], lmotriplet_to_paos_[ijk]),
            X_tno_[ijk], "F_ld");
        std::array<Tensor<double, 3>, 3> K_menj_list;
        for (int idx = 0; idx < 3; ++idx) {
            K_menj_list[idx] = Tensor<double, 3>("K_menj", nlmo_ijk, nlmo_ijk, ntno_ijk);
        }
        Tensor<double, 4> K_ledb("K_ledb", nlmo_ijk, ntno_ijk, ntno_ijk, ntno_ijk);

        {
            cg::Graph prep_graph("ccsdtq_t4_to_r3_prep");
            {
                cg::CaptureGuard guard(prep_graph);
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1_list[idx], 1.0, q_ov_[ijk], T_o_list[idx]);
                }
                cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov_[ijk], T_n_ijk_[ijk]);

                auto& gamma_Q = prep_graph.scratch<double, 1>("gamma_Q", naux_ijk);
                cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, 2.0, q_ov_[ijk], gamma_Q);
                auto& F_ld_K_temp = prep_graph.scratch<double, 3>("F_ld_K_temp", naux_ijk, nlmo_ijk, nlmo_ijk);
                cg::einsum("Qlm <- Qle ; me", &F_ld_K_temp, q_ov_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K_temp, q_ov_[ijk]);

                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("mne <- Qme ; Qn", &K_menj_list[idx], q_ov_[ijk], q_io_t1_list[idx]);
                }
                cg::einsum("ledb <- Qle ; Qdb", &K_ledb, q_ov_[ijk], q_vv_t1);
            }
            run_dlpno_graph(prep_graph);
        }

        // Accumulate all three short permutations directly into R_iajbkc[ijk].
        // Cache canonical T_q_tno projections per unique quadruplet domain q so
        // overlapping (m, n, perm_idx) lookups never repeat matmul_4d.
        const std::array<std::tuple<int, int, int>, 3> short_perms_idx = {
            std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};
        constexpr std::array<const char*, 3> short_target_labels = {"abc", "bac", "cba"};
        TensorView<double, 3> R_ijk_view(R_iajbkc[ijk].data(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});

        std::unordered_map<int, Tensor<double, 4>> T_q_tno_cache;
        auto get_t4_in_tno = [&](int q_idx) -> const Tensor<double, 4>& {
            auto it = T_q_tno_cache.find(q_idx);
            if (it == T_q_tno_cache.end()) {
                auto S_ijk_q = tensor_overlap(
                    X_tno_[ijk],
                    subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmoquadruplet_to_paos_[q_idx]),
                    X_qno_[q_idx]);
                it = T_q_tno_cache.emplace(
                    q_idx, matmul_4d(T_iajbkcld_[q_idx], S_ijk_q, n_qno_[q_idx], ntno_ijk)).first;
            }
            return it->second;
        };

        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
            const int m = lmotriplet_to_lmos_[ijk][m_ijk];
            const int mijk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, i, j, k, naocc));

            if (mijk != -1) {
                const Tensor<double, 4>& T_mijk_tno = get_t4_in_tno(mijk);
                TensorView<double, 1> F_me = F_ld(m_ijk, All);
                TensorView<double, 3> K_edb = K_ledb(m_ijk, All, All, All);

                cg::Graph t4_r3_fock_ovvv("ccsdtq_t4_to_r3_fock_ovvv");
                {
                    cg::CaptureGuard guard(t4_r3_fock_ovvv);
                    for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                        const auto& [i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                        const char* r_lbl = short_target_labels[perm_idx];
                        const char* ord = quadruples_perm_order(m, ijk_idx[i_idx], ijk_idx[j_idx], ijk_idx[k_idx]);
                        const Tensor<double, 4>* T_ptr = &T_mijk_tno;
                        if (ord != quadruple_perm_labels_[0]) {
                            auto& T_perm = t4_r3_fock_ovvv.scratch<double, 4>(
                                "T_mijk_" + std::to_string(perm_idx), ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord), &T_perm, T_mijk_tno);
                            T_ptr = &T_perm;
                        }
                        auto& alpha_mijk = emit_alpha_ijkl(t4_r3_fock_ovvv, *T_ptr, "alpha_mijk_" + std::to_string(perm_idx));
                        // F_me (Eq. (94), SI Eq. (S17)) and (ae|mf) (Eq. (95), SI Eq. (S18)).
                        cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                                   1.0, &R_ijk_view, 1.0 / 3.0, alpha_mijk, F_me);
                        cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- fea ; febc"),
                                   1.0, &R_ijk_view, 1.0, K_edb, alpha_mijk);
                    }
                }
                run_dlpno_graph(t4_r3_fock_ovvv);
            }

            struct OoovEntry {
                int perm_idx;
                int mnjk;
                const char* ord;
            };
            std::vector<OoovEntry> ooov_entries;
            std::vector<TensorView<double, 1>> K_meni_views;
            for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                const auto& [i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                const int p_j = ijk_idx[j_idx];
                const int p_k = ijk_idx[k_idx];
                for (int n_ijk = 0; n_ijk < nlmo_ijk; ++n_ijk) {
                    const int n = lmotriplet_to_lmos_[ijk][n_ijk];
                    const int mnjk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, p_j, p_k, naocc));
                    if (mnjk == -1) continue;
                    (void)get_t4_in_tno(mnjk);
                    ooov_entries.push_back({perm_idx, mnjk, quadruples_perm_order(m, n, p_j, p_k)});
                    K_meni_views.push_back(K_menj_list[i_idx](m_ijk, n_ijk, All));
                }
            }
            if (!ooov_entries.empty()) {
                cg::Graph t4_r3_ooov("ccsdtq_t4_to_r3_ooov");
                {
                    cg::CaptureGuard guard(t4_r3_ooov);
                    for (size_t e = 0; e < ooov_entries.size(); ++e) {
                        const auto& ent = ooov_entries[e];
                        const char* r_lbl = short_target_labels[ent.perm_idx];
                        const Tensor<double, 4>& T_base = T_q_tno_cache.at(ent.mnjk);
                        const Tensor<double, 4>* T_ptr = &T_base;
                        if (ent.ord != quadruple_perm_labels_[0]) {
                            auto& T_perm = t4_r3_ooov.scratch<double, 4>(
                                "T_mnjk_" + std::to_string(e), ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ent.ord), &T_perm, T_base);
                            T_ptr = &T_perm;
                        }
                        auto& alpha_mnjk = emit_alpha_ijkl(t4_r3_ooov, *T_ptr, "alpha_mnjk_" + std::to_string(e));
                        // (me|ni) contribution: canonical Eq. (35), local Eq. (96), SI Eq. (S19).
                        cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                                   1.0, &R_ijk_view, -1.0, alpha_mnjk, K_meni_views[e]);
                    }
                }
                run_dlpno_graph(t4_r3_ooov);
            }
        }

        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }
    }
}

// Pair-domain delta L/M of main-text Eqs. (98)--(102) and SI Eqs. (S13),(S15).
std::pair<std::vector<Tensor<double, 4>>, std::vector<Tensor<double, 4>>>
DLPNOCCSDTQ::compute_delta_L_M() {
    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);

    std::vector<Tensor<double, 4>> delta_L_ijk_abm_list(n_lmo_pairs);
    std::vector<Tensor<double, 4>> delta_M_ejk_abc_list(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = lmopair_to_ribfs_[ij].size();
        const int npno_ij = n_pno_[ij];

        delta_L_ijk_abm_list[ij] = Tensor<double, 4>(
            "delta_L_ijk_abm", nlmo_ij, nlmo_ij, npno_ij, npno_ij);
        delta_L_ijk_abm_list[ij].zero();
        delta_M_ejk_abc_list[ij] = Tensor<double, 4>(
            "delta_M_ejk_abc", npno_ij, npno_ij, npno_ij, npno_ij);
        delta_M_ejk_abc_list[ij].zero();

        // Pack B_Q^{me} as Q x (m,e), the right operand of every streamed
        // integral GEMM.  For fixed n, B_all^T B_n produces all
        // g_m^{ef}=(me|nf) slices in nlmo*npno^2 storage; both delta L and
        // delta M consume that slice before the next n is built.
        Tensor<double, 3> q_qme_buf;
        const auto& q_qme = QIA_PNO(ij, q_qme_buf);

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];

            // Pre-collect active x_ij and overlap views so the entire g_mef build, 4-index S-projections,
            // spin-adaptation, and delta L / delta M contractions run in ONE compute graph per n_ij!
            struct ActiveX {
                int x_ij;
                int nijx;
                const char* ord;
            };
            std::vector<ActiveX> active_xs;
            std::vector<Tensor<double, 2>> S_mats;
            std::vector<TensorView<double, 3>> delta_L_views;
            for (int x_ij = 0; x_ij < nlmo_ij; ++x_ij) {
                const int x = lmopair_to_lmos_[ij][x_ij];
                const int nijx = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(n, i, j, x, naocc));
                if (nijx == -1) continue;
                S_mats.push_back(tensor_overlap(
                    X_pno_[ij],
                    subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmoquadruplet_to_paos_[nijx]),
                    X_qno_[nijx]));
                delta_L_views.push_back(delta_L_ijk_abm_list[ij](x_ij, All, All, All));
                active_xs.push_back({x_ij, nijx, quadruples_perm_order(n, i, j, x)});
            }
            if (active_xs.empty()) continue;

            TensorView<double, 2> q_n = q_qme(All, n_ij, All);
            Tensor<double, 3> g_mef("(me|nf)", nlmo_ij, npno_ij, npno_ij);
            std::vector<TensorView<double, 2>> g_ef_views;
            g_ef_views.reserve(active_xs.size());
            for (const auto& ax : active_xs) {
                g_ef_views.push_back(g_mef(ax.x_ij, All, All));
            }

            {
                cg::Graph g_mef_graph("ccsdtq_delta_l_m_g_mef");
                {
                    cg::CaptureGuard guard(g_mef_graph);
                    cg::einsum("mef <- Qme ; Qf", &g_mef, q_qme, q_n);
                }
                run_dlpno_graph(g_mef_graph);
            }

            // Fused single pass over x_ij = 0..nlmo_ij-1: quadruplet (n, i, j, x) is the exact
            // same quadruplet as (n, x, i, j) with virtual permutation alpha_{nxij}(f,e,a,b) = alpha_{nijx}(f,a,b,e),
            // cutting 4-index projections, alpha_ijkl, and S_pao_ projections in half!
            {
                cg::Graph dlm_graph("ccsdtq_delta_l_m");
                {
                    cg::CaptureGuard guard(dlm_graph);
                    for (size_t idx = 0; idx < active_xs.size(); ++idx) {
                        const auto& ax = active_xs[idx];
                        const std::string tag = "dlm_" + std::to_string(idx);
                        auto& T_proj = emit_project_4d(
                            dlm_graph, T_iajbkcld_[ax.nijx], S_mats[idx], n_qno_[ax.nijx], npno_ij, tag);
                        const Tensor<double, 4>* T_ptr = &T_proj;
                        if (ax.ord != quadruple_perm_labels_[0]) {
                            auto& T_perm = dlm_graph.scratch<double, 4>(
                                tag + "_perm", npno_ij, npno_ij, npno_ij, npno_ij);
                            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ax.ord), &T_perm, T_proj);
                            T_ptr = &T_perm;
                        }
                        auto& alpha_nijx = emit_alpha_ijkl(dlm_graph, *T_ptr, tag + "_alpha");

                        // delta L_ijx^{abm} += 0.5 (me|nf) alpha_nijx^{fabe}.
                        cg::einsum("mab <- mef ; fabe", 1.0, &delta_L_views[idx], 0.5, g_mef, alpha_nijx);

                        // delta M_eij^{abc} += -0.5 (xe|nf) alpha_nxij^{fabc} = -0.5 (xe|nf) alpha_nijx^{fbca}.
                        cg::einsum("eabc <- ef ; fbca", 1.0, &delta_M_ejk_abc_list[ij], -0.5, g_ef_views[idx], alpha_nijx);
                    }
                }
                run_dlpno_graph(dlm_graph);
            }
        }
    }

    return {std::move(delta_L_ijk_abm_list),
            std::move(delta_M_ejk_abc_list)};
}

// Z_mij^{abc} = 2 T_mij^{abc} - T_mij^{bac} - T_mij^{cba}.
static Tensor<double, 4> form_Z_mij(const TensorView<double, 4>& T_mij) {
    const int nlmo_ijkl = T_mij.dim(0), nqno_ijkl = T_mij.dim(1);
    Tensor<double, 4> Z_mij("Z_mij", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
    cg::permute("mabc <- mabc", 0.0, &Z_mij,  2.0, T_mij);
    cg::permute("mabc <- mbac", 1.0, &Z_mij, -1.0, T_mij);
    cg::permute("mabc <- mcba", 1.0, &Z_mij, -1.0, T_mij);
    return Z_mij;
}

// Substitute axis labels ('a','b','c','d') in a 4-char permutation string with dst[0..3].
static std::string remap_perm4(const char* ord, const char* dst) {
    std::string out(4, ' ');
    for (int p = 0; p < 4; ++p) out[p] = dst[ord[p] - 'a'];
    return out;
}

void DLPNOCCSDTQ::compute_quadruples_residual(std::vector<Tensor<double, 4>>& R_iajbkcld) {

    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);
    prime_tensor_liveness_tokens(T_iajbkc_);
    prime_tensor_liveness_tokens(q_ov_ijkl_);
    prime_tensor_liveness_tokens(q_vv_ijkl_);
    prime_tensor_liveness_tokens(T_m_ijkl_);

    // Form the pair-domain L/M corrections together so both consume the same
    // streamed (me|nf) slices, SI Eqs. (S13) and (S15).
    std::vector<Tensor<double, 4>> delta_L_ijk_abm_list;
    std::vector<Tensor<double, 4>> delta_M_ejk_abc_list;
    std::tie(delta_L_ijk_abm_list, delta_M_ejk_abc_list) =
        compute_delta_L_M();
    prime_tensor_liveness_tokens(delta_L_ijk_abm_list);
    prime_tensor_liveness_tokens(delta_M_ejk_abc_list);

    // Deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)):
    // recording sparse (mn_key, mnkl, perm_code, g_val) terms lets each pair
    // project its needed T_mnkl into XPNO(kl) ONCE and free it immediately.
    struct XpnoLadderTerm {
        int mn_key;
        int mnkl;
        uint8_t perm_code;
        double g_val;
    };
    struct XpnoLadderTask {
        int target_ijkl;
        int ij_idx;
        std::vector<XpnoLadderTerm> terms;
    };
    std::vector<std::vector<XpnoLadderTask>> xpno_tasks(n_lmo_pairs);
    std::vector<std::mutex> xpno_task_locks(n_lmo_pairs);

// Loop over unique quadruplets
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 4> ijkl_list = {i, j, k, l};
        constexpr int FOUR = 4;

        const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
        const int naux_ijkl = lmoquadruplet_to_ribfs_[ijkl].size();
        const int nqno_ijkl = n_qno_[ijkl];

        // Bookkeeping for permutations of ijk (ijkl choose ijk)
        std::unordered_map<size_t, size_t> ijk_to_ijkl_perm_idx;
        for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
            const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
            const size_t ijk_idx = triplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], naocc);
            ijk_to_ijkl_perm_idx[ijk_idx] = perm_idx;
        }

        // Complementary occupied triples: omitting i, j, k, or l, respectively.
        std::array<std::tuple<int, int, int>, 4> complementary_triplets = {std::make_tuple(j, k, l),
            std::make_tuple(i, k, l), std::make_tuple(j, i, l), std::make_tuple(j, k, i)};

        // Read in expensive integrals
        load_qia_qno(ijkl);
        const Tensor<double, 3>& q_ov = q_ov_ijkl_[ijkl];
        load_qab_qno(ijkl);
        const Tensor<double, 3>& q_vv = q_vv_ijkl_[ijkl];

        // Pre-populate bare values before T1-dressing + Fock build
        std::array<Tensor<double, 1>, 4> T_i_list;
        std::array<Tensor<double, 2>, 4> q_io_t1_list;
        std::array<Tensor<double, 2>, 4> q_iv_t1_list;
        std::array<Tensor<double, 1>, 4> F_mi_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int o = ijkl_list[i_idx];
            int o_ijkl = std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), o) -
                         lmoquadruplet_to_lmos_[ijkl].begin();
            T_i_list[i_idx] = Tensor<double, 1>("T_i", nqno_ijkl);
            ::memcpy(T_i_list[i_idx].data(), &(T_m_ijkl_[ijkl])(o_ijkl, 0), nqno_ijkl * sizeof(double));
            q_io_t1_list[i_idx] = q_io_list_[ijkl][i_idx];
            q_iv_t1_list[i_idx] = q_iv_list_[ijkl][i_idx];

            F_mi_list[i_idx] = Tensor<double, 1>("F_mi", nlmo_ijkl);
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                F_mi_list[i_idx](m_ijkl) = F_lmo_(lmoquadruplet_to_lmos_[ijkl][m_ijkl], o);
            }
        }

        Tensor<double, 3> q_vv_t1 = q_vv;
        Tensor<double, 2> F_me = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, lmoquadruplet_to_lmos_[ijkl], lmoquadruplet_to_paos_[ijkl]),
            X_qno_[ijkl], "F_me");
        Tensor<double, 2> F_ae("F_ae", nqno_ijkl, nqno_ijkl);
        F_ae.zero();
        for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
            F_ae(a_ijkl, a_ijkl) = e_qno_[ijkl](a_ijkl);
        }

        // Capture DF T1-dressing and dressed Fock build in one ComputeGraph (no q_vo or temp2 permutes).
        {
            cg::Graph fock_graph("ccsdtq_qno_t1_dressing_and_fock");
            {
                cg::CaptureGuard guard(fock_graph);
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    cg::einsum("Qm <- Qma ; a", 1.0, &q_io_t1_list[i_idx], 1.0, q_ov, T_i_list[i_idx]);
                    cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1_list[i_idx], -1.0, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl]);
                    cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1_list[i_idx],  1.0, q_vv, T_i_list[i_idx]);
                    auto& q_iv_t1_temp = fock_graph.scratch<double, 2>("q_iv_t1_temp_" + std::to_string(i_idx), naux_ijkl, nlmo_ijkl);
                    cg::einsum("Qm <- Qmb ; b", &q_iv_t1_temp, q_ov, T_i_list[i_idx]);
                    cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1_list[i_idx], -1.0, q_iv_t1_temp, T_m_ijkl_[ijkl]);
                }
                cg::einsum("Qab <- Qma ; mb", 1.0, &q_vv_t1, -1.0, q_ov, T_m_ijkl_[ijkl]);

                auto& gamma_Q = fock_graph.scratch<double, 1>("gamma_Q", naux_ijkl);
                cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov, T_m_ijkl_[ijkl]);

                // F_me
                cg::einsum("me <- Qme ; Q", 1.0, &F_me, 2.0, q_ov, gamma_Q);
                auto& F_me_K_temp = fock_graph.scratch<double, 3>("F_me_K_temp", naux_ijkl, nlmo_ijkl, nlmo_ijkl);
                cg::einsum("Qmn <- Qmf ; nf", &F_me_K_temp, q_ov, T_m_ijkl_[ijkl]);
                cg::einsum("me <- Qmn ; Qne", 1.0, &F_me, -1.0, F_me_K_temp, q_ov);

                // F_mi
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    cg::einsum("m <- Qm ; Q", 1.0, &F_mi_list[i_idx], 2.0, q_io_list_[ijkl][i_idx], gamma_Q);
                    auto& F_mi_K_temp = fock_graph.scratch<double, 2>("F_mi_K_temp_" + std::to_string(i_idx), naux_ijkl, nqno_ijkl);
                    cg::einsum("Qf <- Qn ; nf", &F_mi_K_temp, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl]);
                    cg::einsum("m <- Qmf ; Qf", 1.0, &F_mi_list[i_idx], -1.0, q_ov, F_mi_K_temp);
                    cg::einsum("m <- me ; e", 1.0, &F_mi_list[i_idx], 1.0, F_me, T_i_list[i_idx]);
                }

                // F_ae
                cg::einsum("ae <- Qae ; Q", 1.0, &F_ae, 2.0, q_vv, gamma_Q);
                auto& F_ae_K_temp = fock_graph.scratch<double, 3>("F_ae_K_temp", naux_ijkl, nqno_ijkl, nlmo_ijkl);
                cg::einsum("Qan <- Qaf ; nf", &F_ae_K_temp, q_vv, T_m_ijkl_[ijkl]);
                cg::einsum("ae <- Qan ; Qne", 1.0, &F_ae, -1.0, F_ae_K_temp, q_ov);
                cg::einsum("ae <- ma ; me", 1.0, &F_ae, -1.0, T_m_ijkl_[ijkl], F_me);
            }
            run_dlpno_graph(fock_graph);
        }

        // Amplitude intermediates
        std::array<Tensor<double, 2>, 16> T_ij_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int i = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < FOUR; ++j_idx) {
                int j = ijkl_list[j_idx];
                int ij = i_j_to_ij_[i][j];

                auto S_ijkl_ij = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]),
                    X_pno_[ij]);
                T_ij_list[i_idx * FOUR + j_idx] = tensor_project(S_ijkl_ij, T_iajb_[ij], false, "T_ij");

                if (i_idx != j_idx) {
                    T_ij_list[j_idx * FOUR + i_idx] = Tensor<double, 2>("T_ji", nqno_ijkl, nqno_ijkl);
                    cg::permute("ba <- ab", &T_ij_list[j_idx * FOUR + i_idx], T_ij_list[i_idx * FOUR + j_idx]);
                }
            }
        }

        std::array<Tensor<double, 3>, 4> T_mi_list;
        std::array<Tensor<double, 3>, 4> U_mi_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int i = ijkl_list[i_idx];
            T_mi_list[i_idx] = Tensor<double, 3>("T_mi", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            U_mi_list[i_idx] = Tensor<double, 3>("U_mi", nlmo_ijkl, nqno_ijkl, nqno_ijkl);

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                int mi = i_j_to_ij_[m][i];
                auto S_ijkl_mi = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mi]),
                    X_pno_[mi]);
                auto T_mi = tensor_project(S_ijkl_mi, T_iajb_[mi]);
                auto U_mi = tensor_project(S_ijkl_mi, Tt_iajb_[mi]);
                ::memcpy(&T_mi_list[i_idx](m_ijkl, 0, 0), T_mi.data(), nqno_ijkl * nqno_ijkl * sizeof(double));
                ::memcpy(&U_mi_list[i_idx](m_ijkl, 0, 0), U_mi.data(), nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }

        Tensor<double, 4> T_mn("T_mn", nlmo_ijkl, nlmo_ijkl, nqno_ijkl, nqno_ijkl);
        T_mn.zero();
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
            for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                int mn = i_j_to_ij_[m][n];
                if (mn == -1) continue;

                auto S_ijkl_mn = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mn]),
                    X_pno_[mn]);
                auto T_mn_ijkl = tensor_project(S_ijkl_mn, T_iajb_[mn]);
                ::memcpy(&T_mn(m_ijkl, n_ijkl, 0, 0), T_mn_ijkl.data(), nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }

        std::array<Tensor<double, 5>, 4> T_mni_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int i = ijkl_list[i_idx];
            T_mni_list[i_idx] = Tensor<double, 5>("T_mni", nlmo_ijkl, nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            T_mni_list[i_idx].zero();

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                    const int mni = domain_index(i_j_k_to_ijk_, triplet_key(m, n, i, naocc));
                    if (mni == -1) continue;

                    auto S_ijkl_mni = tensor_overlap(
                        X_qno_[ijkl],
                        subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[mni]),
                        X_tno_[mni]);
                    auto T_mni = matmul_3d_permuted(T_iajbkc_[mni], S_ijkl_mni, n_tno_[mni], n_qno_[ijkl], m, n, i);
                    ::memcpy(&T_mni_list[i_idx](m_ijkl, n_ijkl, 0, 0, 0), T_mni.data(),
                             nqno_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));
                }
            }
        }

        std::array<int, 4> occupied_domain_positions;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            occupied_domain_positions[i_idx] =
                std::find(lmoquadruplet_to_lmos_[ijkl].begin(),
                          lmoquadruplet_to_lmos_[ijkl].end(), ijkl_list[i_idx]) -
                lmoquadruplet_to_lmos_[ijkl].begin();
        }
        // Quadruples amplitude intermediates
        // (i -> jkl), (j -> ikl), (k -> ijl), (l -> ijk)
        std::array<Tensor<double, 5>, 4> T_nijk_complement_unsorted;
        for (int idx = 0; idx < FOUR; ++idx) {
            auto &[i, j, k] = complementary_triplets[idx];
            T_nijk_complement_unsorted[idx] = Tensor<double, 5>("T_nijk_unsorted", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            T_nijk_complement_unsorted[idx].zero();

            for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                const int nijk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(n, i, j, k, naocc));
                if (nijk == -1) continue;

                auto S_ijkl_nijk = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[nijk]),
                    X_qno_[nijk]);
                Tensor<double, 4> T_nijk_unsorted = matmul_4d(T_iajbkcld_[nijk], S_ijkl_nijk, n_qno_[nijk], n_qno_[ijkl]);
                ::memcpy(&T_nijk_complement_unsorted[idx](n_ijkl, 0, 0, 0, 0), T_nijk_unsorted.data(),
                         nqno_ijkl * nqno_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }

        // => Form single canonical orientation for each four-index integral class <= //
        std::array<Tensor<double, 3>, 4> g_menj_list; // (m, e, n) = (me|nj)
        std::array<Tensor<double, 3>, 4> L_menj_list; // (m, e, n) = 2(me|nj) - (ne|mj)
        std::array<Tensor<double, 3>, 4> g_meai_list; // (m, e, a) = (me|ai)
        std::array<Tensor<double, 3>, 4> g_miae_list; // (m, e, a) = (mi|ae)
        for (int idx = 0; idx < FOUR; ++idx) {
            g_menj_list[idx] = Tensor<double, 3>("(me|nj)", nlmo_ijkl, nqno_ijkl, nlmo_ijkl);
            L_menj_list[idx] = Tensor<double, 3>("L_menj",  nlmo_ijkl, nqno_ijkl, nlmo_ijkl);
            g_meai_list[idx] = Tensor<double, 3>("(me|ai)", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            g_miae_list[idx] = Tensor<double, 3>("(mi|ae)", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
        }
        Tensor<double, 4> g_menf("(me|nf)", nlmo_ijkl, nqno_ijkl, nlmo_ijkl, nqno_ijkl);
        Tensor<double, 4> L_menf("L_menf",  nlmo_ijkl, nqno_ijkl, nlmo_ijkl, nqno_ijkl);
        Tensor<double, 4> g_mfae("(mf|ae)", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        Tensor<double, 4> L_mfae("L_mfae",  nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

        // Build four-index integrals and F~/E/F/G/H intermediates in ONE optimized Einsums 2.0 Compute Graph.
        Tensor<double, 2> F_ae_tilde = F_ae;
        std::array<Tensor<double, 1>, 4> F_mi_tilde_list = F_mi_list;
        std::array<Tensor<double, 3>, 4> E_eima_list;
        std::array<Tensor<double, 3>, 4> F_iema_list;
        std::array<Tensor<double, 2>, 16> G_ijmn_list;
        Tensor<double, 4> H_efab("H_efab", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        for (int idx = 0; idx < FOUR; ++idx) {
            E_eima_list[idx] = Tensor<double, 3>("E_eima", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            F_iema_list[idx] = Tensor<double, 3>("F_iema", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
        }
        for (int idx = 0; idx < 16; ++idx) {
            G_ijmn_list[idx] = Tensor<double, 2>("G_ijmn", nlmo_ijkl, nlmo_ijkl);
        }

        {
            cg::Graph int_graph("ccsdtq_qno_4index_and_efgh");
            {
                cg::CaptureGuard guard(int_graph);
                for (int idx = 0; idx < FOUR; ++idx) {
                    cg::einsum("men <- Qme ; Qn", &g_menj_list[idx], q_ov, q_io_t1_list[idx]);
                    cg::permute("men <- men", 0.0, &L_menj_list[idx],  2.0, g_menj_list[idx]);
                    cg::permute("men <- nem", 1.0, &L_menj_list[idx], -1.0, g_menj_list[idx]);
                    cg::einsum("mea <- Qme ; Qa", &g_meai_list[idx], q_ov, q_iv_t1_list[idx]);
                    cg::einsum("mea <- Qm ; Qea", &g_miae_list[idx], q_io_t1_list[idx], q_vv_t1);
                }
                cg::einsum("menf <- Qme ; Qnf", &g_menf, q_ov, q_ov);
                cg::permute("menf <- menf", 0.0, &L_menf,  2.0, g_menf);
                cg::permute("menf <- mfne", 1.0, &L_menf, -1.0, g_menf);
                cg::einsum("mfea <- Qmf ; Qea", &g_mfae, q_ov, q_vv_t1);
                cg::permute("mfea <- mfea", 0.0, &L_mfae,  2.0, g_mfae);
                cg::permute("mfea <- mefa", 1.0, &L_mfae, -1.0, g_mfae);

                // Tilde F_ae: canonical Eq. (39), local SI Eq. (S3).
                cg::einsum("ae <- nmfa ; nfme", 1.0, &F_ae_tilde, -1.0, T_mn, L_menf);

                // Tilde F_mi (Eq. (40), SI Eq. (S4)), E_ei^{ma} (Eq. (41), SI Eq. (S5)),
                // and F_ie^{ma} (Eq. (42), SI Eq. (S6)).
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    cg::einsum("m <- menf ; nfe", 1.0, &F_mi_tilde_list[i_idx], 1.0, L_menf, T_mi_list[i_idx]);

                    cg::permute("mea <- mea", 0.0, &E_eima_list[i_idx],  2.0, g_meai_list[i_idx]);
                    cg::permute("mea <- mea", 1.0, &E_eima_list[i_idx], -1.0, g_miae_list[i_idx]);
                    cg::einsum("mea <- menf ; nfa", 1.0, &E_eima_list[i_idx], 1.0, L_menf, U_mi_list[i_idx]);

                    cg::permute("mea <- mea", 0.0, &F_iema_list[i_idx],  1.0, g_miae_list[i_idx]);
                    cg::einsum("mea <- mfne ; naf", 1.0, &F_iema_list[i_idx], -1.0, g_menf, T_mi_list[i_idx]);
                }

                // G_ij^{mn}: canonical Eq. (43), local SI Eq. (S7).
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                        auto& G_ijmn = G_ijmn_list[i_idx * FOUR + j_idx];
                        cg::einsum("mn <- Qm ; Qn", &G_ijmn, q_io_t1_list[i_idx], q_io_t1_list[j_idx]);
                        cg::einsum("mn <- menf ; ef", 1.0, &G_ijmn, 1.0, g_menf, T_ij_list[i_idx * FOUR + j_idx]);
                    }
                }

                // H_ef^{ab}: canonical Eq. (44), local SI Eq. (S8).
                cg::einsum("efab <- Qea ; Qfb", &H_efab, q_vv_t1, q_vv_t1);
                cg::einsum("efab <- menf ; mnab", 1.0, &H_efab, 1.0, g_menf, T_mn);
            }
            run_dlpno_graph(int_graph);
        }

        // Pre-build read-only TensorViews into T_mni_list for B, I, J, K, L, and R4 graphs.
        std::vector<TensorView<double, 4>> T_mij_views;
        T_mij_views.reserve(16);
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                T_mij_views.push_back(T_mni_list[j_idx](All, occupied_domain_positions[i_idx], All, All, All));
            }
        }
        auto get_T_mij_view = [&](int i_idx, int j_idx) -> const TensorView<double, 4>& {
            return T_mij_views[i_idx * FOUR + j_idx];
        };

        // A_ej^{ab} (canonical Eq. (37), local SI Eq. (S1)) and B_ij^{am} (canonical Eq. (38), local SI Eq. (S2))
        // built together in ONE compute graph.
        std::array<Tensor<double, 3>, 4> A_ejab_list;
        std::array<Tensor<double, 2>, 16> B_ijam_list;
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            A_ejab_list[j_idx] = Tensor<double, 3>("A_ejab", nqno_ijkl, nqno_ijkl, nqno_ijkl);
        }
        for (int idx = 0; idx < 16; ++idx) {
            B_ijam_list[idx] = Tensor<double, 2>("B_ijam", nlmo_ijkl, nqno_ijkl);
        }
        {
            struct ANmSlice {
                int j_idx;
                int g_vidx;
                int t_vidx;
            };
            std::vector<TensorView<double, 2>> g_nm_views;
            std::vector<TensorView<double, 3>> T_nmj_views;
            std::vector<ANmSlice> a_nm_slices;
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                const int j = ijkl_list[j_idx];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    const int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                        if (domain_index(i_j_k_to_ijk_, triplet_key(n, m, j, naocc)) == -1) continue;
                        const int g_vidx = static_cast<int>(g_nm_views.size());
                        const int t_vidx = static_cast<int>(T_nmj_views.size());
                        g_nm_views.push_back(g_menf(n_ijkl, All, m_ijkl, All));
                        T_nmj_views.push_back(T_mni_list[j_idx](n_ijkl, m_ijkl, All, All, All));
                        a_nm_slices.push_back({j_idx, g_vidx, t_vidx});
                    }
                }
            }

            cg::Graph ab_graph("ccsdtq_qno_ab_intermediates");
            {
                cg::CaptureGuard guard(ab_graph);
                // A_ej^{ab}: canonical Eq. (37), local SI Eq. (S1); dimensions 4 * (e, a, b).
                for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                    const std::string tag = std::to_string(j_idx);
                    cg::einsum("eab <- Qea ; Qb", &A_ejab_list[j_idx], q_vv_t1, q_iv_t1_list[j_idx]);
                    cg::einsum("eab <- men ; mnab", 1.0, &A_ejab_list[j_idx], 1.0, g_menj_list[j_idx], T_mn);
                    cg::einsum("eab <- mfea ; mfb", 1.0, &A_ejab_list[j_idx], 0.5, L_mfae, U_mi_list[j_idx]);

                    auto& A_exchange = ab_graph.scratch<double, 3>("A_exchange_" + tag, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::einsum("eab <- mefa ; mbf", &A_exchange, g_mfae, T_mi_list[j_idx]);
                    cg::permute("eab <- eab", 1.0, &A_ejab_list[j_idx], -0.5, A_exchange);
                    cg::permute("eab <- eba", 1.0, &A_ejab_list[j_idx], -1.0, A_exchange);

                    cg::einsum("eab <- me ; mab", 1.0, &A_ejab_list[j_idx], -1.0, F_me, T_mi_list[j_idx]);
                }
                for (size_t s = 0; s < a_nm_slices.size(); ++s) {
                    const auto& sl = a_nm_slices[s];
                    auto& Z_nmj = ab_graph.scratch<double, 3>("Z_nmj_" + std::to_string(s), nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("abc <- abc", 0.0, &Z_nmj,  2.0, T_nmj_views[sl.t_vidx]);
                    cg::permute("abc <- bac", 1.0, &Z_nmj, -1.0, T_nmj_views[sl.t_vidx]);
                    cg::permute("abc <- cba", 1.0, &Z_nmj, -1.0, T_nmj_views[sl.t_vidx]);
                    cg::einsum("eab <- fe ; fab", 1.0, &A_ejab_list[sl.j_idx], -1.0, g_nm_views[sl.g_vidx], Z_nmj);
                }

                // B_ij^{am}: canonical Eq. (38), local SI Eq. (S2); dimensions 16 * (m, a).
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                        auto& B_ijam = B_ijam_list[i_idx * FOUR + j_idx];
                        // First term of SI Eq. (S2): (ai|mj).
                        cg::einsum("ma <- Qm ; Qa", &B_ijam, q_io_t1_list[j_idx], q_iv_t1_list[i_idx]);
                        // Second term of SI Eq. (S2): (mf|ae) T_ji^{fe}.
                        cg::einsum("ma <- mfea ; fe", 1.0, &B_ijam,  1.0, g_mfae, T_ij_list[j_idx * FOUR + i_idx]);
                        // Third term of SI Eq. (S2): 1/2 [2(ne|mj) - (me|nj)] U_ni^{ea}.
                        cg::einsum("ma <- nem ; nea", 1.0, &B_ijam,  0.5, L_menj_list[j_idx], U_mi_list[i_idx]);
                        // Fourth/fifth terms of SI Eq. (S2): -(1/2 + P_ij)(me|nj) T_ni^{ae}.
                        cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -0.5, g_menj_list[j_idx], T_mi_list[i_idx]);
                        cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -1.0, g_menj_list[i_idx], T_mi_list[j_idx]);
                        // Sixth term of SI Eq. (S2): F_me T_ij^{ae}.
                        cg::einsum("ma <- me ; ae",   1.0, &B_ijam,  1.0, F_me, T_ij_list[i_idx * FOUR + j_idx]);
                        // Final term of SI Eq. (S2): (me|nf) Z_nij^{fae}.
                        auto& Z_nij = emit_Z_mij(ab_graph, get_T_mij_view(i_idx, j_idx),
                                                 "Z_nij_B_" + std::to_string(i_idx * FOUR + j_idx));
                        cg::einsum("ma <- menf ; nfae", 1.0, &B_ijam, 1.0, g_menf, Z_nij);
                    }
                }
            }
            run_dlpno_graph(ab_graph);
        }

        // I_eij^{mab}: canonical Eq. (45), local SI Eq. (S9), built in ONE compute graph.
        std::array<Tensor<double, 4>, 16> I_eijmab_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = i_idx + 1; j_idx < FOUR; ++j_idx) {
                I_eijmab_list[i_idx * FOUR + j_idx] =
                    Tensor<double, 4>("I_eijmab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            }
        }
        {
            cg::Graph i_graph("ccsdtq_qno_i_intermediates");
            {
                cg::CaptureGuard guard(i_graph);
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    for (int j_idx = i_idx + 1; j_idx < FOUR; ++j_idx) {
                        const int ij_position = i_idx * FOUR + j_idx;
                        const std::string tag = std::to_string(ij_position);
                        auto& I_eijmab = I_eijmab_list[ij_position];
                        auto& I_ejimab = i_graph.scratch<double, 4>("I_ejimab_" + tag, nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

                        // First term of SI Eq. (S9): [2(me|af) - (mf|ae)] T_ij^{fb}.
                        cg::einsum("meab <- mefa ; fb", &I_eijmab, L_mfae, T_ij_list[i_idx * FOUR + j_idx]);
                        // Second term of SI Eq. (S9): -[2(me|ni) - (mi|ne)] T_nj^{ab}.
                        cg::einsum("meab <- men ; nab", 1.0, &I_eijmab, -1.0, L_menj_list[i_idx], T_mi_list[j_idx]);

                        // Partner (j, i) orientation before symmetrizing P_ij^{ab}:
                        cg::einsum("meab <- mefa ; fb", &I_ejimab, L_mfae, T_ij_list[j_idx * FOUR + i_idx]);
                        cg::einsum("meab <- men ; nab", 1.0, &I_ejimab, -1.0, L_menj_list[j_idx], T_mi_list[i_idx]);
                        cg::permute("meab <- meba", 1.0, &I_eijmab, 1.0, I_ejimab);

                        // Final term of SI Eq. (S9): 1/4 [2(me|nf) - (mf|ne)] Z_nij^{fab}; includes P_ij^{ab}.
                        auto& Z_nij = emit_Z_mij(i_graph, get_T_mij_view(i_idx, j_idx), "Z_nij_I_" + tag);
                        cg::einsum("meab <- menf ; nfab", 1.0, &I_eijmab, 0.5, L_menf, Z_nij);
                    }
                }
            }
            run_dlpno_graph(i_graph);
        }

        // J_iej^{mab}: canonical Eq. (46), local SI Eq. (S10) & Eq. (S31), fused in ONE compute graph.
        Tensor<double, 4> R_J_ijkl("R_J_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        R_J_ijkl.zero();
        {
            // Preserve the historical first representative for repeated
            // occupied indices, then schedule those representatives by their
            // ordered (i,j) source block.
            std::array<bool, 24> first_J_representative{};
            std::unordered_set<size_t> J_occupied_orbits;
            for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
                const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
                const size_t occupied_key = quadruplet_key(
                    ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                first_J_representative[perm_idx] = J_occupied_orbits.insert(occupied_key).second;
            }

            cg::Graph j_graph("ccsdtq_qno_j_residual");
            {
                cg::CaptureGuard guard(j_graph);
                int j_rep_id = 0;
                for (int source_i_idx = 0; source_i_idx < FOUR; ++source_i_idx) {
                    for (int source_j_idx = 0; source_j_idx < FOUR; ++source_j_idx) {
                        if (source_i_idx == source_j_idx) continue;
                        const std::string stag = std::to_string(source_i_idx * FOUR + source_j_idx);
                        auto& J_iejmab = j_graph.scratch<double, 4>("J_iejmab_" + stag, nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        // First term of SI Eq. (S10): (mf|ae) T_ij^{fb}.
                        cg::einsum("meab <- mfea ; fb", &J_iejmab, g_mfae, T_ij_list[source_i_idx * FOUR + source_j_idx]);
                        // Second term of SI Eq. (S10): -(mi|ne) T_nj^{ab}.
                        cg::einsum("meab <- nem ; nab", 1.0, &J_iejmab, -1.0, g_menj_list[source_i_idx], T_mi_list[source_j_idx]);
                        // Final term of SI Eq. (S10): -1/2 (mf|ne) T_nij^{afb}.
                        cg::einsum("meab <- mfne ; nafb", 1.0, &J_iejmab, -0.5, g_menf, get_T_mij_view(source_i_idx, source_j_idx));

                        for (size_t rep_idx = 0; rep_idx < quadruple_permutations_.size(); ++rep_idx) {
                            const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[rep_idx];
                            if (!first_J_representative[rep_idx] || i_idx != source_i_idx || j_idx != source_j_idx) continue;

                            const size_t occupied_key = quadruplet_key(
                                ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                            const std::string rtag = std::to_string(j_rep_id++);
                            auto& R_buf = j_graph.scratch<double, 4>("R_J_buf_" + rtag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                            auto& R_perm = j_graph.scratch<double, 4>("R_J_perm_" + rtag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                            // J_iej^{mab} contribution to canonical Eq. (50), local SI Eq. (S31).
                            cg::einsum("abcd <- meab ; mced", &R_buf, J_iejmab, get_T_mij_view(k_idx, l_idx));
                            cg::permute("abcd <- abcd", 0.0, &R_perm, -0.5, R_buf);
                            cg::permute("abcd <- cbad", 1.0, &R_perm, -1.0, R_buf);

                            add_quadruple_permutations(R_J_ijkl, R_perm, ijkl_list, occupied_key, 0);
                        }
                    }
                }
            }
            run_dlpno_graph(j_graph);
        }

        std::vector<int> needed_triplet_permutations;
        needed_triplet_permutations.reserve(ijk_to_ijkl_perm_idx.size());
        for (const auto& entry : ijk_to_ijkl_perm_idx) {
            needed_triplet_permutations.push_back(static_cast<int>(entry.second));
        }
        std::sort(needed_triplet_permutations.begin(), needed_triplet_permutations.end());
        needed_triplet_permutations.erase(
            std::unique(needed_triplet_permutations.begin(), needed_triplet_permutations.end()),
            needed_triplet_permutations.end());

        // K_ijk^{amn} (Eq. (47), SI Eq. (S11)), L_ijk^{abm} (Eq. (48), SI Eqs. (S12)--(S13)),
        // and M_ejk^{abc} (Eq. (49), SI Eqs. (S14)--(S15)) built in ONE compute graph!
        std::unordered_map<int, Tensor<double, 3>> K_ijkamn_map;
        std::unordered_map<int, Tensor<double, 3>> L_ijkabm_map;
        std::array<Tensor<double, 4>, 16> M_ejkabc_list;
        for (const int perm_idx : needed_triplet_permutations) {
            K_ijkamn_map.emplace(perm_idx, Tensor<double, 3>("K_ijkamn", nqno_ijkl, nlmo_ijkl, nlmo_ijkl));
            L_ijkabm_map.emplace(perm_idx, Tensor<double, 3>("L_ijkabm", nlmo_ijkl, nqno_ijkl, nqno_ijkl));
        }
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                M_ejkabc_list[j_idx * FOUR + k_idx] =
                    Tensor<double, 4>("M_ejkabc", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            }
        }
        {
            // Pre-build read-only TensorViews for T_ijk slices and PNO->QNO overlap matrices for L and M.
            std::vector<TensorView<double, 3>> T_ijk_views;
            T_ijk_views.reserve(needed_triplet_permutations.size());
            std::unordered_map<int, int> perm_to_tijk_view;
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
                perm_to_tijk_view[perm_idx] = static_cast<int>(T_ijk_views.size());
                T_ijk_views.push_back(
                    T_mni_list[k_idx](occupied_domain_positions[i_idx], occupied_domain_positions[j_idx], All, All, All));
            }

            std::unordered_map<int, Tensor<double, 2>> S_pair_mats;
            auto get_pair_sview = [&](int pq) -> const Tensor<double, 2>& {
                auto it = S_pair_mats.find(pq);
                if (it == S_pair_mats.end()) {
                    auto S = tensor_overlap(
                        X_qno_[ijkl],
                        subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[pq]),
                        X_pno_[pq]);
                    it = S_pair_mats.emplace(pq, std::move(S)).first;
                }
                return it->second;
            };

            // Pre-gather pair-domain delta_L slices into contiguous (nlmo_ijkl, npno_ij, npno_ij) tensors
            // outside CaptureGuard so klm_graph projects each source with just 2 batched rank-3 GEMMs and zero view aliasing.
            std::unordered_map<int, std::pair<int, Tensor<double, 3>>> source_dL_gathered;
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
                const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx];
                const int ij = i_j_to_ij_[i][j];
                (void)get_pair_sview(ij);
                const int npno_ij = n_pno_[ij];
                const int k_ij = lmopair_to_lmos_dense_[ij][k];
                if (k_ij == -1 || npno_ij == 0) continue;
                bool has_any = false;
                Tensor<double, 3> dL_g("delta_L_gathered", nlmo_ijkl, npno_ij, npno_ij);
                dL_g.zero();
                const size_t slice_bytes = static_cast<size_t>(npno_ij) * npno_ij * sizeof(double);
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    const int m_ij = lmopair_to_lmos_dense_[ij][m];
                    if (m_ij == -1) continue;
                    has_any = true;
                    const double* src_ptr = &delta_L_ijk_abm_list[ij](k_ij, m_ij, 0, 0);
                    double* dst_ptr = &dL_g(m_ijkl, 0, 0);
                    ::memcpy(dst_ptr, src_ptr, slice_bytes);
                }
                if (has_any) {
                    source_dL_gathered.emplace(perm_idx, std::make_pair(ij, std::move(dL_g)));
                }
            }
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                    (void)get_pair_sview(i_j_to_ij_[ijkl_list[j_idx]][ijkl_list[k_idx]]);
                }
            }

            cg::Graph klm_graph("ccsdtq_qno_klm_intermediates");
            {
                cg::CaptureGuard guard(klm_graph);
                // K_ijk^{amn}: canonical Eq. (47), local SI Eq. (S11).
                for (const int perm_idx : needed_triplet_permutations) {
                    const auto& [i, j, k, l] = quadruple_permutations_[perm_idx];
                    const int twin_perm_idx = ijk_to_ijkl_perm_idx.at(
                        triplet_key(ijkl_list[i], ijkl_list[k], ijkl_list[j], naocc));
                    if (perm_idx > twin_perm_idx) continue;
                    const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                    std::array<Tensor<double, 3>*, 2> K_raw{};
                    for (int order = 0; order < nperm; ++order) {
                        const int source = order ? twin_perm_idx : perm_idx;
                        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                        auto& K_tmp = klm_graph.scratch<double, 3>(
                            "K_raw_" + std::to_string(source), nqno_ijkl, nlmo_ijkl, nlmo_ijkl);
                        // First term of SI Eq. (S11): (me|nk) T_ij^{ae}.
                        cg::einsum("amn <- ae ; men", &K_tmp, T_ij_list[i_idx * FOUR + j_idx], g_menj_list[k_idx]);
                        // Second term of SI Eq. (S11): 1/2 T_ijk^{aef} (me|nf).
                        cg::einsum("amn <- menf ; aef", 1.0, &K_tmp, 0.5, g_menf, T_ijk_views[perm_to_tijk_view.at(source)]);
                        K_raw[order] = &K_tmp;
                    }
                    for (int order = 0; order < nperm; ++order) {
                        const int target = order ? twin_perm_idx : perm_idx;
                        auto& K_out = K_ijkamn_map.at(target);
                        cg::permute("amn <- amn", 0.0, &K_out, 1.0, *K_raw[order]);
                        cg::permute("amn <- anm", 1.0, &K_out, 1.0, *K_raw[nperm - 1 - order]);
                    }
                }

                // L_ijk^{abm}: canonical Eq. (48), local SI Eqs. (S12)--(S13).
                // Pre-form EF_mea[i_idx] = E_eima[i_idx] + F_iema[i_idx] once per i_idx.
                std::array<Tensor<double, 3>*, 4> EF_ptrs{};
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    auto& EF_mea = klm_graph.scratch<double, 3>(
                        "EF_mea_" + std::to_string(i_idx), nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("mea <- mea", 0.0, &EF_mea, 1.0, E_eima_list[i_idx]);
                    cg::permute("mea <- mea", 1.0, &EF_mea, 1.0, F_iema_list[i_idx]);
                    EF_ptrs[i_idx] = &EF_mea;
                }
                int dl_tmp_id = 0;
                for (const int perm_idx : needed_triplet_permutations) {
                    const auto& [i, j, k, l] = quadruple_permutations_[perm_idx];
                    const int twin_perm_idx = ijk_to_ijkl_perm_idx.at(
                        triplet_key(ijkl_list[j], ijkl_list[i], ijkl_list[k], naocc));
                    if (perm_idx > twin_perm_idx) continue;
                    const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                    std::array<Tensor<double, 3>*, 2> L_raw{};
                    for (int order = 0; order < nperm; ++order) {
                        const int source = order ? twin_perm_idx : perm_idx;
                        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                        auto& L_tmp = klm_graph.scratch<double, 3>(
                            "L_raw_" + std::to_string(source), nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                        // First term of SI Eq. (S12): (mf|ae) T_ijk^{ebf}.
                        cg::einsum("mab <- mfea ; ebf", &L_tmp, g_mfae, T_ijk_views[perm_to_tijk_view.at(source)]);
                        // Second term of SI Eq. (S12): 1/2 (E_ei^{ma} + F_ie^{ma}) T_jk^{be}.
                        cg::einsum("mab <- mea ; be", 1.0, &L_tmp,  0.5, *EF_ptrs[i_idx], T_ij_list[j_idx * FOUR + k_idx]);
                        // Third term of SI Eq. (S12): F_ke^{ma} T_ij^{eb}.
                        cg::einsum("mab <- mea ; eb", 1.0, &L_tmp,  1.0, F_iema_list[k_idx], T_ij_list[i_idx * FOUR + j_idx]);
                        // Fourth term of SI Eq. (S12): -1/2 G_ki^{mn} T_nj^{ab}.
                        cg::einsum("mab <- mn ; nab", 1.0, &L_tmp, -0.5, G_ijmn_list[k_idx * FOUR + i_idx], T_mi_list[j_idx]);

                        // Pair-domain delta L term, SI Eq. (S13) and main-text Eqs. (98)--(99).
                        auto it_dl = source_dL_gathered.find(source);
                        if (it_dl != source_dL_gathered.end()) {
                            const int ij = it_dl->second.first;
                            const auto& dL_g = it_dl->second.second;
                            const auto& S_view = get_pair_sview(ij);
                            auto& dL_qp = klm_graph.scratch<double, 3>(
                                "dL_qp_" + std::to_string(dl_tmp_id++), nlmo_ijkl, nqno_ijkl, n_pno_[ij]);
                            cg::einsum("mcb <- ca ; mab", 0.0, &dL_qp, 1.0, S_view, dL_g);
                            cg::einsum("mcd <- mcb ; db", 1.0, &L_tmp, 1.0, dL_qp, S_view);
                        }
                        L_raw[order] = &L_tmp;
                    }
                    for (int order = 0; order < nperm; ++order) {
                        const int target = order ? twin_perm_idx : perm_idx;
                        auto& L_out = L_ijkabm_map.at(target);
                        cg::permute("mab <- mab", 0.0, &L_out, 1.0, *L_raw[order]);
                        cg::permute("mab <- mba", 1.0, &L_out, 1.0, *L_raw[nperm - 1 - order]);
                    }
                }

                // M_ejk^{abc}: canonical Eq. (49), local SI Eqs. (S14)--(S15).
                for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                    for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                        const int jk_canon = i_j_to_ij_[ijkl_list[j_idx]][ijkl_list[k_idx]];
                        const auto& S_view = get_pair_sview(jk_canon);
                        std::array<Tensor<double, 4>*, 2> M_raw{};
                        for (int order = 0; order < 2; ++order) {
                            const int p = order ? k_idx : j_idx, q = order ? j_idx : k_idx;
                            const int j = ijkl_list[p], k = ijkl_list[q];
                            const int jk = i_j_to_ij_[j][k];
                            const std::string mtag = std::to_string(j_idx * FOUR + k_idx) + "_" + std::to_string(order);
                            auto& M_tmp = klm_graph.scratch<double, 4>(
                                "M_raw_" + mtag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                            // First term of SI Eq. (S14): 1/2 H_ef^{ab} T_jk^{fc}.
                            cg::einsum("eabc <- efab ; fc", 0.0, &M_tmp, 0.5, H_efab, T_ij_list[p * FOUR + q]);
                            // Pair-domain delta M term, SI Eq. (S15) and main-text Eqs. (101)--(102).
                            auto& dM_proj = emit_project_4d(
                                klm_graph, delta_M_ejk_abc_list[jk], S_view, n_pno_[jk], nqno_ijkl, "dM_" + mtag);
                            cg::permute("eabc <- eabc", 1.0, &M_tmp, 1.0, dM_proj);
                            M_raw[order] = &M_tmp;
                        }
                        auto& M_out = M_ejkabc_list[j_idx * FOUR + k_idx];
                        cg::permute("eabc <- eabc", 0.0, &M_out, 1.0, *M_raw[0]);
                        cg::permute("eabc <- eacb", 1.0, &M_out, 1.0, *M_raw[1]);
                    }
                }
            }
            run_dlpno_graph(klm_graph);
        }

        // => Form R_ijkl over unique (i, j, k, l) <= //
        Tensor<double, 4> R_ijkl("R_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        R_ijkl.zero();

        // Terms with (i, jkl)-type symmetry: SI Eqs. (S22)--(S26) fused in ONE compute graph.
        constexpr std::array<const char*, 4> single_flush_specs = {
            "abcd <- abcd", "abcd <- bacd", "abcd <- cbad", "abcd <- dbca"};
        {
            std::vector<TensorView<double, 4>> T_mijk_views;
            std::vector<TensorView<double, 2>> E_eia_views;
            T_mijk_views.reserve(static_cast<size_t>(FOUR) * nlmo_ijkl);
            E_eia_views.reserve(static_cast<size_t>(FOUR) * nlmo_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    T_mijk_views.push_back(T_nijk_complement_unsorted[i_idx](m_ijkl, All, All, All, All));
                    E_eia_views.push_back(E_eima_list[i_idx](m_ijkl, All, All));
                }
            }

            cg::Graph r4_single_graph("ccsdtq_r4_single_symmetry_terms");
            {
                cg::CaptureGuard guard(r4_single_graph);
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    const int i = ijkl_list[i_idx];
                    const auto& [j, k, l] = complementary_triplets[i_idx];
                    auto& R_buf = r4_single_graph.scratch<double, 4>(
                        "R_single_" + std::to_string(i_idx), nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

                    // Tilde-F_ae directly from T_iajbkcld_[ijkl]
                    const std::string t_ebcd = remap_perm4(quadruples_perm_order(i, j, k, l), "ebcd");
                    cg::einsum(cg::EinsumFormatString("abcd <- ae ; " + t_ebcd),
                               &R_buf, F_ae_tilde, T_iajbkcld_[ijkl]);

                    // Tilde-F_mi and E_eima over complementary T_mijk slices
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                        const size_t vidx = static_cast<size_t>(i_idx) * nlmo_ijkl + m_ijkl;
                        const std::string mtag = std::to_string(i_idx) + "_" + std::to_string(m_ijkl);
                        const char* ord = quadruples_perm_order(m, j, k, l);
                        auto& T_mijk = r4_single_graph.scratch<double, 4>(
                            "T_mijk_" + mtag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord),
                                    0.0, &T_mijk, 1.0, T_mijk_views[vidx]);
                        cg::permute("abcd <- abcd", 1.0, &R_buf, -F_mi_tilde_list[i_idx](m_ijkl), T_mijk);

                        auto& alpha_mijk = emit_alpha_ijkl(r4_single_graph, T_mijk, "alpha_mijk_" + mtag);
                        cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf, 0.5, E_eia_views[vidx], alpha_mijk);
                    }

                    cg::permute(cg::PermuteFormatString(single_flush_specs[i_idx]), 1.0, &R_ijkl, 1.0, R_buf);
                }
            }
            run_dlpno_graph(r4_single_graph);
        }

        // Terms with (ij, kl)-type symmetry: SI Eqs. (S20)--(S34) fused in ONE compute graph.
        constexpr std::array<std::tuple<int, int>, 6> ijkl_pair_idx = {
            std::make_tuple(0, 1), std::make_tuple(0, 2), std::make_tuple(0, 3),
            std::make_tuple(1, 2), std::make_tuple(1, 3), std::make_tuple(2, 3)};
        constexpr std::array<std::tuple<int, int>, 6> ijkl_pair_idx_complement = {
            std::make_tuple(2, 3), std::make_tuple(1, 3), std::make_tuple(1, 2),
            std::make_tuple(0, 3), std::make_tuple(0, 2), std::make_tuple(0, 1)};
        constexpr std::array<const char*, 6> pair_flush_specs = {
            "abcd <- abcd", "abcd <- acbd", "abcd <- adbc",
            "abcd <- bcad", "abcd <- bdac", "abcd <- cdab"};

        // Record deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)) for each pair.
        for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
            const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
            const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
            const int k = ijkl_list[k_idx], l = ijkl_list[l_idx];
            const int kl = i_j_to_ij_[k][l];

            // G_ij^{mn}: SI Eq. (S28), XPNO projection Eqs. (83)--(85), deferred to kl-batched pass.
            const int kl_key = (k > l) ? ij_to_ji_[kl] : kl;
            if (n_xpno_[kl_key] > 0) {
                std::vector<XpnoLadderTerm> g_terms;
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                        const int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                        const int mn = i_j_to_ij_[m][n];
                        const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));
                        if (mn == -1 || mnkl == -1) continue;
                        const double g_val = (G_ijmn_list[i_idx * FOUR + j_idx])(m_ijkl, n_ijkl);
                        if (std::fabs(g_val) < 1.0e-18) continue;
                        const int mn_key = (m > n) ? ij_to_ji_[mn] : mn;
                        const uint8_t perm_code = static_cast<uint8_t>((m > n ? 1 : 0) | (k > l ? 2 : 0));
                        g_terms.push_back({mn_key, mnkl, perm_code, g_val});
                    }
                }
                if (!g_terms.empty()) {
                    std::lock_guard<std::mutex> lock(xpno_task_locks[kl_key]);
                    xpno_tasks[kl_key].push_back({ijkl, ij_idx, std::move(g_terms)});
                }
            }
        }

        // Pre-build TNO->QNO overlaps (for A_ejab * T_ikl/T_jkl) and F_iema / T_nijk views outside CaptureGuard.
        {
            std::array<int, 6> ikl_doms{}, jkl_doms{};
            std::unordered_map<int, Tensor<double, 2>> S_tno_mats;
            auto get_tno_sview = [&](int t_dom) -> const Tensor<double, 2>& {
                auto it = S_tno_mats.find(t_dom);
                if (it == S_tno_mats.end()) {
                    auto S = tensor_overlap(
                        X_qno_[ijkl],
                        subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[t_dom]),
                        X_tno_[t_dom]);
                    it = S_tno_mats.emplace(t_dom, std::move(S)).first;
                }
                return it->second;
            };
            for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
                const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
                const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
                const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
                ikl_doms[ij_idx] = domain_index(i_j_k_to_ijk_, triplet_key(i, k, l, naocc));
                jkl_doms[ij_idx] = domain_index(i_j_k_to_ijk_, triplet_key(j, k, l, naocc));
                if (ikl_doms[ij_idx] != -1) (void)get_tno_sview(ikl_doms[ij_idx]);
                if (jkl_doms[ij_idx] != -1) (void)get_tno_sview(jkl_doms[ij_idx]);
            }

            std::vector<TensorView<double, 4>> T_comp_views;
            std::vector<TensorView<double, 2>> F_iema_views;
            T_comp_views.reserve(static_cast<size_t>(FOUR) * nlmo_ijkl);
            F_iema_views.reserve(static_cast<size_t>(FOUR) * nlmo_ijkl);
            for (int idx = 0; idx < FOUR; ++idx) {
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    T_comp_views.push_back(T_nijk_complement_unsorted[idx](m_ijkl, All, All, All, All));
                    F_iema_views.push_back(F_iema_list[idx](m_ijkl, All, All));
                }
            }
            auto get_T_comp_view = [&](int idx, int m_ijkl) -> const TensorView<double, 4>& {
                return T_comp_views[static_cast<size_t>(idx) * nlmo_ijkl + m_ijkl];
            };
            auto get_F_iema_view = [&](int idx, int m_ijkl) -> const TensorView<double, 2>& {
                return F_iema_views[static_cast<size_t>(idx) * nlmo_ijkl + m_ijkl];
            };

            cg::Graph r4_pair_graph("ccsdtq_r4_pair_symmetry_terms");
            {
                cg::CaptureGuard guard(r4_pair_graph);
                for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
                    const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
                    const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
                    const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
                    const std::string ptag = std::to_string(ij_idx);

                    auto& R_buf = r4_pair_graph.scratch<double, 4>(
                        "R_pair_" + ptag, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

                    // H_ef^{ab}: SI Eq. (S29) directly from T_iajbkcld_[ijkl] (beta = 0.0 initializes R_buf).
                    const std::string t_efcd = remap_perm4(quadruples_perm_order(i, j, k, l), "efcd");
                    cg::einsum(cg::EinsumFormatString("abcd <- efab ; " + t_efcd), 0.0, &R_buf, 1.0, H_efab, T_iajbkcld_[ijkl]);

                    // A_ej^{ab} contribution to canonical Eq. (50), local SI Eq. (S20).
                    if (ikl_doms[ij_idx] != -1) {
                        // (j, i, k, l) contribution
                        auto& T_ikl = emit_project_3d_qno(
                            r4_pair_graph, T_iajbkc_[ikl_doms[ij_idx]], get_tno_sview(ikl_doms[ij_idx]),
                            n_tno_[ikl_doms[ij_idx]], nqno_ijkl, triples_perm_order(i, k, l), "T_ikl_" + ptag);
                        cg::einsum("abcd <- eab ; ecd", 1.0, &R_buf, 1.0, A_ejab_list[j_idx], T_ikl);
                    }
                    if (jkl_doms[ij_idx] != -1) {
                        // (i, j, k, l) contribution
                        auto& T_jkl = emit_project_3d_qno(
                            r4_pair_graph, T_iajbkc_[jkl_doms[ij_idx]], get_tno_sview(jkl_doms[ij_idx]),
                            n_tno_[jkl_doms[ij_idx]], nqno_ijkl, triples_perm_order(j, k, l), "T_jkl_" + ptag);
                        cg::einsum("abcd <- eba ; ecd", 1.0, &R_buf, 1.0, A_ejab_list[i_idx], T_jkl);
                    }

                    // B_ij^{am} contribution to canonical Eq. (50), local SI Eq. (S21).
                    const auto& T_mkl_view = get_T_mij_view(k_idx, l_idx);
                    cg::einsum("abcd <- ma ; mbcd", 1.0, &R_buf, -1.0, B_ijam_list[i_idx * FOUR + j_idx], T_mkl_view);
                    cg::einsum("abcd <- mb ; macd", 1.0, &R_buf, -1.0, B_ijam_list[j_idx * FOUR + i_idx], T_mkl_view);

                    // F_ie^{ma}: SI Eq. (S27) directly from complementary slices without T_imkl/T_jmkl/buffer_b copies.
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                        const auto& T_mikl = get_T_comp_view(j_idx, m_ijkl);
                        const auto& T_mjkl = get_T_comp_view(i_idx, m_ijkl);
                        const auto& F_iema_slice = get_F_iema_view(i_idx, m_ijkl);
                        const auto& F_jemb_slice = get_F_iema_view(j_idx, m_ijkl);

                        const std::string jmkl_ebcd = remap_perm4(quadruples_perm_order(j, m, k, l), "ebcd");
                        const std::string imkl_eacd = remap_perm4(quadruples_perm_order(i, m, k, l), "eacd");
                        cg::einsum(cg::EinsumFormatString("abcd <- ea ; " + jmkl_ebcd), 1.0, &R_buf, -0.5, F_iema_slice, T_mjkl);
                        cg::einsum(cg::EinsumFormatString("bacd <- ea ; " + jmkl_ebcd), 1.0, &R_buf, -1.0, F_iema_slice, T_mjkl);
                        cg::einsum(cg::EinsumFormatString("abcd <- eb ; " + imkl_eacd), 1.0, &R_buf, -0.5, F_jemb_slice, T_mikl);
                        cg::einsum(cg::EinsumFormatString("bacd <- eb ; " + imkl_eacd), 1.0, &R_buf, -1.0, F_jemb_slice, T_mikl);
                    }

                    // I_eij^{mab} contribution to canonical Eq. (50), local SI Eq. (S30).
                    auto& Z_mkl = emit_Z_mij(r4_pair_graph, T_mkl_view, "Z_mkl_" + ptag);
                    cg::einsum("abcd <- meab ; mecd", 1.0, &R_buf, 0.5, I_eijmab_list[i_idx * FOUR + j_idx], Z_mkl);

                    // K_ijk^{amn}: SI Eq. (S32).
                    const int lij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(l, i, j, naocc)));
                    const int kij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(k, i, j, naocc)));
                    cg::einsum("abcd <- mnabc ; dmn", 1.0, &R_buf, 1.0, T_mni_list[k_idx], K_ijkamn_map.at(lij_perm_idx));
                    cg::einsum("abcd <- mnabd ; cmn", 1.0, &R_buf, 1.0, T_mni_list[l_idx], K_ijkamn_map.at(kij_perm_idx));

                    // L_ijk^{abm}: SI Eq. (S33).
                    const int ijk_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(i, j, k, naocc)));
                    const int ijl_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(i, j, l, naocc)));
                    cg::einsum("abcd <- mab ; mcd", 1.0, &R_buf, -1.0, L_ijkabm_map.at(ijk_perm_idx), T_mi_list[l_idx]);
                    cg::einsum("abcd <- mab ; mdc", 1.0, &R_buf, -1.0, L_ijkabm_map.at(ijl_perm_idx), T_mi_list[k_idx]);

                    // M_ejk^{abc}: SI Eq. (S34).
                    cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf, 1.0, T_ij_list[j_idx * FOUR + i_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);
                    cg::einsum("abcd <- eb ; eacd", 1.0, &R_buf, 1.0, T_ij_list[i_idx * FOUR + j_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);

                    cg::permute(cg::PermuteFormatString(pair_flush_specs[ij_idx]), 1.0, &R_ijkl, 1.0, R_buf);
                }

                // The J contribution was produced pair-by-pair before the K/L/M banks;
                // add it in the historical final position to preserve accumulation order.
                cg::axpy(1.0, R_J_ijkl, &R_ijkl);
            }
            run_dlpno_graph(r4_pair_graph);
        }

        if (disk_qno_integrals_) {
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_ijkl_[ijkl].name(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_ijkl_[ijkl].name(), 0, 0, 0);
        }

        R_iajbkcld[ijkl] = R_ijkl;

    } // end ijkl

    // => Execute kl-batched XPNO hole-hole ladder pass (Eqs. (83)--(85)) using Compute Graphs <= //
    constexpr std::array<const char*, 6> kPairFlushSpecs = {
        "abcd <- abcd", "abcd <- acbd", "abcd <- adbc",
        "abcd <- bcad", "abcd <- bdac", "abcd <- cdab"};
    constexpr std::array<const char*, 4> kMnKlPermSpecs = {
        "abcd <- abcd", "bacd <- abcd", "abdc <- abcd", "badc <- abcd"};
    std::array<std::mutex, 256> r4_locks;

#pragma omp parallel for schedule(dynamic, 1) num_threads(xpno_threads_)
    for (int kl_key = 0; kl_key < static_cast<int>(n_lmo_pairs); ++kl_key) {
        const auto& tasks = xpno_tasks[kl_key];
        if (tasks.empty()) continue;
        const auto& [k_lo, l_lo] = ij_to_i_j_[kl_key];
        const int nxpno = n_xpno_[kl_key];
        if (nxpno == 0) continue;

        // Collect all unique mn_keys referenced by tasks for kl_key and project each T_mnkl
        // into XPNO(kl_key) ONCE inside a unified compute graph!
        struct UniqueMnProj {
            int mn_key;
            int mnkl;
            const char* ord;
        };
        std::unordered_map<int, Tensor<double, 4>> T_xpno_local;
        std::unordered_map<int, Tensor<double, 2>> S_xpno_qno_cache;
        std::vector<UniqueMnProj> unique_mns;
        for (const auto& task : tasks) {
            for (const auto& term : task.terms) {
                if (T_xpno_local.find(term.mn_key) != T_xpno_local.end()) continue;
                const auto& [m_lo, n_lo] = ij_to_i_j_[term.mn_key];
                auto it_s = S_xpno_qno_cache.find(term.mnkl);
                if (it_s == S_xpno_qno_cache.end()) {
                    auto S = tensor_overlap(
                        X_xpno_[kl_key],
                        subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl_key],
                                                lmoquadruplet_to_paos_[term.mnkl]),
                        X_qno_[term.mnkl]);
                    it_s = S_xpno_qno_cache.emplace(term.mnkl, std::move(S)).first;
                }
                T_xpno_local.emplace(term.mn_key, Tensor<double, 4>("T_xpno", nxpno, nxpno, nxpno, nxpno));
                unique_mns.push_back({term.mn_key, term.mnkl, quadruples_perm_order(m_lo, n_lo, k_lo, l_lo)});
            }
        }
        {
            cg::Graph xpno_proj_graph("ccsdtq_r4_xpno_project_t4");
            {
                cg::CaptureGuard guard(xpno_proj_graph);
                for (size_t u = 0; u < unique_mns.size(); ++u) {
                    const auto& um = unique_mns[u];
                    auto& out = T_xpno_local.at(um.mn_key);
                    const auto& S_proj = S_xpno_qno_cache.at(um.mnkl);
                    const std::string tag = "xp_" + std::to_string(u);
                    if (um.ord == quadruple_perm_labels_[0]) {
                        auto& t1 = xpno_proj_graph.scratch<double, 4>(tag + "_t1", nxpno, n_qno_[um.mnkl], n_qno_[um.mnkl], n_qno_[um.mnkl]);
                        auto& t2 = xpno_proj_graph.scratch<double, 4>(tag + "_t2", nxpno, nxpno, n_qno_[um.mnkl], n_qno_[um.mnkl]);
                        auto& t3 = xpno_proj_graph.scratch<double, 4>(tag + "_t3", nxpno, nxpno, nxpno, n_qno_[um.mnkl]);
                        cg::einsum("dIJK <- dL ; IJKL", &t1, S_proj, T_iajbkcld_[um.mnkl]);
                        cg::einsum("cdIJ <- cK ; dIJK", &t2, S_proj, t1);
                        cg::einsum("bcdI <- bJ ; cdIJ", &t3, S_proj, t2);
                        cg::einsum("abcd <- aI ; bcdI", &out, S_proj, t3);
                    } else {
                        auto& T_p = emit_project_4d(
                            xpno_proj_graph, T_iajbkcld_[um.mnkl], S_proj, n_qno_[um.mnkl], nxpno, tag);
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + um.ord), &out, T_p);
                    }
                }
            }
            run_dlpno_graph(xpno_proj_graph);
        }

        // For each target task: fuse G_ijmn * T_mnkl accumulation in XPNO(kl_key),
        // 4-index XPNO -> QNO back-projection, and pair_flush permutation into ONE compute graph!
        for (const auto& task : tasks) {
            const int target = task.target_ijkl;
            const int nqno_target = n_qno_[target];
            auto it_s = S_xpno_qno_cache.find(target);
            if (it_s == S_xpno_qno_cache.end()) {
                auto S = tensor_overlap(
                    X_xpno_[kl_key],
                    subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl_key],
                                            lmoquadruplet_to_paos_[target]),
                    X_qno_[target]);
                it_s = S_xpno_qno_cache.emplace(target, std::move(S)).first;
            }
            Tensor<double, 2> S_T("S_T", nqno_target, nxpno);
            cg::permute("ba <- ab", &S_T, it_s->second);
            Tensor<double, 4> R_qno_flushed("R_qno_flushed", nqno_target, nqno_target, nqno_target, nqno_target);
            {
                cg::Graph xpno_hh_graph("ccsdtq_r4_xpno_hh_ladder_task");
                {
                    cg::CaptureGuard guard(xpno_hh_graph);
                    auto& R_xpno = xpno_hh_graph.scratch<double, 4>("R_xpno", nxpno, nxpno, nxpno, nxpno);
                    for (size_t t = 0; t < task.terms.size(); ++t) {
                        const auto& term = task.terms[t];
                        const auto& T_x = T_xpno_local.at(term.mn_key);
                        cg::permute(cg::PermuteFormatString(kMnKlPermSpecs[term.perm_code]),
                                    t == 0 ? 0.0 : 1.0, &R_xpno, term.g_val, T_x);
                    }
                    if (task.ij_idx == 0) {
                        // Identity pair flush "abcd <- abcd": emit 4th DGEMM directly into R_qno_flushed!
                        auto& t1 = xpno_hh_graph.scratch<double, 4>("bt_t1", nqno_target, nxpno, nxpno, nxpno);
                        auto& t2 = xpno_hh_graph.scratch<double, 4>("bt_t2", nqno_target, nqno_target, nxpno, nxpno);
                        auto& t3 = xpno_hh_graph.scratch<double, 4>("bt_t3", nqno_target, nqno_target, nqno_target, nxpno);
                        cg::einsum("dIJK <- dL ; IJKL", &t1, S_T, R_xpno);
                        cg::einsum("cdIJ <- cK ; dIJK", &t2, S_T, t1);
                        cg::einsum("bcdI <- bJ ; cdIJ", &t3, S_T, t2);
                        cg::einsum("abcd <- aI ; bcdI", &R_qno_flushed, S_T, t3);
                    } else {
                        auto& R_qno = emit_project_4d(xpno_hh_graph, R_xpno, S_T, nxpno, nqno_target, "bt");
                        cg::permute(cg::PermuteFormatString(kPairFlushSpecs[task.ij_idx]), &R_qno_flushed, R_qno);
                    }
                }
                run_dlpno_graph(xpno_hh_graph);
            }
            {
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(target) & 255]);
                R_iajbkcld[target] += R_qno_flushed;
            }
        }
    }
}

void DLPNOCCSDTQ::lccsdtq_iterations() {

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Thread and OMP Parallel Info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // => Initialize Residuals and Amplitude <= //

    std::vector<Tensor<double, 1>> R_ia(naocc);
    std::vector<Tensor<double, 2>> Rn_iajb(n_lmo_pairs);
    std::vector<Tensor<double, 2>> R_iajb(n_lmo_pairs);
    std::vector<Tensor<double, 3>> R_iajbkc(n_lmo_triplets);
    std::vector<Tensor<double, 4>> R_iajbkcld(n_lmo_quadruplets);

    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        R_ia[i] = Tensor<double, 1>("R_ia", n_pno_[ii]);
        R_ia[i].zero();
    }

    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = Tensor<double, 2>("R_iajb", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij].zero();
        Rn_iajb[ij] = Tensor<double, 2>("Rn_iajb", n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij].zero();
    }

    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        R_iajbkc[ijk] = Tensor<double, 3>("R_iajbkc", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
    }

    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        R_iajbkcld[ijkl] = Tensor<double, 4>("R_iajbkcld", n_qno_[ijkl], n_qno_[ijkl], n_qno_[ijkl], n_qno_[ijkl]);
    }

    std::vector<std::vector<Tensor<double, 1>>> R_ia_buffer(nthreads);
    std::vector<std::vector<Tensor<double, 2>>> R_iajb_buffer(nthreads);

    for (int thread = 0; thread < nthreads; ++thread) {
        R_ia_buffer[thread].resize(naocc);
        R_iajb_buffer[thread].resize(n_lmo_pairs);
        
        for (int i = 0; i < naocc; ++i) {
            int ii = i_j_to_ij_[i][i];
            R_ia_buffer[thread][i] = Tensor<double, 1>("R_ia_buf", n_pno_[ii]);
            R_ia_buffer[thread][i].zero();
        }

        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij] = Tensor<double, 2>("R_iajb_buf", n_pno_[ij], n_pno_[ij]);
            R_iajb_buffer[thread][ij].zero();
        }
    }

    // Amplitude intermediates
    T_m_ijkl_.resize(n_lmo_quadruplets);

    // LCCSDTQ iterations

    outfile->Printf("\n  ==> Local CCSDTQ <==\n\n");
    
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                        Corr. Energy    Delta E    RMS R1     RMS R2     RMS R3     RMS R4     Time (s)\n");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0, r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0, r_curr4 = 1.0;
    bool e_converged = false, r_converged = false;
    const int n_microiterations = options_.get_int("DLPNO_QUADS_MICROITERATIONS");
    
    DIISManager diis = DIISManager(options_.get_int("DIIS_MAX_VECS"), "LCCSDTQ DIIS", DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::OnDisk);

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO orbital, for assessing convergence
        std::vector<double> R_ia_rms(naocc, 0.0);
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);
        // RMS of residual per LMO triplet, for assessing convergence
        std::vector<double> R_iajbkc_rms(n_lmo_triplets, 0.0);
        // RMS of residual per LMO quadruplet, for assessing convergence
        std::vector<double> R_iajbkcld_rms(n_lmo_quadruplets, 0.0);

        const auto time_start = std::chrono::steady_clock::now();

        for (int miter = 0; miter < n_microiterations; ++miter) {

            // Project T1 into the pair, triplet, and quadruplet virtual spaces.
            project_t1();

    #pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                int ijk = sorted_triplets_[ijk_sorted];
                const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();

                T_n_ijk_[ijk] = Tensor<double, 2>("T_n_ijk", nlmo_ijk, n_tno_[ijk]);
                
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    int l = lmotriplet_to_lmos_[ijk][l_ijk];
                    int ll = i_j_to_ij_[l][l];

                    auto S_ijk_ll = tensor_overlap(
                        X_tno_[ijk],
                        subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[ll]),
                        X_pno_[ll]);
                    auto row = T_n_ijk_[ijk](l_ijk, All);
                    cg::einsum("a <- ap ; p", &row, S_ijk_ll, T_ia_[l]);
                } // end l_ijk
            } // end ijk

    #pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                int ijkl = sorted_quadruplets_[ijkl_sorted];
                const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();

                T_m_ijkl_[ijkl] = Tensor<double, 2>("T_m_ijkl", nlmo_ijkl, n_qno_[ijkl]);
                
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    int mm = i_j_to_ij_[m][m];

                    auto S_ijkl_mm = tensor_overlap(
                        X_qno_[ijkl],
                        subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mm]),
                        X_pno_[mm]);
                    auto row = T_m_ijkl_[ijkl](m_ijkl, All);
                    cg::einsum("a <- ap ; p", &row, S_ijkl_mm, T_ia_[m]);
                } // end m_ijkl
            } // end ijkl
            
            // T1-dress integrals and Fock matrices
            t1_ints();
            t1_fock();

            // spin adapt and then de-adapt triples amplitudes
        #pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                int ijk = sorted_triplets_[ijk_sorted];

                T_iajbkc_[ijk] = triples_spin_desummation(triples_spin_summation(T_iajbkc_[ijk]));
                U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);
            }

            // spin-adapt and then de-adapt quadruples amplitudes
        #pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                int ijkl = sorted_quadruplets_[ijkl_sorted];

                T_iajbkcld_[ijkl] = quadruples_spin_desummation(quadruples_spin_summation(T_iajbkcld_[ijkl]));
            }

            // compute quadruples amplitude
            timer_on("DLPNO-CCSDTQ : R_iajbkcld");
            if (miter == 0) {
                compute_quadruples_residual(R_iajbkcld);

            #pragma omp parallel for schedule(dynamic, 1)
                for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                    int ijkl = sorted_quadruplets_[ijkl_sorted];

                    R_iajbkcld[ijkl] = quadruples_spin_desummation(quadruples_spin_summation(R_iajbkcld[ijkl]));
                }

                // Update quadruples amplitude
                r_curr4 = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr4)
                for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                    int ijkl = sorted_quadruplets_[ijkl_sorted];
                    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];

                    const double nqno_sq = static_cast<double>(n_qno_[ijkl]) * n_qno_[ijkl];
                    const double residual_rms = std::sqrt(linear_algebra::dot(R_iajbkcld[ijkl], R_iajbkcld[ijkl])) / nqno_sq;
                    double alpha = (fabs(residual_rms) > fabs(R_iajbkcld_rms[ijkl]))
                                       ? quadruples_damping_ratio_
                                       : 0.0;

                    for (int a = 0; a < n_qno_[ijkl]; ++a) {
                        for (int b = 0; b < n_qno_[ijkl]; ++b) {
                            for (int c = 0; c < n_qno_[ijkl]; ++c) {
                                for (int d = 0; d < n_qno_[ijkl]; ++d) {
                                    (T_iajbkcld_[ijkl])(a, b, c, d) -= (1.0 - alpha) * (R_iajbkcld[ijkl])(a, b, c, d) / 
                                        (e_qno_[ijkl](a) + e_qno_[ijkl](b) + e_qno_[ijkl](c) + e_qno_[ijkl](d) - F_lmo_(i, i) 
                                        - F_lmo_(j, j) - F_lmo_(k, k) - F_lmo_(l, l));
                                } // end d
                            } // end c
                        } // end b
                    } // end a

                    R_iajbkcld_rms[ijkl] = residual_rms;
                    r_curr4 += R_iajbkcld_rms[ijkl] * R_iajbkcld_rms[ijkl];
                }
                r_curr4 = n_lmo_quadruplets > 0
                              ? std::sqrt(r_curr4 / n_lmo_quadruplets)
                              : 0.0;
            }
            timer_off("DLPNO-CCSDTQ : R_iajbkcld");

            // compute triples amplitude
            timer_on("DLPNO-CCSDTQ : R_iajbkc");
            if (miter == 0) {
                // form_T_mnk();
                add_t4_to_triples_residual(R_iajbkc);

                // spin adapt and then de-adapt triples residual
        #pragma omp parallel for schedule(dynamic, 1)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];
                    R_iajbkc[ijk] = triples_spin_desummation(triples_spin_summation(R_iajbkc[ijk]));
                }

                // Update triples amplitude
                r_curr3 = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr3)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];
                    const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                    const double rms = tensor_rms(R_iajbkc[ijk]);
                    double alpha = (fabs(rms) > fabs(R_iajbkc_rms[ijk])) ? quadruples_damping_ratio_ : 0.0;
                    const double f_occ = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);

                    for (int a_ijk = 0; a_ijk < n_tno_[ijk]; ++a_ijk) {
                        for (int b_ijk = 0; b_ijk < n_tno_[ijk]; ++b_ijk) {
                            for (int c_ijk = 0; c_ijk < n_tno_[ijk]; ++c_ijk) {
                                T_iajbkc_[ijk](a_ijk, b_ijk, c_ijk) -= (1.0 - alpha) * R_iajbkc[ijk](a_ijk, b_ijk, c_ijk) /
                                                    (e_tno_[ijk](a_ijk) + e_tno_[ijk](b_ijk) + e_tno_[ijk](c_ijk) - f_occ);
                            }
                        }
                    }
                    U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);

                    R_iajbkc_rms[ijk] = rms;
                    r_curr3 += R_iajbkc_rms[ijk] * R_iajbkc_rms[ijk];
                }
                r_curr3 = std::sqrt(r_curr3 / n_lmo_triplets);
            }
            timer_off("DLPNO-CCSDTQ : R_iajbkc");

            // compute doubles amplitude
            timer_on("DLPNO-CCSDTQ : R_iajb");
            add_t4_to_doubles_residual(R_iajb, Rn_iajb, R_iajb_buffer);

            // Update doubles amplitude
            r_curr2 = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr2)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                const auto& [i, j] = ij_to_i_j_[ij];
                // Higher-rank feedback relaxes only the strong small-space doubles.
                if (schur_ && i_j_to_ij_weak_[i][j] != -1) {
                    R_iajb[ij].zero();
                    continue;
                }
                const double rms = tensor_rms(R_iajb[ij]);
                double alpha = (fabs(rms) > fabs(R_iajb_rms[ij])) ? quadruples_damping_ratio_ : 0.0;

                for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                    for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                        T_iajb_[ij](a_ij, b_ij) -= (1.0 - alpha) * R_iajb[ij](a_ij, b_ij) /
                                        (e_pno_[ij](a_ij) + e_pno_[ij](b_ij) - F_lmo_(i, i) - F_lmo_(j, j));
                    }
                }
                cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij], 2.0, T_iajb_[ij]);
                cg::permute("ab <- ba", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);

                R_iajb_rms[ij] = rms;
                r_curr2 += R_iajb_rms[ij] * R_iajb_rms[ij];
            }
            r_curr2 = std::sqrt(r_curr2 / n_lmo_pairs);
            timer_off("DLPNO-CCSDTQ : R_iajb");

            // compute singles amplitude
            timer_on("DLPNO-CCSDTQ : R_ia");
            compute_R_ia_triples(R_ia, R_ia_buffer);

            // Update singles amplitude
            r_curr1 = 0.0;
    #pragma omp parallel for reduction(+ : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                const double rms = tensor_rms(R_ia[i]);
                double alpha = (fabs(rms) > fabs(R_ia_rms[i])) ? quadruples_damping_ratio_ : 0.0;

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    T_ia_[i](a_ii) -= (1.0 - alpha) * R_ia[i](a_ii) / (e_pno_[ii](a_ii) - F_lmo_(i, i));
                }
                R_ia_rms[i] = rms;
                r_curr1 += R_ia_rms[i] * R_ia_rms[i];
            }
            r_curr1 = std::sqrt(r_curr1 / naocc);
            timer_off("DLPNO-CCSDTQ : R_ia");

        } // end miter

        // DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy).
        std::vector<std::pair<const double*, size_t>> T_lower_in, R_lower_in;
        std::vector<std::pair<double*, size_t>> T_lower_out;
        T_lower_in.reserve(T_ia_.size() + T_iajb_.size());
        R_lower_in.reserve(R_ia.size() + R_iajb.size());
        T_lower_out.reserve(T_ia_.size() + T_iajb_.size());
        for (int i = 0; i < naocc; ++i) {
            T_lower_in.emplace_back(T_ia_[i].data(), T_ia_[i].size());
            R_lower_in.emplace_back(R_ia[i].data(), R_ia[i].size());
            T_lower_out.emplace_back(T_ia_[i].data(), T_ia_[i].size());
        }
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (schur_ && i_j_to_ij_weak_[i][j] != -1) continue;
            T_lower_in.emplace_back(T_iajb_[ij].data(), T_iajb_[ij].size());
            R_lower_in.emplace_back(R_iajb[ij].data(), R_iajb[ij].size());
            T_lower_out.emplace_back(T_iajb_[ij].data(), T_iajb_[ij].size());
        }

        auto T_lower_chunks = flatten_diis_blocks(T_lower_in, "LCCSDTQ T12 DIIS");
        auto R_lower_chunks = flatten_diis_blocks(R_lower_in, "LCCSDTQ R12 DIIS");
        auto T3_chunks = flatten_tensors_diis_chunked(T_iajbkc_, "LCCSDTQ T3 DIIS");
        auto R3_chunks = flatten_tensors_diis_chunked(R_iajbkc, "LCCSDTQ R3 DIIS");
        std::vector<SharedVector> T4_chunks;
        std::vector<SharedVector> R4_chunks;
        if (extrapolate_t4_) {
            T4_chunks = flatten_tensors_diis_chunked(T_iajbkcld_, "LCCSDTQ T4 DIIS");
            R4_chunks = flatten_tensors_diis_chunked(R_iajbkcld, "LCCSDTQ R4 DIIS");
        }

        std::vector<SharedVector> T_diis_items;
        T_diis_items.reserve(T_lower_chunks.size() + T3_chunks.size() + T4_chunks.size());
        T_diis_items.insert(T_diis_items.end(), T_lower_chunks.begin(), T_lower_chunks.end());
        T_diis_items.insert(T_diis_items.end(), T3_chunks.begin(), T3_chunks.end());
        T_diis_items.insert(T_diis_items.end(), T4_chunks.begin(), T4_chunks.end());
        std::vector<SharedVector> R_diis_items;
        R_diis_items.reserve(R_lower_chunks.size() + R3_chunks.size() + R4_chunks.size());
        R_diis_items.insert(R_diis_items.end(), R_lower_chunks.begin(), R_lower_chunks.end());
        R_diis_items.insert(R_diis_items.end(), R3_chunks.begin(), R3_chunks.end());
        R_diis_items.insert(R_diis_items.end(), R4_chunks.begin(), R4_chunks.end());

        if (iteration == 1) {
            diis.set_error_vector_size_from_list(R_diis_items);
            diis.set_vector_size_from_list(T_diis_items);
        }

        diis.add_entry_from_lists(R_diis_items, T_diis_items);
        // PyDIIS has copied this iteration's residual chunks to disk. Release
        // them before it loads stored residual pairs for the B-matrix products.
        R_diis_items.clear();
        R4_chunks.clear();
        R3_chunks.clear();
        R_lower_chunks.clear();
        diis.extrapolate_from_list(T_diis_items);

        copy_diis_blocks(T_lower_chunks, T_lower_out);
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);
        copy_tensors_diis_chunked(T3_chunks, T_iajbkc_);
        if (extrapolate_t4_) copy_tensors_diis_chunked(T4_chunks, T_iajbkcld_);

        // evaluate energy and convergence
        e_prev = e_curr;
        e_curr = 0.0;
        e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            int ij_idx = (i < j) ? ij : ij_to_ji_[ij];

            // Update anti-symmetrized amplitudes
            cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij], 2.0, T_iajb_[ij]);
            cg::permute("ab <- ba", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);

            if (schur_) {
                const double e_ij = large_pair_energy(ij, T_iajb_large_[ij], T_ia_[i], T_ia_[j]);
                e_curr += e_ij;
                if (i_j_to_ij_weak_[i][j] != -1) e_weak += e_ij;
                continue;
            }
            if (n_pno_[ij] == 0) continue;
            auto tau = T_iajb_[ij];
            Tensor<double, 1> tia_temp("tia_temp", n_pno_[ij]);
            Tensor<double, 1> tjb_temp("tjb_temp", n_pno_[ij]);
            cg::einsum("a <- ap ; p", &tia_temp, S_pno_ij_nn_[ij_idx][i], T_ia_[i]);
            cg::einsum("b <- bp ; p", &tjb_temp, S_pno_ij_nn_[ij_idx][j], T_ia_[j]);
            cg::einsum("ab <- a ; b", 1.0, &tau, 1.0, tia_temp, tjb_temp);

            double e_ij = linear_algebra::dot(tau, L_iajb_[ij]);
            
            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }

        e_curr += singles_fock_energy();
        r_converged = fabs(r_curr1) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr2) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr3) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr4) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        // Full-quadruples energy in the T_CUT_TNO_FULL/T_CUT_QNO_FULL spaces.
        e_lccsdtq_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        outfile->Printf("  @LCCSDTQ iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %10.3e %8.2f\n", iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2, r_curr3, r_curr4, iter_elapsed);

        ++iteration;

        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }
}

double DLPNOCCSDTQ::compute_energy() { return DLPNOCCSD::compute_energy(); }

double DLPNOCCSDTQ::compute_orbital_reference_energy() {
    DLPNOCCSDT::compute_orbital_reference_energy();
    if (brueckner_reference_rank_ == 4) {
        compute_quadruples_correction_energy();
        compute_full_quadruples_energy();
    }
    return scalar_variable("CURRENT ENERGY");
}

void DLPNOCCSDTQ::post_ccsd_correction(DLPNOCCSDPhase phase) {
    if (brueckner_reference_rank_ < 4) {
        DLPNOCCSDT_Q::post_ccsd_correction(phase);
        compute_full_quadruples_energy();
    }
}

double DLPNOCCSDTQ::compute_full_quadruples_energy() {

    require_converged_brueckner_reference(4, "CCSDTQ");
    timer_on("DLPNO-CCSDTQ");

    print_header();

    // Build the XPNOs used to evaluate the projected T_mnkl contractions of
    // main-text Eqs. (83)--(85).
    double xpno_tolerance = options_.get_double("T_CUT_XPNO");
    xpno_transform(xpno_tolerance);

    timer_on("DLPNO-CCSDTQ : Estimate Memory");
    estimate_memory();
    timer_off("DLPNO-CCSDTQ : Estimate Memory");

    // estimate_memory() may activate disk-backed QNO integrals, so open the Einsums 2.0
    // .etn tensor store only after the effective storage policy is known.
    if (disk_qno_integrals_) {
        qno_ints_etn_.open_write(dlpno_etn_scratch_path("dlpno_qno_ints", PSIF_DLPNO_QIA_QNO, this));
    }

    try {
        timer_on("DLPNO-CCSDTQ : Compute Integrals");
        compute_integrals();
        timer_off("DLPNO-CCSDTQ : Compute Integrals");

        // Compute DLPNO-CCSDTQ energy
        timer_on("DLPNO-CCSDTQ : LCCSDTQ iterations");
        lccsdtq_iterations();
        timer_off("DLPNO-CCSDTQ : LCCSDTQ iterations");
    } catch (...) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_.cleanup();
        qno_ints_etn_.cleanup();
        throw;
    }

    // Remove Einsums .etn integral stores.
    pno_qia_etn_.cleanup();
    pno_qab_etn_.cleanup();
    tno_ints_etn_.cleanup();
    qno_ints_etn_.cleanup();

    timer_off("DLPNO-CCSDTQ");

    double e_scf = reference_energy_;
    double e_ccsdtq_corr = e_lccsdtq_ + de_lccsdt_q_screened_ +
                           de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsdtq_total = e_scf + e_ccsdtq_corr;

    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDTQ CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CCSDTQ TOTAL ENERGY", e_ccsdtq_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdtq_total);
    set_scalar_variable("Q CORRECTION ENERGY",
                        e_ccsdtq_total - variables_["CCSDT TOTAL ENERGY"]);

    print_results();

    return e_ccsdtq_total;
}

void DLPNOCCSDTQ::print_results() {
    const int naocc = i_j_to_ij_.size();
    double t1_diagnostic = 0.0;
#pragma omp parallel for reduction(+ : t1_diagnostic)
    for (int i = 0; i < naocc; ++i) {
        t1_diagnostic += linear_algebra::dot(T_ia_[i], T_ia_[i]);
    }
    t1_diagnostic = std::sqrt(t1_diagnostic / (2.0 * naocc));
    outfile->Printf("\n  T1 Diagnostic: %8.8f \n", t1_diagnostic);
    set_scalar_variable("CC T1 DIAGNOSTIC", t1_diagnostic);

    const double total_correlation =
        e_lccsdtq_ + de_lccsdt_q_screened_ + de_lccsd_t_screened_ + de_weak_ +
        de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdtq_minus_ccsdt = total_energy - variables_["CCSDT TOTAL ENERGY"];
    const double ccsdtq_minus_ccsdt_q = total_energy - variables_["CCSDT(Q) TOTAL ENERGY"];

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDTQ Correlation Energy: %16.12f \n", total_correlation);
    outfile->Printf("    LCCSDTQ Correlation Energy:           %16.12f \n", e_lccsdtq_);
    outfile->Printf("    Screened Triplets Contribution:       %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("    Screened Quadruplets Contribution:    %16.12f \n", de_lccsdt_q_screened_);
    outfile->Printf("    CCSDTQ - CCSDT Energy:                %16.12f \n", ccsdtq_minus_ccsdt);
    outfile->Printf("    CCSDTQ - CCSDT(Q) Energy:             %16.12f \n", ccsdtq_minus_ccsdt_q);
    outfile->Printf("\n\n  @Total DLPNO-CCSDTQ Energy: %16.12f \n", total_energy);
}

} // namespace dlpno
} // namespace psi
