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
#include <cstring>
#include <ctime>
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
                                           const SharedMatrix& X, int dim_old,
                                           int dim_new) {
    return matmul_4d_permuted(A, X, dim_old, dim_new, 0, 1, 2, 3);
}

const char* DLPNOCCSDT_Q::quadruples_perm_order(int i, int j, int k, int l) {
    // Match the historical first-match tie-breaking over permutations 1..23
    // (skipping identity unless strictly i < j < k < l).
    const std::array<int, 4> occ = {i, j, k, l};
    for (size_t idx = 1; idx < quadruple_permutations_.size(); ++idx) {
        const auto [p0, p1, p2, p3] = quadruple_permutations_[idx];
        if (occ[p0] <= occ[p1] && occ[p1] <= occ[p2] && occ[p2] <= occ[p3]) {
            return quadruple_perm_labels_[idx];
        }
    }
    return quadruple_perm_labels_[0];
}

Tensor<double, 4> DLPNOCCSDT_Q::matmul_4d_permuted(
    const Tensor<double, 4>& A, const SharedMatrix& X, int dim_old, int dim_new,
    int i, int j, int k, int l) {
    // Transform A'[a,b,c,d] = A[I,J,K,L] X[a,I] X[b,J] X[c,K] X[d,L] via cyclic
    // left-shifts so every step dispatches to a single contiguous BLAS DGEMM (X * T^T).
    TensorView<double, 2> Xview(X->get_pointer(), Dim<2>{dim_new, dim_old});

    Tensor<double, 4> t1("rank4_transform_1", dim_new, dim_old, dim_old, dim_old);
    cg::einsum("dIJK <- dL ; IJKL", &t1, Xview, A);

    Tensor<double, 4> t2("rank4_transform_2", dim_new, dim_new, dim_old, dim_old);
    cg::einsum("cdIJ <- cK ; dIJK", &t2, Xview, t1);
    t1 = Tensor<double, 4>("released", 0, 0, 0, 0);

    Tensor<double, 4> t3("rank4_transform_3", dim_new, dim_new, dim_new, dim_old);
    cg::einsum("bcdI <- bJ ; cdIJ", &t3, Xview, t2);
    t2 = Tensor<double, 4>("released", 0, 0, 0, 0);

    Tensor<double, 4> result("rank4_transform_result", dim_new, dim_new, dim_new, dim_new);
    cg::einsum("abcd <- aI ; bcdI", &result, Xview, t3);
    t3 = Tensor<double, 4>("released", 0, 0, 0, 0);

    const char* src = quadruples_perm_order(i, j, k, l);
    if (src == quadruple_perm_labels_[0]) return result;
    Tensor<double, 4> permuted("rank4_transform_perm", dim_new, dim_new, dim_new, dim_new);
    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + src), &permuted, result);
    return permuted;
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

    std::vector<SharedMatrix> D_ij_list(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];

        SharedMatrix D_ij = linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], false, true);
        D_ij->add(linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], true, false));
        if (i == j) D_ij->scale(0.5);

        D_ij_list[ij] = D_ij;
    }

    std::vector<double> occ_qno(n_lmo_quadruplets, 0.0);
    std::vector<double> trace_qno(n_lmo_quadruplets, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        int ij = i_j_to_ij_[i][j], ik = i_j_to_ij_[i][k], il = i_j_to_ij_[i][l], 
            jk = i_j_to_ij_[j][k], jl = i_j_to_ij_[j][l], kl = i_j_to_ij_[k][l];

        // number of PAOs in the triplet domain (before removing linear dependencies)

        // number of auxiliary basis in the domain

        //                                          //
        // ==> Canonicalize PAOs of quadruplet ijkl <== //
        //                                          //

        auto S_pao_ijkl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);
        auto F_pao_ijkl = submatrix_rows_and_cols(*F_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);

        SharedMatrix X_pao_ijkl;
        SharedVector e_pao_ijkl;
        std::tie(X_pao_ijkl, e_pao_ijkl) = orthocanonicalizer(S_pao_ijkl, F_pao_ijkl);

        F_pao_ijkl = linalg::triplet(X_pao_ijkl, F_pao_ijkl, X_pao_ijkl, true, false, false);

        // number of PAOs in the domain after removing linear dependencies

        // S_ijkl partially transformed overlap matrix
        std::vector<int> pair_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], merge_lists(lmo_to_paos_[k], lmo_to_paos_[l])));
        auto S_ijkl = submatrix_rows_and_cols(*S_pao_, pair_ext_domain, lmoquadruplet_to_paos_[ijkl]);
        S_ijkl = linalg::doublet(S_ijkl, X_pao_ijkl, false, false);

        //                                           //
        // ==> Canonical PAOs  to Canonical QNOs <== //
        //                                           //

        size_t nvir_ijkl = F_pao_ijkl->rowspi(0);

        // Project pair densities into combined PAO space of ijkl
        std::vector<int> ij_index = index_list(pair_ext_domain, lmopair_to_paos_[ij]);
        auto S_ij = linalg::doublet(X_pno_[ij], submatrix_rows(*S_ijkl, ij_index), true, false);
        auto D_ij = linalg::triplet(S_ij, D_ij_list[ij], S_ij, true, false, false);

        std::vector<int> ik_index = index_list(pair_ext_domain, lmopair_to_paos_[ik]);
        auto S_ik = linalg::doublet(X_pno_[ik], submatrix_rows(*S_ijkl, ik_index), true, false);
        auto D_ik = linalg::triplet(S_ik, D_ij_list[ik], S_ik, true, false, false);

        std::vector<int> il_index = index_list(pair_ext_domain, lmopair_to_paos_[il]);
        auto S_il = linalg::doublet(X_pno_[il], submatrix_rows(*S_ijkl, il_index), true, false);
        auto D_il = linalg::triplet(S_il, D_ij_list[il], S_il, true, false, false);

        std::vector<int> jk_index = index_list(pair_ext_domain, lmopair_to_paos_[jk]);
        auto S_jk = linalg::doublet(X_pno_[jk], submatrix_rows(*S_ijkl, jk_index), true, false);
        auto D_jk = linalg::triplet(S_jk, D_ij_list[jk], S_jk, true, false, false);

        std::vector<int> jl_index = index_list(pair_ext_domain, lmopair_to_paos_[jl]);
        auto S_jl = linalg::doublet(X_pno_[jl], submatrix_rows(*S_ijkl, jl_index), true, false);
        auto D_jl = linalg::triplet(S_jl, D_ij_list[jl], S_jl, true, false, false);

        std::vector<int> kl_index = index_list(pair_ext_domain, lmopair_to_paos_[kl]);
        auto S_kl = linalg::doublet(X_pno_[kl], submatrix_rows(*S_ijkl, kl_index), true, false);
        auto D_kl = linalg::triplet(S_kl, D_ij_list[kl], S_kl, true, false, false);

        // Construct the six-pair quadruplet density of manuscript Eq. (41).
        auto D_ijkl = D_ij->clone();
        D_ijkl->add(D_ik);
        D_ijkl->add(D_il);
        D_ijkl->add(D_jk);
        D_ijkl->add(D_jl);
        D_ijkl->add(D_kl);
        D_ijkl->scale(1.0 / 6.0);

        // Diagonalization of quadruplet density gives QNOs (in basis of LMO's virtual domain)
        // as well as QNO occ numbers
        auto X_qno_ijkl = std::make_shared<Matrix>("eigenvectors", nvir_ijkl, nvir_ijkl);
        Vector qno_occ("eigenvalues", nvir_ijkl);
        D_ijkl->diagonalize(*X_qno_ijkl, qno_occ, descending);

        // The pair-density sum is positive semidefinite. Treat negative
        // eigenvalues as numerical noise for selection and trace statistics;
        // using their absolute values would retain the wrong leading columns.
        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_ijkl; ++a) {
            occ_total += std::max(0.0, qno_occ.get(a));
        }

        double qno_cutoff = use_tuple_cutoffs ? qno_cutoff_[ijkl] : t_cut_qno;
        if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

        const size_t minimum_qnos =
            std::min(nvir_ijkl, static_cast<size_t>(std::max(1, min_qnos)));
        size_t nvir_ijkl_final = minimum_qnos;
        while (nvir_ijkl_final < nvir_ijkl && qno_occ.get(nvir_ijkl_final) >= qno_cutoff) {
            ++nvir_ijkl_final;
        }

        double occ_curr = 0.0;
        for (size_t a = 0; a < nvir_ijkl_final; ++a) {
            occ_curr += std::max(0.0, qno_occ.get(a));
        }

        Dimension zero(1);
        Dimension dim_final(1);
        dim_final.fill(static_cast<int>(nvir_ijkl_final));

        // This transformation gives orbitals that are orthonormal but not canonical
        X_qno_ijkl = X_qno_ijkl->get_block({zero, X_qno_ijkl->rowspi()}, {zero, dim_final});
        qno_occ = qno_occ.get_block({zero, dim_final});

        SharedMatrix qno_canon;
        SharedVector e_qno_ijkl;
        std::tie(qno_canon, e_qno_ijkl) = canonicalizer(X_qno_ijkl, F_pao_ijkl);

        X_qno_ijkl = linalg::doublet(X_qno_ijkl, qno_canon, false, false);
        X_qno_ijkl = linalg::doublet(X_pao_ijkl, X_qno_ijkl, false, false);

        X_qno_[ijkl] = X_qno_ijkl;
        e_qno_[ijkl] = e_qno_ijkl;
        n_qno_[ijkl] = X_qno_ijkl->colspi(0);
        occ_qno[ijkl] = std::max(0.0, qno_occ.get(n_qno_[ijkl] - 1));
        trace_qno[ijkl] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;
    }

    int qno_count_total = 0, qno_count_min = C_pao_->colspi(0), qno_count_max = 0;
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
            if (schur_ && lambda_requested_) retained_lower_rank_memory += lambda_iajb_large_[ij]->size(0);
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

    std::time_t time_start = std::time(nullptr);
    std::time_t time_lap = std::time(nullptr);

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

        // (Q_ijkl | i m_ijkl), Eq. (47)
        auto q_io = std::make_shared<Matrix>(naux_ijkl, nlmo_ijkl);
        auto q_jo = std::make_shared<Matrix>(naux_ijkl, nlmo_ijkl);
        auto q_ko = std::make_shared<Matrix>(naux_ijkl, nlmo_ijkl);
        auto q_lo = std::make_shared<Matrix>(naux_ijkl, nlmo_ijkl);

        // (Q_ijkl | i a_ijkl), Eq. (48)
        auto q_iv = std::make_shared<Matrix>(naux_ijkl, npao_ijkl);
        auto q_jv = std::make_shared<Matrix>(naux_ijkl, npao_ijkl);
        auto q_kv = std::make_shared<Matrix>(naux_ijkl, npao_ijkl);
        auto q_lv = std::make_shared<Matrix>(naux_ijkl, npao_ijkl);

        // (Q_ijkl | m_ijkl e_ijkl) and (Q_ijkl | a_ijkl b_ijkl), Eqs. (49)-(50)
        auto q_ov = std::make_shared<Matrix>(naux_ijkl, nlmo_ijkl * nqno_ijkl);
        auto q_vv = std::make_shared<Matrix>(naux_ijkl, nqno_ijkl * nqno_ijkl);

        for (int q_ijkl = 0; q_ijkl < naux_ijkl; q_ijkl++) {
            const int q = lmoquadruplet_to_ribfs_[ijkl][q_ijkl];
            const int centerq = ribasis_->function_to_center(q);

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                (*q_io)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_jo)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_ko)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_lo)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_lmos_ext_dense_[centerq][m]);
            }

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                (*q_iv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_jv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_kv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_lv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_paos_ext_dense_[centerq][u]);
            }

            // More expensive integrals
            auto q_ov_tmp = std::make_shared<Matrix>(nlmo_ijkl, npao_ijkl);

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                    int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                    (*q_ov_tmp)(m_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][m], riatom_to_paos_ext_dense_[centerq][u]);
                }
            }
            q_ov_tmp = linalg::doublet(q_ov_tmp, X_qno_[ijkl], false, false);
            ::memcpy(&(*q_ov)(q_ijkl, 0), &(*q_ov_tmp)(0, 0), nlmo_ijkl * nqno_ijkl * sizeof(double));

            auto q_vv_tmp = std::make_shared<Matrix>(npao_ijkl, npao_ijkl);

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                for (int v_ijkl = 0; v_ijkl < npao_ijkl; ++v_ijkl) {
                    int v = lmoquadruplet_to_paos_[ijkl][v_ijkl];
                    int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx == -1) continue;
                    (*q_vv_tmp)(u_ijkl, v_ijkl) = (*qab_[q])(uv_idx, 0);
                } // end v_ijk
            } // end u_ijk
            q_vv_tmp = linalg::triplet(X_qno_[ijkl], q_vv_tmp, X_qno_[ijkl], true, false, false);
            ::memcpy(&(*q_vv)(q_ijkl, 0), &(*q_vv_tmp)(0, 0), nqno_ijkl * nqno_ijkl * sizeof(double));
        }

        q_iv = linalg::doublet(q_iv, X_qno_[ijkl]);
        q_jv = linalg::doublet(q_jv, X_qno_[ijkl]);
        q_kv = linalg::doublet(q_kv, X_qno_[ijkl]);
        q_lv = linalg::doublet(q_lv, X_qno_[ijkl]);

        // Multiply by (P|Q)^{-1/2}
        auto metric_inverse_sqrt =
            submatrix_rows_and_cols(*full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
        metric_inverse_sqrt->power(-0.5, 1.0e-14);

        q_io = linalg::doublet(metric_inverse_sqrt, q_io);
        q_jo = linalg::doublet(metric_inverse_sqrt, q_jo);
        q_ko = linalg::doublet(metric_inverse_sqrt, q_ko);
        q_lo = linalg::doublet(metric_inverse_sqrt, q_lo);
        q_iv = linalg::doublet(metric_inverse_sqrt, q_iv);
        q_jv = linalg::doublet(metric_inverse_sqrt, q_jv);
        q_kv = linalg::doublet(metric_inverse_sqrt, q_kv);
        q_lv = linalg::doublet(metric_inverse_sqrt, q_lv);
        q_ov = linalg::doublet(metric_inverse_sqrt, q_ov);
        q_vv = linalg::doublet(metric_inverse_sqrt, q_vv);
        metric_inverse_sqrt.reset();

        // Zero-copy views over the DF matrices (kept alive through this quadruplet scope).
        std::array<int, 4> ijkl_list = {i, j, k, l};
        std::array<TensorView<double, 2>, 4> q_io_list = {
            TensorView<double, 2>(q_io->get_pointer(), Dim<2>{naux_ijkl, nlmo_ijkl}),
            TensorView<double, 2>(q_jo->get_pointer(), Dim<2>{naux_ijkl, nlmo_ijkl}),
            TensorView<double, 2>(q_ko->get_pointer(), Dim<2>{naux_ijkl, nlmo_ijkl}),
            TensorView<double, 2>(q_lo->get_pointer(), Dim<2>{naux_ijkl, nlmo_ijkl}),
        };
        std::array<TensorView<double, 2>, 4> q_iv_list = {
            TensorView<double, 2>(q_iv->get_pointer(), Dim<2>{naux_ijkl, nqno_ijkl}),
            TensorView<double, 2>(q_jv->get_pointer(), Dim<2>{naux_ijkl, nqno_ijkl}),
            TensorView<double, 2>(q_kv->get_pointer(), Dim<2>{naux_ijkl, nqno_ijkl}),
            TensorView<double, 2>(q_lv->get_pointer(), Dim<2>{naux_ijkl, nqno_ijkl}),
        };
        TensorView<double, 3> q_ov_ein(q_ov->get_pointer(), Dim<3>{naux_ijkl, nlmo_ijkl, nqno_ijkl});
        TensorView<double, 3> q_vv_ein(q_vv->get_pointer(), Dim<3>{naux_ijkl, nqno_ijkl, nqno_ijkl});

        constexpr int n_occupied_positions = 4;
        QuadrupletEnergyIntermediates energy_intermediates;

        // Algorithm 1 intermediates for canonical Eq. (19), term 1
        for (int idx = 0; idx < n_occupied_positions; ++idx) {
            energy_intermediates.K_iabe[idx] = Tensor<double, 3>("(ia|be)", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            cg::einsum("abe <- Qa ; Qbe", &energy_intermediates.K_iabe[idx], q_iv_list[idx], q_vv_ein);
        }


        // Algorithm 1 intermediates reused by the [Q] and (Q) energies, Eqs. (25)-(26)
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            int i = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                int j = ijkl_list[j_idx];
                int ij = i_j_to_ij_[i][j], ij_idx = pair_position(i_idx, j_idx);

                energy_intermediates.K_iajb[ij_idx] = Tensor<double, 2>("K_iajb", nqno_ijkl, nqno_ijkl);
                cg::einsum("ab <- Qa ; Qb", &energy_intermediates.K_iajb[ij_idx], q_iv_list[i_idx], q_iv_list[j_idx]);

                energy_intermediates.U_iajb[ij_idx] = Tensor<double, 2>("U_iajb", nqno_ijkl, nqno_ijkl);
                auto S_ijkl_ij = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]);
                S_ijkl_ij = linalg::triplet(X_qno_[ijkl], S_ijkl_ij, X_pno_[ij], true, false, false);
                // The ordered-pair dual is Lambda2/2 in place of U = 2T - T^t.
                const auto& U_ij = lambda_requested_ ? lambda_iajb_[ij] : Tt_iajb_[ij];
                auto U_ij_psi = linalg::triplet(S_ijkl_ij, U_ij, S_ijkl_ij, false, false, true);
                if (lambda_requested_) U_ij_psi->scale(0.5);
                ::memcpy(energy_intermediates.U_iajb[ij_idx].data(),
                         U_ij_psi->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }

        // => Form gamma_ijkl for all unique (i, j, k, l) permutations in quadruplet ijkl
        Tensor<double, 4> gamma_ijkl("gamma_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        gamma_ijkl.zero();

        // The six canonical-Eq. (19) families have different column-symmetry
        // stabilizers. Evaluate one representative per orbit, then apply the
        // corresponding adjoint permutation with its exact orbit multiplicity:
        // terms 1/2: (k l), term 3: (i j)(k l), term 6: (i k)(j l).
        // Terms 4/5 have a trivial stabilizer and retain all 24 representatives.
        Tensor<double, 4> gamma_ijkl_perm("gamma_ijkl_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

        // Terms 1 and 2: swapping the last two T3 columns leaves each canonicalized
        // contraction invariant, reducing both families from 24 to 12 evaluations.
        // Algorithm 1 intermediates for canonical Eq. (19), term 2
        std::array<Tensor<double, 4>, 10> T_mkl_list;
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            const int k = ijkl_list[i_idx];
            for (int j_idx = 0; j_idx < n_occupied_positions; ++j_idx) {
                const int l = ijkl_list[j_idx];

                // Form K_iajm intermediate
                const int ij_position = i_idx * n_occupied_positions + j_idx;
                energy_intermediates.K_iajm[ij_position] = Tensor<double, 2>("(ia|jm)", nqno_ijkl, nlmo_ijkl);
                cg::einsum("am <- Qa ; Qm", &energy_intermediates.K_iajm[ij_position], q_iv_list[i_idx], q_io_list[j_idx]);

                if (i_idx > j_idx) continue;

                // T_mkl = T_mlk with the last two virtual axes transposed, so only
                // the ten unordered positional pairs need an explicit transform.
                const int kl_position = pair_position(i_idx, j_idx);
                T_mkl_list[kl_position] = Tensor<double, 4>("T_mkl", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                T_mkl_list[kl_position].zero();

                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    const int mkl = domain_index(i_j_k_to_ijk_, triplet_key(m, k, l, naocc));
                    if (mkl != -1) {
                        auto S_ijkl_mkl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[mkl]);
                        S_ijkl_mkl = linalg::triplet(X_qno_[ijkl], S_ijkl_mkl, X_tno_[mkl], true, false, false);
                        auto T_mkl = matmul_3d_permuted(T_iajbkc_clone_[mkl], S_ijkl_mkl, n_tno_[mkl], n_qno_[ijkl], m, k, l);
                        ::memcpy(&T_mkl_list[kl_position](m_ijkl, 0, 0, 0), T_mkl.data(),
                                 nqno_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));
                    }
                }
            }
        }
        std::unordered_set<size_t> computed_terms_12;
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            if (k_idx > l_idx) continue;
            const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
            const size_t occupied_permutation = quadruplet_key(i, j, k, l, naocc);
            if (!computed_terms_12.insert(occupied_permutation).second) continue;

            // Term 1: (i'a|be) t_{j'k'l'}^{ecd} directly from slice of T_mkl_list
            const int j_ijkl =
                std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), j) -
                lmoquadruplet_to_lmos_[ijkl].begin();
            const int kl_position = pair_position(k_idx, l_idx);
            TensorView<double, 3> T_jkl_view = T_mkl_list[kl_position](j_ijkl, All, All, All);
            cg::einsum(k_idx <= l_idx ? cg::EinsumFormatString("abcd <- abe ; ecd")
                                      : cg::EinsumFormatString("abcd <- abe ; edc"),
                       &gamma_ijkl_perm, energy_intermediates.K_iabe[i_idx], T_jkl_view);

            // Term 2: -(i'a|j'm) t_{mk'l'}^{bcd}
            const int ij_idx = i_idx * n_occupied_positions + j_idx;
            cg::einsum("abcd <- am ; mbcd", 1.0, &gamma_ijkl_perm, -1.0,
                       energy_intermediates.K_iajm[ij_idx], T_mkl_list[kl_position]);

            add_quadruple_permutations(gamma_ijkl, gamma_ijkl_perm, ijkl_list, occupied_permutation, 1);
        }
        for (auto& tensor : T_mkl_list) {
            tensor = Tensor<double, 4>("released", 0, 0, 0, 0);
        }

        // Term 3: +(mi'|nj') t_{mk'}^{ac} t_{nl'}^{bd} (canonical Eq. (19), Algorithm 2).
        // Simultaneous exchange of the two integral/T2 branches accounts for the partner generated by (i j)(k l).
        // Algorithm 1 intermediates for canonical Eq. (19), term 3
        std::array<Tensor<double, 2>, 10> K_minj_list;
        std::array<Tensor<double, 3>, 4> T_mkac_list;
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                const int ij_position = pair_position(i_idx, j_idx);
                K_minj_list[ij_position] = Tensor<double, 2>("(mi|nj)", nlmo_ijkl, nlmo_ijkl);
                cg::einsum("mn <- Qm ; Qn", &K_minj_list[ij_position], q_io_list[i_idx], q_io_list[j_idx]);
            }
        }
        for (int idx = 0; idx < n_occupied_positions; ++idx) {
            const int i = ijkl_list[idx];
            T_mkac_list[idx] = Tensor<double, 3>("T_mkac", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            T_mkac_list[idx].zero();
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                const int mi = i_j_to_ij_[m][i];
                auto S_ijkl_mi = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mi]);
                S_ijkl_mi = linalg::triplet(X_qno_[ijkl], S_ijkl_mi, X_pno_[mi], true, false, false);
                auto T_mi = linalg::triplet(S_ijkl_mi, T_iajb_[mi], S_ijkl_mi, false, false, true);
                ::memcpy(&T_mkac_list[idx](m_ijkl, 0, 0), T_mi->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));
            }
        }
        std::unordered_set<size_t> computed_term_3;
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            if (i_idx > j_idx) continue;
            const size_t occupied_permutation =
                quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
            if (!computed_term_3.insert(occupied_permutation).second) continue;

            Tensor<double, 3> gamma_term3("gamma_term3", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            const int ij_position = pair_position(i_idx, j_idx);
            cg::einsum("nac <- mn ; mac", &gamma_term3, K_minj_list[ij_position], T_mkac_list[k_idx]);
            cg::einsum("abcd <- nac ; nbd", &gamma_ijkl_perm, gamma_term3, T_mkac_list[l_idx]);
            add_quadruple_permutations(gamma_ijkl, gamma_ijkl_perm, ijkl_list, occupied_permutation, 3);
        }
        for (auto& tensor : K_minj_list) {
            tensor = Tensor<double, 2>("released", 0, 0);
        }

        // Terms 4 and 5: -2(i'a|me) t_{k'j'}^{eb} t_{ml'}^{cd} - 2(be|mi') t_{k'j'}^{ce} t_{ml'}^{ad}.
        // Neither has a nontrivial column stabilizer; the packed T2 list avoids six duplicate transforms.
        // Algorithm 1 intermediates for canonical Eq. (19), terms 4 & 5
        std::array<Tensor<double, 3>, 4> K_iame_list;
        std::array<Tensor<double, 2>, 10> T_ijab_list;
        std::array<Tensor<double, 3>, 4> K_mibe_list;
        for (int idx = 0; idx < n_occupied_positions; ++idx) {
            K_iame_list[idx] = Tensor<double, 3>("(ia|me)", nqno_ijkl, nlmo_ijkl, nqno_ijkl);
            cg::einsum("ame <- Qa ; Qme", &K_iame_list[idx], q_iv_list[idx], q_ov_ein);
            K_mibe_list[idx] = Tensor<double, 3>("(mi|be)", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            cg::einsum("mbe <- Qm ; Qbe", &K_mibe_list[idx], q_io_list[idx], q_vv_ein);
        }
        for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
            const int i = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                const int j = ijkl_list[j_idx];
                const int ij = i_j_to_ij_[i][j];
                const int ij_position = pair_position(i_idx, j_idx);
                T_ijab_list[ij_position] = Tensor<double, 2>("T_ijab", nqno_ijkl, nqno_ijkl);

                auto S_ijkl_ij = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]);
                S_ijkl_ij = linalg::triplet(X_qno_[ijkl], S_ijkl_ij, X_pno_[ij], true, false, false);
                auto T_ij = linalg::triplet(S_ijkl_ij, T_iajb_[ij], S_ijkl_ij, false, false, true);
                ::memcpy(T_ijab_list[ij_position].data(), T_ij->get_pointer(),
                         static_cast<size_t>(nqno_ijkl) * nqno_ijkl * sizeof(double));
            }
        }
        std::unordered_set<size_t> computed_terms_45;
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            const size_t occupied_permutation =
                quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
            if (!computed_terms_45.insert(occupied_permutation).second) continue;

            const int kj_position = pair_position(k_idx, j_idx);

            Tensor<double, 3> gamma_term4("gamma_term4", nqno_ijkl, nlmo_ijkl, nqno_ijkl);
            cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("amb <- ame ; eb")
                                      : cg::EinsumFormatString("amb <- ame ; be"),
                       &gamma_term4, K_iame_list[i_idx], T_ijab_list[kj_position]);
            cg::einsum("abcd <- amb ; mcd", 0.0, &gamma_ijkl_perm, -2.0, gamma_term4, T_mkac_list[l_idx]);

            Tensor<double, 3> gamma_term5("gamma_term5", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("mbc <- mbe ; ce")
                                      : cg::EinsumFormatString("mbc <- mbe ; ec"),
                       &gamma_term5, K_mibe_list[i_idx], T_ijab_list[kj_position]);
            cg::einsum("abcd <- mad ; mbc", 1.0, &gamma_ijkl_perm, -2.0, T_mkac_list[l_idx], gamma_term5);

            add_quadruple_permutations(gamma_ijkl, gamma_ijkl_perm, ijkl_list, occupied_permutation, 4);
        }
        for (auto& tensor : K_iame_list) {
            tensor = Tensor<double, 3>("released", 0, 0, 0);
        }
        for (auto& tensor : K_mibe_list) {
            tensor = Tensor<double, 3>("released", 0, 0, 0);
        }
        for (auto& tensor : T_mkac_list) {
            tensor = Tensor<double, 3>("released", 0, 0, 0);
        }

        // Term 6: +(cf|ae) t_{i'j'}^{eb} t_{k'l'}^{fd} (canonical Eq. (19), Algorithm 2).
        std::array<int, 16> theta_use_count{};
        // Algorithm 1 theta intermediate for canonical Eq. (19), term 6.
        // Build oriented pairs lazily and release each after its final use.  A
        // quadruplet permutation never requests a diagonal positional pair, so
        // this also avoids the four unused theta blocks in the former 16-bank.
        std::array<Tensor<double, 3>, 16> theta_Qab;
        std::array<bool, 16> theta_built{};
        std::unordered_set<size_t> counted_term_6;
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            if (i_idx > k_idx) continue;
            const size_t occupied_permutation =
                quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
            if (!counted_term_6.insert(occupied_permutation).second) continue;
            ++theta_use_count[i_idx * n_occupied_positions + j_idx];
            ++theta_use_count[k_idx * n_occupied_positions + l_idx];
        }
        std::unordered_set<size_t> computed_term_6;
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
                if (theta_built[pq]) continue;
                const int p = pq / n_occupied_positions, q = pq % n_occupied_positions;
                const int ij_position = pair_position(p, q);
                theta_Qab[pq] = Tensor<double, 3>("theta_Qab", naux_ijkl, nqno_ijkl, nqno_ijkl);
                theta_built[pq] = true;
                cg::einsum(p <= q ? cg::EinsumFormatString("Qab <- Qae ; eb")
                                  : cg::EinsumFormatString("Qab <- Qae ; be"),
                           &theta_Qab[pq], q_vv_ein, T_ijab_list[ij_position]);
            }
            cg::einsum("abcd <- Qab ; Qcd", &gamma_ijkl_perm, theta_Qab[ij_idx], theta_Qab[kl_idx]);
            add_quadruple_permutations(gamma_ijkl, gamma_ijkl_perm, ijkl_list, occupied_permutation, 6);

            if (--theta_use_count[ij_idx] == 0) {
                theta_Qab[ij_idx] = Tensor<double, 3>("released", 0, 0, 0);
                theta_built[ij_idx] = false;
            }
            if (--theta_use_count[kl_idx] == 0) {
                theta_Qab[kl_idx] = Tensor<double, 3>("released", 0, 0, 0);
                theta_built[kl_idx] = false;
            }
        }
        for (auto& tensor : T_ijab_list) {
            tensor = Tensor<double, 2>("released", 0, 0);
        }
        for (auto& tensor : theta_Qab) {
            tensor = Tensor<double, 3>("released", 0, 0, 0);
        }

        gamma_ijkl *= 0.5;

        // Initial semicanonical T4 amplitudes, canonical Eq. (20) and Algorithm 2.
        Tensor<double, 4> T_ijkl("T_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        T_ijkl.zero();

        for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
            for (int b_ijkl = 0; b_ijkl < nqno_ijkl; ++b_ijkl) {
                for (int c_ijkl = 0; c_ijkl < nqno_ijkl; ++c_ijkl) {
                    for (int d_ijkl = 0; d_ijkl < nqno_ijkl; ++d_ijkl) {
                        (T_ijkl)(a_ijkl, b_ijkl, c_ijkl, d_ijkl) = (gamma_ijkl)(a_ijkl, b_ijkl, c_ijkl, d_ijkl) / 
                            ((*F_lmo_)(i,i) + (*F_lmo_)(j,j) + (*F_lmo_)(k,k) + (*F_lmo_)(l,l) - (*e_qno_[ijkl])(a_ijkl) 
                            - (*e_qno_[ijkl])(b_ijkl) - (*e_qno_[ijkl])(c_ijkl) - (*e_qno_[ijkl])(d_ijkl));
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
            std::time_t time_curr = std::time(nullptr);
            int time_elapsed = (int) time_curr - (int) time_lap;
            if (time_elapsed > 60) {
                outfile->Printf("  Time Elapsed from last checkpoint %4d (s), Progress %2d %%, Amplitudes for (%6d / %6d) Quadruplets Computed\n", time_elapsed, 
                                    (100 * ijkl_sorted) / n_lmo_quadruplets, ijkl_sorted, n_lmo_quadruplets);
                time_lap = std::time(nullptr);
            }
        } // end thread
    } // end [Q0]

    std::time_t time_stop = std::time(nullptr);
    int time_elapsed = (int) time_stop - (int) time_start;
    outfile->Printf("    Computation of T4 amplitudes complete!!! Time Elapsed: %4d seconds\n\n", time_elapsed);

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
    auto F = linalg::doublet(submatrix_rows_and_cols(*F_lmo_pao_,
        std::vector<int>{i, j, k, l}, lmoquadruplet_to_paos_[ijkl]), X_qno_[ijkl]);
    if (F->absmax() == 0.0) return 0.0;

    Tensor<double, 4> spin_trace("Spin trace of T4 for F_ov left moment", nq, nq, nq, nq);
    spin_trace.zero();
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
    double energy = 0.0;
    for (int omitted = 0; omitted < 4; ++omitted) {
        if (omitted && occupied[omitted] == occupied[omitted - 1]) continue;
        std::array<int, 3> triple{};
        for (int p = 0, q = 0; p < 4; ++p) if (p != omitted) triple[q++] = occupied[p];
        const size_t key = triplet_key(triple[0], triple[1], triple[2], i_j_to_ij_.size());
        const int ijk = domain_index(i_j_k_to_ijk_, key);
        if (ijk == -1) continue;
        auto S = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ijk]);
        S = linalg::triplet(X_qno_[ijkl], S, X_tno_[ijk], true, false, false);
        const auto& L3 = lambda_requested_ ? L_iajbkc_q_ : T_iajbkc_clone_;
        auto T3 = matmul_3d_permuted(L3[ijk], S, n_tno_[ijk], nq, triple[0], triple[1], triple[2]);
        TensorView<double, 1> f(F->pointer()[omitted], Dim<1>{nq});
        Tensor<double, 3> reduced("F_ov T4", nq, nq, nq);
        const char* trace_order = quadruples_perm_order(triple[0], triple[1], triple[2], occupied[omitted]);
        cg::einsum(cg::EinsumFormatString(std::string("abc <- ") + trace_order + " ; d"), &reduced, spin_trace, f);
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
    Tensor<double, 2> q5_reduced("q5_reduced", nqno_ijkl, nqno_ijkl);
    Tensor<double, 4> T_bar("T_bar", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
    Tensor<double, 4> T_tilde("T_tilde", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
    Tensor<double, 4> T_work("T_work", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
    Tensor<double, 2> alpha_ijm_buffer("alpha_ijm_buffer", nqno_ijkl, nlmo_ijkl);
    Tensor<double, 2> beta_ijm_buffer("beta_ijm_buffer", nqno_ijkl, nlmo_ijkl);
    Tensor<double, 3> T_dce("T_dce", nqno_ijkl, nqno_ijkl, nqno_ijkl);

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
            auto S_ijkl_ijm = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ijm]);
            S_ijkl_ijm = linalg::triplet(X_qno_[ijkl], S_ijkl_ijm, X_tno_[ijm], true, false, false);
            const auto& L3 = lambda_requested_ ? L_iajbkc_q_ : T_iajbkc_clone_;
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

            Tensor<double, 4> T_ijkl = quadruples_permuter(T4, i, j, k, l);
            const bool ij_rev = i_idx > j_idx;
            const bool kl_rev = k_idx > l_idx;
            const Tensor<double, 2>& K_ij_stored = intermediates.K_iajb[pair_position(i_idx, j_idx)];
            const Tensor<double, 2>& U_kl_stored = intermediates.U_iajb[pair_position(k_idx, l_idx)];

            // Fifth-order [Q] contribution: canonical Eq. (25), DLPNO Algorithm 3.
            // Column symmetry gives stabilizers of order 2, 1, and 4 for the
            // three displayed contractions, respectively. For a distinct-index
            // quadruplet this reduces 72 primitive evaluations to 12 + 24 + 6 = 42.
            cg::permute(ij_rev ? cg::PermuteFormatString("ab <- ba") : cg::PermuteFormatString("ab <- ab"), 0.0, &L_ij,  2.0, K_ij_stored);
            cg::permute(ij_rev ? cg::PermuteFormatString("ab <- ab") : cg::PermuteFormatString("ab <- ba"), 1.0, &L_ij, -1.0, K_ij_stored);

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

            cg::einsum(kl_rev ? cg::EinsumFormatString("ac <- abcd ; db") : cg::EinsumFormatString("ac <- abcd ; bd"),
                       &q5_reduced, T_ijkl, U_kl_stored);
            e_perm_energy[ijkl_idx] -= 2.0 * linear_algebra::dot(q5_reduced, L_ij);

            if (evaluate_q5_cross) {
                const cg::EinsumFormatString cross_spec =
                    ij_rev ? (kl_rev ? cg::EinsumFormatString("dc <- abcd ; ba") : cg::EinsumFormatString("dc <- abcd ; ab"))
                           : (kl_rev ? cg::EinsumFormatString("cd <- abcd ; ba") : cg::EinsumFormatString("cd <- abcd ; ab"));
                cg::einsum(cross_spec, &q5_reduced, T_ijkl, U_kl_stored);
                e_perm_energy[ijkl_idx] += q5_cross_multiplicity * linear_algebra::dot(q5_reduced, K_ij_stored);
            }

            if (evaluate_q5_pair) {
                cg::einsum(kl_rev ? cg::EinsumFormatString("ab <- abcd ; dc") : cg::EinsumFormatString("ab <- abcd ; cd"),
                           &q5_reduced, T_ijkl, U_kl_stored);
                e_perm_energy[ijkl_idx] += q5_pair_multiplicity * linear_algebra::dot(q5_reduced, L_ij);
            }

            // Canonical Eqs. (27)-(28), DLPNO Algorithm 4: form T_bar and T_tilde in-place.
            // bar{t}_{ijkl}^{abcd} = -2t_{ijkl}^{abcd} - t_{ijkl}^{cdab} + t_{ijkl}^{bacd}
            cg::permute("abcd <- abcd", 0.0, &T_bar, -2.0, T_ijkl);
            cg::permute("abcd <- cdab", 1.0, &T_bar, -1.0, T_ijkl);
            cg::permute("abcd <- bacd", 1.0, &T_bar,  1.0, T_ijkl);

            // tilde{t}_{ijkl}^{abcd} = 2t_{ijkl}^{dbac} - t_{ijkl}^{bdac} + 2t_{ijkl}^{cbda} - t_{ijkl}^{bcda}
            cg::permute("abcd <- dbac", 0.0, &T_tilde,  2.0, T_ijkl);
            cg::permute("abcd <- cbda", 1.0, &T_tilde,  2.0, T_ijkl);
            cg::permute("abcd <- bdac", 1.0, &T_tilde, -1.0, T_ijkl);
            cg::permute("abcd <- bcda", 1.0, &T_tilde, -1.0, T_ijkl);

            // Alpha and beta contractions (canonical Eqs. (29)-(30), Algorithm 4):
            // 2 - P_{cd} contributions directly in K_iajm's (d, m) layout.
            const cg::EinsumFormatString ijm_spec = ij_rev ? cg::EinsumFormatString("dm <- mbac ; abcd")
                                                           : cg::EinsumFormatString("dm <- mabc ; abcd");
            cg::permute("abcd <- abcd", 0.0, &T_work,  2.0, T_bar);
            cg::permute("abcd <- abdc", 1.0, &T_work, -1.0, T_bar);
            cg::einsum(ijm_spec, &alpha_ijm_buffer, T_ijm_pair, T_work);

            cg::permute("abcd <- abcd", 0.0, &T_work,  2.0, T_tilde);
            cg::permute("abcd <- abdc", 1.0, &T_work, -1.0, T_tilde);
            cg::einsum(ijm_spec, &beta_ijm_buffer, T_ijm_pair, T_work);

            e_perm_energy[ijkl_idx] += 2.0 * (
                linear_algebra::dot(alpha_ijm_buffer, intermediates.K_iajm[l_idx * n_occupied_positions + k_idx]) +
                linear_algebra::dot(beta_ijm_buffer,  intermediates.K_iajm[k_idx * n_occupied_positions + l_idx]));

            // 2 - P_{kl} contributions: combine (-4 T_bar + 2 T_tilde) and (2 T_bar - 4 T_tilde)
            // before contracting with T_ijk and T_ijl, halving the O(v^5) work and contracting
            // directly into K_iabe's (d, c, e) layout.
            const int k_ijkl = std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), k) - lmoquadruplet_to_lmos_[ijkl].begin();
            const int l_ijkl = std::find(lmoquadruplet_to_lmos_[ijkl].begin(), lmoquadruplet_to_lmos_[ijkl].end(), l) - lmoquadruplet_to_lmos_[ijkl].begin();
            TensorView<double, 3> T_ijk_view = T_ijm_pair(k_ijkl, All, All, All);
            TensorView<double, 3> T_ijl_view = T_ijm_pair(l_ijkl, All, All, All);
            const cg::EinsumFormatString dce_spec = ij_rev ? cg::EinsumFormatString("dce <- abcd ; bae")
                                                           : cg::EinsumFormatString("dce <- abcd ; abe");

            cg::permute("abcd <- abcd", 0.0, &T_work, -4.0, T_bar);
            cg::permute("abcd <- abcd", 1.0, &T_work,  2.0, T_tilde);
            cg::einsum(dce_spec, &T_dce, T_work, T_ijk_view);
            e_perm_energy[ijkl_idx] += linear_algebra::dot(T_dce, intermediates.K_iabe[l_idx]);

            cg::permute("abcd <- abcd", 0.0, &T_work,  2.0, T_bar);
            cg::permute("abcd <- abcd", 1.0, &T_work, -4.0, T_tilde);
            cg::einsum(dce_spec, &T_dce, T_work, T_ijl_view);
            e_perm_energy[ijkl_idx] += linear_algebra::dot(T_dce, intermediates.K_iabe[k_idx]);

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
        // RMS residual for each LMO quadruplet, used to assess convergence.
        std::vector<double> R_iajbkcld_rms(n_lmo_quadruplets, 0.0);

        std::time_t time_start = std::time(nullptr);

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

                        if (l != m && ijkm != -1 && std::fabs((*F_lmo_)(l, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[ijkm]);
                        }

                        if (k != m && ijml != -1 && std::fabs((*F_lmo_)(k, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[ijml]);
                        }

                        if (j != m && imkl != -1 && std::fabs((*F_lmo_)(j, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[imkl]);
                        }

                        if (i != m && mjkl != -1 && std::fabs((*F_lmo_)(i, m)) >= f_cut) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[mjkl]);
                        }
                    }
                    auto S_ijkl = submatrix_rows_and_cols(*S_pao_, quadruplet_ext_domain, lmoquadruplet_to_paos_[ijkl]);
                    S_ijkl = linalg::doublet(S_ijkl, X_qno_[ijkl], false, false);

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
                                        ((*e_qno_[ijkl])(a_ijkl) + (*e_qno_[ijkl])(b_ijkl) + (*e_qno_[ijkl])(c_ijkl) + (*e_qno_[ijkl])(d_ijkl)
                                            - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k) - (*F_lmo_)(l, l));
                                } // end d_ijkl
                            } // end c_ijkl
                        } // end b_ijkl
                    } // end a_ijkl

                    for (int m = 0; m < naocc; ++m) {
                        // -F_lm T_ijkm - F_km T_ijml - F_jm T_imkl - F_im T_mjkl
                        for (int p = 3; p >= 0; --p) {
                            std::array<int, 4> occ = {i, j, k, l};
                            const int ip = occ[p];
                            if (ip == m || std::fabs((*F_lmo_)(ip, m)) < f_cut) continue;
                            occ[p] = m;
                            const auto& [u, v, w, x] = occ;
                            const int uvwx = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(u, v, w, x, naocc));
                            if (uvwx == -1) continue;
                            auto paos_uvwx = index_list(quadruplet_ext_domain, lmoquadruplet_to_paos_[uvwx]);
                            SharedMatrix S_ijkl_uvwx =
                                linalg::doublet(submatrix_rows(*S_ijkl, paos_uvwx), X_qno_[uvwx], true, false);
                            // A neighboring color is read-only throughout this step.
                            Tensor<double, 4> T_disk;
                            if (write_quadruples_intermediates_) T_disk = load_quadruples_tensor("T4", uvwx);
                            const auto& T_uvwx = write_quadruples_intermediates_ ? T_disk : T_iajbkcld_[uvwx];
                            auto T_ijkl_uvwx = matmul_4d_permuted(T_uvwx, S_ijkl_uvwx, n_qno_[uvwx], nqno_ijkl, u, v, w, x);
                            T_ijkl_uvwx *= (*F_lmo_)(ip, m);
                            R_ijkl -= T_ijkl_uvwx;
                        }
                    }

                    // => Update T4 Amplitudes <= //
                    for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
                        for (int b_ijkl = 0; b_ijkl < nqno_ijkl; ++b_ijkl) {
                            for (int c_ijkl = 0; c_ijkl < nqno_ijkl; ++c_ijkl) {
                                for (int d_ijkl = 0; d_ijkl < nqno_ijkl; ++d_ijkl) {
                                    T_ijkl(a_ijkl, b_ijkl, c_ijkl, d_ijkl) -= R_ijkl(a_ijkl, b_ijkl, c_ijkl, d_ijkl) /
                                        ((*e_qno_[ijkl])(a_ijkl) + (*e_qno_[ijkl])(b_ijkl) + (*e_qno_[ijkl])(c_ijkl) + (*e_qno_[ijkl])(d_ijkl)
                                            - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k) - (*F_lmo_)(l, l));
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

        std::time_t time_stop = std::time(nullptr);

        outfile->Printf("  @LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8d\n", lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, (int)time_stop - (int)time_start);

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
            lambda_iajb_.resize(n_pno_.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int ij = 0; ij < n_pno_.size(); ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                auto& L = lambda_iajb_[ij];
                L = Tt_iajb_[ij]->clone();
                L->scale(2.0);
                if (i_j_to_ij_strong_[i][j] < 0) continue;
                auto delta = lambda_iajb_large_[ij]->clone();
                delta->axpy(-2.0, Tt_iajb_large_[ij]);
                L->add(linalg::triplet(U_ij_[ij], delta, U_ij_[ij], false, false, true));
            }
        }
    }

    // Re-create T_iajbkc_clone intermediate
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];

        const int n = n_tno_[ijk];
        auto& T3 = T_iajbkc_clone_[ijk];
        T3 = Tensor<double, 3>("T_ijk", n, n, n);
        ::memcpy(T3.data(), T_iajbkc_[ijk]->get_pointer(), T3.size() * sizeof(double));
        if (lambda_requested_) {
            const auto [i, j, k] = ijk_to_i_j_k_[ijk];
            Tensor<double, 3> L("Lambda_ijk", n, n, n);
            ::memcpy(L.data(), lambda_iajbkc_[ijk]->get_pointer(), L.size() * sizeof(double));
            // A unique-triplet dual acts only on column-symmetric variations.
            // Sum its equivalent orientations before undoing the spin trace:
            // L3 = S3^+ (1 + delta_ij P_ab + delta_jk P_bc) Lambda3 / 2.
            auto& L3 = L_iajbkc_q_[ijk];
            L3 = triples_spin_desummation(L);
            L3 *= 0.5;
            if (i == j || j == k) {
                cg::permute(i == j ? cg::PermuteFormatString("abc <- bac") : cg::PermuteFormatString("abc <- acb"),
                            &L, L3);
                L3 += L;
            }
        }
    }
    lambda_iajbkc_.clear();

    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        // Standalone (Q) and (Q)_L now use the Einsums triples tensors.
        // Full CCSDTQ retains the lower-rank state for its coupled iterations instead.
        W_iajbkc_.clear();
        V_iajbkc_.clear();
        T_iajbkc_.clear();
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
    
    outfile->Printf("     T_CUT_QNO (re)set to %6.3e \n", options_.get_double("T_CUT_QNO"));
    outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
    outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS"));

    qno_transform(t_cut_qno);
    double E_Q0 = compute_gamma_ijkl(false);
    e_lccsdt_q_ = E_Q0;
    E_Q_ = E_Q0;
    outfile->Printf("    (Total) DLPNO-(Q0)%s Correlation Energy:      %16.12f\n", left, E_Q0 + de_lccsdt_q_screened_);
    outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_);

    double e_scf = reference_energy_;
    double e_ccsdt_q_corr = E_Q0 + de_lccsdt_q_screened_ + e_lccsdt_ + de_tno_ +
                            de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;

    outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q0)%s Energy: %16.12f\n", left, e_ccsdt_q_total);

    double e_total = e_ccsdt_q_total;

    // Full quadruples always form the iterative-(Q) amplitudes used as their
    // starting point; Q0_APPROXIMATION applies only when DLPNO-CCSDT(Q) is the
    // final requested method.
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    if (!q0_only) {
        // Step 3: iterative non-semicanonical (Q), Algorithm 5 and Eq. (62).
        outfile->Printf("\n\n  ==> Computing Full Iterative (Q) <==\n\n");

        const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
        const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
        const double t_cut_qno_strong =
            full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_STRONG");
        const double t_cut_qno_weak =
            full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_WEAK");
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
        if (full_quadruples_follow) {
            // The full-T4 iteration uses the looser T_CUT_QNO_FULL space. Recover
            // the omitted QNO contribution from the semicanonical (Q0) difference
            // over the same surviving quadruplets.
            de_qno_ = E_Q0 - E_Q0_iteration_domains;
        }
        E_Q_ = E_Q;
        e_lccsdt_q_ = E_Q0 + dE_Q;

        if (write_quadruples_intermediates_) {
            if (algorithm_ == DLPNOMethod::CCSDTQ) {
                // The full-quadruples stage directly consumes T_iajbkcld_. Rehydrate only
                // T4; Gamma and the perturbative energy tensors are no longer needed.
                T_iajbkcld_.resize(ijkl_to_i_j_k_l_.size());
#pragma omp parallel for schedule(dynamic, 1)
                for (int ijkl = 0; ijkl < ijkl_to_i_j_k_l_.size(); ++ijkl) {
                    T_iajbkcld_[ijkl] = load_quadruples_tensor("T4", ijkl);
                }
            }
            psio_->close(PSIF_DLPNO_QUADS, 0);
        }

        gamma_ijkl_.clear();
        quadruplet_energy_intermediates_.clear();
        if (algorithm_ == DLPNOMethod::CCSDT_Q) T_iajbkcld_.clear();

        outfile->Printf("\n");
        outfile->Printf("    DLPNO-(Q0)%s energy at looser tolerance:      %16.12f\n", left,
                        E_Q0_iteration_domains);
        outfile->Printf("    DLPNO-(Q)%s  energy at looser tolerance:      %16.12f\n", left, E_Q);
        outfile->Printf("    * Net Iterative (Q) contribution:           %16.12f\n", dE_Q);
        if (full_quadruples_follow) {
            outfile->Printf("    * QNO Truncation Error:                     %16.12f\n", de_qno_);
        }
        outfile->Printf("\n");

        outfile->Printf("    (Total) DLPNO-(Q)%s Correlation Energy:       %16.12f\n", left, E_Q0 + dE_Q + de_lccsdt_q_screened_);
        outfile->Printf("    * DLPNO-(Q0) Contribution:                  %16.12f\n", E_Q0);
        outfile->Printf("    * DLPNO-(Q) Contribution:                   %16.12f\n", dE_Q);
        outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_);

        // Overall DLPNO-CCSDT(Q) assembly, Eq. (63), including the preceding
        // local-pair/triplet truncation corrections.
        e_ccsdt_q_corr = E_Q0 + dE_Q + de_lccsdt_q_screened_ + e_lccsdt_ + de_tno_ +
                         de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
        e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;
        e_total = e_ccsdt_q_total;

        outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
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
    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        set_scalar_variable("DLPNO QNO TRUNCATION ERROR", de_qno_);
    }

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
        t1_diagnostic += T_ia_[i]->vector_dot(T_ia_[i]);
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
        e_lccsdt_ + de_tno_ + de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ +
        de_pno_total_;
    const double quadruples_correlation = e_lccsdt_q_ + de_lccsdt_q_screened_;
    const double total_correlation = lower_rank_correlation + quadruples_correlation;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdt_q_minus_ccsdt = total_energy - variables_["CCSDT TOTAL ENERGY"];

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDT%s Correlation Energy: %16.12f \n", suffix.c_str(), total_correlation);
    outfile->Printf("    LCCSDT Correlation Energy:             %16.12f \n", e_lccsdt_);
    outfile->Printf("    TNO Truncation Error:                  %16.12f \n", de_tno_);
    outfile->Printf("    %-38s %16.12f \n", quadruples_label.c_str(), e_lccsdt_q_);
    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        outfile->Printf("    QNO Truncation Error (included above): %16.12f \n", de_qno_);
    }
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
    size_t xpno_projected_t4_memory = 0;
    size_t delta_l_memory = 0;
    size_t delta_m_memory = 0;

    size_t integral_workspace_per_thread = 0;
    size_t delta_lm_workspace_per_thread = 0;
    size_t doubles_t4_workspace_per_thread = 0;
    size_t triples_t4_workspace_per_thread = 0;
    size_t quadruples_workspace_per_thread = 0;
    size_t spin_workspace_per_thread = 0;
    size_t xpno_transform_workspace_per_thread = 0;
    size_t xpno_stream_workspace_per_thread = 0;
    size_t disk_integral_workspace_per_thread = 0;

    // XPNO transforms are shared by the two orientations of each pair. The
    // projected T_mnkl blocks implement main-text Eqs. (83)--(85).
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

        if (k > l) continue;
        const size_t npao_ext = lmopair_to_paos_ext_[kl].size();
        const size_t nxpno = n_xpno_[kl];
        xpno_basis_memory += npao_ext * nxpno + nxpno;

        // Conservative peak for the matrices simultaneously scoped in
        // xpno_transform(): extended-PAO overlap/Fock canonicalization, the six
        // pair-density contributions, and their PAO-to-PNO transformations.
        const size_t xpno_transform_workspace =
            10 * npao_ext * npao_ext + 8 * npao_ext * max_npno +
            16 * max_npno2;
        xpno_transform_workspace_per_thread =
            std::max(xpno_transform_workspace_per_thread, xpno_transform_workspace);

        const size_t nxpno2 = nxpno * nxpno;
        const size_t nxpno4 = nxpno2 * nxpno2;
        {
            const size_t old_dim = max_nqno;
            const size_t new_dim = nxpno;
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
            xpno_stream_workspace_per_thread = std::max(
                xpno_stream_workspace_per_thread,
                old_dim * new_dim + transform_buffers);
        }
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n) continue;
                const int mn = i_j_to_ij_[m][n];
                const size_t mnkl_index = quadruplet_key(m, n, k, l, naocc);
                if (mn == -1 || i_j_k_l_to_ijkl_.count(mnkl_index) == 0) continue;
                xpno_projected_t4_memory += nxpno4;
            }
        }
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
        const size_t xpno_t4_resident =
            stream_xpno_t4_ ? 0 : xpno_projected_t4_memory;
        const size_t effective_quadruples_workspace =
            quadruples_workspace_per_thread +
            (stream_xpno_t4_ ? xpno_stream_workspace_per_thread : 0);
        const size_t r4_peak =
            iteration_resident + xpno_t4_resident + delta_l_memory +
            delta_m_memory +
            nthreads * std::max(delta_lm_workspace_per_thread,
                                effective_quadruples_workspace);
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
        print_memory_line("XPNO-projected T_mnkl blocks (Eqs. (83)--(85))",
                          stream_xpno_t4_ ? 0 : xpno_projected_t4_memory);
        print_memory_line("Pair-domain delta-L/delta-M intermediates", delta_l_memory + delta_m_memory);
        print_memory_line("XPNO-build workspace per thread (" + std::to_string(nthreads) + ")",
                          xpno_transform_workspace_per_thread);
        print_memory_line("Streamed XPNO-T4 workspace per thread (" +
                              std::to_string(nthreads) + ")",
                          stream_xpno_t4_ ? xpno_stream_workspace_per_thread : 0);
        print_memory_line("Integral workspace per thread (" + std::to_string(nthreads) + ")",
                          disk_qno_integrals_ ? disk_integral_workspace_per_thread
                                              : integral_workspace_per_thread);
        print_memory_line("A--M/R4 workspace per thread (" + std::to_string(nthreads) + ")",
                          std::max(
                              delta_lm_workspace_per_thread,
                              quadruples_workspace_per_thread +
                                  (stream_xpno_t4_
                                       ? xpno_stream_workspace_per_thread
                                       : 0)));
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
        } else if (!stream_xpno_t4_) {
            outfile->Printf(
                "  Total required memory remains more than 90%% of available memory.\n");
            outfile->Printf(
                "    Switching the XPNO T_mnkl bank to block-streamed projection...\n");
            stream_xpno_t4_ = true;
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
    outfile->Printf("    XPNO-projected T4 blocks are %s.\n",
                    stream_xpno_t4_ ? "streamed on demand" : "retained through R4 construction");
    outfile->Printf("    T4 amplitudes are %sincluded in DIIS extrapolation.\n\n",
                    extrapolate_t4_ ? "" : "not ");
}

void DLPNOCCSDTQ::xpno_transform(double xpno_tolerance) {
    timer_on("XPNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();
    int min_pnos = options_.get_int("MIN_PNOS");
    double xpno_diag_scale = options_.get_double("T_CUT_XPNO_DIAG_SCALE");
    double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    lmopair_to_paos_ext_.resize(n_lmo_pairs);
    X_xpno_.resize(n_lmo_pairs);
    e_xpno_.resize(n_lmo_pairs);
    n_xpno_.resize(n_lmo_pairs);

    std::vector<double> occ_xpno(n_lmo_pairs, 0.0);
    std::vector<double> trace_xpno(n_lmo_pairs, 0.0);

#pragma omp parallel for
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        int lk = ij_to_ji_[kl];

        if (k > l) continue;

        lmopair_to_paos_ext_[kl] = lmopair_to_paos_[kl];

        for (int mn = 0; mn < n_lmo_pairs; ++mn) {
            const auto& [m, n] = ij_to_i_j_[mn];

            int mk = i_j_to_ij_[m][k], ml = i_j_to_ij_[m][l], nk = i_j_to_ij_[n][k], nl = i_j_to_ij_[n][l];
            if (mk == -1 || ml == -1 || nk == -1 || nl == -1) continue;

            lmopair_to_paos_ext_[kl] = merge_lists(lmopair_to_paos_ext_[kl], lmopair_to_paos_[mn]);
            lmopair_to_paos_ext_[kl] = merge_lists(lmopair_to_paos_ext_[kl], lmopair_to_paos_[mk]);
            lmopair_to_paos_ext_[kl] = merge_lists(lmopair_to_paos_ext_[kl], lmopair_to_paos_[ml]);
            lmopair_to_paos_ext_[kl] = merge_lists(lmopair_to_paos_ext_[kl], lmopair_to_paos_[nk]);
            lmopair_to_paos_ext_[kl] = merge_lists(lmopair_to_paos_ext_[kl], lmopair_to_paos_[nl]);
        }
        lmopair_to_paos_ext_[lk] = lmopair_to_paos_ext_[kl];

        //                                               //
        // ==> Canonicalize extended PAOs of pair kl <== //
        //                                               //

        auto S_pao_kl_ext = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);
        auto F_pao_kl_ext = submatrix_rows_and_cols(*F_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);

        SharedMatrix X_pao_kl_ext;
        SharedVector e_pao_kl_ext;
        std::tie(X_pao_kl_ext, e_pao_kl_ext) = orthocanonicalizer(S_pao_kl_ext, F_pao_kl_ext);

        F_pao_kl_ext = linalg::triplet(X_pao_kl_ext, F_pao_kl_ext, X_pao_kl_ext, true, false, false);

        //                                            //
        // ==> Canonical PAOs  to Canonical XPNOs <== //
        //                                            //

        size_t nvir_kl_ext = F_pao_kl_ext->rowspi(0);

        // Compute pair density from amplitudes
        SharedMatrix D_kl_sum = std::make_shared<Matrix>("D_kl_sum", nvir_kl_ext, nvir_kl_ext);
        D_kl_sum->zero();

        // Take the sum of the pair density over quadruplets
        int quad_count = 0;
        int nvir_ijkl_avg = 0;
        for (int mn = 0; mn < n_lmo_pairs; ++mn) {
            const auto& [m, n] = ij_to_i_j_[mn];

            // int m_kl = lmopair_to_lmos_dense_[kl][m], n_kl = lmopair_to_lmos_dense_[kl][n];
            // if (m_kl == -1 || n_kl == -1) continue;

            int mk = i_j_to_ij_[m][k], ml = i_j_to_ij_[m][l], nk = i_j_to_ij_[n][k], nl = i_j_to_ij_[n][l];
            if (mk == -1 || ml == -1 || nk == -1 || nl == -1) continue;

            // kl
            auto D_kl = linalg::doublet(Tt_iajb_[kl], T_iajb_[kl], false, true);
            D_kl->add(linalg::doublet(Tt_iajb_[kl], T_iajb_[kl], true, false));
            if (k == l) D_kl->scale(0.5);
            auto S_kl = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[kl]);
            S_kl = linalg::triplet(X_pao_kl_ext, S_kl, X_pno_[kl], true, false, false);
            D_kl_sum->add(linalg::triplet(S_kl, D_kl, S_kl, false, false, true));

            // mn
            auto D_mn = linalg::doublet(Tt_iajb_[mn], T_iajb_[mn], false, true);
            D_mn->add(linalg::doublet(Tt_iajb_[mn], T_iajb_[mn], true, false));
            if (m == n) D_mn->scale(0.5);
            auto S_mn = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[mn]);
            S_mn = linalg::triplet(X_pao_kl_ext, S_mn, X_pno_[mn], true, false, false);
            D_kl_sum->add(linalg::triplet(S_mn, D_mn, S_mn, false, false, true));

            // mk
            auto D_mk = linalg::doublet(Tt_iajb_[mk], T_iajb_[mk], false, true);
            D_mk->add(linalg::doublet(Tt_iajb_[mk], T_iajb_[mk], true, false));
            if (m == k) D_mk->scale(0.5);
            auto S_mk = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[mk]);
            S_mk = linalg::triplet(X_pao_kl_ext, S_mk, X_pno_[mk], true, false, false);
            D_kl_sum->add(linalg::triplet(S_mk, D_mk, S_mk, false, false, true));

            // ml
            auto D_ml = linalg::doublet(Tt_iajb_[ml], T_iajb_[ml], false, true);
            D_ml->add(linalg::doublet(Tt_iajb_[ml], T_iajb_[ml], true, false));
            if (m == l) D_ml->scale(0.5);
            auto S_ml = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[ml]);
            S_ml = linalg::triplet(X_pao_kl_ext, S_ml, X_pno_[ml], true, false, false);
            D_kl_sum->add(linalg::triplet(S_ml, D_ml, S_ml, false, false, true));

            // nk
            auto D_nk = linalg::doublet(Tt_iajb_[nk], T_iajb_[nk], false, true);
            D_nk->add(linalg::doublet(Tt_iajb_[nk], T_iajb_[nk], true, false));
            if (n == k) D_nk->scale(0.5);
            auto S_nk = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[nk]);
            S_nk = linalg::triplet(X_pao_kl_ext, S_nk, X_pno_[nk], true, false, false);
            D_kl_sum->add(linalg::triplet(S_nk, D_nk, S_nk, false, false, true));

            // nl
            auto D_nl = linalg::doublet(Tt_iajb_[nl], T_iajb_[nl], false, true);
            D_nl->add(linalg::doublet(Tt_iajb_[nl], T_iajb_[nl], true, false));
            if (n == l) D_nl->scale(0.5);
            auto S_nl = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[nl]);
            S_nl = linalg::triplet(X_pao_kl_ext, S_nl, X_pno_[nl], true, false, false);
            D_kl_sum->add(linalg::triplet(S_nl, D_nl, S_nl, false, false, true));

            const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));
            if (mnkl != -1) nvir_ijkl_avg += n_qno_[mnkl];
            
            quad_count++;
        }
        D_kl_sum->scale(1.0 / (6.0 * quad_count));

        // Diagonalization of pair density
        auto X_xpno_kl = std::make_shared<Matrix>("XPNO eigenvectors", nvir_kl_ext, nvir_kl_ext);
        Vector xpno_occupations("XPNO occupations", nvir_kl_ext);
        D_kl_sum->diagonalize(*X_xpno_kl, xpno_occupations, descending);

        // The extended pair density is positive semidefinite. Select a
        // contiguous prefix of its descending, nonnegative spectrum so a
        // negative roundoff eigenvalue in the tail cannot inflate the count.
        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_kl_ext; ++a) {
            occ_total += std::max(0.0, xpno_occupations.get(a));
        }

        const size_t minimum_pnos =
            std::min(nvir_kl_ext, static_cast<size_t>(std::max(1, min_pnos)));
        size_t nxpno_kl = 0;
        double occ_curr = 0.0;

        double xpno_scale = 1.0;
        if (k == l) xpno_scale = xpno_diag_scale;

        for (size_t a = 0; a < nvir_kl_ext; ++a) {
            const bool below_trace_target =
                occ_total > 0.0 && occ_curr / occ_total < xpno_occ_tolerance;
            if (a < minimum_pnos || xpno_occupations.get(a) >= xpno_scale * xpno_tolerance ||
                below_trace_target) {
                occ_curr += std::max(0.0, xpno_occupations.get(a));
                ++nxpno_kl;
            } else {
                // Occupations are descending. Once the occupation and trace
                // tests both fail, no later orbital can re-enter the prefix.
                break;
            }
        } // end a

        Dimension zero(1);
        Dimension dim_final(1);
        dim_final.fill(static_cast<int>(nxpno_kl));

        // This transformation gives orbitals that are orthonormal but not canonical
        X_xpno_kl = X_xpno_kl->get_block({zero, X_xpno_kl->rowspi()}, {zero, dim_final});
        xpno_occupations = xpno_occupations.get_block({zero, dim_final});

        SharedMatrix xpno_canonicalizer;
        SharedVector e_xpno_kl;
        std::tie(xpno_canonicalizer, e_xpno_kl) = canonicalizer(X_xpno_kl, F_pao_kl_ext);

        // This transformation gives orbitals that are orthonormal and canonical
        X_xpno_kl = linalg::doublet(X_xpno_kl, xpno_canonicalizer, false, false);
        X_xpno_kl = linalg::doublet(X_pao_kl_ext, X_xpno_kl, false, false);

        X_xpno_[kl] = X_xpno_kl;
        e_xpno_[kl] = e_xpno_kl;
        n_xpno_[kl] = X_xpno_kl->colspi(0);
        occ_xpno[kl] = std::max(0.0, xpno_occupations.get(n_xpno_[kl] - 1));
        trace_xpno[kl] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;

        // account for symmetry
        if (k < l) {
            X_xpno_[lk] = X_xpno_kl;
            e_xpno_[lk] = e_xpno_kl;
            n_xpno_[lk] = X_xpno_kl->colspi(0);
            occ_xpno[lk] = occ_xpno[kl];
            trace_xpno[lk] = trace_xpno[kl];
        } // end if (k < l)
    }

    // Print out PNO domain information
    int xpno_count_total = 0, xpno_count_min = nbf, xpno_count_max = 0;
    double occ_number_total = 0.0, occ_number_min = 2.0, occ_number_max = 0.0;
    double trace_total = 0.0, trace_min = 1.0, trace_max = 0.0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        xpno_count_total += n_xpno_[ij];
        xpno_count_min = std::min(xpno_count_min, n_xpno_[ij]);
        xpno_count_max = std::max(xpno_count_max, n_xpno_[ij]);
        occ_number_total += occ_xpno[ij];
        occ_number_min = std::min(occ_number_min, occ_xpno[ij]);
        occ_number_max = std::max(occ_number_max, occ_xpno[ij]);
        trace_total += trace_xpno[ij];
        trace_min = std::min(trace_min, trace_xpno[ij]);
        trace_max = std::max(trace_max, trace_xpno[ij]);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Extended pair natural orbitals (XPNOs) per local MO pair:\n");
    outfile->Printf("      Avg: %3d XPNOs \n", xpno_count_total / n_lmo_pairs);
    outfile->Printf("      Min: %3d XPNOs \n", xpno_count_min);
    outfile->Printf("      Max: %3d XPNOs \n", xpno_count_max);
    outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_number_total / n_lmo_pairs);
    outfile->Printf("      Min Occ Number Tol: %.3e \n", occ_number_min);
    outfile->Printf("      Max Occ Number Tol: %.3e \n", occ_number_max);
    outfile->Printf("      Avg Trace Sum: %.6f \n", trace_total / n_lmo_pairs);
    outfile->Printf("      Min Trace Sum: %.6f \n", trace_min);
    outfile->Printf("      Max Trace Sum: %.6f \n", trace_max);
    outfile->Printf("  \n");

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

        // (Q_{ijkl} | [i, j, k, l] m_{ijkl})
        auto q_io = std::make_shared<Matrix>("(Q_ijkl | m i)", naux_ijkl, nlmo_ijkl);
        auto q_jo = std::make_shared<Matrix>("(Q_ijkl | m j)", naux_ijkl, nlmo_ijkl);
        auto q_ko = std::make_shared<Matrix>("(Q_ijkl | m k)", naux_ijkl, nlmo_ijkl);
        auto q_lo = std::make_shared<Matrix>("(Q_ijkl | m l)", naux_ijkl, nlmo_ijkl);

        // (Q_{ijkl} | [i, j, k, l] a_{ijkl})
        auto q_iv = std::make_shared<Matrix>("(Q_ijkl | i a)", naux_ijkl, npao_ijkl);
        auto q_jv = std::make_shared<Matrix>("(Q_ijkl | j b)", naux_ijkl, npao_ijkl);
        auto q_kv = std::make_shared<Matrix>("(Q_ijkl | k c)", naux_ijkl, npao_ijkl);
        auto q_lv = std::make_shared<Matrix>("(Q_ijkl | l d)", naux_ijkl, npao_ijkl);

        auto q_ov = std::make_shared<Matrix>(q_ov_name.str(), naux_ijkl, nlmo_ijkl * nqno_ijkl);
        auto q_vv = std::make_shared<Matrix>(q_vv_name.str(), naux_ijkl, nqno_ijkl * nqno_ijkl);

        for (int q_ijkl = 0; q_ijkl < naux_ijkl; ++q_ijkl) {
            const int q = lmoquadruplet_to_ribfs_[ijkl][q_ijkl];
            const int centerq = ribasis_->function_to_center(q);

            // Cheaper integrals
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                (*q_io)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_jo)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_ko)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_lmos_ext_dense_[centerq][m]);
                (*q_lo)(q_ijkl, m_ijkl) = (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_lmos_ext_dense_[centerq][m]);
            }

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                (*q_iv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_jv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_kv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][k], riatom_to_paos_ext_dense_[centerq][u]);
                (*q_lv)(q_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][l], riatom_to_paos_ext_dense_[centerq][u]);
            }

            // More expensive integrals
            auto q_ov_tmp = std::make_shared<Matrix>(nlmo_ijkl, npao_ijkl);

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                    int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                    (*q_ov_tmp)(m_ijkl, u_ijkl) = (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][m], riatom_to_paos_ext_dense_[centerq][u]);
                }
            }
            q_ov_tmp = linalg::doublet(q_ov_tmp, X_qno_[ijkl], false, false);
            ::memcpy(&(*q_ov)(q_ijkl, 0), &(*q_ov_tmp)(0, 0), nlmo_ijkl * nqno_ijkl * sizeof(double));

            auto q_vv_tmp = std::make_shared<Matrix>(npao_ijkl, npao_ijkl);

            for (int u_ijkl = 0; u_ijkl < npao_ijkl; ++u_ijkl) {
                int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                for (int v_ijkl = 0; v_ijkl < npao_ijkl; ++v_ijkl) {
                    int v = lmoquadruplet_to_paos_[ijkl][v_ijkl];
                    int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                    if (uv_idx == -1) continue;
                    (*q_vv_tmp)(u_ijkl, v_ijkl) = (*qab_[q])(uv_idx, 0);
                } // end v_ijkl
            } // end u_ijkl
            q_vv_tmp = linalg::triplet(X_qno_[ijkl], q_vv_tmp, X_qno_[ijkl], true, false, false);
            ::memcpy(&(*q_vv)(q_ijkl, 0), &(*q_vv_tmp)(0, 0), nqno_ijkl * nqno_ijkl * sizeof(double));
        } // end q_ijkl

        // Contract Intermediates
        q_iv = linalg::doublet(q_iv, X_qno_[ijkl]);
        q_jv = linalg::doublet(q_jv, X_qno_[ijkl]);
        q_kv = linalg::doublet(q_kv, X_qno_[ijkl]);
        q_lv = linalg::doublet(q_lv, X_qno_[ijkl]);
        
        // Multiply by (P|Q)^{-1/2}
        auto metric_inverse_sqrt =
            submatrix_rows_and_cols(*full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
        metric_inverse_sqrt->power(-0.5, 1.0e-14);

        q_io = linalg::doublet(metric_inverse_sqrt, q_io);
        q_jo = linalg::doublet(metric_inverse_sqrt, q_jo);
        q_ko = linalg::doublet(metric_inverse_sqrt, q_ko);
        q_lo = linalg::doublet(metric_inverse_sqrt, q_lo);
        q_iv = linalg::doublet(metric_inverse_sqrt, q_iv);
        q_jv = linalg::doublet(metric_inverse_sqrt, q_jv);
        q_kv = linalg::doublet(metric_inverse_sqrt, q_kv);
        q_lv = linalg::doublet(metric_inverse_sqrt, q_lv);
        q_ov = linalg::doublet(metric_inverse_sqrt, q_ov);
        q_vv = linalg::doublet(metric_inverse_sqrt, q_vv);

        // linalg::doublet() names its result "T". Restore the unique names used
        // as PSIO keys before the disk-backed integral tensors are saved.
        q_ov->set_name(q_ov_name.str());
        q_vv->set_name(q_vv_name.str());
        metric_inverse_sqrt.reset();

        q_io_list_[ijkl][0] = Tensor<double, 2>("(Q_ijkl | m i)", naux_ijkl, nlmo_ijkl);
        q_io_list_[ijkl][1] = Tensor<double, 2>("(Q_ijkl | m j)", naux_ijkl, nlmo_ijkl);
        q_io_list_[ijkl][2] = Tensor<double, 2>("(Q_ijkl | m k)", naux_ijkl, nlmo_ijkl);
        q_io_list_[ijkl][3] = Tensor<double, 2>("(Q_ijkl | m l)", naux_ijkl, nlmo_ijkl);

        q_iv_list_[ijkl][0] = Tensor<double, 2>("(Q_ijkl | i a)", naux_ijkl, nqno_ijkl);
        q_iv_list_[ijkl][1] = Tensor<double, 2>("(Q_ijkl | j b)", naux_ijkl, nqno_ijkl);
        q_iv_list_[ijkl][2] = Tensor<double, 2>("(Q_ijkl | k c)", naux_ijkl, nqno_ijkl);
        q_iv_list_[ijkl][3] = Tensor<double, 2>("(Q_ijkl | l d)", naux_ijkl, nqno_ijkl);

        q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov->name(), naux_ijkl, nlmo_ijkl, nqno_ijkl);
        q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv->name(), naux_ijkl, nqno_ijkl, nqno_ijkl);

        ::memcpy(q_io_list_[ijkl][0].data(), q_io->get_pointer(), naux_ijkl * nlmo_ijkl * sizeof(double));
        ::memcpy(q_io_list_[ijkl][1].data(), q_jo->get_pointer(), naux_ijkl * nlmo_ijkl * sizeof(double));
        ::memcpy(q_io_list_[ijkl][2].data(), q_ko->get_pointer(), naux_ijkl * nlmo_ijkl * sizeof(double));
        ::memcpy(q_io_list_[ijkl][3].data(), q_lo->get_pointer(), naux_ijkl * nlmo_ijkl * sizeof(double));

        ::memcpy(q_iv_list_[ijkl][0].data(), q_iv->get_pointer(), naux_ijkl * nqno_ijkl * sizeof(double));
        ::memcpy(q_iv_list_[ijkl][1].data(), q_jv->get_pointer(), naux_ijkl * nqno_ijkl * sizeof(double));
        ::memcpy(q_iv_list_[ijkl][2].data(), q_kv->get_pointer(), naux_ijkl * nqno_ijkl * sizeof(double));
        ::memcpy(q_iv_list_[ijkl][3].data(), q_lv->get_pointer(), naux_ijkl * nqno_ijkl * sizeof(double));

        ::memcpy(q_ov_ijkl_[ijkl].data(), q_ov->get_pointer(), naux_ijkl * nlmo_ijkl * nqno_ijkl * sizeof(double));
        ::memcpy(q_vv_ijkl_[ijkl].data(), q_vv->get_pointer(), naux_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));

        if (disk_qno_integrals_) {
#pragma omp critical
            q_ov->save(psio_.get(), PSIF_DLPNO_QIA_QNO, Matrix::SubBlocks);

#pragma omp critical
            q_vv->save(psio_.get(), PSIF_DLPNO_QAB_QNO, Matrix::ThreeIndexLowerTriangle);

            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov->name(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv->name(), 0, 0, 0);
        }
    }
}

void DLPNOCCSDTQ::load_qia_qno(int ijkl) {
    if (disk_qno_integrals_) {
        const int naux_ijkl = lmoquadruplet_to_ribfs_[ijkl].size();
        const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
        const int nqno_ijkl = n_qno_[ijkl];

        std::stringstream q_ov_name;
        q_ov_name << "(Q_ijkl | m a) " << (ijkl);

        auto q_ov = std::make_shared<Matrix>(q_ov_name.str(), naux_ijkl, nlmo_ijkl * nqno_ijkl);
#pragma omp critical
        q_ov->load(psio_.get(), PSIF_DLPNO_QIA_QNO, Matrix::SubBlocks);

        q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov->name(), naux_ijkl, nlmo_ijkl, nqno_ijkl);
        ::memcpy(q_ov_ijkl_[ijkl].data(), q_ov->get_pointer(), naux_ijkl * nlmo_ijkl * nqno_ijkl * sizeof(double));
    }
}

void DLPNOCCSDTQ::load_qab_qno(int ijkl) {
    if (disk_qno_integrals_) {
        const int naux_ijkl = lmoquadruplet_to_ribfs_[ijkl].size();
        const int nqno_ijkl = n_qno_[ijkl];

        std::stringstream q_vv_name;
        q_vv_name << "(Q_ijkl | a b) " << (ijkl);

        auto q_vv = std::make_shared<Matrix>(q_vv_name.str(), naux_ijkl, nqno_ijkl * nqno_ijkl);
#pragma omp critical
        q_vv->load(psio_.get(), PSIF_DLPNO_QAB_QNO, Matrix::ThreeIndexLowerTriangle);

        q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv->name(), naux_ijkl, nqno_ijkl, nqno_ijkl);
        ::memcpy(q_vv_ijkl_[ijkl].data(), q_vv->get_pointer(), naux_ijkl * nqno_ijkl * nqno_ijkl * sizeof(double));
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
    Tensor<double, 4> alpha = form_alpha_ijkl(X);
    Tensor<double, 4> beta = form_beta_ijkl(alpha);
    const auto n = X.dim(0);
    Tensor<double, 4> gamma("gamma_ijkl", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &gamma,  2.0, beta);
    cg::permute("abcd <- abdc", 1.0, &gamma, -1.0, beta);
    return gamma;
}

Tensor<double, 4> DLPNOCCSDTQ::quadruples_spin_desummation(const Tensor<double, 4> &X) {
    // Minimum-norm pseudoinverse for the linearly dependent spin-adapted T4
    // manifold: Matthews and Stanton, JCP 142, 064108 (2015), Eq. (28).
    const auto n = X.dim(0);
    Tensor<double, 4> desummed("desummed", n, n, n, n);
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
    return desummed;
}

std::vector<SharedVector> DLPNOCCSDTQ::flatten_rank4_diis_chunks(
    const std::vector<Tensor<double, 4>>& rank4_tensors, const std::string& label) const {
    std::vector<std::pair<const double*, size_t>> blocks;
    blocks.reserve(rank4_tensors.size());
    for (const auto& tensor : rank4_tensors) {
        const size_t size = static_cast<size_t>(tensor.dim(0)) * tensor.dim(1) *
                            tensor.dim(2) * tensor.dim(3);
        blocks.emplace_back(size == 0 ? nullptr : tensor.data(), size);
    }
    return flatten_diis_blocks(blocks, label);
}

void DLPNOCCSDTQ::copy_rank4_diis_chunks(
    const std::vector<SharedVector>& chunks, std::vector<Tensor<double, 4>>& rank4_tensors) const {
    std::vector<std::pair<double*, size_t>> blocks;
    blocks.reserve(rank4_tensors.size());
    for (auto& tensor : rank4_tensors) {
        const size_t size = static_cast<size_t>(tensor.dim(0)) * tensor.dim(1) *
                            tensor.dim(2) * tensor.dim(3);
        blocks.emplace_back(size == 0 ? nullptr : tensor.data(), size);
    }
    copy_diis_blocks(chunks, blocks);
}

void DLPNOCCSDTQ::add_t4_to_doubles_residual(std::vector<SharedMatrix>& R_iajb, std::vector<SharedMatrix>& Rn_iajb,
                                              std::vector<std::vector<SharedMatrix>>& R_iajb_buffer) {
    
    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Compute residual from CCSDT
    DLPNOCCSDT::compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer);

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij]->zero();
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

                Tensor<double, 4> T_ijkl = quadruples_permuter(T_iajbkcld_[ijkl], i, j, k, l);
                Tensor<double, 4> alpha = form_alpha_ijkl(T_ijkl);
                T_ijkl = Tensor<double, 4>("released", 0, 0, 0, 0);
                Tensor<double, 4> beta = form_beta_ijkl(alpha);
                alpha = Tensor<double, 4>("released", 0, 0, 0, 0);

                // T4 contribution to R_kl^{cd}: canonical Eq. (33), local
                // main-text Eq. (93), and SI Eq. (S16).
                Tensor<double, 2> K_iajb("K_iajb", nqno_ijkl, nqno_ijkl);
                cg::einsum("ab <- Qa ; Qb", &K_iajb, q_iv_list_[ijkl][i_idx], q_iv_list_[ijkl][j_idx]);

                auto R_iajb_psi = std::make_shared<Matrix>(nqno_ijkl, nqno_ijkl);
                TensorView<double, 2> R_iajb_view(R_iajb_psi->get_pointer(), Dim<2>{nqno_ijkl, nqno_ijkl});
                cg::einsum("cd <- abcd ; ab", 0.0, &R_iajb_view,
                           0.25 * static_cast<double>(orbit_keys.size()), beta, K_iajb);

                auto S_ijkl_kl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[kl]);
                S_ijkl_kl = linalg::triplet(X_qno_[ijkl], S_ijkl_kl, X_pno_[kl], true, false, false);
                R_iajb_buffer[thread][kl]->add(linalg::triplet(S_ijkl_kl, R_iajb_psi, S_ijkl_kl, true, false, false));
            }
        }
    }

    // Flush buffers
#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        int ji = ij_to_ji_[ij];
        for (int thread = 0; thread < nthread_; ++thread) {
            R_iajb[ij]->add(R_iajb_buffer[thread][ij]);
            R_iajb[ij]->add(R_iajb_buffer[thread][ji]->transpose());
        } // end thread
    } // end ij
}

void DLPNOCCSDTQ::add_t4_to_triples_residual(std::vector<SharedMatrix>& R_iajbkc) {

    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Compute residual from CCSDT
    DLPNOCCSDT::compute_R_iajbkc(R_iajbkc);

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
        Tensor<double, 2> F_ld("F_ld", nlmo_ijk, ntno_ijk);
        {
            auto F_bare = linalg::doublet(submatrix_rows_and_cols(
                *F_lmo_pao_, lmotriplet_to_lmos_[ijk], lmotriplet_to_paos_[ijk]), X_tno_[ijk]);
            ::memcpy(F_ld.data(), F_bare->get_pointer(), static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double));
        }
        std::array<Tensor<double, 3>, 3> K_menj_list;
        for (int idx = 0; idx < 3; ++idx) {
            K_menj_list[idx] = Tensor<double, 3>("K_menj", nlmo_ijk, nlmo_ijk, ntno_ijk);
        }
        Tensor<double, 4> K_ledb("K_ledb", nlmo_ijk, ntno_ijk, ntno_ijk, ntno_ijk);

        {
            cg::Graph prep_graph;
            {
                cg::CaptureGuard guard(prep_graph);
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1_list[idx], 1.0, q_ov_[ijk], T_o_list[idx]);
                }
                cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov_[ijk], T_n_ijk_[ijk]);

                auto& gamma_Q = prep_graph.create_tensor<double, 1>("gamma_Q", naux_ijk);
                cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, 2.0, q_ov_[ijk], gamma_Q);
                auto& F_ld_K_temp = prep_graph.create_tensor<double, 3>("F_ld_K_temp", naux_ijk, nlmo_ijk, nlmo_ijk);
                cg::einsum("Qlm <- Qle ; me", &F_ld_K_temp, q_ov_[ijk], T_n_ijk_[ijk]);
                cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K_temp, q_ov_[ijk]);

                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("mne <- Qme ; Qn", &K_menj_list[idx], q_ov_[ijk], q_io_t1_list[idx]);
                }
                cg::einsum("ledb <- Qle ; Qdb", &K_ledb, q_ov_[ijk], q_vv_t1);
            }
            prep_graph.optimize();
            prep_graph.execute();
        }

        // Accumulate all three short permutations directly into R_iajbkc[ijk].
        const std::array<std::tuple<int, int, int>, 3> short_perms_idx = {
            std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};
        constexpr std::array<const char*, 3> short_target_labels = {"abc", "bac", "cba"};
        TensorView<double, 3> R_ijk_view(R_iajbkc[ijk]->get_pointer(), Dim<3>{ntno_ijk, ntno_ijk, ntno_ijk});

        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
            const int m = lmotriplet_to_lmos_[ijk][m_ijk];
            const int mijk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, i, j, k, naocc));

            if (mijk != -1) {
                auto S_ijk_mijk = submatrix_rows_and_cols(
                    *S_pao_, lmotriplet_to_paos_[ijk], lmoquadruplet_to_paos_[mijk]);
                S_ijk_mijk = linalg::triplet(X_tno_[ijk], S_ijk_mijk, X_qno_[mijk], true, false, false);
                Tensor<double, 4> T_mijk_tno = matmul_4d(T_iajbkcld_[mijk], S_ijk_mijk, n_qno_[mijk], ntno_ijk);

                TensorView<double, 1> F_me = F_ld(m_ijk, All);
                TensorView<double, 3> K_edb = K_ledb(m_ijk, All, All, All);

                for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                    auto &[i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                    const char* r_lbl = short_target_labels[perm_idx];
                    Tensor<double, 4> T_mijk = quadruples_permuter(
                        T_mijk_tno, m, ijk_idx[i_idx], ijk_idx[j_idx], ijk_idx[k_idx]);
                    Tensor<double, 4> alpha_mijk = form_alpha_ijkl(T_mijk);
                    T_mijk = Tensor<double, 4>("released", 0, 0, 0, 0);

                    // F_me (Eq. (94), SI Eq. (S17)) and (ae|mf) (Eq. (95), SI Eq. (S18)).
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                               1.0, &R_ijk_view, 1.0 / 3.0, alpha_mijk, F_me);
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- fea ; febc"),
                               1.0, &R_ijk_view, 1.0, K_edb, alpha_mijk);
                }
            }

            for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                auto &[i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                const char* r_lbl = short_target_labels[perm_idx];
                const int p_j = ijk_idx[j_idx];
                const int p_k = ijk_idx[k_idx];
                for (int n_ijk = 0; n_ijk < nlmo_ijk; ++n_ijk) {
                    const int n = lmotriplet_to_lmos_[ijk][n_ijk];
                    const int mnjk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, p_j, p_k, naocc));
                    if (mnjk == -1) continue;

                    auto S_ijk_mnjk = submatrix_rows_and_cols(
                        *S_pao_, lmotriplet_to_paos_[ijk], lmoquadruplet_to_paos_[mnjk]);
                    S_ijk_mnjk = linalg::triplet(X_tno_[ijk], S_ijk_mnjk, X_qno_[mnjk], true, false, false);
                    Tensor<double, 4> T_mnjk = matmul_4d_permuted(
                        T_iajbkcld_[mnjk], S_ijk_mnjk, n_qno_[mnjk], ntno_ijk, m, n, p_j, p_k);
                    Tensor<double, 4> alpha_mnjk = form_alpha_ijkl(T_mnjk);
                    T_mnjk = Tensor<double, 4>("released", 0, 0, 0, 0);

                    // (me|ni) contribution: canonical Eq. (35), local Eq. (96), SI Eq. (S19).
                    TensorView<double, 1> K_meni = K_menj_list[i_idx](m_ijk, n_ijk, All);
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                               1.0, &R_ijk_view, -1.0, alpha_mnjk, K_meni);
                }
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
        std::vector<SharedMatrix> q_ov_ij = QIA_PNO(ij);
        Tensor<double, 3> q_qme("B_Qme", naux_ij, nlmo_ij, npno_ij);
        for (int q_ij = 0; q_ij < naux_ij; ++q_ij) {
            ::memcpy(&q_qme(q_ij, 0, 0), q_ov_ij[q_ij]->pointer()[0],
                     static_cast<size_t>(nlmo_ij) * npno_ij * sizeof(double));
        }
        q_ov_ij.clear();

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];

            TensorView<double, 2> q_n = q_qme(All, n_ij, All);
            Tensor<double, 3> g_mef("(me|nf)", nlmo_ij, npno_ij, npno_ij);
            cg::einsum("mef <- Qme ; Qf", &g_mef, q_qme, q_n);

            // delta L_ijk^{abm} += 0.5 (me|nf) alpha_nijk^{fabe}.
            for (int k_ij = 0; k_ij < nlmo_ij; ++k_ij) {
                const int k = lmopair_to_lmos_[ij][k_ij];
                const int nijk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(n, i, j, k, naocc));
                if (nijk == -1) continue;

                auto S_nijk_ij = submatrix_rows_and_cols(
                    *S_pao_, lmoquadruplet_to_paos_[nijk], lmopair_to_paos_[ij]);
                S_nijk_ij = linalg::triplet(X_qno_[nijk], S_nijk_ij, X_pno_[ij], true, false, false);
                Tensor<double, 4> T_nijk = matmul_4d_permuted(
                    T_iajbkcld_[nijk], S_nijk_ij->transpose(), n_qno_[nijk], npno_ij, n, i, j, k);
                Tensor<double, 4> alpha_nijk = form_alpha_ijkl(T_nijk);
                T_nijk = Tensor<double, 4>("released", 0, 0, 0, 0);

                TensorView<double, 3> delta_L_k = delta_L_ijk_abm_list[ij](k_ij, All, All, All);
                cg::einsum("mab <- mef ; fabe", 1.0, &delta_L_k, 0.5, g_mef, alpha_nijk);
            }

            // delta M_eij^{abc} += -0.5 (me|nf) alpha_nmij^{fabc}.
            for (int m_ij = 0; m_ij < nlmo_ij; ++m_ij) {
                const int m = lmopair_to_lmos_[ij][m_ij];
                const int nmij = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(n, m, i, j, naocc));
                if (nmij == -1) continue;

                auto S_nmij_ij = submatrix_rows_and_cols(
                    *S_pao_, lmoquadruplet_to_paos_[nmij], lmopair_to_paos_[ij]);
                S_nmij_ij = linalg::triplet(X_qno_[nmij], S_nmij_ij, X_pno_[ij], true, false, false);
                Tensor<double, 4> T_nmij = matmul_4d_permuted(
                    T_iajbkcld_[nmij], S_nmij_ij->transpose(), n_qno_[nmij], npno_ij, n, m, i, j);
                Tensor<double, 4> alpha_nmij = form_alpha_ijkl(T_nmij);
                T_nmij = Tensor<double, 4>("released", 0, 0, 0, 0);

                TensorView<double, 2> g_ef = g_mef(m_ij, All, All);
                cg::einsum("eabc <- ef ; fabc", 1.0, &delta_M_ejk_abc_list[ij], -0.5, g_ef, alpha_nmij);
            }
        }
    }

    return {std::move(delta_L_ijk_abm_list),
            std::move(delta_M_ejk_abc_list)};
}

void DLPNOCCSDTQ::form_T_mnkl_xpno() {

    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();

    // Project each T_mnkl into the XPNO domain of kl (main-text Eq. (83)).
    // The resulting blocks are reused by the X_ijkl construction and final
    // QNO projection of main-text Eqs. (84)--(85). Stored as [kl][mn].
    T_mnkl_xpno_.resize(n_lmo_pairs);

    // Loop over all pairs
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;

        // number of LMOs in the quadruplet domain
        T_mnkl_xpno_[kl].resize(n_lmo_pairs);

        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                int mn = i_j_to_ij_[m][n];
                if (m > n) continue;

                const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));

                if (mn == -1 || mnkl == -1) continue;
                
                auto S_mnkl_kl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[mnkl], lmopair_to_paos_ext_[kl]);
                S_mnkl_kl = linalg::triplet(X_qno_[mnkl], S_mnkl_kl, X_xpno_[kl], true, false, false);

                T_mnkl_xpno_[kl][mn] = matmul_4d_permuted(
                    T_iajbkcld_[mnkl], S_mnkl_kl->transpose(), n_qno_[mnkl],
                    n_xpno_[kl], m, n, k, l);
            } // end n
        } // end m
    } // end kl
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
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Form the pair-domain L/M corrections together so both consume the same
    // streamed (me|nf) slices, SI Eqs. (S13) and (S15).
    std::vector<Tensor<double, 4>> delta_L_ijk_abm_list;
    std::vector<Tensor<double, 4>> delta_M_ejk_abc_list;
    std::tie(delta_L_ijk_abm_list, delta_M_ejk_abc_list) =
        compute_delta_L_M();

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
                F_mi_list[i_idx](m_ijkl) = (*F_lmo_)(lmoquadruplet_to_lmos_[ijkl][m_ijkl], o);
            }
        }

        Tensor<double, 3> q_vv_t1 = q_vv;
        Tensor<double, 2> F_me("F_me", nlmo_ijkl, nqno_ijkl);
        {
            auto F_bare = linalg::doublet(submatrix_rows_and_cols(
                *F_lmo_pao_, lmoquadruplet_to_lmos_[ijkl], lmoquadruplet_to_paos_[ijkl]), X_qno_[ijkl]);
            ::memcpy(F_me.data(), F_bare->get_pointer(), static_cast<size_t>(nlmo_ijkl) * nqno_ijkl * sizeof(double));
        }
        Tensor<double, 2> F_ae("F_ae", nqno_ijkl, nqno_ijkl);
        F_ae.zero();
        for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
            F_ae(a_ijkl, a_ijkl) = (*e_qno_[ijkl])(a_ijkl);
        }

        // Capture DF T1-dressing and dressed Fock build in one ComputeGraph (no q_vo or temp2 permutes).
        {
            cg::Graph fock_graph;
            {
                cg::CaptureGuard guard(fock_graph);
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    cg::einsum("Qm <- Qma ; a", 1.0, &q_io_t1_list[i_idx], 1.0, q_ov, T_i_list[i_idx]);
                    cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1_list[i_idx], -1.0, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl]);
                    cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1_list[i_idx],  1.0, q_vv, T_i_list[i_idx]);
                    auto& q_iv_t1_temp = fock_graph.create_tensor<double, 2>("q_iv_t1_temp", naux_ijkl, nlmo_ijkl);
                    cg::einsum("Qm <- Qmb ; b", &q_iv_t1_temp, q_ov, T_i_list[i_idx]);
                    cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1_list[i_idx], -1.0, q_iv_t1_temp, T_m_ijkl_[ijkl]);
                }
                cg::einsum("Qab <- Qma ; mb", 1.0, &q_vv_t1, -1.0, q_ov, T_m_ijkl_[ijkl]);

                auto& gamma_Q = fock_graph.create_tensor<double, 1>("gamma_Q", naux_ijkl);
                cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov, T_m_ijkl_[ijkl]);

                // F_me
                cg::einsum("me <- Qme ; Q", 1.0, &F_me, 2.0, q_ov, gamma_Q);
                auto& F_me_K_temp = fock_graph.create_tensor<double, 3>("F_me_K_temp", naux_ijkl, nlmo_ijkl, nlmo_ijkl);
                cg::einsum("Qmn <- Qmf ; nf", &F_me_K_temp, q_ov, T_m_ijkl_[ijkl]);
                cg::einsum("me <- Qmn ; Qne", 1.0, &F_me, -1.0, F_me_K_temp, q_ov);

                // F_mi
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    cg::einsum("m <- Qm ; Q", 1.0, &F_mi_list[i_idx], 2.0, q_io_list_[ijkl][i_idx], gamma_Q);
                    auto& F_mi_K_temp = fock_graph.create_tensor<double, 2>("F_mi_K_temp", naux_ijkl, nqno_ijkl);
                    cg::einsum("Qf <- Qn ; nf", &F_mi_K_temp, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl]);
                    cg::einsum("m <- Qmf ; Qf", 1.0, &F_mi_list[i_idx], -1.0, q_ov, F_mi_K_temp);
                    cg::einsum("m <- me ; e", 1.0, &F_mi_list[i_idx], 1.0, F_me, T_i_list[i_idx]);
                }

                // F_ae
                cg::einsum("ae <- Qae ; Q", 1.0, &F_ae, 2.0, q_vv, gamma_Q);
                auto& F_ae_K_temp = fock_graph.create_tensor<double, 3>("F_ae_K_temp", naux_ijkl, nqno_ijkl, nlmo_ijkl);
                cg::einsum("Qan <- Qaf ; nf", &F_ae_K_temp, q_vv, T_m_ijkl_[ijkl]);
                cg::einsum("ae <- Qan ; Qne", 1.0, &F_ae, -1.0, F_ae_K_temp, q_ov);
                cg::einsum("ae <- ma ; me", 1.0, &F_ae, -1.0, T_m_ijkl_[ijkl], F_me);
            }
            fock_graph.optimize();
            fock_graph.execute();
        }

        // Amplitude intermediates
        std::array<Tensor<double, 2>, 16> T_ij_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int i = ijkl_list[i_idx];
            for (int j_idx = i_idx; j_idx < FOUR; ++j_idx) {
                int j = ijkl_list[j_idx];
                int ij = i_j_to_ij_[i][j];

                T_ij_list[i_idx * FOUR + j_idx] = Tensor<double, 2>("T_ij", nqno_ijkl, nqno_ijkl);
                auto S_ijkl_ij = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]);
                S_ijkl_ij = linalg::triplet(X_qno_[ijkl], S_ijkl_ij, X_pno_[ij], true, false, false);
                auto T_ij = linalg::triplet(S_ijkl_ij, T_iajb_[ij], S_ijkl_ij, false, false, true);
                ::memcpy(T_ij_list[i_idx * FOUR + j_idx].data(), T_ij->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));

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
                auto S_ijkl_mi = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mi]);
                S_ijkl_mi = linalg::triplet(X_qno_[ijkl], S_ijkl_mi, X_pno_[mi], true, false, false);
                auto T_mi = linalg::triplet(S_ijkl_mi, T_iajb_[mi], S_ijkl_mi, false, false, true);
                auto U_mi = linalg::triplet(S_ijkl_mi, Tt_iajb_[mi], S_ijkl_mi, false, false, true);
                ::memcpy(&T_mi_list[i_idx](m_ijkl, 0, 0), T_mi->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));
                ::memcpy(&U_mi_list[i_idx](m_ijkl, 0, 0), U_mi->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));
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

                auto S_ijkl_mn = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mn]);
                S_ijkl_mn = linalg::triplet(X_qno_[ijkl], S_ijkl_mn, X_pno_[mn], true, false, false);
                auto T_mn_ijkl = linalg::triplet(S_ijkl_mn, T_iajb_[mn], S_ijkl_mn, false, false, true);
                ::memcpy(&T_mn(m_ijkl, n_ijkl, 0, 0), T_mn_ijkl->get_pointer(), nqno_ijkl * nqno_ijkl * sizeof(double));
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

                    auto S_ijkl_mni = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[mni]);
                    S_ijkl_mni = linalg::triplet(X_qno_[ijkl], S_ijkl_mni, X_tno_[mni], true, false, false);
                    auto T_mni = matmul_3d_permuted(T_iajbkc_clone_[mni], S_ijkl_mni, n_tno_[mni], n_qno_[ijkl], m, n, i);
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

                auto S_ijkl_nijk = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[nijk]);
                S_ijkl_nijk = linalg::triplet(X_qno_[ijkl], S_ijkl_nijk, X_qno_[nijk], true, false, false);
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

        // A_ej^{ab}: canonical Eq. (37), local SI Eq. (S1); dimensions 4 * (e, a, b).
        std::array<Tensor<double, 3>, 4> A_ejab_list;
        Tensor<double, 3> A_exchange("A_exchange", nqno_ijkl, nqno_ijkl, nqno_ijkl);
        Tensor<double, 3> Z_nmj("Z_nmj", nqno_ijkl, nqno_ijkl, nqno_ijkl);
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            int j = ijkl_list[j_idx];
            A_ejab_list[j_idx] = Tensor<double, 3>("A_ejab", nqno_ijkl, nqno_ijkl, nqno_ijkl);

            cg::einsum("eab <- Qea ; Qb", &A_ejab_list[j_idx], q_vv_t1, q_iv_t1_list[j_idx]);
            cg::einsum("eab <- men ; mnab", 1.0, &A_ejab_list[j_idx], 1.0, g_menj_list[j_idx], T_mn);
            cg::einsum("eab <- mfea ; mfb", 1.0, &A_ejab_list[j_idx], 0.5, L_mfae, U_mi_list[j_idx]);

            cg::einsum("eab <- mefa ; mbf", &A_exchange, g_mfae, T_mi_list[j_idx]);
            cg::permute("eab <- eab", 1.0, &A_ejab_list[j_idx], -0.5, A_exchange);
            cg::permute("eab <- eba", 1.0, &A_ejab_list[j_idx], -1.0, A_exchange);

            for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    if (domain_index(i_j_k_to_ijk_, triplet_key(n, m, j, naocc)) == -1) continue;

                    TensorView<double, 2> g_nm_slice = g_menf(n_ijkl, All, m_ijkl, All);
                    TensorView<double, 3> T_nmj = T_mni_list[j_idx](n_ijkl, m_ijkl, All, All, All);
                    cg::permute("abc <- abc", 0.0, &Z_nmj,  2.0, T_nmj);
                    cg::permute("abc <- bac", 1.0, &Z_nmj, -1.0, T_nmj);
                    cg::permute("abc <- cba", 1.0, &Z_nmj, -1.0, T_nmj);
                    cg::einsum("eab <- fe ; fab", 1.0, &A_ejab_list[j_idx], -1.0, g_nm_slice, Z_nmj);
                }
            }
            cg::einsum("eab <- me ; mab", 1.0, &A_ejab_list[j_idx], -1.0, F_me, T_mi_list[j_idx]);
        }

        // B_ij^{am}: canonical Eq. (38), local SI Eq. (S2); dimensions 16 * (m, a).
        std::array<Tensor<double, 2>, 16> B_ijam_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                auto& B_ijam = B_ijam_list[i_idx * FOUR + j_idx];
                B_ijam = Tensor<double, 2>("B_ijam", nlmo_ijkl, nqno_ijkl);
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
                Tensor<double, 4> Z_nij =
                    form_Z_mij(T_mni_list[j_idx](All, occupied_domain_positions[i_idx], All, All, All));
                cg::einsum("ma <- menf ; nfae", 1.0, &B_ijam, 1.0, g_menf, Z_nij);
            }
        }

        // Tilde F_ae: canonical Eq. (39), local SI Eq. (S3).
        Tensor<double, 2> F_ae_tilde = F_ae;
        cg::einsum("ae <- nmfa ; nfme", 1.0, &F_ae_tilde, -1.0, T_mn, L_menf);

        // Tilde F_mi: canonical Eq. (40), local SI Eq. (S4).
        std::array<Tensor<double, 1>, 4> F_mi_tilde_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            F_mi_tilde_list[i_idx] = F_mi_list[i_idx];
            cg::einsum("m <- menf ; nfe", 1.0, &F_mi_tilde_list[i_idx], 1.0, L_menf, T_mi_list[i_idx]);
        }

        // E_ei^{ma}: canonical Eq. (41), local SI Eq. (S5).
        std::array<Tensor<double, 3>, 4> E_eima_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            E_eima_list[i_idx] = Tensor<double, 3>("E_eima", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            cg::permute("mea <- mea", 0.0, &E_eima_list[i_idx],  2.0, g_meai_list[i_idx]);
            cg::permute("mea <- mea", 1.0, &E_eima_list[i_idx], -1.0, g_miae_list[i_idx]);
            cg::einsum("mea <- menf ; nfa", 1.0, &E_eima_list[i_idx], 1.0, L_menf, U_mi_list[i_idx]);
        }

        // F_ie^{ma}: canonical Eq. (42), local SI Eq. (S6): (mi|ae) - (mf|ne) T_ni^{af}.
        std::array<Tensor<double, 3>, 4> F_iema_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            F_iema_list[i_idx] = g_miae_list[i_idx];
            cg::einsum("mea <- mfne ; naf", 1.0, &F_iema_list[i_idx], -1.0, g_menf, T_mi_list[i_idx]);
        }

        // G_ij^{mn}: canonical Eq. (43), local SI Eq. (S7).
        std::array<Tensor<double, 2>, 16> G_ijmn_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                auto& G_ijmn = G_ijmn_list[i_idx * FOUR + j_idx];
                G_ijmn = Tensor<double, 2>("G_ijmn", nlmo_ijkl, nlmo_ijkl);
                cg::einsum("mn <- Qm ; Qn", &G_ijmn, q_io_t1_list[i_idx], q_io_t1_list[j_idx]);
                cg::einsum("mn <- menf ; ef", 1.0, &G_ijmn, 1.0, g_menf, T_ij_list[i_idx * FOUR + j_idx]);
            }
        }

        // H_ef^{ab}: canonical Eq. (44), local SI Eq. (S8).
        Tensor<double, 4> H_efab("H_efab", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        cg::einsum("efab <- Qea ; Qfb", &H_efab, q_vv_t1, q_vv_t1);
        cg::einsum("efab <- menf ; mnab", 1.0, &H_efab, 1.0, g_menf, T_mn);

        // I_eij^{mab}: canonical Eq. (45), local SI Eq. (S9).
        std::array<Tensor<double, 4>, 16> I_eijmab_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = i_idx + 1; j_idx < FOUR; ++j_idx) {
                std::array<Tensor<double, 4>, 2> I_raw;
                for (int order = 0; order < 2; ++order) {
                    const int p = order ? j_idx : i_idx, q = order ? i_idx : j_idx;
                    Tensor<double, 4> I_eijmab("I_eijmab raw", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    // First term of SI Eq. (S9): [2(me|af) - (mf|ae)] T_ij^{fb}.
                    cg::einsum("meab <- mefa ; fb", &I_eijmab, L_mfae, T_ij_list[p * FOUR + q]);
                    // Second term of SI Eq. (S9): -[2(me|ni) - (mi|ne)] T_nj^{ab}.
                    cg::einsum("meab <- men ; nab", 1.0, &I_eijmab, -1.0, L_menj_list[p], T_mi_list[q]);
                    I_raw[order] = std::move(I_eijmab);
                }
                auto& [I_eijmab, I_ejimab] = I_raw;
                cg::permute("meab <- meba", 1.0, &I_eijmab, 1.0, I_ejimab);

                const int ij_position = i_idx * FOUR + j_idx;
                I_eijmab_list[ij_position] = std::move(I_eijmab);

                // Final term of SI Eq. (S9): 1/4 [2(me|nf) - (mf|ne)] Z_nij^{fab}; includes P_ij^{ab}.
                Tensor<double, 4> Z_nij =
                    form_Z_mij(T_mni_list[j_idx](All, occupied_domain_positions[i_idx], All, All, All));
                cg::einsum("meab <- menf ; nfab", 1.0, &I_eijmab_list[ij_position], 0.5, L_menf, Z_nij);
            }
        }

        // J_iej^{mab}: canonical Eq. (46), local SI Eq. (S10) & Eq. (S31).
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

            Tensor<double, 4> R_ijkl_perm("R_ijkl_perm J", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_ijkl_buf("R_ijkl_buf J", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int source_i_idx = 0; source_i_idx < FOUR; ++source_i_idx) {
                for (int source_j_idx = 0; source_j_idx < FOUR; ++source_j_idx) {
                    if (source_i_idx == source_j_idx) continue;
                    Tensor<double, 4> J_iejmab("J_iejmab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    // First term of SI Eq. (S10): (mf|ae) T_ij^{fb}.
                    cg::einsum("meab <- mfea ; fb", &J_iejmab, g_mfae, T_ij_list[source_i_idx * FOUR + source_j_idx]);
                    // Second term of SI Eq. (S10): -(mi|ne) T_nj^{ab}.
                    cg::einsum("meab <- nem ; nab", 1.0, &J_iejmab, -1.0, g_menj_list[source_i_idx], T_mi_list[source_j_idx]);
                    // Final term of SI Eq. (S10): -1/2 (mf|ne) T_nij^{afb}.
                    auto T_mij = T_mni_list[source_j_idx](All, occupied_domain_positions[source_i_idx], All, All, All);
                    cg::einsum("meab <- mfne ; nafb", 1.0, &J_iejmab, -0.5, g_menf, T_mij);

                    for (size_t rep_idx = 0; rep_idx < quadruple_permutations_.size(); ++rep_idx) {
                        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[rep_idx];
                        if (!first_J_representative[rep_idx] || i_idx != source_i_idx || j_idx != source_j_idx) continue;

                        const size_t occupied_key = quadruplet_key(
                            ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                        // J_iej^{mab} contribution to canonical Eq. (50), local SI Eq. (S31).
                        auto T_mkl = T_mni_list[l_idx](All, occupied_domain_positions[k_idx], All, All, All);
                        cg::einsum("abcd <- meab ; mced", &R_ijkl_buf, J_iejmab, T_mkl);
                        cg::permute("abcd <- abcd", 0.0, &R_ijkl_perm, -0.5, R_ijkl_buf);
                        cg::permute("abcd <- cbad", 1.0, &R_ijkl_perm, -1.0, R_ijkl_buf);

                        add_quadruple_permutations(R_J_ijkl, R_ijkl_perm, ijkl_list, occupied_key, 0);
                    }
                }
            }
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

        // K_ijk^{amn}: canonical Eq. (47), local SI Eq. (S11).  Only final
        // representatives addressable through ijk_to_ijkl_perm_idx are retained.
        // Build and symmetrize the two partners together. For j = k only one raw block is needed.
        std::unordered_map<int, Tensor<double, 3>> K_ijkamn_map;
        {
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [i, j, k, l] = quadruple_permutations_[perm_idx];
                const int twin_perm_idx = ijk_to_ijkl_perm_idx.at(
                    triplet_key(ijkl_list[i], ijkl_list[k], ijkl_list[j], naocc));
                if (perm_idx > twin_perm_idx) continue;
                const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                std::array<Tensor<double, 3>, 2> K_raw;
                for (int order = 0; order < nperm; ++order) {
                    const int source = order ? twin_perm_idx : perm_idx;
                    const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                    Tensor<double, 3> K_ijkamn("K_ijkamn raw", nqno_ijkl, nlmo_ijkl, nlmo_ijkl);
                    // First term of SI Eq. (S11): (me|nk) T_ij^{ae}.
                    cg::einsum("amn <- ae ; men", &K_ijkamn, T_ij_list[i_idx * FOUR + j_idx], g_menj_list[k_idx]);
                    // Second term of SI Eq. (S11): 1/2 T_ijk^{aef} (me|nf).
                    auto T_ijk = T_mni_list[k_idx](occupied_domain_positions[i_idx], occupied_domain_positions[j_idx], All, All, All);
                    cg::einsum("amn <- menf ; aef", 1.0, &K_ijkamn, 0.5, g_menf, T_ijk);
                    K_raw[order] = std::move(K_ijkamn);
                }
                for (int order = 0; order < nperm; ++order) {
                    Tensor<double, 3> K_ijkamn = K_raw[order];
                    cg::permute("amn <- anm", 1.0, &K_ijkamn, 1.0, K_raw[nperm - 1 - order]);
                    K_ijkamn_map.emplace(order ? twin_perm_idx : perm_idx, std::move(K_ijkamn));
                }
            }
        }

        // L_ijk^{abm}: canonical Eq. (48), local SI Eqs. (S12)--(S13).
        // As for K, process both orientations together. For i = j they coincide.
        std::unordered_map<int, Tensor<double, 3>> L_ijkabm_map;
        {
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [i, j, k, l] = quadruple_permutations_[perm_idx];
                const int twin_perm_idx = ijk_to_ijkl_perm_idx.at(
                    triplet_key(ijkl_list[j], ijkl_list[i], ijkl_list[k], naocc));
                if (perm_idx > twin_perm_idx) continue;
                const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                std::array<Tensor<double, 3>, 2> L_raw;
                for (int order = 0; order < nperm; ++order) {
                    const int source = order ? twin_perm_idx : perm_idx;
                    const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                    const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx];
                    const int ij = i_j_to_ij_[i][j];

                    Tensor<double, 3> EF_mea = E_eima_list[i_idx];
                    EF_mea += F_iema_list[i_idx];

                    Tensor<double, 3> L_ijkabm("L_ijkabm raw", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    // First term of SI Eq. (S12): (mf|ae) T_ijk^{ebf}.
                    auto T_ijk = T_mni_list[k_idx](occupied_domain_positions[i_idx], occupied_domain_positions[j_idx], All, All, All);
                    cg::einsum("mab <- mfea ; ebf", &L_ijkabm, g_mfae, T_ijk);
                    // Second term of SI Eq. (S12): 1/2 (E_ei^{ma} + F_ie^{ma}) T_jk^{be}.
                    cg::einsum("mab <- mea ; be", 1.0, &L_ijkabm,  0.5, EF_mea, T_ij_list[j_idx * FOUR + k_idx]);
                    // Third term of SI Eq. (S12): F_ke^{ma} T_ij^{eb}.
                    cg::einsum("mab <- mea ; eb", 1.0, &L_ijkabm,  1.0, F_iema_list[k_idx], T_ij_list[i_idx * FOUR + j_idx]);
                    // Fourth term of SI Eq. (S12): -1/2 G_ki^{mn} T_nj^{ab}.
                    cg::einsum("mab <- mn ; nab", 1.0, &L_ijkabm, -0.5, G_ijmn_list[k_idx * FOUR + i_idx], T_mi_list[j_idx]);

                    // Pair-domain delta L term, SI Eq. (S13) and main-text Eqs. (98)--(99).
                    auto S_ijkl_ij = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[ij]);
                    S_ijkl_ij = linalg::triplet(X_qno_[ijkl], S_ijkl_ij, X_pno_[ij], true, false, false);
                    TensorView<double, 2> S_ijkl_ij_view(S_ijkl_ij->get_pointer(), Dim<2>{nqno_ijkl, n_pno_[ij]});

                    const int k_ij = lmopair_to_lmos_dense_[ij][k];
                    Tensor<double, 2> delta_L_qno_pno("delta_L_qno_pno", nqno_ijkl, n_pno_[ij]);
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                        const int m_ij = lmopair_to_lmos_dense_[ij][m];
                        if (m_ij == -1) continue;

                        TensorView<double, 2> delta_L_pair_slice = delta_L_ijk_abm_list[ij](k_ij, m_ij, All, All);
                        cg::einsum("cb <- ca ; ab", &delta_L_qno_pno, S_ijkl_ij_view, delta_L_pair_slice);
                        TensorView<double, 2> L_ijkabm_slice = L_ijkabm(m_ijkl, All, All);
                        cg::einsum("ad <- ab ; db", 1.0, &L_ijkabm_slice, 1.0, delta_L_qno_pno, S_ijkl_ij_view);
                    }
                    L_raw[order] = std::move(L_ijkabm);
                }
                for (int order = 0; order < nperm; ++order) {
                    Tensor<double, 3> L_ijkabm = L_raw[order];
                    cg::permute("mab <- mba", 1.0, &L_ijkabm, 1.0, L_raw[nperm - 1 - order]);
                    L_ijkabm_map.emplace(order ? twin_perm_idx : perm_idx, std::move(L_ijkabm));
                }
            }
        }

        // M_ejk^{abc}: canonical Eq. (49), local SI Eqs. (S14)--(S15).
        std::array<Tensor<double, 4>, 16> M_ejkabc_list;
        {
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                    std::array<Tensor<double, 4>, 2> M_raw;
                    for (int order = 0; order < 2; ++order) {
                        const int p = order ? k_idx : j_idx, q = order ? j_idx : k_idx;
                        const int j = ijkl_list[p], k = ijkl_list[q];
                        const int jk = i_j_to_ij_[j][k];
                        Tensor<double, 4> M_ejkabc("M_ejkabc raw", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        // First term of SI Eq. (S14): 1/2 H_ef^{ab} T_jk^{fc}.
                        cg::einsum("eabc <- efab ; fc", 0.0, &M_ejkabc, 0.5, H_efab, T_ij_list[p * FOUR + q]);
                        // Pair-domain delta M term, SI Eq. (S15) and main-text Eqs. (101)--(102).
                        auto S_ijkl_jk = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[jk]);
                        S_ijkl_jk = linalg::triplet(X_qno_[ijkl], S_ijkl_jk, X_pno_[jk], true, false, false);
                        M_ejkabc += matmul_4d(delta_M_ejk_abc_list[jk], S_ijkl_jk, n_pno_[jk], n_qno_[ijkl]);
                        M_raw[order] = std::move(M_ejkabc);
                    }
                    auto& [M_ejkabc, M_ekjacb_source] = M_raw;
                    cg::permute("eabc <- eacb", 1.0, &M_ejkabc, 1.0, M_ekjacb_source);
                    M_ejkabc_list[j_idx * FOUR + k_idx] = std::move(M_ejkabc);
                }
            }
        }

        // => Form R_ijkl over unique (i, j, k, l) <= //
        Tensor<double, 4> R_ijkl("R_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        R_ijkl.zero();
        Tensor<double, 4> R_ijkl_buffer("R_ijkl_buffer", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

        // Terms with (i, jkl)-type symmetry: SI Eqs. (S22)--(S26).
        constexpr std::array<const char*, 4> single_flush_specs = {
            "abcd <- abcd", "abcd <- bacd", "abcd <- cbad", "abcd <- dbca"};
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            int i = ijkl_list[i_idx];
            auto &[j, k, l] = complementary_triplets[i_idx];

            // Tilde-F_ae directly from T_iajbkcld_[ijkl]
            const std::string t_ebcd = remap_perm4(quadruples_perm_order(i, j, k, l), "ebcd");
            cg::einsum(cg::EinsumFormatString("abcd <- ae ; " + t_ebcd),
                       &R_ijkl_buffer, F_ae_tilde, T_iajbkcld_[ijkl]);

            // Tilde-F_mi and E_eima over complementary T_mijk slices
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                TensorView<double, 4> T_mijk_unsorted = T_nijk_complement_unsorted[i_idx](m_ijkl, All, All, All, All);
                Tensor<double, 4> T_mijk = quadruples_permuter(T_mijk_unsorted, m, j, k, l);

                cg::permute("abcd <- abcd", 1.0, &R_ijkl_buffer, -F_mi_tilde_list[i_idx](m_ijkl), T_mijk);

                Tensor<double, 4> alpha_mijk = form_alpha_ijkl(T_mijk);
                TensorView<double, 2> E_eia = E_eima_list[i_idx](m_ijkl, All, All);
                cg::einsum("abcd <- ea ; ebcd", 1.0, &R_ijkl_buffer, 0.5, E_eia, alpha_mijk);
            }

            cg::permute(cg::PermuteFormatString(single_flush_specs[i_idx]), 1.0, &R_ijkl, 1.0, R_ijkl_buffer);
        }

        // Terms with (ij, kl)-type symmetry: SI Eqs. (S20)--(S34).
        constexpr std::array<std::tuple<int, int>, 6> ijkl_pair_idx = {
            std::make_tuple(0, 1), std::make_tuple(0, 2), std::make_tuple(0, 3),
            std::make_tuple(1, 2), std::make_tuple(1, 3), std::make_tuple(2, 3)};
        constexpr std::array<std::tuple<int, int>, 6> ijkl_pair_idx_complement = {
            std::make_tuple(2, 3), std::make_tuple(1, 3), std::make_tuple(1, 2),
            std::make_tuple(0, 3), std::make_tuple(0, 2), std::make_tuple(0, 1)};
        constexpr std::array<const char*, 6> pair_flush_specs = {
            "abcd <- abcd", "abcd <- acbd", "abcd <- adbc",
            "abcd <- bcad", "abcd <- bdac", "abcd <- cdab"};

        for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
            auto &[i_idx, j_idx] = ijkl_pair_idx[ij_idx];
            auto &[k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
            int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];
            int kl = i_j_to_ij_[k][l];

            R_ijkl_buffer.zero();

            // A_ej^{ab} contribution to canonical Eq. (50), local SI Eq. (S20).
            const int ikl = domain_index(i_j_k_to_ijk_, triplet_key(i, k, l, naocc));
            if (ikl != -1) {
                // (j, i, k, l) contribution
                auto S_ijkl_ikl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ikl]);
                S_ijkl_ikl = linalg::triplet(X_qno_[ijkl], S_ijkl_ikl, X_tno_[ikl], true, false, false);
                auto T_ikl = matmul_3d_permuted(T_iajbkc_clone_[ikl], S_ijkl_ikl, n_tno_[ikl], n_qno_[ijkl], i, k, l);
                cg::einsum("abcd <- eab ; ecd", 1.0, &R_ijkl_buffer, 1.0, A_ejab_list[j_idx], T_ikl);
            }

            const int jkl = domain_index(i_j_k_to_ijk_, triplet_key(j, k, l, naocc));
            if (jkl != -1) {
                // (i, j, k, l) contribution
                auto S_ijkl_jkl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[jkl]);
                S_ijkl_jkl = linalg::triplet(X_qno_[ijkl], S_ijkl_jkl, X_tno_[jkl], true, false, false);
                auto T_jkl = matmul_3d_permuted(T_iajbkc_clone_[jkl], S_ijkl_jkl, n_tno_[jkl], n_qno_[ijkl], j, k, l);
                cg::einsum("abcd <- eba ; ecd", 1.0, &R_ijkl_buffer, 1.0, A_ejab_list[i_idx], T_jkl);
            }

            // B_ij^{am} contribution to canonical Eq. (50), local SI Eq. (S21).
            auto T_mkl_view = T_mni_list[l_idx](All, occupied_domain_positions[k_idx], All, All, All);
            cg::einsum("abcd <- ma ; mbcd", 1.0, &R_ijkl_buffer, -1.0, B_ijam_list[i_idx * FOUR + j_idx], T_mkl_view);
            cg::einsum("abcd <- mb ; macd", 1.0, &R_ijkl_buffer, -1.0, B_ijam_list[j_idx * FOUR + i_idx], T_mkl_view);

            // F_ie^{ma}: SI Eq. (S27) directly from complementary slices without T_imkl/T_jmkl/buffer_b copies.
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                TensorView<double, 4> T_mikl = T_nijk_complement_unsorted[j_idx](m_ijkl, All, All, All, All);
                TensorView<double, 4> T_mjkl = T_nijk_complement_unsorted[i_idx](m_ijkl, All, All, All, All);
                TensorView<double, 2> F_iema_slice = F_iema_list[i_idx](m_ijkl, All, All);
                TensorView<double, 2> F_jemb_slice = F_iema_list[j_idx](m_ijkl, All, All);

                const std::string jmkl_ebcd = remap_perm4(quadruples_perm_order(j, m, k, l), "ebcd");
                const std::string imkl_eacd = remap_perm4(quadruples_perm_order(i, m, k, l), "eacd");
                cg::einsum(cg::EinsumFormatString("abcd <- ea ; " + jmkl_ebcd), 1.0, &R_ijkl_buffer, -0.5, F_iema_slice, T_mjkl);
                cg::einsum(cg::EinsumFormatString("bacd <- ea ; " + jmkl_ebcd), 1.0, &R_ijkl_buffer, -1.0, F_iema_slice, T_mjkl);
                cg::einsum(cg::EinsumFormatString("abcd <- eb ; " + imkl_eacd), 1.0, &R_ijkl_buffer, -0.5, F_jemb_slice, T_mikl);
                cg::einsum(cg::EinsumFormatString("bacd <- eb ; " + imkl_eacd), 1.0, &R_ijkl_buffer, -1.0, F_jemb_slice, T_mikl);
            }

            // G_ij^{mn}: SI Eq. (S28), XPNO projection Eqs. (83)--(85).
            Tensor<double, 4> R_ijkl_buffer_c("R_ijkl_buffer_c", n_xpno_[kl], n_xpno_[kl], n_xpno_[kl], n_xpno_[kl]);
            R_ijkl_buffer_c.zero();
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                    int mn = i_j_to_ij_[m][n];
                    const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));
                    if (mn == -1 || mnkl == -1) continue;

                    const double g_val = (G_ijmn_list[i_idx * FOUR + j_idx])(m_ijkl, n_ijkl);
                    if (stream_xpno_t4_) {
                        const int canonical_kl = (k <= l) ? kl : ij_to_ji_[kl];
                        auto S_mnkl_kl = submatrix_rows_and_cols(
                            *S_pao_, lmoquadruplet_to_paos_[mnkl], lmopair_to_paos_ext_[canonical_kl]);
                        S_mnkl_kl = linalg::triplet(X_qno_[mnkl], S_mnkl_kl, X_xpno_[canonical_kl], true, false, false);
                        Tensor<double, 4> T_mnkl = matmul_4d_permuted(
                            T_iajbkcld_[mnkl], S_mnkl_kl->transpose(), n_qno_[mnkl], n_xpno_[canonical_kl], m, n, k, l);
                        cg::permute("abcd <- abcd", 1.0, &R_ijkl_buffer_c, g_val, T_mnkl);
                    } else {
                        const int kl_key = (k > l) ? ij_to_ji_[kl] : kl;
                        const int mn_key = (m > n) ? ij_to_ji_[mn] : mn;
                        const char* perm_spec = (m > n && k > l) ? "badc <- abcd"
                                              : (m > n)          ? "bacd <- abcd"
                                              : (k > l)          ? "abdc <- abcd"
                                                                 : "abcd <- abcd";
                        cg::permute(cg::PermuteFormatString(perm_spec), 1.0, &R_ijkl_buffer_c, g_val,
                                    T_mnkl_xpno_[kl_key][mn_key]);
                    }
                }
            }
            auto S_ijkl_kl = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_ext_[kl]);
            S_ijkl_kl = linalg::triplet(X_qno_[ijkl], S_ijkl_kl, X_xpno_[kl], true, false, false);
            R_ijkl_buffer += matmul_4d(R_ijkl_buffer_c, S_ijkl_kl, n_xpno_[kl], n_qno_[ijkl]);

            // H_ef^{ab}: SI Eq. (S29) directly from T_iajbkcld_[ijkl].
            const std::string t_efcd = remap_perm4(quadruples_perm_order(i, j, k, l), "efcd");
            cg::einsum(cg::EinsumFormatString("abcd <- efab ; " + t_efcd), 1.0, &R_ijkl_buffer, 1.0, H_efab, T_iajbkcld_[ijkl]);

            // I_eij^{mab} contribution to canonical Eq. (50), local SI Eq. (S30).
            Tensor<double, 4> Z_mkl =
                form_Z_mij(T_mni_list[l_idx](All, occupied_domain_positions[k_idx], All, All, All));
            cg::einsum("abcd <- meab ; mecd", 1.0, &R_ijkl_buffer, 0.5, I_eijmab_list[i_idx * FOUR + j_idx], Z_mkl);

            // K_ijk^{amn}: SI Eq. (S32).
            const int lij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(l, i, j, naocc)));
            const int kij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(k, i, j, naocc)));
            cg::einsum("abcd <- mnabc ; dmn", 1.0, &R_ijkl_buffer, 1.0, T_mni_list[k_idx], K_ijkamn_map.at(lij_perm_idx));
            cg::einsum("abcd <- mnabd ; cmn", 1.0, &R_ijkl_buffer, 1.0, T_mni_list[l_idx], K_ijkamn_map.at(kij_perm_idx));

            // L_ijk^{abm}: SI Eq. (S33).
            const int ijk_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(i, j, k, naocc)));
            const int ijl_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(i, j, l, naocc)));
            cg::einsum("abcd <- mab ; mcd", 1.0, &R_ijkl_buffer, -1.0, L_ijkabm_map.at(ijk_perm_idx), T_mi_list[l_idx]);
            cg::einsum("abcd <- mab ; mdc", 1.0, &R_ijkl_buffer, -1.0, L_ijkabm_map.at(ijl_perm_idx), T_mi_list[k_idx]);

            // M_ejk^{abc}: SI Eq. (S34).
            cg::einsum("abcd <- ea ; ebcd", 1.0, &R_ijkl_buffer, 1.0, T_ij_list[j_idx * FOUR + i_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);
            cg::einsum("abcd <- eb ; eacd", 1.0, &R_ijkl_buffer, 1.0, T_ij_list[i_idx * FOUR + j_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);

            cg::permute(cg::PermuteFormatString(pair_flush_specs[ij_idx]), 1.0, &R_ijkl, 1.0, R_ijkl_buffer);
        }

        // The J contribution was produced pair-by-pair before the K/L/M banks;
        // add it in the historical final position to preserve accumulation order.
        R_ijkl += R_J_ijkl;

        if (disk_qno_integrals_) {
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_ijkl_[ijkl].name(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_ijkl_[ijkl].name(), 0, 0, 0);
        }

        R_iajbkcld[ijkl] = R_ijkl;

    } // end ijkl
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

    std::vector<SharedMatrix> R_ia(naocc);
    std::vector<SharedMatrix> Rn_iajb(n_lmo_pairs);
    std::vector<SharedMatrix> R_iajb(n_lmo_pairs);
    std::vector<SharedMatrix> R_iajbkc(n_lmo_triplets);
    std::vector<Tensor<double, 4>> R_iajbkcld(n_lmo_quadruplets);

    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        R_ia[i] = std::make_shared<Matrix>(n_pno_[ii], 1);
    }

    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij] = std::make_shared<Matrix>(n_pno_[ij], n_pno_[ij]);
    }

    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        R_iajbkc[ijk] = std::make_shared<Matrix>(n_tno_[ijk], n_tno_[ijk] * n_tno_[ijk]);
    }

    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        R_iajbkcld[ijkl] = Tensor<double, 4>("R_iajbkcld", n_qno_[ijkl], n_qno_[ijkl], n_qno_[ijkl], n_qno_[ijkl]);
    }

    std::vector<std::vector<SharedMatrix>> R_ia_buffer(nthreads);
    std::vector<std::vector<SharedMatrix>> R_iajb_buffer(nthreads);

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

        std::time_t time_start = std::time(nullptr);

        for (int miter = 0; miter < n_microiterations; ++miter) {

            // Project T1 into the pair, triplet, and quadruplet virtual spaces.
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
            } // end ijk

    #pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                int ijkl = sorted_quadruplets_[ijkl_sorted];
                const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();

                T_m_ijkl_[ijkl] = Tensor<double, 2>("T_m_ijkl", nlmo_ijkl, n_qno_[ijkl]);
                
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    int mm = i_j_to_ij_[m][m];

                    auto S_ijkl_mm = submatrix_rows_and_cols(*S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[mm]);
                    S_ijkl_mm = linalg::triplet(X_qno_[ijkl], S_ijkl_mm, X_pno_[mm], true, false, false);

                    auto T_m_temp = linalg::doublet(S_ijkl_mm, T_ia_[m]);

                    for (int a_ijkl = 0; a_ijkl < n_qno_[ijkl]; ++a_ijkl) {
                        (T_m_ijkl_[ijkl])(m_ijkl, a_ijkl) = (*T_m_temp)(a_ijkl, 0);
                    }
                } // end m_ijkl
            } // end ijkl
            
            // Create T_iajbkc_clone intermediate
    #pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                int ijk = sorted_triplets_[ijk_sorted];

                T_iajbkc_clone_[ijk] = Tensor<double, 3>("T_ijk", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
                ::memcpy(T_iajbkc_clone_[ijk].data(), T_iajbkc_[ijk]->get_pointer(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));

                U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_clone_[ijk]);
            } // end ijk

            // T1-dress integrals and Fock matrices
            t1_ints();
            t1_fock();

            // spin adapt and then de-adapt triples amplitudes
        #pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                int ijk = sorted_triplets_[ijk_sorted];

                T_iajbkc_clone_[ijk] = triples_spin_desummation(triples_spin_summation(T_iajbkc_clone_[ijk]));
                U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_clone_[ijk]);
                ::memcpy(T_iajbkc_[ijk]->get_pointer(), T_iajbkc_clone_[ijk].data(), n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * sizeof(double));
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
                if (!stream_xpno_t4_) form_T_mnkl_xpno();
                compute_quadruples_residual(R_iajbkcld);
                // Equation (85) consumes the XPNO-projected amplitudes completely;
                // release them before the T3/T2/T1 residual phases begin.
                if (!stream_xpno_t4_) T_mnkl_xpno_.clear();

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
                                        ((*e_qno_[ijkl])(a) + (*e_qno_[ijkl])(b) + (*e_qno_[ijkl])(c) + (*e_qno_[ijkl])(d) - (*F_lmo_)(i,i) 
                                        - (*F_lmo_)(j,j) - (*F_lmo_)(k,k) - (*F_lmo_)(l,l));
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
                    double alpha = (fabs(R_iajbkc[ijk]->rms()) > fabs(R_iajbkc_rms[ijk])) ? quadruples_damping_ratio_ : 0.0;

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
                    R_iajb[ij]->zero();
                    continue;
                }
                double alpha = (fabs(R_iajb[ij]->rms()) > fabs(R_iajb_rms[ij])) ? quadruples_damping_ratio_ : 0.0;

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
            timer_off("DLPNO-CCSDTQ : R_iajb");

            // compute singles amplitude
            timer_on("DLPNO-CCSDTQ : R_ia");
            compute_R_ia_triples(R_ia, R_ia_buffer);

            // Update singles amplitude
            r_curr1 = 0.0;
    #pragma omp parallel for reduction(+ : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                double alpha = (fabs(R_ia[i]->rms()) > fabs(R_ia_rms[i])) ? quadruples_damping_ratio_ : 0.0;

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    (*T_ia_[i])(a_ii, 0) -= (1.0 - alpha) * (*R_ia[i])(a_ii, 0) / (e_pno_[ii]->get(a_ii) - F_lmo_->get(i,i));
                }
                R_ia_rms[i] = R_ia[i]->rms();
                r_curr1 += R_ia_rms[i] * R_ia_rms[i];
            }
            r_curr1 = std::sqrt(r_curr1 / naocc);
            timer_off("DLPNO-CCSDTQ : R_ia");

        } // end miter

        // DIIS Extrapolation
        // Keep the modest T1/T2 data in one item and split the T3 and optional T4
        // banks into bounded vectors. The complete list is still one mathematical
        // DIIS vector: PyDIIS sums every item dot product and applies one coefficient
        // set to all items.
        std::vector<SharedMatrix> T_lower;
        T_lower.reserve(T_ia_.size() + T_iajb_.size());
        T_lower.insert(T_lower.end(), T_ia_.begin(), T_ia_.end());
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);

        std::vector<SharedMatrix> R_lower;
        R_lower.reserve(R_ia.size() + R_iajb.size());
        R_lower.insert(R_lower.end(), R_ia.begin(), R_ia.end());
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            if (schur_ && i_j_to_ij_weak_[i][j] != -1) continue;
            T_lower.push_back(schur_ ? T_iajb_large_[ij] : T_iajb_[ij]);
            R_lower.push_back(R_iajb[ij]);
        }

        auto T_lower_flat = flatten_mats(T_lower);
        auto R_lower_flat = flatten_mats(R_lower);
        auto T3_chunks = flatten_mats_chunked(T_iajbkc_, "LCCSDTQ T3 DIIS");
        auto R3_chunks = flatten_mats_chunked(R_iajbkc, "LCCSDTQ R3 DIIS");
        std::vector<SharedVector> T4_chunks;
        std::vector<SharedVector> R4_chunks;
        if (extrapolate_t4_) {
            T4_chunks = flatten_rank4_diis_chunks(T_iajbkcld_, "LCCSDTQ T4 DIIS");
            R4_chunks = flatten_rank4_diis_chunks(R_iajbkcld, "LCCSDTQ R4 DIIS");
        }

        std::vector<SharedVector> T_diis_items;
        T_diis_items.reserve(1 + T3_chunks.size() + T4_chunks.size());
        T_diis_items.push_back(T_lower_flat);
        T_diis_items.insert(T_diis_items.end(), T3_chunks.begin(), T3_chunks.end());
        T_diis_items.insert(T_diis_items.end(), T4_chunks.begin(), T4_chunks.end());
        std::vector<SharedVector> R_diis_items;
        R_diis_items.reserve(1 + R3_chunks.size() + R4_chunks.size());
        R_diis_items.push_back(R_lower_flat);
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
        R_lower_flat.reset();
        diis.extrapolate_from_list(T_diis_items);

        copy_flat_mats(T_lower_flat, T_lower);
        if (schur_) project_doubles(T_iajb_large_, T_iajb_);
        copy_flat_mats_chunked(T3_chunks, T_iajbkc_);
        if (extrapolate_t4_) copy_rank4_diis_chunks(T4_chunks, T_iajbkcld_);

        // evaluate energy and convergence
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
        r_converged &= fabs(r_curr4) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        // Raw full-quadruples energy in the T_CUT_TNO_FULL/T_CUT_QNO_FULL
        // spaces. compute_energy() adds both semicanonical truncation errors.
        e_lccsdtq_ = e_curr - e_weak;
        de_weak_ = e_weak;

        std::time_t time_stop = std::time(nullptr);

        outfile->Printf("  @LCCSDTQ iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %10.3e %8d\n", iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2, r_curr3, r_curr4, (int)time_stop - (int)time_start);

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

    // estimate_memory() may activate disk-backed QNO integrals, so defer all
    // full-quadruples PSIO setup until the effective storage policy is known.
    if (write_qia_pno_) {
        psio_->open(PSIF_DLPNO_QIA_PNO, PSIO_OPEN_OLD);
    }
    if (write_qab_pno_) {
        psio_->open(PSIF_DLPNO_QAB_PNO, PSIO_OPEN_OLD);
    }
    if (disk_ints_) {
        psio_->open(PSIF_DLPNO_QIA_TNO, PSIO_OPEN_OLD);
        psio_->open(PSIF_DLPNO_QAB_TNO, PSIO_OPEN_OLD);
    }
    if (disk_qno_integrals_) {
        psio_->open(PSIF_DLPNO_QIA_QNO, PSIO_OPEN_NEW);
        psio_->open(PSIF_DLPNO_QAB_QNO, PSIO_OPEN_NEW);
    }

    timer_on("DLPNO-CCSDTQ : Compute Integrals");
    compute_integrals();
    timer_off("DLPNO-CCSDTQ : Compute Integrals");

    // Compute DLPNO-CCSDTQ energy
    timer_on("DLPNO-CCSDTQ : LCCSDTQ iterations");
    lccsdtq_iterations();
    timer_off("DLPNO-CCSDTQ : LCCSDTQ iterations");

    // Close the PSIO files used for triples and quadruples intermediates.
    if (write_qia_pno_) {
        psio_->close(PSIF_DLPNO_QIA_PNO, 0);
    }

    if (write_qab_pno_) {
        psio_->close(PSIF_DLPNO_QAB_PNO, 0);
    }

    if (disk_ints_) {
        psio_->close(PSIF_DLPNO_QIA_TNO, 0);
        psio_->close(PSIF_DLPNO_QAB_TNO, 0);
    }

    if (disk_qno_integrals_) {
        psio_->close(PSIF_DLPNO_QIA_QNO, 0);
        psio_->close(PSIF_DLPNO_QAB_QNO, 0);
    }

    timer_off("DLPNO-CCSDTQ");

    double e_scf = reference_energy_;
    double e_ccsdtq_corr = e_lccsdtq_ + de_tno_ + de_qno_ + de_lccsdt_q_screened_ +
                           de_lccsd_t_screened_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsdtq_total = e_scf + e_ccsdtq_corr;

    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDTQ CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CCSDTQ TOTAL ENERGY", e_ccsdtq_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdtq_total);
    set_scalar_variable("Q CORRECTION ENERGY",
                        e_ccsdtq_total - variables_["CCSDT TOTAL ENERGY"]);
    set_scalar_variable("DLPNO TNO TRUNCATION ERROR", de_tno_);
    set_scalar_variable("DLPNO QNO TRUNCATION ERROR", de_qno_);

    print_results();

    return e_ccsdtq_total;
}

void DLPNOCCSDTQ::print_results() {
    const int naocc = i_j_to_ij_.size();
    double t1_diagnostic = 0.0;
#pragma omp parallel for reduction(+ : t1_diagnostic)
    for (int i = 0; i < naocc; ++i) {
        t1_diagnostic += T_ia_[i]->vector_dot(T_ia_[i]);
    }
    t1_diagnostic = std::sqrt(t1_diagnostic / (2.0 * naocc));
    outfile->Printf("\n  T1 Diagnostic: %8.8f \n", t1_diagnostic);
    set_scalar_variable("CC T1 DIAGNOSTIC", t1_diagnostic);

    const double total_correlation =
        e_lccsdtq_ + de_tno_ + de_qno_ + de_lccsdt_q_screened_ + de_lccsd_t_screened_ + de_weak_ +
        de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdtq_minus_ccsdt = total_energy - variables_["CCSDT TOTAL ENERGY"];
    const double ccsdtq_minus_ccsdt_q = total_energy - variables_["CCSDT(Q) TOTAL ENERGY"];

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDTQ Correlation Energy: %16.12f \n", total_correlation);
    outfile->Printf("    LCCSDTQ Correlation Energy:           %16.12f \n", e_lccsdtq_);
    outfile->Printf("    TNO Truncation Error:                 %16.12f \n", de_tno_);
    outfile->Printf("    QNO Truncation Error:                 %16.12f \n", de_qno_);
    outfile->Printf("    Screened Triplets Contribution:       %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("    Screened Quadruplets Contribution:    %16.12f \n", de_lccsdt_q_screened_);
    outfile->Printf("    CCSDTQ - CCSDT Energy:                %16.12f \n", ccsdtq_minus_ccsdt);
    outfile->Printf("    CCSDTQ - CCSDT(Q) Energy:             %16.12f \n", ccsdtq_minus_ccsdt_q);
    outfile->Printf("\n\n  @Total DLPNO-CCSDTQ Energy: %16.12f \n", total_energy);
}

} // namespace dlpno
} // namespace psi
