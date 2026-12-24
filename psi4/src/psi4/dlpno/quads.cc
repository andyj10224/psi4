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
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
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
using einsums::RuntimeTensor;
using einsums::RuntimeTensorView;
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

// Direct 4-index overlap projection via 4 cyclic left-shift DGEMMs on thread-local scratch:
//   transpose_X == false: out[a,b,c,d] = beta * out + alpha * sum_{I,J,K,L} X[a,I] X[b,J] X[c,K] X[d,L] A[I,J,K,L]
//   transpose_X == true:  out[a,b,c,d] = beta * out + alpha * sum_{I,J,K,L} X[I,a] X[J,b] X[K,c] X[L,d] A[I,J,K,L]
void project_4d_into(const Tensor<double, 4>& A, const Tensor<double, 2>& X,
                     int dim_old, int dim_new, double alpha, double beta,
                     TensorView<double, 4> out, bool transpose_X = false) {
    const size_t n_old = static_cast<size_t>(dim_old);
    const size_t n_new = static_cast<size_t>(dim_new);
    if (n_old == 0 || n_new == 0) {
        if (beta == 0.0 && n_new > 0) std::fill_n(out.data(), n_new * n_new * n_new * n_new, 0.0);
        return;
    }
    thread_local std::vector<double> buf1;
    thread_local std::vector<double> buf2;
    thread_local std::vector<double> buf3;
    const size_t need1 = n_new * n_old * n_old * n_old;
    const size_t need2 = n_new * n_new * n_old * n_old;
    const size_t need3 = n_new * n_new * n_new * n_old;
    if (buf1.size() < need1) buf1.resize(need1);
    if (buf2.size() < need2) buf2.resize(need2);
    if (buf3.size() < need3) buf3.resize(need3);

    const TensorView<double, 2> A_2d(const_cast<double*>(A.data()), Dim<2>{n_old * n_old * n_old, n_old});
    TensorView<double, 2> t1_write(buf1.data(), Dim<2>{n_new, n_old * n_old * n_old});
    const TensorView<double, 2> t1_read(buf1.data(), Dim<2>{n_new * n_old * n_old, n_old});
    TensorView<double, 2> t2_write(buf2.data(), Dim<2>{n_new, n_new * n_old * n_old});
    const TensorView<double, 2> t2_read(buf2.data(), Dim<2>{n_new * n_new * n_old, n_old});
    TensorView<double, 2> t3_write(buf3.data(), Dim<2>{n_new, n_new * n_new * n_old});
    const TensorView<double, 2> t3_read(buf3.data(), Dim<2>{n_new * n_new * n_new, n_old});
    TensorView<double, 2> out_2d(out.data(), Dim<2>{n_new, n_new * n_new * n_new});

    if (!transpose_X) {
        linear_algebra::gemm<false, true>(1.0, X, A_2d, 0.0, &t1_write);
        linear_algebra::gemm<false, true>(1.0, X, t1_read, 0.0, &t2_write);
        linear_algebra::gemm<false, true>(1.0, X, t2_read, 0.0, &t3_write);
        linear_algebra::gemm<false, true>(alpha, X, t3_read, beta, &out_2d);
    } else {
        linear_algebra::gemm<true, true>(1.0, X, A_2d, 0.0, &t1_write);
        linear_algebra::gemm<true, true>(1.0, X, t1_read, 0.0, &t2_write);
        linear_algebra::gemm<true, true>(1.0, X, t2_read, 0.0, &t3_write);
        linear_algebra::gemm<true, true>(alpha, X, t3_read, beta, &out_2d);
    }
}

void project_4d_permuted_into(const Tensor<double, 4>& A, const Tensor<double, 2>& X,
                              int dim_old, int dim_new, const char* perm_src,
                              double alpha, double beta, Tensor<double, 4>& out,
                              bool transpose_X = false) {
    const size_t n_new = static_cast<size_t>(dim_new);
    const bool is_identity = (perm_src[0] == 'a' && perm_src[1] == 'b' && perm_src[2] == 'c' && perm_src[3] == 'd');
    if (is_identity) {
        project_4d_into(A, X, dim_old, dim_new, alpha, beta,
                        TensorView<double, 4>(out.data(), Dim<4>{n_new, n_new, n_new, n_new}), transpose_X);
        return;
    }
    thread_local std::vector<double> buf4;
    const size_t need4 = n_new * n_new * n_new * n_new;
    if (buf4.size() < need4) buf4.resize(need4);
    TensorView<double, 4> proj_view(buf4.data(), Dim<4>{n_new, n_new, n_new, n_new});
    project_4d_into(A, X, dim_old, dim_new, 1.0, 0.0, proj_view, transpose_X);
    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + perm_src), beta, &out, alpha, proj_view);
}

// Reusable per-thread symbolic ComputeGraph for DLPNO-CCSDTQ canonical 4-index integrals and
// dressed F~/E/F/G/H intermediates (canonical Eqs. (39)-(44), local SI Eqs. (S3)-(S8)).
struct QuadResidualPrepGraph {
    cg::Graph graph{"ccsdtq_prep_tpl"};
    Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    Tensor<double, 3> q_vv_t1{"q_vv_t1", 1, 1, 1};
    Tensor<double, 4> T_mn{"T_mn", 1, 1, 1, 1};
    std::array<Tensor<double, 2>, 4> q_io_t1;
    std::array<Tensor<double, 2>, 4> q_iv_t1;
    std::array<Tensor<double, 3>, 4> T_mi;
    std::array<Tensor<double, 3>, 4> U_mi;
    std::array<Tensor<double, 2>, 16> T_ij;

    // Outputs
    std::array<Tensor<double, 3>, 4> g_menj;
    std::array<Tensor<double, 3>, 4> L_menj;
    std::array<Tensor<double, 3>, 4> g_meai;
    std::array<Tensor<double, 3>, 4> g_miae;
    Tensor<double, 4> g_menf{"g_menf", 1, 1, 1, 1};
    Tensor<double, 4> L_menf{"L_menf", 1, 1, 1, 1};
    Tensor<double, 4> g_mfae{"g_mfae", 1, 1, 1, 1};
    Tensor<double, 4> L_mfae{"L_mfae", 1, 1, 1, 1};
    Tensor<double, 2> F_ae_tilde{"F_ae_tilde", 1, 1};
    std::array<Tensor<double, 1>, 4> F_mi_tilde;
    std::array<Tensor<double, 3>, 4> E_eima;
    std::array<Tensor<double, 3>, 4> F_iema;
    std::array<Tensor<double, 2>, 16> G_ijmn;
    Tensor<double, 4> H_efab{"H_efab", 1, 1, 1, 1};

    QuadResidualPrepGraph() {
        for (int p = 0; p < 4; ++p) {
            const std::string s = std::to_string(p);
            q_io_t1[p] = Tensor<double, 2>("q_io_t1_" + s, 1, 1);
            q_iv_t1[p] = Tensor<double, 2>("q_iv_t1_" + s, 1, 1);
            T_mi[p] = Tensor<double, 3>("T_mi_" + s, 1, 1, 1);
            U_mi[p] = Tensor<double, 3>("U_mi_" + s, 1, 1, 1);
            g_menj[p] = Tensor<double, 3>("g_menj_" + s, 1, 1, 1);
            L_menj[p] = Tensor<double, 3>("L_menj_" + s, 1, 1, 1);
            g_meai[p] = Tensor<double, 3>("g_meai_" + s, 1, 1, 1);
            g_miae[p] = Tensor<double, 3>("g_miae_" + s, 1, 1, 1);
            F_mi_tilde[p] = Tensor<double, 1>("F_mi_tilde_" + s, 1);
            E_eima[p] = Tensor<double, 3>("E_eima_" + s, 1, 1, 1);
            F_iema[p] = Tensor<double, 3>("F_iema_" + s, 1, 1, 1);
        }
        for (int p = 0; p < 16; ++p) {
            const std::string s = std::to_string(p);
            T_ij[p] = Tensor<double, 2>("T_ij_" + s, 1, 1);
            G_ijmn[p] = Tensor<double, 2>("G_ijmn_" + s, 1, 1);
        }

        auto& H_tmp = graph.scratch<double, 4>("H_tmp", 1, 1, 1, 1);
        auto& g_mnef = graph.scratch<double, 4>("g_mnef", 1, 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            for (int idx = 0; idx < 4; ++idx) {
                cg::einsum("men <- Qme ; Qn", 0.0, &g_menj[idx], 1.0, q_ov, q_io_t1[idx]);
                cg::axpby(2.0, g_menj[idx], 0.0, &L_menj[idx]);
                cg::permute("men <- nem", 1.0, &L_menj[idx], -1.0, g_menj[idx]);
                cg::einsum("mea <- Qme ; Qa", 0.0, &g_meai[idx], 1.0, q_ov, q_iv_t1[idx]);
                cg::einsum("mea <- Qm ; Qea", 0.0, &g_miae[idx], 1.0, q_io_t1[idx], q_vv_t1);
            }
            cg::einsum("menf <- Qme ; Qnf", 0.0, &g_menf, 1.0, q_ov, q_ov);
            cg::axpby(2.0, g_menf, 0.0, &L_menf);
            cg::permute("menf <- mfne", 1.0, &L_menf, -1.0, g_menf);
            cg::einsum("mfea <- Qmf ; Qea", 0.0, &g_mfae, 1.0, q_ov, q_vv_t1);
            cg::axpby(2.0, g_mfae, 0.0, &L_mfae);
            cg::permute("mfea <- mefa", 1.0, &L_mfae, -1.0, g_mfae);

            // Tilde F_ae: canonical Eq. (39), local SI Eq. (S3).
            cg::einsum("ae <- nmfa ; nfme", 1.0, &F_ae_tilde, -1.0, T_mn, L_menf);

            // Tilde F_mi (Eq. (40), SI Eq. (S4)), E_ei^{ma} (Eq. (41), SI Eq. (S5)),
            // and F_ie^{ma} (Eq. (42), SI Eq. (S6)).
            for (int i_idx = 0; i_idx < 4; ++i_idx) {
                cg::einsum("m <- menf ; nfe", 1.0, &F_mi_tilde[i_idx], 1.0, L_menf, T_mi[i_idx]);

                cg::axpby(2.0, g_meai[i_idx], 0.0, &E_eima[i_idx]);
                cg::axpy(-1.0, g_miae[i_idx], &E_eima[i_idx]);
                cg::einsum("mea <- menf ; nfa", 1.0, &E_eima[i_idx], 1.0, L_menf, U_mi[i_idx]);

                cg::axpby(1.0, g_miae[i_idx], 0.0, &F_iema[i_idx]);
                cg::einsum("mea <- mfne ; naf", 1.0, &F_iema[i_idx], -1.0, g_menf, T_mi[i_idx]);
            }

            // G_ij^{mn}: canonical Eq. (43), local SI Eq. (S7).
            for (int i_idx = 0; i_idx < 4; ++i_idx) {
                for (int j_idx = 0; j_idx < 4; ++j_idx) {
                    auto& G_ij = G_ijmn[i_idx * 4 + j_idx];
                    cg::einsum("mn <- Qm ; Qn", 0.0, &G_ij, 1.0, q_io_t1[i_idx], q_io_t1[j_idx]);
                    cg::einsum("mn <- menf ; ef", 1.0, &G_ij, 1.0, g_menf, T_ij[i_idx * 4 + j_idx]);
                }
            }

            // H_ef^{ab}: canonical Eq. (44), local SI Eq. (S8).
            cg::einsum("eafb <- Qea ; Qfb", 0.0, &H_tmp, 1.0, q_vv_t1, q_vv_t1);
            cg::permute("efab <- eafb", 0.0, &H_efab, 1.0, H_tmp);
            cg::permute("mnef <- menf", 0.0, &g_mnef, 1.0, g_menf);
            cg::einsum("efab <- mnef ; mnab", 1.0, &H_efab, 1.0, g_mnef, T_mn);
        }

        graph.annotate_dims(q_ov, {"naux", "nlmo", "nqno"});
        graph.annotate_dims(q_vv_t1, {"naux", "nqno", "nqno"});
        graph.annotate_dims(T_mn, {"nlmo", "nlmo", "nqno", "nqno"});
        graph.annotate_dims(g_menf, {"nlmo", "nqno", "nlmo", "nqno"});
        graph.annotate_dims(L_menf, {"nlmo", "nqno", "nlmo", "nqno"});
        graph.annotate_dims(g_mfae, {"nlmo", "nqno", "nqno", "nqno"});
        graph.annotate_dims(L_mfae, {"nlmo", "nqno", "nqno", "nqno"});
        graph.annotate_dims(F_ae_tilde, {"nqno", "nqno"});
        graph.annotate_dims(H_efab, {"nqno", "nqno", "nqno", "nqno"});
        for (int p = 0; p < 4; ++p) {
            graph.annotate_dims(q_io_t1[p], {"naux", "nlmo"});
            graph.annotate_dims(q_iv_t1[p], {"naux", "nqno"});
            graph.annotate_dims(T_mi[p], {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(U_mi[p], {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(g_menj[p], {"nlmo", "nqno", "nlmo"});
            graph.annotate_dims(L_menj[p], {"nlmo", "nqno", "nlmo"});
            graph.annotate_dims(g_meai[p], {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(g_miae[p], {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(F_mi_tilde[p], {"nlmo"});
            graph.annotate_dims(E_eima[p], {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(F_iema[p], {"nlmo", "nqno", "nqno"});
        }
        for (int p = 0; p < 16; ++p) {
            graph.annotate_dims(T_ij[p], {"nqno", "nqno"});
            graph.annotate_dims(G_ijmn[p], {"nlmo", "nlmo"});
        }
        graph.apply<cg::passes::ScaleAbsorption>();
        graph.apply<cg::passes::PermuteFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>();
    }
};

inline int quad_equality_mask(int i, int j, int k, int l) {
    return ((i == j) ? 4 : 0) | ((j == k) ? 2 : 0) | ((k == l) ? 1 : 0);
}

inline std::array<int, 4> rep_ijkl_for_mask(int mask) {
    std::array<int, 4> r{0, 0, 0, 0};
    r[1] = (mask & 4) ? r[0] : (r[0] + 1);
    r[2] = (mask & 2) ? r[1] : (r[1] + 1);
    r[3] = (mask & 1) ? r[2] : (r[2] + 1);
    return r;
}

constexpr int quad_pair_pos(int i, int j) {
    if (i > j) std::swap(i, j);
    return i * 4 - (i * (i - 1)) / 2 + (j - i);
}

// Reusable per-thread symbolic ComputeGraph for Algorithm 1-2 Gamma + semicanonical T4
// (Jiang et al., J. Chem. Phys. 162, 174104 (2025), Eqs. (19)-(20), (47)-(50)).
// Keyed by the 3-bit canonical quadruplet equality mask (at most 5 distinct patterns exist).
struct QuadGammaGraph {
    cg::Graph graph{"ccsdt_q_gamma_tpl"};
    std::unordered_set<std::string> active_slots;

    Tensor<double, 2> metric_inv_sqrt{"metric_inv_sqrt", 1, 1};
    Tensor<double, 2> X_qno{"X_qno", 1, 1};
    std::array<Tensor<double, 2>, 4> q_io_raw = {
        Tensor<double, 2>("q_io_raw_0", 1, 1), Tensor<double, 2>("q_io_raw_1", 1, 1),
        Tensor<double, 2>("q_io_raw_2", 1, 1), Tensor<double, 2>("q_io_raw_3", 1, 1)};
    std::array<Tensor<double, 2>, 4> q_iv_pao = {
        Tensor<double, 2>("q_iv_pao_0", 1, 1), Tensor<double, 2>("q_iv_pao_1", 1, 1),
        Tensor<double, 2>("q_iv_pao_2", 1, 1), Tensor<double, 2>("q_iv_pao_3", 1, 1)};
    Tensor<double, 3> q_ov_raw{"q_ov_raw", 1, 1, 1};
    Tensor<double, 3> q_vv_raw{"q_vv_raw", 1, 1, 1};
    std::array<Tensor<double, 2>, 10> T_ijab;
    std::array<Tensor<double, 4>, 10> T_mkl;
    std::array<Tensor<double, 3>, 16> T_jkl;
    std::array<Tensor<double, 3>, 4> T_mkac;
    RuntimeTensor<double> e_shift{"e_shift", {1}};

    std::array<Tensor<double, 3>, 4> K_iabe;
    std::array<Tensor<double, 2>, 16> K_iajm;
    std::array<Tensor<double, 2>, 10> K_iajb;
    Tensor<double, 4> gamma_ijkl{"gamma_ijkl", 1, 1, 1, 1};
    Tensor<double, 4> T_ijkl{"T_ijkl", 1, 1, 1, 1};

    QuadGammaGraph(int mask,
                   const std::array<std::tuple<int, int, int, int>, 24>& quad_perms,
                   const std::array<const char*, 24>& quad_perm_labels) {
        const auto rep = rep_ijkl_for_mask(mask);
        constexpr int rep_nocc = 4;
        constexpr int n_occ = 4;

        for (int p = 0; p < 10; ++p) {
            T_ijab[p] = Tensor<double, 2>("T_ijab_" + std::to_string(p), 1, 1);
            T_mkl[p] = Tensor<double, 4>("T_mkl_" + std::to_string(p), 1, 1, 1, 1);
            K_iajb[p] = Tensor<double, 2>("K_iajb_" + std::to_string(p), 1, 1);
        }
        for (int p = 0; p < 16; ++p) {
            T_jkl[p] = Tensor<double, 3>("T_jkl_" + std::to_string(p), 1, 1, 1);
            K_iajm[p] = Tensor<double, 2>("K_iajm_" + std::to_string(p), 1, 1);
        }
        for (int p = 0; p < 4; ++p) {
            T_mkac[p] = Tensor<double, 3>("T_mkac_" + std::to_string(p), 1, 1, 1);
            K_iabe[p] = Tensor<double, 3>("K_iabe_" + std::to_string(p), 1, 1, 1);
        }

        auto add_perms = [&](Tensor<double, 4>& result, const Tensor<double, 4>& X, size_t occupied_key, int term) {
            const double scale = (term == 1 || term == 3 || term == 6) ? 2.0 : 1.0;
            for (size_t perm_idx = 0; perm_idx < quad_perms.size(); ++perm_idx) {
                const auto& [pi, pj, pk, pl] = quad_perms[perm_idx];
                if ((term == 1 && pk > pl) || (term == 3 && pi > pj) || (term == 6 && pi > pk)) continue;
                if (quadruplet_key(rep[pi], rep[pj], rep[pk], rep[pl], rep_nocc) != occupied_key) continue;
                if (perm_idx == 0) {
                    cg::axpy(scale, X, &result);
                } else {
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + quad_perm_labels[perm_idx]),
                                1.0, &result, scale, X);
                }
            }
        };

        auto& q_iv_qno = graph.scratch<double, 2>("q_iv_qno", 1, 1);
        std::array<Tensor<double, 2>*, 4> q_io_list, q_iv_list;
        for (int p = 0; p < 4; ++p) {
            q_io_list[p] = &graph.scratch<double, 2>("q_io_" + std::to_string(p), 1, 1);
            q_iv_list[p] = &graph.scratch<double, 2>("q_iv_" + std::to_string(p), 1, 1);
        }
        auto& q_ov_ein = graph.scratch<double, 3>("q_ov", 1, 1, 1);
        auto& q_vv_ein = graph.scratch<double, 3>("q_vv", 1, 1, 1);
        auto& gamma_perm = graph.scratch<double, 4>("gamma_perm", 1, 1, 1, 1);
        std::array<Tensor<double, 2>*, 10> K_minj_list;
        for (int i_idx = 0; i_idx < n_occ; ++i_idx) {
            for (int j_idx = i_idx; j_idx < n_occ; ++j_idx) {
                const int ij_pos = quad_pair_pos(i_idx, j_idx);
                K_minj_list[ij_pos] = &graph.scratch<double, 2>("K_minj_" + std::to_string(ij_pos), 1, 1);
            }
        }
        auto& gamma_term3 = graph.scratch<double, 3>("gamma_term3", 1, 1, 1);
        std::array<Tensor<double, 3>*, 4> K_iame_list, K_mibe_list;
        for (int idx = 0; idx < n_occ; ++idx) {
            K_iame_list[idx] = &graph.scratch<double, 3>("K_iame_" + std::to_string(idx), 1, 1, 1);
            K_mibe_list[idx] = &graph.scratch<double, 3>("K_mibe_" + std::to_string(idx), 1, 1, 1);
        }
        auto& gamma_term4 = graph.scratch<double, 3>("gamma_term4", 1, 1, 1);
        auto& gamma_term5 = graph.scratch<double, 3>("gamma_term5", 1, 1, 1);
        std::array<Tensor<double, 3>*, 16> theta_list{};
        auto& D_ijkl = graph.declare_runtime_tensor<double>("D_ijkl", {1, 1, 1, 1}, true);
        auto& step_ijkl = graph.declare_runtime_tensor<double>("step_ijkl", {1, 1, 1, 1}, true);

        {
            cg::CaptureGuard const guard(graph);

            // Metric^{-1/2} multiplication (Eqs. 47-50)
            for (int p = 0; p < 4; ++p) {
                cg::einsum("Pm <- PQ ; Qm", 0.0, q_io_list[p], 1.0, metric_inv_sqrt, q_io_raw[p]);
                cg::einsum("Qa <- Qu ; ua", 0.0, &q_iv_qno, 1.0, q_iv_pao[p], X_qno);
                cg::einsum("Pa <- PQ ; Qa", 0.0, q_iv_list[p], 1.0, metric_inv_sqrt, q_iv_qno);
            }
            cg::einsum("Pma <- PQ ; Qma", 0.0, &q_ov_ein, 1.0, metric_inv_sqrt, q_ov_raw);
            cg::einsum("Pab <- PQ ; Qab", 0.0, &q_vv_ein, 1.0, metric_inv_sqrt, q_vv_raw);

            // Algorithm 1 intermediates for canonical Eq. (19) and Eqs. (25)-(26)
            for (int idx = 0; idx < n_occ; ++idx) {
                cg::einsum("abe <- Qa ; Qbe", 0.0, &K_iabe[idx], 1.0, *q_iv_list[idx], q_vv_ein);
            }
            for (int i_idx = 0; i_idx < n_occ; ++i_idx) {
                for (int j_idx = 0; j_idx < n_occ; ++j_idx) {
                    cg::einsum("am <- Qa ; Qm", 0.0, &K_iajm[i_idx * n_occ + j_idx], 1.0, *q_iv_list[i_idx], *q_io_list[j_idx]);
                }
                for (int j_idx = i_idx; j_idx < n_occ; ++j_idx) {
                    cg::einsum("ab <- Qa ; Qb", 0.0, &K_iajb[quad_pair_pos(i_idx, j_idx)], 1.0, *q_iv_list[i_idx], *q_iv_list[j_idx]);
                }
            }

            // Terms 1 and 2 (canonical Eq. (19), Algorithm 2):
            // +(i'a|be) t_{j'k'l'}^{ecd} - (i'a|j'm) t_{mk'l'}^{bcd}
            {
                std::unordered_set<size_t> computed_terms_12;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quad_perms) {
                    if (k_idx > l_idx) continue;
                    const size_t occupied_permutation = quadruplet_key(rep[i_idx], rep[j_idx], rep[k_idx], rep[l_idx], rep_nocc);
                    if (!computed_terms_12.insert(occupied_permutation).second) continue;

                    const int kl_pos = quad_pair_pos(k_idx, l_idx);
                    const int ij_idx = i_idx * n_occ + j_idx;
                    cg::einsum("abcd <- abe ; ecd", 0.0, &gamma_perm, 1.0, K_iabe[i_idx], T_jkl[ij_idx]);
                    cg::einsum("abcd <- am ; mbcd", 1.0, &gamma_perm, -1.0, K_iajm[ij_idx], T_mkl[kl_pos]);
                    add_perms(gamma_ijkl, gamma_perm, occupied_permutation, 1);
                }
            }

            // Term 3: +(mi'|nj') t_{mk'}^{ac} t_{nl'}^{bd} (canonical Eq. (19), Algorithm 2).
            {
                for (int i_idx = 0; i_idx < n_occ; ++i_idx) {
                    for (int j_idx = i_idx; j_idx < n_occ; ++j_idx) {
                        const int ij_pos = quad_pair_pos(i_idx, j_idx);
                        cg::einsum("mn <- Qm ; Qn", 0.0, K_minj_list[ij_pos], 1.0, *q_io_list[i_idx], *q_io_list[j_idx]);
                    }
                }
                std::unordered_set<size_t> computed_term_3;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quad_perms) {
                    if (i_idx > j_idx) continue;
                    const size_t occupied_permutation = quadruplet_key(rep[i_idx], rep[j_idx], rep[k_idx], rep[l_idx], rep_nocc);
                    if (!computed_term_3.insert(occupied_permutation).second) continue;

                    const int ij_pos = quad_pair_pos(i_idx, j_idx);
                    cg::einsum("nac <- mn ; mac", 0.0, &gamma_term3, 1.0, *K_minj_list[ij_pos], T_mkac[k_idx]);
                    cg::einsum("abcd <- nac ; nbd", 0.0, &gamma_perm, 1.0, gamma_term3, T_mkac[l_idx]);
                    add_perms(gamma_ijkl, gamma_perm, occupied_permutation, 3);
                }
            }

            // Terms 4 and 5: -2(i'a|me) t_{k'j'}^{eb} t_{ml'}^{cd} - 2(be|mi') t_{k'j'}^{ce} t_{ml'}^{ad}
            // (canonical Eq. (19), Algorithm 2).
            {
                for (int idx = 0; idx < n_occ; ++idx) {
                    cg::einsum("ame <- Qa ; Qme", 0.0, K_iame_list[idx], 1.0, *q_iv_list[idx], q_ov_ein);
                    cg::einsum("mbe <- Qm ; Qbe", 0.0, K_mibe_list[idx], 1.0, *q_io_list[idx], q_vv_ein);
                }
                std::unordered_set<size_t> computed_terms_45;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quad_perms) {
                    const size_t occupied_permutation = quadruplet_key(rep[i_idx], rep[j_idx], rep[k_idx], rep[l_idx], rep_nocc);
                    if (!computed_terms_45.insert(occupied_permutation).second) continue;

                    const int kj_pos = quad_pair_pos(k_idx, j_idx);
                    cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("amb <- ame ; eb")
                                              : cg::EinsumFormatString("amb <- ame ; be"),
                               0.0, &gamma_term4, 1.0, *K_iame_list[i_idx], T_ijab[kj_pos]);
                    cg::einsum("abcd <- amb ; mcd", 0.0, &gamma_perm, -2.0, gamma_term4, T_mkac[l_idx]);

                    cg::einsum(k_idx <= j_idx ? cg::EinsumFormatString("mbc <- mbe ; ce")
                                              : cg::EinsumFormatString("mbc <- mbe ; ec"),
                               0.0, &gamma_term5, 1.0, *K_mibe_list[i_idx], T_ijab[kj_pos]);
                    cg::einsum("abcd <- mad ; mbc", 1.0, &gamma_perm, -2.0, T_mkac[l_idx], gamma_term5);
                    add_perms(gamma_ijkl, gamma_perm, occupied_permutation, 4);
                }
            }

            // Term 6: +(cf|ae) t_{i'j'}^{eb} t_{k'l'}^{fd} (canonical Eq. (19), Algorithm 2).
            {
                std::unordered_set<size_t> computed_term_6;
                for (const auto& [i_idx, j_idx, k_idx, l_idx] : quad_perms) {
                    if (i_idx > k_idx) continue;
                    const size_t occupied_permutation = quadruplet_key(rep[i_idx], rep[j_idx], rep[k_idx], rep[l_idx], rep_nocc);
                    if (!computed_term_6.insert(occupied_permutation).second) continue;

                    const int ij_idx = i_idx * n_occ + j_idx;
                    const int kl_idx = k_idx * n_occ + l_idx;
                    for (const int pq : {ij_idx, kl_idx}) {
                        if (theta_list[pq] != nullptr) continue;
                        const int p = pq / n_occ, q = pq % n_occ;
                        const int ij_pos = quad_pair_pos(p, q);
                        theta_list[pq] = &graph.scratch<double, 3>("theta_Qab_" + std::to_string(pq), 1, 1, 1);
                        cg::einsum(p <= q ? cg::EinsumFormatString("Qab <- Qae ; eb")
                                          : cg::EinsumFormatString("Qab <- Qae ; be"),
                                   0.0, theta_list[pq], 1.0, q_vv_ein, T_ijab[ij_pos]);
                    }
                    cg::einsum("abcd <- Qab ; Qcd", 0.0, &gamma_perm, 1.0, *theta_list[ij_idx], *theta_list[kl_idx]);
                    add_perms(gamma_ijkl, gamma_perm, occupied_permutation, 6);
                }
                cg::scale(0.5, &gamma_ijkl);
            }

            // Initial semicanonical T4 amplitudes, canonical Eq. (20) and Algorithm 2 (DenominatorFusion).
            cg::outer_sum(&D_ijkl, std::vector<RuntimeTensor<double> const *>{&e_shift, &e_shift, &e_shift, &e_shift}, {1.0, 1.0, 1.0, 1.0});
            cg::direct_division(1.0, gamma_ijkl, D_ijkl, 0.0, &step_ijkl);
            cg::axpby(1.0, step_ijkl, 0.0, &T_ijkl);
        }

        // Annotate symbolic extents ONLY on interface slots actually referenced by this mask.
        auto annotate_if_used = [&](const auto& t, std::vector<std::string> syms) {
            if (graph.find_tensor_id_by_ptr(&t) != 0) {
                graph.annotate_dims(t, std::move(syms));
            }
        };
        annotate_if_used(metric_inv_sqrt, {"naux", "naux"});
        annotate_if_used(X_qno, {"npao", "nqno"});
        annotate_if_used(q_ov_raw, {"naux", "nlmo", "nqno"});
        annotate_if_used(q_vv_raw, {"naux", "nqno", "nqno"});
        annotate_if_used(e_shift, {"nqno"});
        annotate_if_used(gamma_ijkl, {"nqno", "nqno", "nqno", "nqno"});
        annotate_if_used(T_ijkl, {"nqno", "nqno", "nqno", "nqno"});
        for (int p = 0; p < 4; ++p) {
            annotate_if_used(q_io_raw[p], {"naux", "nlmo"});
            annotate_if_used(q_iv_pao[p], {"naux", "npao"});
            annotate_if_used(T_mkac[p], {"nlmo", "nqno", "nqno"});
            annotate_if_used(K_iabe[p], {"nqno", "nqno", "nqno"});
        }
        for (int p = 0; p < 16; ++p) {
            annotate_if_used(T_jkl[p], {"nqno", "nqno", "nqno"});
            annotate_if_used(K_iajm[p], {"nqno", "nlmo"});
        }
        for (int p = 0; p < 10; ++p) {
            annotate_if_used(T_ijab[p], {"nqno", "nqno"});
            annotate_if_used(T_mkl[p], {"nlmo", "nqno", "nqno", "nqno"});
            annotate_if_used(K_iajb[p], {"nqno", "nqno"});
        }

        graph.apply<cg::passes::ScaleAbsorption>();
        graph.apply<cg::passes::PermuteFusion>();
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>();
        for (const auto& name : graph.manifest_names()) {
            active_slots.insert(name);
        }
    }
};

// Reusable per-thread symbolic ComputeGraph for [Q] (Eq. 25, Alg. 3) and (Q) (Eqs. 27-30, Alg. 4)
// quadruplet energy evaluation. Keyed by the 3-bit canonical quadruplet equality mask.
struct QuadEnergyGraph {
    cg::Graph graph{"ccsdt_q_energy_tpl"};
    std::unordered_set<std::string> active_slots;
    std::deque<Tensor<double, 1>> dot_slots;
    std::vector<std::pair<const double*, double>> weighted_dots;

    Tensor<double, 4> T4{"T4", 1, 1, 1, 1};
    std::array<Tensor<double, 3>, 4> K_iabe;
    std::array<Tensor<double, 2>, 16> K_iajm;
    std::array<Tensor<double, 2>, 10> K_iajb;
    std::array<Tensor<double, 2>, 10> U_iajb;
    std::array<Tensor<double, 4>, 10> T_ijm;
    std::array<Tensor<double, 3>, 20> T3_slot;

    QuadEnergyGraph(int mask,
                    const std::array<std::tuple<int, int, int, int>, 24>& quad_perms,
                    const std::array<const char*, 24>& quad_perm_labels) {
        const auto rep = rep_ijkl_for_mask(mask);
        constexpr int rep_nocc = 4;
        constexpr int n_occ = 4;

        for (int p = 0; p < 4; ++p) K_iabe[p] = Tensor<double, 3>("K_iabe_" + std::to_string(p), 1, 1, 1);
        for (int p = 0; p < 16; ++p) K_iajm[p] = Tensor<double, 2>("K_iajm_" + std::to_string(p), 1, 1);
        for (int p = 0; p < 10; ++p) {
            K_iajb[p] = Tensor<double, 2>("K_iajb_" + std::to_string(p), 1, 1);
            U_iajb[p] = Tensor<double, 2>("U_iajb_" + std::to_string(p), 1, 1);
            T_ijm[p] = Tensor<double, 4>("T_ijm_" + std::to_string(p), 1, 1, 1, 1);
        }
        for (int p = 0; p < 20; ++p) T3_slot[p] = Tensor<double, 3>("T3_slot_" + std::to_string(p), 1, 1, 1);

        std::array<std::vector<size_t>, 10> pair_permutation_schedule;
        std::unordered_set<size_t> scheduled_permutations;
        for (size_t perm_idx = 0; perm_idx < quad_perms.size(); ++perm_idx) {
            const auto& [i_idx, j_idx, k_idx, l_idx] = quad_perms[perm_idx];
            const size_t occupied_permutation = quadruplet_key(rep[i_idx], rep[j_idx], rep[k_idx], rep[l_idx], rep_nocc);
            if (!scheduled_permutations.insert(occupied_permutation).second) continue;
            pair_permutation_schedule[quad_pair_pos(i_idx, j_idx)].push_back(perm_idx);
        }

        auto rep_perm_order = [&](int pi, int pj, int pk, int pl) -> const char* {
            const std::array<int, 4> occ = {pi, pj, pk, pl};
            for (size_t idx = 0; idx < quad_perms.size(); ++idx) {
                const auto [p0, p1, p2, p3] = quad_perms[idx];
                if (occ[p0] <= occ[p1] && occ[p1] <= occ[p2] && occ[p2] <= occ[p3]) {
                    return quad_perm_labels[idx];
                }
            }
            return quad_perm_labels[0];
        };

        std::array<Tensor<double, 3>*, 4> K_cde;
        for (int idx = 0; idx < 4; ++idx) {
            K_cde[idx] = &graph.scratch<double, 3>("K_cde_" + std::to_string(idx), 1, 1, 1);
        }
        std::array<Tensor<double, 4>*, 2> X_acc = {
            &graph.scratch<double, 4>("X_acc0", 1, 1, 1, 1),
            &graph.scratch<double, 4>("X_acc1", 1, 1, 1, 1)};
        auto& W_work = graph.scratch<double, 4>("W_work", 1, 1, 1, 1);
        auto& T_perm = graph.scratch<double, 4>("T_ijkl_perm", 1, 1, 1, 1);
        auto& L_ij = graph.scratch<double, 2>("L_ij", 1, 1);
        auto& q5_main = graph.scratch<double, 2>("q5_main", 1, 1);
        auto& q5_cross = graph.scratch<double, 2>("q5_cross", 1, 1);
        auto& q5_pair = graph.scratch<double, 2>("q5_pair", 1, 1);
        auto& M_md = graph.scratch<double, 2>("M_md", 1, 1);
        auto& K_jm_T = graph.scratch<double, 2>("K_jm_T", 1, 1);
        auto& R_cde = graph.scratch<double, 3>("R_cde", 1, 1, 1);

        {
            cg::CaptureGuard const guard(graph);
            for (int idx = 0; idx < 4; ++idx) {
                cg::permute("cde <- dce", 0.0, K_cde[idx], 1.0, K_iabe[idx]);
            }

            for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
                const auto& perms = pair_permutation_schedule[scheduled_pair];
                if (perms.empty()) continue;

                const auto& first_perm = quad_perms[perms.front()];
                const int k0_idx = std::min(std::get<2>(first_perm), std::get<3>(first_perm));
                const int l0_idx = std::max(std::get<2>(first_perm), std::get<3>(first_perm));

                for (size_t p_i = 0; p_i < perms.size(); ++p_i) {
                    const auto& [i_idx, j_idx, k_idx, l_idx] = quad_perms[perms[p_i]];
                    const int pi = rep[i_idx], pj = rep[j_idx], pk = rep[k_idx], pl = rep[l_idx];
                    const size_t ijkl_idx = quadruplet_key(pi, pj, pk, pl, rep_nocc);

                    const bool ij_rev = i_idx > j_idx;
                    const bool kl_rev = k_idx > l_idx;
                    const int s_main = (k_idx == k0_idx) ? 0 : 1;
                    const int s_alt = 1 - s_main;

                    const Tensor<double, 2>& K_ij_stored = K_iajb[quad_pair_pos(i_idx, j_idx)];
                    const Tensor<double, 2>& U_kl_stored = U_iajb[quad_pair_pos(k_idx, l_idx)];

                    // Fifth-order [Q] contribution: canonical Eq. (25), DLPNO Algorithm 3.
                    const size_t q5_cross_partner = quadruplet_key(pj, pi, pl, pk, rep_nocc);
                    const bool evaluate_q5_cross = ijkl_idx <= q5_cross_partner;
                    const double q5_cross_multiplicity = (ijkl_idx == q5_cross_partner) ? 1.0 : 2.0;

                    const std::array<size_t, 4> q5_pair_orbit = {
                        ijkl_idx, quadruplet_key(pj, pi, pk, pl, rep_nocc),
                        quadruplet_key(pi, pj, pl, pk, rep_nocc), q5_cross_partner};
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

                    const char* t4_src = rep_perm_order(pi, pj, pk, pl);
                    const Tensor<double, 4>* T_ijkl_p = &T4;
                    if (t4_src != quad_perm_labels[0]) {
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + t4_src), 0.0, &T_perm, 1.0, T4);
                        T_ijkl_p = &T_perm;
                    }

                    if (!ij_rev) {
                        cg::axpby(2.0, K_ij_stored, 0.0, &L_ij);
                        cg::permute("ab <- ba", 1.0, &L_ij, -1.0, K_ij_stored);
                    } else {
                        cg::permute("ab <- ba", 0.0, &L_ij, 2.0, K_ij_stored);
                        cg::axpy(-1.0, K_ij_stored, &L_ij);
                    }

                    cg::einsum(kl_rev ? cg::EinsumFormatString("ac <- abcd ; db") : cg::EinsumFormatString("ac <- abcd ; bd"),
                               0.0, &q5_main, 1.0, *T_ijkl_p, U_kl_stored);
                    dot_slots.emplace_back("dot_" + std::to_string(dot_slots.size()), 1);
                    cg::dot_python(&dot_slots.back(), q5_main, L_ij);
                    weighted_dots.emplace_back(dot_slots.back().data(), -2.0);

                    if (evaluate_q5_cross) {
                        const cg::EinsumFormatString cross_spec =
                            ij_rev ? (kl_rev ? cg::EinsumFormatString("dc <- abcd ; ba") : cg::EinsumFormatString("dc <- abcd ; ab"))
                                   : (kl_rev ? cg::EinsumFormatString("cd <- abcd ; ba") : cg::EinsumFormatString("cd <- abcd ; ab"));
                        cg::einsum(cross_spec, 0.0, &q5_cross, 1.0, *T_ijkl_p, U_kl_stored);
                        dot_slots.emplace_back("dot_" + std::to_string(dot_slots.size()), 1);
                        cg::dot_python(&dot_slots.back(), q5_cross, K_ij_stored);
                        weighted_dots.emplace_back(dot_slots.back().data(), q5_cross_multiplicity);
                    }

                    if (evaluate_q5_pair) {
                        cg::einsum(kl_rev ? cg::EinsumFormatString("ab <- abcd ; dc") : cg::EinsumFormatString("ab <- abcd ; cd"),
                                   0.0, &q5_pair, 1.0, *T_ijkl_p, U_kl_stored);
                        dot_slots.emplace_back("dot_" + std::to_string(dot_slots.size()), 1);
                        cg::dot_python(&dot_slots.back(), q5_pair, L_ij);
                        weighted_dots.emplace_back(dot_slots.back().data(), static_cast<double>(q5_pair_multiplicity));
                    }

                    // Canonical Eqs. (27)-(28), DLPNO Algorithm 4: accumulate T_bar directly into X_acc[s_main]
                    // and T_tilde directly into X_acc[s_alt], aligned to (pair_i, pair_j) order on axes (a, b).
                    const double beta_w = (p_i == 0) ? 0.0 : 1.0;
                    if (!ij_rev) {
                        cg::axpby(-2.0, *T_ijkl_p, beta_w, X_acc[s_main]);
                        cg::permute("abcd <- cdab", 1.0, X_acc[s_main], -1.0, *T_ijkl_p);
                        cg::permute("abcd <- bacd", 1.0, X_acc[s_main],  1.0, *T_ijkl_p);

                        cg::permute("abcd <- dbac", beta_w, X_acc[s_alt],  2.0, *T_ijkl_p);
                        cg::permute("abcd <- cbda", 1.0,    X_acc[s_alt],  2.0, *T_ijkl_p);
                        cg::permute("abcd <- bdac", 1.0,    X_acc[s_alt], -1.0, *T_ijkl_p);
                        cg::permute("abcd <- bcda", 1.0,    X_acc[s_alt], -1.0, *T_ijkl_p);
                    } else {
                        cg::axpby(1.0, *T_ijkl_p, beta_w, X_acc[s_main]);
                        cg::permute("abcd <- bacd", 1.0, X_acc[s_main], -2.0, *T_ijkl_p);
                        cg::permute("abcd <- cdba", 1.0, X_acc[s_main], -1.0, *T_ijkl_p);

                        cg::permute("abcd <- dabc", beta_w, X_acc[s_alt],  2.0, *T_ijkl_p);
                        cg::permute("abcd <- cadb", 1.0,    X_acc[s_alt],  2.0, *T_ijkl_p);
                        cg::permute("abcd <- adbc", 1.0,    X_acc[s_alt], -1.0, *T_ijkl_p);
                        cg::permute("abcd <- acdb", 1.0,    X_acc[s_alt], -1.0, *T_ijkl_p);
                    }
                }

                // Evaluate the grouped (Q) contractions for this unordered pair (2 slots instead of up to 8):
                //   W_jm[s]  = (2 - P_cd) X_acc[s]         (Eqs. 29-30)
                //   W_dce[s] = -4 X_acc[s] + 2 X_acc[1-s]  (Eqs. 27-28)
                const std::array<int, 2> jm_K_idx = {l0_idx * n_occ + k0_idx, k0_idx * n_occ + l0_idx};
                const std::array<int, 2> dce_K_idx = {l0_idx, k0_idx};

                for (int slot = 0; slot < 2; ++slot) {
                    cg::axpby(2.0, *X_acc[slot], 0.0, &W_work);
                    cg::permute("abcd <- abdc", 1.0, &W_work, -1.0, *X_acc[slot]);
                    cg::einsum("md <- mabc ; abcd", 0.0, &M_md, 1.0, T_ijm[scheduled_pair], W_work);
                    cg::permute("md <- dm", 0.0, &K_jm_T, 1.0, K_iajm[jm_K_idx[slot]]);
                    dot_slots.emplace_back("dot_" + std::to_string(dot_slots.size()), 1);
                    cg::dot_python(&dot_slots.back(), M_md, K_jm_T);
                    weighted_dots.emplace_back(dot_slots.back().data(), 2.0);

                    cg::axpby(-4.0, *X_acc[slot], 0.0, &W_work);
                    cg::axpy(  2.0, *X_acc[1 - slot], &W_work);
                    cg::einsum("cde <- abcd ; abe", 0.0, &R_cde, 1.0, W_work, T3_slot[scheduled_pair * 2 + slot]);
                    dot_slots.emplace_back("dot_" + std::to_string(dot_slots.size()), 1);
                    cg::dot_python(&dot_slots.back(), R_cde, *K_cde[dce_K_idx[slot]]);
                    weighted_dots.emplace_back(dot_slots.back().data(), 1.0);
                }
            }
        }

        auto annotate_if_used = [&](const auto& t, std::vector<std::string> syms) {
            if (graph.find_tensor_id_by_ptr(&t) != 0) {
                graph.annotate_dims(t, std::move(syms));
            }
        };
        annotate_if_used(T4, {"nqno", "nqno", "nqno", "nqno"});
        for (int p = 0; p < 4; ++p) annotate_if_used(K_iabe[p], {"nqno", "nqno", "nqno"});
        for (int p = 0; p < 16; ++p) annotate_if_used(K_iajm[p], {"nqno", "nlmo"});
        for (int p = 0; p < 10; ++p) {
            annotate_if_used(K_iajb[p], {"nqno", "nqno"});
            annotate_if_used(U_iajb[p], {"nqno", "nqno"});
            annotate_if_used(T_ijm[p], {"nlmo", "nqno", "nqno", "nqno"});
        }
        for (int p = 0; p < 20; ++p) annotate_if_used(T3_slot[p], {"nqno", "nqno", "nqno"});

        graph.apply<cg::passes::ScaleAbsorption>();
        graph.apply<cg::passes::PermuteFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>();
        for (const auto& name : graph.manifest_names()) {
            active_slots.insert(name);
        }
    }
};

using QuadEnergyGraphCache = std::array<std::unique_ptr<QuadEnergyGraph>, 8>;

// Non-owning pointer to the active OpenMP thread's stack-allocated QuadEnergyGraphCache,
// scoped to the parallel regions in compute_gamma_ijkl and lccsdt_q_iterations.
thread_local QuadEnergyGraphCache* tls_quad_energy_cache = nullptr;

struct ScopedQuadEnergyCache {
    QuadEnergyGraphCache* prev;
    explicit ScopedQuadEnergyCache(QuadEnergyGraphCache* cache) : prev(tls_quad_energy_cache) {
        tls_quad_energy_cache = cache;
    }
    ~ScopedQuadEnergyCache() { tls_quad_energy_cache = prev; }
};

}  // namespace

Tensor<double, 4> DLPNOCCSDT_Q::matmul_4d_permuted(
    const Tensor<double, 4>& A, const Tensor<double, 2>& X, int dim_old, int dim_new,
    int i, int j, int k, int l) {
    // Transform A'[a,b,c,d] = A[I,J,K,L] X[a,I] X[b,J] X[c,K] X[d,L] via cyclic
    // left-shifts so every step dispatches to a single contiguous BLAS DGEMM (X * T^T).
    const char* src = quadruples_perm_order(i, j, k, l);

    Tensor<double, 4> output("rank4_transform_result", dim_new, dim_new, dim_new, dim_new);
    project_4d_permuted_into(A, X, dim_old, dim_new, src, 1.0, 0.0, output);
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
        if (perm_idx == 0) {
            cg::axpy(scale, X, &result);
        } else {
            cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + quadruple_perm_labels_[perm_idx]),
                        1.0, &result, scale, X);
        }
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
        linear_algebra::gemm<false, true>(factor, Tt_v, T_v, 0.0, &D_ij);
        linear_algebra::gemm<true, false>(factor, Tt_v, T_v, 1.0, &D_ij);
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
        for (int p = 0; p < 6; ++p) {
            const int pq = pair_ids[p];
            auto S_pq = tensor_gemm<true, false>(X_pno_[pq], S_rows_list[p], "S_pq");
            auto tmp = tensor_gemm<true, false>(S_pq, D_ij_list[pq], "SD_pq");
            linear_algebra::gemm<false, false>(1.0 / 6.0, tmp, S_pq, p == 0 ? 0.0 : 1.0, &D_ijkl);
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

    // Per-thread symbolic Einsums 2.0 ComputeGraph + bind() replay for Algorithms 1-4
    // (Jiang et al., J. Chem. Phys. 162, 174104 (2025), DOI: 10.1063/5.0257672):
    // Lazily captures and optimizes at most 5 canonical QuadGammaGraph / QuadEnergyGraph
    // templates per thread (O(1) capture and planning overhead regardless of molecule size),
    // then replays across all quadruplets via bind().
    constexpr int n_occupied_positions = 4;
    std::atomic<int> quads_done{0};

#pragma omp parallel reduction(+ : E_Q0)
    {
        std::array<std::unique_ptr<QuadGammaGraph>, 8> gamma_cache;
        QuadEnergyGraphCache energy_cache;
        ScopedQuadEnergyCache scoped_ene_cache(&energy_cache);

#pragma omp for schedule(dynamic, 1)
        for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
            const int ijkl = sorted_quadruplets_[ijkl_sorted];
            const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
            const std::array<int, 4> ijkl_list = {i, j, k, l};
            const int mask = quad_equality_mask(i, j, k, l);
            const int nlmo = static_cast<int>(lmoquadruplet_to_lmos_[ijkl].size());
            const int npao = static_cast<int>(lmoquadruplet_to_paos_[ijkl].size());
            const int naux = static_cast<int>(lmoquadruplet_to_ribfs_[ijkl].size());
            const int nqno = n_qno_[ijkl];
            const auto& lmos_ijkl = lmoquadruplet_to_lmos_[ijkl];

            // Lazily capture and optimize the symbolic QuadGammaGraph template for this mask once per thread.
            if (!gamma_cache[mask]) {
                gamma_cache[mask] = std::make_unique<QuadGammaGraph>(mask, quadruple_permutations_, quadruple_perm_labels_);
            }
            auto& gamma_tpl = *gamma_cache[mask];

            // Step 1: Assemble raw local DF tensors, metric^{-1/2}, and projected pair/triplet
            // amplitudes (Algorithm 1, manuscript Eqs. (47)-(50)).
            std::array<Tensor<double, 2>, 4> q_io_raw, q_iv_pao;
            for (int p = 0; p < 4; ++p) {
                q_io_raw[p] = Tensor<double, 2>("q_io_raw", naux, nlmo);
                q_iv_pao[p] = Tensor<double, 2>("q_iv_pao", naux, npao);
            }
            Tensor<double, 3> q_ov_raw("q_ov_raw", naux, nlmo, nqno);
            Tensor<double, 3> q_vv_raw("q_vv_raw", naux, nqno, nqno);
            Tensor<double, 2> q_ov_tmp("q_ov_tmp", nlmo, npao);
            Tensor<double, 2> q_vv_tmp("q_vv_tmp", npao, npao);
            Tensor<double, 2> q_vv_half("q_vv_half", npao, nqno);

            for (int q_ijkl = 0; q_ijkl < naux; ++q_ijkl) {
                const int q = lmoquadruplet_to_ribfs_[ijkl][q_ijkl];
                const int centerq = ribasis_->function_to_center(q);

                for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                    const int m = lmos_ijkl[m_ijkl];
                    const int m_dense = riatom_to_lmos_ext_dense_[centerq][m];
                    for (int p = 0; p < 4; ++p) {
                        q_io_raw[p](q_ijkl, m_ijkl) =
                            qij_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_list[p]], m_dense);
                    }
                }
                for (int u_ijkl = 0; u_ijkl < npao; ++u_ijkl) {
                    const int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                    const int u_dense = riatom_to_paos_ext_dense_[centerq][u];
                    for (int p = 0; p < 4; ++p) {
                        q_iv_pao[p](q_ijkl, u_ijkl) =
                            qia_[q](riatom_to_lmos_ext_dense_[centerq][ijkl_list[p]], u_dense);
                    }
                }
                for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                    const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmos_ijkl[m_ijkl]];
                    for (int u_ijkl = 0; u_ijkl < npao; ++u_ijkl) {
                        q_ov_tmp(m_ijkl, u_ijkl) =
                            qia_[q](m_dense, riatom_to_paos_ext_dense_[centerq][lmoquadruplet_to_paos_[ijkl][u_ijkl]]);
                    }
                }
                auto q_ov_slice = q_ov_raw(q_ijkl, All, All);
                linear_algebra::gemm<false, false>(1.0, q_ov_tmp, X_qno_[ijkl], 0.0, &q_ov_slice);

                q_vv_tmp.zero();
                for (int u_ijkl = 0; u_ijkl < npao; ++u_ijkl) {
                    const int u = lmoquadruplet_to_paos_[ijkl][u_ijkl];
                    for (int v_ijkl = 0; v_ijkl < npao; ++v_ijkl) {
                        const int v = lmoquadruplet_to_paos_[ijkl][v_ijkl];
                        const int uv_idx = riatom_to_pao_pairs_dense_[centerq][u][v];
                        if (uv_idx != -1) q_vv_tmp(u_ijkl, v_ijkl) = qab_[q](uv_idx);
                    }
                }
                auto q_vv_slice = q_vv_raw(q_ijkl, All, All);
                linear_algebra::gemm<false, false>(1.0, q_vv_tmp, X_qno_[ijkl], 0.0, &q_vv_half);
                linear_algebra::gemm<true, false>(1.0, X_qno_[ijkl], q_vv_half, 0.0, &q_vv_slice);
            }

            const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
            const bool use_naf = options_.get_bool("DLPNO_NAF");
            const double t_cut_naf = options_.get_double("T_CUT_NAF");
            const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
            Tensor<double, 2> metric_inverse_sqrt;
            if (metric_mode == MetricSolveMode::Spectral && !use_naf) {
                metric_inverse_sqrt = linear_algebra::pow(J_PQ, -0.5, 1.0e-14);
            } else {
                const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
                for (int p = 0; p < 4; ++p) {
                    fac.whiten_2d_inplace(q_io_raw[p]);
                    fac.whiten_2d_inplace(q_iv_pao[p]);
                }
                fac.whiten_3d_inplace(q_ov_raw);
                fac.whiten_3d_inplace(q_vv_raw);
                size_t eff_naux = static_cast<size_t>(naux);
                if (use_naf) {
                    std::vector<Tensor<double, 1>*> b1;
                    std::vector<Tensor<double, 2>*> b2 = {&q_io_raw[0], &q_io_raw[1], &q_io_raw[2], &q_io_raw[3],
                                                          &q_iv_pao[0], &q_iv_pao[1], &q_iv_pao[2], &q_iv_pao[3]};
                    std::vector<Tensor<double, 3>*> b3 = {&q_ov_raw, &q_vv_raw};
                    eff_naux = compress_df_blocks_naf(b1, b2, b3, t_cut_naf);
                }
                metric_inverse_sqrt = Tensor<double, 2>("I_naux", eff_naux, eff_naux);
                metric_inverse_sqrt.zero();
                for (size_t q = 0; q < eff_naux; ++q) metric_inverse_sqrt(q, q) = 1.0;
            }

            // Build the local extended PAO domain of all pairs/triplets projected into ijkl so
            // S_ijkl = X_qno_[ijkl]^T * S_pao(paos_ijkl, ext_domain) stays strictly O(1) per quadruplet (O(N) total).
            std::vector<int> quadruplet_ext_domain = lmoquadruplet_to_paos_[ijkl];
            for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
                const int occ_i = ijkl_list[i_idx];
                for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                    const int occ_j = ijkl_list[j_idx];
                    quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[occ_i][occ_j]]);
                    for (const int m : lmos_ijkl) {
                        const int mkl = domain_index(i_j_k_to_ijk_, triplet_key(m, occ_i, occ_j, naocc));
                        if (mkl != -1) {
                            quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmotriplet_to_paos_[mkl]);
                        }
                    }
                }
                for (const int m : lmos_ijkl) {
                    quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[m][occ_i]]);
                }
            }
            auto S_ijkl_ext = tensor_gemm<true, false>(
                X_qno_[ijkl], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], quadruplet_ext_domain), "S_ijkl_ext");
            auto qno_overlap_with = [&](const std::vector<int>& other_paos, const Tensor<double, 2>& X_other) {
                if (other_paos.size() == quadruplet_ext_domain.size()) {
                    return tensor_gemm<false, false>(S_ijkl_ext, X_other, "S_qno_other");
                }
                const auto cols = index_list(quadruplet_ext_domain, other_paos);
                return tensor_gemm<false, false>(subtensor_cols(S_ijkl_ext, cols), X_other, "S_qno_other");
            };

            QuadrupletEnergyIntermediates energy_intermediates;
            std::array<Tensor<double, 2>, 10> T_ijab_list;
            std::array<Tensor<double, 4>, 10> T_mkl_list;
            std::array<Tensor<double, 3>, 16> T_jkl_list;
            std::array<Tensor<double, 3>, 4> T_mkac_list;

            // Project T_ijab and U_iajb (Algorithm 1)
            for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
                const int occ_i = ijkl_list[i_idx];
                for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                    const int occ_j = ijkl_list[j_idx];
                    const int ij = i_j_to_ij_[occ_i][occ_j];
                    const int ij_idx = pair_position(i_idx, j_idx);
                    auto S_ijkl_ij = qno_overlap_with(lmopair_to_paos_[ij], X_pno_[ij]);
                    // The ordered-pair dual is Lambda2/2 in place of U = 2T - T^t.
                    const auto& U_ij = lambda_requested_ ? lambda_iajb_[ij] : Tt_iajb_[ij];
                    energy_intermediates.U_iajb[ij_idx] = tensor_project(S_ijkl_ij, U_ij, false, "U_iajb");
                    if (lambda_requested_) linear_algebra::scale(0.5, &energy_intermediates.U_iajb[ij_idx]);
                    if (gamma_tpl.active_slots.count("T_ijab_" + std::to_string(ij_idx))) {
                        T_ijab_list[ij_idx] = tensor_project(S_ijkl_ij, T_iajb_[ij], false, "T_ijab");
                    }
                }
            }

            // Project active T_mkl (Eq. 19, Terms 1-2) and T_mkac (Eq. 19, Terms 3-5)
            for (int i_idx = 0; i_idx < n_occupied_positions; ++i_idx) {
                const int occ_k = ijkl_list[i_idx];
                for (int j_idx = i_idx; j_idx < n_occupied_positions; ++j_idx) {
                    const int kl_pos = pair_position(i_idx, j_idx);
                    if (!gamma_tpl.active_slots.count("T_mkl_" + std::to_string(kl_pos))) continue;
                    const int occ_l = ijkl_list[j_idx];
                    T_mkl_list[kl_pos] = Tensor<double, 4>("T_mkl", nlmo, nqno, nqno, nqno);
                    T_mkl_list[kl_pos].zero();
                    for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                        const int m = lmos_ijkl[m_ijkl];
                        const int mkl = domain_index(i_j_k_to_ijk_, triplet_key(m, occ_k, occ_l, naocc));
                        if (mkl != -1) {
                            auto S_ijkl_mkl = qno_overlap_with(lmotriplet_to_paos_[mkl], X_tno_[mkl]);
                            auto T_mkl = matmul_3d_permuted(T_iajbkc_[mkl], S_ijkl_mkl, n_tno_[mkl], nqno, m, occ_k, occ_l);
                            auto slice = T_mkl_list[kl_pos](m_ijkl, All, All, All);
                            cg::axpby(1.0, T_mkl, 0.0, &slice);
                        }
                    }
                }
                T_mkac_list[i_idx] = Tensor<double, 3>("T_mkac", nlmo, nqno, nqno);
                T_mkac_list[i_idx].zero();
                for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                    const int m = lmos_ijkl[m_ijkl];
                    const int mi = i_j_to_ij_[m][occ_k];
                    auto S_ijkl_mi = qno_overlap_with(lmopair_to_paos_[mi], X_pno_[mi]);
                    auto T_mi = tensor_project(S_ijkl_mi, T_iajb_[mi], false, "T_mi");
                    auto slice = T_mkac_list[i_idx](m_ijkl, All, All);
                    cg::axpby(1.0, T_mi, 0.0, &slice);
                }
            }

            // Extract active contiguous T_jkl slices for Term 1 (k < l).
            const size_t nq3_bytes = static_cast<size_t>(nqno) * nqno * nqno * sizeof(double);
            for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
                if (k_idx > l_idx) continue;
                const int ij_idx = i_idx * n_occupied_positions + j_idx;
                if (!gamma_tpl.active_slots.count("T_jkl_" + std::to_string(ij_idx))) continue;
                if (T_jkl_list[ij_idx].size() > 0) continue;
                const int j_ijkl = static_cast<int>(
                    std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[j_idx]) - lmos_ijkl.begin());
                const int kl_pos = pair_position(k_idx, l_idx);
                T_jkl_list[ij_idx] = Tensor<double, 3>("T_jkl", nqno, nqno, nqno);
                ::memcpy(T_jkl_list[ij_idx].data(), &T_mkl_list[kl_pos](j_ijkl, 0, 0, 0), nq3_bytes);
            }

            // Allocate graph output buffers and shifted QNO energies for DenominatorFusion.
            for (int p = 0; p < 4; ++p) {
                energy_intermediates.K_iabe[p] = Tensor<double, 3>("(ia|be)", nqno, nqno, nqno);
            }
            for (int p = 0; p < 16; ++p) {
                energy_intermediates.K_iajm[p] = Tensor<double, 2>("(ia|jm)", nqno, nlmo);
            }
            for (int p = 0; p < 10; ++p) {
                energy_intermediates.K_iajb[p] = Tensor<double, 2>("K_iajb", nqno, nqno);
            }
            Tensor<double, 4> gamma_ijkl("gamma_ijkl", nqno, nqno, nqno, nqno);
            gamma_ijkl.zero();
            Tensor<double, 4> T_ijkl("T_ijkl", nqno, nqno, nqno, nqno);
            RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno)});
            const double f_occ_quarter = 0.25 * (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l));
            for (int a = 0; a < nqno; ++a) {
                e_shift(a) = f_occ_quarter - e_qno_[ijkl](a);
            }

            // Step 2: Bind quadruplet tensors to pre-optimized QuadGammaGraph and execute.
            gamma_tpl.graph.clear_bindings();
            gamma_tpl.graph.bind_begin();
            auto bind_if = [&](const std::string& name, auto& tensor) {
                if (gamma_tpl.active_slots.count(name)) gamma_tpl.graph.bind_add(name, tensor);
            };
            bind_if("metric_inv_sqrt", metric_inverse_sqrt);
            bind_if("X_qno", X_qno_[ijkl]);
            bind_if("q_ov_raw", q_ov_raw);
            bind_if("q_vv_raw", q_vv_raw);
            bind_if("e_shift", e_shift);
            bind_if("gamma_ijkl", gamma_ijkl);
            bind_if("T_ijkl", T_ijkl);
            for (int p = 0; p < 4; ++p) {
                const std::string s = std::to_string(p);
                bind_if("q_io_raw_" + s, q_io_raw[p]);
                bind_if("q_iv_pao_" + s, q_iv_pao[p]);
                bind_if("T_mkac_" + s, T_mkac_list[p]);
                bind_if("K_iabe_" + s, energy_intermediates.K_iabe[p]);
            }
            for (int p = 0; p < 16; ++p) {
                const std::string s = std::to_string(p);
                bind_if("T_jkl_" + s, T_jkl_list[p]);
                bind_if("K_iajm_" + s, energy_intermediates.K_iajm[p]);
            }
            for (int p = 0; p < 10; ++p) {
                const std::string s = std::to_string(p);
                bind_if("T_ijab_" + s, T_ijab_list[p]);
                bind_if("T_mkl_" + s, T_mkl_list[p]);
                bind_if("K_iajb_" + s, energy_intermediates.K_iajb[p]);
            }
            gamma_tpl.graph.bind_commit();
            gamma_tpl.graph.execute();

            // Release Gamma-only inputs before energy evaluation to minimize peak memory.
            for (auto& t : T_mkl_list) t = Tensor<double, 4>("released", 0, 0, 0, 0);
            for (auto& t : T_mkac_list) t = Tensor<double, 3>("released", 0, 0, 0);
            for (auto& t : T_jkl_list) t = Tensor<double, 3>("released", 0, 0, 0);
            for (auto& t : T_ijab_list) t = Tensor<double, 2>("released", 0, 0);
            q_ov_raw = Tensor<double, 3>("released", 0, 0, 0);
            q_vv_raw = Tensor<double, 3>("released", 0, 0, 0);

            // Step 3: Evaluate quadruplet energy (Algorithms 3-4) via per-thread QuadEnergyGraph.
            const double e_q = compute_quadruplet_energy(ijkl, T_ijkl, energy_intermediates);

            e_ijkl_[ijkl] = e_q;
            E_Q0 += e_q;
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

            const int done = ++quads_done;
            if (omp_get_thread_num() == 0) {
                const auto time_curr = std::chrono::steady_clock::now();
                const double time_elapsed = std::chrono::duration<double>(time_curr - time_lap).count();
                if (time_elapsed > 60.0) {
                    outfile->Printf("  Time Elapsed from last checkpoint %6.2f (s), Progress %2d %%, Amplitudes for (%6d / %6d) Quadruplets Computed\n",
                                    time_elapsed, (100 * done) / n_lmo_quadruplets, done, n_lmo_quadruplets);
                    time_lap = time_curr;
                }
            }
        }
    } // end [Q0] parallel region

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
    Tensor<double, 3> reduced("F_ov T4", nq, nq, nq);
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
        auto T3 = matmul_3d_permuted(L3[ijk], S, n_tno_[ijk], nq, triple[0], triple[1], triple[2]);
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
    const std::array<int, 4> ijkl_list = {i, j, k, l};
    constexpr int n_occupied_positions = 4;

    const int nlmo_ijkl = static_cast<int>(lmoquadruplet_to_lmos_[ijkl].size());
    const int nqno_ijkl = n_qno_[ijkl];
    const auto& lmos_ijkl = lmoquadruplet_to_lmos_[ijkl];

    double quadruplet_energy = compute_quadruplet_fock_energy(ijkl, T4);

    // Assign each distinct occupied permutation to its unordered first-pair schedule slot.
    std::array<std::vector<size_t>, 10> pair_permutation_schedule;
    std::unordered_set<size_t> scheduled_permutations;
    for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
        const size_t occupied_permutation =
            quadruplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
        if (!scheduled_permutations.insert(occupied_permutation).second) continue;
        pair_permutation_schedule[pair_position(i_idx, j_idx)].push_back(perm_idx);
    }

    // Build the local extended PAO domain of all active (pair_i, pair_j, m) triplets so
    // S_ijkl_ext = X_qno_[ijkl]^T * S_pao(paos_ijkl, ext_domain) remains strictly O(1) per quadruplet.
    std::vector<int> quadruplet_ext_domain;
    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        if (pair_permutation_schedule[scheduled_pair].empty()) continue;
        const auto& first_perm = quadruple_permutations_[pair_permutation_schedule[scheduled_pair].front()];
        const int pair_i = ijkl_list[std::min(std::get<0>(first_perm), std::get<1>(first_perm))];
        const int pair_j = ijkl_list[std::max(std::get<0>(first_perm), std::get<1>(first_perm))];
        for (const int m : lmos_ijkl) {
            const int ijm = domain_index(i_j_k_to_ijk_, triplet_key(pair_i, pair_j, m, naocc));
            if (ijm != -1) {
                quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmotriplet_to_paos_[ijm]);
            }
        }
    }
    Tensor<double, 2> S_ijkl_ext;
    if (!quadruplet_ext_domain.empty()) {
        S_ijkl_ext = tensor_gemm<true, false>(
            X_qno_[ijkl], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], quadruplet_ext_domain), "S_ijkl_ext");
    }
    auto qno_overlap_with = [&](const std::vector<int>& other_paos, const Tensor<double, 2>& X_other) {
        if (other_paos.size() == quadruplet_ext_domain.size()) {
            return tensor_gemm<false, false>(S_ijkl_ext, X_other, "S_qno_other");
        }
        const auto cols = index_list(quadruplet_ext_domain, other_paos);
        return tensor_gemm<false, false>(subtensor_cols(S_ijkl_ext, cols), X_other, "S_qno_other");
    };

    // Project T_ijm (or L_ijm for (Q)_L) once per active unordered pair.
    std::array<Tensor<double, 4>, 10> T_ijm_pairs;
    const auto& L3 = lambda_requested_ ? L_iajbkc_q_ : T_iajbkc_;
    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        if (pair_permutation_schedule[scheduled_pair].empty()) continue;
        const auto& first_perm = quadruple_permutations_[pair_permutation_schedule[scheduled_pair].front()];
        const int pair_i = ijkl_list[std::min(std::get<0>(first_perm), std::get<1>(first_perm))];
        const int pair_j = ijkl_list[std::max(std::get<0>(first_perm), std::get<1>(first_perm))];
        T_ijm_pairs[scheduled_pair] = Tensor<double, 4>("T_ijm", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        T_ijm_pairs[scheduled_pair].zero();
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            const int m = lmos_ijkl[m_ijkl];
            const int ijm = domain_index(i_j_k_to_ijk_, triplet_key(pair_i, pair_j, m, naocc));
            if (ijm == -1) continue;
            auto S_ijkl_ijm = qno_overlap_with(lmotriplet_to_paos_[ijm], X_tno_[ijm]);
            auto T_ijm = matmul_3d_permuted(L3[ijm], S_ijkl_ijm, n_tno_[ijm], nqno_ijkl, pair_i, pair_j, m);
            auto slice = T_ijm_pairs[scheduled_pair](m_ijkl, All, All, All);
            cg::axpby(1.0, T_ijm, 0.0, &slice);
        }
    }

    // Extract contiguous T3_slot slices for each active scheduled pair (2 per pair) and bind to
    // the thread's cached symbolic QuadEnergyGraph for this canonical equality mask.
    std::array<Tensor<double, 3>, 20> T3_slot_bufs;
    const size_t nq3_bytes = static_cast<size_t>(nqno_ijkl) * nqno_ijkl * nqno_ijkl * sizeof(double);
    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        const auto& perms = pair_permutation_schedule[scheduled_pair];
        if (perms.empty()) continue;
        const auto& first_perm = quadruple_permutations_[perms.front()];
        const int k0_idx = std::min(std::get<2>(first_perm), std::get<3>(first_perm));
        const int l0_idx = std::max(std::get<2>(first_perm), std::get<3>(first_perm));
        const int k0_ijkl = static_cast<int>(
            std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[k0_idx]) - lmos_ijkl.begin());
        const int l0_ijkl = static_cast<int>(
            std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[l0_idx]) - lmos_ijkl.begin());
        const std::array<int, 2> dce_T_pos = {k0_ijkl, l0_ijkl};
        for (int slot = 0; slot < 2; ++slot) {
            T3_slot_bufs[scheduled_pair * 2 + slot] = Tensor<double, 3>("T3_slot", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            ::memcpy(T3_slot_bufs[scheduled_pair * 2 + slot].data(),
                     &T_ijm_pairs[scheduled_pair](dce_T_pos[slot], 0, 0, 0), nq3_bytes);
        }
    }

    const int mask = quad_equality_mask(i, j, k, l);
    std::unique_ptr<QuadEnergyGraph> fallback_tpl;
    QuadEnergyGraph* ene_tpl_ptr = nullptr;
    if (tls_quad_energy_cache != nullptr) {
        auto& slot = (*tls_quad_energy_cache)[mask];
        if (!slot) {
            slot = std::make_unique<QuadEnergyGraph>(mask, quadruple_permutations_, quadruple_perm_labels_);
        }
        ene_tpl_ptr = slot.get();
    } else {
        fallback_tpl = std::make_unique<QuadEnergyGraph>(mask, quadruple_permutations_, quadruple_perm_labels_);
        ene_tpl_ptr = fallback_tpl.get();
    }
    auto& ene_tpl = *ene_tpl_ptr;

    auto& nonconst_T4 = const_cast<Tensor<double, 4>&>(T4);
    auto& nonconst_ints = const_cast<QuadrupletEnergyIntermediates&>(intermediates);
    ene_tpl.graph.clear_bindings();
    ene_tpl.graph.bind_begin();
    auto bind_if = [&](const std::string& name, auto& tensor) {
        if (ene_tpl.active_slots.count(name)) ene_tpl.graph.bind_add(name, tensor);
    };
    bind_if("T4", nonconst_T4);
    for (int p = 0; p < 4; ++p) bind_if("K_iabe_" + std::to_string(p), nonconst_ints.K_iabe[p]);
    for (int p = 0; p < 16; ++p) bind_if("K_iajm_" + std::to_string(p), nonconst_ints.K_iajm[p]);
    for (int p = 0; p < 10; ++p) {
        const std::string s = std::to_string(p);
        bind_if("K_iajb_" + s, nonconst_ints.K_iajb[p]);
        bind_if("U_iajb_" + s, nonconst_ints.U_iajb[p]);
        bind_if("T_ijm_" + s, T_ijm_pairs[p]);
    }
    for (int p = 0; p < 20; ++p) bind_if("T3_slot_" + std::to_string(p), T3_slot_bufs[p]);
    ene_tpl.graph.bind_commit();
    ene_tpl.graph.execute();

    for (const auto& [ptr, weight] : ene_tpl.weighted_dots) {
        quadruplet_energy += weight * (*ptr);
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
            DlpnoQuadProj4Graph proj4_tpl;
            DlpnoQuadUpdateGraph upd_tpl;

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

                    // Algorithm 5 implements canonical Eqs. (23)-(24) via reusable per-thread symbolic
                    // ComputeGraphs (QuadIterInitGraph, QuadProj4Graph, QuadIterUpdateGraph with DenominatorFusion).
                    Tensor<double, 4> R_ijkl =
                        write_quadruples_intermediates_ ? load_quadruples_tensor("Gamma", ijkl) : gamma_ijkl_[ijkl];
                    Tensor<double, 4> T_ijkl_disk;
                    if (write_quadruples_intermediates_) T_ijkl_disk = load_quadruples_tensor("T4", ijkl);
                    auto& T_ijkl = write_quadruples_intermediates_ ? T_ijkl_disk : T_iajbkcld_[ijkl];

                    RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno_ijkl)});
                    const double f_occ_quarter = 0.25 * (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l));
                    for (int a = 0; a < nqno_ijkl; ++a) {
                        e_shift(a) = e_qno_[ijkl](a) - f_occ_quarter;
                    }
                    const size_t nq_s = static_cast<size_t>(nqno_ijkl);
                    RuntimeTensor<double> D_ijkl("D_ijkl", {nq_s, nq_s, nq_s, nq_s});
                    cg::outer_sum(&D_ijkl, std::vector<RuntimeTensor<double> const *>{&e_shift, &e_shift, &e_shift, &e_shift}, {1.0, 1.0, 1.0, 1.0});
                    cg::direct_product(1.0, T_ijkl, D_ijkl, 1.0, &R_ijkl);

                    struct NeighborProj {
                        Tensor<double, 2> S_ijkl_uvwx;
                        Tensor<double, 4> T_disk;
                        const Tensor<double, 4>* T_ptr = nullptr;
                        const char* perm_src = nullptr;
                        double f_val = 0.0;
                        int nq_old = 0;
                    };
                    std::vector<NeighborProj> neighbors;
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
                            NeighborProj nb;
                            auto paos_uvwx = index_list(quadruplet_ext_domain, lmoquadruplet_to_paos_[uvwx]);
                            nb.S_ijkl_uvwx = tensor_gemm<true, false>(
                                subtensor_rows(S_ijkl, paos_uvwx), X_qno_[uvwx], "S_ijkl_uvwx");
                            if (write_quadruples_intermediates_) nb.T_disk = load_quadruples_tensor("T4", uvwx);
                            nb.T_ptr = write_quadruples_intermediates_ ? nullptr : &T_iajbkcld_[uvwx];
                            nb.perm_src = quadruples_perm_order(u, v, w, x);
                            nb.f_val = -F_lmo_(ip, m);
                            nb.nq_old = n_qno_[uvwx];
                            neighbors.push_back(std::move(nb));
                        }
                    }
                    std::sort(neighbors.begin(), neighbors.end(), [](const NeighborProj& a, const NeighborProj& b) {
                        return a.nq_old < b.nq_old;
                    });

                    if (!neighbors.empty()) {
                        Tensor<double, 4> T_proj("T_nb_proj", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        for (const auto& nb : neighbors) {
                            const Tensor<double, 4>& T_uvwx = nb.T_ptr ? *nb.T_ptr : nb.T_disk;
                            proj4_tpl.run(T_uvwx, nb.S_ijkl_uvwx, T_proj);
                            const bool is_id = (nb.perm_src[0] == 'a' && nb.perm_src[1] == 'b' &&
                                                nb.perm_src[2] == 'c' && nb.perm_src[3] == 'd');
                            if (is_id) {
                                cg::axpy(nb.f_val, T_proj, &R_ijkl);
                            } else {
                                cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + nb.perm_src),
                                            1.0, &R_ijkl, nb.f_val, T_proj);
                            }
                        }
                    }

                    // => Update T4 Amplitudes via DenominatorFusion <= //
                    const double r_norm2 = upd_tpl.run(R_ijkl, e_shift, T_ijkl);
                    if (write_quadruples_intermediates_) save_quadruples_tensor(T_ijkl, "T4", ijkl);
                    R_iajbkcld_rms[ijkl] = std::sqrt(r_norm2) / (nqno_ijkl * nqno_ijkl);
                }
            }
        }

        // evaluate convergence
        e_prev = e_curr;
        e_ijkl_old = e_ijkl_;

        // Compute LCCSDT(Q) energy
        timer_on("Compute (Q) Energy");
        e_curr = 0.0;
#pragma omp parallel reduction(+ : e_curr)
        {
            QuadEnergyGraphCache energy_cache;
            ScopedQuadEnergyCache scoped_ene_cache(&energy_cache);
#pragma omp for schedule(dynamic, 1)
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
    outfile->Printf("    MIN_XPNOS                   = %6d   \n", options_.get_int("MIN_XPNOS"));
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

    // When DLPNO_SCHUR is active, form the extended pair densities from the
    // larger (T_CUT_PNO_MP2) pair amplitudes and PNOs to minimize information loss.
    swap_pair_space();

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_lmo_quads = static_cast<int>(ijkl_to_i_j_k_l_.size());
    const int min_xpnos = options_.get_int("MIN_XPNOS");
    const double xpno_diag_scale = options_.get_double("T_CUT_XPNO_DIAG_SCALE");
    const double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    // Pair densities D_ij (Jiang 2026 Eq. (82)) and surviving-quadruplet T4 Frobenius norms
    // used to weight each quadruplet's contribution to its constituent pairs' XPNO densities.
    std::vector<Tensor<double, 2>> D_ij_list(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        D_ij_list[ij] = tno_pair_density(ij);
    }

    std::vector<double> quad_weight(n_lmo_quads, 1.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < n_lmo_quads; ++q) {
        const double norm_sq = linear_algebra::dot(T_iajbkcld_[q], T_iajbkcld_[q]);
        quad_weight[q] = (norm_sq > 0.0) ? std::sqrt(norm_sq) : 0.0;
    }

    lmopair_to_paos_ext_.assign(n_lmo_pairs, {});
    X_xpno_.clear();
    X_xpno_.resize(n_lmo_pairs);
    e_xpno_.clear();
    e_xpno_.resize(n_lmo_pairs);
    n_xpno_.assign(n_lmo_pairs, 0);

    std::vector<double> occ_xpno(n_lmo_pairs, 0.0);
    std::vector<double> trace_xpno(n_lmo_pairs, 0.0);
    std::vector<uint8_t> pair_active(n_lmo_pairs, 0);

    // Construct extended pair natural orbitals (Jiang 2026 Eq. (82)) for active canonical pairs
    // (k <= l) that appear in at least one surviving quadruplet. Weight each surviving quadruplet
    // by its T4 Frobenius norm (convex combination preserving the exact PNO occupation scale), and
    // scale the cutoff above the pair's weighted reference QNO count by the quartic marginal cost
    // ((a + 1) / nqno_ref)^3 so XPNOs stay proportional to the quadruplets' QNOs while still
    // converging smoothly to the exact untruncated limit as T_CUT_XPNO -> 0.
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;
        const int lk = ij_to_ji_[kl];

        std::vector<std::tuple<int, int, int>> active_mn_quads;
        std::unordered_set<int> seen_q;
        std::vector<int> ext_paos = lmopair_to_paos_[kl];
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n) continue;
                const int mn = i_j_to_ij_[m][n];
                if (mn == -1) continue;
                const int mnkl = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, k, l, naocc));
                if (mnkl == -1) continue;
                if (seen_q.insert(mnkl).second) {
                    active_mn_quads.emplace_back(m, n, mnkl);
                    ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_[mnkl]);
                }
            }
        }
        if (active_mn_quads.empty()) continue;

        pair_active[kl] = 1;
        lmopair_to_paos_ext_[kl] = std::move(ext_paos);

        auto S_pao_kl_ext = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);
        auto F_pao_kl_ext = subtensor_rows_and_cols(F_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_ext_[kl]);

        Tensor<double, 2> X_pao_kl_ext;
        Tensor<double, 1> e_pao_kl_ext;
        std::tie(X_pao_kl_ext, e_pao_kl_ext) = orthocanonicalizer_tensor(S_pao_kl_ext, F_pao_kl_ext);
        F_pao_kl_ext = tensor_project(X_pao_kl_ext, F_pao_kl_ext, true, "F_pao_kl_ext");

        const size_t nvir_kl_ext = F_pao_kl_ext.dim(0);

        double weight_sum = 0.0;
        for (const auto& [m, n, q] : active_mn_quads) weight_sum += quad_weight[q];
        const bool use_t4_weights = weight_sum > 0.0;
        const double total_w = use_t4_weights ? weight_sum : static_cast<double>(active_mn_quads.size());

        std::unordered_map<int, double> pair_weights;
        double weighted_nqno = 0.0;
        for (const auto& [m, n, q] : active_mn_quads) {
            const double w = use_t4_weights ? quad_weight[q] : 1.0;
            weighted_nqno += w * static_cast<double>(n_qno_[q]);
            const std::array<int, 6> pair_ids = {
                kl, i_j_to_ij_[m][n], i_j_to_ij_[m][k], i_j_to_ij_[m][l], i_j_to_ij_[n][k], i_j_to_ij_[n][l]};
            for (const int pid : pair_ids) {
                if (pid != -1) pair_weights[pid] += w;
            }
        }
        const double nqno_ref = std::max(1.0, weighted_nqno / total_w);

        Tensor<double, 2> D_kl_sum("D_kl_sum", nvir_kl_ext, nvir_kl_ext);
        D_kl_sum.zero();
        for (const auto& [pid, weight] : pair_weights) {
            auto S_pq = tensor_overlap(
                X_pao_kl_ext,
                subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl], lmopair_to_paos_[pid]),
                X_pno_[pid]);
            auto D_pq = tensor_project(S_pq, D_ij_list[pid]);
            linear_algebra::axpy(weight / (6.0 * total_w), D_pq, &D_kl_sum);
        }

        Tensor<double, 1> occ_kl;
        Tensor<double, 2> U_kl = tensor_syev_descending(D_kl_sum, occ_kl);

        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_kl_ext; ++a) occ_total += std::max(0.0, occ_kl(a));

        const size_t minimum_xpnos = std::min(nvir_kl_ext, static_cast<size_t>(min_xpnos));
        const double xpno_scale = (k == l) ? xpno_diag_scale : 1.0;

        size_t nxpno_kl = 0;
        double occ_curr = 0.0;
        if (xpno_tolerance <= 0.0) {
            nxpno_kl = nvir_kl_ext;
            occ_curr = occ_total;
        } else {
            for (size_t a = 0; a < nvir_kl_ext; ++a) {
                const bool below_trace_target =
                    occ_total > 0.0 && occ_curr / occ_total < xpno_occ_tolerance;
                const double over =
                    (static_cast<double>(a + 1) > nqno_ref) ? (static_cast<double>(a + 1) / nqno_ref) : 1.0;
                const double eff_tol = xpno_scale * xpno_tolerance * over * over * over;
                if (a < minimum_xpnos || occ_kl(a) >= eff_tol || below_trace_target) {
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
        occ_xpno[kl] = std::max(0.0, occ_kl(nxpno_kl - 1));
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

    swap_pair_space();

    int n_active = 0;
    int xpno_count_total = 0, xpno_count_min = static_cast<int>(C_pao_.dim(1)), xpno_count_max = 0;
    double occ_xpno_avg = 0.0, occ_xpno_min = 2.0, occ_xpno_max = 0.0;
    double trace_xpno_avg = 0.0, trace_xpno_min = 1.0, trace_xpno_max = 0.0;

    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        ++n_active;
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
        outfile->Printf("    Extended pair natural orbitals (XPNOs) per active canonical pair (%d pairs):\n",
                        n_active);
        outfile->Printf("      Avg: %3d XPNOs \n", xpno_count_total / n_active);
        outfile->Printf("      Min: %3d XPNOs \n", xpno_count_min);
        outfile->Printf("      Max: %3d XPNOs \n", xpno_count_max);
        outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_xpno_avg / n_active);
        outfile->Printf("      Min Occ Number Tol: %.3e \n", occ_xpno_min);
        outfile->Printf("      Max Occ Number Tol: %.3e \n", occ_xpno_max);
        outfile->Printf("      Avg Trace Sum: %.6f \n", trace_xpno_avg / n_active);
        outfile->Printf("      Min Trace Sum: %.6f \n", trace_xpno_min);
        outfile->Printf("      Max Trace Sum: %.6f \n", trace_xpno_max);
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

        // Multiply by (P|Q)^{-1/2} (or opt-in Cholesky L^{-1}) + optional NAF compression.
        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inverse_sqrt = linear_algebra::pow(J_PQ, -0.5, 1.0e-14);
            for (int p = 0; p < 4; ++p) {
                q_io_list_[ijkl][p] = tensor_gemm<false, false>(metric_inverse_sqrt, q_io_raw[p], "(Q_ijkl | m o)");
                auto q_iv_qno = tensor_gemm<false, false>(q_iv_pao[p], X_qno_[ijkl], "q_iv_qno");
                q_iv_list_[ijkl][p] = tensor_gemm<false, false>(metric_inverse_sqrt, q_iv_qno, "(Q_ijkl | o a)");
            }
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_name.str(), naux_ijkl, nlmo_ijkl, nqno_ijkl);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_name.str(), naux_ijkl, nqno_ijkl, nqno_ijkl);
            {
                const TensorView<double, 2> q_ov_raw_2d(
                    q_ov_raw.data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nlmo_ijkl) * nqno_ijkl});
                TensorView<double, 2> q_ov_2d(
                    q_ov_ijkl_[ijkl].data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nlmo_ijkl) * nqno_ijkl});
                linear_algebra::gemm<false, false>(1.0, metric_inverse_sqrt, q_ov_raw_2d, 0.0, &q_ov_2d);
                const TensorView<double, 2> q_vv_raw_2d(
                    q_vv_raw.data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nqno_ijkl) * nqno_ijkl});
                TensorView<double, 2> q_vv_2d(
                    q_vv_ijkl_[ijkl].data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nqno_ijkl) * nqno_ijkl});
                linear_algebra::gemm<false, false>(1.0, metric_inverse_sqrt, q_vv_raw_2d, 0.0, &q_vv_2d);
            }
        } else {
            const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
            for (int p = 0; p < 4; ++p) {
                fac.whiten_2d_inplace(q_io_raw[p]);
                q_io_list_[ijkl][p] = std::move(q_io_raw[p]);
                auto q_iv_qno = tensor_gemm<false, false>(q_iv_pao[p], X_qno_[ijkl], "q_iv_qno");
                fac.whiten_2d_inplace(q_iv_qno);
                q_iv_list_[ijkl][p] = std::move(q_iv_qno);
            }
            fac.whiten_3d_inplace(q_ov_raw);
            fac.whiten_3d_inplace(q_vv_raw);
            q_ov_ijkl_[ijkl] = std::move(q_ov_raw);
            q_vv_ijkl_[ijkl] = std::move(q_vv_raw);
        }
        if (use_naf) {
            std::vector<Tensor<double, 1>*> b1;
            std::vector<Tensor<double, 2>*> b2 = {&q_io_list_[ijkl][0], &q_io_list_[ijkl][1],
                                                  &q_io_list_[ijkl][2], &q_io_list_[ijkl][3],
                                                  &q_iv_list_[ijkl][0], &q_iv_list_[ijkl][1],
                                                  &q_iv_list_[ijkl][2], &q_iv_list_[ijkl][3]};
            std::vector<Tensor<double, 3>*> b3 = {&q_ov_ijkl_[ijkl], &q_vv_ijkl_[ijkl]};
            (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf);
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
    auto alpha = form_alpha_ijkl(X);
    auto beta = form_beta_ijkl(alpha);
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
                // main-text Eq. (93), and SI Eq. (S16).
                auto S_ijkl_kl = tensor_overlap(
                    X_qno_[ijkl],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmopair_to_paos_[kl]),
                    X_pno_[kl]);
                const char* t4_src = quadruples_perm_order(i, j, k, l);
                const bool need_perm = (t4_src != quadruple_perm_labels_[0]);
                Tensor<double, 4> T_perm;
                if (need_perm) {
                    T_perm = Tensor<double, 4>("T_ijkl_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + t4_src), &T_perm, T_iajbkcld_[ijkl]);
                }
                const auto& T_cur = need_perm ? T_perm : T_iajbkcld_[ijkl];
                auto beta = form_beta_ijkl(form_alpha_ijkl(T_cur));
                auto K_iajb = tensor_gemm<true, false>(q_iv_list_[ijkl][i_idx], q_iv_list_[ijkl][j_idx], "K_iajb");
                Tensor<double, 2> R_qno("R_qno", nqno_ijkl, nqno_ijkl);
                cg::einsum("cd <- abcd ; ab", 0.0, &R_qno,
                           0.25 * static_cast<double>(orbit_keys.size()), beta, K_iajb);
                auto R_proj = tensor_project(S_ijkl_kl, R_qno, true, "R_proj");
                linear_algebra::axpy(1.0, R_proj, &R_iajb_buffer[thread][kl]);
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
        const int naux_ijk = static_cast<int>(q_io_[ijk].dim(0));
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
            for (int idx = 0; idx < 3; ++idx) {
                cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1_list[idx], 1.0, q_ov_[ijk], T_o_list[idx]);
            }
            cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov_[ijk], T_n_ijk_[ijk]);

            Tensor<double, 1> gamma_Q("gamma_Q", naux_ijk);
            cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov_[ijk], T_n_ijk_[ijk]);
            cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, 2.0, q_ov_[ijk], gamma_Q);
            Tensor<double, 3> F_ld_K_temp("F_ld_K_temp", naux_ijk, nlmo_ijk, nlmo_ijk);
            cg::einsum("Qlm <- Qle ; me", &F_ld_K_temp, q_ov_[ijk], T_n_ijk_[ijk]);
            cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K_temp, q_ov_[ijk]);

            for (int idx = 0; idx < 3; ++idx) {
                cg::einsum("mne <- Qme ; Qn", &K_menj_list[idx], q_ov_[ijk], q_io_t1_list[idx]);
            }
            cg::einsum("ledb <- Qle ; Qdb", &K_ledb, q_ov_[ijk], q_vv_t1);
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

        Tensor<double, 4> T_perm_buf("T_perm_buf", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
            const int m = lmotriplet_to_lmos_[ijk][m_ijk];
            const int mijk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, i, j, k, naocc));

            if (mijk != -1) {
                const Tensor<double, 4>& T_mijk_tno = get_t4_in_tno(mijk);
                TensorView<double, 1> F_me = F_ld(m_ijk, All);
                TensorView<double, 3> K_edb = K_ledb(m_ijk, All, All, All);

                for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                    const auto& [i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                    const char* r_lbl = short_target_labels[perm_idx];
                    const char* ord = quadruples_perm_order(m, ijk_idx[i_idx], ijk_idx[j_idx], ijk_idx[k_idx]);
                    const Tensor<double, 4>* T_ptr = &T_mijk_tno;
                    if (ord != quadruple_perm_labels_[0]) {
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord), &T_perm_buf, T_mijk_tno);
                        T_ptr = &T_perm_buf;
                    }
                    auto alpha_mijk = form_alpha_ijkl(*T_ptr);
                    // F_me (Eq. (94), SI Eq. (S17)) and (ae|mf) (Eq. (95), SI Eq. (S18)).
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                               1.0, &R_ijk_view, 1.0 / 3.0, alpha_mijk, F_me);
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- fea ; febc"),
                               1.0, &R_ijk_view, 1.0, K_edb, alpha_mijk);
                }
            }

            for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                const auto& [i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                const int p_j = ijk_idx[j_idx];
                const int p_k = ijk_idx[k_idx];
                const char* r_lbl = short_target_labels[perm_idx];
                for (int n_ijk = 0; n_ijk < nlmo_ijk; ++n_ijk) {
                    const int n = lmotriplet_to_lmos_[ijk][n_ijk];
                    const int mnjk = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(m, n, p_j, p_k, naocc));
                    if (mnjk == -1) continue;
                    const Tensor<double, 4>& T_base = get_t4_in_tno(mnjk);
                    const char* ord = quadruples_perm_order(m, n, p_j, p_k);
                    const Tensor<double, 4>* T_ptr = &T_base;
                    if (ord != quadruple_perm_labels_[0]) {
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord), &T_perm_buf, T_base);
                        T_ptr = &T_perm_buf;
                    }
                    auto alpha_mnjk = form_alpha_ijkl(*T_ptr);
                    // (me|ni) contribution: canonical Eq. (35), local Eq. (96), SI Eq. (S19).
                    cg::einsum(cg::EinsumFormatString(std::string(r_lbl) + " <- eabc ; e"),
                               1.0, &R_ijk_view, -1.0, alpha_mnjk, K_menj_list[i_idx](m_ijk, n_ijk, All));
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
    prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);

    std::vector<Tensor<double, 4>> delta_L_ijk_abm_list(n_lmo_pairs);
    std::vector<Tensor<double, 4>> delta_M_ejk_abc_list(n_lmo_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = lmopair_to_lmos_[ij].size();
        const int naux_ij = static_cast<int>(naux_pno(ij));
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

        Tensor<double, 4> T_nijx_buf("T_nijx_buf", npno_ij, npno_ij, npno_ij, npno_ij);
        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];

            // Pre-collect active x_ij and overlap matrices so g_mef is built once per n_ij.
            struct ActiveX {
                int x_ij;
                int nijx;
                const char* ord;
            };
            std::vector<ActiveX> active_xs;
            std::vector<Tensor<double, 2>> S_mats;
            for (int x_ij = 0; x_ij < nlmo_ij; ++x_ij) {
                const int x = lmopair_to_lmos_[ij][x_ij];
                const int nijx = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(n, i, j, x, naocc));
                if (nijx == -1) continue;
                S_mats.push_back(tensor_overlap(
                    X_pno_[ij],
                    subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmoquadruplet_to_paos_[nijx]),
                    X_qno_[nijx]));
                active_xs.push_back({x_ij, nijx, quadruples_perm_order(n, i, j, x)});
            }
            if (active_xs.empty()) continue;

            TensorView<double, 2> q_n = q_qme(All, n_ij, All);
            Tensor<double, 3> g_mef("(me|nf)", nlmo_ij, npno_ij, npno_ij);
            cg::einsum("mef <- Qme ; Qf", &g_mef, q_qme, q_n);

            // Fused single pass over x_ij = 0..nlmo_ij-1: quadruplet (n, i, j, x) is the exact
            // same quadruplet as (n, x, i, j) with virtual permutation alpha_{nxij}(f,e,a,b) = alpha_{nijx}(f,a,b,e),
            // cutting 4-index projections, alpha_ijkl, and S_pao_ projections in half!
            for (size_t idx = 0; idx < active_xs.size(); ++idx) {
                const auto& ax = active_xs[idx];
                project_4d_permuted_into(T_iajbkcld_[ax.nijx], S_mats[idx], n_qno_[ax.nijx], npno_ij,
                                         ax.ord, 1.0, 0.0, T_nijx_buf);
                auto alpha_nijx = form_alpha_ijkl(T_nijx_buf);

                // delta L_ijx^{abm} += 0.5 (me|nf) alpha_nijx^{fabe}.
                auto dL_view = delta_L_ijk_abm_list[ij](ax.x_ij, All, All, All);
                cg::einsum("mab <- mef ; fabe", 1.0, &dL_view, 0.5, g_mef, alpha_nijx);

                // delta M_eij^{abc} += -0.5 (xe|nf) alpha_nxij^{fabc} = -0.5 (xe|nf) alpha_nijx^{fbca}.
                auto g_ef_view = g_mef(ax.x_ij, All, All);
                cg::einsum("eabc <- ef ; fbca", 1.0, &delta_M_ejk_abc_list[ij], -0.5, g_ef_view, alpha_nijx);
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
#pragma omp parallel
    {
        QuadResidualPrepGraph prep_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 4> ijkl_list = {i, j, k, l};
        constexpr int FOUR = 4;

        const int nlmo_ijkl = lmoquadruplet_to_lmos_[ijkl].size();
        const int naux_ijkl = static_cast<int>(q_io_list_[ijkl][0].dim(0));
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

        // DF T1-dressing and dressed Fock build (no q_vo or temp2 permutes).
        {
            Tensor<double, 2> q_iv_t1_temp("q_iv_t1_temp", naux_ijkl, nlmo_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                cg::einsum("Qm <- Qma ; a", 1.0, &q_io_t1_list[i_idx], 1.0, q_ov, T_i_list[i_idx]);
                linear_algebra::gemm<false, false>(-1.0, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl], 1.0, &q_iv_t1_list[i_idx]);
                cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1_list[i_idx], 1.0, q_vv, T_i_list[i_idx]);
                cg::einsum("Qm <- Qmb ; b", &q_iv_t1_temp, q_ov, T_i_list[i_idx]);
                linear_algebra::gemm<false, false>(-1.0, q_iv_t1_temp, T_m_ijkl_[ijkl], 1.0, &q_iv_t1_list[i_idx]);
            }
            cg::einsum("Qab <- Qma ; mb", 1.0, &q_vv_t1, -1.0, q_ov, T_m_ijkl_[ijkl]);

            Tensor<double, 1> gamma_Q("gamma_Q", naux_ijkl);
            cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov, T_m_ijkl_[ijkl]);

            // F_me
            cg::einsum("me <- Qme ; Q", 1.0, &F_me, 2.0, q_ov, gamma_Q);
            Tensor<double, 3> F_me_K_temp("F_me_K_temp", naux_ijkl, nlmo_ijkl, nlmo_ijkl);
            cg::einsum("Qmn <- Qmf ; nf", &F_me_K_temp, q_ov, T_m_ijkl_[ijkl]);
            cg::einsum("me <- Qmn ; Qne", 1.0, &F_me, -1.0, F_me_K_temp, q_ov);

            // F_mi
            Tensor<double, 2> F_mi_K_temp("F_mi_K_temp", naux_ijkl, nqno_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                cg::einsum("m <- Qm ; Q", 1.0, &F_mi_list[i_idx], 2.0, q_io_list_[ijkl][i_idx], gamma_Q);
                linear_algebra::gemm<false, false>(1.0, q_io_list_[ijkl][i_idx], T_m_ijkl_[ijkl], 0.0, &F_mi_K_temp);
                cg::einsum("m <- Qmf ; Qf", 1.0, &F_mi_list[i_idx], -1.0, q_ov, F_mi_K_temp);
                cg::einsum("m <- me ; e", 1.0, &F_mi_list[i_idx], 1.0, F_me, T_i_list[i_idx]);
            }

            // F_ae
            cg::einsum("ae <- Qae ; Q", 1.0, &F_ae, 2.0, q_vv, gamma_Q);
            Tensor<double, 3> F_ae_K_temp("F_ae_K_temp", naux_ijkl, nqno_ijkl, nlmo_ijkl);
            cg::einsum("Qan <- Qaf ; nf", &F_ae_K_temp, q_vv, T_m_ijkl_[ijkl]);
            cg::einsum("ae <- Qan ; Qne", 1.0, &F_ae, -1.0, F_ae_K_temp, q_ov);
            linear_algebra::gemm<true, false>(-1.0, T_m_ijkl_[ijkl], F_me, 1.0, &F_ae);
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

        // Build four-index integrals and F~/E/F/G/H intermediates in ONE per-thread symbolic ComputeGraph
        // (canonical Eqs. (39)-(44), local SI Eqs. (S3)-(S8)).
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
            prep_tpl.graph.clear_bindings();
            prep_tpl.graph.bind_begin();
            prep_tpl.graph.bind_add("q_ov", const_cast<Tensor<double, 3>&>(q_ov));
            prep_tpl.graph.bind_add("q_vv_t1", q_vv_t1);
            prep_tpl.graph.bind_add("T_mn", T_mn);
            prep_tpl.graph.bind_add("g_menf", g_menf);
            prep_tpl.graph.bind_add("L_menf", L_menf);
            prep_tpl.graph.bind_add("g_mfae", g_mfae);
            prep_tpl.graph.bind_add("L_mfae", L_mfae);
            prep_tpl.graph.bind_add("F_ae_tilde", F_ae_tilde);
            prep_tpl.graph.bind_add("H_efab", H_efab);
            for (int p = 0; p < FOUR; ++p) {
                const std::string s = std::to_string(p);
                prep_tpl.graph.bind_add("q_io_t1_" + s, q_io_t1_list[p]);
                prep_tpl.graph.bind_add("q_iv_t1_" + s, q_iv_t1_list[p]);
                prep_tpl.graph.bind_add("T_mi_" + s, T_mi_list[p]);
                prep_tpl.graph.bind_add("U_mi_" + s, U_mi_list[p]);
                prep_tpl.graph.bind_add("g_menj_" + s, g_menj_list[p]);
                prep_tpl.graph.bind_add("L_menj_" + s, L_menj_list[p]);
                prep_tpl.graph.bind_add("g_meai_" + s, g_meai_list[p]);
                prep_tpl.graph.bind_add("g_miae_" + s, g_miae_list[p]);
                prep_tpl.graph.bind_add("F_mi_tilde_" + s, F_mi_tilde_list[p]);
                prep_tpl.graph.bind_add("E_eima_" + s, E_eima_list[p]);
                prep_tpl.graph.bind_add("F_iema_" + s, F_iema_list[p]);
            }
            for (int p = 0; p < 16; ++p) {
                const std::string s = std::to_string(p);
                prep_tpl.graph.bind_add("T_ij_" + s, T_ij_list[p]);
                prep_tpl.graph.bind_add("G_ijmn_" + s, G_ijmn_list[p]);
            }
            prep_tpl.graph.bind_commit();
            prep_tpl.graph.execute();
        }

        // Pre-build read-only TensorViews into T_mni_list for B, I, J, K, L, and R4 terms.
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
        std::array<Tensor<double, 3>, 4> A_ejab_list;
        std::array<Tensor<double, 2>, 16> B_ijam_list;
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            A_ejab_list[j_idx] = Tensor<double, 3>("A_ejab", nqno_ijkl, nqno_ijkl, nqno_ijkl);
        }
        for (int idx = 0; idx < 16; ++idx) {
            B_ijam_list[idx] = Tensor<double, 2>("B_ijam", nlmo_ijkl, nqno_ijkl);
        }
        {
            Tensor<double, 3> A_exchange("A_exchange", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 3> Z_nmj("Z_nmj", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            // A_ej^{ab}: canonical Eq. (37), local SI Eq. (S1); dimensions 4 * (e, a, b).
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                cg::einsum("eab <- Qea ; Qb", &A_ejab_list[j_idx], q_vv_t1, q_iv_t1_list[j_idx]);
                cg::einsum("eab <- men ; mnab", 1.0, &A_ejab_list[j_idx], 1.0, g_menj_list[j_idx], T_mn);
                cg::einsum("eab <- mfea ; mfb", 1.0, &A_ejab_list[j_idx], 0.5, L_mfae, U_mi_list[j_idx]);

                cg::einsum("eab <- mefa ; mbf", &A_exchange, g_mfae, T_mi_list[j_idx]);
                linear_algebra::axpy(-0.5, A_exchange, &A_ejab_list[j_idx]);
                cg::permute("eab <- eba", 1.0, &A_ejab_list[j_idx], -1.0, A_exchange);

                cg::einsum("eab <- me ; mab", 1.0, &A_ejab_list[j_idx], -1.0, F_me, T_mi_list[j_idx]);

                const int j = ijkl_list[j_idx];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    const int n = lmoquadruplet_to_lmos_[ijkl][n_ijkl];
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                        if (domain_index(i_j_k_to_ijk_, triplet_key(n, m, j, naocc)) == -1) continue;
                        const auto T_nmj = T_mni_list[j_idx](n_ijkl, m_ijkl, All, All, All);
                        cg::permute("abc <- abc", 0.0, &Z_nmj,  2.0, T_nmj);
                        cg::permute("abc <- bac", 1.0, &Z_nmj, -1.0, T_nmj);
                        cg::permute("abc <- cba", 1.0, &Z_nmj, -1.0, T_nmj);
                        cg::einsum("eab <- fe ; fab", 1.0, &A_ejab_list[j_idx], -1.0,
                                   g_menf(n_ijkl, All, m_ijkl, All), Z_nmj);
                    }
                }
            }

            // B_ij^{am}: canonical Eq. (38), local SI Eq. (S2); dimensions 16 * (m, a).
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                    auto& B_ijam = B_ijam_list[i_idx * FOUR + j_idx];
                    // First term of SI Eq. (S2): (ai|mj).
                    linear_algebra::gemm<true, false>(1.0, q_io_t1_list[j_idx], q_iv_t1_list[i_idx], 0.0, &B_ijam);
                    // Second term of SI Eq. (S2): (mf|ae) T_ji^{fe}.
                    cg::einsum("ma <- mfea ; fe", 1.0, &B_ijam,  1.0, g_mfae, T_ij_list[j_idx * FOUR + i_idx]);
                    // Third term of SI Eq. (S2): 1/2 [2(ne|mj) - (me|nj)] U_ni^{ea}.
                    cg::einsum("ma <- nem ; nea", 1.0, &B_ijam,  0.5, L_menj_list[j_idx], U_mi_list[i_idx]);
                    // Fourth/fifth terms of SI Eq. (S2): -(1/2 + P_ij)(me|nj) T_ni^{ae}.
                    cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -0.5, g_menj_list[j_idx], T_mi_list[i_idx]);
                    cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -1.0, g_menj_list[i_idx], T_mi_list[j_idx]);
                    // Sixth term of SI Eq. (S2): F_me T_ij^{ae}.
                    linear_algebra::gemm<false, true>(1.0, F_me, T_ij_list[i_idx * FOUR + j_idx], 1.0, &B_ijam);
                    // Final term of SI Eq. (S2): (me|nf) Z_nij^{fae}.
                    auto Z_nij = form_Z_mij(get_T_mij_view(i_idx, j_idx));
                    cg::einsum("ma <- menf ; nfae", 1.0, &B_ijam, 1.0, g_menf, Z_nij);
                }
            }
        }

        // I_eij^{mab}: canonical Eq. (45), local SI Eq. (S9).
        std::array<Tensor<double, 4>, 16> I_eijmab_list;
        {
            Tensor<double, 4> I_ejimab("I_ejimab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                for (int j_idx = i_idx + 1; j_idx < FOUR; ++j_idx) {
                    const int ij_position = i_idx * FOUR + j_idx;
                    I_eijmab_list[ij_position] =
                        Tensor<double, 4>("I_eijmab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    auto& I_eijmab = I_eijmab_list[ij_position];

                    // First term of SI Eq. (S9): [2(me|af) - (mf|ae)] T_ij^{fb}.
                    cg::einsum("meab <- mefa ; fb", &I_eijmab, L_mfae, T_ij_list[i_idx * FOUR + j_idx]);
                    // Second term of SI Eq. (S9): -[2(me|ni) - (mi|ne)] T_nj^{ab}.
                    cg::einsum("meab <- men ; nab", 1.0, &I_eijmab, -1.0, L_menj_list[i_idx], T_mi_list[j_idx]);

                    // Partner (j, i) orientation before symmetrizing P_ij^{ab}:
                    cg::einsum("meab <- mefa ; fb", &I_ejimab, L_mfae, T_ij_list[j_idx * FOUR + i_idx]);
                    cg::einsum("meab <- men ; nab", 1.0, &I_ejimab, -1.0, L_menj_list[j_idx], T_mi_list[i_idx]);
                    cg::permute("meab <- meba", 1.0, &I_eijmab, 1.0, I_ejimab);

                    // Final term of SI Eq. (S9): 1/4 [2(me|nf) - (mf|ne)] Z_nij^{fab}; includes P_ij^{ab}.
                    auto Z_nij = form_Z_mij(get_T_mij_view(i_idx, j_idx));
                    cg::einsum("meab <- menf ; nfab", 1.0, &I_eijmab, 0.5, L_menf, Z_nij);
                }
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

            Tensor<double, 4> J_iejmab("J_iejmab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_buf("R_J_buf", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_perm("R_J_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int source_i_idx = 0; source_i_idx < FOUR; ++source_i_idx) {
                for (int source_j_idx = 0; source_j_idx < FOUR; ++source_j_idx) {
                    if (source_i_idx == source_j_idx) continue;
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
                        // J_iej^{mab} contribution to canonical Eq. (50), local SI Eq. (S31).
                        cg::einsum("abcd <- meab ; mced", &R_buf, J_iejmab, get_T_mij_view(k_idx, l_idx));
                        cg::permute("abcd <- abcd", 0.0, &R_perm, -0.5, R_buf);
                        cg::permute("abcd <- cbad", 1.0, &R_perm, -1.0, R_buf);

                        add_quadruple_permutations(R_J_ijkl, R_perm, ijkl_list, occupied_key, 0);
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

        // K_ijk^{amn} (Eq. (47), SI Eq. (S11)), L_ijk^{abm} (Eq. (48), SI Eqs. (S12)--(S13)),
        // and M_ejk^{abc} (Eq. (49), SI Eqs. (S14)--(S15)).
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

            // K_ijk^{amn}: canonical Eq. (47), local SI Eq. (S11).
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
                    K_raw[order] = Tensor<double, 3>("K_raw", nqno_ijkl, nlmo_ijkl, nlmo_ijkl);
                    // First term of SI Eq. (S11): (me|nk) T_ij^{ae}.
                    cg::einsum("amn <- ae ; men", &K_raw[order], T_ij_list[i_idx * FOUR + j_idx], g_menj_list[k_idx]);
                    // Second term of SI Eq. (S11): 1/2 T_ijk^{aef} (me|nf).
                    auto T_ijk_view = T_mni_list[k_idx](occupied_domain_positions[i_idx],
                                                        occupied_domain_positions[j_idx], All, All, All);
                    cg::einsum("amn <- menf ; aef", 1.0, &K_raw[order], 0.5, g_menf, T_ijk_view);
                }
                for (int order = 0; order < nperm; ++order) {
                    const int target = order ? twin_perm_idx : perm_idx;
                    auto& K_out = K_ijkamn_map.at(target);
                    K_out = K_raw[order];
                    cg::permute("amn <- anm", 1.0, &K_out, 1.0, K_raw[nperm - 1 - order]);
                }
            }

            // L_ijk^{abm}: canonical Eq. (48), local SI Eqs. (S12)--(S13).
            // Pre-form EF_mea[i_idx] = E_eima[i_idx] + F_iema[i_idx] once per i_idx.
            std::array<Tensor<double, 3>, 4> EF_mea_list;
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                EF_mea_list[i_idx] = E_eima_list[i_idx];
                linear_algebra::axpy(1.0, F_iema_list[i_idx], &EF_mea_list[i_idx]);
            }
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
                    L_raw[order] = Tensor<double, 3>("L_raw", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    auto T_ijk_view = T_mni_list[k_idx](occupied_domain_positions[i_idx],
                                                        occupied_domain_positions[j_idx], All, All, All);
                    // First term of SI Eq. (S12): (mf|ae) T_ijk^{ebf}.
                    cg::einsum("mab <- mfea ; ebf", &L_raw[order], g_mfae, T_ijk_view);
                    // Second term of SI Eq. (S12): 1/2 (E_ei^{ma} + F_ie^{ma}) T_jk^{be}.
                    cg::einsum("mab <- mea ; be", 1.0, &L_raw[order],  0.5, EF_mea_list[i_idx], T_ij_list[j_idx * FOUR + k_idx]);
                    // Third term of SI Eq. (S12): F_ke^{ma} T_ij^{eb}.
                    cg::einsum("mab <- mea ; eb", 1.0, &L_raw[order],  1.0, F_iema_list[k_idx], T_ij_list[i_idx * FOUR + j_idx]);
                    // Fourth term of SI Eq. (S12): -1/2 G_ki^{mn} T_nj^{ab}.
                    cg::einsum("mab <- mn ; nab", 1.0, &L_raw[order], -0.5, G_ijmn_list[k_idx * FOUR + i_idx], T_mi_list[j_idx]);

                    // Pair-domain delta L term, SI Eq. (S13) and main-text Eqs. (98)--(99).
                    const int ii = ijkl_list[i_idx], jj = ijkl_list[j_idx], kk = ijkl_list[k_idx];
                    const int ij = i_j_to_ij_[ii][jj];
                    const int k_ij = lmopair_to_lmos_dense_[ij][kk];
                    if (k_ij != -1) {
                        const int npno_ij = n_pno_[ij];
                        const auto& S_view = get_pair_sview(ij);
                        const size_t slice_bytes = static_cast<size_t>(npno_ij) * npno_ij * sizeof(double);
                        bool has_any = false;
                        Tensor<double, 3> dL_g("delta_L_gathered", nlmo_ijkl, npno_ij, npno_ij);
                        dL_g.zero();
                        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                            const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                            const int m_ij = lmopair_to_lmos_dense_[ij][m];
                            if (m_ij == -1) continue;
                            has_any = true;
                            ::memcpy(&dL_g(m_ijkl, 0, 0), &delta_L_ijk_abm_list[ij](k_ij, m_ij, 0, 0), slice_bytes);
                        }
                        if (has_any) {
                            Tensor<double, 3> dL_qp("dL_qp", nlmo_ijkl, nqno_ijkl, npno_ij);
                            cg::einsum("mcb <- ca ; mab", 0.0, &dL_qp, 1.0, S_view, dL_g);
                            cg::einsum("mcd <- mcb ; db", 1.0, &L_raw[order], 1.0, dL_qp, S_view);
                        }
                    }
                }
                for (int order = 0; order < nperm; ++order) {
                    const int target = order ? twin_perm_idx : perm_idx;
                    auto& L_out = L_ijkabm_map.at(target);
                    L_out = L_raw[order];
                    cg::permute("mab <- mba", 1.0, &L_out, 1.0, L_raw[nperm - 1 - order]);
                }
            }

            // M_ejk^{abc}: canonical Eq. (49), local SI Eqs. (S14)--(S15).
            const Dim<4> qno4_dim{static_cast<size_t>(nqno_ijkl), static_cast<size_t>(nqno_ijkl),
                                  static_cast<size_t>(nqno_ijkl), static_cast<size_t>(nqno_ijkl)};
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                    const int jk_canon = i_j_to_ij_[ijkl_list[j_idx]][ijkl_list[k_idx]];
                    const auto& S_view = get_pair_sview(jk_canon);
                    std::array<Tensor<double, 4>, 2> M_raw;
                    for (int order = 0; order < 2; ++order) {
                        const int p = order ? k_idx : j_idx, q = order ? j_idx : k_idx;
                        const int j = ijkl_list[p], k = ijkl_list[q];
                        const int jk = i_j_to_ij_[j][k];
                        M_raw[order] = Tensor<double, 4>("M_raw", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        // First term of SI Eq. (S14): 1/2 H_ef^{ab} T_jk^{fc}.
                        cg::einsum("eabc <- efab ; fc", 0.0, &M_raw[order], 0.5, H_efab, T_ij_list[p * FOUR + q]);
                        // Pair-domain delta M term, SI Eq. (S15) and main-text Eqs. (101)--(102).
                        project_4d_into(delta_M_ejk_abc_list[jk], S_view, n_pno_[jk], nqno_ijkl, 1.0, 1.0,
                                        TensorView<double, 4>(M_raw[order].data(), qno4_dim));
                    }
                    auto& M_out = M_ejkabc_list[j_idx * FOUR + k_idx];
                    M_out = std::move(M_raw[0]);
                    cg::permute("eabc <- eacb", 1.0, &M_out, 1.0, M_raw[1]);
                }
            }
        }

        // => Form R_ijkl over unique (i, j, k, l) <= //
        Tensor<double, 4> R_ijkl("R_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        R_ijkl.zero();

        // Terms with (i, jkl)-type symmetry: SI Eqs. (S22)--(S26).
        constexpr std::array<const char*, 4> single_flush_specs = {
            "abcd <- abcd", "abcd <- bacd", "abcd <- cbad", "abcd <- dbca"};
        {
            Tensor<double, 4> R_buf("R_single", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> T_mijk("T_mijk", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                const int i = ijkl_list[i_idx];
                const auto& [j, k, l] = complementary_triplets[i_idx];

                // Tilde-F_ae directly from T_iajbkcld_[ijkl]
                const std::string t_ebcd = remap_perm4(quadruples_perm_order(i, j, k, l), "ebcd");
                cg::einsum(cg::EinsumFormatString("abcd <- ae ; " + t_ebcd),
                           &R_buf, F_ae_tilde, T_iajbkcld_[ijkl]);

                // Tilde-F_mi and E_eima over complementary T_mijk slices
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    const char* ord = quadruples_perm_order(m, j, k, l);
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord),
                                0.0, &T_mijk, 1.0, T_nijk_complement_unsorted[i_idx](m_ijkl, All, All, All, All));
                    linear_algebra::axpy(-F_mi_tilde_list[i_idx](m_ijkl), T_mijk, &R_buf);

                    auto alpha_mijk = form_alpha_ijkl(T_mijk);
                    cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf, 0.5, E_eima_list[i_idx](m_ijkl, All, All), alpha_mijk);
                }

                cg::permute(cg::PermuteFormatString(single_flush_specs[i_idx]), 1.0, &R_ijkl, 1.0, R_buf);
            }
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

        // Record deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)) for each pair.
        for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
            const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
            const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
            const int k = ijkl_list[k_idx], l = ijkl_list[l_idx];
            const int kl = i_j_to_ij_[k][l];

            // G_ij^{mn}: SI Eq. (S28), XPNO projection Eqs. (83)--(85), deferred to kl-batched pass.
            const int kl_key = (k > l) ? ij_to_ji_[kl] : kl;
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

        {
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

            Tensor<double, 4> R_buf("R_pair", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
                const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
                const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
                const int i = ijkl_list[i_idx], j = ijkl_list[j_idx], k = ijkl_list[k_idx], l = ijkl_list[l_idx];

                // H_ef^{ab}: SI Eq. (S29) directly from T_iajbkcld_[ijkl] (beta = 0.0 initializes R_buf).
                const std::string t_efcd = remap_perm4(quadruples_perm_order(i, j, k, l), "efcd");
                cg::einsum(cg::EinsumFormatString("abcd <- efab ; " + t_efcd), 0.0, &R_buf, 1.0, H_efab, T_iajbkcld_[ijkl]);

                // A_ej^{ab} contribution to canonical Eq. (50), local SI Eq. (S20).
                const int ikl_dom = domain_index(i_j_k_to_ijk_, triplet_key(i, k, l, naocc));
                if (ikl_dom != -1) {
                    // (j, i, k, l) contribution
                    auto T_ikl = matmul_3d_permuted(T_iajbkc_[ikl_dom], get_tno_sview(ikl_dom),
                                                    n_tno_[ikl_dom], nqno_ijkl, i, k, l);
                    cg::einsum("abcd <- eab ; ecd", 1.0, &R_buf, 1.0, A_ejab_list[j_idx], T_ikl);
                }
                const int jkl_dom = domain_index(i_j_k_to_ijk_, triplet_key(j, k, l, naocc));
                if (jkl_dom != -1) {
                    // (i, j, k, l) contribution
                    auto T_jkl = matmul_3d_permuted(T_iajbkc_[jkl_dom], get_tno_sview(jkl_dom),
                                                    n_tno_[jkl_dom], nqno_ijkl, j, k, l);
                    cg::einsum("abcd <- eba ; ecd", 1.0, &R_buf, 1.0, A_ejab_list[i_idx], T_jkl);
                }

                // B_ij^{am} contribution to canonical Eq. (50), local SI Eq. (S21).
                const auto& T_mkl_view = get_T_mij_view(k_idx, l_idx);
                cg::einsum("abcd <- ma ; mbcd", 1.0, &R_buf, -1.0, B_ijam_list[i_idx * FOUR + j_idx], T_mkl_view);
                cg::einsum("abcd <- mb ; macd", 1.0, &R_buf, -1.0, B_ijam_list[j_idx * FOUR + i_idx], T_mkl_view);

                // F_ie^{ma}: SI Eq. (S27) directly from complementary slices without T_imkl/T_jmkl/buffer_b copies.
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    const int m = lmoquadruplet_to_lmos_[ijkl][m_ijkl];
                    const auto T_mikl = T_nijk_complement_unsorted[j_idx](m_ijkl, All, All, All, All);
                    const auto T_mjkl = T_nijk_complement_unsorted[i_idx](m_ijkl, All, All, All, All);
                    const auto F_iema_slice = F_iema_list[i_idx](m_ijkl, All, All);
                    const auto F_jemb_slice = F_iema_list[j_idx](m_ijkl, All, All);

                    const std::string jmkl_ebcd = remap_perm4(quadruples_perm_order(j, m, k, l), "ebcd");
                    const std::string imkl_eacd = remap_perm4(quadruples_perm_order(i, m, k, l), "eacd");
                    cg::einsum(cg::EinsumFormatString("abcd <- ea ; " + jmkl_ebcd), 1.0, &R_buf, -0.5, F_iema_slice, T_mjkl);
                    cg::einsum(cg::EinsumFormatString("bacd <- ea ; " + jmkl_ebcd), 1.0, &R_buf, -1.0, F_iema_slice, T_mjkl);
                    cg::einsum(cg::EinsumFormatString("abcd <- eb ; " + imkl_eacd), 1.0, &R_buf, -0.5, F_jemb_slice, T_mikl);
                    cg::einsum(cg::EinsumFormatString("bacd <- eb ; " + imkl_eacd), 1.0, &R_buf, -1.0, F_jemb_slice, T_mikl);
                }

                // I_eij^{mab} contribution to canonical Eq. (50), local SI Eq. (S30).
                auto Z_mkl = form_Z_mij(T_mkl_view);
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
            linear_algebra::axpy(1.0, R_J_ijkl, &R_ijkl);
        }

        if (disk_qno_integrals_) {
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_ijkl_[ijkl].name(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_ijkl_[ijkl].name(), 0, 0, 0);
        }

        R_iajbkcld[ijkl] = R_ijkl;

    } // end ijkl
    } // end omp parallel

    // => Execute kl-batched XPNO hole-hole ladder pass (Eqs. (83)--(85)) via symbolic ComputeGraphs <= //
    constexpr std::array<const char*, 6> kPairFlushSpecs = {
        "abcd <- abcd", "abcd <- acbd", "abcd <- adbc",
        "abcd <- bcad", "abcd <- bdac", "abcd <- cdab"};
    constexpr std::array<const char*, 4> kMnKlPermSpecs = {
        "abcd <- abcd", "bacd <- abcd", "abdc <- abcd", "badc <- abcd"};
    std::array<std::mutex, 256> r4_locks;

#pragma omp parallel num_threads(xpno_threads_)
    {
        DlpnoQuadProj4Graph xpno_fwd_tpl;
        DlpnoQuadProj4TransGraph xpno_back_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int kl_key = 0; kl_key < static_cast<int>(n_lmo_pairs); ++kl_key) {
        const auto& tasks = xpno_tasks[kl_key];
        if (tasks.empty()) continue;
        const auto& [k_lo, l_lo] = ij_to_i_j_[kl_key];
        const int nxpno = n_xpno_[kl_key];

        // Project each unique mn_key into XPNO(kl_key) ONCE via per-thread symbolic ComputeGraph!
        std::unordered_map<int, Tensor<double, 4>> T_xpno_local;
        std::unordered_map<int, Tensor<double, 2>> S_xpno_qno_cache;
        Tensor<double, 4> T_proj_tmp("T_xpno_tmp", nxpno, nxpno, nxpno, nxpno);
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
                auto [it_t, inserted] =
                    T_xpno_local.emplace(term.mn_key, Tensor<double, 4>("T_xpno", nxpno, nxpno, nxpno, nxpno));
                const char* ord = quadruples_perm_order(m_lo, n_lo, k_lo, l_lo);
                if (ord == quadruple_perm_labels_[0]) {
                    xpno_fwd_tpl.run(T_iajbkcld_[term.mnkl], it_s->second, it_t->second);
                } else {
                    xpno_fwd_tpl.run(T_iajbkcld_[term.mnkl], it_s->second, T_proj_tmp);
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord),
                                0.0, &it_t->second, 1.0, T_proj_tmp);
                }
            }
        }

        // For each target task: accumulate G_ijmn * T_mnkl in XPNO(kl_key), back-project
        // XPNO -> QNO via per-thread symbolic ComputeGraph (zero S^T copy), and apply pair_flush.
        Tensor<double, 4> R_xpno("R_xpno", nxpno, nxpno, nxpno, nxpno);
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
            for (size_t t = 0; t < task.terms.size(); ++t) {
                const auto& term = task.terms[t];
                const auto& T_x = T_xpno_local.at(term.mn_key);
                cg::permute(cg::PermuteFormatString(kMnKlPermSpecs[term.perm_code]),
                            t == 0 ? 0.0 : 1.0, &R_xpno, term.g_val, T_x);
            }
            Tensor<double, 4> R_qno_raw("R_qno_raw", nqno_target, nqno_target, nqno_target, nqno_target);
            xpno_back_tpl.run(R_xpno, it_s->second, R_qno_raw);
            if (task.ij_idx == 0) {
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(target) & 255]);
                R_iajbkcld[target] += R_qno_raw;
            } else {
                Tensor<double, 4> R_qno_flushed("R_qno_flushed", nqno_target, nqno_target, nqno_target, nqno_target);
                cg::permute(cg::PermuteFormatString(kPairFlushSpecs[task.ij_idx]), 0.0, &R_qno_flushed, 1.0, R_qno_raw);
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(target) & 255]);
                R_iajbkcld[target] += R_qno_flushed;
            }
        }
    }
    } // end omp parallel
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

                // Update quadruples amplitude via per-thread symbolic DlpnoQuadUpdateGraph (DenominatorFusion).
                r_curr4 = 0.0;
#pragma omp parallel reduction(+ : r_curr4)
                {
                    DlpnoQuadUpdateGraph q4_upd_tpl;
#pragma omp for schedule(dynamic, 1)
                    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                        const int ijkl = sorted_quadruplets_[ijkl_sorted];
                        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                        const int nqno = n_qno_[ijkl];

                        const double nqno_sq = static_cast<double>(nqno) * nqno;
                        const double residual_rms = std::sqrt(linear_algebra::dot(R_iajbkcld[ijkl], R_iajbkcld[ijkl])) / nqno_sq;
                        const double alpha = (fabs(residual_rms) > fabs(R_iajbkcld_rms[ijkl]))
                                                 ? quadruples_damping_ratio_
                                                 : 0.0;
                        const double inv_scale = 1.0 / (1.0 - alpha);
                        const double f_occ_quarter = 0.25 * (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l));
                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno)});
                        for (int a = 0; a < nqno; ++a) {
                            e_shift(a) = (e_qno_[ijkl](a) - f_occ_quarter) * inv_scale;
                        }
                        q4_upd_tpl.run(R_iajbkcld[ijkl], e_shift, T_iajbkcld_[ijkl]);

                        R_iajbkcld_rms[ijkl] = residual_rms;
                        r_curr4 += R_iajbkcld_rms[ijkl] * R_iajbkcld_rms[ijkl];
                    }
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

                // Update triples amplitude via per-thread symbolic DlpnoTripletUpdateGraph (DenominatorFusion).
                r_curr3 = 0.0;
#pragma omp parallel reduction(+ : r_curr3)
                {
                    DlpnoTripletUpdateGraph t3_upd_tpl;
#pragma omp for schedule(dynamic, 1)
                    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                        const int ijk = sorted_triplets_[ijk_sorted];
                        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                        const int ntno = n_tno_[ijk];
                        const double rms = tensor_rms(R_iajbkc[ijk]);
                        const double alpha = (fabs(rms) > fabs(R_iajbkc_rms[ijk])) ? quadruples_damping_ratio_ : 0.0;
                        const double inv_scale = 1.0 / (1.0 - alpha);
                        const double f_occ_third = (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k)) / 3.0;
                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(ntno)});
                        for (int a_ijk = 0; a_ijk < ntno; ++a_ijk) {
                            e_shift(a_ijk) = (e_tno_[ijk](a_ijk) - f_occ_third) * inv_scale;
                        }
                        t3_upd_tpl.run(R_iajbkc[ijk], e_shift, T_iajbkc_[ijk]);
                        U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);

                        R_iajbkc_rms[ijk] = rms;
                        r_curr3 += R_iajbkc_rms[ijk] * R_iajbkc_rms[ijk];
                    }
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

        const std::string dump_dir = options_.get_str("DLPNO_DUMP_AMP_DIR");
        if (!dump_dir.empty()) {
            if (iteration == 1) dump_tensor_snapshot(dump_dir, "T4_iter1", T_iajbkcld_);
            else if (iteration == 3) dump_tensor_snapshot(dump_dir, "T4_iter3", T_iajbkcld_);
            if (r_converged && e_converged) dump_tensor_snapshot(dump_dir, "T4_conv", T_iajbkcld_);
        }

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
