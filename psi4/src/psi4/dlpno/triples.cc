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
#include "Einsums/TensorIO/GraphIO.hpp"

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
#ifdef USING_LAPACK_MKL
#include <mkl.h>
#endif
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

double DLPNO::iterative_no_cutoff(const std::string& prefix, EnergyClass group) const {
    if (prefix == "T_CUT_TNO" && is_post_ccsd_t()) return options_.get_double("T_CUT_TNO_FULL");
    if (prefix == "T_CUT_QNO" && algorithm_ == DLPNOMethod::CCSDTQ) return options_.get_double("T_CUT_QNO_FULL");

    const bool leading = group == EnergyClass::Leading;
    const std::string cutoff = prefix + (leading ? "_LEADING" : "_TAIL");
    const std::string alias = prefix + (leading ? "_STRONG" : "_WEAK");
    if (options_[cutoff].has_changed()) return options_.get_double(cutoff);
    if (options_[alias].has_changed()) return options_.get_double(alias);
    if (prefix == "T_CUT_QNO") return options_.get_double(cutoff);

    // Only iterative (T) has a relative cutoff. Either absolute spelling wins.
    const bool legacy_scale = !options_[cutoff + "_SCALE"].has_changed() && options_[alias + "_SCALE"].has_changed();
    const std::string scale = (legacy_scale ? alias : cutoff) + "_SCALE";
    return options_.get_double(prefix) * options_.get_double(scale);
}

// The right-hand W/V/T construction follows Jiang et al., J. Chem. Phys. 161,
// 082502 (2024), DOI: 10.1063/5.0219963. The left moment and asymmetric energy
// contraction follow Toth, Jiang, and Schaefer, J. Chem. Theory Comput. 22,
// 7667--7681 (2026), DOI: 10.1021/acs.jctc.6c00758. Triples tensors are stored
// as rank-3 Einsums tensors indexed (a, b, c).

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
    const double t_cut_tno_leading = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Leading);
    const double t_cut_tno_tail = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Tail);

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                 %-27s\n", method.c_str());
    outfile->Printf("                    by Andy Jiang              \n");
    outfile->Printf("               DOI: 10.1063/5.0219963          \n");
    if (lambda_requested_) {
        outfile->Printf("          DOI: 10.1021/acs.jctc.6c00758        \n");
    }
    outfile->Printf("   --------------------------------------------\n\n");
    print_pno_convergence();
    outfile->Printf("  Detailed DLPNO thresholds and cutoffs:\n");
    outfile->Printf("    ALGORITHM    = %6s   \n", triples_algorithm.c_str());
    outfile->Printf("    T_CUT_TNO (T0)             = %6.3e \n", t_cut_tno);
    outfile->Printf("    T_CUT_DO (T0)      = %6.3e \n", T_CUT_DO_);
    outfile->Printf("    T_CUT_MKN (T0)     = %6.3e \n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_TNO_PRE (T0)         = %6.3e \n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO_PRE (T0)  = %6.3e \n", T_CUT_DO_PRE_);
    outfile->Printf("    T_CUT_MKN_PRE (T0) = %6.3e \n", T_CUT_MKN_PRE_);
    if (!t0_only) {
        outfile->Printf("    T_CUT_TNO_LEADING (T)      = %6.3e \n", t_cut_tno_leading);
        outfile->Printf("    T_CUT_TNO_TAIL (T)         = %6.3e \n", t_cut_tno_tail);
        outfile->Printf("    F_CUT_T (T)                = %6.3e \n", options_.get_double("F_CUT_T"));
        outfile->Printf("    T_CUT_ITER (T)             = %6.3e \n", options_.get_double("T_CUT_ITER"));
    }
    outfile->Printf("    MIN_TNOS                   = %6d   \n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS     = %6d   \n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
    if (full_triples_follow &&
        (options_["T_CUT_TNO_LEADING"].has_changed() || options_["T_CUT_TNO_TAIL"].has_changed() ||
         options_["T_CUT_TNO_LEADING_SCALE"].has_changed() || options_["T_CUT_TNO_TAIL_SCALE"].has_changed() ||
         options_["T_CUT_TNO_STRONG"].has_changed() || options_["T_CUT_TNO_WEAK"].has_changed() ||
         options_["T_CUT_TNO_STRONG_SCALE"].has_changed() || options_["T_CUT_TNO_WEAK_SCALE"].has_changed())) {
        outfile->Printf(
            "\n    WARNING: Iterative-(T) leading/tail TNO cutoff options apply only when DLPNO-CCSD(T)\n"
            "             is the final method. Full triples were requested, so both iterative-(T)\n"
            "             cutoffs are overridden by T_CUT_TNO_FULL = %6.3e.\n",
            t_cut_tno_full);
    }
    outfile->Printf("\n\n");
}

const char* DLPNOCCSD::triples_perm_order(int i, int j, int k) {
    if (i <= j && j <= k) return "abc";
    if (i <= k && k <= j) return "acb";
    if (j <= i && i <= k) return "bac";
    if (j <= k && k <= i) return "bca";
    if (k <= i && i <= j) return "cab";
    return "cba";
}

// out(a,b,c) = beta out(a,b,c) + alpha sum_IJK X(a,I) X(b,J) X(c,K) A(I,J,K).
void project_3d_tno_into(const Tensor<double, 3>& A, const Tensor<double, 2>& X,
                         int dim_old, int dim_new, double alpha, double beta,
                         TensorView<double, 3> out) {
    const size_t n_old = static_cast<size_t>(dim_old);
    const size_t n_new = static_cast<size_t>(dim_new);
    if (n_old == 0 || n_new == 0) {
        if (beta == 0.0 && n_new > 0) out.zero();
        return;
    }
    Tensor<double, 3> t1("t3_proj_1", n_new, n_old, n_old);
    Tensor<double, 3> t2("t3_proj_2", n_new, n_new, n_old);
    cg::einsum("cIJ <- cK ; IJK", 0.0, &t1, 1.0, X, A);
    cg::einsum("bcI <- bJ ; cIJ", 0.0, &t2, 1.0, X, t1);
    cg::einsum("abc <- aI ; bcI", beta, &out, alpha, X, t2);
}

void project_3d_tno_permuted_into(const Tensor<double, 3>& A, const Tensor<double, 2>& X,
                                  int dim_old, int dim_new, const char* order,
                                  Tensor<double, 3>& out) {
    const bool is_identity = (order[0] == 'a' && order[1] == 'b' && order[2] == 'c');
    const size_t n_new = static_cast<size_t>(dim_new);
    if (is_identity) {
        project_3d_tno_into(A, X, dim_old, dim_new, 1.0, 0.0,
                            TensorView<double, 3>(out.data(), Dim<3>{n_new, n_new, n_new}));
        return;
    }
    Tensor<double, 3> proj("T_proj_3d", n_new, n_new, n_new);
    project_3d_tno_into(A, X, dim_old, dim_new, 1.0, 0.0,
                        TensorView<double, 3>(proj.data(), Dim<3>{n_new, n_new, n_new}));
    const std::string spec = std::string("abc <- ") + order;
    cg::permute(cg::PermuteFormatString(spec), 0.0, &out, 1.0, proj);
}

namespace {
// Transpose the direct and exchange ring terms of V for one neighbor ljk.
// The caller seeds L_ljk with -chi_li V before replay (chi_li varies with l).
struct Lambda3RingGraph : DlpnoSymbolicGraph {
    Tensor<double, 3> V{"V", 1, 1, 1}, T{"T", 1, 1, 1}, L_ljk{"L_ljk", 1, 1, 1};
    Tensor<double, 2> chi_lida{"chi_lida", 1, 1}, chi_ldai{"chi_ldai", 1, 1};
    Tensor<double, 2> direct{"direct", 1, 1}, exchange{"exchange", 1, 1};

    Lambda3RingGraph() : DlpnoSymbolicGraph("lambda3_ring") {
        auto& L_dbc = graph.scratch<double, 3>("L_dbc", 1, 1, 1);
        auto& Z_T = graph.scratch<double, 3>("Z_T", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("dbc <- da ; abc", 1.0, &L_ljk, -1.0, chi_lida, V);
            cg::einsum("adc <- db ; abc", 1.0, &L_ljk, -1.0, chi_lida, V);
            cg::einsum("abd <- dc ; abc", 1.0, &L_ljk, -1.0, chi_lida, V);
            cg::einsum("dbc <- da ; abc", &L_dbc, chi_ldai, V);
            cg::axpy(2.0, L_dbc, &L_ljk);
            cg::permute("abc <- bac", 1.0, &L_ljk, -1.0, L_dbc);
            cg::permute("abc <- cba", 1.0, &L_ljk, -1.0, L_dbc);
            cg::einsum("da <- abc ; dbc", 0.0, &exchange, -1.0, V, T);
            cg::einsum("db <- abc ; adc", 1.0, &exchange, -1.0, V, T);
            cg::einsum("dc <- abc ; abd", 1.0, &exchange, -1.0, V, T);
            // Combine 2 T(dbc) - T(bdc) - T(cbd) into Z_T for ONE contiguous cg::einsum.
            cg::axpby(2.0, T, 0.0, &Z_T);
            cg::permute("dbc <- bdc", 1.0, &Z_T, -1.0, T);
            cg::permute("dbc <- cbd", 1.0, &Z_T, -1.0, T);
            cg::einsum("ad <- abc ; dbc", 0.0, &direct, 1.0, V, Z_T);
        }
        for (auto* cube : {&V, &T, &L_ljk}) graph.annotate_dims(*cube, {"ntno", "ntno", "ntno"});
        for (auto* block : {&chi_lida, &chi_ldai, &direct, &exchange}) graph.annotate_dims(*block, {"ntno", "ntno"});
        finalize_symbolic();
    }
};

// Reusable per-thread symbolic ComputeGraph for the main forward CCSDT residual terms
// (Jiang et al., JCTC 2025, DOI: 10.1021/acs.jctc.4c01716, Eqs. (20)-(31), (100)-(109),
// and SI Algorithms S1-S10). Captured and optimized ONCE per thread with symbolic extents
// ("naux", "nlmo", "ntno"), then replayed across all triplets and iterations via bind().
struct TripletMainGraph {
    cg::Graph graph{"ccsdt_R3_main_tpl"};

    // Interface tensor shells (distinct manifest names; rebound per triplet via bind_begin/bind_add/bind_commit).
    Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    Tensor<double, 3> q_vv{"q_vv", 1, 1, 1};
    std::array<Tensor<double, 2>, 3> q_io = {
        Tensor<double, 2>("q_io_0", 1, 1), Tensor<double, 2>("q_io_1", 1, 1), Tensor<double, 2>("q_io_2", 1, 1)};
    std::array<Tensor<double, 2>, 3> q_iv = {
        Tensor<double, 2>("q_iv_0", 1, 1), Tensor<double, 2>("q_iv_1", 1, 1), Tensor<double, 2>("q_iv_2", 1, 1)};
    Tensor<double, 2> T_n{"T_n", 1, 1};
    std::array<Tensor<double, 1>, 3> T_i = {
        Tensor<double, 1>("T_i_0", 1), Tensor<double, 1>("T_i_1", 1), Tensor<double, 1>("T_i_2", 1)};
    Tensor<double, 2> F_ld{"F_ld", 1, 1};
    std::array<Tensor<double, 1>, 3> F_li = {
        Tensor<double, 1>("F_li_0", 1), Tensor<double, 1>("F_li_1", 1), Tensor<double, 1>("F_li_2", 1)};
    Tensor<double, 2> F_ad{"F_ad", 1, 1};
    Tensor<double, 2> I_nv{"I_nv", 1, 1};
    Tensor<double, 4> T_lm{"T_lm", 1, 1, 1, 1};
    std::array<Tensor<double, 3>, 3> T_mi = {
        Tensor<double, 3>("T_mi_0", 1, 1, 1), Tensor<double, 3>("T_mi_1", 1, 1, 1), Tensor<double, 3>("T_mi_2", 1, 1, 1)};
    std::array<Tensor<double, 3>, 3> U_mi = {
        Tensor<double, 3>("U_mi_0", 1, 1, 1), Tensor<double, 3>("U_mi_1", 1, 1, 1), Tensor<double, 3>("U_mi_2", 1, 1, 1)};
    std::array<Tensor<double, 3>, 3> T_im = {
        Tensor<double, 3>("T_im_0", 1, 1, 1), Tensor<double, 3>("T_im_1", 1, 1, 1), Tensor<double, 3>("T_im_2", 1, 1, 1)};
    // Ordered pair slices T_pair[0..5] = {T_ij, T_ik, T_ji, T_ki, T_jk, T_kj}
    std::array<Tensor<double, 2>, 6> T_pair = {
        Tensor<double, 2>("T_pair_0", 1, 1), Tensor<double, 2>("T_pair_1", 1, 1), Tensor<double, 2>("T_pair_2", 1, 1),
        Tensor<double, 2>("T_pair_3", 1, 1), Tensor<double, 2>("T_pair_4", 1, 1), Tensor<double, 2>("T_pair_5", 1, 1)};
    std::array<Tensor<double, 3>, 3> rho_cont = {
        Tensor<double, 3>("rho_cont_0", 1, 1, 1), Tensor<double, 3>("rho_cont_1", 1, 1, 1), Tensor<double, 3>("rho_cont_2", 1, 1, 1)};
    Tensor<double, 3> T_ijk{"T_ijk", 1, 1, 1};
    std::array<Tensor<double, 4>, 3> T_proj_l = {
        Tensor<double, 4>("T_proj_l_0", 1, 1, 1, 1), Tensor<double, 4>("T_proj_l_1", 1, 1, 1, 1), Tensor<double, 4>("T_proj_l_2", 1, 1, 1, 1)};
    std::array<Tensor<double, 2>, 3> chi_jk = {
        Tensor<double, 2>("chi_jk_0", 1, 1), Tensor<double, 2>("chi_jk_1", 1, 1), Tensor<double, 2>("chi_jk_2", 1, 1)};
    Tensor<double, 3> R_ijk{"R_ijk", 1, 1, 1};

    Tensor<double, 1> density_q{"density_q", 1};
    explicit TripletMainGraph(bool shared, bool source_rho) {
        constexpr std::array<const char*, 6> W_target_labels = {"abc", "acb", "bac", "cab", "bca", "cba"};
        constexpr std::array<const char*, 3> V_flush_specs = {"abc <- abc", "abc <- bac", "abc <- cba"};
        constexpr std::array<std::tuple<int, int, int>, 6> long_perms_idx = {
            std::make_tuple(0, 1, 2), std::make_tuple(0, 2, 1), std::make_tuple(1, 0, 2),
            std::make_tuple(1, 2, 0), std::make_tuple(2, 0, 1), std::make_tuple(2, 1, 0)};
        constexpr std::array<std::tuple<int, int, int>, 3> short_perms_idx = {
            std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};
        constexpr std::array<size_t, 3> lp_same_idx = {0, 2, 5};
        constexpr std::array<size_t, 3> lp_swap_idx = {1, 3, 4};
        // Pair lookup table: pair_slot[a][b] -> index in T_pair = {ij(0), ik(1), ji(2), ki(3), jk(4), kj(5)}
        // Note: a == b never occurs for off-diagonal (i_idx, j_idx) or (j_idx, k_idx) of a permutation.
        constexpr std::array<std::array<int, 3>, 3> pair_slot = {{{-1, 0, 1}, {2, -1, 4}, {3, 5, -1}}};

        // Deferred scratch intermediates (automatically resized by bind() and freed by FreeInsertion).
        std::array<Tensor<double, 2>*, 3> q_io_t1, q_iv_t1;
        std::array<Tensor<double, 1>*, 3> F_li_t1;
        for (int idx = 0; idx < 3; ++idx) {
            q_io_t1[idx] = &graph.scratch<double, 2>("q_io_t1_" + std::to_string(idx), 1, 1);
            q_iv_t1[idx] = &graph.scratch<double, 2>("q_iv_t1_" + std::to_string(idx), 1, 1);
            F_li_t1[idx] = &graph.scratch<double, 1>("F_li_t1_" + std::to_string(idx), 1);
        }
        auto& q_vv_t1 = graph.scratch<double, 3>("q_vv_t1", 1, 1, 1);
        auto& gamma_Q = shared ? density_q : graph.scratch<double, 1>("gamma_Q", 1);
        auto& F_li_K_temp = graph.scratch<double, 2>("F_li_K_temp", 1, 1);
        auto& F_ld_t1 = graph.scratch<double, 2>("F_ld_t1", 1, 1);
        auto& F_ld_K_temp = graph.scratch<double, 3>("F_ld_K_temp", 1, 1, 1);
        auto& F_ad_t1 = graph.scratch<double, 2>("F_ad_t1", 1, 1);
        auto& F_ad_K_temp = graph.scratch<double, 3>("F_ad_K_temp", 1, 1, 1);
        auto& K_ldme = graph.scratch<double, 4>("K_ldme", 1, 1, 1, 1);
        auto& K_lmde = graph.scratch<double, 4>("K_lmde", 1, 1, 1, 1);
        auto& K_mled = graph.scratch<double, 4>("K_mled", 1, 1, 1, 1);
        auto& q_c_sum = graph.scratch<double, 2>("q_c_sum", 1, 1);
        auto& K_limd = graph.scratch<double, 3>("K_limd", 1, 1, 1);
        auto& K_dble = graph.scratch<double, 4>("K_dble", 1, 1, 1, 1);
        auto& q_ld_int = graph.scratch<double, 3>("q_ld_int", 1, 1, 1);
        auto& chi_ad = graph.scratch<double, 2>("chi_ad", 1, 1);
        auto& chi_jk_temp = graph.scratch<double, 3>("chi_jk_temp", 1, 1, 1);
        auto& chi_dbec = graph.scratch<double, 4>("chi_dbec", 1, 1, 1, 1);
        auto& T_short = graph.scratch<double, 3>("T_short", 1, 1, 1);
        auto& X_alm = graph.scratch<double, 3>("X_alm", 1, 1, 1);
        auto& T_bac_l = graph.scratch<double, 4>("T_bac_l", 1, 1, 1, 1);
        auto& T_cba_l = graph.scratch<double, 4>("T_cba_l", 1, 1, 1, 1);
        auto& Z_proj_l = graph.scratch<double, 4>("Z_proj_l", 1, 1, 1, 1);
        auto& W_ring_tmp = graph.scratch<double, 3>("W_ring_tmp", 1, 1, 1);

        std::array<Tensor<double, 3>*, 3> rho_dbck_list, rho_dbck_T, K_mdl_list, chi_lida_list, chi_lida_eff_list, chi_ldai_list, Vperm_list;
        std::array<Tensor<double, 2>*, 3> q_c_U;
        std::array<Tensor<double, 1>*, 3> chi_li_list;
        for (int idx = 0; idx < 3; ++idx) {
            const std::string s = std::to_string(idx);
            rho_dbck_list[idx] = &graph.scratch<double, 3>("rho_dbck_" + s, 1, 1, 1);
            rho_dbck_T[idx] = &graph.scratch<double, 3>("rho_dbck_T_" + s, 1, 1, 1);
            q_c_U[idx] = &graph.scratch<double, 2>("q_c_U_" + s, 1, 1);
            K_mdl_list[idx] = &graph.scratch<double, 3>("K_mdl_" + s, 1, 1, 1);
            chi_li_list[idx] = &graph.scratch<double, 1>("chi_li_" + s, 1);
            chi_lida_list[idx] = &graph.scratch<double, 3>("chi_lida_" + s, 1, 1, 1);
            chi_lida_eff_list[idx] = &graph.scratch<double, 3>("chi_lida_eff_" + s, 1, 1, 1);
            chi_ldai_list[idx] = &graph.scratch<double, 3>("chi_ldai_" + s, 1, 1, 1);
            Vperm_list[idx] = &graph.scratch<double, 3>("Vperm_" + s, 1, 1, 1);
        }
        std::array<Tensor<double, 2>*, 6> rho_ljck_list;
        for (size_t idx = 0; idx < 6; ++idx) {
            rho_ljck_list[idx] = &graph.scratch<double, 2>("rho_ljck_" + std::to_string(idx), 1, 1);
        }

        {
            cg::CaptureGuard const guard(graph);

            // => DF T1-dressing (Eqs. (20)-(26), Alg. S1), dressed Fock (Eqs. (27)-(31), Alg. S2),
            //    and K_ldme / K_lmde / K_mled <= //
            // Algebraic factorization reusing the dressed occupied integral q_io_t1:
            //   \bar{q}_{il}^Q = q_{il}^Q + sum_b q_{lb}^Q t_i^b
            //   \bar{q}_{ia}^Q = q_{ia}^Q - sum_l q_{il}^Q t_l^a + sum_b q_{ab}^Q t_i^b - sum_{lb} q_{lb}^Q t_i^b t_l^a
            //                  = q_{ia}^Q - sum_l \bar{q}_{il}^Q t_l^a + sum_b q_{ab}^Q t_i^b
            // Bare q_io[idx] is retained separately for F_li_t1 below.
            for (int idx = 0; idx < 3; ++idx) {
                cg::axpby(1.0, q_io[idx], 0.0, q_io_t1[idx]);
                cg::einsum("Ql <- Qlb ; b", 1.0, q_io_t1[idx], 1.0, q_ov, T_i[idx]);
                cg::axpby(1.0, q_iv[idx], 0.0, q_iv_t1[idx]);
                cg::einsum("Qa <- Ql ; la", 1.0, q_iv_t1[idx], -1.0, *q_io_t1[idx], T_n);
                cg::einsum("Qa <- Qab ; b", 1.0, q_iv_t1[idx], 1.0, q_vv, T_i[idx]);
            }
            cg::axpby(1.0, q_vv, 0.0, &q_vv_t1);
            cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov, T_n);

            if (!shared) cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_n);

            // F_ld
            cg::axpby(1.0, F_ld, 0.0, &F_ld_t1);
            cg::einsum("ld <- Qld ; Q", 1.0, &F_ld_t1, shared ? 1.0 : 2.0, q_ov, gamma_Q);
            cg::einsum("Qlm <- Qle ; me", 0.0, &F_ld_K_temp, 1.0, q_ov, T_n);
            cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld_t1, -1.0, F_ld_K_temp, q_ov);

            // F_li, F_lj, F_lk
            for (int idx = 0; idx < 3; ++idx) {
                cg::axpby(1.0, F_li[idx], 0.0, F_li_t1[idx]);
                cg::einsum("l <- Ql ; Q", 1.0, F_li_t1[idx], shared ? 1.0 : 2.0, q_io[idx], gamma_Q);
                cg::einsum("Qa <- Ql ; la", 0.0, &F_li_K_temp, 1.0, q_io[idx], T_n);
                cg::einsum("l <- Qla ; Qa", 1.0, F_li_t1[idx], -1.0, q_ov, F_li_K_temp);
                cg::einsum("l <- ld ; d", 1.0, F_li_t1[idx], 1.0, F_ld_t1, T_i[idx]);
            }

            // F_ad
            cg::axpby(1.0, F_ad, 0.0, &F_ad_t1);
            cg::einsum("ad <- Qad ; Q", 1.0, &F_ad_t1, shared ? 1.0 : 2.0, q_vv, gamma_Q);
            cg::einsum("Qam <- Qae ; me", 0.0, &F_ad_K_temp, 1.0, q_vv, T_n);
            cg::einsum("ad <- Qam ; Qmd", 1.0, &F_ad_t1, -1.0, F_ad_K_temp, q_ov);
            cg::einsum("ad <- la ; ld", 1.0, &F_ad_t1, -1.0, T_n, F_ld_t1);

            // Four-index (ld|me) DF integral tensor and its (l,m,d,e) / (m,l,e,d) layouts.
            cg::einsum("ldme <- Qld ; Qme", 0.0, &K_ldme, 1.0, q_ov, q_ov);
            cg::permute("lmde <- ldme", 0.0, &K_lmde, 1.0, K_ldme);
            cg::permute("mled <- lemd", 0.0, &K_mled, 1.0, K_ldme);

            // => rho_i/rho_j/rho_k(d,b,c): manuscript Eq. (101), canonical Eqs. (41)-(42),
            //    SI Eq. (S5) and Algorithm S3 <= //
            // Algebraic reorganization of Eq. (101) / SI Alg. S3 exchange-like term:
            //   K_dble(d,b,l,e) = sum_Q B_ov(Q,l,d) B_vv(Q,e,b), shared across idx=0,1,2,
            // collapses the nlmo-loop into one 4D contraction + 6 contiguous DGEMMs (~3.7x fewer FLOPs
            // and 17x fewer graph nodes while FreeInsertion releases K_dble right after rho_dbck).
            cg::einsum("dble <- Qld ; Qeb", 0.0, &K_dble, 1.0, q_ov, q_vv_t1);
            for (int idx = 0; idx < 3; ++idx) {
                cg::einsum("Qc <- Qle ; lec", 0.0, q_c_U[idx], 1.0, q_ov, U_mi[idx]);
                cg::axpby(1.0, *q_iv_t1[idx], 0.0, &q_c_sum);
                cg::axpy(1.0, *q_c_U[idx], &q_c_sum);
                cg::einsum("dbc <- Qdb ; Qc", 0.0, rho_dbck_list[idx], 1.0, q_vv_t1, q_c_sum);
                cg::einsum("dbc <- ld ; lbc", 1.0, rho_dbck_list[idx], -1.0, F_ld_t1, T_mi[idx]);
                cg::einsum("lmd <- Ql ; Qmd", 0.0, &K_limd, 1.0, *q_io_t1[idx], q_ov);
                cg::einsum("dbc <- lmd ; mlbc", 1.0, rho_dbck_list[idx], 1.0, K_limd, T_lm);
                cg::einsum("dbc <- dble ; lec", 1.0, rho_dbck_list[idx], -1.0, K_dble, T_mi[idx]);
                cg::einsum("dbc <- dble ; lce", 0.0, rho_dbck_T[idx],    -1.0, K_dble, T_mi[idx]);
                cg::permute("dbc <- dcb", 1.0, rho_dbck_list[idx], 1.0, *rho_dbck_T[idx]);
                cg::axpy(1.0, rho_cont[idx], rho_dbck_list[idx]);
            }

            // => rho_jk(l,c): manuscript Eq. (102), canonical Eqs. (39)-(40),
            //    SI Eq. (S6) and Algorithm S4 <= //
            for (int p = 0; p < 3; ++p) {
                cg::einsum("mdl <- Qmd ; Ql", 0.0, K_mdl_list[p], 1.0, q_ov, *q_io_t1[p]);
            }
            for (size_t idx = 0; idx < 6; ++idx) {
                const auto& [i_idx, j_idx, k_idx] = long_perms_idx[idx];
                const auto& T_jk = T_pair[pair_slot[j_idx][k_idx]];
                cg::einsum("lc <- Ql ; Qc", 0.0, rho_ljck_list[idx], 1.0, *q_io_t1[j_idx], *q_iv_t1[k_idx]);
                cg::einsum("lc <- mdl ; mdc", 1.0, rho_ljck_list[idx],  1.0, *K_mdl_list[j_idx], U_mi[k_idx]);
                cg::einsum("lc <- ldm ; mdc", 1.0, rho_ljck_list[idx], -1.0, *K_mdl_list[j_idx], T_mi[k_idx]);
                cg::einsum("lc <- ldm ; mdc", 1.0, rho_ljck_list[idx], -1.0, *K_mdl_list[k_idx], T_im[j_idx]);
                cg::einsum("Qld <- Qle ; ed", 0.0, &q_ld_int, 1.0, q_ov, T_jk);
                cg::einsum("lc <- Qld ; Qdc", 1.0, rho_ljck_list[idx], 1.0, q_ld_int, q_vv_t1);
            }

            // => chi_i(l) (Eq. 106), chi(a,d) (Eq. 104), chi_jk(l,m) (Eq. 109) <= //
            for (int idx = 0; idx < 3; ++idx) {
                cg::axpby(1.0, *F_li_t1[idx], 0.0, chi_li_list[idx]);
                cg::einsum("l <- Qld ; Qd", 1.0, chi_li_list[idx], 1.0, q_ov, *q_c_U[idx]);
            }

            cg::axpby(1.0, F_ad_t1, 0.0, &chi_ad);
            cg::einsum("ad <- mlea ; meld", 1.0, &chi_ad, -2.0, T_lm, K_ldme);
            cg::einsum("ad <- mlae ; meld", 1.0, &chi_ad,  1.0, T_lm, K_ldme);

            for (size_t idx = 0; idx < 3; ++idx) {
                const auto& [i_idx, j_idx, k_idx] = short_perms_idx[idx];
                const auto& T_jk = T_pair[pair_slot[j_idx][k_idx]];
                cg::einsum("lm <- Ql ; Qm", 0.0, &chi_jk[idx], 1.0, *q_io_t1[j_idx], *q_io_t1[k_idx]);
                cg::einsum("Qle <- Qld ; de", 0.0, &chi_jk_temp, 1.0, q_ov, T_jk);
                cg::einsum("lm <- Qle ; Qme", 1.0, &chi_jk[idx], 1.0, chi_jk_temp, q_ov);
            }

            // => chi(d,e,b,c) (db|ec) part: manuscript Eq. (105), canonical Eq. (48).
            //    The O(nlmo^2 nv^4) (ld|me) T_{lm}^{bc} term of Eq. (105) is factorized directly
            //    against T_ijk below in V_Tijk as O(nlmo^2 nv^3) (~7.5x fewer FLOPs). <= //
            cg::einsum("debc <- Qdb ; Qec", 0.0, &chi_dbec, 1.0, q_vv_t1, q_vv_t1);

            // => chi_i(l,d,a) (Eq. 107) and tilde-chi_i(l,d,a) (Eq. 108) <= //
            // Also form chi_lida_eff(l,d,a) = chi_lida(l,d,a) + chi_li(l) * delta_{da} so the
            // -chi_li(l)*T_{ljk} diagonal term of Eq. (103) is fused into the first ring contraction.
            for (int idx = 0; idx < 3; ++idx) {
                cg::einsum("lda <- Ql ; Qda", 0.0, chi_lida_list[idx], 1.0, *q_io_t1[idx], q_vv_t1);
                cg::einsum("lda <- mdle ; mea", 1.0, chi_lida_list[idx], -1.0, K_ldme, T_im[idx]);

                cg::axpby(1.0, *chi_lida_list[idx], 0.0, chi_lida_eff_list[idx]);
                cg::einsum("lda <- l ; da", 1.0, chi_lida_eff_list[idx], 1.0, *chi_li_list[idx], I_nv);

                cg::einsum("lda <- Qld ; Qa", 0.0, chi_ldai_list[idx], 1.0, q_ov, *q_iv_t1[idx]);
                cg::einsum("lda <- lemd ; mea", 1.0, chi_ldai_list[idx], -1.0, K_ldme, T_mi[idx]);
                cg::einsum("lda <- ldme ; mea", 1.0, chi_ldai_list[idx],  1.0, K_ldme, U_mi[idx]);
            }

            // => Short-permutation V_Tijk (Eq. 103) + fused rho_ljck T3 (Eq. 102) & V_Tljk (Eq. 103) <= //
            // Stacking pre-projected neighbor tensors T_proj_l[idx](l,a,b,c) collapses all nlmo
            // contractions into contiguous 4D BLAS DGEMMs (fixed topology for symbolic bind()).
            // Note Z_swap(l,e,d,c) == Z_proj(l,e,c,d) identically for both pj != pk and pj == pk.
            for (size_t idx = 0; idx < 3; ++idx) {
                const auto& [i_idx, j_idx, k_idx] = short_perms_idx[idx];
                const size_t lp_same = lp_same_idx[idx];
                const size_t lp_swap = lp_swap_idx[idx];

                const Tensor<double, 3>* T_src = &T_ijk;
                if (idx != 0) {
                    cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), 0.0, &T_short, 1.0, T_ijk);
                    T_src = &T_short;
                }
                // Particle-Fock, (db|ec) ladder, and factorized (ld|me)*T_lm ladder (Eqs. 103, 105).
                cg::einsum("abc <- ad ; dbc", 0.0, Vperm_list[idx], 1.0, chi_ad, *T_src);
                cg::einsum("abc <- ade ; debc", 1.0, Vperm_list[idx], 1.0, *T_src, chi_dbec);
                cg::einsum("alm <- ade ; lmde", 0.0, &X_alm, 1.0, *T_src, K_lmde);
                cg::einsum("abc <- alm ; lmbc", 1.0, Vperm_list[idx], 1.0, X_alm, T_lm);

                // Fused rho_ljck T3 (Eq. 102) + V_Tljk (Eq. 103) across all l_ijk in one 4D pass.
                // Form T_bac(l,d,a,c) = T(l,a,d,c) and T_cba(l,d,b,a) = T(l,a,b,d) once and reuse them
                // for BOTH Z_proj_l = 2*T - T_bac - T_cba AND the two chi_lida ring contractions so all
                // four V_Tljk contractions dispatch to zero-transpose contiguous MKL DGEMMs over (l,d).
                cg::permute("ldac <- ladc", 0.0, &T_bac_l, 1.0, T_proj_l[idx]);
                cg::permute("ldba <- labd", 0.0, &T_cba_l, 1.0, T_proj_l[idx]);
                cg::axpby(2.0, T_proj_l[idx], 0.0, &Z_proj_l);
                cg::axpy(-1.0, T_bac_l, &Z_proj_l);
                cg::axpy(-1.0, T_cba_l, &Z_proj_l);

                if (!source_rho) cg::einsum("mc <- mled ; ledc", 1.0, rho_ljck_list[lp_same], 1.0, K_mled, Z_proj_l);
                if (!source_rho) cg::einsum("mc <- mled ; lecd", 1.0, rho_ljck_list[lp_swap], 1.0, K_mled, Z_proj_l);

                cg::einsum("abc <- lda ; ldbc", 1.0, Vperm_list[idx], -1.0, *chi_lida_eff_list[i_idx], T_proj_l[idx]);
                cg::einsum("bac <- ldb ; ldac", 0.0, &W_ring_tmp,     -1.0, *chi_lida_list[i_idx], T_bac_l);
                cg::permute("abc <- bac", 1.0, Vperm_list[idx], 1.0, W_ring_tmp);
                cg::einsum("cba <- ldc ; ldba", 0.0, &W_ring_tmp,     -1.0, *chi_lida_list[i_idx], T_cba_l);
                cg::permute("abc <- cba", 1.0, Vperm_list[idx], 1.0, W_ring_tmp);
                cg::einsum("abc <- lda ; ldbc", 1.0, Vperm_list[idx],  1.0, *chi_ldai_list[i_idx], Z_proj_l);
            }

            // => Long-permutation W contribution (Eq. 100) and V flush (Eq. 103) into R_ijk <= //
            for (size_t idx = 0; idx < 6; ++idx) {
                const auto& [i_idx, j_idx, k_idx] = long_perms_idx[idx];
                const char* w_lbl = W_target_labels[idx];
                const auto& T_ij_v = T_pair[pair_slot[i_idx][j_idx]];
                cg::einsum(cg::EinsumFormatString(std::string(w_lbl) + " <- ad ; dbc"),
                           (idx == 0) ? 0.0 : 1.0, &R_ijk, 1.0, T_ij_v, *rho_dbck_list[k_idx]);
                cg::einsum(cg::EinsumFormatString(std::string(w_lbl) + " <- lab ; lc"),
                           1.0, &R_ijk, -1.0, T_im[i_idx], *rho_ljck_list[idx]);
            }
            cg::axpy(1.0, *Vperm_list[0], &R_ijk);
            cg::permute("abc <- bac", 1.0, &R_ijk, 1.0, *Vperm_list[1]);
            cg::permute("abc <- cba", 1.0, &R_ijk, 1.0, *Vperm_list[2]);
        }

        // Annotate symbolic extents ("naux", "nlmo", "ntno") on every interface slot.
        if (shared) graph.annotate_dims(density_q, {"naux"});
        graph.annotate_dims(q_ov, {"naux", "nlmo", "ntno"});
        graph.annotate_dims(q_vv, {"naux", "ntno", "ntno"});
        graph.annotate_dims(T_n, {"nlmo", "ntno"});
        graph.annotate_dims(F_ld, {"nlmo", "ntno"});
        graph.annotate_dims(F_ad, {"ntno", "ntno"});
        graph.annotate_dims(I_nv, {"ntno", "ntno"});
        graph.annotate_dims(T_lm, {"nlmo", "nlmo", "ntno", "ntno"});
        graph.annotate_dims(T_ijk, {"ntno", "ntno", "ntno"});
        graph.annotate_dims(R_ijk, {"ntno", "ntno", "ntno"});
        for (int idx = 0; idx < 3; ++idx) {
            graph.annotate_dims(q_io[idx], {"naux", "nlmo"});
            graph.annotate_dims(q_iv[idx], {"naux", "ntno"});
            graph.annotate_dims(T_i[idx], {"ntno"});
            graph.annotate_dims(F_li[idx], {"nlmo"});
            graph.annotate_dims(T_mi[idx], {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(U_mi[idx], {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(T_im[idx], {"nlmo", "ntno", "ntno"});
            graph.annotate_dims(rho_cont[idx], {"ntno", "ntno", "ntno"});
            graph.annotate_dims(T_proj_l[idx], {"nlmo", "ntno", "ntno", "ntno"});
            graph.annotate_dims(chi_jk[idx], {"nlmo", "nlmo"});
        }
        for (int idx = 0; idx < 6; ++idx) {
            graph.annotate_dims(T_pair[idx], {"ntno", "ntno"});
        }

        // Optimize ONCE per thread (PermuteFusion, ScaleAbsorption, Materialization, FreeInsertion).
        graph.apply<cg::passes::ScaleAbsorption>();
        graph.apply<cg::passes::PermuteFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }
};
}  // namespace

Tensor<double, 3> DLPNOCCSD::matmul_3d_einsums(const Tensor<double, 3>& A, const Tensor<double, 2>& X,
                                               int dim_old, int dim_new) {
    return matmul_3d_permuted(A, X, dim_old, dim_new, 0, 1, 2);
}

Tensor<double, 3> DLPNOCCSD::matmul_3d_permuted(const Tensor<double, 3>& A, const Tensor<double, 2>& X,
                                                int dim_old, int dim_new, int i, int j, int k) {
    // Transform A'[a,b,c] = A[I,J,K] X[a,I] X[b,J] X[c,K] via cyclic left-shifts so every
    // contraction dispatches to a single contiguous BLAS DGEMM (X * T^T), then apply P_(i,j,k).
    const char* src = triples_perm_order(i, j, k);

    Tensor<double, 3> output("rank3_transform_result", dim_new, dim_new, dim_new);
    if (dim_new == 0 || dim_old == 0) {
        output.zero();
        return output;
    }
    project_3d_tno_permuted_into(A, X, dim_old, dim_new, src, output);
    return output;
}

void DLPNOCCSD_T::triples_sparsity() {
    timer_on("Triples Sparsity");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int MAX_WEAK_PAIRS = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");

    weak_triplets_.clear();
    for (int ij = 0; ij < n_lmo_pairs; ij++) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        for (const int k : lmopair_to_lmos_[ij]) {
            if (i > k || j > k) continue;
            if (i == j && j == k) continue;
            const int weak = triplet_weak_pairs(i, j, k);
            if (weak > MAX_WEAK_PAIRS) continue;

            const int ijk = ijk_to_i_j_k_.size();
            ijk_to_i_j_k_.emplace_back(i, j, k);
            weak_triplets_.push_back(weak != 0);
            if (!triplet_source(ijk)) continue;
            i_j_k_to_ijk_[triplet_key(i, j, k, naocc)] = ijk;
            i_j_k_to_ijk_[triplet_key(i, k, j, naocc)] = ijk;
            i_j_k_to_ijk_[triplet_key(j, i, k, naocc)] = ijk;
            i_j_k_to_ijk_[triplet_key(j, k, i, naocc)] = ijk;
            i_j_k_to_ijk_[triplet_key(k, i, j, naocc)] = ijk;
            i_j_k_to_ijk_[triplet_key(k, j, i, naocc)] = ijk;
        }
    }
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t frozen = std::count(weak_triplets_.begin(), weak_triplets_.end(), 1);
    outfile->Printf("    Triplet domains: %zu active, %zu frozen\n", weak_triplets_.size() - frozen, frozen);
    set_scalar_variable("DLPNO FROZEN TRIPLETS", frozen);
    const auto final_domains = lmo_domains(T_CUT_MKN_, T_CUT_DO_);
    const auto preliminary = frozen ? lmo_domains(T_CUT_MKN_PRE_, T_CUT_DO_PRE_) : std::pair<SparseMap, SparseMap>{};

    lmotriplet_to_ribfs_.resize(n_lmo_triplets);
    lmotriplet_to_lmos_.resize(n_lmo_triplets);
    lmotriplet_to_paos_.resize(n_lmo_triplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        const auto& [lmo_to_ribfs, lmo_to_paos] = weak_triplets_[ijk] ? preliminary : final_domains;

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

    // Kevin Kong, DLPNO points to discuss II, Sec. 3. Classify each active
    // triplet by its own |E(T0)|, independently of spectator fragments.
    const double threshold = options_.get_double("T_CUT_TRIPLES_STRONG");
    if (!std::isfinite(threshold) || threshold < 0.0) throw PSIEXCEPTION("Invalid T_CUT_TRIPLES_STRONG.");
    if (threshold == 0.0) std::sort(ijk_e_pairs.begin(), ijk_e_pairs.end(), compare_pair_energy);

    double e_curr = 0.0;
    const double leading_cutoff = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Leading);
    const double tail_cutoff = iterative_no_cutoff("T_CUT_TNO", EnergyClass::Tail);
    tno_cutoff_.assign(n_lmo_triplets, tail_cutoff);

    int leading_count = 0;
    for (const auto& [ijk, energy] : ijk_e_pairs) {
        if (weak_triplets_[ijk] || (threshold > 0.0 && std::abs(energy) <= threshold)) continue;
        tno_cutoff_[ijk] = leading_cutoff;
        e_curr += energy;
        ++leading_count;
        if (threshold == 0.0 && std::fabs(e_total) > 0.0 && std::fabs(e_curr / e_total) > 0.9) break;
    }

    outfile->Printf("    Triplets in leading energy class: %6d, Total Triplets: %6d, Ratio: %.4f\n\n", leading_count, n_lmo_triplets,
                            (double) leading_count / n_lmo_triplets);

    timer_off("Sort Triplets");
}

// Reuse the occupation spectrum already cached by build_tnos. A cache miss
// requires the ordinary accurate evaluation unless MIN_TNOS fixes the rank.
std::vector<uint8_t> DLPNOCCSD::reusable_tnos(const TensorOrbitalEigenpairs& cache,
                                              const std::vector<int>& ranks) const {
    const double tight = options_.get_double("T_CUT_TNO");
    const double full = options_.get_double("T_CUT_TNO_FULL");
    const int nsomo = nalpha_ - nbeta_;
    const int minimum = std::max(1, options_.get_int("MIN_TNOS") - nsomo);
    std::vector<uint8_t> reuse(ranks.size());
    for (size_t ijk = 0; ijk < ranks.size(); ++ijk) {
        if (weak_triplets_[ijk]) continue;
        if (tight == full || (full >= tight && ranks[ijk] - nsomo <= minimum)) {
            reuse[ijk] = 1;
        } else if (full > tight && cache[ijk].second) {
            const auto& occ = *cache[ijk].second;
            int n = 0;
            for (int a = 0; a < occ.dim(0); ++a)
                if (a < minimum || std::abs(occ(a)) >= full) ++n;
            reuse[ijk] = n + nsomo == ranks[ijk];
        }
    }
    return reuse;
}

// The external triplet density lives in the span of the three projected pair spaces.
Tensor<double, 2> DLPNOCCSD::tno_pair_density(int ij) {
    // D_ij = (Tt_ij T_ij^T + Tt_ij^T T_ij) / (1 + delta_ij)
    const int n = n_pno_[ij];
    Tensor<double, 2> D_ij("D_ij", n, n);
    const double factor = (ij_to_i_j_[ij].first == ij_to_i_j_[ij].second) ? 0.5 : 1.0;
    cg::gemm<false, true>(factor, Tt_iajb_[ij], T_iajb_[ij], 0.0, &D_ij);
    cg::gemm<true, false>(factor, Tt_iajb_[ij], T_iajb_[ij], 1.0, &D_ij);
    return D_ij;
}

// Keep the same PAO parent (including S_CUT) for both (T) and the Coulomb correction.
void DLPNOCCSD::build_tnos(const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k,
                           const SparseMap& lmotriplet_to_paos, const Tensor<double, 2>& F_pao, int nsomo, size_t words,
                           const std::vector<double>& tno_cutoff, TensorOrbitalEigenpairs* tno_cache,
                           std::vector<Tensor<double, 2>>& X_tno, std::vector<Tensor<double, 1>>& e_tno) {
    const int min_tnos = std::max(1, options_.get_int("MIN_TNOS") - nsomo);
    const int n_lmo_triplets = ijk_to_i_j_k.size();
    X_tno.clear();
    X_tno.resize(n_lmo_triplets);
    e_tno.clear();
    e_tno.resize(n_lmo_triplets);

    // The accurate and iterative passes differ only in the occupation cutoff.
    // Keep the leading natural orbitals before the rank-dependent Fock rotation.
    const bool save_tnos = tno_cache && tno_cache->empty();
    const size_t tno_words = save_tnos && n_lmo_triplets ? words / 2 / n_lmo_triplets : 0;
    if (save_tnos) {
        tno_cache->clear();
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
            for (size_t a = 0; a < tno_occ->dim(0); ++a)
                if (static_cast<int>(a) < min_tnos || std::abs((*tno_occ)(a)) >= t_cut_tno) ++ntno_ijk;
            X_tno[ijk] = tensor_subcols(*X_tno_ijk, ntno_ijk, "X_tno");
        }
        tno_cache->clear();
    }

    // Reuse frequently requested pair densities across triplets. Bound this
    // cache and build the remaining densities on demand.
    const int n_lmo_pairs = ij_to_i_j_.size();
    std::vector<size_t> pair_count(n_lmo_pairs, 0);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (X_tno[ijk].size() > 0) continue;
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
        const size_t pair_words = static_cast<size_t>(n_pno_[ij]) * n_pno_[ij];
        if (pair_words > cache_budget) continue;
        cached_pairs.push_back(ij);
        cache_budget -= pair_words;
    }
    std::vector<Tensor<double, 2>> D_pno(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int index = 0; index < static_cast<int>(cached_pairs.size()); ++index) {
        const int ij = cached_pairs[index];
        D_pno[ij] = tno_pair_density(ij);
    }

    // ==> Canonicalize PAOs of triplet ijk <== //
    const auto repeated = repeated_domains(lmotriplet_to_paos, words / 2, false);
    std::vector<SharedTensor2> canonical_pao(n_lmo_triplets);
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        bool needed = false;
        for (const int ijk : repeated[g]) if (X_tno[ijk].size() == 0) needed = true;
        if (!needed) continue;
        auto paos = lmotriplet_to_paos[repeated[g].front()];
        paos.resize(paos.size() - nsomo);
        auto X_pao = std::make_shared<const Tensor<double, 2>>(canonical_paos_tensor(paos, F_pao).first);
        for (const int ijk : repeated[g]) canonical_pao[ijk] = X_pao;
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (X_tno[ijk].size() > 0) continue;
        auto paos_ijk = lmotriplet_to_paos[ijk];
        paos_ijk.resize(paos_ijk.size() - nsomo);
        Tensor<double, 2> local_pao_ijk;
        if (!canonical_pao[ijk]) {
            local_pao_ijk = canonical_paos_tensor(paos_ijk, F_pao).first;
        }
        const Tensor<double, 2>& X_pao_ijk = canonical_pao[ijk] ? *canonical_pao[ijk] : local_pao_ijk;
        const auto [i, j, k] = ijk_to_i_j_k[ijk];
        const std::array<int, 3> ij_jk_ik = {i_j_to_ij_[i][j], i_j_to_ij_[j][k], i_j_to_ij_[i][k]};
        // ==> Canonical PAOs to Canonical TNOs <== //
        // S_{ij,ijk} = (X_pno^{ij})^T S_pao^{ij,ijk} X_pao^{ijk}
        // D_ijk = (1/3) sum_{pq = ij,jk,ik} S_{pq,ijk}^T D_pq S_{pq,ijk}
        TripletTensors S_pno_ijk, D_pq;
        int npno_sum = 0;
        for (int p = 0; p < 3; ++p) {
            const int pq = ij_jk_ik[p];
            D_pq[p] = (D_pno[pq].size() > 0) ? D_pno[pq] : tno_pair_density(pq);
            auto S_pao_pq_ijk = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pq], paos_ijk);
            S_pno_ijk[p] = tensor_overlap(X_pno_[pq], S_pao_pq_ijk, X_pao_ijk, "S_pno_ijk");
            npno_sum += static_cast<int>(S_pno_ijk[p].dim(0));
        }

        // [S_{pq,ijk}^T S_{jk,ijk}^T S_{ik,ijk}^T] = Q R
        // Diagonalize Q^T D_ijk Q when the projected PNO span is smaller.
        // The row-major stack is the column-major transpose required by LAPACK.
        const int npao_can_ijk = static_cast<int>(X_pao_ijk.dim(1));
        const double t_cut_tno = tno_cutoff[ijk];
        bool use_qr = false;
        Tensor<double, 2> Q_t;
        if (npno_sum >= min_tnos && npno_sum < npao_can_ijk && t_cut_tno > 0.0) {
            Q_t = Tensor<double, 2>("Q_t", npno_sum, npao_can_ijk);
            size_t row_off = 0;
            for (int p = 0; p < 3; ++p) {
                const size_t nr = S_pno_ijk[p].dim(0);
                ::memcpy(&Q_t(row_off, 0), S_pno_ijk[p].data(), nr * npao_can_ijk * sizeof(double));
                row_off += nr;
            }
            std::vector<double> tau(npno_sum), work(64 * npno_sum);
#if defined(_OPENMP) && defined(USING_LAPACK_MKL)
            // Kevin Kong: the TNO loop owns the team. Restore the worker's actual
            // MKL override (zero means inherit), including on QR fallback.
            const int previous_mkl_threads = mkl_set_num_threads_local(1);
#endif
            use_qr = !C_DGEQRF(npao_can_ijk, npno_sum, Q_t.data(), npao_can_ijk,
                               tau.data(), work.data(), work.size()) &&
                     !C_DORGQR(npao_can_ijk, npno_sum, npno_sum, Q_t.data(), npao_can_ijk,
                               tau.data(), work.data(), work.size());
#if defined(_OPENMP) && defined(USING_LAPACK_MKL)
            mkl_set_num_threads_local(previous_mkl_threads);
#endif
        }

        for (;;) {
            const int nvir_ijk = use_qr ? npno_sum : npao_can_ijk;
            Tensor<double, 2> D_ijk("D_ijk", nvir_ijk, nvir_ijk);
            for (int p = 0; p < 3; ++p) {
                const size_t np = S_pno_ijk[p].dim(0);
                const double beta = (p == 0) ? 0.0 : 1.0;
                if (use_qr) {
                    Tensor<double, 2> S_pq("S_pq", np, nvir_ijk);
                    Tensor<double, 2> DS("DS", np, nvir_ijk);
                    cg::gemm<false, true>(1.0, S_pno_ijk[p], Q_t, 0.0, &S_pq);
                    cg::gemm<false, false>(1.0, D_pq[p], S_pq, 0.0, &DS);
                    cg::gemm<true, false>(1.0 / 3.0, S_pq, DS, beta, &D_ijk);
                } else {
                    Tensor<double, 2> DS("DS", np, nvir_ijk);
                    cg::gemm<false, false>(1.0, D_pq[p], S_pno_ijk[p], 0.0, &DS);
                    cg::gemm<true, false>(1.0 / 3.0, S_pno_ijk[p], DS, beta, &D_ijk);
                }
            }
            Tensor<double, 1> tno_occ;
            auto U_tno = tensor_syev_descending(D_ijk, tno_occ);
            int ntno_ijk = 0;
            const double occ_tol =
                64 * npao_can_ijk * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(tno_occ(0)));
            bool rank_resolved = t_cut_tno > occ_tol && tno_occ(nvir_ijk - 1) >= -occ_tol;
            for (int a = 0; a < nvir_ijk; ++a) {
                if (a < min_tnos || std::abs(tno_occ(a)) >= t_cut_tno) ++ntno_ijk;
                if (std::abs(tno_occ(a) - t_cut_tno) <= occ_tol) rank_resolved = false;
            }
            // A forced null-space vector or an unresolved boundary needs the full parent.
            const double next_occ = ntno_ijk < nvir_ijk ? tno_occ(ntno_ijk) : 0.0;
            if (use_qr && (!rank_resolved || tno_occ(ntno_ijk - 1) - next_occ <= occ_tol)) {
                use_qr = false;
                continue;
            }
            U_tno = tensor_subcols(U_tno, ntno_ijk, "U_tno");
            if (use_qr) U_tno = tensor_gemm<true, false>(Q_t, U_tno, "U_tno");
            auto X_tno_ijk = tensor_gemm<false, false>(X_pao_ijk, U_tno, "X_tno");
            if (save_tnos && paos_ijk.size() * ntno_ijk + nvir_ijk <= tno_words) {
                (*tno_cache)[ijk] = {std::make_shared<const Tensor<double, 2>>(X_tno_ijk),
                                     std::make_shared<const Tensor<double, 1>>(std::move(tno_occ))};
            }
            X_tno[ijk] = std::move(X_tno_ijk);
            break;
        }
    }
    // Diagonalize the Fock matrix at the selected rank, also for cached triplets.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        auto paos_ijk = lmotriplet_to_paos[ijk];
        paos_ijk.resize(paos_ijk.size() - nsomo);
        auto [tno_canon, e_tno_ijk] =
            canonicalizer_tensor(X_tno[ijk], subtensor_rows_and_cols(F_pao, paos_ijk, paos_ijk));
        X_tno[ijk] = tensor_gemm<false, false>(X_tno[ijk], tno_canon, "X_tno");
        e_tno[ijk] = std::move(e_tno_ijk);
    }
}

void DLPNOCCSD_T::tno_transform(double t_cut_tno, bool use_tuple_cutoffs, TensorOrbitalEigenpairs* tno_cache) {
    // Computes TNOs from converged LCCSD densities of triplets ij, jk, and ik

    timer_on("TNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    if (use_tuple_cutoffs && static_cast<int>(tno_cutoff_.size()) != n_lmo_triplets) {
        throw PSIEXCEPTION("Triplet-specific TNO cutoffs were not initialized before the iterative (T) transform.");
    }

    std::vector<double> cutoffs = use_tuple_cutoffs ? tno_cutoff_ : std::vector<double>(n_lmo_triplets, t_cut_tno);
    const double preliminary = options_.get_double("T_CUT_TNO_PRE");
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk)
        if (weak_triplets_[ijk]) cutoffs[ijk] = preliminary;
    build_tnos(ijk_to_i_j_k_, lmotriplet_to_paos_, F_pao_, 0, memory_ / (20 * sizeof(double)),
               cutoffs, tno_cache, X_tno_, e_tno_);
    n_tno_.resize(n_lmo_triplets);

    if (n_lmo_triplets == 0) {
        outfile->Printf("    Number of (Unique) Local MO triplets: 0\n\n");
        timer_off("TNO transform");
        return;
    }

    int tno_count_total = 0, tno_count_min = static_cast<int>(C_pao_.dim(1)), tno_count_max = 0;
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        n_tno_[ijk] = static_cast<int>(X_tno_[ijk].dim(1));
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

    const size_t workers = std::min(n_lmo_triplets, Process::environment.get_n_threads());
    size_t tno_total_memory = 0, moment_memory = 0, tno_basis_memory = 0, max_cube = 0;
    std::vector<size_t> workspace(n_lmo_triplets);
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t v = n_tno_[ijk], o = lmotriplet_to_lmos_[ijk].size();
        const size_t p = lmotriplet_to_paos_[ijk].size(), q = lmotriplet_to_ribfs_[ijk].size();
        const size_t vv = checked_mul_size(v, v), cube = checked_mul_size(vv, v);
        max_cube = std::max(max_cube, cube);
        tno_total_memory = checked_add_size(tno_total_memory, cube);
        moment_memory = checked_add_size(moment_memory, RHFSpinSpace<3>::size(v));
        tno_basis_memory += X_tno_[ijk].size() + e_tno_[ijk].size();

        // Jiang Eq. 110. The three K_ivvv blocks survive the DF build.
        // Six W permutations, W, V and the initial T coexist. Lambda adds
        // six L permutations and two left moments. Q_vv is released earlier.
        const size_t df = q * (3 * p + 3 * o + 6 * v);
        const size_t integrals = q * vv + 2 * q * q + p * (p + v) + 3 * cube;
        const size_t moments = (lambda_requested_ ? 20 : 12) * cube + 6 * o * v +
                               ((lambda_requested_ ? 2 : 1) * (o + 6) + 3) * vv;
        workspace[ijk] = checked_add_size(df, std::max(integrals, moments));
    }
    // Distinct initialization tasks run concurrently. The Eq. 111 sweep
    // can read the same larger neighbor on several threads (two mixed-rank
    // projection buffers and a disk T), even when the targets are small.
    std::partial_sort(workspace.begin(), workspace.begin() + workers, workspace.end(), std::greater<size_t>());
    size_t worker_memory = 0;
    for (size_t w = 0; w < workers; ++w) worker_memory = checked_add_size(worker_memory, workspace[w]);

    // R, output, permutation, two mixed-rank buffers, disk W and two disk T cubes.
    worker_memory = std::max(worker_memory, checked_mul_size(8 * workers, max_cube));

    // Depending on which intermediates are written to disk, the RAM usage varies
    size_t W3_memory = tno_total_memory;
    size_t V3_memory = moment_memory;
    size_t L3_memory = lambda_requested_ ? moment_memory : 0;
    size_t T3_memory = tno_total_memory;

    // Write W and V intermediates to disk (this is more efficient than writing amplitudes)
    write_intermediates_ = options_.get_bool("WRITE_TRIPLES_INTERMEDIATES");
    if (write_intermediates_) W3_memory = 0.0, V3_memory = 0.0, L3_memory = 0.0;

    // Write T3 amplitudes to disk (this should only be turned on as a last resort)
    write_amplitudes_ = !is_post_ccsd_t() && options_.get_bool("WRITE_TRIPLES_AMPLITUDES");
    if (is_post_ccsd_t() && options_.get_bool("WRITE_TRIPLES_AMPLITUDES"))
        outfile->Printf("    Warning: CCSDT and higher require in-core T3. Ignoring WRITE_TRIPLES_AMPLITUDES.\n");
    if (write_amplitudes_) T3_memory = 0.0;

    size_t baseline = checked_add_size(df_memory() + qab_memory_, retained_pair_memory());
    if (is_post_ccsd_t()) baseline = std::max(baseline, ccsd_baseline_memory_doubles_);
    print_memory_line("TNO transforms and orbital energies", tno_basis_memory);
    print_memory_line("Triples worker workspace (upper estimate)", worker_memory);
    size_t total_memory = checked_add_size(baseline + tno_basis_memory + worker_memory,
                                           W3_memory + V3_memory + L3_memory + T3_memory);
    print_memory_line("Retained lower-rank state (including DF integrals)", baseline);


    outfile->Printf("    (q | i j) integrals    : %.3f [GiB]\n", qij_memory_ * DOUBLES_TO_GIB);
    outfile->Printf("    (q | i a) integrals    : %.3f [GiB]\n", qia_memory_ * DOUBLES_TO_GIB);
    outfile->Printf("    (q | a b) integrals    : %.3f [GiB]\n", qab_memory_ * DOUBLES_TO_GIB);
    outfile->Printf("    W_{ijk}^{abc}          : %.3f [GiB]\n", W3_memory * DOUBLES_TO_GIB);
    outfile->Printf("    V_{ijk}^{abc}          : %.3f [GiB]\n", V3_memory * DOUBLES_TO_GIB);
    outfile->Printf("    L_{ijk}^{abc}          : %.3f [GiB]\n", L3_memory * DOUBLES_TO_GIB);
    outfile->Printf("    T_{ijk}^{abc}          : %.3f [GiB]\n", T3_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Total Memory Required  : %.3f [GiB]\n", total_memory * DOUBLES_TO_GIB);
    outfile->Printf("    Total Memory Given     : %.3f [GiB]\n\n", memory_ * BYTES_TO_GIB);


    // Memory checks!!!
    bool memory_changed = false;

    if (toggle_memory_ && !write_intermediates_ && total_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf("  Total Required Memory is more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for W and V intermediates...\n");

        total_memory -= (W3_memory + V3_memory + L3_memory);
        W3_memory = 0.0, V3_memory = 0.0, L3_memory = 0.0;
        write_intermediates_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GiB]\n\n", total_memory * DOUBLES_TO_GIB);
    }

    if (toggle_memory_ && !is_post_ccsd_t() && !write_amplitudes_ && total_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for T3 amplitudes...\n");

        total_memory -= T3_memory;
        T3_memory = 0.0;
        write_amplitudes_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GiB]\n\n", total_memory * DOUBLES_TO_GIB);
    }

    if ((toggle_memory_ || is_post_ccsd_t()) && total_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        throw PSIEXCEPTION("   Too little memory given for DLPNO-(T) Algorithm!");
    }

    if (memory_changed) {
        outfile->Printf("\n  ==> (Updated) DLPNO-(T) Memory Requirements <== \n\n");
        outfile->Printf("    (q | i j) integrals    : %.3f [GiB]\n", qij_memory_ * DOUBLES_TO_GIB);
        outfile->Printf("    (q | i a) integrals    : %.3f [GiB]\n", qia_memory_ * DOUBLES_TO_GIB);
        outfile->Printf("    (q | a b) integrals    : %.3f [GiB]\n", qab_memory_ * DOUBLES_TO_GIB);
        outfile->Printf("    W_{ijk}^{abc}          : %.3f [GiB]\n", W3_memory * DOUBLES_TO_GIB);
        outfile->Printf("    V_{ijk}^{abc}          : %.3f [GiB]\n", V3_memory * DOUBLES_TO_GIB);
        outfile->Printf("    L_{ijk}^{abc}          : %.3f [GiB]\n", L3_memory * DOUBLES_TO_GIB);
        outfile->Printf("    T_{ijk}^{abc}          : %.3f [GiB]\n", T3_memory * DOUBLES_TO_GIB);
        outfile->Printf("    Total Memory Required  : %.3f [GiB]\n", total_memory * DOUBLES_TO_GIB);
        outfile->Printf("    Total Memory Given     : %.3f [GiB]\n\n", memory_ * BYTES_TO_GIB);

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
    full_metric_ = Tensor<double, 2>();
}

// (Q|bc) is symmetric even when the other leg (Q|ia) uses the larger PAO space.
// Keep one triangle through the auxiliary contraction, with no multiplicity factor.
Tensor<double, 2> DLPNOCCSD::tno_q_vv(const std::vector<int>& paos_ijk, const std::vector<int>& ribfs_ijk,
                                      const Tensor<double, 2>& X_tno_ijk) {
    const int npao_ijk = static_cast<int>(X_tno_ijk.dim(0));
    const int ntno_ijk = static_cast<int>(X_tno_ijk.dim(1));
    Tensor<double, 2> q_vv("q_vv", ribfs_ijk.size(), ntno_ijk * (ntno_ijk + 1) / 2);
    Tensor<double, 2> Q_uv("Q_uv", npao_ijk, npao_ijk);
    Tensor<double, 2> Q_half("Q_half", npao_ijk, ntno_ijk);
    Tensor<double, 2> Q_bc("Q_bc", ntno_ijk, ntno_ijk);
    for (size_t q_ijk = 0; q_ijk < ribfs_ijk.size(); ++q_ijk) {
        const int centerq = ribasis_->function_to_center(ribfs_ijk[q_ijk]);
        const auto& qab_q = qab_[ribfs_ijk[q_ijk]];
        gather_df_uv(Q_uv, qab_q, riatom_to_pao_pairs_dense_[centerq], riatom_to_paos_ext_dense_[centerq],
                     paos_ijk, paos_ijk);
        // (Q_{ijk} | a_{ijk} b_{ijk}) = sum_{uv} X_{ua}^{ijk} (Q_{ijk}|uv) X_{vb}^{ijk}
        // Leading cost: naux_{ijk} * npao_{ijk}^{2} * ntno_{ijk}
        cg::gemm<false, false>(1.0, Q_uv, X_tno_ijk, 0.0, &Q_half);
        cg::gemm<true, false>(1.0, X_tno_ijk, Q_half, 0.0, &Q_bc);
        for (int b = 0; b < ntno_ijk; ++b)
            std::copy_n(Q_bc.data() + b * ntno_ijk, b + 1, q_vv.data() + q_ijk * q_vv.dim(1) + b * (b + 1) / 2);
    }
    return q_vv;
}

// OV-only adaptation of the Kallay NAF construction for Jiang Eq. 110.
// Every (T0) integral has one of the three OV legs. With B = [B_i B_j B_k],
// X = J^{-1} B already available, diagonalize B^T X (at most 3 ntno).
// For retained modes V, R = X V lambda^{-1/2} gives R^T J R = I.
// All spin and Lambda channels use the same projected OO, OV and packed VV.
size_t DLPNOCCSD::compress_t0_naf(const std::array<Tensor<double, 2>*, 3>& ov,
                                    const std::array<Tensor<double, 2>*, 3>& solved,
                                    const std::array<Tensor<double, 2>*, 3>& oo,
                                    Tensor<double, 2>& vv, double cutoff) {
    const size_t q = vv.dim(0), v = ov[0]->dim(1), n = 3 * v;
    if (!n || n >= q || cutoff <= 0.0) return q;
    Tensor<double, 2> G("OV metric Gram", n, n);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            const auto K = tensor_gemm<true, false>(*ov[i], *solved[j]);
            for (size_t a = 0; a < v; ++a)
                for (size_t b = 0; b < v; ++b)
                    G.data()[(i*v+a)*n+j*v+b] = G.data()[(j*v+b)*n+i*v+a] = K.data()[a*v+b];
        }
    }
    Tensor<double, 1> w("OV weights", n);
    cg::syev(&G, &w);
    const size_t r = naf_rank(w, cutoff);
    if (w.data()[n-r] <= 1.e-10 * w.data()[n-1]) return q;
    Tensor<double, 2> R("metric OV projector", q, r);
    Tensor<double, 2> V("scaled OV modes", v, r);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t k = 0; k < r; ++k) {
            const double scale = 1.0 / std::sqrt(w.data()[n-r+k]);
            for (size_t a = 0; a < v; ++a)
                V.data()[a*r+k] = scale * G.data()[(i*v+a)*n+n-r+k];
        }
        cg::gemm<false, false>(1.0, *solved[i], V, i == 0 ? 0.0 : 1.0, &R);
    }
    for (size_t i = 0; i < 3; ++i) {
        *ov[i] = tensor_gemm<true, false>(R, *ov[i]);
        *solved[i] = *ov[i];
        *oo[i] = tensor_gemm<true, false>(R, *oo[i]);
    }
    vv = tensor_gemm<true, false>(R, vv);
    return r;
}

Tensor<double, 3> DLPNOCCSD::contract_vv(const Tensor<double, 2>& q_ov, const Tensor<double, 2>& q_vv, int ntno_ijk) {
    auto K_ovvv_packed = tensor_gemm<true, false>(q_ov, q_vv, "K_ovvv_packed");
    const size_t nrow = K_ovvv_packed.dim(0);
    Tensor<double, 3> K_ovvv("K_ovvv", nrow, ntno_ijk, ntno_ijk);
    for (size_t a = 0; a < nrow; ++a) {
        int bc = 0;
        for (int b = 0; b < ntno_ijk; ++b)
            for (int c = 0; c <= b; ++c)
                K_ovvv(a, b, c) = K_ovvv(a, c, b) = K_ovvv_packed(a, bc++);
    }
    return K_ovvv;
}

// Only the unexchanged (i alpha| leg of Jiang Eq. 109 needs the larger space.
// Rebuild the parent locally to avoid retaining an npao^2 matrix per triplet.
DLPNOCCSD::CoulombTNO DLPNOCCSD::prepare_coulomb_tno(
    const std::vector<int>& domain, const Tensor<double, 2>& X_tno, const Tensor<double, 2>& metric,
    const TripletTensors& q_pao, const TripletTensors& q_oo, const Tensor<double, 2>& q_vv, bool ro) {
    CoulombTNO coulomb;
    const int nsomo = ro ? nalpha_ - nbeta_ : 0;
    const std::vector<int> external_paos(domain.begin(), domain.end() - nsomo);
    if (external_paos.empty()) return coulomb;

    auto S_pao_ijk = subtensor_rows_and_cols(S_pao_, external_paos, external_paos);
    auto F_pao_ijk = subtensor_rows_and_cols(ro ? F_pao_a_ : F_pao_, external_paos, external_paos);
    if (ro) {
        auto F_pao_b_ijk = subtensor_rows_and_cols(F_pao_b_, external_paos, external_paos);
        cg::axpy(1.0, F_pao_b_ijk, &F_pao_ijk);
        cg::scale(0.5, &F_pao_ijk);
    }
    auto [X_pao_ijk, e_pao_ijk] = orthocanonicalizer_tensor(S_pao_ijk, F_pao_ijk);
    const int npao_can_ijk = static_cast<int>(X_pao_ijk.dim(1));
    if (npao_can_ijk + nsomo == static_cast<int>(X_tno.dim(1))) return coulomb;

    // The trailing beta SOMOs occur unchanged on both sides of the difference.
    // Keep them on the two spectator axes, omit them on the expanded axis.
    if (nsomo) {
        Tensor<double, 2> X_ext("X_pao_ext", X_pao_ijk.dim(0) + nsomo, npao_can_ijk);
        X_ext.zero();
        if (X_pao_ijk.size() > 0) {
            ::memcpy(X_ext.data(), X_pao_ijk.data(), X_pao_ijk.size() * sizeof(double));
        }
        X_pao_ijk = std::move(X_ext);
    }
    coulomb.S_pao_tno =
        tensor_overlap(X_pao_ijk, subtensor_rows_and_cols(S_pao_, domain, domain), X_tno, "S_pao_tno");
    for (int a = static_cast<int>(X_tno.dim(1)) - nsomo; a < static_cast<int>(X_tno.dim(1)); ++a) {
        for (int r = 0; r < npao_can_ijk; ++r) coulomb.S_pao_tno(r, a) = 0.0;
    }
    coulomb.X_pao = X_pao_ijk;
    coulomb.X_tno = X_tno;
    coulomb.q_vv = q_vv;
    coulomb.e_pao[0] = e_pao_ijk;
    if (ro) {
        for (int s = 0; s < 2; ++s) {
            auto F_pao_spin = subtensor_rows_and_cols(s ? F_pao_b_ : F_pao_a_, domain, domain);
            auto F_can_spin = tensor_overlap(X_pao_ijk, F_pao_spin, X_pao_ijk, "F_can_spin");
            coulomb.e_pao[s] = Tensor<double, 1>("e_pao_spin", npao_can_ijk);
            for (int a = 0; a < npao_can_ijk; ++a) coulomb.e_pao[s](a) = F_can_spin(a, a);
        }
    }

    // Put the entire inverse metric on the expanded leg. Solve all three at once.
    for (int p = 0; p < 3; ++p) {
        coulomb.q_oo[p] = q_oo[p];
        coulomb.q_ov_metric[p] = tensor_gemm<false, false>(q_pao[p], X_pao_ijk, "q_ov_metric");
    }
    std::string err;
    if (solve_metric_tensor(metric, {&coulomb.q_ov_metric[0], &coulomb.q_ov_metric[1], &coulomb.q_ov_metric[2]}, &err) != 0) {
        coulomb.error = "prepare_coulomb_tno metric solve failed: " + err;
        coulomb.X_pao = Tensor<double, 2>();
    }
    return coulomb;
}

// T2 and K are ordered ij, jk, ki. Each cyclic term has only one large virtual index.
std::pair<double, double> DLPNOCCSD::CoulombTNO::energy(
    double focc, const TripletVecs& T1, const TripletTensors& T2, const TripletTensors& K,
    const TripletTensors& Fov, const TripletVecs& eps, const std::array<int, 3>& spin,
    const std::array<int, 3>& nvir) const {
    const int npao_can = static_cast<int>(X_pao.dim(1));
    const int ntno = static_cast<int>(X_tno.dim(1));
    const int nlmo = static_cast<int>(q_oo[0].dim(1));
    const size_t ntno2 = static_cast<size_t>(ntno) * ntno;
    double de_tno = 0.0, de_tno_l = 0.0;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;

        // Jiang Eq. 109 with a in the PAO space. Share the integrals between W(T2) and W(Lambda2).
        auto K_ivvv = contract_vv(q_ov_metric[i], q_vv, ntno);
        auto K_iajl = tensor_gemm<true, false>(q_ov_metric[i], q_oo[j], "K_iajl");
        auto K_iakl = tensor_gemm<true, false>(q_ov_metric[i], q_oo[k], "K_iakl");
        Tensor<double, 3> W_ijk("W_ijk", npao_can, ntno, ntno);
        Tensor<double, 3> L_ijk;
        const int nmoments = (lambda2[j].size() > 0) ? 2 : 1;
        if (nmoments == 2) L_ijk = Tensor<double, 3>("L_ijk", npao_can, ntno, ntno);
        for (int left = 0; left < nmoments; ++left) {
            const auto& T_jk = left ? lambda2[j] : T2[j];
            const auto& T_kl_list = left ? lambda_pl[k][spin[j]] : T_pl[k][spin[j]];
            const auto& T_jl_list = left ? lambda_pl[j][spin[k]] : T_pl[j][spin[k]];
            Tensor<double, 3>& W = left ? L_ijk : W_ijk;
            Tensor<double, 3> T_kl_packed("T_kl_packed", nlmo, ntno, ntno);
            Tensor<double, 3> T_jl_packed("T_jl_packed", nlmo, ntno, ntno);
            for (int l = 0; l < nlmo; ++l) {
                ::memcpy(&T_kl_packed(l, 0, 0), T_kl_list[l].data(), ntno2 * sizeof(double));
                ::memcpy(&T_jl_packed(l, 0, 0), T_jl_list[l].data(), ntno2 * sizeof(double));
            }
            cg::einsum("abc <- abd ; dc", 0.0, &W, 1.0, K_ivvv, T_jk);
            cg::einsum("abc <- acd ; bd", 1.0, &W, 1.0, K_ivvv, T_jk);
            cg::einsum("abc <- al ; lcb", 1.0, &W, -1.0, K_iajl, T_kl_packed);
            cg::einsum("abc <- al ; lbc", 1.0, &W, -1.0, K_iakl, T_jl_packed);
        }

        auto K_ij = tensor_gemm<true, false>(q_ov_metric[i], q_ov[j], "K_ij");
        auto K_ik = tensor_gemm<true, false>(q_ov_metric[i], q_ov[k], "K_ik");
        auto F_ia_mat = tensor_gemm<false, false>(Fov[i], X_pao, "F_ia");
        auto F_jb_mat = tensor_gemm<false, false>(Fov[j], X_tno, "F_jb");
        auto F_kc_mat = tensor_gemm<false, false>(Fov[k], X_tno, "F_kc");
        TensorView<double, 1> F_ia(F_ia_mat.data(), Dim<1>{npao_can});
        TensorView<double, 1> F_jb(F_jb_mat.data(), Dim<1>{ntno});
        TensorView<double, 1> F_kc(F_kc_mat.data(), Dim<1>{ntno});
        // Delta E_ijk = sum_{A b c} W_ijk^{Abc} V_ijk^{Abc} / D_ijk^{Abc}
        //             - sum_{a b c} W_ijk^{abc} V_ijk^{abc} / D_ijk^{abc}
        // A spans the canonical PAOs. a, b and c span the retained TNOs.
        // Project BOTH moments before dividing. S^T (W/D) is not (S^T W)/D_TNO.
        Tensor<double, 3> W_tno("W_tno", ntno, ntno, ntno);
        cg::einsum("dbc <- ad ; abc", &W_tno, S_pao_tno, W_ijk);
        // Only the energy moment changes for (T)_L. Both contractions use the same right W/D.
        for (int left = nmoments - 1; left >= 0; --left) {
            Tensor<double, 3> V_ijk = left ? std::move(L_ijk) : W_ijk;
            const auto& singles = left ? lambda1 : T1;
            const auto& doubles = left ? lambda2 : T2;
            Tensor<double, 3> V_tno("V_tno", ntno, ntno, ntno);
            Tensor<double, 1> T_i_pao("T_i_pao", npao_can);
            Tensor<double, 2> T_ij_pao("T_ij_pao", npao_can, ntno);
            Tensor<double, 2> T_ik_pao("T_ik_pao", npao_can, ntno);
            cg::einsum("a <- ad ; d", &T_i_pao, S_pao_tno, singles[i]);
            cg::gemm<false, false>(1.0, S_pao_tno, doubles[i], 0.0, &T_ij_pao);
            cg::gemm<false, true>(1.0, S_pao_tno, doubles[k], 0.0, &T_ik_pao);
            cg::einsum("abc <- ab ; c", 1.0, &V_ijk, 1.0, K_ij, singles[k]);
            cg::einsum("abc <- ac ; b", 1.0, &V_ijk, 1.0, K_ik, singles[j]);
            cg::einsum("abc <- a ; bc", 1.0, &V_ijk, 1.0, T_i_pao, K[j]);
            cg::einsum("abc <- a ; bc", 1.0, &V_ijk, 1.0, F_ia, doubles[j]);
            cg::einsum("abc <- b ; ac", 1.0, &V_ijk, 1.0, F_jb, T_ik_pao);
            cg::einsum("abc <- c ; ab", 1.0, &V_ijk, 1.0, F_kc, T_ij_pao);
            cg::einsum("dbc <- ad ; abc", &V_tno, S_pao_tno, V_ijk);
            double e_pao_tno[2] = {};
            for (int retained = 0; retained < 2; ++retained) {
                const auto& W_abc = retained ? W_tno : W_ijk;
                const auto& V_abc = retained ? V_tno : V_ijk;
                const auto& e_a = retained ? eps[i] : e_pao[spin[i]];
                const int na = retained ? nvir[i] : npao_can;
                for (int a = 0; a < na; ++a)
                    for (int b = 0; b < nvir[j]; ++b)
                        for (int c = 0; c < nvir[k]; ++c) {
                            const double D_ijk_abc = focc - e_a(a) - eps[j](b) - eps[k](c);
                            if (std::fabs(D_ijk_abc) > 1.0e-14)
                                e_pao_tno[retained] += W_abc(a, b, c) * V_abc(a, b, c) / D_ijk_abc;
                        }
            }
            (left ? de_tno_l : de_tno) += e_pao_tno[0] - e_pao_tno[1];
        }
    }
    return {de_tno, de_tno_l};
}

// Jiang Eq. 53. Fold the spin sum into the fixed energy moment once, leaving W
// untouched for the residual. Tied occupied indices follow triples_perm_order.
static Tensor<double, 3> spin_sum(const Tensor<double, 3>& V_ijk, int i, int j, int k) {
    const size_t ntno_ijk = V_ijk.dim(0);
    Tensor<double, 3> V_ijk_spin(V_ijk.name(), ntno_ijk, ntno_ijk, ntno_ijk);
    if (i == j && j == k) {
        V_ijk_spin.zero();
        return V_ijk_spin;
    }
    if (i == j) {
        cg::permute("abc <- abc", 0.0, &V_ijk_spin,  4.0, V_ijk);
        cg::permute("abc <- bca", 1.0, &V_ijk_spin, -2.0, V_ijk);
        cg::permute("abc <- acb", 1.0, &V_ijk_spin, -2.0, V_ijk);
    } else if (j == k) {
        cg::permute("abc <- abc", 0.0, &V_ijk_spin,  4.0, V_ijk);
        cg::permute("abc <- cab", 1.0, &V_ijk_spin, -2.0, V_ijk);
        cg::permute("abc <- bac", 1.0, &V_ijk_spin, -2.0, V_ijk);
    } else {
        cg::permute("abc <- abc", 0.0, &V_ijk_spin,  8.0, V_ijk);
        cg::permute("abc <- cba", 1.0, &V_ijk_spin, -4.0, V_ijk);
        cg::permute("abc <- acb", 1.0, &V_ijk_spin, -4.0, V_ijk);
        cg::permute("abc <- bac", 1.0, &V_ijk_spin, -4.0, V_ijk);
        cg::permute("abc <- bca", 1.0, &V_ijk_spin,  2.0, V_ijk);
        cg::permute("abc <- cab", 1.0, &V_ijk_spin,  2.0, V_ijk);
    }
    return V_ijk_spin;
}

// The fixed moments have their own lengths. W and T in the RHF residual
// still use the full TNO cube, including the redundant spin direction.
void DLPNOCCSD::save_triples_moment(const Tensor<double, 1>& moment) {
    if (!moment.size()) return;
#pragma omp critical(dlpno_triples_psio)
    psio_->write_entry(PSIF_DLPNO_TRIPLES, moment.name(),
                       reinterpret_cast<char*>(const_cast<double*>(moment.data())), moment.size() * sizeof(double));
}

Tensor<double, 1> DLPNOCCSD::load_triples_moment(const std::string& name, size_t words) {
    Tensor<double, 1> moment(name, words);
    if (!words) return moment;
#pragma omp critical(dlpno_triples_psio)
    psio_->read_entry(PSIF_DLPNO_TRIPLES, name, reinterpret_cast<char*>(moment.data()), words * sizeof(double));
    return moment;
}

void DLPNOCCSD_T::save_triples_tensor(const Tensor<double, 3>& tensor, const std::string& label, int ijk) {
    const std::string key = label + " " + std::to_string(ijk);
    const size_t bytes = tensor.size() * sizeof(double);
#pragma omp critical(dlpno_triples_psio)
    psio_->write_entry(PSIF_DLPNO_TRIPLES, key,
                       reinterpret_cast<char*>(const_cast<double*>(tensor.data())), bytes);
}

Tensor<double, 3> DLPNOCCSD_T::load_triples_tensor(const std::string& label, int ijk, int n) {
    const std::string key = label + " " + std::to_string(ijk);
    Tensor<double, 3> tensor(key, n, n, n);
    const size_t bytes = tensor.size() * sizeof(double);
#pragma omp critical(dlpno_triples_psio)
    psio_->read_entry(PSIF_DLPNO_TRIPLES, key, reinterpret_cast<char*>(tensor.data()), bytes);
    return tensor;
}

std::pair<double, double> DLPNOCCSD_T::compute_lccsd_t0(bool save_memory, bool correct_tno,
                                                        const std::vector<uint8_t>& reuse) {
    // The asymmetric correction contracts L with the same right-hand T3 as ordinary (T).
    timer_on("LCCSD(T0)");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T0 = 0.0, E_T_L0 = 0.0, de_tno = 0.0, de_tno_l = 0.0;
    // Construct a frozen source exactly once, alongside the iterative seed.
    // A standalone (T0) has no subsequent seed pass.
    const bool defer_frozen = !save_memory && has_active_triplets() &&
                              (is_post_ccsd_t() || !options_.get_bool("T0_APPROXIMATION"));

    if (save_memory) {
        W_iajbkc_.clear();
        W_iajbkc_.resize(n_lmo_triplets);
        V_iajbkc_.clear();
        V_iajbkc_.resize(n_lmo_triplets);
        T_iajbkc_.clear();
        T_iajbkc_.resize(n_lmo_triplets);
        if (lambda_requested_) {
            L_iajbkc_.clear();
            L_iajbkc_.resize(n_lmo_triplets);
        }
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

    // Reusable per-thread symbolic ComputeGraph for Jiang Eq. (110) P_{ijk}^{abc} W_ijk and V_ijk
    // (and the identical left moment L_ijk for (T)_L / BCCD(T)_L, including non-Brillouin F_ia terms).
    struct TripletT0MomentGraph {
        cg::Graph graph{"ccsd_t0_wv_tpl"};
        std::array<Tensor<double, 3>, 6> Wp;
        Tensor<double, 1> Ti{"Ti", 1}, Tj{"Tj", 1}, Tk{"Tk", 1};
        Tensor<double, 1> Fi{"Fi", 1}, Fj{"Fj", 1}, Fk{"Fk", 1};
        Tensor<double, 2> Kjk{"Kjk", 1, 1}, Kik{"Kik", 1, 1}, Kij{"Kij", 1, 1};
        Tensor<double, 2> Tjk{"Tjk", 1, 1}, Tik{"Tik", 1, 1}, Tij{"Tij", 1, 1};
        Tensor<double, 3> W_out{"W_out", 1, 1, 1};
        Tensor<double, 3> V_out{"V_out", 1, 1, 1};

        TripletT0MomentGraph() {
            for (int p = 0; p < 6; ++p) Wp[p] = Tensor<double, 3>("Wp_" + std::to_string(p), 1, 1, 1);
            {
                cg::CaptureGuard const guard(graph);
                // P_{ijk}^{abc} Wperms (Jiang Eq. 110)
                cg::axpby(1.0, Wp[0], 0.0, &W_out);
                cg::permute("abc <- acb", 1.0, &W_out, 1.0, Wp[1]);
                cg::permute("abc <- bac", 1.0, &W_out, 1.0, Wp[2]);
                cg::permute("abc <- bca", 1.0, &W_out, 1.0, Wp[3]);
                cg::permute("abc <- cab", 1.0, &W_out, 1.0, Wp[4]);
                cg::permute("abc <- cba", 1.0, &W_out, 1.0, Wp[5]);

                // V_{ijk}^{abc} = W_{ijk}^{abc} + T_i^a(jb|kc) + T_j^b(ia|kc) + T_k^c(ia|jb)
                //                               + F_ia T_jk^{bc} + F_jb T_ik^{ac} + F_kc T_ij^{ab}
                cg::axpby(1.0, W_out, 0.0, &V_out);
                cg::einsum("abc <- a ; bc", 1.0, &V_out, 1.0, Ti, Kjk);
                cg::einsum("abc <- b ; ac", 1.0, &V_out, 1.0, Tj, Kik);
                cg::einsum("abc <- c ; ab", 1.0, &V_out, 1.0, Tk, Kij);
                cg::einsum("abc <- a ; bc", 1.0, &V_out, 1.0, Fi, Tjk);
                cg::einsum("abc <- b ; ac", 1.0, &V_out, 1.0, Fj, Tik);
                cg::einsum("abc <- c ; ab", 1.0, &V_out, 1.0, Fk, Tij);
            }
            for (int p = 0; p < 6; ++p) graph.annotate_dims(Wp[p], {"ntno", "ntno", "ntno"});
            graph.annotate_dims(Ti, {"ntno"});
            graph.annotate_dims(Tj, {"ntno"});
            graph.annotate_dims(Tk, {"ntno"});
            graph.annotate_dims(Fi, {"ntno"});
            graph.annotate_dims(Fj, {"ntno"});
            graph.annotate_dims(Fk, {"ntno"});
            graph.annotate_dims(Kjk, {"ntno", "ntno"});
            graph.annotate_dims(Kik, {"ntno", "ntno"});
            graph.annotate_dims(Kij, {"ntno", "ntno"});
            graph.annotate_dims(Tjk, {"ntno", "ntno"});
            graph.annotate_dims(Tik, {"ntno", "ntno"});
            graph.annotate_dims(Tij, {"ntno", "ntno"});
            graph.annotate_dims(W_out, {"ntno", "ntno", "ntno"});
            graph.annotate_dims(V_out, {"ntno", "ntno", "ntno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    const double naf_cutoff = options_.get_bool("DLPNO_NAF") ? options_.get_double("T_CUT_NAF") : 0.0;
    size_t naf_in = 0, naf_out = 0;
    std::vector<std::string> solve_errors(n_lmo_triplets);
#pragma omp parallel reduction(+ : naf_in, naf_out, E_T0, E_T_L0, de_tno, de_tno_l)
    {
        TripletT0MomentGraph wv_tpl;
        DlpnoTripletUpdateGraph t0_upd_tpl;
#pragma omp for schedule(dynamic)
    for (int ijk_idx = 0; ijk_idx < n_lmo_triplets; ++ijk_idx) {
        // Triplets assigned to threads dynamically, sorted in descending order of cost
        // This maximizes parallel efficiency
        const int ijk = ijk_cost_tuple[ijk_idx].first;
        if ((defer_frozen && weak_triplets_[ijk]) || (!save_memory && !reuse.empty() && reuse[ijk])) continue;

        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int ntno_ijk = n_tno_[ijk];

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

        Tensor<double, 2> q_iv_pao("q_iv_pao", naux_ijk, npao_ijk); // (Q_{ijk} | i u_{ijk})
        Tensor<double, 2> q_jv_pao("q_jv_pao", naux_ijk, npao_ijk); // (Q_{ijk} | j u_{ijk})
        Tensor<double, 2> q_kv_pao("q_kv_pao", naux_ijk, npao_ijk); // (Q_{ijk} | k u_{ijk})

        Tensor<double, 2> q_io_raw("q_io_raw", naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} i)
        Tensor<double, 2> q_jo_raw("q_jo_raw", naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} j)
        Tensor<double, 2> q_ko_raw("q_ko_raw", naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} k)

        auto q_vv = tno_q_vv(lmotriplet_to_paos_[ijk], lmotriplet_to_ribfs_[ijk], X_tno_[ijk]);

        for (int q_ijk = 0; q_ijk < naux_ijk; q_ijk++) {
            const int q = lmotriplet_to_ribfs_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(q_io_raw, q_ijk, qij_[q], lmo_dense[i], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_iv_pao, q_ijk, qia_[q], lmo_dense[i], lmotriplet_to_paos_[ijk], pao_dense);
            gather_df_row(q_jo_raw, q_ijk, qij_[q], lmo_dense[j], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_jv_pao, q_ijk, qia_[q], lmo_dense[j], lmotriplet_to_paos_[ijk], pao_dense);
            gather_df_row(q_ko_raw, q_ijk, qij_[q], lmo_dense[k], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_kv_pao, q_ijk, qia_[q], lmo_dense[k], lmotriplet_to_paos_[ijk], pao_dense);
        } // end q_ijk

        auto A_solve = subtensor_rows_and_cols(full_metric_, lmotriplet_to_ribfs_[ijk], lmotriplet_to_ribfs_[ijk]);
        CoulombTNO coulomb;
        if (correct_tno && !weak_triplets_[ijk]) {
            coulomb = prepare_coulomb_tno(lmotriplet_to_paos_[ijk], X_tno_[ijk], A_solve,
                                          {q_iv_pao, q_jv_pao, q_kv_pao}, {q_io_raw, q_jo_raw, q_ko_raw}, q_vv, false);
            if (!coulomb.error.empty()) {
                solve_errors[ijk] = "DLPNOCCSD_T::compute_lccsd_t0 failed for triplet (" + std::to_string(i) + "," +
                                    std::to_string(j) + "," + std::to_string(k) + ") [ijk=" + std::to_string(ijk) +
                                    "]: " + coulomb.error;
                if (thread == 0) timer_off("LCCSD(T0): Setup Integrals");
                continue;
            }
        }

        auto q_iv_raw = tensor_gemm<false, false>(q_iv_pao, X_tno_[ijk], "q_iv"); // (Q_{ijk} | i u_{ijk}) -> (Q_{ijk} | i a_{ijk})
        auto q_jv_raw = tensor_gemm<false, false>(q_jv_pao, X_tno_[ijk], "q_jv"); // (Q_{ijk} | j u_{ijk}) -> (Q_{ijk} | j a_{ijk})
        auto q_kv_raw = tensor_gemm<false, false>(q_kv_pao, X_tno_[ijk], "q_kv"); // (Q_{ijk} | k u_{ijk}) -> (Q_{ijk} | k a_{ijk})

        if (coulomb.X_pao.size() > 0) coulomb.q_ov = {q_iv_raw, q_jv_raw, q_kv_raw};
        Tensor<double, 2> q_iv_metric(q_iv_raw), q_jv_metric(q_jv_raw), q_kv_metric(q_kv_raw);
        std::string err;
        if (solve_metric_tensor(A_solve, {&q_iv_metric, &q_jv_metric, &q_kv_metric}, &err) != 0) {
            solve_errors[ijk] = "DLPNOCCSD_T::compute_lccsd_t0 failed for triplet (" + std::to_string(i) + "," +
                                std::to_string(j) + "," + std::to_string(k) + ") [ijk=" + std::to_string(ijk) +
                                "]: " + err;
            if (thread == 0) timer_off("LCCSD(T0): Setup Integrals");
            continue;
        }
        A_solve = Tensor<double, 2>();
        if (naf_cutoff > 0.0) {
            naf_in += naux_ijk;
            naf_out += compress_t0_naf({&q_iv_raw, &q_jv_raw, &q_kv_raw},
                                       {&q_iv_metric, &q_jv_metric, &q_kv_metric},
                                       {&q_io_raw, &q_jo_raw, &q_ko_raw}, q_vv, naf_cutoff);
        }

        if (thread == 0) timer_off("LCCSD(T0): Setup Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Contract Integrals");

        // W integrals (reuse when i == j or j == k)
        auto K_ivvv = contract_vv(q_iv_metric, q_vv, ntno_ijk); // (i a_{ijk} | b_{ijk} d_{ijk})
        auto K_jvvv = (i == j) ? K_ivvv : contract_vv(q_jv_metric, q_vv, ntno_ijk); // (j b_{ijk} | c_{ijk} d_{ijk})
        auto K_kvvv = (j == k) ? K_jvvv : contract_vv(q_kv_metric, q_vv, ntno_ijk); // (k c_{ijk} | a_{ijk} d_{ijk})
        q_vv = Tensor<double, 2>();

        Tensor<double, 2> K_iojv("K_iojv", nlmo_ijk, ntno_ijk); // (i l_{ijk} | j b_{ijk})
        Tensor<double, 2> K_joiv("K_joiv", nlmo_ijk, ntno_ijk); // (j l_{ijk} | i a_{ijk})
        Tensor<double, 2> K_kojv("K_kojv", nlmo_ijk, ntno_ijk); // (k l_{ijk} | j b_{ijk})
        Tensor<double, 2> K_jokv("K_jokv", nlmo_ijk, ntno_ijk); // (j l_{ijk} | k c_{ijk})
        Tensor<double, 2> K_iokv("K_iokv", nlmo_ijk, ntno_ijk); // (i l_{ijk} | k c_{ijk})
        Tensor<double, 2> K_koiv("K_koiv", nlmo_ijk, ntno_ijk); // (k l_{ijk} | i a_{ijk})

        // V integrals: reuse q_*_metric = A^{-1} q_*_raw directly (eliminates O(N_aux^3) A^{-1/2} and 6 GEMMs)
        Tensor<double, 2> K_jk("K_jk", ntno_ijk, ntno_ijk); // (j b_{ijk} | k c_{ijk})
        Tensor<double, 2> K_ik("K_ik", ntno_ijk, ntno_ijk); // (i a_{ijk} | k c_{ijk})
        Tensor<double, 2> K_ij("K_ij", ntno_ijk, ntno_ijk); // (i a_{ijk} | j b_{ijk})
        cg::gemm<true, false>(1.0, q_io_raw, q_jv_metric, 0.0, &K_iojv);
        cg::gemm<true, false>(1.0, q_jo_raw, q_iv_metric, 0.0, &K_joiv);
        cg::gemm<true, false>(1.0, q_ko_raw, q_jv_metric, 0.0, &K_kojv);
        cg::gemm<true, false>(1.0, q_jo_raw, q_kv_metric, 0.0, &K_jokv);
        cg::gemm<true, false>(1.0, q_io_raw, q_kv_metric, 0.0, &K_iokv);
        cg::gemm<true, false>(1.0, q_ko_raw, q_iv_metric, 0.0, &K_koiv);
        cg::gemm<true, false>(1.0, q_jv_raw, q_kv_metric, 0.0, &K_jk);
        cg::gemm<true, false>(1.0, q_iv_raw, q_kv_metric, 0.0, &K_ik);
        cg::gemm<true, false>(1.0, q_iv_raw, q_jv_metric, 0.0, &K_ij);

        // S integrals (semi-direct algorithm)
        std::vector<int> triples_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], lmo_to_paos_[k]));
        for (const int l : lmotriplet_to_lmos_[ijk]) {
            triples_ext_domain = merge_lists(triples_ext_domain, lmo_to_paos_[l]);
        }
        auto S_ijk = tensor_gemm<false, false>(
            subtensor_rows_and_cols(S_pao_, triples_ext_domain, lmotriplet_to_paos_[ijk]),
            X_tno_[ijk], "S_ijk");

        // => Step 1: Compute W_ijk (Jiang Eq. 109) <= //
        // W_{ijk}^{abc} = P_{ijk}^{abc}[(ia|bd)t_{kj}^{cd} - t_{il}^{ab}(jl|kc)]
        // P_{ijk}^{abc} is explicitly applied through the perms

        std::string w_name = "W " + std::to_string(ijk);
        Tensor<double, 3> W_ijk(w_name, ntno_ijk, ntno_ijk, ntno_ijk);

        // Jiang Eqs. 109-110. The left moment is needed only for (T)_L.
        Tensor<double, 3> L_ijk;
        if (lambda_requested_) {
            // L_ijk mirrors the W/V construction with converged Lambda1/2 in
            // place of the corresponding right-hand CCSD amplitudes.
            L_ijk = Tensor<double, 3>("L " + std::to_string(ijk), ntno_ijk, ntno_ijk, ntno_ijk);
        }

        std::vector<std::tuple<int, int, int>> perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                        std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                        std::make_tuple(k, i, j), std::make_tuple(k, j, i)};
        std::vector<Tensor<double, 3>> Wperms(perms.size());
        if (coulomb.X_pao.size() > 0) {
            for (auto& block : coulomb.T_pl) block[0].reserve(nlmo_ijk);
        }
        std::vector<Tensor<double, 3>> Lperms;
        if (lambda_requested_) Lperms.resize(perms.size());

        std::array<const Tensor<double, 3>*, 6> K_ovvv_list = {
            &K_ivvv, &K_ivvv, &K_jvvv, &K_jvvv, &K_kvvv, &K_kvvv};
        std::array<const Tensor<double, 2>*, 6> K_ooov_list = {
            &K_jokv, &K_kojv, &K_iokv, &K_koiv, &K_iojv, &K_joiv};

        if (thread == 0) timer_off("LCCSD(T0): Contract Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Form W");

        // Precompute the three pair projections (ij, jk, ik) into TNO space once and reuse
        // across both the 6 W permutations and the V/L moments (replaces 9 projections with 3).
        auto S_ij_ijk = tensor_gemm<true, false>(
            X_pno_[ij], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[ij])), "S_ij_ijk");
        auto T_ij = tensor_project(S_ij_ijk, T_iajb_[ij], true, "T_ij");
        auto S_jk_ijk = tensor_gemm<true, false>(
            X_pno_[jk], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[jk])), "S_jk_ijk");
        auto T_jk = tensor_project(S_jk_ijk, T_iajb_[jk], true, "T_jk");
        auto S_ik_ijk = tensor_gemm<true, false>(
            X_pno_[ik], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[ik])), "S_ik_ijk");
        auto T_ik = tensor_project(S_ik_ijk, T_iajb_[ik], true, "T_ik");

        Tensor<double, 2> T_jk_T = transpose_tensor(T_jk, "T_jk_T");
        Tensor<double, 2> T_ik_T = transpose_tensor(T_ik, "T_ik_T");
        Tensor<double, 2> T_ij_T = transpose_tensor(T_ij, "T_ij_T");
        const std::array<const Tensor<double, 2>*, 6> T_kj_list = {
            &T_jk_T, &T_jk, &T_ik_T, &T_ik, &T_ij_T, &T_ij};

        Tensor<double, 2> lambda_ij, lambda_jk, lambda_ik, lambda_jk_T, lambda_ik_T, lambda_ij_T;
        std::array<const Tensor<double, 2>*, 6> lambda_kj_list = {};
        if (lambda_requested_) {
            lambda_ij = tensor_project(S_ij_ijk, lambda_iajb_[ij], true, "lambda_ij");
            lambda_jk = tensor_project(S_jk_ijk, lambda_iajb_[jk], true, "lambda_jk");
            lambda_ik = tensor_project(S_ik_ijk, lambda_iajb_[ik], true, "lambda_ik");
            lambda_jk_T = transpose_tensor(lambda_jk, "lambda_jk_T");
            lambda_ik_T = transpose_tensor(lambda_ik, "lambda_ik_T");
            lambda_ij_T = transpose_tensor(lambda_ij, "lambda_ij_T");
            lambda_kj_list = {&lambda_jk_T, &lambda_jk, &lambda_ik_T, &lambda_ik, &lambda_ij_T, &lambda_ij};
        }

        const size_t ntno2 = static_cast<size_t>(ntno_ijk) * ntno_ijk;
        Tensor<double, 3> T_il_ab("T_il_ab", nlmo_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 3> lambda_il_ab;
        if (lambda_requested_) lambda_il_ab = Tensor<double, 3>("lambda_il_ab", nlmo_ijk, ntno_ijk, ntno_ijk);
        for (size_t idx = 0; idx < perms.size(); ++idx) {
            const auto& [pi, pj, pk] = perms[idx];
            // Repeated occupied labels give the same unpermuted moment.
            const size_t prev_perm = std::find(perms.begin(), perms.begin() + idx, perms[idx]) - perms.begin();
            if (prev_perm < idx) {
                Wperms[idx] = Wperms[prev_perm];
                if (lambda_requested_) Lperms[idx] = Lperms[prev_perm];
                if (coulomb.X_pao.size() > 0 && idx % 2 == 0) {
                    coulomb.T_pl[idx / 2][0] = coulomb.T_pl[prev_perm / 2][0];
                    if (lambda_requested_) coulomb.lambda_pl[idx / 2][0] = coulomb.lambda_pl[prev_perm / 2][0];
                }
                continue;
            }

            // Jiang Eq. 109b
            // W_{ijk}^{abc} -= t_{il}^{ab}(jl|kc)
            // Left analogue of Jiang Eq. 109b
            // L_{ijk}^{abc} -= lambda_{il}^{ab}(jl|kc)
            // (a_{il}, b_{il}) -> (a_{ijk}, b_{ijk})
            // Consecutive permutations share the projected (l, a, b) slices.
            if (idx % 2 == 0) {
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    int il = i_j_to_ij_[pi][lmotriplet_to_lmos_[ijk][l_ijk]];
                    auto il_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[il]);
                    auto S_il_ijk = tensor_gemm<true, false>(X_pno_[il], subtensor_rows(S_ijk, il_idx_list), "S_il_ijk");
                    auto T_il = tensor_project(S_il_ijk, T_iajb_[il], true, "T_il");
                    ::memcpy(&T_il_ab(l_ijk, 0, 0), T_il.data(), ntno2 * sizeof(double));
                    if (coulomb.X_pao.size() > 0) coulomb.T_pl[idx / 2][0].push_back(std::move(T_il));
                    if (lambda_requested_) {
                        auto lambda_il = tensor_project(S_il_ijk, lambda_iajb_[il], true, "lambda_il");
                        ::memcpy(&lambda_il_ab(l_ijk, 0, 0), lambda_il.data(), ntno2 * sizeof(double));
                        if (coulomb.X_pao.size() > 0) coulomb.lambda_pl[idx / 2][0].push_back(std::move(lambda_il));
                    }
                }
            }

            // Jiang Eq. 109a & 109b:
            // W_{ijk}^{abc} = (ia|bd)t_{kj}^{cd} - t_{il}^{ab}(jl|kc)
            // Left analogue of Jiang Eq. 109a & 109b:
            // L_{ijk}^{abc} = (ia|bd)lambda_{kj}^{cd} - lambda_{il}^{ab}(jl|kc)
            Wperms[idx] = Tensor<double, 3>("Wperm", ntno_ijk, ntno_ijk, ntno_ijk);
            cg::einsum("abc <- abd ; cd", 0.0, &Wperms[idx], 1.0, *K_ovvv_list[idx], *T_kj_list[idx]);
            cg::einsum("abc <- lab ; lc", 1.0, &Wperms[idx], -1.0, T_il_ab, *K_ooov_list[idx]);
            if (lambda_requested_) {
                Lperms[idx] = Tensor<double, 3>("Lperm", ntno_ijk, ntno_ijk, ntno_ijk);
                cg::einsum("abc <- abd ; cd", 0.0, &Lperms[idx], 1.0, *K_ovvv_list[idx], *lambda_kj_list[idx]);
                cg::einsum("abc <- lab ; lc", 1.0, &Lperms[idx], -1.0, lambda_il_ab, *K_ooov_list[idx]);
            }
        }

        if (thread == 0) timer_off("LCCSD(T0): Form W");

        if (thread == 0) timer_on("LCCSD(T0): Form V");

        // Compute overlap between TNOs of triplet ijk and PNOs of pair ii, jj, and kk
        int ii = i_j_to_ij_[i][i];
        auto S_ii_ijk = tensor_gemm<true, false>(
            X_pno_[ii], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[ii])), "S_ii_ijk");
        int jj = i_j_to_ij_[j][j];
        auto S_jj_ijk = tensor_gemm<true, false>(
            X_pno_[jj], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[jj])), "S_jj_ijk");
        int kk = i_j_to_ij_[k][k];
        auto S_kk_ijk = tensor_gemm<true, false>(
            X_pno_[kk], subtensor_rows(S_ijk, index_list(triples_ext_domain, lmopair_to_paos_[kk])), "S_kk_ijk");

        // Transform singles amplitude to TNO space
        Tensor<double, 1> T_i("T_i", ntno_ijk), T_j("T_j", ntno_ijk), T_k("T_k", ntno_ijk);
        Tensor<double, 1> lambda_i, lambda_j, lambda_k;
        {
            cg::einsum("a <- da ; d", &T_i, S_ii_ijk, T_ia_[i]); // (i, a_{ii}) -> (i, a_{ijk})
            cg::einsum("a <- da ; d", &T_j, S_jj_ijk, T_ia_[j]); // (j, b_{jj}) -> (j, b_{ijk})
            cg::einsum("a <- da ; d", &T_k, S_kk_ijk, T_ia_[k]); // (k, c_{kk}) -> (k, c_{ijk})
            if (lambda_requested_) {
                // Lambda1 projections supply the left counterparts of the T1
                // terms in the V moment.
                lambda_i = Tensor<double, 1>("lambda_i", ntno_ijk);
                lambda_j = Tensor<double, 1>("lambda_j", ntno_ijk);
                lambda_k = Tensor<double, 1>("lambda_k", ntno_ijk);
                cg::einsum("a <- da ; d", &lambda_i, S_ii_ijk, lambda_ia_[i]); // (i, a_{ii}) -> (i, a_{ijk})
                cg::einsum("a <- da ; d", &lambda_j, S_jj_ijk, lambda_ia_[j]); // (j, b_{jj}) -> (j, b_{ijk})
                cg::einsum("a <- da ; d", &lambda_k, S_kk_ijk, lambda_ia_[k]); // (k, c_{kk}) -> (k, c_{ijk})
            }
        }

        // Compute Fia couplings (in case non-HF or Brueckner orbitals are used)
        auto Fia_mat = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>(1, i), lmotriplet_to_paos_[ijk]), X_tno_[ijk], "Fia");
        auto Fjb_mat = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>(1, j), lmotriplet_to_paos_[ijk]), X_tno_[ijk], "Fjb");
        auto Fkc_mat = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>(1, k), lmotriplet_to_paos_[ijk]), X_tno_[ijk], "Fkc");
        Tensor<double, 1> Fia("Fia_1d", ntno_ijk), Fjb("Fjb_1d", ntno_ijk), Fkc("Fkc_1d", ntno_ijk);
        ::memcpy(Fia.data(), Fia_mat.data(), static_cast<size_t>(ntno_ijk) * sizeof(double));
        ::memcpy(Fjb.data(), Fjb_mat.data(), static_cast<size_t>(ntno_ijk) * sizeof(double));
        ::memcpy(Fkc.data(), Fkc_mat.data(), static_cast<size_t>(ntno_ijk) * sizeof(double));

        // Apply P_{ijk}^{abc} to both the right numerator W and, when present,
        // the left moment L, and complete V_ijk (Jiang Eq. 110) via per-thread symbolic ComputeGraph.
        // Reminder: P_{ijk}^{abc}X_{ijk}^{abc} =>
        // X_{ijk}^{abc} + X_{ikj}^{acb} + X_{jik}^{bac} + X_{jki}^{bca} + X_{kij}^{cab} + X_{kji}^{cba}
        // V_{ijk}^{abc} = W_{ijk}^{abc} + T_{i}^{a}(jb|kc) + T_{j}^{b}(ia|kc) + T_{k}^{c}(ia|jb)
        //                               + F_{ia}T_{jk}^{bc} + F_{jb}T_{ik}^{ac} + F_{kc}T_{ij}^{ab}
        Tensor<double, 3> V_ijk("V " + std::to_string(ijk), ntno_ijk, ntno_ijk, ntno_ijk);
        wv_tpl.graph.clear_bindings();
        wv_tpl.graph.bind_begin();
        for (int p = 0; p < 6; ++p) wv_tpl.graph.bind_add("Wp_" + std::to_string(p), Wperms[p]);
        wv_tpl.graph.bind_add("Ti", T_i);
        wv_tpl.graph.bind_add("Tj", T_j);
        wv_tpl.graph.bind_add("Tk", T_k);
        wv_tpl.graph.bind_add("Fi", Fia);
        wv_tpl.graph.bind_add("Fj", Fjb);
        wv_tpl.graph.bind_add("Fk", Fkc);
        wv_tpl.graph.bind_add("Kjk", K_jk);
        wv_tpl.graph.bind_add("Kik", K_ik);
        wv_tpl.graph.bind_add("Kij", K_ij);
        wv_tpl.graph.bind_add("Tjk", T_jk);
        wv_tpl.graph.bind_add("Tik", T_ik);
        wv_tpl.graph.bind_add("Tij", T_ij);
        wv_tpl.graph.bind_add("W_out", W_ijk);
        wv_tpl.graph.bind_add("V_out", V_ijk);
        wv_tpl.graph.bind_commit();
        wv_tpl.graph.execute();

        if (lambda_requested_) {
            // Complete the asymmetric left triples moment with its
            // Lambda1-integral and F_ov-Lambda2 contributions using the same symbolic ComputeGraph.
            Tensor<double, 3> L_raw("L_raw", ntno_ijk, ntno_ijk, ntno_ijk);
            wv_tpl.graph.clear_bindings();
            wv_tpl.graph.bind_begin();
            for (int p = 0; p < 6; ++p) wv_tpl.graph.bind_add("Wp_" + std::to_string(p), Lperms[p]);
            wv_tpl.graph.bind_add("Ti", lambda_i);
            wv_tpl.graph.bind_add("Tj", lambda_j);
            wv_tpl.graph.bind_add("Tk", lambda_k);
            wv_tpl.graph.bind_add("Fi", Fia);
            wv_tpl.graph.bind_add("Fj", Fjb);
            wv_tpl.graph.bind_add("Fk", Fkc);
            wv_tpl.graph.bind_add("Kjk", K_jk);
            wv_tpl.graph.bind_add("Kik", K_ik);
            wv_tpl.graph.bind_add("Kij", K_ij);
            wv_tpl.graph.bind_add("Tjk", lambda_jk);
            wv_tpl.graph.bind_add("Tik", lambda_ik);
            wv_tpl.graph.bind_add("Tij", lambda_ij);
            wv_tpl.graph.bind_add("W_out", L_raw);
            wv_tpl.graph.bind_add("V_out", L_ijk);
            wv_tpl.graph.bind_commit();
            wv_tpl.graph.execute();
        }

        if (thread == 0) timer_off("LCCSD(T0): Form V");

        // Step 3: Compute T0 energy through amplitudes (Jiang Eq. 53)

        // T_{ijk}^{abc} = W_{ijk}^{abc} (\eps_{ijk}^{abc})^{-1}
        // (initial semicanonical T3 amplitudes via per-thread DenominatorFusion ComputeGraph)
        Tensor<double, 3> T_ijk("T " + std::to_string(ijk), ntno_ijk, ntno_ijk, ntno_ijk);
        T_ijk.zero();
        const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
        const double f_occ_third = f_occ_sum / 3.0;
        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(ntno_ijk)});
        for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
            e_shift(a_ijk) = e_tno_[ijk](a_ijk) - f_occ_third;
        }
        t0_upd_tpl.run(W_ijk, e_shift, T_ijk);

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        if (coulomb.X_pao.size() > 0) {
            const auto& domain = lmotriplet_to_paos_[ijk];
            TripletTensors Fov;
            const int occ[] = {i, j, k};
            for (int p = 0; p < 3; ++p) Fov[p] = subtensor_rows_and_cols(F_lmo_pao_, {occ[p]}, domain);
            const auto& e = e_tno_[ijk];
            Tensor<double, 2> T_ki("T_ki", ntno_ijk, ntno_ijk);
            Tensor<double, 2> K_ki("K_ki", ntno_ijk, ntno_ijk);
            cg::permute("ab <- ba", &T_ki, T_ik);
            cg::permute("ab <- ba", &K_ki, K_ik);
            if (lambda_requested_) {
                Tensor<double, 2> lambda_ki("lambda_ki", ntno_ijk, ntno_ijk);
                cg::permute("ab <- ba", &lambda_ki, lambda_ik);
                coulomb.lambda1 = {lambda_i, lambda_j, lambda_k};
                coulomb.lambda2 = {lambda_ij, lambda_jk, lambda_ki};
            }
            const auto [de_tno_ijk, de_tno_l_ijk] = coulomb.energy(
                f_occ_sum, {T_i, T_j, T_k}, {T_ij, T_jk, T_ki}, {K_ij, K_jk, K_ki},
                Fov, {e, e, e}, {0, 0, 0}, {ntno_ijk, ntno_ijk, ntno_ijk});
            de_tno += 8.0 * prefactor * de_tno_ijk;
            de_tno_l += 8.0 * prefactor * de_tno_l_ijk;
        }

        // Jiang Eq. 53
        // E_{(T)} = prefactor * T_{ijk}^{abc} * (8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
        //                                       - 4 V_{ijk}^{cba} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab})
        V_ijk = spin_sum(V_ijk, i, j, k);
        const double e_t0_ijk = prefactor * cg::dot(V_ijk, T_ijk);
        E_T0 += e_t0_ijk;
        e_ijk_right_[ijk] = e_t0_ijk;

        if (lambda_requested_) {
            // Asymmetric triples contraction of Toth et al.
            // E_(T)_L(ijk) = p_ijk <T_ijk, 8 L_ijk - 4 L_kji - 4 L_ikj
            //                                  - 4 L_jik + 2 L_jki + 2 L_kij>.
            L_ijk = spin_sum(L_ijk, i, j, k);
            e_ijk_[ijk] = prefactor * cg::dot(L_ijk, T_ijk);
            E_T_L0 += e_ijk_[ijk];
        } else {
            e_ijk_[ijk] = e_t0_ijk;
        }

        // Step 4: Save Tensors (if doing full (T))

        if (save_memory && !weak_triplets_[ijk]) {
            if (write_intermediates_) save_triples_tensor(W_ijk, "W", ijk);
            else W_iajbkc_[ijk] = std::move(W_ijk);

            // Jiang Eq. 53 and its asymmetric counterpart annihilate the
            // symmetric direction, even for a repeated occupied index.
            const size_t words = RHFSpinSpace<3>::size(ntno_ijk);
            Tensor<double, 1> V("V " + std::to_string(ijk), words);
            RHFSpinSpace<3>::transform<false>(V_ijk, V.data());
            if (write_intermediates_) save_triples_moment(V);
            else V_iajbkc_[ijk] = std::move(V);
            if (lambda_requested_) {
                Tensor<double, 1> L("L " + std::to_string(ijk), words);
                RHFSpinSpace<3>::transform<false>(L_ijk, L.data());
                if (write_intermediates_) save_triples_moment(L);
                else L_iajbkc_[ijk] = std::move(L);
            }
        }

        if (save_memory && triplet_source(ijk)) {
            if (write_amplitudes_) save_triples_tensor(T_ijk, "T", ijk);
            else T_iajbkc_[ijk] = std::move(T_ijk);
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
    } // end omp parallel
    check_parallel_errors(solve_errors);
    if (naf_in) outfile->Printf("    (T0) OV NAF auxiliary rows: %zu -> %zu\n", naf_in, naf_out);

    timer_off("LCCSD(T0)");

    const double time_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
    outfile->Printf(
        "    (Relevant) Semicanonical LCCSD(T0) Computation Complete!!! Time Elapsed: %.2f seconds\n\n",
        time_elapsed);

    // Keep frozen amplitudes in the source graph, but remove their scalar
    // contributions from the strong-only iterative difference and energy ranking.
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (!weak_triplets_[ijk]) continue;
        de_lccsd_t_screened_ += e_ijk_right_[ijk];
        E_T0 -= e_ijk_right_[ijk];
        if (lambda_requested_) {
            de_lccsd_t_l_screened_ += e_ijk_[ijk];
            E_T_L0 -= e_ijk_[ijk];
        }
        e_ijk_[ijk] = e_ijk_right_[ijk] = 0.0;
    }
    if (correct_tno) {
        de_tno_ = de_tno;
        de_tno_l_ = de_tno_l;
    }
    return std::make_pair(E_T0, E_T_L0);
}

std::pair<double, double> DLPNOCCSD_T::compute_t_iteration_energy() {
    // Jiang Eq. 53. V_ijk already contains the spin sum.
    // E_{(T)} = prefactor * T_{ijk}^{abc} * (8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
    //                                       - 4 V_{ijk}^{cba} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab})
    timer_on("Compute (T) Energy");

    const int n_lmo_triplets = ijk_to_i_j_k_.size();

    // Iterative asymmetric-triples energy of Toth et al. The spin-adapted
    // permutation functional is identical to the ordinary Jiang Eq. 53
    // contraction, but the right energy moment V is replaced by the left
    // Lambda-dependent moment L:
    // E_(T)_L = sum_ijk p_ijk <T_ijk, 8 L_ijk - 4 L_kji - 4 L_ikj
    //                                      - 4 L_jik + 2 L_jki + 2 L_kij>.

    double E_T = 0.0, E_T_L = 0.0;

#pragma omp parallel for schedule(dynamic) reduction(+ : E_T, E_T_L)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        // B^T T is needed only for the two energy contractions. The raw
        // amplitudes in the colored sweep and its RMS test remain unchanged.
        Tensor<double, 3> T_disk;
        auto& T_ijk = write_amplitudes_ ? (T_disk = load_triples_tensor("T", ijk, ntno_ijk)) : T_iajbkc_[ijk];
        const size_t words = RHFSpinSpace<3>::size(ntno_ijk);
        Tensor<double, 1> T("B^T T3", words);
        RHFSpinSpace<3>::transform<false>(T_ijk, T.data());
        {
            Tensor<double, 1> V_disk;
            const auto& V = write_intermediates_ ? (V_disk = load_triples_moment("V " + std::to_string(ijk), words))
                                                 : V_iajbkc_[ijk];
            e_ijk_[ijk] = words ? prefactor * cg::dot(V, T) : 0.0;
            E_T += e_ijk_[ijk];
        }
        if (lambda_requested_) {
            Tensor<double, 1> L_disk;
            const auto& L = write_intermediates_ ? (L_disk = load_triples_moment("L " + std::to_string(ijk), words))
                                                 : L_iajbkc_[ijk];
            e_ijk_[ijk] = words ? prefactor * cg::dot(L, T) : 0.0;
            E_T_L += e_ijk_[ijk];
        }
    }
    timer_off("Compute (T) Energy");
    return {E_T, E_T_L};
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
        if (weak_triplets_[ijk]) {
            ijk_cost_tuple[ijk] = {ijk, 0};
            continue;
        }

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

            if (l != k && ijl != -1 && std::fabs(F_lmo_(l, k)) >= F_CUT) {
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijl];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijl] * n_tno_[ijl];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijl] * n_tno_[ijl] * n_tno_[ijl];
            }

            if (l != j && ilk != -1 && std::fabs(F_lmo_(l, j)) >= F_CUT) {
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ilk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ijk] * n_tno_[ilk] * n_tno_[ilk];
                cost += static_cast<size_t>(n_tno_[ijk]) * n_tno_[ilk] * n_tno_[ilk] * n_tno_[ilk];
            }

            if (l != i && ljk != -1 && std::fabs(F_lmo_(l, i)) >= F_CUT) {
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
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        triplets_by_color[(i + j + k) % naocc].push_back(ijk);
    }

    if (!write_amplitudes_) prime_tensor_liveness_tokens(T_iajbkc_);

    // Shared residual evaluation (Jiang Eq. 111) reused by both the colored Gauss-Seidel
    // sweep and the unscreened read-only fixed-state residual check on tentative convergence.
    auto eval_triplet_residual = [&](int ijk, const Tensor<double, 3>& T_ijk, Tensor<double, 3>& R_ijk) {
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        const int ntno_ijk = n_tno_[ijk];

        // S integrals
        std::vector<int> triplet_ext_domain;
        for (const int l : neighbors[ijk]) {
            const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
            const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
            const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));

            if (l != k && ijl != -1 && std::fabs(F_lmo_(l, k)) >= F_CUT) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ijl]);
            }
            if (l != j && ilk != -1 && std::fabs(F_lmo_(l, j)) >= F_CUT) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ilk]);
            }
            if (l != i && ljk != -1 && std::fabs(F_lmo_(l, i)) >= F_CUT) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ljk]);
            }
        }

        // Overlap integrals are formed using semi-direct algorithm
        Tensor<double, 2> S_ijk;
        if (!triplet_ext_domain.empty()) {
            S_ijk = tensor_gemm<false, false>(
                subtensor_rows_and_cols(S_pao_, triplet_ext_domain, lmotriplet_to_paos_[ijk]),
                X_tno_[ijk], "S_ijk");
        }

        Tensor<double, 3> W_disk;
        const Tensor<double, 3>& W_ijk =
            write_intermediates_ ? (W_disk = load_triples_tensor("W", ijk, ntno_ijk)) : W_iajbkc_[ijk];

        // => Jiang Eq. 111 <= //
        // R_{ijk}^{abc} = W_{ijk}^{abc} + (typo in original work, plus, not minus)
        // T_{ijk}^{abc} (e_{a} + e_{b} + e_{c} - f_{ii} - f_{jj} - f_{kk})
        // - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
        R_ijk = Tensor<double, 3>(W_ijk);
        const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
        for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
            const double ea = e_tno_[ijk](a_ijk) - f_occ_sum;
            for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                const double eab = ea + e_tno_[ijk](b_ijk);
                for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                    R_ijk(a_ijk, b_ijk, c_ijk) += T_ijk(a_ijk, b_ijk, c_ijk) * (eab + e_tno_[ijk](c_ijk));
                }
            }
        }

        // This inner loop performs the operation
        // R_{ijk}^{abc} += - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
        for (const int l : neighbors[ijk]) {
            const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
            if (l != k && ijl != -1 && std::fabs(F_lmo_(l, k)) >= F_CUT) {
                // S(a_{ijk}, a_{ijl})
                auto S_ijk_ijl = tensor_gemm<true, false>(
                    subtensor_rows(S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[ijl])),
                    X_tno_[ijl], "S_ijk_ijl");
                Tensor<double, 3> T_ijl_disk;
                const Tensor<double, 3>& T_ijl =
                    write_amplitudes_ ? (T_ijl_disk = load_triples_tensor("T", ijl, n_tno_[ijl])) : T_iajbkc_[ijl];
                // (a_{ijl}, b_{ijl}, c_{ijl}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                auto T_temp1 = matmul_3d_permuted(T_ijl, S_ijk_ijl, n_tno_[ijl], ntno_ijk, i, j, l);
                cg::axpy(-F_lmo_(l, k), T_temp1, &R_ijk);
            }

            const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
            if (l != j && ilk != -1 && std::fabs(F_lmo_(l, j)) >= F_CUT) {
                // S(a_{ijk}, a_{ilk})
                auto S_ijk_ilk = tensor_gemm<true, false>(
                    subtensor_rows(S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[ilk])),
                    X_tno_[ilk], "S_ijk_ilk");
                Tensor<double, 3> T_ilk_disk;
                const Tensor<double, 3>& T_ilk =
                    write_amplitudes_ ? (T_ilk_disk = load_triples_tensor("T", ilk, n_tno_[ilk])) : T_iajbkc_[ilk];
                // (a_{ilk}, b_{ilk}, c_{ilk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                auto T_temp1 = matmul_3d_permuted(T_ilk, S_ijk_ilk, n_tno_[ilk], ntno_ijk, i, l, k);
                cg::axpy(-F_lmo_(l, j), T_temp1, &R_ijk);
            }

            const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));
            if (l != i && ljk != -1 && std::fabs(F_lmo_(l, i)) >= F_CUT) {
                // S(a_{ijk}, a_{ljk})
                auto S_ijk_ljk = tensor_gemm<true, false>(
                    subtensor_rows(S_ijk, index_list(triplet_ext_domain, lmotriplet_to_paos_[ljk])),
                    X_tno_[ljk], "S_ijk_ljk");
                Tensor<double, 3> T_ljk_disk;
                const Tensor<double, 3>& T_ljk =
                    write_amplitudes_ ? (T_ljk_disk = load_triples_tensor("T", ljk, n_tno_[ljk])) : T_iajbkc_[ljk];
                // (a_{ljk}, b_{ljk}, c_{ljk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                auto T_temp1 = matmul_3d_permuted(T_ljk, S_ijk_ljk, n_tno_[ljk], ntno_ijk, l, j, k);
                cg::axpy(-F_lmo_(l, i), T_temp1, &R_ijk);
            }
        }
    };

    const double e_tol = options_.get_double("E_CONVERGENCE");
    const double r_tol = options_.get_double("R_CONVERGENCE");
    // OpenMP workers reset distinct flags concurrently. Packed vector<bool> would share words.
    std::vector<uint8_t> force_unscreened(n_lmo_triplets, false);

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO triplet, for assessing convergence
        std::vector<double> R_iajbkc_rms(n_lmo_triplets, 0.0);
        int active_count = 0;
        int skipped_count = 0;
        OmpFirstError omp_err;

        const auto time_start = std::chrono::steady_clock::now();

#pragma omp parallel reduction(+ : active_count, skipped_count)
        {
            DlpnoTripletUpdateGraph iter_upd_tpl;
            for (const auto& triplets : triplets_by_color) {
                // Triplets assigned to threads dynamically, sorted in descending order of cost.
                // The implicit barrier completes all writes before the next color reads T3.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(triplets.size()); ++rank) {
                    if (omp_err.has_error()) continue;
                    const int ijk = triplets[rank];
                    const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                    const int ntno_ijk = n_tno_[ijk];

                    if (!force_unscreened[ijk] &&
                        std::fabs(e_ijk_[ijk] - e_ijk_old[ijk]) < std::fabs(e_ijk_old[ijk] * T_CUT_ITER)) {
                        ++skipped_count;
                        continue;
                    }
                    ++active_count;
                    force_unscreened[ijk] = false;

                    try {
                        Tensor<double, 3> T_disk;
                        Tensor<double, 3>& T_ijk =
                            write_amplitudes_ ? (T_disk = load_triples_tensor("T", ijk, ntno_ijk)) : T_iajbkc_[ijk];

                        Tensor<double, 3> R_ijk;
                        eval_triplet_residual(ijk, T_ijk, R_ijk);

                        const double r_rms = tensor_rms(R_ijk);
                        if (!std::isfinite(r_rms)) {
                            omp_err.record_message("Nonfinite residual encountered in LCCSD(T) for triplet " +
                                                   std::to_string(ijk) + " (ntno=" + std::to_string(ntno_ijk) + ").");
                            continue;
                        }

                        // => Update T3 Amplitudes (Jiang Eq. 112) via DenominatorFusion ComputeGraph <= //
                        const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
                        const double f_occ_third = f_occ_sum / 3.0;
                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(ntno_ijk)});
                        double min_e = std::numeric_limits<double>::infinity();
                        bool finite_e = std::isfinite(f_occ_sum);
                        for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                            const double ea = e_tno_[ijk](a_ijk) - f_occ_third;
                            finite_e = finite_e && std::isfinite(ea);
                            e_shift(a_ijk) = ea;
                            min_e = std::min(min_e, ea);
                        }
                        if (finite_e && 3.0 * min_e > 1.0e-12) {
                            iter_upd_tpl.run(R_ijk, e_shift, T_ijk);
                        } else {
                            for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                                const double ea = e_tno_[ijk](a_ijk) - f_occ_sum;
                                for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                                    const double eab = ea + e_tno_[ijk](b_ijk);
                                    for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                                        const double denom = eab + e_tno_[ijk](c_ijk);
                                        if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                            T_ijk(a_ijk, b_ijk, c_ijk) -= R_ijk(a_ijk, b_ijk, c_ijk) / denom;
                                        }
                                    }
                                }
                            }
                        }

                        if (write_amplitudes_) {
                            save_triples_tensor(T_ijk, "T", ijk);
                        }

                        R_iajbkc_rms[ijk] = r_rms;
                    } catch (const std::exception& e) {
                        omp_err.record("LCCSD(T) iteration failed for triplet " + std::to_string(ijk) +
                                           " (ntno=" + std::to_string(ntno_ijk) + ")",
                                       e);
                    } catch (...) {
                        omp_err.record_unknown("LCCSD(T) iteration failed for triplet " + std::to_string(ijk));
                    }
                }
            }
        }
        omp_err.rethrow_if_failed();

        // evaluate convergence
        e_prev = e_curr;
        e_ijk_old = e_ijk_;
        // Compute LCCSD(T) energy
        std::tie(e_t, e_t_lambda) = compute_t_iteration_energy();
        e_curr = lambda_requested_ ? e_t_lambda : e_t;

        double r_curr =
            R_iajbkc_rms.empty() ? 0.0 : *std::max_element(R_iajbkc_rms.begin(), R_iajbkc_rms.end());
        if (!std::isfinite(e_curr) || !std::isfinite(r_curr)) {
            throw PSIEXCEPTION("Nonfinite energy or residual encountered in LCCSD(T) iterations.");
        }

        r_converged = std::fabs(r_curr) < r_tol;
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        if (lambda_requested_) {
            outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %16.12f %10.3e %10.3e %8.2f\n", iteration, e_t,
                            e_t_lambda, e_curr - e_prev, r_curr, iter_elapsed);
        } else {
            outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8.2f\n", iteration, e_t,
                            e_curr - e_prev, r_curr, iter_elapsed);
        }

        // On tentative convergence, evaluate an unscreened, read-only residual at this fixed
        // amplitude state across every active triplet so neither T_CUT_ITER screening nor
        // multi-color Gauss-Seidel ordering can mask a nonzero residual.
        if (e_converged && r_converged && n_lmo_triplets > 0) {
            std::vector<double> R_check_rms(n_lmo_triplets, 0.0);
            OmpFirstError check_err;
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_rank = 0; ijk_rank < n_lmo_triplets; ++ijk_rank) {
                if (check_err.has_error()) continue;
                const int ijk = ijk_cost_tuple[ijk_rank].first;
                if (weak_triplets_[ijk]) continue;
                const int ntno_ijk = n_tno_[ijk];
                try {
                    Tensor<double, 3> T_disk;
                    const Tensor<double, 3>& T_ijk =
                        write_amplitudes_ ? (T_disk = load_triples_tensor("T", ijk, ntno_ijk)) : T_iajbkc_[ijk];
                    Tensor<double, 3> R_ijk;
                    eval_triplet_residual(ijk, T_ijk, R_ijk);
                    const double r_chk = tensor_rms(R_ijk);
                    if (!std::isfinite(r_chk)) {
                        check_err.record_message("Nonfinite unscreened residual in LCCSD(T) for triplet " +
                                                 std::to_string(ijk) + ".");
                        continue;
                    }
                    R_check_rms[ijk] = r_chk;
                } catch (const std::exception& e) {
                    check_err.record("LCCSD(T) unscreened check failed for triplet " + std::to_string(ijk), e);
                } catch (...) {
                    check_err.record_unknown("LCCSD(T) unscreened check failed for triplet " + std::to_string(ijk));
                }
            }
            check_err.rethrow_if_failed();

            double max_checked_rms = 0.0;
            int worst_ijk = 0;
            int reactivated = 0;
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
                if (weak_triplets_[ijk]) continue;
                if (R_check_rms[ijk] > max_checked_rms) {
                    max_checked_rms = R_check_rms[ijk];
                    worst_ijk = ijk;
                }
                if (R_check_rms[ijk] >= r_tol) {
                    ++reactivated;
                    force_unscreened[ijk] = true;
                    const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                    for (const int l : neighbors[ijk]) {
                        const int ijl = domain_index(i_j_k_to_ijk_, triplet_key(i, j, l, naocc));
                        const int ilk = domain_index(i_j_k_to_ijk_, triplet_key(i, l, k, naocc));
                        const int ljk = domain_index(i_j_k_to_ijk_, triplet_key(l, j, k, naocc));
                        if (l != k && ijl != -1 && std::fabs(F_lmo_(l, k)) >= F_CUT) force_unscreened[ijl] = true;
                        if (l != j && ilk != -1 && std::fabs(F_lmo_(l, j)) >= F_CUT) force_unscreened[ilk] = true;
                        if (l != i && ljk != -1 && std::fabs(F_lmo_(l, i)) >= F_CUT) force_unscreened[ljk] = true;
                    }
                }
            }
            if (reactivated > 0) {
                r_curr = max_checked_rms;
                r_converged = false;
                outfile->Printf(
                    "    Unscreened residual check: active=%d skipped=%d reactivated=%d max_R=%.3e (triplet %d) -> resuming\n",
                    active_count, skipped_count, reactivated, max_checked_rms, worst_ijk);
            } else {
                outfile->Printf(
                    "    Unscreened residual check passed: active=%d skipped=%d reactivated=0 max_R=%.3e (triplet %d)\n",
                    active_count, skipped_count, max_checked_rms, worst_ijk);
            }
        }

        if (!(e_converged && r_converged) && iteration >= max_iteration) {
            throw ConvergenceError<int>("DLPNO-CCSD(T)", max_iteration, r_converged ? e_tol : r_tol,
                                        r_converged ? std::abs(e_curr - e_prev) : r_curr,
                                        __FILE__, __LINE__);
        }
        iteration++;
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
            if (lambda_ia_[i].size() > 0) cg::scale(0.5, &lambda_ia_[i]);
        }

#pragma omp parallel for schedule(dynamic, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            auto& lambda2 = schur_ ? lambda_iajb_large_[ij] : lambda_iajb_[ij];
            if (lambda2.size() == 0) continue;
            Tensor<double, 2> scaled("lambda2_t_l", lambda2.dim(0), lambda2.dim(1));
            cg::permute("ab <- ab", 0.0, &scaled, 1.0 / 3.0, lambda2);
            cg::permute("ba <- ab", 1.0, &scaled, 1.0 / 6.0, lambda2);
            lambda2 = std::move(scaled);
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
    de_lccsd_t_screened_ = 0.0;
    de_lccsd_t_l_screened_ = 0.0;
    e_lccsd_t_ = 0.0;
    E_T_ = 0.0;
    e_lccsd_t_l_ = 0.0;
    E_T_L_ = 0.0;

    ScopedPsioFile triples_psio(psio_, PSIF_DLPNO_TRIPLES, PSIO_OPEN_NEW, false);

    const double t_cut_tno = options_.get_double("T_CUT_TNO");
    triples_sparsity();

    const bool full_triples_follow = algorithm_ != DLPNOMethod::CCSD_T;
    const bool correct_tno = options_.get_bool("DLPNO_TNO_CORRECTION");
    const bool t0_only = !full_triples_follow && options_.get_bool("T0_APPROXIMATION");
    de_tno_ = 0.0;
    de_tno_l_ = 0.0;

    const bool iterate = !t0_only && has_active_triplets();
    TensorOrbitalEigenpairs tno_cache;
    tno_transform(t_cut_tno, false, iterate ? &tno_cache : nullptr);
    // Use the seed for both energies when the occupation cuts provably retain
    // the same space. The optional mixed PAO/TNO correction needs its own pass.
    const auto reuse = full_triples_follow && iterate && !correct_tno
                           ? reusable_tnos(tno_cache, n_tno_)
                           : std::vector<uint8_t>{};
    const auto additional = std::count(weak_triplets_.begin(), weak_triplets_.end(), 0) -
                            std::count(reuse.begin(), reuse.end(), 1);
    const bool shared = full_triples_follow && additional == 0;
    if (shared) tno_cache.clear();
    if (full_triples_follow)
        outfile->Printf("    Additional (T0) domains at T_CUT_TNO: %td\n", additional);
    if (shared) {
        estimate_ccsdt_memory();
        estimate_triples_memory();
    }
    auto [E_T0, E_T_L0] = compute_lccsd_t0(shared, correct_tno, reuse);
    double dE_T = 0.0, dE_T_L = 0.0;

    if (iterate) {
        outfile->Printf("\n\n  ==> Computing Full Iterative (T) <==\n\n");
        double E_T0_iter = E_T0, E_T_L0_iter = E_T_L0;
        if (!shared) {
            if (full_triples_follow)
                tno_cutoff_.assign(n_tno_.size(), options_.get_double("T_CUT_TNO_FULL"));
            else
                sort_triplets(lambda_requested_ ? E_T_L0 : E_T0);
            tno_transform(t_cut_tno, true, &tno_cache);
            if (full_triples_follow) estimate_ccsdt_memory();
            estimate_triples_memory();
            std::tie(E_T0_iter, E_T_L0_iter) = compute_lccsd_t0(true);
            for (size_t ijk = 0; ijk < reuse.size(); ++ijk)
                if (reuse[ijk]) E_T0 += e_ijk_right_[ijk];
        }
        if (!full_triples_follow) release_df_integrals();
        std::tie(E_T_, E_T_L_) = lccsd_t_iterations();
        dE_T = E_T_ - E_T0_iter;
        outfile->Printf("    DLPNO-CCSD(T0) at T_CUT_TNO:              %16.12f\n", E_T0);
        outfile->Printf("    DLPNO-CCSD(T0) in iterative space:        %16.12f\n", E_T0_iter);
        outfile->Printf("    DLPNO-CCSD(T)  in iterative space:        %16.12f\n", E_T_);
        outfile->Printf("    * Net Iterative (T) contribution:         %16.12f\n\n", E_T_ - E_T0_iter);
        if (lambda_requested_) {
            dE_T_L = E_T_L_ - E_T_L0_iter;
            outfile->Printf("    DLPNO-%s(T0)_L in iterative space:       %16.12f\n", reference_method.c_str(), E_T_L0_iter);
            outfile->Printf("    DLPNO-%s(T)_L  in iterative space:       %16.12f\n", reference_method.c_str(), E_T_L_);
            outfile->Printf("    * Net Iterative (T)_L contribution:       %16.12f\n\n", E_T_L_ - E_T_L0_iter);
        }
    }
    e_lccsd_t_ = e_lccsd_ + E_T0 + dE_T + de_lccsd_t_screened_;
    if (lambda_requested_) e_lccsd_t_l_ = e_lccsd_ + E_T_L0 + dE_T_L + de_lccsd_t_l_screened_;

    if (full_triples_follow) {
        W_iajbkc_.clear();
        V_iajbkc_.clear();
        L_iajbkc_.clear();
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
    triples_psio.close(false);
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

void DLPNOCCSD_T::print_results(DLPNOCCSDPhase phase) {
    const bool correct_tno = options_.get_bool("DLPNO_TNO_CORRECTION");
    const double de_tno = correct_tno ? de_tno_ : 0.0;
    const bool bccd_result = brueckner_orbs_ && phase == DLPNOCCSDPhase::FinalBrueckner;
    const std::string reference_method = bccd_result ? "BCCD" : "CCSD";
    const std::string triples_suffix = !is_post_ccsd_t() && options_.get_bool("T0_APPROXIMATION") ? "(T0)" : "(T)";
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


DLPNOCCSDT::DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options)
    : DLPNOCCSD_T(ref_wfn, options), disk_ints_(options["DLPNO_CCSDT_DISK_INTS"].has_changed()
          ? options.get_bool("DLPNO_CCSDT_DISK_INTS") : algorithm_ == DLPNOMethod::CCSDTQ) {}
DLPNOCCSDT::~DLPNOCCSDT() {}

namespace {

constexpr std::array<const char*, 6> kTriplesPermStrs = {"abc", "acb", "bac", "bca", "cab", "cba"};

int triples_perm_to_idx(const char* s) {
    if (s[0] == 'a') return (s[1] == 'b') ? 0 : 1;
    if (s[0] == 'b') return (s[1] == 'a') ? 2 : 3;
    return (s[1] == 'a') ? 4 : 5;
}

// Canonicalize R(dst) += val * P(src) (dst in {"abc", "bac", "cba"}) into R(abc) += val * P(canon_src).
int compose_triples_flush_perm(int idx, const char* src) {
    char c[4] = {src[0], src[1], src[2], '\0'};
    if (idx == 1) {
        // R(b, a, c) += val * P(src) -> relabel a <-> b
        for (int m = 0; m < 3; ++m) {
            if (c[m] == 'a') c[m] = 'b';
            else if (c[m] == 'b') c[m] = 'a';
        }
    } else if (idx == 2) {
        // R(c, b, a) += val * P(src) -> relabel a <-> c
        for (int m = 0; m < 3; ++m) {
            if (c[m] == 'a') c[m] = 'c';
            else if (c[m] == 'c') c[m] = 'a';
        }
    }
    return triples_perm_to_idx(c);
}

}  // namespace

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
    print_pno_convergence();
    outfile->Printf("  Inherited CCSD parameters are reported in the preceding DLPNO-CCSD header.\n");
    outfile->Printf("  Full-triples and inherited triples parameters:\n");
    outfile->Printf("    T_CUT_TNO                  = %6.3e \n", t_cut_tno);
    outfile->Printf("    T_CUT_TNO_FULL             = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_LEADING          = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_TAIL             = %6.3e \n", t_cut_tno_full);
    outfile->Printf("    T_CUT_TNO_PRE              = %6.3e \n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO           = %6.3e \n", T_CUT_DO_);
    outfile->Printf("    T_CUT_DO_PRE       = %6.3e \n", T_CUT_DO_PRE_);
    outfile->Printf("    T_CUT_MKN          = %6.3e \n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_MKN_PRE      = %6.3e \n", T_CUT_MKN_PRE_);
    outfile->Printf("    F_CUT_T                    = %6.3e \n", options_.get_double("F_CUT_T"));
    outfile->Printf("    T_CUT_ITER                 = %6.3e \n", options_.get_double("T_CUT_ITER"));
    outfile->Printf("    MIN_TNOS                   = %6d   \n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS     = %6d   \n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
    outfile->Printf("    TRIPLES_MICROITERATIONS    = %6d   \n", ccsdt_microiterations_);
    outfile->Printf("    DLPNO_CCSDT_DAMPING      = %6.3e \n", ccsdt_damping_);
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

// Limit the reusable projected cubes to 5% of the job budget. With less
// space, replay the same projection graph on demand for uncached sources.
static size_t xosv_cache_words(const std::vector<int>& ranks, size_t memory) {
    size_t words = 0;
    for (size_t n : ranks) words = checked_add_size(words, checked_mul_size(n, checked_mul_size(n, n)));
    return std::min(memory / (20 * sizeof(double)), checked_mul_size(3, words));
}

void DLPNOCCSDT::estimate_ccsdt_memory() {
    const auto density_words = plan_densities(3, lmotriplet_to_ribfs_, lmotriplet_to_lmos_);
    nthread_ = 1;
#ifdef _OPENMP
    nthread_ = Process::environment.get_n_threads();
#endif
    // The iterative (T) guess temporarily suppresses Lambda. Budget the later Lambda3 solve here.
    const bool solve_left = options_.get_bool("DLPNO_DO_LAMBDA") || onepdm_requested_;
    // swap_pair_space() has installed the large MP2 frame for (T).
    // The subsequent CCSDT iterations use the original small CC frame.
    const auto& rank = n_pno_large_.empty() ? n_pno_ : n_pno_large_;
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t nthreads = static_cast<size_t>(nthread_);

    size_t tno_basis_memory = 0;
    size_t triples_amplitude_memory = 0, triples_diis_words = 0, lambda3_words = 0;
    size_t inexpensive_df_memory = 0;
    size_t k_ovov_cache_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t triples_iteration_memory = 0;
    size_t triples_iteration_resident_memory = 0;
    const bool use_naf = options_.get_bool("DLPNO_NAF");
    size_t integral_workspace_per_thread = 0;
    size_t contraction_workspace_per_thread = 0;
    size_t lambda_qc_per_thread = 0;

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
        if (weak_triplets_[ijk]) continue;  // Only T3 and its basis survive for Fock coupling and (Q).
        if (diis_max_rank_ >= 3) triples_diis_words += RHFSpinSpace<3>::size(ntno);
        const auto [i, j, k] = ijk_to_i_j_k_[ijk];
        lambda3_words += RHFSpinSpace<3>::size(ntno, i == j ? 0 : j == k ? 1 : -1);

        // q_io/q_jo/q_ko and q_iv/q_jv/q_kv are always retained in core. q_ov and q_vv
        // are the two tensors controlled by DLPNO_CCSDT_DISK_INTS.
        inexpensive_df_memory += 3 * naux * (nlmo + ntno);
        k_ovov_cache_memory += 3 * ntno2;
        disk_eligible_df_memory += naux * nlmo * ntno + naux * ntno2;

        // T_n_ijk, contravariant T3, and the R3 tensor (T_iajbkc_ is already native Einsums).
        triples_iteration_memory += nlmo * ntno + 2 * ntno3;
        // R3 is iteration-local; T_n_ijk and U3 persist into a following
        // CCSDT(Q)/CCSDTQ stage and therefore belong in the inherited resident estimate.
        triples_iteration_resident_memory += nlmo * ntno + ntno3;

        const size_t integral_workspace =
            3 * naux * nlmo + 3 * naux * npao + naux * nlmo * ntno + naux * ntno2 +
            2 * naux * naux + nlmo * ntno + npao * npao +
            std::max({naux * nlmo * ntno, naux * ntno2, use_naf ? naf_workspace(naux) : 0});
        integral_workspace_per_thread = std::max(integral_workspace_per_thread, integral_workspace);

        // One contiguous U3 column permutation is formed at a time so the
        // subsequent contraction is always a GEMV.
        const size_t r1_workspace = ntno3 + 3 * ntno2 + 2 * ntno;
        const size_t r2_workspace =
            ntno3 + 14 * nlmo * ntno + 14 * ntno2 +
            6 * nlmo * ntno2;

        // R3 includes the long-permutation W tensors, short-permutation V tensors,
        // rho/chi intermediates, T_lm/K_ldme blocks, and T1-dressed DF work arrays.
        lambda_qc_per_thread = std::max(lambda_qc_per_thread, 3 * naux * ntno);
        const size_t r3_workspace =
            3 * ntno4 + 5 * nlmo2 * ntno2 + (24 + (lambda_requested_ ? t3_neighbor_slots + 1 : 0)) * ntno3 + 14 * nlmo * ntno2 +
            6 * nlmo2 * ntno + 3 * nlmo2 + 3 * naux * ntno2 +
            4 * naux * nlmo * ntno + 2 * naux * nlmo2 + 6 * naux * (nlmo + ntno) +
            static_cast<size_t>(basisset_->nbf()) * ntno;
        contraction_workspace_per_thread =
            std::max(contraction_workspace_per_thread, std::max(r1_workspace, std::max(r2_workspace, r3_workspace)));
    }

    size_t singles_words = 0;
    size_t doubles_words = 0, doubles_diis_words = 0;
    size_t projected_pair_singles_memory = 0;
    for (size_t i = 0; i < i_j_to_ij_.size(); ++i) {
        const int ii = i_j_to_ij_[i][i];
        singles_words += rank[ii];
    }
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t npno = rank[ij];
        doubles_words += npno * npno;
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_weak_[i][j] == -1) doubles_diis_words += npno * npno;
        projected_pair_singles_memory += lmopair_to_lmos_[ij].size() * npno;
    }

    // T1, R1, R2, Rn2, T_n_ij, and the thread-private R1/R2 accumulation buffers.
    const size_t lower_rank_iteration_memory =
        3 * singles_words + 2 * doubles_words + projected_pair_singles_memory +
        nthreads * (singles_words + doubles_words);

    // Schur freezes weak T2. Lambda2 includes every ordered pair, while
    // Lambda3 also exploits the i = j or j = k symmetry of the left moment.
    const int max_vecs = options_.get_int("DIIS_MAX_VECS");
    const size_t iteration_vector_words = singles_words + doubles_diis_words + triples_diis_words;
    const size_t diis_memory = diis_memory_words(iteration_vector_words, max_vecs);
    const size_t disk_workspace = diis_memory_words(iteration_vector_words, max_vecs, true);
    const size_t lambda_words = solve_left ? singles_words + doubles_words + (lambda_diis_max_rank_ >= 3 ? lambda3_words : 0) : 0;
    const size_t lambda_history = diis_memory_words(lambda_words, max_vecs);
    const size_t lambda_disk = diis_memory_words(lambda_words, max_vecs, true);
    const size_t lambda12 = solve_left ? estimate_lambda_memory(true, nthreads, false) : 0;

    // rho_dbck_contribution() uses one diagonal-PNO cube per occupied orbital.
    // It packs B_Q^{me} once and streams one npno^2 integral slice, rather than
    // retaining the former nlmo^2*npno^2 g_menf tensor.
    size_t rho_intermediate_memory = 0;
    size_t rho_workspace_per_thread = 0;
    for (size_t i = 0; i < i_j_to_ij_.size(); ++i) {
        const int ii = i_j_to_ij_[i][i];
        const size_t npno = rank[ii];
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

    // Bound the XOSV ranks by each spectator's PAO union. Only the overlaps persist.
    size_t shared_words = 0;
    if (options_.get_bool("DLPNO_SHARED_SPACES")) {
        std::vector<std::vector<int>> domains(i_j_to_ij_.size());
        for (size_t t = 0; t < ijk_to_i_j_k_.size(); ++t) {
            if (weak_triplets_[t]) continue;
            auto [i, j, k] = ijk_to_i_j_k_[t];
            for (int o : {i, j, k}) domains[o] = merge_lists(domains[o], lmotriplet_to_paos_[t]);
        }
        size_t workspace = 0;
        for (const auto& domain : domains) {
            const size_t n = domain.size();
            const size_t square = checked_mul_size(n, n), cube = checked_mul_size(square, n);
            if (options_.get_bool("DLPNO_SOURCE_RHO"))
                shared_words = checked_add_size(shared_words, checked_mul_size(solve_left ? 2 : 1, cube));
            workspace = std::max(workspace, checked_add_size(checked_mul_size(12, square), checked_mul_size(6, cube)));
        }
        for (size_t t = 0; t < ijk_to_i_j_k_.size(); ++t) {
            if (weak_triplets_[t]) continue;
            auto [i, j, k] = ijk_to_i_j_k_[t];
            for (int o : {i, j, k})
                shared_words = checked_add_size(shared_words, checked_mul_size(domains[o].size(), n_tno_[t]));
        }
        shared_words = checked_add_size(shared_words, checked_mul_size(nthreads, workspace));
        shared_words = checked_add_size(shared_words, xosv_cache_words(n_tno_, memory_));
    }
    if (options_.get_bool("DLPNO_SOURCE_RHO")) {
        size_t workspace = 0;
        for (size_t t = 0; t < ijk_to_i_j_k_.size(); ++t) {
            if (weak_triplets_[t]) continue;
            const size_t n = n_tno_[t], o = lmotriplet_to_lmos_[t].size();
            shared_words = checked_add_size(shared_words, 12 * o * n);
            workspace = std::max(workspace, o * n * (n + lmotriplet_to_ribfs_[t].size()) + 8 * n * n * n);
        }
        shared_words = checked_add_size(shared_words, workspace + rho_intermediate_memory);
    }
    size_t in_core_disk_eligible_df_memory = disk_ints_ ? 0 : disk_eligible_df_memory;
    ccsdt_disk_diis_ = false;
    lambda_disk_diis_ = false;

    const char* title = "DLPNO-CCSDT Memory Requirements";
    size_t required_memory;
    while (true) {
        const size_t common_memory = shared_words + density_words + ccsd_baseline_memory_doubles_ + tno_basis_memory +
                                     triples_amplitude_memory +
                                     inexpensive_df_memory + k_ovov_cache_memory +
                                     in_core_disk_eligible_df_memory;
        const size_t integral_peak = common_memory + nthreads * integral_workspace_per_thread;
        const size_t iteration_resident = common_memory + triples_iteration_memory + lower_rank_iteration_memory;
        const size_t right_workspace = rho_intermediate_memory + nthreads * contraction_workspace_per_thread;
        // The flattened disk buffers are released before the next residual build.
        const size_t right_peak = checked_add_size(iteration_resident + singles_words + (dynamic_damping_ ? singles_words : 0),
            ccsdt_disk_diis_ ? std::max({disk_workspace, right_workspace, ccsd_iteration_workspace_doubles_})
                             : checked_add_size(diis_memory, std::max(right_workspace, ccsd_iteration_workspace_doubles_)));
        // Dense reverse accumulation, packed Lambda3/Z3, rho and the two
        // lower-rank copies for the frozen Lambda3 microiteration contribution.
        const size_t lambda_amp_res_memory = solve_left ? triples_amplitude_memory + 2 * lambda3_words +
            2 * (singles_words + doubles_words) + 2 * rho_intermediate_memory : 0;
        const size_t lambda_diis_memory = lambda_disk_diis_ ? lambda_disk : lambda_history;
        const size_t lambda_workspace = nthreads * (contraction_workspace_per_thread + lambda_qc_per_thread);
        // Matthews (2020), Eq. (31). One packed Delta Lambda3 and the preconditioned U3,1.
        const size_t monitor = lambda_dynamic_damping_ ? lambda3_words + singles_words : 0;
        const size_t lambda_peak = solve_left ? checked_add_size(common_memory + triples_iteration_resident_memory +
            lambda_amp_res_memory + lambda12 + monitor, lambda_disk_diis_ ? std::max(lambda_disk, lambda_workspace)
                                                                       : checked_add_size(lambda_history, lambda_workspace)) : 0;
        lambda_peak_words_ = lambda_peak;
        const size_t iteration_peak = std::max(right_peak, lambda_peak);
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line("Inherited DLPNO-CCSD baseline estimate", ccsd_baseline_memory_doubles_);
        print_memory_line("Inherited CCSD iteration workspace", ccsd_iteration_workspace_doubles_);
        print_memory_line("Inherited DLPNO-CCSD peak estimate", ccsd_peak_memory_doubles_);
        print_memory_line("TNO transforms and orbital energies", tno_basis_memory);
        print_memory_line("(T) triples amplitudes", triples_amplitude_memory);
        print_memory_line("Always-in-core CCSDT DF integrals", inexpensive_df_memory);
        print_memory_line("Shared T3-to-R1/R2 exchange cache", k_ovov_cache_memory);
        print_memory_line("In-core disk-eligible CCSDT integrals", in_core_disk_eligible_df_memory);
        print_memory_line("CCSDT amplitudes/intermediates", triples_iteration_memory);
        print_memory_line("Lower-rank amplitudes/residual buffers", lower_rank_iteration_memory);
        print_memory_line("One DIIS vector (dense doubles bound)", iteration_vector_words);
        print_memory_line(ccsdt_disk_diis_ ? "Disk DIIS workspace" : "ComputeGraph DIIS upper bound",
                          ccsdt_disk_diis_ ? disk_workspace : diis_memory);
        if (solve_left) {
            print_memory_line("Lambda1/2 intermediates and workspace", lambda12);
            print_memory_line("Lambda3 amplitudes/residual/densities", lambda_amp_res_memory);
            print_memory_line(lambda_disk_diis_ ? "Lambda3 DIIS working buffer (on-disk)"
                                                : "Lambda3 DIIS upper bound (in-core)",
                              lambda_diis_memory);
        }
        if (shared_words) print_memory_line("Source rho and XOSV workspace (upper bound)", shared_words);
        print_memory_line("rho_dbck cross-domain intermediates", rho_intermediate_memory);
        print_memory_line("Integral workspace per thread (" + std::to_string(nthreads) + ")",
                          integral_workspace_per_thread);
        print_memory_line("Contraction workspace per thread (" + std::to_string(nthreads) + ")",
                          contraction_workspace_per_thread);
        print_memory_line("Estimated integral-build peak", integral_peak);
        print_memory_line("Estimated CCSDT-iteration peak", right_peak);
        if (solve_left) {
            print_memory_line("Estimated Lambda-CCSDT peak", lambda_peak);
        }
        outfile->Printf("    %-52s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);
        required_memory = std::max(integral_peak, iteration_peak);
        if (!toggle_memory_ || required_memory <= 0.9 * memory_ / sizeof(double)) break;
        if (!lambda_disk_diis_ && lambda_disk < lambda_history && lambda_peak > 0.9 * memory_ / sizeof(double)) {
            outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
            outfile->Printf("    Switching Lambda3 DIIS history to disk...\n");
            lambda_disk_diis_ = true;
            title = "Updated DLPNO-CCSDT Memory Requirements";
            continue;
        }
        if (!ccsdt_disk_diis_ && disk_workspace < diis_memory) {
            outfile->Printf("    Switching CCSDT DIIS history to disk...\n");
            ccsdt_disk_diis_ = true;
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

    if (required_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf("  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDT algorithm.");
    }

    ccsdt_resident_memory_doubles_ =
        shared_words + density_words + ccsd_baseline_memory_doubles_ + tno_basis_memory + triples_amplitude_memory +
        inexpensive_df_memory + k_ovov_cache_memory +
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
    build_density_sources();

    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Three-center quantities
    q_io_.clear();
    q_io_.resize(n_lmo_triplets);
    q_jo_.clear();
    q_jo_.resize(n_lmo_triplets);
    q_ko_.clear();
    q_ko_.resize(n_lmo_triplets);

    q_iv_.clear();
    q_iv_.resize(n_lmo_triplets);
    q_jv_.clear();
    q_jv_.resize(n_lmo_triplets);
    q_kv_.clear();
    q_kv_.resize(n_lmo_triplets);

    q_ov_.clear();
    q_ov_.resize(n_lmo_triplets);
    q_vv_.clear();
    q_vv_.resize(n_lmo_triplets);
    K_ovov_tno_cache_.clear();
    K_ovov_tno_cache_.resize(n_lmo_triplets);

    size_t naf_in = 0, naf_out = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : naf_in, naf_out)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];

        // => Compute all necessary integrals <= //

        // number of auxiliary functions in the triplet domain
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();
        // number of LMOs in the triplet domain
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        // number of PAOs in the triplet domain (before removing linear dependencies)
        const int npao_ijk = lmotriplet_to_paos_[ijk].size();

        Tensor<double, 2> q_io_raw("(Q_ijk | m i) raw", naux_ijk, nlmo_ijk);
        Tensor<double, 2> q_jo_raw("(Q_ijk | m j) raw", naux_ijk, nlmo_ijk);
        Tensor<double, 2> q_ko_raw("(Q_ijk | m k) raw", naux_ijk, nlmo_ijk);

        Tensor<double, 2> q_iv_pao("(Q_ijk | i u) raw", naux_ijk, npao_ijk);
        Tensor<double, 2> q_jv_pao("(Q_ijk | j u) raw", naux_ijk, npao_ijk);
        Tensor<double, 2> q_kv_pao("(Q_ijk | k u) raw", naux_ijk, npao_ijk);

        const std::string q_ov_name = "(Q_ijk | m a) " + std::to_string(ijk);
        const std::string q_vv_name = "(Q_ijk | a b) " + std::to_string(ijk);

        Tensor<double, 3> q_ov_raw(q_ov_name + " raw", naux_ijk, nlmo_ijk, ntno_ijk);
        Tensor<double, 3> q_vv_raw(q_vv_name + " raw", naux_ijk, ntno_ijk, ntno_ijk);

        Tensor<double, 2> q_ov_tmp("q_ov_tmp", nlmo_ijk, npao_ijk);
        Tensor<double, 2> q_vv_tmp("q_vv_tmp", npao_ijk, npao_ijk);
        const size_t ov_slice_bytes = static_cast<size_t>(nlmo_ijk) * ntno_ijk * sizeof(double);
        const size_t vv_slice_bytes = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);

        for (int q_ijk = 0; q_ijk < naux_ijk; q_ijk++) {
            const int q = lmotriplet_to_ribfs_[ijk][q_ijk];
            const int centerq = ribasis_->function_to_center(q);

            // Cheaper Integrals
            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(q_io_raw, q_ijk, qij_[q], lmo_dense[i], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_iv_pao, q_ijk, qia_[q], lmo_dense[i], lmotriplet_to_paos_[ijk], pao_dense);
            gather_df_row(q_jo_raw, q_ijk, qij_[q], lmo_dense[j], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_jv_pao, q_ijk, qia_[q], lmo_dense[j], lmotriplet_to_paos_[ijk], pao_dense);
            gather_df_row(q_ko_raw, q_ijk, qij_[q], lmo_dense[k], lmotriplet_to_lmos_[ijk], lmo_dense);
            gather_df_row(q_kv_pao, q_ijk, qia_[q], lmo_dense[k], lmotriplet_to_paos_[ijk], pao_dense);

            // More expensive integrals
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l = lmotriplet_to_lmos_[ijk][l_ijk];
                gather_df_row(q_ov_tmp, l_ijk, qia_[q], lmo_dense[l], lmotriplet_to_paos_[ijk], pao_dense);
            }
            auto q_ov_tno = tensor_gemm<false, false>(q_ov_tmp, X_tno_[ijk], "q_ov_tno");
            ::memcpy(&q_ov_raw(q_ijk, 0, 0), q_ov_tno.data(), ov_slice_bytes);

            gather_df_uv(q_vv_tmp, qab_[q], riatom_to_pao_pairs_dense_[centerq], riatom_to_paos_ext_dense_[centerq],
                         lmotriplet_to_paos_[ijk], lmotriplet_to_paos_[ijk]);
            auto q_vv_tno = tensor_overlap(X_tno_[ijk], q_vv_tmp, X_tno_[ijk], "q_vv_tno");
            ::memcpy(&q_vv_raw(q_ijk, 0, 0), q_vv_tno.data(), vv_slice_bytes);

        } // end q_ijk

        // Whiten with Cholesky L^{-1} or (P|Q)^{-1/2} before NAF compression,
        // and build the shared T3-to-R1/R2 exchange cache.
        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmotriplet_to_ribfs_[ijk], lmotriplet_to_ribfs_[ijk]);

        auto q_iv_tno = tensor_gemm<false, false>(q_iv_pao, X_tno_[ijk], "q_iv_tno");
        auto q_jv_tno = tensor_gemm<false, false>(q_jv_pao, X_tno_[ijk], "q_jv_tno");
        auto q_kv_tno = tensor_gemm<false, false>(q_kv_pao, X_tno_[ijk], "q_kv_tno");

        auto* df = tuple_density_block(3, ijk);
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inverse_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            if (df && df->metric) df->metric->factor = metric_inverse_sqrt;
            q_io_[ijk] = Tensor<double, 2>("(Q_ijk | m i)", naux_ijk, nlmo_ijk);
            q_jo_[ijk] = Tensor<double, 2>("(Q_ijk | m j)", naux_ijk, nlmo_ijk);
            q_ko_[ijk] = Tensor<double, 2>("(Q_ijk | m k)", naux_ijk, nlmo_ijk);
            q_iv_[ijk] = Tensor<double, 2>("(Q_ijk | i a)", naux_ijk, ntno_ijk);
            q_jv_[ijk] = Tensor<double, 2>("(Q_ijk | j b)", naux_ijk, ntno_ijk);
            q_kv_[ijk] = Tensor<double, 2>("(Q_ijk | k c)", naux_ijk, ntno_ijk);
            q_ov_[ijk] = Tensor<double, 3>(q_ov_name, naux_ijk, nlmo_ijk, ntno_ijk);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_name, naux_ijk, ntno_ijk, ntno_ijk);

            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_io_raw, 0.0, &q_io_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_jo_raw, 0.0, &q_jo_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_ko_raw, 0.0, &q_ko_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_iv_tno, 0.0, &q_iv_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_jv_tno, 0.0, &q_jv_[ijk]);
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_kv_tno, 0.0, &q_kv_[ijk]);

            const TensorView<double, 2> q_ov_raw_2d(
                const_cast<double*>(q_ov_raw.data()),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(nlmo_ijk) * ntno_ijk});
            TensorView<double, 2> q_ov_2d(
                q_ov_[ijk].data(),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(nlmo_ijk) * ntno_ijk});
            cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_ov_raw_2d, 0.0, &q_ov_2d);

            const TensorView<double, 2> q_vv_raw_2d(
                const_cast<double*>(q_vv_raw.data()),
                Dim<2>{static_cast<size_t>(naux_ijk), static_cast<size_t>(ntno_ijk) * ntno_ijk});
            TensorView<double, 2> q_vv_2d(
                q_vv_[ijk].data(),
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
            q_io_[ijk] = std::move(q_io_raw);
            q_jo_[ijk] = std::move(q_jo_raw);
            q_ko_[ijk] = std::move(q_ko_raw);
            q_iv_[ijk] = std::move(q_iv_tno);
            q_jv_[ijk] = std::move(q_jv_tno);
            q_kv_[ijk] = std::move(q_kv_tno);
            q_ov_[ijk] = std::move(q_ov_raw);
            q_vv_[ijk] = std::move(q_vv_raw);
        }

        if (use_naf) {
            naf_in += q_vv_[ijk].dim(0);
            naf_out += compress_tuple_naf(
                {&q_io_[ijk], &q_jo_[ijk], &q_ko_[ijk],
                 &q_iv_[ijk], &q_jv_[ijk], &q_kv_[ijk]},
                q_ov_[ijk], q_vv_[ijk], t_cut_naf, df ? &df->naf : nullptr);
        }

        // These three exchange matrices are used independently by the T3 -> R1
        // and T3 -> R2 passes, but neither the DF factors nor the TNO basis changes
        // during an iteration. Build them once here and share the cache.
        auto& K_cache = K_ovov_tno_cache_[ijk];
        K_cache[0] = Tensor<double, 2>("K_ivjv", ntno_ijk, ntno_ijk);
        K_cache[1] = Tensor<double, 2>("K_ivkv", ntno_ijk, ntno_ijk);
        K_cache[2] = Tensor<double, 2>("K_jvkv", ntno_ijk, ntno_ijk);
        cg::gemm<true, false>(1.0, q_iv_[ijk], q_jv_[ijk], 0.0, &K_cache[0]);
        cg::gemm<true, false>(1.0, q_iv_[ijk], q_kv_[ijk], 0.0, &K_cache[1]);
        cg::gemm<true, false>(1.0, q_jv_[ijk], q_kv_[ijk], 0.0, &K_cache[2]);

        if (disk_ints_) {
            tno_ints_etn_.write("qov_" + std::to_string(ijk), q_ov_[ijk]);
            tno_ints_etn_.write("qvv_" + std::to_string(ijk), q_vv_[ijk]);
            q_ov_[ijk] = Tensor<double, 3>(q_ov_name, 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_name, 0, 0, 0);
        }
    } // end ijk

    if (naf_in) outfile->Printf("    T3 joint NAF auxiliary rows: %zu -> %zu\n", naf_in, naf_out);
    fold_naf_sources(3);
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

// Transpose of t_l^a(ijk) = sum_p S_{ap}(ijk,ll) t_l^p(ll).
void DLPNOCCSD::add_triplet_singles_row(const Tensor<double, 2>& S, const Tensor<double, 2>& dT_n,
                                         int l, Tensor<double, 1>& Z) const {
    Tensor<double, 1> z1("z1", Z.dim(0));
    cg::einsum("p <- ap ; a", &z1, S, dT_n(l, All));
#ifdef _OPENMP
    omp_lock_t* lock = triples_striped_locks().for_ptr(Z.data());
    omp_set_lock(lock);
#endif
    cg::axpy(1.0, z1, &Z);
#ifdef _OPENMP
    omp_unset_lock(lock);
#endif
}

void DLPNOCCSDT::accumulate_lambda3_local(Tensor<double, 3>& Z, const Tensor<double, 3>& contribution, double scale) {
    if (!Z.size()) return;
#ifdef _OPENMP
    omp_lock_t* lock = triples_striped_locks().for_ptr(Z.data());
    omp_set_lock(lock);
    cg::axpy(scale, contribution, &Z);
    omp_unset_lock(lock);
#else
    cg::axpy(scale, contribution, &Z);
#endif
}

Lambda3Projection::Lambda3Projection() : DlpnoSymbolicGraph("lambda3_projection") {
    // Transpose the three overlap factors of Eqs. (91)-(96). The source
    // can be a diagonal PNO domain or another triplet, with a different rank.
    auto& cIJ = graph.scratch<double, 3>("cIJ", 1, 1, 1);
    auto& bcI = graph.scratch<double, 3>("bcI", 1, 1, 1);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("cIJ <- Kc ; IJK", &cIJ, overlap, source);
        cg::einsum("bcI <- Jb ; cIJ", &bcI, overlap, cIJ);
        cg::einsum("abc <- Ia ; bcI", &destination, overlap, bcI);
    }
    graph.annotate_dims(source, {"old", "old", "old"});
    graph.annotate_dims(overlap, {"old", "new"});
    graph.annotate_dims(destination, {"new", "new", "new"});
    finalize_symbolic();
}

const Tensor<double, 3>& Lambda3Projection::run(const Tensor<double, 3>& density, const Tensor<double, 2>& S) {
    const auto n = S.dim(1);
    projected.resize(n, n, n);
    if (n && density.size()) {
        execute_bound("source", density, "overlap", S, "destination", projected);
    } else {
        projected.zero();
    }
    return projected;
}

void DLPNOCCSDT::accumulate_lambda3(std::optional<Lambda3Projection>& projection, Tensor<double, 3>& Z,
                                    const Tensor<double, 3>& density, const Tensor<double, 2>& overlap,
                                    int i, int j, int k, double scale, bool mixed_spin) {
    if (!Z.size() || !density.size()) return;
    if (!projection) projection.emplace();
    auto& work = *projection;
    const auto n = Z.dim(0);
    const auto& projected = work.run(density, overlap);

    // Apply the inverse occupied permutation before acquiring the target lock.
    // Only mixed spin restricts permutations to the like-spin pair.
    const char* order = mixed_spin ? (i > j ? "bac" : "abc") : triples_perm_order(i, j, k);
    if (std::string_view(order) == "abc") {
        accumulate_lambda3_local(Z, projected, scale);
    } else {
        work.permuted.resize(n, n, n);
        cg::permute(cg::PermuteFormatString(std::string(order) + " <- abc"), 0.0, &work.permuted, scale, projected);
        accumulate_lambda3_local(Z, work.permuted, 1.0);
    }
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
                               std::array<const Matrix*, 3> Q_c, std::array<const Quartet*, 2> T_lm,
                               std::array<const Quartet*, 2> K_ldme)
    : s(spin), nspin(spins), o(F_ld.dim(0)), v(F_ld.dim(1)), naux(Q_ov.dim(0)), pos(positions),
      Qov(Q_ov), Qvv(Q_vv), Fld(F_ld), Qio(Q_io), Qc(Q_c), T(T_lm), K(K_ldme),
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
        dQc[p] = Matrix("dQ_c", naux, v);
        dQc[p].zero();
        dFli[p].zero();
    }
    for (int t = 0; t < nspin; ++t) {
        dT[t] = Quartet("dT_lm", o, o, v, v);
        dT[t].zero();
    }
}

// Qc = Qiv(k) + sum_u Qov(u) T_mk(ut) occurs in both rho blocks.
// RHF replaces the spin sum with U_mk = 2 T_mk - T_mk^T.
// Collect both rho derivatives first. The ring contribution to dQiv is
// independent of the T2 dressing and must not feed back through this term.
void TriplesAdjoint::reverse_dressed_virtual(std::vector<TriplesAdjoint>& spins) {
    for (int k = 0; k < 3; ++k) {
        cg::axpy(1.0, dQc[k], &dQiv[k]);
        for (auto& u : spins) {
            auto dt = u.dT[s](All, pos[k], All, All);
            if (nspin == 1) {
                cg::einsum("mec <- Qme ; Qc", 1.0, &dt,  2.0, u.Qov, dQc[k]);
                cg::einsum("mce <- Qme ; Qc", 1.0, &dt, -1.0, u.Qov, dQc[k]);
            } else {
                cg::einsum("mec <- Qme ; Qc", 1.0, &dt, 1.0, u.Qov, dQc[k]);
            }
        }
    }
}

// Eq. (101). Only the direct and first exchange terms carry A(bc).
void TriplesAdjoint::rho_particle(int k, Cube& D, TriplesAdjoint& t) {
    const bool same = nspin == 2 && s == t.s;
    const auto T_lk = (*T[t.s])(All, pos[k], All, All);
    auto dT_lk = dT[t.s](All, pos[k], All, All);

    Tensor<double, 3> K_lmd("K_lmd", o, o, v);
    Tensor<double, 3> K_lmd_adj("K_lmd_adj", o, o, v);
    cg::einsum("ld <- dbc ; lbc", 1.0, &dFld, -1.0, D, T_lk);
    cg::einsum("lbc <- dbc ; ld", 1.0, &dT_lk, -1.0, D, Fld);
    cg::einsum("lmd <- Qld ; Qm", &K_lmd, Qov, *t.Qio[k]);
    cg::einsum("lmbc <- lmd ; dbc", 1.0, &dT[t.s], 1.0, K_lmd, D);
    cg::einsum("lmd <- dbc ; lmbc", &K_lmd_adj, D, *T[t.s]);
    cg::einsum("Qm <- lmd ; Qld", 1.0, &t.dQio[k], 1.0, K_lmd_adj, Qov);

    // The raw D has already supplied the diagonal PNO source. Keep A(bc)D
    // for both the direct contraction and the deferred same-spin exchange.
    if (same) {
        Cube D_bc("D_bc", v, v, v);
        cg::permute("dbc <- dcb", 0.0, &D_bc, 1.0, D);
        cg::axpy(-1.0, D_bc, &D);
    }
    cg::einsum("Qc <- dbc ; Qdb", 1.0, &t.dQc[k], 1.0, D, Qvv);
    cg::einsum("Qdb <- dbc ; Qc", 1.0, &dQvv, 1.0, D, *t.Qc[k]);
}

// Reverse the factorized exchange of Eq. (101) as in TripletMainGraph.
// K(d,b,l,e) = sum_Q Qov(Q,l,d) Qvv(Q,e,b) is independent of the occupied
// position k. Sum its adjoint over k before returning to the auxiliary basis.
void TriplesAdjoint::rho_exchange(const std::array<const Cube*, 3>& D, const HoleSources& holes, TriplesAdjoint& t) {
    if (!D[0] && !D[1] && !D[2]) return;
    const bool mixed = nspin == 2 && s != t.s;
    // Overwrite K with its derivative. Bound the tile by the old per-worker
    // exchange scratch (two v^3 cubes for like spin, four otherwise).
    const int block = nspin == 2 && !mixed ? 2 : 4;
    Quartet K_dble("K_dble", v, v, std::min(o, block), v);
    for (int l = 0; l < o; l += block) {
        const int end = std::min(l + block, o);
        const einsums::Range rows{l, end};
        const auto Qld = Qov(All, rows, All);
        K_dble.resize(v, v, end - l, v);
        // RHF combines the two exchanges. RO same spin already carries A(bc).
        // The second mixed-spin exchange uses the opposite-spin Qvv.
        for (int leg = 0; leg <= mixed; ++leg) {
            auto& u = leg == 0 ? *this : t;
            cg::einsum("dble <- Qld ; Qeb", &K_dble, Qld, u.Qvv);
            for (int k = 0; k < 3; ++k) {
                if (!D[k]) continue;
                auto dT_lk = dT[t.s](rows, pos[k], All, All);
                if (leg == 0) cg::einsum("lec <- dble ; dbc", 1.0, &dT_lk, -1.0, K_dble, *D[k]);
                if (leg == 1 || nspin == 1) cg::einsum("lce <- dble ; dcb", 1.0, &dT_lk, -1.0, K_dble, *D[k]);
            }
            // Eq. (102) uses the same integral with the Qvv spin of k.
            // rho(ljck) += K(e,c,l,d) T(jk,e,d). Accumulate the transpose
            // before recycling K. For mixed spin this is the second leg.
            if (&u == &t) {
                for (int j = 0; j < 3; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        if (!holes[j][k]) continue;
                        auto dT_jk = dT[t.s](pos[j], pos[k], All, All);
                        const auto D_lc = (*holes[j][k])(rows, All);
                        cg::einsum("ed <- ecld ; lc", 1.0, &dT_jk, 1.0, K_dble, D_lc);
                    }
                }
            }
            K_dble.zero();
            if (&u == &t) {
                for (int j = 0; j < 3; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        if (!holes[j][k]) continue;
                        const auto T_jk = (*T[t.s])(pos[j], pos[k], All, All);
                        const auto D_lc = (*holes[j][k])(rows, All);
                        cg::einsum("ecld <- lc ; ed", 1.0, &K_dble, 1.0, D_lc, T_jk);
                    }
                }
            }
            for (int k = 0; k < 3; ++k) {
                if (!D[k]) continue;
                const auto T_lk = (*T[t.s])(rows, pos[k], All, All);
                if (leg == 0) cg::einsum("dble <- dbc ; lec", 1.0, &K_dble, -1.0, *D[k], T_lk);
                if (leg == 1 || nspin == 1) cg::einsum("dble <- dcb ; lce", 1.0, &K_dble, -1.0, *D[k], T_lk);
            }
            cg::einsum("Qeb <- Qld ; dble", 1.0, &u.dQvv, 1.0, Qld, K_dble);
        }
    }
}

// Eq. (102). For equal spins the direct and exchange terms are antisymmetric in j,k.
void TriplesAdjoint::rho_hole(int j, int k, const Matrix& D, TriplesAdjoint& t) {
    const bool same = nspin == 2 && s == t.s;
    const auto T_jm = (*T[t.s])(pos[j], All, All, All);
    auto dT_jm = dT[t.s](pos[j], All, All, All);

    Cube D_Qdc("D_Qdc", naux, v, v);
    // The T_jk/Qvv derivative is accumulated with Eq. (101) in rho_exchange.
    cg::einsum("Qdc <- Qld ; lc", &D_Qdc, Qov, D);
    for (int swap = 0; swap <= same; ++swap) {
        const int p = swap ? k : j, q = swap ? j : k;
        const double sign = swap ? -1.0 : 1.0;
        const auto t_mq = (*T[t.s])(All, pos[q], All, All);
        auto dt_mq = dT[t.s](All, pos[q], All, All);
        cg::einsum("Qc <- Ql ; lc", 1.0, &t.dQc[q], sign, *Qio[p], D);
        cg::einsum("Ql <- lc ; Qc", 1.0, &dQio[p], sign, D, *t.Qc[q]);
        cg::einsum("Qm <- Qdc ; mdc", 1.0, &dQio[p], -sign, D_Qdc, t_mq);
        cg::einsum("mdc <- Qdc ; Qm", 1.0, &dt_mq, -sign, D_Qdc, *Qio[p]);
        if (!same) {
            cg::einsum("Qm <- Qdc ; mdc", 1.0, &t.dQio[k], -1.0, D_Qdc, T_jm);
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
    auto dT_im = dT[t.s](pos[i], All, All, All);
    cg::einsum("Ql <- lda ; Qda", 1.0, &dQio[i], 1.0, exchange, t.Qvv);
    cg::einsum("Qda <- lda ; Ql", 1.0, &t.dQvv, 1.0, exchange, *Qio[i]);
    // The same-spin RO ring already contains this exchange in the direct block.
    if (!(nspin == 2 && s == t.s)) {
        cg::einsum("mea <- lda ; lemd", 1.0, &dT_im, -1.0, exchange, *K[t.s]);
    }
}

void TriplesAdjoint::direct_ring(int i, const Cube& direct, TriplesAdjoint& t) {
    auto dT_mi = dT[0](All, pos[i], All, All);
    auto dT_is = t.dT[s](pos[i], All, All, All);
    auto dT_ib = t.dT[nspin == 2 ? (1 - s) : 0](pos[i], All, All, All);
    cg::einsum("Qa <- lad ; Qld", 1.0, &t.dQiv[i], 1.0, direct, Qov);
    if (nspin == 1) {
        cg::einsum("mea <- lad ; lemd", 1.0, &dT_mi, -1.0, direct, *K[0]);
        cg::einsum("mea <- lad ; ldme", 1.0, &dT_mi,  2.0, direct, *K[0]);
        cg::einsum("mae <- lad ; ldme", 1.0, &dT_mi, -1.0, direct, *K[0]);
    } else {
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
    Cube dQma("dQ_ma", naux, o, v);
    Cube dQlm("dQ_lm", naux, o, o);
    Matrix dQa("dQ_a", naux, v);
    for (int t = 0; t < nspin; ++t) {
        cg::einsum("lmae <- ad ; ldme", 1.0, &dT[t], -weight, dFad, *K[t]);
        if (nspin == 1) cg::einsum("lmea <- ad ; ldme", 1.0, &dT[t], 1.0, dFad, *K[t]);
    }
    for (int p = 0; p < 3; ++p) {
        auto dTi = dTn(pos[p], All);
        const auto Tn_p = Tn(pos[p], All);
        for (int t = 0; t < nspin; ++t) {
            auto dT_im = dT[t](pos[p], All, All, All);
            cg::einsum("mde <- l ; ldme", 1.0, &dT_im, weight, dFli[p], *K[t]);
            if (nspin == 1) cg::einsum("med <- l ; ldme", 1.0, &dT_im, -1.0, dFli[p], *K[t]);
        }
        cg::einsum("ld <- l ; d", 1.0, &dFld, 1.0, dFli[p], Tn_p);
        cg::einsum("d <- l ; ld", 1.0, &dTi, 1.0, dFli[p], Fld);
        cg::einsum("Q <- Ql ; l", 1.0, &dGamma, weight, *Qio_bare[p], dFli[p]);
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
    cg::einsum("Qma <- Qmd ; ad", &dQma, Qov, dFad);
    cg::einsum("Qlm <- ld ; Qmd", &dQlm, dFld, Qov);
    cg::einsum("me <- Qma ; Qae", 1.0, &dTn, -1.0, dQma, Qvv_bare);
    cg::einsum("me <- Qlm ; Qle", 1.0, &dTn, -1.0, dQlm, Qov);
}

void DLPNOCCSDT::compute_lambda3(const std::vector<Tensor<double, 1>>& lambda_ia,
                                 const std::vector<Tensor<double, 2>>& lambda_iajb,
                                 const std::vector<Tensor<double, 1>>& lambda_iajbkc,
                                 std::vector<Tensor<double, 3>>& Z_iajbkc, Lambda3Intermediates<1>* lambda3_ints) {
    // Eq. (90) is self-adjoint. Apply it once per pair before the TNO projections.
    std::vector<Tensor<double, 2>> L_iajb(ij_to_i_j_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < static_cast<int>(ij_to_i_j_.size()); ++ij) {
        const int ji = ij_to_ji_[ij];
        const int v = n_pno_[ij];
        L_iajb[ij] = Tensor<double, 2>("L_iajb_sym", v, v);
        Tensor<double, 2> L(lambda_iajb[ij]);
        cg::permute("ba <- ab", 1.0, &L, 1.0, lambda_iajb[ji]);
        cg::permute("ab <- ab", 0.0, &L_iajb[ij], 2.0 / 3.0, L);
        cg::permute("ba <- ab", 1.0, &L_iajb[ij], 1.0 / 3.0, L);
    }
    timer_on("DLPNO Lambda : L3 from L1/L2");
    contract_triples_doubles(nullptr, lambda_ia, L_iajb, &Z_iajbkc);
    timer_off("DLPNO Lambda : L3 from L1/L2");
    timer_on("DLPNO Lambda : R3 adjoint");
    compute_R_iajbkc(Z_iajbkc, {}, &lambda_iajbkc, lambda3_ints);
    timer_off("DLPNO Lambda : R3 adjoint");

    // Same redundant-direction removal as for the right triples, plus
    // projection onto the symmetric subspace (a <-> b for i == j, b <-> c for
    // j == k) so reverse-mode accumulation on unique triplets stays exact.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_.size()); ++ijk) {
        if (weak_triplets_[ijk]) continue;
        const auto [i, j, k] = ijk_to_i_j_k_[ijk];
        const int n = n_tno_[ijk];
        Tensor<double, 3>& Z = Z_iajbkc[ijk];
        if (i == j || j == k) {
            Tensor<double, 3> Z_sym("Z_sym", n, n, n);
            cg::permute("abc <- abc", 0.0, &Z_sym, 0.5, Z);
            if (i == j) {
                cg::permute("abc <- bac", 1.0, &Z_sym, 0.5, Z);
            } else {
                cg::permute("abc <- acb", 1.0, &Z_sym, 0.5, Z);
            }
            cg::axpby(1.0, Z_sym, 0.0, &Z);
        }
        auto Z_proj = triples_spin_desummation(triples_spin_summation(Z));
        cg::axpby(1.0, Z_proj, 0.0, &Z);
    }
}

void DLPNOCCSDT::compute_R_ia_triples(std::vector<Tensor<double, 1>>& R_ia,
                                      std::vector<std::vector<Tensor<double, 1>>>& R_ia_buffer) {

    const size_t naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);
    prime_tensor_liveness_tokens(U_iajbkc_);
    prime_tensor_liveness_tokens(q_ov_);
    prime_tensor_liveness_tokens(q_vv_);
    prime_tensor_liveness_tokens(T_n_ijk_);

    // Add the canonical T3 term of manuscript Eq. (32)
    // in its domain-projected form, Eq. (80) and Algorithm 1.

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (size_t i = 0; i < naocc; ++i) {
            R_ia_buffer[thread][i].zero();
        } // end thread
    } // end i

    // Loop over unique triplets as prescribed by DLPNO-CCSDT Algorithm 1.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk] || !U_iajbkc_[ijk].size()) continue;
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
            auto S_ijk_ii = tensor_overlap(
                X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[ii]),
                X_pno_[ii], "S_ijk_ii");
            cg::einsum("p <- ap ; a", 1.0, &R_ia_buffer[thread][out_i], 1.0, S_ijk_ii, R_ia_cont[perm_idx]);
        }

    } // end ijk

    // Flush buffers
#pragma omp parallel for
    for (int i = 0; i < static_cast<int>(naocc); ++i) {
        R_ia[i].zero();
        for (int thread = 0; thread < nthread_; ++thread) {
            cg::axpy(1.0, R_ia_buffer[thread][i], &R_ia[i]);
        } // end thread
    } // end i
}

void DLPNOCCSDT::compute_R_iajb_triples(std::vector<Tensor<double, 2>>& R_iajb, std::vector<Tensor<double, 2>>& Rn_iajb,
                                        std::vector<std::vector<Tensor<double, 2>>>& R_iajb_buffer, bool source_only) {

    const size_t n_lmo_pairs = ij_to_i_j_.size();

    // Start from the CCSD part, then add the canonical T3 terms of manuscript Eq. (33)
    // and apply Eq. (34) through the local contractions in Eqs. (87)-(90), Algorithm 2.
    // Matthews (2020), Eqs. (27),(30): isolate the linear T3 contribution
    // at fixed T1. Never subtract two nearly equal full CCSDT residuals.
    if (source_only) {
        for (auto& R : R_iajb) R.zero();
    } else {
        DLPNOCCSD::compute_R_iajb(R_iajb, Rn_iajb);
    }

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij].zero();
        } // end thread
    } // end i

    contract_triples_doubles(&R_iajb_buffer, {}, {}, nullptr);
    // Apply the spin-adapted pair permutation of DLPNO Eq. (90), corresponding to
    // the canonical permutation operator in Eq. (34), while flushing the buffers.
#pragma omp parallel for
    for (int ij = 0; ij < static_cast<int>(n_lmo_pairs); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_weak_[i][j] != -1) continue;
        const int ji = ij_to_ji_[ij];
        for (int thread = 0; thread < nthread_; ++thread) {
            cg::permute("ab <- ab", 1.0, &R_iajb[ij], 2.0 / 3.0, R_iajb_buffer[thread][ij]);
            cg::permute("ab <- ba", 1.0, &R_iajb[ij], 2.0 / 3.0, R_iajb_buffer[thread][ji]);
            cg::permute("ab <- ba", 1.0, &R_iajb[ij], 1.0 / 3.0, R_iajb_buffer[thread][ij]);
            cg::permute("ab <- ab", 1.0, &R_iajb[ij], 1.0 / 3.0, R_iajb_buffer[thread][ji]);
        } // end thread
    } // end ij
}

// Share the T1-dressed integrals and overlap construction in both directions.
void DLPNOCCSDT::contract_triples_doubles(std::vector<std::vector<Tensor<double, 2>>>* R_iajb_buffer,
                                          const std::vector<Tensor<double, 1>>& lambda_ia,
                                          const std::vector<Tensor<double, 2>>& lambda_iajb,
                                          std::vector<Tensor<double, 3>>* Z_iajbkc) {
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    prime_tensor_liveness_tokens(U_iajbkc_);
    prime_tensor_liveness_tokens(q_io_);
    prime_tensor_liveness_tokens(q_jo_);
    prime_tensor_liveness_tokens(q_ko_);
    prime_tensor_liveness_tokens(q_iv_);
    prime_tensor_liveness_tokens(q_jv_);
    prime_tensor_liveness_tokens(q_kv_);
    prime_tensor_liveness_tokens(q_ov_);
    prime_tensor_liveness_tokens(q_vv_);
    prime_tensor_liveness_tokens(T_n_ijk_);
    // Loop over unique triplets as prescribed by DLPNO-CCSDT Algorithm 2.
#pragma omp parallel
    {
    TripletDoublesDfIntGraph df_int_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk] || !U_iajbkc_[ijk].size()) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        const int naux_ijk = static_cast<int>(q_io_[ijk].dim(0));
        const int ntno_ijk = n_tno_[ijk];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Buffers
        Tensor<double, 2> R_iajb_cont_a("R_iajb_cont_a", ntno_ijk, ntno_ijk);
        Tensor<double, 3> R_iajb_cont_b("R_iajb_cont_b", nlmo_ijk, ntno_ijk, ntno_ijk);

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
        // Pre-contract U_iajbkc_[ijk] with q_iv/q_jv/q_kv once so U3 is streamed
        // once for all 6 permutations instead of 6 separate auxiliary loops.
        std::array<Tensor<double, 3>, 3> U_q = {
            Tensor<double, 3>("U_q_i", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("U_q_j", naux_ijk, ntno_ijk, ntno_ijk),
            Tensor<double, 3>("U_q_k", naux_ijk, ntno_ijk, ntno_ijk),
        };

        // Build (i l_{ijk} | j b_{ijk}) and (i a_{ijk} | l_{ijk} d_{ijk}) integrals via symbolic ComputeGraph.
        df_int_tpl.execute_bound("q_io", q_io_[ijk], "q_jo", q_jo_[ijk], "q_ko", q_ko_[ijk],
                                 "q_iv", q_iv_[ijk], "q_jv", q_jv_[ijk], "q_kv", q_kv_[ijk],
                                 "q_ov", q_ov_[ijk],
                                 "K_iojv", K_iojv, "K_joiv", K_joiv, "K_jokv", K_jokv,
                                 "K_kojv", K_kojv, "K_iokv", K_iokv, "K_koiv", K_koiv,
                                 "K_ivov", K_ivov, "K_jvov", K_jvov, "K_kvov", K_kvov);
        if (Z_iajbkc) {
            for (int c = 0; c < 3; ++c) U_q[c].zero();
        } else {
            cg::einsum("Qab <- Qc ; cab", &U_q[0], q_iv_[ijk], U_iajbkc_[ijk]);
            cg::einsum("Qab <- Qc ; acb", &U_q[1], q_jv_[ijk], U_iajbkc_[ijk]);
            cg::einsum("Qab <- Qc ; abc", &U_q[2], q_kv_[ijk], U_iajbkc_[ijk]);
        }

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
        auto S_ijk = tensor_gemm<true, false>(
            X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], triplet_ext_domain), "S_ijk");

        std::unordered_map<int, Tensor<double, 2>> tno_to_pno_overlap;

        Tensor<double, 3> L_ijk;
        if (Z_iajbkc) {
            // J_13^T lambda_1, Jiang Eq. (80). U = M T and M^T = M.
            L_ijk = Tensor<double, 3>("dL/dU_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
            constexpr std::array<const char*, 3> singles = {"abc <- a ; bc", "abc <- b ; ac", "abc <- c ; ab"};
            const std::array<int, 3> occ = {i, j, k};
            for (int p = 0; p < 3; ++p) {
                const int o = occ[p], oo = i_j_to_ij_[o][o];
                auto S_ijk_oo = tensor_overlap(
                    X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[oo]),
                    X_pno_[oo], "S_ijk_oo");
                Tensor<double, 1> L_o("L_o", ntno_ijk);
                cg::einsum("a <- ap ; p", &L_o, S_ijk_oo, lambda_ia[o]);
                cg::einsum(cg::EinsumFormatString(singles[p]), p == 0 ? 0.0 : 1.0, &L_ijk, prefactor, L_o, K_cache[2 - p]);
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

        for (size_t idx = 0; idx < P_S.size(); ++idx) {
            auto &[pi, pj, pk] = P_S[idx];
            int p_ij = i_j_to_ij_[pi][pj];

            if (i_j_to_ij_weak_[pi][pj] != -1) continue;
            // F_kc = f_kc + [2(kc|ld) - (kd|lc)] t_l^d, including the bare
            // occupied-virtual term required away from Hartree-Fock orbitals.
            Tensor<double, 1> Fkc("Fkc", ntno_ijk);
            auto F_bare = tensor_gemm<false, false>(
                subtensor_rows_and_cols(F_lmo_pao_, std::vector<int>{pk}, lmotriplet_to_paos_[ijk]),
                X_tno_[ijk], "F_bare");
            ::memcpy(Fkc.data(), F_bare.data(), static_cast<size_t>(ntno_ijk) * sizeof(double));

            auto it_ij = tno_to_pno_overlap.find(p_ij);
            if (it_ij == tno_to_pno_overlap.end()) {
                const auto paos_ij = index_list(triplet_ext_domain, lmopair_to_paos_[p_ij]);
                it_ij = tno_to_pno_overlap.emplace(
                    p_ij, tensor_gemm<false, false>(subtensor_cols(S_ijk, paos_ij), X_pno_[p_ij], "S_ijk_ij")).first;
            }
            const auto& S_ijk_ij = it_ij->second;
            if (Z_iajbkc) {
                constexpr std::array<const char*, 3> fock = {"abc <- ab ; c", "acb <- ab ; c", "cab <- ab ; c"};
                constexpr std::array<const char*, 3> density = {"c <- ab ; abc", "c <- ab ; acb", "c <- ab ; cab"};
                auto L_ij = tensor_project(S_ijk_ij, lambda_iajb[p_ij], false, "L_ij");
                Tensor<double, 1> dFkc("dF_kc", ntno_ijk);
                cg::einsum("c <- ldc ; ld", 1.0, &Fkc,  2.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);
                cg::einsum("c <- lcd ; ld", 1.0, &Fkc, -1.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);
                cg::einsum(cg::EinsumFormatString(fock[idx]), 1.0, &L_ijk, prefactor, L_ij, Fkc);
                // L2.d(Delta R2)/dT1, Eq. (87). U3 is held fixed.
                cg::einsum(cg::EinsumFormatString(density[idx]), &dFkc, L_ij, U_iajbkc_[ijk]);
                cg::einsum("ld <- c ; ldc", 1.0, &dT_n_ijk_[ijk], 2.0 * prefactor, dFkc, *K_kvov_fock[idx]);
                cg::einsum("ld <- c ; lcd", 1.0, &dT_n_ijk_[ijk], -prefactor, dFkc, *K_kvov_fock[idx]);
                continue;
            }
            cg::einsum("c <- ldc ; ld", 1.0, &Fkc,  2.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);
            cg::einsum("c <- lcd ; ld", 1.0, &Fkc, -1.0, *K_kvov_fock[idx], T_n_ijk_[ijk]);
            cg::einsum(cg::EinsumFormatString(fock_u_specs[idx]), 0.0, &R_iajb_cont_a, prefactor, U_iajbkc_[ijk], Fkc);
            auto proj_ij = tensor_project(S_ijk_ij, R_iajb_cont_a, true, "proj_ij");
            cg::axpy(1.0, proj_ij, &(*R_iajb_buffer)[thread][p_ij]);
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

        for (size_t idx = 0; idx < perms.size(); ++idx) {
            auto &[pi, pj, pk] = perms[idx];
            int p_ij = i_j_to_ij_[pi][pj];
            const char* u_lbl = U_perm_labels[idx];

            // (T1-dressed integral g_jlkc): (jl|kc)_t1 = (jl|kc) + (jd|kc)t_{l}^{d}
            Tensor<double, 2> g_jlkc = *K_jokv_list[idx];
            const auto& K_ovov = K_cache[K_cache_component[idx]];

            auto it_ij = tno_to_pno_overlap.find(p_ij);
            if (it_ij == tno_to_pno_overlap.end()) {
                const auto paos_ij = index_list(triplet_ext_domain, lmopair_to_paos_[p_ij]);
                it_ij = tno_to_pno_overlap.emplace(
                    p_ij, tensor_gemm<false, false>(subtensor_cols(S_ijk, paos_ij), X_pno_[p_ij], "S_ijk_ij")).first;
            }
            const auto& S_ij = it_ij->second;

            if (Z_iajbkc) {
                // Reverse the OVVV and OOOV terms of Eqs. (88)-(89).
                const std::string abc(u_lbl);
                auto L_ij = tensor_project(S_ij, lambda_iajb[p_ij], false, "L_ij");
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int il = i_j_to_ij_[pi][lmotriplet_to_lmos_[ijk][l_ijk]];
                    auto it_il = tno_to_pno_overlap.find(il);
                    if (it_il == tno_to_pno_overlap.end()) {
                        const auto paos_il = index_list(triplet_ext_domain, lmopair_to_paos_[il]);
                        it_il = tno_to_pno_overlap.emplace(
                            il, tensor_gemm<false, false>(subtensor_cols(S_ijk, paos_il), X_pno_[il], "S_ijk_il")).first;
                    }
                    auto L_il = tensor_project(it_il->second, lambda_iajb[il], false, "L_il");
                    ::memcpy(&R_iajb_cont_b(l_ijk, 0, 0), L_il.data(), static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double));
                }
                if (K_cache_transposed[idx]) {
                    cg::gemm<false, true>(1.0, T_n_ijk_[ijk], K_ovov, 1.0, &g_jlkc);
                } else {
                    cg::gemm<false, false>(1.0, T_n_ijk_[ijk], K_ovov, 1.0, &g_jlkc);
                }
                cg::einsum(U_q_transposed[idx] ? cg::EinsumFormatString("Qda <- ab ; Qbd")
                                               : cg::EinsumFormatString("Qad <- ab ; Qbd"),
                           1.0, &U_q[U_q_component[idx]], prefactor, L_ij, q_vv_[ijk]);
                auto L_al = tensor_gemm<false, true>(L_ij, T_n_ijk_[ijk], "L_al");
                cg::einsum(cg::EinsumFormatString(abc + " <- al ; lbc"), 1.0, &L_ijk, -prefactor, L_al, *K_kvov_list[idx]);
                cg::einsum(cg::EinsumFormatString(abc + " <- lab ; lc"), 1.0, &L_ijk, -prefactor, R_iajb_cont_b, g_jlkc);
                Tensor<double, 2> L_al_t1("L_al_t1", ntno_ijk, nlmo_ijk);
                cg::einsum(cg::EinsumFormatString("al <- " + abc + " ; lbc"), &L_al_t1, U_iajbkc_[ijk], *K_kvov_list[idx]);
                cg::gemm<true, false>(-prefactor, L_al_t1, L_ij, 1.0, &dT_n_ijk_[ijk]);
                Tensor<double, 2> d_jlkc("d_jlkc", nlmo_ijk, ntno_ijk);
                cg::einsum(cg::EinsumFormatString("lc <- " + abc + " ; lab"), &d_jlkc, U_iajbkc_[ijk], R_iajb_cont_b);
                if (K_cache_transposed[idx]) {
                    cg::gemm<false, false>(-prefactor, d_jlkc, K_ovov, 1.0, &dT_n_ijk_[ijk]);
                } else {
                    cg::gemm<false, true>(-prefactor, d_jlkc, K_ovov, 1.0, &dT_n_ijk_[ijk]);
                }
                continue;
            }
            if (K_cache_transposed[idx]) {
                cg::gemm<false, true>(1.0, T_n_ijk_[ijk], K_ovov, 1.0, &g_jlkc);
            } else {
                cg::gemm<false, false>(1.0, T_n_ijk_[ijk], K_ovov, 1.0, &g_jlkc);
            }
            // (jl|kc) contribution directly from unpermuted U_iajbkc_[ijk]
            cg::einsum(cg::EinsumFormatString(std::string("lab <- ") + u_lbl + " ; lc"),
                       0.0, &R_iajb_cont_b, prefactor, U_iajbkc_[ijk], g_jlkc);

            // Bare DF (db|kc) contribution from pre-contracted U_q via Einsums cg::einsum
            cg::einsum(U_q_transposed[idx] ? cg::EinsumFormatString("ab <- Qda ; Qbd")
                                           : cg::EinsumFormatString("ab <- Qad ; Qbd"),
                       0.0, &R_iajb_cont_a, prefactor, U_q[U_q_component[idx]], q_vv_[ijk]);

            // T1 dressing of the first virtual integral index, as in manuscript
            // Eq. (26) and DLPNO Algorithm 2: (db|kc)_t1 = (db|kc) - (lb|kc)t_l^d.
            // This is intentionally different from the second-index q_vv_t1
            // convention used later in the R3 implementation. Contract (b,c) first
            // and finish with one GEMM over l.
            Tensor<double, 2> U_al("U_al", ntno_ijk, nlmo_ijk);
            cg::einsum(cg::EinsumFormatString(std::string("al <- ") + u_lbl + " ; lbc"),
                       &U_al, U_iajbkc_[ijk], *K_kvov_list[idx]);
            cg::gemm<false, false>(-prefactor, U_al, T_n_ijk_[ijk], 1.0, &R_iajb_cont_a);

            if (i_j_to_ij_strong_[pi][pj] != -1) {
                auto proj_ij = tensor_project(S_ij, R_iajb_cont_a, true, "proj_ij");
                cg::axpy(1.0, proj_ij, &(*R_iajb_buffer)[thread][p_ij]);
            }

            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                int l = lmotriplet_to_lmos_[ijk][l_ijk];
                if (i_j_to_ij_weak_[pi][l] != -1) continue;
                int il = i_j_to_ij_[pi][l];
                auto it_il = tno_to_pno_overlap.find(il);
                if (it_il == tno_to_pno_overlap.end()) {
                    const auto paos_il = index_list(triplet_ext_domain, lmopair_to_paos_[il]);
                    it_il = tno_to_pno_overlap.emplace(
                        il, tensor_gemm<false, false>(subtensor_cols(S_ijk, paos_il), X_pno_[il], "S_ijk_il")).first;
                }
                auto proj_il = tensor_project(it_il->second, R_iajb_cont_b(l_ijk, All, All), true, "proj_il");
                cg::axpy(-1.0, proj_il, &(*R_iajb_buffer)[thread][il]);
            } // end l_ijk
        } // end perms

        if (Z_iajbkc) {
            cg::einsum("cab <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[0], q_iv_[ijk]);
            cg::einsum("acb <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[1], q_jv_[ijk]);
            cg::einsum("abc <- Qab ; Qc", 1.0, &L_ijk, 1.0, U_q[2], q_kv_[ijk]);
            // Matthews & Stanton spin summation
            Tensor<double, 3> Z("Z_spin_sum", ntno_ijk, ntno_ijk, ntno_ijk);
            cg::permute("abc <- abc", 0.0, &Z,  4.0, L_ijk);
            cg::permute("abc <- acb", 1.0, &Z, -2.0, L_ijk);
            cg::permute("abc <- cba", 1.0, &Z, -2.0, L_ijk);
            cg::permute("abc <- bac", 1.0, &Z, -2.0, L_ijk);
            cg::permute("abc <- bca", 1.0, &Z,  1.0, L_ijk);
            cg::permute("abc <- cab", 1.0, &Z,  1.0, L_ijk);
            (*Z_iajbkc)[ijk] = std::move(Z);
        }
        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }

    } // end ijk
    } // end omp parallel

}

void DLPNOCCSDT::rho_dbck_contribution(std::vector<Tensor<double, 3>>& rho_dbck_cont,
                                       std::vector<Tensor<double, 3>>* Z_iajbkc) {

    // This helper extracts the most expensive cross-domain term implied by rho_k(d,b,c),
    // manuscript Eq. (101) (canonical counterpart: Eqs. (41)-(42)). In SI Algorithm S3,
    // it is the triples-amplitude contraction in the final update of rho_k. Forming that
    // contribution once in the diagonal PNO domain of k and projecting it into each TNO
    // domain avoids repeating the same contraction for every target triplet. This is an
    // approximation when the diagonal virtual space is incomplete.

    const int naocc = i_j_to_ij_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);

#pragma omp parallel
    {
    std::optional<Lambda3Projection> projection;
#pragma omp for
    for (int k = 0; k < naocc; ++k) {
        int kk = i_j_to_ij_[k][k];
        const int nlmo_k = lmopair_to_lmos_[kk].size();
        const int naux_k = static_cast<int>(naux_pno(kk));
        const int npno_k = n_pno_[kk];

        Tensor<double, 3> q_ov_buf;
        const auto& Qov_k = QIA_PNO(kk, q_ov_buf);

        // Pack B_Q^{me} once with (Q,e) contiguous for every m.  The old
        // implementation materialized every (me|nf) block at once, requiring
        // nlmo^2*npno^2 doubles.  Each (m,l) slice below is instead one GEMM
        // B_m^T B_l and is consumed immediately.
        Tensor<double, 3> q_mqe("q_mqe", nlmo_k, naux_k, npno_k);
        cg::permute("mQe <- Qme", 0.0, &q_mqe, 1.0, Qov_k);

        // The forward and adjoint paths each need only two cubes per k.
        Tensor<double, 3> T_mlk("T_mlk", npno_k, npno_k, npno_k);
        Tensor<double, 3> Z_mlk("Z_mlk", npno_k, npno_k, npno_k);
        for (int m_k = 0; m_k < nlmo_k; ++m_k) {
            int m = lmopair_to_lmos_[kk][m_k];
            for (int l_k = 0; l_k < nlmo_k; ++l_k) {
                int l = lmopair_to_lmos_[kk][l_k];

                const int mlk = connected_triplet(i_j_k_to_ijk_, triplet_key(m, l, k, naocc));
                if (mlk == -1) continue;

                // S_k_mlk has shape (npno_k, n_tno_[mlk])
                auto S_k_mlk = tensor_overlap(
                    X_pno_[kk],
                    subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[kk], lmotriplet_to_paos_[mlk]),
                    X_tno_[mlk], "S_k_mlk");

                TensorView<double, 2> q_m = q_mqe(m_k, All, All);
                TensorView<double, 2> q_l = q_mqe(l_k, All, All);
                Tensor<double, 2> g_ed("(me|ld)", npno_k, npno_k);
                cg::gemm<true, false>(1.0, q_m, q_l, 0.0, &g_ed);
                if (Z_iajbkc) {
                    auto& D_ebc = T_mlk;
                    auto& L_mlk = Z_mlk;
                    cg::einsum("ebc <- ed ; dbc", &D_ebc, g_ed, rho_dbck_cont[k]);
                    cg::permute("abc <- abc", 0.0, &L_mlk, -2.0, D_ebc);
                    cg::permute("abc <- bac", 1.0, &L_mlk,  1.0, D_ebc);
                    cg::permute("abc <- cba", 1.0, &L_mlk,  1.0, D_ebc);
                    accumulate_lambda3(projection, (*Z_iajbkc)[mlk], L_mlk, S_k_mlk, m, l, k);
                    continue;
                }
                project_3d_tno_permuted_into(T_iajbkc_[mlk], S_k_mlk, n_tno_[mlk], npno_k,
                                             triples_perm_order(m, l, k), T_mlk);
                cg::permute("abc <- abc", 0.0, &Z_mlk,  2.0, T_mlk);
                cg::permute("abc <- bac", 1.0, &Z_mlk, -1.0, T_mlk);
                cg::permute("abc <- cba", 1.0, &Z_mlk, -1.0, T_mlk);
                cg::einsum("dbc <- ed ; ebc", 1.0, &rho_dbck_cont[k], -1.0, g_ed, Z_mlk);
            } // end m_ijk
        } // end l_ijk
    } // end k
    } // end omp parallel
}

// Kevin Kong, Shared virtual spaces, Eqs. (4)-(5). Forward and reverse
// use identical source TNO and occupied domains, frozen throughout Lambda.
void DLPNOCCSDT::source_rho_blocks(std::vector<Tensor<double, 3>>& particle, std::vector<HoleBlocks>& hole,
                                    std::vector<HoleBlocks>& d_hole, std::vector<Tensor<double, 3>>* adjoint) {
    const bool reverse = adjoint != nullptr;
    const bool rho_x = !S_tno_xosv_.empty();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    Lambda3Projection projection;
    for (size_t t = 0; t < n_lmo_triplets; ++t) {
        if (weak_triplets_[t]) continue;
        const auto& occ = lmotriplet_to_lmos_[t];
        const size_t n = n_tno_[t], o = occ.size();
        auto [a, b, c] = ijk_to_i_j_k_[t];
        std::array<int, 3> order{a, b, c};
        std::sort(order.begin(), order.end());
        Tensor<double, 3> disk;
        if (disk_ints_) {
            disk = Tensor<double, 3>("qov_src", q_io_[t].dim(0), o, n);
            tno_ints_etn_.read("qov_" + std::to_string(t), disk);
        }
        auto& Q = disk_ints_ ? disk : q_ov_[t];
        Tensor<double, 3> G("G_meld", n, o, n);
        Tensor<double, 3> T("T_src", n, n, n), Z("Z_src", n, n, n), Y("Y_src", n, n, n);
        do {
            const auto [m, j, k] = order;
            const int kk = i_j_to_ij_[k][k];
            const auto pos_m = std::find(occ.begin(), occ.end(), m) - occ.begin();
            const auto pos_j = std::find(occ.begin(), occ.end(), j) - occ.begin();
            if (pos_m == o || pos_j == o) throw PSIEXCEPTION("Source triplet missing a defining occupied orbital.");
            const std::string perm = triples_perm_order(m, j, k);
            const int pid = triples_perm_to_idx(perm.c_str());
            Tensor<double, 2> S_kk;
            if (!rho_x) S_kk = tensor_overlap(X_tno_[t],
                subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[t], lmopair_to_paos_[kk]), X_pno_[kk], "S_src_kk");
            const auto& S = rho_x ? S_tno_xosv_[k].at(t) : S_kk;
            auto B = Q(All, pos_m, All);
            cg::einsum("eld <- Qe ; Qld", &G, B, Q);
            auto g = G(All, pos_j, All);
            if (!reverse) {
                cg::permute(cg::PermuteFormatString("abc <- " + perm), 0.0, &T, 1.0, T_iajbkc_[t]);
                cg::axpby(2.0, T, 0.0, &Z);
                cg::permute("abc <- bac", 1.0, &Z, -1.0, T);
                cg::permute("abc <- cba", 1.0, &Z, -1.0, T);
                cg::einsum("dbc <- ed ; ebc", &Y, g, Z);
                cg::axpy(-1.0, projection.run(Y, S), &particle[k]);
                hole[t][pid] = Tensor<double, 2>("rho_jk_src", o, n);
                cg::einsum("lc <- eld ; edc", &hole[t][pid], G, Z);
                if (!d_hole.empty()) {
                    d_hole[t][pid] = Tensor<double, 2>("D_jk_src", o, n);
                    d_hole[t][pid].zero();
                }
            } else {
                project_3d_tno_into(particle[k], S, S.dim(1), n, 1.0, 0.0,
                                     TensorView<double, 3>(Y.data(), Dim<3>{n, n, n}));
                cg::einsum("ebc <- ed ; dbc", 0.0, &Z, -1.0, g, Y);
                cg::einsum("edc <- eld ; lc", 1.0, &Z, 1.0, G, d_hole[t][pid]);
                cg::axpby(2.0, Z, 0.0, &T);
                cg::permute("abc <- bac", 1.0, &T, -1.0, Z);
                cg::permute("abc <- cba", 1.0, &T, -1.0, Z);
                cg::permute(cg::PermuteFormatString(perm + " <- abc"), 1.0, &(*adjoint)[t], 1.0, T);
            }
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

// Common occupied rows only. Scatter through the same rectangular map in the adjoint.
void DLPNOCCSDT::project_source_hole(int t, int m, int j, int k, const std::vector<int>& target,
                                     const Tensor<double, 2>& S, Tensor<double, 2>& block,
                                     std::vector<HoleBlocks>& rows_by_source, bool reverse) {
    int pid = triples_perm_to_idx(triples_perm_order(m, j, k));
    const auto& occ = lmotriplet_to_lmos_[t];
    if (reverse) {
        Tensor<double, 2> rows("D_rows", occ.size(), S.dim(0));
        rows.zero();
        for (size_t l = 0; l < target.size(); ++l) {
            auto p = std::find(occ.begin(), occ.end(), target[l]);
            if (p != occ.end()) std::copy_n(&block(l, 0), S.dim(0), &rows(p - occ.begin(), 0));
        }
        auto tmp = tensor_gemm<false, false>(rows, S, "D_src");
#pragma omp critical(dlpno_source_hole)
        { cg::axpy(1.0, tmp, &rows_by_source[t][pid]); }
    } else {
        auto rows = tensor_gemm<false, true>(rows_by_source[t][pid], S, "rho_rows");
        for (size_t l = 0; l < target.size(); ++l) {
            auto p = std::find(occ.begin(), occ.end(), target[l]);
            if (p != occ.end())
                for (size_t c = 0; c < S.dim(0); ++c) block(l, c) += rows(p - occ.begin(), c);
        }
    }
}

void DLPNOCCSDT::compute_R_iajbkc(std::vector<Tensor<double, 3>>& R_iajbkc,
                                  const SpinFockNeighbors& weak_fock,
                                  const std::vector<Tensor<double, 1>>* lambda_iajbkc, Lambda3Intermediates<1>* lambda3_ints) {
    const size_t naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);
    prime_tensor_liveness_tokens(q_io_);
    prime_tensor_liveness_tokens(q_jo_);
    prime_tensor_liveness_tokens(q_ko_);
    prime_tensor_liveness_tokens(q_iv_);
    prime_tensor_liveness_tokens(q_jv_);
    prime_tensor_liveness_tokens(q_kv_);
    prime_tensor_liveness_tokens(q_ov_);
    prime_tensor_liveness_tokens(q_vv_);
    prime_tensor_liveness_tokens(T_n_ijk_);
    if (lambda_iajbkc) prime_tensor_liveness_tokens(*lambda_iajbkc);

    // Kevin Kong, Shared virtual spaces, Eqs. (4)-(5). Sum the contracted
    // virtual legs in the source TNOs. At most six (l,c) rows per source.
    const bool source_rho = options_.get_bool("DLPNO_SOURCE_RHO");
    const bool rho_x = source_rho && !S_tno_xosv_.empty();
    std::vector<HoleBlocks> hole(source_rho ? n_lmo_triplets : 0);
    std::vector<HoleBlocks> d_hole(source_rho && lambda_iajbkc ? n_lmo_triplets : 0);
    // Compute the reusable part of rho_k(d,b,c), manuscript Eq. (101) / SI Algorithm S3.
    // During Lambda iterations T2 and T3 are stationary, so reuse rho_dbck_cont_lambda_
    // built once in initialize_lambda3() instead of recomputing it every iteration.
    std::vector<Tensor<double, 3>> rho_dbck_cont_local;
    std::vector<Tensor<double, 3>> D_dbck_cont;
    if (lambda_iajbkc) {
        D_dbck_cont.resize(naocc);
#pragma omp parallel for
        for (int k = 0; k < static_cast<int>(naocc); ++k) {
            const size_t n = rho_x && !S_tno_xosv_[k].empty() ? S_tno_xosv_[k].begin()->second.dim(1)
                                                                 : n_pno_[i_j_to_ij_[k][k]];
            D_dbck_cont[k] = Tensor<double, 3>("D_dbck_cont", n, n, n);
            D_dbck_cont[k].zero();
        }
    }
    if (!lambda_iajbkc || source_rho) {
        rho_dbck_cont_local.resize(naocc);
#pragma omp parallel for
        for (int k = 0; k < static_cast<int>(naocc); ++k) {
            const size_t n = rho_x && !S_tno_xosv_[k].empty() ? S_tno_xosv_[k].begin()->second.dim(1)
                                                                 : n_pno_[i_j_to_ij_[k][k]];
            rho_dbck_cont_local[k] = Tensor<double, 3>("rho_dbck_cont", n, n, n);
            rho_dbck_cont_local[k].zero();
        }
        if (source_rho) source_rho_blocks(rho_dbck_cont_local, hole, d_hole, nullptr);
        else rho_dbck_contribution(rho_dbck_cont_local, nullptr);
    }
    const auto& rho_dbck_cont = lambda_iajbkc && !source_rho ? rho_dbck_cont_lambda_ : rho_dbck_cont_local;

    // Eq. (3). One projection per source and spectator, shared by all targets.
    const bool shared_ladder = !S_tno_xosv_.empty();
    std::vector<std::unordered_map<int, Tensor<double, 3>>> T_x(S_tno_xosv_.size());
    if (shared_ladder && !lambda_iajbkc) {
        Lambda3Projection transform;
        size_t available = xosv_cache_words(n_tno_, memory_);
        for (size_t o = 0; o < naocc; ++o) {
            for (const auto& [t, S] : S_tno_xosv_[o]) {
                const size_t n = S.dim(1), words = checked_mul_size(n, checked_mul_size(n, n));
                if (words > available) continue;
                T_x[o].emplace(t, transform.run(T_iajbkc_[t], S));
                available -= words;
            }
        }
    }

    // === Forward CCSDT residual path: per-thread symbolic Einsums 2.0 ComputeGraph + bind() replay ===
    // Captures and optimizes TripletMainGraph ONCE per OpenMP thread (O(1) capture and planning
    // overhead regardless of molecule size), then replays across all triplets via bind().
    // All contractions follow Jiang et al., JCTC 2025 (DOI: 10.1021/acs.jctc.4c01716) Eqs. (20)-(31),
    // (100)-(110), and SI Algorithms S1-S10, with mathematically equivalent reorganizations documented
    // in TripletMainGraph and below.
    if (!lambda_iajbkc) {
        constexpr std::array<std::pair<int, int>, 6> pair_indices = {
            std::make_pair(0, 1), std::make_pair(0, 2), std::make_pair(1, 0),
            std::make_pair(2, 0), std::make_pair(1, 2), std::make_pair(2, 1)};

        OmpFirstError omp_err;

#pragma omp parallel
        {
            TripletMainGraph main_tpl(!triplet_density_.empty(), source_rho);
            std::optional<Lambda3Projection> streamed_x;

            // Per-thread reusable disk-read buffers (only allocated if disk_ints_ is enabled).
            Tensor<double, 3> q_ov_disk, q_vv_disk;

#pragma omp for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
                if (omp_err.has_error()) continue;
                const int ijk = sorted_triplets_[ijk_sorted];
                if (weak_triplets_[ijk]) continue;
                const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                const std::array<int, 3> ijk_idx = {i, j, k};
                const int ntno_ijk = n_tno_[ijk];
                const int naux_ijk = static_cast<int>(q_io_[ijk].dim(0));
                const int nlmo_ijk = static_cast<int>(lmotriplet_to_lmos_[ijk].size());
                const auto& lmos_ijk = lmotriplet_to_lmos_[ijk];
                try {

                const int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];
                std::vector<int> triplet_ext_domain = merge_lists(merge_lists(lmopair_to_paos_[ij], lmopair_to_paos_[jk]), lmopair_to_paos_[ik]);
                for (const int m : lmos_ijk) {
                    const int mi = i_j_to_ij_[m][i], mj = i_j_to_ij_[m][j], mk = i_j_to_ij_[m][k];
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mi]);
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mj]);
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[mk]);
                    for (const size_t key : {triplet_key(m, j, k, naocc), triplet_key(i, m, k, naocc), triplet_key(i, j, m, naocc)}) {
                        const int t_dom = connected_triplet(i_j_k_to_ijk_, key);
                        if (t_dom != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[t_dom]);
                    }
                    for (const int l : lmos_ijk) {
                        const int ml = i_j_to_ij_[m][l];
                        if (ml == -1) continue;
                        triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[l][i]]);
                        triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[l][j]]);
                        triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[i_j_to_ij_[l][k]]);
                        triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[ml]);
                        for (const size_t key : {triplet_key(m, l, i, naocc), triplet_key(m, l, j, naocc), triplet_key(m, l, k, naocc)}) {
                            const int t_dom = connected_triplet(i_j_k_to_ijk_, key);
                            if (t_dom != -1) triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[t_dom]);
                        }
                    }
                }

                auto S_ijk = tensor_gemm<true, false>(
                    X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], triplet_ext_domain), "S_ijk");

                auto build_overlap = [&](const std::vector<int>& paos, const Tensor<double, 2>& X_other, const char* name) {
                    if (paos.size() == triplet_ext_domain.size()) {
                        return tensor_gemm<false, false>(S_ijk, X_other, name);
                    }
                    const auto cols = index_list(triplet_ext_domain, paos);
                    return tensor_gemm<false, false>(subtensor_cols(S_ijk, cols), X_other, name);
                };

                std::unordered_map<int, Tensor<double, 2>> pno_overlap_cache;
                std::unordered_map<int, Tensor<double, 2>> tno_overlap_cache;

                std::array<int, 3> occ_pos{};
                std::array<Tensor<double, 1>, 3> T_i_list, F_li_list;
                std::array<Tensor<double, 2>, 3> chi_jk_list;
                for (int p = 0; p < 3; ++p) {
                    const int o = ijk_idx[p];
                    occ_pos[p] = static_cast<int>(std::find(lmos_ijk.begin(), lmos_ijk.end(), o) - lmos_ijk.begin());
                    T_i_list[p] = Tensor<double, 1>("T_i", ntno_ijk);
                    ::memcpy(T_i_list[p].data(), &(T_n_ijk_[ijk])(occ_pos[p], 0), static_cast<size_t>(ntno_ijk) * sizeof(double));
                    F_li_list[p] = Tensor<double, 1>("F_li", nlmo_ijk);
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        F_li_list[p](l_ijk) = F_lmo_(lmos_ijk[l_ijk], o);
                    }
                    chi_jk_list[p] = Tensor<double, 2>("chi_jk", nlmo_ijk, nlmo_ijk);
                }

                auto F_ld = tensor_gemm<false, false>(
                    subtensor_rows_and_cols(F_lmo_pao_, lmos_ijk, lmotriplet_to_paos_[ijk]), X_tno_[ijk], "F_ld");
                Tensor<double, 2> F_ad("F_ad", ntno_ijk, ntno_ijk);
                Tensor<double, 2> I_nv("I_nv", ntno_ijk, ntno_ijk);
                F_ad.zero();
                I_nv.zero();
                for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                    F_ad(a_ijk, a_ijk) = e_tno_[ijk](a_ijk);
                    I_nv(a_ijk, a_ijk) = 1.0;
                }

                // Project T_lm and contiguous slices T_mi, U_mi, T_im, T_pair once per triplet.
                Tensor<double, 4> T_lm("T_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
                Tensor<double, 4> U_lm("U_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
                T_lm.zero();
                U_lm.zero();
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        const int lm = connected_pair(l, m);
                        if (lm == -1) continue;
                        auto it_lm = pno_overlap_cache.find(lm);
                        if (it_lm == pno_overlap_cache.end()) {
                            it_lm = pno_overlap_cache.emplace(lm, build_overlap(lmopair_to_paos_[lm], X_pno_[lm], "S_ijk_lm")).first;
                        }
                        auto T_lm_ijk = tensor_project(it_lm->second, T_iajb_[lm], false, "T_lm_ijk");
                        auto T_slice = T_lm(l_ijk, m_ijk, All, All);
                        auto U_slice = U_lm(l_ijk, m_ijk, All, All);
                        cg::axpby(1.0, T_lm_ijk, 0.0, &T_slice);
                        cg::axpby(2.0, T_lm_ijk, 0.0, &U_slice);
                        cg::permute("ab <- ba", 1.0, &U_slice, -1.0, T_lm_ijk);
                    }
                }

                const size_t nv2_bytes = static_cast<size_t>(ntno_ijk) * ntno_ijk * sizeof(double);
                std::array<Tensor<double, 3>, 3> T_mi_list, U_mi_list, T_im_list, rho_cont_list;
                for (int p = 0; p < 3; ++p) {
                    T_mi_list[p] = Tensor<double, 3>("T_mi", nlmo_ijk, ntno_ijk, ntno_ijk);
                    U_mi_list[p] = Tensor<double, 3>("U_mi", nlmo_ijk, ntno_ijk, ntno_ijk);
                    T_im_list[p] = Tensor<double, 3>("T_im", nlmo_ijk, ntno_ijk, ntno_ijk);
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        ::memcpy(&T_mi_list[p](l_ijk, 0, 0), &T_lm(l_ijk, occ_pos[p], 0, 0), nv2_bytes);
                        ::memcpy(&U_mi_list[p](l_ijk, 0, 0), &U_lm(l_ijk, occ_pos[p], 0, 0), nv2_bytes);
                    }
                    ::memcpy(T_im_list[p].data(), &T_lm(occ_pos[p], 0, 0, 0), static_cast<size_t>(nlmo_ijk) * nv2_bytes);

                    // Project triples contribution to rho_dbck (Eq. 101).
                    const int o = ijk_idx[p];
                    const int oo = i_j_to_ij_[o][o];
                    rho_cont_list[p] = Tensor<double, 3>("rho_cont", ntno_ijk, ntno_ijk, ntno_ijk);
                    project_3d_tno_into(rho_dbck_cont[o], rho_x ? S_tno_xosv_[o].at(ijk) : pno_overlap_cache.at(oo),
                                        static_cast<int>(rho_dbck_cont[o].dim(0)), ntno_ijk, 1.0, 0.0,
                                        TensorView<double, 3>(rho_cont_list[p].data(),
                                                              Dim<3>{static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk)}));
                }

                std::array<Tensor<double, 2>, 6> T_pair_list;
                for (size_t idx = 0; idx < 6; ++idx) {
                    T_pair_list[idx] = Tensor<double, 2>("T_pair", ntno_ijk, ntno_ijk);
                    ::memcpy(T_pair_list[idx].data(), &T_lm(occ_pos[pair_indices[idx].first], occ_pos[pair_indices[idx].second], 0, 0), nv2_bytes);
                }

                // Pre-project neighbor T_ljk amplitudes into 4D T_proj_l[0..2](l,a,b,c).
                const std::array<std::pair<int, int>, 3> short_jk_pairs = {{{j, k}, {i, k}, {j, i}}};
                std::array<Tensor<double, 4>, 3> T_proj_l_list;
                Tensor<double, 3> T_canon_ljk("T_canon_ljk", ntno_ijk, ntno_ijk, ntno_ijk);
                const size_t nv3_bytes = static_cast<size_t>(ntno_ijk) * ntno_ijk * ntno_ijk * sizeof(double);
                for (int idx = 0; idx < 3; ++idx) {
                    const auto& [pj, pk] = short_jk_pairs[idx];
                    T_proj_l_list[idx] = Tensor<double, 4>("T_proj_l", nlmo_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                    T_proj_l_list[idx].zero();
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const int l = lmos_ijk[l_ijk];
                        const int ljk = connected_triplet(i_j_k_to_ijk_, triplet_key(l, pj, pk, naocc));
                        if (ljk == -1) continue;
                        const Tensor<double, 3>* T_canon_ptr = &T_iajbkc_[ijk];
                        if (ljk != ijk) {
                            auto it_t = tno_overlap_cache.find(ljk);
                            if (it_t == tno_overlap_cache.end()) {
                                it_t = tno_overlap_cache.emplace(ljk, build_overlap(lmotriplet_to_paos_[ljk], X_tno_[ljk], "S_ijk_ljk")).first;
                            }
                            project_3d_tno_into(T_iajbkc_[ljk], it_t->second, n_tno_[ljk], ntno_ijk, 1.0, 0.0,
                                                TensorView<double, 3>(T_canon_ljk.data(),
                                                                      Dim<3>{static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk)}));
                            T_canon_ptr = &T_canon_ljk;
                        }
                        const char* ljk_order = triples_perm_order(l, pj, pk);
                        auto dst_slice = T_proj_l_list[idx](l_ijk, All, All, All);
                        if (ljk_order[0] == 'a' && ljk_order[1] == 'b') {
                            ::memcpy(dst_slice.data(), T_canon_ptr->data(), nv3_bytes);
                        } else {
                            cg::permute(cg::PermuteFormatString(std::string("abc <- ") + ljk_order), 0.0, &dst_slice, 1.0, *T_canon_ptr);
                        }
                    }
                }

                // Read disk-backed DF integrals via the persistent per-worker ETN reader pool.
                Tensor<double, 3>* q_ov_ptr = &q_ov_[ijk];
                Tensor<double, 3>* q_vv_ptr = &q_vv_[ijk];
                if (disk_ints_) {
                    const std::string qov_entry = "qov_" + std::to_string(ijk);
                    const std::string qvv_entry = "qvv_" + std::to_string(ijk);
                    if (q_ov_disk.data() == nullptr || q_ov_disk.dim(0) != static_cast<size_t>(naux_ijk) ||
                        q_ov_disk.dim(1) != static_cast<size_t>(nlmo_ijk) ||
                        q_ov_disk.dim(2) != static_cast<size_t>(ntno_ijk)) {
                        q_ov_disk = Tensor<double, 3>("q_ov_disk", naux_ijk, nlmo_ijk, ntno_ijk);
                    }
                    if (q_vv_disk.data() == nullptr || q_vv_disk.dim(0) != static_cast<size_t>(naux_ijk) ||
                        q_vv_disk.dim(1) != static_cast<size_t>(ntno_ijk) ||
                        q_vv_disk.dim(2) != static_cast<size_t>(ntno_ijk)) {
                        q_vv_disk = Tensor<double, 3>("q_vv_disk", naux_ijk, ntno_ijk, ntno_ijk);
                    }
                    tno_ints_etn_.read(qov_entry, q_ov_disk);
                    tno_ints_etn_.read(qvv_entry, q_vv_disk);
                    if (q_ov_disk.dim(0) != static_cast<size_t>(naux_ijk) ||
                        q_ov_disk.dim(1) != static_cast<size_t>(nlmo_ijk) ||
                        q_ov_disk.dim(2) != static_cast<size_t>(ntno_ijk)) {
                        throw PSIEXCEPTION("ETN entry " + qov_entry + " extent mismatch for triplet " +
                                           std::to_string(ijk) + ": expected (" + std::to_string(naux_ijk) + ", " +
                                           std::to_string(nlmo_ijk) + ", " + std::to_string(ntno_ijk) + ").");
                    }
                    if (q_vv_disk.dim(0) != static_cast<size_t>(naux_ijk) ||
                        q_vv_disk.dim(1) != static_cast<size_t>(ntno_ijk) ||
                        q_vv_disk.dim(2) != static_cast<size_t>(ntno_ijk)) {
                        throw PSIEXCEPTION("ETN entry " + qvv_entry + " extent mismatch for triplet " +
                                           std::to_string(ijk) + ": expected (" + std::to_string(naux_ijk) + ", " +
                                           std::to_string(ntno_ijk) + ", " + std::to_string(ntno_ijk) + ").");
                    }
                    q_ov_ptr = &q_ov_disk;
                    q_vv_ptr = &q_vv_disk;
                }

                // Step 2: Bind triplet tensors to pre-optimized TripletMainGraph and execute.
                main_tpl.graph.clear_bindings();
                main_tpl.graph.bind_begin();
                if (!triplet_density_.empty()) main_tpl.graph.bind_add("density_q", rho_Q_[triplet_density_[ijk]]);
                main_tpl.graph.bind_add("q_ov", *q_ov_ptr);
                main_tpl.graph.bind_add("q_vv", *q_vv_ptr);
                main_tpl.graph.bind_add("q_io_0", q_io_[ijk]);
                main_tpl.graph.bind_add("q_io_1", q_jo_[ijk]);
                main_tpl.graph.bind_add("q_io_2", q_ko_[ijk]);
                main_tpl.graph.bind_add("q_iv_0", q_iv_[ijk]);
                main_tpl.graph.bind_add("q_iv_1", q_jv_[ijk]);
                main_tpl.graph.bind_add("q_iv_2", q_kv_[ijk]);
                main_tpl.graph.bind_add("T_n", T_n_ijk_[ijk]);
                main_tpl.graph.bind_add("F_ld", F_ld);
                main_tpl.graph.bind_add("F_ad", F_ad);
                main_tpl.graph.bind_add("I_nv", I_nv);
                main_tpl.graph.bind_add("T_lm", T_lm);
                main_tpl.graph.bind_add("T_ijk", T_iajbkc_[ijk]);
                main_tpl.graph.bind_add("R_ijk", R_iajbkc[ijk]);
                for (int p = 0; p < 3; ++p) {
                    const std::string s = std::to_string(p);
                    main_tpl.graph.bind_add("T_i_" + s, T_i_list[p]);
                    main_tpl.graph.bind_add("F_li_" + s, F_li_list[p]);
                    main_tpl.graph.bind_add("T_mi_" + s, T_mi_list[p]);
                    main_tpl.graph.bind_add("U_mi_" + s, U_mi_list[p]);
                    main_tpl.graph.bind_add("T_im_" + s, T_im_list[p]);
                    main_tpl.graph.bind_add("rho_cont_" + s, rho_cont_list[p]);
                    main_tpl.graph.bind_add("T_proj_l_" + s, T_proj_l_list[p]);
                    main_tpl.graph.bind_add("chi_jk_" + s, chi_jk_list[p]);
                }
                for (int p = 0; p < 6; ++p) {
                    main_tpl.graph.bind_add("T_pair_" + std::to_string(p), T_pair_list[p]);
                }
                main_tpl.graph.bind_commit();
                main_tpl.graph.execute();
                if (source_rho) {
                    constexpr std::array<const char*, 6> labels = {"abc", "acb", "bac", "cab", "bca", "cba"};
                    constexpr int indices[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
                    Tensor<double, 2> block("rho_jk", nlmo_ijk, ntno_ijk);
                    for (int p = 0; p < 6; ++p) {
                        const auto& [ip, jp, kp] = indices[p];
                        const int pj = ijk_idx[jp], pk = ijk_idx[kp];
                        block.zero();
                        for (int m : lmos_ijk) {
                            const int t = connected_triplet(i_j_k_to_ijk_, triplet_key(m, pj, pk, naocc));
                            if (t < 0) continue;
                            if (!tno_overlap_cache.count(t))
                                tno_overlap_cache.emplace(t, build_overlap(lmotriplet_to_paos_[t], X_tno_[t], "S_target_src"));
                            project_source_hole(t, m, pj, pk, lmos_ijk, tno_overlap_cache.at(t), block, hole, false);
                        }
                        cg::einsum(cg::EinsumFormatString(std::string(labels[p]) + " <- lab ; lc"),
                                   1.0, &R_iajbkc[ijk], -1.0, T_im_list[ip], block);
                    }
                }


                // Step 3: Hole-hole ladder V_Tilm (Eq. 103 / Eq. 109).
                // Deduplicates unique neighbor domains ilm across all 3 short permutations into 6
                // canonical permutation weights and accumulates via H_acc[0..5] linearity (5 permutes/triplet).
                std::unordered_map<int, std::array<double, 6>> hh_coeffs;
                for (size_t idx = 0; idx < 3; ++idx) {
                    const int o0 = ijk_idx[idx];
                    const auto& chi_jk = chi_jk_list[idx];
                    const int oj = ijk_idx[idx == 1 ? 0 : 1], ok = ijk_idx[idx == 2 ? 0 : 2];
                    Tensor<double, 3> X_sum;
                    if (shared_ladder) {
                        const auto n = S_tno_xosv_[o0].at(ijk).dim(1);
                        X_sum = Tensor<double, 3>("X_sum", n, n, n);
                        X_sum.zero();
                    }
                    for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                        const int l = lmos_ijk[l_ijk];
                        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                            const int m = lmos_ijk[m_ijk];
                            const double val = chi_jk(l_ijk, m_ijk);
                            if (std::fabs(val) < 1.0e-15) continue;
                            const int ilm = connected_triplet(i_j_k_to_ijk_, triplet_key(o0, l, m, naocc));
                            if (ilm == -1) continue;
                            const int canon_pid = compose_triples_flush_perm(static_cast<int>(idx), triples_perm_order(o0, l, m));
                            // Keep all overlapping pairs in the original ring space.
                            if (shared_ladder && l != oj && l != ok && m != oj && m != ok) {
                                const auto it_x = T_x[o0].find(ilm);
                                if (it_x == T_x[o0].end() && !streamed_x) streamed_x.emplace();
                                const auto& source = it_x == T_x[o0].end()
                                    ? streamed_x->run(T_iajbkc_[ilm], S_tno_xosv_[o0].at(ilm)) : it_x->second;
                                cg::permute(cg::PermuteFormatString(std::string("abc <- ") + kTriplesPermStrs[canon_pid]),
                                            1.0, &X_sum, val, source);
                                continue;
                            }
                            auto it = hh_coeffs.find(ilm);
                            if (it == hh_coeffs.end()) {
                                it = hh_coeffs.emplace(ilm, std::array<double, 6>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}).first;
                            }
                            it->second[canon_pid] += val;
                            if (ilm != ijk && !tno_overlap_cache.count(ilm)) {
                                tno_overlap_cache.emplace(ilm, build_overlap(lmotriplet_to_paos_[ilm], X_tno_[ilm], "S_ijk_ilm"));
                            }
                        }
                    }
                    if (shared_ladder) {
                        const size_t n = ntno_ijk;
                        project_3d_tno_into(X_sum, S_tno_xosv_[o0].at(ijk), X_sum.dim(0), n, 1.0, 1.0,
                            TensorView<double, 3>(R_iajbkc[ijk].data(), Dim<3>{n, n, n}));
                    }
                }
                std::vector<std::pair<int, std::array<double, 6>>> hh_sorted(hh_coeffs.begin(), hh_coeffs.end());
                std::sort(hh_sorted.begin(), hh_sorted.end(), [&](const auto& a, const auto& b) {
                    return n_tno_[a.first] < n_tno_[b.first];
                });

                Tensor<double, 3>& R_ijk = R_iajbkc[ijk];
                std::array<Tensor<double, 3>, 5> H_acc_bufs;
                std::array<bool, 6> H_init{true, false, false, false, false, false};
                auto get_acc = [&](int p) -> Tensor<double, 3>& {
                    if (p == 0) return R_ijk;
                    if (!H_init[p]) {
                        H_acc_bufs[p - 1] = Tensor<double, 3>("H_acc_ilm", ntno_ijk, ntno_ijk, ntno_ijk);
                    }
                    return H_acc_bufs[p - 1];
                };

                for (const auto& [ilm, coeffs] : hh_sorted) {
                    int nz_count = 0;
                    int last_p = -1;
                    for (int p = 0; p < 6; ++p) {
                        if (std::fabs(coeffs[p]) >= 1.0e-15) { ++nz_count; last_p = p; }
                    }
                    if (nz_count == 0) continue;

                    if (ilm == ijk) {
                        for (int p = 0; p < 6; ++p) {
                            if (std::fabs(coeffs[p]) < 1.0e-15) continue;
                            auto& acc = get_acc(p);
                            cg::axpby(coeffs[p], T_iajbkc_[ijk], H_init[p] ? 1.0 : 0.0, &acc);
                            H_init[p] = true;
                        }
                        continue;
                    }

                    const auto& S_ijk_ilm = tno_overlap_cache.at(ilm);
                    const Dim<3> nv3_dim{static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk), static_cast<size_t>(ntno_ijk)};
                    if (nz_count == 1) {
                        auto& acc = get_acc(last_p);
                        project_3d_tno_into(T_iajbkc_[ilm], S_ijk_ilm, n_tno_[ilm], ntno_ijk,
                                            coeffs[last_p], H_init[last_p] ? 1.0 : 0.0,
                                            TensorView<double, 3>(acc.data(), nv3_dim));
                        H_init[last_p] = true;
                    } else {
                        project_3d_tno_into(T_iajbkc_[ilm], S_ijk_ilm, n_tno_[ilm], ntno_ijk, 1.0, 0.0,
                                            TensorView<double, 3>(T_canon_ljk.data(), nv3_dim));
                        for (int p = 0; p < 6; ++p) {
                            if (std::fabs(coeffs[p]) < 1.0e-15) continue;
                            auto& acc = get_acc(p);
                            cg::axpby(coeffs[p], T_canon_ljk, H_init[p] ? 1.0 : 0.0, &acc);
                            H_init[p] = true;
                        }
                    }
                }

                for (int p = 1; p < 6; ++p) {
                    if (!H_init[p]) continue;
                    cg::permute(cg::PermuteFormatString(std::string("abc <- ") + kTriplesPermStrs[p]),
                                1.0, &R_ijk, 1.0, H_acc_bufs[p - 1]);
                }

                // Eq. (111) only. No T1 dressing, rings or ladders on a frozen neighbor.
                if (!weak_fock[0].empty()) {
                    const std::array<int, 3> occ{i, j, k};
                    for (int p = 0; p < 3; ++p) {
                        for (const auto& [m, f] : weak_fock[0][occ[p]]) {
                            auto src = occ;
                            src[p] = m;
                            const auto [u, v, w] = src;
                            const int uvw = domain_index(i_j_k_to_ijk_, triplet_key(u, v, w, naocc));
                            if (uvw < 0 || !weak_triplets_[uvw]) continue;
                            const auto S = tensor_overlap(X_tno_[ijk],
                                subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmotriplet_to_paos_[uvw]),
                                X_tno_[uvw]);
                            cg::axpy(-f, matmul_3d_permuted(T_iajbkc_[uvw], S, n_tno_[uvw], ntno_ijk, u, v, w), &R_ijk);
                        }
                    }
                }
                } catch (const std::exception& e) {
                    omp_err.record("DLPNO-CCSDT compute_R_iajbkc failed for triplet " + std::to_string(ijk) +
                                       " (naux=" + std::to_string(naux_ijk) + ", nlmo=" + std::to_string(nlmo_ijk) +
                                       ", ntno=" + std::to_string(ntno_ijk) + ")",
                                   e);
                } catch (...) {
                    omp_err.record_unknown("DLPNO-CCSDT compute_R_iajbkc failed for triplet " + std::to_string(ijk));
                }
            }
        }
        omp_err.rethrow_if_failed();
        return;
    }

    // === Adjoint Lambda3 path ===
    auto drho = triplet_density_.empty() ? SinglesList{} : diagonal_density();
    OmpFirstError adj_err;
#pragma omp parallel
    {
    std::optional<Lambda3RingGraph> ring;
    std::optional<Lambda3Projection> projection;
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < static_cast<int>(n_lmo_triplets); ++ijk_sorted) {
        if (adj_err.has_error()) continue;
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        const int ntno_ijk = n_tno_[ijk];
        const int naux_ijk = static_cast<int>(q_io_[ijk].dim(0));
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        try {

        Tensor<double, 3>& R_ijk = R_iajbkc[ijk];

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

            const int mjk = connected_triplet(i_j_k_to_ijk_, triplet_key(m, j, k, naocc));
            if (mjk != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mjk]);
            }

            const int imk = connected_triplet(i_j_k_to_ijk_, triplet_key(i, m, k, naocc));
            if (imk != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[imk]);
            }

            const int ijm = connected_triplet(i_j_k_to_ijk_, triplet_key(i, j, m, naocc));
            if (ijm != -1) {
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ijm]);
            }

            for (const int l : lmotriplet_to_lmos_[ijk]) {
                int li = i_j_to_ij_[l][i], lj = i_j_to_ij_[l][j], lk = i_j_to_ij_[l][k], ml = i_j_to_ij_[m][l];
                if (ml == -1) continue;

                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[li]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[lj]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[lk]);
                triplet_ext_domain = merge_lists(triplet_ext_domain, lmopair_to_paos_[ml]);

                const int mli = connected_triplet(i_j_k_to_ijk_, triplet_key(m, l, i, naocc));
                if (mli != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mli]);
                }

                const int mlj = connected_triplet(i_j_k_to_ijk_, triplet_key(m, l, j, naocc));
                if (mlj != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mlj]);
                }

                const int mlk = connected_triplet(i_j_k_to_ijk_, triplet_key(m, l, k, naocc));
                if (mlk != -1) {
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[mlk]);
                }
            } // end l
        } // end m

        // Semi-direct computation of TNO overlaps
        auto S_ijk = tensor_gemm<true, false>(
            X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], triplet_ext_domain), "S_ijk");
        auto compute_overlap_with = [&](const std::vector<int>& paos, const Tensor<double, 2>& X_other, const char* name) {
            if (paos.size() == triplet_ext_domain.size()) {
                return tensor_gemm<false, false>(S_ijk, X_other, name);
            }
            const auto cols = index_list(triplet_ext_domain, paos);
            return tensor_gemm<false, false>(subtensor_cols(S_ijk, cols), X_other, name);
        };

        std::array<int, 3> ijk_idx = {i, j, k};
        std::array<const Tensor<double, 2>*, 3> q_io_list = {&q_io_[ijk], &q_jo_[ijk], &q_ko_[ijk]};
        std::array<const Tensor<double, 2>*, 3> q_iv_list = {&q_iv_[ijk], &q_jv_[ijk], &q_kv_[ijk]};

        std::vector<Tensor<double, 1>> T_i_list(3);
        std::vector<Tensor<double, 2>> q_io_t1_list(3);
        std::vector<Tensor<double, 2>> q_iv_t1_list(3);
        std::vector<Tensor<double, 1>> F_li_list(3);

        for (int idx = 0; idx < 3; ++idx) {
            int o = ijk_idx[idx];
            auto o_ijk = std::find(lmotriplet_to_lmos_[ijk].begin(), lmotriplet_to_lmos_[ijk].end(), o) - lmotriplet_to_lmos_[ijk].begin();
            T_i_list[idx] = Tensor<double, 1>("T_i", ntno_ijk);
            ::memcpy(T_i_list[idx].data(), &(T_n_ijk_[ijk])(o_ijk, 0), ntno_ijk * sizeof(double));
            q_iv_t1_list[idx] = *q_iv_list[idx];
            q_io_t1_list[idx] = *q_io_list[idx];

            F_li_list[idx] = Tensor<double, 1>("F_li", nlmo_ijk);
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                F_li_list[idx](l_ijk) = F_lmo_(lmotriplet_to_lmos_[ijk][l_ijk], o);
            }
        }

        // Bare F_ld and F_ad before T1-dressing
        Tensor<double, 3> q_vv_t1 = q_vv_[ijk];
        Tensor<double, 1> gamma_Q("gamma_Q", naux_ijk);
        auto F_ld = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, lmotriplet_to_lmos_[ijk], lmotriplet_to_paos_[ijk]),
            X_tno_[ijk], "F_ld");
        Tensor<double, 2> F_ad("F_ad", ntno_ijk, ntno_ijk);
        F_ad.zero();
        for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
            F_ad(a_ijk, a_ijk) = e_tno_[ijk](a_ijk);
        }

        // DF T1-dressing (Eqs. (20)-(26), Alg. S1), dressed Fock build (Eqs. (27)-(31), Alg. S2),
        // and four-index K_ldme integral tensor.
        Tensor<double, 4> K_ldme("K_ldme", nlmo_ijk, ntno_ijk, nlmo_ijk, ntno_ijk);
        {
            Tensor<double, 2> q_iv_t1_temp("q_iv_t1_temp", naux_ijk, nlmo_ijk);
            for (int idx = 0; idx < 3; ++idx) {
                cg::gemm<false, false>(-1.0, *q_io_list[idx], T_n_ijk_[ijk], 1.0, &q_iv_t1_list[idx]);
                cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1_list[idx], 1.0, q_vv_[ijk], T_i_list[idx]);
                cg::einsum("Ql <- Qlb ; b", &q_iv_t1_temp, q_ov_[ijk], T_i_list[idx]);
                cg::gemm<false, false>(-1.0, q_iv_t1_temp, T_n_ijk_[ijk], 1.0, &q_iv_t1_list[idx]);
                cg::einsum("Ql <- Qla ; a", 1.0, &q_io_t1_list[idx], 1.0, q_ov_[ijk], T_i_list[idx]);
            }
            cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov_[ijk], T_n_ijk_[ijk]);
            // TriplesAdjoint uses the one-spin density convention.
            if (triplet_density_.empty()) cg::einsum("Q <- Qme ; me", &gamma_Q, q_ov_[ijk], T_n_ijk_[ijk]);
            else cg::axpby(0.5, rho_Q_[triplet_density_[ijk]], 0.0, &gamma_Q);

            // F_ld
            cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, 2.0, q_ov_[ijk], gamma_Q);
            Tensor<double, 3> F_ld_K_temp("F_ld_K_temp", naux_ijk, nlmo_ijk, nlmo_ijk);
            cg::einsum("Qlm <- Qle ; me", &F_ld_K_temp, q_ov_[ijk], T_n_ijk_[ijk]);
            cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K_temp, q_ov_[ijk]);

            // F_li, F_lj, F_lk
            Tensor<double, 2> F_li_K_temp("F_li_K_temp", naux_ijk, ntno_ijk);
            for (int idx = 0; idx < 3; ++idx) {
                cg::einsum("l <- Ql ; Q", 1.0, &F_li_list[idx], 2.0, *q_io_list[idx], gamma_Q);
                cg::gemm<false, false>(1.0, *q_io_list[idx], T_n_ijk_[ijk], 0.0, &F_li_K_temp);
                cg::einsum("l <- Qla ; Qa", 1.0, &F_li_list[idx], -1.0, q_ov_[ijk], F_li_K_temp);
                cg::einsum("l <- ld ; d", 1.0, &F_li_list[idx], 1.0, F_ld, T_i_list[idx]);
            }

            // F_ad
            cg::einsum("ad <- Qad ; Q", 1.0, &F_ad, 2.0, q_vv_[ijk], gamma_Q);
            Tensor<double, 3> F_ad_K_temp("F_ad_K_temp", naux_ijk, ntno_ijk, nlmo_ijk);
            cg::einsum("Qam <- Qae ; me", &F_ad_K_temp, q_vv_[ijk], T_n_ijk_[ijk]);
            cg::einsum("ad <- Qam ; Qmd", 1.0, &F_ad, -1.0, F_ad_K_temp, q_ov_[ijk]);
            cg::gemm<true, false>(-1.0, T_n_ijk_[ijk], F_ld, 1.0, &F_ad);

            cg::einsum("ldme <- Qld ; Qme", &K_ldme, q_ov_[ijk], q_ov_[ijk]);
        }

        // T_lm and U_lm = 2 T_lm - T_lm^T projected once per triplet domain.
        const auto& lmos_ijk = lmotriplet_to_lmos_[ijk];
        std::array<int, 3> occ_pos;
        for (int p = 0; p < 3; ++p) {
            occ_pos[p] = static_cast<int>(std::find(lmos_ijk.begin(), lmos_ijk.end(), ijk_idx[p]) - lmos_ijk.begin());
        }
        Tensor<double, 4> T_lm("T_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
        Tensor<double, 4> U_lm("U_lm", nlmo_ijk, nlmo_ijk, ntno_ijk, ntno_ijk);
        T_lm.zero();
        U_lm.zero();
        std::unordered_map<int, Tensor<double, 2>> pno_overlap_cache;
        std::unordered_map<int, Tensor<double, 2>> tno_overlap_cache;
        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            const int l = lmos_ijk[l_ijk];
            for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                const int m = lmos_ijk[m_ijk];
                const int lm = connected_pair(l, m);
                if (lm == -1) continue;

                auto it_lm = pno_overlap_cache.find(lm);
                if (it_lm == pno_overlap_cache.end()) {
                    it_lm = pno_overlap_cache.emplace(
                        lm, compute_overlap_with(lmopair_to_paos_[lm], X_pno_[lm], "S_ijk_lm")).first;
                }
                auto T_lm_ijk = tensor_project(it_lm->second, T_iajb_[lm], false, "T_lm_ijk");
                auto T_slice = T_lm(l_ijk, m_ijk, All, All);
                auto U_slice = U_lm(l_ijk, m_ijk, All, All);
                cg::permute("ab <- ab", 0.0, &T_slice, 1.0, T_lm_ijk);
                cg::permute("ab <- ab", 0.0, &U_slice, 2.0, T_lm_ijk);
                cg::permute("ab <- ba", 1.0, &U_slice, -1.0, T_lm_ijk);
            }
        }

        std::vector<std::tuple<int, int, int>> long_perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                                std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                                std::make_tuple(k, i, j), std::make_tuple(k, j, i)};
        std::vector<std::tuple<int, int, int>> long_perms_idx = {std::make_tuple(0, 1, 2), std::make_tuple(0, 2, 1),
                                                                    std::make_tuple(1, 0, 2), std::make_tuple(1, 2, 0),
                                                                    std::make_tuple(2, 0, 1), std::make_tuple(2, 1, 0)};
        std::vector<std::tuple<int, int, int>> short_perms = {std::make_tuple(i, j, k), std::make_tuple(j, i, k), std::make_tuple(k, j, i)};
        std::vector<std::tuple<int, int, int>> short_perms_idx = {std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};

        using Intermediates = Lambda3Intermediates<1>;
        Intermediates::Block local;
        Intermediates::Particle local_particle;
        Intermediates::Ring local_ring;
        Intermediates::Ladder local_ladder;
        auto& fixed = lambda3_ints ? lambda3_ints->get(ijk, local) : local;
        auto& rho_ljck_list = fixed.ljck;
        auto& chi_li_list = fixed.li[0];
        auto& chi_ad = fixed.ad[0];
        auto& chi_jk_list = fixed.lmjk[0];
        auto& rho_dbck_list = fixed.dbck ? *fixed.dbck : local_particle;
        auto& ring_chi = fixed.ring ? *fixed.ring : local_ring;
        auto& chi_lida_list = ring_chi.exchange[0];
        auto& chi_ldai_list = ring_chi.direct[0];
        auto& chi_dbec = (fixed.ladder ? *fixed.ladder : local_ladder)[0];
        const bool build_particle = !fixed.ready || !fixed.dbck;
        const bool build_ring = !fixed.ready || !fixed.ring;
        const bool build_ladder = !fixed.ready || (!fixed.ladder && !fixed.chi_rank);
        if (fixed.ready && fixed.chi_rank) lambda3_ints->read_chi(ijk, ntno_ijk, local_ladder);
        if (!fixed.ready) {
            chi_ad = F_ad;
            for (int idx = 0; idx < 3; ++idx) {
                chi_li_list[idx] = F_li_list[idx];
                chi_jk_list[idx] = Tensor<double, 2>("chi_jk", nlmo_ijk, nlmo_ijk);
            }
            for (auto& block : rho_ljck_list) block = Tensor<double, 2>("rho_ljck", nlmo_ijk, ntno_ijk);
        }
        if (build_particle) {
            for (auto& block : rho_dbck_list) block = Tensor<double, 3>("rho_dbck_list", ntno_ijk, ntno_ijk, ntno_ijk);
        }
        if (build_ladder) chi_dbec = Tensor<double, 4>("chi_dbec", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
        if (build_ring) {
            for (int idx = 0; idx < 3; ++idx) {
                chi_lida_list[idx] = Tensor<double, 3>("chi_lida", nlmo_ijk, ntno_ijk, ntno_ijk);
                chi_ldai_list[idx] = Tensor<double, 3>("chi_ldai", nlmo_ijk, ntno_ijk, ntno_ijk);
            }
        }

        std::vector<TensorView<double, 3>> T_mi_views, U_mi_views, T_im_views;
        T_mi_views.reserve(3);
        U_mi_views.reserve(3);
        T_im_views.reserve(3);
        for (int idx = 0; idx < 3; ++idx) {
            T_mi_views.push_back(T_lm(All, occ_pos[idx], All, All));
            U_mi_views.push_back(U_lm(All, occ_pos[idx], All, All));
            T_im_views.push_back(T_lm(occ_pos[idx], All, All, All));
        }

        // Intermediates rho_dbck (Eq. 101), rho_ljck (Eq. 102), and chi (Eqs. 104-109).
        {
            std::array<Tensor<double, 2>, 3> q_c_U;
            for (int idx = 0; idx < 3; ++idx) {
                q_c_U[idx] = Tensor<double, 2>("q_c_U", naux_ijk, ntno_ijk);
                cg::einsum("Qc <- Qle ; lec", &q_c_U[idx], q_ov_[ijk], U_mi_views[idx]);
            }
            if (build_particle) {
                Tensor<double, 3> K_limd("K_limd", nlmo_ijk, nlmo_ijk, ntno_ijk);
                for (int idx = 0; idx < 3; ++idx) {
                    Tensor<double, 2> q_c_sum = q_iv_t1_list[idx];
                    cg::axpy(1.0, q_c_U[idx], &q_c_sum);
                    cg::einsum("dbc <- Qdb ; Qc", &rho_dbck_list[idx], q_vv_t1, q_c_sum);
                    cg::einsum("dbc <- ld ; lbc", 1.0, &rho_dbck_list[idx], -1.0, F_ld, T_mi_views[idx]);
                    cg::einsum("lmd <- Ql ; Qmd", &K_limd, q_io_t1_list[idx], q_ov_[ijk]);
                    cg::einsum("dbc <- lmd ; mlbc", 1.0, &rho_dbck_list[idx], 1.0, K_limd, T_lm);
                }

                // Factorized K_dble(d,b,l,e) = sum_Q B_ov(Q,l,d) B_vv(Q,e,b) shared across idx=0,1,2
                // (matches TripletMainGraph, replacing the nlmo-loop with contiguous BLAS DGEMMs).
                Tensor<double, 4> K_dble("K_dble", ntno_ijk, ntno_ijk, nlmo_ijk, ntno_ijk);
                cg::einsum("dble <- Qld ; Qeb", 0.0, &K_dble, 1.0, q_ov_[ijk], q_vv_t1);
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("dbc <- dble ; lec", 1.0, &rho_dbck_list[idx], -1.0, K_dble, T_mi_views[idx]);
                    cg::einsum("dcb <- dble ; lce", 1.0, &rho_dbck_list[idx], -1.0, K_dble, T_mi_views[idx]);
                }
            }
            if (!fixed.ready) {
                std::array<Tensor<double, 3>, 3> K_mdl_list;
                for (int p = 0; p < 3; ++p) {
                    K_mdl_list[p] = Tensor<double, 3>("K_mdl", nlmo_ijk, ntno_ijk, nlmo_ijk);
                    cg::einsum("mdl <- Qmd ; Ql", &K_mdl_list[p], q_ov_[ijk], q_io_t1_list[p]);
                }
                Tensor<double, 3> q_ld_int("q_ld_int", naux_ijk, nlmo_ijk, ntno_ijk);
                for (size_t idx = 0; idx < long_perms.size(); ++idx) {
                    auto& [i_idx, j_idx, k_idx] = long_perms_idx[idx];
                    const auto T_jk = T_lm(occ_pos[j_idx], occ_pos[k_idx], All, All);
                    cg::gemm<true, false>(1.0, q_io_t1_list[j_idx], q_iv_t1_list[k_idx], 0.0, &rho_ljck_list[idx]);
                    cg::einsum("lc <- mdl ; mdc", 1.0, &rho_ljck_list[idx],  1.0, K_mdl_list[j_idx], U_mi_views[k_idx]);
                    cg::einsum("lc <- ldm ; mdc", 1.0, &rho_ljck_list[idx], -1.0, K_mdl_list[j_idx], T_mi_views[k_idx]);
                    cg::einsum("lc <- ldm ; mdc", 1.0, &rho_ljck_list[idx], -1.0, K_mdl_list[k_idx], T_im_views[j_idx]);
                    cg::einsum("Qld <- Qle ; ed", &q_ld_int, q_ov_[ijk], T_jk);
                    cg::einsum("lc <- Qld ; Qdc", 1.0, &rho_ljck_list[idx], 1.0, q_ld_int, q_vv_t1);
                }
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("l <- Qld ; Qd", 1.0, &chi_li_list[idx], 1.0, q_ov_[ijk], q_c_U[idx]);
                }
                cg::einsum("ad <- mlea ; meld", 1.0, &chi_ad, -2.0, T_lm, K_ldme);
                cg::einsum("ad <- mlae ; meld", 1.0, &chi_ad,  1.0, T_lm, K_ldme);

                Tensor<double, 3> chi_jk_temp("chi_jk_temp", naux_ijk, nlmo_ijk, ntno_ijk);
                for (size_t idx = 0; idx < short_perms.size(); ++idx) {
                    auto& [i_idx, j_idx, k_idx] = short_perms_idx[idx];
                    const auto T_jk = T_lm(occ_pos[j_idx], occ_pos[k_idx], All, All);
                    cg::gemm<true, false>(1.0, q_io_t1_list[j_idx], q_io_t1_list[k_idx], 0.0, &chi_jk_list[idx]);
                    cg::einsum("Qle <- Qld ; de", &chi_jk_temp, q_ov_[ijk], T_jk);
                    cg::einsum("lm <- Qle ; Qme", 1.0, &chi_jk_list[idx], 1.0, chi_jk_temp, q_ov_[ijk]);
                }
            }
            if (build_ladder) {
                cg::einsum("debc <- Qdb ; Qec", &chi_dbec, q_vv_t1, q_vv_t1);
                cg::einsum("debc <- ldme ; lmbc", 1.0, &chi_dbec, 1.0, K_ldme, T_lm);
                if (fixed.chi_rank) lambda3_ints->write_chi(ijk, local_ladder);
            }
            if (build_ring) {
                for (int idx = 0; idx < 3; ++idx) {
                    cg::einsum("lda <- Ql ; Qda", &chi_lida_list[idx], q_io_t1_list[idx], q_vv_t1);
                    cg::einsum("lda <- mdle ; mea", 1.0, &chi_lida_list[idx], -1.0, K_ldme, T_im_views[idx]);
                    cg::einsum("lda <- Qld ; Qa", &chi_ldai_list[idx], q_ov_[ijk], q_iv_t1_list[idx]);
                    cg::einsum("lda <- lemd ; mea", 1.0, &chi_ldai_list[idx], -1.0, K_ldme, T_mi_views[idx]);
                    cg::einsum("lda <- ldme ; mea", 1.0, &chi_ldai_list[idx],  1.0, K_ldme, U_mi_views[idx]);
                }
            }
            // Both rho adjoints need Qc even when every right-hand block is retained.
            for (int idx = 0; idx < 3; ++idx) {
                cg::axpy(1.0, q_c_U[idx], &q_iv_t1_list[idx]);
            }
        }

        // Remaining triples contributions to rho_dbck (Eq. 101) and rho_ljck (Eq. 102)
        if (build_particle) {
            for (int idx = 0; idx < 3; ++idx) {
                const int o = ijk_idx[idx];
                const int oo = i_j_to_ij_[o][o];
                const auto& S_ijk_oo = rho_x ? S_tno_xosv_[o].at(ijk) : pno_overlap_cache.at(oo);
                project_3d_tno_into(rho_dbck_cont[o], S_ijk_oo, S_ijk_oo.dim(1), ntno_ijk, 1.0, 1.0,
                                    TensorView<double, 3>(rho_dbck_list[idx].data(),
                                                          Dim<3>{static_cast<size_t>(ntno_ijk),
                                                                 static_cast<size_t>(ntno_ijk),
                                                                 static_cast<size_t>(ntno_ijk)}));
            }
        }

        Tensor<double, 3> T_proj_buf("T_proj_buf", ntno_ijk, ntno_ijk, ntno_ijk);
        constexpr std::array<const char*, 6> W_target_labels = {"abc", "acb", "bac", "cab", "bca", "cba"};

        {
            // === Adjoint Lambda3 contractions ===
            // Cache canonical 3D triplet projections into TNO(ijk) ONCE per unique neighbor domain
            // across long_perms (rho_ljck), short_perms (ljk), and ilm_groups (3-4x fewer 3D projections).
            const size_t nv = static_cast<size_t>(ntno_ijk);
            const Dim<3> tno3_dim{nv, nv, nv};
            auto get_tno_overlap = [&](int nbr) -> const Tensor<double, 2>& {
                auto it_s = tno_overlap_cache.find(nbr);
                if (it_s == tno_overlap_cache.end()) {
                    it_s = tno_overlap_cache.emplace(
                        nbr, compute_overlap_with(lmotriplet_to_paos_[nbr], X_tno_[nbr], "S_ijk_nbr")).first;
                }
                return it_s->second;
            };
            // The self block aliases T_iajbkc_. Only one additional neighbor is
            // consumed at a time once the bounded cache fills.
            Tensor<double, 3> streamed_t3;
            std::unordered_map<int, Tensor<double, 3>> T_tno_proj_cache;
            auto get_t3_in_tno = [&](int nbr) -> const Tensor<double, 3>& {
                if (nbr == ijk) return T_iajbkc_[ijk];
                const auto it = T_tno_proj_cache.find(nbr);
                if (it != T_tno_proj_cache.end()) return it->second;
                auto& proj = T_tno_proj_cache.size() < t3_neighbor_slots ? T_tno_proj_cache[nbr] : streamed_t3;
                if (!proj.data()) proj = Tensor<double, 3>("T_nbr_tno", ntno_ijk, ntno_ijk, ntno_ijk);
                project_3d_tno_into(T_iajbkc_[nbr], get_tno_overlap(nbr), n_tno_[nbr], ntno_ijk, 1.0, 0.0,
                                    TensorView<double, 3>(proj.data(), tno3_dim));
                return proj;
            };

            if (!fixed.ready) {
                Tensor<double, 3> Z_proj_buf("Z_proj_buf", ntno_ijk, ntno_ijk, ntno_ijk);
                for (size_t idx = 0; idx < long_perms.size(); ++idx) {
                    auto& [p_i, p_j, p_k] = long_perms[idx];
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        const int mjk = connected_triplet(i_j_k_to_ijk_, triplet_key(m, p_j, p_k, naocc));
                        if (mjk == -1) continue;

                        if (source_rho) {
                            project_source_hole(mjk, m, p_j, p_k, lmos_ijk, get_tno_overlap(mjk), rho_ljck_list[idx], hole, false);
                            continue;
                        }
                        const Tensor<double, 3>& T_base = get_t3_in_tno(mjk);
                        const char* ord = triples_perm_order(m, p_j, p_k);
                        const Tensor<double, 3>* T_ptr = &T_base;
                        if (ord[0] != 'a' || ord[1] != 'b' || ord[2] != 'c') {
                            cg::permute(cg::PermuteFormatString(std::string("abc <- ") + ord), 0.0, &T_proj_buf, 1.0, T_base);
                            T_ptr = &T_proj_buf;
                        }
                        TensorView<double, 3> K_meld_slice = K_ldme(m_ijk, All, All, All);
                        cg::axpby(2.0, *T_ptr, 0.0, &Z_proj_buf);
                        cg::permute("abc <- cba", 1.0, &Z_proj_buf, -1.0, *T_ptr);
                        cg::permute("abc <- bac", 1.0, &Z_proj_buf, -1.0, *T_ptr);
                        cg::einsum("lc <- eld ; edc", 1.0, &rho_ljck_list[idx], 1.0, K_meld_slice, Z_proj_buf);
                    }
                }
                fixed.ready = true;
            }
            std::array<Tensor<double, 3>, 3> D_dbck;
            std::vector<TriplesAdjoint> densities;
            for (auto& D : D_dbck) {
                D = Tensor<double, 3>("D_dbck", ntno_ijk, ntno_ijk, ntno_ijk);
                D.zero();
            }
            densities.emplace_back(0, 1, occ_pos, q_ov_[ijk], q_vv_t1, F_ld,
                std::array<const Tensor<double, 2>*, 3>{&q_io_t1_list[0], &q_io_t1_list[1], &q_io_t1_list[2]},
                std::array<const Tensor<double, 2>*, 3>{&q_iv_t1_list[0], &q_iv_t1_list[1], &q_iv_t1_list[2]},
                std::array<const Tensor<double, 4>*, 2>{&T_lm}, std::array<const Tensor<double, 4>*, 2>{&K_ldme});

            // Eq. (27) and the repeated-column symmetry are built into B.
            if (!projection) projection.emplace();
            Tensor<double, 3> L_ijk("Lambda3", ntno_ijk, ntno_ijk, ntno_ijk);
            RHFSpinSpace<3>::transform<true>(L_ijk, (*lambda_iajbkc)[ijk].data(), i == j ? 0 : j == k ? 1 : -1);

            TriplesAdjoint::HoleSources holes{};
            Tensor<double, 3> D_edc("D_edc", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> L_mjk("L_mjk", ntno_ijk, ntno_ijk, ntno_ijk);
            for (size_t idx = 0; idx < long_perms.size(); ++idx) {
                auto& [p_i, p_j, p_k] = long_perms[idx];
                auto& [i_idx, j_idx, k_idx] = long_perms_idx[idx];
                const char* w_lbl = W_target_labels[idx];

                auto T_ij_view = T_lm(occ_pos[i_idx], occ_pos[j_idx], All, All);
                auto& D = densities[0];
                auto dT_ij = D.dT[0](occ_pos[i_idx], occ_pos[j_idx], All, All);
                auto dT_il = D.dT[0](occ_pos[i_idx], All, All, All);
                // Matthews (2014), App. B, Eq. (B.3), Lambda_4 = 0.
                // D_k(d,b,c) = sum_a t_ij(a,d) lambda_ijk(a,b,c).
                cg::einsum(cg::EinsumFormatString(std::string("dbc <- ad ; ") + w_lbl),
                           1.0, &D_dbck[k_idx], 1.0, T_ij_view, L_ijk);
                cg::einsum(cg::EinsumFormatString(std::string("ad <- dbc ; ") + w_lbl),
                           1.0, &dT_ij, 1.0, rho_dbck_list[k_idx], L_ijk);
                cg::einsum(cg::EinsumFormatString(std::string("lab <- lc ; ") + w_lbl),
                           1.0, &dT_il, -1.0, rho_ljck_list[idx], L_ijk);
                // Reuse temporary rho storage only when the right block is not retained.
                auto& D_jk = local.ljck[idx];
                if (&fixed != &local) D_jk = Tensor<double, 2>("D_ljck", nlmo_ijk, ntno_ijk);
                holes[j_idx][k_idx] = &D_jk;
                cg::einsum(cg::EinsumFormatString(std::string("lc <- lab ; ") + w_lbl),
                           0.0, &D_jk, -1.0, T_im_views[i_idx], L_ijk);
                D.rho_hole(j_idx, k_idx, D_jk, D);
                for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                    int m = lmos_ijk[m_ijk];
                    const int mjk = connected_triplet(i_j_k_to_ijk_, triplet_key(m, p_j, p_k, naocc));
                    if (mjk == -1) continue;

                    const auto& S_ijk_mjk = get_tno_overlap(mjk);
                    if (source_rho) {
                        project_source_hole(mjk, m, p_j, p_k, lmos_ijk, S_ijk_mjk, D_jk, d_hole, true);
                        continue;
                    }

                    TensorView<double, 3> K_meld = K_ldme(m_ijk, All, All, All);
                    cg::einsum("edc <- eld ; lc", &D_edc, K_meld, D_jk);
                    cg::permute("abc <- abc", 0.0, &L_mjk,  2.0, D_edc);
                    cg::permute("abc <- bac", 1.0, &L_mjk, -1.0, D_edc);
                    cg::permute("abc <- cba", 1.0, &L_mjk, -1.0, D_edc);
                    accumulate_lambda3(projection, R_iajbkc[mjk], L_mjk, S_ijk_mjk, m, p_j, p_k);
                }
            }

            // Short-permutation V adjoint contribution: permute T_iajbkc_[ijk] into Tperm once per idx
            // so all O(ntno^5) ladder and dV contractions use contiguous Einsums cg::einsum layouts.
            constexpr std::array<const char*, 3> V_flush_specs = {"abc <- abc", "abc <- bac", "abc <- cba"};
            Tensor<double, 3> Vperm("V_iajbkc", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> Tperm("T_iajbkc_perm", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> Z_perm("Z_perm", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> L_ljk_buf("L_ljk", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> Z("Z_ijk", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 4> D_bcde("D_bcde", ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> D_ladi("D_ladi", nlmo_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 3> D_lida("D_lida", nlmo_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 2> D_lm("D_lm", nlmo_ijk, nlmo_ijk);
            for (size_t idx = 0; idx < short_perms.size(); ++idx) {
                auto &[pi, pj, pk] = short_perms[idx];
                auto &[i_idx, j_idx, k_idx] = short_perms_idx[idx];

                auto& D = densities[0];
                if (idx == 0) {
                    cg::axpby(1.0, L_ijk, 0.0, &Vperm);
                    cg::axpby(1.0, T_iajbkc_[ijk], 0.0, &Tperm);
                } else {
                    cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), 0.0, &Vperm, 1.0, L_ijk);
                    cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), 0.0, &Tperm, 1.0, T_iajbkc_[ijk]);
                }
                cg::einsum("dbc <- ad ; abc", 0.0, &Z_perm, 1.0, chi_ad, Vperm);
                cg::einsum("ade <- debc ; abc", 1.0, &Z_perm, 1.0, chi_dbec, Vperm);
                if (idx == 0) {
                    cg::axpby(1.0, Z_perm, 0.0, &Z);
                } else {
                    cg::permute(cg::PermuteFormatString(V_flush_specs[idx]), 0.0, &Z, 1.0, Z_perm);
                }
                cg::einsum("ad <- abc ; dbc", 1.0, &D.dFad, 1.0, Vperm, Tperm);
                // All three short permutations differentiate the same chi_dbec.
                cg::einsum("bcde <- abc ; ade", idx == 0 ? 0.0 : 1.0, &D_bcde, 1.0, Vperm, Tperm);
                D_ladi.zero();
                D_lida.zero();
                D_lm.zero();
                accumulate_lambda3_local(R_ijk, Z, 1.0);

                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    const int ljk = connected_triplet(i_j_k_to_ijk_, triplet_key(l, pj, pk, naocc));
                    if (ljk == -1) continue;

                    const Tensor<double, 3>& T_base = get_t3_in_tno(ljk);
                    const auto& S_ijk_ljk = get_tno_overlap(ljk);

                    const char* ljk_order = triples_perm_order(l, pj, pk);
                    const Tensor<double, 3>* T_ptr = &T_base;
                    if (ljk_order[0] != 'a' || ljk_order[1] != 'b' || ljk_order[2] != 'c') {
                        cg::permute(cg::PermuteFormatString(std::string("abc <- ") + ljk_order), 0.0, &T_proj_buf, 1.0, T_base);
                        T_ptr = &T_proj_buf;
                    }
                    TensorView<double, 2> chi_lida = chi_lida_list[i_idx](l_ijk, All, All);
                    TensorView<double, 2> chi_ldai = chi_ldai_list[i_idx](l_ijk, All, All);
                    auto direct = D_ladi(l_ijk, All, All);
                    auto exchange = D_lida(l_ijk, All, All);
                    cg::axpby(-chi_li_list[i_idx](l_ijk), Vperm, 0.0, &L_ljk_buf);
                    if (!ring) ring.emplace();
                    ring->execute_bound("V", Vperm, "T", *T_ptr, "chi_lida", chi_lida, "chi_ldai", chi_ldai,
                                        "L_ljk", L_ljk_buf, "direct", direct, "exchange", exchange);
                    densities[0].dFli[i_idx](l_ijk) -= cg::dot(Vperm, *T_ptr);
                    accumulate_lambda3(projection, R_iajbkc[ljk], L_ljk_buf, S_ijk_ljk, l, pj, pk);
                }

                struct HHAdjEntry {
                    int l_ijk;
                    int m_ijk;
                    int perm_id;
                    double weight;
                };
                std::unordered_map<int, std::vector<HHAdjEntry>> ilm_groups;
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    const int l = lmos_ijk[l_ijk];
                    for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
                        const int m = lmos_ijk[m_ijk];
                        const int ilm = connected_triplet(i_j_k_to_ijk_, triplet_key(pi, l, m, naocc));
                        if (ilm == -1) continue;
                        const int pid = triples_perm_to_idx(triples_perm_order(pi, l, m));
                        ilm_groups[ilm].push_back({l_ijk, m_ijk, pid, chi_jk_list[idx](l_ijk, m_ijk)});
                    }
                }
                std::array<Tensor<double, 3>, 6> Vperm_inv;
                for (int p = 0; p < 6; ++p) {
                    Vperm_inv[p] = Tensor<double, 3>("Vperm_inv", ntno_ijk, ntno_ijk, ntno_ijk);
                    cg::permute(cg::PermuteFormatString(std::string(kTriplesPermStrs[p]) + " <- abc"),
                                0.0, &Vperm_inv[p], 1.0, Vperm);
                }
                Tensor<double, 3> V_sum("V_sum", ntno_ijk, ntno_ijk, ntno_ijk);
                for (const auto& [ilm, entries] : ilm_groups) {
                    // Differentiate both the source T3 and chi using exactly the
                    // same effective overlap as the disjoint forward ladder.
                    const int l = lmos_ijk[entries.front().l_ijk], m = lmos_ijk[entries.front().m_ijk];
                    const bool via_x = shared_ladder && l != pj && l != pk && m != pj && m != pk;
                    Tensor<double, 2> S_eff;
                    Tensor<double, 3> T_eff;
                    if (via_x) {
                        S_eff = tensor_gemm<false, true>(S_tno_xosv_[pi].at(ijk), S_tno_xosv_[pi].at(ilm), "S_eff");
                        const size_t n = ntno_ijk;
                        T_eff = Tensor<double, 3>("T_eff", n, n, n);
                        project_3d_tno_into(T_iajbkc_[ilm], S_eff, n_tno_[ilm], n, 1.0, 0.0,
                            TensorView<double, 3>(T_eff.data(), Dim<3>{n, n, n}));
                    }
                    const auto& T_ilm_tno = via_x ? T_eff : get_t3_in_tno(ilm);
                    const auto& S_ijk_ilm = via_x ? S_eff : get_tno_overlap(ilm);

                    for (size_t e = 0; e < entries.size(); ++e) {
                        if (e == 0) {
                            cg::axpby(entries[e].weight, Vperm_inv[entries[e].perm_id], 0.0, &V_sum);
                        } else {
                            cg::axpy(entries[e].weight, Vperm_inv[entries[e].perm_id], &V_sum);
                        }
                    }
                    // The summed hole-hole source is already in canonical occupied order.
                    const auto& Z_ilm = projection->run(V_sum, S_ijk_ilm);
                    for (const auto& entry : entries) {
                        D_lm(entry.l_ijk, entry.m_ijk) = cg::dot(Vperm_inv[entry.perm_id], T_ilm_tno);
                    }
                    accumulate_lambda3_local(R_iajbkc[ilm], Z_ilm, 1.0);
                }

                D.direct_ring(i_idx, D_ladi, D);
                D.exchange_ring(i_idx, D_lida, D);
                D.ladder(j_idx, k_idx, D_lm, D);
            }

            auto& D = densities[0];
            D.ladder(D_bcde, D);
            for (int p = 0; p < 3; ++p) {
                const int ok = ijk_idx[p];
                D.rho_particle(p, D_dbck[p], D);
                const int kk = i_j_to_ij_[ok][ok];
                const auto& S_ijk_kk = rho_x ? S_tno_xosv_[ok].at(ijk) : pno_overlap_cache.at(kk);
                const auto& D_kk = projection->run(D_dbck[p], S_ijk_kk);
#ifdef _OPENMP
                omp_lock_t* lock = triples_striped_locks().for_ptr(&D_dbck_cont[ok]);
                omp_set_lock(lock);
                D_dbck_cont[ok] += D_kk;
                omp_unset_lock(lock);
#else
                D_dbck_cont[ok] += D_kk;
#endif
            }
            D.rho_exchange({&D_dbck[0], &D_dbck[1], &D_dbck[2]}, holes, D);
            D.reverse_dressed_virtual(densities);
            auto& dT_n = dT_n_ijk_[ijk];
            gamma_Q.zero();
            D.singles(T_n_ijk_[ijk], q_vv_[ijk], q_io_list, dT_n, gamma_Q);
            if (drho.empty()) cg::einsum("ld <- Qld ; Q", 1.0, &dT_n, 1.0, q_ov_[ijk], gamma_Q);
            else add_triplet_density_adjoint(ijk, gamma_Q, drho, 0.5);
            for (int l = 0; l < nlmo_ijk; ++l) {
                for (int m = 0; m < nlmo_ijk; ++m) {
                    const int lm = i_j_to_ij_[lmos_ijk[l]][lmos_ijk[m]];
                    if (lm == -1 || i_j_to_ij_weak_[lmos_ijk[l]][lmos_ijk[m]] != -1) continue;
                    const auto& S = pno_overlap_cache.at(lm);
                    auto Z_lm = tensor_project(S, D.dT[0](l, m, All, All), true, "Z_lm");
#ifdef _OPENMP
                    {
                        omp_lock_t* lock = triples_striped_locks().for_ptr(Z_iajb_[lm].data());
                        omp_set_lock(lock);
                        cg::axpy(1.0, Z_lm, &Z_iajb_[lm]);
                        omp_unset_lock(lock);
                    }
#else
                    cg::axpy(1.0, Z_lm, &Z_iajb_[lm]);
#endif
                    if (l == m) {
                        add_triplet_singles_row(S, dT_n, l, Z_ia_[lmos_ijk[l]]);
                    }
                }
            }
        }
        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }
        } catch (const std::exception& e) {
            adj_err.record("DLPNO-CCSDT adjoint compute_R_iajbkc failed for triplet " + std::to_string(ijk), e);
        } catch (...) {
            adj_err.record_unknown("DLPNO-CCSDT adjoint compute_R_iajbkc failed for triplet " + std::to_string(ijk));
        }

    } // end ijk
    } // end omp parallel
    adj_err.rethrow_if_failed();
    if (lambda3_ints) lambda3_ints->finish_chi(nthread_);
    if (!drho.empty()) diagonal_density_adjoint(drho, Z_ia_);
    if (source_rho) source_rho_blocks(D_dbck_cont, hole, d_hole, &R_iajbkc);
    else rho_dbck_contribution(D_dbck_cont, &R_iajbkc);
}

void DLPNOCCSDT::project_triples_amplitudes(bool project_t3) {
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        const int ntno_ijk = n_tno_[ijk];

        T_n_ijk_[ijk] = Tensor<double, 2>("T_n_ijk", nlmo_ijk, ntno_ijk);

        for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
            int l = lmotriplet_to_lmos_[ijk][l_ijk];
            int ll = i_j_to_ij_[l][l];

            auto S_ijk_ll = tensor_overlap(
                X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], lmopair_to_paos_[ll]),
                X_pno_[ll], "S_ijk_ll");

            auto t_row = T_n_ijk_[ijk](l_ijk, All);
            cg::einsum("a <- ap ; p", &t_row, S_ijk_ll, T_ia_[l]);
        } // end l_ijk

        // Only DIIS can invalidate U3 between Jacobi updates. T1 changes every microiteration.
        if (!project_t3) continue;
        // Project the orbital triples tensor through the spin-summed representation
        // using Matthews and Stanton's spin-summation procedure and Eq. (27) (in-place for DIIS buffer stability).
        auto T_proj = triples_spin_desummation(triples_spin_summation(T_iajbkc_[ijk]));
        cg::axpby(1.0, T_proj, 0.0, &T_iajbkc_[ijk]);
        U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);
    } // end ijk
}

// Use the same right iterate and denominators for all three left equations.
// Lambda3 is stored as the dual of each unique occupied triplet, so its
// multiplicity is already absorbed in the unknown and its residual.
void DLPNOCCSDT::initialize_lambda3(std::vector<Tensor<double, 1>*>& amplitudes,
                                    std::vector<const Tensor<double, 1>*>& residuals) {
    project_triples_amplitudes();
    const int ntriplets = ijk_to_i_j_k_.size();
    size_t words = 0;
    dT_n_ijk_.clear();
    dT_n_ijk_.resize(ntriplets);
    lambda_iajbkc_.clear();
    lambda_iajbkc_.resize(ntriplets);
    Z_iajbkc_.clear();
    Z_iajbkc_.resize(ntriplets);
    Z3_packed_.resize(ntriplets);
    for (int ijk = 0; ijk < ntriplets; ++ijk) {
        if (weak_triplets_[ijk]) continue;
        const int n = n_tno_[ijk];
        const auto [i, j, k] = ijk_to_i_j_k_[ijk];
        const size_t count = RHFSpinSpace<3>::size(n, i == j ? 0 : j == k ? 1 : -1);
        words += count;
        lambda_iajbkc_[ijk] = Tensor<double, 1>("Lambda3", count);
        if (count) lambda_iajbkc_[ijk].zero();
        Z3_packed_[ijk] = Tensor<double, 1>("Z3", count);
        amplitudes.push_back(&lambda_iajbkc_[ijk]);
        residuals.push_back(&Z3_packed_[ijk]);
    }
    const size_t naocc = i_j_to_ij_.size();
    rho_dbck_cont_lambda_.clear();
    if (!options_.get_bool("DLPNO_SOURCE_RHO")) {
        rho_dbck_cont_lambda_.resize(naocc);
#pragma omp parallel for
        for (int k = 0; k < static_cast<int>(naocc); ++k) {
            const int n = n_pno_[i_j_to_ij_[k][k]];
            rho_dbck_cont_lambda_[k] = Tensor<double, 3>("rho_dbck_cont_lambda", n, n, n);
            rho_dbck_cont_lambda_[k].zero();
        }
        rho_dbck_contribution(rho_dbck_cont_lambda_, nullptr);
    }
    outfile->Printf("    Lambda3 + residual (%s DIIS): %8.3f [GiB]\n",
                    lambda_disk_diis_ ? "on-disk" : "in-core",
                    2.0 * BYTES_TO_GIB * sizeof(double) * words);
}

double DLPNOCCSDT::update_lambda3(double step, std::vector<Tensor<double, 1>>* increment) {
    double max_rms = 0.0;
#pragma omp parallel reduction(max : max_rms)
    {
        DlpnoTripletUpdateGraph upd_tpl;
#pragma omp for schedule(dynamic, 1)
        for (int ijk = 0; ijk < static_cast<int>(ijk_to_i_j_k_.size()); ++ijk) {
            if (weak_triplets_[ijk]) continue;
            const auto [i, j, k] = ijk_to_i_j_k_[ijk];
            const int n = n_tno_[ijk];
            auto& Z = Z_iajbkc_[ijk];
            const auto& e = e_tno_[ijk];
            const double Fijk = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
            if (!step) {
                const double rms = tensor_rms(Z);
                max_rms = std::isfinite(rms) ? std::max(max_rms, rms) : std::numeric_limits<double>::infinity();
                continue;
            }
            const int equal = i == j ? 0 : j == k ? 1 : -1;
            Tensor<double, 3> L("Lambda3", n, n, n);
            if (increment) {
                L.zero();
                dT_n_ijk_[ijk].zero();
            } else {
                RHFSpinSpace<3>::transform<true>(L, lambda_iajbkc_[ijk].data(), equal);
            }
            const double f_occ_third = Fijk / 3.0;
            const double inv_step = 1.0 / step;
            double min_e = std::numeric_limits<double>::infinity();
            RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(n)});
            for (int a = 0; a < n; ++a) {
                const double d = e(a) - f_occ_third;
                min_e = std::min(min_e, d);
                e_shift(a) = d * inv_step;
            }
            if (3.0 * min_e > 1.0e-12) {
                upd_tpl.run(Z, e_shift, L);
            } else {
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b)
                        for (int c = 0; c < n; ++c) {
                            const double D = e(a) + e(b) + e(c) - Fijk;
                            if (std::abs(D) > 1.0e-14)
                                L(a, b, c) -= step * Z(a, b, c) / D;
                        }
            }
            auto& result = increment ? (*increment)[ijk] : lambda_iajbkc_[ijk];
            if (increment) result = Tensor<double, 1>("dLambda3", lambda_iajbkc_[ijk].size());
            RHFSpinSpace<3>::transform<false>(L, result.data(), equal);
            RHFSpinSpace<3>::transform<false>(Z, Z3_packed_[ijk].data(), equal);
            if (increment) Z.zero();
            else Z = Tensor<double, 3>();
        }
    }
    return max_rms;
}

// Kevin Kong, Shared virtual spaces, Eqs. (1)-(3). Freeze the metric and the
// amplitude norms at the start of the right solve, including for Lambda3.
void DLPNOCCSDT::build_xosv() {
    S_tno_xosv_.clear();
    if (!options_.get_bool("DLPNO_SHARED_SPACES")) return;
    const double cutoff = options_.get_double("T_CUT_XOSV");
    if (!(cutoff > 0.0) || !std::isfinite(cutoff)) throw PSIEXCEPTION("T_CUT_XOSV must be positive.");
    const int naocc = i_j_to_ij_.size();
    S_tno_xosv_.resize(naocc);
    std::vector<std::vector<int>> sources(naocc);
    std::vector<double> weights(ijk_to_i_j_k_.size());
    for (int t = 0; t < static_cast<int>(weights.size()); ++t) {
        if (weak_triplets_[t]) continue;
        const auto [i, j, k] = ijk_to_i_j_k_[t];
        sources[i].push_back(t);
        if (j != i) sources[j].push_back(t);
        if (k != i && k != j) sources[k].push_back(t);
        weights[t] = std::sqrt(cg::dot(T_iajbkc_[t], T_iajbkc_[t]));
    }
    size_t total_rank = 0, largest = 0;
    for (int o = 0; o < naocc; ++o) {
        if (sources[o].empty()) continue;
        std::vector<int> paos;
        double norm = 0.0;
        for (int t : sources[o]) {
            paos = merge_lists(paos, lmotriplet_to_paos_[t]);
            norm += weights[t];
        }
        auto X = canonical_paos_tensor(paos, F_pao_).first;
        Tensor<double, 2> D("D_ext", X.dim(1), X.dim(1));
        D.zero();
        for (int t : sources[o]) {
            const auto [i, j, k] = ijk_to_i_j_k_[t];
            const double w = norm > 0.0 ? weights[t] / norm : 1.0 / sources[o].size();
            for (int pair : {i_j_to_ij_[i][j], i_j_to_ij_[i][k], i_j_to_ij_[j][k]}) {
                auto S = tensor_overlap(X_pno_[pair], subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pair], paos),
                                        X, "S_pair_ext");
                auto D_pair = tensor_project(S, tno_pair_density(pair), true, "D_pair_ext");
                cg::axpy(w / 3.0, D_pair, &D);
            }
        }
        Tensor<double, 1> occ;
        auto U = tensor_syev_descending(D, occ);
        size_t n = 0;
        while (n < occ.size() && occ(n) > cutoff) ++n;
        // For an empty spectrum keep the leading vector rather than
        // constructing zero-sized graphs for an otherwise active domain.
        if (!n && occ.size()) n = 1;
        if (!n) throw PSIEXCEPTION("No linearly independent PAOs in active XOSV domain.");
        auto X_o = tensor_gemm<false, false>(X, tensor_subcols(U, n, "U_xosv"), "X_o");
        for (int t : sources[o]) {
            S_tno_xosv_[o].emplace(t, tensor_overlap(X_tno_[t],
                subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[t], paos), X_o, "S_tno_xosv"));
        }
        total_rank += n;
        largest = std::max(largest, n);
    }
    outfile->Printf("    XOSV cutoff %.3e, total rank %zu, maximum rank %zu\n", cutoff, total_rank, largest);
}

void DLPNOCCSDT::lccsdt_iterations() {
    build_xosv();

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    const auto t3_fock = frozen_fock_neighbors(weak_triplets_, options_.get_double("F_CUT_T"));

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

#pragma omp parallel for
    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        R_ia[i] = Tensor<double, 1>("R_ia", n_pno_[ii]);
        R_ia[i].zero();
    }

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = Tensor<double, 2>("R_iajb", n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij] = Tensor<double, 2>("Rn_iajb", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij].zero();
        Rn_iajb[ij].zero();
    }

#pragma omp parallel for
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        R_iajbkc[ijk] = Tensor<double, 3>("R_ijk", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
    }

    std::vector<std::vector<Tensor<double, 1>>> R_ia_buffer(nthreads);
    std::vector<std::vector<Tensor<double, 2>>> R_iajb_buffer(nthreads);

#pragma omp parallel for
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
    T_n_ijk_.clear();
    T_n_ijk_.resize(n_lmo_triplets);
    U_iajbkc_.clear();
    U_iajbkc_.resize(n_lmo_triplets);

    // LCCSDT iterations

    outfile->Printf("\n  ==> Local CCSDT <==\n\n");

    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                       Corr. Energy    Delta E     RMS R1     RMS R2     RMS R3     Time (s)\n");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0, r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0;
    bool e_converged = false, r_converged = false;
    // Eric Fowler (Georgia Tech) suggested 3:1 T1/T2. Generalize the
    // staggering of Matthews & Stanton (2015), Figs. 3-4, with the full
    // step last per Matthews, Mol. Phys. (2020), Sec. 2.4. One DIIS per cycle.
    JacobiSecant history;
    const auto Fia = projected_fock(F_lmo_pao_);
    // Jiang Eq. (80) contains bare integrals and T3 only. Refresh this
    // source after DIIS and every T3 update (Matthews & Stanton 2015, Figs. 3-4).
    auto R1_from_T3 = R_ia;
    const int singles_per_triple = t1_per_t2_ * ccsdt_microiterations_;
    const int n_microiterations = singles_per_triple;

    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_lccsdt_diis");
    for (int i = 0; i < naocc; ++i) {
        diis.add_pair(T_ia_[i], R_ia[i]);
    }
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_weak_[i][j] != -1) continue;
        const int ji = ij_to_ji_[ij];
        if (ji < 0 || (i_j_to_ij_weak_[j][i] != -1))
            diis.add_pair(T_iajb_[ij], R_iajb[ij]);
        else if (i <= j)
            diis.add_doubles(T_iajb_[ij], R_iajb[ij], T_iajb_[ji], R_iajb[ji]);
    }
    // Matthews, Mol. Phys. (2020), Sec. 2.4: lower-rank DIIS leaves the full equations intact.
    if (diis_max_rank_ >= 3) {
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            if (weak_triplets_[ijk]) continue;
            diis.add_prefix(T_iajbkc_[ijk], R_iajbkc[ijk], RHFSpinSpace<3>::size(n_tno_[ijk]));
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

    // Adaptive damping history persisted across macroiterations for each orbital/pair/triplet.
    // Initialized to +inf so iteration 1 takes an undamped step; subsequent updates damp a block
    // only when its RMS residual increases relative to its previous update.
    std::vector<double> R_ia_rms(naocc, std::numeric_limits<double>::infinity());
    std::vector<double> R_iajb_rms(n_lmo_pairs, std::numeric_limits<double>::infinity());
    std::vector<double> R_iajbkc_rms(n_lmo_triplets, std::numeric_limits<double>::infinity());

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

            // Create T_n_ij and T_n_ijk intermediates
            project_t1();
            if (!miter || (miter + 1) % t1_per_t2_ == 0 || update_t3) project_triples_amplitudes(verify || !miter);

            // Canonical t1 dressing and its DF factorization, manuscript Eqs. (20)-(31); the local forms are
            // detailed in SI Algorithms S1-S2.
            t1_ints();
            t1_fock();

            // Triples residual: canonical Eqs. (37)-(50), DLPNO Eqs. (99)-(110).
            if (update_t3) {
                timer_on("DLPNO-CCSDT : R_iajbkc");
                compute_R_iajbkc(R_iajbkc, t3_fock);

                // spin adapt and then de-adapt triples residual (in-place to keep DIIS buffer addresses stable)
        #pragma omp parallel for schedule(dynamic, 1)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];
                    if (weak_triplets_[ijk]) continue;
                    auto R_proj = triples_spin_desummation(triples_spin_summation(R_iajbkc[ijk]));
                    cg::axpby(1.0, R_proj, 0.0, &R_iajbkc[ijk]);
                }

                // Update triples amplitude via per-thread symbolic DlpnoTripletUpdateGraph (DenominatorFusion).
                // Matthews (2020), Eqs. (20)-(26), (27). Measure the
                // undamped output before DIIS. Replaying -alpha times the same
                // Jacobi increment avoids a second bank of high-rank amplitudes.
                const bool damp = dynamic_damping_ && !verify;
                double input = 0.0, fraction = 0.0;
                for (int trial = 0; trial <= int(damp); ++trial) {
                    if (damp) {
                        // Eq. (27): Q3,1 is independent of the singles dressing.
                        if (trial || miter == 0) compute_R_ia_triples(R1_from_T3, R_ia_buffer);
                        compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer, true);
                        const double A = partial_energy(R1_from_T3, R_iajb, Fia);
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
                        DlpnoTripletUpdateGraph upd_tpl;
    #pragma omp for schedule(dynamic, 1)
                        for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                            const int ijk = sorted_triplets_[ijk_sorted];
                            if (weak_triplets_[ijk]) continue;
                            const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                            const double r3_rms = tensor_rms(R_iajbkc[ijk]);
                            if (verify) {
                                r_curr3 = std::max(r_curr3, std::isfinite(r3_rms) ? r3_rms : std::numeric_limits<double>::infinity());
                                continue;
                            }
                            const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
                            const double alpha = (fabs(r3_rms) > fabs(R_iajbkc_rms[ijk])) ? damping_ratio_ : 0.0;
                            const double step = damp ? (trial ? -fraction : 1.0) : 1.0 - alpha;
                            const double inv_scale = 1.0 / step;
                            R_iajbkc_rms[ijk] = r3_rms;
                            r_curr3 = std::max(r_curr3, std::isfinite(r3_rms) ? r3_rms : std::numeric_limits<double>::infinity());

                            const double f_occ_third = f_occ_sum / 3.0;
                            RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(n_tno_[ijk])});
                            double min_e = std::numeric_limits<double>::infinity();
                            bool finite_e = std::isfinite(f_occ_sum);
                            for (int a_ijk = 0; a_ijk < n_tno_[ijk]; ++a_ijk) {
                                const double ea = e_tno_[ijk](a_ijk) - f_occ_third;
                                finite_e = finite_e && std::isfinite(ea);
                                min_e = std::min(min_e, ea);
                                e_shift(a_ijk) = ea * inv_scale;
                            }
                            if (finite_e && 3.0 * min_e > 1.0e-12) {
                                upd_tpl.run(R_iajbkc[ijk], e_shift, T_iajbkc_[ijk]);
                            } else {
                                for (int a_ijk = 0; a_ijk < n_tno_[ijk]; ++a_ijk) {
                                    const double ea = e_tno_[ijk](a_ijk) - f_occ_sum;
                                    for (int b_ijk = 0; b_ijk < n_tno_[ijk]; ++b_ijk) {
                                        const double eab = ea + e_tno_[ijk](b_ijk);
                                        for (int c_ijk = 0; c_ijk < n_tno_[ijk]; ++c_ijk) {
                                            const double denom = eab + e_tno_[ijk](c_ijk);
                                            if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                                T_iajbkc_[ijk](a_ijk, b_ijk, c_ijk) -=
                                                    step * R_iajbkc[ijk](a_ijk, b_ijk, c_ijk) / denom;
                                            }
                                        }
                                    }
                                }
                            }
                            U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);
                        }
                    }
                }
                timer_off("DLPNO-CCSDT : R_iajbkc");
            } // end if

            // Doubles residual: canonical Eqs. (33)-(34), DLPNO Eqs. (87)-(90).
            if ((miter + 1) % t1_per_t2_ == 0) {
                timer_on("DLPNO-CCSDT : R_iajb");
                if (reuse_trial) {
                    // Q3,2 already has the accepted T3 and the current T1. Save
                    // its numerator in the idle first worker buffer across CCSD.
                    R_iajb.swap(R_iajb_buffer[0]);
                    DLPNOCCSD::compute_R_iajb(R_iajb, Rn_iajb);
                    R_iajb.swap(R_iajb_buffer[0]);
                    for (const auto& [i, j] : ij_to_i_j_strong_) {
                        const int ij = i_j_to_ij_[i][j];
                        cg::axpy(1.0, R_iajb_buffer[0][ij], &R_iajb[ij]);
                    }
                } else {
                    compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer);
                }

                // Update doubles amplitude
                r_curr2 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr2)
                for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                    const auto& [i, j] = ij_to_i_j_[ij];
                    // Higher-rank feedback relaxes only the strong small-space doubles.
                    if (i_j_to_ij_weak_[i][j] != -1) {
                        R_iajb[ij].zero();
                        continue;
                    }
                    const double r2_rms = tensor_rms(R_iajb[ij]);
                    if (verify) {
                        r_curr2 = std::max(r_curr2, std::isfinite(r2_rms) ? r2_rms : std::numeric_limits<double>::infinity());
                        continue;
                    }
                    double alpha = (fabs(r2_rms) > fabs(R_iajb_rms[ij])) ? damping_ratio_ : 0.0;

                    for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                        for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                            const double denom = e_pno_[ij](a_ij) + e_pno_[ij](b_ij) - F_lmo_(i, i) - F_lmo_(j, j);
                            if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                T_iajb_[ij](a_ij, b_ij) -= (1.0 - alpha) * R_iajb[ij](a_ij, b_ij) / denom;
                            }
                        }
                    }
                    cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij],  2.0, T_iajb_[ij]);
                    cg::permute("ba <- ab", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);

                    R_iajb_rms[ij] = r2_rms;
                    r_curr2 = std::max(r_curr2, std::isfinite(R_iajb_rms[ij]) ? R_iajb_rms[ij] : std::numeric_limits<double>::infinity());
                }
                timer_off("DLPNO-CCSDT : R_iajb");
            }

            // Singles residual: canonical Eq. (32), DLPNO Eq. (80).
            timer_on("DLPNO-CCSDT : R_ia");
            DLPNOCCSD::compute_R_ia(R_ia, R_ia_buffer);
            if (!reuse_trial && (miter == 0 || update_t3)) compute_R_ia_triples(R1_from_T3, R_ia_buffer);
            for (int i = 0; i < naocc; ++i) cg::axpy(1.0, R1_from_T3[i], &R_ia[i]);

            // Update singles amplitude
            r_curr1 = 0.0;
    #pragma omp parallel for reduction(max : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                const double r1_rms = tensor_rms(R_ia[i]);
                if (verify) {
                    r_curr1 = std::max(r_curr1, std::isfinite(r1_rms) ? r1_rms : std::numeric_limits<double>::infinity());
                    continue;
                }
                double alpha = (fabs(r1_rms) > fabs(R_ia_rms[i])) ? damping_ratio_ : 0.0;

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    const double denom = e_pno_[ii](a_ii) - F_lmo_(i, i);
                    if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                        T_ia_[i](a_ii) -= (1.0 - alpha) * R_ia[i](a_ii) / denom;
                    }
                }
                R_ia_rms[i] = r1_rms;
                r_curr1 = std::max(r_curr1, std::isfinite(R_ia_rms[i]) ? R_ia_rms[i] : std::numeric_limits<double>::infinity());
            }
            timer_off("DLPNO-CCSDT : R_ia");
        } // end miter

        if (verify) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3});
            const double tolerance = options_.get_double("R_CONVERGENCE");
            outfile->Printf("    DLPNO-CCSDT final-state maximum RMS = %.3e\n", residual);
            if (residual < tolerance) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("DLPNO-CCSDT", max_iteration, tolerance, residual, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        // ComputeGraph Pulay DIIS Extrapolation directly in-place on T1/T2/T3
        // (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy and subsequent perturbative (Q) stage).
        // Matthews and Stanton Eq. (27). Keep the five nonsymmetric components
        // for distinct virtuals and two for a repeated virtual. Never alter the TNO domains.
        if (diis_max_rank_ >= 3) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
                if (weak_triplets_[ijk]) continue;
                RHFSpinSpace<3>::in_place(T_iajbkc_[ijk], false);
                RHFSpinSpace<3>::in_place(R_iajbkc[ijk], false);
            }
        }
        if (disk_diis)
            ccsdt_diis_step(diis, disk_diis, iteration);
        else
            diis.step();
        if (diis_max_rank_ >= 3) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk = 0; ijk < n_lmo_triplets; ++ijk)
                if (!weak_triplets_[ijk]) RHFSpinSpace<3>::in_place(T_iajbkc_[ijk], true);
        }
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);

        // Evaluate the canonical CCSDT energy of Eq. (51) in the local representation;
        // the final DLPNO energy assembly is given by manuscript Eqs. (111)-(113).
        e_prev = e_curr;
        e_curr = 0.0;
        e_weak = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr, e_weak)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];
            const int npno_ij = n_pno_[ij];

            // Update anti-symmetrized amplitudes
            cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij],  2.0, T_iajb_[ij]);
            cg::permute("ba <- ab", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);

            if (schur_) {
                const double e_ij = large_pair_energy(ij, T_iajb_large_[ij], T_ia_[i], T_ia_[j]);
                e_curr += e_ij;
                if (i_j_to_ij_weak_[i][j] != -1) e_weak += e_ij;
                continue;
            }
            Tensor<double, 2> tau(T_iajb_[ij]);
            Tensor<double, 1> tia_temp("tia_temp", npno_ij);
            Tensor<double, 1> tjb_temp("tjb_temp", npno_ij);
            cg::einsum("a <- ap ; p", &tia_temp, S_PNO(ij, i_j_to_ij_[i][i]), T_ia_[i]);
            cg::einsum("a <- ap ; p", &tjb_temp, S_PNO(ij, i_j_to_ij_[j][j]), T_ia_[j]);
            cg::einsum("ab <- a ; b", 1.0, &tau, 1.0, tia_temp, tjb_temp);

            const double e_ij = cg::dot(tau, L_iajb_[ij]);

            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }

        e_curr += 2.0 * singles_fock_energy(T_ia_, Fia);
        r_converged = fabs(r_curr1) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr2) < options_.get_double("R_CONVERGENCE");
        r_converged &= fabs(r_curr3) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        // Full-triples energy in the T_CUT_TNO_FULL space.
        e_lccsdt_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        outfile->Printf("  @LCCSDT iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %8.2f\n", iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2, r_curr3, iter_elapsed);

        const std::string dump_dir = options_.get_str("DLPNO_DUMP_AMP_DIR");
        if (!dump_dir.empty()) {
            if (iteration == 1) dump_tensor_snapshot(dump_dir, "T3_iter1", T_iajbkc_);
            else if (iteration == 3) dump_tensor_snapshot(dump_dir, "T3_iter3", T_iajbkc_);
            if (r_converged && e_converged) dump_tensor_snapshot(dump_dir, "T3_conv", T_iajbkc_);
        }

        ++iteration;

        if (!(e_converged && r_converged) && iteration > max_iteration) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3});
            throw ConvergenceError<int>("DLPNO-CCSDT", max_iteration,
                                        options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : residual, __FILE__, __LINE__);
        }
    }
}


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
        try {
            solve_lambda(true);
        } catch (...) {
            pno_qia_etn_.cleanup();
            pno_qab_etn_.cleanup();
            tno_ints_etn_.cleanup();
            throw;
        }
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_.cleanup();
    }
}

double DLPNOCCSDT::compute_full_triples_energy() {

    require_converged_brueckner_reference(3, "CCSDT");
    timer_on("DLPNO-CCSDT");

    print_header();

    damping_ratio_ = ccsdt_damping_;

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

    // estimate_ccsdt_memory() may activate disk-backed storage, so open the Einsums 2.0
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
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_.cleanup();
        throw;
    }

    const bool keep = (lambda_requested_ && brueckner_reference_rank_ == 3) || algorithm_ == DLPNOMethod::CCSDTQ;
    if (!keep) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
    }
    if (disk_ints_ && !keep) {
        tno_ints_etn_.cleanup();
    }

    timer_off("DLPNO-CCSDT");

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
                        e_ccsdt_total - variables_.at("CCSD TOTAL ENERGY"));

    print_results();

    return e_ccsdt_total;
}

void DLPNOCCSDT::print_results() {

    const int naocc = i_j_to_ij_.size();
    double t1diag = 0.0;
#pragma omp parallel for reduction(+ : t1diag)
    for (int i = 0; i < naocc; ++i) {
        if (T_ia_[i].size() > 0) t1diag += cg::dot(T_ia_[i], T_ia_[i]);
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

    const double e_total = variables_.at("CCSDT CORRELATION ENERGY");
    const double e_ccsdt_total = variables_.at("CCSDT TOTAL ENERGY");
    const double ccsdt_minus_ccsd = e_ccsdt_total - variables_.at("CCSD TOTAL ENERGY");
    // The weak-pair T1 T1 energy changes when the singles relax in CCSDT.
    const double ccsdt_minus_ccsd_t = e_ccsdt_total - variables_.at("CCSD(T) TOTAL ENERGY");

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDT Correlation Energy: %16.12f \n", e_total);
    outfile->Printf("    LCCSDT Correlation Energy:          %16.12f \n", e_lccsdt_);
    outfile->Printf("    Applied screened triplets:         %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("    CCSDT - CCSD Energy:                %16.12f \n", ccsdt_minus_ccsd);
    outfile->Printf("    CCSDT - CCSD(T) Energy:             %16.12f \n", ccsdt_minus_ccsd_t);
    outfile->Printf("\n\n  @Total DLPNO-CCSDT Energy: %16.12f \n", e_ccsdt_total);
}


}  // namespace dlpno
}  // namespace psi
