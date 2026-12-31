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
#include <map>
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

size_t quadruplet_key(int i, int j, int k, int l, size_t nocc) {
    return (triplet_key(i, j, k, nocc) * nocc) + l;
}

// PSIO only permits appending to the last entry. Establish its extent before
// the dynamically scheduled build starts writing blocks out of order.
constexpr size_t init_chunk_words = 128 * 1024;
void initialize_record(PSIO& psio, const char* name, size_t words) {
    std::vector<double> zeros(std::min(words, init_chunk_words));
    psio_address next = PSIO_ZERO;
    while (words) {
        const size_t count = std::min(words, zeros.size());
        psio.write(PSIF_DLPNO_QUADS, name, reinterpret_cast<char*>(zeros.data()), count * sizeof(double), next, &next);
        words -= count;
    }
}

}  // namespace

void DLPNOCCSD::check_quadruples_memory(size_t words, const char* stage) const {
    if (words <= 0.9 * memory_ / sizeof(double)) return;
    outfile->Printf("    %s requires %.3f GiB. Increase MEMORY to at least %.3f GiB for this stage.\n",
                    stage, words * DOUBLES_TO_GIB, std::ceil(1000.0 * words * DOUBLES_TO_GIB / 0.9) / 1000.0);
    throw PSIEXCEPTION(std::string("Too little memory for ") + stage + ".");
}

// Charge the shared pair densities and canonicalization scratch before the parallel QNO build.
// The retained dimensions become known only after diagonalizing the quadruplet densities.
size_t DLPNOCCSD::qno_workspace(const SparseMap& paos, const SparseMap& lmos, const SparseMap& ribfs,
                                size_t nthreads) const {
    size_t words = checked_add_size(retained_lower_rank_memory_, quadruplet_domain_words_);
    size_t max_pao = 0;
    for (size_t q = 0; q < paos.size(); ++q) {
        const size_t indices = paos[q].size() + lmos[q].size() + ribfs[q].size();
        words = checked_add_size(words, 2 + (indices * sizeof(int) + sizeof(double) - 1) / sizeof(double));
        max_pao = std::max(max_pao, paos[q].size());
    }
    for (const size_t v : n_pno_) words = checked_add_size(words, checked_mul_size(v, v));
    const size_t scratch = checked_mul_size(16, checked_mul_size(max_pao, max_pao));
    words = checked_add_size(words, checked_mul_size(std::min(nthreads, paos.size()), scratch));
    check_quadruples_memory(words, "the DLPNO QNO transformation");
    return words;
}

// Jiang Eq. (93) uses a frozen quadruplet as a source for strong doubles.
// Its R4-only (Q|im), (Q|ma) and (Q|ab) blocks are unnecessary. With NAFs the
// joint auxiliary density still needs those blocks to define the same projector.
void DLPNOCCSD::frozen_quadruplet_integrals(const std::array<int, 4>& occ, const std::vector<int>& ribfs,
                                            const std::vector<int>& paos, const Tensor<double, 2>& X,
                                            std::array<Tensor<double, 2>, 4>& q_iv) const {
    const auto mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    const auto J = subtensor_rows_and_cols(full_metric_, ribfs, ribfs);
    Tensor<double, 2> B("q_iv_pao", ribfs.size(), paos.size());
    for (int p = 0; p < 4; ++p) {
        for (size_t a = 0; a < ribfs.size(); ++a) {
            const int q = ribfs[a];
            const int center = ribasis_->function_to_center(q);
            const int i = riatom_to_lmos_ext_dense_[center][occ[p]];
            gather_df_row(B, a, qia_[q], i, paos, riatom_to_paos_ext_dense_[center]);
        }
        q_iv[p] = tensor_gemm<false, false>(B, X, "q_iv_qno");
    }
    if (mode == MetricSolveMode::Spectral) {
        const auto J_inv = cg::pow(J, -0.5, 1.0e-14);
        for (auto& block : q_iv) block = tensor_gemm<false, false>(J_inv, block, "(Q|ia)");
    } else {
        const auto fac = LocalMetricFactor::build(J, mode);
        for (auto& block : q_iv) fac.whiten_2d_inplace(block);
    }
}

// Check full-quadruples storage before the iterative (Q) guess. Build the actual extended
// PAO domains here and reuse them for Eq. (82). The final check uses the truncated XPNO ranks.
void DLPNOCCSD::preflight_ccsdtq(const std::unordered_map<size_t, int>& quadruplets, const SparseMap& paos,
                                 size_t resident, size_t t4, size_t extra_r4, size_t max_nqno, size_t nthreads) {
    const int naocc = nalpha_ - nfrzc();
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    lmopair_to_paos_ext_.assign(n_pairs, {});
    active_mnkl_.assign(n_pairs, {});
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        if (k > l || i_j_to_ij_weak_[k][l] != -1) continue;
        std::unordered_set<int> seen;
        auto ext_paos = lmopair_to_paos_[kl];
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n || i_j_to_ij_[m][n] == -1) continue;
                const int mnkl = domain_index(quadruplets, quadruplet_key(m, n, k, l, naocc));
                // Only the connected hole-hole ladder uses XPNOs.
                if (mnkl == -1 || weak_quadruplets_[mnkl] || !seen.insert(mnkl).second) continue;
                active_mnkl_[kl].emplace_back(m, n, mnkl);
                ext_paos = merge_lists(ext_paos, paos[mnkl]);
            }
        }
        if (!active_mnkl_[kl].empty()) lmopair_to_paos_ext_[kl] = std::move(ext_paos);
    }

    size_t density = 0, transforms = 0, workspace = 0, active_pairs = 0;
    for (int kl = 0; kl < n_pairs; ++kl) {
        const size_t v = n_pno_[kl];  // Already in the larger pair space when Schur is active.
        density = checked_add_size(density, checked_mul_size(v, v));
        const size_t p = lmopair_to_paos_ext_[kl].size();
        if (!p) continue;
        ++active_pairs;
        // Both orientations own their transforms. Before truncation the rank cannot exceed p.
        const size_t copies = ij_to_ji_[kl] == kl ? 1 : 2;
        const size_t p2 = checked_mul_size(p, p);
        transforms = checked_add_size(transforms, checked_mul_size(copies, checked_add_size(p2, p)));
        workspace = std::max(workspace, checked_add_size(checked_mul_size(10, p2),
            checked_mul_size(4, checked_mul_size(max_nqno, checked_add_size(p, max_nqno)))));
    }
    const size_t scratch = checked_mul_size(std::min(active_pairs, nthreads), workspace);
    const size_t build = checked_add_size(density, checked_add_size(transforms, scratch));
    // R4 is allocated only after constructing the XPNOs.
    const size_t peak = checked_add_size(checked_add_size(resident, t4), std::max(extra_r4, build));
    outfile->Printf("    Estimated CCSDTQ preflight peak: %8.3f [GiB] (available %8.3f [GiB])\n",
                    peak * sizeof(double) * BYTES_TO_GIB, memory_ * BYTES_TO_GIB);
    check_quadruples_memory(peak, "the DLPNO-CCSDTQ preflight");
}

void DLPNOCCSD::initialize_quadruples_records(const std::vector<int>& tensor_ranks, const std::vector<int>& n_qno,
                                               const SparseMap& lmos, size_t pair_blocks) {
    quad_tensor_offsets_.assign(1, 0);
    quad_energy_offsets_.assign(1, 0);
    for (const size_t v : tensor_ranks) {
        const size_t v2 = checked_mul_size(v, v);
        quad_tensor_offsets_.push_back(checked_add_size(quad_tensor_offsets_.back(), checked_mul_size(v2, v2)));
    }
    // Four K_iabe, sixteen K_iajm and ten K_iajb, plus ten U_iajb (RHF) or 3 x 16 T2 (ROHF).
    for (size_t q = 0; q < n_qno.size(); ++q) {
        const size_t v = n_qno[q], v2 = checked_mul_size(v, v);
        const size_t words = checked_add_size(checked_mul_size(4, checked_mul_size(v2, v)),
            checked_add_size(checked_mul_size(16, checked_mul_size(v, lmos[q].size())), checked_mul_size(pair_blocks, v2)));
        quad_energy_offsets_.push_back(checked_add_size(quad_energy_offsets_.back(), words));
    }
    checked_mul_size(quad_tensor_offsets_.back(), sizeof(double));
    checked_mul_size(quad_energy_offsets_.back(), sizeof(double));
    // Gamma must be the last PSIO entry. Append in build order after reserving
    // both fixed extents, including the T4 blocks updated by the colored sweep.
    gamma_offsets_.assign(1, 0);
    gamma_offsets_.reserve(tensor_ranks.size() + 1);
    gamma_index_.resize(tensor_ranks.size());
    if (algorithm_ != DLPNOMethod::CCSDTQ) initialize_record(*psio_, "T4", quad_tensor_offsets_.back());
    initialize_record(*psio_, "Energy Intermediates", quad_energy_offsets_.back());
}

void DLPNOCCSD::save_gamma_record(size_t q, const Tensor<double, 1>& gamma) {
    // Commit the offset and its payload under the same lock. Empty spin
    // sectors have equal endpoints and require no PSIO entry.
#pragma omp critical(dlpno_quads_psio)
    {
        gamma_index_[q] = gamma_offsets_.size() - 1;
        const size_t start = gamma_offsets_.back();
        gamma_offsets_.push_back(start + gamma.size());
        if (gamma.size()) {
            psio_address end;
            psio_->write(PSIF_DLPNO_QUADS, "Gamma", reinterpret_cast<char*>(const_cast<double*>(gamma.data())),
                         gamma.size() * sizeof(double), psio_get_address(PSIO_ZERO, start * sizeof(double)), &end);
        }
    }
}

Tensor<double, 1> DLPNOCCSD::load_gamma_record(size_t q) {
    const size_t index = gamma_index_[q];
    Tensor<double, 1> gamma("Gamma", gamma_offsets_[index + 1] - gamma_offsets_[index]);
    if (gamma.size()) load_quads_record("Gamma", gamma_offsets_, index, gamma.data());
    return gamma;
}

void DLPNOCCSD::save_quads_record(const std::string& name, const std::vector<size_t>& offsets, int q,
                       const double* data) {
    const size_t bytes = (offsets[q + 1] - offsets[q]) * sizeof(double);
    if (!bytes) return;
    const auto start = psio_get_address(PSIO_ZERO, offsets[q] * sizeof(double));
    psio_address end;
    // PSIO's legacy write interface takes a mutable buffer but does not modify it.
#pragma omp critical(dlpno_quads_psio)
    psio_->write(PSIF_DLPNO_QUADS, name.c_str(), reinterpret_cast<char*>(const_cast<double*>(data)), bytes, start, &end);
}

void DLPNOCCSD::load_quads_record(const std::string& name, const std::vector<size_t>& offsets, int q, double* data) {
    const size_t bytes = (offsets[q + 1] - offsets[q]) * sizeof(double);
    if (!bytes) return;
    const auto start = psio_get_address(PSIO_ZERO, offsets[q] * sizeof(double));
    psio_address end;
#pragma omp critical(dlpno_quads_psio)
    psio_->read(PSIF_DLPNO_QUADS, name.c_str(), reinterpret_cast<char*>(data), bytes, start, &end);
}

DLPNOCCSDT_Q::DLPNOCCSDT_Q(SharedWavefunction ref_wfn, Options &options)
    : DLPNOCCSDT(ref_wfn, options),
      write_quadruples_intermediates_(options.get_bool("WRITE_QUADRUPLES_INTERMEDIATES")) {}
DLPNOCCSDT_Q::~DLPNOCCSDT_Q() {}

// The (Q0) increment includes screened quadruplets and uses the same parent as (Q).
void DLPNOCCSD::set_quadruples_energies(double q0, double screened, double correlation, double total) {
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    const double correction = total - variables_.at("CCSDT TOTAL ENERGY");
    set_scalar_variable("DLPNO SEMICANONICAL (Q0) ENERGY", q0 + screened);
    if (frozen_remainder_ && algorithm_ == DLPNOMethod::CCSDTQ)
        set_scalar_variable("DLPNO FROZEN QUADRUPLES REMAINDER ENERGY", frozen_t4_energy_);
    set_scalar_variable("DLPNO SCREENED QUADRUPLETS ENERGY", screened);
    if (!q0_only) {
        const double q0_corr = variables_.at("CCSDT CORRELATION ENERGY") + q0 + screened;
        set_scalar_variable("DLPNO CCSDT(Q0) STAGE CORRELATION ENERGY", q0_corr);
        set_scalar_variable("DLPNO CCSDT(Q0) STAGE TOTAL ENERGY", reference_energy_ + q0_corr);
        set_scalar_variable("DLPNO (Q0) STAGE CORRECTION ENERGY", q0 + screened);
    }
    if (lambda_requested_ && q0_only) {
        set_scalar_variable("CCSDT(Q0)_L CORRELATION ENERGY", correlation);
        set_scalar_variable("CCSDT(Q0)_L TOTAL ENERGY", total);
        set_scalar_variable("(Q0)_L CORRECTION ENERGY", correction);
    } else if (lambda_requested_) {
        set_scalar_variable("CCSDT(Q)_L CORRELATION ENERGY", correlation);
        set_scalar_variable("CCSDT(Q)_L TOTAL ENERGY", total);
        set_scalar_variable("(Q)_L CORRECTION ENERGY", correction);
    } else if (q0_only) {
        set_scalar_variable("CCSDT(Q0) CORRELATION ENERGY", correlation);
        set_scalar_variable("CCSDT(Q0) TOTAL ENERGY", total);
        set_scalar_variable("(Q0) CORRECTION ENERGY", correction);
    } else {
        set_scalar_variable("CCSDT(Q) CORRELATION ENERGY", correlation);
        set_scalar_variable("CCSDT(Q) TOTAL ENERGY", total);
        set_scalar_variable("(Q) CORRECTION ENERGY", correction);
    }
    set_scalar_variable("CURRENT CORRELATION ENERGY", correlation);
    set_scalar_variable("CURRENT ENERGY", total);
}

void DLPNOCCSDT_Q::print_header() {
    const double t_cut_qno = options_.get_double("T_CUT_QNO");
    const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
    const bool q0_only = !full_quadruples_follow && options_.get_bool("Q0_APPROXIMATION");
    const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
    const double t_cut_qno_leading = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Leading);
    const double t_cut_qno_tail = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Tail);

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                  DLPNO-CCSDT(Q)%s              \n", lambda_requested_ ? "_L" : "");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("              DOI: 10.1063/5.0257672          \n");
    outfile->Printf("   --------------------------------------------\n\n");
    print_pno_convergence();
    outfile->Printf("  Inherited CCSD and CCSDT parameters are reported in the preceding headers.\n");
    outfile->Printf("  Quadruples parameters:\n");
    outfile->Printf("    T_CUT_QNO                       = %6.3e \n", t_cut_qno);
    outfile->Printf("    T_CUT_QNO_DIAG_SCALE            = %6.3e \n",
                    options_.get_double("T_CUT_QNO_DIAG_SCALE"));
    outfile->Printf("    T_CUT_QNO_LEADING               = %6.3e \n", t_cut_qno_leading);
    outfile->Printf("    T_CUT_QNO_TAIL                  = %6.3e \n", t_cut_qno_tail);
    outfile->Printf("    T_CUT_QNO_PRE                   = %6.3e \n",
                    options_.get_double("T_CUT_QNO_PRE"));
    outfile->Printf("    T_CUT_DO                  = %6.3e \n",
                    T_CUT_DO_);
    outfile->Printf("    T_CUT_DO_PRE              = %6.3e \n",
                    T_CUT_DO_PRE_);
    outfile->Printf("    T_CUT_MKN                 = %6.3e \n",
                    T_CUT_MKN_);
    outfile->Printf("    T_CUT_MKN_PRE             = %6.3e \n",
                    T_CUT_MKN_PRE_);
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
        (options_["T_CUT_QNO_LEADING"].has_changed() || options_["T_CUT_QNO_TAIL"].has_changed() ||
         options_["T_CUT_QNO_STRONG"].has_changed() || options_["T_CUT_QNO_WEAK"].has_changed())) {
        outfile->Printf(
            "    WARNING: T_CUT_QNO_LEADING/T_CUT_QNO_TAIL apply only when DLPNO-CCSDT(Q)\n"
            "             is the final method. Full quadruples were requested, so both iterative-(Q)\n"
            "             cutoffs are overridden by T_CUT_QNO_FULL = %6.3e.\n\n",
            t_cut_qno_full);
    }
}

void DLPNOCCSDT_Q::save_quadruples_tensor(const Tensor<double, 4>& tensor, const std::string& label,
                                          int ijkl) {
    save_quads_record(label, quad_tensor_offsets_, ijkl, tensor.data());
}

Tensor<double, 4> DLPNOCCSDT_Q::load_quadruples_tensor(const std::string& label, int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    Tensor<double, 4> tensor(label, nqno, nqno, nqno, nqno);
    load_quads_record(label, quad_tensor_offsets_, ijkl, tensor.data());
    return tensor;
}

void DLPNOCCSDT_Q::save_quadruplet_energy_intermediates(
    const QuadrupletEnergyIntermediates& intermediates, int ijkl) {
    const size_t words = quad_energy_offsets_[ijkl + 1] - quad_energy_offsets_[ijkl];
    std::vector<double> buffer;
    buffer.reserve(words);
    for (const auto& block : intermediates.K_iabe) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& block : intermediates.K_iajm) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& block : intermediates.K_iajb) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& block : intermediates.U_iajb) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    if (buffer.size() != words) throw PSIEXCEPTION("Inconsistent DLPNO quadruplet energy record size.");
    save_quads_record("Energy Intermediates", quad_energy_offsets_, ijkl, buffer.data());
}

DLPNOCCSDT_Q::QuadrupletEnergyIntermediates DLPNOCCSDT_Q::load_quadruplet_energy_intermediates(
    int ijkl) {
    const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
    const size_t nlmo = lmoquadruplet_to_lmos_[ijkl].size();
    QuadrupletEnergyIntermediates intermediates;
    std::vector<double> buffer(quad_energy_offsets_[ijkl + 1] - quad_energy_offsets_[ijkl]);
    load_quads_record("Energy Intermediates", quad_energy_offsets_, ijkl, buffer.data());
    const double* in = buffer.data();
    for (auto& block : intermediates.K_iabe) {
        block = Tensor<double, 3>("K_iabe", nqno, nqno, nqno);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& block : intermediates.K_iajm) {
        block = Tensor<double, 2>("K_iajm", nqno, nlmo);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& block : intermediates.K_iajb) {
        block = Tensor<double, 2>("K_iajb", nqno, nqno);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& block : intermediates.U_iajb) {
        block = Tensor<double, 2>("U_iajb", nqno, nqno);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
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

// 4-index QNO/XPNO overlap projection via Einsums cg::einsum:
//   transpose_X == false: out[a,b,c,d] = beta * out + alpha * sum_{I,J,K,L} X[a,I] X[b,J] X[c,K] X[d,L] A[I,J,K,L]
//   transpose_X == true:  out[a,b,c,d] = beta * out + alpha * sum_{I,J,K,L} X[I,a] X[J,b] X[K,c] X[L,d] A[I,J,K,L]
void project_4d_into(const Tensor<double, 4>& A, const Tensor<double, 2>& X,
                     int dim_old, int dim_new, double alpha, double beta,
                     TensorView<double, 4> out, bool transpose_X = false) {
    const size_t n_old = static_cast<size_t>(dim_old);
    const size_t n_new = static_cast<size_t>(dim_new);
    if (n_old == 0 || n_new == 0) {
        if (beta == 0.0 && n_new > 0) out.zero();
        return;
    }
    Tensor<double, 4> t1("q4_proj_1", n_new, n_old, n_old, n_old);
    Tensor<double, 4> t2("q4_proj_2", n_new, n_new, n_old, n_old);
    Tensor<double, 4> t3("q4_proj_3", n_new, n_new, n_new, n_old);
    if (!transpose_X) {
        cg::einsum("dIJK <- dL ; IJKL", 0.0, &t1, 1.0, X, A);
        cg::einsum("cdIJ <- cK ; dIJK", 0.0, &t2, 1.0, X, t1);
        cg::einsum("bcdI <- bJ ; cdIJ", 0.0, &t3, 1.0, X, t2);
        cg::einsum("abcd <- aI ; bcdI", beta, &out, alpha, X, t3);
    } else {
        cg::einsum("dIJK <- Ld ; IJKL", 0.0, &t1, 1.0, X, A);
        cg::einsum("cdIJ <- Kc ; dIJK", 0.0, &t2, 1.0, X, t1);
        cg::einsum("bcdI <- Jb ; cdIJ", 0.0, &t3, 1.0, X, t2);
        cg::einsum("abcd <- Ia ; bcdI", beta, &out, alpha, X, t3);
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
    Tensor<double, 4> proj("T_proj_4d", n_new, n_new, n_new, n_new);
    project_4d_into(A, X, dim_old, dim_new, 1.0, 0.0,
                    TensorView<double, 4>(proj.data(), Dim<4>{n_new, n_new, n_new, n_new}), transpose_X);
    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + perm_src), beta, &out, alpha, proj);
}

// Shared occupied Fock action for iterative (Q) and the frozen part of full R4.
void add_quadruplet_fock(DlpnoQuadProj4Graph& projection, const Tensor<double, 4>& T,
                         const Tensor<double, 2>& S, const char* order, double coefficient,
                         Tensor<double, 4>& projected, Tensor<double, 4>& R) {
    projection.run(T, S, projected);
    if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c' && order[3] == 'd')
        cg::axpy(coefficient, projected, &R);
    else
        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + order), 1.0, &R, coefficient, projected);
}

// Closed-shell quadruples spin adaptation alpha_ijkl (Jiang et al. 2026, Eq. (30)):
//   alpha(a,b,c,d) = 2 T(a,b,c,d) - T(b,a,c,d) - T(c,b,a,d) - T(d,b,c,a).
template <typename TensorLike>
void form_alpha_ijkl_into(const TensorLike& T_ijkl, Tensor<double, 4>& alpha_ijkl, const char* order = "abcd") {
    // Compose the occupied reordering with each exchange in Eq. (30).
    // Relabel the input indices directly to avoid a second dense QNO^4 tensor.
    constexpr std::array<const char*, 4> exchanges{"abcd", "bacd", "cbad", "dbca"};
    std::string spec = "abcd <- abcd";
    for (size_t term = 0; term < exchanges.size(); ++term) {
        for (int k = 0; k < 4; ++k) spec[8 + k] = exchanges[term][order[k] - 'a'];
        cg::permute(cg::PermuteFormatString(spec), term == 0 ? 0.0 : 1.0, &alpha_ijkl,
                    term == 0 ? 2.0 : -1.0, T_ijkl);
    }
}

// Reusable per-thread symbolic ComputeGraph for DLPNO-CCSDTQ DF T1-dressing, dressed Fock build,
// canonical 4-index integrals, and dressed F~/E/F/G/H intermediates
// (Jiang et al., JCTC 22, 2825--2845 (2026), canonical Eqs. (39)-(44), local SI Eqs. (S3)-(S8)).
struct QuadResidualPrepGraph {
    cg::Graph graph{"ccsdtq_prep_tpl"};
    Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    Tensor<double, 3> q_vv_raw{"q_vv_raw", 1, 1, 1};
    Tensor<double, 2> T_m{"T_m", 1, 1};
    Tensor<double, 4> T_mn{"T_mn", 1, 1, 1, 1};
    std::array<Tensor<double, 1>, 4> T_i;
    std::array<Tensor<double, 2>, 4> q_io_raw;
    std::array<Tensor<double, 2>, 4> q_iv_raw;
    std::array<Tensor<double, 3>, 4> T_mi;
    std::array<Tensor<double, 3>, 4> U_mi;
    std::array<Tensor<double, 2>, 16> T_ij;

    // Outputs (in-out for F_me, F_ae_tilde, F_mi_tilde initialized to bare Fock values)
    std::array<Tensor<double, 2>, 4> q_io_t1;
    std::array<Tensor<double, 2>, 4> q_iv_t1;
    Tensor<double, 3> q_vv_t1{"q_vv_t1", 1, 1, 1};
    Tensor<double, 2> F_me{"F_me", 1, 1};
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

    Tensor<double, 1> density_q{"density_q", 1};
    explicit QuadResidualPrepGraph(bool shared) {
        for (int p = 0; p < 4; ++p) {
            const std::string s = std::to_string(p);
            T_i[p] = Tensor<double, 1>("T_i_" + s, 1);
            q_io_raw[p] = Tensor<double, 2>("q_io_raw_" + s, 1, 1);
            q_iv_raw[p] = Tensor<double, 2>("q_iv_raw_" + s, 1, 1);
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

        auto& gamma_Q = shared ? density_q : graph.scratch<double, 1>("gamma_Q", 1);
        auto& F_me_K_temp = graph.scratch<double, 3>("F_me_K_temp", 1, 1, 1);
        auto& F_mi_K_temp = graph.scratch<double, 2>("F_mi_K_temp", 1, 1);
        auto& F_ae_K_temp = graph.scratch<double, 3>("F_ae_K_temp", 1, 1, 1);
        auto& H_tmp = graph.scratch<double, 4>("H_tmp", 1, 1, 1, 1);
        auto& g_mnef = graph.scratch<double, 4>("g_mnef", 1, 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);

            // DF T1-dressing: fold -(q_io + q_ov * T_i) * T_m = -q_io_t1 * T_m (eliminates duplicate q_ov * T_i).
            for (int i_idx = 0; i_idx < 4; ++i_idx) {
                cg::axpby(1.0, q_io_raw[i_idx], 0.0, &q_io_t1[i_idx]);
                cg::einsum("Qm <- Qma ; a", 1.0, &q_io_t1[i_idx], 1.0, q_ov, T_i[i_idx]);
                cg::axpby(1.0, q_iv_raw[i_idx], 0.0, &q_iv_t1[i_idx]);
                cg::einsum("Qa <- Qab ; b", 1.0, &q_iv_t1[i_idx], 1.0, q_vv_raw, T_i[i_idx]);
                cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1[i_idx], -1.0, q_io_t1[i_idx], T_m);
            }
            cg::axpby(1.0, q_vv_raw, 0.0, &q_vv_t1);
            cg::einsum("Qab <- Qma ; mb", 1.0, &q_vv_t1, -1.0, q_ov, T_m);

            // T1-dressed Fock intermediates F_me, F_mi, F_ae.
            if (!shared) cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_m);
            cg::einsum("me <- Qme ; Q", 1.0, &F_me, shared ? 1.0 : 2.0, q_ov, gamma_Q);
            cg::einsum("Qmn <- Qmf ; nf", 0.0, &F_me_K_temp, 1.0, q_ov, T_m);
            cg::einsum("me <- Qmn ; Qne", 1.0, &F_me, -1.0, F_me_K_temp, q_ov);

            for (int i_idx = 0; i_idx < 4; ++i_idx) {
                cg::einsum("m <- Qm ; Q", 1.0, &F_mi_tilde[i_idx], shared ? 1.0 : 2.0, q_io_raw[i_idx], gamma_Q);
                cg::einsum("Qf <- Qm ; mf", 0.0, &F_mi_K_temp, 1.0, q_io_raw[i_idx], T_m);
                cg::einsum("m <- Qmf ; Qf", 1.0, &F_mi_tilde[i_idx], -1.0, q_ov, F_mi_K_temp);
                cg::einsum("m <- me ; e", 1.0, &F_mi_tilde[i_idx], 1.0, F_me, T_i[i_idx]);
            }

            cg::einsum("ae <- Qae ; Q", 1.0, &F_ae_tilde, shared ? 1.0 : 2.0, q_vv_raw, gamma_Q);
            cg::einsum("Qan <- Qaf ; nf", 0.0, &F_ae_K_temp, 1.0, q_vv_raw, T_m);
            cg::einsum("ae <- Qan ; Qne", 1.0, &F_ae_tilde, -1.0, F_ae_K_temp, q_ov);
            cg::einsum("ae <- ma ; me", 1.0, &F_ae_tilde, -1.0, T_m, F_me);

            // Four-index dressed integrals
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

        if (shared) graph.annotate_dims(density_q, {"naux"});
        graph.annotate_dims(q_ov, {"naux", "nlmo", "nqno"});
        graph.annotate_dims(q_vv_raw, {"naux", "nqno", "nqno"});
        graph.annotate_dims(q_vv_t1, {"naux", "nqno", "nqno"});
        graph.annotate_dims(T_m, {"nlmo", "nqno"});
        graph.annotate_dims(F_me, {"nlmo", "nqno"});
        graph.annotate_dims(T_mn, {"nlmo", "nlmo", "nqno", "nqno"});
        graph.annotate_dims(g_menf, {"nlmo", "nqno", "nlmo", "nqno"});
        graph.annotate_dims(L_menf, {"nlmo", "nqno", "nlmo", "nqno"});
        graph.annotate_dims(g_mfae, {"nlmo", "nqno", "nqno", "nqno"});
        graph.annotate_dims(L_mfae, {"nlmo", "nqno", "nqno", "nqno"});
        graph.annotate_dims(F_ae_tilde, {"nqno", "nqno"});
        graph.annotate_dims(H_efab, {"nqno", "nqno", "nqno", "nqno"});
        for (int p = 0; p < 4; ++p) {
            graph.annotate_dims(T_i[p], {"nqno"});
            graph.annotate_dims(q_io_raw[p], {"naux", "nlmo"});
            graph.annotate_dims(q_iv_raw[p], {"naux", "nqno"});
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
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }
};

inline int quad_equality_mask(int i, int j, int k, int l) {
    return ((i == j) ? 4 : 0) | ((j == k) ? 2 : 0) | ((k == l) ? 1 : 0);
}

// Jiang et al. (2025), Eq. (19), Algorithm 2. When two occupied
// columns coincide, exchanging their virtual indices leaves Gamma invariant.
// Only masks 1, 2, 4 and 5 can occur for nonzero repeated-occupied blocks.
template <bool expand, typename Coefficients>
void gamma_columns(int mask, Tensor<double, 4>& G, Coefficients& gamma) {
    const int n = G.dim(0);
    const auto& s = G.strides();
    auto* g = G.data();
    size_t pos = 0;
    for (int a = 0; a < n; ++a)
        for (int b = mask & 4 ? a : 0; b < n; ++b)
            for (int c = mask & 2 ? b : 0; c < n; ++c)
                for (int d = mask & 1 ? c : 0; d < n; ++d, ++pos) {
                    auto& abcd = g[einsums::indices_to_sentinel(s, a, b, c, d)];
                    if constexpr (expand) {
                        abcd = gamma.data()[pos];
                        if (mask & 4) g[einsums::indices_to_sentinel(s, b, a, c, d)] = abcd;
                        if (mask & 2) g[einsums::indices_to_sentinel(s, a, c, b, d)] = abcd;
                        if (mask & 1) g[einsums::indices_to_sentinel(s, a, b, d, c)] = abcd;
                        if (mask == 5) g[einsums::indices_to_sentinel(s, b, a, d, c)] = abcd;
                    } else {
                        gamma.data()[pos] = abcd;
                    }
                }
    assert(pos == gamma.size());
}

// Eq. (62) uses the entire source, including directions invisible to the
// energy contractions of Eqs. (25), (27)-(30). Check reconstruction once.
// The length identifies the representation, reserving the spin length for B^T.
Tensor<double, 1> pack_gamma(Tensor<double, 4>& G, int mask) {
    const size_t n = G.dim(0);
    const size_t spin = RHFSpinSpace<4>::size(n);
    Tensor<double, 4> image("Gamma check", n, n, n, n);
    if (mask == 1 || mask == 2 || mask == 4 || mask == 5) {
        const size_t pairs = n * (n + 1) / 2;
        const size_t words = pairs * (mask == 5 ? pairs : n * n);
        if (words != spin && words < G.size()) {
            Tensor<double, 1> gamma("Gamma", words);
            gamma_columns<false>(mask, G, gamma);
            gamma_columns<true>(mask, image, gamma);
            if (moment_reproduced(G, image)) return gamma;
        }
    }
    Tensor<double, 1> gamma("Gamma", spin);
    RHFSpinSpace<4>::transform<false>(G, gamma.data());
    RHFSpinSpace<4>::transform<true>(image, gamma.data());
    if (moment_reproduced(G, image)) return gamma;
    return Tensor<double, 1>(std::move(G), "Gamma", -1);
}

Tensor<double, 4> expand_gamma(const Tensor<double, 1>& gamma, int n, int mask) {
    Tensor<double, 4> G("Gamma", n, n, n, n);
    if (gamma.size() == G.size()) {
        std::copy_n(gamma.data(), G.size(), G.data());
    } else if (gamma.size() == RHFSpinSpace<4>::size(n)) {
        RHFSpinSpace<4>::transform<true>(G, gamma.data());
    } else {
        gamma_columns<true>(mask, G, gamma);
    }
    return G;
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
// (Jiang et al., J. Chem. Phys. 162, 144102 (2025), Eqs. (19)-(20), (47)-(50)).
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

    QuadGammaGraph(int mask, bool prewhitened,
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

        std::array<Tensor<double, 2>*, 4> q_io_list, q_iv_list;
        Tensor<double, 3>* q_ov_ptr = &q_ov_raw;
        Tensor<double, 3>* q_vv_ptr = &q_vv_raw;
        Tensor<double, 2>* q_iv_qno_ptr = nullptr;
        if (!prewhitened) {
            q_iv_qno_ptr = &graph.scratch<double, 2>("q_iv_qno", 1, 1);
            q_ov_ptr = &graph.scratch<double, 3>("q_ov", 1, 1, 1);
            q_vv_ptr = &graph.scratch<double, 3>("q_vv", 1, 1, 1);
            for (int p = 0; p < 4; ++p) {
                q_io_list[p] = &graph.scratch<double, 2>("q_io_" + std::to_string(p), 1, 1);
                q_iv_list[p] = &graph.scratch<double, 2>("q_iv_" + std::to_string(p), 1, 1);
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                q_io_list[p] = &q_io_raw[p];
                q_iv_list[p] = &graph.scratch<double, 2>("q_iv_" + std::to_string(p), 1, 1);
            }
        }
        auto& q_ov_ein = *q_ov_ptr;
        auto& q_vv_ein = *q_vv_ptr;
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

            // Metric^{-1/2} multiplication (Eqs. 47-50). Under Cholesky or NAF pre-whitening,
            // q_io_raw, q_iv_pao, q_ov_raw, and q_vv_raw are already whitened in-place so all
            // ten naux x naux identity GEMMs are skipped.
            if (!prewhitened) {
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("Pm <- PQ ; Qm", 0.0, q_io_list[p], 1.0, metric_inv_sqrt, q_io_raw[p]);
                    cg::einsum("Qa <- Qu ; ua", 0.0, q_iv_qno_ptr, 1.0, q_iv_pao[p], X_qno);
                    cg::einsum("Pa <- PQ ; Qa", 0.0, q_iv_list[p], 1.0, metric_inv_sqrt, *q_iv_qno_ptr);
                }
                cg::einsum("Pma <- PQ ; Qma", 0.0, &q_ov_ein, 1.0, metric_inv_sqrt, q_ov_raw);
                cg::einsum("Pab <- PQ ; Qab", 0.0, &q_vv_ein, 1.0, metric_inv_sqrt, q_vv_raw);
            } else {
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("Pa <- Pu ; ua", 0.0, q_iv_list[p], 1.0, q_iv_pao[p], X_qno);
                }
            }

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
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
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
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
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

void DLPNOCCSDT_Q::quadruples_sparsity() {
    timer_on("Quadruples Sparsity");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_pairs = ij_to_i_j_.size();

    ijkl_to_i_j_k_l_.clear();
    i_j_k_l_to_ijkl_.clear();
    lmoquadruplet_to_lmos_.clear();
    lmoquadruplet_to_paos_.clear();
    lmoquadruplet_to_ribfs_.clear();
    weak_quadruplets_.clear();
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

                const int weak = quadruplet_weak_pairs(i, j, k, l);
                if (weak > max_weak) continue;
                const int ijkl = ijkl_to_i_j_k_l_.size();
                ijkl_to_i_j_k_l_.emplace_back(i, j, k, l);
                weak_quadruplets_.push_back(weak != 0);
                if (!quadruplet_source(ijkl)) continue;

                std::vector<int> ijkl_list = {i, j, k, l};
                for (const auto &perm : quadruple_permutations_) {
                    auto &[i_idx, j_idx, k_idx, l_idx] = perm;
                    int ip = ijkl_list[i_idx], jp = ijkl_list[j_idx], kp = ijkl_list[k_idx], lp = ijkl_list[l_idx];
                    i_j_k_l_to_ijkl_[quadruplet_key(ip, jp, kp, lp, naocc)] = ijkl;
                } // end for
            } // end l
        } // end k
    } // end ij

    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const size_t domain_bytes = ijkl_to_i_j_k_l_.size() *
        (sizeof(ijkl_to_i_j_k_l_[0]) + 3 * sizeof(std::vector<int>)) +
        i_j_k_l_to_ijkl_.size() * sizeof(*i_j_k_l_to_ijkl_.begin());
    quadruplet_domain_words_ = (domain_bytes + sizeof(double) - 1) / sizeof(double);
    check_quadruples_memory(checked_add_size(retained_lower_rank_memory_, quadruplet_domain_words_),
                             "DLPNO quadruplet domains");

    const size_t frozen = std::count(weak_quadruplets_.begin(), weak_quadruplets_.end(), 1);
    outfile->Printf("    Quadruplet domains: %zu active, %zu frozen\n", weak_quadruplets_.size() - frozen, frozen);
    set_scalar_variable("DLPNO FROZEN QUADRUPLETS", frozen);
    const auto final_domains = lmo_domains(T_CUT_MKN_, T_CUT_DO_);
    const auto preliminary = frozen ? lmo_domains(T_CUT_MKN_PRE_, T_CUT_DO_PRE_) : std::pair<SparseMap, SparseMap>{};

    lmoquadruplet_to_ribfs_.resize(n_lmo_quadruplets);
    lmoquadruplet_to_lmos_.resize(n_lmo_quadruplets);
    lmoquadruplet_to_paos_.resize(n_lmo_quadruplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const auto& [lmo_to_ribfs, lmo_to_paos] = weak_quadruplets_[ijkl] ? preliminary : final_domains;

        lmoquadruplet_to_ribfs_[ijkl] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], merge_lists(lmo_to_ribfs[k], lmo_to_ribfs[l])));
        for (int m = 0; m < naocc; ++m) {
            int im = i_j_to_ij_[i][m], jm = i_j_to_ij_[j][m], km = i_j_to_ij_[k][m], lm = i_j_to_ij_[l][m];
            if (im != -1 && jm != -1 && km != -1 && lm != -1) lmoquadruplet_to_lmos_[ijkl].push_back(m);
        }
        lmoquadruplet_to_paos_[ijkl] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], merge_lists(lmo_to_paos[k], lmo_to_paos[l])));
    }

    timer_off("Quadruples Sparsity");
}

void DLPNOCCSDT_Q::sort_quadruplets() {
    timer_on("Sort Quadruplets");

    outfile->Printf("  ==> Sorting Quadruplets <== \n\n");

    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    std::vector<std::pair<int, double>> ijkl_e_pairs(n_lmo_quadruplets);

    if (n_lmo_quadruplets == 0) {
        qno_cutoff_.clear();
        outfile->Printf("    Quadruplets in leading energy class: %6d, Total Quadruplets: %6d, Ratio: %.4f\n\n",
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
    const double leading_cutoff = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Leading);
    const double tail_cutoff = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Tail);
    qno_cutoff_.assign(n_lmo_quadruplets, tail_cutoff);

    int leading_count = 0;
    for (const auto& [ijkl, energy] : ijkl_e_pairs) {
        if (weak_quadruplets_[ijkl]) continue;
        qno_cutoff_[ijkl] = leading_cutoff;
        e_magnitude_curr += std::fabs(energy);
        ++leading_count;
        // For an exactly zero energy distribution, retain the previous
        // conservative behavior and retain every active quadruplet in the leading class.
        if (e_magnitude_total > 0.0 && e_magnitude_curr / e_magnitude_total >= 0.9) break;
    }

    outfile->Printf("    Quadruplets in leading energy class: %6d, Total Quadruplets: %6d, Ratio: %.4f\n\n", leading_count, n_lmo_quadruplets,
                            (double) leading_count / n_lmo_quadruplets);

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

    const double preliminary = options_.get_double("T_CUT_QNO_PRE");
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

    const size_t workspace = qno_workspace(lmoquadruplet_to_paos_, lmoquadruplet_to_lmos_,
                                           lmoquadruplet_to_ribfs_, nthread_);
    std::atomic<size_t> transform_words{workspace};
    const size_t budget = 0.9 * memory_ / sizeof(double);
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
        cg::gemm<false, true>(factor, Tt_v, T_v, 0.0, &D_ij);
        cg::gemm<true, false>(factor, Tt_v, T_v, 1.0, &D_ij);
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
            cg::gemm<false, false>(1.0 / 6.0, tmp, S_pq, p == 0 ? 0.0 : 1.0, &D_ijkl);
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
        if (weak_quadruplets_[ijkl]) qno_cutoff = preliminary;
        if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

        const size_t minimum_qnos =
            std::min(nvir_ijkl, static_cast<size_t>(std::max(1, min_qnos)));
        size_t nvir_ijkl_final = minimum_qnos;
        while (nvir_ijkl_final < nvir_ijkl && qno_occ(nvir_ijkl_final) >= qno_cutoff) {
            ++nvir_ijkl_final;
        }

        const size_t words = nvir_ijkl_final * (lmoquadruplet_to_paos_[ijkl].size() + 1);
        if (transform_words.fetch_add(words, std::memory_order_relaxed) + words > budget) continue;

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

    check_quadruples_memory(transform_words.load(), "the retained DLPNO QNO transforms");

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
    const size_t nt2 = checked_mul_size(max_ntno, max_ntno);
    const size_t nt3 = checked_mul_size(nt2, max_ntno);
    const size_t nq2 = checked_mul_size(nq, nq);
    const size_t nq3 = checked_mul_size(nq2, nq);
    const size_t nq4 = checked_mul_size(nq2, nq2);
    const size_t transform = std::max({checked_mul_size(2, checked_mul_size(nt2, nq)),
                                       checked_add_size(checked_mul_size(nt2, nq), checked_mul_size(max_ntno, nq2)),
                                       checked_mul_size(2, checked_mul_size(max_ntno, nq2)),
                                       checked_add_size(checked_mul_size(max_ntno, nq2), nq3),
                                       checked_mul_size(2, nq3)});
    size_t total = checked_mul_size(2, nq4);
    total = checked_add_size(total, nt3);
    total = checked_add_size(total, transform);
    total = checked_add_size(total, checked_mul_size(2, nq3));
    total = checked_add_size(total, checked_mul_size(npao, max_triplet_npao));
    total = checked_add_size(total, checked_mul_size(npao, max_ntno));
    total = checked_add_size(total, checked_mul_size(2, checked_mul_size(nq, max_ntno)));
    total = checked_add_size(total, checked_mul_size(4, checked_add_size(npao, nq)));
    return total;
}

void DLPNOCCSDT_Q::estimate_memory(bool q0_only) {
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();
    const size_t nthreads = static_cast<size_t>(std::max(1, nthread_));
    const size_t total_paos = S_pao_.dim(0);

    size_t qno_basis_memory = quadruplet_domain_words_;
    size_t max_energy_record = 0;
    size_t energy_intermediate_memory = 0;
    size_t quadruples_tensor_memory = 0, packed_r4 = 0;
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
        const size_t nqno = static_cast<size_t>(n_qno_[ijkl]);
        const size_t nqno2 = checked_mul_size(nqno, nqno);
        const size_t nqno3 = checked_mul_size(nqno2, nqno);
        const size_t nqno4 = checked_mul_size(nqno2, nqno2);
        const size_t nlmo2 = checked_mul_size(nlmo, nlmo);

        // Count the exact number of active unordered occupied pairs (<= 6) for this quadruplet.
        const auto& [qi, qj, qk, ql] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 4> qocc = {qi, qj, qk, ql};
        std::array<bool, 10> active_pair{};
        std::unordered_set<size_t> seen_perms;
        const size_t naocc_s = i_j_to_ij_.size();
        for (const auto& [pi, pj, pk, pl] : quadruple_permutations_) {
            const size_t key = quadruplet_key(qocc[pi], qocc[pj], qocc[pk], qocc[pl], naocc_s);
            if (!seen_perms.insert(key).second) continue;
            active_pair[pair_position(pi, pj)] = true;
        }
        size_t n_active_pairs = 0;
        for (const bool flag : active_pair) n_active_pairs += flag ? 1 : 0;
        n_active_pairs = std::max<size_t>(1, n_active_pairs);

        // PAO-to-QNO transformations and QNO orbital energies, Eq. (41).
        qno_basis_memory = checked_add_size(qno_basis_memory, checked_add_size(checked_mul_size(npao, nqno), nqno));

        // Algorithm 1 quantities reused by Algorithms 3 and 4 in every energy evaluation.
        const size_t energy_intermediates = checked_add_size(
            checked_mul_size(4, nqno3),
            checked_add_size(checked_mul_size(16, checked_mul_size(nqno, nlmo)), checked_mul_size(20, nqno2)));
        max_energy_record = std::max(max_energy_record, energy_intermediates);
        energy_intermediate_memory = checked_add_size(energy_intermediate_memory, energy_intermediates);
        quadruples_tensor_memory = checked_add_size(quadruples_tensor_memory, checked_mul_size(2, nqno4));  // Gamma and T4
        packed_r4 = checked_add_size(packed_r4, RHFSpinSpace<4>::size(nqno));

        // Conservative peak for one Algorithm 2 task. The four Gamma families are constructed
        // and released sequentially, so use their maximum lexical lifetime rather than their sum.
        size_t df_workspace = checked_mul_size(8, checked_mul_size(naux, nlmo));
        df_workspace = checked_add_size(df_workspace, checked_mul_size(4, checked_mul_size(naux, checked_add_size(npao, nqno))));
        df_workspace = checked_add_size(df_workspace, checked_mul_size(2, checked_mul_size(naux, checked_mul_size(nlmo, nqno))));
        df_workspace = checked_add_size(df_workspace, checked_mul_size(2, checked_mul_size(naux, nqno2)));
        df_workspace = checked_add_size(df_workspace, checked_mul_size(2, checked_mul_size(naux, naux)));
        df_workspace = checked_add_size(df_workspace, checked_mul_size(npao, npao));

        // Budget dense storage for every fallback. The post-energy exchange
        // check holds at most Gamma, T4, a packed candidate and one dense image.
        // The accumulated Gamma remains live throughout Eq. (19), including the disk path.
        const size_t gamma_terms_12_workspace =
            checked_add_size(checked_mul_size(10, checked_mul_size(nlmo, nqno3)), checked_mul_size(3, nqno4));
        const size_t gamma_term_3_workspace = checked_add_size(
            checked_mul_size(10, nlmo2),
            checked_add_size(checked_mul_size(5, checked_mul_size(nlmo, nqno2)), checked_mul_size(4, nqno4)));
        const size_t gamma_terms_45_workspace = checked_add_size(
            checked_mul_size(15, checked_mul_size(nlmo, nqno2)),
            checked_add_size(checked_mul_size(10, nqno2), checked_mul_size(4, nqno4)));
        const size_t gamma_term_6_workspace = checked_add_size(
            checked_mul_size(12, checked_mul_size(naux, nqno2)),
            checked_add_size(checked_mul_size(10, nqno2), checked_mul_size(3, nqno4)));
        const size_t gamma_contraction_workspace = std::max(
            {gamma_terms_12_workspace, gamma_term_3_workspace, gamma_terms_45_workspace, gamma_term_6_workspace});

        // Compute non-overlapping peak workspace for compute_quadruplet_energy() separately
        // for direct, preprojected (Gamma non-Lambda), and Lambda paths:
        //   T_ijm_pairs:     n_active_pairs * nlmo * nqno^3 (up to 6 pairs)
        //   T_tno_proj_cache (only for quadruplet-occ triplets, cleared before T3_slot_bufs): <= 16 * nqno^3
        //   T3_slot_bufs:    2 * n_active_pairs * nqno^3 (up to 12 cubes)
        //   QuadEnergyGraph: 4 * nqno^4 + 5 * nqno^3 + 4 * nqno^2 + 2 * nlmo * nqno
        const size_t pair_t3_bank = checked_mul_size(n_active_pairs, checked_mul_size(nlmo, nqno3));
        const size_t t3_slot_bufs = checked_mul_size(2 * n_active_pairs, nqno3);
        const size_t energy_graph_scratch = checked_add_size(
            checked_mul_size(4, nqno4),
            checked_add_size(checked_mul_size(5, nqno3),
                             checked_add_size(checked_mul_size(4, nqno2), checked_mul_size(2, checked_mul_size(nlmo, nqno)))));
        const size_t direct_proj_phase = checked_add_size(
            pair_t3_bank, checked_add_size(checked_mul_size(16, nqno3), checked_mul_size(total_paos, nqno)));
        const size_t energy_eval_phase = checked_add_size(pair_t3_bank, checked_add_size(t3_slot_bufs, energy_graph_scratch));
        const size_t fock_ws = fock_energy_workspace(nqno, npao, max_ntno, max_triplet_npao);

        // Standalone direct iterative (Q) or (Q)_L energy pass (T_mkl_list does not exist):
        const size_t direct_energy_ws = std::max({fock_ws, direct_proj_phase, energy_eval_phase});
        // Gamma/(Q0) build energy call:
        //   - Non-Lambda retains T_mkl_list (pair_t3_bank) across compute_quadruplet_energy (preprojected path).
        //   - Lambda releases T_mkl_list before compute_quadruplet_energy and projects L3 directly.
        const size_t build_energy_ws =
            lambda_requested_
                ? checked_add_size(checked_mul_size(2, nqno4), direct_energy_ws)
                : checked_add_size(checked_mul_size(2, nqno4),
                                   checked_add_size(pair_t3_bank, std::max(fock_ws, energy_eval_phase)));

        const size_t gamma_build_stage = checked_add_size(df_workspace, checked_add_size(energy_intermediates, gamma_contraction_workspace));
        const size_t energy_build_stage = checked_add_size(energy_intermediates, build_energy_ws);
        gamma_workspace_per_thread =
            std::max(gamma_workspace_per_thread, std::max(gamma_build_stage, energy_build_stage));

        // Algorithm 5 updates T4 in place across three non-overlapping phases per task:
        //   Phase A (diagonal):  R_ijkl (q^4) + D_ijkl (q^4) + S_ijkl + [disk: T_ijkl (q^4)]
        //   Phase B (streamed single neighbor; D_ijkl is already freed):
        //                        R_ijkl (q^4) + T_proj (q^4) + transform_buffers + S_ijkl + S_nb +
        //                        [disk: T_ijkl (q^4) + ONE T_disk (p_max^4)]
        //   Phase C (update):    R_ijkl (q^4) + e_shift (q) + [disk: T_ijkl (q^4)]
        const size_t old_dim = max_nqno;
        const size_t new_dim = nqno;
        const size_t old2 = checked_mul_size(old_dim, old_dim);
        const size_t old4 = checked_mul_size(old2, old2);
        const size_t new4 = nqno4;
        const size_t transform_buffers = quad_projection_workspace(old_dim, new_dim);
        const size_t s_ext_buf = checked_mul_size(total_paos, new_dim);
        const size_t phase_a_incore = checked_add_size(checked_mul_size(2, new4), s_ext_buf);
        const size_t phase_b_incore = checked_add_size(
            checked_mul_size(2, new4),
            checked_add_size(transform_buffers, checked_add_size(s_ext_buf, checked_mul_size(old_dim, new_dim))));
        const size_t residual_incore = std::max(phase_a_incore, phase_b_incore);
        const size_t phase_a_disk = checked_add_size(phase_a_incore, new4);
        const size_t phase_b_disk = checked_add_size(phase_b_incore, checked_add_size(new4, old4));
        const size_t residual_disk = std::max(phase_a_disk, phase_b_disk);

        in_core_workspace = std::max({in_core_workspace, residual_incore, direct_energy_ws});
        disk_workspace = std::max(
            {disk_workspace, residual_disk,
             checked_add_size(direct_energy_ws, checked_add_size(energy_intermediates, new4))});
    }

    if (q0_only) {
        // The prescreen and the final (Q0) pass stream Gamma and T4 one domain at a time.
        const size_t resident = checked_add_size(retained_lower_rank_memory_, qno_basis_memory);
        const size_t peak = checked_add_size(resident, checked_mul_size(nthreads, gamma_workspace_per_thread));
        outfile->Printf("    Estimated DLPNO-(Q0) build peak: %8.3f [GiB]\n", peak * sizeof(double) * BYTES_TO_GIB);
        check_quadruples_memory(peak, "the DLPNO-(Q0) build");
        return;
    }

    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        preflight_ccsdtq(i_j_k_l_to_ijkl_, lmoquadruplet_to_paos_,
                          checked_add_size(retained_lower_rank_memory_, qno_basis_memory),
                          quadruples_tensor_memory / 2, packed_r4, max_nqno, nthreads);
    }

    const char* title = "DLPNO-CCSDT(Q) Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        // CCSDTQ consumes T4 directly. Only Gamma and the energy intermediates can be evicted.
        const size_t resident_t4 = algorithm_ == DLPNOMethod::CCSDTQ ? quadruples_tensor_memory / 2 : 0;
        const size_t packing = write_quadruples_intermediates_ ? max_energy_record : 0;
        const size_t directory = (2 * n_qno_.size() + 1) * sizeof(size_t) / sizeof(double);
        const size_t disk_eligible_resident = write_quadruples_intermediates_
                                                  ? checked_add_size(resident_t4, directory)
                                                  : checked_add_size(energy_intermediate_memory, quadruples_tensor_memory);
        const size_t resident_memory =
            checked_add_size(retained_lower_rank_memory_, checked_add_size(qno_basis_memory, disk_eligible_resident));
        const size_t build_peak = checked_add_size(resident_memory, checked_mul_size(nthreads, checked_add_size(gamma_workspace_per_thread, packing)));
        const size_t iteration_workspace_per_thread = write_quadruples_intermediates_ ? checked_add_size(disk_workspace, packing) : in_core_workspace;
        const size_t iteration_peak = checked_add_size(resident_memory, checked_mul_size(nthreads, iteration_workspace_per_thread));
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line(
            algorithm_ == DLPNOMethod::CCSDTQ
                ? "Retained DLPNO-CCSDT state (for CCSDTQ)"
                : "Retained lower-rank state (standalone CCSDT(Q))",
            retained_lower_rank_memory_);
        print_memory_line("QNO transforms and orbital energies", qno_basis_memory);
        print_memory_line("Reusable Algorithm 1 energy intermediates",
                          write_quadruples_intermediates_ ? 0 : energy_intermediate_memory);
        print_memory_line("In-core Gamma and T4 (upper bound)",
                          write_quadruples_intermediates_ ? resident_t4 : quadruples_tensor_memory);
        print_memory_line("Algorithm 2 workspace per thread (" + std::to_string(nthreads) + ")",
                          checked_add_size(gamma_workspace_per_thread, packing));
        print_memory_line("Algorithm 5 workspace per thread (" + std::to_string(nthreads) + ")",
                          iteration_workspace_per_thread);
        print_memory_line("Estimated resident memory", resident_memory);
        print_memory_line("Estimated Gamma/(Q0) build peak", build_peak);
        print_memory_line("Estimated iterative-(Q) peak", iteration_peak);
        outfile->Printf("    %-48s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);
        required_memory = std::max(build_peak, iteration_peak);
        if (!toggle_memory_ || write_quadruples_intermediates_ || required_memory <= 0.9 * memory_ / sizeof(double))
            break;
        outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
        outfile->Printf(
            "    Switching eligible iterative-(Q) intermediates to disk...\n");
        write_quadruples_intermediates_ = true;

        title = "Updated DLPNO-CCSDT(Q) Memory Requirements";
    }

    if (required_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf(
            "  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDT(Q) algorithm.");
    }

    if (write_quadruples_intermediates_) {
        outfile->Printf("    Writing Gamma and reusable iterative-(Q) energy intermediates to disk.\n"
                        "    T4 amplitudes %s.\n\n", write_t4_to_disk() ? "are stored on disk" : "stay in memory for CCSDTQ");
    } else {
        outfile->Printf("    Keeping all persistent iterative-(Q) quantities in core.\n\n");
    }
}

double DLPNOCCSDT_Q::compute_gamma_ijkl(bool store_amplitudes) {
    // Evaluate frozen (Q0) just once, when its T4 can be retained as an iterative source.
    const bool defer_frozen = !store_amplitudes && !options_.get_bool("Q0_APPROXIMATION") &&
                              has_active_quadruplets();
    if (!store_amplitudes) estimate_memory(true);
    timer_on("gamma ijkl");

    const int naocc = nalpha_ - nfrzc();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    prime_tensor_liveness_tokens(T_iajbkc_);

    // The Algorithm 1 energy tensors are owned by one bundle per quadruplet.
    // For (Q0), each bundle dies with its task. Iterative (Q) retains it either
    // in core or in PSIF_DLPNO_QUADS according to estimate_memory().
    quadruplet_energy_intermediates_.clear();
    e_ijkl_.assign(n_lmo_quadruplets, 0.0);
    const bool partition = frozen_remainder_ && algorithm_ == DLPNOMethod::CCSDTQ;
    std::vector<double> remainder(partition ? n_lmo_quadruplets : 0);

    gamma_ijkl_.clear();
    T_iajbkcld_.clear();
    if (store_amplitudes && !write_quadruples_intermediates_) {
        quadruplet_energy_intermediates_.resize(n_lmo_quadruplets);
        gamma_ijkl_.resize(n_lmo_quadruplets);
    } else if (store_amplitudes) {
        initialize_quadruples_records(n_qno_, n_qno_, lmoquadruplet_to_lmos_, 20);
    }
    if (store_amplitudes && !write_t4_to_disk()) T_iajbkcld_.resize(n_lmo_quadruplets);

    const auto time_start = std::chrono::steady_clock::now();
    auto time_lap = time_start;

    double E_Q0 = 0.0;

    // Per-thread symbolic Einsums 2.0 ComputeGraph + bind() replay for Algorithms 1-4
    // (Jiang et al., J. Chem. Phys. 162, 144102 (2025), DOI: 10.1063/5.0257672):
    // Lazily captures and optimizes at most 5 canonical QuadGammaGraph / QuadEnergyGraph
    // templates per thread (O(1) capture and planning overhead regardless of molecule size),
    // then replays across all quadruplets via bind().
    constexpr int n_occupied_positions = 4;
    std::atomic<int> quads_done{0};

    const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
    const bool use_naf = options_.get_bool("DLPNO_NAF");
    const double t_cut_naf = options_.get_double("T_CUT_NAF");
    const bool prewhitened_metric = (metric_mode != MetricSolveMode::Spectral) || use_naf;

    OmpFirstError gamma_err;

#pragma omp parallel reduction(+ : E_Q0)
    {
        std::array<std::unique_ptr<QuadGammaGraph>, 8> gamma_cache;
        QuadEnergyGraphCache energy_cache;
        ScopedQuadEnergyCache scoped_ene_cache(&energy_cache);

#pragma omp for schedule(dynamic, 1)
        for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
            if (gamma_err.has_error()) continue;
            const int ijkl = sorted_quadruplets_[ijkl_sorted];
            if (defer_frozen && weak_quadruplets_[ijkl]) continue;
            const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
            const std::array<int, 4> ijkl_list = {i, j, k, l};
            const int mask = quad_equality_mask(i, j, k, l);
            const int nlmo = static_cast<int>(lmoquadruplet_to_lmos_[ijkl].size());
            const int npao = static_cast<int>(lmoquadruplet_to_paos_[ijkl].size());
            const int naux = static_cast<int>(lmoquadruplet_to_ribfs_[ijkl].size());
            const int nqno = n_qno_[ijkl];
            const auto& lmos_ijkl = lmoquadruplet_to_lmos_[ijkl];
            try {

            // Lazily capture and optimize the symbolic QuadGammaGraph template for this mask once per thread.
            if (!gamma_cache[mask]) {
                gamma_cache[mask] = std::make_unique<QuadGammaGraph>(
                    mask, prewhitened_metric, quadruple_permutations_, quadruple_perm_labels_);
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

                const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
                const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
                for (int p = 0; p < 4; ++p) {
                    const int i = lmo_dense[ijkl_list[p]];
                    gather_df_row(q_io_raw[p], q_ijkl, qij_[q], i, lmos_ijkl, lmo_dense);
                    gather_df_row(q_iv_pao[p], q_ijkl, qia_[q], i, lmoquadruplet_to_paos_[ijkl], pao_dense);
                }
                for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                    const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmos_ijkl[m_ijkl]];
                    gather_df_row(q_ov_tmp, m_ijkl, qia_[q], m_dense, lmoquadruplet_to_paos_[ijkl], riatom_to_paos_ext_dense_[centerq]);
                }
                auto q_ov_slice = q_ov_raw(q_ijkl, All, All);
                cg::gemm<false, false>(1.0, q_ov_tmp, X_qno_[ijkl], 0.0, &q_ov_slice);

                gather_df_uv(q_vv_tmp, qab_[q], riatom_to_pao_pairs_dense_[centerq], riatom_to_paos_ext_dense_[centerq],
                             lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);
                auto q_vv_slice = q_vv_raw(q_ijkl, All, All);
                cg::gemm<false, false>(1.0, q_vv_tmp, X_qno_[ijkl], 0.0, &q_vv_half);
                cg::gemm<true, false>(1.0, X_qno_[ijkl], q_vv_half, 0.0, &q_vv_slice);
            }

            const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
            Tensor<double, 2> metric_inverse_sqrt;
            if (!prewhitened_metric) {
                metric_inverse_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            } else {
                const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
                for (int p = 0; p < 4; ++p) {
                    fac.whiten_2d_inplace(q_io_raw[p]);
                    fac.whiten_2d_inplace(q_iv_pao[p]);
                }
                fac.whiten_3d_inplace(q_ov_raw);
                fac.whiten_3d_inplace(q_vv_raw);
                if (use_naf) {
                    std::vector<Tensor<double, 1>*> b1;
                    std::vector<Tensor<double, 2>*> b2 = {&q_io_raw[0], &q_io_raw[1], &q_io_raw[2], &q_io_raw[3],
                                                          &q_iv_pao[0], &q_iv_pao[1], &q_iv_pao[2], &q_iv_pao[3]};
                    std::vector<Tensor<double, 3>*> b3 = {&q_ov_raw, &q_vv_raw};
                    (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf);
                }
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

            // Cache canonical pair T2 and triplet T3 projections into QNO(ijkl) to avoid
            // redundant projections when pairs or triplets repeat across slots.
            std::unordered_map<int, Tensor<double, 2>> T_pair_proj_cache;
            std::unordered_map<int, Tensor<double, 3>> T_tno_proj_cache;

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
                    if (lambda_requested_) cg::scale(0.5, &energy_intermediates.U_iajb[ij_idx]);
                    if (gamma_tpl.active_slots.count("T_ijab_" + std::to_string(ij_idx))) {
                        auto it_p = T_pair_proj_cache.find(ij);
                        if (it_p == T_pair_proj_cache.end()) {
                            it_p = T_pair_proj_cache.emplace(ij, tensor_project(S_ijkl_ij, T_iajb_[ij], false, "T_ijab")).first;
                        }
                        T_ijab_list[ij_idx] = it_p->second;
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
                            auto it_t = T_tno_proj_cache.find(mkl);
                            if (it_t == T_tno_proj_cache.end()) {
                                auto S_ijkl_mkl = qno_overlap_with(lmotriplet_to_paos_[mkl], X_tno_[mkl]);
                                it_t = T_tno_proj_cache.emplace(
                                    mkl, matmul_3d_einsums(T_iajbkc_[mkl], S_ijkl_mkl, n_tno_[mkl], nqno)).first;
                            }
                            auto slice = T_mkl_list[kl_pos](m_ijkl, All, All, All);
                            const char* perm_src = triples_perm_order(m, occ_k, occ_l);
                            if (perm_src[0] == 'a' && perm_src[1] == 'b' && perm_src[2] == 'c') {
                                cg::axpby(1.0, it_t->second, 0.0, &slice);
                            } else {
                                cg::permute(cg::PermuteFormatString(std::string("abc <- ") + perm_src),
                                            0.0, &slice, 1.0, it_t->second);
                            }
                        }
                    }
                }
                T_mkac_list[i_idx] = Tensor<double, 3>("T_mkac", nlmo, nqno, nqno);
                T_mkac_list[i_idx].zero();
                for (int m_ijkl = 0; m_ijkl < nlmo; ++m_ijkl) {
                    const int m = lmos_ijkl[m_ijkl];
                    const int mi = i_j_to_ij_[m][occ_k];
                    auto it_p = T_pair_proj_cache.find(mi);
                    if (it_p == T_pair_proj_cache.end()) {
                        auto S_ijkl_mi = qno_overlap_with(lmopair_to_paos_[mi], X_pno_[mi]);
                        it_p = T_pair_proj_cache.emplace(mi, tensor_project(S_ijkl_mi, T_iajb_[mi], false, "T_mi")).first;
                    }
                    auto slice = T_mkac_list[i_idx](m_ijkl, All, All);
                    cg::axpby(1.0, it_p->second, 0.0, &slice);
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
            if (!prewhitened_metric) bind_if("metric_inv_sqrt", metric_inverse_sqrt);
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
            // Retain T_mkl_list only when !lambda_requested_ so compute_quadruplet_energy reuses it
            // directly without rebuilding S_ijkl_ext or re-projecting triplets.
            for (auto& t : T_mkac_list) t = Tensor<double, 3>("released", 0, 0, 0);
            for (auto& t : T_jkl_list) t = Tensor<double, 3>("released", 0, 0, 0);
            for (auto& t : T_ijab_list) t = Tensor<double, 2>("released", 0, 0);
            if (lambda_requested_) {
                for (auto& t : T_mkl_list) t = Tensor<double, 4>("released", 0, 0, 0, 0);
            }
            q_ov_raw = Tensor<double, 3>("released", 0, 0, 0);
            q_vv_raw = Tensor<double, 3>("released", 0, 0, 0);
            T_pair_proj_cache.clear();
            T_tno_proj_cache.clear();

            // Step 3: Evaluate quadruplet energy (Algorithms 3-4) via per-thread QuadEnergyGraph.
            const double e_q = compute_quadruplet_energy(
                ijkl, T_ijkl, energy_intermediates, lambda_requested_ ? nullptr : &T_mkl_list);
            for (auto& t : T_mkl_list) t = Tensor<double, 4>("released", 0, 0, 0, 0);

            // Algorithms 3-4 are linear in the left U2 and T3. A frozen domain
            // never reuses this energy bundle, so mask it after the ordinary
            // (Q0) contraction. Regenerate only weak T3 slots, including F_ov.
            if (partition && weak_quadruplets_[ijkl]) {
                for (int p = 0; p < 4; ++p)
                    for (int s = p; s < 4; ++s)
                        if (i_j_to_ij_weak_[ijkl_list[p]][ijkl_list[s]] == -1)
                            energy_intermediates.U_iajb[pair_position(p, s)].zero();
                remainder[ijkl] = compute_quadruplet_energy(ijkl, T_ijkl, energy_intermediates, nullptr, true);
            }
            e_ijkl_[ijkl] = e_q;
            E_Q0 += e_q;
            if (store_amplitudes && !weak_quadruplets_[ijkl]) {
                auto gamma = pack_gamma(gamma_ijkl, mask);
                if (write_quadruples_intermediates_) {
                    save_gamma_record(ijkl, gamma);
                    save_quadruplet_energy_intermediates(energy_intermediates, ijkl);
                } else {
                    gamma_ijkl_[ijkl] = std::move(gamma);
                    quadruplet_energy_intermediates_[ijkl] = std::move(energy_intermediates);
                }
            }
            if (store_amplitudes && quadruplet_source(ijkl)) {
                if (write_t4_to_disk())
                    save_quadruples_tensor(T_ijkl, "T4", ijkl);
                else
                    T_iajbkcld_[ijkl] = std::move(T_ijkl);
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
            } catch (const std::exception& e) {
                gamma_err.record("DLPNO-CCSDT(Q) compute_gamma_ijkl failed for quadruplet " + std::to_string(ijkl) +
                                     " (nqno=" + std::to_string(nqno) + ")",
                                 e);
            } catch (...) {
                gamma_err.record_unknown("DLPNO-CCSDT(Q) compute_gamma_ijkl failed for quadruplet " +
                                         std::to_string(ijkl));
            }
        }
    } // end [Q0] parallel region
    gamma_err.rethrow_if_failed();
    for (size_t ijkl = 0; ijkl < weak_quadruplets_.size(); ++ijkl) {
        if (!weak_quadruplets_[ijkl]) continue;
        de_lccsdt_q_screened_ += e_ijkl_[ijkl];
        if (partition) frozen_t4_energy_ += remainder[ijkl];
        E_Q0 -= e_ijkl_[ijkl];
        e_ijkl_[ijkl] = 0.0;
    }
    if (store_amplitudes) {
        size_t words = 0, dense = 0;
        for (size_t ijkl = 0; ijkl < n_qno_.size(); ++ijkl) {
            if (weak_quadruplets_[ijkl]) continue;
            const size_t n = n_qno_[ijkl];
            const size_t index = write_quadruples_intermediates_ ? gamma_index_[ijkl] : 0;
            const size_t count = write_quadruples_intermediates_ ? gamma_offsets_[index + 1] - gamma_offsets_[index]
                                                                  : gamma_ijkl_[ijkl].size();
            words += count;
            dense += count == n * n * n * n;
        }
        outfile->Printf("    Gamma (%s): %.3f [GiB], %zu of %d blocks retained dense.\n",
                         write_quadruples_intermediates_ ? "disk" : "memory", words * sizeof(double) * BYTES_TO_GIB,
                         dense, n_lmo_quadruplets);
    }

    const double time_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
    outfile->Printf("    Computation of T4 amplitudes complete!!! Time Elapsed: %.2f seconds\n\n", time_elapsed);

    timer_off("gamma ijkl");

    return E_Q0;
}

double DLPNOCCSDT_Q::compute_quadruplet_fock_energy(int ijkl, const Tensor<double, 4>& T4, bool weak_left) {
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
        if (ijk == -1 || (weak_left && !weak_triplets_[ijk])) continue;
        auto S = tensor_overlap(
            X_qno_[ijkl],
            subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmotriplet_to_paos_[ijk]),
            X_tno_[ijk]);
        const auto& L3 = lambda_requested_ && !weak_triplets_[ijk] ? L_iajbkc_q_ : T_iajbkc_;
        TensorView<double, 1> f = F(omitted, All);
        auto T3 = matmul_3d_permuted(L3[ijk], S, n_tno_[ijk], nq, triple[0], triple[1], triple[2]);
        const char* trace_order = quadruples_perm_order(triple[0], triple[1], triple[2], occupied[omitted]);
        cg::einsum(cg::EinsumFormatString(std::string("abc <- ") + trace_order + " ; d"), &reduced, spin_trace, f);
        const double multiplicity = (triple[0] == triple[1] || triple[1] == triple[2]) ? 0.5 : 1.0;
        energy += multiplicity * cg::dot(T3, reduced);
    }
    return energy;
}

double DLPNOCCSDT_Q::compute_quadruplet_energy(
    int ijkl, const Tensor<double, 4>& T4,
    const QuadrupletEnergyIntermediates& intermediates,
    const std::array<Tensor<double, 4>, 10>* preprojected_T_mkl, bool weak_left) {

    const int naocc = i_j_to_ij_.size();
    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
    const std::array<int, 4> ijkl_list = {i, j, k, l};
    constexpr int n_occupied_positions = 4;

    const int nlmo_ijkl = static_cast<int>(lmoquadruplet_to_lmos_[ijkl].size());
    const int nqno_ijkl = n_qno_[ijkl];
    const auto& lmos_ijkl = lmoquadruplet_to_lmos_[ijkl];

    double quadruplet_energy = compute_quadruplet_fock_energy(ijkl, T4, weak_left);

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

    // Reuse pre-projected T_{mkl} from compute_gamma_ijkl via cyclic axis permute (m,k,l) -> (k,l,m)
    // whenever available; only build S_ijkl_ext and project missing pairs (iterative (Q) / (Q)_L).
    bool need_fresh_projection = false;
    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        if (pair_permutation_schedule[scheduled_pair].empty()) continue;
        if (!preprojected_T_mkl || (*preprojected_T_mkl)[scheduled_pair].size() == 0) {
            need_fresh_projection = true;
            break;
        }
    }

    std::vector<int> quadruplet_ext_domain;
    Tensor<double, 2> S_ijkl_ext;
    if (need_fresh_projection) {
        for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
            if (pair_permutation_schedule[scheduled_pair].empty()) continue;
            if (preprojected_T_mkl && (*preprojected_T_mkl)[scheduled_pair].size() > 0) continue;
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
        if (!quadruplet_ext_domain.empty()) {
            S_ijkl_ext = tensor_gemm<true, false>(
                X_qno_[ijkl], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], quadruplet_ext_domain), "S_ijkl_ext");
        }
    }
    auto qno_overlap_with = [&](const std::vector<int>& other_paos, const Tensor<double, 2>& X_other) {
        if (other_paos.size() == quadruplet_ext_domain.size()) {
            return tensor_gemm<false, false>(S_ijkl_ext, X_other, "S_qno_other");
        }
        const auto cols = index_list(quadruplet_ext_domain, other_paos);
        return tensor_gemm<false, false>(subtensor_cols(S_ijkl_ext, cols), X_other, "S_qno_other");
    };

    // Project T_ijm (or L_ijm for (Q)_L) once per active unordered pair. Only triplets whose
    // third index m belongs to {i, j, k, l} can be shared across distinct pairs, so cache only
    // those (<= 16 cubes) and release the cache before allocating T3_slot_bufs.
    std::array<Tensor<double, 4>, 10> T_ijm_pairs;
    std::unordered_map<int, Tensor<double, 3>> T_tno_proj_cache;
    for (int scheduled_pair = 0; scheduled_pair < 10; ++scheduled_pair) {
        if (pair_permutation_schedule[scheduled_pair].empty()) continue;
        T_ijm_pairs[scheduled_pair] = Tensor<double, 4>("T_ijm", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        if (preprojected_T_mkl && (*preprojected_T_mkl)[scheduled_pair].size() > 0) {
            // T_mkl(m, c, a, b) has occupied order (m, pair_i, pair_j); cyclic shift gives (pair_i, pair_j, m).
            cg::permute("mabc <- mcab", 0.0, &T_ijm_pairs[scheduled_pair], 1.0, (*preprojected_T_mkl)[scheduled_pair]);
            continue;
        }
        const auto& first_perm = quadruple_permutations_[pair_permutation_schedule[scheduled_pair].front()];
        const int pair_i = ijkl_list[std::min(std::get<0>(first_perm), std::get<1>(first_perm))];
        const int pair_j = ijkl_list[std::max(std::get<0>(first_perm), std::get<1>(first_perm))];
        T_ijm_pairs[scheduled_pair].zero();
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            const int m = lmos_ijkl[m_ijkl];
            const int ijm = domain_index(i_j_k_to_ijk_, triplet_key(pair_i, pair_j, m, naocc));
            if (ijm == -1 || (weak_left && !weak_triplets_[ijm])) continue;
            const auto& L3 = lambda_requested_ && !weak_triplets_[ijm] ? L_iajbkc_q_ : T_iajbkc_;
            const bool shared_across_pairs = (m == i || m == j || m == k || m == l);
            Tensor<double, 3> T_proj_local;
            const Tensor<double, 3>* T_proj_ptr = nullptr;
            if (shared_across_pairs) {
                auto it_t = T_tno_proj_cache.find(ijm);
                if (it_t == T_tno_proj_cache.end()) {
                    auto S_ijkl_ijm = qno_overlap_with(lmotriplet_to_paos_[ijm], X_tno_[ijm]);
                    it_t = T_tno_proj_cache.emplace(
                        ijm, matmul_3d_einsums(L3[ijm], S_ijkl_ijm, n_tno_[ijm], nqno_ijkl)).first;
                }
                T_proj_ptr = &it_t->second;
            } else {
                auto S_ijkl_ijm = qno_overlap_with(lmotriplet_to_paos_[ijm], X_tno_[ijm]);
                T_proj_local = matmul_3d_einsums(L3[ijm], S_ijkl_ijm, n_tno_[ijm], nqno_ijkl);
                T_proj_ptr = &T_proj_local;
            }
            auto slice = T_ijm_pairs[scheduled_pair](m_ijkl, All, All, All);
            const char* perm_src = triples_perm_order(pair_i, pair_j, m);
            if (perm_src[0] == 'a' && perm_src[1] == 'b' && perm_src[2] == 'c') {
                cg::axpby(1.0, *T_proj_ptr, 0.0, &slice);
            } else {
                cg::permute(cg::PermuteFormatString(std::string("abc <- ") + perm_src),
                            0.0, &slice, 1.0, *T_proj_ptr);
            }
        }
    }
    T_tno_proj_cache.clear();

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
        const auto k0_it = std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[k0_idx]);
        const auto l0_it = std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[l0_idx]);
        if (k0_it == lmos_ijkl.end() || l0_it == lmos_ijkl.end()) {
            throw PSIEXCEPTION("Occupied orbital missing from quadruplet LMO domain in compute_quadruplet_energy "
                               "(ijkl=" + std::to_string(ijkl) + ", nlmo=" + std::to_string(nlmo_ijkl) + ").");
        }
        const int k0_ijkl = static_cast<int>(k0_it - lmos_ijkl.begin());
        const int l0_ijkl = static_cast<int>(l0_it - lmos_ijkl.begin());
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

    ene_tpl.graph.clear_bindings();
    ene_tpl.graph.bind_begin();
    auto bind_if = [&](const std::string& name, const auto& tensor) {
        if (ene_tpl.active_slots.count(name)) ene_tpl.graph.bind_add(name, tensor);
    };
    bind_if("T4", T4);
    for (int p = 0; p < 4; ++p) bind_if("K_iabe_" + std::to_string(p), intermediates.K_iabe[p]);
    for (int p = 0; p < 16; ++p) bind_if("K_iajm_" + std::to_string(p), intermediates.K_iajm[p]);
    for (int p = 0; p < 10; ++p) {
        const std::string s = std::to_string(p);
        bind_if("K_iajb_" + s, intermediates.K_iajb[p]);
        bind_if("U_iajb_" + s, intermediates.U_iajb[p]);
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
        if (weak_quadruplets_[ijkl]) continue;
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        quadruplets_by_color[(i + j + k + l) % naocc].push_back(ijkl);
    }

    // Shared streamed residual evaluation for Algorithm 5 (canonical Eqs. (23)-(24), Eq. (62)),
    // reused by both the colored Gauss-Seidel sweep and the unscreened read-only fixed-state
    // convergence verification. Scopes D_ijkl before neighbor projection and streams ONE disk
    // neighbor T4 block + overlap at a time so live peak memory stays bounded by max_u p_u^4.
    struct NeighborMeta {
        int uvwx = -1;
        int nq_old = 0;
        const char* perm_src = nullptr;
        double f_val = 0.0;
        int ord = 0;
    };

    auto eval_quadruplet_residual = [&](int ijkl, const Tensor<double, 4>& T_ijkl,
                                        const RuntimeTensor<double>& e_shift,
                                        Tensor<double, 4>& R_ijkl, DlpnoQuadProj4Graph& proj4_tpl) {
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const int nqno_ijkl = n_qno_[ijkl];

        // Gather PAO union of coupled neighbors and collect lightweight metadata (no T4 buffers).
        std::vector<int> quadruplet_ext_domain;
        std::vector<NeighborMeta> neighbors;
        int ord = 0;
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
                quadruplet_ext_domain = merge_lists(quadruplet_ext_domain, lmoquadruplet_to_paos_[uvwx]);
                neighbors.push_back(NeighborMeta{uvwx, n_qno_[uvwx], quadruples_perm_order(u, v, w, x),
                                                 -F_lmo_(ip, m), ord++});
            }
        }
        std::stable_sort(neighbors.begin(), neighbors.end(), [](const NeighborMeta& a, const NeighborMeta& b) {
            return a.nq_old < b.nq_old;
        });

        Tensor<double, 2> S_ijkl;
        if (!quadruplet_ext_domain.empty()) {
            S_ijkl = tensor_gemm<false, false>(
                subtensor_rows_and_cols(S_pao_, quadruplet_ext_domain, lmoquadruplet_to_paos_[ijkl]),
                X_qno_[ijkl], "S_ijkl");
        }

        // Phase A: Load Gamma and apply diagonal orbital-energy action; scope D_ijkl so it dies
        // before neighbor projection begins.
        const int mask = quad_equality_mask(i, j, k, l);
        if (write_quadruples_intermediates_) R_ijkl = expand_gamma(load_gamma_record(ijkl), nqno_ijkl, mask);
        else R_ijkl = expand_gamma(gamma_ijkl_[ijkl], nqno_ijkl, mask);
        {
            const size_t nq_s = static_cast<size_t>(nqno_ijkl);
            RuntimeTensor<double> D_ijkl("D_ijkl", {nq_s, nq_s, nq_s, nq_s});
            cg::outer_sum(&D_ijkl,
                          std::vector<RuntimeTensor<double> const*>{&e_shift, &e_shift, &e_shift, &e_shift},
                          {1.0, 1.0, 1.0, 1.0});
            cg::direct_product(1.0, T_ijkl, D_ijkl, 1.0, &R_ijkl);
        }

        // Phase B: Stream ONE coupled neighbor at a time through DlpnoQuadProj4Graph.
        if (!neighbors.empty()) {
            Tensor<double, 4> T_proj("T_nb_proj", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (const auto& nb : neighbors) {
                const auto paos_uvwx = index_list(quadruplet_ext_domain, lmoquadruplet_to_paos_[nb.uvwx]);
                auto S_ijkl_uvwx = tensor_gemm<true, false>(
                    subtensor_rows(S_ijkl, paos_uvwx), X_qno_[nb.uvwx], "S_ijkl_uvwx");
                Tensor<double, 4> T_disk;
                if (write_t4_to_disk()) T_disk = load_quadruples_tensor("T4", nb.uvwx);
                const Tensor<double, 4>& T_uvwx =
                    write_t4_to_disk() ? T_disk : T_iajbkcld_[nb.uvwx];

                add_quadruplet_fock(proj4_tpl, T_uvwx, S_ijkl_uvwx, nb.perm_src, nb.f_val, T_proj, R_ijkl);
            }
        }
    };

    const double e_tol = options_.get_double("E_CONVERGENCE");
    const double r_tol = options_.get_double("R_CONVERGENCE");
    // OpenMP workers reset distinct flags concurrently. Packed vector<bool> would share words.
    std::vector<uint8_t> force_unscreened(n_lmo_quadruplets, false);

    while (!(e_converged && r_converged)) {
        if (!write_t4_to_disk()) prime_tensor_liveness_tokens(T_iajbkcld_);
        if (!write_quadruples_intermediates_) {
            prime_tensor_liveness_tokens(Qma_ij_);
            prime_tensor_liveness_tokens(gamma_ijkl_);
        }
        // RMS residual for each LMO quadruplet, used to assess convergence.
        std::vector<double> R_iajbkcld_rms(n_lmo_quadruplets, 0.0);
        int active_count = 0;
        int skipped_count = 0;
        OmpFirstError omp_err;

        const auto time_start = std::chrono::steady_clock::now();

#pragma omp parallel reduction(+ : active_count, skipped_count)
        {
            DlpnoQuadProj4Graph proj4_tpl;
            DlpnoQuadUpdateGraph upd_tpl;

            for (const auto& quadruplets : quadruplets_by_color) {
                // Finish all writes, including PSIO records, before the next color.
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(quadruplets.size()); ++rank) {
                    if (omp_err.has_error()) continue;
                    const int ijkl = quadruplets[rank];
                    if (!force_unscreened[ijkl] &&
                        std::fabs(e_ijkl_[ijkl] - e_ijkl_old[ijkl]) < std::fabs(e_ijkl_old[ijkl] * t_cut_iter)) {
                        ++skipped_count;
                        continue;
                    }
                    ++active_count;
                    force_unscreened[ijkl] = false;

                    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                    const int nqno_ijkl = n_qno_[ijkl];

                    try {
                        Tensor<double, 4> T_ijkl_disk;
                        if (write_t4_to_disk()) T_ijkl_disk = load_quadruples_tensor("T4", ijkl);
                        auto& T_ijkl = write_t4_to_disk() ? T_ijkl_disk : T_iajbkcld_[ijkl];

                        const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l);
                        const double f_occ_quarter = 0.25 * f_occ_sum;
                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno_ijkl)});
                        double min_e = std::numeric_limits<double>::infinity();
                        bool finite_e = std::isfinite(f_occ_sum);
                        for (int a = 0; a < nqno_ijkl; ++a) {
                            const double ea = e_qno_[ijkl](a) - f_occ_quarter;
                            finite_e = finite_e && std::isfinite(ea);
                            e_shift(a) = ea;
                            min_e = std::min(min_e, ea);
                        }

                        Tensor<double, 4> R_ijkl;
                        eval_quadruplet_residual(ijkl, T_ijkl, e_shift, R_ijkl, proj4_tpl);

                        // => Phase C: Update T4 Amplitudes via DenominatorFusion (guarded) <= //
                        double r_norm2 = 0.0;
                        if (finite_e && 4.0 * min_e > 1.0e-12) {
                            r_norm2 = upd_tpl.run(R_ijkl, e_shift, T_ijkl);
                        } else {
                            r_norm2 = cg::dot(R_ijkl, R_ijkl);
                            for (int a = 0; a < nqno_ijkl; ++a) {
                                const double da = e_qno_[ijkl](a) - f_occ_sum;
                                for (int b = 0; b < nqno_ijkl; ++b) {
                                    const double dab = da + e_qno_[ijkl](b);
                                    for (int c = 0; c < nqno_ijkl; ++c) {
                                        const double dabc = dab + e_qno_[ijkl](c);
                                        for (int d = 0; d < nqno_ijkl; ++d) {
                                            const double denom = dabc + e_qno_[ijkl](d);
                                            if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                                T_ijkl(a, b, c, d) -= R_ijkl(a, b, c, d) / denom;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!std::isfinite(r_norm2)) {
                            omp_err.record_message("Nonfinite residual encountered in LCCSDT(Q) for quadruplet " +
                                                   std::to_string(ijkl) + " (nqno=" + std::to_string(nqno_ijkl) + ").");
                            continue;
                        }
                        if (write_t4_to_disk()) save_quadruples_tensor(T_ijkl, "T4", ijkl);
                        R_iajbkcld_rms[ijkl] = std::sqrt(r_norm2) / (static_cast<double>(nqno_ijkl) * nqno_ijkl);
                    } catch (const std::exception& e) {
                        omp_err.record("LCCSDT(Q) iteration failed for quadruplet " + std::to_string(ijkl) +
                                           " (nqno=" + std::to_string(nqno_ijkl) + ")",
                                       e);
                    } catch (...) {
                        omp_err.record_unknown("LCCSDT(Q) iteration failed for quadruplet " + std::to_string(ijkl));
                    }
                }
            }
        }
        omp_err.rethrow_if_failed();

        // evaluate convergence
        e_prev = e_curr;
        e_ijkl_old = e_ijkl_;

        // Compute LCCSDT(Q) energy
        timer_on("Compute (Q) Energy");
        e_curr = 0.0;
        OmpFirstError ene_err;
#pragma omp parallel reduction(+ : e_curr)
        {
            QuadEnergyGraphCache energy_cache;
            ScopedQuadEnergyCache scoped_ene_cache(&energy_cache);
#pragma omp for schedule(dynamic, 1)
            for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                if (ene_err.has_error()) continue;
                const int ijkl = sorted_quadruplets_[ijkl_sorted];
                if (weak_quadruplets_[ijkl]) continue;
                try {
                    double e_ijkl = 0.0;
                    if (write_quadruples_intermediates_) {
                        Tensor<double, 4> T_disk;
                        if (write_t4_to_disk()) T_disk = load_quadruples_tensor("T4", ijkl);
                        const auto& T_ijkl = write_t4_to_disk() ? T_disk : T_iajbkcld_[ijkl];
                        auto energy_intermediates = load_quadruplet_energy_intermediates(ijkl);
                        e_ijkl = compute_quadruplet_energy(ijkl, T_ijkl, energy_intermediates);
                    } else {
                        e_ijkl = compute_quadruplet_energy(
                            ijkl, T_iajbkcld_[ijkl], quadruplet_energy_intermediates_[ijkl]);
                    }
                    e_ijkl_[ijkl] = e_ijkl;
                    e_curr += e_ijkl;
                } catch (const std::exception& e) {
                    ene_err.record("LCCSDT(Q) energy evaluation failed for quadruplet " + std::to_string(ijkl), e);
                } catch (...) {
                    ene_err.record_unknown("LCCSDT(Q) energy evaluation failed for quadruplet " + std::to_string(ijkl));
                }
            }
        }
        timer_off("Compute (Q) Energy");
        ene_err.rethrow_if_failed();

        double r_curr =
            R_iajbkcld_rms.empty() ? 0.0 : *std::max_element(R_iajbkcld_rms.begin(), R_iajbkcld_rms.end());
        if (!std::isfinite(e_curr) || !std::isfinite(r_curr)) {
            throw PSIEXCEPTION("Nonfinite energy or residual encountered in LCCSDT(Q) iterations.");
        }

        r_converged = std::fabs(r_curr) < r_tol;
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();

        outfile->Printf("  @LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n", lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, iter_elapsed);

        // On tentative convergence, run an unscreened, read-only fixed-state residual check
        // streaming one target and one neighbor at a time (no writes to T4 or PSIO).
        if (e_converged && r_converged && n_lmo_quadruplets > 0) {
            std::vector<double> R_check_rms(n_lmo_quadruplets, 0.0);
            OmpFirstError check_err;
#pragma omp parallel
            {
                DlpnoQuadProj4Graph proj4_tpl;
#pragma omp for schedule(dynamic, 1)
                for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                    if (check_err.has_error()) continue;
                    const int ijkl = sorted_quadruplets_[ijkl_sorted];
                    if (weak_quadruplets_[ijkl]) continue;
                    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                    const int nqno_ijkl = n_qno_[ijkl];
                    try {
                        Tensor<double, 4> T_ijkl_disk;
                        if (write_t4_to_disk()) T_ijkl_disk = load_quadruples_tensor("T4", ijkl);
                        const Tensor<double, 4>& T_ijkl =
                            write_t4_to_disk() ? T_ijkl_disk : T_iajbkcld_[ijkl];

                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno_ijkl)});
                        const double f_occ_quarter = 0.25 * (F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l));
                        for (int a = 0; a < nqno_ijkl; ++a) e_shift(a) = e_qno_[ijkl](a) - f_occ_quarter;

                        Tensor<double, 4> R_ijkl;
                        eval_quadruplet_residual(ijkl, T_ijkl, e_shift, R_ijkl, proj4_tpl);
                        const double r_norm2 = cg::dot(R_ijkl, R_ijkl);
                        if (!std::isfinite(r_norm2)) {
                            check_err.record_message("Nonfinite unscreened residual in LCCSDT(Q) for quadruplet " +
                                                     std::to_string(ijkl) + ".");
                            continue;
                        }
                        R_check_rms[ijkl] = std::sqrt(r_norm2) / (static_cast<double>(nqno_ijkl) * nqno_ijkl);
                    } catch (const std::exception& e) {
                        check_err.record("LCCSDT(Q) unscreened check failed for quadruplet " + std::to_string(ijkl), e);
                    } catch (...) {
                        check_err.record_unknown("LCCSDT(Q) unscreened check failed for quadruplet " +
                                                 std::to_string(ijkl));
                    }
                }
            }
            check_err.rethrow_if_failed();

            double max_checked_rms = 0.0;
            int worst_ijkl = 0;
            int reactivated = 0;
            for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl) {
                if (weak_quadruplets_[ijkl]) continue;
                if (R_check_rms[ijkl] > max_checked_rms) {
                    max_checked_rms = R_check_rms[ijkl];
                    worst_ijkl = ijkl;
                }
                if (R_check_rms[ijkl] >= r_tol) {
                    ++reactivated;
                    force_unscreened[ijkl] = true;
                    const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                    for (int m = 0; m < naocc; ++m) {
                        for (int p = 3; p >= 0; --p) {
                            std::array<int, 4> occ = {i, j, k, l};
                            const int ip = occ[p];
                            if (ip == m || std::fabs(F_lmo_(ip, m)) < f_cut) continue;
                            occ[p] = m;
                            const int uvwx = domain_index(i_j_k_l_to_ijkl_,
                                                          quadruplet_key(occ[0], occ[1], occ[2], occ[3], naocc));
                            if (uvwx != -1) force_unscreened[uvwx] = true;
                        }
                    }
                }
            }
            if (reactivated > 0) {
                r_curr = max_checked_rms;
                r_converged = false;
                outfile->Printf(
                    "    Unscreened residual check: active=%d skipped=%d reactivated=%d max_R=%.3e (quadruplet %d) -> resuming\n",
                    active_count, skipped_count, reactivated, max_checked_rms, worst_ijkl);
            } else {
                outfile->Printf(
                    "    Unscreened residual check passed: active=%d skipped=%d reactivated=0 max_R=%.3e (quadruplet %d)\n",
                    active_count, skipped_count, max_checked_rms, worst_ijkl);
            }
        }

        if (!(e_converged && r_converged) && iteration >= max_iteration) {
            throw ConvergenceError<int>("DLPNO-CCSDT(Q)", max_iteration, r_converged ? e_tol : r_tol,
                                        r_converged ? std::abs(e_curr - e_prev) : r_curr,
                                        __FILE__, __LINE__);
        }
        iteration++;
    }

    timer_off("LCCSDT(Q) Iterations");

    return e_curr;
}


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
                cg::scale(2.0, &L);
                if (i_j_to_ij_strong_[i][j] < 0) continue;
                if (lambda_iajb_large_[ij].size() == 0) continue;
                auto delta = lambda_iajb_large_[ij];
                cg::axpy(-2.0, Tt_iajb_large_[ij], &delta);
                auto lifted = tensor_project(U_ij_[ij], delta, false, "schur_l2_lift");
                cg::axpy(1.0, lifted, &L);
            }
        }
    }

    if (lambda_requested_) {
        // Recover the column-symmetric dual before spin desummation for (Q)_L.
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
            // Frozen triples have no Lambda3 unknown. Use their unrelaxed bra.
            if (weak_triplets_[ijk]) continue;
            Tensor<double, 3> dual("Lambda3", n, n, n);
            RHFSpinSpace<3>::transform<true>(dual, lambda_iajbkc_[ijk].data(), i == j ? 0 : j == k ? 1 : -1);
            L3 = triples_spin_desummation(dual);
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

    // Standalone CCSDT(Q) releases the CCSD/CCSDT residual intermediates before this stage.
    // Count only the pair/triplet amplitudes and orbital transforms still needed to build
    // QNOs, Gamma, and the energy. CCSDTQ, in contrast, must retain the complete lower-rank
    // state for its subsequent coupled T1/T2/T3/T4 iterations.
    retained_lower_rank_memory_ = 0;
    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        retained_lower_rank_memory_ = ccsdt_resident_memory_doubles_;
    } else {
        retained_lower_rank_memory_ = checked_add_size(df_memory() + qab_memory_, retained_pair_memory());
        for (size_t ijk = 0; ijk < ijk_to_i_j_k_.size(); ++ijk) {
            const size_t npao = lmotriplet_to_paos_[ijk].size();
            const size_t ntno = static_cast<size_t>(n_tno_[ijk]);
            const size_t ntno3 = checked_mul_size(ntno, checked_mul_size(ntno, ntno));
            const size_t trip_words = checked_add_size(
                checked_add_size(checked_mul_size(npao, ntno), ntno),
                checked_mul_size(1 + (lambda_requested_ ? 1 : 0), ntno3));
            retained_lower_rank_memory_ = checked_add_size(retained_lower_rank_memory_, trip_words);
        }
    }

    const double t_cut_qno = options_.get_double("T_CUT_QNO");
    frozen_t4_energy_ = 0.0;
    de_lccsdt_q_screened_ = 0.0;
    quadruples_sparsity();
    const bool full_quadruples_follow = algorithm_ == DLPNOMethod::CCSDTQ;
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    const double e_scf = reference_energy_;
    const double lower_rank_corr = variables_.at("CCSDT CORRELATION ENERGY");
    double q0_energy = 0.0;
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
        outfile->Printf("     T_CUT_DO  set to %6.3e \n", T_CUT_DO_);
        outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", T_CUT_MKN_);

        const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
        qno_cutoff_.assign(n_lmo_quadruplets, t_cut_qno_full);
        qno_transform(t_cut_qno_full, false);
        estimate_memory();

        ScopedPsioFile quads_psio;
        if (write_quadruples_intermediates_) {
            quads_psio.open(psio_, PSIF_DLPNO_QUADS, PSIO_OPEN_NEW, false);
        }

        const double E_Q0_iter = compute_gamma_ijkl(true);
        q0_energy = E_Q0_iter;
        const double E_Q = lccsdt_q_iterations();
        e_lccsdt_q_ = E_Q;

        if (write_quadruples_intermediates_) quads_psio.close(false);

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
        outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", T_CUT_DO_);
        outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", T_CUT_MKN_);

        qno_transform(t_cut_qno);
        double E_Q0 = compute_gamma_ijkl(false);
        q0_energy = E_Q0;
        e_lccsdt_q_ = E_Q0;
        e_ccsdt_q_corr = E_Q0 + de_lccsdt_q_screened_ + lower_rank_corr;
        e_ccsdt_q_total = e_scf + e_ccsdt_q_corr;

        const bool iterate = !q0_only && has_active_quadruplets();
        if (!iterate)
            outfile->Printf("\n\n  @Total DLPNO-CCSDT(Q0)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
        e_total = e_ccsdt_q_total;

        if (iterate) {
            // Step 3: iterative non-semicanonical (Q), Algorithm 5 and Eq. (62).
            outfile->Printf("\n\n  ==> Computing Full Iterative (Q) <==\n\n");

            const double t_cut_qno_leading = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Leading);
            const double t_cut_qno_tail = iterative_no_cutoff("T_CUT_QNO", EnergyClass::Tail);
            outfile->Printf("     T_CUT_QNO set to %6.3e for leading quadruplets \n", t_cut_qno_leading);
            outfile->Printf("     T_CUT_QNO set to %6.3e for tail quadruplets   \n\n", t_cut_qno_tail);

            // Sort quadruplets into "strong" and "weak" quadruplets
            sort_quadruplets();
            qno_transform(t_cut_qno, true);
            estimate_memory();

            ScopedPsioFile quads_psio;
            if (write_quadruples_intermediates_) {
                quads_psio.open(psio_, PSIF_DLPNO_QUADS, PSIO_OPEN_NEW, false);
            }

            double E_Q0_iteration_domains = compute_gamma_ijkl(true);
            double E_Q = lccsdt_q_iterations();
            double dE_Q = E_Q - E_Q0_iteration_domains;
            e_lccsdt_q_ = E_Q0 + dE_Q;

            if (write_quadruples_intermediates_) {
                quads_psio.close(false);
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

    set_quadruples_energies(q0_energy, de_lccsdt_q_screened_, e_ccsdt_q_corr, e_ccsdt_q_total);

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
        t1_diagnostic += cg::dot(T_ia_[i], T_ia_[i]);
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
    const double lower_rank_correlation = variables_.at("CCSDT CORRELATION ENERGY");
    const double quadruples_correlation = e_lccsdt_q_ + de_lccsdt_q_screened_;
    const double total_correlation = lower_rank_correlation + quadruples_correlation;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdt_q_minus_ccsdt = total_energy - variables_.at("CCSDT TOTAL ENERGY");

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDT%s Correlation Energy: %16.12f \n", suffix.c_str(), total_correlation);
    outfile->Printf("    LCCSDT Correlation Energy:             %16.12f \n", e_lccsdt_);
    outfile->Printf("    %-38s %16.12f \n", quadruples_label.c_str(), e_lccsdt_q_);
    outfile->Printf("    Screened Quadruplets Contribution:     %16.12f \n", de_lccsdt_q_screened_);
    outfile->Printf("    Applied screened triplets:            %16.12f \n", screened_cc_contribution(de_lccsd_t_screened_, frozen_t3_energy_));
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
      extrapolate_t4_(diis_max_rank_ >= 4 && options.get_bool("EXTRAPOLATE_T4")),
      quadruples_damping_ratio_(ccsdtq_damping_) {}
DLPNOCCSDTQ::~DLPNOCCSDTQ() {}

void DLPNOCCSDTQ::print_header() {
    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                   DLPNO-CCSDTQ                \n");
    outfile->Printf("                   by Andy Jiang               \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  Reference: J. Chem. Theory Comput. 22, 2825--2845 (2026)\n");
    outfile->Printf("             DOI: 10.1021/acs.jctc.5c01910\n\n");
    print_pno_convergence();
    outfile->Printf("  Full-quadruples orbital thresholds:\n");
    outfile->Printf("    T_CUT_QNO_FULL              = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    T_CUT_QNO_LEADING           = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    T_CUT_QNO_TAIL              = %6.3e \n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    MIN_QNOS                    = %6d   \n", options_.get_int("MIN_QNOS"));
    outfile->Printf("    T_CUT_XPNO                  = %6.3e \n", options_.get_double("T_CUT_XPNO"));
    outfile->Printf("    T_CUT_TRACE_XPNO            = %6.3e \n", options_.get_double("T_CUT_TRACE_XPNO"));
    outfile->Printf("    MIN_XPNOS                   = %6d   \n", options_.get_int("MIN_XPNOS"));
    outfile->Printf("\n  Quadruplet domains and local density fitting:\n");
    outfile->Printf("    T_CUT_DO              = %6.3e \n", T_CUT_DO_);
    outfile->Printf("    T_CUT_MKN             = %6.3e \n", T_CUT_MKN_);
    outfile->Printf("\n  Iterative solver settings:\n");
    outfile->Printf("    E_CONVERGENCE               = %6.3e \n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE               = %6.3e \n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER               = %6d   \n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    DIIS_MAX_VECS               = %6d   \n", options_.get_int("DIIS_MAX_VECS"));
    outfile->Printf("    DLPNO_CCSDTQ_MICROITERATIONS = %6d   \n", ccsdtq_microiterations_);
    outfile->Printf("    DLPNO_CCSDTQ_DAMPING     = %6.3e \n", quadruples_damping_ratio_);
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
    const auto density_words = plan_densities(4, lmoquadruplet_to_ribfs_, lmoquadruplet_to_lmos_);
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

    size_t doubles_diis_words = 0;
    size_t singles_words = 0;
    size_t projected_pair_singles_memory = 0;
    size_t doubles_words = 0;
    size_t triples_words = 0, triples_diis_words = 0;
    for (size_t i = 0; i < naocc; ++i) {
        const int ii = i_j_to_ij_[i][i];
        singles_words += static_cast<size_t>(n_pno_[ii]);
    }
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        const size_t npno = n_pno_[ij];
        doubles_words += npno * npno;
        if (i_j_to_ij_weak_[i][j] == -1) doubles_diis_words += npno * npno;
        projected_pair_singles_memory += lmopair_to_lmos_[ij].size() * npno;
    }
    for (size_t ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        const size_t ntno = n_tno_[ijk];
        triples_words += ntno * ntno * ntno;
        if (diis_max_rank_ >= 3 && !weak_triplets_[ijk]) triples_diis_words += RHFSpinSpace<3>::size(ntno);
    }

    size_t qno_basis_memory = 0;
    size_t quadruples_amplitude_memory = 0;
    size_t xpno_basis_memory = 0;
    size_t always_in_core_df_memory = 0;
    size_t disk_eligible_df_memory = 0;
    size_t projected_quadruplet_singles_memory = 0;
    size_t quadruples_residual_memory = 0;
    std::vector<size_t> xpno_ws(n_lmo_pairs);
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

    // XPNO transforms are computed once and copied to the reverse orientation. The
    // kl-batched ladder pass (Eqs. (83)--(85)) has six pair orientations
    // per target, including repeated spatial indices.
    std::vector<size_t> xpno_targets(n_lmo_pairs);
    for (size_t q = 0; q < n_lmo_quadruplets; ++q) {
        if (weak_quadruplets_[q]) continue;
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[q];
        const std::array<int, 4> occ{i, j, k, l};
        for (int u = 0; u < 4; ++u)
            for (int v = u + 1; v < 4; ++v) {
                const int kl = i_j_to_ij_[std::min(occ[u], occ[v])][std::max(occ[u], occ[v])];
                if (kl >= 0) ++xpno_targets[kl];
            }
    }
    for (size_t kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto& [k, l] = ij_to_i_j_[kl];
        const size_t npno = n_pno_[kl];
        const size_t nlmo = lmopair_to_lmos_[kl].size();
        const size_t naux = lmopair_to_ribfs_[kl].size();
        const size_t npno2 = npno * npno;
        const size_t npno4 = npno2 * npno2;

        if (i_j_to_ij_weak_[k][l] != -1) continue;
        delta_l_memory += nlmo * nlmo * npno2;
        delta_m_memory += npno4;
        const size_t pair_df_words = naux * nlmo * npno;
        // Packed DF tensor, strided Qf operand and one shared (me|nf) slice.
        const size_t delta_lm_workspace = checked_add_size(
            pair_df_words + naux * npno + nlmo * npno2, delta_lm_workspace_words(nlmo, npno, max_nqno));
        delta_lm_workspace_per_thread =
            std::max(delta_lm_workspace_per_thread, delta_lm_workspace);

        if (k > l || n_xpno_[kl] == 0) continue;
        const size_t npao_ext = lmopair_to_paos_ext_[kl].size();
        const size_t nxpno = n_xpno_[kl];
        xpno_basis_memory += (k == l ? 1 : 2) * (npao_ext * nxpno + nxpno);

        // Conservative peak for matrices simultaneously scoped in xpno_transform().
        const size_t xpno_transform_workspace =
            10 * npao_ext * npao_ext + 4 * npao_ext * max_nqno + 4 * max_nqno * max_nqno;
        xpno_transform_workspace_per_thread =
            std::max(xpno_transform_workspace_per_thread, xpno_transform_workspace);

        const size_t nxpno2 = nxpno * nxpno;
        const size_t nxpno4 = nxpno2 * nxpno2;
        const size_t tile = std::min(xpno_targets[kl], xpno_tile_size(nxpno, memory_, nthreads));
        const size_t projection = std::max(quad_projection_workspace(nxpno, max_nqno),
                                           quad_projection_workspace(max_nqno, nxpno));
        const size_t pair_bank_words = checked_add_size(checked_mul_size(tile + 2, nxpno4),
            checked_add_size(projection, 2 * max_nqno * max_nqno * max_nqno * max_nqno));
        if (tile) xpno_ws[kl] = checked_add_size(pair_bank_words, checked_add_size(
            RHFSpinSpace<4>::size(max_nqno), checked_mul_size(xpno_targets[kl], nxpno * max_nqno)));
    }

    // One worker owns each canonical pair. Sum the heaviest simultaneous tiles.
    std::sort(xpno_ws.rbegin(), xpno_ws.rend());
    xpno_ws.resize(nthreads, 0);
    for (size_t w = 1; w < nthreads; ++w) xpno_ws[w] = checked_add_size(xpno_ws[w], xpno_ws[w - 1]);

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
        const size_t rank = std::max(max_nqno, ntno);
        const size_t dense = reuse_t4_projection(max_nqno, ntno, 3)
                                 ? ntno * ntno3 + quad_projection_workspace(max_nqno, ntno) : 0;
        const size_t cross_domain_t4 = max_nqno * ntno + 2 * max_nqno * max_nqno * max_nqno * max_nqno +
                                       std::max(dense + ntno3, 6 * rank * rank * rank);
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
        if (!weak_quadruplets_[ijkl]) {
            quadruples_residual_memory += RHFSpinSpace<4>::size(nqno);
            projected_quadruplet_singles_memory += nlmo * nqno;
        }
        always_in_core_df_memory += 4 * naux * nqno;
        if (!weak_quadruplets_[ijkl] || options_.get_bool("DLPNO_NAF")) {
            always_in_core_df_memory += 4 * naux * nlmo;
            disk_eligible_df_memory += naux * nlmo * nqno + naux * nqno2;
        }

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
            4 * nlmo2 * nqno3 + std::max(4 * nlmo2 * nqno3, (4 * nlmo + 1) * nqno4 +
                                               quad_projection_workspace(max_nqno, nqno));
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
        2 * singles_words + 3 * doubles_words + triples_words;  // R2, Rn and frozen Eq. (93)
    const size_t thread_accumulation_buffers = nthreads * (singles_words + doubles_words);
    // X_pno and e_pno already belong to the inherited CCSD baseline.
    const size_t inherited_supplemental_memory = singles_words + projected_pair_singles_memory;
    const size_t lower_rank_diis_words = singles_words + doubles_diis_words;
    const char* title = "DLPNO-CCSDTQ Memory Requirements";
    size_t in_core_disk_eligible_df_memory = disk_qno_integrals_ ? 0 : disk_eligible_df_memory;
    r3_threads_ = static_cast<int>(nthreads);
    xpno_threads_ = static_cast<int>(nthreads);
    size_t required_memory;
    const int diis_max_vecs = options_.get_int("DIIS_MAX_VECS");
    while (true) {
        const size_t iteration_vector_words = lower_rank_diis_words + triples_diis_words +
            (extrapolate_t4_ ? quadruples_residual_memory : 0);
        const size_t common_resident =
            density_words + ccsdt_resident_memory_doubles_ + inherited_supplemental_memory +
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
            quadruples_residual_memory + thread_accumulation_buffers +
            singles_words + (dynamic_damping_ ? singles_words : 0);
        const size_t effective_integral_workspace =
            disk_qno_integrals_ ? disk_integral_workspace_per_thread
                                : integral_workspace_per_thread;
        const size_t integral_peak =
            common_resident + nthreads * effective_integral_workspace;
        const size_t spin_peak = iteration_resident + nthreads * spin_workspace_per_thread;
        const size_t xpno_ladder_peak = checked_add_size(iteration_resident, xpno_ws[xpno_threads_ - 1]);
        const size_t r4_body_peak =
            iteration_resident + delta_l_memory + delta_m_memory +
            nthreads * std::max(delta_lm_workspace_per_thread, quadruples_workspace_per_thread);
        const size_t r4_peak = std::max(r4_body_peak, xpno_ladder_peak);
        const size_t r3_peak =
            iteration_resident +
            std::max(ccsdt_iteration_workspace_doubles_, r3_threads_ * triples_t4_workspace_per_thread);
        const size_t r2_peak =
            iteration_resident +
            std::max(ccsd_iteration_workspace_doubles_, nthreads * doubles_t4_workspace_per_thread);
        // In-core DIIS owns k copies of T and R throughout the next residual build.
        // On disk the caller packs one pair and PyDIIS reads two chunks for each dot.
        const size_t residual_peak = std::max({spin_peak, r4_peak, r3_peak, r2_peak});
        const size_t history = diis_memory_words(iteration_vector_words, diis_max_vecs);
        const size_t core_peak = checked_add_size(residual_peak, history);
        in_core_diis_ = diis_max_vecs < 2 || core_peak <= 0.85 * memory_ / sizeof(double);
        const size_t packing = in_core_diis_ ? 0 : diis_memory_words(iteration_vector_words, diis_max_vecs, true);
        const size_t diis_peak = checked_add_size(iteration_resident, in_core_diis_ ? history : packing);
        const size_t iteration_peak = in_core_diis_ ? core_peak : std::max(residual_peak, diis_peak);
        outfile->Printf("\n  ==> %s <==\n\n", title);
        print_memory_line("Retained DLPNO-CCSDT state", ccsdt_resident_memory_doubles_);
        print_memory_line("Inherited T1 and projected singles", inherited_supplemental_memory);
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
                          xpno_ws[xpno_threads_ - 1]);
        print_memory_line("Frozen T4-to-R2 contribution", doubles_words);
        print_memory_line("Pair-domain delta-L/delta-M intermediates", delta_l_memory + delta_m_memory);
        print_memory_line("XPNO-build workspace per thread (" + std::to_string(nthreads) + ")",
                          xpno_transform_workspace_per_thread);
        print_memory_line("Integral workspace per thread (" + std::to_string(nthreads) + ")",
                          disk_qno_integrals_ ? disk_integral_workspace_per_thread
                                              : integral_workspace_per_thread);
        print_memory_line("A--M/R4 workspace per thread (" + std::to_string(nthreads) + ")",
                          std::max(delta_lm_workspace_per_thread, quadruples_workspace_per_thread));
        print_memory_line("T4-to-R3 workspace per thread (" + std::to_string(r3_threads_) + ")",
                          triples_t4_workspace_per_thread);
        print_memory_line("T4-to-R2 workspace per thread (" + std::to_string(nthreads) + ")",
                          doubles_t4_workspace_per_thread);
        print_memory_line("Spin transform workspace per thread (" + std::to_string(nthreads) + ")",
                          spin_workspace_per_thread);
        const size_t resident_history = in_core_diis_ ? history : 0;
        print_memory_line("Resident T/R DIIS history", resident_history);
        print_memory_line("Disk DIIS packing and dot products", packing);
        print_memory_line("Estimated common resident memory", common_resident);
        print_memory_line("Estimated XPNO-construction peak", xpno_peak);
        print_memory_line("Estimated integral-build peak", integral_peak);
        print_memory_line("Estimated iteration-resident memory", iteration_resident);
        print_memory_line("Estimated spin-transform peak", spin_peak + resident_history);
        print_memory_line("Estimated R4-construction peak", r4_peak + resident_history);
        print_memory_line("Estimated R3-construction peak", r3_peak + resident_history);
        print_memory_line("Estimated R2-construction peak", r2_peak + resident_history);
        print_memory_line("Estimated DIIS peak", diis_peak);
        required_memory = std::max({xpno_peak, integral_peak, iteration_peak});
        print_memory_line("Estimated DLPNO-CCSDTQ peak", required_memory);
        outfile->Printf("    %-52s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);
        if (!toggle_memory_ || required_memory <= 0.9 * memory_ / sizeof(double)) break;
        const double budget = 0.9 * memory_ / sizeof(double);
        if (r3_threads_ > 1 && iteration_resident + double(r3_threads_) * triples_t4_workspace_per_thread > budget) {
            do {
                --r3_threads_;
            } while (r3_threads_ > 1 && iteration_resident + double(r3_threads_) * triples_t4_workspace_per_thread > budget);
            outfile->Printf("    Capping T4-to-R3 concurrency to %d threads...\n", r3_threads_);
        } else if (!disk_qno_integrals_) {
            outfile->Printf("  Total required memory is more than 90%% of available memory.\n");
            outfile->Printf(
                "    Switching (Q_{ijkl}|m_{ijkl} a_{ijkl}) and "
                "(Q_{ijkl}|a_{ijkl} b_{ijkl}) to disk...\n");
            disk_qno_integrals_ = true;
            in_core_disk_eligible_df_memory = 0;
        } else if (xpno_threads_ > 1 && xpno_ladder_peak > budget) {
            do {
                --xpno_threads_;
            } while (xpno_threads_ > 1 && iteration_resident + double(xpno_ws[xpno_threads_ - 1]) > budget);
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

    if (required_memory > 0.9 * memory_ / sizeof(double)) {
        outfile->Printf(
            "  Total required memory remains more than 90%% of available memory after all safe toggles.\n");
        throw PSIEXCEPTION("Too little memory given for the DLPNO-CCSDTQ algorithm.");
    }

    if (disk_qno_integrals_) {
        outfile->Printf("    Writing the largest QNO-basis DF integrals to disk.\n");
    } else {
        outfile->Printf("    Keeping all QNO-basis DF integrals in core.\n");
    }
    if (in_core_diis_) {
        outfile->Printf("    Keeping CCSDTQ DIIS history in core.\n");
    } else {
        outfile->Printf("    Writing CCSDTQ DIIS history to disk.\n");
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

    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_lmo_quads = static_cast<int>(ijkl_to_i_j_k_l_.size());
    const int min_xpnos = options_.get_int("MIN_XPNOS");
    const double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    // Pair densities D_ij (Jiang 2026 Eq. (82)) and surviving-quadruplet T4 Frobenius norms
    // used to weight each quadruplet's contribution to its constituent pairs' XPNO densities.
    std::vector<Tensor<double, 2>> D_ij_list(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_weak_[i][j] != -1) continue;
        D_ij_list[ij] = tno_pair_density(ij);
    }

    std::vector<double> quad_weight(n_lmo_quads, 1.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < n_lmo_quads; ++q) {
        if (weak_quadruplets_[q]) continue;
        const double norm_sq = cg::dot(T_iajbkcld_[q], T_iajbkcld_[q]);
        quad_weight[q] = (norm_sq > 0.0) ? std::sqrt(norm_sq) : 0.0;
    }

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

        const auto& active_mn_quads = active_mnkl_[kl];
        if (active_mn_quads.empty()) continue;
        pair_active[kl] = 1;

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
            cg::axpy(weight / (6.0 * total_w), D_pq, &D_kl_sum);
        }

        Tensor<double, 1> occ_kl;
        Tensor<double, 2> U_kl = tensor_syev_descending(D_kl_sum, occ_kl);

        double occ_total = 0.0;
        for (size_t a = 0; a < nvir_kl_ext; ++a) occ_total += std::max(0.0, occ_kl(a));

        const size_t minimum_xpnos = std::min(nvir_kl_ext, static_cast<size_t>(min_xpnos));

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
                const double eff_tol = xpno_tolerance * over * over * over;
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

    active_mnkl_.clear();
    timer_off("XPNO transform");
}

void DLPNOCCSDTQ::compute_integrals() {
    build_density_sources();

    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Four-center quantities
    q_io_list_.resize(n_lmo_quadruplets);
    q_iv_list_.resize(n_lmo_quadruplets);
    q_ov_ijkl_.resize(n_lmo_quadruplets);
    q_vv_ijkl_.resize(n_lmo_quadruplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        if (!quadruplet_source(ijkl)) continue;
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
        if (weak_quadruplets_[ijkl] && !options_.get_bool("DLPNO_NAF")) {
            frozen_quadruplet_integrals(ijkl_occ, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_paos_[ijkl],
                                        X_qno_[ijkl], q_iv_list_[ijkl]);
            continue;
        }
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
            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            for (int p = 0; p < 4; ++p) {
                const int i = lmo_dense[ijkl_occ[p]];
                gather_df_row(q_io_raw[p], q_ijkl, qij_[q], i, lmoquadruplet_to_lmos_[ijkl], lmo_dense);
                gather_df_row(q_iv_pao[p], q_ijkl, qia_[q], i, lmoquadruplet_to_paos_[ijkl], pao_dense);
            }
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmoquadruplet_to_lmos_[ijkl][m_ijkl]];
                gather_df_row(q_ov_tmp, m_ijkl, qia_[q], m_dense, lmoquadruplet_to_paos_[ijkl], riatom_to_paos_ext_dense_[centerq]);
            }
            auto q_ov_slice = q_ov_raw(q_ijkl, All, All);
            cg::gemm<false, false>(1.0, q_ov_tmp, X_qno_[ijkl], 0.0, &q_ov_slice);

            gather_df_uv(q_vv_tmp, qab_[q], riatom_to_pao_pairs_dense_[centerq], riatom_to_paos_ext_dense_[centerq],
                         lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[ijkl]);
            auto q_vv_slice = q_vv_raw(q_ijkl, All, All);
            cg::gemm<false, false>(1.0, q_vv_tmp, X_qno_[ijkl], 0.0, &q_vv_half);
            cg::gemm<true, false>(1.0, X_qno_[ijkl], q_vv_half, 0.0, &q_vv_slice);
        } // end q_ijkl

        // Multiply by (P|Q)^{-1/2} (or opt-in Cholesky L^{-1}) + optional NAF compression.
        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, lmoquadruplet_to_ribfs_[ijkl], lmoquadruplet_to_ribfs_[ijkl]);
        auto* df = tuple_density_block(4, ijkl);
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inverse_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            if (df && df->metric) df->metric->factor = metric_inverse_sqrt;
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
                cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_ov_raw_2d, 0.0, &q_ov_2d);
                const TensorView<double, 2> q_vv_raw_2d(
                    q_vv_raw.data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nqno_ijkl) * nqno_ijkl});
                TensorView<double, 2> q_vv_2d(
                    q_vv_ijkl_[ijkl].data(), Dim<2>{static_cast<size_t>(naux_ijkl), static_cast<size_t>(nqno_ijkl) * nqno_ijkl});
                cg::gemm<false, false>(1.0, metric_inverse_sqrt, q_vv_raw_2d, 0.0, &q_vv_2d);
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
            if (df && df->metric) *df->metric = fac;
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
            Tensor<double, 2> retained;
            (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf, df ? &retained : nullptr);
            if (df) df->naf = std::move(retained);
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

void DLPNOCCSDTQ::quadruples_spin_project_inplace(Tensor<double, 4>& X) {
    // Project X onto the spin-adapted quadruples subspace via Matthews & Stanton
    // JCP 142, 064108 (2015), Eq. (28) and Jiang et al. (2026), Eqs. (30)-(31),
    // copying back in-place so DIIS-bound tensor storage remains invariant.
    const auto X_proj = quadruples_spin_desummation(quadruples_spin_summation(X));
    cg::axpby(1.0, X_proj, 0.0, &X);
}

// Keep short iterations compact. Long phases report progress even at default PRINT.
void report_ccsdtq_phase(const char* phase, std::chrono::steady_clock::time_point& start, int print) {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - start).count();
    if (print > 1 || (print > 0 && seconds >= 60.0))
        outfile->Printf("    CCSDTQ  %-26s %10.2f s\n", phase, seconds);
    start = now;
}

void DLPNOCCSDTQ::add_t4_to_doubles_residual(std::vector<Tensor<double, 2>>& R_iajb,
                                             std::vector<std::vector<Tensor<double, 2>>>& R_iajb_buffer) {
    
    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_pairs = ij_to_i_j_.size();
    const size_t n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();

    // Clean buffers
#pragma omp parallel for
    for (int thread = 0; thread < nthread_; ++thread) {
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            R_iajb_buffer[thread][ij].zero();
        } // end ij
    } // end thread

    // Exact 12-term expansion of beta(alpha(T))(a,b,c,d) (Jiang et al. 2026, Eqs. (30)-(31)):
    // contracting directly along unordered axis pairs of unpermuted T_iajbkcld_[ijkl] avoids
    // all per-orbit 4D transposes and 4D alpha/beta temporary allocations.
    struct BetaTerm {
        double weight;
        const char* perm;
    };
    constexpr std::array<BetaTerm, 12> kBetaTerms = {{
        { 4.0, "abcd"}, {-2.0, "bacd"}, {-2.0, "cbad"}, {-2.0, "dbca"},
        {-2.0, "acbd"}, { 1.0, "cabd"}, { 1.0, "bcad"}, { 1.0, "dcba"},
        {-2.0, "adcb"}, { 1.0, "dacb"}, { 1.0, "cdab"}, { 1.0, "bdca"}
    }};
    constexpr std::array<std::array<int, 4>, 4> kAxisPairId = {{
        {-1, 0, 1, 2}, {0, -1, 3, 4}, {1, 3, -1, 5}, {2, 4, 5, -1}
    }};
    constexpr std::array<const char*, 6> kPairContractSpecs = {
        "cd <- abcd ; ab", "bd <- abcd ; ac", "bc <- abcd ; ad",
        "ad <- abcd ; bc", "ac <- abcd ; bd", "ab <- abcd ; cd"};

    // Loop over unique quadruplets
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        const int ijkl = sorted_quadruplets_[ijkl_sorted];
        if (!quadruplet_source(ijkl)) continue;
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 4> ijkl_list = {i, j, k, l};

        // number of quadruplet natural orbitals in quadruplet domain
        const int nqno_ijkl = n_qno_[ijkl];

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Build ONE local extended PAO half-transform S_ijkl_ext covering the <= 6 pairs (k, l)
        // of this quadruplet (strictly O(1) per quadruplet, preserving linear scaling).
        std::vector<int> ext_paos = lmoquadruplet_to_paos_[ijkl];
        for (int p = 0; p < 4; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                const int pq = i_j_to_ij_[ijkl_list[p]][ijkl_list[q]];
                ext_paos = merge_lists(ext_paos, lmopair_to_paos_[pq]);
            }
        }
        auto S_ijkl_ext = tensor_gemm<true, false>(
            X_qno_[ijkl], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], ext_paos), "S_ijkl_ext");

        std::unordered_set<size_t> computed_perms;
        Tensor<double, 2> K_iajb_T("K_iajb_T", nqno_ijkl, nqno_ijkl);
        Tensor<double, 2> R_qno("R_qno", nqno_ijkl, nqno_ijkl);
        Tensor<double, 2> R_qno_tr("R_qno_tr", nqno_ijkl, nqno_ijkl);
        std::array<Tensor<double, 2>, 6> M_dir, M_tr;
        for (int pid = 0; pid < 6; ++pid) {
            M_dir[pid] = Tensor<double, 2>("M_dir", nqno_ijkl, nqno_ijkl);
            M_tr[pid] = Tensor<double, 2>("M_tr", nqno_ijkl, nqno_ijkl);
        }

        // Loop over all possible quadruplet permutations
        for (const auto& [i_idx, j_idx, k_idx, l_idx] : quadruple_permutations_) {
            const int oi = ijkl_list[i_idx], oj = ijkl_list[j_idx], ok = ijkl_list[k_idx], ol = ijkl_list[l_idx];
            const size_t ijkl_idx = quadruplet_key(oi, oj, ok, ol, naocc);
            const int kl = i_j_to_ij_[ok][ol];
            if (i_j_to_ij_strong_[ok][ol] == -1) continue;

            if (!computed_perms.count(ijkl_idx)) {
                std::unordered_set<size_t> orbit_keys = {
                    quadruplet_key(oi, oj, ok, ol, naocc),
                    quadruplet_key(oj, oi, ok, ol, naocc),
                    quadruplet_key(oi, oj, ol, ok, naocc),
                    quadruplet_key(oj, oi, ol, ok, naocc)};
                for (const size_t orbit_key : orbit_keys) {
                    computed_perms.emplace(orbit_key);
                }

                // T4 contribution to R_kl^{cd}: canonical Eq. (33), local
                // main-text Eq. (93), and SI Eq. (S16).
                const auto& kl_paos = lmopair_to_paos_[kl];
                Tensor<double, 2> S_ijkl_kl =
                    (kl_paos.size() == ext_paos.size())
                        ? tensor_gemm<false, false>(S_ijkl_ext, X_pno_[kl], "S_ijkl_kl")
                        : tensor_gemm<false, false>(subtensor_cols(S_ijkl_ext, index_list(ext_paos, kl_paos)),
                                                    X_pno_[kl], "S_ijkl_kl");

                const char* t4_src = quadruples_perm_order(oi, oj, ok, ol);
                const std::array<int, 4> ord = {t4_src[0] - 'a', t4_src[1] - 'a', t4_src[2] - 'a', t4_src[3] - 'a'};
                auto K_iajb = tensor_gemm<true, false>(q_iv_list_[ijkl][i_idx], q_iv_list_[ijkl][j_idx], "K_iajb");
                cg::permute("ba <- ab", 0.0, &K_iajb_T, 1.0, K_iajb);

                const double scale = 0.25 * static_cast<double>(orbit_keys.size());
                std::array<bool, 6> has_dir{}, has_tr{};
                for (const auto& bt : kBetaTerms) {
                    char ts[4];
                    for (int r = 0; r < 4; ++r) ts[r] = bt.perm[ord[r]];
                    int pa = 0, pb = 0, pc = 0, pd = 0;
                    for (int r = 0; r < 4; ++r) {
                        if (ts[r] == 'a') pa = r;
                        else if (ts[r] == 'b') pb = r;
                        else if (ts[r] == 'c') pc = r;
                        else pd = r;
                    }
                    const int pid = kAxisPairId[pa][pb];
                    const auto& K_use = (pa < pb) ? K_iajb : K_iajb_T;
                    const double w = scale * bt.weight;
                    if (pc < pd) {
                        if (!has_dir[pid]) {
                            cg::axpby(w, K_use, 0.0, &M_dir[pid]);
                            has_dir[pid] = true;
                        } else {
                            cg::axpy(w, K_use, &M_dir[pid]);
                        }
                    } else {
                        if (!has_tr[pid]) {
                            cg::axpby(w, K_use, 0.0, &M_tr[pid]);
                            has_tr[pid] = true;
                        } else {
                            cg::axpy(w, K_use, &M_tr[pid]);
                        }
                    }
                }

                R_qno.zero();
                R_qno_tr.zero();
                bool any_tr = false;
                for (int pid = 0; pid < 6; ++pid) {
                    if (has_dir[pid]) {
                        cg::einsum(cg::EinsumFormatString(kPairContractSpecs[pid]),
                                   1.0, &R_qno, 1.0, T_iajbkcld_[ijkl], M_dir[pid]);
                    }
                    if (has_tr[pid]) {
                        cg::einsum(cg::EinsumFormatString(kPairContractSpecs[pid]),
                                   1.0, &R_qno_tr, 1.0, T_iajbkcld_[ijkl], M_tr[pid]);
                        any_tr = true;
                    }
                }
                if (any_tr) {
                    cg::permute("cd <- dc", 1.0, &R_qno, 1.0, R_qno_tr);
                }

                auto R_proj = tensor_project(S_ijkl_kl, R_qno, true, "R_proj");
                cg::axpy(1.0, R_proj, &R_iajb_buffer[thread][kl]);
            }
        }
    }

    // Flush buffers
#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        int ji = ij_to_ji_[ij];
        for (int thread = 0; thread < nthread_; ++thread) {
            cg::axpy(1.0, R_iajb_buffer[thread][ij], &R_iajb[ij]);
            cg::permute("ab <- ba", 1.0, &R_iajb[ij], 1.0, R_iajb_buffer[thread][ji]);
        } // end thread
    } // end ij
}

void DLPNOCCSDTQ::add_t4_to_triples_residual(std::vector<Tensor<double, 3>>& R_iajbkc,
                                             const SpinFockNeighbors& weak_fock, bool source_only) {

    const int naocc = i_j_to_ij_.size();
    const size_t n_lmo_triplets = ijk_to_i_j_k_.size();

    // Compute residual from CCSDT
    auto phase_start = std::chrono::steady_clock::now();
    // Matthews (2020), Eqs. (28)-(30): Q4,3 contains only Eqs. (94)-(96).
    if (source_only) {
        for (auto& R : R_iajbkc) R.zero();
    } else {
        DLPNOCCSDT::compute_R_iajbkc(R_iajbkc, weak_fock);
        report_ccsdtq_phase("CCSDT triples residual", phase_start, options_.get_int("PRINT"));
    }
    prime_tensor_liveness_tokens(T_iajbkcld_);
    prime_tensor_liveness_tokens(Qma_ij_);

    // The four QNO -> TNO maps are identical, so occupied permutations and
    // Eq. (30) commute with projection. Form alpha once per occupied ordering
    // in QNOs and transform only the free legs of Eqs. (94)--(96).
    timer_on("DLPNO-CCSDTQ : T4 to R3");
    OmpFirstError r3_error;
#pragma omp parallel num_threads(r3_threads_)
    {
    QuadT4ToTriplesIntGraph df_int_tpl(!triplet_density_.empty());
    DlpnoQuadProj4Graph proj4_tpl;
    QuadT4ToR3VectorGraph eabc("ABC <- E ; EABC");
    QuadT4ToR3ParticleGraph febc("Efa <- eE ; fea", "aBC <- FaE ; FEBC", "abc <- bB ; caB"),
        faec("Efa <- eE ; fea", "aBC <- FaE ; FBEC", "bac <- bB ; caB"),
        fabe("Efa <- eE ; fea", "aBC <- FaE ; FBCE", "bca <- bB ; caB");
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        if (r3_error.has_error()) continue;
        try {
        const int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];

        const int ntno_ijk = n_tno_[ijk];
        const int nlmo_ijk = static_cast<int>(lmotriplet_to_lmos_[ijk].size());
        const auto& lmos_ijk = lmotriplet_to_lmos_[ijk];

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
            const auto o_ijk = std::find(lmos_ijk.begin(), lmos_ijk.end(), ijk_idx[idx]) - lmos_ijk.begin();
            T_o_list[idx] = Tensor<double, 1>("T_o", ntno_ijk);
            ::memcpy(T_o_list[idx].data(), &(T_n_ijk_[ijk])(o_ijk, 0), ntno_ijk * sizeof(double));
            q_io_t1_list[idx] = *q_io_src[idx];
        }

        Tensor<double, 3> q_vv_t1 = q_vv_[ijk];
        Tensor<double, 2> F_ld = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, lmos_ijk, lmotriplet_to_paos_[ijk]),
            X_tno_[ijk], "F_ld");
        std::array<Tensor<double, 3>, 3> K_menj_list;
        for (int idx = 0; idx < 3; ++idx) {
            K_menj_list[idx] = Tensor<double, 3>("K_menj", nlmo_ijk, nlmo_ijk, ntno_ijk);
        }
        Tensor<double, 4> K_ledb("K_ledb", nlmo_ijk, ntno_ijk, ntno_ijk, ntno_ijk);

        const auto* density = triplet_density_.empty() ? nullptr : &rho_Q_[triplet_density_[ijk]];
        df_int_tpl.execute_with_density(density, "q_ov", q_ov_[ijk], "T_n", T_n_ijk_[ijk],
                                 "T_o0", T_o_list[0], "T_o1", T_o_list[1], "T_o2", T_o_list[2],
                                 "q_io0", q_io_t1_list[0], "q_io1", q_io_t1_list[1], "q_io2", q_io_t1_list[2],
                                 "q_vv_t1", q_vv_t1, "F_ld", F_ld,
                                 "K_menj0", K_menj_list[0], "K_menj1", K_menj_list[1], "K_menj2", K_menj_list[2],
                                 "K_ledb", K_ledb);

        // Build ONE local extended PAO domain covering all active mijk and mnjk quadruplets
        // so S_ijk_ext = X_tno_[ijk]^T * S_pao(paos_ijk, ext_paos) stays strictly O(1) per triplet.
        const std::array<std::tuple<int, int, int>, 3> short_perms_idx = {
            std::make_tuple(0, 1, 2), std::make_tuple(1, 0, 2), std::make_tuple(2, 1, 0)};
        constexpr std::array<const char*, 3> short_target_labels = {"abc", "bac", "cba"};

        struct HoleIntContrib {
            int m_ijk;
            int n_ijk;
            int perm_idx;
        };
        std::unordered_set<int> active_quads;
        std::unordered_map<int, std::vector<int>> q_to_mijk_list;
        std::unordered_map<int, std::vector<HoleIntContrib>> q_to_mnjk_list;

        for (int m_ijk = 0; m_ijk < nlmo_ijk; ++m_ijk) {
            const int m = lmos_ijk[m_ijk];
            const int mijk = connected_quadruplet(quadruplet_key(m, i, j, k, naocc));
            if (mijk != -1) {
                active_quads.insert(mijk);
                q_to_mijk_list[mijk].push_back(m_ijk);
            }
            for (int perm_idx = 0; perm_idx < 3; ++perm_idx) {
                const auto& [i_idx, j_idx, k_idx] = short_perms_idx[perm_idx];
                const int p_j = ijk_idx[j_idx];
                const int p_k = ijk_idx[k_idx];
                for (int n_ijk = 0; n_ijk < nlmo_ijk; ++n_ijk) {
                    const int n = lmos_ijk[n_ijk];
                    const int mnjk = connected_quadruplet(quadruplet_key(m, n, p_j, p_k, naocc));
                    if (mnjk == -1) continue;
                    active_quads.insert(mnjk);
                    q_to_mnjk_list[mnjk].push_back({m_ijk, n_ijk, perm_idx});
                }
            }
        }

        if (!active_quads.empty()) {
            std::vector<int> ext_paos = lmotriplet_to_paos_[ijk];
            for (const int q_idx : active_quads) {
                ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_[q_idx]);
            }
            auto S_ijk_ext = tensor_gemm<true, false>(
                X_tno_[ijk], subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_[ijk], ext_paos), "S_ijk_ext");

            Tensor<double, 3> R_term("R_term", ntno_ijk, ntno_ijk, ntno_ijk);
            Tensor<double, 4> alpha("alpha", 1, 1, 1, 1), alpha_tno("alpha_mijk", 1, 1, 1, 1);
            for (const int q_idx : active_quads) {
                const auto& q_paos = lmoquadruplet_to_paos_[q_idx];
                Tensor<double, 2> S_ijk_q =
                    (q_paos.size() == ext_paos.size())
                        ? tensor_gemm<false, false>(S_ijk_ext, X_qno_[q_idx], "S_ijk_q")
                        : tensor_gemm<false, false>(subtensor_cols(S_ijk_ext, index_list(ext_paos, q_paos)),
                                                    X_qno_[q_idx], "S_ijk_q");
                const int nq = n_qno_[q_idx];
                alpha.resize(nq, nq, nq, nq);
                const char* last_order = nullptr;
                auto form_alpha = [&](const char* ord) {
                    if (ord == last_order) return;
                    form_alpha_ijkl_into(T_iajbkcld_[q_idx], alpha, ord);
                    last_order = ord;
                };

                // Step 1: F_me (Eq. (94), SI Eq. (S17)) and (ae|mf) (Eq. (95), SI Eq. (S18)) when q_idx == mijk.
                auto it_m = q_to_mijk_list.find(q_idx);
                if (it_m != q_to_mijk_list.end()) {
                    for (const int m_ijk : it_m->second) {
                        const int m = lmos_ijk[m_ijk];
                        const char* ord = quadruples_perm_order(m, i, j, k);
                        // alpha_mijk(e,a,b,c) = 2 T(e,a,b,c) - T(a,e,b,c) - T(b,a,e,c) - T(c,a,b,e) (Eq. (30))
                        form_alpha(ord);
                        auto F_me = F_ld(m_ijk, All);
                        auto K_m = K_ledb(m_ijk, All, All, All);
                        // Eq. (94) / SI Eq. (S17): R_ijk(a,b,c) += sum_e F_me(e) alpha_mijk(e,a,b,c)
                        eabc.execute_bound("S", S_ijk_q, "T", alpha, "K", F_me, "R", R_term);
                        cg::axpy(1.0, R_term, &R_iajbkc[ijk]);
                        // Eq. (95) / SI Eq. (S18): R_ijk(a,b,c) += P(a/bc) sum_{f,e} (ae|mf) alpha_mijk(f,e,b,c)
                        if (reuse_t4_projection(nq, ntno_ijk, 3)) {
                            alpha_tno.resize(ntno_ijk, ntno_ijk, ntno_ijk, ntno_ijk);
                            proj4_tpl.run(alpha, S_ijk_q, alpha_tno);
                            cg::einsum("abc <- fea ; febc", 1.0, &R_iajbkc[ijk], 1.0, K_m, alpha_tno);
                            cg::einsum("abc <- feb ; faec", 1.0, &R_iajbkc[ijk], 1.0, K_m, alpha_tno);
                            cg::einsum("abc <- fec ; fabe", 1.0, &R_iajbkc[ijk], 1.0, K_m, alpha_tno);
                        } else {
                            for (auto* particle : {&febc, &faec, &fabe}) {
                                particle->execute_bound("S", S_ijk_q, "T", alpha, "K", K_m, "R", R_term);
                                cg::axpy(1.0, R_term, &R_iajbkc[ijk]);
                            }
                        }
                    }
                }

                // Step 2: (me|ni) contribution (canonical Eq. (35), local Eq. (96), SI Eq. (S19)) when q_idx == mnjk.
                auto it_mn = q_to_mnjk_list.find(q_idx);
                if (it_mn != q_to_mnjk_list.end()) {
                    for (const auto& entry : it_mn->second) {
                        const auto& [i_idx, j_idx, k_idx] = short_perms_idx[entry.perm_idx];
                        const int m = lmos_ijk[entry.m_ijk];
                        const int n = lmos_ijk[entry.n_ijk];
                        const char* ord = quadruples_perm_order(m, n, ijk_idx[j_idx], ijk_idx[k_idx]);
                        // alpha_mnjk(e,a,b,c) = 2 T(e,a,b,c) - T(a,e,b,c) - T(b,a,e,c) - T(c,a,b,e) (Eq. (30))
                        form_alpha(ord);
                        auto K_meni = K_menj_list[i_idx](entry.m_ijk, entry.n_ijk, All);
                        // Eq. (96) / SI Eq. (S19): R_term(a,b,c) = -sum_e (me|ni) alpha_mnjk(e,a,b,c)
                        eabc.execute_bound("S", S_ijk_q, "T", alpha, "K", K_meni, "R", R_term);
                        if (entry.perm_idx == 0) {
                            cg::axpy(-1.0, R_term, &R_iajbkc[ijk]);
                        } else {
                            cg::permute(cg::PermuteFormatString(std::string("abc <- ") + short_target_labels[entry.perm_idx]),
                                        1.0, &R_iajbkc[ijk], -1.0, R_term);
                        }
                    }
                }
            }
        }

        if (source_only) {
            // Matthews (2020), Eqs. (9),(29),(30). The lower equations consume
            // spin-summed Q4,3, and D3 commutes with virtual permutations.
            auto& Q43 = R_iajbkc[ijk];
            const auto U43 = triples_spin_summation(Q43);
            const double Fijk = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
            const auto& e = e_tno_[ijk];
            for (int a = 0; a < ntno_ijk; ++a)
                for (int b = 0; b < ntno_ijk; ++b)
                    for (int c = 0; c < ntno_ijk; ++c) {
                        const double D = Fijk - e(a) - e(b) - e(c);
                        Q43(a, b, c) = std::abs(D) > 1.e-14 ? U43(a, b, c) / D : 0.0;
                    }
        }

        if (disk_ints_) {
            q_ov_[ijk] = Tensor<double, 3>(q_ov_[ijk].name(), 0, 0, 0);
            q_vv_[ijk] = Tensor<double, 3>(q_vv_[ijk].name(), 0, 0, 0);
        }
        } catch (const std::exception& e) {
            r3_error.record("CCSDTQ T4 to R3", e);
        } catch (...) {
            r3_error.record_unknown("CCSDTQ T4 to R3");
        }
    }
    } // end omp parallel
    timer_off("DLPNO-CCSDTQ : T4 to R3");
    r3_error.rethrow_if_failed();
    report_ccsdtq_phase("T4 -> R3", phase_start, options_.get_int("PRINT"));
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

#pragma omp parallel
    {
    QuadDeltaLMGraph delta("EFAB <- FABE", 0.5, "FABC <- FBCA", -0.5);
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < static_cast<int>(n_lmo_pairs); ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_weak_[i][j] != -1) continue;
        const int nlmo_ij = static_cast<int>(lmopair_to_lmos_[ij].size());
        const int npno_ij = n_pno_[ij];

        delta_L_ijk_abm_list[ij] = Tensor<double, 4>(
            "delta_L_ijk_abm", nlmo_ij, nlmo_ij, npno_ij, npno_ij);
        delta_L_ijk_abm_list[ij].zero();
        delta_M_ejk_abc_list[ij] = Tensor<double, 4>(
            "delta_M_ejk_abc", npno_ij, npno_ij, npno_ij, npno_ij);
        delta_M_ejk_abc_list[ij].zero();

        // Build ONE local extended PAO half-transform S_ij_ext covering all active nijx
        // quadruplets of pair ij (O(1) per pair, preserving linear scaling).
        std::vector<int> ext_paos = lmopair_to_paos_[ij];
        std::unordered_set<int> seen_quads;
        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];
            for (int x_ij = 0; x_ij < nlmo_ij; ++x_ij) {
                const int x = lmopair_to_lmos_[ij][x_ij];
                const int nijx = connected_quadruplet(quadruplet_key(n, i, j, x, naocc));
                if (nijx != -1 && seen_quads.insert(nijx).second) {
                    ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_[nijx]);
                }
            }
        }
        if (seen_quads.empty()) continue;

        auto S_ij_ext = tensor_gemm<true, false>(
            X_pno_[ij], subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], ext_paos), "S_ij_ext");

        // (n,x) and (x,n) share the same spatial overlap. Cache only
        // that rectangular matrix, never a projected fourth-rank tensor.
        std::unordered_map<int, Tensor<double, 2>> overlaps;

        // Pack B_Q^{me} as Q x (m,e), the right operand of every streamed
        // integral GEMM.  For fixed n, B_all^T B_n produces all
        // g_m^{ef}=(me|nf) slices in nlmo*npno^2 storage; both delta L and
        // delta M consume that slice before the next n is built.
        Tensor<double, 3> q_qme_buf;
        const auto& q_qme = QIA_PNO(ij, q_qme_buf);

        for (int n_ij = 0; n_ij < nlmo_ij; ++n_ij) {
            const int n = lmopair_to_lmos_[ij][n_ij];

            struct ActiveX {
                int x_ij;
                int nijx;
                const char* ord;
            };
            std::vector<ActiveX> active_xs;
            for (int x_ij = 0; x_ij < nlmo_ij; ++x_ij) {
                const int x = lmopair_to_lmos_[ij][x_ij];
                const int nijx = connected_quadruplet(quadruplet_key(n, i, j, x, naocc));
                if (nijx == -1) continue;
                active_xs.push_back({x_ij, nijx, quadruples_perm_order(n, i, j, x)});
            }
            if (active_xs.empty()) continue;

            TensorView<double, 2> q_n = q_qme(All, n_ij, All);
            Tensor<double, 3> g_mef("(me|nf)", nlmo_ij, npno_ij, npno_ij);
            cg::einsum("mef <- Qme ; Qf", &g_mef, q_qme, q_n);

            // Eq. (30) commutes with the four identical overlap transforms.
            // alpha_nxij(f,e,a,b) = alpha_nijx(f,a,b,e), so both terms use
            // the same spin-adapted tensor in the smaller QNO basis.
            Tensor<double, 4> alpha("alpha_nijx", 1, 1, 1, 1);
            for (const auto& ax : active_xs) {
                const int nijx = ax.nijx;
                auto [it, inserted] = overlaps.try_emplace(nijx);
                if (inserted) {
                    const auto& q_paos = lmoquadruplet_to_paos_[nijx];
                    it->second = q_paos.size() == ext_paos.size()
                        ? tensor_gemm<false, false>(S_ij_ext, X_qno_[nijx], "S_ij_q")
                        : tensor_gemm<false, false>(subtensor_cols(S_ij_ext, index_list(ext_paos, q_paos)),
                                                    X_qno_[nijx], "S_ij_q");
                }
                const int nq = n_qno_[nijx];
                alpha.resize(nq, nq, nq, nq);
                form_alpha_ijkl_into(T_iajbkcld_[nijx], alpha, ax.ord);
                delta.run(alpha, it->second, g_mef, ax.x_ij, delta_L_ijk_abm_list[ij], delta_M_ejk_abc_list[ij]);
            }
        }
    }
    } // end omp parallel

    return {std::move(delta_L_ijk_abm_list),
            std::move(delta_M_ejk_abc_list)};
}

// Z_mij^{abc} = 2 T_mij^{abc} - T_mij^{bac} - T_mij^{cba} (Jiang et al. 2026, Eq. (47), SI Eq. (S11)).
static Tensor<double, 4> form_Z_mij(const Tensor<double, 4>& T_mij) {
    Tensor<double, 4> Z_mij("Z_mij", T_mij.dim(0), T_mij.dim(1), T_mij.dim(2), T_mij.dim(3));
    cg::permute("mabc <- mabc", 0.0, &Z_mij,  2.0, T_mij);
    cg::permute("mabc <- mbac", 1.0, &Z_mij, -1.0, T_mij);
    cg::permute("mabc <- mcba", 1.0, &Z_mij, -1.0, T_mij);
    return Z_mij;
}

void DLPNOCCSDTQ::compute_quadruples_residual(std::vector<Tensor<double, 1>>& R_iajbkcld,
                                              const SpinFockNeighbors& weak_fock) {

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
    timer_on("DLPNO-CCSDTQ : Delta L/M");
    auto phase_start = std::chrono::steady_clock::now();
    std::tie(delta_L_ijk_abm_list, delta_M_ejk_abc_list) =
        compute_delta_L_M();
    timer_off("DLPNO-CCSDTQ : Delta L/M");
    report_ccsdtq_phase("Delta L / Delta M", phase_start, options_.get_int("PRINT"));
    timer_on("DLPNO-CCSDTQ : R4 domains");
    prime_tensor_liveness_tokens(delta_L_ijk_abm_list);
    prime_tensor_liveness_tokens(delta_M_ejk_abc_list);

    // Deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)):
    // recording sparse (mn_key, mnkl, perm_code, g_val) terms lets each pair
    // project each needed T_mnkl once per target tile and reuse its storage.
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

    // Reusable per-thread symbolic ComputeGraph for J_iej^{mab} (Jiang 2026 Eq. (46), SI Eq. (S10)).
    struct QuadJBuildGraph {
        cg::Graph graph{"ccsdtq_J_iejmab_tpl"};
        Tensor<double, 4> g_mfae{"g_mfae", 1, 1, 1, 1};
        Tensor<double, 2> T_ij{"T_ij", 1, 1};
        Tensor<double, 3> g_menj{"g_menj", 1, 1, 1};
        Tensor<double, 3> T_mi{"T_mi", 1, 1, 1};
        Tensor<double, 4> g_mfne{"g_mfne", 1, 1, 1, 1};
        Tensor<double, 4> T_nfab{"T_nfab", 1, 1, 1, 1};
        Tensor<double, 4> J_iejmab{"J_iejmab", 1, 1, 1, 1};

        QuadJBuildGraph() {
            {
                cg::CaptureGuard const guard(graph);
                // First term of SI Eq. (S10): (mf|ae) T_ij^{fb}.
                cg::einsum("meab <- mfea ; fb", 0.0, &J_iejmab,  1.0, g_mfae, T_ij);
                // Second term of SI Eq. (S10): -(mi|ne) T_nj^{ab}.
                cg::einsum("meab <- nem ; nab", 1.0, &J_iejmab, -1.0, g_menj, T_mi);
                // Final term of SI Eq. (S10): -1/2 (mf|ne) T_nij^{afb}.
                cg::einsum("meab <- menf ; nfab", 1.0, &J_iejmab, -0.5, g_mfne, T_nfab);
            }
            graph.annotate_dims(g_mfae, {"nlmo", "nqno", "nqno", "nqno"});
            graph.annotate_dims(T_ij, {"nqno", "nqno"});
            graph.annotate_dims(g_menj, {"nlmo", "nqno", "nlmo"});
            graph.annotate_dims(T_mi, {"nlmo", "nqno", "nqno"});
            graph.annotate_dims(g_mfne, {"nlmo", "nqno", "nlmo", "nqno"});
            graph.annotate_dims(T_nfab, {"nlmo", "nqno", "nqno", "nqno"});
            graph.annotate_dims(J_iejmab, {"nlmo", "nqno", "nqno", "nqno"});
            graph.apply<cg::passes::ScaleAbsorption>();
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

    // Reusable per-thread symbolic ComputeGraph for K_ijk^{amn} (Jiang 2026 Eq. (47), SI Eq. (S11)).
    struct QuadKIntermediateGraph {
        cg::Graph graph{"ccsdtq_K_ijkamn_tpl"};
        Tensor<double, 2> T_ij{"T_ij", 1, 1};
        Tensor<double, 3> g_menj{"g_menj", 1, 1, 1};
        Tensor<double, 4> g_menf{"g_menf", 1, 1, 1, 1};
        Tensor<double, 3> T_ijk{"T_ijk", 1, 1, 1};
        Tensor<double, 3> K_raw{"K_raw", 1, 1, 1};

        QuadKIntermediateGraph() {
            {
                cg::CaptureGuard const guard(graph);
                // First term of SI Eq. (S11): (me|nk) T_ij^{ae}.
                cg::einsum("amn <- ae ; men", 0.0, &K_raw, 1.0, T_ij, g_menj);
                // Second term of SI Eq. (S11): 1/2 T_ijk^{aef} (me|nf).
                cg::einsum("amn <- menf ; aef", 1.0, &K_raw, 0.5, g_menf, T_ijk);
            }
            graph.annotate_dims(T_ij, {"nqno", "nqno"});
            graph.annotate_dims(g_menj, {"nlmo", "nqno", "nlmo"});
            graph.annotate_dims(g_menf, {"nlmo", "nqno", "nlmo", "nqno"});
            graph.annotate_dims(T_ijk, {"nqno", "nqno", "nqno"});
            graph.annotate_dims(K_raw, {"nqno", "nlmo", "nlmo"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
        }
    };

// Loop over unique quadruplets
#pragma omp parallel
    {
        QuadResidualPrepGraph prep_tpl(!quadruplet_density_.empty());
        QuadJBuildGraph j_build_tpl;
        QuadKIntermediateGraph k_build_tpl;
        DlpnoQuadProj4Graph proj4_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        const int ijkl = sorted_quadruplets_[ijkl_sorted];
        if (weak_quadruplets_[ijkl]) continue;
        const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
        const std::array<int, 4> ijkl_list = {i, j, k, l};
        constexpr int FOUR = 4;

        const int nlmo_ijkl = static_cast<int>(lmoquadruplet_to_lmos_[ijkl].size());
        const int naux_ijkl = static_cast<int>(q_io_list_[ijkl][0].dim(0));
        const int nqno_ijkl = n_qno_[ijkl];
        const auto& lmos_ijkl = lmoquadruplet_to_lmos_[ijkl];

        // Bookkeeping for permutations of ijk (ijkl choose ijk)
        std::unordered_map<size_t, size_t> ijk_to_ijkl_perm_idx;
        for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
            const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
            const size_t ijk_idx = triplet_key(ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], naocc);
            ijk_to_ijkl_perm_idx[ijk_idx] = perm_idx;
        }

        // Complementary occupied triples (position indices and orbital indices): omitting i, j, k, l.
        constexpr std::array<std::array<int, 3>, 4> comp_pos = {{
            {1, 2, 3}, {0, 2, 3}, {1, 0, 3}, {1, 2, 0}
        }};
        const std::array<std::tuple<int, int, int>, 4> complementary_triplets = {
            std::make_tuple(j, k, l), std::make_tuple(i, k, l),
            std::make_tuple(j, i, l), std::make_tuple(j, k, i)};

        std::array<int, 4> occupied_domain_positions;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            occupied_domain_positions[i_idx] = static_cast<int>(
                std::find(lmos_ijkl.begin(), lmos_ijkl.end(), ijkl_list[i_idx]) - lmos_ijkl.begin());
        }

        // Build ONE local extended PAO half-transform S_ijkl_ext covering all pair, triplet,
        // and complementary quadruplet domains projected into ijkl (strictly O(1) per quadruplet).
        std::vector<int> ext_paos = lmoquadruplet_to_paos_[ijkl];
        std::unordered_set<int> seen_pairs, seen_triplets, seen_quads;
        seen_quads.insert(ijkl);
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            const int m = lmos_ijkl[m_ijkl];
            for (int n_ijkl = m_ijkl; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                const int n = lmos_ijkl[n_ijkl];
                const int mn = connected_pair(m, n);
                if (mn != -1 && seen_pairs.insert(mn).second) {
                    ext_paos = merge_lists(ext_paos, lmopair_to_paos_[mn]);
                }
                for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                    const int mni = connected_triplet(i_j_k_to_ijk_, triplet_key(m, n, ijkl_list[i_idx], naocc));
                    if (mni != -1 && seen_triplets.insert(mni).second) {
                        ext_paos = merge_lists(ext_paos, lmotriplet_to_paos_[mni]);
                    }
                }
            }
            for (int idx = 0; idx < FOUR; ++idx) {
                const auto& [c0, c1, c2] = complementary_triplets[idx];
                const int nijk = connected_quadruplet(quadruplet_key(m, c0, c1, c2, naocc));
                if (nijk != -1 && seen_quads.insert(nijk).second) {
                    ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_[nijk]);
                }
            }
        }
        auto S_ijkl_ext = tensor_gemm<true, false>(
            X_qno_[ijkl], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], ext_paos), "S_ijkl_ext");
        auto qno_overlap_with = [&](const std::vector<int>& other_paos, const Tensor<double, 2>& X_other) {
            if (other_paos.size() == ext_paos.size()) {
                return tensor_gemm<false, false>(S_ijkl_ext, X_other, "S_qno_other");
            }
            const auto cols = index_list(ext_paos, other_paos);
            return tensor_gemm<false, false>(subtensor_cols(S_ijkl_ext, cols), X_other, "S_qno_other");
        };

        // Read in expensive integrals
        load_qia_qno(ijkl);
        const Tensor<double, 3>& q_ov = q_ov_ijkl_[ijkl];
        load_qab_qno(ijkl);
        const Tensor<double, 3>& q_vv = q_vv_ijkl_[ijkl];

        // Pre-populate bare values before unified DF T1-dressing + Fock + prep graph.
        std::array<Tensor<double, 1>, 4> T_i_list;
        std::array<Tensor<double, 2>, 4> q_io_t1_list;
        std::array<Tensor<double, 2>, 4> q_iv_t1_list;
        std::array<Tensor<double, 1>, 4> F_mi_tilde_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            const int o = ijkl_list[i_idx];
            const int o_ijkl = occupied_domain_positions[i_idx];
            T_i_list[i_idx] = Tensor<double, 1>("T_i", nqno_ijkl);
            ::memcpy(T_i_list[i_idx].data(), &(T_m_ijkl_[ijkl])(o_ijkl, 0), nqno_ijkl * sizeof(double));
            q_io_t1_list[i_idx] = Tensor<double, 2>("q_io_t1", naux_ijkl, nlmo_ijkl);
            q_iv_t1_list[i_idx] = Tensor<double, 2>("q_iv_t1", naux_ijkl, nqno_ijkl);

            F_mi_tilde_list[i_idx] = Tensor<double, 1>("F_mi_tilde", nlmo_ijkl);
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                F_mi_tilde_list[i_idx](m_ijkl) = F_lmo_(lmos_ijkl[m_ijkl], o);
            }
        }

        Tensor<double, 3> q_vv_t1("q_vv_t1", naux_ijkl, nqno_ijkl, nqno_ijkl);
        Tensor<double, 2> F_me = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_, lmos_ijkl, lmoquadruplet_to_paos_[ijkl]),
            X_qno_[ijkl], "F_me");
        Tensor<double, 2> F_ae_tilde("F_ae_tilde", nqno_ijkl, nqno_ijkl);
        F_ae_tilde.zero();
        for (int a_ijkl = 0; a_ijkl < nqno_ijkl; ++a_ijkl) {
            F_ae_tilde(a_ijkl, a_ijkl) = e_qno_[ijkl](a_ijkl);
        }

        // Project T_mn once for m <= n (mirroring transpose for m > n), then extract T_ij, T_mi,
        // and U_mi = 2 T_mi - T_mi^T directly from T_mn without redundant pair projections.
        const size_t nq2_bytes = static_cast<size_t>(nqno_ijkl) * nqno_ijkl * sizeof(double);
        const size_t nq3_bytes = nq2_bytes * static_cast<size_t>(nqno_ijkl);
        std::unordered_map<int, Tensor<double, 2>> S_pair_mats;
        Tensor<double, 4> T_mn("T_mn", nlmo_ijkl, nlmo_ijkl, nqno_ijkl, nqno_ijkl);
        T_mn.zero();
        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
            const int m = lmos_ijkl[m_ijkl];
            for (int n_ijkl = m_ijkl; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                const int n = lmos_ijkl[n_ijkl];
                const int mn = connected_pair(m, n);
                if (mn == -1) continue;
                auto S_ijkl_mn = qno_overlap_with(lmopair_to_paos_[mn], X_pno_[mn]);
                auto T_mn_ijkl = tensor_project(S_ijkl_mn, T_iajb_[mn]);
                ::memcpy(&T_mn(m_ijkl, n_ijkl, 0, 0), T_mn_ijkl.data(), nq2_bytes);
                if (m_ijkl != n_ijkl) {
                    auto T_nm_view = T_mn(n_ijkl, m_ijkl, All, All);
                    cg::permute("ba <- ab", 0.0, &T_nm_view, 1.0, T_mn_ijkl);
                }
                // Retain pair overlaps for the (i,j) pairs of ijkl used later by L_ijkabm / M_ejkabc.
                if (m == i || m == j || m == k || m == l || n == i || n == j || n == k || n == l) {
                    S_pair_mats.emplace(mn, std::move(S_ijkl_mn));
                }
            }
        }

        std::array<Tensor<double, 2>, 16> T_ij_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            const int pi = occupied_domain_positions[i_idx];
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                const int pj = occupied_domain_positions[j_idx];
                T_ij_list[i_idx * FOUR + j_idx] = Tensor<double, 2>("T_ij", nqno_ijkl, nqno_ijkl);
                ::memcpy(T_ij_list[i_idx * FOUR + j_idx].data(), &T_mn(pi, pj, 0, 0), nq2_bytes);
            }
        }

        std::array<Tensor<double, 3>, 4> T_mi_list;
        std::array<Tensor<double, 3>, 4> U_mi_list;
        std::array<Tensor<double, 3>, 4> T_mi_T_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            const int pi = occupied_domain_positions[i_idx];
            T_mi_list[i_idx] = Tensor<double, 3>("T_mi", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            U_mi_list[i_idx] = Tensor<double, 3>("U_mi", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            T_mi_T_list[i_idx] = Tensor<double, 3>("T_mi_T", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                ::memcpy(&T_mi_list[i_idx](m_ijkl, 0, 0), &T_mn(m_ijkl, pi, 0, 0), nq2_bytes);
            }
            cg::axpby(2.0, T_mi_list[i_idx], 0.0, &U_mi_list[i_idx]);
            cg::permute("mab <- mba", 1.0, &U_mi_list[i_idx], -1.0, T_mi_list[i_idx]);
            cg::permute("mab <- mba", 0.0, &T_mi_T_list[i_idx], 1.0, T_mi_list[i_idx]);
        }

        // Project each unique canonical triplet domain into QNO(ijkl) ONCE via S_ijkl_ext,
        // then scatter permuted slices into T_mni_list (eliminates 2-6x redundant matmul_3d).
        std::unordered_map<int, Tensor<double, 3>> T_tno_proj_cache;
        std::array<Tensor<double, 5>, 4> T_mni_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            const int oi = ijkl_list[i_idx];
            T_mni_list[i_idx] = Tensor<double, 5>("T_mni", nlmo_ijkl, nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            T_mni_list[i_idx].zero();

            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmos_ijkl[m_ijkl];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    const int n = lmos_ijkl[n_ijkl];
                    const int mni = connected_triplet(i_j_k_to_ijk_, triplet_key(m, n, oi, naocc));
                    if (mni == -1) continue;

                    auto it_t = T_tno_proj_cache.find(mni);
                    if (it_t == T_tno_proj_cache.end()) {
                        auto S_ijkl_mni = qno_overlap_with(lmotriplet_to_paos_[mni], X_tno_[mni]);
                        it_t = T_tno_proj_cache.emplace(
                            mni, matmul_3d_einsums(T_iajbkc_[mni], S_ijkl_mni, n_tno_[mni], nqno_ijkl)).first;
                    }
                    auto dst_slice = T_mni_list[i_idx](m_ijkl, n_ijkl, All, All, All);
                    const char* perm_src = triples_perm_order(m, n, oi);
                    if (perm_src[0] == 'a' && perm_src[1] == 'b' && perm_src[2] == 'c') {
                        ::memcpy(&T_mni_list[i_idx](m_ijkl, n_ijkl, 0, 0, 0), it_t->second.data(), nq3_bytes);
                    } else {
                        cg::permute(cg::PermuteFormatString(std::string("abc <- ") + perm_src),
                                    0.0, &dst_slice, 1.0, it_t->second);
                    }
                }
            }
        }
        T_tno_proj_cache.clear();

        // Quadruples amplitude intermediates stored ALREADY in complementary order (m, c0, c1, c2)
        // where (c0, c1, c2) = complementary_triplets[idx]. A non-self neighbor can
        // recur only for the same m and equal omitted orbitals. These are adjacent
        // in sorted (i,j,k,l), but their complementary orders can still differ.
        std::array<Tensor<double, 5>, 4> T_mijk_complement;
        std::array<std::vector<uint8_t>, 4> T_mijk_present;
        for (int idx = 0; idx < FOUR; ++idx) {
            T_mijk_complement[idx] = Tensor<double, 5>("T_mijk_comp", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            T_mijk_complement[idx].zero();
            T_mijk_present[idx].assign(static_cast<size_t>(nlmo_ijkl), 0);
        }
        {
            Tensor<double, 4> T_proj("T_nijk_qno", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmos_ijkl[m_ijkl];
                int projected = -1;
                for (int idx = 0; idx < FOUR; ++idx) {
                    const auto& [c0, c1, c2] = complementary_triplets[idx];
                    const int nijk = connected_quadruplet(quadruplet_key(m, c0, c1, c2, naocc));
                    if (nijk == -1) continue;
                    T_mijk_present[idx][m_ijkl] = 1;
                    if (nijk != ijkl && nijk != projected) {
                        const auto S_ijkl_nijk = qno_overlap_with(lmoquadruplet_to_paos_[nijk], X_qno_[nijk]);
                        proj4_tpl.run(T_iajbkcld_[nijk], S_ijkl_nijk, T_proj);
                        projected = nijk;
                    }
                    const auto& T_nijk = nijk == ijkl ? T_iajbkcld_[ijkl] : T_proj;
                    auto dst_slice = T_mijk_complement[idx](m_ijkl, All, All, All, All);
                    const char* ord = quadruples_perm_order(m, c0, c1, c2);
                    if (ord == quadruple_perm_labels_[0]) {
                        std::memcpy(&T_mijk_complement[idx](m_ijkl, 0, 0, 0, 0), T_nijk.data(),
                                    nq3_bytes * static_cast<size_t>(nqno_ijkl));
                    } else {
                        cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord),
                                    0.0, &dst_slice, 1.0, T_nijk);
                    }
                }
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

        // Execute unified DF T1-dressing + Fock + four-index integrals + F~/E/F/G/H graph
        // (canonical Eqs. (39)-(44), local SI Eqs. (S3)-(S8)).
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
            if (!quadruplet_density_.empty()) prep_tpl.graph.bind_add("density_q", rho_Q_[quadruplet_density_[ijkl]]);
            prep_tpl.graph.bind_add("q_ov", q_ov);
            prep_tpl.graph.bind_add("q_vv_raw", q_vv);
            prep_tpl.graph.bind_add("q_vv_t1", q_vv_t1);
            prep_tpl.graph.bind_add("T_m", T_m_ijkl_[ijkl]);
            prep_tpl.graph.bind_add("F_me", F_me);
            prep_tpl.graph.bind_add("T_mn", T_mn);
            prep_tpl.graph.bind_add("g_menf", g_menf);
            prep_tpl.graph.bind_add("L_menf", L_menf);
            prep_tpl.graph.bind_add("g_mfae", g_mfae);
            prep_tpl.graph.bind_add("L_mfae", L_mfae);
            prep_tpl.graph.bind_add("F_ae_tilde", F_ae_tilde);
            prep_tpl.graph.bind_add("H_efab", H_efab);
            for (int p = 0; p < FOUR; ++p) {
                const std::string s = std::to_string(p);
                prep_tpl.graph.bind_add("T_i_" + s, T_i_list[p]);
                prep_tpl.graph.bind_add("q_io_raw_" + s, q_io_list_[ijkl][p]);
                prep_tpl.graph.bind_add("q_iv_raw_" + s, q_iv_list_[ijkl][p]);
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

        // Pack contiguous T_mij_list[16] from T_mni_list so every downstream consumer
        // (form_Z_mij, B_ijam, I_eijmab, J_iejmab, T_mkl_mecd) operates on contiguous memory
        // instead of strided TensorViews (eliminating scalar stride() fallback in permute/einsum).
        std::array<Tensor<double, 4>, 16> T_mij_list;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            const int pi_pos = occupied_domain_positions[i_idx];
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                auto& T_mij = T_mij_list[i_idx * FOUR + j_idx];
                T_mij = Tensor<double, 4>("T_mij", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    ::memcpy(&T_mij(m_ijkl, 0, 0, 0), &T_mni_list[j_idx](m_ijkl, pi_pos, 0, 0, 0), nq3_bytes);
                }
            }
        }
        auto get_T_mij = [&](int i_idx, int j_idx) -> const Tensor<double, 4>& {
            return T_mij_list[i_idx * FOUR + j_idx];
        };
        std::array<Tensor<double, 4>, 16> Z_mij_cached;
        for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
            for (int j_idx = i_idx + 1; j_idx < FOUR; ++j_idx) {
                Z_mij_cached[i_idx * FOUR + j_idx] = form_Z_mij(get_T_mij(i_idx, j_idx));
            }
        }

        // A_ej^{ab} (canonical Eq. (37), local SI Eq. (S1)) and B_ij^{am} (canonical Eq. (38), local SI Eq. (S2))
        std::array<Tensor<double, 3>, 4> A_ejab_list;
        std::array<Tensor<double, 3>, 4> A_ejba_list;
        std::array<Tensor<double, 2>, 16> B_ijam_list;
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            A_ejab_list[j_idx] = Tensor<double, 3>("A_ejab", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            A_ejba_list[j_idx] = Tensor<double, 3>("A_ejba", nqno_ijkl, nqno_ijkl, nqno_ijkl);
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
                cg::axpy(-0.5, A_exchange, &A_ejab_list[j_idx]);
                cg::permute("eab <- eba", 1.0, &A_ejab_list[j_idx], -1.0, A_exchange);

                cg::einsum("eab <- me ; mab", 1.0, &A_ejab_list[j_idx], -1.0, F_me, T_mi_list[j_idx]);

                const int oj = ijkl_list[j_idx];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    const int n = lmos_ijkl[n_ijkl];
                    for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                        const int m = lmos_ijkl[m_ijkl];
                        if (connected_triplet(i_j_k_to_ijk_, triplet_key(n, m, oj, naocc)) == -1) continue;
                        const auto T_nmj = T_mni_list[j_idx](n_ijkl, m_ijkl, All, All, All);
                        cg::permute("abc <- abc", 0.0, &Z_nmj,  2.0, T_nmj);
                        cg::permute("abc <- bac", 1.0, &Z_nmj, -1.0, T_nmj);
                        cg::permute("abc <- cba", 1.0, &Z_nmj, -1.0, T_nmj);
                        cg::einsum("eab <- fe ; fab", 1.0, &A_ejab_list[j_idx], -1.0,
                                   g_menf(n_ijkl, All, m_ijkl, All), Z_nmj);
                    }
                }
                cg::permute("eba <- eab", 0.0, &A_ejba_list[j_idx], 1.0, A_ejab_list[j_idx]);
            }

            // B_ij^{am}: canonical Eq. (38), local SI Eq. (S2); dimensions 16 * (m, a).
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                    auto& B_ijam = B_ijam_list[i_idx * FOUR + j_idx];
                    // First term of SI Eq. (S2): (ai|mj).
                    cg::gemm<true, false>(1.0, q_io_t1_list[j_idx], q_iv_t1_list[i_idx], 0.0, &B_ijam);
                    // Second term of SI Eq. (S2): (mf|ae) T_ji^{fe}.
                    cg::einsum("ma <- mfea ; fe", 1.0, &B_ijam,  1.0, g_mfae, T_ij_list[j_idx * FOUR + i_idx]);
                    // Third term of SI Eq. (S2): 1/2 [2(ne|mj) - (me|nj)] U_ni^{ea}.
                    cg::einsum("ma <- nem ; nea", 1.0, &B_ijam,  0.5, L_menj_list[j_idx], U_mi_list[i_idx]);
                    // Fourth/fifth terms of SI Eq. (S2): -(1/2 + P_ij)(me|nj) T_ni^{ae}.
                    cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -0.5, g_menj_list[j_idx], T_mi_list[i_idx]);
                    cg::einsum("ma <- men ; nae", 1.0, &B_ijam, -1.0, g_menj_list[i_idx], T_mi_list[j_idx]);
                    // Sixth term of SI Eq. (S2): F_me T_ij^{ae}.
                    cg::gemm<false, true>(1.0, F_me, T_ij_list[i_idx * FOUR + j_idx], 1.0, &B_ijam);
                    // Final term of SI Eq. (S2): (me|nf) Z_nij^{fae}.
                    if (i_idx < j_idx) {
                        cg::einsum("ma <- menf ; nfae", 1.0, &B_ijam, 1.0, g_menf, Z_mij_cached[i_idx * FOUR + j_idx]);
                    } else {
                        auto Z_nij = form_Z_mij(get_T_mij(i_idx, j_idx));
                        cg::einsum("ma <- menf ; nfae", 1.0, &B_ijam, 1.0, g_menf, Z_nij);
                    }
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
                    cg::einsum("meab <- menf ; nfab", 1.0, &I_eijmab, 0.5, L_menf, Z_mij_cached[ij_position]);
                }
            }
        }

        // J_iej^{mab}: canonical Eq. (46), local SI Eq. (S10) & Eq. (S31).
        // Pre-permute contiguous T_mkl(m, c, e, d) -> T_mkl_mecd(m, e, c, d) once per ordered (k, l)
        // and g_mfne(m, e, n, f) = g_menf(m, f, n, e) once per quadruplet so BOTH the J_iejmab build
        // (-0.5 g_mfne * T_nfab) AND J_iejmab * T_mkl contractions dispatch via contiguous Einsums cg::einsum.
        Tensor<double, 4> R_J_ijkl("R_J_ijkl", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
        R_J_ijkl.zero();
        {
            Tensor<double, 4> g_mfne("g_mfne", nlmo_ijkl, nqno_ijkl, nlmo_ijkl, nqno_ijkl);
            cg::permute("menf <- mfne", 0.0, &g_mfne, 1.0, g_menf);

            std::array<Tensor<double, 4>, 16> T_mkl_mecd;
            for (int k_idx = 0; k_idx < FOUR; ++k_idx) {
                for (int l_idx = 0; l_idx < FOUR; ++l_idx) {
                    if (k_idx == l_idx) continue;
                    T_mkl_mecd[k_idx * FOUR + l_idx] =
                        Tensor<double, 4>("T_mkl_mecd", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    cg::permute("mecd <- mced", 0.0, &T_mkl_mecd[k_idx * FOUR + l_idx], 1.0,
                                get_T_mij(k_idx, l_idx));
                }
            }

            // Preserve the historical first representative for repeated
            // occupied indices, then schedule those representatives by their
            // ordered (i,j) source block.
            std::array<bool, 24> first_J_representative{};
            // Repeated occupied indices can leave an ordered pair without any J consumers.
            std::array<std::array<bool, FOUR>, FOUR> needs_J{};
            std::unordered_set<size_t> J_occupied_orbits;
            for (size_t perm_idx = 0; perm_idx < quadruple_permutations_.size(); ++perm_idx) {
                const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[perm_idx];
                const size_t occupied_key = quadruplet_key(
                    ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                first_J_representative[perm_idx] = J_occupied_orbits.insert(occupied_key).second;
                if (first_J_representative[perm_idx]) needs_J[i_idx][j_idx] = true;
            }

            Tensor<double, 4> J_iejmab("J_iejmab", nlmo_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_buf("R_J_buf", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_perm("R_J_perm", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int source_i_idx = 0; source_i_idx < FOUR; ++source_i_idx) {
                for (int source_j_idx = 0; source_j_idx < FOUR; ++source_j_idx) {
                    if (!needs_J[source_i_idx][source_j_idx]) continue;
                    // Build J_iej^{mab} (SI Eq. (S10)) via reusable symbolic ComputeGraph.
                    j_build_tpl.graph.clear_bindings();
                    j_build_tpl.graph.bind("g_mfae", g_mfae,
                                           "T_ij", T_ij_list[source_i_idx * FOUR + source_j_idx],
                                           "g_menj", g_menj_list[source_i_idx],
                                           "T_mi", T_mi_list[source_j_idx],
                                           "g_mfne", g_mfne,
                                           "T_nfab", T_mkl_mecd[source_i_idx * FOUR + source_j_idx],
                                           "J_iejmab", J_iejmab);
                    j_build_tpl.graph.execute();

                    for (size_t rep_idx = 0; rep_idx < quadruple_permutations_.size(); ++rep_idx) {
                        const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[rep_idx];
                        if (!first_J_representative[rep_idx] || i_idx != source_i_idx || j_idx != source_j_idx) continue;

                        const size_t occupied_key = quadruplet_key(
                            ijkl_list[i_idx], ijkl_list[j_idx], ijkl_list[k_idx], ijkl_list[l_idx], naocc);
                        // J_iej^{mab} contribution to canonical Eq. (50), local SI Eq. (S31).
                        cg::einsum("abcd <- meab ; mecd", 0.0, &R_buf, 1.0, J_iejmab,
                                   T_mkl_mecd[k_idx * FOUR + l_idx]);
                        cg::axpby(-0.5, R_buf, 0.0, &R_perm);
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
        // Store K_ijkamn in (m, n, a) layout so SI Eq. (S32) dispatches to a single AMX BLAS DGEMM.
        std::unordered_map<int, Tensor<double, 3>> K_ijkamn_map;
        std::unordered_map<int, Tensor<double, 3>> L_ijkabm_map;
        std::array<Tensor<double, 4>, 16> M_ejkabc_list;
        for (const int perm_idx : needed_triplet_permutations) {
            K_ijkamn_map.emplace(perm_idx, Tensor<double, 3>("K_ijkmna", nlmo_ijkl, nlmo_ijkl, nqno_ijkl));
            L_ijkabm_map.emplace(perm_idx, Tensor<double, 3>("L_ijkabm", nlmo_ijkl, nqno_ijkl, nqno_ijkl));
        }
        for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
            for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                M_ejkabc_list[j_idx * FOUR + k_idx] =
                    Tensor<double, 4>("M_ejkabc", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            }
        }
        {
            auto get_pair_sview = [&](int pq) -> const Tensor<double, 2>& {
                auto it = S_pair_mats.find(pq);
                if (it == S_pair_mats.end()) {
                    it = S_pair_mats.emplace(pq, qno_overlap_with(lmopair_to_paos_[pq], X_pno_[pq])).first;
                }
                return it->second;
            };

            // K_ijk^{amn}: canonical Eq. (47), local SI Eq. (S11).
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [pi_p, pj_p, pk_p, pl_p] = quadruple_permutations_[perm_idx];
                const int twin_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(
                    triplet_key(ijkl_list[pi_p], ijkl_list[pk_p], ijkl_list[pj_p], naocc)));
                if (perm_idx > twin_perm_idx) continue;
                const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                std::array<Tensor<double, 3>, 2> K_raw;
                for (int order = 0; order < nperm; ++order) {
                    const int source = order ? twin_perm_idx : perm_idx;
                    const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                    K_raw[order] = Tensor<double, 3>("K_raw", nqno_ijkl, nlmo_ijkl, nlmo_ijkl);
                    // K_ijk^{amn} (SI Eq. (S11)) via reusable symbolic ComputeGraph.
                    auto T_ijk_view = T_mni_list[k_idx](occupied_domain_positions[i_idx],
                                                        occupied_domain_positions[j_idx], All, All, All);
                    k_build_tpl.graph.clear_bindings();
                    k_build_tpl.graph.bind("T_ij", T_ij_list[i_idx * FOUR + j_idx],
                                           "g_menj", g_menj_list[k_idx],
                                           "g_menf", g_menf,
                                           "T_ijk", T_ijk_view,
                                           "K_raw", K_raw[order]);
                    k_build_tpl.graph.execute();
                }
                for (int order = 0; order < nperm; ++order) {
                    const int target = order ? twin_perm_idx : perm_idx;
                    auto& K_out = K_ijkamn_map.at(target);
                    cg::permute("mna <- amn", 0.0, &K_out, 1.0, K_raw[order]);
                    cg::permute("mna <- anm", 1.0, &K_out, 1.0, K_raw[nperm - 1 - order]);
                }
            }

            // L_ijk^{abm}: canonical Eq. (48), local SI Eqs. (S12)--(S13).
            // Pre-form EF_mea[i_idx] = E_eima[i_idx] + F_iema[i_idx] once per i_idx.
            std::array<Tensor<double, 3>, 4> EF_mea_list;
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                EF_mea_list[i_idx] = E_eima_list[i_idx];
                cg::axpy(1.0, F_iema_list[i_idx], &EF_mea_list[i_idx]);
            }
            Tensor<double, 3> T_ijk_feb("T_ijk_feb", nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (const int perm_idx : needed_triplet_permutations) {
                const auto& [pi_p, pj_p, pk_p, pl_p] = quadruple_permutations_[perm_idx];
                const int twin_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(
                    triplet_key(ijkl_list[pj_p], ijkl_list[pi_p], ijkl_list[pk_p], naocc)));
                if (perm_idx > twin_perm_idx) continue;
                const int nperm = perm_idx == twin_perm_idx ? 1 : 2;
                std::array<Tensor<double, 3>, 2> L_raw;
                for (int order = 0; order < nperm; ++order) {
                    const int source = order ? twin_perm_idx : perm_idx;
                    const auto& [i_idx, j_idx, k_idx, l_idx] = quadruple_permutations_[source];
                    L_raw[order] = Tensor<double, 3>("L_raw", nlmo_ijkl, nqno_ijkl, nqno_ijkl);
                    auto T_ijk_view = T_mni_list[k_idx](occupied_domain_positions[i_idx],
                                                        occupied_domain_positions[j_idx], All, All, All);
                    // First term of SI Eq. (S12): (mf|ae) T_ijk^{ebf} via contiguous BLAS DGEMM.
                    cg::permute("feb <- ebf", 0.0, &T_ijk_feb, 1.0, T_ijk_view);
                    cg::einsum("mab <- mfea ; feb", &L_raw[order], g_mfae, T_ijk_feb);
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
                            const int m = lmos_ijkl[m_ijkl];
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
            // Pre-permute H_efab -> H_eabf ONCE so all 12 M_raw builds use contiguous Einsums cg::einsum.
            Tensor<double, 4> H_eabf("H_eabf", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            cg::permute("eabf <- efab", 0.0, &H_eabf, 1.0, H_efab);
            Tensor<double, 4> dM_proj("dM_proj", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int j_idx = 0; j_idx < FOUR; ++j_idx) {
                for (int k_idx = j_idx + 1; k_idx < FOUR; ++k_idx) {
                    const int jk_canon = i_j_to_ij_[ijkl_list[j_idx]][ijkl_list[k_idx]];
                    const auto& S_view = get_pair_sview(jk_canon);
                    std::array<Tensor<double, 4>, 2> M_raw;
                    for (int order = 0; order < 2; ++order) {
                        const int p = order ? k_idx : j_idx, q = order ? j_idx : k_idx;
                        const int oj = ijkl_list[p], ok = ijkl_list[q];
                        const int jk = i_j_to_ij_[oj][ok];
                        M_raw[order] = Tensor<double, 4>("M_raw", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                        // First term of SI Eq. (S14): 1/2 H_ef^{ab} T_jk^{fc}.
                        cg::einsum("eabc <- eabf ; fc", 0.0, &M_raw[order], 0.5, H_eabf, T_ij_list[p * FOUR + q]);
                        // Pair-domain delta M term, SI Eq. (S15) and main-text Eqs. (101)--(102).
                        proj4_tpl.run(delta_M_ejk_abc_list[jk], S_view, dM_proj);
                        cg::axpy(1.0, dM_proj, &M_raw[order]);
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
        // 1) Tilde-F_ae (SI Eq. S23): contract F_ae_tilde along each axis 0..3 via Einsums cg::einsum.
        // 2) Tilde-F_mi (SI Eq. S24) & E_eima (SI Eq. S25): form alpha_mijk in a single pass
        //    (4x fewer O(nqno^5) FLOPs than contracting all 4 axes separately).
        constexpr std::array<const char*, 4> single_flush_specs = {
            "abcd <- abcd", "abcd <- bacd", "abcd <- cbad", "abcd <- dbca"};
        {
            cg::einsum("abcd <- ae ; ebcd", 1.0, &R_ijkl, 1.0, F_ae_tilde, T_iajbkcld_[ijkl]);
            cg::einsum("abcd <- be ; aecd", 1.0, &R_ijkl, 1.0, F_ae_tilde, T_iajbkcld_[ijkl]);
            cg::einsum("abcd <- ce ; abed", 1.0, &R_ijkl, 1.0, F_ae_tilde, T_iajbkcld_[ijkl]);
            cg::einsum("abcd <- de ; abce", 1.0, &R_ijkl, 1.0, F_ae_tilde, T_iajbkcld_[ijkl]);

            Tensor<double, 4> R_buf("R_single", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> alpha_mijk("alpha_mijk", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            for (int i_idx = 0; i_idx < FOUR; ++i_idx) {
                R_buf.zero();
                for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                    if (!T_mijk_present[i_idx][m_ijkl]) continue;
                    const auto T_mijk_view = T_mijk_complement[i_idx](m_ijkl, All, All, All, All);
                    cg::axpy(-F_mi_tilde_list[i_idx](m_ijkl), T_mijk_view, &R_buf);
                    form_alpha_ijkl_into(T_mijk_view, alpha_mijk);
                    cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf, 0.5, E_eima_list[i_idx](m_ijkl, All, All), alpha_mijk);
                }

                if (i_idx == 0) {
                    cg::axpy(1.0, R_buf, &R_ijkl);
                } else {
                    cg::permute(cg::PermuteFormatString(single_flush_specs[i_idx]), 1.0, &R_ijkl, 1.0, R_buf);
                }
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

        // Local adaptation of Jiang (2026), Eqs. (83)--(85) and SI Eq. (S28).
        // Keep the self term in the target QNOs. Only other quadruplets need the XPNO round trip.
        std::array<double, 6> G_direct{}, G_exchange{};
        for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
            const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
            const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
            const int ok = ijkl_list[k_idx], ol = ijkl_list[l_idx];
            const int kl = i_j_to_ij_[ok][ol];

            // Defer the off-diagonal G_ij^{mn} terms to the kl-batched pass.
            const int kl_key = (ok > ol) ? ij_to_ji_[kl] : kl;
            std::vector<XpnoLadderTerm> g_terms;
            for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                const int m = lmos_ijkl[m_ijkl];
                for (int n_ijkl = 0; n_ijkl < nlmo_ijkl; ++n_ijkl) {
                    const int n = lmos_ijkl[n_ijkl];
                    const int mn = i_j_to_ij_[m][n];
                    const int mnkl = connected_quadruplet(quadruplet_key(m, n, ok, ol, naocc));
                    if (mn == -1 || mnkl == -1) continue;
                    const double g_val = (G_ijmn_list[i_idx * FOUR + j_idx])(m_ijkl, n_ijkl);
                    if (std::fabs(g_val) < 1.0e-18) continue;
                    if (mnkl == ijkl) {
                        // i <= j and k <= l. For i == j only the direct ordering occurs.
                        if (m > n)
                            G_exchange[ij_idx] += g_val;
                        else
                            G_direct[ij_idx] += g_val;
                        continue;
                    }
                    const int mn_key = (m > n) ? ij_to_ji_[mn] : mn;
                    const uint8_t perm_code = static_cast<uint8_t>((m > n ? 1 : 0) | (ok > ol ? 2 : 0));
                    g_terms.push_back({mn_key, mnkl, perm_code, g_val});
                }
            }
            if (!g_terms.empty()) {
                std::lock_guard<std::mutex> lock(xpno_task_locks[kl_key]);
                xpno_tasks[kl_key].push_back({ijkl, ij_idx, std::move(g_terms)});
            }
        }

        {
            Tensor<double, 4> R_buf("R_pair", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> R_buf_bacd("R_pair_bacd", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> W_tmp("W_pair_tmp", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> W_a("F_ie_Wa", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
            Tensor<double, 4> U_b("F_ie_Ub", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);

            for (int ij_idx = 0; ij_idx < 6; ++ij_idx) {
                const auto& [i_idx, j_idx] = ijkl_pair_idx[ij_idx];
                const auto& [k_idx, l_idx] = ijkl_pair_idx_complement[ij_idx];
                const int oi = ijkl_list[i_idx], oj = ijkl_list[j_idx], ok = ijkl_list[k_idx], ol = ijkl_list[l_idx];

                // H_ef^{ab}: SI Eq. (S29) via contiguous Einsums cg::einsum.
                const char* t4_src = quadruples_perm_order(oi, oj, ok, ol);
                if (t4_src != quadruple_perm_labels_[0]) {
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + t4_src),
                                0.0, &W_tmp, 1.0, T_iajbkcld_[ijkl]);
                }
                const auto& T_ijkl = t4_src == quadruple_perm_labels_[0] ? T_iajbkcld_[ijkl] : W_tmp;
                cg::einsum("abcd <- efab ; efcd", 0.0, &R_buf, 1.0, H_efab, T_ijkl);

                // A_ej^{ab} contribution to canonical Eq. (50), local SI Eq. (S20).
                // Read T_ikl and T_jkl directly from T_mni_list (already QNO-projected).
                if (connected_triplet(i_j_k_to_ijk_, triplet_key(oi, ok, ol, naocc)) != -1) {
                    auto T_ikl = T_mni_list[l_idx](occupied_domain_positions[i_idx],
                                                   occupied_domain_positions[k_idx], All, All, All);
                    cg::einsum("abcd <- eab ; ecd", 1.0, &R_buf, 1.0, A_ejab_list[j_idx], T_ikl);
                }
                if (connected_triplet(i_j_k_to_ijk_, triplet_key(oj, ok, ol, naocc)) != -1) {
                    auto T_jkl = T_mni_list[l_idx](occupied_domain_positions[j_idx],
                                                   occupied_domain_positions[k_idx], All, All, All);
                    cg::einsum("abcd <- eab ; ecd", 1.0, &R_buf, 1.0, A_ejba_list[i_idx], T_jkl);
                }

                // B_ij^{am} contribution to canonical Eq. (50), local SI Eq. (S21).
                // Accumulate the bacd-oriented term into shared R_buf_bacd.
                const auto& T_mkl = get_T_mij(k_idx, l_idx);
                cg::einsum("abcd <- ma ; mbcd", 1.0, &R_buf, -1.0, B_ijam_list[i_idx * FOUR + j_idx], T_mkl);
                cg::einsum("abcd <- ma ; mbcd", 0.0, &R_buf_bacd, -1.0, B_ijam_list[j_idx * FOUR + i_idx], T_mkl);

                // SI Eq. (S28): G_ij^{ij} T_ijkl^{abcd} + G_ij^{ji} T_ijkl^{bacd}.
                // Reuse the H orientation and the common bacd flush before spin projection.
                if (G_direct[ij_idx] != 0.0) cg::axpy(G_direct[ij_idx], T_ijkl, &R_buf);
                if (G_exchange[ij_idx] != 0.0) cg::axpy(G_exchange[ij_idx], T_ijkl, &R_buf_bacd);

                // F_ie^{ma}: SI Eq. (S27). Compute each distinct F_ie * T_mijk contraction ONCE into
                // W_a and U_b via Einsums cg::einsum (2x fewer FLOPs), then combine into R_buf
                // (-0.5 W_a - 1.0 U_b) and shared R_buf_bacd (-1.0 W_a - 0.5 U_b).
                {
                    constexpr std::array<const char*, 4> kFieSpecs = {
                        "", "xayz <- ea ; xeyz", "xyaz <- ea ; xyez", "xyza <- ea ; xyze"};
                    auto eval_f_ie_block = [&](int src_idx, int target_pos_idx, Tensor<double, 4>& out_abcd) {
                        int j_pos = 1, k_pos = 2, l_pos = 3;
                        for (int p = 0; p < 3; ++p) {
                            if (comp_pos[src_idx][p] == target_pos_idx) j_pos = p + 1;
                            else if (comp_pos[src_idx][p] == k_idx) k_pos = p + 1;
                            else l_pos = p + 1;
                        }
                        std::string out_lbl(4, ' ');
                        out_lbl[0] = 'b';
                        out_lbl[j_pos] = 'a';
                        out_lbl[k_pos] = 'c';
                        out_lbl[l_pos] = 'd';
                        W_tmp.zero();
                        const auto spec = cg::EinsumFormatString(kFieSpecs[j_pos]);
                        for (int m_ijkl = 0; m_ijkl < nlmo_ijkl; ++m_ijkl) {
                            if (!T_mijk_present[src_idx][m_ijkl]) continue;
                            cg::einsum(spec, 1.0, &W_tmp, 1.0,
                                       F_iema_list[src_idx](m_ijkl, All, All),
                                       T_mijk_complement[src_idx](m_ijkl, All, All, All, All));
                        }
                        cg::permute(cg::PermuteFormatString("abcd <- " + out_lbl), 0.0, &out_abcd, 1.0, W_tmp);
                    };
                    eval_f_ie_block(i_idx, j_idx, W_a);
                    eval_f_ie_block(j_idx, i_idx, U_b);

                    cg::axpy(-0.5, W_a, &R_buf);
                    cg::axpy(-1.0, U_b, &R_buf);
                    cg::axpy(-1.0, W_a, &R_buf_bacd);
                    cg::axpy(-0.5, U_b, &R_buf_bacd);
                }

                // I_eij^{mab} contribution to canonical Eq. (50), local SI Eq. (S30).
                cg::einsum("abcd <- meab ; mecd", 1.0, &R_buf, 0.5,
                           I_eijmab_list[i_idx * FOUR + j_idx], Z_mij_cached[k_idx * FOUR + l_idx]);

                // K_ijk^{amn}: SI Eq. (S32) via contiguous Einsums cg::einsum.
                const int lij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(ol, oi, oj, naocc)));
                const int kij_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(ok, oi, oj, naocc)));
                cg::einsum("abcd <- mnabc ; mnd", 1.0, &R_buf, 1.0, T_mni_list[k_idx], K_ijkamn_map.at(lij_perm_idx));
                cg::einsum("abcd <- mnabc ; mnd", 0.0, &W_tmp, 1.0, T_mni_list[l_idx], K_ijkamn_map.at(kij_perm_idx));
                cg::permute("abcd <- abdc", 1.0, &R_buf, 1.0, W_tmp);

                // L_ijk^{abm}: SI Eq. (S33). Both terms use contiguous Einsums cg::einsum via pre-transposed T_mi_T.
                const int ijk_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(oi, oj, ok, naocc)));
                const int ijl_perm_idx = static_cast<int>(ijk_to_ijkl_perm_idx.at(triplet_key(oi, oj, ol, naocc)));
                cg::einsum("abcd <- mab ; mcd", 1.0, &R_buf, -1.0, L_ijkabm_map.at(ijk_perm_idx), T_mi_list[l_idx]);
                cg::einsum("abcd <- mab ; mcd", 1.0, &R_buf, -1.0, L_ijkabm_map.at(ijl_perm_idx), T_mi_T_list[k_idx]);

                // M_ejk^{abc}: SI Eq. (S34) via contiguous Einsums cg::einsum, sharing R_buf_bacd.
                cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf, 1.0,
                           T_ij_list[j_idx * FOUR + i_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);
                cg::einsum("abcd <- ea ; ebcd", 1.0, &R_buf_bacd, 1.0,
                           T_ij_list[i_idx * FOUR + j_idx], M_ejkabc_list[k_idx * FOUR + l_idx]);

                // Flush combined bacd contributions (B_ji, F_ie, M_kl) once into R_buf.
                cg::permute("abcd <- bacd", 1.0, &R_buf, 1.0, R_buf_bacd);

                if (ij_idx == 0) {
                    cg::axpy(1.0, R_buf, &R_ijkl);
                } else {
                    cg::permute(cg::PermuteFormatString(pair_flush_specs[ij_idx]), 1.0, &R_ijkl, 1.0, R_buf);
                }
            }

            // The J contribution was produced pair-by-pair before the K/L/M banks;
            // add it in the historical final position to preserve accumulation order.
            cg::axpy(1.0, R_J_ijkl, &R_ijkl);
        }

        if (disk_qno_integrals_) {
            q_ov_ijkl_[ijkl] = Tensor<double, 3>(q_ov_ijkl_[ijkl].name(), 0, 0, 0);
            q_vv_ijkl_[ijkl] = Tensor<double, 3>(q_vv_ijkl_[ijkl].name(), 0, 0, 0);
        }

        // Eq. (62) is the only coupling from a frozen T4 to R4. Stream
        // one projection at a time, including replacements outside lmos_ijkl.
        if (!weak_fock[0].empty()) {
            Tensor<double, 4> T_proj;
            for (int p = 0; p < FOUR; ++p) {
                for (const auto& [m, f] : weak_fock[0][ijkl_list[p]]) {
                    auto src = ijkl_list;
                    src[p] = m;
                    const auto [u, v, w, x] = src;
                    const int q = domain_index(i_j_k_l_to_ijkl_, quadruplet_key(u, v, w, x, naocc));
                    if (q < 0 || !weak_quadruplets_[q]) continue;
                    const auto S = tensor_overlap(X_qno_[ijkl],
                        subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_[ijkl], lmoquadruplet_to_paos_[q]),
                        X_qno_[q]);
                    if (!T_proj.size()) T_proj = Tensor<double, 4>("T_nb_proj", nqno_ijkl, nqno_ijkl, nqno_ijkl, nqno_ijkl);
                    add_quadruplet_fock(proj4_tpl, T_iajbkcld_[q], S, quadruples_perm_order(u, v, w, x),
                                        -f, T_proj, R_ijkl);
                }
            }
        }

        // Jiang (2026), Eqs. (37)-(50). Project A-M before releasing the domain scratch.
        RHFSpinSpace<4>::transform<false>(R_ijkl, R_iajbkcld[ijkl].data());

    } // end ijkl
    } // end omp parallel

    // The deferred ladder owns its G coefficients. Release Eqs. (98)--(102)
    // before allocating any XPNO targets.
    delta_L_ijk_abm_list.clear();
    delta_M_ejk_abc_list.clear();
    timer_off("DLPNO-CCSDTQ : R4 domains");
    report_ccsdtq_phase("R4 domain contractions", phase_start, options_.get_int("PRINT"));

    // => Execute kl-batched XPNO hole-hole ladder pass (Eqs. (83)--(85)) via symbolic ComputeGraphs <= //
    constexpr std::array<const char*, 6> kPairFlushSpecs = {
        "abcd <- abcd", "abcd <- acbd", "abcd <- adbc",
        "abcd <- bcad", "abcd <- bdac", "abcd <- cdab"};
    constexpr std::array<const char*, 4> kMnKlPermSpecs = {
        "abcd <- abcd", "bacd <- abcd", "abdc <- abcd", "badc <- abcd"};
    std::array<std::mutex, 256> r4_locks;

    const auto xpno_pairs = xpno_pair_order(xpno_tasks, n_xpno_);
#pragma omp parallel num_threads(xpno_threads_)
    {
        DlpnoQuadProj4Graph xpno_fwd_tpl;
        DlpnoQuadProj4TransGraph xpno_back_tpl;
#pragma omp for schedule(dynamic, 1)
    for (size_t pair = 0; pair < xpno_pairs.size(); ++pair) {
        const int kl_key = xpno_pairs[pair].second;
        const auto& tasks = xpno_tasks[kl_key];
        if (tasks.empty()) continue;
        const auto& [k_lo, l_lo] = ij_to_i_j_[kl_key];
        const int nxpno = n_xpno_[kl_key];

        std::unordered_map<int, Tensor<double, 2>> S_xpno_qno_cache;
        auto get_S_xpno = [&](int dom) -> const Tensor<double, 2>& {
            const auto it = S_xpno_qno_cache.find(dom);
            if (it != S_xpno_qno_cache.end()) return it->second;
            auto S = tensor_overlap(X_xpno_[kl_key],
                                    subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[kl_key],
                                                            lmoquadruplet_to_paos_[dom]),
                                    X_qno_[dom]);
            return S_xpno_qno_cache.emplace(dom, std::move(S)).first->second;
        };

        // Stream each canonical mn source once per tile. Keep the four distinct
        // mn/kl orientations through the G_ijmn * T_mnkl sum and apply pair_flush
        // only after back-projecting each complete target.
        Tensor<double, 4> T_xpno("T_xpno", nxpno, nxpno, nxpno, nxpno);
        Tensor<double, 4> T_perm("T_perm", nxpno, nxpno, nxpno, nxpno);
        const size_t tile = xpno_tile_size(nxpno, memory_, nthread_);
        for (size_t first = 0; first < tasks.size(); first += tile) {
            const size_t last = std::min(first + tile, tasks.size());
            std::vector<Tensor<double, 4>> R_xpno;
            R_xpno.reserve(last - first);
            std::map<int, std::vector<std::pair<size_t, const XpnoLadderTerm*>>> by_source;
            for (size_t t = first; t < last; ++t) {
                R_xpno.emplace_back("R_xpno", nxpno, nxpno, nxpno, nxpno);
                R_xpno.back().zero();
                for (const auto& term : tasks[t].terms)
                    by_source[term.mn_key].emplace_back(t - first, &term);
            }
            for (const auto& [mn, terms] : by_source) {
                const auto& [m_lo, n_lo] = ij_to_i_j_[mn];
                const int mnkl = terms.front().second->mnkl;
                const char* ord = quadruples_perm_order(m_lo, n_lo, k_lo, l_lo);
                if (ord == quadruple_perm_labels_[0]) {
                    xpno_fwd_tpl.run(T_iajbkcld_[mnkl], get_S_xpno(mnkl), T_xpno);
                } else {
                    xpno_fwd_tpl.run(T_iajbkcld_[mnkl], get_S_xpno(mnkl), T_perm);
                    cg::permute(cg::PermuteFormatString(std::string("abcd <- ") + ord), &T_xpno, T_perm);
                }
                for (const auto& [t, term] : terms)
                    cg::permute(cg::PermuteFormatString(kMnKlPermSpecs[term->perm_code]),
                                1.0, &R_xpno[t], term->g_val, T_xpno);
            }
            for (size_t t = first; t < last; ++t) {
                const auto& task = tasks[t];
                const int target = task.target_ijkl;
                const int nqno_target = n_qno_[target];
                Tensor<double, 4> R_qno_raw("R_qno_raw", nqno_target, nqno_target, nqno_target, nqno_target);
                xpno_back_tpl.run(R_xpno[t - first], get_S_xpno(target), R_qno_raw);
                // Apply the occupied-pair permutation before projecting its virtual
                // image (Eqs. 83-85). Only the final packed addition needs the lock.
                if (!R_iajbkcld[target].size()) continue;
                Tensor<double, 1> delta("XPNO contribution", R_iajbkcld[target].size());
                if (task.ij_idx == 0) {
                    RHFSpinSpace<4>::transform<false>(R_qno_raw, delta.data());
                } else {
                    Tensor<double, 4> R_qno_flushed("R_qno_flushed", nqno_target, nqno_target, nqno_target, nqno_target);
                    cg::permute(cg::PermuteFormatString(kPairFlushSpecs[task.ij_idx]), 0.0, &R_qno_flushed, 1.0, R_qno_raw);
                    RHFSpinSpace<4>::transform<false>(R_qno_flushed, delta.data());
                }
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(target) & 255]);
                cg::axpy(1.0, delta, &R_iajbkcld[target]);
            }
        }
    }
    } // end omp parallel
    report_ccsdtq_phase("XPNO ladder", phase_start, options_.get_int("PRINT"));
}

void DLPNOCCSDTQ::lccsdtq_iterations() {

    const int naocc = i_j_to_ij_.size();
    const int n_lmo_pairs = ij_to_i_j_.size();
    const int n_lmo_triplets = ijk_to_i_j_k_.size();
    const int n_lmo_quadruplets = ijkl_to_i_j_k_l_.size();
    const auto t3_fock = frozen_fock_neighbors(weak_triplets_, options_.get_double("F_CUT_T"));
    const auto t4_fock = frozen_fock_neighbors(weak_quadruplets_, options_.get_double("F_CUT_Q"));

    // Thread and OMP Parallel Info
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // => Initialize Residuals and Amplitude <= //

    std::vector<Tensor<double, 1>> R_ia(naocc);
    std::vector<Tensor<double, 2>> Rn_iajb(n_lmo_pairs);
    std::vector<Tensor<double, 2>> R_iajb(n_lmo_pairs), R2_from_T4(n_lmo_pairs);
    std::vector<Tensor<double, 3>> R_iajbkc(n_lmo_triplets);
    std::vector<Tensor<double, 1>> R_iajbkcld(n_lmo_quadruplets);

    for (int i = 0; i < naocc; ++i) {
        int ii = i_j_to_ij_[i][i];
        R_ia[i] = Tensor<double, 1>("R_ia", n_pno_[ii]);
        R_ia[i].zero();
    }

    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R2_from_T4[ij] = Tensor<double, 2>("R2 from T4", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij] = Tensor<double, 2>("R_iajb", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij].zero();
        Rn_iajb[ij] = Tensor<double, 2>("Rn_iajb", n_pno_[ij], n_pno_[ij]);
        Rn_iajb[ij].zero();
    }

    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
        int ijk = sorted_triplets_[ijk_sorted];
        if (weak_triplets_[ijk]) continue;
        R_iajbkc[ijk] = Tensor<double, 3>("R_iajbkc", n_tno_[ijk], n_tno_[ijk], n_tno_[ijk]);
    }

    for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
        int ijkl = sorted_quadruplets_[ijkl_sorted];
        if (weak_quadruplets_[ijkl]) continue;
        R_iajbkcld[ijkl] = Tensor<double, 1>("R_iajbkcld", RHFSpinSpace<4>::size(n_qno_[ijkl]));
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
    // Eric Fowler (Georgia Tech) suggested 3:1 T1/T2. Generalize the
    // staggering of Matthews & Stanton (2015), Figs. 3-4, with the full
    // step last per Matthews, Mol. Phys. (2020), Sec. 2.4. One DIIS per cycle.
    JacobiSecant history;
    const auto Fia = projected_fock(F_lmo_pao_);
    // Jiang Eq. (80) contains bare integrals and T3 only. Refresh this
    // source after DIIS and every T3 update (Matthews & Stanton 2015, Figs. 3-4).
    auto R1_from_T3 = R_ia;
    const int singles_per_triple = t1_per_t2_ * ccsdtq_microiterations_;
    const int n_microiterations = singles_per_triple * t3_per_t4_;
    
    ScopedPsioFile diis_file;
    std::unique_ptr<DIISManager> disk_diis;
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_lccsdtq_diis");
    for (int i = 0; i < naocc; ++i) diis.add_pair(T_ia_[i], R_ia[i]);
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
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk)
            if (!weak_triplets_[ijk])
                diis.add_prefix(T_iajbkc_[ijk], R_iajbkc[ijk], RHFSpinSpace<3>::size(n_tno_[ijk]));
    }
    if (extrapolate_t4_) {
        for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl)
            if (!weak_quadruplets_[ijkl])
                diis.add_prefix(T_iajbkcld_[ijkl], R_iajbkcld[ijkl], R_iajbkcld[ijkl].size());
    }
    if (in_core_diis_) {
        diis.finalize();
    } else {
        if (!psio_->open_check(PSIF_LIBDIIS)) diis_file.open(psio_, PSIF_LIBDIIS, PSIO_OPEN_NEW, false);
        disk_diis = std::make_unique<DIISManager>(
            options_.get_int("DIIS_MAX_VECS"), "LCCSDTQ DIIS", DIISManager::RemovalPolicy::LargestError,
            DIISManager::StoragePolicy::OnDisk);
    }

    // Adaptive damping history persisted across macroiterations for each orbital/pair/triplet/quadruplet.
    // Initialized to +inf so iteration 1 takes an undamped step; subsequent updates damp a block
    // only when its RMS residual increases relative to its previous update.
    constexpr double kInfRms = std::numeric_limits<double>::infinity();
    std::vector<double> R_ia_rms(naocc, kInfRms);
    std::vector<double> R_iajb_rms(n_lmo_pairs, kInfRms);
    std::vector<double> R_iajbkc_rms(n_lmo_triplets, kInfRms);
    std::vector<double> R_iajbkcld_rms(n_lmo_quadruplets, kInfRms);

    const bool check_extrapolate = nested_quads_ || dynamic_damping_ || diis_max_rank_ < 4;
    while (true) {
        // One complete, undamped residual evaluation at the accepted state.
        // Do not advance the Jacobi, damping or Pulay history during this check.
        const bool verify = e_converged && r_converged;
        if (verify && !check_extrapolate) break;
        const auto time_start = std::chrono::steady_clock::now();

        for (int miter = verify ? n_microiterations - 1 : 0; miter < n_microiterations; ++miter) {
            bool reuse_trial = false;
            const bool update_t3 = verify || (nested_quads_ ? (miter + 1) % singles_per_triple == 0 : miter == 0);
            const bool update_t4 = verify || (nested_quads_ ? miter + 1 == n_microiterations : miter == 0);

            // Project T1 into the pair, triplet, and quadruplet virtual spaces.
            project_t1();
            // The TNO projection of singles enters R2 and higher. A singles-only
            // step uses the cached T3 -> R1 contribution (Matthews 2020, Sec. 2.4).
            if (!miter || (miter + 1) % t1_per_t2_ == 0 || update_t3) project_triples_amplitudes(verify || !miter);

            if (update_t4) {
#pragma omp parallel for schedule(dynamic, 1)
                for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                    int ijkl = sorted_quadruplets_[ijkl_sorted];
                    if (weak_quadruplets_[ijkl]) continue;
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
            }

            // T1-dress integrals and Fock matrices
            t1_ints();
            t1_fock();

            // project_triples_amplitudes spin adapts and de-adapts T3 in place after DIIS.
            // spin-adapt and then de-adapt quadruples amplitudes in-place via fused S4 orbit projector
            // Project after DIIS, before even the first lower-rank use of T4.
            if (verify || miter == 0) {
        #pragma omp parallel for schedule(dynamic, 1)
                for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                    const int ijkl = sorted_quadruplets_[ijkl_sorted];
                    if (weak_quadruplets_[ijkl]) continue;
                    quadruples_spin_project_inplace(T_iajbkcld_[ijkl]);
                }
            }

            // compute quadruples amplitude
            timer_on("DLPNO-CCSDTQ : R_iajbkcld");
            if (update_t4) {
                compute_quadruples_residual(R_iajbkcld, t4_fock);

                // Update quadruples amplitude via per-thread symbolic DlpnoQuadUpdateGraph (DenominatorFusion).
                // Pass compute_norm = false since ||R||^2 is evaluated above prior to damping.
                // Matthews (2020), Eqs. (20)-(26), (28)-(30). Measure the
                // undamped output before DIIS. Replaying -alpha times the same
                // Jacobi increment avoids a second bank of high-rank amplitudes.
                const bool damp = dynamic_damping_ && !verify;
                double input = 0.0, fraction = 0.0;
                for (int trial = 0; trial <= int(damp); ++trial) {
                    if (damp) {
                        // Eqs. (29)-(30): feed D3^-1 R3[T4] through the existing
                        // spin-adapted T3 -> R1,R2 maps, using the idle R3 storage.
                        add_t4_to_triples_residual(R_iajbkc, {}, true);
                        U_iajbkc_.swap(R_iajbkc);
                        compute_R_ia_triples(R_ia, R_ia_buffer);
                        compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer, true);
                        U_iajbkc_.swap(R_iajbkc);
                        // Add the direct Q4,2 numerator. The first lower step may
                        // already have built it for this input T4 (Jiang Eq. 93).
                        if (trial || miter < t1_per_t2_) {
                            for (auto& R : R2_from_T4) R.zero();
                            add_t4_to_doubles_residual(R2_from_T4, R_iajb_buffer);
                        }
                        for (const auto& [i, j] : ij_to_i_j_strong_) {
                            const int ij = i_j_to_ij_[i][j];
                            cg::axpy(1.0, R2_from_T4[ij], &R_iajb[ij]);
                        }
                        const double A = partial_energy(R_ia, R_iajb, Fia);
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
                    r_curr4 = 0.0;
    #pragma omp parallel reduction(max : r_curr4)
                    {
                        DlpnoQuadUpdateGraph q4_upd_tpl(false);
    #pragma omp for schedule(dynamic, 1)
                        for (int ijkl_sorted = 0; ijkl_sorted < n_lmo_quadruplets; ++ijkl_sorted) {
                            const int ijkl = sorted_quadruplets_[ijkl_sorted];
                            if (weak_quadruplets_[ijkl]) continue;
                            const auto& [i, j, k, l] = ijkl_to_i_j_k_l_[ijkl];
                            const int nqno = n_qno_[ijkl];

                            const double nqno_sq = static_cast<double>(nqno) * nqno;
                            // Eq. (28) of Matthews and Stanton. B preserves the Frobenius
                            // norm. Reconstruct only this worker's block for the Jacobi graph.
                            if (!R_iajbkcld[ijkl].size()) continue;
                            Tensor<double, 4> R4("R4", nqno, nqno, nqno, nqno);
                            RHFSpinSpace<4>::transform<true>(R4, R_iajbkcld[ijkl].data());
                            const double residual_rms = std::sqrt(cg::dot(R_iajbkcld[ijkl], R_iajbkcld[ijkl])) / nqno_sq;
                            if (verify) {
                                r_curr4 = std::max(r_curr4, std::isfinite(residual_rms) ? residual_rms : std::numeric_limits<double>::infinity());
                                continue;
                            }
                            const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k) + F_lmo_(l, l);
                            const double alpha = (fabs(residual_rms) > fabs(R_iajbkcld_rms[ijkl]))
                                                     ? quadruples_damping_ratio_
                                                     : 0.0;
                            const double step = damp ? (trial ? -fraction : 1.0) : 1.0 - alpha;
                            const double inv_scale = 1.0 / step;
                            const double f_occ_quarter = 0.25 * f_occ_sum;
                            RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(nqno)});
                            double min_e = std::numeric_limits<double>::infinity();
                            bool finite_e = std::isfinite(f_occ_sum);
                            for (int a = 0; a < nqno; ++a) {
                                const double ea = e_qno_[ijkl](a) - f_occ_quarter;
                                finite_e = finite_e && std::isfinite(ea);
                                min_e = std::min(min_e, ea);
                                e_shift(a) = ea * inv_scale;
                            }
                            if (finite_e && 4.0 * min_e > 1.0e-12) {
                                q4_upd_tpl.run(R4, e_shift, T_iajbkcld_[ijkl]);
                            } else {
                                for (int a = 0; a < nqno; ++a) {
                                    const double da = e_qno_[ijkl](a) - f_occ_sum;
                                    for (int b = 0; b < nqno; ++b) {
                                        const double dab = da + e_qno_[ijkl](b);
                                        for (int c = 0; c < nqno; ++c) {
                                            const double dabc = dab + e_qno_[ijkl](c);
                                            for (int d = 0; d < nqno; ++d) {
                                                const double denom = dabc + e_qno_[ijkl](d);
                                                if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                                    T_iajbkcld_[ijkl](a, b, c, d) -=
                                                        step * R4(a, b, c, d) / denom;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            R_iajbkcld_rms[ijkl] = residual_rms;
                            r_curr4 = std::max(r_curr4, std::isfinite(R_iajbkcld_rms[ijkl]) ? R_iajbkcld_rms[ijkl] : std::numeric_limits<double>::infinity());
                        }
                    }
                }
            }
            timer_off("DLPNO-CCSDTQ : R_iajbkcld");

            // compute triples amplitude
            timer_on("DLPNO-CCSDTQ : R_iajbkc");
            if (update_t3) {
                // form_T_mnk();
                add_t4_to_triples_residual(R_iajbkc, t3_fock);

                // spin adapt and then de-adapt triples residual (in-place to keep DIIS buffer addresses stable)
        #pragma omp parallel for schedule(dynamic, 1)
                for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                    int ijk = sorted_triplets_[ijk_sorted];
                    if (weak_triplets_[ijk]) continue;
                    auto R_proj = triples_spin_desummation(triples_spin_summation(R_iajbkc[ijk]));
                    cg::axpby(1.0, R_proj, 0.0, &R_iajbkc[ijk]);
                }

                // Update triples amplitude via per-thread symbolic DlpnoTripletUpdateGraph (DenominatorFusion).
                r_curr3 = 0.0;
#pragma omp parallel reduction(max : r_curr3)
                {
                    DlpnoTripletUpdateGraph t3_upd_tpl;
#pragma omp for schedule(dynamic, 1)
                    for (int ijk_sorted = 0; ijk_sorted < n_lmo_triplets; ++ijk_sorted) {
                        const int ijk = sorted_triplets_[ijk_sorted];
                        if (weak_triplets_[ijk]) continue;
                        const auto& [i, j, k] = ijk_to_i_j_k_[ijk];
                        const int ntno = n_tno_[ijk];
                        const double rms = tensor_rms(R_iajbkc[ijk]);
                        if (verify) {
                            r_curr3 = std::max(r_curr3, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                            continue;
                        }
                        const double alpha = (fabs(rms) > fabs(R_iajbkc_rms[ijk])) ? quadruples_damping_ratio_ : 0.0;
                        const double inv_scale = 1.0 / (1.0 - alpha);
                        const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j) + F_lmo_(k, k);
                        const double f_occ_third = f_occ_sum / 3.0;
                        RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(ntno)});
                        double min_e = std::numeric_limits<double>::infinity();
                        bool finite_e = std::isfinite(f_occ_sum);
                        for (int a_ijk = 0; a_ijk < ntno; ++a_ijk) {
                            const double ea = e_tno_[ijk](a_ijk) - f_occ_third;
                            finite_e = finite_e && std::isfinite(ea);
                            min_e = std::min(min_e, ea);
                            e_shift(a_ijk) = ea * inv_scale;
                        }
                        if (finite_e && 3.0 * min_e > 1.0e-12) {
                            t3_upd_tpl.run(R_iajbkc[ijk], e_shift, T_iajbkc_[ijk]);
                        } else {
                            for (int a_ijk = 0; a_ijk < ntno; ++a_ijk) {
                                const double ea = e_tno_[ijk](a_ijk) - f_occ_sum;
                                for (int b_ijk = 0; b_ijk < ntno; ++b_ijk) {
                                    const double eab = ea + e_tno_[ijk](b_ijk);
                                    for (int c_ijk = 0; c_ijk < ntno; ++c_ijk) {
                                        const double denom = eab + e_tno_[ijk](c_ijk);
                                        if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                            T_iajbkc_[ijk](a_ijk, b_ijk, c_ijk) -=
                                                (1.0 - alpha) * R_iajbkc[ijk](a_ijk, b_ijk, c_ijk) / denom;
                                        }
                                    }
                                }
                            }
                        }
                        U_iajbkc_[ijk] = triples_spin_summation(T_iajbkc_[ijk]);

                        R_iajbkc_rms[ijk] = rms;
                        r_curr3 = std::max(r_curr3, std::isfinite(R_iajbkc_rms[ijk]) ? R_iajbkc_rms[ijk] : std::numeric_limits<double>::infinity());
                    }
                }
            }
            timer_off("DLPNO-CCSDTQ : R_iajbkc");

            // compute doubles amplitude
            if ((miter + 1) % t1_per_t2_ == 0) {
                timer_on("DLPNO-CCSDTQ : R_iajb");
                // Compute the CCSDT residual on every doubles step. Only the bare
                // Eq. (93) contribution stays fixed from the T4 update until DIIS.
                DLPNOCCSDT::compute_R_iajb_triples(R_iajb, Rn_iajb, R_iajb_buffer);
                // Seed Eq. (93) after DIIS and refresh whenever T4 changes.
                if (!reuse_trial && (miter + 1 == t1_per_t2_ || update_t4)) {
                    auto phase_start = std::chrono::steady_clock::now();
                    for (auto& block : R2_from_T4) block.zero();
                    add_t4_to_doubles_residual(R2_from_T4, R_iajb_buffer);
                    report_ccsdtq_phase("T4 -> R2", phase_start, options_.get_int("PRINT"));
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
                    cg::axpy(1.0, R2_from_T4[ij], &R_iajb[ij]);
                    const double rms = tensor_rms(R_iajb[ij]);
                    if (verify) {
                        r_curr2 = std::max(r_curr2, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                        continue;
                    }
                    double alpha = (fabs(rms) > fabs(R_iajb_rms[ij])) ? quadruples_damping_ratio_ : 0.0;

                    for (int a_ij = 0; a_ij < n_pno_[ij]; ++a_ij) {
                        for (int b_ij = 0; b_ij < n_pno_[ij]; ++b_ij) {
                            const double denom = e_pno_[ij](a_ij) + e_pno_[ij](b_ij) - F_lmo_(i, i) - F_lmo_(j, j);
                            if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                T_iajb_[ij](a_ij, b_ij) -= (1.0 - alpha) * R_iajb[ij](a_ij, b_ij) / denom;
                            }
                        }
                    }
                    cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij], 2.0, T_iajb_[ij]);
                    cg::permute("ab <- ba", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);

                    R_iajb_rms[ij] = rms;
                    r_curr2 = std::max(r_curr2, std::isfinite(R_iajb_rms[ij]) ? R_iajb_rms[ij] : std::numeric_limits<double>::infinity());
                }
                timer_off("DLPNO-CCSDTQ : R_iajb");
            }

            // compute singles amplitude
            timer_on("DLPNO-CCSDTQ : R_ia");
            DLPNOCCSD::compute_R_ia(R_ia, R_ia_buffer);
            if (miter == 0 || update_t3) compute_R_ia_triples(R1_from_T3, R_ia_buffer);
            for (int i = 0; i < naocc; ++i) cg::axpy(1.0, R1_from_T3[i], &R_ia[i]);

            // Update singles amplitude
            r_curr1 = 0.0;
    #pragma omp parallel for reduction(max : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                int ii = i_j_to_ij_[i][i];
                const double rms = tensor_rms(R_ia[i]);
                if (verify) {
                    r_curr1 = std::max(r_curr1, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                    continue;
                }
                double alpha = (fabs(rms) > fabs(R_ia_rms[i])) ? quadruples_damping_ratio_ : 0.0;

                for (int a_ii = 0; a_ii < n_pno_[ii]; ++a_ii) {
                    const double denom = e_pno_[ii](a_ii) - F_lmo_(i, i);
                    if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                        T_ia_[i](a_ii) -= (1.0 - alpha) * R_ia[i](a_ii) / denom;
                    }
                }
                R_ia_rms[i] = rms;
                r_curr1 = std::max(r_curr1, std::isfinite(R_ia_rms[i]) ? R_ia_rms[i] : std::numeric_limits<double>::infinity());
            }
            timer_off("DLPNO-CCSDTQ : R_ia");

        } // end miter

        if (verify) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3, r_curr4});
            const double tolerance = options_.get_double("R_CONVERGENCE");
            outfile->Printf("    DLPNO-CCSDTQ final-state maximum RMS = %.3e\n", residual);
            if (residual < tolerance) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("DLPNO-CCSDTQ", max_iteration, tolerance, residual, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        auto phase_start = std::chrono::steady_clock::now();
        // DIIS Extrapolation (strictly in the small CC PNO space; large-space T2 is lifted after DIIS
        // solely for the completed energy).
        // Pulay DIIS: in-core ComputeGraph DIIS directly on T1--T4 when memory permits,
        // chunked OnDisk DIIS fallback otherwise.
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
        if (extrapolate_t4_) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl)
                if (!weak_quadruplets_[ijkl]) RHFSpinSpace<4>::in_place(T_iajbkcld_[ijkl], false);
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
        if (extrapolate_t4_) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijkl = 0; ijkl < n_lmo_quadruplets; ++ijkl)
                if (!weak_quadruplets_[ijkl]) RHFSpinSpace<4>::in_place(T_iajbkcld_[ijkl], true);
        }
        if (schur_) lift_doubles(T_iajb_, T_iajb_large_);

        report_ccsdtq_phase("DIIS", phase_start, options_.get_int("PRINT"));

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
            cg::einsum("a <- ap ; p", &tia_temp, stored_pno_overlap(ij_idx, i_j_to_ij_[i][i]), T_ia_[i]);
            cg::einsum("b <- bp ; p", &tjb_temp, stored_pno_overlap(ij_idx, i_j_to_ij_[j][j]), T_ia_[j]);
            cg::einsum("ab <- a ; b", 1.0, &tau, 1.0, tia_temp, tjb_temp);

            double e_ij = cg::dot(tau, L_iajb_[ij]);
            
            e_curr += e_ij;
            if (i_j_to_ij_strong_[i][j] == -1) e_weak += e_ij;
        }

        e_curr += 2.0 * singles_fock_energy(T_ia_, Fia);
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

        if (!(e_converged && r_converged) && iteration > max_iteration) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3, r_curr4});
            throw ConvergenceError<int>("DLPNO-CCSDTQ", max_iteration,
                                        options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : residual, __FILE__, __LINE__);
        }
    }
}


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
    const double e_ccsdtq_corr =
        e_lccsdtq_ + screened_cc_contribution(de_lccsdt_q_screened_, frozen_t4_energy_) +
        screened_cc_contribution(de_lccsd_t_screened_, frozen_t3_energy_) + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double e_ccsdtq_total = e_scf + e_ccsdtq_corr;

    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    set_scalar_variable("CCSDTQ CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CCSDTQ TOTAL ENERGY", e_ccsdtq_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdtq_total);
    set_scalar_variable("Q CORRECTION ENERGY",
                        e_ccsdtq_total - variables_.at("CCSDT TOTAL ENERGY"));

    print_results();

    return e_ccsdtq_total;
}

void DLPNOCCSDTQ::print_results() {
    const int naocc = i_j_to_ij_.size();
    double t1_diagnostic = 0.0;
#pragma omp parallel for reduction(+ : t1_diagnostic)
    for (int i = 0; i < naocc; ++i) {
        t1_diagnostic += cg::dot(T_ia_[i], T_ia_[i]);
    }
    t1_diagnostic = std::sqrt(t1_diagnostic / (2.0 * naocc));
    outfile->Printf("\n  T1 Diagnostic: %8.8f \n", t1_diagnostic);
    set_scalar_variable("CC T1 DIAGNOSTIC", t1_diagnostic);

    const double total_correlation = variables_.at("CCSDTQ CORRELATION ENERGY");
    const double total_energy = variables_.at("CCSDTQ TOTAL ENERGY");
    const double ccsdtq_minus_ccsdt = total_energy - variables_.at("CCSDT TOTAL ENERGY");
    const double ccsdtq_minus_ccsdt_q = total_energy - variables_.at("CCSDT(Q) TOTAL ENERGY");

    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSDTQ Correlation Energy: %16.12f \n", total_correlation);
    outfile->Printf("    LCCSDTQ Correlation Energy:           %16.12f \n", e_lccsdtq_);
    outfile->Printf("    Applied screened triplets:           %16.12f \n", screened_cc_contribution(de_lccsd_t_screened_, frozen_t3_energy_));
    outfile->Printf("    Applied screened quadruplets:        %16.12f \n", screened_cc_contribution(de_lccsdt_q_screened_, frozen_t4_energy_));
    outfile->Printf("    CCSDTQ - CCSDT Energy:                %16.12f \n", ccsdtq_minus_ccsdt);
    outfile->Printf("    CCSDTQ - CCSDT(Q) Energy:             %16.12f \n", ccsdtq_minus_ccsdt_q);
    outfile->Printf("\n\n  @Total DLPNO-CCSDTQ Energy: %16.12f \n", total_energy);
}

} // namespace dlpno
} // namespace psi
