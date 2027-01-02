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

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

using namespace einsums;
namespace cg = einsums::compute_graph;

DLPNOMP2::DLPNOMP2(SharedWavefunction ref_wfn, Options& options) : DLPNO(ref_wfn, options) {}
DLPNOMP2::~DLPNOMP2() {}

DLPNO::LMP2Overlaps DLPNO::lmp2_neighbors() const {
    const int naocc = i_j_to_ij_.size();
    const double F_CUT = options_.get_double("F_CUT");
    SparseMap neighbors(naocc);
    // Both ij and ji use these overlaps. Keep the union if F_ik and F_ki straddle the cutoff.
    for (int i = 0; i < naocc; ++i) {
        for (int k = 0; k < naocc; ++k) {
            if (i != k && (std::fabs(F_lmo_(i, k)) > F_CUT || std::fabs(F_lmo_(k, i)) > F_CUT))
                neighbors[i].push_back(k);
        }
    }

    LMP2Overlaps couplings(ij_to_i_j_.size());
    for (size_t ij = 0; ij < ij_to_i_j_.size(); ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i > j) continue;
        for (const int k : merge_lists(neighbors[i], neighbors[j])) {
            const bool couple_i = i != k && (std::fabs(F_lmo_(i, k)) > F_CUT || std::fabs(F_lmo_(k, i)) > F_CUT);
            const bool couple_j = j != k && (std::fabs(F_lmo_(k, j)) > F_CUT || std::fabs(F_lmo_(j, k)) > F_CUT);
            const int kj = couple_i ? i_j_to_ij_[k][j] : -1;
            const int ik = couple_j ? i_j_to_ij_[i][k] : -1;
            if (kj != -1 || ik != -1) couplings[ij].push_back({k, kj, ik, {}, {}});
        }
    }
    return couplings;
}

void DLPNO::compute_lmp2_overlaps(LMP2Overlaps& couplings, const std::vector<Tensor<double, 2>>& X) const {
    OmpFirstError overlap_error;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t ij = 0; ij < couplings.size(); ++ij) {
        if (couplings[ij].empty() || overlap_error.has_error()) continue;
        try {
            const auto [i, j] = ij_to_i_j_[ij];
            std::vector<std::pair<int, Tensor<double, 2>*>> overlaps;
            for (auto& [k, kj, ik, S_ij_kj, S_ij_ik] : couplings[ij]) {
                if (kj != -1) overlaps.emplace_back(kj, &S_ij_kj);
                if (ik != -1 && (i != j || kj == -1)) overlaps.emplace_back(ik, &S_ij_ik);
            }
            project_pno_row(ij, X, overlaps);
        } catch (const std::exception& e) {
            overlap_error.record("LMP2 overlap pair " + std::to_string(ij), e);
        } catch (...) {
            overlap_error.record_unknown("LMP2 overlaps");
        }
    }
    overlap_error.rethrow_if_failed();
}

// R_ij -= sum_k [F_ik S_ij,kj T_kj S_ij,kj^T + F_kj S_ij,ik T_ik S_ij,ik^T] (Eq. 13).
void DLPNO::add_lmp2_couplings(int ij, double F_CUT, const LMP2Overlaps& couplings,
                               const std::vector<Tensor<double, 2>>& T, Tensor<double, 2>& R) const {
    const auto [i, j] = ij_to_i_j_[ij];
    const bool reverse = i > j;
    // The ij and ji PNO frames coincide. Exchange the two overlaps, keeping T directed.
    for (const auto& [k, kj, ik, S_ij_kj, S_ij_ik] : couplings[reverse ? ij_to_ji_[ij] : ij]) {
        if ((reverse ? ik : kj) != -1 && std::fabs(F_lmo_(i, k)) > F_CUT) {
            const auto& S = reverse ? S_ij_ik : S_ij_kj;
            if (S.size()) {
                const auto ST = tensor_gemm<false, false>(S, T[i_j_to_ij_[k][j]]);
                cg::gemm<false, true>(-F_lmo_(i, k), ST, S, 1.0, &R);
            }
        }
        if ((reverse ? kj : ik) != -1 && std::fabs(F_lmo_(k, j)) > F_CUT) {
            const auto& S = reverse || (i == j && kj != -1) ? S_ij_kj : S_ij_ik;
            if (S.size()) {
                const auto ST = tensor_gemm<false, false>(S, T[i_j_to_ij_[i][k]]);
                cg::gemm<false, true>(-F_lmo_(k, j), ST, S, 1.0, &R);
            }
        }
    }
}

void DLPNOMP2::lmp2_iterations(const LMP2Overlaps& couplings) {
    const int n_lmo_pairs = ij_to_i_j_.size();

    const double F_CUT = options_.get_double("F_CUT");
    outfile->Printf("\n  ==> Local MP2 <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));

    std::vector<Tensor<double, 2>> R_iajb(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        R_iajb[ij] = Tensor<double, 2>("Residual", n_pno_[ij], n_pno_[ij]);
        R_iajb[ij].zero();
    }

    int iteration = 0, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, r_curr = 0.0;
    bool e_converged = false, r_converged = false;
    size_t amplitude_words = 0;
    for (const auto& T : T_iajb_) amplitude_words = checked_add_size(amplitude_words, T.size());
    const int max_vecs = options_.get_int("DIIS_MAX_VECS");
    outfile->Printf("    Local MP2 T2 and R2                 : %8.3f [GiB]\n", 2 * amplitude_words * DOUBLES_TO_GIB);
    outfile->Printf("    Local MP2 DIIS history and solve   : %8.3f [GiB]\n\n",
                    diis_memory_words(amplitude_words, max_vecs) * DOUBLES_TO_GIB);
    DlpnoDiisGraph diis(max_vecs, "dlpno_lmp2_diis");
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        diis.add_pair(T_iajb_[ij], R_iajb[ij]);
    }
    diis.finalize();
    outfile->Printf("                     Corr. Energy    Delta E     Max R\n");

    while (!(e_converged && r_converged)) {
        // RMS of residual per LMO pair, for assessing convergence
        std::vector<double> R_iajb_rms(n_lmo_pairs, 0.0);

        // Calculate residuals from current amplitudes
#pragma omp parallel for schedule(static, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto& [i, j] = ij_to_i_j_[ij];

            R_iajb[ij].zero();

            for (int a = 0; a < n_pno_[ij]; ++a) {
                for (int b = 0; b < n_pno_[ij]; ++b) {
                    R_iajb[ij](a, b) = K_iajb_[ij](a, b) +
                                       (e_pno_[ij](a) + e_pno_[ij](b) - F_lmo_(i, i) - F_lmo_(j, j)) *
                                           T_iajb_[ij](a, b);
                }
            }

            add_lmp2_couplings(ij, F_CUT, couplings, T_iajb_, R_iajb[ij]);

            R_iajb_rms[ij] = tensor_rms(R_iajb[ij]);
        }

        // evaluate convergence using current amplitudes and residuals
        e_prev = e_curr;
        e_curr = compute_iteration_energy(R_iajb);
        r_curr = R_iajb_rms.empty() ? 0.0 : *std::max_element(R_iajb_rms.begin(), R_iajb_rms.end());
        if (!std::isfinite(e_curr) || !std::isfinite(r_curr)) {
            throw PSIEXCEPTION("Nonfinite DLPNO-MP2 energy or residual.");
        }

        r_converged = (fabs(r_curr) < options_.get_double("R_CONVERGENCE"));
        e_converged = (fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE"));

        // use residuals to get next amplitudes via per-thread symbolic DlpnoPairUpdateGraph (DenominatorFusion)
        OmpFirstError omp_err;
#pragma omp parallel
        {
            DlpnoPairUpdateGraph upd_tpl;
#pragma omp for schedule(static, 1)
            for (int ij = 0; ij < n_lmo_pairs; ++ij) {
                if (omp_err.has_error()) continue;
                try {
                    const auto& [i, j] = ij_to_i_j_[ij];
                    const int npno = n_pno_[ij];
                    const double f_occ_sum = F_lmo_(i, i) + F_lmo_(j, j);
                    const double f_occ_half = 0.5 * f_occ_sum;
                    RuntimeTensor<double> e_shift("e_shift", {static_cast<size_t>(npno)});
                    double min_e = std::numeric_limits<double>::infinity();
                    bool finite_denom = std::isfinite(f_occ_sum);
                    for (int a = 0; a < npno; ++a) {
                        const double d = e_pno_[ij](a) - f_occ_half;
                        if (!std::isfinite(d)) finite_denom = false;
                        e_shift(a) = d;
                        min_e = std::min(min_e, d);
                    }
                    if (!finite_denom) {
                        throw PSIEXCEPTION("Nonfinite orbital denominator in DLPNO-MP2 pair update.");
                    }
                    if (2.0 * min_e > 1.0e-12) {
                        upd_tpl.run(R_iajb[ij], e_shift, T_iajb_[ij]);
                    } else {
                        for (int a = 0; a < npno; ++a) {
                            const double ea = e_pno_[ij](a) - f_occ_sum;
                            for (int b = 0; b < npno; ++b) {
                                const double denom = ea + e_pno_[ij](b);
                                if (std::fabs(denom) > 1.0e-14) {
                                    T_iajb_[ij](a, b) -= R_iajb[ij](a, b) / denom;
                                }
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    omp_err.record("DLPNO-MP2 update ij=" + std::to_string(ij), e);
                } catch (...) {
                    omp_err.record_unknown("DLPNO-MP2 update ij=" + std::to_string(ij));
                }
            }
        }
        omp_err.rethrow_if_failed();

        // ComputeGraph Pulay DIIS extrapolation directly in-place on T_iajb_
        diis.step();

#pragma omp parallel for schedule(static, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            cg::permute("ab <- ab", 0.0, &Tt_iajb_[ij],  2.0, T_iajb_[ij]);
            cg::permute("ab <- ba", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);
        }

        outfile->Printf("  @LMP2 iter %3d: %16.12f %10.3e %10.3e\n", iteration, e_curr, e_curr - e_prev, r_curr);

        iteration++;

        if (!(e_converged && r_converged) && iteration >= max_iteration) {
            throw ConvergenceError<int>("DLPNO-MP2", max_iteration,
                                        options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : r_curr, __FILE__, __LINE__);
        }
    }

    e_lmp2_ = e_curr;

    e_lmp2_os_ = 0.0;
    for (size_t ij = 0; ij < T_iajb_.size(); ++ij) {
        e_lmp2_os_ += cg::dot(K_iajb_[ij], T_iajb_[ij]);
    }
    e_lmp2_ss_ = e_curr - e_lmp2_os_;

}

double DLPNOMP2::compute_iteration_energy(const std::vector<Tensor<double, 2>>& R_iajb) {
    double e_mp2 = 0.0;
    for (size_t ij = 0; ij < Tt_iajb_.size(); ++ij) {
        e_mp2 += cg::dot(K_iajb_[ij], Tt_iajb_[ij]);
        e_mp2 += cg::dot(R_iajb[ij], Tt_iajb_[ij]);
    }
    return e_mp2;
}

double DLPNOMP2::compute_energy_impl() {
    timer_on("DLPNO-MP2");

    print_header();

    timer_on("Setup Orbitals");
    setup_orbitals();
    timer_off("Setup Orbitals");

    timer_on("Overlap Ints");
    compute_overlap_ints();
    timer_off("Overlap Ints");

    timer_on("Dipole Ints");
    compute_dipole_ints();
    timer_off("Dipole Ints");

    timer_on("Sparsity");
    prep_sparsity(true, false);
    timer_off("Sparsity");

    timer_on("DF Ints");
    print_integral_sparsity();
    compute_metric();
    compute_qia();
    timer_off("DF Ints");

    timer_on("PNO Transform");
    pno_transform();
    timer_off("PNO Transform");

    timer_on("PNO Overlaps");
    auto couplings = lmp2_neighbors();
    compute_lmp2_overlaps(couplings, X_pno_);
    timer_off("PNO Overlaps");

    timer_on("LMP2");
    lmp2_iterations(couplings);
    timer_off("LMP2");

    print_results();

    timer_off("DLPNO-MP2");

    double e_scf = reference_wavefunction_->energy();
    double e_mp2_corr = e_lmp2_ + de_dipole_ + de_pno_total_;
    double e_mp2_corr_os = e_lmp2_os_ + 0.5 * de_dipole_ + de_pno_total_os_;
    double e_mp2_corr_ss = e_lmp2_ss_ + 0.5 * de_dipole_ + de_pno_total_ss_;
    double e_mp2_total = e_scf + e_mp2_corr;

    double sss = options_.get_double("MP2_SS_SCALE");
    double oss = options_.get_double("MP2_OS_SCALE");

    set_scalar_variable("MP2 CORRELATION ENERGY", e_mp2_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_mp2_corr);
    set_scalar_variable("MP2 TOTAL ENERGY", e_mp2_total);
    set_scalar_variable("CURRENT ENERGY", e_mp2_total);
    set_scalar_variable("DLPNO DIPOLE ENERGY", de_dipole_);

    set_scalar_variable("MP2 SINGLES ENERGY", 0.0);
    set_scalar_variable("MP2 DOUBLES ENERGY", e_mp2_corr);
    set_scalar_variable("MP2 SAME-SPIN CORRELATION ENERGY", e_mp2_corr_ss);
    set_scalar_variable("MP2 OPPOSITE-SPIN CORRELATION ENERGY", e_mp2_corr_os);
    set_scalar_variable("SCS-MP2 CORRELATION ENERGY", 6.0/5.0 * e_mp2_corr_os +
                                                      1.0/3.0 * e_mp2_corr_ss);
    set_scalar_variable("SCS-MP2 TOTAL ENERGY", e_scf +
                                                6.0/5.0 * e_mp2_corr_os +
                                                1.0/3.0 * e_mp2_corr_ss);
    set_scalar_variable("CUSTOM SCS-MP2 CORRELATION ENERGY", oss * e_mp2_corr_os +
                                                             sss * e_mp2_corr_ss);
    set_scalar_variable("CUSTOM SCS-MP2 TOTAL ENERGY", e_scf +
                                                       oss * e_mp2_corr_os +
                                                       sss * e_mp2_corr_ss);

    write_orbitals();
    return e_mp2_total;
}

void DLPNOMP2::print_header() {
    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                     DLPNO-MP2                 \n");
    outfile->Printf("                   by Zach Glick               \n");
    outfile->Printf("   --------------------------------------------\n\n");
    print_pno_convergence();
    outfile->Printf("  Detailed DLPNO thresholds and cutoffs:\n");
    outfile->Printf("    T_CUT_DO     = %6.3e \n", T_CUT_DO_);
    outfile->Printf("    T_CUT_PNO    = %6.3e \n", T_CUT_PNO_);
    outfile->Printf("    T_CUT_DO_IJ  = %6.3e \n", options_.get_double("T_CUT_DO_IJ"));
    outfile->Printf("    T_CUT_PRE    = %6.3e \n", options_.get_double("T_CUT_PRE"));
    outfile->Printf("    T_CUT_DO_PRE = %6.3e \n", options_.get_double("T_CUT_DO_PRE"));
    outfile->Printf("    T_CUT_MKN      = %6.3e \n", T_CUT_MKN_);
    outfile->Printf("    T_CUT_MKN_DIAG = %6.3e \n", T_CUT_MKN_DIAG_);
    outfile->Printf("    T_CUT_CLMO   = %6.3e \n", options_.get_double("T_CUT_CLMO"));
    outfile->Printf("    T_CUT_CPAO   = %6.3e \n", options_.get_double("T_CUT_CPAO"));
    outfile->Printf("    S_CUT        = %6.3e \n", options_.get_double("S_CUT"));
    outfile->Printf("    F_CUT        = %6.3e \n", options_.get_double("F_CUT"));
    outfile->Printf("\n");
}

void DLPNOMP2::print_results() {
    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-MP2 Correlation Energy: %16.12f \n", e_lmp2_ + de_pno_total_ + de_dipole_);
    outfile->Printf("    MP2 Correlation Energy:           %16.12f \n", e_lmp2_);
    outfile->Printf("    LMO Truncation Correction:        %16.12f \n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:        %16.12f \n", de_pno_total_);
}

void DLPNOMP2::print_integral_sparsity() {
    // statistics for number of (MN|K) shell triplets we need to compute

    const int nbf = basisset_->nbf();
    const int nshell = basisset_->nshell();
    const int naux = ribasis_->nbf();
    const int naocc = nalpha_ - nfrzc();

    size_t triplets = 0;       // computed (MN|K) triplets with no screening
    size_t triplets_lmo = 0;   // computed (MN|K) triplets with only LMO screening
    size_t triplets_pao = 0;   // computed (MN|K) triplets with only PAO screening
    size_t triplets_both = 0;  // computed (MN|K) triplets with LMO and PAO screening

    for (size_t atom = 0; atom < riatom_to_shells1_.size(); atom++) {
        size_t nshellri_atom = atom_to_rishell_[atom].size();
        triplets += nshell * nshell * nshellri_atom;
        triplets_lmo += riatom_to_shells1_[atom].size() * nshell * nshellri_atom;
        triplets_pao += nshell * riatom_to_shells2_[atom].size() * nshellri_atom;
        triplets_both += riatom_to_shells1_[atom].size() * riatom_to_shells2_[atom].size() * nshellri_atom;
    }
    size_t screened_total = triplets - triplets_both;
    size_t screened_lmo = triplets - triplets_lmo;
    size_t screened_pao = triplets - triplets_pao;

    // statistics for the number of (iu|Q) integrals we're left with after the transformation

    size_t total_integrals = (size_t)naocc * nbf * naux;
    size_t actual_integrals = 0;

    for (size_t atom = 0; atom < riatom_to_shells1_.size(); atom++) {
        actual_integrals +=
            riatom_to_lmos_ext_[atom].size() * riatom_to_paos_ext_[atom].size() * atom_to_ribf_[atom].size();
    }

    double total_memory = total_integrals * DOUBLES_TO_GIB;
    double actual_memory = actual_integrals * DOUBLES_TO_GIB;
    double screened_memory = total_memory - actual_memory;

    outfile->Printf("\n");
    outfile->Printf("    Coefficient sparsity in AO -> LMO transform: %6.2f %% \n", screened_lmo * 100.0 / triplets);
    outfile->Printf("    Coefficient sparsity in AO -> PAO transform: %6.2f %% \n", screened_pao * 100.0 / triplets);
    outfile->Printf("    Coefficient sparsity in combined transforms: %6.2f %% \n", screened_total * 100.0 / triplets);
    outfile->Printf("\n");
    outfile->Printf("    Storing transformed LMO/PAO integrals in sparse format.\n");
    outfile->Printf("    LMO/PAO integral storage: %.3f [GiB] (%.2f %% reduction from dense format)\n", actual_memory,
                    total_memory ? screened_memory * 100.0 / total_memory : 0.0);
}

}  // namespace dlpno
}  // namespace psi
