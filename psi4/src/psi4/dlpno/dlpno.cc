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
#include "psi4/libfock/jk.h"
#include "psi4/libfock/points.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/local.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/orthog.h"
#include "psi4/libmints/oeprop.h"
#include "psi4/libmints/thc_eri.h"
#include "psi4/libmints/twobody.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

namespace {

// A C1 eigensolver can choose independent axes for degenerate occupied pi
// shells. PM can then start in inequivalent frames, even for identical SCF
// projectors. Within each degenerate block, pivot on the largest remaining
// AO row norm (invariant under C -> C U), resolving numerical ties in AO
// order. Givens rotations put that row along the positive first axis.
// Repeating in its complement fixes the frame without forming C C^T.
void align_degenerate_occupied(einsums::Tensor<double, 2>& C, const Vector& epsilon) {
    const int nocc = C.dim(1);
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    for (int first = 0, end = 0; first < nocc; first = end) {
        end = first + 1;
        while (end < nocc && std::abs(epsilon.get(end) - epsilon.get(first)) <= tol) ++end;
        if (end == first + 1) continue;
        for (int i = first; i < end; ++i) {
            size_t pivot = 0;
            double largest = 0.0;
            for (size_t mu = 0; mu < C.dim(0); ++mu) {
                double norm2 = 0.0;
                for (int j = i; j < end; ++j) norm2 += C(mu, j) * C(mu, j);
                if (norm2 > largest * (1.0 + tol)) {
                    largest = norm2;
                    pivot = mu;
                }
            }
            for (int j = i + 1; j < end; ++j) {
                const double norm = std::hypot(C(pivot, i), C(pivot, j));
                if (norm == 0.0) continue;
                const double c = C(pivot, i) / norm, s = C(pivot, j) / norm;
                for (size_t mu = 0; mu < C.dim(0); ++mu) {
                    const double x = C(mu, i), y = C(mu, j);
                    C(mu, i) = c * x + s * y;
                    C(mu, j) = c * y - s * x;
                }
            }
            if (C(pivot, i) < 0.0)
                for (size_t mu = 0; mu < C.dim(0); ++mu) C(mu, i) = -C(mu, i);
        }
    }
}

/**
 * Find the column permutation that maximizes the sum of absolute diagonal
 * overlaps.  This is the square Hungarian algorithm applied to
 * max(|S_ij|) - |S_ij|, with a deterministic column-order tie break.
 *
 * The returned vector maps each row (an orbital in the preceding frame) to
 * its matching column (an orbital in the newly localized frame).
 */
std::vector<int> maximum_overlap_assignment(const einsums::Tensor<double, 2>& overlap) {
    const int nrow = static_cast<int>(overlap.dim(0));
    const int ncol = static_cast<int>(overlap.dim(1));
    if (nrow != ncol) {
        throw PSIEXCEPTION("DLPNO orbital-frame matching requires a square overlap matrix.");
    }

    double max_overlap = 0.0;
    for (int i = 0; i < nrow; ++i) {
        for (int j = 0; j < ncol; ++j) max_overlap = std::max(max_overlap, std::fabs(overlap(i, j)));
    }

    // Hungarian bookkeeping is conventionally one-indexed. p[j] is the row
    // currently assigned to column j; way stores the augmenting path.
    std::vector<double> row_potential(nrow + 1, 0.0);
    std::vector<double> col_potential(ncol + 1, 0.0);
    std::vector<int> p(ncol + 1, 0);
    std::vector<int> way(ncol + 1, 0);

    for (int i = 1; i <= nrow; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> min_reduced_cost(ncol + 1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(ncol + 1, false);

        do {
            used[j0] = true;
            const int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= ncol; ++j) {
                if (used[j]) continue;
                const double cost = max_overlap - std::fabs(overlap(i0 - 1, j - 1));
                const double reduced_cost = cost - row_potential[i0] - col_potential[j];
                if (reduced_cost < min_reduced_cost[j]) {
                    min_reduced_cost[j] = reduced_cost;
                    way[j] = j0;
                }
                if (min_reduced_cost[j] < delta) {
                    delta = min_reduced_cost[j];
                    j1 = j;
                }
            }

            for (int j = 0; j <= ncol; ++j) {
                if (used[j]) {
                    row_potential[p[j]] += delta;
                    col_potential[j] -= delta;
                } else {
                    min_reduced_cost[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> assignment(nrow, -1);
    for (int j = 1; j <= ncol; ++j) assignment[p[j] - 1] = j - 1;
    return assignment;
}

}  // namespace

DLPNO::DLPNO(SharedWavefunction ref_wfn, Options& options) : Wavefunction(options) {
    shallow_copy(ref_wfn);
    reference_wavefunction_ = ref_wfn;

    common_init();
}
DLPNO::~DLPNO() {}

void DLPNO::common_init() {
    print_ = options_.get_int("PRINT");
    debug_ = options_.get_int("DEBUG");

    if (options_.get_bool("DLPNO_WRITE_ORBITALS") && basisset_->max_am() > 4) {
        throw PSIEXCEPTION("DLPNO_WRITE_ORBITALS: Molden/vibemol export supports orbital basis shells through G; "
                           "higher angular momenta are not supported.");
    }

    // Validate user options and orbital spaces up front so every active pair,
    // triplet, and quadruplet domain is guaranteed to have nonzero size.
    if (options_.get_bool("DLPNO_NAF")) {
        const double cutoff = options_.get_double("T_CUT_NAF");
        if (!std::isfinite(cutoff) || cutoff < 0.0 || cutoff >= 1.0)
            throw PSIEXCEPTION("DLPNO: T_CUT_NAF must be finite and in [0.0, 1.0).");
    }
    if (options_.get_int("MIN_PNOS") <= 0) {
        throw PSIEXCEPTION("DLPNO: MIN_PNOS must be a positive integer (>= 1).");
    }
    if (options_.get_int("MIN_TNOS") <= 0) {
        throw PSIEXCEPTION("DLPNO: MIN_TNOS must be a positive integer (>= 1).");
    }
    if (options_.get_int("MIN_QNOS") <= 0) {
        throw PSIEXCEPTION("DLPNO: MIN_QNOS must be a positive integer (>= 1).");
    }
    if (options_.get_int("MIN_XPNOS") <= 0) {
        throw PSIEXCEPTION("DLPNO: MIN_XPNOS must be a positive integer (>= 1).");
    }
    if (options_.get_double("S_CUT") >= 1.0) {
        throw PSIEXCEPTION("DLPNO: S_CUT must be strictly less than 1.0.");
    }
    for (const char* damp_opt : {"DLPNO_T1_DAMPING", "DLPNO_T2_DAMPING", "DLPNO_LAMBDA_DAMPING",
                                 "TRIPLES_DAMPING_RATIO", "QUADRUPLES_DAMPING_RATIO",
                                 "DLPNO_CCSDT_DAMPING", "DLPNO_CCSDTQ_DAMPING"}) {
        const double v = options_.get_double(damp_opt);
        if (!std::isfinite(v) || v < 0.0 || v >= 1.0) {
            throw PSIEXCEPTION(std::string("DLPNO: ") + damp_opt + " must be finite and in [0.0, 1.0).");
        }
    }
    for (const char* micro_opt : {"DLPNO_T1_PER_T2", "DLPNO_T2_PER_T3", "DLPNO_T3_PER_T4",
                                  "DLPNO_LAMBDA1_PER_LAMBDA2", "DLPNO_LAMBDA2_PER_LAMBDA3",
                                  "DLPNO_TRIPLES_MICROITERATIONS", "DLPNO_QUADS_MICROITERATIONS",
                                  "DLPNO_CCSDT_MICROITERATIONS", "DLPNO_CCSDTQ_MICROITERATIONS"}) {
        if (options_.get_int(micro_opt) <= 0) {
            throw PSIEXCEPTION(std::string("DLPNO: ") + micro_opt + " must be a positive integer (>= 1).");
        }
    }
    // The upstream names take precedence over the original grand_dlpno spellings.
    ccsdt_microiterations_ = options_["DLPNO_CCSDT_MICROITERATIONS"].has_changed()
        ? options_.get_int("DLPNO_CCSDT_MICROITERATIONS") : options_.get_int("DLPNO_TRIPLES_MICROITERATIONS");
    ccsdtq_microiterations_ = options_["DLPNO_CCSDTQ_MICROITERATIONS"].has_changed()
        ? options_.get_int("DLPNO_CCSDTQ_MICROITERATIONS") : options_.get_int("DLPNO_QUADS_MICROITERATIONS");
    // Total updates, including the parent step. Matthews, Mol. Phys. (2020),
    // Sec. 2.4 counts *additional* subiterations. Keep the two legacy stages independent.
    t1_per_t2_ = options_.get_int("DLPNO_T1_PER_T2");
    t3_per_t4_ = options_.get_int("DLPNO_T3_PER_T4");
    nested_triples_ = options_["DLPNO_T1_PER_T2"].has_changed() || options_["DLPNO_T2_PER_T3"].has_changed();
    nested_quads_ = nested_triples_ || options_["DLPNO_T3_PER_T4"].has_changed();
    if (options_["DLPNO_T2_PER_T3"].has_changed()) {
        const int count = options_.get_int("DLPNO_T2_PER_T3");
        for (const auto key : {"DLPNO_CCSDT_MICROITERATIONS", "DLPNO_TRIPLES_MICROITERATIONS",
                               "DLPNO_CCSDTQ_MICROITERATIONS", "DLPNO_QUADS_MICROITERATIONS"})
            if (options_[key].has_changed() && options_.get_int(key) != count)
                outfile->Printf("    DLPNO_T2_PER_T3 overrides %s.\n", key);
        ccsdt_microiterations_ = ccsdtq_microiterations_ = count;
    }
    lambda1_per_lambda2_ = options_["DLPNO_LAMBDA1_PER_LAMBDA2"].has_changed()
        ? options_.get_int("DLPNO_LAMBDA1_PER_LAMBDA2") : t1_per_t2_;
    lambda2_per_lambda3_ = options_["DLPNO_LAMBDA2_PER_LAMBDA3"].has_changed()
        ? options_.get_int("DLPNO_LAMBDA2_PER_LAMBDA3") : ccsdt_microiterations_;
    constexpr int limit = std::numeric_limits<int>::max();
    if (ccsdt_microiterations_ > limit / t1_per_t2_ ||
        ccsdtq_microiterations_ > limit / t1_per_t2_ / t3_per_t4_ ||
        lambda2_per_lambda3_ > limit / lambda1_per_lambda2_)
        throw PSIEXCEPTION("DLPNO_T1_PER_T2, DLPNO_T2_PER_T3, DLPNO_T3_PER_T4 or Lambda ratios overflow int.");
    diis_max_rank_ = options_.get_int("DLPNO_DIIS_MAX_RANK");
    lambda_diis_max_rank_ = options_.get_int("DLPNO_LAMBDA_DIIS_MAX_RANK");
    if (diis_max_rank_ < 2 || diis_max_rank_ > 4 || lambda_diis_max_rank_ < 2 || lambda_diis_max_rank_ > 3)
        throw PSIEXCEPTION("DLPNO_DIIS_MAX_RANK must be 2 to 4 and DLPNO_LAMBDA_DIIS_MAX_RANK must be 2 or 3.");
    dynamic_damping_ = options_.get_bool("DLPNO_DYNAMIC_DAMPING");
    lambda_dynamic_damping_ = options_.get_bool("DLPNO_LAMBDA_DYNAMIC_DAMPING");
    if (nested_quads_ || options_["DLPNO_LAMBDA1_PER_LAMBDA2"].has_changed() ||
        options_["DLPNO_LAMBDA2_PER_LAMBDA3"].has_changed())
        outfile->Printf("    Updates per parent: T1/T2 %d, T2/T3 (T,Q stages) %d,%d, T3/T4 %d, L1/L2 %d, L2/L3 %d\n",
                        t1_per_t2_, ccsdt_microiterations_, ccsdtq_microiterations_, t3_per_t4_,
                        lambda1_per_lambda2_, lambda2_per_lambda3_);
    ccsdt_damping_ = options_["DLPNO_CCSDT_DAMPING"].has_changed()
        ? options_.get_double("DLPNO_CCSDT_DAMPING") : options_.get_double("TRIPLES_DAMPING_RATIO");
    ccsdtq_damping_ = options_["DLPNO_CCSDTQ_DAMPING"].has_changed()
        ? options_.get_double("DLPNO_CCSDTQ_DAMPING") : options_.get_double("QUADRUPLES_DAMPING_RATIO");
    for (const char* iter_opt : {"T_CUT_ITER", "T_CUT_ITER_Q"}) {
        const double v = options_.get_double(iter_opt);
        if (!std::isfinite(v) || v < 0.0) {
            throw PSIEXCEPTION(std::string("DLPNO: ") + iter_opt + " must be finite and non-negative.");
        }
    }
    if (nalpha_ - nfrzc() <= 0) {
        throw PSIEXCEPTION("DLPNO requires at least one active occupied orbital.");
    }
    if (nmo() - nalpha_ <= 0) {
        throw PSIEXCEPTION("DLPNO requires at least one virtual orbital.");
    }

    // Using Brueckner orbitals?
    const auto orbital_reference = options_.get_str("DLPNO_REFERENCE_ORBITALS");
    brueckner_reference_rank_ = orbital_reference == "BCCDTQ" ? 4 :
                                orbital_reference == "BCCDT" ? 3 :
                                (orbital_reference == "BCCD" || options_.get_bool("DLPNO_BRUECKNER_ORBS")) ? 2 : 0;
    brueckner_orbs_ = brueckner_reference_rank_ != 0;

    // PNO Truncation Parameters
    T_CUT_PNO_ = options_.get_double("T_CUT_PNO");
    T_CUT_TRACE_ = options_.get_double("T_CUT_TRACE");
    T_CUT_ENERGY_ = options_.get_double("T_CUT_ENERGY");
    T_CUT_PNO_MP2_ = options_.get_double("T_CUT_PNO_MP2");
    T_CUT_TRACE_MP2_ = options_.get_double("T_CUT_TRACE_MP2");
    T_CUT_ENERGY_MP2_ = options_.get_double("T_CUT_ENERGY_MP2");
    T_CUT_PNO_DIAG_SCALE_ = options_.get_double("T_CUT_PNO_DIAG_SCALE");
    T_CUT_PNO_CORE_SCALE_ = options_.get_double("T_CUT_PNO_CORE_SCALE");

    // LMO and Auxiliary space truncation parameters
    T_CUT_DO_ = options_.get_double("T_CUT_DO");
    T_CUT_PAIRS_ = options_.get_double("T_CUT_PAIRS");
    const int max_triplet = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");
    const int max_quadruplet = options_.get_int("QUADS_MAX_WEAK_PAIRS");
    if (max_triplet < 0 || max_triplet > 3 || max_quadruplet < 0 || max_quadruplet > 6)
        throw PSIEXCEPTION("TRIPLES_MAX_WEAK_PAIRS must be 0 to 3 and QUADS_MAX_WEAK_PAIRS must be 0 to 6.");
    T_CUT_PAIRS_MP2_ = options_.get_double("T_CUT_PAIRS_MP2");
    T_CUT_PRE_ = options_.get_double("T_CUT_PRE");

    if (options_.get_str("DLPNO_ALGORITHM") == "MP2") {
        algorithm_ = DLPNOMethod::MP2;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSD") {
        algorithm_ = DLPNOMethod::CCSD;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSD(T)") {
        algorithm_ = DLPNOMethod::CCSD_T;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSDT") {
        algorithm_ = DLPNOMethod::CCSDT;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSDT(Q)") {
        algorithm_ = DLPNOMethod::CCSDT_Q;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSDTQ") {
        algorithm_ = DLPNOMethod::CCSDTQ;
    } else {
        throw PSIEXCEPTION("Requested DLPNO algorithm is not available: " + options_.get_str("DLPNO_ALGORITHM"));
    }

    // did the user manually change expert level options?
    const bool T_CUT_PNO_changed = options_["T_CUT_PNO"].has_changed();
    const bool T_CUT_TRACE_changed = options_["T_CUT_TRACE"].has_changed();
    const bool T_CUT_ENERGY_changed = options_["T_CUT_ENERGY"].has_changed();
    const bool T_CUT_PNO_MP2_changed = options_["T_CUT_PNO_MP2"].has_changed();
    const bool T_CUT_TRACE_MP2_changed = options_["T_CUT_TRACE_MP2"].has_changed();
    const bool T_CUT_ENERGY_MP2_changed = options_["T_CUT_ENERGY_MP2"].has_changed();
    const bool T_CUT_DO_changed = options_["T_CUT_DO"].has_changed();
    const bool T_CUT_MKN_changed = options_["T_CUT_MKN"].has_changed();
    const bool T_CUT_PAIRS_changed = options_["T_CUT_PAIRS"].has_changed();
    const bool T_CUT_PRE_changed = options_["T_CUT_PRE"].has_changed();

    // MP2 and both CC references share the atom-blocked fitting domains.
    const auto tier = options_.get_str("PNO_CONVERGENCE");
    const bool tight_fit = tier == "TIGHT" || tier == "VERY_TIGHT";
    T_CUT_MKN_ = options_.get_double("T_CUT_MKN");
    if (!T_CUT_MKN_changed) {
        if (tight_fit) T_CUT_MKN_ = 1e-4;
        if (tier == "GLACIER") T_CUT_MKN_ = 1e-5;
    }

    // A diagonal domain may only grow. Keep uniform fitting for Loose and Glacier.
    T_CUT_MKN_DIAG_ = options_.get_double("T_CUT_MKN_DIAG");
    if (!std::isfinite(T_CUT_MKN_DIAG_) || (T_CUT_MKN_DIAG_ < 0.0 && T_CUT_MKN_DIAG_ != -1.0))
        throw PSIEXCEPTION("DLPNO: T_CUT_MKN_DIAG must be -1 or nonnegative.");
    if (!options_["T_CUT_MKN_DIAG"].has_changed()) {
        if (tight_fit) T_CUT_MKN_DIAG_ = 1e-6;
        if (tier == "LOOSE" || tier == "GLACIER") T_CUT_MKN_DIAG_ = T_CUT_MKN_;
    }
    if (T_CUT_MKN_DIAG_ < 0.0 || T_CUT_MKN_DIAG_ > T_CUT_MKN_) T_CUT_MKN_DIAG_ = T_CUT_MKN_;

    // The remaining presets differ between standalone MP2 and coupled cluster.
    if (algorithm_ == DLPNOMethod::MP2) {
        if (tier == "LOOSE") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-7;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 2e-2;
        } else if (tier == "NORMAL") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-8;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-2;
        } else if (tier == "TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-9;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
        } else if (tier == "VERY_TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-10;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
        } else if (tier == "GLACIER") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-12;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-4;
        }
    } else { // Common coupled-cluster presets through CCSDTQ
        if (tier == "LOOSE") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-6;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.9;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.9;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 5e-4;
            if (!T_CUT_PRE_changed) T_CUT_PRE_ = 1.0e-7;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-8;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.99;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.99;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 2e-2;

        } else if (tier == "NORMAL") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 3.33e-7;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.99;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.99;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 3.33e-5;
            if (!T_CUT_PRE_changed) T_CUT_PRE_ = 1.0e-7;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1.0e-9;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.997;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-2;

        } else if (tier == "TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-7;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.999;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.997;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-5;
            if (!T_CUT_PRE_changed) T_CUT_PRE_ = 1.0e-8;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-10;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.9999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.999;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;

        } else if (tier == "VERY_TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-8;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.999;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.997;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-6;
            if (!T_CUT_PRE_changed) T_CUT_PRE_ = 1.0e-9;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-12;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.9999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.999;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
        } else if (tier == "GLACIER") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-10;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.9999;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.999;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-8;
            if (!T_CUT_PRE_changed) T_CUT_PRE_ = 1.0e-9;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-12;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.9999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.9995;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-4;
        }
    }

    // The OPDM requires the complete pair space. Keep the diagnostic for
    // an explicitly requested Schur response, which is not implemented.
    schur_ = algorithm_ != DLPNOMethod::MP2 && options_.get_bool("DLPNO_SCHUR") &&
             (!options_.get_bool("DLPNO_DO_ONEPDM") || options_["DLPNO_SCHUR"].has_changed());

    // Preserve the preliminary domains at every rank. Tight changes only the final
    // fit. An explicit MKN still sets the preliminary cutoff unless PRE is supplied.
    T_CUT_DO_PRE_ = options_["T_CUT_DO_PRE"].has_changed() || algorithm_ == DLPNOMethod::MP2
                        ? options_.get_double("T_CUT_DO_PRE") : 2.0 * T_CUT_DO_;
    T_CUT_MKN_PRE_ = (tier == "TIGHT" && !T_CUT_MKN_changed) ? 1e-1 : 100.0 * T_CUT_MKN_;
    if (options_["T_CUT_MKN_PRE"].has_changed()) T_CUT_MKN_PRE_ = options_.get_double("T_CUT_MKN_PRE");

    // Frozen tuples use preliminary domains with integrals built for the final domains.
    // A smaller preliminary threshold would request rows outside that coverage.
    if (options_["T_CUT_DO_PRE"].has_changed() && T_CUT_DO_PRE_ < T_CUT_DO_)
        throw PSIEXCEPTION("DLPNO: T_CUT_DO_PRE must be greater than or equal to T_CUT_DO.");
    if (options_["T_CUT_MKN_PRE"].has_changed() && T_CUT_MKN_PRE_ < T_CUT_MKN_)
        throw PSIEXCEPTION("DLPNO: T_CUT_MKN_PRE must be greater than or equal to T_CUT_MKN.");

    if (!options_["T_CUT_PAIRS_MP2"].has_changed()) {
        T_CUT_PAIRS_MP2_ = std::min(1.0e-6, T_CUT_PAIRS_ * 0.1);
    }

    // Only an explicit pair cutoff caps the preset dipole screen. An explicit screen wins.
    if (algorithm_ != DLPNOMethod::MP2 && T_CUT_PAIRS_changed && !T_CUT_PRE_changed) {
        T_CUT_PRE_ = std::min(T_CUT_PRE_, 0.01 * T_CUT_PAIRS_);
    }

    name_ = "DLPNO";
    set_module("dlpno");

    input_scf_energy_ = reference_wavefunction_->energy();
    reference_energy_ = input_scf_energy_;
    variables_["SCF TOTAL ENERGY"] = input_scf_energy_;

    ribasis_ = (algorithm_ == DLPNOMethod::MP2) ? get_basisset("DF_BASIS_MP2") : get_basisset("DF_BASIS_CC");
    psio_ = _default_psio_lib_;

    memory_ = Process::environment.get_memory();
    toggle_memory_ = options_.get_bool("DLPNO_TOGGLE_MEMORY");
}

void DLPNO::prepare_reference() {
    if (reference_prepared_) return;

    if (options_.get_str("REFERENCE") == "UHF") {
        build_qro_reference();
    } else {
        C_reference_core_ = reference_wavefunction_->Ca_subset("AO", "FROZEN_OCC");
        C_reference_occ_ = reference_wavefunction_->Ca_subset("AO", "OCC");
        C_reference_active_a_ = reference_wavefunction_->Ca_subset("AO", "ACTIVE_OCC");
        C_reference_active_b_ = reference_wavefunction_->Cb_subset("AO", "ACTIVE_OCC");
        F_reference_a_ = matrix_to_tensor(*reference_wavefunction_->Fa_subset("AO"), "F_reference_a");
        F_reference_b_ = matrix_to_tensor(*reference_wavefunction_->Fb_subset("AO"), "F_reference_b");
        reference_energy_ = input_scf_energy_;
        set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    }

    reference_prepared_ = true;
}

void DLPNO::build_qro_reference() {
    using einsums::Tensor;
    namespace la = einsums::linear_algebra;

    if (nalpha_ < nbeta_) {
        throw PSIEXCEPTION(
            "The UHF -> QRO DLPNO path requires nalpha >= nbeta. "
            "Reverse the spin convention of the reference determinant.");
    }

    const int nbf = basisset_->nbf();
    const int nsomo = nalpha_ - nbeta_;
    const int nfrzc = this->nfrzc();
    if (nfrzc > nbeta_) {
        throw PSIEXCEPTION(
            "The frozen-core space cannot contain more orbitals than the QRO doubly occupied space.");
    }
    const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
    const auto Fa_uhf = matrix_to_tensor(*reference_wavefunction_->Fa_subset("AO"), "Fa_uhf");
    const auto Fb_uhf = matrix_to_tensor(*reference_wavefunction_->Fb_subset("AO"), "Fb_uhf");
    const auto Da_uhf = matrix_to_tensor(*reference_wavefunction_->Da_subset("AO"), "Da_uhf");
    const auto Db_uhf = matrix_to_tensor(*reference_wavefunction_->Db_subset("AO"), "Db_uhf");
    const auto H_ao = matrix_to_tensor(*reference_wavefunction_->H(), "H_ao");

    const auto S_half = la::pow(S_ao, 0.5, 1.0e-12);

    // A broken-symmetry singlet cannot be represented by the high-spin
    // restricted determinant assumed by RO_DLPNOCCSD.  A collapsed UHF
    // singlet is allowed and provides a useful closed-shell limit.
    Tensor<double, 2> spin_density(Da_uhf);
    la::axpy(-1.0, Db_uhf, &spin_density);
    const auto spin_density_orth = tensor_project(S_half, spin_density, false, "spin_density_orth");
    const double spin_density_norm = la::vec_norm(spin_density_orth);
    set_scalar_variable("QRO UHF SPIN DENSITY NORM", spin_density_norm);
    if (nsomo == 0 && spin_density_norm > 1.0e-6) {
        throw PSIEXCEPTION(
            "UHF -> QRO DLPNO does not support broken-symmetry singlet references. "
            "Use a high-spin UHF reference, a collapsed UHF singlet, or an RHF/ROHF reference.");
    }

    // Neese's QRO construction starts from the natural orbitals of the
    // spin-summed UHF density: S^(1/2) (Da + Db) S^(1/2).
    Tensor<double, 2> density(Da_uhf);
    la::axpy(1.0, Db_uhf, &density);
    const auto density_orth = tensor_project(S_half, density, false, "density_orth");

    Tensor<double, 1> qro_noons_t("UHF natural occupations", nbf);
    const auto uno_vectors = tensor_syev_descending(density_orth, qro_noons_t);
    qro_noons_ = tensor_to_vector(qro_noons_t, "UHF natural occupations");

    const auto S_half_inverse = la::pow(S_ao, -0.5, 1.0e-12);
    const auto C_uno = tensor_gemm<false, false>(S_half_inverse, uno_vectors, "C_uno");

    auto C_docc = tensor_col_block(C_uno, 0, nbeta_, "QRO DOMOs");
    auto C_somo = tensor_col_block(C_uno, nbeta_, nsomo, "QRO SOMOs");
    auto C_virtual = tensor_col_block(C_uno, nalpha_, nbf - nalpha_, "QRO virtual orbitals");

    // Hansen, Liakos, and Neese, JCP 135, 214102 (2011): DOMOs
    // diagonalize F_beta, virtuals F_alpha, and SOMOs their average.
    Tensor<double, 2> F_average(Fa_uhf);
    la::axpy(1.0, Fb_uhf, &F_average);
    la::scale(0.5, &F_average);
    const std::array<std::pair<Tensor<double, 2>*, const Tensor<double, 2>*>, 3> qro_blocks = {{
        {&C_docc, &Fb_uhf},
        {&C_somo, &F_average},
        {&C_virtual, &Fa_uhf},
    }};
    for (const auto& [C, F] : qro_blocks) {
        const size_t n = C->dim(1);
        if (n <= 1) continue;
        const auto F_block = tensor_project(*C, *F, true, "F_block");
        Tensor<double, 1> epsilon("qro_evals", n);
        const auto U = tensor_syev_ascending(F_block, epsilon);
        *C = tensor_gemm<false, false>(*C, U, C->name());
    }

    const auto C_qro =
        tensor_horzcat(tensor_horzcat(C_docc, C_somo, "QRO occ"), C_virtual, "Quasi-restricted orbitals");

    const auto C_occ_a_t = tensor_col_block(C_qro, 0, nalpha_, "QRO alpha occupied orbitals");
    const auto C_occ_b_t = tensor_col_block(C_qro, 0, nbeta_, "QRO beta occupied orbitals");
    C_reference_core_ = tensor_to_matrix(tensor_col_block(C_qro, 0, nfrzc, "Frozen QROs"), "Frozen QROs");
    C_reference_occ_ = tensor_to_matrix(C_occ_a_t, "QRO alpha occupied orbitals");
    C_reference_active_a_ = tensor_to_matrix(
        tensor_col_block(C_qro, nfrzc, nalpha_ - nfrzc, "Active QRO alpha occupied orbitals"),
        "Active QRO alpha occupied orbitals");
    C_reference_active_b_ = tensor_to_matrix(
        tensor_col_block(C_qro, nfrzc, nbeta_ - nfrzc, "Active QRO beta occupied orbitals"),
        "Active QRO beta occupied orbitals");
    auto C_occ_beta = tensor_to_matrix(C_occ_b_t, "QRO beta occupied orbitals");

    const auto D_qro_a = tensor_gemm<false, true>(C_occ_a_t, C_occ_a_t, "D_qro_a");
    const auto D_qro_b = tensor_gemm<false, true>(C_occ_b_t, C_occ_b_t, "D_qro_b");

    // The input UHF Focks define the QRO rotations above.  The correlation
    // Hamiltonian must instead be normal ordered with respect to the QRO
    // determinant, so rebuild its spin Focks once from the QRO densities.
    auto jk = JK::build_JK(basisset_, get_basisset("DF_BASIS_SCF"), options_, false,
                           std::max<size_t>(1, memory_ / sizeof(double)));
    jk->set_print(0);
    jk->set_do_J(true);
    jk->set_do_K(true);
    jk->set_memory(std::max<size_t>(1, memory_ / sizeof(double)));
    jk->initialize();
    auto& C_left = jk->C_left();
    C_left.clear();
    C_left.push_back(C_reference_occ_);
    C_left.push_back(C_occ_beta);
    jk->compute();
    const auto& J = jk->J();
    const auto& K = jk->K();

    auto J_total = matrix_to_tensor(*J[0], "J_total");
    la::axpy(1.0, matrix_to_tensor(*J[1], "J_b"), &J_total);
    F_reference_a_ = H_ao;
    la::axpy(1.0, J_total, &F_reference_a_);
    la::axpy(-1.0, matrix_to_tensor(*K[0], "K_a"), &F_reference_a_);
    F_reference_b_ = H_ao;
    la::axpy(1.0, J_total, &F_reference_b_);
    la::axpy(-1.0, matrix_to_tensor(*K[1], "K_b"), &F_reference_b_);
    jk->finalize();

    reference_energy_ =
        molecule_->nuclear_repulsion_energy(reference_wavefunction_->get_dipole_field_strength());
    Tensor<double, 2> D_qro_total(D_qro_a);
    la::axpy(1.0, D_qro_b, &D_qro_total);
    reference_energy_ += 0.5 * la::dot(D_qro_total, H_ao);
    reference_energy_ += 0.5 * la::dot(D_qro_a, F_reference_a_);
    reference_energy_ += 0.5 * la::dot(D_qro_b, F_reference_b_);

    auto qro_orthogonality = tensor_project(C_qro, S_ao, true, "qro_orthogonality");
    for (int p = 0; p < nbf; ++p) qro_orthogonality(p, p) -= 1.0;
    const double orthogonality_error = la::vec_norm(qro_orthogonality);
    const double qro_nalpha = la::dot(D_qro_a, S_ao);
    const double qro_nbeta = la::dot(D_qro_b, S_ao);
    if (orthogonality_error > 1.0e-6 || std::fabs(qro_nalpha - nalpha_) > 1.0e-6 ||
        std::fabs(qro_nbeta - nbeta_) > 1.0e-6) {
        throw PSIEXCEPTION("The UHF -> QRO transformation failed its orthonormality or electron-count check.");
    }

    qro_reference_ = true;
    set_scalar_variable("QRO REFERENCE ENERGY", reference_energy_);
    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    set_scalar_variable("QRO ORTHONORMALITY ERROR", orthogonality_error);
    set_scalar_variable("QRO ALPHA ELECTRONS", qro_nalpha);
    set_scalar_variable("QRO BETA ELECTRONS", qro_nbeta);

    outfile->Printf("\n  ==> UHF -> Quasi-Restricted Orbital Transformation <==\n\n");
    outfile->Printf("    The UHF natural orbitals are being transformed to a common QRO basis.\n");
    outfile->Printf("    DLPNO will use the QRO determinant and its spin Fock matrices.\n");
    outfile->Printf("    Brueckner optimization, if requested, starts from this determinant.\n\n");
    outfile->Printf("    Input UHF SCF energy:       %20.12f\n", input_scf_energy_);
    outfile->Printf("    QRO determinant energy:     %20.12f\n", reference_energy_);
    outfile->Printf("    QRO - UHF energy:           %20.12f\n", reference_energy_ - input_scf_energy_);
    outfile->Printf("    QRO orthonormality error:   %20.3e\n", orthogonality_error);
    outfile->Printf("    QRO electron counts:        alpha = %.8f, beta = %.8f\n", qro_nalpha, qro_nbeta);
    if (nbeta_ > 0) outfile->Printf("    Last DOMO occupation:       %20.12f\n", qro_noons_->get(nbeta_ - 1));
    if (nsomo > 0) {
        outfile->Printf("    First SOMO occupation:      %20.12f\n", qro_noons_->get(nbeta_));
        outfile->Printf("    Last SOMO occupation:       %20.12f\n", qro_noons_->get(nalpha_ - 1));
    }
    if (nalpha_ < nbf)
        outfile->Printf("    First virtual occupation:   %20.12f\n", qro_noons_->get(nalpha_));
    outfile->Printf("\n    QROs are not converged ROHF orbitals; nonzero occupied-virtual Fock\n");
    outfile->Printf("    elements and their singles contributions are retained.\n\n");
}

// AB and BA are related by simultaneous exchange of holes and particles.
// BA is already absent. Only the two same-spin lists have redundant ij,ji blocks.
void DLPNOCCSD::add_spin_doubles(DlpnoDiisGraph& diis, DoubleSpinCase spin, int ij,
                                  std::vector<einsums::Tensor<double, 2>>& T,
                                  std::vector<einsums::Tensor<double, 2>>& R) const {
    const auto [i, j] = ij_to_i_j_[ij];
    const int ji = ij_to_ji_[ij];
    const int nsomo = nalpha_ - nbeta_, nbocc = nbeta_ - nfrzc();
    if (spin == DoubleSpinCase::AB) {
        diis.add_doubles(T[ij], R[ij], T[ij], R[ij], false, true, j < nbocc ? nsomo : n_pno_[ij]);
    } else if (ji < 0 || i_j_to_ij_strong_[j][i] == -1) {
        diis.add_pair(T[ij], R[ij]);
    } else if (i <= j) {
        const int excluded = spin == DoubleSpinCase::AA ? nsomo : j < nbocc ? 0 : n_pno_[ij];
        diis.add_doubles(T[ij], R[ij], T[ji], R[ji], true, false, excluded);
    }
}

void DLPNOCCSD::ccsdt_diis_step(DlpnoDiisGraph& diis, std::unique_ptr<DIISManager>& disk, int iteration) const {
    if (diis.pack_doubles()) {
        // Longer fallback vectors need fresh PSIO keys, even after resetting the history.
        size_t words = 0;
        for (const auto& T : diis.amp_views_) words = checked_add_size(words, T.size());
        disk.reset();  // Release any owned PSIO file before the new manager opens it.
        disk = std::make_unique<DIISManager>(diis.max_vecs_, diis.name_ + std::to_string(words),
                                             DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::OnDisk);
        iteration = 1;
    }
    std::vector<std::pair<const double*, size_t>> amplitudes, residuals;
    std::vector<std::pair<double*, size_t>> updated;
    for (auto& T : diis.amp_views_) {
        amplitudes.emplace_back(T.data(), T.size());
        updated.emplace_back(T.data(), T.size());
    }
    for (const auto& R : diis.err_views_) residuals.emplace_back(R.data(), R.size());

    auto T = flatten_diis_blocks(amplitudes, "CCSDT amplitudes");
    auto R = flatten_diis_blocks(residuals, "CCSDT residuals");
    if (iteration == 1) {
        disk->set_error_vector_size_from_list(R);
        disk->set_vector_size_from_list(T);
    }
    disk->add_entry_from_lists(R, T);
    R.clear();
    disk->extrapolate_from_list(T);
    copy_diis_blocks(T, updated);
    diis.transform_doubles(true);
}

std::vector<SharedVector> DLPNO::flatten_diis_blocks(
    const std::vector<std::pair<const double*, size_t>>& blocks,
    const std::string& label) const {
    size_t total_size = 0;
    for (const auto& block : blocks) {
        const size_t size = block.second;
        if (size != 0 && block.first == nullptr) {
            throw PSIEXCEPTION("DLPNO chunked DIIS source block is null.");
        }
        if (size > std::numeric_limits<size_t>::max() - total_size) {
            throw PSIEXCEPTION("DLPNO chunked DIIS size overflow.");
        }
        total_size += size;
    }

    std::vector<SharedVector> chunks;
    if (total_size == 0) return chunks;

    const size_t n_chunks = 1 + (total_size - 1) / DLPNO_DIIS_CHUNK_WORDS;
    chunks.reserve(n_chunks);
    for (size_t chunk = 0, offset = 0; offset < total_size; ++chunk) {
        const size_t chunk_size = std::min(DLPNO_DIIS_CHUNK_WORDS, total_size - offset);
        chunks.push_back(std::make_shared<Vector>(label + " chunk " + std::to_string(chunk),
                                                  static_cast<int>(chunk_size)));
        offset += chunk_size;
    }

    size_t chunk = 0;
    size_t chunk_offset = 0;
    for (const auto& [source, block_size] : blocks) {
        size_t source_offset = 0;
        while (source_offset < block_size) {
            const size_t available = static_cast<size_t>(chunks[chunk]->dim()) - chunk_offset;
            const size_t count = std::min(available, block_size - source_offset);
            ::memcpy(chunks[chunk]->pointer() + chunk_offset, source + source_offset,
                     count * sizeof(double));
            source_offset += count;
            chunk_offset += count;
            if (chunk_offset == static_cast<size_t>(chunks[chunk]->dim())) {
                ++chunk;
                chunk_offset = 0;
            }
        }
    }

    return chunks;
}

void DLPNO::copy_diis_blocks(const std::vector<SharedVector>& chunks,
                             const std::vector<std::pair<double*, size_t>>& blocks) const {
    size_t block_words = 0;
    for (const auto& block : blocks) {
        const size_t size = block.second;
        if (size != 0 && block.first == nullptr) {
            throw PSIEXCEPTION("DLPNO chunked DIIS destination block is null.");
        }
        if (size > std::numeric_limits<size_t>::max() - block_words) {
            throw PSIEXCEPTION("DLPNO chunked DIIS size overflow.");
        }
        block_words += size;
    }
    size_t chunk_words = 0;
    for (const auto& chunk : chunks) chunk_words += static_cast<size_t>(chunk->dim());
    if (block_words != chunk_words) {
        throw PSIEXCEPTION("DLPNO chunked DIIS layout does not match the amplitude layout.");
    }
    if (block_words == 0) return;

    size_t chunk = 0;
    size_t chunk_offset = 0;
    for (const auto& [destination, block_size] : blocks) {
        size_t destination_offset = 0;
        while (destination_offset < block_size) {
            const size_t available = static_cast<size_t>(chunks[chunk]->dim()) - chunk_offset;
            const size_t count = std::min(available, block_size - destination_offset);
            ::memcpy(destination + destination_offset, chunks[chunk]->pointer() + chunk_offset,
                     count * sizeof(double));
            destination_offset += count;
            chunk_offset += count;
            if (chunk_offset == static_cast<size_t>(chunks[chunk]->dim())) {
                ++chunk;
                chunk_offset = 0;
            }
        }
    }
}

std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> DLPNO::canonicalizer_tensor(
    const einsums::Tensor<double, 2>& C, const einsums::Tensor<double, 2>& F) {
    namespace cg = einsums::compute_graph;
    const size_t nmo = C.dim(1);
    if (nmo == 0) {
        return {einsums::Tensor<double, 2>("eigenvectors", 0, 0), einsums::Tensor<double, 1>("eigenvalues", 0)};
    }
    einsums::Tensor<double, 2> F_mo = tensor_project(C, F, true, "F_mo");
    einsums::Tensor<double, 1> e("eigenvalues", nmo);
    einsums::Tensor<double, 2> X = tensor_syev_descending(F_mo, e);
    return {std::move(X), std::move(e)};
}

std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> DLPNO::orthocanonicalizer_tensor(
    const einsums::Tensor<double, 2>& S, const einsums::Tensor<double, 2>& F) {
    namespace cg = einsums::compute_graph;
    if (S.dim(0) == 0) {
        throw PSIEXCEPTION(
            "DLPNO: empty PAO domain passed to orthocanonicalizer (decrease T_CUT_DO / T_CUT_DO_PRE).");
    }
    // PartialCholesky linear-dependency removal uses Psi4's BasisSetOrthogonalization at S_CUT.
    auto S_mat = tensor_to_matrix(S, "S_orth");
    const double pivot = options_.get_double("S_CUT");
    BasisSetOrthogonalization orthog(BasisSetOrthogonalization::PartialCholesky, S_mat, 0.0, pivot, 0);
    SharedMatrix transform;
    try {
        transform = orthog.basis_to_orthog_basis();
    } catch (const PsiException& e) {
        // The pivot bound does not bound the smallest reduced eigenvalue.
        // Retry only a failed X^T S X check. Keep the pivot and the same final check.
        if (std::string(e.what()).find("BasisSetOrthogonalization::check_orth:") == std::string::npos) throw;
        constexpr double floor = 1.e-9;
        BasisSetOrthogonalization retry(BasisSetOrthogonalization::PartialCholesky, S_mat, floor, pivot, 0);
        transform = retry.basis_to_orthog_basis();
#pragma omp critical(dlpno_domain_warning)
        outfile->Printf("    DLPNO: recovered local orthogonality (size %zu, rank %d, S_CUT %.3e, reduced floor %.3e).\n",
                        S.dim(0), transform->ncol(), pivot, floor);
    }
    const auto X_chol = matrix_to_tensor(*transform, "X_chol");
    const size_t nmo_final = X_chol.dim(1);
    if (nmo_final == 0) {
        throw PSIEXCEPTION(
            "DLPNO: PAO orthogonalization removed all virtual orbitals in a local domain "
            "(check S_CUT or T_CUT_DO / T_CUT_DO_PRE).");
    }

    einsums::Tensor<double, 2> F_orth = tensor_project(X_chol, F, true, "F_orth");

    einsums::Tensor<double, 1> e("e_orth", nmo_final);
    const einsums::Tensor<double, 2> U = tensor_syev_descending(F_orth, e);

    einsums::Tensor<double, 2> X_final = tensor_gemm<false, false>(X_chol, U, "X_orth");
    return {std::move(X_final), std::move(e)};
}

void DLPNO::setup_orbitals() {
    prepare_reference();

    const int natom = molecule_->natom();
    const int nbf = basisset_->nbf();
    const int nshell = basisset_->nshell();
    const int naux = ribasis_->nbf();
    int nshellri = ribasis_->nshell();
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    int nsomo = naocc - nbocc;

    // Compute number of core orbitals
    if (options_.get_str("FREEZE_CORE") == "TRUE" || options_.get_str("FREEZE_CORE") == "1") {
        ncore_ = 0;
    } else if (options_.get_str("FREEZE_CORE") == "FALSE" || options_.get_str("FREEZE_CORE") == "0") {
        ncore_ = basisset_->n_frozen_core("TRUE", molecule_);
    } else {
        throw PSIEXCEPTION("DLPNO Methods do not yet support custom frozen core policies!");
    }

    // The JK object is first used after macroiteration zero to rebuild the
    // Fock matrix in the rotated Brueckner orbitals. JK::build_JK only
    // constructs the object; compute() is not valid until initialize() has
    // allocated the algorithm-specific integral storage. Keep one initialized
    // object for the whole orbital optimization and only replace its C vectors
    // at each rotation.
    if (brueckner_orbs_ && !jk_) {
        const size_t jk_memory =
            static_cast<size_t>(options_.get_double("SCF_MEM_SAFETY_FACTOR") * memory_ / sizeof(double));
        jk_ = JK::build_JK(basisset_, get_basisset("DF_BASIS_SCF"), options_, false, jk_memory);
        jk_->set_memory(jk_memory);
        jk_->set_do_J(true);
        jk_->set_do_K(true);
        jk_->initialize();
    }

    timer_on("Local MOs");
    using einsums::Tensor;
    namespace la = einsums::linear_algebra;
    const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");

    if (!brueckner_iter_) {
        C_lmo_ = matrix_to_tensor(*C_reference_active_a_, "C_lmo");
        F_ao_ = F_reference_a_;
        if (nsomo) {
            const auto C_aocc = matrix_to_tensor(*C_reference_active_a_, "C_aocc");
            const auto C_docc = matrix_to_tensor(*C_reference_active_b_, "C_docc");
            Tensor<double, 2> C_somo;

            if (nbocc == 0) {
                C_somo = C_aocc;
            } else {
                // Obtain the SOMO space without relying on the energy ordering
                // used by Ca_subset("AO", ...), which can interleave irreps:
                // C_somo' = (1 - C_docc C_docc^T S) C_aocc.
                const auto docc_overlap_aocc = tensor_overlap(C_docc, S_ao, C_aocc, "docc_overlap_aocc");
                Tensor<double, 2> C_somo_projected(C_aocc);
                la::axpy(-1.0, tensor_gemm<false, false>(C_docc, docc_overlap_aocc), &C_somo_projected);

                const auto S_somo = tensor_project(C_somo_projected, S_ao, true, "S_somo");
                Tensor<double, 1> s_somo("SOMO subspace eigenvalues", naocc);
                const auto U_somo = tensor_syev_descending(S_somo, s_somo);

                Tensor<double, 2> X_somo("SOMO orthogonalizer", naocc, nsomo);
                for (int u = 0; u < nsomo; ++u) {
                    const double eigenvalue = s_somo(u);
                    if (eigenvalue <= options_.get_double("S_CUT")) {
                        throw PSIEXCEPTION("Unable to separate the active ROHF DOCC and SOMO subspaces");
                    }
                    const double inv_sqrt = 1.0 / std::sqrt(eigenvalue);
                    for (int p = 0; p < naocc; ++p) {
                        X_somo(p, u) = U_somo(p, u) * inv_sqrt;
                    }
                }
                C_somo = tensor_gemm<false, false>(C_somo_projected, X_somo, "C_somo");
            }

            C_lmo_ = tensor_horzcat(C_docc, C_somo, "C_lmo");
        }
    }
    const auto local_orbitals = options_.get_str("DLPNO_LOCAL_ORBITALS");
    const auto somo_orbitals = options_.get_str("DLPNO_SOMO_ORBITALS");
    const double inverse_power = options_.get_double("DLPNO_LOCAL_PM_INVERSE_POWER");
    const bool pm = local_orbitals == "PIPEK_MEZEY" || local_orbitals == "PIPEK_MEZEY_MBIS";
    const bool boys_or_pm = local_orbitals == "BOYS" || pm;
    // IBO and ER have no Fock term. Only validate a weight for them if the user supplied it.
    const double fock_weight = boys_or_pm || options_["DLPNO_LOCAL_FOCK_WEIGHT"].has_changed()
                                   ? options_.get_double("DLPNO_LOCAL_FOCK_WEIGHT")
                                   : 0.0;
    if (!std::isfinite(fock_weight) || fock_weight < 0.0)
        throw PSIEXCEPTION("DLPNO_LOCAL_FOCK_WEIGHT must be finite and nonnegative");
    if (inverse_power && (!pm || !std::isfinite(inverse_power) || inverse_power <= 1.0))
        throw PSIEXCEPTION("DLPNO_LOCAL_PM_INVERSE_POWER requires Pipek-Mezey localization and m > 1");
    if (!boys_or_pm && (fock_weight || (nsomo > 1 && somo_orbitals == "AUTO")))
        throw PSIEXCEPTION("Fock weighting and AUTO SOMOs require Boys or Pipek-Mezey localization");
    if (nsomo) outfile->Printf("    SOMO orbitals          = %s (%d SOMOs)\n", somo_orbitals.c_str(), nsomo);
    if (fock_weight) outfile->Printf("    Local Fock weight      = %.6g\n", fock_weight);
    if (inverse_power) outfile->Printf("    Local PM inverse power = %.6g\n", inverse_power);

    const Tensor<double, 2> complete_active(C_lmo_);
    const auto C_core_t = matrix_to_tensor(*C_reference_core_, "C_core");
    std::vector<int> do_indices(nbocc), so_indices(nsomo);
    std::iota(do_indices.begin(), do_indices.end(), 0);
    std::iota(so_indices.begin(), so_indices.end(), nbocc);
    brueckner_localization_frame_discontinuous_ = false;
    std::array<Tensor<double, 2>, 2> C_occ;
    for (int s = 0; s < (nsomo ? 2 : 1); ++s) {
        const auto& indices = s == 0 ? do_indices : so_indices;
        Tensor<double, 2>& L = C_occ[s];
        L = subtensor_cols(complete_active, indices);
        const int nloc = static_cast<int>(L.dim(1));
        if (nloc <= 1) continue;
        const bool has_previous = C_lmo_previous_.size() > 0;
        Tensor<double, 2> previous;
        if (has_previous) previous = subtensor_cols(C_lmo_previous_, indices);
        // Localize active occupied orbitals.  A Brueckner rotation changes the
        // occupied subspace between macroiterations, so the previous localizer U
        // cannot be reused verbatim: it is expressed in the old unlocalized
        // basis.  Instead solve the orthogonal Procrustes transport problem
        //
        //   M = C_occ(k)^T S L(k-1) = X Sigma Y^T,   U_guess = X Y^T,
        //
        // and start the localizer from C_occ(k) U_guess.  All localizers below
        // initialize their internal U to the identity, making this exactly
        // equivalent to a warm start in the transported occupied frame.
        Tensor<double, 2> C_localizer_input_t(L);
        double transport_sigma_min = 1.0;
        const bool transport_previous_frame = brueckner_iter_ && nloc > 0 && has_previous &&
                                              static_cast<int>(previous.dim(1)) == nloc;
        if (transport_previous_frame) {
            const auto frame_overlap = tensor_overlap(L, S_ao, previous, "frame_overlap");
            auto [X_opt, sigma, Yt_opt] = la::svd(frame_overlap);
            const auto& X_svd = X_opt.value();
            const auto& Yt_svd = Yt_opt.value();
            Tensor<double, 2> X_rm("X_rm", nloc, nloc);
            Tensor<double, 2> Yt_rm("Yt_rm", nloc, nloc);
            for (int r = 0; r < nloc; ++r) {
                for (int c = 0; c < nloc; ++c) {
                    X_rm(r, c) = X_svd(r, c);
                    Yt_rm(r, c) = Yt_svd(r, c);
                }
            }
            const auto U_guess = tensor_gemm<false, false>(X_rm, Yt_rm, "U_guess");
            C_localizer_input_t = tensor_gemm<false, false>(L, U_guess, "C_localizer_input");

            transport_sigma_min = std::numeric_limits<double>::infinity();
            for (int i = 0; i < nloc; ++i) {
                transport_sigma_min = std::min(transport_sigma_min, sigma(i));
            }
        }
        // Only the initial RHF PM guess is in the energy-sorted SCF frame.
        // Never rotate a transported Brueckner frame or mix spin blocks.
        if (pm && !brueckner_iter_ && options_.get_str("REFERENCE") == "RHF") {
            const auto epsilon = reference_wavefunction_->epsilon_a_subset("AO", "ACTIVE_OCC");
            align_degenerate_occupied(C_localizer_input_t, *epsilon);
        }
        // The occupied projector fixes the SOMO space but its unit eigenvalues
        // do not fix a frame. Use the QRO spin average (Hansen, Liakos and Neese,
        // JCP 135, 214102, 2011) or diagonalize the occupied alpha block alone.
        const bool diagonalize_somos = s == 1 && somo_orbitals != "LOCALIZED";
        const bool auto_somos = diagonalize_somos && somo_orbitals == "AUTO";
        Tensor<double, 2> F_start;
        if (diagonalize_somos) {
            auto F_somo = tensor_project(C_localizer_input_t, F_reference_a_, true, "F_somo");
            if (auto_somos) F_start = F_somo;
            if (somo_orbitals != "FOCK_ALPHA") {
                la::axpy(1.0, tensor_project(C_localizer_input_t, F_reference_b_, true), &F_somo);
                la::scale(0.5, &F_somo);
            }
            Tensor<double, 1> epsilon("SOMO energies", nloc);
            const auto U_somo = tensor_syev_ascending(F_somo, epsilon);
            C_localizer_input_t = tensor_gemm<false, false>(C_localizer_input_t, U_somo, "C_somo");
            if (auto_somos) F_start = tensor_project(U_somo, F_start, true);
        }
        const bool localize = !diagonalize_somos || auto_somos;
        const auto C_localizer_input = localize ? tensor_to_matrix(C_localizer_input_t, "C_localizer_input") : nullptr;

        // Choose algorithm based on user settings
        if (!localize) {
            L = std::move(C_localizer_input_t);
        } else if (boys_or_pm) {
            std::shared_ptr<Localizer> localizer;
            if (local_orbitals == "PIPEK_MEZEY_MBIS") {
                // MBIS is fitted to the current determinant density, not the stale SCF
                // density stored on the reference wavefunction.  Include frozen core
                // orbitals in that density even though only active occupied orbitals
                // participate in the PM rotation.
                auto mbis_density = tensor_gemm<false, true>(complete_active, complete_active, "mbis_density");
                if (nsomo) {
                    const auto C_docc = subtensor_cols(complete_active, do_indices);
                    la::axpy(1.0, tensor_gemm<false, true>(C_docc, C_docc), &mbis_density);
                    la::scale(0.5, &mbis_density);
                }
                if (C_core_t.dim(1) > 0) la::axpy(1.0, tensor_gemm<false, true>(C_core_t, C_core_t), &mbis_density);

                PopulationAnalysisCalc mbis(reference_wavefunction_);
                mbis.set_Da_ao(tensor_to_matrix(mbis_density, "mbis_density"));
                auto populations = mbis.compute_mbis_orbital_populations(C_localizer_input, print_ > 1);
                localizer = std::make_shared<PMLocalizer>(basisset_, C_localizer_input, populations, "MBIS");
                localizer->configure(options_);
            } else {
                localizer = Localizer::build(local_orbitals, basisset_, C_localizer_input, options_);
            }
            localizer->set_pm_inverse_power(inverse_power);
            if (fock_weight) {
                // Subotnik and Head-Gordon, JCP 122, 034109 (2005), Eqs. (1)-(2).
                // Tibor Győri suggested extending the Boys penalty to PM. Append
                // sqrt(lambda/nspin) (F - Tr(F)/n I) as extra quadratic operators.
                // Centering changes only a constant. Only alpha occupies the SOMOs.
                const int nspin = nsomo && s == 0 ? 2 : 1;
                for (int spin = 0; spin < nspin; ++spin) {
                    const auto& F = spin == 0 ? F_reference_a_ : F_reference_b_;
                    auto F_occ = auto_somos ? F_start : tensor_project(C_localizer_input_t, F, true, "F_occ");
                    double trace = 0.0;
                    for (int i = 0; i < nloc; ++i) trace += F_occ(i, i);
                    for (int i = 0; i < nloc; ++i) F_occ(i, i) -= trace / nloc;
                    la::scale(std::sqrt(fock_weight / nspin), &F_occ);
                    localizer->add_weighted_fock(tensor_to_matrix(F_occ, "Weighted occupied Fock"));
                }
            }
            localizer->localize();
            if (!localizer->converged() && (auto_somos || fock_weight || inverse_power))
                throw PSIEXCEPTION("DLPNO: orbital localization did not converge");
            L = matrix_to_tensor(*localizer->L(), "L");
            if (auto_somos) {
                // Keep a spatial gain only if the largest alpha SOMO coupling
                // stays below F_CUT_T or does not exceed its starting value.
                const auto U = matrix_to_tensor(*localizer->U(), "SOMO localization");
                const auto F_local = tensor_project(U, F_start, true);
                double max_start = 0.0, max_local = 0.0;
                for (int i = 0; i < nloc; ++i) {
                    for (int j = 0; j < i; ++j) {
                        max_start = std::max(max_start, std::abs(F_start(i, j)));
                        max_local = std::max(max_local, std::abs(F_local(i, j)));
                    }
                }
                const bool accept = localizer->spatial_gain() > options_.get_double("LOCAL_CONVERGENCE") &&
                                    (max_local < options_.get_double("F_CUT_T") || max_local <= max_start);
                outfile->Printf("    AUTO SOMOs: spatial gain %.3e, max |F_pq(alpha)| %.3e -> %.3e Eh, using %s\n",
                                localizer->spatial_gain(), max_start, max_local, accept ? "LOCALIZED" : "SEMICANONICAL");
                if (!accept) L = std::move(C_localizer_input_t);
            }
        } else if (local_orbitals == "IBO") {
            // Only active occupied orbitals are localized in DLPNO, but Knizia's
            // IAO projector must represent the complete determinant.  Append the
            // unchanged frozen core to the current (possibly Brueckner-rotated)
            // active occupied space without admitting core/valence rotations to
            // the fourth-power IBO optimization.
            auto C_occupied_reference = tensor_to_matrix(
                tensor_horzcat(C_core_t, complete_active, "Complete occupied reference for IAO construction"),
                "Complete occupied reference for IAO construction");

            IBOLocalizer localizer(basisset_, get_basisset("MINAO"), C_localizer_input, C_occupied_reference);
            localizer.configure(options_);
            localizer.set_use_ghosts(options_.get_bool("LOCAL_USE_GHOSTS"));
            localizer.set_condition(options_.get_double("LOCAL_IBO_CONDITION"));
            localizer.set_power(options_.get_int("LOCAL_IBO_POWER"));
            localizer.localize();
            L = matrix_to_tensor(*localizer.L(), "L");
        } else if (local_orbitals == "ER") {
            // The LS-THC AO collocation and coupling factors are invariant under
            // occupied-orbital rotations.  Their construction (grid pruning and
            // AO integral fitting) is substantially more expensive than the
            // subsequent ER optimization, so retain them across all Brueckner
            // macroiterations and only transform x^I_mu into the current LMO frame.
            if (!er_thc_x_ao_ || !er_thc_Z_) {
                timer_on("ER AO THC Factorization");
                auto thc_computer = std::make_shared<LS_THC_Computer>(
                    basisset_->molecule(), basisset_, get_basisset("DF_BASIS_THC"), options_);
                thc_computer->compute_thc_factorization();
                er_thc_x_ao_ = thc_computer->get_x1();
                er_thc_Z_ = thc_computer->get_Z();
                // Symmetrize once before reusing the ER coupling across Brueckner iterations.
                er_thc_Z_->hermitivitize();
                timer_off("ER AO THC Factorization");
            } else if (print_ > 0) {
                outfile->Printf("    Reusing AO THC factors for ER localization.\n\n");
            }
            ERLocalizer localizer(basisset_, C_localizer_input, er_thc_x_ao_, er_thc_Z_);
            localizer.configure(options_);
            localizer.localize();
            L = matrix_to_tensor(*localizer.L(), "L");
        } else {
            throw PSIEXCEPTION("Invalid option for DLPNO_LOCAL_ORBITALS");
        }

        if (transport_previous_frame) {
            // Localization is invariant to occupied-orbital permutations and
            // phases.  Restore those discrete gauges with a global (not greedy)
            // maximum-overlap assignment so that LMO-indexed domains and local
            // amplitudes retain the same identities from one macroiteration to
            // the next.
            const auto localized_overlap = tensor_overlap(previous, S_ao, L, "localized_overlap");
            const auto assignment = maximum_overlap_assignment(localized_overlap);
            Tensor<double, 2> Laligned("Frame-aligned localized occupied orbitals", L.dim(0), L.dim(1));
            double matched_overlap_min = 1.0;
            double matched_overlap_mean = 0.0;
            bool permutation_changed = false;
            for (int i = 0; i < nloc; ++i) {
                const int j = assignment[i];
                const double signed_overlap = localized_overlap(i, j);
                const double phase = signed_overlap < 0.0 ? -1.0 : 1.0;
                const double abs_overlap = std::fabs(signed_overlap);
                matched_overlap_min = std::min(matched_overlap_min, abs_overlap);
                matched_overlap_mean += abs_overlap;
                permutation_changed = permutation_changed || i != j;
                for (int mu = 0; mu < nbf; ++mu) {
                    Laligned(mu, i) = phase * L(mu, j);
                }
            }
            matched_overlap_mean /= nloc;
            L = std::move(Laligned);

            outfile->Printf(
                "    Brueckner LMO frame transport: min singular value = %9.6f, "
                "min/mean matched overlap = %9.6f/%9.6f%s\n",
                transport_sigma_min, matched_overlap_min, matched_overlap_mean,
                permutation_changed ? ", labels restored" : "");

            // These deliberately conservative thresholds only reject history
            // after a genuinely large occupied-subspace motion or localization-
            // branch change; ordinary small Brueckner steps remain continuous.
            constexpr double FRAME_SIGMA_MIN_RESET = 0.90;
            constexpr double FRAME_MATCH_MIN_RESET = 0.80;
            brueckner_localization_frame_discontinuous_ |=
                transport_sigma_min < FRAME_SIGMA_MIN_RESET || matched_overlap_min < FRAME_MATCH_MIN_RESET;
            if (brueckner_localization_frame_discontinuous_) {
                outfile->Printf(
                    "    WARNING: The localized occupied frame changed discontinuously; "
                    "Brueckner mixing/DIIS history will be reset.\n");
            }
        }

        // The accepted, label- and phase-aligned LMOs define the continuation
        // target for the next Brueckner macroiteration.
    }
    C_lmo_ = nsomo ? tensor_horzcat(C_occ[0], C_occ[1], "C_lmo") : std::move(C_occ[0]);
    if (C_lmo_.size() > 0) C_lmo_previous_ = C_lmo_;

    timer_off("Local MOs");

    F_lmo_ = tensor_project(C_lmo_, F_ao_, true, "F_lmo");
    F_lmo_a_ = tensor_project(C_lmo_, F_reference_a_, true, "F_lmo_a");
    F_lmo_b_ = tensor_project(C_lmo_, F_reference_b_, true, "F_lmo_b");

    timer_on("Projected AOs");

    // Form projected atomic orbitals by removing occupied space from the basis
    C_pao_ = Tensor<double, 2>("Projected Atomic Orbitals", nbf, nbf);
    C_pao_.zero();
    for (int mu = 0; mu < nbf; ++mu) C_pao_(mu, mu) = 1.0;
    const auto D_lmo_S = tensor_gemm<false, false>(tensor_gemm<false, true>(C_lmo_, C_lmo_), S_ao);
    la::axpy(-1.0, D_lmo_S, &C_pao_);
    if (ncore_ == 0 && C_core_t.dim(1) > 0) {
        const auto D_core_S = tensor_gemm<false, false>(tensor_gemm<false, true>(C_core_t, C_core_t), S_ao);
        la::axpy(-1.0, D_core_S, &C_pao_);
    }
    S_pao_ = tensor_project(C_pao_, S_ao, true, "S_pao");

    // normalize PAOs
    for (int i = 0; i < nbf; ++i) {
        const double norm2 = S_pao_(i, i);
        const double scale = (norm2 > 1.0e-20) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (int mu = 0; mu < nbf; ++mu) C_pao_(mu, i) *= scale;
    }
    S_pao_ = tensor_project(C_pao_, S_ao, true, "S_pao");
    F_pao_ = tensor_project(C_pao_, F_ao_, true, "F_pao");
    F_lmo_pao_ = tensor_overlap(C_lmo_, F_ao_, C_pao_, "F_lmo_pao");

    timer_off("Projected AOs");

    // map from atomic center to orbital/aux basis function/shell index
    atom_to_bf_.clear();
    atom_to_ribf_.clear();
    atom_to_shell_.clear();
    atom_to_rishell_.clear();

    atom_to_bf_.resize(natom);
    atom_to_ribf_.resize(natom);
    atom_to_shell_.resize(natom);
    atom_to_rishell_.resize(natom);

    for (size_t i = 0; i < nbf; ++i) {
        atom_to_bf_[basisset_->function_to_center(i)].push_back(i);
    }

    for (size_t i = 0; i < naux; ++i) {
        atom_to_ribf_[ribasis_->function_to_center(i)].push_back(i);
    }

    for (size_t s = 0; s < nshell; s++) {
        atom_to_shell_[basisset_->shell_to_center(s)].push_back(s);
    }

    for (size_t s = 0; s < nshellri; s++) {
        atom_to_rishell_[ribasis_->shell_to_center(s)].push_back(s);
    }
}

void DLPNO::brueckner_rotation(const SharedMatrix &C_brueckner_ref, const SharedMatrix &kappa_total) {
    using einsums::Tensor;
    namespace la = einsums::linear_algebra;

    const int naocc = nalpha_ - nfrzc();

    // kappa_total is an absolute, anti-Hermitian orbital coordinate measured
    // from the macroiteration-zero active occupied/virtual frame.  Always
    // rebuilding from that frame makes every DIIS vector refer to the same
    // coordinates and avoids extrapolating the arbitrary LMO localization
    // gauge.  The transpose preserves the historical convention
    // kappa_ia = +t_i^a and kappa_ai = -t_i^a used by this module.
    SharedMatrix U = kappa_total->clone();
    U->expm(4, true);
    const auto C_brueckner_t =
        tensor_gemm<false, true>(matrix_to_tensor(*C_brueckner_ref, "C_brueckner_ref"), matrix_to_tensor(*U, "U"),
                                 "C_brueckner");

    C_lmo_ = tensor_col_block(C_brueckner_t, 0, naocc, "Unlocalized Brueckner occupied orbitals");

    // The same spatial orbitals define both spins. Rebuild J[Da+Db], Ka and
    // Kb independently; the RHF limit then reduces to H + 2J - K.
    timer_on("Rebuilding Fock matrix");
    const int nbocc = nbeta_ - nfrzc();
    const auto C_core_t = matrix_to_tensor(*C_reference_core_, "C_core");
    const auto C_active_b_t = tensor_col_block(C_lmo_, 0, nbocc, "C_active_b");
    const auto C_occ_a_t = tensor_horzcat(C_core_t, C_lmo_, "C_occ_a");
    const auto C_occ_b_t = tensor_horzcat(C_core_t, C_active_b_t, "C_occ_b");
    C_reference_active_a_ = tensor_to_matrix(C_lmo_, "C_reference_active_a");
    C_reference_active_b_ = tensor_to_matrix(C_active_b_t, "C_reference_active_b");
    C_reference_occ_ = tensor_to_matrix(C_occ_a_t, "C_reference_occ");
    SharedMatrix C_occ_b = tensor_to_matrix(C_occ_b_t, "C_occ_b");
    auto& C_left = jk_->C_left();
    auto& C_right = jk_->C_right();
    C_left.clear();
    C_right.clear();
    C_left.push_back(C_reference_occ_);
    C_left.push_back(C_occ_b);
    jk_->compute();

    const auto H_ao = matrix_to_tensor(*H_, "H_ao");
    auto J_total = matrix_to_tensor(*jk_->J()[0], "J_total");
    la::axpy(1.0, matrix_to_tensor(*jk_->J()[1], "J_b"), &J_total);
    F_reference_a_ = H_ao;
    la::axpy(1.0, J_total, &F_reference_a_);
    la::axpy(-1.0, matrix_to_tensor(*jk_->K()[0], "K_a"), &F_reference_a_);
    F_reference_b_ = H_ao;
    la::axpy(1.0, J_total, &F_reference_b_);
    la::axpy(-1.0, matrix_to_tensor(*jk_->K()[1], "K_b"), &F_reference_b_);
    F_ao_ = F_reference_a_;

    const auto D_a = tensor_gemm<false, true>(C_occ_a_t, C_occ_a_t, "D_a");
    const auto D_b = tensor_gemm<false, true>(C_occ_b_t, C_occ_b_t, "D_b");
    // E_ref = (1/2) sum_sigma Tr[D_sigma (H + F_sigma)] + E_nuc
    Tensor<double, 2> H_plus_F_a(H_ao);
    la::axpy(1.0, F_reference_a_, &H_plus_F_a);
    Tensor<double, 2> H_plus_F_b(H_ao);
    la::axpy(1.0, F_reference_b_, &H_plus_F_b);
    reference_energy_ = 0.5 * (la::dot(H_plus_F_a, D_a) + la::dot(H_plus_F_b, D_b)) +
        molecule_->nuclear_repulsion_energy(reference_wavefunction_->get_dipole_field_strength());
    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    set_scalar_variable("BRUECKNER REFERENCE ENERGY", reference_energy_);
    // Preserve the input wavefunction and SCF TOTAL ENERGY for provenance.
    Ca_ = tensor_to_matrix(tensor_horzcat(C_core_t, C_brueckner_t, "Ca_brueckner"), "Ca");
    Cb_ = Ca_->clone();
    Fa_ = tensor_to_matrix(F_reference_a_, "Fa");
    Fb_ = tensor_to_matrix(F_reference_b_, "Fb");
    Da_ = tensor_to_matrix(D_a, "Da");
    Db_ = tensor_to_matrix(D_b, "Db");
    outfile->Printf("\n  Updated Brueckner determinant energy: %16.12f\n", reference_energy_);
    timer_off("Rebuilding Fock matrix");
}

void DLPNO::lmo_canonicalize() {
    using einsums::Tensor;
    namespace la = einsums::linear_algebra;

    // Never mix different ROHF occupation classes during canonicalization.
    const int nbocc = nbeta_ - nfrzc(), naocc = nalpha_ - nfrzc();
    const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
    Tensor<double, 2> F_average(F_reference_a_);
    la::axpy(1.0, F_reference_b_, &F_average);
    la::scale(0.5, &F_average);
    std::array<Tensor<double, 2>, 2> C_occ;
    for (int s = 0; s < 2; ++s) {
        const int first = s == 0 ? 0 : nbocc;
        const int count = s == 0 ? nbocc : naocc - nbocc;
        const auto& F = s == 0 ? F_reference_b_ : F_average;
        auto& C = C_occ[s];
        C = tensor_col_block(C_lmo_, static_cast<size_t>(first), static_cast<size_t>(count), "C_occ_s");
        if (count <= 1) continue;
        const auto F_block = tensor_project(C, F, true, "F_block");
        const auto S_block = tensor_project(C, S_ao, true, "S_block");
        auto [X, e] = orthocanonicalizer_tensor(S_block, F_block);
        if (X.dim(1) != static_cast<size_t>(count)) throw PSIEXCEPTION("Lost rank in occupied orbital rotation.");
        C = tensor_gemm<false, false>(C, X, "C_occ_canon");
    }
    C_lmo_ = tensor_horzcat(C_occ[0], C_occ[1], "C_lmo");
}

// Only discard columns that vanish identically on the grid block. A localized
// orbital can have tails outside its parent atom, even after AO screening.
static std::vector<int> grid_orbitals(const einsums::Tensor<double, 2>& C, const std::vector<int>& bfs) {
    std::vector<int> orbitals;
    const size_t n = C.dim(1);
    orbitals.reserve(n);
    for (size_t a = 0; a < n; ++a) {
        for (int mu : bfs) {
            if (C.data()[mu * n + a] == 0.0) continue;
            orbitals.push_back(a);
            break;
        }
    }
    return orbitals;
}

// Accumulate sum_p w_p phi_i(p)^2 phi_j(p)^2 with at most 128 rows of
// temporary output per worker. Lock only the scatter, never the contraction.
static void accumulate_doi(const einsums::Tensor<double, 2>& weighted, const einsums::Tensor<double, 2>& phi,
                           const std::vector<int>& rows, const std::vector<int>& cols,
                           einsums::Tensor<double, 2>& doi, std::array<std::mutex, 64>& locks) {
    if (cols.empty()) return;
    constexpr size_t tile = 128;
    for (size_t first = 0; first < rows.size(); first += tile) {
        const size_t count = std::min(tile, rows.size() - first);
        einsums::Tensor<double, 2> panel("DOI rows", weighted.dim(0), count);
        for (size_t p = 0; p < weighted.dim(0); ++p)
            std::copy_n(weighted.data() + p * rows.size() + first, count, panel.data() + p * count);
        const auto block = tensor_gemm<true, false>(panel, phi, "DOI contribution");
        for (size_t i = 0; i < count; ++i) {
            const size_t row = rows[first + i];
            auto* out = doi.data() + row * doi.dim(1);
            const auto* in = block.data() + i * cols.size();
            std::lock_guard<std::mutex> guard(locks[row % locks.size()]);
            for (size_t j = 0; j < cols.size(); ++j) out[cols[j]] += in[j];
        }
    }
}

void DLPNO::compute_overlap_ints() {
    using einsums::Tensor;

    const int nbf = basisset_->nbf();
    const int naocc = nalpha_ - nfrzc();
    const int npao = static_cast<int>(C_pao_.dim(1));  // same as nbf

    timer_on("Construct Grid");
    // Create a grid for the DOI integrals
    std::map<std::string, std::string> grid_init_str_options = {
        {"DFT_PRUNING_SCHEME", options_.get_str("DOI_PRUNING_SCHEME")},
        {"DFT_RADIAL_SCHEME",  "TREUTLER"},
        {"DFT_NUCLEAR_SCHEME", "TREUTLER"},
        {"DFT_GRID_NAME",      ""},
        {"DFT_BLOCK_SCHEME",   "OCTREE"},
    };
    std::map<std::string, int> grid_init_int_options = {
        {"DFT_SPHERICAL_POINTS", options_.get_int("DOI_SPHERICAL_POINTS")},
        {"DFT_RADIAL_POINTS",    options_.get_int("DOI_RADIAL_POINTS")},
        {"DFT_BLOCK_MIN_POINTS", 100},
        {"DFT_BLOCK_MAX_POINTS", 256},
    };
    std::map<std::string, double> grid_init_float_options = {
        {"DFT_BASIS_TOLERANCE",   options_.get_double("DOI_BASIS_TOLERANCE")},
        {"DFT_BS_RADIUS_ALPHA",   1.0},
        {"DFT_PRUNING_ALPHA",     1.0},
        {"DFT_BLOCK_MAX_RADIUS",  3.0},
        {"DFT_WEIGHTS_TOLERANCE", 1e-15},
    };
    auto grid = DFTGrid(molecule_, basisset_, grid_init_int_options, grid_init_str_options, grid_init_float_options, options_);
    timer_off("Construct Grid");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif
    std::vector<std::shared_ptr<BasisFunctions>> point_funcs(nthread);
    for (auto& points : point_funcs)
        points = std::make_shared<BasisFunctions>(basisset_, grid.max_points(), nbf);

    // Only Qab consults the PAO-PAO DOI. MP2 and unscreened Qab need no uv grid contraction.
    const bool need_uv = algorithm_ != DLPNOMethod::MP2 && options_.get_double("T_CUT_DO_UV") > 0.0;
    DOI_ij_ = Tensor<double, 2>("(i,j) Differential Overlap Integrals", naocc, naocc);
    DOI_iu_ = Tensor<double, 2>("(i,u) Differential Overlap Integrals", naocc, npao);
    DOI_uv_ = Tensor<double, 2>("(u,v) Differential Overlap Integrals", need_uv ? npao : 0, need_uv ? npao : 0);
    DOI_ij_.zero();
    DOI_iu_.zero();
    if (need_uv) DOI_uv_.zero();
    std::array<std::mutex, 64> row_locks;

    timer_on("Integration");
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t Q = 0; Q < grid.blocks().size(); Q++) {
        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        std::shared_ptr<BlockOPoints> block = grid.blocks()[Q];
        const size_t nbf_block = static_cast<size_t>(block->local_nbf());
        const size_t npoints_block = static_cast<size_t>(block->npoints());
        if (nbf_block == 0 || npoints_block == 0) continue;

        // compute values of each basis function at each point in this block
        point_funcs[thread]->compute_functions(block);

        // the values we just computed (max_points x max_functions)
        auto point_values = point_funcs[thread]->basis_values()["PHI"];
        const double* const* pv_ptr = point_values->pointer();

        const std::vector<int>& bf_map = block->functions_local_to_global();

        // resize point_values buffer to size of this block
        Tensor<double, 2> point_values_trim("DFTGrid PHI Buffer", npoints_block, nbf_block);
        for (size_t p = 0; p < npoints_block; p++) {
            ::memcpy(&point_values_trim(p, 0), pv_ptr[p], nbf_block * sizeof(double));
        }

        const auto lmos = grid_orbitals(C_lmo_, bf_map);
        const auto paos = grid_orbitals(C_pao_, bf_map);
        const auto C_lmo_slice = subtensor_rows_and_cols(C_lmo_, bf_map, lmos);
        const auto C_pao_slice = subtensor_rows_and_cols(C_pao_, bf_map, paos);
        auto phi_lmo = tensor_gemm<false, false>(point_values_trim, C_lmo_slice, "phi_lmo");
        auto phi_pao = tensor_gemm<false, false>(point_values_trim, C_pao_slice, "phi_pao");
        Tensor<double, 2> phi_lmo_w("phi_lmo_w", npoints_block, lmos.size());
        Tensor<double, 2> phi_pao_w("phi_pao_w", npoints_block, need_uv ? paos.size() : 0);
        for (size_t p = 0; p < npoints_block; ++p) {
            const double wp = block->w()[p];
            for (size_t i = 0; i < lmos.size(); ++i) {
                const size_t pi = p * lmos.size() + i;
                const double value = phi_lmo.data()[pi];
                phi_lmo.data()[pi] = value * value;
                phi_lmo_w.data()[pi] = wp * (value * value);
            }
            for (size_t u = 0; u < paos.size(); ++u) {
                const size_t pu = p * paos.size() + u;
                const double value = phi_pao.data()[pu];
                phi_pao.data()[pu] = value * value;
                if (need_uv) phi_pao_w.data()[pu] = wp * (value * value);
            }
        }
        accumulate_doi(phi_lmo_w, phi_lmo, lmos, lmos, DOI_ij_, row_locks);
        accumulate_doi(phi_lmo_w, phi_pao, lmos, paos, DOI_iu_, row_locks);
        if (need_uv) accumulate_doi(phi_pao_w, phi_pao, paos, paos, DOI_uv_, row_locks);
    }
    timer_off("Integration");

    for (size_t idx = 0; idx < DOI_ij_.size(); ++idx) DOI_ij_.data()[idx] = std::sqrt(DOI_ij_.data()[idx]);
    for (size_t idx = 0; idx < DOI_iu_.size(); ++idx) DOI_iu_.data()[idx] = std::sqrt(DOI_iu_.data()[idx]);
    for (size_t idx = 0; idx < DOI_uv_.size(); ++idx) DOI_uv_.data()[idx] = std::sqrt(DOI_uv_.data()[idx]);
}

void DLPNO::compute_dipole_ints() {
    using einsums::Tensor;
    namespace la = einsums::linear_algebra;

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nbf = static_cast<int>(C_lmo_.dim(0));
    const bool open_shell = naocc != nbocc;

    // The dipole estimate is well-defined only for pairs of doubly occupied
    // orbitals in a high-spin open-shell reference.  Pairs involving at least
    // one singly occupied orbital are retained unconditionally below, so no
    // transition-dipole domains are needed for the SOMOs here.
    const int ndipole_occ = open_shell ? nbocc : naocc;

    // The inactive/external part of the high-spin Dyall Hamiltonian uses the
    // spin-free ROHF Fock matrix (Saitow et al., Eq. 9).  For a high-spin
    // determinant this is exactly (F_alpha + F_beta) / 2, giving J - K / 2
    // for each SOMO.  Keep the original matrices in the RHF path so its
    // arithmetic remains unchanged.
    Tensor<double, 2> F_lmo_rohf, F_pao_rohf;
    const Tensor<double, 2>* F_lmo_dipole = &F_lmo_;
    const Tensor<double, 2>* F_pao_dipole = &F_pao_;
    if (open_shell) {
        Tensor<double, 2> F_rohf(F_reference_a_);
        la::axpy(1.0, F_reference_b_, &F_rohf);
        la::scale(0.5, &F_rohf);
        F_lmo_rohf = tensor_project(C_lmo_, F_rohf, true, "F_lmo_rohf");
        F_pao_rohf = tensor_project(C_pao_, F_rohf, true, "F_pao_rohf");
        F_lmo_dipole = &F_lmo_rohf;
        F_pao_dipole = &F_pao_rohf;
    }

    const auto ao_dipole = MintsHelper(basisset_, options_).ao_dipole();
    const auto dipx_ao = matrix_to_tensor(*ao_dipole[0], "ao_dipx");
    const auto dipy_ao = matrix_to_tensor(*ao_dipole[1], "ao_dipy");
    const auto dipz_ao = matrix_to_tensor(*ao_dipole[2], "ao_dipz");

    const auto lmo_lmo_dipx = tensor_project(C_lmo_, dipx_ao, true, "lmo_lmo_dipx");
    const auto lmo_lmo_dipy = tensor_project(C_lmo_, dipy_ao, true, "lmo_lmo_dipy");
    const auto lmo_lmo_dipz = tensor_project(C_lmo_, dipz_ao, true, "lmo_lmo_dipz");

    const auto lmo_pao_dipx = tensor_overlap(C_lmo_, dipx_ao, C_pao_, "lmo_pao_dipx");
    const auto lmo_pao_dipy = tensor_overlap(C_lmo_, dipy_ao, C_pao_, "lmo_pao_dipy");
    const auto lmo_pao_dipz = tensor_overlap(C_lmo_, dipz_ao, C_pao_, "lmo_pao_dipz");

    // < i | dipole | i >
    std::vector<Vector3> R_i;
    R_i.reserve(ndipole_occ);

    // < i | dipole | u >
    std::vector<std::vector<Vector3>> lmo_pao_dr(ndipole_occ);

    // e_u
    std::vector<Tensor<double, 1>> lmo_pao_e(ndipole_occ);

    for (int i = 0; i < ndipole_occ; ++i) {
        R_i.push_back(Vector3(lmo_lmo_dipx(i, i), lmo_lmo_dipy(i, i), lmo_lmo_dipz(i, i)));
    }

    if (schur_) {
        X_dipole_.clear();
        X_dipole_.resize(ndipole_occ);
        mu_dipole_.clear();
        mu_dipole_.resize(ndipole_occ);
        eps_dipole_.clear();
        eps_dipole_.resize(ndipole_occ);
        dipole_paos_.resize(ndipole_occ);
        dipole_centers_ = Tensor<double, 2>("dipole_centers", ndipole_occ, 3);
        dipole_centers_.zero();
    }
    OmpFirstError dipole_error;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < ndipole_occ; ++i) {
        if (dipole_error.has_error()) continue;
        try {
            std::vector<int> pao_inds;
            for (int u = 0; u < nbf; u++) {
                if (T_CUT_DO_PRE_ <= 0.0 || fabs(DOI_iu_(i, u)) > T_CUT_DO_PRE_) {
                    pao_inds.push_back(u);
                }
            }
            pao_inds = contract_lists(pao_inds, atom_to_bf_);

            const auto S_pao_i = subtensor_rows_and_cols(S_pao_, pao_inds, pao_inds);
            const auto F_pao_i = subtensor_rows_and_cols(*F_pao_dipole, pao_inds, pao_inds);

            auto [X_pao_i, e_pao_i] = orthocanonicalizer_tensor(S_pao_i, F_pao_i);

            const auto lmo_pao_dipx_i = tensor_gemm<false, false>(subtensor_rows_and_cols(lmo_pao_dipx, {i}, pao_inds), X_pao_i);
            const auto lmo_pao_dipy_i = tensor_gemm<false, false>(subtensor_rows_and_cols(lmo_pao_dipy, {i}, pao_inds), X_pao_i);
            const auto lmo_pao_dipz_i = tensor_gemm<false, false>(subtensor_rows_and_cols(lmo_pao_dipz, {i}, pao_inds), X_pao_i);

            const int npao_i = static_cast<int>(X_pao_i.dim(1));
            lmo_pao_dr[i].reserve(npao_i);
            for (int u = 0; u < npao_i; u++) {
                lmo_pao_dr[i].push_back(Vector3(lmo_pao_dipx_i(0, u), lmo_pao_dipy_i(0, u), lmo_pao_dipz_i(0, u)));
            }
            if (schur_) {
                X_dipole_[i] = std::move(X_pao_i);
                eps_dipole_[i] = e_pao_i;
                dipole_paos_[i] = std::move(pao_inds);
                mu_dipole_[i] = Tensor<double, 2>("mu_dipole", npao_i, 3);
                for (int d = 0; d < 3; ++d) {
                    dipole_centers_(i, d) = R_i[i][d];
                    for (int a = 0; a < npao_i; ++a) mu_dipole_[i](a, d) = lmo_pao_dr[i][a][d];
                }
            }
            lmo_pao_e[i] = std::move(e_pao_i);
        } catch (const std::exception& e) {
            dipole_error.record("Dipole LMO " + std::to_string(i), e);
        } catch (...) {
            dipole_error.record_unknown("dipole PAO domain");
        }
    }
    dipole_error.rethrow_if_failed();

    if (schur_) {
        fock_neighbors_.assign(naocc, {});
        const double cutoff = options_.get_double("F_CUT");
        for (int i = 0; i < naocc; ++i)
            for (int k = 0; k < naocc; ++k)
                if (i != k && std::fabs(F_lmo_(i, k)) > cutoff) fock_neighbors_[i].push_back(k);
    }
    dipole_pair_e_ = Tensor<double, 2>("Dipole SC MP2 Energies", naocc, naocc);
    dipole_pair_e_bound_ = Tensor<double, 2>("Parallel Dipole SC MP2 Energies", naocc, naocc);
    dipole_pair_e_.zero();
    dipole_pair_e_bound_.zero();

    // Each i < j iteration owns both symmetric entries of the dipole pair matrices.
    size_t n_somo_pairs_retained = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : n_somo_pairs_retained)
    for (int i = 0; i < naocc; ++i) {
        for (int j = i + 1; j < naocc; ++j) {
            // In the open-shell dipole/SC-NEVPT prescreen, a pair energy cannot
            // be defined reliably for DOCC-SOMO (ip) or SOMO-SOMO (pq) pairs.
            // Saitow et al., J. Chem. Phys. 146, 164105 (2017),
            // DOI: 10.1063/1.4981521, therefore keep every such pair in the
            // crude guess.  An infinite screening bound makes prep_sparsity()
            // retain the pair, while leaving its dipole
            // correction at zero; the later PAO pair-energy screen decides it.
            if (open_shell && (i >= nbocc || j >= nbocc)) {
                const double keep_pair = std::numeric_limits<double>::infinity();
                dipole_pair_e_bound_(i, j) = keep_pair;
                dipole_pair_e_bound_(j, i) = keep_pair;
                ++n_somo_pairs_retained;
                continue;
            }

            const auto R_ij = R_i[i] - R_i[j];
            const double r_ij = R_ij.norm();
            // A coincident centroid has no dipole axis. Retain this pair for
            // the PAO energy screen and leave its dipole correction at zero.
            if (!std::isfinite(r_ij) || r_ij <= 1.e-12) {
                dipole_pair_e_bound_(i, j) = dipole_pair_e_bound_(j, i) = std::numeric_limits<double>::infinity();
                continue;
            }
            const auto Rh_ij = R_ij / r_ij;
            const double F_ii_jj = (*F_lmo_dipole)(i, i) + (*F_lmo_dipole)(j, j);

            double dipole_pair_e_temp = 0.0;
            double dipole_pair_e_bound_temp = 0.0;

            for (size_t u = 0; u < lmo_pao_dr[i].size(); ++u) {
                const auto& iu = lmo_pao_dr[i][u];
                const double iu_sq = iu.dot(iu);
                const double iu_parallel = iu.dot(Rh_ij);
                for (size_t v = 0; v < lmo_pao_dr[j].size(); ++v) {
                    const auto& jv = lmo_pao_dr[j][v];

                    double num_actual = iu.dot(jv) - 3 * (iu_parallel * jv.dot(Rh_ij));
                    num_actual *= num_actual;

                    // Conservative parallel-dipole bound (Guo et al.,
                    // J. Chem. Phys. 144, 094111 (2016), Eq. 25).  The norm
                    // product is essential: using iu.dot(jv) can vanish for
                    // orthogonal transition dipoles and underestimate a pair.
                    const double num_bound = 4 * iu_sq * jv.dot(jv);
                    const double denom = (lmo_pao_e[i](u) + lmo_pao_e[j](v)) - F_ii_jj;

                    dipole_pair_e_temp += (num_actual / denom);
                    dipole_pair_e_bound_temp += (num_bound / denom);
                }
            }

            const double prefactor = -4 * pow(r_ij, -6);
            dipole_pair_e_temp *= prefactor;
            dipole_pair_e_bound_temp *= prefactor;

            dipole_pair_e_(i, j) = dipole_pair_e_temp;
            dipole_pair_e_(j, i) = dipole_pair_e_temp;

            dipole_pair_e_bound_(i, j) = dipole_pair_e_bound_temp;
            dipole_pair_e_bound_(j, i) = dipole_pair_e_bound_temp;
        }
    }

    if (open_shell) {
        outfile->Printf("    Retained %zu SOMO-containing pairs through dipole prescreening.\n", n_somo_pairs_retained);
    }
}


// Atomic Mulliken populations for the RI domain screen (Jiang Eqs. 63-64).
// Sum C_ui (SC)_ui over each center. Splitting overlap by individual AO
// component weights makes the selection depend on the laboratory axes.
einsums::Tensor<double, 2> DLPNO::lmo_populations() const {
    const int nbf = basisset_->nbf(), naocc = nalpha_ - nfrzc();
    const auto S = matrix_to_tensor(*reference_wavefunction_->S(), "S");
    const auto SC = tensor_gemm<false, false>(S, C_lmo_);
    einsums::Tensor<double, 2> mkn_pop_ia("lmo_populations", naocc, molecule_->natom());
    mkn_pop_ia.zero();
    std::vector<int> atom(nbf);
    for (int u = 0; u < nbf; ++u) atom[u] = basisset_->function_to_center(u);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        double* mkn_pop = &mkn_pop_ia(i, 0);
        for (int u = 0; u < nbf; ++u) mkn_pop[atom[u]] += C_lmo_(u, i) * SC(u, i);
    }
    return mkn_pop_ia;
}

// Keep an atom intact, including when no populated center clears the
// threshold. Invalid populations leave an empty result for the serial check.
static std::vector<int> fitting_atoms(int i, const double* population, const SparseMap& blocks, double cutoff) {
    std::vector<int> atoms;
    double largest = 0.0;
    int best = -1;
    for (int a = 0; a < static_cast<int>(blocks.size()); ++a) {
        const double weight = std::fabs(population[a]);
        if (!std::isfinite(weight)) return {};
        if (blocks[a].empty()) continue;
        if (weight > largest) {
            largest = weight;
            best = a;
        }
        if (cutoff <= 0.0 || weight > cutoff) atoms.push_back(a);
    }
    if (best < 0) return {};
    if (atoms.empty()) {
        atoms.push_back(best);
#pragma omp critical(dlpno_domain_warning)
        outfile->Printf("    DLPNO: empty Mulliken screen for LMO %d at %.3e, retaining atom %d (max |population| %.6e).\n",
                        i, cutoff, best, largest);
    }
    return atoms;
}

std::pair<SparseMap, SparseMap> DLPNO::lmo_domains(double t_cut_mkn, double t_cut_do) const {
    const int naocc = nalpha_ - nfrzc();
    const int nbf = basisset_->nbf(), npao = static_cast<int>(C_pao_.dim(1));
    SparseMap lmo_to_ribfs(naocc), lmo_to_paos(naocc);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        // Local density fitting domains from atomic Mulliken populations for this orbital.
        const double* mkn_pop = &lmo_populations_(i, 0);
        for (const int a : fitting_atoms(i, mkn_pop, atom_to_ribf_, t_cut_mkn)) {
            const auto& block = atom_to_ribf_[a];
            lmo_to_ribfs[i].insert(lmo_to_ribfs[i].end(), block.begin(), block.end());
        }

        // PAO domains determined by differential overlap integral
        std::vector<int> paos_i;
        for (int u = 0; u < nbf; ++u) {
            if (t_cut_do <= 0.0 || std::fabs(DOI_iu_(i, u)) > t_cut_do) paos_i.push_back(u);
        }
        // if any PAO on an atom is in the list, we take all of the PAOs on that atom
        lmo_to_paos[i] = contract_lists(paos_i, atom_to_bf_);
        // The appended SOMOs are mandatory beta virtuals and must be present in every triples domain.
        for (int u = nbf; u < npao; ++u) lmo_to_paos[i].push_back(u);
    }
    for (int i = 0; i < naocc; ++i) {
        if (lmo_to_ribfs[i].empty()) {
            throw PSIEXCEPTION(
                "DLPNO: empty auxiliary fitting domain for LMO " + std::to_string(i) +
                " (invalid populations or missing auxiliary centers).");
        }
        if (static_cast<int>(lmo_to_paos[i].size()) <= (npao - nbf)) {
            throw PSIEXCEPTION(
                "DLPNO: empty external PAO virtual domain for LMO " + std::to_string(i) +
                " (decrease T_CUT_DO / T_CUT_DO_PRE).");
        }
    }
    return {std::move(lmo_to_ribfs), std::move(lmo_to_paos)};
}

void DLPNO::prep_sparsity(bool initial, bool final) {
    const double t_cut_clmo = options_.get_double("T_CUT_CLMO");
    const double t_cut_cpao = options_.get_double("T_CUT_CPAO");
    const double t_cut_do_ij = options_.get_double("T_CUT_DO_IJ");
    const int natom = molecule_->natom();
    const int nbf = basisset_->nbf();
    const int naux = ribasis_->nbf();
    const int naocc = nalpha_ - nfrzc();
    const int npao = static_cast<int>(C_pao_.dim(1));  // either nbf or nbf + nsomo, depending on stage of computation

    auto bf_to_atom = std::vector<int>(nbf);
    auto ribf_to_atom = std::vector<int>(naux);

    for (size_t i = 0; i < nbf; ++i) {
        bf_to_atom[i] = basisset_->function_to_center(i);
    }

    for (size_t i = 0; i < naux; ++i) {
        ribf_to_atom[i] = ribasis_->function_to_center(i);
    }

    if (!final) {
        outfile->Printf("  ==> Forming Local MO Domains <==\n");

        // map from LMO to local DF domain (aux basis functions)
        // locality determined via mulliken charges

        lmo_to_ribfs_.clear();
        lmo_to_riatoms_.clear();

        lmo_to_ribfs_.resize(naocc);
        lmo_to_riatoms_.resize(naocc);

        if (initial) lmo_populations_ = lmo_populations();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < naocc; ++i) {
            const double* mkn_pop = &lmo_populations_(i, 0);
            lmo_to_riatoms_[i] = fitting_atoms(i, mkn_pop, atom_to_ribf_, T_CUT_MKN_);
            for (const int a : lmo_to_riatoms_[i]) {
                const auto& block = atom_to_ribf_[a];
                lmo_to_ribfs_[i].insert(lmo_to_ribfs_[i].end(), block.begin(), block.end());
            }
        }
    } // end if

    // map from LMO to local virtual domain (PAOs)
    // locality determined via differential overlap integrals

    lmo_to_paos_.resize(naocc);
    lmo_to_paoatoms_.resize(naocc);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        // PAO domains determined by differential overlap integral
        std::vector<int> lmo_to_paos_temp;
        for (int u = 0; u < nbf; ++u) {
            if (T_CUT_DO_ <= 0.0 || fabs(DOI_iu_(i, u)) > T_CUT_DO_) {
                lmo_to_paos_temp.push_back(u);
            }
        }

        // if any PAO on an atom is in the list, we take all of the PAOs on that atom
        lmo_to_paos_[i] = contract_lists(lmo_to_paos_temp, atom_to_bf_);

        // contains the same information as previous map
        lmo_to_paoatoms_[i] = block_list(lmo_to_paos_[i], bf_to_atom);

        // Add SOMOs to each LMO (does not affect closed-shell case)
        if (final) {
            for (int u = nbf; u < npao; ++u) {
                lmo_to_paos_[i].push_back(u);
            } // end for
        } // end if
    }

    for (int i = 0; i < naocc; ++i) {
        if (lmo_to_ribfs_[i].empty()) {
            throw PSIEXCEPTION(
                "DLPNO: empty auxiliary fitting domain for LMO " + std::to_string(i) +
                " (invalid populations or missing auxiliary centers).");
        }
        if (static_cast<int>(lmo_to_paos_[i].size()) <= (final ? (npao - nbf) : 0)) {
            throw PSIEXCEPTION(
                "DLPNO: empty external PAO virtual domain for LMO " + std::to_string(i) +
                " (decrease T_CUT_DO).");
        }
    }

    // map from LMO to local occupied domain (other LMOs)
    // locality determined via differential overlap integrals
    //   and also approximated pair energies from dipole integrals
    // This is only performed in the initial step to eliminate dipole pairs
    if (initial) {
        // Each Brueckner macroiteration starts a new pair space. Rebuild all
        // three maps together: resize alone retains old rows and appending
        // pairs leaves duplicate entries with inconsistent reverse indices.
        i_j_to_ij_.assign(naocc, std::vector<int>(naocc, -1));
        ij_to_i_j_.clear();
        ij_to_ji_.clear();
        de_dipole_ = 0.0;

        for (int i = 0, ij = 0; i < naocc; i++) {
            for (int j = 0; j < naocc; j++) {
                bool overlap_big = (DOI_ij_(i, j) > t_cut_do_ij);
                bool energy_big = (fabs(dipole_pair_e_bound_(i, j)) > T_CUT_PRE_);

                if (overlap_big || energy_big || i == j) {
                    i_j_to_ij_[i][j] = ij;
                    ij_to_i_j_.push_back(std::make_pair(i, j));
                    ij++;
                } else {
                    // The -4 dipole estimate includes both (i,j) and (j,i).
                    // This loop visits both, so add half per ordered pair.
                    // Diagonal pairs are always retained above.
                    de_dipole_ += 0.5 * dipole_pair_e_(i, j);
                }
            }
        }

        const int n_lmo_pairs = ij_to_i_j_.size();

        for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
            size_t i, j;
            std::tie(i, j) = ij_to_i_j_[ij];
            ij_to_ji_.push_back(i_j_to_ij_[j][i]);
        }
    } // end if

    print_aux_domains();
    print_pao_domains();
    print_lmo_domains(initial);

    outfile->Printf("\n  ==> Merging LMO Domains into LMO Pair Domains <==\n");

    // map from (LMO, LMO) pair to local auxiliary and virtual domains
    // LMO pair domains are the union of LMO domains

    const int n_lmo_pairs = ij_to_i_j_.size();

    lmopair_to_paos_.resize(n_lmo_pairs);
    lmopair_to_paoatoms_.resize(n_lmo_pairs);
    lmopair_to_ribfs_.resize(n_lmo_pairs);
    lmopair_to_riatoms_.resize(n_lmo_pairs);

    // Keep the original LMO lists for all i != j unions and the coarse MP2 screen.
    // Standalone MP2 uses its first pass for the actual energy, with no crude screen.
    const bool crude = initial && algorithm_ != DLPNOMethod::MP2;
    const bool enrich_diagonal = !crude && T_CUT_MKN_DIAG_ < T_CUT_MKN_;
    SparseMap diagonal_riatoms(enrich_diagonal ? naocc : 0);

#pragma omp parallel for
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        size_t i, j;
        std::tie(i, j) = ij_to_i_j_[ij];

        lmopair_to_paos_[ij] = merge_lists(lmo_to_paos_[i], lmo_to_paos_[j]);
        lmopair_to_paoatoms_[ij] = merge_lists(lmo_to_paoatoms_[i], lmo_to_paoatoms_[j]);

        if (enrich_diagonal && i == j) {
            // Rebuild Q_ii in atom order after pair compaction as well as before it.
            auto& aux = lmopair_to_ribfs_[ij];
            aux.clear();
            const double* population = &lmo_populations_(i, 0);
            diagonal_riatoms[i] = fitting_atoms(i, population, atom_to_ribf_, T_CUT_MKN_DIAG_);
            for (const int a : diagonal_riatoms[i]) {
                const auto& block = atom_to_ribf_[a];
                aux.insert(aux.end(), block.begin(), block.end());
            }
            lmopair_to_riatoms_[ij] = diagonal_riatoms[i];
        } else {
            lmopair_to_ribfs_[ij] = merge_lists(lmo_to_ribfs_[i], lmo_to_ribfs_[j]);
            lmopair_to_riatoms_[ij] = merge_lists(lmo_to_riatoms_[i], lmo_to_riatoms_[j]);
        }
    }

    if (enrich_diagonal) {
        size_t before = 0, after = 0, changed = 0;
        for (int i = 0; i < naocc; ++i) {
            const size_t naux_ii = lmopair_to_ribfs_[i_j_to_ij_[i][i]].size();
            before += lmo_to_ribfs_[i].size();
            after += naux_ii;
            changed += naux_ii > lmo_to_ribfs_[i].size();
        }
        outfile->Printf("    Diagonal RI (%s, %.2e): %zu/%d expanded, %zu -> %zu auxiliary rows\n",
                        initial || final ? "final" : "refined", T_CUT_MKN_DIAG_, changed, naocc, before, after);
    }

    // Create a list of lmos that "interact" with a lmo_pair
    // This is defined by all LMOs m such that im and jm form valid pairs
    lmopair_to_lmos_.clear();
    lmopair_to_lmos_.resize(n_lmo_pairs);
    lmopair_to_lmos_dense_.resize(n_lmo_pairs);

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        for (int m = 0; m < naocc; ++m) {
            int im = i_j_to_ij_[i][m];
            int jm = i_j_to_ij_[j][m];

            if (im != -1 && jm != -1) {
                lmopair_to_lmos_[ij].push_back(m);
            }
        }
        lmopair_to_lmos_dense_[ij].reset(lmopair_to_lmos_[ij]);
    } // end ij

    print_aux_pair_domains();
    print_lmo_pair_domains();
    print_pao_pair_domains();

    // => Coefficient Sparsity <= //
    lmo_to_bfs_.clear();
    lmo_to_atoms_.clear();

    // which basis functions (on which atoms) contribute to each local MO?
    lmo_to_bfs_.resize(naocc);
    lmo_to_atoms_.resize(naocc);

    for (int i = 0; i < naocc; ++i) {
        for (int bf_ind = 0; bf_ind < nbf; ++bf_ind) {
            if (fabs(C_lmo_(bf_ind, i)) > t_cut_clmo) {
                lmo_to_bfs_[i].push_back(bf_ind);
            }
        }
        lmo_to_atoms_[i] = block_list(lmo_to_bfs_[i], bf_to_atom);
    }

    // which basis functions (on which atoms) contribute to each projected AO?
    pao_to_bfs_.clear();
    pao_to_atoms_.clear();
    pao_to_bfs_.resize(npao);
    pao_to_atoms_.resize(npao);

    for (int u = 0; u < npao; ++u) {
        for (int bf_ind = 0; bf_ind < nbf; ++bf_ind) {
            if (fabs(C_pao_(bf_ind, u)) > t_cut_cpao) {
                pao_to_bfs_[u].push_back(bf_ind);
            }
        } // end bf_ind
        pao_to_atoms_[u] = block_list(pao_to_bfs_[u], bf_to_atom);
    } // end u

    // determine maps to extended LMO domains, which are the union of an LMO's domain with domains
    //   of all interacting LMOs

    // Every m interacting with i needs rows on Q_ii for the forward and adjoint
    // transformations. Expand their shared DF support without changing Q_im.
    lmo_to_riatoms_ext_ = extend_maps(enrich_diagonal ? diagonal_riatoms : lmo_to_riatoms_, ij_to_i_j_);
    riatom_to_lmos_ext_ = invert_map(lmo_to_riatoms_ext_, natom);
    riatom_to_paos_ext_ = chain_maps(riatom_to_lmos_ext_, lmo_to_paos_);

    // We'll use these maps to screen the the local MO transform (first index):
    //   (mn|Q) * C_mi -> (in|Q)
    riatom_to_atoms1_ = chain_maps(riatom_to_lmos_ext_, lmo_to_atoms_);
    riatom_to_shells1_ = chain_maps(riatom_to_atoms1_, atom_to_shell_);
    riatom_to_bfs1_ = chain_maps(riatom_to_atoms1_, atom_to_bf_);

    // We'll use these maps to screen the projected AO transform (second index):
    //   (mn|Q) * C_nu -> (mu|Q)
    riatom_to_atoms2_ = chain_maps(riatom_to_lmos_ext_, chain_maps(lmo_to_paos_, pao_to_atoms_));
    riatom_to_shells2_ = chain_maps(riatom_to_atoms2_, atom_to_shell_);
    riatom_to_bfs2_ = chain_maps(riatom_to_atoms2_, atom_to_bf_);

    // Invert the extended domains for DF lookups.

    // riatom_to_lmos_ext_dense_[riatom][lmo] is the index of lmo in riatom_to_lmos_ext_[riatom]
    //   (if present), else -1
    riatom_to_lmos_ext_dense_.resize(natom);
    // riatom_to_paos_ext_dense_[riatom][pao] is the index of pao in riatom_to_paos_ext_[riatom]
    //   (if present), else -1
    riatom_to_paos_ext_dense_.resize(natom);

    // riatom_to_atoms1_dense_(1,2)[riatom][a] is true if the orbitals basis functions of atom A
    //   are needed for the (LMO,PAO) transform
    riatom_to_atoms1_dense_.resize(natom);
    riatom_to_atoms2_dense_.resize(natom);

    for (int a_ri = 0; a_ri < natom; a_ri++) {
        riatom_to_lmos_ext_dense_[a_ri].reset(riatom_to_lmos_ext_[a_ri]);
        riatom_to_paos_ext_dense_[a_ri].reset(riatom_to_paos_ext_[a_ri]);
        riatom_to_atoms1_dense_[a_ri] = std::vector<bool>(natom, false);
        riatom_to_atoms2_dense_[a_ri] = std::vector<bool>(natom, false);

        for (const int a_bf : riatom_to_atoms1_[a_ri]) {
            riatom_to_atoms1_dense_[a_ri][a_bf] = true;
        }
        for (const int a_bf : riatom_to_atoms2_[a_ri]) {
            riatom_to_atoms2_dense_[a_ri][a_bf] = true;
        }
    }
}

// Boughton and Pulay 1992 JCC, Equation 3
// Solve for C_lmo_slice such that S[local,local] @ C_lmo_slice ~= S[local,all] @ C_lmo_
// Shells on a center use the same fit. Centers
// with identical AO lists can solve for the union of their LMO columns.
std::vector<einsums::Tensor<double, 2>> DLPNO::fitted_lmos(bool missing_only) {
    using einsums::Tensor;
    const int natom = molecule_->natom();
    std::vector<Tensor<double, 2>> C_lmo_ri(natom);
    std::map<std::vector<int>, std::vector<int>> groups;
    for (int a = 0; a < natom; ++a) {
        if (atom_to_ribf_[a].empty() || (missing_only && qij_[atom_to_ribf_[a].front()].size() > 0)) continue;
        groups[riatom_to_bfs1_[a]].push_back(a);
    }
    if (groups.empty()) return C_lmo_ri;
    const auto S_ao = matrix_to_tensor(*reference_wavefunction_->S(), "S_ao");
    const auto SC_lmo = tensor_gemm<false, false>(S_ao, C_lmo_, "SC_lmo");
    std::vector<int> centers;
    for (const auto& [aos, group] : groups) centers.push_back(group.front());
    std::vector<std::string> solve_errors(centers.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(centers.size()); ++g) {
        const auto& aos = riatom_to_bfs1_[centers[g]];
        const auto& group = groups.at(aos);
        std::vector<int> lmos;
        for (const int a : group) lmos = merge_lists(lmos, riatom_to_lmos_ext_[a]);
        auto C_lmo_fit = subtensor_rows_and_cols(SC_lmo, aos, lmos);
        std::string err;
        if (solve_linear_system(subtensor_rows_and_cols(S_ao, aos, aos), C_lmo_fit, &err) != 0) {
            solve_errors[g] = "DLPNO::fit_lmo_ri_coeffs failed for RI center " +
                              std::to_string(centers[g]) + ": " + err;
            continue;
        }
        for (const int a : group) {
            const auto& columns = riatom_to_lmos_ext_[a];
            if (columns == lmos) {
                if (C_lmo_fit.size() > 0) C_lmo_ri[a] = C_lmo_fit;
                else C_lmo_ri[a] = Tensor<double, 2>("C_lmo_ri", aos.size(), 0);
            } else {
                C_lmo_ri[a] = subtensor_cols(C_lmo_fit, index_list(lmos, columns));
            }
        }
    }
    check_parallel_errors(solve_errors);
    return C_lmo_ri;
}

void DLPNO::compute_qij() {
    using einsums::Tensor;
    timer_on("(mn|K)->(ij|K)");

    const int nbf = basisset_->nbf();
    const int naux = ribasis_->nbf();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    // Read the flag on the original engine. Clones share the sieve data
    // but do not reliably report initialization, and SCREENING NONE has no sieve.
    const bool have_sieve = eris.front()->sieve_initialized();
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to LMO/LMO basis <==\n");

    qij_.resize(naux);
    const auto C_lmo_ri = fitted_lmos(true);

    // LMO-LMO DF ints
#pragma omp parallel for schedule(dynamic, 1)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        if (qij_[qstart].size() > 0) continue;
        // Sparse lists for LMO/LMO
        const auto& bf_map_lmo = riatom_to_bfs1_[centerQ];
        const size_t nbf_lmo = bf_map_lmo.size();
        if (nbf_lmo == 0 || riatom_to_lmos_ext_[centerQ].empty()) {
            for (int q = 0; q < nq; ++q) qij_[qstart + q] = Tensor<double, 2>("(ij|Q)", 0, 0);
            continue;
        }

        // inverse map, from global basis function index to auxiliary specific index
        std::vector<int> bf_map_lmo_inv(nbf, -1);
        for (size_t m_ind = 0; m_ind < nbf_lmo; m_ind++) {
            bf_map_lmo_inv[bf_map_lmo[m_ind]] = static_cast<int>(m_ind);
        }

        std::vector<Tensor<double, 2>> qij_ao(nq);
        for (int q = 0; q < nq; q++) {
            qij_ao[q] = Tensor<double, 2>("(mn|Q)", nbf_lmo, nbf_lmo);
            qij_ao[q].zero();
        }

        for (const int M : riatom_to_shells1_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (const int N : riatom_to_shells1_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                // This is (probably) not needed here, but this is copied from the qia integral code for DLPNO-MP2
                bool MN_symmetry =
                    (riatom_to_atoms1_dense_[centerQ][centerN] && riatom_to_atoms1_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (have_sieve && J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) <
                                      ints_tolerance * ints_tolerance)
                    continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        const int index_m = bf_map_lmo_inv[mstart + m];
                        for (int n = 0; n < nn; n++, index++) {
                            const int index_n = bf_map_lmo_inv[nstart + n];
                            qij_ao[q](index_m, index_n) = buffer[index];
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            const int index_m = bf_map_lmo_inv[mstart + m];
                            for (int n = 0; n < nn; n++, index++) {
                                const int index_n = bf_map_lmo_inv[nstart + n];
                                qij_ao[q](index_n, index_m) = buffer[index];
                            }
                        }
                    }
                }

            } // N loop
        } // M loop

        const auto& C_lmo_slice = C_lmo_ri[centerQ];
        // (mn|Q) C_mi C_nj ->(ij|Q)
        for (int q = 0; q < nq; q++) {
            qij_[qstart + q] = tensor_project(C_lmo_slice, qij_ao[q], true, "(ij|Q)");
        }
    }

    timer_off("(mn|K)->(ij|K)");
}

void DLPNO::compute_qia(bool build_qij) {
    using einsums::Tensor;
    timer_on("(mn|K) -> (ia|K)");

    const int nbf = basisset_->nbf();
    const int naux = ribasis_->nbf();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    const bool have_sieve = eris.front()->sieve_initialized();
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to LMO/PAO basis <==\n");

    const auto C_lmo_ri = fitted_lmos(false);
    if (build_qij) {
        qij_.clear();
        qij_.resize(naux);
    }
    qia_.clear();
    qia_.resize(naux);

#pragma omp parallel for schedule(dynamic, 1)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        // sparse lists of non-screened basis functions
        const auto& bf_map1 = riatom_to_bfs1_[centerQ];
        const auto& bf_map2 = riatom_to_bfs2_[centerQ];
        const size_t nbf1 = bf_map1.size();
        const size_t nbf2 = bf_map2.size();

        // inverse map, from global (non-screened) bf-index to Q-specific (screened) index
        std::vector<int> bf_map1_inv(nbf, -1);
        std::vector<int> bf_map2_inv(nbf, -1);
        for (size_t m_ind = 0; m_ind < nbf1; m_ind++) {
            bf_map1_inv[bf_map1[m_ind]] = static_cast<int>(m_ind);
        }
        for (size_t n_ind = 0; n_ind < nbf2; n_ind++) {
            bf_map2_inv[bf_map2[n_ind]] = static_cast<int>(n_ind);
        }

        std::vector<Tensor<double, 2>> qia_ao(nq);
        for (int q = 0; q < nq; q++) {
            qia_ao[q] = Tensor<double, 2>("(mn|Q)", nbf1, nbf2);
            qia_ao[q].zero();
        }

        for (const int M : riatom_to_shells1_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (const int N : riatom_to_shells2_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                bool MN_symmetry =
                    (riatom_to_atoms1_dense_[centerQ][centerN] && riatom_to_atoms2_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (have_sieve && J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) <
                                      ints_tolerance * ints_tolerance)
                    continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        const int idx_m = bf_map1_inv[mstart + m];
                        for (int n = 0; n < nn; n++, index++) {
                            qia_ao[q](idx_m, bf_map2_inv[nstart + n]) = buffer[index];
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            const int idx_m = bf_map2_inv[mstart + m];
                            for (int n = 0; n < nn; n++, index++) {
                                qia_ao[q](bf_map1_inv[nstart + n], idx_m) = buffer[index];
                            }
                        }
                    }
                }

            }  // N loop
        }      // M loop

        const auto C_pao_slice = subtensor_rows_and_cols(C_pao_, riatom_to_bfs2_[centerQ], riatom_to_paos_ext_[centerQ]);

        const auto& C_lmo_slice = C_lmo_ri[centerQ];
        // (mn|Q) C_mi C_nu -> (iu|Q)
        // Reuse (in|Q) for the occupied block only if every required AO is present.
        const bool have_qij_aos =
            build_qij && std::includes(bf_map2.begin(), bf_map2.end(), bf_map1.begin(), bf_map1.end());
        std::vector<int> lmo_ao_idx;
        if (have_qij_aos) lmo_ao_idx = index_list(bf_map2, bf_map1);
        for (int q = 0; q < nq; ++q) {
            if (have_qij_aos) {
                const auto Q_in = tensor_gemm<true, false>(C_lmo_slice, qia_ao[q], "Q_in");
                if (bf_map1 == bf_map2) {
                    qij_[qstart + q] = tensor_gemm<false, false>(Q_in, C_lmo_slice, "(ij|Q)");
                } else {
                    const auto Q_im = subtensor_cols(Q_in, lmo_ao_idx);
                    qij_[qstart + q] = tensor_gemm<false, false>(Q_im, C_lmo_slice, "(ij|Q)");
                }
                qia_[qstart + q] = tensor_gemm<false, false>(Q_in, C_pao_slice, "(ia|Q)");
            } else {
                qia_[qstart + q] = tensor_overlap(C_lmo_slice, qia_ao[q], C_pao_slice, "(ia|Q)");
            }
        }
    }  // Q loop

    timer_off("(mn|K) -> (ia|K)");

    // The screening pass already built the metric for this auxiliary basis.
    if (!full_metric_.size()) compute_metric();
}


void DLPNO::compute_qab() {
    using einsums::Tensor;
    timer_on("(mn|K)->(ab|K)");

    const int nbf = basisset_->nbf();
    const int naux = ribasis_->nbf();
    const int natom = molecule_->natom();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");
    const double T_CUT_DO_UV = options_.get_double("T_CUT_DO_UV");

    // Prepare Sparsity info for QAB intergrals
    riatom_to_pao_pairs_.clear();
    riatom_to_pao_pairs_dense_.clear();

    riatom_to_pao_pairs_.resize(natom);
    riatom_to_pao_pairs_dense_.resize(natom);

#pragma omp parallel for schedule(dynamic, 1)
    for (int Qatom = 0; Qatom < natom; ++Qatom) {
        const auto& paos = riatom_to_paos_ext_[Qatom];
        auto& address = riatom_to_pao_pairs_dense_[Qatom];
        auto& pairs = riatom_to_pao_pairs_[Qatom];
        address.assign(local_pao_pair(paos.size(), 0), -1);
        for (size_t a = 0; a < paos.size(); ++a) {
            const int u = paos[a];
            for (size_t b = a; b < paos.size(); ++b) {
                const int v = paos[b];
                if (u >= nbf || v >= nbf || T_CUT_DO_UV <= 0.0 || fabs(DOI_uv_(u, v)) > T_CUT_DO_UV) {
                    address[local_pao_pair(a, b)] = pairs.size();
                    pairs.emplace_back(u, v);
                }
            }
        }
    }

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    const bool have_sieve = eris.front()->sieve_initialized();
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to PAO/PAO basis <==\n\n");

    qab_.clear();
    qab_.resize(naux);

    size_t qab_doubles = 0L;

    // PAO-PAO DF ints
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : qab_doubles)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Sparse lists for PAO/PAO
        const auto& bf_map_pao = riatom_to_bfs2_[centerQ];
        const size_t nbf_pao = bf_map_pao.size();

        // inverse map, from global basis function index to auxiliary specific index
        std::vector<int> bf_map_pao_inv(nbf, -1);
        for (size_t m_ind = 0; m_ind < nbf_pao; m_ind++) {
            bf_map_pao_inv[bf_map_pao[m_ind]] = static_cast<int>(m_ind);
        }

        std::vector<Tensor<double, 2>> qab_ao(nq);
        for (int q = 0; q < nq; q++) {
            qab_ao[q] = Tensor<double, 2>("(mn|Q)", nbf_pao, nbf_pao);
            qab_ao[q].zero();
        }

        for (const int M : riatom_to_shells2_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (const int N : riatom_to_shells2_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                // This is (probably) not needed here, but this is copied from the qia integral code for DLPNO-MP2
                bool MN_symmetry =
                    (riatom_to_atoms2_dense_[centerQ][centerN] && riatom_to_atoms2_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (have_sieve && J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) <
                                      ints_tolerance * ints_tolerance)
                    continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        const int index_m = bf_map_pao_inv[mstart + m];
                        for (int n = 0; n < nn; n++, index++) {
                            const int index_n = bf_map_pao_inv[nstart + n];
                            qab_ao[q](index_m, index_n) = buffer[index];
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            const int index_m = bf_map_pao_inv[mstart + m];
                            for (int n = 0; n < nn; n++, index++) {
                                const int index_n = bf_map_pao_inv[nstart + n];
                                qab_ao[q](index_n, index_m) = buffer[index];
                            }
                        }
                    }
                }

            }  // N loop
        } // M loop

        const auto C_pao_slice = subtensor_rows_and_cols(C_pao_, riatom_to_bfs2_[centerQ], riatom_to_paos_ext_[centerQ]);

        // (mn|Q) C_mi C_nj ->(ij|Q)
        const auto& pao_pairs = riatom_to_pao_pairs_[centerQ];
        const size_t n_pao_pairs = pao_pairs.size();
        for (int q = 0; q < nq; q++) {
            const auto qab_pao = tensor_project(C_pao_slice, qab_ao[q], true, "(ab|Q)");
            Tensor<double, 1> qab_packed("qab", n_pao_pairs);
            for (size_t uv = 0; uv < n_pao_pairs; ++uv) {
                const auto& [u, v] = pao_pairs[uv];
                const int u_idx = riatom_to_paos_ext_dense_[centerQ][u];
                const int v_idx = riatom_to_paos_ext_dense_[centerQ][v];
                qab_packed(uv) = qab_pao(u_idx, v_idx);
            }
            qab_doubles += n_pao_pairs;
            qab_[qstart + q] = std::move(qab_packed);
        }
    }

    qab_memory_ = qab_doubles;
    outfile->Printf("    * PAO/PAO Integral Memory After Screening: %.3f [GiB]\n\n", qab_doubles * pow(2.0, -30) * sizeof(double));

    timer_off("(mn|K)->(ab|K)");
    // Subsequent gathers use the dense address tables only.
    riatom_to_pao_pairs_.clear();
    DOI_uv_ = Tensor<double, 2>();
}

void DLPNO::compute_metric() {
    if (full_metric_.size()) return;
    timer_on("(K|L)");

    // Compute the full metric, don't invert
    auto metric = FittingMetric(ribasis_, true);
    metric.form_fitting_metric();
    full_metric_ = matrix_to_tensor(*metric.get_metric(), "full_metric");

    // Compute max value of diagonal metric element (used in integral screening)
    J_metric_shell_diag_.resize(ribasis_->nshell(), 0.0);

#pragma omp parallel for
    for (int Qshell = 0; Qshell < ribasis_->nshell(); ++Qshell) {
        int bf_start = ribasis_->shell(Qshell).function_index();
        int bf_end = bf_start + ribasis_->shell(Qshell).nfunction();
        for (int bf = bf_start; bf < bf_end; bf++) {
            J_metric_shell_diag_[Qshell] = std::max(J_metric_shell_diag_[Qshell], full_metric_(bf, bf));
        }
    }

    timer_off("(K|L)");
}

using einsums::Tensor;

SparseMap DLPNO::repeated_domains(const SparseMap& domains, size_t words, bool pairs) const {
    using Domain = std::vector<int>;
    std::map<std::reference_wrapper<const Domain>, std::vector<int>, std::less<const Domain>> groups;
    for (int p = 0; p < domains.size(); ++p) {
        if (pairs && ij_to_i_j_[p].first > ij_to_i_j_[p].second) continue;
        groups[domains[p]].push_back(p);
    }
    SparseMap repeated;
    for (auto& [domain, group] : groups) {
        const size_t n = domain.get().size();
        if (group.size() < 2 || n > words / (n + 1)) continue;
        words -= n * (n + 1);
        repeated.push_back(std::move(group));
    }
    return repeated;
}

std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> DLPNO::canonical_paos_tensor(
    const std::vector<int>& paos, const einsums::Tensor<double, 2>& F_pao) {
    return orthocanonicalizer_tensor(subtensor_rows_and_cols(S_pao_, paos, paos),
                                     subtensor_rows_and_cols(F_pao, paos, paos));
}

DLPNO::TensorOrbitalEigenpairs DLPNO::pair_pao_cache(size_t& words) {
    const auto repeated = repeated_domains(lmopair_to_paos_, words, true);
    TensorOrbitalEigenpairs X_pao(lmopair_to_paos_.size());
    OmpFirstError cache_error;
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < static_cast<int>(repeated.size()); ++g) {
        if (cache_error.has_error()) continue;
        try {
            auto orbitals = canonical_paos_tensor(lmopair_to_paos_[repeated[g].front()], F_pao_);
            auto X_shared = std::make_shared<const Tensor<double, 2>>(std::move(orbitals.first));
            auto e_shared = std::make_shared<const Tensor<double, 1>>(std::move(orbitals.second));
            for (const int ij : repeated[g]) {
                X_pao[ij] = {X_shared, e_shared};
            }
        } catch (const std::exception& e) {
            cache_error.record("PAO cache pair " + std::to_string(repeated[g].front()), e);
        } catch (...) {
            cache_error.record_unknown("cache PAO domain");
        }
    }
    cache_error.rethrow_if_failed();
    size_t reused = 0;
    for (const auto& group : repeated) {
        const auto& [X, eps] = X_pao[group.front()];
        words -= X->size() + eps->size();
        reused += group.size() - 1;
        (void)X->liveness_token();
        (void)eps->liveness_token();
    }
    if (print_ > 1) outfile->Printf("    Reused %zu canonical PAO frames across %zu domains.\n", reused, repeated.size());
    return X_pao;
}

// A minimum rank can cut through the numerical null space of the pair
// density (e.g. the two perpendicular pi orbitals of O2). Tiny changes in D
// then select unrelated virtual directions. Resolve only that null space
// by increasing projected Fock energy, retaining a whole tied shell.
Tensor<double, 2> truncate_pair_density(const Tensor<double, 2>& X, const Tensor<double, 1>& occ,
                                       const Tensor<double, 2>& F, int& keep) {
    const int n = occ.size();
    const double eps = 64.0 * n * std::numeric_limits<double>::epsilon();
    if (keep >= n || keep < 1) return tensor_subcols(X, keep, "X_pno_trunc");
    const double tol = eps * tensor_absmax(occ);
    if (std::abs(occ(keep - 1)) > tol || std::abs(occ(keep)) > tol)
        return tensor_subcols(X, keep, "X_pno_trunc");

    int first = keep - 1;
    while (first > 0 && std::abs(occ(first - 1)) <= tol) --first;
    const auto null_space = tensor_col_block(X, first, n - first, "PNO null space");
    auto projected = tensor_project(null_space, F, true);
    einsums::compute_graph::scale(-1.0, &projected);
    Tensor<double, 1> minus_energy;
    const auto U = tensor_syev_descending(projected, minus_energy);
    const double shell_tol = eps * std::max(1.0, tensor_absmax(minus_energy));
    while (keep < n && std::abs(minus_energy(keep - first) - minus_energy(keep - first - 1)) <= shell_tol)
        ++keep;
    const auto extra = tensor_gemm<false, false>(null_space, tensor_subcols(U, keep - first));
    auto retained = tensor_subcols(X, keep, "X_pno_trunc");
    for (int a = 0; a < n; ++a)
        std::copy_n(extra.data() + a * extra.dim(1), extra.dim(1), retained.data() + a * keep + first);
    return retained;
}

void DLPNO::pno_transform() {
    const int nbf = basisset_->nbf();
    const int n_lmo_pairs = ij_to_i_j_.size();

    size_t MIN_PNO = options_.get_int("MIN_PNOS");

    outfile->Printf("\n  ==> Forming Pair Natural Orbitals <==\n");

    K_iajb_.clear();     // exchange operators (i.e. (ia|jb) integrals)
    T_iajb_.clear();     // amplitudes
    Tt_iajb_.clear();    // antisymmetrized amplitudes
    X_pno_.clear();      // global PAOs -> canonical PNOs
    e_pno_.clear();      // PNO orbital energies
    n_pno_.clear();      // number of pnos
    de_pno_.clear();     // PNO truncation error
    de_pno_os_.clear();  // opposite-spin contributions to de_pno_
    de_pno_ss_.clear();  // same-spin contributions to de_pno_

    K_iajb_.resize(n_lmo_pairs);   // exchange operators (i.e. (ia|jb) integrals)
    T_iajb_.resize(n_lmo_pairs);   // amplitudes
    Tt_iajb_.resize(n_lmo_pairs);  // antisymmetrized amplitudes
    X_pno_.resize(n_lmo_pairs);    // global PAOs -> canonical PNOs
    e_pno_.resize(n_lmo_pairs);    // PNO orbital energies

    n_pno_.resize(n_lmo_pairs);   // number of pnos
    de_pno_.resize(n_lmo_pairs);  // PNO truncation error
    de_pno_os_.resize(n_lmo_pairs);  // opposite-spin contributions to de_pno_
    de_pno_ss_.resize(n_lmo_pairs);  // same-spin contributions to de_pno_

    size_t cache_words = memory_ / (50 * sizeof(double));
    const auto canonical_pao_ij = pair_pao_cache(cache_words);
    std::vector<std::string> solve_errors(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const auto& [i, j] = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        //                                                   //
        // ==> Assemble (ia|jb) for pair ij in PAO basis <== //
        //                                                   //

        // number of PAOs in the pair domain (before removing linear dependencies)
        const int npao_ij = lmopair_to_paos_[ij].size();

        // number of auxiliary basis in the domain
        const int naux_ij = lmopair_to_ribfs_[ij].size();

        einsums::Tensor<double, 2> i_qa("i_qa", naux_ij, npao_ij);
        einsums::Tensor<double, 2> j_qa("j_qa", naux_ij, npao_ij);

        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            int q = lmopair_to_ribfs_[ij][q_ij];
            int centerq = ribasis_->function_to_center(q);
            const auto& lmo = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao = riatom_to_paos_ext_dense_[centerq];
            gather_df_row(i_qa, q_ij, qia_[q], lmo[i], lmopair_to_paos_[ij], pao);
            gather_df_row(j_qa, q_ij, qia_[q], lmo[j], lmopair_to_paos_[ij], pao);
        }

        const auto A_solve = subtensor_rows_and_cols(full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);
        std::string err;
        if (solve_linear_system(A_solve, i_qa, &err) != 0) {
            solve_errors[ij] = "DLPNO::pno_transform failed for pair (" + std::to_string(i) + "," +
                               std::to_string(j) + ") [ij=" + std::to_string(ij) + "]: " + err;
            continue;
        }

        auto K_pao_ij = tensor_gemm<true, false>(i_qa, j_qa, "K_pao_ij");

        //                                      //
        // ==> Canonicalize PAOs of pair ij <== //
        //                                      //

        const auto& paos = lmopair_to_paos_[ij];
        auto F_pao_ij = subtensor_rows_and_cols(F_pao_, paos, paos);
        const auto& [X_shared, e_shared] = canonical_pao_ij[ij];
        std::pair<Tensor<double, 2>, Tensor<double, 1>> local;
        if (!X_shared) {
            try {
                local = orthocanonicalizer_tensor(subtensor_rows_and_cols(S_pao_, paos, paos), F_pao_ij);
            } catch (const std::exception& e) {
                solve_errors[ij] = "Canonical PAOs for pair " + std::to_string(ij) + " (size " +
                                   std::to_string(lmopair_to_paos_[ij].size()) + "): " + e.what();
                continue;
            }
        }
        const auto& X_pao_ij = X_shared ? *X_shared : local.first;
        const auto& e_pao_ij = e_shared ? *e_shared : local.second;

        F_pao_ij = tensor_project(X_pao_ij, F_pao_ij, true, "F_pao_can");
        K_pao_ij = tensor_project(X_pao_ij, K_pao_ij, true, "K_pao_can");

        // number of PAOs in the domain after removing linear dependencies
        const size_t npao_can_ij = X_pao_ij.dim(1);
        einsums::Tensor<double, 2> T_pao_ij("T_pao_ij", npao_can_ij, npao_can_ij);
        for (size_t a = 0; a < npao_can_ij; ++a) {
            for (size_t b = 0; b < npao_can_ij; ++b) {
                T_pao_ij(a, b) = K_pao_ij(a, b) /
                                 (-e_pao_ij(b) + -e_pao_ij(a) + F_lmo_(i, i) + F_lmo_(j, j));
            }
        }

        //                                           //
        // ==> Canonical PAOs  to Canonical PNOs <== //
        //                                           //

        // PNOs defined in (DOI: 10.1063/1.3086717), EQ 17 through EQ 24

        const size_t nvir_ij = K_pao_ij.dim(0);

        einsums::Tensor<double, 2> Tt_pao_ij("Tt_pao_ij", nvir_ij, nvir_ij);
        einsums::compute_graph::permute("ab <- ab", 0.0, &Tt_pao_ij,  2.0, T_pao_ij);
        einsums::compute_graph::permute("ab <- ba", 1.0, &Tt_pao_ij, -1.0, T_pao_ij);

        // mp2 energy of this LMO pair before transformation to PNOs
        const double e_ij_initial = einsums::compute_graph::dot(K_pao_ij, Tt_pao_ij);
        const double e_ij_os_initial = einsums::compute_graph::dot(K_pao_ij, T_pao_ij);
        const double e_ij_ss_initial = e_ij_initial - e_ij_os_initial;

        // Construct pair density from amplitudes
        auto D_ij = pair_density(Tt_pao_ij, T_pao_ij);

        // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
        einsums::Tensor<double, 1> pno_occ;
        auto X_pno_ij = tensor_syev_descending(D_ij, pno_occ);

        double pno_scale = 1.0;
        if (i < ncore_ || j < ncore_) pno_scale *= T_CUT_PNO_CORE_SCALE_;

        int nvir_ij_final = static_cast<int>(std::min(MIN_PNO, nvir_ij));
        for (size_t a = MIN_PNO; a < nvir_ij; ++a) {
            if (fabs(pno_occ(a)) >= pno_scale * T_CUT_PNO_) {
                nvir_ij_final++;
            }
        }

        // This transformation gives orbitals that are orthonormal but not canonical
        X_pno_ij = truncate_pair_density(X_pno_ij, pno_occ, F_pao_ij, nvir_ij_final);

        auto [pno_canon, e_pno_ij] = canonicalizer_tensor(X_pno_ij, F_pao_ij);

        // This transformation gives orbitals that are orthonormal and canonical
        X_pno_ij = tensor_gemm<false, false>(X_pno_ij, pno_canon, "X_pno_can");

        auto K_pno_ij = tensor_project(X_pno_ij, K_pao_ij, true, "K_pno_ij");
        auto T_pno_ij = tensor_project(X_pno_ij, T_pao_ij, true, "T_pno_ij");
        auto Tt_pno_ij = tensor_project(X_pno_ij, Tt_pao_ij, true, "Tt_pno_ij");

        // mp2 energy of this LMO pair after transformation to PNOs and truncation
        const double e_ij_trunc = einsums::compute_graph::dot(K_pno_ij, Tt_pno_ij);
        const double e_ij_os_trunc = einsums::compute_graph::dot(K_pno_ij, T_pno_ij);
        const double e_ij_ss_trunc = e_ij_trunc - e_ij_os_trunc;

        // truncation error
        const double de_pno_ij = e_ij_initial - e_ij_trunc;
        const double de_pno_ij_os = e_ij_os_initial - e_ij_os_trunc;
        const double de_pno_ij_ss = e_ij_ss_initial - e_ij_ss_trunc;

        X_pno_ij = tensor_gemm<false, false>(X_pao_ij, X_pno_ij, "X_pno");

        K_iajb_[ij] = std::move(K_pno_ij);
        T_iajb_[ij] = std::move(T_pno_ij);
        X_pno_[ij] = std::move(X_pno_ij);
        e_pno_[ij] = std::move(e_pno_ij);
        n_pno_[ij] = nvir_ij_final;
        de_pno_[ij] = de_pno_ij;
        de_pno_os_[ij] = de_pno_ij_os;
        de_pno_ss_[ij] = de_pno_ij_ss;

        // account for symmetry
        if (i < j) {
            K_iajb_[ji] = einsums::Tensor<double, 2>("K_iajb", nvir_ij_final, nvir_ij_final);
            T_iajb_[ji] = einsums::Tensor<double, 2>("T_iajb", nvir_ij_final, nvir_ij_final);
            einsums::compute_graph::permute("ba <- ab", 0.0, &K_iajb_[ji], 1.0, K_iajb_[ij]);
            einsums::compute_graph::permute("ba <- ab", 0.0, &T_iajb_[ji], 1.0, T_iajb_[ij]);
            X_pno_[ji] = X_pno_[ij];
            e_pno_[ji] = e_pno_[ij];
            n_pno_[ji] = n_pno_[ij];
            de_pno_[ji] = de_pno_ij;
            de_pno_os_[ji] = de_pno_ij_os;
            de_pno_ss_[ji] = de_pno_ij_ss;
        }
    }
    check_parallel_errors(solve_errors);

    int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
    de_pno_total_ = 0.0, de_pno_total_os_ = 0.0, de_pno_total_ss_ = 0.0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        pno_count_total += n_pno_[ij];
        pno_count_min = std::min(pno_count_min, n_pno_[ij]);
        pno_count_max = std::max(pno_count_max, n_pno_[ij]);
        de_pno_total_ += de_pno_[ij];
        de_pno_total_os_ += de_pno_os_[ij];
        de_pno_total_ss_ += de_pno_ss_[ij];
    }

    outfile->Printf("  \n");
    outfile->Printf("    Natural Orbitals per Local MO pair:\n");
    outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
    outfile->Printf("      Min: %3d NOs \n", pno_count_min);
    outfile->Printf("      Max: %3d NOs \n", pno_count_max);
    outfile->Printf("  \n");
    outfile->Printf("    PNO truncation energy = %.12f\n", de_pno_total_);

#pragma omp parallel for schedule(static, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        Tt_iajb_[ij] = einsums::Tensor<double, 2>("Tt_iajb", n_pno_[ij], n_pno_[ij]);
        einsums::compute_graph::permute("ab <- ab", 0.0, &Tt_iajb_[ij],  2.0, T_iajb_[ij]);
        einsums::compute_graph::permute("ab <- ba", 1.0, &Tt_iajb_[ij], -1.0, T_iajb_[ij]);
    }
}

void DLPNO::print_aux_domains() {
    size_t total_atoms = 0, min_atoms = lmo_to_riatoms_[0].size(), max_atoms = 0;
    for (const auto &atom_list : lmo_to_riatoms_) {
        total_atoms += atom_list.size();
        min_atoms = std::min(min_atoms, atom_list.size());
        max_atoms = std::max(max_atoms, atom_list.size());
    }

    size_t total_bfs = 0, min_bfs = lmo_to_ribfs_[0].size(), max_bfs = 0;
    for (const auto &bf_list : lmo_to_ribfs_) {
        total_bfs += bf_list.size();
        min_bfs = std::min(min_bfs, bf_list.size());
        max_bfs = std::max(max_bfs, bf_list.size());
    }

    const size_t naocc = lmo_to_ribfs_.size();
    outfile->Printf("\n");
    outfile->Printf("    Auxiliary BFs per Local MO:\n");
    outfile->Printf("      Average = %4zu AUX BFs (%zu atoms)\n", total_bfs / naocc, total_atoms / naocc);
    outfile->Printf("      Min     = %4zu AUX BFs (%zu atoms)\n", min_bfs, min_atoms);
    outfile->Printf("      Max     = %4zu AUX BFs (%zu atoms)\n", max_bfs, max_atoms);
}

void DLPNO::print_pao_domains() {
    size_t total_atoms = 0, min_atoms = lmo_to_paoatoms_[0].size(), max_atoms = 0;
    for (const auto &atom_list : lmo_to_paoatoms_) {
        total_atoms += atom_list.size();
        min_atoms = std::min(min_atoms, atom_list.size());
        max_atoms = std::max(max_atoms, atom_list.size());
    }

    size_t total_paos = 0, min_paos = lmo_to_paos_[0].size(), max_paos = 0;
    for (const auto &pao_list : lmo_to_paos_) {
        total_paos += pao_list.size();
        min_paos = std::min(min_paos, pao_list.size());
        max_paos = std::max(max_paos, pao_list.size());
    }

    const size_t naocc = lmo_to_paos_.size();
    outfile->Printf("  \n");
    outfile->Printf("    Projected AOs per Local MO:\n");
    outfile->Printf("      Average = %4zu PAOs (%zu atoms)\n", total_paos / naocc, total_atoms / naocc);
    outfile->Printf("      Min     = %4zu PAOs (%zu atoms)\n", min_paos, min_atoms);
    outfile->Printf("      Max     = %4zu PAOs (%zu atoms)\n", max_paos, max_atoms);
}

void DLPNO::print_lmo_domains(bool initial) {
    const int naocc = i_j_to_ij_.size();

    int exclude_pairs_overlap = 0;
    int exclude_pairs_energy = 0;
    int total_lmos = 0, min_lmos = naocc, max_lmos = 0;
    for (size_t i = 0; i < naocc; i++) {
        int lmos = 0;
        for (size_t j = 0; j < naocc; ++j) {
            if (i_j_to_ij_[i][j] != -1) {
                lmos += 1;
            }
            bool overlap_big = (DOI_ij_(i, j) > options_.get_double("T_CUT_DO_IJ"));
            bool energy_big = (fabs(dipole_pair_e_bound_(i, j)) > T_CUT_PRE_);
            if (!overlap_big) exclude_pairs_overlap++;
            if (!energy_big) exclude_pairs_energy++;
        }
        total_lmos += lmos;
        min_lmos = std::min(min_lmos, lmos);
        max_lmos = std::max(max_lmos, lmos);
    }

    outfile->Printf("\n");
    outfile->Printf("    Local MOs per Local MO:\n");
    outfile->Printf("      Average = %4d LMOs\n", total_lmos / naocc);
    outfile->Printf("      Min     = %4d LMOs\n", min_lmos);
    outfile->Printf("      Max     = %4d LMOs\n", max_lmos);
    if (initial) {
        outfile->Printf(" \n");
        outfile->Printf("    Screened %d of %d LMO pairs (%.2f %%)\n", naocc * naocc - total_lmos, naocc * naocc,
                        100.0 - (total_lmos * 100.0) / (naocc * naocc));
        outfile->Printf("             %d pairs failed the overlap criterion\n", exclude_pairs_overlap);
        outfile->Printf("             %d pairs failed the energy criterion\n", exclude_pairs_energy);
        outfile->Printf(" \n");
        outfile->Printf("    Screened LMO pair energy =  %.12f \n", de_dipole_);
    }
}

void DLPNO::print_aux_pair_domains() {
    const int n_lmo_pairs = lmopair_to_ribfs_.size();
    int min_domain_ri = lmopair_to_ribfs_[0].size(), max_domain_ri = 0, total_domain_ri = 0;
    int min_domain_ri_atom = lmopair_to_riatoms_[0].size(), max_domain_ri_atom = 0, total_domain_ri_atom = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_ri = lmopair_to_ribfs_[ij].size();
        int pair_domain_size_ri_atom = lmopair_to_riatoms_[ij].size();

        total_domain_ri += pair_domain_size_ri;
        total_domain_ri_atom += pair_domain_size_ri_atom;

        min_domain_ri = std::min(min_domain_ri, pair_domain_size_ri);
        min_domain_ri_atom = std::min(min_domain_ri_atom, pair_domain_size_ri_atom);

        max_domain_ri = std::max(max_domain_ri, pair_domain_size_ri);
        max_domain_ri_atom = std::max(max_domain_ri_atom, pair_domain_size_ri_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Auxiliary BFs per Local MO pair:\n");
    outfile->Printf("      Average = %4d AUX BFs (%d atoms)\n", total_domain_ri / n_lmo_pairs,
                    total_domain_ri_atom / n_lmo_pairs);
    outfile->Printf("      Min     = %4d AUX BFs (%d atoms)\n", min_domain_ri, min_domain_ri_atom);
    outfile->Printf("      Max     = %4d AUX BFs (%d atoms)\n", max_domain_ri, max_domain_ri_atom);
}

void DLPNO::print_lmo_pair_domains() {
    const int n_lmo_pairs = lmopair_to_lmos_.size();
    int min_domain_lmo = lmopair_to_lmos_[0].size(), max_domain_lmo = 0, total_domain_lmo = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_lmo = lmopair_to_lmos_[ij].size();
        // int pair_domain_size_atom = lmopair_to_paoatoms_[ij].size();

        total_domain_lmo += pair_domain_size_lmo;
        // total_domain_atom += pair_domain_size_atom;

        min_domain_lmo = std::min(min_domain_lmo, pair_domain_size_lmo);
        // min_domain_atom = std::min(min_domain_atom, pair_domain_size_atom);

        max_domain_lmo = std::max(max_domain_lmo, pair_domain_size_lmo);
        // max_domain_atom = std::max(max_domain_atom, pair_domain_size_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Local MOs per Local MO pair:\n");
    outfile->Printf("      Average = %4d LMOs\n", total_domain_lmo / n_lmo_pairs);
    outfile->Printf("      Min     = %4d LMOs\n", min_domain_lmo);
    outfile->Printf("      Max     = %4d LMOs\n", max_domain_lmo);
}

void DLPNO::print_pao_pair_domains() {
    const int n_lmo_pairs = lmopair_to_paos_.size();
    int min_domain_pao = lmopair_to_paos_[0].size(), max_domain_pao = 0, total_domain_pao = 0;
    int min_domain_atom = lmopair_to_paoatoms_[0].size(), max_domain_atom = 0, total_domain_atom = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_pao = lmopair_to_paos_[ij].size();
        int pair_domain_size_atom = lmopair_to_paoatoms_[ij].size();

        total_domain_pao += pair_domain_size_pao;
        total_domain_atom += pair_domain_size_atom;

        min_domain_pao = std::min(min_domain_pao, pair_domain_size_pao);
        min_domain_atom = std::min(min_domain_atom, pair_domain_size_atom);

        max_domain_pao = std::max(max_domain_pao, pair_domain_size_pao);
        max_domain_atom = std::max(max_domain_atom, pair_domain_size_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Projected AOs per Local MO pair:\n");
    outfile->Printf("      Average = %4d PAOs (%d atoms)\n", total_domain_pao / n_lmo_pairs,
                    total_domain_atom / n_lmo_pairs);
    outfile->Printf("      Min     = %4d PAOs (%d atoms)\n", min_domain_pao, min_domain_atom);
    outfile->Printf("      Max     = %4d PAOs (%d atoms)\n", max_domain_pao, max_domain_atom);
}

void DLPNO::print_pno_convergence() const {
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
}

void DLPNO::timer_on(const std::string& label) {
    psi::timer_on(label);
    active_timers_.push_back(label);
}

void DLPNO::timer_off(const std::string& label) {
    psi::timer_off(label);
    active_timers_.pop_back();
}

double DLPNO::compute_energy() {
    memory_ = Process::environment.get_memory();
    try {
        return compute_energy_impl();
    } catch (...) {
        // PSIO and ETN stores own their files. Unwind only timers started by this module.
        while (!active_timers_.empty()) {
            try {
                psi::timer_off(active_timers_.back());
            } catch (...) {
                // Preserve the solver exception.
            }
            active_timers_.pop_back();
        }
        throw;
    }
}

}
}
