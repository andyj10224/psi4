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

#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/process.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>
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
using einsums::Tensor;
using einsums::TensorView;
namespace cg = einsums::compute_graph;
namespace linear_algebra = einsums::linear_algebra;

namespace {

constexpr std::array<SpinCase, 2> kSpins = {SpinCase::Alpha, SpinCase::Beta};
constexpr std::array<QuadrupleSpinCase, 5> kQuadSpins = {
    QuadrupleSpinCase::AAAA, QuadrupleSpinCase::AAAB, QuadrupleSpinCase::AABB,
    QuadrupleSpinCase::BBBA, QuadrupleSpinCase::BBBB};

const char* quad_spin_label(QuadrupleSpinCase qs) {
    switch (qs) {
        case QuadrupleSpinCase::AAAA: return "AAAA";
        case QuadrupleSpinCase::AAAB: return "AAAB";
        case QuadrupleSpinCase::AABB: return "AABB";
        case QuadrupleSpinCase::BBBA: return "BBBA";
        case QuadrupleSpinCase::BBBB: return "BBBB";
    }
    return "";
}

constexpr std::array<int, 4> quad_spin_slots(QuadrupleSpinCase qs) {
    switch (qs) {
        case QuadrupleSpinCase::AAAA: return {0, 0, 0, 0};
        case QuadrupleSpinCase::AAAB: return {0, 0, 0, 1};
        case QuadrupleSpinCase::AABB: return {0, 0, 1, 1};
        case QuadrupleSpinCase::BBBA: return {1, 1, 1, 0};
        case QuadrupleSpinCase::BBBB: return {1, 1, 1, 1};
    }
    return {0, 0, 0, 0};
}

constexpr std::array<std::array<int, 4>, 4> kPairPos = {
    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 4, 5, 6},
    std::array<int, 4>{2, 5, 7, 8}, std::array<int, 4>{3, 6, 8, 9}};
constexpr int pair_pos(int a, int b) { return kPairPos[a][b]; }

size_t ro_quadruplet_key(int i, int j, int k, int l, size_t nocc) {
    return (triplet_key(i, j, k, nocc) * nocc) + static_cast<size_t>(l);
}

std::string ro_quads_record_name(const std::string& label, int idx, int component = -1) {
    std::string name = "RO " + label + " " + std::to_string(idx);
    if (component >= 0) name += " " + std::to_string(component);
    return name;
}

void save_ro_quads_record(const std::shared_ptr<PSIO>& psio, const std::string& name,
                          size_t count, const double* data) {
    if (count == 0) return;
    const size_t bytes = count * sizeof(double);
#pragma omp critical(ro_dlpno_quads_psio)
    psio->write_entry(PSIF_DLPNO_QUADS, name, reinterpret_cast<char*>(const_cast<double*>(data)), bytes);
}

void load_ro_quads_record(const std::shared_ptr<PSIO>& psio, const std::string& name,
                          size_t count, double* data) {
    if (count == 0) return;
    const size_t bytes = count * sizeof(double);
#pragma omp critical(ro_dlpno_quads_psio)
    psio->read_entry(PSIF_DLPNO_QUADS, name, reinterpret_cast<char*>(data), bytes);
}

/// Sort a 3-element array ascending and return its permutation parity (+1 or -1).
double sort3_with_parity(std::array<int, 3>& a) {
    double sgn = 1.0;
    if (a[0] > a[1]) { std::swap(a[0], a[1]); sgn = -sgn; }
    if (a[1] > a[2]) { std::swap(a[1], a[2]); sgn = -sgn; }
    if (a[0] > a[1]) { std::swap(a[0], a[1]); sgn = -sgn; }
    return sgn;
}

/// Sort a 4-element array ascending and return its permutation parity (+1 or -1).
double sort4_with_parity(std::array<int, 4>& a) {
    double sgn = 1.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (a[i] > a[j]) {
                std::swap(a[i], a[j]);
                sgn = -sgn;
            }
        }
    }
    return sgn;
}

/// Zero the trailing nsomo virtual slices on every alpha virtual axis of a rank-4 QNO tensor.
void enforce_qno_t4(Tensor<double, 4>& T, QuadrupleSpinCase qs, int nqno, int nsomo) {
    if (nsomo <= 0 || nqno <= 0) return;
    const int nqno_ext = nqno - nsomo;
    const auto spins = quad_spin_slots(qs);
    if (spins[0] == 1 && spins[1] == 1 && spins[2] == 1 && spins[3] == 1) return;

    double* data = T.data();
    const size_t n1 = static_cast<size_t>(nqno);
    const size_t n2 = n1 * n1;
    const size_t n3 = n2 * n1;
    for (int a = 0; a < nqno; ++a) {
        const bool za = (spins[0] == 0 && a >= nqno_ext);
        for (int b = 0; b < nqno; ++b) {
            const bool zab = za || (spins[1] == 0 && b >= nqno_ext);
            for (int c = 0; c < nqno; ++c) {
                const bool zabc = zab || (spins[2] == 0 && c >= nqno_ext);
                double* row = data + a * n3 + b * n2 + c * n1;
                if (zabc) {
                    std::memset(row, 0, n1 * sizeof(double));
                } else if (spins[3] == 0) {
                    std::memset(row + nqno_ext, 0, static_cast<size_t>(nsomo) * sizeof(double));
                }
            }
        }
    }
}

/// Factored exact S4 virtual antisymmetrizer A_{abcd} (Template 1: AAAA / BBBB).
/// Uses 7 Einsums 2.0 permute calls instead of 24:
///   Y = (1 - P_ab) G; Z = (1 - P_cd) Y;
///   A(G) = (1 - P_bc + P_bc P_cd + P_ab P_bc - P_ab P_bc P_cd + P_ac P_bd) Z.
void antisymmetrize_t4_same(Tensor<double, 4>& G) {
    const int n = G.dim(0);
    Tensor<double, 4> Y("Y_as4", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    Tensor<double, 4> Z("Z_as4", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Z,  1.0, Y);
    cg::permute("abcd <- abdc", 1.0, &Z, -1.0, Y);

    cg::permute("abcd <- abcd", 0.0, &G,  1.0, Z);
    cg::permute("abcd <- acbd", 1.0, &G, -1.0, Z);
    cg::permute("abcd <- adbc", 1.0, &G,  1.0, Z);
    cg::permute("abcd <- bcad", 1.0, &G,  1.0, Z);
    cg::permute("abcd <- bdac", 1.0, &G, -1.0, Z);
    cg::permute("abcd <- cdab", 1.0, &G,  1.0, Z);
}

/// Factored exact S3 virtual antisymmetrizer A_{abc} with d fixed (Template 2: AAAB / BBBA).
void antisymmetrize_t4_31(Tensor<double, 4>& G) {
    const int n = G.dim(0);
    Tensor<double, 4> Y("Y_as3", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  1.0, Y);
    cg::permute("abcd <- acbd", 1.0, &G, -1.0, Y);
    cg::permute("abcd <- bcad", 1.0, &G,  1.0, Y);
}

/// Factored exact S2 x S2 virtual antisymmetrizer A_{ab} A_{cd} (Template 3: AABB).
void antisymmetrize_t4_22(Tensor<double, 4>& G) {
    const int n = G.dim(0);
    Tensor<double, 4> Y("Y_as22", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  1.0, Y);
    cg::permute("abcd <- abdc", 1.0, &G, -1.0, Y);
}

/// Find distinct positions in dom_occ[0..3] matching occ[0..3] (handles repeated spatial indices cleanly).
std::array<int, 4> match_domain_positions(const std::array<int, 4>& dom_occ, const std::array<int, 4>& occ) {
    std::array<bool, 4> used = {false, false, false, false};
    std::array<int, 4> pos = {-1, -1, -1, -1};
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 4; ++d) {
            if (!used[d] && dom_occ[d] == occ[a]) {
                pos[a] = d;
                used[d] = true;
                break;
            }
        }
    }
    return pos;
}

/// Enumerate all valid unique oriented spin quadruplets that map onto spatial multiset dom_occ (p <= q <= r <= s).
std::vector<std::pair<QuadrupleSpinCase, std::array<int, 4>>> enumerate_spin_quads_for_domain(
    const std::array<int, 4>& dom_occ, int naocc, int nbocc) {
    std::vector<std::pair<QuadrupleSpinCase, std::array<int, 4>>> out;
    const int p = dom_occ[0], q = dom_occ[1], r = dom_occ[2], s = dom_occ[3];
    const bool all_distinct = (p < q && q < r && r < s);

    // Template 1: AAAA (p < q < r < s < naocc) and BBBB (p < q < r < s < nbocc)
    if (all_distinct) {
        if (s < naocc) out.push_back({QuadrupleSpinCase::AAAA, {p, q, r, s}});
        if (s < nbocc) out.push_back({QuadrupleSpinCase::BBBB, {p, q, r, s}});
    }

    // Template 2: AAAB (i < j < k < naocc, l < nbocc) and BBBA (i < j < k < nbocc, l < naocc)
    // Try placing each distinct element of dom_occ as the singleton l in slot 3.
    for (int l_idx = 0; l_idx < 4; ++l_idx) {
        if (l_idx > 0 && dom_occ[l_idx] == dom_occ[l_idx - 1]) continue;
        std::array<int, 3> tri{};
        int t = 0;
        for (int idx = 0; idx < 4; ++idx) {
            if (idx != l_idx) tri[t++] = dom_occ[idx];
        }
        if (!(tri[0] < tri[1] && tri[1] < tri[2])) continue;
        const int l = dom_occ[l_idx];
        if (tri[2] < naocc && l < nbocc) {
            out.push_back({QuadrupleSpinCase::AAAB, {tri[0], tri[1], tri[2], l}});
        }
        if (tri[2] < nbocc && l < naocc) {
            out.push_back({QuadrupleSpinCase::BBBA, {tri[0], tri[1], tri[2], l}});
        }
    }

    // Template 3: AABB (i < j < naocc, k < l < nbocc)
    // Choose 2 distinct elements from dom_occ for alpha (i < j); remaining 2 form beta (k < l).
    std::unordered_set<size_t> seen_aabb;
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            if (dom_occ[a] == dom_occ[b]) continue;
            std::array<int, 2> beta{};
            int bi = 0;
            for (int c = 0; c < 4; ++c) {
                if (c != a && c != b) beta[bi++] = dom_occ[c];
            }
            if (beta[0] == beta[1]) continue;
            if (dom_occ[b] < naocc && beta[1] < nbocc) {
                const size_t key = ro_quadruplet_key(dom_occ[a], dom_occ[b], beta[0], beta[1],
                                                     static_cast<size_t>(naocc));
                if (seen_aabb.insert(key).second) {
                    out.push_back({QuadrupleSpinCase::AABB, {dom_occ[a], dom_occ[b], beta[0], beta[1]}});
                }
            }
        }
    }
    return out;
}

/// Look up canonical stored spin quadruplet index and fermionic parity sign (+1 or -1) for
/// occupied indices (u, v, w, x) in spin case qs. Returns {-1, 0.0} if Pauli-forbidden or absent.
std::pair<int, double> lookup_spin_quadruplet(const std::array<std::unordered_map<size_t, int>, 5>& spin_quad_map,
                                              QuadrupleSpinCase qs, int u, int v, int w, int x, size_t naocc) {
    const int qs_idx = static_cast<int>(qs);
    if (qs == QuadrupleSpinCase::AAAA || qs == QuadrupleSpinCase::BBBB) {
        if (u == v || u == w || u == x || v == w || v == x || w == x) return {-1, 0.0};
        std::array<int, 4> occ = {u, v, w, x};
        const double sgn = sort4_with_parity(occ);
        const int sq = domain_index(spin_quad_map[qs_idx], ro_quadruplet_key(occ[0], occ[1], occ[2], occ[3], naocc));
        return {sq, sq == -1 ? 0.0 : sgn};
    }
    if (qs == QuadrupleSpinCase::AAAB || qs == QuadrupleSpinCase::BBBA) {
        if (u == v || u == w || v == w) return {-1, 0.0};
        std::array<int, 3> tri = {u, v, w};
        const double sgn = sort3_with_parity(tri);
        const int sq = domain_index(spin_quad_map[qs_idx], ro_quadruplet_key(tri[0], tri[1], tri[2], x, naocc));
        return {sq, sq == -1 ? 0.0 : sgn};
    }
    // AABB: (u < v) alpha, (w < x) beta
    if (u == v || w == x) return {-1, 0.0};
    double sgn = 1.0;
    if (u > v) { std::swap(u, v); sgn = -sgn; }
    if (w > x) { std::swap(w, x); sgn = -sgn; }
    const int sq = domain_index(spin_quad_map[qs_idx], ro_quadruplet_key(u, v, w, x, naocc));
    return {sq, sq == -1 ? 0.0 : sgn};
}

}  // namespace

RO_DLPNOCCSDT_Q::RO_DLPNOCCSDT_Q(SharedWavefunction ref_wfn, Options& options)
    : RO_DLPNOCCSDT(ref_wfn, options),
      write_quadruples_intermediates_ro_(options.get_bool("WRITE_QUADRUPLES_INTERMEDIATES")) {}

RO_DLPNOCCSDT_Q::~RO_DLPNOCCSDT_Q() {}

void RO_DLPNOCCSDT_Q::ro_q_print_header() {
    const double t_cut_qno = options_.get_double("T_CUT_QNO");
    const bool q0_only = options_.get_bool("Q0_APPROXIMATION");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                RO-DLPNO-CCSDT(Q)%s             \n", lambda_requested_ ? "_L" : "");
    outfile->Printf("        Spin-Integrated Open-Shell (Q)        \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Inherited RO-CCSD and RO-CCSDT parameters are reported in the preceding headers.\n");
    outfile->Printf("  Quadruples parameters:\n");
    outfile->Printf("    T_CUT_QNO                       = %6.3e \n", t_cut_qno);
    outfile->Printf("    T_CUT_QNO_DIAG_SCALE            = %6.3e \n", options_.get_double("T_CUT_QNO_DIAG_SCALE"));
    outfile->Printf("    T_CUT_QNO_STRONG                = %6.3e \n", options_.get_double("T_CUT_QNO_STRONG"));
    outfile->Printf("    T_CUT_QNO_WEAK                  = %6.3e \n", options_.get_double("T_CUT_QNO_WEAK"));
    outfile->Printf("    T_CUT_QNO_PRE                   = %6.3e \n", options_.get_double("T_CUT_QNO_PRE"));
    outfile->Printf("    T_CUT_QUADS_WEAK                = %6.3e \n", options_.get_double("T_CUT_QUADS_WEAK"));
    outfile->Printf("    T_CUT_DO_QUADS                  = %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
    outfile->Printf("    T_CUT_DO_QUADS_PRE              = %6.3e \n", options_.get_double("T_CUT_DO_QUADS_PRE"));
    outfile->Printf("    T_CUT_MKN_QUADS                 = %6.3e \n", options_.get_double("T_CUT_MKN_QUADS"));
    outfile->Printf("    T_CUT_MKN_QUADS_PRE             = %6.3e \n", options_.get_double("T_CUT_MKN_QUADS_PRE"));
    outfile->Printf("    F_CUT_Q                         = %6.3e \n", options_.get_double("F_CUT_Q"));
    outfile->Printf("    T_CUT_ITER_Q                    = %6.3e \n", options_.get_double("T_CUT_ITER_Q"));
    outfile->Printf("    MIN_QNOS                        = %6d   \n", options_.get_int("MIN_QNOS"));
    outfile->Printf("    E_CONVERGENCE                   = %6.3e \n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE                   = %6.3e \n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("    DLPNO_MAXITER                   = %6d   \n", options_.get_int("DLPNO_MAXITER"));
    outfile->Printf("    Q0_APPROXIMATION                = %6s   \n", q0_only ? "TRUE" : "FALSE");
    outfile->Printf("    DLPNO_TOGGLE_MEMORY             = %6s   \n", toggle_memory_ ? "TRUE" : "FALSE");
    outfile->Printf("    WRITE_QUADRUPLES_INTERMEDIATES  = %6s   \n\n",
                    write_quadruples_intermediates_ro_ ? "TRUE" : "FALSE");
}

void RO_DLPNOCCSDT_Q::save_ro_quadruples_tensor(const Tensor<double, 4>& tensor, const std::string& label, int sq) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
    const size_t nq4 = nq * nq * nq * nq;
    save_ro_quads_record(psio_, ro_quads_record_name(label, sq), nq4, tensor.data());
}

Tensor<double, 4> RO_DLPNOCCSDT_Q::load_ro_quadruples_tensor(const std::string& label, int sq) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
    const size_t nq4 = nq * nq * nq * nq;
    Tensor<double, 4> tensor(label, nq, nq, nq, nq);
    load_ro_quads_record(psio_, ro_quads_record_name(label, sq), nq4, tensor.data());
    return tensor;
}

void RO_DLPNOCCSDT_Q::save_ro_quadruplet_energy_intermediates(
    const ROQuadrupletEnergyIntermediates& intermediates, int q_dom) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
    const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
    for (int c = 0; c < 4; ++c) {
        save_ro_quads_record(psio_, ro_quads_record_name("K_iabe", q_dom, c), nq * nq * nq,
                             intermediates.K_iabe[c].data());
    }
    for (int c = 0; c < 16; ++c) {
        save_ro_quads_record(psio_, ro_quads_record_name("K_iajm", q_dom, c), nq * nlmo,
                             intermediates.K_iajm[c].data());
    }
    for (int c = 0; c < 10; ++c) {
        save_ro_quads_record(psio_, ro_quads_record_name("K_iajb", q_dom, c), nq * nq,
                             intermediates.K_iajb[c].data());
    }
    for (int ds = 0; ds < 3; ++ds) {
        for (int c = 0; c < 16; ++c) {
            save_ro_quads_record(psio_, ro_quads_record_name("T2_qno_" + std::to_string(ds), q_dom, c), nq * nq,
                                 intermediates.T2_qno[ds][c].data());
        }
    }
}

RO_DLPNOCCSDT_Q::ROQuadrupletEnergyIntermediates RO_DLPNOCCSDT_Q::load_ro_quadruplet_energy_intermediates(int q_dom) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
    const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
    ROQuadrupletEnergyIntermediates intermediates;
    for (int c = 0; c < 4; ++c) {
        intermediates.K_iabe[c] = Tensor<double, 3>("K_iabe", nq, nq, nq);
        load_ro_quads_record(psio_, ro_quads_record_name("K_iabe", q_dom, c), nq * nq * nq,
                             intermediates.K_iabe[c].data());
    }
    for (int c = 0; c < 16; ++c) {
        intermediates.K_iajm[c] = Tensor<double, 2>("K_iajm", nq, nlmo);
        load_ro_quads_record(psio_, ro_quads_record_name("K_iajm", q_dom, c), nq * nlmo,
                             intermediates.K_iajm[c].data());
    }
    for (int c = 0; c < 10; ++c) {
        intermediates.K_iajb[c] = Tensor<double, 2>("K_iajb", nq, nq);
        load_ro_quads_record(psio_, ro_quads_record_name("K_iajb", q_dom, c), nq * nq,
                             intermediates.K_iajb[c].data());
    }
    for (int ds = 0; ds < 3; ++ds) {
        for (int c = 0; c < 16; ++c) {
            intermediates.T2_qno[ds][c] = Tensor<double, 2>("T2_qno", nq, nq);
            load_ro_quads_record(psio_, ro_quads_record_name("T2_qno_" + std::to_string(ds), q_dom, c), nq * nq,
                                 intermediates.T2_qno[ds][c].data());
        }
    }
    return intermediates;
}

void RO_DLPNOCCSDT_Q::ro_quadruples_sparsity(bool prescreening) {
    timer_on("RO Quadruples Sparsity");

    if (!schur_ && !ij_to_i_j_weak_.empty()) {
        throw PSIEXCEPTION(
            "Post-CCSD(T) RO quadruplet construction requires all retained LMO pairs to be strong.");
    }

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());

    if (prescreening) {
        ijkl_to_i_j_k_l_ro_.clear();
        i_j_k_l_to_ijkl_ro_.clear();
        lmoquadruplet_to_ribfs_ro_.clear();
        lmoquadruplet_to_lmos_ro_.clear();
        lmoquadruplet_to_paos_ro_.clear();

        const int max_weak = options_.get_int("QUADS_MAX_WEAK_PAIRS");
        // Build unique canonical spatial quadruplet domains (p <= q <= r <= s) from the
        // retained-pair connectivity graph, mirroring closed-shell DLPNOCCSDT_Q::quadruples_sparsity.
        // Skip spatial multisets with no valid spin-oriented quadruplet (e.g. a repeated SOMO).
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i > j) continue;
            for (const int k : lmopair_to_lmos_[ij]) {
                if (i > k || j > k) continue;
                if (i == j && j == k) continue;
                for (const int l : lmopair_to_lmos_[ij]) {
                    if (i_j_to_ij_[k][l] == -1) continue;
                    if (i > l || j > l || k > l) continue;
                    if ((i == j && j == l) || (j == k && k == l) || (i == k && k == l)) continue;

                    if (schur_) {
                        const int weak = (i_j_to_ij_weak_[i][j] >= 0) + (i_j_to_ij_weak_[i][k] >= 0) +
                                         (i_j_to_ij_weak_[i][l] >= 0) + (i_j_to_ij_weak_[j][k] >= 0) +
                                         (i_j_to_ij_weak_[j][l] >= 0) + (i_j_to_ij_weak_[k][l] >= 0);
                        if (weak > max_weak) continue;
                    }
                    const std::array<int, 4> dom_occ = {i, j, k, l};
                    if (enumerate_spin_quads_for_domain(dom_occ, naocc, nbocc).empty()) continue;

                    ijkl_to_i_j_k_l_ro_.push_back(std::make_tuple(i, j, k, l));
                }
            }
        }
    } else {
        std::vector<std::tuple<int, int, int, int>> ijkl_new;
        std::vector<double> e_ijkl_new;
        const double t_cut_quadruples_weak = options_.get_double("T_CUT_QUADS_WEAK");
        de_lccsdt_q_screened_ro_ = 0.0;
        de_lccsdt_q_screened_spin_ro_.fill(0.0);

        for (int q_dom = 0; q_dom < static_cast<int>(ijkl_to_i_j_k_l_ro_.size()); ++q_dom) {
            if (std::fabs(e_ijkl_ro_[q_dom]) >= t_cut_quadruples_weak) {
                ijkl_new.push_back(ijkl_to_i_j_k_l_ro_[q_dom]);
                e_ijkl_new.push_back(e_ijkl_ro_[q_dom]);
            } else {
                de_lccsdt_q_screened_ro_ += e_ijkl_ro_[q_dom];
                for (const int sq : domain_to_spin_quads_[q_dom]) {
                    de_lccsdt_q_screened_spin_ro_[static_cast<int>(spin_quadruplets_[sq].spin)] += e_sq_ro_[sq];
                }
            }
        }
        ijkl_to_i_j_k_l_ro_ = std::move(ijkl_new);
        e_ijkl_ro_ = std::move(e_ijkl_new);
    }

    // Rebuild shared spatial lookup map and active oriented spin quadruplets across all 5 spin cases.
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    i_j_k_l_to_ijkl_ro_.clear();
    spin_quadruplets_.clear();
    domain_to_spin_quads_.assign(n_domains, {});
    for (auto& m : spin_quad_map_) m.clear();

    std::array<int, 5> spin_counts{};
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        const auto [p, q, r, s] = ijkl_to_i_j_k_l_ro_[q_dom];
        std::array<int, 4> perm = {p, q, r, s};
        do {
            i_j_k_l_to_ijkl_ro_[ro_quadruplet_key(perm[0], perm[1], perm[2], perm[3], naocc)] = q_dom;
        } while (std::next_permutation(perm.begin(), perm.end()));

        const std::array<int, 4> dom_occ = {p, q, r, s};
        for (const auto& [qs, occ] : enumerate_spin_quads_for_domain(dom_occ, naocc, nbocc)) {
            const int sq = static_cast<int>(spin_quadruplets_.size());
            const std::array<int, 4> dom_pos = match_domain_positions(dom_occ, occ);
            spin_quadruplets_.push_back({qs, q_dom, occ, dom_pos});
            domain_to_spin_quads_[q_dom].push_back(sq);
            spin_quad_map_[static_cast<int>(qs)][ro_quadruplet_key(occ[0], occ[1], occ[2], occ[3], naocc)] = sq;
            ++spin_counts[static_cast<int>(qs)];
        }
    }

    const double t_cut_mkn = options_.get_double(prescreening ? "T_CUT_MKN_QUADS_PRE" : "T_CUT_MKN_QUADS");
    const double t_cut_do = options_.get_double(prescreening ? "T_CUT_DO_QUADS_PRE" : "T_CUT_DO_QUADS");
    const auto lmo_doms = lmo_domains(t_cut_mkn, t_cut_do);
    const SparseMap& lmo_to_ribfs = lmo_doms.first;
    const SparseMap& lmo_to_paos = lmo_doms.second;

    lmoquadruplet_to_ribfs_ro_.assign(n_domains, {});
    lmoquadruplet_to_lmos_ro_.assign(n_domains, {});
    lmoquadruplet_to_paos_ro_.assign(n_domains, {});

#pragma omp parallel for schedule(dynamic, 1)
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        const auto [i, j, k, l] = ijkl_to_i_j_k_l_ro_[q_dom];
        lmoquadruplet_to_ribfs_ro_[q_dom] =
            merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], merge_lists(lmo_to_ribfs[k], lmo_to_ribfs[l])));
        for (int m = 0; m < naocc; ++m) {
            if (i_j_to_ij_[i][m] != -1 && i_j_to_ij_[j][m] != -1 && i_j_to_ij_[k][m] != -1 &&
                i_j_to_ij_[l][m] != -1) {
                lmoquadruplet_to_lmos_ro_[q_dom].push_back(m);
            }
        }
        // In RO_DLPNOCCSD, lmo_to_paos[i] automatically includes the trailing nsomo SOMO PAOs.
        lmoquadruplet_to_paos_ro_[q_dom] =
            merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], merge_lists(lmo_to_paos[k], lmo_to_paos[l])));
    }

    outfile->Printf(
        "    Retained oriented RO quadruplets: AAAA %d, AAAB %d, AABB %d, BBBA %d, BBBB %d (%d shared domains)\n",
        spin_counts[0], spin_counts[1], spin_counts[2], spin_counts[3], spin_counts[4], n_domains);

    timer_off("RO Quadruples Sparsity");
}

void RO_DLPNOCCSDT_Q::ro_sort_quadruplets() {
    timer_on("RO Sort Quadruplets");

    outfile->Printf("  ==> Sorting RO Quadruplets <== \n\n");

    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    if (n_domains == 0) {
        is_strong_quadruplet_ro_.clear();
        qno_cutoff_ro_.clear();
        outfile->Printf("    Number of Strong Quadruplet Domains: %6d, Total Domains: %6d, Ratio: %.4f\n\n",
                        0, 0, 0.0);
        timer_off("RO Sort Quadruplets");
        return;
    }

    std::vector<std::pair<int, double>> dom_e_pairs(n_domains);
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) dom_e_pairs[q_dom] = {q_dom, e_ijkl_ro_[q_dom]};
    std::sort(dom_e_pairs.begin(), dom_e_pairs.end(), compare_pair_energy);

    double e_magnitude_total = 0.0;
    for (const auto& [q_dom, energy] : dom_e_pairs) e_magnitude_total += std::fabs(energy);

    const double strong_cutoff = options_.get_double("T_CUT_QNO_STRONG");
    const double weak_cutoff = options_.get_double("T_CUT_QNO_WEAK");
    is_strong_quadruplet_ro_.assign(n_domains, false);
    qno_cutoff_ro_.assign(n_domains, weak_cutoff);

    double e_magnitude_curr = 0.0;
    int strong_count = 0;
    for (const auto& [q_dom, energy] : dom_e_pairs) {
        is_strong_quadruplet_ro_[q_dom] = true;
        qno_cutoff_ro_[q_dom] = strong_cutoff;
        e_magnitude_curr += std::fabs(energy);
        ++strong_count;
        if (e_magnitude_total > 0.0 && e_magnitude_curr / e_magnitude_total >= 0.9) break;
    }

    outfile->Printf("    Number of Strong Quadruplet Domains: %6d, Total Domains: %6d, Ratio: %.4f\n\n",
                    strong_count, n_domains, static_cast<double>(strong_count) / n_domains);

    timer_off("RO Sort Quadruplets");
}

void RO_DLPNOCCSDT_Q::ro_qno_transform(double t_cut_qno, bool use_tuple_cutoffs) {
    timer_on("RO QNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int min_qnos_ext = std::max(1, options_.get_int("MIN_QNOS") - nsomo);
    const double t_cut_qno_diag_scale = options_.get_double("T_CUT_QNO_DIAG_SCALE");

    if (use_tuple_cutoffs && static_cast<int>(qno_cutoff_ro_.size()) != n_domains) {
        throw PSIEXCEPTION(
            "Quadruplet-specific RO QNO cutoffs were not initialized before the iterative (Q) transform.");
    }

    X_qno_ro_.assign(n_domains, nullptr);
    n_qno_ro_.assign(n_domains, 0);
    for (auto& fock : F_qno_spin_) fock.assign(n_domains, nullptr);

    if (n_domains == 0) {
        sorted_quadruplets_ro_.clear();
        outfile->Printf("\n    No surviving RO quadruplet domains; no QNO transformation is required.\n\n");
        timer_off("RO QNO transform");
        return;
    }

    // Spin-averaged pair densities D_ij (exact match to RO_DLPNOCCSD::tno_pair_density, which
    // reduces identically to the closed-shell pair density when alpha and beta amplitudes coincide).
    std::vector<SharedMatrix> D_ij_list(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        D_ij_list[ij] = tno_pair_density(ij);
    }

    // Spin-averaged PAO Fock matrix for canonicalizing the shared external QNOs (matching RO_DLPNOCCSD_T).
    SharedMatrix F_pao_avg = F_pao_a_->clone();
    F_pao_avg->add(F_pao_b_);
    F_pao_avg->scale(0.5);
    const std::array<SharedMatrix, 2> F_pao_spin = {F_pao_a_, F_pao_b_};

    std::vector<double> occ_qno(n_domains, 0.0);
    std::vector<double> trace_qno(n_domains, 0.0);

#pragma omp parallel for schedule(dynamic, 1)
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        const auto [i, j, k, l] = ijkl_to_i_j_k_l_ro_[q_dom];
        const std::array<int, 6> pair_ids = {
            i_j_to_ij_[i][j], i_j_to_ij_[i][k], i_j_to_ij_[i][l],
            i_j_to_ij_[j][k], i_j_to_ij_[j][l], i_j_to_ij_[k][l]};

        const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
        const int npao = static_cast<int>(paos_dom.size());
        const int npao_ext = npao - nsomo;

        int nqno_ext = 0;
        SharedMatrix X_qno_ext;

        if (npao_ext > 0) {
            std::vector<int> paos_ext(paos_dom.begin(), paos_dom.begin() + npao_ext);
            auto S_pao_ext = submatrix_rows_and_cols(*S_pao_, paos_ext, paos_ext);
            auto F_pao_ext = submatrix_rows_and_cols(*F_pao_avg, paos_ext, paos_ext);

            SharedMatrix X_pao_ext;
            SharedVector e_pao_ext;
            std::tie(X_pao_ext, e_pao_ext) = orthocanonicalizer(S_pao_ext, F_pao_ext);
            F_pao_ext = linalg::triplet(X_pao_ext, F_pao_ext, X_pao_ext, true, false, false);

            const int nvir_ext = F_pao_ext->rowspi(0);
            if (nvir_ext > 0) {
                // Six-pair spin-averaged quadruplet density D_ijkl = (1/6) sum_{p<q} S_pq^T D_pq S_pq,
                // open-shell analogue of closed-shell Eq. (41). Because S_pao_ is block-diagonal
                // between external PAOs and SOMOs, submatrix_rows_and_cols(..., paos_ext) projects
                // cleanly into the external virtual span.
                auto D_ijkl = std::make_shared<Matrix>(nvir_ext, nvir_ext);
                for (const int pq : pair_ids) {
                    auto S_pq_pao = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[pq], paos_ext);
                    auto S_pq = linalg::triplet(X_pno_[pq], S_pq_pao, X_pao_ext, true, false, false);
                    D_ijkl->add(linalg::triplet(S_pq, D_ij_list[pq], S_pq, true, false, false));
                }
                D_ijkl->scale(1.0 / 6.0);

                auto U_qno = std::make_shared<Matrix>("eigenvectors", nvir_ext, nvir_ext);
                Vector qno_occ("eigenvalues", nvir_ext);
                D_ijkl->diagonalize(*U_qno, qno_occ, descending);

                double occ_total = 0.0;
                for (int a = 0; a < nvir_ext; ++a) occ_total += std::max(0.0, qno_occ.get(a));

                double qno_cutoff = use_tuple_cutoffs ? qno_cutoff_ro_[q_dom] : t_cut_qno;
                if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

                const int minimum_ext = std::min(nvir_ext, min_qnos_ext);
                nqno_ext = minimum_ext;
                while (nqno_ext < nvir_ext && qno_occ.get(nqno_ext) >= qno_cutoff) ++nqno_ext;

                double occ_curr = 0.0;
                for (int a = 0; a < nqno_ext; ++a) occ_curr += std::max(0.0, qno_occ.get(a));

                Dimension zero(1), dim_final(1);
                dim_final.fill(nqno_ext);
                U_qno = U_qno->get_block({zero, U_qno->rowspi()}, {zero, dim_final});

                SharedMatrix qno_canon;
                SharedVector e_qno_ext;
                std::tie(qno_canon, e_qno_ext) = canonicalizer(U_qno, F_pao_ext);
                X_qno_ext = linalg::doublet(X_pao_ext, linalg::doublet(U_qno, qno_canon, false, false), false, false);

                occ_qno[q_dom] = std::max(0.0, qno_occ.get(nqno_ext - 1));
                trace_qno[q_dom] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;
            }
        }

        // Assemble ONE shared SOMO-augmented QNO basis X_qno_ro_[q_dom] (npao x (nqno_ext + nsomo)),
        // preserving trailing SOMO columns with unit weights (identical to RO_DLPNOCCSD_T::ro_tno_transform).
        const int nqno = nqno_ext + nsomo;
        if (nqno == 0) continue;

        auto X_qno_dom = std::make_shared<Matrix>(npao, nqno);
        for (int u = 0; u < npao_ext; ++u) {
            for (int a = 0; a < nqno_ext; ++a) {
                X_qno_dom->set(u, a, X_qno_ext->get(u, a));
            }
        }
        for (int s_idx = 0; s_idx < nsomo; ++s_idx) {
            X_qno_dom->set(npao_ext + s_idx, nqno_ext + s_idx, 1.0);
        }

        X_qno_ro_[q_dom] = X_qno_dom;
        n_qno_ro_[q_dom] = nqno;

        // Form full spin-dependent virtual Fock matrices F_qno_spin_[alpha/beta] in the shared QNO basis.
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            auto F_pao_dom = submatrix_rows_and_cols(*F_pao_spin[s], paos_dom, paos_dom);
            F_qno_spin_[s][q_dom] = linalg::triplet(X_qno_dom, F_pao_dom, X_qno_dom, true, false, false);
            matrix_spin_enforcer_vv(F_qno_spin_[s][q_dom], sigma);
        }
    }

    int qno_total = 0, qno_min = C_pao_->colspi(0), qno_max = 0;
    double occ_total = 0.0, occ_min = 2.0, occ_max = 0.0;
    double trace_total = 0.0, trace_min = 1.0, trace_max = 0.0;
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        qno_total += n_qno_ro_[q_dom];
        qno_min = std::min(qno_min, n_qno_ro_[q_dom]);
        qno_max = std::max(qno_max, n_qno_ro_[q_dom]);
        occ_total += occ_qno[q_dom];
        occ_min = std::min(occ_min, occ_qno[q_dom]);
        occ_max = std::max(occ_max, occ_qno[q_dom]);
        trace_total += trace_qno[q_dom];
        trace_min = std::min(trace_min, trace_qno[q_dom]);
        trace_max = std::max(trace_max, trace_qno[q_dom]);
    }

    outfile->Printf("\n    Number of Shared Spatial Quadruplet Domains: %d (%zu oriented spin quadruplets)\n",
                    n_domains, spin_quadruplets_.size());
    outfile->Printf("    Shared SOMO-Augmented QNOs per Spatial Quadruplet Domain:\n");
    outfile->Printf("      Avg: %3d NOs (includes %d SOMOs)\n", qno_total / n_domains, nsomo);
    outfile->Printf("      Min: %3d NOs \n", qno_min);
    outfile->Printf("      Max: %3d NOs \n", qno_max);
    outfile->Printf("      Avg Occ Number Tol: %.3e \n", occ_total / n_domains);
    outfile->Printf("      Avg Trace Sum:      %.6f \n\n", trace_total / n_domains);

    // Sort spatial domains by descending QNO count for OpenMP load balance.
    std::vector<std::pair<int, int>> dom_qnos(n_domains);
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) dom_qnos[q_dom] = {q_dom, n_qno_ro_[q_dom]};
    std::ranges::sort(dom_qnos, std::greater<>{}, &std::pair<int, int>::second);
    sorted_quadruplets_ro_.resize(n_domains);
    for (int idx = 0; idx < n_domains; ++idx) sorted_quadruplets_ro_[idx] = dom_qnos[idx].first;

    timer_off("RO QNO transform");
}

void RO_DLPNOCCSDT_Q::ro_q_estimate_memory() {
    const size_t n_domains = ijkl_to_i_j_k_l_ro_.size();
    const size_t n_spin_quads = spin_quadruplets_.size();
    const size_t nthreads = static_cast<size_t>(std::max(1, nthread_ro_));

    size_t qno_basis_memory = 0;
    size_t energy_intermediate_memory = 0;
    size_t quadruples_tensor_memory = 0;
    size_t gamma_workspace_per_thread = 0;
    size_t in_core_workspace = 0, disk_workspace = 0;

    size_t max_nqno = 0;
    for (const int nq : n_qno_ro_) max_nqno = std::max(max_nqno, static_cast<size_t>(nq));

    for (size_t q_dom = 0; q_dom < n_domains; ++q_dom) {
        const size_t naux = lmoquadruplet_to_ribfs_ro_[q_dom].size();
        const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
        const size_t npao = lmoquadruplet_to_paos_ro_[q_dom].size();
        const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
        const size_t nq2 = nq * nq, nq3 = nq2 * nq, nq4 = nq2 * nq2;

        qno_basis_memory += npao * nq + 2 * nq2;
        const size_t dom_energy_ints = 4 * nq3 + 16 * nq * nlmo + 10 * nq2 + 48 * nq2;
        energy_intermediate_memory += dom_energy_ints;

        const size_t df_ws = 8 * naux * nlmo + 4 * naux * (npao + nq) + 2 * naux * nlmo * nq +
                             2 * naux * nq2 + 2 * naux * naux + npao * npao;
        const size_t t3_ws = 24 * nlmo * nq3 + 4 * nq4;
        const size_t t2_ws = 24 * nlmo * nq2 + 10 * nlmo * nlmo + 4 * nq4;
        gamma_workspace_per_thread = std::max(gamma_workspace_per_thread, df_ws + dom_energy_ints + std::max(t3_ws, t2_ws));

        const size_t old_dim = max_nqno;
        const size_t old2 = old_dim * old_dim, old4 = old2 * old2;
        const size_t residual_ws = 3 * nq4 + 2 * old_dim * nq * nq * nq + old_dim * nq;
        in_core_workspace = std::max(in_core_workspace, residual_ws);
        disk_workspace = std::max(disk_workspace, residual_ws + nq4 + old4 + dom_energy_ints);
    }
    for (size_t sq = 0; sq < n_spin_quads; ++sq) {
        const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
        quadruples_tensor_memory += 2 * nq * nq * nq * nq;  // Gamma + T4
    }

    // The shared resident count includes both pair spaces and the TNO bases.
    size_t retained_lower_rank_memory = ro_triples_fixed_memory();
    for (size_t ijk = 0; ijk < ijk_to_i_j_k_ro_.size(); ++ijk) {
        const size_t ntno = static_cast<size_t>(n_tno_ro_[ijk]);
        size_t active_spins = 0;
        for (int ts = 0; ts < 4; ++ts) active_spins += active_ijk_spin_[ts][ijk] ? 1 : 0;
        retained_lower_rank_memory += (1 + lambda_requested_) * active_spins * ntno * ntno * ntno;
    }

    constexpr double BYTES_TO_GB = 1.0e-9;
    const char* title = "RO-DLPNO-CCSDT(Q) Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        const size_t disk_eligible =
            write_quadruples_intermediates_ro_ ? 0 : (energy_intermediate_memory + quadruples_tensor_memory);
        const size_t resident = retained_lower_rank_memory + qno_basis_memory + disk_eligible;
        const size_t build_peak = resident + nthreads * gamma_workspace_per_thread;
        const size_t iter_ws = write_quadruples_intermediates_ro_ ? disk_workspace : in_core_workspace;
        const size_t iter_peak = resident + nthreads * iter_ws;

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Retained lower-rank RO-CCSDT state",
                        retained_lower_rank_memory * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Shared QNO transforms and spin Fock matrices",
                        qno_basis_memory * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Reusable per-domain energy intermediates",
                        (write_quadruples_intermediates_ro_ ? 0 : energy_intermediate_memory) * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "In-core spin-resolved Gamma and T4 tensors",
                        (write_quadruples_intermediates_ro_ ? 0 : quadruples_tensor_memory) * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Estimated Gamma/(Q0) build peak",
                        build_peak * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Estimated iterative-(Q) peak",
                        iter_peak * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n\n", "Total memory given", memory_ * BYTES_TO_GB);

        required_memory = std::max(build_peak, iter_peak);
        if (!toggle_memory_ || write_quadruples_intermediates_ro_ || required_memory * sizeof(double) <= 0.9 * memory_) {
            break;
        }
        outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
        outfile->Printf("    Switching RO Gamma, T4, and reusable energy intermediates to disk...\n");
        write_quadruples_intermediates_ro_ = true;
        title = "Updated RO-DLPNO-CCSDT(Q) Memory Requirements";
    }

    if (toggle_memory_ && required_memory * sizeof(double) > 0.9 * memory_) {
        throw PSIEXCEPTION("Too little memory given for the RO-DLPNO-CCSDT(Q) algorithm.");
    }

    if (write_quadruples_intermediates_ro_) {
        outfile->Printf("    Writing RO Gamma, T4, and reusable iterative-(Q) intermediates to disk.\n\n");
    } else {
        outfile->Printf("    Keeping all persistent RO iterative-(Q) quantities in core.\n\n");
    }
}

double RO_DLPNOCCSDT_Q::ro_compute_domain_energy(
    int q_dom, const ROQuadrupletEnergyIntermediates& intermediates,
    const std::array<SharedMatrix, 2>& F_lmo_pao_spin,
    const std::vector<Tensor<double, 4>>* T4_override) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int nqno = n_qno_ro_[q_dom];
    if (nqno == 0) return 0.0;

    const auto [dp, dq, dr, ds_occ] = ijkl_to_i_j_k_l_ro_[q_dom];
    const std::array<int, 4> dom_occ = {dp, dq, dr, ds_occ};
    const auto& lmos_dom = lmoquadruplet_to_lmos_ro_[q_dom];
    const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
    const int nlmo = static_cast<int>(lmos_dom.size());
    const int nqno_ext = nqno - nsomo;

    // Project bare F_ov[sigma](dom_occ, QNO) for the non-Brillouin left moment <0|T3^dag F_ov T4|0>.
    std::array<SharedMatrix, 2> F_ov_dom;
    const std::vector<int> dom_occ_vec = {dp, dq, dr, ds_occ};
    for (int s = 0; s < 2; ++s) {
        F_ov_dom[s] = linalg::doublet(
            submatrix_rows_and_cols(*F_lmo_pao_spin[s], dom_occ_vec, paos_dom), X_qno_ro_[q_dom]);
        if (s == 0 && nsomo > 0) {
            for (int a = nqno_ext; a < nqno; ++a) F_ov_dom[s]->zero_column(0, a);
        }
        if (s == 1) {
            for (int pos = 0; pos < 4; ++pos) {
                if (dom_occ[pos] >= nbocc) F_ov_dom[s]->zero_row(0, pos);
            }
        }
    }

    // Lazy cache of PAO->QNO/TNO overlaps S_qno_tno[t_idx] and projected T3 slices within q_dom.
    std::unordered_map<int, SharedMatrix> S_tno_cache;
    auto get_S_tno = [&](int t_idx) -> const SharedMatrix& {
        auto it = S_tno_cache.find(t_idx);
        if (it != S_tno_cache.end()) return it->second;
        auto S = submatrix_rows_and_cols(*S_pao_, paos_dom, lmotriplet_to_paos_ro_[t_idx]);
        S = linalg::triplet(X_qno_ro_[q_dom], S, X_tno_ro_[t_idx], true, false, false);
        return S_tno_cache.emplace(t_idx, std::move(S)).first->second;
    };

    auto project_t3_single = [&](TripleSpinCase spin, int p, int q, int r) -> Tensor<double, 3> {
        Tensor<double, 3> out("T3_single", nqno, nqno, nqno);
        out.zero();
        const int ts = static_cast<int>(spin);
        if (spin == TripleSpinCase::AAA) {
            if (p == q || p == r || q == r) return out;
        } else if (spin == TripleSpinCase::BBB) {
            if (p == q || p == r || q == r || p >= nbocc || q >= nbocc || r >= nbocc) return out;
        } else if (spin == TripleSpinCase::AAB) {
            if (p == q || r >= nbocc) return out;
        } else {
            if (p == q || p >= nbocc || q >= nbocc) return out;
        }
        const int t_idx = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(p, q, r, naocc));
        if (t_idx == -1 || n_tno_ro_[t_idx] == 0) return out;
        return transform_ro_t3_neighbor(spin, t_idx, get_S_tno(t_idx), nqno, p, q, r, lambda_requested_);
    };

    // Cached 4D T3 banks for (nlmo, nqno, nqno, nqno) slices:
    //   key = ((ts * 2 + mode) * 16 + posA * 4 + posB)
    //   mode 0: T3_spin(m, dom_occ[posA], dom_occ[posB])   [note: for AAA/BBB, T(p,q,m) == T(m,p,q)!]
    //   mode 1: T3_spin(dom_occ[posA], dom_occ[posB], m)   [used for AAB/BBA with m in slot 2]
    std::unordered_map<int, Tensor<double, 4>> T3_bank_cache;
    auto get_t3_bank = [&](TripleSpinCase spin, int mode, int posA, int posB) -> const Tensor<double, 4>& {
        const int ts = static_cast<int>(spin);
        const int key = ((ts * 2 + mode) * 16) + posA * 4 + posB;
        auto it = T3_bank_cache.find(key);
        if (it != T3_bank_cache.end()) return it->second;

        Tensor<double, 4> bank("T3_bank", nlmo, nqno, nqno, nqno);
        bank.zero();
        const int oa = dom_occ[posA], ob = dom_occ[posB];
        const size_t cube_bytes = static_cast<size_t>(nqno) * nqno * nqno * sizeof(double);
        for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
            const int m = lmos_dom[m_idx];
            Tensor<double, 3> T_m = (mode == 0) ? project_t3_single(spin, m, oa, ob)
                                                : project_t3_single(spin, oa, ob, m);
            ::memcpy(&bank(m_idx, 0, 0, 0), T_m.data(), cube_bytes);
        }
        return T3_bank_cache.emplace(key, std::move(bank)).first->second;
    };

    // Cached single T3 cubes T3_spin(dom_occ[p0], dom_occ[p1], dom_occ[p2])
    std::unordered_map<int, Tensor<double, 3>> T3_cube_cache;
    auto get_t3_cube = [&](TripleSpinCase spin, int p0, int p1, int p2) -> const Tensor<double, 3>& {
        const int key = ((static_cast<int>(spin) * 4 + p0) * 4 + p1) * 4 + p2;
        auto it = T3_cube_cache.find(key);
        if (it != T3_cube_cache.end()) return it->second;
        return T3_cube_cache.emplace(key, project_t3_single(spin, dom_occ[p0], dom_occ[p1], dom_occ[p2])).first->second;
    };

    // Helper: dot a (nqno x nqno) reduced tensor with K_iajb(posA, posB) honoring upper-triangle storage.
    auto dot_K_iajb = [&](const Tensor<double, 2>& M, int posA, int posB) -> double {
        const Tensor<double, 2>& K = intermediates.K_iajb[pair_pos(posA, posB)];
        if (posA <= posB) return linear_algebra::dot(M, K);
        Tensor<double, 2> Mt("Mt", nqno, nqno);
        cg::permute("ab <- ba", &Mt, M);
        return linear_algebra::dot(Mt, K);
    };

    // Helper: T2_qno[s1][s2](posA, posB) mapped onto stored AA(0), AB(1), BB(2) (with BA(a,b) = AB(b,a)^T).
    auto get_T2 = [&](int s1, int s2, int posA, int posB) -> Tensor<double, 2> {
        if (s1 == 0 && s2 == 0) return intermediates.T2_qno[0][posA * 4 + posB];
        if (s1 == 0 && s2 == 1) return intermediates.T2_qno[1][posA * 4 + posB];
        if (s1 == 1 && s2 == 1) return intermediates.T2_qno[2][posA * 4 + posB];
        Tensor<double, 2> T_ba("T2_ba", nqno, nqno);
        cg::permute("ab <- ba", &T_ba, intermediates.T2_qno[1][posB * 4 + posA]);
        return T_ba;
    };

    // Reusable small scratch buffers across all spin quadruplets in q_dom
    Tensor<double, 2> q5_red("q5_red", nqno, nqno);
    Tensor<double, 3> q6v_red("q6v_red", nqno, nqno, nqno);
    Tensor<double, 2> q6o_red("q6o_red", nqno, nlmo);
    Tensor<double, 2> K_diff("K_diff", nqno, nlmo);
    Tensor<double, 3> fov_red("fov_red", nqno, nqno, nqno);

    double e_dom_total = 0.0;
    const auto& sq_list = domain_to_spin_quads_[q_dom];
    for (size_t local_idx = 0; local_idx < sq_list.size(); ++local_idx) {
        const int sq = sq_list[local_idx];
        const auto& meta = spin_quadruplets_[sq];
        const QuadrupleSpinCase qs = meta.spin;
        const auto& pos = meta.dom_pos;

        Tensor<double, 4> T4_disk;
        const Tensor<double, 4>* T4_ptr = nullptr;
        if (T4_override) {
            T4_ptr = &(*T4_override)[local_idx];
        } else if (write_quadruples_intermediates_ro_) {
            T4_disk = load_ro_quadruples_tensor("T4", sq);
            T4_ptr = &T4_disk;
        } else {
            T4_ptr = &T_sq_ro_[sq];
        }
        const Tensor<double, 4>& T4 = *T4_ptr;

        double e_q5 = 0.0, e_q6v = 0.0, e_q6o = 0.0, e_fov = 0.0;

        if (qs == QuadrupleSpinCase::AAAA || qs == QuadrupleSpinCase::BBBB) {
            // === TEMPLATE 1: Same-spin AAAA / BBBB (unique i < j < k < l) ===
            const int s = (qs == QuadrupleSpinCase::AAAA) ? 0 : 1;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;

            constexpr std::array<std::array<int, 4>, 6> parts6 = {
                std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{0, 2, 1, 3},
                std::array<int, 4>{0, 3, 1, 2}, std::array<int, 4>{1, 2, 0, 3},
                std::array<int, 4>{1, 3, 0, 2}, std::array<int, 4>{2, 3, 0, 1}};
            constexpr std::array<double, 6> parts6_sgn = {+1.0, -1.0, +1.0, +1.0, -1.0, +1.0};

            for (int p = 0; p < 6; ++p) {
                const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                const double sgn = parts6_sgn[p];

                // E_[Q]: +(1/2) sum_6 sgn * (p0 a | p1 b) T2_ss(p2,p3, c,d) T4(a,b,c,d)
                cg::einsum("ab <- abcd ; cd", &q5_red, T4, get_T2(s, s, p2, p3));
                e_q5 += (0.5 * sgn) * dot_K_iajb(q5_red, p0, p1);

                // E_Q6o: -(1/6) sum_6 sgn * [(p3 d | p2 m) - (p2 d | p3 m)] T3_sss(p0,p1,m, a,b,c) T4(a,b,c,d)
                // Note T3_sss(p0,p1,m) == T3_sss(m,p0,p1) (even cyclic shift)!
                cg::einsum("dm <- mabc ; abcd", &q6o_red, get_t3_bank(spin_sss, 0, p0, p1), T4);
                cg::permute("dm <- dm", 0.0, &K_diff,  1.0, intermediates.K_iajm[p3 * 4 + p2]);
                cg::permute("dm <- dm", 1.0, &K_diff, -1.0, intermediates.K_iajm[p2 * 4 + p3]);
                e_q6o -= (sgn / 6.0) * linear_algebra::dot(q6o_red, K_diff);
            }

            constexpr std::array<std::array<int, 4>, 4> choices4 = {
                std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 0, 2, 3},
                std::array<int, 4>{2, 0, 1, 3}, std::array<int, 4>{3, 0, 1, 2}};
            // sgn(p1, p2, p3, p0) = -sgn(p0, p1, p2, p3)
            constexpr std::array<double, 4> choices4_sgn_end = {-1.0, +1.0, -1.0, +1.0};

            for (int c = 0; c < 4; ++c) {
                const int p0 = pos[choices4[c][0]], p1 = pos[choices4[c][1]];
                const int p2 = pos[choices4[c][2]], p3 = pos[choices4[c][3]];
                const double sgn_end = choices4_sgn_end[c];
                const auto& T3_p123 = get_t3_cube(spin_sss, p1, p2, p3);

                // E_Q6v: -(1/2) sum_4 sgn_end * (p0 c | d e) T3_sss(p1,p2,p3, a,b,e) T4(a,b,c,d)
                cg::einsum("cde <- abe ; abcd", &q6v_red, T3_p123, T4);
                e_q6v -= (0.5 * sgn_end) * linear_algebra::dot(q6v_red, intermediates.K_iabe[p0]);

                // E_Fov: +(1/6) sum_4 sgn_end * T3_sss(p1,p2,p3, a,b,c) F_ov[s](p0, d) T4(a,b,c,d)
                TensorView<double, 1> f_p0(F_ov_dom[s]->pointer()[p0], Dim<1>{nqno});
                cg::einsum("abc <- abcd ; d", &fov_red, T4, f_p0);
                e_fov += (sgn_end / 6.0) * linear_algebra::dot(T3_p123, fov_red);
            }
        } else if (qs == QuadrupleSpinCase::AAAB || qs == QuadrupleSpinCase::BBBA) {
            // === TEMPLATE 2: 3+1 mixed-spin AAAB (s=0,sb=1) / BBBA (s=1,sb=0), unique i < j < k; l ===
            const int s = (qs == QuadrupleSpinCase::AAAB) ? 0 : 1;
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const int pl = pos[3];

            constexpr std::array<std::array<int, 3>, 3> split3 = {
                std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 0, 2}, std::array<int, 3>{2, 0, 1}};
            constexpr std::array<double, 3> split3_sgn = {+1.0, -1.0, +1.0};

            for (int c = 0; c < 3; ++c) {
                const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                const double sgn = split3_sgn[c];

                // E_[Q]:
                //   (a) +sgn * (p1 a | p2 b) T2_sb(p0, l, c, d) T4(a,b,c,d)
                //   (b) +(1/2)*sgn * (p0 a | l d) T2_ss(p1, p2, b, c) T4(a,b,c,d)
                cg::einsum("ab <- abcd ; cd", &q5_red, T4, get_T2(s, sb, p0, pl));
                e_q5 += sgn * dot_K_iajb(q5_red, p1, p2);

                cg::einsum("ad <- abcd ; bc", &q5_red, T4, get_T2(s, s, p1, p2));
                e_q5 += (0.5 * sgn) * dot_K_iajb(q5_red, p0, pl);

                // E_Q6v parts (2, 3) & E_Fov part (2)
                const auto& T3_p12l = get_t3_cube(spin_ssb, p1, p2, pl);
                cg::einsum("bce <- aed ; abcd", &q6v_red, T3_p12l, T4);
                e_q6v -= sgn * linear_algebra::dot(q6v_red, intermediates.K_iabe[p0]);

                cg::einsum("cde <- abe ; abcd", &q6v_red, T3_p12l, T4);
                e_q6v += (0.5 * sgn) * linear_algebra::dot(q6v_red, intermediates.K_iabe[p0]);

                TensorView<double, 1> f_p0(F_ov_dom[s]->pointer()[p0], Dim<1>{nqno});
                cg::einsum("abd <- abcd ; c", &fov_red, T4, f_p0);
                e_fov += (0.5 * sgn) * linear_algebra::dot(T3_p12l, fov_red);

                // E_Q6o parts (1, 2, 3):
                //   (1) -(1/6)*sgn * (l d | p0 m) T3_sss(p1, p2, m, a,b,c) T4
                cg::einsum("dm <- mabc ; abcd", &q6o_red, get_t3_bank(spin_sss, 0, p1, p2), T4);
                e_q6o -= (sgn / 6.0) * linear_algebra::dot(q6o_red, intermediates.K_iajm[pl * 4 + p0]);

                //   (2) -(1/2)*sgn * [(p2 c | p1 m) - (p1 c | p2 m)] T3_ssb(p0, m, l, a,b,d) T4
                //       Note T3_ssb(p0, m, l) = -T3_ssb(m, p0, l), hence +0.5*sgn with mode-0 bank!
                cg::einsum("cm <- mabd ; abcd", &q6o_red, get_t3_bank(spin_ssb, 0, p0, pl), T4);
                cg::permute("cm <- cm", 0.0, &K_diff,  1.0, intermediates.K_iajm[p2 * 4 + p1]);
                cg::permute("cm <- cm", 1.0, &K_diff, -1.0, intermediates.K_iajm[p1 * 4 + p2]);
                e_q6o += (0.5 * sgn) * linear_algebra::dot(q6o_red, K_diff);

                //   (3) -(1/2)*sgn * (p0 c | l m) T3_ssb(p1, p2, m, a,b,d) T4
                cg::einsum("cm <- mabd ; abcd", &q6o_red, get_t3_bank(spin_ssb, 1, p1, p2), T4);
                e_q6o -= (0.5 * sgn) * linear_algebra::dot(q6o_red, intermediates.K_iajm[p0 * 4 + pl]);
            }

            // E_Q6v part (1) & E_Fov part (1): single (i < j < k) term
            const auto& T3_ijk = get_t3_cube(spin_sss, pos[0], pos[1], pos[2]);
            cg::einsum("dce <- abe ; abcd", &q6v_red, T3_ijk, T4);
            e_q6v += 0.5 * linear_algebra::dot(q6v_red, intermediates.K_iabe[pl]);

            TensorView<double, 1> f_l(F_ov_dom[sb]->pointer()[pl], Dim<1>{nqno});
            cg::einsum("abc <- abcd ; d", &fov_red, T4, f_l);
            e_fov += (1.0 / 6.0) * linear_algebra::dot(T3_ijk, fov_red);
        } else {
            // === TEMPLATE 3: 2+2 mixed-spin AABB (unique i < j alpha, k < l beta) ===
            const int pi = pos[0], pj = pos[1], pk = pos[2], pl = pos[3];
            const std::array<std::tuple<int, int, double>, 2> ab_pairs = {
                std::make_tuple(pi, pj, +1.0), std::make_tuple(pj, pi, -1.0)};
            const std::array<std::tuple<int, int, double>, 2> cd_pairs = {
                std::make_tuple(pk, pl, +1.0), std::make_tuple(pl, pk, -1.0)};

            // E_[Q]:
            cg::einsum("ab <- abcd ; cd", &q5_red, T4, get_T2(1, 1, pk, pl));
            e_q5 += 0.5 * dot_K_iajb(q5_red, pi, pj);

            cg::einsum("cd <- abcd ; ab", &q5_red, T4, get_T2(0, 0, pi, pj));
            e_q5 += 0.5 * dot_K_iajb(q5_red, pk, pl);

            for (const auto& [p, q, sp] : ab_pairs) {
                for (const auto& [r, s_, sr] : cd_pairs) {
                    cg::einsum("ac <- abcd ; bd", &q5_red, T4, get_T2(0, 1, q, s_));
                    e_q5 += (sp * sr) * dot_K_iajb(q5_red, p, r);
                }
            }

            // E_Q6v & E_Fov (alpha-hole channel with T3_bba, beta-hole channel with T3_aab):
            for (const auto& [p, q, sp] : ab_pairs) {
                const auto& T3_klp = get_t3_cube(TripleSpinCase::BBA, pk, pl, p);
                cg::einsum("abe <- cde ; abcd", &q6v_red, T3_klp, T4);
                e_q6v -= (0.5 * sp) * linear_algebra::dot(q6v_red, intermediates.K_iabe[q]);

                cg::einsum("ade <- ceb ; abcd", &q6v_red, T3_klp, T4);
                e_q6v -= sp * linear_algebra::dot(q6v_red, intermediates.K_iabe[q]);

                TensorView<double, 1> f_q(F_ov_dom[0]->pointer()[q], Dim<1>{nqno});
                cg::einsum("cda <- abcd ; b", &fov_red, T4, f_q);
                e_fov += (0.5 * sp) * linear_algebra::dot(T3_klp, fov_red);
            }
            for (const auto& [r, s_, sr] : cd_pairs) {
                const auto& T3_ijr = get_t3_cube(TripleSpinCase::AAB, pi, pj, r);
                cg::einsum("cde <- abe ; abcd", &q6v_red, T3_ijr, T4);
                e_q6v -= (0.5 * sr) * linear_algebra::dot(q6v_red, intermediates.K_iabe[s_]);

                cg::einsum("cbe <- aed ; abcd", &q6v_red, T3_ijr, T4);
                e_q6v -= sr * linear_algebra::dot(q6v_red, intermediates.K_iabe[s_]);

                TensorView<double, 1> f_s(F_ov_dom[1]->pointer()[s_], Dim<1>{nqno});
                cg::einsum("abc <- abcd ; d", &fov_red, T4, f_s);
                e_fov += (0.5 * sr) * linear_algebra::dot(T3_ijr, fov_red);
            }

            // E_Q6o (4 channels: same-spin alpha, same-spin beta, and two mixed-spin channels):
            cg::einsum("bm <- mcda ; abcd", &q6o_red, get_t3_bank(TripleSpinCase::BBA, 1, pk, pl), T4);
            cg::permute("bm <- bm", 0.0, &K_diff,  1.0, intermediates.K_iajm[pj * 4 + pi]);
            cg::permute("bm <- bm", 1.0, &K_diff, -1.0, intermediates.K_iajm[pi * 4 + pj]);
            e_q6o -= 0.5 * linear_algebra::dot(q6o_red, K_diff);

            cg::einsum("dm <- mabc ; abcd", &q6o_red, get_t3_bank(TripleSpinCase::AAB, 1, pi, pj), T4);
            cg::permute("dm <- dm", 0.0, &K_diff,  1.0, intermediates.K_iajm[pl * 4 + pk]);
            cg::permute("dm <- dm", 1.0, &K_diff, -1.0, intermediates.K_iajm[pk * 4 + pl]);
            e_q6o -= 0.5 * linear_algebra::dot(q6o_red, K_diff);

            for (const auto& [p, q, sp] : ab_pairs) {
                for (const auto& [r, s_, sr] : cd_pairs) {
                    // T3_bba(r, m, p) = -T3_bba(m, r, p) -> +0.5*sp*sr with mode-0 bank!
                    cg::einsum("bm <- mcda ; abcd", &q6o_red, get_t3_bank(TripleSpinCase::BBA, 0, r, p), T4);
                    e_q6o += (0.5 * sp * sr) * linear_algebra::dot(q6o_red, intermediates.K_iajm[q * 4 + s_]);

                    // T3_aab(p, m, r) = -T3_aab(m, p, r) -> +0.5*sp*sr with mode-0 bank!
                    cg::einsum("dm <- mabc ; abcd", &q6o_red, get_t3_bank(TripleSpinCase::AAB, 0, p, r), T4);
                    e_q6o += (0.5 * sp * sr) * linear_algebra::dot(q6o_red, intermediates.K_iajm[s_ * 4 + q]);
                }
            }
        }

        const double e_sq = e_q5 + e_q6v + e_q6o + e_fov;
        e_sq_ro_[sq] = e_sq;
        e_dom_total += e_sq;
    }

    e_ijkl_ro_[q_dom] = e_dom_total;
    return e_dom_total;
}

double RO_DLPNOCCSDT_Q::ro_compute_gamma_ijkl(bool store_amplitudes) {
    timer_on("RO gamma ijkl");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int n_spin_quads = static_cast<int>(spin_quadruplets_.size());

    quadruplet_energy_intermediates_ro_.clear();
    e_ijkl_ro_.assign(n_domains, 0.0);
    e_sq_ro_.assign(n_spin_quads, 0.0);
    e_spin_ro_.fill(0.0);

    gamma_sq_ro_.clear();
    T_sq_ro_.clear();
    if (store_amplitudes && !write_quadruples_intermediates_ro_) {
        quadruplet_energy_intermediates_ro_.resize(n_domains);
        gamma_sq_ro_.resize(n_spin_quads);
        T_sq_ro_.resize(n_spin_quads);
    }

    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    std::time_t time_start = std::time(nullptr);
    std::time_t time_lap = time_start;
    double E_Q0 = 0.0;

    // Single parallel loop over SHARED spatial quadruplet domains:
    // build spin-independent DF integrals and project spin-resolved T2/T3 ONCE per spatial domain,
    // then evaluate Gamma4 and semicanonical T4 for every active oriented spin quadruplet sharing q_dom.
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : E_Q0)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const int nqno = n_qno_ro_[q_dom];
        if (nqno == 0) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        const auto [di, dj, dk, dl] = ijkl_to_i_j_k_l_ro_[q_dom];
        const std::array<int, 4> dom_occ = {di, dj, dk, dl};
        const auto& lmos_dom = lmoquadruplet_to_lmos_ro_[q_dom];
        const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
        const auto& ribfs_dom = lmoquadruplet_to_ribfs_ro_[q_dom];
        const int nlmo = static_cast<int>(lmos_dom.size());
        const int npao = static_cast<int>(paos_dom.size());
        const int naux = static_cast<int>(ribfs_dom.size());
        const int nqno_ext = nqno - nsomo;

        // =====================================================================
        // Step 1: Shared spatial DF integrals (Algorithm 1, Eqs. (47)-(50))
        //         Computed ONCE per spatial domain regardless of spin case!
        // =====================================================================
        std::array<SharedMatrix, 4> q_io_mat, q_iv_mat;
        for (int p = 0; p < 4; ++p) {
            q_io_mat[p] = std::make_shared<Matrix>(naux, nlmo);
            q_iv_mat[p] = std::make_shared<Matrix>(naux, npao);
        }
        auto q_ov_mat = std::make_shared<Matrix>(naux, nlmo * nqno);
        auto q_vv_mat = std::make_shared<Matrix>(naux, nqno * nqno);

        for (int q_idx = 0; q_idx < naux; ++q_idx) {
            const int q = ribfs_dom[q_idx];
            const int centerq = ribasis_->function_to_center(q);

            for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                const int m = lmos_dom[m_idx];
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][m];
                for (int p = 0; p < 4; ++p) {
                    (*q_io_mat[p])(q_idx, m_idx) =
                        (*qij_[q])(riatom_to_lmos_ext_dense_[centerq][dom_occ[p]], m_dense);
                }
            }

            for (int u_idx = 0; u_idx < npao; ++u_idx) {
                const int u = paos_dom[u_idx];
                const int u_dense = riatom_to_paos_ext_dense_[centerq][u];
                for (int p = 0; p < 4; ++p) {
                    (*q_iv_mat[p])(q_idx, u_idx) =
                        (*qia_[q])(riatom_to_lmos_ext_dense_[centerq][dom_occ[p]], u_dense);
                }
            }

            auto q_ov_tmp = std::make_shared<Matrix>(nlmo, npao);
            for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmos_dom[m_idx]];
                for (int u_idx = 0; u_idx < npao; ++u_idx) {
                    (*q_ov_tmp)(m_idx, u_idx) =
                        (*qia_[q])(m_dense, riatom_to_paos_ext_dense_[centerq][paos_dom[u_idx]]);
                }
            }
            q_ov_tmp = linalg::doublet(q_ov_tmp, X_qno_ro_[q_dom], false, false);
            ::memcpy(&(*q_ov_mat)(q_idx, 0), q_ov_tmp->get_pointer(),
                     static_cast<size_t>(nlmo) * nqno * sizeof(double));

            auto q_vv_tmp = std::make_shared<Matrix>(npao, npao);
            for (int u_idx = 0; u_idx < npao; ++u_idx) {
                const int u = paos_dom[u_idx];
                for (int v_idx = 0; v_idx < npao; ++v_idx) {
                    const int uv = riatom_to_pao_pairs_dense_[centerq][u][paos_dom[v_idx]];
                    if (uv != -1) (*q_vv_tmp)(u_idx, v_idx) = (*qab_[q])(uv, 0);
                }
            }
            q_vv_tmp = linalg::triplet(X_qno_ro_[q_dom], q_vv_tmp, X_qno_ro_[q_dom], true, false, false);
            ::memcpy(&(*q_vv_mat)(q_idx, 0), q_vv_tmp->get_pointer(),
                     static_cast<size_t>(nqno) * nqno * sizeof(double));
        }

        auto metric_inv_sqrt = submatrix_rows_and_cols(*full_metric_, ribfs_dom, ribfs_dom);
        metric_inv_sqrt->power(-0.5, 1.0e-14);
        for (int p = 0; p < 4; ++p) {
            q_iv_mat[p] = linalg::doublet(q_iv_mat[p], X_qno_ro_[q_dom]);
            q_io_mat[p] = linalg::doublet(metric_inv_sqrt, q_io_mat[p]);
            q_iv_mat[p] = linalg::doublet(metric_inv_sqrt, q_iv_mat[p]);
        }
        q_ov_mat = linalg::doublet(metric_inv_sqrt, q_ov_mat);
        q_vv_mat = linalg::doublet(metric_inv_sqrt, q_vv_mat);
        metric_inv_sqrt.reset();

        std::array<TensorView<double, 2>, 4> q_io_v = {
            TensorView<double, 2>(q_io_mat[0]->get_pointer(), Dim<2>{naux, nlmo}),
            TensorView<double, 2>(q_io_mat[1]->get_pointer(), Dim<2>{naux, nlmo}),
            TensorView<double, 2>(q_io_mat[2]->get_pointer(), Dim<2>{naux, nlmo}),
            TensorView<double, 2>(q_io_mat[3]->get_pointer(), Dim<2>{naux, nlmo})};
        std::array<TensorView<double, 2>, 4> q_iv_v = {
            TensorView<double, 2>(q_iv_mat[0]->get_pointer(), Dim<2>{naux, nqno}),
            TensorView<double, 2>(q_iv_mat[1]->get_pointer(), Dim<2>{naux, nqno}),
            TensorView<double, 2>(q_iv_mat[2]->get_pointer(), Dim<2>{naux, nqno}),
            TensorView<double, 2>(q_iv_mat[3]->get_pointer(), Dim<2>{naux, nqno})};
        TensorView<double, 3> q_ov_v(q_ov_mat->get_pointer(), Dim<3>{naux, nlmo, nqno});
        TensorView<double, 3> q_vv_v(q_vv_mat->get_pointer(), Dim<3>{naux, nqno, nqno});

        // =====================================================================
        // Step 2: Shared spatial two-electron intermediates (built ONCE per domain)
        // =====================================================================
        ROQuadrupletEnergyIntermediates energy_ints;
        for (int p = 0; p < 4; ++p) {
            energy_ints.K_iabe[p] = Tensor<double, 3>("(ia|be)", nqno, nqno, nqno);
            cg::einsum("abe <- Qa ; Qbe", &energy_ints.K_iabe[p], q_iv_v[p], q_vv_v);
            for (int q = 0; q < 4; ++q) {
                energy_ints.K_iajm[p * 4 + q] = Tensor<double, 2>("(ia|jm)", nqno, nlmo);
                cg::einsum("am <- Qa ; Qm", &energy_ints.K_iajm[p * 4 + q], q_iv_v[p], q_io_v[q]);
                if (p <= q) {
                    energy_ints.K_iajb[pair_pos(p, q)] = Tensor<double, 2>("(ia|jb)", nqno, nqno);
                    cg::einsum("ab <- Qa ; Qb", &energy_ints.K_iajb[pair_pos(p, q)], q_iv_v[p], q_iv_v[q]);
                }
            }
        }

        std::array<Tensor<double, 2>, 10> K_minj;
        for (int p = 0; p < 4; ++p) {
            for (int q = p; q < 4; ++q) {
                K_minj[pair_pos(p, q)] = Tensor<double, 2>("(mi|nj)", nlmo, nlmo);
                cg::einsum("mn <- Qm ; Qn", &K_minj[pair_pos(p, q)], q_io_v[p], q_io_v[q]);
            }
        }

        std::array<Tensor<double, 3>, 4> K_iame, K_mibe, G_maei;
        for (int p = 0; p < 4; ++p) {
            K_iame[p] = Tensor<double, 3>("(ia|me)", nqno, nlmo, nqno);
            cg::einsum("ame <- Qa ; Qme", &K_iame[p], q_iv_v[p], q_ov_v);
            K_mibe[p] = Tensor<double, 3>("(mi|be)", nlmo, nqno, nqno);
            cg::einsum("mbe <- Qm ; Qbe", &K_mibe[p], q_io_v[p], q_vv_v);
            // Combined same-spin antisymmetrized (pa|me) - (mp|ae) in (a, m, e) layout
            G_maei[p] = Tensor<double, 3>("G_maei", nqno, nlmo, nqno);
            cg::permute("ame <- ame", 0.0, &G_maei[p],  1.0, K_iame[p]);
            cg::permute("ame <- mae", 1.0, &G_maei[p], -1.0, K_mibe[p]);
        }

        // =====================================================================
        // Step 3: Project spin-resolved T2 into shared domain QNO basis ONCE
        // =====================================================================
        std::unordered_map<int, SharedMatrix> S_pno_cache;
        auto get_S_pno = [&](int pq) -> const SharedMatrix& {
            auto it = S_pno_cache.find(pq);
            if (it != S_pno_cache.end()) return it->second;
            auto S = submatrix_rows_and_cols(*S_pao_, paos_dom, lmopair_to_paos_[pq]);
            S = linalg::triplet(X_qno_ro_[q_dom], S, X_pno_[pq], true, false, false);
            return S_pno_cache.emplace(pq, std::move(S)).first->second;
        };

        auto project_t2_matrix = [&](int p_occ, int q_occ, int s1, int s2, bool left = false) -> Tensor<double, 2> {
            Tensor<double, 2> out("T2_proj", nqno, nqno);
            out.zero();
            if ((s1 == 1 && p_occ >= nbocc) || (s2 == 1 && q_occ >= nbocc)) return out;
            const int pq = i_j_to_ij_[p_occ][q_occ];
            if (pq == -1) return out;
            const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
            const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
            const auto& S = get_S_pno(pq);
            // Only AA, AB and BB enter the left cache. BA is its reversed AB transpose.
            const auto T = left ? lambda_iajb_spin_[s1 + s2][pq] : T_iajb_spin_helper(pq, sp1, sp2);
            auto T_proj = linalg::triplet(S, T, S, false, false, true);
            if (s1 == 0 && nsomo > 0) {
                for (int a = nqno_ext; a < nqno; ++a) T_proj->zero_row(0, a);
            }
            if (s2 == 0 && nsomo > 0) {
                for (int b = nqno_ext; b < nqno; ++b) T_proj->zero_column(0, b);
            }
            ::memcpy(out.data(), T_proj->get_pointer(), static_cast<size_t>(nqno) * nqno * sizeof(double));
            return out;
        };

        // Pair T2 blocks for energy_ints (AA=0, AB=1, BB=2) and BA(a,b) = AB(b,a)^T
        std::array<std::array<std::array<Tensor<double, 2>, 16>, 2>, 2> T2_pair;
        for (int p = 0; p < 4; ++p) {
            for (int q = 0; q < 4; ++q) {
                // Gamma uses T2. Only the energy bundle takes Lambda2.
                for (int s = 0; s < 2; ++s) {
                    for (int t = s; t < 2; ++t) {
                        auto& T = T2_pair[s][t][p * 4 + q];
                        T = project_t2_matrix(dom_occ[p], dom_occ[q], s, t);
                        energy_ints.T2_qno[s + t][p * 4 + q] =
                            lambda_requested_ ? project_t2_matrix(dom_occ[p], dom_occ[q], s, t, true) : T;
                    }
                }
            }
        }
        for (int p = 0; p < 4; ++p) {
            for (int q = 0; q < 4; ++q) {
                T2_pair[1][0][p * 4 + q] = Tensor<double, 2>("T2_ba", nqno, nqno);
                cg::permute("ab <- ba", &T2_pair[1][0][p * 4 + q], T2_pair[0][1][q * 4 + p]);
            }
        }

        // T2_mp[s1][s2][p](m, a, b) = T_{m, dom_occ[p]}^{ab, s1 s2}
        // T2_pm[s1][s2][p](m, a, b) = T_{dom_occ[p], m}^{ab, s1 s2} (built for mixed spins s1 != s2)
        std::array<std::array<std::array<Tensor<double, 3>, 4>, 2>, 2> T2_mp, T2_pm;
        const size_t nq2_bytes = static_cast<size_t>(nqno) * nqno * sizeof(double);
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int p = 0; p < 4; ++p) {
                    T2_mp[s1][s2][p] = Tensor<double, 3>("T2_mp", nlmo, nqno, nqno);
                    T2_mp[s1][s2][p].zero();
                    for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                        auto blk = project_t2_matrix(lmos_dom[m_idx], dom_occ[p], s1, s2);
                        ::memcpy(&T2_mp[s1][s2][p](m_idx, 0, 0), blk.data(), nq2_bytes);
                    }
                    if (s1 != s2) {
                        T2_pm[s1][s2][p] = Tensor<double, 3>("T2_pm", nlmo, nqno, nqno);
                        T2_pm[s1][s2][p].zero();
                        for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                            auto blk = project_t2_matrix(dom_occ[p], lmos_dom[m_idx], s1, s2);
                            ::memcpy(&T2_pm[s1][s2][p](m_idx, 0, 0), blk.data(), nq2_bytes);
                        }
                    }
                }
            }
        }

        // Lazy DF theta cache for Term 6:
        //   theta_L[s1, s2, p, q](Q, a, c) = sum_e B^Q_{ae} T2_{pq}^{ec, s1 s2}
        //   theta_R[s1, s2, p, q](Q, a, c) = sum_e B^Q_{ae} T2_{pq}^{ce, s1 s2}
        std::unordered_map<int, Tensor<double, 3>> theta_cache;
        auto get_theta = [&](int s1, int s2, int p, int q, bool right_idx) -> const Tensor<double, 3>& {
            const int key = ((((s1 * 2 + s2) * 2 + (right_idx ? 1 : 0)) * 4 + p) * 4) + q;
            auto it = theta_cache.find(key);
            if (it != theta_cache.end()) return it->second;
            Tensor<double, 3> th("theta_Qac", naux, nqno, nqno);
            cg::einsum(right_idx ? cg::EinsumFormatString("Qac <- Qae ; ce")
                                 : cg::EinsumFormatString("Qac <- Qae ; ec"),
                       &th, q_vv_v, T2_pair[s1][s2][p * 4 + q]);
            return theta_cache.emplace(key, std::move(th)).first->second;
        };

        // Lazy T3 projection cache within q_dom (reused across all spin quadruplets sharing q_dom)
        std::unordered_map<int, SharedMatrix> S_tno_cache;
        auto get_S_tno = [&](int t_idx) -> const SharedMatrix& {
            auto it = S_tno_cache.find(t_idx);
            if (it != S_tno_cache.end()) return it->second;
            auto S = submatrix_rows_and_cols(*S_pao_, paos_dom, lmotriplet_to_paos_ro_[t_idx]);
            S = linalg::triplet(X_qno_ro_[q_dom], S, X_tno_ro_[t_idx], true, false, false);
            return S_tno_cache.emplace(t_idx, std::move(S)).first->second;
        };

        auto project_t3_single = [&](TripleSpinCase spin, int p, int q, int r) -> Tensor<double, 3> {
            Tensor<double, 3> out("T3_single", nqno, nqno, nqno);
            out.zero();
            const int ts = static_cast<int>(spin);
            if (spin == TripleSpinCase::AAA) {
                if (p == q || p == r || q == r) return out;
            } else if (spin == TripleSpinCase::BBB) {
                if (p == q || p == r || q == r || p >= nbocc || q >= nbocc || r >= nbocc) return out;
            } else if (spin == TripleSpinCase::AAB) {
                if (p == q || r >= nbocc) return out;
            } else {
                if (p == q || p >= nbocc || q >= nbocc) return out;
            }
            const int t_idx = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(p, q, r, naocc));
            if (t_idx == -1 || n_tno_ro_[t_idx] == 0) return out;
            return transform_ro_t3_neighbor(spin, t_idx, get_S_tno(t_idx), nqno, p, q, r);
        };

        std::unordered_map<int, Tensor<double, 3>> T3_cube_cache;
        auto get_t3_cube = [&](TripleSpinCase spin, int p0, int p1, int p2) -> const Tensor<double, 3>& {
            const int key = ((static_cast<int>(spin) * 4 + p0) * 4 + p1) * 4 + p2;
            auto it = T3_cube_cache.find(key);
            if (it != T3_cube_cache.end()) return it->second;
            return T3_cube_cache.emplace(key, project_t3_single(spin, dom_occ[p0], dom_occ[p1], dom_occ[p2])).first->second;
        };

        std::unordered_map<int, Tensor<double, 4>> T3_bank_cache;
        auto get_t3_bank = [&](TripleSpinCase spin, int mode, int posA, int posB) -> const Tensor<double, 4>& {
            const int ts = static_cast<int>(spin);
            const int key = ((ts * 2 + mode) * 16) + posA * 4 + posB;
            auto it = T3_bank_cache.find(key);
            if (it != T3_bank_cache.end()) return it->second;
            Tensor<double, 4> bank("T3_bank", nlmo, nqno, nqno, nqno);
            bank.zero();
            const int oa = dom_occ[posA], ob = dom_occ[posB];
            const size_t cube_bytes = static_cast<size_t>(nqno) * nqno * nqno * sizeof(double);
            for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                const int m = lmos_dom[m_idx];
                Tensor<double, 3> T_m = (mode == 0) ? project_t3_single(spin, m, oa, ob)
                                                    : project_t3_single(spin, oa, ob, m);
                ::memcpy(&bank(m_idx, 0, 0, 0), T_m.data(), cube_bytes);
            }
            return T3_bank_cache.emplace(key, std::move(bank)).first->second;
        };

        // Helper for K_minj contraction respecting upper-triangle storage
        auto contract_minj = [&](Tensor<double, 3>& out, int pA, int pB, const Tensor<double, 3>& T_m,
                                 const char* spec_le, const char* spec_gt) {
            const Tensor<double, 2>& K = K_minj[pair_pos(pA, pB)];
            cg::einsum(pA <= pB ? cg::EinsumFormatString(spec_le) : cg::EinsumFormatString(spec_gt),
                       &out, K, T_m);
        };

        // =====================================================================
        // Step 4: Evaluate Gamma4 and semicanonical T4 for every spin quadruplet
        //         belonging to spatial domain q_dom (3 structural templates).
        // =====================================================================
        const auto& sq_list = domain_to_spin_quads_[q_dom];
        std::vector<Tensor<double, 4>> local_T4;
        if (!store_amplitudes || write_quadruples_intermediates_ro_) {
            local_T4.reserve(sq_list.size());
        }

        Tensor<double, 2> K_diff("K_diff", nqno, nlmo);
        Tensor<double, 3> tmp_n("tmp_n", nlmo, nqno, nqno);
        Tensor<double, 3> tmp_am("tmp_am", nqno, nlmo, nqno);

        for (size_t local_idx = 0; local_idx < sq_list.size(); ++local_idx) {
            const int sq = sq_list[local_idx];
            const auto& meta = spin_quadruplets_[sq];
            const QuadrupleSpinCase qs = meta.spin;
            const auto& occ = meta.occ;
            const auto& pos = meta.dom_pos;

            Tensor<double, 4> G("gamma_sq", nqno, nqno, nqno, nqno);
            G.zero();

            if (qs == QuadrupleSpinCase::AAAA || qs == QuadrupleSpinCase::BBBB) {
                // =============================================================
                // TEMPLATE 1: Same-spin AAAA (s=0) / BBBB (s=1), i < j < k < l
                // =============================================================
                const int s = (qs == QuadrupleSpinCase::AAAA) ? 0 : 1;
                const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;

                // Term 1 (W_vvov T3): +(1/2) sum_4 sgn * (p0 a | b e) T3_sss(p1,p2,p3, e,c,d)
                constexpr std::array<std::array<int, 4>, 4> choices4 = {
                    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 0, 2, 3},
                    std::array<int, 4>{2, 0, 1, 3}, std::array<int, 4>{3, 0, 1, 2}};
                constexpr std::array<double, 4> choices4_sgn = {+1.0, -1.0, +1.0, -1.0};
                for (int c = 0; c < 4; ++c) {
                    const int p0 = pos[choices4[c][0]], p1 = pos[choices4[c][1]];
                    const int p2 = pos[choices4[c][2]], p3 = pos[choices4[c][3]];
                    cg::einsum("abcd <- abe ; ecd", 1.0, &G, 0.5 * choices4_sgn[c],
                               energy_ints.K_iabe[p0], get_t3_cube(spin_sss, p1, p2, p3));
                }

                // Term 2 (W_ooov T3) & Term 3 (W_oooo T2^2) over the 6 partitions (p0 < p1; p2 < p3)
                constexpr std::array<std::array<int, 4>, 6> parts6 = {
                    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{0, 2, 1, 3},
                    std::array<int, 4>{0, 3, 1, 2}, std::array<int, 4>{1, 2, 0, 3},
                    std::array<int, 4>{1, 3, 0, 2}, std::array<int, 4>{2, 3, 0, 1}};
                constexpr std::array<double, 6> parts6_sgn = {+1.0, -1.0, +1.0, +1.0, -1.0, +1.0};
                for (int p = 0; p < 6; ++p) {
                    const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                    const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                    const double sgn = parts6_sgn[p];

                    // Term 2: -(1/6) sgn * [(p0 a | p1 m) - (p1 a | p0 m)] T3_sss(m, p2, p3, b,c,d)
                    cg::permute("am <- am", 0.0, &K_diff,  1.0, energy_ints.K_iajm[p0 * 4 + p1]);
                    cg::permute("am <- am", 1.0, &K_diff, -1.0, energy_ints.K_iajm[p1 * 4 + p0]);
                    cg::einsum("abcd <- am ; mbcd", 1.0, &G, -sgn / 6.0,
                               K_diff, get_t3_bank(spin_sss, 0, p2, p3));

                    // Term 3: +(1/4) sum_{12 perms with p0<p1} sgn * (m p0 | n p1) T2(m,q2,a,c) T2(n,q3,b,d)
                    for (const auto& [q2, q3, s2] : {std::tuple{p2, p3, +1.0}, std::tuple{p3, p2, -1.0}}) {
                        contract_minj(tmp_n, p0, p1, T2_mp[s][s][q2], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, 0.25 * sgn * s2, tmp_n, T2_mp[s][s][q3]);
                    }
                }

                // Term 4/5 (W_ovov T2^2): -(1/2) sum_{12 choices (p0,p3; p1<p2)} sgn * G_maei(p0) T2(p2,p1) T2(m,p3)
                for (int a0 = 0; a0 < 4; ++a0) {
                    for (int a3 = 0; a3 < 4; ++a3) {
                        if (a3 == a0) continue;
                        int a1 = -1, a2 = -1;
                        for (int r = 0; r < 4; ++r) {
                            if (r == a0 || r == a3) continue;
                            if (a1 == -1) a1 = r; else a2 = r;
                        }
                        std::array<int, 4> perm = {a0, a1, a2, a3};
                        const double sgn = sort4_with_parity(perm);
                        const int p0 = pos[a0], p1 = pos[a1], p2 = pos[a2], p3 = pos[a3];
                        cg::einsum("amb <- ame ; eb", &tmp_am, G_maei[p0], T2_pair[s][s][p2 * 4 + p1]);
                        cg::einsum("abcd <- amb ; mcd", 1.0, &G, -0.5 * sgn, tmp_am, T2_mp[s][s][p3]);
                    }
                }

                // Term 6 (DF W_vvvv T2^2): -sum_{3 pairings} sgn * theta(p0,p1; Q,a,c) theta(p2,p3; Q,b,d)
                for (int p = 0; p < 3; ++p) {
                    const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                    const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                    cg::einsum("abcd <- Qac ; Qbd", 1.0, &G, -parts6_sgn[p],
                               get_theta(s, s, p0, p1, false), get_theta(s, s, p2, p3, false));
                }

                antisymmetrize_t4_same(G);
            } else if (qs == QuadrupleSpinCase::AAAB || qs == QuadrupleSpinCase::BBBA) {
                // =============================================================
                // TEMPLATE 2: 3+1 mixed-spin AAAB (s=0,sb=1) / BBBA (s=1,sb=0)
                // =============================================================
                const int s = (qs == QuadrupleSpinCase::AAAB) ? 0 : 1;
                const int sb = 1 - s;
                const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                const int pl = pos[3];

                constexpr std::array<std::array<int, 3>, 3> split3 = {
                    std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 0, 2}, std::array<int, 3>{2, 0, 1}};
                constexpr std::array<double, 3> split3_sgn = {+1.0, -1.0, +1.0};

                // Term 1 (1a, 1b, 1c) & Term 2 (2a, 2b, 2c) & reduced Term 4/5 & Term 6 (6a, 6b)
                for (int c = 0; c < 3; ++c) {
                    const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                    const double sgn = split3_sgn[c];

                    // Term 1 (1a, 1b)
                    const auto& T3_p12l = get_t3_cube(spin_ssb, p1, p2, pl);
                    cg::einsum("abcd <- abe ; ecd", 1.0, &G, sgn, energy_ints.K_iabe[p0], T3_p12l);
                    cg::einsum("abcd <- ade ; bce", 1.0, &G, 0.5 * sgn, energy_ints.K_iabe[p0], T3_p12l);

                    // Term 2 (2a, 2b, 2c)
                    cg::permute("am <- am", 0.0, &K_diff,  1.0, energy_ints.K_iajm[p1 * 4 + p2]);
                    cg::permute("am <- am", 1.0, &K_diff, -1.0, energy_ints.K_iajm[p2 * 4 + p1]);
                    cg::einsum("abcd <- am ; mbcd", 1.0, &G, -0.5 * sgn, K_diff, get_t3_bank(spin_ssb, 0, p0, pl));
                    cg::einsum("abcd <- am ; mbcd", 1.0, &G, -0.5 * sgn,
                               energy_ints.K_iajm[p0 * 4 + pl], get_t3_bank(spin_ssb, 1, p1, p2));
                    cg::einsum("abcd <- dm ; mabc", 1.0, &G, -sgn / 6.0,
                               energy_ints.K_iajm[pl * 4 + p0], get_t3_bank(spin_sss, 0, p1, p2));

                    // Term 4/5 reduced 3-term channels (45_a1b, 45_b, 45_d)
                    cg::einsum("amb <- ame ; eb", &tmp_am, G_maei[p0], T2_pair[s][s][p2 * 4 + p1]);
                    cg::einsum("abcd <- amb ; mcd", 1.0, &G, -sgn, tmp_am, T2_mp[s][sb][pl]);

                    cg::einsum("dma <- dme ; ea", &tmp_am, K_iame[pl], T2_pair[s][s][p2 * 4 + p1]);
                    cg::einsum("abcd <- dma ; mbc", 1.0, &G, -0.5 * sgn, tmp_am, T2_mp[s][s][p0]);

                    cg::einsum("mab <- mae ; eb", &tmp_n, K_mibe[pl], T2_pair[s][s][p2 * 4 + p1]);
                    cg::einsum("abcd <- mab ; mcd", 1.0, &G, sgn, tmp_n, T2_pm[s][sb][p0]);

                    // Term 6 (6a, 6b) via DF theta
                    const auto& th_ss = get_theta(s, s, p1, p2, false);
                    cg::einsum("abcd <- Qac ; Qbd", 1.0, &G, -sgn, th_ss, get_theta(s, sb, p0, pl, false));
                    cg::einsum("abcd <- Qac ; Qdb", 1.0, &G, -sgn, th_ss, get_theta(s, sb, p0, pl, true));
                }
                // Term 1 (1c): single (i < j < k) term
                cg::einsum("abcd <- dae ; ebc", 1.0, &G, 0.5,
                           energy_ints.K_iabe[pl], get_t3_cube(spin_sss, pos[0], pos[1], pos[2]));

                // Term 3 (3a, 3b) & remaining Term 4/5 (45_a1a, 45_a2, 45_c) over all 6 perms of (i,j,k)
                constexpr std::array<std::array<int, 3>, 6> perms3 = {
                    std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2},
                    std::array<int, 3>{1, 2, 0}, std::array<int, 3>{2, 0, 1}, std::array<int, 3>{2, 1, 0}};
                constexpr std::array<double, 6> perms3_sgn = {+1.0, -1.0, -1.0, +1.0, +1.0, -1.0};
                for (int c = 0; c < 6; ++c) {
                    const int p0 = pos[perms3[c][0]], p1 = pos[perms3[c][1]], p2 = pos[perms3[c][2]];
                    const double sgn = perms3_sgn[c];

                    // Term 3 (3a, 3b)
                    contract_minj(tmp_n, p0, p1, T2_mp[s][s][p2], "nac <- mn ; mac", "nac <- nm ; mac");
                    cg::einsum("abcd <- nac ; nbd", 1.0, &G, 0.5 * sgn, tmp_n, T2_mp[s][sb][pl]);

                    contract_minj(tmp_n, p0, pl, T2_mp[s][s][p1], "nac <- mn ; mac", "nac <- nm ; mac");
                    cg::einsum("abcd <- nac ; nbd", 1.0, &G, -0.5 * sgn, tmp_n, T2_pm[s][sb][p2]);

                    // Term 4/5 (45_a1a, 45_a2, 45_c)
                    cg::einsum("amd <- ame ; ed", &tmp_am, G_maei[p0], T2_pair[s][sb][p2 * 4 + pl]);
                    cg::einsum("abcd <- amd ; mbc", 1.0, &G, 0.5 * sgn, tmp_am, T2_mp[s][s][p1]);

                    cg::einsum("amb <- ame ; be", &tmp_am, K_iame[p0], T2_pair[s][sb][p2 * 4 + pl]);
                    cg::einsum("abcd <- amb ; mcd", 1.0, &G, sgn, tmp_am, T2_pm[s][sb][p1]);

                    cg::einsum("mda <- mde ; ae", &tmp_n, K_mibe[p0], T2_pair[s][sb][p2 * 4 + pl]);
                    cg::einsum("abcd <- mda ; mbc", 1.0, &G, -0.5 * sgn, tmp_n, T2_mp[s][s][p1]);
                }

                antisymmetrize_t4_31(G);
            } else {
                // =============================================================
                // TEMPLATE 3: 2+2 mixed-spin AABB, unique i < j alpha, k < l beta
                // =============================================================
                const int pi = pos[0], pj = pos[1], pk = pos[2], pl = pos[3];
                const std::array<std::tuple<int, int, double>, 2> ab_pairs = {
                    std::make_tuple(pi, pj, +1.0), std::make_tuple(pj, pi, -1.0)};
                const std::array<std::tuple<int, int, double>, 2> cd_pairs = {
                    std::make_tuple(pk, pl, +1.0), std::make_tuple(pl, pk, -1.0)};

                // Term 1 (1a, 1b, 1c, 1d)
                for (const auto& [p, q, sp] : ab_pairs) {
                    const auto& T3_klq = get_t3_cube(TripleSpinCase::BBA, pk, pl, q);
                    cg::einsum("abcd <- abe ; cde", 1.0, &G, 0.5 * sp, energy_ints.K_iabe[p], T3_klq);
                    cg::einsum("abcd <- ace ; edb", 1.0, &G, sp, energy_ints.K_iabe[p], T3_klq);
                }
                for (const auto& [r, s_, sr] : cd_pairs) {
                    const auto& T3_ijs = get_t3_cube(TripleSpinCase::AAB, pi, pj, s_);
                    cg::einsum("abcd <- cde ; abe", 1.0, &G, 0.5 * sr, energy_ints.K_iabe[r], T3_ijs);
                    cg::einsum("abcd <- cae ; ebd", 1.0, &G, sr, energy_ints.K_iabe[r], T3_ijs);
                }

                // Term 2 (2a, 2b, 2c, 2d)
                cg::permute("am <- am", 0.0, &K_diff,  1.0, energy_ints.K_iajm[pi * 4 + pj]);
                cg::permute("am <- am", 1.0, &K_diff, -1.0, energy_ints.K_iajm[pj * 4 + pi]);
                cg::einsum("abcd <- am ; mcdb", 1.0, &G, -0.5, K_diff, get_t3_bank(TripleSpinCase::BBA, 1, pk, pl));

                cg::permute("cm <- cm", 0.0, &K_diff,  1.0, energy_ints.K_iajm[pk * 4 + pl]);
                cg::permute("cm <- cm", 1.0, &K_diff, -1.0, energy_ints.K_iajm[pl * 4 + pk]);
                cg::einsum("abcd <- cm ; mabd", 1.0, &G, -0.5, K_diff, get_t3_bank(TripleSpinCase::AAB, 1, pi, pj));

                for (const auto& [p, q, sp] : ab_pairs) {
                    for (const auto& [r, s_, sr] : cd_pairs) {
                        cg::einsum("abcd <- am ; mcdb", 1.0, &G, -0.5 * sp * sr,
                                   energy_ints.K_iajm[p * 4 + r], get_t3_bank(TripleSpinCase::BBA, 0, s_, q));
                        cg::einsum("abcd <- cm ; mabd", 1.0, &G, -0.5 * sp * sr,
                                   energy_ints.K_iajm[r * 4 + p], get_t3_bank(TripleSpinCase::AAB, 0, q, s_));
                    }
                }

                // Term 3 (3a, 3b, 3c1, 3c2)
                for (const auto& [r, s_, sr] : cd_pairs) {
                    contract_minj(tmp_n, pi, pj, T2_mp[0][1][r], "nac <- mn ; mac", "nac <- nm ; mac");
                    cg::einsum("abcd <- nac ; nbd", 1.0, &G, sr, tmp_n, T2_mp[0][1][s_]);
                }
                for (const auto& [p, q, sp] : ab_pairs) {
                    contract_minj(tmp_n, pk, pl, T2_pm[0][1][p], "nac <- mn ; mac", "nac <- nm ; mac");
                    cg::einsum("abcd <- nac ; nbd", 1.0, &G, sp, tmp_n, T2_pm[0][1][q]);
                }
                for (const auto& [p, q, sp] : ab_pairs) {
                    for (const auto& [r, s_, sr] : cd_pairs) {
                        contract_minj(tmp_n, p, r, T2_mp[0][0][q], "nab <- mn ; mab", "nab <- nm ; mab");
                        cg::einsum("abcd <- nab ; ncd", 1.0, &G, 0.25 * sp * sr, tmp_n, T2_mp[1][1][s_]);

                        contract_minj(tmp_n, p, r, T2_mp[0][1][s_], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, -sp * sr, tmp_n, T2_pm[0][1][q]);
                    }
                }

                // Term 4/5 (45_a..f)
                for (const auto& [p, q, sp] : ab_pairs) {
                    cg::einsum("amc <- ame ; ec", &tmp_am, K_iame[p], T2_pair[1][1][pk * 4 + pl]);
                    cg::einsum("abcd <- amc ; mbd", 1.0, &G, sp, tmp_am, T2_pm[0][1][q]);

                    cg::einsum("mcd <- mce ; ed", &tmp_n, K_mibe[p], T2_pair[1][1][pk * 4 + pl]);
                    cg::einsum("abcd <- mcd ; mab", 1.0, &G, -0.5 * sp, tmp_n, T2_mp[0][0][q]);

                    for (const auto& [r, s_, sr] : cd_pairs) {
                        cg::einsum("amd <- ame ; ed", &tmp_am, G_maei[p], T2_pair[0][1][q * 4 + r]);
                        cg::einsum("abcd <- amd ; mbc", 1.0, &G, sp * sr, tmp_am, T2_mp[0][1][s_]);

                        cg::einsum("amb <- ame ; be", &tmp_am, K_iame[p], T2_pair[0][1][q * 4 + r]);
                        cg::einsum("abcd <- amb ; mcd", 1.0, &G, -0.5 * sp * sr, tmp_am, T2_mp[1][1][s_]);

                        cg::einsum("mca <- mce ; ae", &tmp_n, K_mibe[p], T2_pair[0][1][q * 4 + r]);
                        cg::einsum("abcd <- mca ; mbd", 1.0, &G, sp * sr, tmp_n, T2_mp[0][1][s_]);
                    }
                }
                for (const auto& [r, s_, sr] : cd_pairs) {
                    cg::einsum("cma <- cme ; ea", &tmp_am, K_iame[r], T2_pair[0][0][pi * 4 + pj]);
                    cg::einsum("abcd <- cma ; mbd", 1.0, &G, sr, tmp_am, T2_mp[0][1][s_]);

                    cg::einsum("mab <- mae ; eb", &tmp_n, K_mibe[r], T2_pair[0][0][pi * 4 + pj]);
                    cg::einsum("abcd <- mab ; mcd", 1.0, &G, -0.5 * sr, tmp_n, T2_mp[1][1][s_]);

                    for (const auto& [p, q, sp] : ab_pairs) {
                        cg::einsum("cmb <- cme ; be", &tmp_am, G_maei[r], T2_pair[0][1][p * 4 + s_]);
                        cg::einsum("abcd <- cmb ; mad", 1.0, &G, sp * sr, tmp_am, T2_pm[0][1][q]);

                        cg::einsum("cmd <- cme ; ed", &tmp_am, K_iame[r], T2_pair[0][1][p * 4 + s_]);
                        cg::einsum("abcd <- cmd ; mab", 1.0, &G, -0.5 * sp * sr, tmp_am, T2_mp[0][0][q]);

                        cg::einsum("mac <- mae ; ec", &tmp_n, K_mibe[r], T2_pair[0][1][p * 4 + s_]);
                        cg::einsum("abcd <- mac ; mbd", 1.0, &G, sp * sr, tmp_n, T2_pm[0][1][q]);
                    }
                }

                // Term 6 (6a, 6b, 6c1, 6c2) via DF theta
                for (const auto& [r, s_, sr] : cd_pairs) {
                    cg::einsum("abcd <- Qac ; Qbd", 1.0, &G, sr,
                               get_theta(0, 1, pi, r, false), get_theta(0, 1, pj, s_, false));
                    cg::einsum("abcd <- Qca ; Qdb", 1.0, &G, sr,
                               get_theta(0, 1, pi, r, true), get_theta(0, 1, pj, s_, true));
                }
                cg::einsum("abcd <- Qab ; Qcd", 1.0, &G, 1.0,
                           get_theta(0, 0, pi, pj, false), get_theta(1, 1, pk, pl, false));
                for (const auto& [p, q, sp] : ab_pairs) {
                    for (const auto& [r, s_, sr] : cd_pairs) {
                        cg::einsum("abcd <- Qad ; Qcb", 1.0, &G, -sp * sr,
                                   get_theta(0, 1, p, r, false), get_theta(0, 1, q, s_, true));
                    }
                }

                antisymmetrize_t4_22(G);
            }

            enforce_qno_t4(G, qs, nqno, nsomo);

            // Semicanonical (Q0) initial amplitudes T4 = Gamma4 / D4 (using spin-dependent diagonal Fock elements)
            const auto spins = quad_spin_slots(qs);
            const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                     (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                     (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                     (*F_lmo_spin[spins[3]])(occ[3], occ[3]);
            std::array<std::vector<double>, 4> f_vir_diag;
            for (int ax = 0; ax < 4; ++ax) {
                f_vir_diag[ax].resize(nqno);
                const auto& Fv = *F_qno_spin_[spins[ax]][q_dom];
                for (int a = 0; a < nqno; ++a) f_vir_diag[ax][a] = Fv(a, a);
            }

            Tensor<double, 4> T4("T4_sq", nqno, nqno, nqno, nqno);
            const double* g_ptr = G.data();
            double* t_ptr = T4.data();
            const size_t n1 = static_cast<size_t>(nqno), n2 = n1 * n1, n3 = n2 * n1;
            for (int a = 0; a < nqno; ++a) {
                const double da = f_occ_sum - f_vir_diag[0][a];
                for (int b = 0; b < nqno; ++b) {
                    const double dab = da - f_vir_diag[1][b];
                    for (int c = 0; c < nqno; ++c) {
                        const double dabc = dab - f_vir_diag[2][c];
                        const size_t base = a * n3 + b * n2 + c * n1;
                        for (int d = 0; d < nqno; ++d) {
                            const double denom = dabc - f_vir_diag[3][d];
                            t_ptr[base + d] = (std::fabs(denom) > 1.0e-14) ? (g_ptr[base + d] / denom) : 0.0;
                        }
                    }
                }
            }
            enforce_qno_t4(T4, qs, nqno, nsomo);

            if (store_amplitudes) {
                if (write_quadruples_intermediates_ro_) {
                    save_ro_quadruples_tensor(G, "Gamma", sq);
                    save_ro_quadruples_tensor(T4, "T4", sq);
                    local_T4.push_back(std::move(T4));
                } else {
                    gamma_sq_ro_[sq] = std::move(G);
                    T_sq_ro_[sq] = std::move(T4);
                }
            } else {
                local_T4.push_back(std::move(T4));
            }
        }

        // Release domain-level Gamma-only intermediates before evaluating the (Q0) energy
        for (auto& t : K_minj) t = Tensor<double, 2>("released", 0, 0);
        for (auto& t : K_iame) t = Tensor<double, 3>("released", 0, 0, 0);
        for (auto& t : K_mibe) t = Tensor<double, 3>("released", 0, 0, 0);
        for (auto& t : G_maei) t = Tensor<double, 3>("released", 0, 0, 0);
        theta_cache.clear();
        T3_cube_cache.clear();
        T3_bank_cache.clear();

        // Evaluate (Q0) energy for all spin quadruplets in q_dom
        const double e_dom = ro_compute_domain_energy(
            q_dom, energy_ints, F_lmo_pao_spin,
            (!store_amplitudes || write_quadruples_intermediates_ro_) ? &local_T4 : nullptr);
        E_Q0 += e_dom;

        if (store_amplitudes) {
            if (write_quadruples_intermediates_ro_) {
                save_ro_quadruplet_energy_intermediates(energy_ints, q_dom);
            } else {
                quadruplet_energy_intermediates_ro_[q_dom] = std::move(energy_ints);
            }
        }

        if (thread == 0) {
            std::time_t time_curr = std::time(nullptr);
            int time_elapsed = static_cast<int>(time_curr - time_lap);
            if (time_elapsed > 60) {
                outfile->Printf(
                    "  Time Elapsed from last checkpoint %4d (s), Progress %2d %%, Shared Domains (%6d / %6d)\n",
                    time_elapsed, (100 * dom_sorted) / n_domains, dom_sorted, n_domains);
                time_lap = time_curr;
            }
        }
    }

    for (int sq = 0; sq < n_spin_quads; ++sq) {
        e_spin_ro_[static_cast<int>(spin_quadruplets_[sq].spin)] += e_sq_ro_[sq];
    }

    std::time_t time_stop = std::time(nullptr);
    outfile->Printf("    Computation of RO T4 amplitudes complete! Time Elapsed: %4d seconds\n\n",
                    static_cast<int>(time_stop - time_start));

    timer_off("RO gamma ijkl");
    return E_Q0;
}

double RO_DLPNOCCSDT_Q::ro_lccsdt_q_iterations() {
    timer_on("RO LCCSDT(Q) Iterations");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int n_spin_quads = static_cast<int>(spin_quadruplets_.size());

    outfile->Printf("\n  ==> Local RO-CCSDT(Q)%s <==\n\n", lambda_requested_ ? "_L" : "");
    if (n_spin_quads == 0) {
        outfile->Printf("    No surviving RO quadruplets; the iterative (Q) correction is zero.\n\n");
        timer_off("RO LCCSDT(Q) Iterations");
        return 0.0;
    }

    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                            Corr. Energy    Delta E     Max R     Time (s)\n");

    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    const double f_cut = options_.get_double("F_CUT_Q");
    const double t_cut_iter = options_.get_double("T_CUT_ITER_Q");
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    const std::array<SharedMatrix, 2> F_lmo_spin = {F_lmo_a_, F_lmo_b_};
    const std::array<SharedMatrix, 2> F_lmo_pao_spin = {
        linalg::triplet(C_lmo_, F_reference_a_, C_pao_, true, false, false),
        linalg::triplet(C_lmo_, F_reference_b_, C_pao_, true, false, false)};

    // Color-parallel partition over (i + j + k + l) % naocc (Algorithm 5, Eq. (62)).
    // Replacing any single occupied index ip -> m != ip always changes (i+j+k+l) mod naocc,
    // so coupled spin quadruplets always reside in different colors and never race!
    SparseMap spin_quads_by_color(naocc);
    for (const int q_dom : sorted_quadruplets_ro_) {
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            const auto& occ = spin_quadruplets_[sq].occ;
            spin_quads_by_color[(occ[0] + occ[1] + occ[2] + occ[3]) % naocc].push_back(sq);
        }
    }

    std::vector<double> e_sq_old(n_spin_quads, 0.0);
    int iteration = 1;
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, r_converged = false;

    while (!(e_converged && r_converged)) {
        std::vector<double> R_sq_rms(n_spin_quads, 0.0);
        std::time_t time_start = std::time(nullptr);

#pragma omp parallel
        {
            for (const auto& color_quads : spin_quads_by_color) {
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(color_quads.size()); ++rank) {
                    const int sq = color_quads[rank];
                    if (std::fabs(e_sq_ro_[sq] - e_sq_old[sq]) < std::fabs(e_sq_old[sq] * t_cut_iter)) continue;

                    const auto& meta = spin_quadruplets_[sq];
                    const QuadrupleSpinCase qs = meta.spin;
                    const int q_dom = meta.domain;
                    const auto& occ = meta.occ;
                    const auto spins = quad_spin_slots(qs);
                    const int nqno = n_qno_ro_[q_dom];
                    if (nqno == 0) continue;

                    // Gather PAO union of coupled neighbor domains for semidirect overlap build
                    std::vector<int> ext_paos;
                    for (int p = 0; p < 4; ++p) {
                        const int sp = spins[p];
                        const int ip = occ[p];
                        for (int m = 0; m < nocc_spin[sp]; ++m) {
                            if (m == ip || std::fabs((*F_lmo_spin[sp])(m, ip)) < f_cut) continue;
                            std::array<int, 4> nb_occ = occ;
                            nb_occ[p] = m;
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, qs, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                            if (nb_sq != -1) {
                                ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_ro_[spin_quadruplets_[nb_sq].domain]);
                            }
                        }
                    }
                    SharedMatrix S_dom_ext;
                    if (!ext_paos.empty()) {
                        S_dom_ext = submatrix_rows_and_cols(*S_pao_, ext_paos, lmoquadruplet_to_paos_ro_[q_dom]);
                        S_dom_ext = linalg::doublet(S_dom_ext, X_qno_ro_[q_dom], false, false);
                    }

                    Tensor<double, 4> R_sq =
                        write_quadruples_intermediates_ro_ ? load_ro_quadruples_tensor("Gamma", sq) : gamma_sq_ro_[sq];
                    Tensor<double, 4> T_disk;
                    if (write_quadruples_intermediates_ro_) T_disk = load_ro_quadruples_tensor("T4", sq);
                    Tensor<double, 4>& T_sq = write_quadruples_intermediates_ro_ ? T_disk : T_sq_ro_[sq];

                    // Full spin-dependent virtual Fock action in the shared spin-averaged SOMO-augmented QNO basis:
                    //   R_{ijkl}^{abcd} += sum_e (F_{ae}^{s0} T^{ebcd} + F_{be}^{s1} T^{aecd}
                    //                           + F_{ce}^{s2} T^{abed} + F_{de}^{s3} T^{abce})
                    // Essential for open-shell ROHF because F_qno_a and F_qno_b are non-diagonal in X_qno_ro_.
                    TensorView<double, 2> Fv0(F_qno_spin_[spins[0]][q_dom]->get_pointer(), Dim<2>{nqno, nqno});
                    TensorView<double, 2> Fv1(F_qno_spin_[spins[1]][q_dom]->get_pointer(), Dim<2>{nqno, nqno});
                    TensorView<double, 2> Fv2(F_qno_spin_[spins[2]][q_dom]->get_pointer(), Dim<2>{nqno, nqno});
                    TensorView<double, 2> Fv3(F_qno_spin_[spins[3]][q_dom]->get_pointer(), Dim<2>{nqno, nqno});
                    cg::einsum("abcd <- ae ; ebcd", 1.0, &R_sq, 1.0, Fv0, T_sq);
                    cg::einsum("abcd <- be ; aecd", 1.0, &R_sq, 1.0, Fv1, T_sq);
                    cg::einsum("abcd <- ce ; abed", 1.0, &R_sq, 1.0, Fv2, T_sq);
                    cg::einsum("abcd <- de ; abce", 1.0, &R_sq, 1.0, Fv3, T_sq);

                    // Diagonal occupied Fock action: - (F_ii + F_jj + F_kk + F_ll) T_sq
                    const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                             (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                             (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                             (*F_lmo_spin[spins[3]])(occ[3], occ[3]);
                    {
                        double* r_ptr = R_sq.data();
                        const double* t_ptr = T_sq.data();
                        const size_t total = static_cast<size_t>(nqno) * nqno * nqno * nqno;
                        for (size_t idx = 0; idx < total; ++idx) r_ptr[idx] -= f_occ_sum * t_ptr[idx];
                    }

                    // Off-diagonal occupied Fock action: - sum_{p, m != i_p} F_{m, i_p}^{s_p} sgn * S^4 T_{nb}
                    // Because stored T4 tensors carry exact antisymmetry within each spin group,
                    // neighbor reads require ONLY a scalar fermionic parity sign (ZERO virtual permutations!).
                    std::unordered_map<int, SharedMatrix> S_nb_cache;
                    for (int p = 0; p < 4; ++p) {
                        const int sp = spins[p];
                        const int ip = occ[p];
                        for (int m = 0; m < nocc_spin[sp]; ++m) {
                            const double f_mip = (*F_lmo_spin[sp])(m, ip);
                            if (m == ip || std::fabs(f_mip) < f_cut) continue;
                            std::array<int, 4> nb_occ = occ;
                            nb_occ[p] = m;
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, qs, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                            if (nb_sq == -1) continue;

                            const int nb_dom = spin_quadruplets_[nb_sq].domain;
                            const int nqno_nb = n_qno_ro_[nb_dom];
                            if (nqno_nb == 0) continue;

                            Tensor<double, 4> T_nb_disk;
                            if (write_quadruples_intermediates_ro_) T_nb_disk = load_ro_quadruples_tensor("T4", nb_sq);
                            const Tensor<double, 4>& T_nb =
                                write_quadruples_intermediates_ro_ ? T_nb_disk : T_sq_ro_[nb_sq];

                            Tensor<double, 4> T_proj;
                            const Tensor<double, 4>* T_src = nullptr;
                            if (nb_dom == q_dom) {
                                // Neighbor shares the EXACT same QNO domain (e.g. different spin orientation)
                                T_src = &T_nb;
                            } else {
                                auto it = S_nb_cache.find(nb_dom);
                                if (it == S_nb_cache.end()) {
                                    auto idx_nb = index_list(ext_paos, lmoquadruplet_to_paos_ro_[nb_dom]);
                                    SharedMatrix S_dom_nb = linalg::doublet(
                                        submatrix_rows(*S_dom_ext, idx_nb), X_qno_ro_[nb_dom], true, false);
                                    it = S_nb_cache.emplace(nb_dom, std::move(S_dom_nb)).first;
                                }
                                T_proj = DLPNOCCSDT_Q::matmul_4d(T_nb, it->second, nqno_nb, nqno);
                                T_src = &T_proj;
                            }

                            const double coeff = sgn * f_mip;
                            double* r_ptr = R_sq.data();
                            const double* nb_ptr = T_src->data();
                            const size_t total = static_cast<size_t>(nqno) * nqno * nqno * nqno;
                            for (size_t idx = 0; idx < total; ++idx) r_ptr[idx] -= coeff * nb_ptr[idx];
                        }
                    }

                    enforce_qno_t4(R_sq, qs, nqno, nsomo);

                    // Diagonal Jacobi update: R = Gamma + (F_vv - F_oo) T = 0  =>  T -= R / (F_vv_diag - F_oo_diag)
                    std::array<std::vector<double>, 4> f_vir_diag;
                    for (int ax = 0; ax < 4; ++ax) {
                        f_vir_diag[ax].resize(nqno);
                        const auto& Fv = *F_qno_spin_[spins[ax]][q_dom];
                        for (int a = 0; a < nqno; ++a) f_vir_diag[ax][a] = Fv(a, a);
                    }
                    double* t_ptr = T_sq.data();
                    const double* r_ptr = R_sq.data();
                    const size_t n1 = static_cast<size_t>(nqno), n2 = n1 * n1, n3 = n2 * n1;
                    for (int a = 0; a < nqno; ++a) {
                        const double da = f_vir_diag[0][a] - f_occ_sum;
                        for (int b = 0; b < nqno; ++b) {
                            const double dab = da + f_vir_diag[1][b];
                            for (int c = 0; c < nqno; ++c) {
                                const double dabc = dab + f_vir_diag[2][c];
                                const size_t base = a * n3 + b * n2 + c * n1;
                                for (int d = 0; d < nqno; ++d) {
                                    const double denom = dabc + f_vir_diag[3][d];
                                    if (std::fabs(denom) > 1.0e-14) t_ptr[base + d] -= r_ptr[base + d] / denom;
                                }
                            }
                        }
                    }
                    enforce_qno_t4(T_sq, qs, nqno, nsomo);

                    if (write_quadruples_intermediates_ro_) save_ro_quadruples_tensor(T_sq, "T4", sq);
                    R_sq_rms[sq] = std::sqrt(linear_algebra::dot(R_sq, R_sq)) / (nqno * nqno);
                }
            }
        }

        e_prev = e_curr;
        e_sq_old = e_sq_ro_;

        timer_on("RO Compute (Q) Energy");
        e_curr = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
            const int q_dom = sorted_quadruplets_ro_[dom_sorted];
            if (write_quadruples_intermediates_ro_) {
                auto energy_ints = load_ro_quadruplet_energy_intermediates(q_dom);
                e_curr += ro_compute_domain_energy(q_dom, energy_ints, F_lmo_pao_spin);
            } else {
                e_curr += ro_compute_domain_energy(q_dom, quadruplet_energy_intermediates_ro_[q_dom], F_lmo_pao_spin);
            }
        }
        timer_off("RO Compute (Q) Energy");

        const double r_curr = *std::max_element(R_sq_rms.begin(), R_sq_rms.end());
        r_converged = std::fabs(r_curr) < options_.get_double("R_CONVERGENCE");
        e_converged = std::fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        std::time_t time_stop = std::time(nullptr);
        outfile->Printf("  @RO-LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8d\n",
                        lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, static_cast<int>(time_stop - time_start));

        ++iteration;
        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum RO-DLPNO-CCSDT(Q) iterations exceeded.");
        }
    }

    e_spin_ro_.fill(0.0);
    for (int sq = 0; sq < n_spin_quads; ++sq) {
        e_spin_ro_[static_cast<int>(spin_quadruplets_[sq].spin)] += e_sq_ro_[sq];
    }

    timer_off("RO LCCSDT(Q) Iterations");
    return e_curr;
}

double RO_DLPNOCCSDT_Q::compute_energy() { return DLPNOCCSD::compute_energy(); }

void RO_DLPNOCCSDT_Q::post_ccsd_correction(DLPNOCCSDPhase phase) {
    RO_DLPNOCCSDT::post_ccsd_correction(phase);
    compute_ro_quadruples_correction_energy();
    if (phase == DLPNOCCSDPhase::FinalBrueckner && brueckner_reference_rank_ == 3) {
        const std::string label = std::string(options_.get_bool("Q0_APPROXIMATION") ? "BCCDT(Q0)" : "BCCDT(Q)") +
                                  (lambda_requested_ ? "_L" : "");
        set_scalar_variable(label + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable(label + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
        set_scalar_variable("DLPNO-" + label + " TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("DLPNO-" + label + " CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
    }
}

double RO_DLPNOCCSDT_Q::compute_ro_quadruples_correction_energy() {
    const char* left = lambda_requested_ ? "_L" : "";
    require_converged_brueckner_reference(4, "RO-CCSDT(Q)");
    timer_on("RO-DLPNO-CCSDT(Q)");

    swap_ro_pair_space();
    ro_q_print_header();

    // Release CCSDT-only DF integral caches no longer needed by standalone perturbative (Q)
    q_io_ro_.clear();
    q_jo_ro_.clear();
    q_ko_ro_.clear();
    q_iv_ro_.clear();
    q_jv_ro_.clear();
    q_kv_ro_.clear();
    q_ov_ro_.clear();
    q_vv_ro_.clear();
    K_ovov_tno_cache_ro_.clear();

    // D. A. Matthews, Ph.D. dissertation, UT Austin (2014), Sec. 3.3, Eqs. (3.61)-(3.66).
    // E_(Q)_L = <0| Lambda2 V + Lambda3 (F_ov + V) |T4(C)>.
    // Restore the physical Lambda3 blocks once. The energy templates already
    // include 1/3! (AAA, BBB) or 1/2! (AAB, BBA) for the virtual permutations.
    // Gamma and the QNO densities continue to use the right amplitudes.
    if (lambda_requested_) {
        for (auto& Z : Z_ia_) Z.clear();
        for (auto& Z : Z_iajb_) Z.clear();
        for (auto& Z : Z_iajbkc_) Z.clear();
    }

    // Refresh Einsums 2.0 T3 clones from converged RO-DLPNO-CCSDT amplitudes
    const int n_triplets = static_cast<int>(ijk_to_i_j_k_ro_.size());
    for (int ts = 0; ts < 4; ++ts) {
        T_iajbkc_clone_spin_[ts].resize(n_triplets);
        if (lambda_requested_) L_iajbkc_q_spin_[ts].resize(n_triplets);
#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
            const int nt = n_tno_ro_[ijk];
            T_iajbkc_clone_spin_[ts][ijk] = Tensor<double, 3>("T3_ro_clone", nt, nt, nt);
            ::memcpy(T_iajbkc_clone_spin_[ts][ijk].data(), T_iajbkc_spin_[ts][ijk]->get_pointer(),
                     static_cast<size_t>(nt) * nt * nt * sizeof(double));
            if (lambda_requested_) {
                auto& L = L_iajbkc_q_spin_[ts][ijk];
                L = Tensor<double, 3>("Lambda_ijk", nt, nt, nt);
                ::memcpy(L.data(), lambda_iajbkc_[ts][ijk]->get_pointer(), L.size() * sizeof(double));
                const auto spin = static_cast<TripleSpinCase>(ts);
                L *= (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 6.0 : 2.0;
            }
        }
        lambda_iajbkc_[ts].clear();
        W_iajbkc_spin_[ts].clear();
        V_iajbkc_spin_[ts].clear();
        T_iajbkc_spin_[ts].clear();
    }
    for (auto& vec : T_n_ijk_spin_) vec.clear();

    const double t_cut_qno_pre = options_.get_double("T_CUT_QNO_PRE");
    const double t_cut_qno = options_.get_double("T_CUT_QNO");

    // Step 1: loose-QNO prescreening and screened-quadruplet correction, Eq. (56)
    outfile->Printf("\n   Starting RO Quadruplet Prescreening...\n");
    outfile->Printf("     T_CUT_QNO set to %6.3e \n", t_cut_qno_pre);
    outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS_PRE"));
    outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS_PRE"));

    ro_quadruples_sparsity(true);
    ro_qno_transform(t_cut_qno_pre);
    const double E_Q0_pre = ro_compute_gamma_ijkl(false);
    outfile->Printf("    (Initial) RO-DLPNO-(Q0)%s Correlation Energy: %16.12f\n\n", left, E_Q0_pre);

    // Step 2: semicanonical (Q0) energy for surviving shared domains, Eq. (57)
    outfile->Printf("\n   Continuing RO computation with surviving quadruplet domains...\n");
    outfile->Printf("     Eliminated all domains with energy less than %6.3e Eh...\n\n",
                    options_.get_double("T_CUT_QUADS_WEAK"));
    ro_quadruples_sparsity(false);
    outfile->Printf("    * Energy Contribution From Screened Quadruplets: %.12f \n\n", de_lccsdt_q_screened_ro_);

    outfile->Printf("     T_CUT_QNO (re)set to %6.3e \n", t_cut_qno);
    outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
    outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS"));

    ro_qno_transform(t_cut_qno);
    const double E_Q0 = ro_compute_gamma_ijkl(false);
    const std::array<double, 5> e_spin_q0 = e_spin_ro_;
    e_lccsdt_q_ro_ = E_Q0;
    E_Q_ro_ = E_Q0;

    outfile->Printf("    (Total) RO-DLPNO-(Q0)%s Correlation Energy:   %16.12f\n", left, E_Q0 + de_lccsdt_q_screened_ro_);
    outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_ro_);

    const double lower_rank_corr = scalar_variable("CCSDT CORRELATION ENERGY");
    double e_ccsdt_q_corr = E_Q0 + de_lccsdt_q_screened_ro_ + lower_rank_corr;
    double e_ccsdt_q_total = reference_energy_ + e_ccsdt_q_corr;
    outfile->Printf("\n\n  @Total RO-DLPNO-CCSDT(Q0)%s Energy: %16.12f\n", left, e_ccsdt_q_total);

    std::array<double, 5> e_spin_final = e_spin_q0;
    const bool q0_only = options_.get_bool("Q0_APPROXIMATION");
    if (!q0_only) {
        // Step 3: iterative non-semicanonical open-shell (Q), Algorithm 5 and Eq. (62)
        outfile->Printf("\n\n  ==> Computing Full Iterative RO-(Q) <==\n\n");
        outfile->Printf("     T_CUT_QNO set to %6.3e for strong quadruplet domains \n",
                        options_.get_double("T_CUT_QNO_STRONG"));
        outfile->Printf("     T_CUT_QNO set to %6.3e for weak quadruplet domains   \n\n",
                        options_.get_double("T_CUT_QNO_WEAK"));

        ro_sort_quadruplets();
        ro_qno_transform(t_cut_qno, true);
        ro_q_estimate_memory();

        if (write_quadruples_intermediates_ro_) {
            psio_->open(PSIF_DLPNO_QUADS, PSIO_OPEN_NEW);
        }

        const double E_Q0_iter_domains = ro_compute_gamma_ijkl(true);
        const std::array<double, 5> e_spin_q0_iter = e_spin_ro_;
        const double E_Q = ro_lccsdt_q_iterations();
        const double dE_Q = E_Q - E_Q0_iter_domains;
        E_Q_ro_ = E_Q;
        e_lccsdt_q_ro_ = E_Q0 + dE_Q;
        for (int qs = 0; qs < 5; ++qs) {
            e_spin_final[qs] = e_spin_q0[qs] + (e_spin_ro_[qs] - e_spin_q0_iter[qs]);
        }

        if (write_quadruples_intermediates_ro_) {
            psio_->close(PSIF_DLPNO_QUADS, 0);
        }

        gamma_sq_ro_.clear();
        T_sq_ro_.clear();
        quadruplet_energy_intermediates_ro_.clear();

        outfile->Printf("\n");
        outfile->Printf("    RO-DLPNO-(Q0)%s energy at looser tolerance:   %16.12f\n", left, E_Q0_iter_domains);
        outfile->Printf("    RO-DLPNO-(Q)%s  energy at looser tolerance:   %16.12f\n", left, E_Q);
        outfile->Printf("    * Net Iterative RO-(Q) contribution:        %16.12f\n\n", dE_Q);
        outfile->Printf("    (Total) RO-DLPNO-(Q)%s Correlation Energy:    %16.12f\n", left,
                        E_Q0 + dE_Q + de_lccsdt_q_screened_ro_);
        outfile->Printf("    * RO-DLPNO-(Q0) Contribution:               %16.12f\n", E_Q0);
        outfile->Printf("    * RO-DLPNO-(Q) Iterative Contribution:      %16.12f\n", dE_Q);
        outfile->Printf("    * Screened Quadruplets Contribution:        %16.12f\n", de_lccsdt_q_screened_ro_);

        e_ccsdt_q_corr = E_Q0 + dE_Q + de_lccsdt_q_screened_ro_ + lower_rank_corr;
        e_ccsdt_q_total = reference_energy_ + e_ccsdt_q_corr;
        outfile->Printf("\n\n  @Total RO-DLPNO-CCSDT(Q)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
    }
    outfile->Printf("  RO-DLPNO-CCSDT(Q)%s computation complete.\n\n", left);

    for (int qs = 0; qs < 5; ++qs) {
        e_spin_ro_[qs] = e_spin_final[qs] + de_lccsdt_q_screened_spin_ro_[qs];
    }

    std::string quadruples_correction_label = q0_only ? "(Q0)" : "(Q)";
    if (lambda_requested_) quadruples_correction_label += "_L";
    const std::string quadruples_energy_label = "CCSDT" + quadruples_correction_label;

    set_scalar_variable(quadruples_energy_label + " CORRELATION ENERGY", e_ccsdt_q_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdt_q_corr);
    set_scalar_variable(quadruples_energy_label + " TOTAL ENERGY", e_ccsdt_q_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdt_q_total);
    set_scalar_variable(quadruples_correction_label + " CORRECTION ENERGY",
                        e_ccsdt_q_total - variables_["CCSDT TOTAL ENERGY"]);
    for (const QuadrupleSpinCase qs : kQuadSpins) {
        set_scalar_variable(std::string(quad_spin_label(qs)) + " " + quadruples_correction_label + " CORRECTION ENERGY",
                            e_spin_ro_[static_cast<int>(qs)]);
    }

    release_df_integrals();
    swap_ro_pair_space();
    ro_q_print_results();

    timer_off("RO-DLPNO-CCSDT(Q)");
    return e_ccsdt_q_total;
}

void RO_DLPNOCCSDT_Q::ro_q_print_results() {
    // Perturbative quadruples leave the CCSDT singles unchanged.
    outfile->Printf("\n  ROHF T1 Diagnostic: %8.8f\n", scalar_variable("CC T1 DIAGNOSTIC"));
    const bool q0_only = options_.get_bool("Q0_APPROXIMATION");
    const char* suffix = q0_only ? (lambda_requested_ ? "(Q0)_L" : "(Q0)") : (lambda_requested_ ? "(Q)_L" : "(Q)");
    const double total_corr = scalar_variable("CURRENT CORRELATION ENERGY");
    const double total_energy = scalar_variable("CURRENT ENERGY");
    const double ccsdt_q_minus_ccsdt = total_energy - scalar_variable("CCSDT TOTAL ENERGY");

    outfile->Printf("\n  Total RO-DLPNO-CCSDT%s Correlation Energy: %16.12f \n", suffix, total_corr);
    outfile->Printf("    RO-LCCSDT Correlation Energy:             %16.12f \n", e_lccsdt_ro_);
    outfile->Printf("    RO TNO Truncation Error:                  %16.12f \n", de_tno_ro_);
    outfile->Printf("    RO-DLPNO-%s Contribution:                  %16.12f \n", suffix, e_lccsdt_q_ro_);
    outfile->Printf("    Screened Quadruplets Contribution:        %16.12f \n", de_lccsdt_q_screened_ro_);
    for (const auto spin : kQuadSpins)
        outfile->Printf("      %s %-4s Contribution:                  %16.12f \n", quad_spin_label(spin), suffix,
                        e_spin_ro_[static_cast<int>(spin)]);
    outfile->Printf("    Screened Triplets Contribution:           %16.12f \n", de_lccsd_t_screened_ro_);
    outfile->Printf("    Weak Pair Contribution:                   %16.12f \n", de_weak_);
    outfile->Printf("    Eliminated Pair MP2 Correction:           %16.12f \n", de_lmp2_eliminated_);
    outfile->Printf("    Dipole Pair Correction:                   %16.12f \n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:                %16.12f \n", de_pno_total_);
    outfile->Printf("    RO-CCSDT%s - RO-CCSDT Energy:            %16.12f \n", suffix, ccsdt_q_minus_ccsdt);
    outfile->Printf("\n\n  @Total RO-DLPNO-CCSDT%s Energy: %16.12f \n\n", suffix, total_energy);
}

}  // namespace dlpno
}  // namespace psi
