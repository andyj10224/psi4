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

#include "psi4/libdiis/diismanager.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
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

/// Emit a 4-index virtual basis projection out(i,j,k,l) = sum_{a,b,c,d} X(i,a) X(j,b) X(k,c) X(l,d) A(a,b,c,d)
/// directly into an active cg::Graph, writing the final contraction into `out` (beta=0).
template <typename Mat2D>
void emit_ro_project_4d_into(cg::Graph& graph, const Tensor<double, 4>& A,
                             const Mat2D& X_view, int dim_old, int dim_new,
                             Tensor<double, 4>& out, const std::string& tag) {
    auto& t1 = graph.scratch<double, 4>(tag + "_p1", dim_new, dim_old, dim_old, dim_old);
    auto& t2 = graph.scratch<double, 4>(tag + "_p2", dim_new, dim_new, dim_old, dim_old);
    auto& t3 = graph.scratch<double, 4>(tag + "_p3", dim_new, dim_new, dim_new, dim_old);
    cg::einsum("ibcd <- ia ; abcd", 0.0, &t1, 1.0, X_view, A);
    cg::einsum("ijcd <- jb ; ibcd", 0.0, &t2, 1.0, X_view, t1);
    cg::einsum("ijkd <- kc ; ijcd", 0.0, &t3, 1.0, X_view, t2);
    cg::einsum("ijkl <- ld ; ijkd", 0.0, &out, 1.0, X_view, t3);
}

/// Emit a 4-index virtual basis projection into graph-managed scratch.
template <typename Mat2D>
Tensor<double, 4>& emit_ro_project_4d(cg::Graph& graph, const Tensor<double, 4>& A,
                                      const Mat2D& X_view, int dim_old, int dim_new,
                                      const std::string& tag) {
    auto& out = graph.scratch<double, 4>(tag + "_p4", dim_new, dim_new, dim_new, dim_new);
    emit_ro_project_4d_into(graph, A, X_view, dim_old, dim_new, out, tag);
    return out;
}

/// Emit a transposed 4-index virtual basis projection out(i,j,k,l) = sum_{a,b,c,d} X(a,i) X(b,j) X(c,k) X(d,l) A(a,b,c,d)
/// directly into `out`, avoiding explicit matrix transpose allocation.
template <typename Mat2D>
void emit_ro_project_4d_transpose_into(cg::Graph& graph, const Tensor<double, 4>& A,
                                       const Mat2D& X_view, int dim_old, int dim_new,
                                       Tensor<double, 4>& out, const std::string& tag) {
    auto& t1 = graph.scratch<double, 4>(tag + "_pt1", dim_new, dim_old, dim_old, dim_old);
    auto& t2 = graph.scratch<double, 4>(tag + "_pt2", dim_new, dim_new, dim_old, dim_old);
    auto& t3 = graph.scratch<double, 4>(tag + "_pt3", dim_new, dim_new, dim_new, dim_old);
    cg::einsum("ibcd <- ai ; abcd", 0.0, &t1, 1.0, X_view, A);
    cg::einsum("ijcd <- bj ; ibcd", 0.0, &t2, 1.0, X_view, t1);
    cg::einsum("ijkd <- ck ; ijcd", 0.0, &t3, 1.0, X_view, t2);
    cg::einsum("ijkl <- dl ; ijkd", 0.0, &out, 1.0, X_view, t3);
}

/// Emit factored exact S4 virtual antisymmetrizer A_{abcd} (Template 1: AAAA / BBBB) into an active cg::Graph.
/// Uses 7 Einsums 2.0 permute calls instead of 24:
///   Y = (1 - P_ab) G; Z = (1 - P_cd) Y;
///   A(G) = scale * (1 - P_bc + P_bc P_cd + P_ab P_bc - P_ab P_bc P_cd + P_ac P_bd) Z.
void emit_antisymmetrize_t4_same(cg::Graph& graph, Tensor<double, 4>& G, double scale = 1.0) {
    const int n = G.dim(0);
    auto& Y = graph.scratch<double, 4>("Y_as4", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    auto& Z = graph.scratch<double, 4>("Z_as4", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Z,  1.0, Y);
    cg::permute("abcd <- abdc", 1.0, &Z, -1.0, Y);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Z);
    cg::permute("abcd <- acbd", 1.0, &G, -scale, Z);
    cg::permute("abcd <- adbc", 1.0, &G,  scale, Z);
    cg::permute("abcd <- bcad", 1.0, &G,  scale, Z);
    cg::permute("abcd <- bdac", 1.0, &G, -scale, Z);
    cg::permute("abcd <- cdab", 1.0, &G,  scale, Z);
}

/// Emit factored exact S3 virtual antisymmetrizer A_{abc} with d fixed (Template 2: AAAB / BBBA) into an active cg::Graph.
void emit_antisymmetrize_t4_31(cg::Graph& graph, Tensor<double, 4>& G, double scale = 1.0) {
    const int n = G.dim(0);
    auto& Y = graph.scratch<double, 4>("Y_as3", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Y);
    cg::permute("abcd <- acbd", 1.0, &G, -scale, Y);
    cg::permute("abcd <- bcad", 1.0, &G,  scale, Y);
}

/// Emit factored exact S2 x S2 virtual antisymmetrizer A_{ab} A_{cd} (Template 3: AABB) into an active cg::Graph.
void emit_antisymmetrize_t4_22(cg::Graph& graph, Tensor<double, 4>& G, double scale = 1.0) {
    const int n = G.dim(0);
    auto& Y = graph.scratch<double, 4>("Y_as22", n, n, n, n);
    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Y);
    cg::permute("abcd <- abdc", 1.0, &G, -scale, Y);
}

/// Factored exact S4 virtual antisymmetrizer A_{abcd} (Template 1: AAAA / BBBB).
void antisymmetrize_t4_same(Tensor<double, 4>& G, double scale = 1.0) {
    cg::Graph graph("ro_quads_antisymmetrize_same");
    {
        cg::CaptureGuard guard(graph);
        emit_antisymmetrize_t4_same(graph, G, scale);
    }
    run_dlpno_graph(graph);
}

/// Factored exact S3 virtual antisymmetrizer A_{abc} with d fixed (Template 2: AAAB / BBBA).
void antisymmetrize_t4_31(Tensor<double, 4>& G, double scale = 1.0) {
    cg::Graph graph("ro_quads_antisymmetrize_31");
    {
        cg::CaptureGuard guard(graph);
        emit_antisymmetrize_t4_31(graph, G, scale);
    }
    run_dlpno_graph(graph);
}

/// Factored exact S2 x S2 virtual antisymmetrizer A_{ab} A_{cd} (Template 3: AABB).
void antisymmetrize_t4_22(Tensor<double, 4>& G, double scale = 1.0) {
    cg::Graph graph("ro_quads_antisymmetrize_22");
    {
        cg::CaptureGuard guard(graph);
        emit_antisymmetrize_t4_22(graph, G, scale);
    }
    run_dlpno_graph(graph);
}

/// Virtual coset antisymmetrizer accumulators on rank-4 QNO tensors via Einsums 2.0.
void add_P_v_ab(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bacd", 1.0, &dst, -scale, src);
}

void add_P_v_cd(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- abdc", 1.0, &dst, -scale, src);
}

void add_P_v_ab_cd(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bacd", 1.0, &dst, -scale, src);
    cg::permute("abcd <- abdc", 1.0, &dst, -scale, src);
    cg::permute("abcd <- badc", 1.0, &dst,  scale, src);
}

/// P(a/bc) = 1 - (ab) - (ac) where (b, c) are already antisymmetric.
void add_P_v_a_bc(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bacd", 1.0, &dst, -scale, src);
    cg::permute("abcd <- cbad", 1.0, &dst, -scale, src);
}

/// P(c/ab) = 1 - (ca) - (cb) where (a, b) are already antisymmetric.
void add_P_v_c_ab(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- cbad", 1.0, &dst, -scale, src);
    cg::permute("abcd <- acbd", 1.0, &dst, -scale, src);
}

/// P(a/bcd) = 1 - (ab) - (ac) - (ad) where (b, c, d) are already antisymmetric.
void add_P_v_a_bcd(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bacd", 1.0, &dst, -scale, src);
    cg::permute("abcd <- cbad", 1.0, &dst, -scale, src);
    cg::permute("abcd <- dbca", 1.0, &dst, -scale, src);
}

/// P(d/abc) = 1 - (da) - (db) - (dc) where (a, b, c) are already antisymmetric.
void add_P_v_d_abc(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- dbca", 1.0, &dst, -scale, src);
    cg::permute("abcd <- adcb", 1.0, &dst, -scale, src);
    cg::permute("abcd <- abdc", 1.0, &dst, -scale, src);
}

/// P(ab/cd) (6-term coset sum) where (a, b) and (c, d) are already antisymmetric.
void add_P_v_ab_cd_6(Tensor<double, 4>& dst, const Tensor<double, 4>& src, double scale = 1.0) {
    cg::permute("abcd <- abcd", 1.0, &dst,  scale, src);
    cg::permute("abcd <- acbd", 1.0, &dst, -scale, src);
    cg::permute("abcd <- adbc", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bcad", 1.0, &dst,  scale, src);
    cg::permute("abcd <- bdac", 1.0, &dst, -scale, src);
    cg::permute("abcd <- cdab", 1.0, &dst,  scale, src);
}

/// Exact virtual antisymmetrization of a stored rank-4 spin-quadruplet tensor after DIIS.
void antisymmetrize_ro_t4_tensor(Tensor<double, 4>& T, QuadrupleSpinCase qs) {
    if (qs == QuadrupleSpinCase::AAAA || qs == QuadrupleSpinCase::BBBB) {
        antisymmetrize_t4_same(T, 1.0 / 24.0);
    } else if (qs == QuadrupleSpinCase::AAAB || qs == QuadrupleSpinCase::BBBA) {
        antisymmetrize_t4_31(T, 1.0 / 6.0);
    } else {
        antisymmetrize_t4_22(T, 0.25);
    }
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
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");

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

    const bool full_quadruples_follow = (algorithm_ == DLPNOMethod::CCSDTQ);
    const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
    const double strong_cutoff = full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_STRONG");
    const double weak_cutoff = full_quadruples_follow ? t_cut_qno_full : options_.get_double("T_CUT_QNO_WEAK");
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

    X_qno_ro_.clear();
    X_qno_ro_.resize(n_domains);
    n_qno_ro_.assign(n_domains, 0);
    for (auto& fock : F_qno_spin_) {
        fock.clear();
        fock.resize(n_domains);
    }

    if (n_domains == 0) {
        sorted_quadruplets_ro_.clear();
        outfile->Printf("\n    No surviving RO quadruplet domains; no QNO transformation is required.\n\n");
        timer_off("RO QNO transform");
        return;
    }

    // Spin-averaged pair densities D_ij (exact match to RO_DLPNOCCSD::tno_pair_density, which
    // reduces identically to the closed-shell pair density when alpha and beta amplitudes coincide).
    std::vector<Tensor<double, 2>> D_ij_list(n_lmo_pairs);
    prime_tensor_liveness_tokens(T_iajb_spin_);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        D_ij_list[ij] = tno_pair_density(ij);
    }
    prime_tensor_liveness_tokens(D_ij_list);
    prime_tensor_liveness_tokens(X_pno_);

    // Spin-averaged PAO Fock matrix for canonicalizing the shared external QNOs (matching RO_DLPNOCCSD_T).
    Tensor<double, 2> F_pao_avg(F_pao_a_);
    linear_algebra::axpy(1.0, F_pao_b_, &F_pao_avg);
    linear_algebra::scale(0.5, &F_pao_avg);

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
        Tensor<double, 2> X_qno_ext;

        if (npao_ext > 0) {
            std::vector<int> paos_ext(paos_dom.begin(), paos_dom.begin() + npao_ext);
            auto S_pao_ext = subtensor_rows_and_cols(S_pao_, paos_ext, paos_ext);
            auto F_pao_ext = subtensor_rows_and_cols(F_pao_avg, paos_ext, paos_ext);

            Tensor<double, 2> X_pao_ext;
            Tensor<double, 1> e_pao_ext;
            std::tie(X_pao_ext, e_pao_ext) = orthocanonicalizer_tensor(S_pao_ext, F_pao_ext);
            F_pao_ext = tensor_project(X_pao_ext, F_pao_ext, true, "F_pao_ext");

            const int nvir_ext = static_cast<int>(F_pao_ext.dim(0));
            if (nvir_ext > 0) {
                // Six-pair spin-averaged quadruplet density D_ijkl = (1/6) sum_{p<q} S_pq^T D_pq S_pq,
                // open-shell analogue of closed-shell Eq. (41). Because S_pao_ is block-diagonal
                // between external PAOs and SOMOs, subtensor_rows_and_cols(..., paos_ext) projects
                // cleanly into the external virtual span.
                std::array<Tensor<double, 2>, 6> S_pq_pao_list;
                for (int p = 0; p < 6; ++p) {
                    S_pq_pao_list[p] = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pair_ids[p]], paos_ext);
                }
                Tensor<double, 2> D_ijkl("D_ijkl", nvir_ext, nvir_ext);
                {
                    cg::Graph dens_graph("ro_ccsdt_q_six_pair_density");
                    {
                        cg::CaptureGuard guard(dens_graph);
                        for (int p = 0; p < 6; ++p) {
                            const int pq = pair_ids[p];
                            const size_t np = static_cast<size_t>(n_pno_[pq]);
                            const std::string tag = std::to_string(p);
                            auto& S_mid = dens_graph.scratch<double, 2>("Sm_" + tag, np, static_cast<size_t>(npao_ext));
                            auto& S_pq = dens_graph.scratch<double, 2>("S_" + tag, np, static_cast<size_t>(nvir_ext));
                            auto& SD = dens_graph.scratch<double, 2>("SD_" + tag, static_cast<size_t>(nvir_ext), np);
                            cg::einsum("pv <- up ; uv", &S_mid, X_pno_[pq], S_pq_pao_list[p]);
                            cg::einsum("pa <- pv ; va", &S_pq, S_mid, X_pao_ext);
                            cg::einsum("aq <- pa ; pq", &SD, S_pq, D_ij_list[pq]);
                            cg::einsum("ab <- aq ; qb", p == 0 ? 0.0 : 1.0, &D_ijkl, 1.0 / 6.0, SD, S_pq);
                        }
                    }
                    run_dlpno_graph(dens_graph);
                }

                Tensor<double, 1> qno_occ;
                Tensor<double, 2> U_qno = tensor_syev_descending(D_ijkl, qno_occ);

                double occ_total = 0.0;
                for (int a = 0; a < nvir_ext; ++a) occ_total += std::max(0.0, qno_occ(a));

                double qno_cutoff = use_tuple_cutoffs ? qno_cutoff_ro_[q_dom] : t_cut_qno;
                if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

                const int minimum_ext = std::min(nvir_ext, min_qnos_ext);
                nqno_ext = minimum_ext;
                while (nqno_ext < nvir_ext && qno_occ(nqno_ext) >= qno_cutoff) ++nqno_ext;

                double occ_curr = 0.0;
                for (int a = 0; a < nqno_ext; ++a) occ_curr += std::max(0.0, qno_occ(a));

                U_qno = tensor_subcols(U_qno, static_cast<size_t>(nqno_ext), "U_qno");

                Tensor<double, 2> qno_canon;
                Tensor<double, 1> e_qno_ext;
                std::tie(qno_canon, e_qno_ext) = canonicalizer_tensor(U_qno, F_pao_ext);
                X_qno_ext = tensor_gemm<false, false>(X_pao_ext, tensor_gemm<false, false>(U_qno, qno_canon), "X_qno_ext");

                occ_qno[q_dom] = std::max(0.0, qno_occ(nqno_ext - 1));
                trace_qno[q_dom] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;
            }
        }

        // Assemble ONE shared SOMO-augmented QNO basis X_qno_ro_[q_dom] (npao x (nqno_ext + nsomo)),
        // preserving trailing SOMO columns with unit weights (identical to RO_DLPNOCCSD_T::ro_tno_transform).
        const int nqno = nqno_ext + nsomo;
        if (nqno == 0) continue;

        Tensor<double, 2> X_qno_dom("X_qno_ro", npao, nqno);
        X_qno_dom.zero();
        for (int u = 0; u < npao_ext; ++u) {
            for (int a = 0; a < nqno_ext; ++a) {
                X_qno_dom(u, a) = X_qno_ext(u, a);
            }
        }
        for (int s_idx = 0; s_idx < nsomo; ++s_idx) {
            X_qno_dom(npao_ext + s_idx, nqno_ext + s_idx) = 1.0;
        }

        // Form full spin-dependent virtual Fock matrices F_qno_spin_[alpha/beta] in the shared QNO basis.
        for (const SpinCase sigma : kSpins) {
            const int s = static_cast<int>(sigma);
            const Tensor<double, 2>& F_pao_m = (s == 0) ? F_pao_a_ : F_pao_b_;
            auto F_pao_dom = subtensor_rows_and_cols(F_pao_m, paos_dom, paos_dom);
            F_qno_spin_[s][q_dom] = tensor_project(X_qno_dom, F_pao_dom, true, "F_qno_spin");
            tensor_spin_enforcer_vv(F_qno_spin_[s][q_dom], sigma);
        }
        X_qno_ro_[q_dom] = std::move(X_qno_dom);
        n_qno_ro_[q_dom] = nqno;
    }

    int qno_total = 0, qno_min = static_cast<int>(C_pao_.dim(1)), qno_max = 0;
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

// Helper: dot a (nqno x nqno) reduced tensor with K_iajb(posA, posB) honoring upper-triangle storage.
static double dot_upper_k_iajb(const std::array<Tensor<double, 2>, 10>& K_iajb, const Tensor<double, 2>& M,
                               int posA, int posB) {
    const int p_lo = std::min(posA, posB);
    const int p_hi = std::max(posA, posB);
    const int pair_idx = p_lo * 4 - (p_lo * (p_lo + 1)) / 2 + p_hi;
    const Tensor<double, 2>& K = K_iajb[pair_idx];
    if (posA <= posB) return linear_algebra::dot(M, K);
    const int nqno = static_cast<int>(M.dim(0));
    Tensor<double, 2> Mt("Mt", nqno, nqno);
    cg::permute("ab <- ba", &Mt, M);
    return linear_algebra::dot(Mt, K);
}

// Helper: fetch T2_qno[s1][s2](posA, posB) from stored AA(0), AB(1), BB(2), using BA(a,b) = AB(b,a)^T.
static Tensor<double, 2> fetch_spin_t2_qno(const std::array<std::array<Tensor<double, 2>, 16>, 3>& T2_qno,
                                           int s1, int s2, int posA, int posB) {
    if (s1 == 0 && s2 == 0) return T2_qno[0][posA * 4 + posB];
    if (s1 == 0 && s2 == 1) return T2_qno[1][posA * 4 + posB];
    if (s1 == 1 && s2 == 1) return T2_qno[2][posA * 4 + posB];
    const int nqno = static_cast<int>(T2_qno[1][posB * 4 + posA].dim(0));
    Tensor<double, 2> T_ba("T2_ba", nqno, nqno);
    cg::permute("ab <- ba", &T_ba, T2_qno[1][posB * 4 + posA]);
    return T_ba;
}

// Helper: zero alpha-SOMO virtual and beta-SOMO occupied entries on g_mef(m, e, f) for spins (sm, sn).
static Tensor<double, 3> mask_pno_g_mef(const Tensor<double, 3>& g_raw, const std::vector<int>& lmos_ij,
                                        int nbocc, int nsomo, int sm, int sn) {
    Tensor<double, 3> g = g_raw;
    if (nsomo == 0) return g;
    const int nlmo_ij = static_cast<int>(lmos_ij.size());
    const int npno_ij = static_cast<int>(g_raw.dim(1));
    const int npno_ext = npno_ij - nsomo;
    for (int m_loc = 0; m_loc < nlmo_ij; ++m_loc) {
        const int m = lmos_ij[m_loc];
        if (sm == 1 && m >= nbocc) {
            std::memset(&g(m_loc, 0, 0), 0, static_cast<size_t>(npno_ij) * npno_ij * sizeof(double));
            continue;
        }
        for (int e = 0; e < npno_ij; ++e) {
            if (sm == 0 && e >= npno_ext) {
                std::memset(&g(m_loc, e, 0), 0, static_cast<size_t>(npno_ij) * sizeof(double));
            } else if (sn == 0) {
                std::memset(&g(m_loc, e, npno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
            }
        }
    }
    return g;
}

// Apply antisymmetric triples virtual permutation P(a/bc) = 1 - P_ab - P_ac.
static void add_perm_a_bc(Tensor<double, 3>& dst, const Tensor<double, 3>& src, double scale) {
    cg::permute("abc <- abc", 1.0, &dst,  scale, src);
    cg::permute("abc <- bac", 1.0, &dst, -scale, src);
    cg::permute("abc <- cba", 1.0, &dst, -scale, src);
}

// Apply antisymmetric pair permutation P(ab) = 1 - P_ab on a triples cube.
static void add_perm_ab(Tensor<double, 3>& dst, const Tensor<double, 3>& src, double scale) {
    cg::permute("abc <- abc", 1.0, &dst,  scale, src);
    cg::permute("abc <- bac", 1.0, &dst, -scale, src);
}

double RO_DLPNOCCSDT_Q::ro_compute_domain_energy(
    int q_dom, const ROQuadrupletEnergyIntermediates& intermediates,
    const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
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
    std::array<Tensor<double, 2>, 2> F_ov_dom;
    const std::vector<int> dom_occ_vec = {dp, dq, dr, ds_occ};
    for (int s = 0; s < 2; ++s) {
        F_ov_dom[s] = tensor_gemm<false, false>(
            subtensor_rows_and_cols(F_lmo_pao_spin[s], dom_occ_vec, paos_dom), X_qno_ro_[q_dom], "F_ov_dom");
        if (s == 0 && nsomo > 0) {
            for (int pos = 0; pos < 4; ++pos) {
                std::memset(&F_ov_dom[s](pos, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
            }
        }
        if (s == 1) {
            for (int pos = 0; pos < 4; ++pos) {
                if (dom_occ[pos] >= nbocc) {
                    std::memset(&F_ov_dom[s](pos, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                }
            }
        }
    }

    // Lazy cache of PAO->QNO/TNO overlaps S_qno_tno[t_idx] and projected T3 slices within q_dom.
    std::unordered_map<int, Tensor<double, 2>> S_tno_cache;
    auto get_S_tno = [&](int t_idx) -> const Tensor<double, 2>& {
        auto it = S_tno_cache.find(t_idx);
        if (it != S_tno_cache.end()) return it->second;
        auto S = tensor_overlap(
            X_qno_ro_[q_dom],
            subtensor_rows_and_cols(S_pao_, paos_dom, lmotriplet_to_paos_ro_[t_idx]),
            X_tno_ro_[t_idx]);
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
            constexpr std::array<std::array<int, 4>, 4> choices4 = {
                std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 0, 2, 3},
                std::array<int, 4>{2, 0, 1, 3}, std::array<int, 4>{3, 0, 1, 2}};
            // sgn(p1, p2, p3, p0) = -sgn(p0, p1, p2, p3)
            constexpr std::array<double, 4> choices4_sgn_end = {-1.0, +1.0, -1.0, +1.0};

            // Pre-populate T3 caches, T2 inputs, and F_ov views before graph capture
            std::array<Tensor<double, 2>, 6> t2_p6, q5_outs, q6o_outs, kdiff_outs;
            std::array<const Tensor<double, 4>*, 6> t3_banks_p6;
            for (int p = 0; p < 6; ++p) {
                const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                t2_p6[p] = fetch_spin_t2_qno(intermediates.T2_qno, s, s, p2, p3);
                t3_banks_p6[p] = &get_t3_bank(spin_sss, 0, p0, p1);
                q5_outs[p] = Tensor<double, 2>("q5_red", nqno, nqno);
                q6o_outs[p] = Tensor<double, 2>("q6o_red", nqno, nlmo);
                kdiff_outs[p] = Tensor<double, 2>("K_diff", nqno, nlmo);
            }
            std::array<const Tensor<double, 3>*, 4> t3_cubes_c4;
            std::array<Tensor<double, 3>, 4> q6v_outs, fov_outs;
            std::vector<TensorView<double, 1>> f_p0_views;
            f_p0_views.reserve(4);
            for (int c = 0; c < 4; ++c) {
                const int p0 = pos[choices4[c][0]], p1 = pos[choices4[c][1]];
                const int p2 = pos[choices4[c][2]], p3 = pos[choices4[c][3]];
                t3_cubes_c4[c] = &get_t3_cube(spin_sss, p1, p2, p3);
                q6v_outs[c] = Tensor<double, 3>("q6v_red", nqno, nqno, nqno);
                fov_outs[c] = Tensor<double, 3>("fov_red", nqno, nqno, nqno);
                f_p0_views.push_back(F_ov_dom[s](p0, All));
            }

            {
                cg::Graph en_graph("ro_ccsdt_q_domain_energy_same");
                {
                    cg::CaptureGuard guard(en_graph);
                    for (int p = 0; p < 6; ++p) {
                        const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                        // E_[Q]: +(1/2) sum_6 sgn * (p0 a | p1 b) T2_ss(p2,p3, c,d) T4(a,b,c,d)
                        cg::einsum("ab <- abcd ; cd", &q5_outs[p], T4, t2_p6[p]);
                        // E_Q6o: -(1/6) sum_6 sgn * [(p3 d | p2 m) - (p2 d | p3 m)] T3_sss(p0,p1,m, a,b,c) T4(a,b,c,d)
                        // Note T3_sss(p0,p1,m) == T3_sss(m,p0,p1) (even cyclic shift)!
                        cg::einsum("dm <- mabc ; abcd", &q6o_outs[p], *t3_banks_p6[p], T4);
                        cg::permute("dm <- dm", 0.0, &kdiff_outs[p],  1.0, intermediates.K_iajm[p3 * 4 + p2]);
                        cg::permute("dm <- dm", 1.0, &kdiff_outs[p], -1.0, intermediates.K_iajm[p2 * 4 + p3]);
                    }
                    for (int c = 0; c < 4; ++c) {
                        // E_Q6v: -(1/2) sum_4 sgn_end * (p0 c | d e) T3_sss(p1,p2,p3, a,b,e) T4(a,b,c,d)
                        cg::einsum("cde <- abe ; abcd", &q6v_outs[c], *t3_cubes_c4[c], T4);
                        // E_Fov: +(1/6) sum_4 sgn_end * T3_sss(p1,p2,p3, a,b,c) F_ov[s](p0, d) T4(a,b,c,d)
                        cg::einsum("abc <- abcd ; d", &fov_outs[c], T4, f_p0_views[c]);
                    }
                }
                run_dlpno_graph(en_graph);
            }

            for (int p = 0; p < 6; ++p) {
                const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                const double sgn = parts6_sgn[p];
                e_q5 += (0.5 * sgn) * dot_upper_k_iajb(intermediates.K_iajb, q5_outs[p], p0, p1);
                e_q6o -= (sgn / 6.0) * linear_algebra::dot(q6o_outs[p], kdiff_outs[p]);
            }
            for (int c = 0; c < 4; ++c) {
                const int p0 = pos[choices4[c][0]];
                const double sgn_end = choices4_sgn_end[c];
                e_q6v -= (0.5 * sgn_end) * linear_algebra::dot(q6v_outs[c], intermediates.K_iabe[p0]);
                e_fov += (sgn_end / 6.0) * linear_algebra::dot(*t3_cubes_c4[c], fov_outs[c]);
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

            // Pre-populate T3 caches, T2 inputs, and F_ov views before graph capture
            std::array<Tensor<double, 2>, 3> t2_sb_c, t2_ss_c, q5a_outs, q5b_outs;
            std::array<Tensor<double, 2>, 3> q6o1_outs, q6o2_outs, q6o3_outs, kdiff_c;
            std::array<Tensor<double, 3>, 3> q6v2_outs, q6v3_outs, fov2_outs;
            std::array<const Tensor<double, 3>*, 3> t3_p12l_c;
            std::array<const Tensor<double, 4>*, 3> t3_b1_c, t3_b2_c, t3_b3_c;
            std::vector<TensorView<double, 1>> f_p0_views;
            f_p0_views.reserve(3);
            for (int c = 0; c < 3; ++c) {
                const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                t2_sb_c[c] = fetch_spin_t2_qno(intermediates.T2_qno, s, sb, p0, pl);
                t2_ss_c[c] = fetch_spin_t2_qno(intermediates.T2_qno, s, s, p1, p2);
                t3_p12l_c[c] = &get_t3_cube(spin_ssb, p1, p2, pl);
                t3_b1_c[c] = &get_t3_bank(spin_sss, 0, p1, p2);
                t3_b2_c[c] = &get_t3_bank(spin_ssb, 0, p0, pl);
                t3_b3_c[c] = &get_t3_bank(spin_ssb, 1, p1, p2);
                q5a_outs[c] = Tensor<double, 2>("q5a_red", nqno, nqno);
                q5b_outs[c] = Tensor<double, 2>("q5b_red", nqno, nqno);
                q6v2_outs[c] = Tensor<double, 3>("q6v2_red", nqno, nqno, nqno);
                q6v3_outs[c] = Tensor<double, 3>("q6v3_red", nqno, nqno, nqno);
                fov2_outs[c] = Tensor<double, 3>("fov2_red", nqno, nqno, nqno);
                q6o1_outs[c] = Tensor<double, 2>("q6o1_red", nqno, nlmo);
                q6o2_outs[c] = Tensor<double, 2>("q6o2_red", nqno, nlmo);
                q6o3_outs[c] = Tensor<double, 2>("q6o3_red", nqno, nlmo);
                kdiff_c[c] = Tensor<double, 2>("K_diff", nqno, nlmo);
                f_p0_views.push_back(F_ov_dom[s](p0, All));
            }
            const auto& T3_ijk = get_t3_cube(spin_sss, pos[0], pos[1], pos[2]);
            Tensor<double, 3> q6v1_out("q6v1_red", nqno, nqno, nqno);
            Tensor<double, 3> fov1_out("fov1_red", nqno, nqno, nqno);
            TensorView<double, 1> f_l = F_ov_dom[sb](pl, All);

            {
                cg::Graph en_graph("ro_ccsdt_q_domain_energy_31");
                {
                    cg::CaptureGuard guard(en_graph);
                    for (int c = 0; c < 3; ++c) {
                        const int p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                        // E_[Q]:
                        //   (a) +sgn * (p1 a | p2 b) T2_sb(p0, l, c, d) T4(a,b,c,d)
                        //   (b) +(1/2)*sgn * (p0 a | l d) T2_ss(p1, p2, b, c) T4(a,b,c,d)
                        cg::einsum("ab <- abcd ; cd", &q5a_outs[c], T4, t2_sb_c[c]);
                        cg::einsum("ad <- abcd ; bc", &q5b_outs[c], T4, t2_ss_c[c]);

                        // E_Q6v parts (2, 3) & E_Fov part (2)
                        cg::einsum("bce <- aed ; abcd", &q6v2_outs[c], *t3_p12l_c[c], T4);
                        cg::einsum("cde <- abe ; abcd", &q6v3_outs[c], *t3_p12l_c[c], T4);
                        cg::einsum("abd <- abcd ; c", &fov2_outs[c], T4, f_p0_views[c]);

                        // E_Q6o parts (1, 2, 3):
                        //   (1) -(1/6)*sgn * (l d | p0 m) T3_sss(p1, p2, m, a,b,c) T4
                        cg::einsum("dm <- mabc ; abcd", &q6o1_outs[c], *t3_b1_c[c], T4);
                        //   (2) -(1/2)*sgn * [(p2 c | p1 m) - (p1 c | p2 m)] T3_ssb(p0, m, l, a,b,d) T4
                        //       Note T3_ssb(p0, m, l) = -T3_ssb(m, p0, l), hence +0.5*sgn with mode-0 bank!
                        cg::einsum("cm <- mabd ; abcd", &q6o2_outs[c], *t3_b2_c[c], T4);
                        cg::permute("cm <- cm", 0.0, &kdiff_c[c],  1.0, intermediates.K_iajm[p2 * 4 + p1]);
                        cg::permute("cm <- cm", 1.0, &kdiff_c[c], -1.0, intermediates.K_iajm[p1 * 4 + p2]);
                        //   (3) -(1/2)*sgn * (p0 c | l m) T3_ssb(p1, p2, m, a,b,d) T4
                        cg::einsum("cm <- mabd ; abcd", &q6o3_outs[c], *t3_b3_c[c], T4);
                    }
                    // E_Q6v part (1) & E_Fov part (1): single (i < j < k) term
                    cg::einsum("dce <- abe ; abcd", &q6v1_out, T3_ijk, T4);
                    cg::einsum("abc <- abcd ; d", &fov1_out, T4, f_l);
                }
                run_dlpno_graph(en_graph);
            }

            for (int c = 0; c < 3; ++c) {
                const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                const double sgn = split3_sgn[c];
                e_q5 += sgn * dot_upper_k_iajb(intermediates.K_iajb, q5a_outs[c], p1, p2);
                e_q5 += (0.5 * sgn) * dot_upper_k_iajb(intermediates.K_iajb, q5b_outs[c], p0, pl);
                e_q6v -= sgn * linear_algebra::dot(q6v2_outs[c], intermediates.K_iabe[p0]);
                e_q6v += (0.5 * sgn) * linear_algebra::dot(q6v3_outs[c], intermediates.K_iabe[p0]);
                e_fov += (0.5 * sgn) * linear_algebra::dot(*t3_p12l_c[c], fov2_outs[c]);
                e_q6o -= (sgn / 6.0) * linear_algebra::dot(q6o1_outs[c], intermediates.K_iajm[pl * 4 + p0]);
                e_q6o += (0.5 * sgn) * linear_algebra::dot(q6o2_outs[c], kdiff_c[c]);
                e_q6o -= (0.5 * sgn) * linear_algebra::dot(q6o3_outs[c], intermediates.K_iajm[p0 * 4 + pl]);
            }
            e_q6v += 0.5 * linear_algebra::dot(q6v1_out, intermediates.K_iabe[pl]);
            e_fov += (1.0 / 6.0) * linear_algebra::dot(T3_ijk, fov1_out);
        } else {
            // === TEMPLATE 3: 2+2 mixed-spin AABB (unique i < j alpha, k < l beta) ===
            const int pi = pos[0], pj = pos[1], pk = pos[2], pl = pos[3];
            const std::array<std::tuple<int, int, double>, 2> ab_pairs = {
                std::make_tuple(pi, pj, +1.0), std::make_tuple(pj, pi, -1.0)};
            const std::array<std::tuple<int, int, double>, 2> cd_pairs = {
                std::make_tuple(pk, pl, +1.0), std::make_tuple(pl, pk, -1.0)};

            // Pre-populate T3 caches, T2 inputs, and F_ov views before graph capture
            Tensor<double, 2> t2_bb = fetch_spin_t2_qno(intermediates.T2_qno, 1, 1, pk, pl);
            Tensor<double, 2> t2_aa = fetch_spin_t2_qno(intermediates.T2_qno, 0, 0, pi, pj);
            Tensor<double, 2> q5_ab("q5_ab", nqno, nqno), q5_cd("q5_cd", nqno, nqno);
            std::array<Tensor<double, 2>, 4> t2_ab_4, q5_ac_4, q6o_b_4, q6o_d_4;
            std::array<const Tensor<double, 4>*, 4> t3_bba_m0_4, t3_aab_m0_4;
            for (int ia = 0; ia < 2; ++ia) {
                const auto [p, q, sp] = ab_pairs[ia];
                for (int ib = 0; ib < 2; ++ib) {
                    const auto [r, s_, sr] = cd_pairs[ib];
                    const int idx4 = ia * 2 + ib;
                    t2_ab_4[idx4] = fetch_spin_t2_qno(intermediates.T2_qno, 0, 1, q, s_);
                    q5_ac_4[idx4] = Tensor<double, 2>("q5_ac", nqno, nqno);
                    t3_bba_m0_4[idx4] = &get_t3_bank(TripleSpinCase::BBA, 0, r, p);
                    t3_aab_m0_4[idx4] = &get_t3_bank(TripleSpinCase::AAB, 0, p, r);
                    q6o_b_4[idx4] = Tensor<double, 2>("q6o_b", nqno, nlmo);
                    q6o_d_4[idx4] = Tensor<double, 2>("q6o_d", nqno, nlmo);
                }
            }
            std::array<const Tensor<double, 3>*, 2> t3_klp_2, t3_ijr_2;
            std::array<Tensor<double, 3>, 2> q6v_a1_2, q6v_a2_2, fov_a_2, q6v_b1_2, q6v_b2_2, fov_b_2;
            std::vector<TensorView<double, 1>> f_q_views, f_s_views;
            f_q_views.reserve(2);
            f_s_views.reserve(2);
            for (int ia = 0; ia < 2; ++ia) {
                const auto [p, q, sp] = ab_pairs[ia];
                t3_klp_2[ia] = &get_t3_cube(TripleSpinCase::BBA, pk, pl, p);
                q6v_a1_2[ia] = Tensor<double, 3>("q6v_a1", nqno, nqno, nqno);
                q6v_a2_2[ia] = Tensor<double, 3>("q6v_a2", nqno, nqno, nqno);
                fov_a_2[ia] = Tensor<double, 3>("fov_a", nqno, nqno, nqno);
                f_q_views.push_back(F_ov_dom[0](q, All));
            }
            for (int ib = 0; ib < 2; ++ib) {
                const auto [r, s_, sr] = cd_pairs[ib];
                t3_ijr_2[ib] = &get_t3_cube(TripleSpinCase::AAB, pi, pj, r);
                q6v_b1_2[ib] = Tensor<double, 3>("q6v_b1", nqno, nqno, nqno);
                q6v_b2_2[ib] = Tensor<double, 3>("q6v_b2", nqno, nqno, nqno);
                fov_b_2[ib] = Tensor<double, 3>("fov_b", nqno, nqno, nqno);
                f_s_views.push_back(F_ov_dom[1](s_, All));
            }
            const auto& t3_bba_kl = get_t3_bank(TripleSpinCase::BBA, 1, pk, pl);
            const auto& t3_aab_ij = get_t3_bank(TripleSpinCase::AAB, 1, pi, pj);
            Tensor<double, 2> q6o_ss_a("q6o_ssa", nqno, nlmo), kdiff_a("K_diff_a", nqno, nlmo);
            Tensor<double, 2> q6o_ss_b("q6o_ssb", nqno, nlmo), kdiff_b("K_diff_b", nqno, nlmo);

            {
                cg::Graph en_graph("ro_ccsdt_q_domain_energy_22");
                {
                    cg::CaptureGuard guard(en_graph);
                    // E_[Q]:
                    cg::einsum("ab <- abcd ; cd", &q5_ab, T4, t2_bb);
                    cg::einsum("cd <- abcd ; ab", &q5_cd, T4, t2_aa);
                    for (int idx4 = 0; idx4 < 4; ++idx4) {
                        cg::einsum("ac <- abcd ; bd", &q5_ac_4[idx4], T4, t2_ab_4[idx4]);
                    }
                    // E_Q6v & E_Fov (alpha-hole channel with T3_bba, beta-hole channel with T3_aab):
                    for (int ia = 0; ia < 2; ++ia) {
                        cg::einsum("abe <- cde ; abcd", &q6v_a1_2[ia], *t3_klp_2[ia], T4);
                        cg::einsum("ade <- ceb ; abcd", &q6v_a2_2[ia], *t3_klp_2[ia], T4);
                        cg::einsum("cda <- abcd ; b", &fov_a_2[ia], T4, f_q_views[ia]);
                    }
                    for (int ib = 0; ib < 2; ++ib) {
                        cg::einsum("cde <- abe ; abcd", &q6v_b1_2[ib], *t3_ijr_2[ib], T4);
                        cg::einsum("cbe <- aed ; abcd", &q6v_b2_2[ib], *t3_ijr_2[ib], T4);
                        cg::einsum("abc <- abcd ; d", &fov_b_2[ib], T4, f_s_views[ib]);
                    }
                    // E_Q6o (4 channels: same-spin alpha, same-spin beta, and two mixed-spin channels):
                    cg::einsum("bm <- mcda ; abcd", &q6o_ss_a, t3_bba_kl, T4);
                    cg::permute("bm <- bm", 0.0, &kdiff_a,  1.0, intermediates.K_iajm[pj * 4 + pi]);
                    cg::permute("bm <- bm", 1.0, &kdiff_a, -1.0, intermediates.K_iajm[pi * 4 + pj]);

                    cg::einsum("dm <- mabc ; abcd", &q6o_ss_b, t3_aab_ij, T4);
                    cg::permute("dm <- dm", 0.0, &kdiff_b,  1.0, intermediates.K_iajm[pl * 4 + pk]);
                    cg::permute("dm <- dm", 1.0, &kdiff_b, -1.0, intermediates.K_iajm[pk * 4 + pl]);

                    for (int idx4 = 0; idx4 < 4; ++idx4) {
                        // T3_bba(r, m, p) = -T3_bba(m, r, p) -> +0.5*sp*sr with mode-0 bank!
                        cg::einsum("bm <- mcda ; abcd", &q6o_b_4[idx4], *t3_bba_m0_4[idx4], T4);
                        // T3_aab(p, m, r) = -T3_aab(m, p, r) -> +0.5*sp*sr with mode-0 bank!
                        cg::einsum("dm <- mabc ; abcd", &q6o_d_4[idx4], *t3_aab_m0_4[idx4], T4);
                    }
                }
                run_dlpno_graph(en_graph);
            }

            e_q5 += 0.5 * dot_upper_k_iajb(intermediates.K_iajb, q5_ab, pi, pj);
            e_q5 += 0.5 * dot_upper_k_iajb(intermediates.K_iajb, q5_cd, pk, pl);
            for (int ia = 0; ia < 2; ++ia) {
                const auto [p, q, sp] = ab_pairs[ia];
                e_q6v -= (0.5 * sp) * linear_algebra::dot(q6v_a1_2[ia], intermediates.K_iabe[q]);
                e_q6v -= sp * linear_algebra::dot(q6v_a2_2[ia], intermediates.K_iabe[q]);
                e_fov += (0.5 * sp) * linear_algebra::dot(*t3_klp_2[ia], fov_a_2[ia]);
                for (int ib = 0; ib < 2; ++ib) {
                    const auto [r, s_, sr] = cd_pairs[ib];
                    const int idx4 = ia * 2 + ib;
                    e_q5 += (sp * sr) * dot_upper_k_iajb(intermediates.K_iajb, q5_ac_4[idx4], p, r);
                    e_q6o += (0.5 * sp * sr) * linear_algebra::dot(q6o_b_4[idx4], intermediates.K_iajm[q * 4 + s_]);
                    e_q6o += (0.5 * sp * sr) * linear_algebra::dot(q6o_d_4[idx4], intermediates.K_iajm[s_ * 4 + q]);
                }
            }
            for (int ib = 0; ib < 2; ++ib) {
                const auto [r, s_, sr] = cd_pairs[ib];
                e_q6v -= (0.5 * sr) * linear_algebra::dot(q6v_b1_2[ib], intermediates.K_iabe[s_]);
                e_q6v -= sr * linear_algebra::dot(q6v_b2_2[ib], intermediates.K_iabe[s_]);
                e_fov += (0.5 * sr) * linear_algebra::dot(*t3_ijr_2[ib], fov_b_2[ib]);
            }
            e_q6o -= 0.5 * linear_algebra::dot(q6o_ss_a, kdiff_a);
            e_q6o -= 0.5 * linear_algebra::dot(q6o_ss_b, kdiff_b);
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
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T_iajbkc_spin_[ts]);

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

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};

    const auto time_start = std::chrono::steady_clock::now();
    auto time_lap = time_start;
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

        for (int q_idx = 0; q_idx < naux; ++q_idx) {
            const int q = ribfs_dom[q_idx];
            const int centerq = ribasis_->function_to_center(q);

            for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                const int m = lmos_dom[m_idx];
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][m];
                for (int p = 0; p < 4; ++p) {
                    q_io_raw[p](q_idx, m_idx) =
                        qij_[q](riatom_to_lmos_ext_dense_[centerq][dom_occ[p]], m_dense);
                }
            }

            for (int u_idx = 0; u_idx < npao; ++u_idx) {
                const int u = paos_dom[u_idx];
                const int u_dense = riatom_to_paos_ext_dense_[centerq][u];
                for (int p = 0; p < 4; ++p) {
                    q_iv_pao[p](q_idx, u_idx) =
                        qia_[q](riatom_to_lmos_ext_dense_[centerq][dom_occ[p]], u_dense);
                }
            }

            for (int m_idx = 0; m_idx < nlmo; ++m_idx) {
                const int m_dense = riatom_to_lmos_ext_dense_[centerq][lmos_dom[m_idx]];
                for (int u_idx = 0; u_idx < npao; ++u_idx) {
                    q_ov_tmp(m_idx, u_idx) =
                        qia_[q](m_dense, riatom_to_paos_ext_dense_[centerq][paos_dom[u_idx]]);
                }
            }
            auto q_ov_slice = q_ov_raw(q_idx, All, All);
            linear_algebra::gemm<false, false>(1.0, q_ov_tmp, X_qno_ro_[q_dom], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_idx = 0; u_idx < npao; ++u_idx) {
                const int u = paos_dom[u_idx];
                for (int v_idx = 0; v_idx < npao; ++v_idx) {
                    const int uv = riatom_to_pao_pairs_dense_[centerq][u][paos_dom[v_idx]];
                    if (uv != -1) q_vv_tmp(u_idx, v_idx) = qab_[q](uv);
                }
            }
            auto q_vv_slice = q_vv_raw(q_idx, All, All);
            linear_algebra::gemm<false, false>(1.0, q_vv_tmp, X_qno_ro_[q_dom], 0.0, &q_vv_half);
            linear_algebra::gemm<true, false>(1.0, X_qno_ro_[q_dom], q_vv_half, 0.0, &q_vv_slice);
        }

        auto metric_inv_sqrt = linear_algebra::pow(
            subtensor_rows_and_cols(full_metric_, ribfs_dom, ribfs_dom), -0.5, 1.0e-14);
        std::array<Tensor<double, 2>, 4> q_io_v, q_iv_v;
        for (int p = 0; p < 4; ++p) {
            q_io_v[p] = Tensor<double, 2>("q_io", naux, nlmo);
            q_iv_v[p] = Tensor<double, 2>("q_iv", naux, nqno);
        }
        Tensor<double, 3> q_ov_v("q_ov", naux, nlmo, nqno);
        Tensor<double, 3> q_vv_v("q_vv", naux, nqno, nqno);
        {
            cg::Graph metric_graph("ro_ccsdt_q_df_metric_transform");
            {
                cg::CaptureGuard guard(metric_graph);
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("Pm <- PQ ; Qm", &q_io_v[p], metric_inv_sqrt, q_io_raw[p]);
                    auto& q_iv_qno = metric_graph.scratch<double, 2>("q_iv_qno_" + std::to_string(p), naux, nqno);
                    cg::einsum("Qa <- Qu ; ua", &q_iv_qno, q_iv_pao[p], X_qno_ro_[q_dom]);
                    cg::einsum("Pa <- PQ ; Qa", &q_iv_v[p], metric_inv_sqrt, q_iv_qno);
                }
                cg::einsum("Pma <- PQ ; Qma", &q_ov_v, metric_inv_sqrt, q_ov_raw);
                cg::einsum("Pab <- PQ ; Qab", &q_vv_v, metric_inv_sqrt, q_vv_raw);
            }
            run_dlpno_graph(metric_graph);
        }

        // =====================================================================
        // Step 2: Shared spatial two-electron intermediates (built ONCE per domain)
        // =====================================================================
        ROQuadrupletEnergyIntermediates energy_ints;
        std::array<Tensor<double, 2>, 10> K_minj;
        std::array<Tensor<double, 3>, 4> K_iame, K_mibe, G_maei;
        for (int p = 0; p < 4; ++p) {
            energy_ints.K_iabe[p] = Tensor<double, 3>("(ia|be)", nqno, nqno, nqno);
            K_iame[p] = Tensor<double, 3>("(ia|me)", nqno, nlmo, nqno);
            K_mibe[p] = Tensor<double, 3>("(mi|be)", nlmo, nqno, nqno);
            G_maei[p] = Tensor<double, 3>("G_maei", nqno, nlmo, nqno);
            for (int q = 0; q < 4; ++q) {
                energy_ints.K_iajm[p * 4 + q] = Tensor<double, 2>("(ia|jm)", nqno, nlmo);
                if (p <= q) {
                    energy_ints.K_iajb[pair_pos(p, q)] = Tensor<double, 2>("(ia|jb)", nqno, nqno);
                    K_minj[pair_pos(p, q)] = Tensor<double, 2>("(mi|nj)", nlmo, nlmo);
                }
            }
        }
        {
            cg::Graph ints_graph("ro_ccsdt_q_gamma_spatial_integrals");
            {
                cg::CaptureGuard guard(ints_graph);
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("abe <- Qa ; Qbe", &energy_ints.K_iabe[p], q_iv_v[p], q_vv_v);
                    for (int q = 0; q < 4; ++q) {
                        cg::einsum("am <- Qa ; Qm", &energy_ints.K_iajm[p * 4 + q], q_iv_v[p], q_io_v[q]);
                        if (p <= q) {
                            cg::einsum("ab <- Qa ; Qb", &energy_ints.K_iajb[pair_pos(p, q)], q_iv_v[p], q_iv_v[q]);
                            cg::einsum("mn <- Qm ; Qn", &K_minj[pair_pos(p, q)], q_io_v[p], q_io_v[q]);
                        }
                    }
                    cg::einsum("ame <- Qa ; Qme", &K_iame[p], q_iv_v[p], q_ov_v);
                    cg::einsum("mbe <- Qm ; Qbe", &K_mibe[p], q_io_v[p], q_vv_v);
                    // Combined same-spin antisymmetrized (pa|me) - (mp|ae) in (a, m, e) layout
                    cg::permute("ame <- ame", 0.0, &G_maei[p],  1.0, K_iame[p]);
                    cg::permute("ame <- mae", 1.0, &G_maei[p], -1.0, K_mibe[p]);
                }
            }
            run_dlpno_graph(ints_graph);
        }

        // =====================================================================
        // Step 3: Project spin-resolved T2 into shared domain QNO basis ONCE
        // =====================================================================
        std::unordered_map<int, Tensor<double, 2>> S_pno_cache;
        auto get_S_pno = [&](int pq) -> const Tensor<double, 2>& {
            auto it = S_pno_cache.find(pq);
            if (it != S_pno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_qno_ro_[q_dom],
                subtensor_rows_and_cols(S_pao_, paos_dom, lmopair_to_paos_[pq]),
                X_pno_[pq]);
            return S_pno_cache.emplace(pq, std::move(S)).first->second;
        };

        auto project_t2_matrix = [&](int p_occ, int q_occ, int s1, int s2, bool left = false) -> Tensor<double, 2> {
            if ((s1 == 1 && p_occ >= nbocc) || (s2 == 1 && q_occ >= nbocc)) {
                Tensor<double, 2> z("T2_proj", nqno, nqno);
                z.zero();
                return z;
            }
            const int pq = i_j_to_ij_[p_occ][q_occ];
            if (pq == -1) {
                Tensor<double, 2> z("T2_proj", nqno, nqno);
                z.zero();
                return z;
            }
            const SpinCase sp1 = (s1 == 0) ? SpinCase::Alpha : SpinCase::Beta;
            const SpinCase sp2 = (s2 == 0) ? SpinCase::Alpha : SpinCase::Beta;
            const auto& S = get_S_pno(pq);
            // Only AA, AB and BB enter the left cache. BA is its reversed AB transpose.
            Tensor<double, 2> out = left
                ? tensor_project(S, lambda_iajb_spin_[s1 + s2][pq], false, "T2_proj")
                : tensor_project(S, T_iajb_spin_helper(pq, sp1, sp2), false, "T2_proj");
            if (s1 == 0 && nsomo > 0) {
                for (int a = nqno_ext; a < nqno; ++a) std::memset(&out(a, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
            }
            if (s2 == 0 && nsomo > 0) {
                for (int a = 0; a < nqno; ++a) std::memset(&out(a, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
            }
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
            }
        }
        {
            cg::Graph ba_graph("ro_ccsdt_q_gamma_t2_ba_transpose");
            {
                cg::CaptureGuard guard(ba_graph);
                for (int p = 0; p < 4; ++p) {
                    for (int q = 0; q < 4; ++q) {
                        cg::permute("ab <- ba", &T2_pair[1][0][p * 4 + q], T2_pair[0][1][q * 4 + p]);
                    }
                }
            }
            run_dlpno_graph(ba_graph);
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
        // Built on-demand inside a single ComputeGraph for all needed (s1, s2, p, q, right_idx) keys.
        std::unordered_map<int, Tensor<double, 3>> theta_cache;
        std::vector<std::tuple<int, int, int, int, bool, int>> theta_pending;
        auto queue_theta = [&](int s1, int s2, int p, int q, bool right_idx) {
            const int key = ((((s1 * 2 + s2) * 2 + (right_idx ? 1 : 0)) * 4 + p) * 4) + q;
            if (theta_cache.find(key) == theta_cache.end()) {
                theta_cache.emplace(key, Tensor<double, 3>("theta_Qac", naux, nqno, nqno));
                theta_pending.emplace_back(s1, s2, p, q, right_idx, key);
            }
        };
        auto flush_theta_pending = [&]() {
            if (theta_pending.empty()) return;
            cg::Graph th_graph("ro_ccsdt_q_gamma_df_theta");
            {
                cg::CaptureGuard guard(th_graph);
                for (const auto& [s1, s2, p, q, right_idx, key] : theta_pending) {
                    cg::einsum(right_idx ? cg::EinsumFormatString("Qac <- Qae ; ce")
                                         : cg::EinsumFormatString("Qac <- Qae ; ec"),
                               &theta_cache.at(key), q_vv_v, T2_pair[s1][s2][p * 4 + q]);
                }
            }
            run_dlpno_graph(th_graph);
            theta_pending.clear();
        };
        auto get_theta = [&](int s1, int s2, int p, int q, bool right_idx) -> const Tensor<double, 3>& {
            const int key = ((((s1 * 2 + s2) * 2 + (right_idx ? 1 : 0)) * 4 + p) * 4) + q;
            return theta_cache.at(key);
        };

        // Lazy T3 projection cache within q_dom (reused across all spin quadruplets sharing q_dom)
        std::unordered_map<int, Tensor<double, 2>> S_tno_cache;
        auto get_S_tno = [&](int t_idx) -> const Tensor<double, 2>& {
            auto it = S_tno_cache.find(t_idx);
            if (it != S_tno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_qno_ro_[q_dom],
                subtensor_rows_and_cols(S_pao_, paos_dom, lmotriplet_to_paos_ro_[t_idx]),
                X_tno_ro_[t_idx]);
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

                constexpr std::array<std::array<int, 4>, 4> choices4 = {
                    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 0, 2, 3},
                    std::array<int, 4>{2, 0, 1, 3}, std::array<int, 4>{3, 0, 1, 2}};
                constexpr std::array<double, 4> choices4_sgn = {+1.0, -1.0, +1.0, -1.0};
                constexpr std::array<std::array<int, 4>, 6> parts6 = {
                    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{0, 2, 1, 3},
                    std::array<int, 4>{0, 3, 1, 2}, std::array<int, 4>{1, 2, 0, 3},
                    std::array<int, 4>{1, 3, 0, 2}, std::array<int, 4>{2, 3, 0, 1}};
                constexpr std::array<double, 6> parts6_sgn = {+1.0, -1.0, +1.0, +1.0, -1.0, +1.0};

                // Pre-populate T3 cubes, T3 banks, and DF theta intermediates before graph capture
                for (int c = 0; c < 4; ++c) {
                    get_t3_cube(spin_sss, pos[choices4[c][1]], pos[choices4[c][2]], pos[choices4[c][3]]);
                }
                for (int p = 0; p < 6; ++p) {
                    get_t3_bank(spin_sss, 0, pos[parts6[p][2]], pos[parts6[p][3]]);
                }
                for (int p = 0; p < 3; ++p) {
                    queue_theta(s, s, pos[parts6[p][0]], pos[parts6[p][1]], false);
                    queue_theta(s, s, pos[parts6[p][2]], pos[parts6[p][3]], false);
                }
                flush_theta_pending();

                cg::Graph gamma_graph("ro_ccsdt_q_gamma_same");
                int gid = 0;
                {
                    cg::CaptureGuard guard(gamma_graph);

                    // Term 1 (W_vvov T3): +(1/2) sum_4 sgn * (p0 a | b e) T3_sss(p1,p2,p3, e,c,d)
                    for (int c = 0; c < 4; ++c) {
                        const int p0 = pos[choices4[c][0]], p1 = pos[choices4[c][1]];
                        const int p2 = pos[choices4[c][2]], p3 = pos[choices4[c][3]];
                        cg::einsum("abcd <- abe ; ecd", 1.0, &G, 0.5 * choices4_sgn[c],
                                   energy_ints.K_iabe[p0], get_t3_cube(spin_sss, p1, p2, p3));
                    }

                    // Term 2 (W_ooov T3) & Term 3 (W_oooo T2^2) over the 6 partitions (p0 < p1; p2 < p3)
                    for (int p = 0; p < 6; ++p) {
                        const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                        const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                        const double sgn = parts6_sgn[p];

                        // Term 2: -(1/6) sgn * [(p0 a | p1 m) - (p1 a | p0 m)] T3_sss(m, p2, p3, b,c,d)
                        auto& K_diff = gamma_graph.scratch<double, 2>("K_diff_" + std::to_string(gid++), nqno, nlmo);
                        cg::permute("am <- am", 0.0, &K_diff,  1.0, energy_ints.K_iajm[p0 * 4 + p1]);
                        cg::permute("am <- am", 1.0, &K_diff, -1.0, energy_ints.K_iajm[p1 * 4 + p0]);
                        cg::einsum("abcd <- am ; mbcd", 1.0, &G, -sgn / 6.0,
                                   K_diff, get_t3_bank(spin_sss, 0, p2, p3));

                        // Term 3: +(1/4) sum_{12 perms with p0<p1} sgn * (m p0 | n p1) T2(m,q2,a,c) T2(n,q3,b,d)
                        for (const auto& [q2, q3, s2] : {std::tuple{p2, p3, +1.0}, std::tuple{p3, p2, -1.0}}) {
                            auto& tmp_n = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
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
                            auto& tmp_am = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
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

                    emit_antisymmetrize_t4_same(gamma_graph, G);
                }
                run_dlpno_graph(gamma_graph);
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
                constexpr std::array<std::array<int, 3>, 6> perms3 = {
                    std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2},
                    std::array<int, 3>{1, 2, 0}, std::array<int, 3>{2, 0, 1}, std::array<int, 3>{2, 1, 0}};
                constexpr std::array<double, 6> perms3_sgn = {+1.0, -1.0, -1.0, +1.0, +1.0, -1.0};

                // Pre-populate T3 cubes, T3 banks, and DF theta intermediates before graph capture
                for (int c = 0; c < 3; ++c) {
                    const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                    get_t3_cube(spin_ssb, p1, p2, pl);
                    get_t3_bank(spin_ssb, 0, p0, pl);
                    get_t3_bank(spin_ssb, 1, p1, p2);
                    get_t3_bank(spin_sss, 0, p1, p2);
                    queue_theta(s, s, p1, p2, false);
                    queue_theta(s, sb, p0, pl, false);
                    queue_theta(s, sb, p0, pl, true);
                }
                get_t3_cube(spin_sss, pos[0], pos[1], pos[2]);
                flush_theta_pending();

                cg::Graph gamma_graph("ro_ccsdt_q_gamma_31");
                int gid = 0;
                {
                    cg::CaptureGuard guard(gamma_graph);

                    // Term 1 (1a, 1b, 1c) & Term 2 (2a, 2b, 2c) & reduced Term 4/5 & Term 6 (6a, 6b)
                    for (int c = 0; c < 3; ++c) {
                        const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                        const double sgn = split3_sgn[c];

                        // Term 1 (1a, 1b)
                        const auto& T3_p12l = get_t3_cube(spin_ssb, p1, p2, pl);
                        cg::einsum("abcd <- abe ; ecd", 1.0, &G, sgn, energy_ints.K_iabe[p0], T3_p12l);
                        cg::einsum("abcd <- ade ; bce", 1.0, &G, 0.5 * sgn, energy_ints.K_iabe[p0], T3_p12l);

                        // Term 2 (2a, 2b, 2c)
                        auto& K_diff = gamma_graph.scratch<double, 2>("K_diff_" + std::to_string(gid++), nqno, nlmo);
                        cg::permute("am <- am", 0.0, &K_diff,  1.0, energy_ints.K_iajm[p1 * 4 + p2]);
                        cg::permute("am <- am", 1.0, &K_diff, -1.0, energy_ints.K_iajm[p2 * 4 + p1]);
                        cg::einsum("abcd <- am ; mbcd", 1.0, &G, -0.5 * sgn, K_diff, get_t3_bank(spin_ssb, 0, p0, pl));
                        cg::einsum("abcd <- am ; mbcd", 1.0, &G, -0.5 * sgn,
                                   energy_ints.K_iajm[p0 * 4 + pl], get_t3_bank(spin_ssb, 1, p1, p2));
                        cg::einsum("abcd <- dm ; mabc", 1.0, &G, -sgn / 6.0,
                                   energy_ints.K_iajm[pl * 4 + p0], get_t3_bank(spin_sss, 0, p1, p2));

                        // Term 4/5 reduced 3-term channels (45_a1b, 45_b, 45_d)
                        auto& tam1 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("amb <- ame ; eb", &tam1, G_maei[p0], T2_pair[s][s][p2 * 4 + p1]);
                        cg::einsum("abcd <- amb ; mcd", 1.0, &G, -sgn, tam1, T2_mp[s][sb][pl]);

                        auto& tam2 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("dma <- dme ; ea", &tam2, K_iame[pl], T2_pair[s][s][p2 * 4 + p1]);
                        cg::einsum("abcd <- dma ; mbc", 1.0, &G, -0.5 * sgn, tam2, T2_mp[s][s][p0]);

                        auto& tn1 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        cg::einsum("mab <- mae ; eb", &tn1, K_mibe[pl], T2_pair[s][s][p2 * 4 + p1]);
                        cg::einsum("abcd <- mab ; mcd", 1.0, &G, sgn, tn1, T2_pm[s][sb][p0]);

                        // Term 6 (6a, 6b) via DF theta
                        const auto& th_ss = get_theta(s, s, p1, p2, false);
                        cg::einsum("abcd <- Qac ; Qbd", 1.0, &G, -sgn, th_ss, get_theta(s, sb, p0, pl, false));
                        cg::einsum("abcd <- Qac ; Qdb", 1.0, &G, -sgn, th_ss, get_theta(s, sb, p0, pl, true));
                    }
                    // Term 1 (1c): single (i < j < k) term
                    cg::einsum("abcd <- dae ; ebc", 1.0, &G, 0.5,
                               energy_ints.K_iabe[pl], get_t3_cube(spin_sss, pos[0], pos[1], pos[2]));

                    // Term 3 (3a, 3b) & remaining Term 4/5 (45_a1a, 45_a2, 45_c) over all 6 perms of (i,j,k)
                    for (int c = 0; c < 6; ++c) {
                        const int p0 = pos[perms3[c][0]], p1 = pos[perms3[c][1]], p2 = pos[perms3[c][2]];
                        const double sgn = perms3_sgn[c];

                        // Term 3 (3a, 3b)
                        auto& tn1 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        contract_minj(tn1, p0, p1, T2_mp[s][s][p2], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, 0.5 * sgn, tn1, T2_mp[s][sb][pl]);

                        auto& tn2 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        contract_minj(tn2, p0, pl, T2_mp[s][s][p1], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, -0.5 * sgn, tn2, T2_pm[s][sb][p2]);

                        // Term 4/5 (45_a1a, 45_a2, 45_c)
                        auto& tam1 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("amd <- ame ; ed", &tam1, G_maei[p0], T2_pair[s][sb][p2 * 4 + pl]);
                        cg::einsum("abcd <- amd ; mbc", 1.0, &G, 0.5 * sgn, tam1, T2_mp[s][s][p1]);

                        auto& tam2 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("amb <- ame ; be", &tam2, K_iame[p0], T2_pair[s][sb][p2 * 4 + pl]);
                        cg::einsum("abcd <- amb ; mcd", 1.0, &G, sgn, tam2, T2_pm[s][sb][p1]);

                        auto& tn3 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        cg::einsum("mda <- mde ; ae", &tn3, K_mibe[p0], T2_pair[s][sb][p2 * 4 + pl]);
                        cg::einsum("abcd <- mda ; mbc", 1.0, &G, -0.5 * sgn, tn3, T2_mp[s][s][p1]);
                    }

                    emit_antisymmetrize_t4_31(gamma_graph, G);
                }
                run_dlpno_graph(gamma_graph);
            } else {
                // =============================================================
                // TEMPLATE 3: 2+2 mixed-spin AABB, unique i < j alpha, k < l beta
                // =============================================================
                const int pi = pos[0], pj = pos[1], pk = pos[2], pl = pos[3];
                const std::array<std::tuple<int, int, double>, 2> ab_pairs = {
                    std::make_tuple(pi, pj, +1.0), std::make_tuple(pj, pi, -1.0)};
                const std::array<std::tuple<int, int, double>, 2> cd_pairs = {
                    std::make_tuple(pk, pl, +1.0), std::make_tuple(pl, pk, -1.0)};

                // Pre-populate T3 cubes, T3 banks, and DF theta intermediates before graph capture
                for (const auto& [p, q, sp] : ab_pairs) get_t3_cube(TripleSpinCase::BBA, pk, pl, q);
                for (const auto& [r, s_, sr] : cd_pairs) get_t3_cube(TripleSpinCase::AAB, pi, pj, s_);
                get_t3_bank(TripleSpinCase::BBA, 1, pk, pl);
                get_t3_bank(TripleSpinCase::AAB, 1, pi, pj);
                for (const auto& [p, q, sp] : ab_pairs) {
                    for (const auto& [r, s_, sr] : cd_pairs) {
                        get_t3_bank(TripleSpinCase::BBA, 0, s_, q);
                        get_t3_bank(TripleSpinCase::AAB, 0, q, s_);
                        queue_theta(0, 1, p, r, false);
                        queue_theta(0, 1, q, s_, true);
                    }
                }
                for (const auto& [r, s_, sr] : cd_pairs) {
                    queue_theta(0, 1, pi, r, false);
                    queue_theta(0, 1, pj, s_, false);
                    queue_theta(0, 1, pi, r, true);
                    queue_theta(0, 1, pj, s_, true);
                }
                queue_theta(0, 0, pi, pj, false);
                queue_theta(1, 1, pk, pl, false);
                flush_theta_pending();

                cg::Graph gamma_graph("ro_ccsdt_q_gamma_22");
                int gid = 0;
                {
                    cg::CaptureGuard guard(gamma_graph);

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
                    auto& K_diff_ab = gamma_graph.scratch<double, 2>("K_diff_" + std::to_string(gid++), nqno, nlmo);
                    cg::permute("am <- am", 0.0, &K_diff_ab,  1.0, energy_ints.K_iajm[pi * 4 + pj]);
                    cg::permute("am <- am", 1.0, &K_diff_ab, -1.0, energy_ints.K_iajm[pj * 4 + pi]);
                    cg::einsum("abcd <- am ; mcdb", 1.0, &G, -0.5, K_diff_ab, get_t3_bank(TripleSpinCase::BBA, 1, pk, pl));

                    auto& K_diff_cd = gamma_graph.scratch<double, 2>("K_diff_" + std::to_string(gid++), nqno, nlmo);
                    cg::permute("cm <- cm", 0.0, &K_diff_cd,  1.0, energy_ints.K_iajm[pk * 4 + pl]);
                    cg::permute("cm <- cm", 1.0, &K_diff_cd, -1.0, energy_ints.K_iajm[pl * 4 + pk]);
                    cg::einsum("abcd <- cm ; mabd", 1.0, &G, -0.5, K_diff_cd, get_t3_bank(TripleSpinCase::AAB, 1, pi, pj));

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
                        auto& tn = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        contract_minj(tn, pi, pj, T2_mp[0][1][r], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, sr, tn, T2_mp[0][1][s_]);
                    }
                    for (const auto& [p, q, sp] : ab_pairs) {
                        auto& tn = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        contract_minj(tn, pk, pl, T2_pm[0][1][p], "nac <- mn ; mac", "nac <- nm ; mac");
                        cg::einsum("abcd <- nac ; nbd", 1.0, &G, sp, tn, T2_pm[0][1][q]);
                    }
                    for (const auto& [p, q, sp] : ab_pairs) {
                        for (const auto& [r, s_, sr] : cd_pairs) {
                            auto& tn1 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                            contract_minj(tn1, p, r, T2_mp[0][0][q], "nab <- mn ; mab", "nab <- nm ; mab");
                            cg::einsum("abcd <- nab ; ncd", 1.0, &G, 0.25 * sp * sr, tn1, T2_mp[1][1][s_]);

                            auto& tn2 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                            contract_minj(tn2, p, r, T2_mp[0][1][s_], "nac <- mn ; mac", "nac <- nm ; mac");
                            cg::einsum("abcd <- nac ; nbd", 1.0, &G, -sp * sr, tn2, T2_pm[0][1][q]);
                        }
                    }

                    // Term 4/5 (45_a..f)
                    for (const auto& [p, q, sp] : ab_pairs) {
                        auto& tam0 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("amc <- ame ; ec", &tam0, K_iame[p], T2_pair[1][1][pk * 4 + pl]);
                        cg::einsum("abcd <- amc ; mbd", 1.0, &G, sp, tam0, T2_pm[0][1][q]);

                        auto& tn0 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        cg::einsum("mcd <- mce ; ed", &tn0, K_mibe[p], T2_pair[1][1][pk * 4 + pl]);
                        cg::einsum("abcd <- mcd ; mab", 1.0, &G, -0.5 * sp, tn0, T2_mp[0][0][q]);

                        for (const auto& [r, s_, sr] : cd_pairs) {
                            auto& tam1 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                            cg::einsum("amd <- ame ; ed", &tam1, G_maei[p], T2_pair[0][1][q * 4 + r]);
                            cg::einsum("abcd <- amd ; mbc", 1.0, &G, sp * sr, tam1, T2_mp[0][1][s_]);

                            auto& tam2 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                            cg::einsum("amb <- ame ; be", &tam2, K_iame[p], T2_pair[0][1][q * 4 + r]);
                            cg::einsum("abcd <- amb ; mcd", 1.0, &G, -0.5 * sp * sr, tam2, T2_mp[1][1][s_]);

                            auto& tn1 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                            cg::einsum("mca <- mce ; ae", &tn1, K_mibe[p], T2_pair[0][1][q * 4 + r]);
                            cg::einsum("abcd <- mca ; mbd", 1.0, &G, sp * sr, tn1, T2_mp[0][1][s_]);
                        }
                    }
                    for (const auto& [r, s_, sr] : cd_pairs) {
                        auto& tam0 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                        cg::einsum("cma <- cme ; ea", &tam0, K_iame[r], T2_pair[0][0][pi * 4 + pj]);
                        cg::einsum("abcd <- cma ; mbd", 1.0, &G, sr, tam0, T2_mp[0][1][s_]);

                        auto& tn0 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                        cg::einsum("mab <- mae ; eb", &tn0, K_mibe[r], T2_pair[0][0][pi * 4 + pj]);
                        cg::einsum("abcd <- mab ; mcd", 1.0, &G, -0.5 * sr, tn0, T2_mp[1][1][s_]);

                        for (const auto& [p, q, sp] : ab_pairs) {
                            auto& tam1 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                            cg::einsum("cmb <- cme ; be", &tam1, G_maei[r], T2_pair[0][1][p * 4 + s_]);
                            cg::einsum("abcd <- cmb ; mad", 1.0, &G, sp * sr, tam1, T2_pm[0][1][q]);

                            auto& tam2 = gamma_graph.scratch<double, 3>("tmp_am_" + std::to_string(gid++), nqno, nlmo, nqno);
                            cg::einsum("cmd <- cme ; ed", &tam2, K_iame[r], T2_pair[0][1][p * 4 + s_]);
                            cg::einsum("abcd <- cmd ; mab", 1.0, &G, -0.5 * sp * sr, tam2, T2_mp[0][0][q]);

                            auto& tn1 = gamma_graph.scratch<double, 3>("tmp_n_" + std::to_string(gid++), nlmo, nqno, nqno);
                            cg::einsum("mac <- mae ; ec", &tn1, K_mibe[r], T2_pair[0][1][p * 4 + s_]);
                            cg::einsum("abcd <- mac ; mbd", 1.0, &G, sp * sr, tn1, T2_pm[0][1][q]);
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

                    emit_antisymmetrize_t4_22(gamma_graph, G);
                }
                run_dlpno_graph(gamma_graph);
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
                const auto& Fv = F_qno_spin_[spins[ax]][q_dom];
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
            const auto time_curr = std::chrono::steady_clock::now();
            const double time_elapsed = std::chrono::duration<double>(time_curr - time_lap).count();
            if (time_elapsed > 60.0) {
                outfile->Printf(
                    "  Time Elapsed from last checkpoint %6.2f (s), Progress %2d %%, Shared Domains (%6d / %6d)\n",
                    time_elapsed, (100 * dom_sorted) / n_domains, dom_sorted, n_domains);
                time_lap = time_curr;
            }
        }
    }

    for (int sq = 0; sq < n_spin_quads; ++sq) {
        e_spin_ro_[static_cast<int>(spin_quadruplets_[sq].spin)] += e_sq_ro_[sq];
    }

    const double time_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
    outfile->Printf("    Computation of RO T4 amplitudes complete! Time Elapsed: %.2f seconds\n\n", time_elapsed);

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
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T_iajbkc_spin_[ts]);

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
    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};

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
        if (!write_quadruples_intermediates_ro_) {
            prime_tensor_liveness_tokens(T_sq_ro_);
            prime_tensor_liveness_tokens(gamma_sq_ro_);
        }
        std::vector<double> R_sq_rms(n_spin_quads, 0.0);
        const auto time_start = std::chrono::steady_clock::now();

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
                    Tensor<double, 2> S_dom_ext;
                    if (!ext_paos.empty()) {
                        S_dom_ext = tensor_gemm<false, false>(
                            subtensor_rows_and_cols(S_pao_, ext_paos, lmoquadruplet_to_paos_ro_[q_dom]),
                            X_qno_ro_[q_dom], "S_dom_ext");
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
                    // Diagonal occupied Fock action: - (F_ii + F_jj + F_kk + F_ll) T_sq
                    const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                             (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                             (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                             (*F_lmo_spin[spins[3]])(occ[3], occ[3]);
                    {
                        const auto& Fv0 = F_qno_spin_[spins[0]][q_dom];
                        const auto& Fv1 = F_qno_spin_[spins[1]][q_dom];
                        const auto& Fv2 = F_qno_spin_[spins[2]][q_dom];
                        const auto& Fv3 = F_qno_spin_[spins[3]][q_dom];
                        cg::Graph fock_local_graph("ro_ccsdt_q_fock_local_action");
                        {
                            cg::CaptureGuard guard(fock_local_graph);
                            cg::einsum("abcd <- ae ; ebcd", 1.0, &R_sq, 1.0, Fv0, T_sq);
                            cg::einsum("abcd <- be ; aecd", 1.0, &R_sq, 1.0, Fv1, T_sq);
                            cg::einsum("abcd <- ce ; abed", 1.0, &R_sq, 1.0, Fv2, T_sq);
                            cg::einsum("abcd <- de ; abce", 1.0, &R_sq, 1.0, Fv3, T_sq);
                            cg::axpy(-f_occ_sum, T_sq, &R_sq);
                        }
                        run_dlpno_graph(fock_local_graph);
                    }

                    // Off-diagonal occupied Fock action: - sum_{p, m != i_p} F_{m, i_p}^{s_p} sgn * S^4 T_{nb}
                    // Because stored T4 tensors carry exact antisymmetry within each spin group,
                    // neighbor reads require ONLY a scalar fermionic parity sign (ZERO virtual permutations!).
                    std::unordered_map<int, Tensor<double, 2>> S_nb_cache;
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
                            const double coeff = sgn * f_mip;

                            if (nb_dom == q_dom) {
                                // Neighbor shares the EXACT same QNO domain (e.g. different spin orientation)
                                cg::Graph fock_same_graph("ro_ccsdt_q_fock_offdiag_same_dom");
                                {
                                    cg::CaptureGuard guard(fock_same_graph);
                                    cg::axpy(-coeff, T_nb, &R_sq);
                                }
                                run_dlpno_graph(fock_same_graph);
                            } else {
                                auto it = S_nb_cache.find(nb_dom);
                                if (it == S_nb_cache.end()) {
                                    auto idx_nb = index_list(ext_paos, lmoquadruplet_to_paos_ro_[nb_dom]);
                                    auto S_dom_nb = tensor_gemm<true, false>(
                                        subtensor_rows(S_dom_ext, idx_nb), X_qno_ro_[nb_dom], "S_dom_nb");
                                    it = S_nb_cache.emplace(nb_dom, std::move(S_dom_nb)).first;
                                }
                                const auto& S_nb = it->second;
                                cg::Graph fock_nb_graph("ro_ccsdt_q_fock_offdiag_term");
                                {
                                    cg::CaptureGuard guard(fock_nb_graph);
                                    auto& t1 = fock_nb_graph.scratch<double, 4>("f_p1", nqno, nqno_nb, nqno_nb, nqno_nb);
                                    auto& t2 = fock_nb_graph.scratch<double, 4>("f_p2", nqno, nqno, nqno_nb, nqno_nb);
                                    auto& t3 = fock_nb_graph.scratch<double, 4>("f_p3", nqno, nqno, nqno, nqno_nb);
                                    cg::einsum("ibcd <- ia ; abcd", 0.0, &t1, 1.0, S_nb, T_nb);
                                    cg::einsum("ijcd <- jb ; ibcd", 0.0, &t2, 1.0, S_nb, t1);
                                    cg::einsum("ijkd <- kc ; ijcd", 0.0, &t3, 1.0, S_nb, t2);
                                    cg::einsum("ijkl <- ld ; ijkd", 1.0, &R_sq, -coeff, S_nb, t3);
                                }
                                run_dlpno_graph(fock_nb_graph);
                            }
                        }
                    }

                    enforce_qno_t4(R_sq, qs, nqno, nsomo);

                    // Diagonal Jacobi update: R = Gamma + (F_vv - F_oo) T = 0  =>  T -= R / (F_vv_diag - F_oo_diag)
                    std::array<std::vector<double>, 4> f_vir_diag;
                    for (int ax = 0; ax < 4; ++ax) {
                        f_vir_diag[ax].resize(nqno);
                        const auto& Fv = F_qno_spin_[spins[ax]][q_dom];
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
                    antisymmetrize_ro_t4_tensor(T_sq, qs);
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

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
        outfile->Printf("  @RO-LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n",
                        lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, iter_elapsed);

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

    // Release CCSDT-only DF integral caches only for standalone perturbative (Q);
    // full RO-DLPNO-CCSDTQ retains lower-rank integrals and T3 state for coupled iterations.
    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        q_io_ro_.clear();
        q_jo_ro_.clear();
        q_ko_ro_.clear();
        q_iv_ro_.clear();
        q_jv_ro_.clear();
        q_kv_ro_.clear();
        q_ov_ro_.clear();
        q_vv_ro_.clear();
        K_ovov_tno_cache_ro_.clear();
    }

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

    // Prepare physical Lambda3 for (Q)_L directly from native Tensor<double, 3> lambda_iajbkc_.
    const int n_triplets = static_cast<int>(ijk_to_i_j_k_ro_.size());
    for (int ts = 0; ts < 4; ++ts) {
        if (lambda_requested_) {
            L_iajbkc_q_spin_[ts].clear();
            L_iajbkc_q_spin_[ts].resize(n_triplets);
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
                auto& L = L_iajbkc_q_spin_[ts][ijk];
                L = lambda_iajbkc_[ts][ijk];
                const auto spin = static_cast<TripleSpinCase>(ts);
                L *= (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB) ? 6.0 : 2.0;
            }
        }
        if (algorithm_ == DLPNOMethod::CCSDT_Q) {
            lambda_iajbkc_[ts].clear();
            W_iajbkc_spin_[ts].clear();
            V_iajbkc_spin_[ts].clear();
        }
    }
    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        for (auto& vec : T_n_ijk_spin_) vec.clear();
    }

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

    const bool full_quadruples_follow = (algorithm_ == DLPNOMethod::CCSDTQ);
    const bool q0_only = (algorithm_ == DLPNOMethod::CCSDT_Q) && options_.get_bool("Q0_APPROXIMATION");
    const double lower_rank_corr = scalar_variable("CCSDT CORRELATION ENERGY");
    double e_ccsdt_q_corr = 0.0;
    double e_ccsdt_q_total = 0.0;
    std::array<double, 5> e_spin_final{};
    de_qno_ro_ = 0.0;

    if (full_quadruples_follow) {
        // Full open-shell quadruples iterate directly in the T_CUT_QNO_FULL space without
        // evaluating a separate tight-QNO (Q0) truncation-error pass.
        const double t_cut_qno_full = options_.get_double("T_CUT_QNO_FULL");
        outfile->Printf("\n\n  ==> Computing Iterative RO-(Q) Initial Guess for Full Quadruples <==\n\n");
        outfile->Printf("     T_CUT_QNO set to %6.3e \n", t_cut_qno_full);
        outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_QUADS"));
        outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_QUADS"));

        const size_t n_domains = ijkl_to_i_j_k_l_ro_.size();
        is_strong_quadruplet_ro_.assign(n_domains, true);
        qno_cutoff_ro_.assign(n_domains, t_cut_qno_full);
        ro_qno_transform(t_cut_qno_full, false);
        ro_q_estimate_memory();

        if (write_quadruples_intermediates_ro_) {
            psio_->open(PSIF_DLPNO_QUADS, PSIO_OPEN_NEW);
        }

        const double E_Q0_iter = ro_compute_gamma_ijkl(true);
        const double E_Q = ro_lccsdt_q_iterations();
        E_Q_ro_ = E_Q;
        e_lccsdt_q_ro_ = E_Q;
        e_spin_final = e_spin_ro_;

        if (write_quadruples_intermediates_ro_) {
            // Rehydrate T_sq_ro_ for full RO-DLPNO-CCSDTQ before closing PSIF_DLPNO_QUADS.
            const int n_sq = static_cast<int>(spin_quadruplets_.size());
            T_sq_ro_.resize(n_sq);
#pragma omp parallel for schedule(dynamic, 1)
            for (int sq = 0; sq < n_sq; ++sq) {
                T_sq_ro_[sq] = load_ro_quadruples_tensor("T4", sq);
            }
            psio_->close(PSIF_DLPNO_QUADS, 0);
        }

        gamma_sq_ro_.clear();
        quadruplet_energy_intermediates_ro_.clear();

        outfile->Printf("\n");
        outfile->Printf("    RO-DLPNO-(Q0)%s energy at T_CUT_QNO_FULL:   %16.12f\n", left, E_Q0_iter);
        outfile->Printf("    RO-DLPNO-(Q)%s  energy at T_CUT_QNO_FULL:   %16.12f\n", left, E_Q);
        outfile->Printf("    * Net Iterative RO-(Q) contribution:        %16.12f\n\n", E_Q - E_Q0_iter);

        e_ccsdt_q_corr = E_Q + de_lccsdt_q_screened_ro_ + lower_rank_corr;
        e_ccsdt_q_total = reference_energy_ + e_ccsdt_q_corr;
        outfile->Printf("\n\n  @Total RO-DLPNO-CCSDT(Q)%s Energy: %16.12f\n", left, e_ccsdt_q_total);
    } else {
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

        e_ccsdt_q_corr = E_Q0 + de_lccsdt_q_screened_ro_ + lower_rank_corr;
        e_ccsdt_q_total = reference_energy_ + e_ccsdt_q_corr;
        outfile->Printf("\n\n  @Total RO-DLPNO-CCSDT(Q0)%s Energy: %16.12f\n", left, e_ccsdt_q_total);

        e_spin_final = e_spin_q0;
        if (!q0_only) {
            // Step 3: iterative non-semicanonical open-shell (Q), Algorithm 5 and Eq. (62)
            const double t_cut_qno_strong = options_.get_double("T_CUT_QNO_STRONG");
            const double t_cut_qno_weak = options_.get_double("T_CUT_QNO_WEAK");
            outfile->Printf("\n\n  ==> Computing Full Iterative RO-(Q) <==\n\n");
            outfile->Printf("     T_CUT_QNO set to %6.3e for strong quadruplet domains \n", t_cut_qno_strong);
            outfile->Printf("     T_CUT_QNO set to %6.3e for weak quadruplet domains   \n\n", t_cut_qno_weak);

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
            quadruplet_energy_intermediates_ro_.clear();
            T_sq_ro_.clear();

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

    if (lambda_requested_) {
        for (auto& vec : L_iajbkc_q_spin_) vec.clear();
    }
    if (!full_quadruples_follow) release_df_integrals();
    swap_ro_pair_space();
    ro_q_print_results();

    timer_off("RO-DLPNO-CCSDT(Q)");
    return e_ccsdt_q_total;
}

void RO_DLPNOCCSDT_Q::ro_q_print_results() {
    // Perturbative quadruples leave the CCSDT singles unchanged.
    outfile->Printf("\n  ROHF T1 Diagnostic: %8.8f\n", scalar_variable("CC T1 DIAGNOSTIC"));
    const bool q0_only = algorithm_ == DLPNOMethod::CCSDT_Q && options_.get_bool("Q0_APPROXIMATION");
    const char* suffix = q0_only ? (lambda_requested_ ? "(Q0)_L" : "(Q0)") : (lambda_requested_ ? "(Q)_L" : "(Q)");
    const double total_corr = scalar_variable("CURRENT CORRELATION ENERGY");
    const double total_energy = scalar_variable("CURRENT ENERGY");
    const double ccsdt_q_minus_ccsdt = total_energy - scalar_variable("CCSDT TOTAL ENERGY");

    outfile->Printf("\n  Total RO-DLPNO-CCSDT%s Correlation Energy: %16.12f \n", suffix, total_corr);
    outfile->Printf("    RO-LCCSDT Correlation Energy:             %16.12f \n", e_lccsdt_ro_);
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

// =============================================================================
// RO_DLPNOCCSDTQ : Spin-Integrated Open-Shell ROHF DLPNO-CCSDTQ & DLPNO-BCCDTQ
// Mirrors closed-shell DLPNOCCSDTQ (Jiang et al., JCTC 22, 2825--2845, 2026;
// DOI: 10.1021/acs.jctc.5c01910) over shared SOMO-augmented PNO, XPNO, TNO,
// and QNO domains, using exact spin-dependent T1-dressed DF integrals and Fock
// matrices so arbitrary non-Brillouin references (including RO-DLPNO-BCCDTQ)
// are supported natively.
// =============================================================================

RO_DLPNOCCSDTQ::RO_DLPNOCCSDTQ(SharedWavefunction ref_wfn, Options& options) : RO_DLPNOCCSDT_Q(ref_wfn, options) {
    algorithm_ = DLPNOMethod::CCSDTQ;
    disk_qno_integrals_ro_ = options_.get_bool("DLPNO_CCSDTQ_DISK_INTS");
    extrapolate_t4_ro_ = options_.get_bool("EXTRAPOLATE_T4");
    quadruples_damping_ratio_ro_ = options_.get_double("QUADRUPLES_DAMPING_RATIO");
}

RO_DLPNOCCSDTQ::~RO_DLPNOCCSDTQ() = default;

void RO_DLPNOCCSDTQ::ro_ccsdtq_print_header() {
    outfile->Printf("\n");
    outfile->Printf("         ---------------------------------------------------------\n");
    outfile->Printf("                              RO-DLPNO-CCSDTQ\n");
    outfile->Printf("               Spin-Integrated Open-Shell Full Quadruples\n");
    outfile->Printf("           Einsums 2.0 Shared-QNO / Shared-XPNO Implementation\n");
    outfile->Printf("         ---------------------------------------------------------\n");
    outfile->Printf("\n");

    outfile->Printf("  ==> RO-DLPNO-CCSDTQ Parameters <==\n\n");
    outfile->Printf("    T_CUT_QNO_FULL              = %.2e\n", options_.get_double("T_CUT_QNO_FULL"));
    outfile->Printf("    T_CUT_XPNO                  = %.2e\n", options_.get_double("T_CUT_XPNO"));
    outfile->Printf("    DLPNO_QUADS_MICROITERATIONS = %d\n", options_.get_int("DLPNO_QUADS_MICROITERATIONS"));
    outfile->Printf("    QUADRUPLES_DAMPING_RATIO    = %.3f\n", quadruples_damping_ratio_ro_);
    outfile->Printf("    DLPNO_CCSDTQ_DISK_INTS      = %s\n", disk_qno_integrals_ro_ ? "true" : "false");
    outfile->Printf("    EXTRAPOLATE_T4              = %s\n", extrapolate_t4_ro_ ? "true" : "false");
    outfile->Printf("    NTHREADS                    = %d\n\n", nthread_ro_);
}

void RO_DLPNOCCSDTQ::ro_xpno_transform(double xpno_tolerance) {
    timer_on("RO XPNO transform");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int min_xpnos_ext = std::max(1, options_.get_int("MIN_PNOS") - nsomo);
    const double xpno_diag_scale = options_.get_double("T_CUT_XPNO_DIAG_SCALE");
    const double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    // Form the exact external mode-averaged T4 1-RDM (HOSVD Gram matrix) per surviving
    // shared spatial quadruplet domain by summing over all active spin quadruplets in q_dom.
    // Trailing nsomo SOMO columns are excluded here and appended explicitly below.
    std::vector<Tensor<double, 2>> Gamma_dom_list(n_domains);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        const int nq = n_qno_ro_[q_dom];
        const int nq_ext = nq - nsomo;
        if (nq_ext <= 0) continue;
        Tensor<double, 2> G("RO Gamma_dom", nq, nq);
        G.zero();
        {
            cg::Graph rdm_graph("ro_ccsdtq_xpno_t4_hosvd_1rdm");
            {
                cg::CaptureGuard guard(rdm_graph);
                for (const int sq : domain_to_spin_quads_[q_dom]) {
                    const auto& T = T_sq_ro_[sq];
                    cg::einsum("ab <- acde ; bcde", 1.0, &G, 0.25, T, T);
                    cg::einsum("ab <- cade ; cbde", 1.0, &G, 0.25, T, T);
                    cg::einsum("ab <- cdae ; cdbe", 1.0, &G, 0.25, T, T);
                    cg::einsum("ab <- cdea ; cdeb", 1.0, &G, 0.25, T, T);
                }
            }
            run_dlpno_graph(rdm_graph);
        }
        Tensor<double, 2> G_ext("RO Gamma_ext", nq_ext, nq_ext);
        for (int a = 0; a < nq_ext; ++a) {
            ::memcpy(&G_ext(a, 0), &G(a, 0), static_cast<size_t>(nq_ext) * sizeof(double));
        }
        Gamma_dom_list[q_dom] = std::move(G_ext);
    }

    // Build shared spin-averaged Fock matrix in PAO space for canonicalizing external XPNOs
    Tensor<double, 2> F_pao_avg(F_pao_a_);
    linear_algebra::axpy(1.0, F_pao_b_, &F_pao_avg);
    linear_algebra::scale(0.5, &F_pao_avg);

    lmopair_to_paos_ext_ro_.assign(n_lmo_pairs, {});
    X_xpno_ro_.clear();
    X_xpno_ro_.resize(n_lmo_pairs);
    n_xpno_ro_.assign(n_lmo_pairs, 0);

    std::vector<Tensor<double, 2>> X_pao_ext_list(n_lmo_pairs);
    std::vector<Tensor<double, 2>> F_pao_ext_list(n_lmo_pairs);
    std::vector<Tensor<double, 2>> U_xpno_list(n_lmo_pairs);
    std::vector<Tensor<double, 1>> occ_vec_list(n_lmo_pairs);
    std::vector<double> pair_trace(n_lmo_pairs, 0.0);
    std::vector<uint8_t> pair_active(n_lmo_pairs, 0);

    // Construct ONE shared SOMO-augmented XPNO space per active canonical spatial pair (k <= l).
    // Inactive pairs (not appearing in any surviving quadruplet) remain empty (n_xpno_ro_ = 0).
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;

        std::vector<int> unique_doms;
        std::unordered_set<int> seen_dom;
        std::vector<int> ext_paos = lmopair_to_paos_[kl];
        for (const int m : lmopair_to_lmos_[kl]) {
            for (const int n : lmopair_to_lmos_[kl]) {
                if (m > n) continue;
                const int mn = i_j_to_ij_[m][n];
                if (mn == -1) continue;
                const int mnkl = domain_index(i_j_k_l_to_ijkl_ro_, ro_quadruplet_key(m, n, k, l, naocc));
                if (mnkl == -1 || n_qno_ro_[mnkl] == 0) continue;
                if (seen_dom.insert(mnkl).second) {
                    unique_doms.push_back(mnkl);
                    ext_paos = merge_lists(ext_paos, lmoquadruplet_to_paos_ro_[mnkl]);
                }
            }
        }
        if (unique_doms.empty()) continue;

        lmopair_to_paos_ext_ro_[kl] = std::move(ext_paos);
        const int npao_ext_total = static_cast<int>(lmopair_to_paos_ext_ro_[kl].size());
        const int npao_ext = npao_ext_total - nsomo;
        if (npao_ext <= 0) continue;

        std::vector<int> paos_ext_only(lmopair_to_paos_ext_ro_[kl].begin(),
                                       lmopair_to_paos_ext_ro_[kl].begin() + npao_ext);
        auto S_pao_ext = subtensor_rows_and_cols(S_pao_, paos_ext_only, paos_ext_only);
        auto F_pao_ext = subtensor_rows_and_cols(F_pao_avg, paos_ext_only, paos_ext_only);

        Tensor<double, 2> X_pao_ext;
        Tensor<double, 1> e_pao_ext;
        std::tie(X_pao_ext, e_pao_ext) = orthocanonicalizer_tensor(S_pao_ext, F_pao_ext);
        F_pao_ext = tensor_project(X_pao_ext, F_pao_ext, true, "F_pao_ext");

        const int nvir_ext = static_cast<int>(F_pao_ext.dim(0));
        if (nvir_ext <= 0) continue;

        Tensor<double, 2> D_ext("D_ext", nvir_ext, nvir_ext);
        D_ext.zero();
        for (const int q_dom : unique_doms) {
            if (Gamma_dom_list[q_dom].dim(0) == 0) continue;
            const auto& paos_q = lmoquadruplet_to_paos_ro_[q_dom];
            const int npao_q_ext = static_cast<int>(paos_q.size()) - nsomo;
            const int nq_ext = n_qno_ro_[q_dom] - nsomo;
            if (npao_q_ext <= 0 || nq_ext <= 0) continue;
            std::vector<int> paos_q_only(paos_q.begin(), paos_q.begin() + npao_q_ext);
            Tensor<double, 2> X_q_ext("X_q_ext", npao_q_ext, nq_ext);
            for (int r = 0; r < npao_q_ext; ++r) {
                ::memcpy(&X_q_ext(r, 0), &X_qno_ro_[q_dom](r, 0), static_cast<size_t>(nq_ext) * sizeof(double));
            }
            auto S_q = tensor_overlap(
                X_pao_ext, subtensor_rows_and_cols(S_pao_, paos_ext_only, paos_q_only), X_q_ext);
            auto D_q = tensor_project(S_q, Gamma_dom_list[q_dom]);
            linear_algebra::axpy(1.0, D_q, &D_ext);
        }

        Tensor<double, 1> xpno_occ;
        Tensor<double, 2> U_xpno = tensor_syev_descending(D_ext, xpno_occ);

        double tr = 0.0;
        for (int a = 0; a < nvir_ext; ++a) tr += std::max(0.0, xpno_occ(a));
        pair_trace[kl] = tr;
        X_pao_ext_list[kl] = std::move(X_pao_ext);
        F_pao_ext_list[kl] = std::move(F_pao_ext);
        U_xpno_list[kl] = std::move(U_xpno);
        occ_vec_list[kl] = std::move(xpno_occ);
        pair_active[kl] = 1;
    }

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
        const auto [k, l] = ij_to_i_j_[kl];
        const int npao_ext_total = static_cast<int>(lmopair_to_paos_ext_ro_[kl].size());
        const int npao_ext = npao_ext_total - nsomo;

        int nxpno_ext = 0;
        Tensor<double, 2> X_xpno_ext;
        if (U_xpno_list[kl].dim(0) > 0) {
            const auto& X_pao_ext = X_pao_ext_list[kl];
            const auto& F_pao_ext = F_pao_ext_list[kl];
            const auto& U_xpno = U_xpno_list[kl];
            const auto& xpno_occ = occ_vec_list[kl];
            const int nvir_ext = static_cast<int>(F_pao_ext.dim(0));
            const double occ_total = pair_trace[kl];
            const int minimum_ext = std::min(nvir_ext, min_xpnos_ext);
            const double xpno_scale = (k == l) ? xpno_diag_scale : 1.0;
            const double abs_threshold = xpno_scale * xpno_tolerance * kT4RelativeScale * mean_trace;

            double occ_curr = 0.0;
            if (xpno_tolerance <= 0.0) {
                nxpno_ext = nvir_ext;
                occ_curr = occ_total;
            } else if (mean_trace <= 0.0) {
                nxpno_ext = minimum_ext;
                occ_curr = 0.0;
            } else {
                for (int a = 0; a < nvir_ext; ++a) {
                    const bool below_trace_target =
                        occ_total > 0.0 && occ_curr / occ_total < xpno_occ_tolerance;
                    if (a < minimum_ext || xpno_occ(a) >= abs_threshold || below_trace_target) {
                        occ_curr += std::max(0.0, xpno_occ(a));
                        ++nxpno_ext;
                    } else {
                        break;
                    }
                }
            }

            auto U_sub = tensor_subcols(U_xpno, static_cast<size_t>(nxpno_ext), "U_sub");

            Tensor<double, 2> xpno_canon;
            Tensor<double, 1> e_xpno_ext;
            std::tie(xpno_canon, e_xpno_ext) = canonicalizer_tensor(U_sub, F_pao_ext);
            X_xpno_ext = tensor_gemm<false, false>(X_pao_ext, tensor_gemm<false, false>(U_sub, xpno_canon), "X_xpno_ext");

            occ_xpno[kl] = (mean_trace > 0.0) ? (std::max(0.0, xpno_occ(nxpno_ext - 1)) / mean_trace) : 0.0;
            trace_xpno[kl] = (occ_total > 0.0) ? (occ_curr / occ_total) : 1.0;
        }

        // Assemble full SOMO-augmented X_xpno_ro_[kl] (external XPNOs + trailing nsomo SOMO columns)
        const int nxpno = nxpno_ext + nsomo;
        Tensor<double, 2> X_full("X_xpno_ro", npao_ext_total, nxpno);
        X_full.zero();
        for (int mu = 0; mu < npao_ext; ++mu) {
            for (int a = 0; a < nxpno_ext; ++a) {
                X_full(mu, a) = X_xpno_ext(mu, a);
            }
        }
        for (int u = 0; u < nsomo; ++u) {
            X_full(npao_ext + u, nxpno_ext + u) = 1.0;
        }

        X_xpno_ro_[kl] = std::move(X_full);
        n_xpno_ro_[kl] = nxpno;
    }

    // Mirror k > l pairs directly from canonical (l, k)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto [k, l] = ij_to_i_j_[kl];
        if (k <= l) continue;
        const int lk = ij_to_ji_[kl];
        lmopair_to_paos_ext_ro_[kl] = lmopair_to_paos_ext_ro_[lk];
        if (X_xpno_ro_[lk].size() > 0) X_xpno_ro_[kl] = X_xpno_ro_[lk];
        n_xpno_ro_[kl] = n_xpno_ro_[lk];
    }

    int xpno_total = 0, xpno_min = static_cast<int>(C_pao_.dim(1)), xpno_max = 0;
    double occ_sum = 0.0, trace_sum = 0.0;
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        xpno_total += n_xpno_ro_[kl];
        xpno_min = std::min(xpno_min, n_xpno_ro_[kl]);
        xpno_max = std::max(xpno_max, n_xpno_ro_[kl]);
        occ_sum += occ_xpno[kl];
        trace_sum += trace_xpno[kl];
    }

    if (n_active > 0) {
        outfile->Printf("    Shared SOMO-Augmented T4-HOSVD XPNOs per Active Canonical Pair (%d pairs):\n", n_active);
        outfile->Printf("      Avg: %3d NOs (includes %d SOMOs)\n", xpno_total / n_active, nsomo);
        outfile->Printf("      Min: %3d NOs\n", xpno_min);
        outfile->Printf("      Max: %3d NOs\n", xpno_max);
        outfile->Printf("      Avg Norm Occ Tol: %.3e\n", occ_sum / n_active);
        outfile->Printf("      Avg T4 Trace Sum: %.6f\n\n", trace_sum / n_active);
    }

    timer_off("RO XPNO transform");
}

void RO_DLPNOCCSDTQ::ro_ccsdtq_estimate_memory() {
    const size_t n_domains = ijkl_to_i_j_k_l_ro_.size();
    const size_t n_spin_quads = spin_quadruplets_.size();
    const size_t n_pairs = ij_to_i_j_.size();
    const size_t nthreads = static_cast<size_t>(std::max(1, nthread_ro_));

    size_t small_qno_ints = 0;
    size_t large_qno_ints = 0;
    size_t t4_r4_memory = 0;
    size_t delta_lm_memory = 0;
    size_t residual_ws_per_thread = 0;

    for (size_t q_dom = 0; q_dom < n_domains; ++q_dom) {
        const size_t naux = lmoquadruplet_to_ribfs_ro_[q_dom].size();
        const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
        const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
        const size_t nq2 = nq * nq, nq3 = nq2 * nq, nq4 = nq2 * nq2;
        small_qno_ints += 4 * naux * (nlmo + nq) + 2 * nlmo * nq;
        large_qno_ints += naux * nlmo * nq + naux * nq2;
        const size_t dom_ws =
            2 * naux * nq2 + 4 * nlmo * nlmo * nq2 + 4 * nlmo * nq3 + 6 * nq4;
        residual_ws_per_thread = std::max(residual_ws_per_thread, dom_ws);
    }

    std::vector<size_t> xpno_pair_bank(n_pairs, 0);
    for (size_t sq = 0; sq < n_spin_quads; ++sq) {
        const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
        t4_r4_memory += 2 * nq * nq * nq * nq;  // T_sq_ro_ + R_sq
        const auto& occ = spin_quadruplets_[sq].occ;
        std::unordered_set<int> seen_kl;
        for (int u = 0; u < 4; ++u) {
            for (int v = u + 1; v < 4; ++v) {
                const int kl = i_j_to_ij_[occ[u]][occ[v]];
                if (kl == -1) continue;
                const int canon_kl = (occ[u] <= occ[v]) ? kl : ij_to_ji_[kl];
                if (seen_kl.insert(canon_kl).second && n_xpno_ro_[canon_kl] > 0) {
                    const size_t nx = static_cast<size_t>(n_xpno_ro_[canon_kl]);
                    xpno_pair_bank[canon_kl] += nx * nx * nx * nx;
                }
            }
        }
    }
    size_t xpno_pair_bank_max = 0;
    for (size_t kl = 0; kl < n_pairs; ++kl) {
        if (xpno_pair_bank[kl] == 0) continue;
        const size_t nx = static_cast<size_t>(n_xpno_ro_[kl]);
        xpno_pair_bank_max = std::max(xpno_pair_bank_max, xpno_pair_bank[kl] + 2 * nx * nx * nx * nx);
    }

    for (size_t ij = 0; ij < n_pairs; ++ij) {
        const size_t nlmo = lmopair_to_lmos_[ij].size();
        const size_t np = static_cast<size_t>(n_pno_[ij]);
        const size_t np2 = np * np, np4 = np2 * np2;
        const auto [i, j] = ij_to_i_j_[ij];
        const size_t n_dm = (i < j) ? 6 : 2;
        const size_t n_dl = (i < j) ? 6 : 2;
        delta_lm_memory += n_dm * np4 + n_dl * nlmo * nlmo * np2;
    }

    const size_t base_resident = ro_ccsdt_resident_memory_doubles_ + small_qno_ints + t4_r4_memory;
    constexpr double BYTES_TO_GB = 1.0e-9;

    xpno_threads_ro_ = static_cast<int>(nthreads);
    const char* title = "RO-DLPNO-CCSDTQ Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        const size_t qno_int_mem = disk_qno_integrals_ro_ ? 0 : large_qno_ints;
        const size_t xpno_mem = static_cast<size_t>(xpno_threads_ro_) * xpno_pair_bank_max;
        const size_t resident = base_resident + qno_int_mem;
        // R4 and T4 are packed together only during DIIS, after the residual contractions.
        const size_t diis_t4 = extrapolate_t4_ro_ ? t4_r4_memory : 0;
        const size_t r4_body_ws = delta_lm_memory + nthreads * residual_ws_per_thread;
        const size_t iter_peak = resident + ro_ccsdt_iteration_workspace_doubles_ +
                                 std::max({diis_t4, r4_body_ws, xpno_mem});

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Retained RO-CCSDT state & small QNO integrals",
                        (ro_ccsdt_resident_memory_doubles_ + small_qno_ints) * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Resident QNO 3-index integrals",
                        qno_int_mem * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Spin-resolved T4 and R4 tensors",
                        t4_r4_memory * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n",
                        ("kl-batched XPNO ladder peak (" + std::to_string(xpno_threads_ro_) + " threads)").c_str(),
                        xpno_mem * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Pair-PNO delta_L and delta_M banks",
                        delta_lm_memory * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "T4 and R4 DIIS packing",
                        diis_t4 * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n", "Estimated RO-LCCSDTQ iteration peak",
                        iter_peak * sizeof(double) * BYTES_TO_GB);
        outfile->Printf("    %-48s : %8.3f [GB]\n\n", "Total memory given", memory_ * BYTES_TO_GB);

        required_memory = iter_peak;
        if (!toggle_memory_ || required_memory * sizeof(double) <= 0.9 * memory_) break;

        if (!disk_qno_integrals_ro_) {
            outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
            outfile->Printf("    Enabling disk-backed QNO integrals (DLPNO_CCSDTQ_DISK_INTS)...\n");
            disk_qno_integrals_ro_ = true;
            title = "Updated RO-DLPNO-CCSDTQ Memory Requirements";
            continue;
        }
        if (xpno_threads_ro_ > 1 && xpno_pair_bank_max > 0 &&
            (resident + ro_ccsdt_iteration_workspace_doubles_ + xpno_mem) * sizeof(double) > 0.9 * memory_) {
            const double budget_words = 0.9 * memory_ / sizeof(double);
            const double base_words = static_cast<double>(resident + ro_ccsdt_iteration_workspace_doubles_);
            const int reduced = (budget_words > base_words)
                                    ? std::max(1, static_cast<int>((budget_words - base_words) / xpno_pair_bank_max))
                                    : 1;
            xpno_threads_ro_ = std::min(xpno_threads_ro_ - 1, reduced);
            outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
            outfile->Printf("    Capping kl-batched XPNO ladder concurrency to %d threads...\n", xpno_threads_ro_);
            title = "Updated RO-DLPNO-CCSDTQ Memory Requirements";
            continue;
        }
        if (extrapolate_t4_ro_) {
            outfile->Printf("    Disabling T4 DIIS extrapolation to reduce memory pressure...\n");
            extrapolate_t4_ro_ = false;
            continue;
        }
        outfile->Printf("  Warning: estimated RO-CCSDTQ peak still exceeds 90%% of available memory.\n");
        break;
    }
}

void RO_DLPNOCCSDTQ::ro_ccsdtq_compute_integrals() {
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());

    q_io_qno_ro_.clear();
    q_io_qno_ro_.resize(n_domains);
    q_iv_qno_ro_.clear();
    q_iv_qno_ro_.resize(n_domains);
    q_ov_qno_ro_.clear();
    q_ov_qno_ro_.resize(n_domains);
    q_vv_qno_ro_.clear();
    q_vv_qno_ro_.resize(n_domains);

    if (n_domains == 0) return;

    // Build shared spin-independent spatial DF 3-index integrals ONCE per spatial quadruplet domain q_dom,
    // mirroring closed-shell DLPNOCCSDTQ::compute_integrals() (Jiang 2026).
#pragma omp parallel for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const auto [p0, p1, p2, p3] = ijkl_to_i_j_k_l_ro_[q_dom];
        const std::array<int, 4> dom_occ = {p0, p1, p2, p3};

        const auto& ribfs_dom = lmoquadruplet_to_ribfs_ro_[q_dom];
        const auto& lmos_dom = lmoquadruplet_to_lmos_ro_[q_dom];
        const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
        const int naux = static_cast<int>(ribfs_dom.size());
        const int nlmo = static_cast<int>(lmos_dom.size());
        const int npao = static_cast<int>(paos_dom.size());
        const int nqno = n_qno_ro_[q_dom];
        if (nqno == 0) continue;

        std::stringstream q_ov_name, q_vv_name;
        q_ov_name << "RO (Q_ijkl | m a) " << q_dom;
        q_vv_name << "RO (Q_ijkl | a b) " << q_dom;

        std::array<Tensor<double, 2>, 4> q_io_raw, q_iv_pao;
        for (int a = 0; a < 4; ++a) {
            q_io_raw[a] = Tensor<double, 2>("q_io_raw", naux, nlmo);
            q_iv_pao[a] = Tensor<double, 2>("q_iv_pao", naux, npao);
        }
        Tensor<double, 3> q_ov_raw("q_ov_raw", naux, nlmo, nqno);
        Tensor<double, 3> q_vv_raw("q_vv_raw", naux, nqno, nqno);
        Tensor<double, 2> q_ov_tmp("q_ov_tmp", nlmo, npao);
        Tensor<double, 2> q_vv_tmp("q_vv_tmp", npao, npao);
        Tensor<double, 2> q_vv_half("q_vv_half", npao, nqno);

        for (int q_loc = 0; q_loc < naux; ++q_loc) {
            const int q = ribfs_dom[q_loc];
            const int centerq = ribasis_->function_to_center(q);
            const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
            const auto& pao_dense = riatom_to_paos_ext_dense_[centerq];
            const auto& pp_dense = riatom_to_pao_pairs_dense_[centerq];

            for (int a = 0; a < 4; ++a) {
                const int ia_c = lmo_dense[dom_occ[a]];
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    q_io_raw[a](q_loc, m_loc) = qij_[q](ia_c, lmo_dense[lmos_dom[m_loc]]);
                }
                for (int u_loc = 0; u_loc < npao; ++u_loc) {
                    q_iv_pao[a](q_loc, u_loc) = qia_[q](ia_c, pao_dense[paos_dom[u_loc]]);
                }
            }

            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                const int m_c = lmo_dense[lmos_dom[m_loc]];
                for (int u_loc = 0; u_loc < npao; ++u_loc) {
                    q_ov_tmp(m_loc, u_loc) = qia_[q](m_c, pao_dense[paos_dom[u_loc]]);
                }
            }
            auto q_ov_slice = q_ov_raw(q_loc, All, All);
            linear_algebra::gemm<false, false>(1.0, q_ov_tmp, X_qno_ro_[q_dom], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_loc = 0; u_loc < npao; ++u_loc) {
                const int u = paos_dom[u_loc];
                for (int v_loc = 0; v_loc < npao; ++v_loc) {
                    const int uv_idx = pp_dense[u][paos_dom[v_loc]];
                    if (uv_idx != -1) q_vv_tmp(u_loc, v_loc) = qab_[q](uv_idx);
                }
            }
            auto q_vv_slice = q_vv_raw(q_loc, All, All);
            linear_algebra::gemm<false, false>(1.0, q_vv_tmp, X_qno_ro_[q_dom], 0.0, &q_vv_half);
            linear_algebra::gemm<true, false>(1.0, X_qno_ro_[q_dom], q_vv_half, 0.0, &q_vv_slice);
        }

        auto metric_inv_sqrt = linear_algebra::pow(
            subtensor_rows_and_cols(full_metric_, ribfs_dom, ribfs_dom), -0.5, 1.0e-14);

        for (int a = 0; a < 4; ++a) {
            q_io_qno_ro_[q_dom][a] = Tensor<double, 2>("RO (Q | m i)", naux, nlmo);
            q_iv_qno_ro_[q_dom][a] = Tensor<double, 2>("RO (Q | i a)", naux, nqno);
        }
        Tensor<double, 3> q_ov_t(q_ov_name.str(), naux, nlmo, nqno);
        Tensor<double, 3> q_vv_t(q_vv_name.str(), naux, nqno, nqno);

        {
            cg::Graph metric_graph("ro_ccsdtq_df_metric_transform");
            {
                cg::CaptureGuard guard(metric_graph);
                for (int a = 0; a < 4; ++a) {
                    cg::einsum("Pm <- PQ ; Qm", &q_io_qno_ro_[q_dom][a], metric_inv_sqrt, q_io_raw[a]);
                    auto& q_iv_qno = metric_graph.scratch<double, 2>("q_iv_qno_" + std::to_string(a), naux, nqno);
                    cg::einsum("Qa <- Qu ; ua", &q_iv_qno, q_iv_pao[a], X_qno_ro_[q_dom]);
                    cg::einsum("Pa <- PQ ; Qa", &q_iv_qno_ro_[q_dom][a], metric_inv_sqrt, q_iv_qno);
                }
                cg::einsum("Pma <- PQ ; Qma", &q_ov_t, metric_inv_sqrt, q_ov_raw);
                cg::einsum("Pab <- PQ ; Qab", &q_vv_t, metric_inv_sqrt, q_vv_raw);
            }
            run_dlpno_graph(metric_graph);
        }

        if (disk_qno_integrals_ro_) {
            qno_ints_etn_ro_.write("qov_" + std::to_string(q_dom), q_ov_t);
            qno_ints_etn_ro_.write("qvv_" + std::to_string(q_dom), q_vv_t);
            q_ov_qno_ro_[q_dom] = Tensor<double, 3>(q_ov_name.str(), 0, 0, 0);
            q_vv_qno_ro_[q_dom] = Tensor<double, 3>(q_vv_name.str(), 0, 0, 0);
        } else {
            q_ov_qno_ro_[q_dom] = std::move(q_ov_t);
            q_vv_qno_ro_[q_dom] = std::move(q_vv_t);
        }
    }

    if (disk_qno_integrals_ro_) {
        qno_ints_etn_ro_.finish_writes_and_open_readers(nthread_ro_);
    }
}

void RO_DLPNOCCSDTQ::load_qia_qno_ro(int q_dom) {
    if (!disk_qno_integrals_ro_) return;
    qno_ints_etn_ro_.read("qov_" + std::to_string(q_dom), q_ov_qno_ro_[q_dom]);
}

void RO_DLPNOCCSDTQ::load_qab_qno_ro(int q_dom) {
    if (!disk_qno_integrals_ro_) return;
    qno_ints_etn_ro_.read("qvv_" + std::to_string(q_dom), q_vv_qno_ro_[q_dom]);
}

// Pair-domain delta_L and delta_M across all spin cases (open-shell analogue of Jiang 2026
// Eqs. (98)--(102) and SI Eqs. (S13),(S15)), eliminating O(N^10)/O(N^11) worst-case cost.
RO_DLPNOCCSDTQ::RODeltaLM RO_DLPNOCCSDTQ::ro_compute_delta_L_M() {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    prime_tensor_liveness_tokens(T_sq_ro_);
    prime_tensor_liveness_tokens(Qma_ij_);

    RODeltaLM out;
    for (int s = 0; s < 2; ++s) {
        out.dL_s_sss_ss[s].resize(n_pairs);
        out.dL_sb_ssb_ss[s].resize(n_pairs);
        out.dL_s_ssb_os[s].resize(n_pairs);
        out.dM_s_ss_sss[s].resize(n_pairs);
        out.dM_sb_ss_ssb[s].resize(n_pairs);
        out.dM_s_os_ssb[s].resize(n_pairs);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = static_cast<int>(lmopair_to_lmos_[ij].size());
        const int naux_ij = static_cast<int>(lmopair_to_ribfs_[ij].size());
        const int npno_ij = n_pno_[ij];
        if (npno_ij == 0) continue;

        const bool need_ss_0 = (i < j && j < naocc);
        const bool need_ss_1 = (i < j && j < nbocc);
        const bool need_os_0 = (i < naocc && j < nbocc);
        const bool need_os_1 = (i < nbocc && j < naocc);
        if (!need_ss_0 && !need_ss_1 && !need_os_0 && !need_os_1) continue;

        const std::array<bool, 2> need_ss = {need_ss_0, need_ss_1};
        const std::array<bool, 2> need_os = {need_os_0, need_os_1};
        for (int s = 0; s < 2; ++s) {
            if (need_ss[s]) {
                out.dL_s_sss_ss[s][ij] = Tensor<double, 4>("RO dL_sss", nlmo_ij, nlmo_ij, npno_ij, npno_ij);
                out.dL_s_sss_ss[s][ij].zero();
                out.dL_sb_ssb_ss[s][ij] = Tensor<double, 4>("RO dL_sb_ssb", nlmo_ij, nlmo_ij, npno_ij, npno_ij);
                out.dL_sb_ssb_ss[s][ij].zero();
                out.dM_s_ss_sss[s][ij] = Tensor<double, 4>("RO dM_sss", npno_ij, npno_ij, npno_ij, npno_ij);
                out.dM_s_ss_sss[s][ij].zero();
                out.dM_sb_ss_ssb[s][ij] = Tensor<double, 4>("RO dM_sb_ssb", npno_ij, npno_ij, npno_ij, npno_ij);
                out.dM_sb_ss_ssb[s][ij].zero();
            }
            if (need_os[s]) {
                out.dL_s_ssb_os[s][ij] = Tensor<double, 4>("RO dL_os", nlmo_ij, nlmo_ij, npno_ij, npno_ij);
                out.dL_s_ssb_os[s][ij].zero();
                out.dM_s_os_ssb[s][ij] = Tensor<double, 4>("RO dM_os", npno_ij, npno_ij, npno_ij, npno_ij);
                out.dM_s_os_ssb[s][ij].zero();
            }
        }

        // Load shared spatial (Q_ij | m a) ONCE per pair ij and stream g_mef = (m e | n f)
        Tensor<double, 3> q_qme_buf;
        const auto& q_qme = QIA_PNO(ij, q_qme_buf);

        // Cache QNO(q_dom) -> PNO(ij) overlaps across all neighbor quadruplets touched by pair ij
        std::unordered_map<int, Tensor<double, 2>> S_pno_qno_cache;
        auto get_S_pno_qno_view = [&](int q_dom) -> const Tensor<double, 2>& {
            auto it = S_pno_qno_cache.find(q_dom);
            if (it != S_pno_qno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_pno_[ij],
                subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[ij], lmoquadruplet_to_paos_ro_[q_dom]),
                X_qno_ro_[q_dom]);
            return S_pno_qno_cache.emplace(q_dom, std::move(S)).first->second;
        };

        Tensor<double, 3> g_mef_raw("RO g_mef", nlmo_ij, npno_ij, npno_ij);
        for (int n_loc = 0; n_loc < nlmo_ij; ++n_loc) {
            const int n = lmopair_to_lmos_[ij][n_loc];
            {
                TensorView<double, 2> q_n = q_qme(All, n_loc, All);
                cg::Graph gmef_graph("ro_ccsdtq_delta_l_m_g_mef");
                {
                    cg::CaptureGuard guard(gmef_graph);
                    cg::einsum("mef <- Qme ; Qf", &g_mef_raw, q_qme, q_n);
                }
                run_dlpno_graph(gmef_graph);
            }

            std::array<std::array<Tensor<double, 3>, 2>, 2> g_mef_spin;
            for (int sm = 0; sm < 2; ++sm) {
                for (int sn = 0; sn < 2; ++sn) {
                    if (sn == 1 && n >= nbocc) continue;
                    g_mef_spin[sm][sn] = mask_pno_g_mef(g_mef_raw, lmopair_to_lmos_[ij], nbocc, nsomo, sm, sn);
                }
            }

            // Fuse all dM/dL contractions and deduplicated 4-index T4 projections for this n_loc in ONE ComputeGraph
            std::deque<TensorView<double, 2>> g_ef_views;
            std::deque<TensorView<double, 3>> dL_views;
            std::unordered_map<int, Tensor<double, 4>*> proj_t4_in_graph;
            bool has_work = false;
            cg::Graph dlm_graph("ro_ccsdtq_delta_l_m_n");
            {
                cg::CaptureGuard guard(dlm_graph);
                auto get_proj_t4 = [&](int sq) -> const Tensor<double, 4>& {
                    auto it = proj_t4_in_graph.find(sq);
                    if (it != proj_t4_in_graph.end()) return *(it->second);
                    const int q_dom = spin_quadruplets_[sq].domain;
                    auto& T_p = emit_ro_project_4d(dlm_graph, T_sq_ro_[sq], get_S_pno_qno_view(q_dom),
                                                   n_qno_ro_[q_dom], npno_ij, "t4_" + std::to_string(sq));
                    proj_t4_in_graph.emplace(sq, &T_p);
                    return T_p;
                };

                // (A) Same-spin pairs (i < j): dL_s_sss_ss, dL_sb_ssb_ss, dM_s_ss_sss, dM_sb_ss_ssb
                for (int s = 0; s < 2; ++s) {
                    if (!need_ss[s]) continue;
                    const int sb = 1 - s;
                    const QuadrupleSpinCase qs_same = (s == 0) ? QuadrupleSpinCase::AAAA : QuadrupleSpinCase::BBBB;
                    const QuadrupleSpinCase qs_31 = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
                    const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

                    // dM_s_ss_sss and dM_sb_ss_ssb over m_loc
                    for (int m_loc = 0; m_loc < nlmo_ij; ++m_loc) {
                        const int m = lmopair_to_lmos_[ij][m_loc];
                        if (m < no_s && n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, m, n, i, j, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[s][s](m_loc, All, All));
                                cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_s_ss_sss[s][ij], sgn, g_ef_views.back(), T_p);
                            }
                        }
                        if (m < no_s && n < no_sb) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, m, i, j, n, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[s][sb](m_loc, All, All));
                                cg::einsum("eabc <- ef ; abcf", 1.0, &out.dM_s_ss_sss[s][ij], -sgn, g_ef_views.back(), T_p);
                            }
                        }
                        if (m < no_sb && n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j, m, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[sb][s](m_loc, All, All));
                                cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_sb_ss_ssb[s][ij], -sgn, g_ef_views.back(), T_p);
                            }
                        }
                        if (m < no_sb && n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, m, n, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, n, i, j, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[sb][sb](m_loc, All, All));
                                const char* spec = (s == 0) ? "eabc <- ef ; abfc" : "eabc <- ef ; fcab";
                                cg::einsum(cg::EinsumFormatString(spec), 1.0, &out.dM_sb_ss_ssb[s][ij], sgn, g_ef_views.back(), T_p);
                            }
                        }
                    }

                    // dL_s_sss_ss and dL_sb_ssb_ss over k_loc
                    for (int k_loc = 0; k_loc < nlmo_ij; ++k_loc) {
                        const int kk = lmopair_to_lmos_[ij][k_loc];
                        if (kk < no_s) {
                            TensorView<double, 3>* dL_k_ptr = nullptr;
                            if (n < no_s) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, n, i, j, kk, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    if (!dL_k_ptr) {
                                        dL_views.push_back(out.dL_s_sss_ss[s][ij](k_loc, All, All, All));
                                        dL_k_ptr = &dL_views.back();
                                    }
                                    cg::einsum("mab <- mef ; efab", 1.0, dL_k_ptr, -sgn, g_mef_spin[s][s], get_proj_t4(sq));
                                }
                            }
                            if (n < no_sb) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, kk, n, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    if (!dL_k_ptr) {
                                        dL_views.push_back(out.dL_s_sss_ss[s][ij](k_loc, All, All, All));
                                        dL_k_ptr = &dL_views.back();
                                    }
                                    cg::einsum("mab <- mef ; eabf", 1.0, dL_k_ptr, sgn, g_mef_spin[s][sb], get_proj_t4(sq));
                                }
                            }
                        }
                        if (kk < no_sb) {
                            TensorView<double, 3>* dL_k_ptr = nullptr;
                            if (n < no_s) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j, kk, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    if (!dL_k_ptr) {
                                        dL_views.push_back(out.dL_sb_ssb_ss[s][ij](k_loc, All, All, All));
                                        dL_k_ptr = &dL_views.back();
                                    }
                                    cg::einsum("mab <- mef ; fabe", 1.0, dL_k_ptr, sgn, g_mef_spin[sb][s], get_proj_t4(sq));
                                }
                            }
                            if (n < no_sb) {
                                const auto [sq, sgn] = (s == 0)
                                    ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, n, kk, naocc)
                                    : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, kk, i, j, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    if (!dL_k_ptr) {
                                        dL_views.push_back(out.dL_sb_ssb_ss[s][ij](k_loc, All, All, All));
                                        dL_k_ptr = &dL_views.back();
                                    }
                                    const char* spec = (s == 0) ? "mab <- mef ; abef" : "mab <- mef ; efab";
                                    cg::einsum(cg::EinsumFormatString(spec), 1.0, dL_k_ptr, -sgn, g_mef_spin[sb][sb], get_proj_t4(sq));
                                }
                            }
                        }
                    }
                }

                // (B) Opposite-spin pairs (i_s, j_sb): dM_s_os_ssb and dL_s_ssb_os
                for (int s = 0; s < 2; ++s) {
                    if (!need_os[s]) continue;
                    const int sb = 1 - s;
                    const QuadrupleSpinCase qs_31 = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
                    const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

                    for (int m_loc = 0; m_loc < nlmo_ij; ++m_loc) {
                        const int m = lmopair_to_lmos_[ij][m_loc];
                        if (m < no_s && n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, m, n, i, j, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[s][s](m_loc, All, All));
                                cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_s_os_ssb[s][ij], sgn, g_ef_views.back(), T_p);
                            }
                        }
                        if (m < no_s && n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, i, n, j, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, j, m, i, naocc);
                            if (sq != -1) {
                                has_work = true;
                                const auto& T_p = get_proj_t4(sq);
                                g_ef_views.push_back(g_mef_spin[s][sb](m_loc, All, All));
                                const char* spec = (s == 0) ? "eabc <- ef ; abfc" : "eabc <- ef ; fcab";
                                cg::einsum(cg::EinsumFormatString(spec), 1.0, &out.dM_s_os_ssb[s][ij], -sgn, g_ef_views.back(), T_p);
                            }
                        }
                    }

                    // dL_s_ssb_os on pair (i_s, j_sb) indexed by (j2_loc, m_loc, a_s, b_sb)
                    for (int j2_loc = 0; j2_loc < nlmo_ij; ++j2_loc) {
                        const int j2 = lmopair_to_lmos_[ij][j2_loc];
                        if (j2 >= no_s) continue;
                        TensorView<double, 3>* dL_j2_ptr = nullptr;
                        if (n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j2, j, naocc);
                            if (sq != -1) {
                                has_work = true;
                                if (!dL_j2_ptr) {
                                    dL_views.push_back(out.dL_s_ssb_os[s][ij](j2_loc, All, All, All));
                                    dL_j2_ptr = &dL_views.back();
                                }
                                cg::einsum("mab <- mef ; efab", 1.0, dL_j2_ptr, -sgn, g_mef_spin[s][s], get_proj_t4(sq));
                            }
                        }
                        if (n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j2, n, j, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, j, i, j2, naocc);
                            if (sq != -1) {
                                has_work = true;
                                if (!dL_j2_ptr) {
                                    dL_views.push_back(out.dL_s_ssb_os[s][ij](j2_loc, All, All, All));
                                    dL_j2_ptr = &dL_views.back();
                                }
                                const char* spec = (s == 0) ? "mab <- mef ; eafb" : "mab <- mef ; fbea";
                                cg::einsum(cg::EinsumFormatString(spec), 1.0, dL_j2_ptr, sgn, g_mef_spin[s][sb], get_proj_t4(sq));
                            }
                        }
                    }
                }
            }
            if (has_work) {
                run_dlpno_graph(dlm_graph);
            }
        }
    }

    return out;
}

void RO_DLPNOCCSDTQ::ro_add_t4_to_doubles_residual(
    std::array<std::vector<Tensor<double, 2>>, 3>& R_iajb,
    std::array<std::vector<Tensor<double, 2>>, 3>& Rn_iajb,
    std::array<std::vector<std::vector<Tensor<double, 2>>>, 3>& R_iajb_buffer) {
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());

    // Start from the full non-Brillouin RO-DLPNO-CCSDT doubles residual.
    RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajb(R_iajb, Rn_iajb, R_iajb_buffer);
    if (n_domains == 0) return;

    for (int ds = 0; ds < 3; ++ds) {
#pragma omp parallel for
        for (int thread = 0; thread < nthread_ro_; ++thread) {
            for (int ij = 0; ij < n_pairs; ++ij) R_iajb_buffer[ds][thread][ij].zero();
        }
    }

    // Spin-integrated T4 -> R2 contribution (analogue of Jiang 2026 Eq. (33)/(93)):
    //   R_{IJ}^{AB} += 1/4 sum_{MN,EF} <MN||EF> t_{IJMN}^{ABEF} = 1/2 sum_{MN,EF} (ME|NF) t_{IJMN}^{ABEF}.
    // Because each spin quadruplet is stored uniquely in canonical order with exact spin-group
    // antisymmetry, every one of the 6 pairs (u < v) with complement (x < y) scatters with
    // universal factor +1.0 across all 5 spin cases!
    constexpr std::array<std::array<int, 4>, 6> kPairs6 = {
        std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{0, 2, 1, 3},
        std::array<int, 4>{0, 3, 1, 2}, std::array<int, 4>{1, 2, 0, 3},
        std::array<int, 4>{1, 3, 0, 2}, std::array<int, 4>{2, 3, 0, 1}};
    constexpr std::array<const char*, 6> kPairSpecs = {
        "ab <- abcd ; cd", "ac <- abcd ; bd", "ad <- abcd ; bc",
        "bc <- abcd ; ad", "bd <- abcd ; ac", "cd <- abcd ; ab"};

#pragma omp parallel for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const int nqno = n_qno_ro_[q_dom];
        if (nqno == 0) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Fuse all 16 spatial (p_x e | p_y f) builds and all T4 -> R2 contractions per shared domain q_dom
        struct R2ScatterEntry {
            int uv, vu, su, sv;
            Tensor<double, 2> R_uv_qno;
        };
        std::vector<R2ScatterEntry> scatter_entries;
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            const auto& meta = spin_quadruplets_[sq];
            const auto spins = quad_spin_slots(meta.spin);
            const auto& occ = meta.occ;
            for (int p = 0; p < 6; ++p) {
                const int u = kPairs6[p][0], v = kPairs6[p][1];
                const int ou = occ[u], ov = occ[v];
                const int uv = i_j_to_ij_[ou][ov];
                const int vu = i_j_to_ij_[ov][ou];
                if (uv == -1 || i_j_to_ij_strong_[ou][ov] == -1) continue;
                scatter_entries.push_back({uv, vu, spins[u], spins[v], Tensor<double, 2>("R_uv_qno", nqno, nqno)});
            }
        }
        if (scatter_entries.empty()) continue;

        {
            cg::Graph t4_r2_graph("ro_ccsdtq_t4_to_r2");
            std::array<Tensor<double, 2>*, 16> K_ovov_ptrs{};
            {
                cg::CaptureGuard guard(t4_r2_graph);
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        auto& K_ab = t4_r2_graph.scratch<double, 2>(
                            "K_ovov_" + std::to_string(a * 4 + b), nqno, nqno);
                        cg::einsum("ef <- Qe ; Qf", &K_ab, q_iv_qno_ro_[q_dom][a], q_iv_qno_ro_[q_dom][b]);
                        K_ovov_ptrs[a * 4 + b] = &K_ab;
                    }
                }
                size_t entry_idx = 0;
                for (const int sq : domain_to_spin_quads_[q_dom]) {
                    const auto& meta = spin_quadruplets_[sq];
                    const auto& occ = meta.occ;
                    const auto& pos = meta.dom_pos;
                    const Tensor<double, 4>& T4 = T_sq_ro_[sq];
                    for (int p = 0; p < 6; ++p) {
                        const int u = kPairs6[p][0], v = kPairs6[p][1];
                        const int x = kPairs6[p][2], y = kPairs6[p][3];
                        const int ou = occ[u], ov = occ[v];
                        if (i_j_to_ij_[ou][ov] == -1 || i_j_to_ij_strong_[ou][ov] == -1) continue;
                        cg::einsum(cg::EinsumFormatString(kPairSpecs[p]), 0.0, &scatter_entries[entry_idx++].R_uv_qno, 1.0, T4,
                                   *K_ovov_ptrs[pos[x] * 4 + pos[y]]);
                    }
                }
            }
            run_dlpno_graph(t4_r2_graph);
        }

        std::unordered_map<int, Tensor<double, 2>> S_pno_cache;
        for (const auto& entry : scatter_entries) {
            auto it = S_pno_cache.find(entry.uv);
            if (it == S_pno_cache.end()) {
                auto S = tensor_overlap(
                    X_qno_ro_[q_dom],
                    subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_ro_[q_dom], lmopair_to_paos_[entry.uv]),
                    X_pno_[entry.uv]);
                it = S_pno_cache.emplace(entry.uv, std::move(S)).first;
            }
            auto R_uv_pno = tensor_project(it->second, entry.R_uv_qno, true, "R_uv_pno");

            if (entry.su == entry.sv) {
                const int ds = (entry.su == 0) ? 0 : 2;  // AA or BB
                linear_algebra::axpy(1.0, R_uv_pno, &R_iajb_buffer[ds][thread][entry.uv]);
                if (entry.vu != -1) {
                    cg::permute("ba <- ab", 1.0, &R_iajb_buffer[ds][thread][entry.vu], 1.0, R_uv_pno);
                }
            } else if (entry.su == 0 && entry.sv == 1) {
                linear_algebra::axpy(1.0, R_uv_pno, &R_iajb_buffer[1][thread][entry.uv]);
            } else {  // su == 1, sv == 0
                if (entry.vu != -1) {
                    cg::permute("ba <- ab", 1.0, &R_iajb_buffer[1][thread][entry.vu], 1.0, R_uv_pno);
                }
            }
        }
    }

    // Flush thread-local buffers into strong-pair R_iajb and re-enforce spin masks
    constexpr std::array<DoubleSpinCase, 3> kDoubleSpins = {
        DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        for (int ds = 0; ds < 3; ++ds) {
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                linear_algebra::axpy(1.0, R_iajb_buffer[ds][thread][ij], &R_iajb[ds][ij]);
            }
        }
    }
    for (const DoubleSpinCase ds_enum : kDoubleSpins) {
        double_spin_enforcer(R_iajb[static_cast<int>(ds_enum)], ds_enum);
    }
}

void RO_DLPNOCCSDTQ::ro_add_t4_to_triples_residual(std::array<std::vector<Tensor<double, 3>>, 4>& R_iajbkc) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_triplets = static_cast<int>(ijk_to_i_j_k_ro_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};

    // Start from the full non-Brillouin RO-DLPNO-CCSDT triples residual.
    RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajbkc(R_iajbkc);
    if (spin_quadruplets_.empty()) return;
    prime_tensor_liveness_tokens(T_sq_ro_);

    // Spin-integrated T4 -> R3 (analogue of Jiang 2026 Eq. (35) and Eqs. (94)--(96)):
    //   R_{IJK}^{ABC} += sum_{ME} F_tilde_{ME} t_{IJKM}^{ABCE}
    //                  + 1/2 P(A/BC) sum_{MEF} <AM||EF>_t1 t_{IJKM}^{EFBC}
    //                  + 1/2 P(I/JK) sum_{MNE} <MN||IE>_t1 t_{MNJK}^{EABC}
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_triplets; ++ijk_sorted) {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const int ntno = n_tno_ro_[ijk];
        if (ntno == 0) continue;

        bool any_active = false;
        for (int ts = 0; ts < 4; ++ts) any_active |= active_ijk_spin_[ts][ijk];
        if (!any_active) continue;

        const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const std::array<int, 3> ijk_occ = {i, j, k};
        const auto& lmos_ijk = lmotriplet_to_lmos_ro_[ijk];
        const auto& paos_ijk = lmotriplet_to_paos_ro_[ijk];
        const int nlmo = static_cast<int>(lmos_ijk.size());
        const int naux = static_cast<int>(lmotriplet_to_ribfs_ro_[ijk].size());
        const int ntno_ext = ntno - nsomo;

        if (disk_ints_ro_) {
            load_qia_tno_ro(ijk);
            load_qab_tno_ro(ijk);
        }

        // Step 0: Build spin-dependent T1-dressed DF integrals and F_me[s] ONCE per triplet ijk
        std::array<Tensor<double, 3>, 2> q_ov_s, q_vv_t1;
        std::array<std::array<Tensor<double, 2>, 3>, 2> q_io_t1;
        std::array<std::array<Tensor<double, 1>, 3>, 2> T_o_spin;
        std::array<Tensor<double, 2>, 2> F_me;
        const std::array<const Tensor<double, 2>*, 3> q_io_src = {&q_io_ro_[ijk], &q_jo_ro_[ijk], &q_ko_ro_[ijk]};

        std::array<int, 3> occ_pos{};
        for (int idx = 0; idx < 3; ++idx) {
            occ_pos[idx] = static_cast<int>(std::find(lmos_ijk.begin(), lmos_ijk.end(), ijk_occ[idx]) - lmos_ijk.begin());
        }

        for (int s = 0; s < 2; ++s) {
            q_ov_s[s] = q_ov_ro_[ijk];
            q_vv_t1[s] = q_vv_ro_[ijk];
            for (int idx = 0; idx < 3; ++idx) {
                q_io_t1[s][idx] = *q_io_src[idx];
                T_o_spin[s][idx] = Tensor<double, 1>("RO T_o", ntno);
                ::memcpy(T_o_spin[s][idx].data(), &T_n_ijk_spin_[s][ijk](occ_pos[idx], 0), ntno * sizeof(double));
            }
            F_me[s] = tensor_gemm<false, false>(
                subtensor_rows_and_cols(F_lmo_pao_spin[s], lmos_ijk, paos_ijk),
                X_tno_ro_[ijk], "RO F_me");
        }

        {
            cg::Graph prep("ro_ccsdtq_t4_to_r3_prep");
            {
                cg::CaptureGuard guard(prep);
                auto& gamma_Q = prep.scratch<double, 1>("gamma_Q", naux);
                cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov_ro_[ijk], T_n_ijk_spin_[0][ijk]);
                cg::einsum("Q <- Qme ; me", 1.0, &gamma_Q, 1.0, q_ov_ro_[ijk], T_n_ijk_spin_[1][ijk]);

                for (int s = 0; s < 2; ++s) {
                    for (int idx = 0; idx < 3; ++idx) {
                        cg::einsum("Qm <- Qme ; e", 1.0, &q_io_t1[s][idx], 1.0, q_ov_ro_[ijk], T_o_spin[s][idx]);
                    }
                    cg::einsum("Qab <- Qmb ; ma", 1.0, &q_vv_t1[s], -1.0, q_ov_ro_[ijk], T_n_ijk_spin_[s][ijk]);
                    cg::einsum("me <- Qme ; Q", 1.0, &F_me[s], 1.0, q_ov_ro_[ijk], gamma_Q);
                    auto& F_K = prep.scratch<double, 3>("F_K_" + std::to_string(s), naux, nlmo, nlmo);
                    cg::einsum("Qmn <- Qme ; ne", &F_K, q_ov_ro_[ijk], T_n_ijk_spin_[s][ijk]);
                    cg::einsum("me <- Qmn ; Qne", 1.0, &F_me[s], -1.0, F_K, q_ov_ro_[ijk]);
                }
            }
            run_dlpno_graph(prep);
        }

        // Mask T1-dressed triplet intermediates on forbidden SOMO slots
        if (nsomo > 0) {
            for (int q = 0; q < naux; ++q) {
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    if (lmos_ijk[m_loc] >= nbocc) {
                        std::memset(&q_ov_s[1](q, m_loc, 0), 0, static_cast<size_t>(ntno) * sizeof(double));
                        for (int idx = 0; idx < 3; ++idx) q_io_t1[1][idx](q, m_loc) = 0.0;
                    }
                    std::memset(&q_ov_s[0](q, m_loc, ntno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                }
                for (int a = 0; a < ntno; ++a) {
                    if (a >= ntno_ext) {
                        std::memset(&q_vv_t1[0](q, a, 0), 0, static_cast<size_t>(ntno) * sizeof(double));
                    } else {
                        std::memset(&q_vv_t1[0](q, a, ntno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                    }
                }
            }
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                if (lmos_ijk[m_loc] >= nbocc) {
                    std::memset(&F_me[1](m_loc, 0), 0, static_cast<size_t>(ntno) * sizeof(double));
                }
                std::memset(&F_me[0](m_loc, ntno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
            }
            for (int idx = 0; idx < 3; ++idx) {
                if (ijk_occ[idx] >= nbocc) q_io_t1[1][idx].zero();
            }
        }

        // Build K_ooov[s1][s2][idx](m, n, e) = (m i_idx | n e)_t1^{s1, s2}
        // and K_vvov[s1][s2](m, f, a, e) = (a e | m f)_t1^{s1, s2}
        std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> K_ooov;
        std::array<std::array<Tensor<double, 4>, 2>, 2> K_vvov;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int idx = 0; idx < 3; ++idx) {
                    K_ooov[s1][s2][idx] = Tensor<double, 3>("RO K_ooov", nlmo, nlmo, ntno);
                }
                K_vvov[s1][s2] = Tensor<double, 4>("RO K_vvov", nlmo, ntno, ntno, ntno);
            }
        }
        {
            cg::Graph ints_graph("ro_ccsdtq_t4_to_r3_integrals");
            {
                cg::CaptureGuard guard(ints_graph);
                for (int s1 = 0; s1 < 2; ++s1) {
                    for (int s2 = 0; s2 < 2; ++s2) {
                        for (int idx = 0; idx < 3; ++idx) {
                            cg::einsum("mne <- Qm ; Qne", &K_ooov[s1][s2][idx], q_io_t1[s1][idx], q_ov_s[s2]);
                        }
                        cg::einsum("mfae <- Qmf ; Qae", &K_vvov[s1][s2], q_ov_s[s2], q_vv_t1[s1]);
                    }
                }
            }
            run_dlpno_graph(ints_graph);
        }

        std::unordered_map<int, Tensor<double, 2>> S_tno_qno_cache;
        auto get_S_tno_qno_view = [&](int q_dom) -> const Tensor<double, 2>& {
            auto it = S_tno_qno_cache.find(q_dom);
            if (it != S_tno_qno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_tno_ro_[ijk],
                subtensor_rows_and_cols(S_pao_, paos_ijk, lmoquadruplet_to_paos_ro_[q_dom]),
                X_qno_ro_[q_dom]);
            return S_tno_qno_cache.emplace(q_dom, std::move(S)).first->second;
        };

        // (1) Same-spin R3: AAA (s = 0) and BBB (s = 1)
        for (int s = 0; s < 2; ++s) {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const int ts = static_cast<int>(spin_sss);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int sb = 1 - s;
            const QuadrupleSpinCase qs_same = (s == 0) ? QuadrupleSpinCase::AAAA : QuadrupleSpinCase::BBBB;
            const QuadrupleSpinCase qs_mix = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
            const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

            TensorView<double, 3> R_dst(R_iajbkc[ts][ijk].data(), Dim<3>{ntno, ntno, ntno});
            std::deque<TensorView<double, 1>> f_views, ko_views;
            std::deque<TensorView<double, 3>> kv_views;
            std::unordered_map<int, Tensor<double, 4>*> proj_t4_in_graph;
            bool has_work = false;

            Tensor<double, 3> R3_inc("R3_inc", ntno, ntno, ntno);
            R3_inc.zero();
            cg::Graph r3_ss_graph("ro_ccsdtq_t4_to_r3_ss");
            int tid = 0;
            {
                cg::CaptureGuard guard(r3_ss_graph);
                auto get_proj_t4 = [&](int sq) -> const Tensor<double, 4>& {
                    auto it = proj_t4_in_graph.find(sq);
                    if (it != proj_t4_in_graph.end()) return *(it->second);
                    const int q_dom = spin_quadruplets_[sq].domain;
                    auto& T_p = emit_ro_project_4d(r3_ss_graph, T_sq_ro_[sq], get_S_tno_qno_view(q_dom),
                                                   n_qno_ro_[q_dom], ntno, "t4_" + std::to_string(sq));
                    proj_t4_in_graph.emplace(sq, &T_p);
                    return T_p;
                };

                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    const int m = lmos_ijk[m_loc];
                    if (m < no_s) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, i, j, k, m, naocc);
                        if (sq != -1) {
                            has_work = true;
                            const auto& T4 = get_proj_t4(sq);
                            f_views.push_back(F_me[s](m_loc, All));
                            kv_views.push_back(K_vvov[s][s](m_loc, All, All, All));
                            cg::einsum("abc <- e ; abce", 1.0, &R3_inc, sgn, f_views.back(), T4);
                            auto& tmp3 = r3_ss_graph.scratch<double, 3>("tmp3_" + std::to_string(tid++), ntno, ntno, ntno);
                            cg::einsum("abc <- fae ; efbc", &tmp3, kv_views.back(), T4);
                            add_perm_a_bc(R3_inc, tmp3, sgn);
                        }
                    }
                    if (m < no_sb) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_mix, i, j, k, m, naocc);
                        if (sq != -1) {
                            has_work = true;
                            const auto& T4 = get_proj_t4(sq);
                            f_views.push_back(F_me[sb](m_loc, All));
                            kv_views.push_back(K_vvov[s][sb](m_loc, All, All, All));
                            cg::einsum("abc <- e ; abce", 1.0, &R3_inc, sgn, f_views.back(), T4);
                            auto& tmp3 = r3_ss_graph.scratch<double, 3>("tmp3_" + std::to_string(tid++), ntno, ntno, ntno);
                            cg::einsum("abc <- fae ; ebcf", &tmp3, kv_views.back(), T4);
                            add_perm_a_bc(R3_inc, tmp3, sgn);
                        }
                    }
                }

                constexpr std::array<std::array<int, 3>, 3> cyc3 = {
                    std::array<int, 3>{0, 1, 2}, std::array<int, 3>{1, 0, 2}, std::array<int, 3>{2, 1, 0}};
                constexpr std::array<double, 3> cyc3_sgn = {+1.0, -1.0, -1.0};

                for (int c = 0; c < 3; ++c) {
                    const int idx_free = cyc3[c][0];
                    const int p1 = ijk_occ[cyc3[c][1]], p2 = ijk_occ[cyc3[c][2]];
                    const double c_sgn = cyc3_sgn[c];

                    for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                        const int m = lmos_ijk[m_loc];
                        if (m >= no_s) continue;
                        for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                            const int n = lmos_ijk[n_loc];
                            if (n < no_s) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, m, n, p1, p2, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    ko_views.push_back(K_ooov[s][s][idx_free](m_loc, n_loc, All));
                                    cg::einsum("abc <- e ; eabc", 1.0, &R3_inc, c_sgn * sgn, ko_views.back(), get_proj_t4(sq));
                                }
                            }
                            if (n < no_sb) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_mix, m, p1, p2, n, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    ko_views.push_back(K_ooov[s][sb][idx_free](m_loc, n_loc, All));
                                    cg::einsum("abc <- e ; abce", 1.0, &R3_inc, -c_sgn * sgn, ko_views.back(), get_proj_t4(sq));
                                }
                            }
                        }
                    }
                }
                if (has_work) {
                    cg::permute("abc <- abc", 1.0, &R_dst, 1.0, R3_inc);
                }
            }
            if (has_work) {
                run_dlpno_graph(r3_ss_graph);
            }
            antisymmetrize_ro_t3(R_iajbkc[ts][ijk], spin_sss);
            triples_spin_enforcer(R_iajbkc[ts][ijk], spin_sss, i, j, k);
        }

        // (2) Mixed-spin R3: AAB (s = 0) and BBA (s = 1)
        for (int s = 0; s < 2; ++s) {
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const int ts = static_cast<int>(spin_ssb);
            if (!active_ijk_spin_[ts][ijk]) continue;

            const int sb = 1 - s;
            const QuadrupleSpinCase qs_31 = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
            const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

            TensorView<double, 3> R_dst(R_iajbkc[ts][ijk].data(), Dim<3>{ntno, ntno, ntno});
            std::deque<TensorView<double, 1>> f_views, ko_views;
            std::deque<TensorView<double, 3>> kv_views;
            std::unordered_map<int, Tensor<double, 4>*> proj_t4_in_graph;
            bool has_work = false;

            Tensor<double, 3> R3_inc("R3_mix_inc", ntno, ntno, ntno);
            R3_inc.zero();
            cg::Graph r3_mix_graph("ro_ccsdtq_t4_to_r3_mix");
            int tid = 0;
            {
                cg::CaptureGuard guard(r3_mix_graph);
                auto get_proj_t4 = [&](int sq) -> const Tensor<double, 4>& {
                    auto it = proj_t4_in_graph.find(sq);
                    if (it != proj_t4_in_graph.end()) return *(it->second);
                    const int q_dom = spin_quadruplets_[sq].domain;
                    auto& T_p = emit_ro_project_4d(r3_mix_graph, T_sq_ro_[sq], get_S_tno_qno_view(q_dom),
                                                   n_qno_ro_[q_dom], ntno, "t4_" + std::to_string(sq));
                    proj_t4_in_graph.emplace(sq, &T_p);
                    return T_p;
                };

                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    const int m = lmos_ijk[m_loc];
                    if (m < no_s) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, m, k, naocc);
                        if (sq != -1) {
                            has_work = true;
                            const auto& T4 = get_proj_t4(sq);
                            f_views.push_back(F_me[s](m_loc, All));
                            kv_views.push_back(K_vvov[s][s](m_loc, All, All, All));
                            auto& k_ss = kv_views.back();
                            kv_views.push_back(K_vvov[sb][s](m_loc, All, All, All));
                            auto& k_sbs = kv_views.back();
                            cg::einsum("abc <- e ; abec", 1.0, &R3_inc, sgn, f_views.back(), T4);
                            auto& tmp3 = r3_mix_graph.scratch<double, 3>("tmp3_" + std::to_string(tid++), ntno, ntno, ntno);
                            cg::einsum("abc <- fae ; efbc", &tmp3, k_ss, T4);
                            add_perm_ab(R3_inc, tmp3, -sgn);
                            cg::einsum("abc <- fce ; abfe", 1.0, &R3_inc, sgn, k_sbs, T4);
                        }
                    }
                    if (m < no_sb) {
                        const auto [sq, sgn] = (s == 0)
                            ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, k, m, naocc)
                            : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, k, m, i, j, naocc);
                        if (sq != -1) {
                            has_work = true;
                            const auto& T4 = get_proj_t4(sq);
                            f_views.push_back(F_me[sb](m_loc, All));
                            kv_views.push_back(K_vvov[s][sb](m_loc, All, All, All));
                            auto& k_ssb = kv_views.back();
                            kv_views.push_back(K_vvov[sb][sb](m_loc, All, All, All));
                            auto& k_sbsb = kv_views.back();
                            const char* spec_f = (s == 0) ? "abc <- e ; abce" : "abc <- e ; ceab";
                            const char* spec_v1 = (s == 0) ? "abc <- fae ; ebfc" : "abc <- fae ; fceb";
                            const char* spec_v2 = (s == 0) ? "abc <- fce ; abef" : "abc <- fce ; efab";
                            cg::einsum(cg::EinsumFormatString(spec_f), 1.0, &R3_inc, sgn, f_views.back(), T4);
                            auto& tmp3 = r3_mix_graph.scratch<double, 3>("tmp3_" + std::to_string(tid++), ntno, ntno, ntno);
                            cg::einsum(cg::EinsumFormatString(spec_v1), &tmp3, k_ssb, T4);
                            add_perm_ab(R3_inc, tmp3, -sgn);
                            cg::einsum(cg::EinsumFormatString(spec_v2), 1.0, &R3_inc, sgn, k_sbsb, T4);
                        }
                    }
                }

                // K_ooov: P(i, j) on the two s-spin orbitals
                constexpr std::array<std::array<int, 2>, 2> pair2 = {
                    std::array<int, 2>{0, 1}, std::array<int, 2>{1, 0}};
                constexpr std::array<double, 2> pair2_sgn = {+1.0, -1.0};

                for (int c = 0; c < 2; ++c) {
                    const int idx_free = pair2[c][0];
                    const int p_other = ijk_occ[pair2[c][1]];
                    const double p_sgn = pair2_sgn[c];

                    for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                        const int m = lmos_ijk[m_loc];
                        if (m >= no_s) continue;
                        for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                            const int n = lmos_ijk[n_loc];
                            if (n < no_s) {
                                const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, m, n, p_other, k, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    ko_views.push_back(K_ooov[s][s][idx_free](m_loc, n_loc, All));
                                    cg::einsum("abc <- e ; eabc", 1.0, &R3_inc, p_sgn * sgn, ko_views.back(), get_proj_t4(sq));
                                }
                            }
                            if (n < no_sb) {
                                const auto [sq, sgn] = (s == 0)
                                    ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, p_other, n, k, naocc)
                                    : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, k, m, p_other, naocc);
                                if (sq != -1) {
                                    has_work = true;
                                    ko_views.push_back(K_ooov[s][sb][idx_free](m_loc, n_loc, All));
                                    const char* spec = (s == 0) ? "abc <- e ; abec" : "abc <- e ; ecab";
                                    cg::einsum(cg::EinsumFormatString(spec), 1.0, &R3_inc, -p_sgn * sgn, ko_views.back(), get_proj_t4(sq));
                                }
                            }
                        }
                    }
                }

                // K_ooov: k_sb slot (idx = 2)
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    const int m = lmos_ijk[m_loc];
                    if (m >= no_sb) continue;
                    for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                        const int n = lmos_ijk[n_loc];
                        if (n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, m, n, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, n, i, j, naocc);
                            if (sq != -1) {
                                has_work = true;
                                ko_views.push_back(K_ooov[sb][sb][2](m_loc, n_loc, All));
                                const char* spec = (s == 0) ? "abc <- e ; abec" : "abc <- e ; ecab";
                                cg::einsum(cg::EinsumFormatString(spec), 1.0, &R3_inc, sgn, ko_views.back(), get_proj_t4(sq));
                            }
                        }
                        if (n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, n, m, naocc);
                            if (sq != -1) {
                                has_work = true;
                                ko_views.push_back(K_ooov[sb][s][2](m_loc, n_loc, All));
                                cg::einsum("abc <- e ; eabc", 1.0, &R3_inc, -sgn, ko_views.back(), get_proj_t4(sq));
                            }
                        }
                    }
                }
                if (has_work) {
                    cg::permute("abc <- abc", 1.0, &R_dst, 1.0, R3_inc);
                }
            }
            if (has_work) {
                run_dlpno_graph(r3_mix_graph);
            }
            antisymmetrize_ro_t3(R_iajbkc[ts][ijk], spin_ssb);
            triples_spin_enforcer(R_iajbkc[ts][ijk], spin_ssb, i, j, k);
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
    }
}

void RO_DLPNOCCSDTQ::ro_compute_quadruples_residual(std::vector<Tensor<double, 4>>& R_sq) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};

    if (n_domains == 0) return;

    prime_tensor_liveness_tokens(T_sq_ro_);
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T_iajbkc_spin_[ts]);
    prime_tensor_liveness_tokens(q_ov_qno_ro_);
    prime_tensor_liveness_tokens(q_vv_qno_ro_);

    // Precompute pair-domain delta_L and delta_M across all spin cases (Jiang 2026 Eqs. (98)--(102)).
    const RODeltaLM delta_lm = ro_compute_delta_L_M();
    for (int s = 0; s < 2; ++s) {
        prime_tensor_liveness_tokens(delta_lm.dL_s_sss_ss[s]);
        prime_tensor_liveness_tokens(delta_lm.dL_sb_ssb_ss[s]);
        prime_tensor_liveness_tokens(delta_lm.dL_s_ssb_os[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_s_ss_sss[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_sb_ss_ssb[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_s_os_ssb[s]);
    }

    // Deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)):
    // each canon_kl projects its needed neighbor T_sq into XPNO(canon_kl) ONCE
    // and frees the bank immediately when canon_kl completes.
    struct ROXpnoTask {
        int target_sq;
        std::vector<std::pair<int, double>> terms;
    };
    std::vector<std::vector<ROXpnoTask>> xpno_tasks(n_pairs);
    std::vector<std::mutex> xpno_task_locks(n_pairs);

#pragma omp parallel for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const auto [p0, p1, p2, p3] = ijkl_to_i_j_k_l_ro_[q_dom];
        const std::array<int, 4> dom_occ = {p0, p1, p2, p3};
        const auto& lmos_dom = lmoquadruplet_to_lmos_ro_[q_dom];
        const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
        const int nlmo = static_cast<int>(lmos_dom.size());
        const int naux = static_cast<int>(lmoquadruplet_to_ribfs_ro_[q_dom].size());
        const int nqno = n_qno_ro_[q_dom];
        if (nqno == 0) continue;
        const int nqno_ext = nqno - nsomo;

        if (disk_qno_integrals_ro_) {
            load_qia_qno_ro(q_dom);
            load_qab_qno_ro(q_dom);
        }

        const Tensor<double, 3>& q_ov = q_ov_qno_ro_[q_dom];
        const Tensor<double, 3>& q_vv = q_vv_qno_ro_[q_dom];

        std::array<int, 4> dom_lmo_pos{};
        for (int a = 0; a < 4; ++a) {
            dom_lmo_pos[a] = static_cast<int>(std::find(lmos_dom.begin(), lmos_dom.end(), dom_occ[a]) - lmos_dom.begin());
        }

        // => STEP 1: T1-dress DF integrals and spin Fock matrices ONCE per shared spatial domain <= //
        std::array<Tensor<double, 3>, 2> q_ov_s, q_vv_t1;
        std::array<std::array<Tensor<double, 2>, 4>, 2> q_io_t1, q_iv_t1;
        std::array<std::array<Tensor<double, 1>, 4>, 2> T_o_spin;
        std::array<Tensor<double, 2>, 2> F_me, F_ae;
        std::array<std::array<Tensor<double, 1>, 4>, 2> F_mi;

        for (int s = 0; s < 2; ++s) {
            q_ov_s[s] = q_ov;
            q_vv_t1[s] = q_vv;
            for (int a = 0; a < 4; ++a) {
                q_io_t1[s][a] = q_io_qno_ro_[q_dom][a];
                q_iv_t1[s][a] = q_iv_qno_ro_[q_dom][a];
                T_o_spin[s][a] = Tensor<double, 1>("RO T_o", nqno);
                ::memcpy(T_o_spin[s][a].data(), &T_m_qno_spin_[s][q_dom](dom_lmo_pos[a], 0), nqno * sizeof(double));

                F_mi[s][a] = Tensor<double, 1>("RO F_mi", nlmo);
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    F_mi[s][a](m_loc) = (*F_lmo_spin[s])(lmos_dom[m_loc], dom_occ[a]);
                }
            }
            F_me[s] = tensor_gemm<false, false>(
                subtensor_rows_and_cols(F_lmo_pao_spin[s], lmos_dom, paos_dom), X_qno_ro_[q_dom], "RO F_me");
            F_ae[s] = F_qno_spin_[s][q_dom];
        }

        {
            cg::Graph dress_graph("ro_ccsdtq_qno_t1_dressing_and_fock");
            {
                cg::CaptureGuard guard(dress_graph);
                auto& gamma_Q = dress_graph.scratch<double, 1>("gamma_Q", naux);
                cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_m_qno_spin_[0][q_dom]);
                cg::einsum("Q <- Qme ; me", 1.0, &gamma_Q, 1.0, q_ov, T_m_qno_spin_[1][q_dom]);

                for (int s = 0; s < 2; ++s) {
                    const Tensor<double, 2>& T_m = T_m_qno_spin_[s][q_dom];
                    // Dress 3-index DF integrals for spin s
                    for (int a = 0; a < 4; ++a) {
                        cg::einsum("Qm <- Qme ; e", 1.0, &q_io_t1[s][a], 1.0, q_ov, T_o_spin[s][a]);
                    }
                    cg::einsum("Qab <- Qmb ; ma", 1.0, &q_vv_t1[s], -1.0, q_ov, T_m);
                    for (int a = 0; a < 4; ++a) {
                        // B_ai^{Q,s} = B_ai^Q + B_ae^{Q,s,t1} t_i^{e,s} - t_m^{a,s} B_mi^Q
                        //            = B_ai^Q + (B_ae - t_m^a B_me) t_i^e - t_m^a B_mi
                        //            = B_ai^Q + B_ae^{Q,s,t1} t_i^e - t_m^a B_mi^Q (exact!)
                        cg::einsum("Qa <- Qae ; e", 1.0, &q_iv_t1[s][a], 1.0, q_vv_t1[s], T_o_spin[s][a]);
                        cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1[s][a], -1.0, q_io_qno_ro_[q_dom][a], T_m);
                    }

                    // Dress spin Fock matrices: F_bar = F + J(gamma_Q) - K(T_m^s), then free-index dress
                    auto& F_K_om = dress_graph.scratch<double, 3>("F_K_om_" + std::to_string(s), naux, nlmo, nlmo);
                    cg::einsum("Qmn <- Qme ; ne", &F_K_om, q_ov, T_m);
                    cg::einsum("me <- Qme ; Q", 1.0, &F_me[s], 1.0, q_ov, gamma_Q);
                    cg::einsum("me <- Qmn ; Qne", 1.0, &F_me[s], -1.0, F_K_om, q_ov);

                    for (int a = 0; a < 4; ++a) {
                        cg::einsum("m <- Qm ; Q", 1.0, &F_mi[s][a], 1.0, q_io_qno_ro_[q_dom][a], gamma_Q);
                        cg::einsum("m <- Qmn ; Qn", 1.0, &F_mi[s][a], -1.0, F_K_om, q_io_qno_ro_[q_dom][a]);
                        cg::einsum("m <- me ; e", 1.0, &F_mi[s][a], 1.0, F_me[s], T_o_spin[s][a]);
                    }

                    auto& F_K_vm = dress_graph.scratch<double, 3>("F_K_vm_" + std::to_string(s), naux, nqno, nlmo);
                    cg::einsum("Qam <- Qae ; me", &F_K_vm, q_vv, T_m);
                    cg::einsum("ae <- Qae ; Q", 1.0, &F_ae[s], 1.0, q_vv, gamma_Q);
                    cg::einsum("ae <- Qam ; Qme", 1.0, &F_ae[s], -1.0, F_K_vm, q_ov);
                    cg::einsum("ae <- ma ; me", 1.0, &F_ae[s], -1.0, T_m, F_me[s]);
                }
            }
            run_dlpno_graph(dress_graph);
        }

        // Spin-mask all T1-dressed 3-index DF tensors and Fock matrices on forbidden SOMO slots
        if (nsomo > 0) {
            for (int q = 0; q < naux; ++q) {
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    if (lmos_dom[m_loc] >= nbocc) {
                        std::memset(&q_ov_s[1](q, m_loc, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                        for (int a = 0; a < 4; ++a) q_io_t1[1][a](q, m_loc) = 0.0;
                    }
                    std::memset(&q_ov_s[0](q, m_loc, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                }
                for (int a = 0; a < nqno; ++a) {
                    if (a >= nqno_ext) {
                        std::memset(&q_vv_t1[0](q, a, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                    } else {
                        std::memset(&q_vv_t1[0](q, a, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                    }
                }
                for (int a = 0; a < 4; ++a) {
                    std::memset(&q_iv_t1[0][a](q, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                    if (dom_occ[a] >= nbocc) {
                        std::memset(&q_iv_t1[1][a](q, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                        std::memset(&q_io_t1[1][a](q, 0), 0, static_cast<size_t>(nlmo) * sizeof(double));
                    }
                }
            }
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                if (lmos_dom[m_loc] >= nbocc) {
                    std::memset(&F_me[1](m_loc, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                    for (int a = 0; a < 4; ++a) F_mi[1][a](m_loc) = 0.0;
                }
                std::memset(&F_me[0](m_loc, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
            }
            for (int a = 0; a < 4; ++a) {
                if (dom_occ[a] >= nbocc) F_mi[1][a].zero();
            }
            for (int a = 0; a < nqno; ++a) {
                if (a >= nqno_ext) {
                    std::memset(&F_ae[0](a, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                } else {
                    std::memset(&F_ae[0](a, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                }
            }
        }

        // => STEP 2: Project local T2 and T3 into QNO(q_dom) ONCE per shared spatial domain <= //
        // T_ij_spin[s1][s2][a*4 + b](e, f) = t_{p_a, p_b}^{e, f, (s1, s2)}
        // T_mi_spin[s1][s2][a](m_loc, e, f) = t_{m, p_a}^{e, f, (s1, s2)}
        // T_im_spin[s1][s2][a](m_loc, e, f) = t_{p_a, m}^{e, f, (s1, s2)}
        // T_mn_spin[s1][s2](m_loc, n_loc, e, f) = t_{m, n}^{e, f, (s1, s2)}
        std::unordered_map<int, Tensor<double, 2>> S_pno_cache;
        auto get_S_pno = [&](int ij) -> const Tensor<double, 2>& {
            auto it = S_pno_cache.find(ij);
            if (it == S_pno_cache.end()) {
                auto S = tensor_overlap(
                    X_qno_ro_[q_dom],
                    subtensor_rows_and_cols(S_pao_, paos_dom, lmopair_to_paos_[ij]),
                    X_pno_[ij]);
                it = S_pno_cache.emplace(ij, std::move(S)).first;
            }
            return it->second;
        };
        auto get_S_pno_view = [&](int ij) -> const Tensor<double, 2>& { return get_S_pno(ij); };

        auto project_t2_block = [&](int s1, int s2, int occ1, int occ2) -> Tensor<double, 2> {
            Tensor<double, 2> out("RO T2_qno", nqno, nqno);
            out.zero();
            if ((s1 == 1 && occ1 >= nbocc) || (s2 == 1 && occ2 >= nbocc)) return out;
            if (s1 == s2 && occ1 == occ2) return out;
            const int ij = i_j_to_ij_[occ1][occ2];
            if (ij == -1) return out;
            const auto& S = get_S_pno(ij);
            if (s1 == 0 && s2 == 0) {
                out = tensor_project(S, T_iajb_spin_[0][ij]);
            } else if (s1 == 0 && s2 == 1) {
                out = tensor_project(S, T_iajb_spin_[1][ij]);
            } else if (s1 == 1 && s2 == 0) {
                const int ji = i_j_to_ij_[occ2][occ1];
                const auto& S_ji = get_S_pno(ji);
                auto tmp = tensor_project(S_ji, T_iajb_spin_[1][ji]);
                cg::permute("ba <- ab", &out, tmp);
            } else {
                out = tensor_project(S, T_iajb_spin_[2][ij]);
            }
            if (nsomo > 0) {
                if (s1 == 0) {
                    for (int a = nqno_ext; a < nqno; ++a) std::memset(&out(a, 0), 0, static_cast<size_t>(nqno) * sizeof(double));
                }
                if (s2 == 0) {
                    for (int a = 0; a < nqno; ++a) {
                        std::memset(&out(a, nqno_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
                    }
                }
            }
            return out;
        };

        std::array<std::array<std::array<Tensor<double, 2>, 16>, 2>, 2> T_ij_spin;
        std::array<std::array<std::array<Tensor<double, 3>, 4>, 2>, 2> T_mi_spin, T_im_spin;
        std::array<std::array<Tensor<double, 4>, 2>, 2> T_mn_spin;

        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        T_ij_spin[s1][s2][a * 4 + b] = project_t2_block(s1, s2, dom_occ[a], dom_occ[b]);
                    }
                    T_mi_spin[s1][s2][a] = Tensor<double, 3>("RO T_mi", nlmo, nqno, nqno);
                    T_im_spin[s1][s2][a] = Tensor<double, 3>("RO T_im", nlmo, nqno, nqno);
                    for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                        auto M1 = project_t2_block(s1, s2, lmos_dom[m_loc], dom_occ[a]);
                        auto M2 = project_t2_block(s1, s2, dom_occ[a], lmos_dom[m_loc]);
                        ::memcpy(&T_mi_spin[s1][s2][a](m_loc, 0, 0), M1.data(),
                                 static_cast<size_t>(nqno) * nqno * sizeof(double));
                        ::memcpy(&T_im_spin[s1][s2][a](m_loc, 0, 0), M2.data(),
                                 static_cast<size_t>(nqno) * nqno * sizeof(double));
                    }
                }
                T_mn_spin[s1][s2] = Tensor<double, 4>("RO T_mn", nlmo, nlmo, nqno, nqno);
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                        auto M = project_t2_block(s1, s2, lmos_dom[m_loc], lmos_dom[n_loc]);
                        ::memcpy(&T_mn_spin[s1][s2](m_loc, n_loc, 0, 0), M.data(),
                                 static_cast<size_t>(nqno) * nqno * sizeof(double));
                    }
                }
            }
        }

        // Cached QNO <- TNO overlaps and T3 cube projections (for AAA, AAB, BBA, BBB)
        std::unordered_map<int, Tensor<double, 2>> S_tno_cache;
        auto get_S_tno = [&](int ijk) -> const Tensor<double, 2>& {
            auto it = S_tno_cache.find(ijk);
            if (it == S_tno_cache.end()) {
                auto S = tensor_overlap(
                    X_qno_ro_[q_dom],
                    subtensor_rows_and_cols(S_pao_, paos_dom, lmotriplet_to_paos_ro_[ijk]),
                    X_tno_ro_[ijk]);
                it = S_tno_cache.emplace(ijk, std::move(S)).first;
            }
            return it->second;
        };

        auto project_t3_cube = [&](TripleSpinCase spin, int o1, int o2, int o3) -> Tensor<double, 3> {
            Tensor<double, 3> out("RO T3_qno", nqno, nqno, nqno);
            out.zero();
            const int ts = static_cast<int>(spin);
            const int ijk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(o1, o2, o3, naocc));
            if (ijk == -1 || !active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) return out;
            out = transform_ro_t3_neighbor(spin, ijk, get_S_tno(ijk), nqno, o1, o2, o3);
            if (nsomo > 0) {
                const auto sp = get_spin_triple(spin);
                for (int a = 0; a < nqno; ++a) {
                    const bool za = (sp[0] == SpinCase::Alpha && a >= nqno_ext);
                    for (int b = 0; b < nqno; ++b) {
                        const bool zab = za || (sp[1] == SpinCase::Alpha && b >= nqno_ext);
                        if (zab) {
                            std::memset(&out(a, b, 0), 0, nqno * sizeof(double));
                        } else if (sp[2] == SpinCase::Alpha) {
                            std::memset(&out(a, b, nqno_ext), 0, nsomo * sizeof(double));
                        }
                    }
                }
            }
            return out;
        };

        // Cached single T3 cubes T3_spin(dom_occ[p0], dom_occ[p1], dom_occ[p2]) (reused across A, K, L and spin quads)
        std::unordered_map<int, Tensor<double, 3>> t3_cube_cache;
        auto get_t3_cube = [&](TripleSpinCase spin, int pa, int pb, int pc) -> const Tensor<double, 3>& {
            const int key = ((static_cast<int>(spin) * 4 + pa) * 4 + pb) * 4 + pc;
            auto it = t3_cube_cache.find(key);
            if (it != t3_cube_cache.end()) return it->second;
            return t3_cube_cache.emplace(
                key, project_t3_cube(spin, dom_occ[pa], dom_occ[pb], dom_occ[pc])).first->second;
        };

        // Cached 1-free-occ T3 banks: T3_m_pair[spin][slot_of_m][pa][pb](m_loc, a, b, c)
        //   slot_of_m = 0 -> T3(m, p_a, p_b)
        //   slot_of_m = 2 -> T3(p_a, p_b, m)
        std::array<std::unordered_map<int, Tensor<double, 4>>, 4> t3_bank_m_first, t3_bank_m_last;
        auto get_t3_m_first = [&](TripleSpinCase spin, int pa, int pb) -> const Tensor<double, 4>& {
            const int ts = static_cast<int>(spin);
            const int key = pa * 4 + pb;
            auto it = t3_bank_m_first[ts].find(key);
            if (it != t3_bank_m_first[ts].end()) return it->second;
            Tensor<double, 4> bank("RO T3_mij", nlmo, nqno, nqno, nqno);
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                Tensor<double, 3> cube = project_t3_cube(spin, lmos_dom[m_loc], dom_occ[pa], dom_occ[pb]);
                ::memcpy(&bank(m_loc, 0, 0, 0), cube.data(), static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
            }
            return t3_bank_m_first[ts].emplace(key, std::move(bank)).first->second;
        };
        auto get_t3_m_last = [&](TripleSpinCase spin, int pa, int pb) -> const Tensor<double, 4>& {
            const int ts = static_cast<int>(spin);
            const int key = pa * 4 + pb;
            auto it = t3_bank_m_last[ts].find(key);
            if (it != t3_bank_m_last[ts].end()) return it->second;
            Tensor<double, 4> bank("RO T3_ijm", nlmo, nqno, nqno, nqno);
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                Tensor<double, 3> cube = project_t3_cube(spin, dom_occ[pa], dom_occ[pb], lmos_dom[m_loc]);
                ::memcpy(&bank(m_loc, 0, 0, 0), cube.data(), static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
            }
            return t3_bank_m_last[ts].emplace(key, std::move(bank)).first->second;
        };

        // Cached 2-free-occ T3 banks: T3_mn_last[spin][pa](m_loc, n_loc, a, b, c) = T3(m, n, p_a)
        // and T3_mn_mid[spin][pa](m_loc, n_loc, a, b, c) = T3(m, p_a, n)
        std::array<std::array<Tensor<double, 5>, 4>, 4> t3_mn_last_bank, t3_mn_mid_bank;
        std::array<std::array<bool, 4>, 4> has_t3_mn_last{}, has_t3_mn_mid{};
        auto get_t3_mn_last = [&](TripleSpinCase spin, int pa) -> const Tensor<double, 5>& {
            const int ts = static_cast<int>(spin);
            if (!has_t3_mn_last[ts][pa]) {
                t3_mn_last_bank[ts][pa] = Tensor<double, 5>("RO T3_mni", nlmo, nlmo, nqno, nqno, nqno);
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                        Tensor<double, 3> cube = project_t3_cube(spin, lmos_dom[m_loc], lmos_dom[n_loc], dom_occ[pa]);
                        ::memcpy(&t3_mn_last_bank[ts][pa](m_loc, n_loc, 0, 0, 0), cube.data(),
                                 static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
                    }
                }
                has_t3_mn_last[ts][pa] = true;
            }
            return t3_mn_last_bank[ts][pa];
        };
        auto get_t3_mn_mid = [&](TripleSpinCase spin, int pa) -> const Tensor<double, 5>& {
            const int ts = static_cast<int>(spin);
            if (!has_t3_mn_mid[ts][pa]) {
                t3_mn_mid_bank[ts][pa] = Tensor<double, 5>("RO T3_min", nlmo, nlmo, nqno, nqno, nqno);
                for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                    for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                        Tensor<double, 3> cube = project_t3_cube(spin, lmos_dom[m_loc], dom_occ[pa], lmos_dom[n_loc]);
                        ::memcpy(&t3_mn_mid_bank[ts][pa](m_loc, n_loc, 0, 0, 0), cube.data(),
                                 static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
                    }
                }
                has_t3_mn_mid[ts][pa] = true;
            }
            return t3_mn_mid_bank[ts][pa];
        };

        // => STEP 3 & STEP 4: Fuse canonical T1-dressed 4-index integrals and all spin-integrated
        //    intermediates F_ae_t, F_mi_t, E, F, G, H, A, B into ONE ComputeGraph per spatial domain <= //
        // (Exact spin-integrated analogues of Jiang 2026 Eqs. (37)--(44))
        // g_ovov[s1][s2](m, e, n, f) = (me|nf)^{s1,s2}
        // g_ovov_asym[s](m, e, n, f) = (me|nf)^{s,s} - (mf|ne)^{s,s}
        // g_ovvv[s1][s2](m, f, a, e) = (mf|ae)_t1^{s1,s2}
        // g_ooov[s1][s2][pa](m, n, e) = (m p_a | n e)_t1^{s1,s2}
        // g_ovoo[s1][s2][pa](m, e, n) = (m e | n p_a)_t1^{s1,s2}
        // g_ovvo[s1][s2][pa](m, e, a) = (m e | a p_a)_t1^{s1,s2}
        // g_oovv[s1][s2][pa](m, a, e) = (m p_a | a e)_t1^{s1,s2}
        std::array<std::array<Tensor<double, 4>, 2>, 2> g_ovov, g_ovvv;
        std::array<Tensor<double, 4>, 2> g_ovov_asym, g_maef_ss, g_amef_ss;
        std::array<std::array<std::array<Tensor<double, 3>, 4>, 2>, 2> g_ooov, g_ovoo, g_ovvo, g_oovv;
        std::array<std::array<Tensor<double, 3>, 4>, 2> g_mnie_ss;
        std::array<Tensor<double, 2>, 2> F_ae_t;
        std::array<std::array<Tensor<double, 1>, 4>, 2> F_mi_t;
        std::array<std::array<Tensor<double, 3>, 4>, 2> E_ss, E_os, F_os;
        std::array<std::array<Tensor<double, 2>, 16>, 2> G_ss, G_os;
        std::array<Tensor<double, 4>, 2> H_ss, H_os;
        std::array<std::array<Tensor<double, 3>, 4>, 2> A_ss, A_os;
        std::array<std::array<Tensor<double, 2>, 16>, 2> B_ss, B_os;

        // Pre-populate Step 4 T3 banks before opening CaptureGuard (transform_ro_t3_neighbor uses its own Graph)
        for (int s = 0; s < 2; ++s) {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            for (int pa = 0; pa < 4; ++pa) {
                get_t3_mn_last(spin_sss, pa);
                get_t3_mn_mid(spin_ssb, pa);
                get_t3_mn_last(spin_sbsbs, pa);
                for (int pb = 0; pb < 4; ++pb) {
                    get_t3_m_last(spin_sss, pa, pb);
                    get_t3_m_last(spin_ssb, pa, pb);
                    get_t3_m_first(spin_sbsbs, pb, pa);
                    get_t3_m_first(spin_ssb, pa, pb);
                }
            }
        }

        // Allocate output tensors outside CaptureGuard
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                g_ovov[s1][s2] = Tensor<double, 4>("RO g_ovov", nlmo, nqno, nlmo, nqno);
                g_ovvv[s1][s2] = Tensor<double, 4>("RO g_ovvv", nlmo, nqno, nqno, nqno);
                for (int pa = 0; pa < 4; ++pa) {
                    g_ooov[s1][s2][pa] = Tensor<double, 3>("RO g_ooov", nlmo, nlmo, nqno);
                    g_ovoo[s1][s2][pa] = Tensor<double, 3>("RO g_ovoo", nlmo, nqno, nlmo);
                    g_ovvo[s1][s2][pa] = Tensor<double, 3>("RO g_ovvo", nlmo, nqno, nqno);
                    g_oovv[s1][s2][pa] = Tensor<double, 3>("RO g_oovv", nlmo, nqno, nqno);
                }
            }
            g_ovov_asym[s1] = Tensor<double, 4>("RO g_ovov_asym", nlmo, nqno, nlmo, nqno);
            g_maef_ss[s1] = Tensor<double, 4>("RO g_maef_ss", nlmo, nqno, nqno, nqno);
            g_amef_ss[s1] = Tensor<double, 4>("RO g_amef_ss", nqno, nlmo, nqno, nqno);
            F_ae_t[s1] = F_ae[s1];
            H_ss[s1] = Tensor<double, 4>("RO H_ss", nqno, nqno, nqno, nqno);
            H_os[s1] = Tensor<double, 4>("RO H_os", nqno, nqno, nqno, nqno);
            for (int pa = 0; pa < 4; ++pa) {
                g_mnie_ss[s1][pa] = Tensor<double, 3>("RO g_mnie_ss", nlmo, nlmo, nqno);
                F_mi_t[s1][pa] = F_mi[s1][pa];
                E_ss[s1][pa] = Tensor<double, 3>("RO E_ss", nlmo, nqno, nqno);
                E_os[s1][pa] = Tensor<double, 3>("RO E_os", nlmo, nqno, nqno);
                F_os[s1][pa] = Tensor<double, 3>("RO F_os", nlmo, nqno, nqno);
                A_ss[s1][pa] = Tensor<double, 3>("RO A_ss", nqno, nqno, nqno);
                A_os[s1][pa] = Tensor<double, 3>("RO A_os", nqno, nqno, nqno);
                for (int pb = 0; pb < 4; ++pb) {
                    G_ss[s1][pa * 4 + pb] = Tensor<double, 2>("RO G_ss", nlmo, nlmo);
                    G_os[s1][pa * 4 + pb] = Tensor<double, 2>("RO G_os", nlmo, nlmo);
                    B_ss[s1][pa * 4 + pb] = Tensor<double, 2>("RO B_ss", nqno, nlmo);
                    B_os[s1][pa * 4 + pb] = Tensor<double, 2>("RO B_os", nqno, nlmo);
                }
            }
        }

        {
            cg::Graph step34_graph("ro_ccsdtq_qno_4index_and_intermediates");
            {
                cg::CaptureGuard guard(step34_graph);

                // Step 3: Canonical T1-dressed 4-index integrals
                for (int s1 = 0; s1 < 2; ++s1) {
                    for (int s2 = 0; s2 < 2; ++s2) {
                        cg::einsum("menf <- Qme ; Qnf", &g_ovov[s1][s2], q_ov_s[s1], q_ov_s[s2]);
                        cg::einsum("mfae <- Qmf ; Qae", &g_ovvv[s1][s2], q_ov_s[s1], q_vv_t1[s2]);
                        for (int pa = 0; pa < 4; ++pa) {
                            cg::einsum("mne <- Qm ; Qne", &g_ooov[s1][s2][pa], q_io_t1[s1][pa], q_ov_s[s2]);
                            cg::einsum("men <- Qme ; Qn", &g_ovoo[s1][s2][pa], q_ov_s[s1], q_io_t1[s2][pa]);
                            cg::einsum("mea <- Qme ; Qa", &g_ovvo[s1][s2][pa], q_ov_s[s1], q_iv_t1[s2][pa]);
                            cg::einsum("mae <- Qm ; Qae", &g_oovv[s1][s2][pa], q_io_t1[s1][pa], q_vv_t1[s2]);
                        }
                    }
                    cg::permute("menf <- menf", 0.0, &g_ovov_asym[s1],  1.0, g_ovov[s1][s1]);
                    cg::permute("menf <- mfne", 1.0, &g_ovov_asym[s1], -1.0, g_ovov[s1][s1]);

                    // <m_s a_s || e_s f_s>_t1 = (me|af) - (mf|ae) stored as (m, a, e, f)
                    cg::permute("maef <- meaf", 0.0, &g_maef_ss[s1],  1.0, g_ovvv[s1][s1]);
                    cg::permute("maef <- mfae", 1.0, &g_maef_ss[s1], -1.0, g_ovvv[s1][s1]);

                    // <a_s m_s || e_s f_s>_t1 = -<m_s a_s || e_s f_s>_t1 stored as (a, m, e, f)
                    cg::permute("amef <- maef", 0.0, &g_amef_ss[s1], -1.0, g_maef_ss[s1]);

                    for (int pa = 0; pa < 4; ++pa) {
                        // <m_s n_s || p_a e_s>_t1 = (m p_a | n e) - (m e | n p_a) stored as (m, n, e)
                        cg::permute("mne <- mne", 0.0, &g_mnie_ss[s1][pa],  1.0, g_ooov[s1][s1][pa]);
                        cg::permute("mne <- men", 1.0, &g_mnie_ss[s1][pa], -1.0, g_ovoo[s1][s1][pa]);
                    }
                }

                // Step 4: Spin-integrated intermediates F_ae_t, F_mi_t, E, F, G, H, A, B
                for (int s = 0; s < 2; ++s) {
                    const int sb = 1 - s;
                    const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                    const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                    const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

                    // F_ae_tilde[s](a, e) (analogue of Eq. (39))
                    cg::einsum("ae <- menf ; mnaf", 1.0, &F_ae_t[s], -1.0, g_ovov[s][s], T_mn_spin[s][s]);
                    cg::einsum("ae <- menf ; mnaf", 1.0, &F_ae_t[s], -1.0, g_ovov[s][sb], T_mn_spin[s][sb]);

                    // F_mi_tilde[s][pa](m) (analogue of Eq. (40))
                    for (int pa = 0; pa < 4; ++pa) {
                        cg::einsum("m <- menf ; nef", 1.0, &F_mi_t[s][pa], 1.0, g_ovov[s][s], T_im_spin[s][s][pa]);
                        cg::einsum("m <- menf ; nef", 1.0, &F_mi_t[s][pa], 1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);
                    }

                    // E_ss[s][pa](m,a,e), E_os[s][pa](m,a,e), F_os[s][pa](m,a,e) (analogues of Eqs. (41)--(42))
                    for (int pa = 0; pa < 4; ++pa) {
                        cg::permute("mae <- mea", 0.0, &E_ss[s][pa],  1.0, g_ovvo[s][s][pa]);
                        cg::permute("mae <- mae", 1.0, &E_ss[s][pa], -1.0, g_oovv[s][s][pa]);
                        cg::einsum("mae <- menf ; naf", 1.0, &E_ss[s][pa], 1.0, g_ovov_asym[s], T_im_spin[s][s][pa]);
                        cg::einsum("mae <- menf ; naf", 1.0, &E_ss[s][pa], 1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);

                        cg::permute("mae <- mea", 0.0, &E_os[s][pa], 1.0, g_ovvo[s][sb][pa]);
                        cg::einsum("mae <- menf ; nfa", 1.0, &E_os[s][pa], 1.0, g_ovov_asym[s], T_mi_spin[s][sb][pa]);
                        cg::einsum("mae <- menf ; naf", 1.0, &E_os[s][pa], 1.0, g_ovov[s][sb], T_im_spin[sb][sb][pa]);

                        cg::permute("mae <- mae", 0.0, &F_os[s][pa], 1.0, g_oovv[s][sb][pa]);
                        cg::einsum("mae <- mfne ; nfa", 1.0, &F_os[s][pa], -1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);
                    }

                    // G_ss[s][pa,pb](m,n) and G_os[s][pa,pb](m,n) (analogue of Eq. (43))
                    for (int pa = 0; pa < 4; ++pa) {
                        for (int pb = 0; pb < 4; ++pb) {
                            auto& Gs = G_ss[s][pa * 4 + pb];
                            cg::einsum("mn <- Qm ; Qn", 0.0, &Gs,  1.0, q_io_t1[s][pa], q_io_t1[s][pb]);
                            cg::einsum("mn <- Qm ; Qn", 1.0, &Gs, -1.0, q_io_t1[s][pb], q_io_t1[s][pa]);
                            cg::einsum("mn <- menf ; ef", 1.0, &Gs, 1.0, g_ovov[s][s], T_ij_spin[s][s][pa * 4 + pb]);

                            auto& Go = G_os[s][pa * 4 + pb];
                            cg::einsum("mn <- Qm ; Qn", 0.0, &Go, 1.0, q_io_t1[s][pa], q_io_t1[sb][pb]);
                            cg::einsum("mn <- menf ; ef", 1.0, &Go, 1.0, g_ovov[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
                        }
                    }

                    // H_ss[s](a,b,e,f) and H_os[s](a,b,e,f) (analogue of Eq. (44))
                    cg::einsum("abef <- Qae ; Qbf", 0.0, &H_ss[s],  1.0, q_vv_t1[s], q_vv_t1[s]);
                    cg::einsum("abef <- Qaf ; Qbe", 1.0, &H_ss[s], -1.0, q_vv_t1[s], q_vv_t1[s]);
                    cg::einsum("abef <- menf ; mnab", 1.0, &H_ss[s], 1.0, g_ovov[s][s], T_mn_spin[s][s]);

                    cg::einsum("abef <- Qae ; Qbf", 0.0, &H_os[s], 1.0, q_vv_t1[s], q_vv_t1[sb]);
                    cg::einsum("abef <- menf ; mnab", 1.0, &H_os[s], 1.0, g_ovov[s][sb], T_mn_spin[s][sb]);

                    // A_ss[s][pa](a,b,e) and A_os[s][pa](a,b,e) (analogue of Eq. (37))
                    for (int pa = 0; pa < 4; ++pa) {
                        cg::einsum("abe <- Qa ; Qbe", 0.0, &A_ss[s][pa],  1.0, q_iv_t1[s][pa], q_vv_t1[s]);
                        cg::einsum("abe <- Qae ; Qb", 1.0, &A_ss[s][pa], -1.0, q_vv_t1[s], q_iv_t1[s][pa]);
                        cg::einsum("abe <- me ; mab", 1.0, &A_ss[s][pa], 1.0, F_me[s], T_mi_spin[s][s][pa]);
                        cg::einsum("abe <- mne ; mnab", 1.0, &A_ss[s][pa], 1.0, g_ooov[s][s][pa], T_mn_spin[s][s]);
                        auto& tmp_A = step34_graph.scratch<double, 3>(
                            "RO tmp_A_" + std::to_string(s) + "_" + std::to_string(pa), nqno, nqno, nqno);
                        cg::einsum("abe <- amef ; mfb", 0.0, &tmp_A,  1.0, g_amef_ss[s], T_im_spin[s][s][pa]);
                        cg::einsum("abe <- mfae ; mbf", 1.0, &tmp_A, -1.0, g_ovvv[sb][s], T_im_spin[s][sb][pa]);
                        cg::permute("abe <- abe", 1.0, &A_ss[s][pa],  1.0, tmp_A);
                        cg::permute("abe <- bae", 1.0, &A_ss[s][pa], -1.0, tmp_A);
                        cg::einsum("abe <- menf ; mnabf", 1.0, &A_ss[s][pa], -1.0, g_ovov[s][s], get_t3_mn_last(spin_sss, pa));
                        cg::einsum("abe <- menf ; mnabf", 1.0, &A_ss[s][pa],  1.0, g_ovov[s][sb], get_t3_mn_mid(spin_ssb, pa));

                        cg::einsum("abe <- Qa ; Qbe", 0.0, &A_os[s][pa], 1.0, q_iv_t1[s][pa], q_vv_t1[sb]);
                        cg::einsum("abe <- me ; mab", 1.0, &A_os[s][pa], -1.0, F_me[sb], T_im_spin[s][sb][pa]);
                        cg::einsum("abe <- mne ; mnab", 1.0, &A_os[s][pa], 1.0, g_ooov[s][sb][pa], T_mn_spin[s][sb]);
                        cg::einsum("abe <- meaf ; mfb", 1.0, &A_os[s][pa], -1.0, g_ovvv[sb][s], T_im_spin[s][sb][pa]);
                        cg::einsum("abe <- bmef ; maf", 1.0, &A_os[s][pa],  1.0, g_amef_ss[sb], T_im_spin[s][sb][pa]);
                        cg::einsum("abe <- mfbe ; mfa", 1.0, &A_os[s][pa], -1.0, g_ovvv[s][sb], T_im_spin[s][s][pa]);
                        cg::einsum("abe <- menf ; mnbfa", 1.0, &A_os[s][pa], -1.0, g_ovov[sb][sb], get_t3_mn_last(spin_sbsbs, pa));
                        // +(me|nf)^{sb,s} T3_ssb[s](n, pa, m, a, f, b): here m_loc is axis 1 of T3_mn_mid(n, pa, m)!
                        cg::einsum("abe <- menf ; nmafb", 1.0, &A_os[s][pa],  1.0, g_ovov[sb][s], get_t3_mn_mid(spin_ssb, pa));
                    }

                    // B_ss[s][pa,pb](a,m) and B_os[s][pa,pb](a,m) (analogue of Eq. (38))
                    for (int pa = 0; pa < 4; ++pa) {
                        for (int pb = 0; pb < 4; ++pb) {
                            auto& Bs = B_ss[s][pa * 4 + pb];
                            cg::einsum("am <- Qa ; Qm", 0.0, &Bs,  1.0, q_iv_t1[s][pa], q_io_t1[s][pb]);
                            cg::einsum("am <- Qa ; Qm", 1.0, &Bs, -1.0, q_iv_t1[s][pb], q_io_t1[s][pa]);
                            cg::einsum("am <- me ; ae", 1.0, &Bs, 1.0, F_me[s], T_ij_spin[s][s][pa * 4 + pb]);
                            cg::einsum("am <- mfae ; ef", 1.0, &Bs, 1.0, g_ovvv[s][s], T_ij_spin[s][s][pa * 4 + pb]);
                            // + P(pa, pb) [ g_mnie_ss[s][pa](m,n,e) T_mi[s][s][pb](n,a,e) - g_ooov[s][sb][pa](m,n,e) T_im[s][sb][pb](n,a,e) ]
                            cg::einsum("am <- mne ; nae", 1.0, &Bs,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][s][pb]);
                            cg::einsum("am <- mne ; nae", 1.0, &Bs, -1.0, g_mnie_ss[s][pb], T_mi_spin[s][s][pa]);
                            cg::einsum("am <- mne ; nae", 1.0, &Bs, -1.0, g_ooov[s][sb][pa], T_im_spin[s][sb][pb]);
                            cg::einsum("am <- mne ; nae", 1.0, &Bs,  1.0, g_ooov[s][sb][pb], T_im_spin[s][sb][pa]);
                            cg::einsum("am <- menf ; naef", 1.0, &Bs, 1.0, g_ovov[s][s], get_t3_m_last(spin_sss, pa, pb));
                            cg::einsum("am <- menf ; naef", 1.0, &Bs, 1.0, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));

                            auto& Bo = B_os[s][pa * 4 + pb];
                            cg::einsum("am <- Qa ; Qm", 0.0, &Bo, 1.0, q_iv_t1[s][pa], q_io_t1[sb][pb]);
                            cg::einsum("am <- me ; ae", 1.0, &Bo, 1.0, F_me[sb], T_ij_spin[s][sb][pa * 4 + pb]);
                            cg::einsum("am <- mfae ; ef", 1.0, &Bo, 1.0, g_ovvv[sb][s], T_ij_spin[s][sb][pa * 4 + pb]);
                            cg::einsum("am <- men ; nae", 1.0, &Bo, -1.0, g_ovoo[sb][s][pa], T_mi_spin[s][sb][pb]);
                            cg::einsum("am <- mne ; nae", 1.0, &Bo,  1.0, g_mnie_ss[sb][pb], T_im_spin[s][sb][pa]);
                            cg::einsum("am <- mne ; nae", 1.0, &Bo, -1.0, g_ooov[sb][s][pb], T_mi_spin[s][s][pa]);
                            // T3_ssb[sb](pb, n, pa, e, f, a) = -T3_ssb[sb](n, pb, pa, e, f, a)
                            // T3_ssb[s](pa, n, pb, a, f, e)  = -T3_ssb[s](n, pa, pb, a, f, e)
                            cg::einsum("am <- menf ; nefa", 1.0, &Bo, -1.0, g_ovov[sb][sb], get_t3_m_first(spin_sbsbs, pb, pa));
                            cg::einsum("am <- menf ; nafe", 1.0, &Bo, -1.0, g_ovov[sb][s], get_t3_m_first(spin_ssb, pa, pb));
                        }
                    }
                }
            }
            run_dlpno_graph(step34_graph);
        }

        // => STEP 5: Graph-emitting builders for I, J, K, L, M (using pair-PNO delta_L / delta_M) and XPNO G*T4 <= //
        std::deque<Tensor<double, 3>> dL_gather_store;

        auto emit_I_s_ss = [&](cg::Graph& graph, int& sid, int s, int pa, int pb) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& I = graph.scratch<double, 4>("I_sss_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tI_sss_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- maef ; fb", &tmp, g_maef_ss[s], T_ij_spin[s][s][pa * 4 + pb]);
            cg::permute("meab <- meab", 0.0, &I,  1.0, tmp);
            cg::permute("meab <- meba", 1.0, &I, -1.0, tmp);
            cg::einsum("meab <- mne ; nab", 1.0, &I,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][s][pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &I, -1.0, g_mnie_ss[s][pb], T_mi_spin[s][s][pa]);
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_first(spin_sss, pa, pb));
            cg::einsum("meab <- menf ; nabf", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));
            return I;
        };

        auto emit_I_s_ssb = [&](cg::Graph& graph, int& sid, int s, int pa, int pb) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            auto& I = graph.scratch<double, 4>("I_ssb_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- maef ; fb", 0.0, &I,  1.0, g_maef_ss[s], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::einsum("meab <- mebf ; af", 1.0, &I,  1.0, g_ovvv[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &I,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][sb][pb]);
            cg::einsum("meab <- men ; nab", 1.0, &I, -1.0, g_ovoo[s][sb][pb], T_im_spin[s][sb][pa]);
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_first(spin_ssb, pa, pb));
            cg::einsum("meab <- menf ; nfba", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbs, pb, pa));
            return I;
        };

        auto emit_I_s_sbsb = [&](cg::Graph& graph, int& sid, int s, int pa, int pb) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_sbsbsb = (sb == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_sbsbs = (sb == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& I = graph.scratch<double, 4>("I_sbsb_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tI_sbsb_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- meaf ; fb", &tmp, g_ovvv[s][sb], T_ij_spin[sb][sb][pa * 4 + pb]);
            cg::permute("meab <- meab", 0.0, &I,  1.0, tmp);
            cg::permute("meab <- meba", 1.0, &I, -1.0, tmp);
            cg::einsum("meab <- men ; nab", 1.0, &I, -1.0, g_ovoo[s][sb][pa], T_mi_spin[sb][sb][pb]);
            cg::einsum("meab <- men ; nab", 1.0, &I,  1.0, g_ovoo[s][sb][pb], T_mi_spin[sb][sb][pa]);
            cg::einsum("meab <- menf ; nabf", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_last(spin_sbsbs, pa, pb));
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbsb, pa, pb));
            return I;
        };

        auto emit_J1 = [&](cg::Graph& graph, int& sid, int s, int pa, int pb) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& J = graph.scratch<double, 4>("J1_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- mfbe ; fa", 0.0, &J,  1.0, g_ovvv[s][sb], T_ij_spin[s][s][pa * 4 + pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &J, -1.0, g_ooov[s][sb][pa], T_im_spin[s][sb][pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &J,  1.0, g_ooov[s][sb][pb], T_im_spin[s][sb][pa]);
            cg::einsum("meab <- mfne ; nfab", 1.0, &J, -0.5, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));
            return J;
        };

        auto emit_J2 = [&](cg::Graph& graph, int& sid, int s, int pa, int pb) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            auto& J = graph.scratch<double, 4>("J2_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tJ2_" + std::to_string(sid++), nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- mfae ; fb", &tmp, g_ovvv[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::permute("meab <- meab", 0.0, &J, -1.0, tmp);
            cg::permute("meab <- meba", 1.0, &J,  1.0, tmp);
            cg::einsum("meab <- mne ; nab", 1.0, &J, 1.0, g_ooov[s][sb][pa], T_mi_spin[sb][sb][pb]);
            cg::einsum("meab <- mfne ; nabf", 1.0, &J, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbs, pb, pa));
            return J;
        };

        auto emit_K_ss_sss = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            auto& K = graph.scratch<double, 3>("K_sss_" + std::to_string(sid++), nlmo, nlmo, nqno);
            const std::array<std::array<int, 3>, 3> cyc = {
                std::array<int, 3>{pk, pi, pj}, std::array<int, 3>{pi, pk, pj}, std::array<int, 3>{pj, pi, pk}};
            constexpr std::array<double, 3> csgn = {+1.0, -1.0, -1.0};
            for (int c = 0; c < 3; ++c) {
                cg::einsum("mna <- mne ; ae", c == 0 ? 0.0 : 1.0, &K, csgn[c], g_mnie_ss[s][cyc[c][0]],
                           T_ij_spin[s][s][cyc[c][1] * 4 + cyc[c][2]]);
            }
            cg::einsum("mna <- menf ; aef", 1.0, &K, -1.0, g_ovov[s][s], get_t3_cube(spin_sss, pi, pj, pk));
            return K;
        };

        auto emit_K_ss_ssb = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& K = graph.scratch<double, 3>("K_ssb_" + std::to_string(sid++), nlmo, nlmo, nqno);
            cg::einsum("mna <- mne ; ea", 0.0, &K, -1.0, g_mnie_ss[s][pi], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("mna <- mne ; ea", 1.0, &K,  1.0, g_mnie_ss[s][pj], T_ij_spin[s][sb][pi * 4 + pk]);
            cg::einsum("mna <- menf ; efa", 1.0, &K, -1.0, g_ovov[s][s], get_t3_cube(spin_ssb, pi, pj, pk));
            return K;
        };

        auto emit_K_os_ssb = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& K = graph.scratch<double, 3>("K_os_" + std::to_string(sid++), nlmo, nlmo, nqno);
            cg::einsum("mna <- men ; ae", 0.0, &K, -1.0, g_ovoo[s][sb][pk], T_ij_spin[s][s][pi * 4 + pj]);
            cg::einsum("mna <- mne ; ae", 1.0, &K,  1.0, g_ooov[s][sb][pi], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("mna <- mne ; ae", 1.0, &K, -1.0, g_ooov[s][sb][pj], T_ij_spin[s][sb][pi * 4 + pk]);
            cg::einsum("mna <- menf ; aef", 1.0, &K, -1.0, g_ovov[s][sb], get_t3_cube(spin_ssb, pi, pj, pk));
            return K;
        };

        // Helper to gather & project a pair-PNO delta_L slice (nlmo x npno x npno) into QNO(q_dom) inside a ComputeGraph
        auto emit_pair_dL_to_qno = [&](cg::Graph& graph, int& sid, Tensor<double, 3>& L_dst,
                                       const Tensor<double, 4>& dL_pair, int pair_id, int k_occ, double scale) {
            if (pair_id == -1 || dL_pair.size() == 0) return;
            const int k_loc = lmopair_to_lmos_dense_[pair_id][k_occ];
            if (k_loc == -1) return;
            const int npno = n_pno_[pair_id];
            Tensor<double, 3> dL_g("RO dL_g", nlmo, npno, npno);
            dL_g.zero();
            const size_t blk_bytes = static_cast<size_t>(npno) * npno * sizeof(double);
            bool any_m = false;
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                const int m_pair = lmopair_to_lmos_dense_[pair_id][lmos_dom[m_loc]];
                if (m_pair == -1) continue;
                ::memcpy(&dL_g(m_loc, 0, 0), &dL_pair(k_loc, m_pair, 0, 0), blk_bytes);
                any_m = true;
            }
            if (!any_m) return;
            dL_gather_store.push_back(std::move(dL_g));
            const auto& S_view = get_S_pno_view(pair_id);
            auto& tmp_qp = graph.scratch<double, 3>("dL_qp_" + std::to_string(sid++), nlmo, nqno, npno);
            cg::einsum("mcb <- ca ; mab", 0.0, &tmp_qp, 1.0, S_view, dL_gather_store.back());
            cg::einsum("mcd <- mcb ; db", 1.0, &L_dst, scale, tmp_qp, S_view);
        };

        auto emit_L_sss = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            auto& L = graph.scratch<double, 3>("L_sss_" + std::to_string(sid++), nlmo, nqno, nqno);
            auto& tmp = graph.scratch<double, 3>("tL_sss_" + std::to_string(sid++), nlmo, nqno, nqno);
            cg::einsum("mab <- meaf ; bef", &tmp, g_ovvv[s][s], get_t3_cube(spin_sss, pi, pj, pk));
            cg::permute("mab <- mab", 0.0, &L,  1.0, tmp);
            cg::permute("mab <- mba", 1.0, &L, -1.0, tmp);
            const std::array<std::array<int, 3>, 3> cyc = {
                std::array<int, 3>{pk, pi, pj}, std::array<int, 3>{pi, pk, pj}, std::array<int, 3>{pj, pi, pk}};
            constexpr std::array<double, 3> csgn = {+1.0, -1.0, -1.0};
            for (int c = 0; c < 3; ++c) {
                const int ck = cyc[c][0], ci = cyc[c][1], cj = cyc[c][2];
                auto& tmp_c = graph.scratch<double, 3>("tL_sss_c_" + std::to_string(sid++), nlmo, nqno, nqno);
                cg::einsum("mab <- mae ; eb", &tmp_c, E_ss[s][ck], T_ij_spin[s][s][ci * 4 + cj]);
                cg::permute("mab <- mab", 1.0, &L, -csgn[c], tmp_c);
                cg::permute("mab <- mba", 1.0, &L,  csgn[c], tmp_c);
                cg::einsum("mab <- mn ; nab", 1.0, &L, -0.5 * csgn[c], G_ss[s][ci * 4 + cj], T_mi_spin[s][s][ck]);
            }
            // Average pair-PNO delta_L over the 3 canonical pairs of {oi, oj, ok} (exact at zero cutoff,
            // preserves exact (i, j, k) antisymmetry and full virtual coverage at finite cutoffs!)
            const int oi = dom_occ[pi], oj = dom_occ[pj], ok = dom_occ[pk];
            auto add_one_pair = [&](int a_o, int b_o, int c_o, double w) {
                if (a_o < b_o) {
                    emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_s_sss_ss[s][i_j_to_ij_[a_o][b_o]], i_j_to_ij_[a_o][b_o], c_o, w);
                } else if (b_o < a_o) {
                    emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_s_sss_ss[s][i_j_to_ij_[b_o][a_o]], i_j_to_ij_[b_o][a_o], c_o, -w);
                }
            };
            add_one_pair(oi, oj, ok,  1.0 / 3.0);
            add_one_pair(oi, ok, oj, -1.0 / 3.0);
            add_one_pair(oj, ok, oi,  1.0 / 3.0);
            return L;
        };

        auto emit_L_sb_ssb_ss = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& L = graph.scratch<double, 3>("L_sb_" + std::to_string(sid++), nlmo, nqno, nqno);
            auto& tmp = graph.scratch<double, 3>("tL_sb_" + std::to_string(sid++), nlmo, nqno, nqno);
            cg::einsum("mab <- meaf ; bfe", 0.0, &tmp, -1.0, g_ovvv[sb][s], get_t3_cube(spin_ssb, pi, pj, pk));
            cg::einsum("mab <- mae ; eb",  1.0, &tmp,  1.0, F_os[sb][pk], T_ij_spin[s][s][pi * 4 + pj]);
            cg::permute("mab <- mab", 0.0, &L,  1.0, tmp);
            cg::permute("mab <- mba", 1.0, &L, -1.0, tmp);
            const std::array<std::array<int, 2>, 2> p2 = {std::array<int, 2>{pi, pj}, std::array<int, 2>{pj, pi}};
            constexpr std::array<double, 2> psgn = {+1.0, -1.0};
            for (int c = 0; c < 2; ++c) {
                const int ci = p2[c][0], cj = p2[c][1];
                auto& tmp_c = graph.scratch<double, 3>("tL_sb_c_" + std::to_string(sid++), nlmo, nqno, nqno);
                cg::einsum("mab <- mae ; be", &tmp_c, E_os[sb][ci], T_ij_spin[s][sb][cj * 4 + pk]);
                cg::permute("mab <- mab", 1.0, &L,  psgn[c], tmp_c);
                cg::permute("mab <- mba", 1.0, &L, -psgn[c], tmp_c);
                cg::einsum("mab <- mn ; nab", 1.0, &L, 0.5 * psgn[c], G_os[sb][pk * 4 + cj], T_mi_spin[s][s][ci]);
            }
            const int oi = dom_occ[pi], oj = dom_occ[pj], ok = dom_occ[pk];
            if (oi < oj) {
                emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_sb_ssb_ss[s][i_j_to_ij_[oi][oj]], i_j_to_ij_[oi][oj], ok, 1.0);
            } else if (oj < oi) {
                emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_sb_ssb_ss[s][i_j_to_ij_[oj][oi]], i_j_to_ij_[oj][oi], ok, -1.0);
            }
            return L;
        };

        auto emit_L_s_ssb_os = [&](cg::Graph& graph, int& sid, int s, int pi, int pj, int pk) -> Tensor<double, 3>& {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            auto& L = graph.scratch<double, 3>("L_os_" + std::to_string(sid++), nlmo, nqno, nqno);
            const auto& T3 = get_t3_cube(spin_ssb, pi, pj, pk);
            cg::einsum("mab <- meaf ; efb", 0.0, &L,  1.0, g_ovvv[s][s], T3);
            cg::einsum("mab <- mebf ; aef", 1.0, &L, -1.0, g_ovvv[s][sb], T3);
            cg::einsum("mab <- mbe ; ea",   1.0, &L,  1.0, E_os[s][pk], T_ij_spin[s][s][pi * 4 + pj]);
            cg::einsum("mab <- mn ; nab",   1.0, &L, -0.5, G_ss[s][pi * 4 + pj], T_mi_spin[s][sb][pk]);
            const std::array<std::array<int, 2>, 2> p2 = {std::array<int, 2>{pi, pj}, std::array<int, 2>{pj, pi}};
            constexpr std::array<double, 2> psgn = {+1.0, -1.0};
            for (int c = 0; c < 2; ++c) {
                const int ci = p2[c][0], cj = p2[c][1];
                cg::einsum("mab <- mae ; eb", 1.0, &L, -psgn[c], E_ss[s][ci], T_ij_spin[s][sb][cj * 4 + pk]);
                cg::einsum("mab <- mbe ; ae", 1.0, &L,  psgn[c], F_os[s][ci], T_ij_spin[s][sb][cj * 4 + pk]);
                cg::einsum("mab <- mn ; nab", 1.0, &L, 0.5 * psgn[c], G_os[s][cj * 4 + pk], T_im_spin[s][sb][ci]);
            }
            // Average pair-PNO delta_L over pairs (oi, ok) and (oj, ok) (preserves exact (i, j) antisymmetry!)
            const int oi = dom_occ[pi], oj = dom_occ[pj], ok = dom_occ[pk];
            const int ik = i_j_to_ij_[oi][ok], jk = i_j_to_ij_[oj][ok];
            emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_s_ssb_os[s][ik], ik, oj,  0.5);
            emit_pair_dL_to_qno(graph, sid, L, delta_lm.dL_s_ssb_os[s][jk], jk, oi, -0.5);
            return L;
        };

        // Helpers for M intermediates (with pair-PNO delta_M projected to QNO(q_dom) inline inside the ComputeGraph!)
        auto emit_pair_dM_to_qno = [&](cg::Graph& graph, int& sid, Tensor<double, 4>& M_dst,
                                       const Tensor<double, 4>& dM_pair, int pair_id, double scale) {
            if (pair_id == -1 || dM_pair.size() == 0) return;
            auto& dM_q = emit_ro_project_4d(graph, dM_pair, get_S_pno_view(pair_id), n_pno_[pair_id], nqno,
                                            "dM_" + std::to_string(sid++));
            cg::axpy(scale, dM_q, &M_dst);
        };

        auto emit_M_s_ss_sss = [&](cg::Graph& graph, int& sid, int s, int pj, int pk) -> Tensor<double, 4>& {
            auto& M = graph.scratch<double, 4>("M_sss_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tM_sss_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- abef ; fc", 0.0, &tmp, 0.5, H_ss[s], T_ij_spin[s][s][pj * 4 + pk]);
            // P(c/ab) = 1 - (ca) - (cb) on axes (1, 2, 3) -> c is axis 3!
            cg::permute("eabc <- eabc", 0.0, &M,  1.0, tmp);
            cg::permute("eabc <- ecba", 1.0, &M, -1.0, tmp);
            cg::permute("eabc <- eacb", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            if (oj < ok) {
                emit_pair_dM_to_qno(graph, sid, M, delta_lm.dM_s_ss_sss[s][i_j_to_ij_[oj][ok]], i_j_to_ij_[oj][ok], 1.0);
            } else if (ok < oj) {
                emit_pair_dM_to_qno(graph, sid, M, delta_lm.dM_s_ss_sss[s][i_j_to_ij_[ok][oj]], i_j_to_ij_[ok][oj], -1.0);
            }
            return M;
        };

        auto emit_M_sb_ss_ssb = [&](cg::Graph& graph, int& sid, int s, int pj, int pk) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            auto& M = graph.scratch<double, 4>("M_sb_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tM_sb_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- cbef ; fa", 0.0, &tmp, -0.5, H_os[sb], T_ij_spin[s][s][pj * 4 + pk]);
            cg::permute("eabc <- eabc", 0.0, &M,  1.0, tmp);
            cg::permute("eabc <- ebac", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            if (oj < ok) {
                emit_pair_dM_to_qno(graph, sid, M, delta_lm.dM_sb_ss_ssb[s][i_j_to_ij_[oj][ok]], i_j_to_ij_[oj][ok], 1.0);
            } else if (ok < oj) {
                emit_pair_dM_to_qno(graph, sid, M, delta_lm.dM_sb_ss_ssb[s][i_j_to_ij_[ok][oj]], i_j_to_ij_[ok][oj], -1.0);
            }
            return M;
        };

        auto emit_M_s_os_ssb = [&](cg::Graph& graph, int& sid, int s, int pj, int pk) -> Tensor<double, 4>& {
            const int sb = 1 - s;
            auto& M = graph.scratch<double, 4>("M_os_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            auto& tmp = graph.scratch<double, 4>("tM_os_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- abef ; fc", 0.0, &M,   0.5, H_ss[s], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("eabc <- bcef ; af", 0.0, &tmp, -0.5, H_os[s], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::permute("eabc <- eabc", 1.0, &M,  1.0, tmp);
            cg::permute("eabc <- ebac", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            const int jk = i_j_to_ij_[oj][ok];
            emit_pair_dM_to_qno(graph, sid, M, delta_lm.dM_s_os_ssb[s][jk], jk, 1.0);
            return M;
        };

        // Cached QNO <- QNO neighbor overlaps for inline F_mi_t / E / F neighbor projections
        std::unordered_map<int, Tensor<double, 2>> S_nb_qno_cache;
        auto get_S_nb_qno_view = [&](int nb_dom) -> const Tensor<double, 2>& {
            auto it = S_nb_qno_cache.find(nb_dom);
            if (it != S_nb_qno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_qno_ro_[q_dom],
                subtensor_rows_and_cols(S_pao_, paos_dom, lmoquadruplet_to_paos_ro_[nb_dom]),
                X_qno_ro_[nb_dom]);
            return S_nb_qno_cache.emplace(nb_dom, std::move(S)).first->second;
        };

        // Zero-permutation Shared-XPNO hole-hole ladder contraction G*T4 (Jiang 2026 Eqs. (83)--(85)):
        // Accumulates factor * sum_{m,n} G_mat(m, n) * sgn * T_xpno[canon_kl][nb_sq] in shared XPNO(canon_kl),
        // then performs ONE back-projection to QNO(q_dom) inside a ComputeGraph!
        auto add_xpno_G_contraction = [&](int target_sq, QuadrupleSpinCase qs,
                                          const std::array<int, 4>& occ, int slot_u, int slot_v,
                                          const Tensor<double, 2>& G_mat, double factor) {
            const auto spins = quad_spin_slots(qs);
            const int su = spins[slot_u], sv = spins[slot_v];
            int k_o = -1, l_o = -1;
            for (int p = 0; p < 4; ++p) {
                if (p == slot_u || p == slot_v) continue;
                if (k_o == -1) k_o = occ[p]; else l_o = occ[p];
            }
            const int kl = i_j_to_ij_[k_o][l_o];
            if (kl == -1) return;
            const int canon_kl = (k_o <= l_o) ? kl : ij_to_ji_[kl];
            if (n_xpno_ro_[canon_kl] == 0) return;

            std::vector<std::pair<int, double>> terms;
            const int no_u = nocc_spin[su], no_v = nocc_spin[sv];

            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                const int m = lmos_dom[m_loc];
                if (m >= no_u) continue;
                for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                    const int n = lmos_dom[n_loc];
                    if (n >= no_v) continue;
                    if (su == sv && n <= m) continue;  // antisymmetric G_ss: sum m < n with 2*factor!

                    std::array<int, 4> nb_occ = occ;
                    nb_occ[slot_u] = m;
                    nb_occ[slot_v] = n;
                    const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                        spin_quad_map_, qs, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                    if (nb_sq == -1) continue;

                    const double coeff = (su == sv ? 2.0 * factor : factor) * sgn * G_mat(m_loc, n_loc);
                    if (std::fabs(coeff) < 1.0e-18) continue;
                    terms.emplace_back(nb_sq, coeff);
                }
            }

            if (terms.empty()) return;
            std::lock_guard<std::mutex> lock(xpno_task_locks[canon_kl]);
            xpno_tasks[canon_kl].push_back({target_sq, std::move(terms)});
        };

        // => STEP 6: Assemble R_sq across all active oriented spin quadruplets in q_dom (3 unified ComputeGraphs) <= //
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            const auto& meta = spin_quadruplets_[sq];
            const QuadrupleSpinCase qs = meta.spin;
            const auto& occ = meta.occ;
            const auto& pos = meta.dom_pos;
            const Tensor<double, 4>& T4 = T_sq_ro_[sq];

            Tensor<double, 4> R("RO R_sq", nqno, nqno, nqno, nqno);
            R.zero();
            dL_gather_store.clear();
            std::deque<TensorView<double, 2>> ef_views;

            if (qs == QuadrupleSpinCase::AAAA || qs == QuadrupleSpinCase::BBBB) {
                // === TEMPLATE 1: Same-spin AAAA (s = 0) / BBBB (s = 1) ===
                const int s = (qs == QuadrupleSpinCase::AAAA) ? 0 : 1;
                const int sb = 1 - s;
                const QuadrupleSpinCase qs_31 = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
                const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

                constexpr std::array<std::array<int, 4>, 6> kPairCosets = {
                    std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{0, 2, 1, 3},
                    std::array<int, 4>{0, 3, 1, 2}, std::array<int, 4>{1, 2, 0, 3},
                    std::array<int, 4>{1, 3, 0, 2}, std::array<int, 4>{2, 3, 0, 1}};
                constexpr std::array<double, 6> kPairCosetSgn = {+1.0, -1.0, +1.0, +1.0, -1.0, +1.0};

                // 4. G via Shared XPNO (6 unordered pairs of (0,1,2,3))
                for (int u = 0; u < 4; ++u) {
                    for (int v = u + 1; v < 4; ++v) {
                        add_xpno_G_contraction(sq, qs, occ, u, v, G_ss[s][pos[u] * 4 + pos[v]], 0.5);
                    }
                }

                // Pre-populate T3 cubes and banks used by Template 1 before CaptureGuard
                for (int p = 0; p < 4; ++p) {
                    std::array<int, 3> rem3_p{};
                    int t_idx = 0;
                    for (int q = 0; q < 4; ++q) {
                        if (q != p) rem3_p[t_idx++] = pos[q];
                    }
                    get_t3_cube(spin_sss, rem3_p[0], rem3_p[1], rem3_p[2]);
                }
                for (int p = 0; p < 6; ++p) {
                    const int pu = pos[kPairCosets[p][0]], pv = pos[kPairCosets[p][1]];
                    const int px = pos[kPairCosets[p][2]], py = pos[kPairCosets[p][3]];
                    get_t3_m_first(spin_sss, px, py);
                    get_t3_m_first(spin_sss, pu, pv);
                    get_t3_m_last(spin_ssb, px, py);
                    get_t3_m_last(spin_ssb, pu, pv);
                }

                cg::Graph r4_graph("ro_ccsdtq_r4_same");
                int sid = 0;
                auto make_tmp4 = [&]() -> Tensor<double, 4>& {
                    return r4_graph.scratch<double, 4>("RO R4_tmp_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
                };
                std::unordered_map<int, const Tensor<double, 4>*> nb_t4_in_graph;
                {
                    cg::CaptureGuard guard(r4_graph);
                    auto get_nb_t4 = [&](int nb_sq) -> const Tensor<double, 4>& {
                        auto it = nb_t4_in_graph.find(nb_sq);
                        if (it != nb_t4_in_graph.end()) return *(it->second);
                        const int nb_dom = spin_quadruplets_[nb_sq].domain;
                        if (nb_dom == q_dom) {
                            nb_t4_in_graph.emplace(nb_sq, &T_sq_ro_[nb_sq]);
                            return T_sq_ro_[nb_sq];
                        }
                        auto& T_p = emit_ro_project_4d(r4_graph, T_sq_ro_[nb_sq], get_S_nb_qno_view(nb_dom),
                                                       n_qno_ro_[nb_dom], nqno, "nb_" + std::to_string(nb_sq));
                        nb_t4_in_graph.emplace(nb_sq, &T_p);
                        return T_p;
                    };

                    // 1. F_ae_t
                    {
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- ae ; ebcd", &t, F_ae_t[s], T4);
                        add_P_v_a_bcd(R, t, 1.0);
                    }

                    // 2. -F_mi_t and 3. E_ss + E_os
                    for (int p = 0; p < 4; ++p) {
                        const int pp = pos[p];
                        std::array<int, 3> rem3{};
                        int t_idx = 0;
                        for (int q = 0; q < 4; ++q) {
                            if (q != p) rem3[t_idx++] = occ[q];
                        }
                        const double p_sgn = (p % 2) ? -1.0 : 1.0;

                        for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                            const int m = lmos_dom[m_loc];
                            if (m < no_s) {
                                std::array<int, 4> nb_occ = occ;
                                nb_occ[p] = m;
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, qs, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    const double f_c = sgn * F_mi_t[s][pp](m_loc);
                                    cg::axpy(-f_c, T_nb, &R);

                                    ef_views.push_back(E_ss[s][pp](m_loc, All, All));
                                    auto& t = make_tmp4();
                                    cg::einsum("abcd <- ae ; ebcd", &t, ef_views.back(), T_nb);
                                    add_P_v_a_bcd(R, t, sgn);
                                }
                            }
                            if (m < no_sb) {
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, qs_31, rem3[0], rem3[1], rem3[2], m, naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    ef_views.push_back(E_os[sb][pp](m_loc, All, All));
                                    auto& t = make_tmp4();
                                    cg::einsum("abcd <- ae ; bcde", &t, ef_views.back(), T_nb);
                                    add_P_v_a_bcd(R, t, p_sgn * sgn);
                                }
                            }
                        }
                    }

                    // 5. H
                    {
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- abef ; efcd", 0.0, &t, 0.5, H_ss[s], T4);
                        add_P_v_ab_cd_6(R, t, 1.0);
                    }

                    // 6. A (4 occ choices)
                    for (int p = 0; p < 4; ++p) {
                        std::array<int, 3> rem3_p{};
                        int t_idx = 0;
                        for (int q = 0; q < 4; ++q) {
                            if (q != p) rem3_p[t_idx++] = pos[q];
                        }
                        const double p_sgn = (p % 2) ? -1.0 : 1.0;
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- abe ; ecd", &t, A_ss[s][pos[p]],
                                   get_t3_cube(spin_sss, rem3_p[0], rem3_p[1], rem3_p[2]));
                        add_P_v_ab_cd_6(R, t, p_sgn);
                    }

                    // 7. B, 8. I, 11. M (6 occ pairs)
                    for (int p = 0; p < 6; ++p) {
                        const int pu = pos[kPairCosets[p][0]], pv = pos[kPairCosets[p][1]];
                        const int px = pos[kPairCosets[p][2]], py = pos[kPairCosets[p][3]];
                        const double c_sgn = kPairCosetSgn[p];

                        const auto& T3_mxy_sss = get_t3_m_first(spin_sss, px, py);
                        const auto& T3_xym_ssb = get_t3_m_last(spin_ssb, px, py);

                        auto& tb = make_tmp4();
                        cg::einsum("abcd <- am ; mbcd", &tb, B_ss[s][pu * 4 + pv], T3_mxy_sss);
                        add_P_v_a_bcd(R, tb, -c_sgn);

                        auto& ti = make_tmp4();
                        cg::einsum("abcd <- meab ; mecd", 0.0, &ti, 1.0, emit_I_s_ss(r4_graph, sid, s, pu, pv), T3_mxy_sss);
                        cg::einsum("abcd <- meab ; mcde", 1.0, &ti, 1.0, emit_I_s_sbsb(r4_graph, sid, sb, pu, pv), T3_xym_ssb);
                        add_P_v_ab_cd_6(R, ti, c_sgn);

                        auto& tm = make_tmp4();
                        cg::einsum("abcd <- eabc ; de", &tm, emit_M_s_ss_sss(r4_graph, sid, s, pu, pv), T_ij_spin[s][s][px * 4 + py]);
                        add_P_v_d_abc(R, tm, -c_sgn);
                    }

                    // 9. K, 10. L (4 choices of L = occ[p])
                    for (int p = 0; p < 4; ++p) {
                        std::array<int, 3> rem3_p{};
                        int t_idx = 0;
                        for (int q = 0; q < 4; ++q) {
                            if (q != p) rem3_p[t_idx++] = pos[q];
                        }
                        const double l_sgn = ((3 - p) % 2) ? -1.0 : 1.0;

                        auto& tk = make_tmp4();
                        cg::einsum("abcd <- mna ; mnbcd", &tk,
                                   emit_K_ss_sss(r4_graph, sid, s, rem3_p[0], rem3_p[1], rem3_p[2]),
                                   get_t3_mn_last(spin_sss, pos[p]));
                        add_P_v_a_bcd(R, tk, -0.5 * l_sgn);

                        auto& tl = make_tmp4();
                        cg::einsum("abcd <- mab ; mcd", &tl,
                                   emit_L_sss(r4_graph, sid, s, rem3_p[0], rem3_p[1], rem3_p[2]),
                                   T_mi_spin[s][s][pos[p]]);
                        add_P_v_ab_cd_6(R, tl, -l_sgn);
                    }
                }
                run_dlpno_graph(r4_graph);
            } else if (qs == QuadrupleSpinCase::AAAB || qs == QuadrupleSpinCase::BBBA) {
                // === TEMPLATE 2: 3+1 mixed-spin AAAB (s = 0, sb = 1) / BBBA (s = 1, sb = 0) ===
                const int s = (qs == QuadrupleSpinCase::AAAB) ? 0 : 1;
                const int sb = 1 - s;
                const QuadrupleSpinCase qs_same = (s == 0) ? QuadrupleSpinCase::AAAA : QuadrupleSpinCase::BBBB;
                const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
                const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
                const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
                const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];
                const int pi0 = pos[0], pj0 = pos[1], pk0 = pos[2], pl0 = pos[3];

                constexpr std::array<std::array<int, 3>, 3> kTriParts = {
                    std::array<int, 3>{2, 0, 1}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2}};
                constexpr std::array<double, 3> kTriSgn = {+1.0, -1.0, -1.0};

                // 4. G via Shared XPNO (3 same-spin pairs + 3 opposite-spin pairs)
                for (int u = 0; u < 3; ++u) {
                    for (int v = u + 1; v < 3; ++v) {
                        add_xpno_G_contraction(sq, qs, occ, u, v, G_ss[s][pos[u] * 4 + pos[v]], 0.5);
                    }
                    add_xpno_G_contraction(sq, qs, occ, u, 3, G_os[s][pos[u] * 4 + pl0], 1.0);
                }

                // Pre-populate T3 cubes and banks used by Template 2 before CaptureGuard
                for (int p = 0; p < 3; ++p) {
                    std::array<int, 2> rem2_p{};
                    int t_idx = 0;
                    for (int q = 0; q < 3; ++q) {
                        if (q != p) rem2_p[t_idx++] = pos[q];
                    }
                    get_t3_cube(spin_ssb, rem2_p[0], rem2_p[1], pl0);
                }
                get_t3_cube(spin_sss, pi0, pj0, pk0);
                for (int t = 0; t < 3; ++t) {
                    const int pk = pos[kTriParts[t][0]];
                    const int pi = pos[kTriParts[t][1]];
                    const int pj = pos[kTriParts[t][2]];
                    get_t3_cube(spin_ssb, pi, pj, pl0);
                    get_t3_m_first(spin_ssb, pk, pl0);
                    get_t3_m_last(spin_ssb, pi, pj);
                    get_t3_m_first(spin_sss, pi, pj);
                    get_t3_m_first(spin_sbsbs, pl0, pk);
                }

                cg::Graph r4_graph("ro_ccsdtq_r4_31");
                int sid = 0;
                auto make_tmp4 = [&]() -> Tensor<double, 4>& {
                    return r4_graph.scratch<double, 4>("RO R4_tmp_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
                };
                std::unordered_map<int, const Tensor<double, 4>*> nb_t4_in_graph;
                {
                    cg::CaptureGuard guard(r4_graph);
                    auto get_nb_t4 = [&](int nb_sq) -> const Tensor<double, 4>& {
                        auto it = nb_t4_in_graph.find(nb_sq);
                        if (it != nb_t4_in_graph.end()) return *(it->second);
                        const int nb_dom = spin_quadruplets_[nb_sq].domain;
                        if (nb_dom == q_dom) {
                            nb_t4_in_graph.emplace(nb_sq, &T_sq_ro_[nb_sq]);
                            return T_sq_ro_[nb_sq];
                        }
                        auto& T_p = emit_ro_project_4d(r4_graph, T_sq_ro_[nb_sq], get_S_nb_qno_view(nb_dom),
                                                       n_qno_ro_[nb_dom], nqno, "nb_" + std::to_string(nb_sq));
                        nb_t4_in_graph.emplace(nb_sq, &T_p);
                        return T_p;
                    };

                    // 1. F_ae_t
                    {
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- ae ; ebcd", &t, F_ae_t[s], T4);
                        add_P_v_a_bc(R, t, 1.0);
                    }
                    cg::einsum("abcd <- de ; abce", 1.0, &R, 1.0, F_ae_t[sb], T4);

                    // 2. -F_mi_t and 3. E / F
                    for (int p = 0; p < 3; ++p) {
                        const int pp = pos[p];
                        std::array<int, 2> rem2{};
                        int t_idx = 0;
                        for (int q = 0; q < 3; ++q) {
                            if (q != p) rem2[t_idx++] = occ[q];
                        }
                        const double p_sgn = (p % 2) ? -1.0 : 1.0;

                        for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                            const int m = lmos_dom[m_loc];
                            if (m < no_s) {
                                std::array<int, 4> nb_occ = occ;
                                nb_occ[p] = m;
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, qs, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    const double f_c = sgn * F_mi_t[s][pp](m_loc);
                                    cg::axpy(-f_c, T_nb, &R);

                                    ef_views.push_back(E_ss[s][pp](m_loc, All, All));
                                    auto& t = make_tmp4();
                                    cg::einsum("abcd <- ae ; ebcd", &t, ef_views.back(), T_nb);
                                    add_P_v_a_bc(R, t, sgn);

                                    ef_views.push_back(F_os[s][pp](m_loc, All, All));
                                    cg::einsum("abcd <- de ; abce", 1.0, &R, -sgn, ef_views.back(), T_nb);
                                }
                            }
                            if (m < no_sb) {
                                const auto [nb_sq, sgn] = (s == 0)
                                    ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, rem2[0], rem2[1], m, occ[3], naocc)
                                    : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, occ[3], rem2[0], rem2[1], naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    ef_views.push_back(E_os[sb][pp](m_loc, All, All));
                                    const char* spec = (s == 0) ? "abcd <- ae ; bced" : "abcd <- ae ; edbc";
                                    auto& t = make_tmp4();
                                    cg::einsum(cg::EinsumFormatString(spec), &t, ef_views.back(), T_nb);
                                    add_P_v_a_bc(R, t, p_sgn * sgn);
                                }
                            }
                        }
                    }
                    for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                        const int m = lmos_dom[m_loc];
                        if (m < no_sb) {
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, qs, occ[0], occ[1], occ[2], m, naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                const double f_c = sgn * F_mi_t[sb][pl0](m_loc);
                                cg::axpy(-f_c, T_nb, &R);

                                ef_views.push_back(E_ss[sb][pl0](m_loc, All, All));
                                cg::einsum("abcd <- de ; abce", 1.0, &R, sgn, ef_views.back(), T_nb);

                                ef_views.push_back(F_os[sb][pl0](m_loc, All, All));
                                auto& t = make_tmp4();
                                cg::einsum("abcd <- ae ; ebcd", &t, ef_views.back(), T_nb);
                                add_P_v_a_bc(R, t, -sgn);
                            }
                        }
                        if (m < no_s) {
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, qs_same, occ[0], occ[1], occ[2], m, naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                ef_views.push_back(E_os[s][pl0](m_loc, All, All));
                                cg::einsum("abcd <- de ; abce", 1.0, &R, sgn, ef_views.back(), T_nb);
                            }
                        }
                    }

                    // 5. H
                    {
                        auto& th1 = make_tmp4();
                        cg::einsum("abcd <- abef ; efcd", 0.0, &th1, 0.5, H_ss[s], T4);
                        add_P_v_c_ab(R, th1, 1.0);
                        auto& th2 = make_tmp4();
                        cg::einsum("abcd <- cdef ; abef", 0.0, &th2, 1.0, H_os[s], T4);
                        add_P_v_c_ab(R, th2, 1.0);
                    }

                    // 6. A
                    for (int p = 0; p < 3; ++p) {
                        std::array<int, 2> rem2_p{};
                        int t_idx = 0;
                        for (int q = 0; q < 3; ++q) {
                            if (q != p) rem2_p[t_idx++] = pos[q];
                        }
                        const double p_sgn = (p % 2) ? -1.0 : 1.0;
                        const auto& T3 = get_t3_cube(spin_ssb, rem2_p[0], rem2_p[1], pl0);
                        auto& ta1 = make_tmp4();
                        cg::einsum("abcd <- abe ; ecd", &ta1, A_ss[s][pos[p]], T3);
                        add_P_v_c_ab(R, ta1, p_sgn);
                        auto& ta2 = make_tmp4();
                        cg::einsum("abcd <- cde ; abe", &ta2, A_os[s][pos[p]], T3);
                        add_P_v_c_ab(R, ta2, p_sgn);
                    }
                    {
                        const auto& T3 = get_t3_cube(spin_sss, pi0, pj0, pk0);
                        auto& ta3 = make_tmp4();
                        cg::einsum("abcd <- dce ; eab", &ta3, A_os[sb][pl0], T3);
                        add_P_v_c_ab(R, ta3, 1.0);
                    }

                    // 7. B, 8. I & J, 9. K, 10. L, 11. M over the 3 (pk | pi, pj) partitions of {0, 1, 2}
                    for (int t = 0; t < 3; ++t) {
                        const int pk = pos[kTriParts[t][0]];
                        const int pi = pos[kTriParts[t][1]];
                        const int pj = pos[kTriParts[t][2]];
                        const double tsgn = kTriSgn[t];

                        const auto& T3_mkl_ssb = get_t3_m_first(spin_ssb, pk, pl0);
                        const auto& T3_ijm_ssb = get_t3_m_last(spin_ssb, pi, pj);
                        const auto& T3_mij_sss = get_t3_m_first(spin_sss, pi, pj);
                        const auto& T3_mlk_sbs = get_t3_m_first(spin_sbsbs, pl0, pk);

                        // B:
                        auto& tb1 = make_tmp4();
                        cg::einsum("abcd <- am ; mbcd", &tb1, B_ss[s][pi * 4 + pj], T3_mkl_ssb);
                        add_P_v_a_bc(R, tb1, -tsgn);
                        auto& tb2 = make_tmp4();
                        cg::einsum("abcd <- am ; mbcd", &tb2, B_os[s][pk * 4 + pl0], T3_ijm_ssb);
                        add_P_v_a_bc(R, tb2, -tsgn);
                        cg::einsum("abcd <- dm ; mabc", 1.0, &R, -tsgn, B_os[sb][pl0 * 4 + pk], T3_mij_sss);

                        // I & J:
                        auto& tij = make_tmp4();
                        cg::einsum("abcd <- meab ; mecd", 0.0, &tij,  1.0, emit_I_s_ss(r4_graph, sid, s, pi, pj), T3_mkl_ssb);
                        cg::einsum("abcd <- meab ; medc", 1.0, &tij,  1.0, emit_I_s_sbsb(r4_graph, sid, sb, pi, pj), T3_mlk_sbs);
                        cg::einsum("abcd <- mecd ; meab", 1.0, &tij,  1.0, emit_I_s_ssb(r4_graph, sid, s, pk, pl0), T3_mij_sss);
                        cg::einsum("abcd <- medc ; mabe", 1.0, &tij,  1.0, emit_I_s_ssb(r4_graph, sid, sb, pl0, pk), T3_ijm_ssb);
                        cg::einsum("abcd <- mecd ; mabe", 1.0, &tij,  1.0, emit_J1(r4_graph, sid, s, pi, pj), T3_mkl_ssb);
                        cg::einsum("abcd <- meab ; mecd", 1.0, &tij, -1.0, emit_J2(r4_graph, sid, sb, pl0, pk), T3_ijm_ssb);
                        add_P_v_c_ab(R, tij, tsgn);

                        // K (pk as L):
                        auto& tk1 = make_tmp4();
                        cg::einsum("abcd <- mna ; mnbcd", &tk1, emit_K_os_ssb(r4_graph, sid, s, pi, pj, pl0), get_t3_mn_mid(spin_ssb, pk));
                        add_P_v_a_bc(R, tk1, -tsgn);
                        cg::einsum("abcd <- mnd ; mnabc", 1.0, &R, -0.5 * tsgn,
                                   emit_K_ss_ssb(r4_graph, sid, s, pi, pj, pl0), get_t3_mn_last(spin_sss, pk));

                        // L (pk as L):
                        auto& tl1 = make_tmp4();
                        cg::einsum("abcd <- mab ; mcd", &tl1, emit_L_sb_ssb_ss(r4_graph, sid, s, pi, pj, pl0), T_im_spin[s][sb][pk]);
                        add_P_v_c_ab(R, tl1, -tsgn);
                        auto& tl2 = make_tmp4();
                        cg::einsum("abcd <- mcd ; mab", &tl2, emit_L_s_ssb_os(r4_graph, sid, s, pi, pj, pl0), T_mi_spin[s][s][pk]);
                        add_P_v_c_ab(R, tl2, tsgn);

                        // M:
                        cg::einsum("abcd <- eabc ; ed", 1.0, &R, tsgn,
                                   emit_M_s_ss_sss(r4_graph, sid, s, pi, pj), T_ij_spin[s][sb][pk * 4 + pl0]);
                        auto& tm1 = make_tmp4();
                        cg::einsum("abcd <- eabd ; ce", &tm1,
                                   emit_M_sb_ss_ssb(r4_graph, sid, s, pi, pj), T_ij_spin[s][sb][pk * 4 + pl0]);
                        add_P_v_c_ab(R, tm1, tsgn);
                        auto& tm2 = make_tmp4();
                        cg::einsum("abcd <- eabd ; ce", &tm2,
                                   emit_M_s_os_ssb(r4_graph, sid, s, pk, pl0), T_ij_spin[s][s][pi * 4 + pj]);
                        add_P_v_c_ab(R, tm2, tsgn);
                    }

                    // K (pl as L) and L (pl as L):
                    {
                        auto& tkl = make_tmp4();
                        cg::einsum("abcd <- mna ; mnbcd", &tkl, emit_K_ss_sss(r4_graph, sid, s, pi0, pj0, pk0), get_t3_mn_last(spin_ssb, pl0));
                        add_P_v_a_bc(R, tkl, -0.5);
                        auto& tll = make_tmp4();
                        cg::einsum("abcd <- mab ; mcd", &tll, emit_L_sss(r4_graph, sid, s, pi0, pj0, pk0), T_mi_spin[s][sb][pl0]);
                        add_P_v_c_ab(R, tll, -1.0);
                    }
                }
                run_dlpno_graph(r4_graph);
            } else {
                // === TEMPLATE 3: 2+2 mixed-spin AABB (i < j alpha, k < l beta) ===
                const int pi0 = pos[0], pj0 = pos[1], pk0 = pos[2], pl0 = pos[3];
                const std::array<std::array<int, 2>, 2> pa_pairs = {
                    std::array<int, 2>{pi0, pj0}, std::array<int, 2>{pj0, pi0}};
                const std::array<std::array<int, 2>, 2> pb_pairs = {
                    std::array<int, 2>{pk0, pl0}, std::array<int, 2>{pl0, pk0}};
                constexpr std::array<double, 2> p2_sgn = {+1.0, -1.0};

                // 4. G via Shared XPNO
                add_xpno_G_contraction(sq, QuadrupleSpinCase::AABB, occ, 0, 1, G_ss[0][pi0 * 4 + pj0], 0.5);
                add_xpno_G_contraction(sq, QuadrupleSpinCase::AABB, occ, 2, 3, G_ss[1][pk0 * 4 + pl0], 0.5);
                for (int ua = 0; ua < 2; ++ua) {
                    for (int vb = 2; vb < 4; ++vb) {
                        add_xpno_G_contraction(sq, QuadrupleSpinCase::AABB, occ, ua, vb,
                                               G_os[0][pos[ua] * 4 + pos[vb]], 1.0);
                    }
                }

                // Pre-populate T3 cubes and banks used by Template 3 before CaptureGuard
                for (int ca = 0; ca < 2; ++ca) get_t3_cube(TripleSpinCase::BBA, pk0, pl0, pa_pairs[ca][1]);
                for (int cb = 0; cb < 2; ++cb) get_t3_cube(TripleSpinCase::AAB, pi0, pj0, pb_pairs[cb][1]);
                get_t3_m_last(TripleSpinCase::BBA, pk0, pl0);
                get_t3_m_last(TripleSpinCase::AAB, pi0, pj0);
                get_t3_m_first(TripleSpinCase::BBB, pk0, pl0);
                get_t3_m_first(TripleSpinCase::AAA, pi0, pj0);
                for (int ca = 0; ca < 2; ++ca) {
                    for (int cb = 0; cb < 2; ++cb) {
                        get_t3_m_first(TripleSpinCase::BBA, pb_pairs[cb][1], pa_pairs[ca][1]);
                        get_t3_m_first(TripleSpinCase::AAB, pa_pairs[ca][1], pb_pairs[cb][1]);
                    }
                }

                cg::Graph r4_graph("ro_ccsdtq_r4_22");
                int sid = 0;
                auto make_tmp4 = [&]() -> Tensor<double, 4>& {
                    return r4_graph.scratch<double, 4>("RO R4_tmp_" + std::to_string(sid++), nqno, nqno, nqno, nqno);
                };
                std::unordered_map<int, const Tensor<double, 4>*> nb_t4_in_graph;
                {
                    cg::CaptureGuard guard(r4_graph);
                    auto get_nb_t4 = [&](int nb_sq) -> const Tensor<double, 4>& {
                        auto it = nb_t4_in_graph.find(nb_sq);
                        if (it != nb_t4_in_graph.end()) return *(it->second);
                        const int nb_dom = spin_quadruplets_[nb_sq].domain;
                        if (nb_dom == q_dom) {
                            nb_t4_in_graph.emplace(nb_sq, &T_sq_ro_[nb_sq]);
                            return T_sq_ro_[nb_sq];
                        }
                        auto& T_p = emit_ro_project_4d(r4_graph, T_sq_ro_[nb_sq], get_S_nb_qno_view(nb_dom),
                                                       n_qno_ro_[nb_dom], nqno, "nb_" + std::to_string(nb_sq));
                        nb_t4_in_graph.emplace(nb_sq, &T_p);
                        return T_p;
                    };

                    // 1. F_ae_t
                    {
                        auto& t1 = make_tmp4();
                        cg::einsum("abcd <- ae ; ebcd", &t1, F_ae_t[0], T4);
                        add_P_v_ab(R, t1, 1.0);
                        auto& t2 = make_tmp4();
                        cg::einsum("abcd <- ce ; abed", &t2, F_ae_t[1], T4);
                        add_P_v_cd(R, t2, 1.0);
                    }

                    // 2. -F_mi_t and 3. E / F
                    for (int p = 0; p < 2; ++p) {
                        const int pp = pos[p];
                        const int other_a = occ[1 - p];
                        const double pa_s = (p == 0) ? +1.0 : -1.0;

                        for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                            const int m = lmos_dom[m_loc];
                            if (m < naocc) {
                                std::array<int, 4> nb_occ = occ;
                                nb_occ[p] = m;
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, QuadrupleSpinCase::AABB, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    const double f_c = sgn * F_mi_t[0][pp](m_loc);
                                    cg::axpy(-f_c, T_nb, &R);

                                    ef_views.push_back(E_ss[0][pp](m_loc, All, All));
                                    auto& t1 = make_tmp4();
                                    cg::einsum("abcd <- ae ; ebcd", &t1, ef_views.back(), T_nb);
                                    add_P_v_ab(R, t1, sgn);

                                    ef_views.push_back(F_os[0][pp](m_loc, All, All));
                                    auto& t2 = make_tmp4();
                                    cg::einsum("abcd <- ce ; abed", &t2, ef_views.back(), T_nb);
                                    add_P_v_cd(R, t2, -sgn);
                                }
                            }
                            if (m < nbocc) {
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, QuadrupleSpinCase::BBBA, m, occ[2], occ[3], other_a, naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    ef_views.push_back(E_os[1][pp](m_loc, All, All));
                                    auto& t = make_tmp4();
                                    cg::einsum("abcd <- ae ; ecdb", &t, ef_views.back(), T_nb);
                                    add_P_v_ab(R, t, pa_s * sgn);
                                }
                            }
                        }
                    }
                    for (int p = 2; p < 4; ++p) {
                        const int pp = pos[p];
                        const int other_b = occ[5 - p];
                        const double pb_s = (p == 2) ? +1.0 : -1.0;

                        for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                            const int m = lmos_dom[m_loc];
                            if (m < nbocc) {
                                std::array<int, 4> nb_occ = occ;
                                nb_occ[p] = m;
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, QuadrupleSpinCase::AABB, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    const double f_c = sgn * F_mi_t[1][pp](m_loc);
                                    cg::axpy(-f_c, T_nb, &R);

                                    ef_views.push_back(E_ss[1][pp](m_loc, All, All));
                                    auto& t1 = make_tmp4();
                                    cg::einsum("abcd <- ce ; abed", &t1, ef_views.back(), T_nb);
                                    add_P_v_cd(R, t1, sgn);

                                    ef_views.push_back(F_os[1][pp](m_loc, All, All));
                                    auto& t2 = make_tmp4();
                                    cg::einsum("abcd <- ae ; ebcd", &t2, ef_views.back(), T_nb);
                                    add_P_v_ab(R, t2, -sgn);
                                }
                            }
                            if (m < naocc) {
                                const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                    spin_quad_map_, QuadrupleSpinCase::AAAB, occ[0], occ[1], m, other_b, naocc);
                                if (nb_sq != -1) {
                                    const auto& T_nb = get_nb_t4(nb_sq);
                                    ef_views.push_back(E_os[0][pp](m_loc, All, All));
                                    auto& t = make_tmp4();
                                    cg::einsum("abcd <- ce ; abed", &t, ef_views.back(), T_nb);
                                    add_P_v_cd(R, t, pb_s * sgn);
                                }
                            }
                        }
                    }

                    // 5. H
                    cg::einsum("abcd <- abef ; efcd", 1.0, &R, 0.5, H_ss[0], T4);
                    cg::einsum("abcd <- cdef ; abef", 1.0, &R, 0.5, H_ss[1], T4);
                    {
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- acef ; ebfd", &t, H_os[0], T4);
                        add_P_v_ab_cd(R, t, 1.0);
                    }

                    // 6. A
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        const auto& T3_klq = get_t3_cube(TripleSpinCase::BBA, pk0, pl0, qa);
                        cg::einsum("abcd <- abe ; cde", 1.0, &R, sa, A_ss[0][pa], T3_klq);
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- ace ; edb", &t, A_os[0][pa], T3_klq);
                        add_P_v_ab_cd(R, t, sa);
                    }
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double sb_s = p2_sgn[cb];
                        const auto& T3_ijq = get_t3_cube(TripleSpinCase::AAB, pi0, pj0, qb);
                        cg::einsum("abcd <- cde ; abe", 1.0, &R, sb_s, A_ss[1][pb], T3_ijq);
                        auto& t = make_tmp4();
                        cg::einsum("abcd <- cae ; ebd", &t, A_os[1][pb], T3_ijq);
                        add_P_v_ab_cd(R, t, sb_s);
                    }

                    // 7. B
                    const auto& T3_klm_bba = get_t3_m_last(TripleSpinCase::BBA, pk0, pl0);
                    const auto& T3_ijm_aab = get_t3_m_last(TripleSpinCase::AAB, pi0, pj0);
                    {
                        auto& tb1 = make_tmp4();
                        cg::einsum("abcd <- am ; mcdb", &tb1, B_ss[0][pi0 * 4 + pj0], T3_klm_bba);
                        add_P_v_ab(R, tb1, -1.0);
                        auto& tb2 = make_tmp4();
                        cg::einsum("abcd <- cm ; mabd", &tb2, B_ss[1][pk0 * 4 + pl0], T3_ijm_aab);
                        add_P_v_cd(R, tb2, -1.0);
                    }
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        for (int cb = 0; cb < 2; ++cb) {
                            const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                            const double s_ab = sa * p2_sgn[cb];
                            auto& tb1 = make_tmp4();
                            cg::einsum("abcd <- am ; mcdb", &tb1, B_os[0][pa * 4 + pb],
                                       get_t3_m_first(TripleSpinCase::BBA, qb, qa));
                            add_P_v_ab(R, tb1, -s_ab);
                            auto& tb2 = make_tmp4();
                            cg::einsum("abcd <- cm ; mabd", &tb2, B_os[1][pb * 4 + pa],
                                       get_t3_m_first(TripleSpinCase::AAB, qa, qb));
                            add_P_v_cd(R, tb2, -s_ab);
                        }
                    }

                    // 8. I & J
                    cg::einsum("abcd <- meab ; mcde", 1.0, &R, 1.0, emit_I_s_ss(r4_graph, sid, 0, pi0, pj0), T3_klm_bba);
                    cg::einsum("abcd <- meab ; mecd", 1.0, &R, 1.0, emit_I_s_sbsb(r4_graph, sid, 1, pi0, pj0),
                               get_t3_m_first(TripleSpinCase::BBB, pk0, pl0));
                    cg::einsum("abcd <- mecd ; mabe", 1.0, &R, 1.0, emit_I_s_ss(r4_graph, sid, 1, pk0, pl0), T3_ijm_aab);
                    cg::einsum("abcd <- mecd ; meab", 1.0, &R, 1.0, emit_I_s_sbsb(r4_graph, sid, 0, pk0, pl0),
                               get_t3_m_first(TripleSpinCase::AAA, pi0, pj0));
                    {
                        auto& tj1 = make_tmp4();
                        cg::einsum("abcd <- meac ; medb", &tj1, emit_J1(r4_graph, sid, 0, pi0, pj0), T3_klm_bba);
                        add_P_v_ab_cd(R, tj1, 1.0);
                        auto& tj2 = make_tmp4();
                        cg::einsum("abcd <- meca ; mebd", &tj2, emit_J1(r4_graph, sid, 1, pk0, pl0), T3_ijm_aab);
                        add_P_v_ab_cd(R, tj2, 1.0);
                    }
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        for (int cb = 0; cb < 2; ++cb) {
                            const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                            const double s_ab = sa * p2_sgn[cb];
                            const auto& T3_mqaqb_aab = get_t3_m_first(TripleSpinCase::AAB, qa, qb);
                            const auto& T3_mqbqa_bba = get_t3_m_first(TripleSpinCase::BBA, qb, qa);
                            auto& ti = make_tmp4();
                            cg::einsum("abcd <- meac ; mebd", 0.0, &ti, 1.0, emit_I_s_ssb(r4_graph, sid, 0, pa, pb), T3_mqaqb_aab);
                            cg::einsum("abcd <- meca ; medb", 1.0, &ti, 1.0, emit_I_s_ssb(r4_graph, sid, 1, pb, pa), T3_mqbqa_bba);
                            add_P_v_ab_cd(R, ti, s_ab);
                            cg::einsum("abcd <- meab ; mcde", 1.0, &R, -s_ab, emit_J2(r4_graph, sid, 1, pb, pa), T3_mqbqa_bba);
                            cg::einsum("abcd <- mecd ; mabe", 1.0, &R, -s_ab, emit_J2(r4_graph, sid, 0, pa, pb), T3_mqaqb_aab);
                        }
                    }

                    // 9. K
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double sb_s = p2_sgn[cb];
                        auto& tk1 = make_tmp4();
                        cg::einsum("abcd <- mna ; nmcdb", &tk1, emit_K_os_ssb(r4_graph, sid, 0, pi0, pj0, pb),
                                   get_t3_mn_mid(TripleSpinCase::BBA, qb));
                        add_P_v_ab(R, tk1, -sb_s);
                        auto& tk2 = make_tmp4();
                        cg::einsum("abcd <- mnc ; mnabd", &tk2, emit_K_ss_ssb(r4_graph, sid, 0, pi0, pj0, pb),
                                   get_t3_mn_last(TripleSpinCase::AAB, qb));
                        add_P_v_cd(R, tk2, -0.5 * sb_s);
                    }
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        auto& tk1 = make_tmp4();
                        cg::einsum("abcd <- mnc ; nmabd", &tk1, emit_K_os_ssb(r4_graph, sid, 1, pk0, pl0, pa),
                                   get_t3_mn_mid(TripleSpinCase::AAB, qa));
                        add_P_v_cd(R, tk1, -sa);
                        auto& tk2 = make_tmp4();
                        cg::einsum("abcd <- mna ; mncdb", &tk2, emit_K_ss_ssb(r4_graph, sid, 1, pk0, pl0, pa),
                                   get_t3_mn_last(TripleSpinCase::BBA, qa));
                        add_P_v_ab(R, tk2, -0.5 * sa);
                    }

                    // 10. L
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double sb_s = p2_sgn[cb];
                        cg::einsum("abcd <- mab ; mcd", 1.0, &R, -sb_s,
                                   emit_L_sb_ssb_ss(r4_graph, sid, 0, pi0, pj0, pb), T_mi_spin[1][1][qb]);
                        auto& tl = make_tmp4();
                        cg::einsum("abcd <- mac ; mbd", &tl,
                                   emit_L_s_ssb_os(r4_graph, sid, 0, pi0, pj0, pb), T_mi_spin[0][1][qb]);
                        add_P_v_ab_cd(R, tl, sb_s);
                    }
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        cg::einsum("abcd <- mcd ; mab", 1.0, &R, -sa,
                                   emit_L_sb_ssb_ss(r4_graph, sid, 1, pk0, pl0, pa), T_mi_spin[0][0][qa]);
                        auto& tl = make_tmp4();
                        cg::einsum("abcd <- mca ; mdb", &tl,
                                   emit_L_s_ssb_os(r4_graph, sid, 1, pk0, pl0, pa), T_mi_spin[1][0][qa]);
                        add_P_v_ab_cd(R, tl, sa);
                    }

                    // 11. M
                    {
                        auto& tm1 = make_tmp4();
                        cg::einsum("abcd <- eabc ; de", &tm1, emit_M_sb_ss_ssb(r4_graph, sid, 0, pi0, pj0), T_ij_spin[1][1][pk0 * 4 + pl0]);
                        add_P_v_cd(R, tm1, -1.0);
                        auto& tm2 = make_tmp4();
                        cg::einsum("abcd <- ecda ; be", &tm2, emit_M_sb_ss_ssb(r4_graph, sid, 1, pk0, pl0), T_ij_spin[0][0][pi0 * 4 + pj0]);
                        add_P_v_ab(R, tm2, -1.0);
                    }
                    for (int ca = 0; ca < 2; ++ca) {
                        const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                        const double sa = p2_sgn[ca];
                        for (int cb = 0; cb < 2; ++cb) {
                            const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                            const double s_ab = sa * p2_sgn[cb];
                            auto& tm1 = make_tmp4();
                            cg::einsum("abcd <- eabc ; ed", &tm1,
                                       emit_M_s_os_ssb(r4_graph, sid, 0, pa, pb), T_ij_spin[0][1][qa * 4 + qb]);
                            add_P_v_cd(R, tm1, -s_ab);
                            auto& tm2 = make_tmp4();
                            cg::einsum("abcd <- ecda ; eb", &tm2,
                                       emit_M_s_os_ssb(r4_graph, sid, 1, pb, pa), T_ij_spin[1][0][qb * 4 + qa]);
                            add_P_v_ab(R, tm2, -s_ab);
                        }
                    }
                }
                run_dlpno_graph(r4_graph);
            }

            R_sq[sq] = std::move(R);
        }

        if (disk_qno_integrals_ro_) {
            q_ov_qno_ro_[q_dom] = Tensor<double, 3>(q_ov_qno_ro_[q_dom].name(), 0, 0, 0);
            q_vv_qno_ro_[q_dom] = Tensor<double, 3>(q_vv_qno_ro_[q_dom].name(), 0, 0, 0);
        }
    }

    // => Execute kl-batched XPNO hole-hole ladder pass via ComputeGraph (Eqs. (83)--(85)) <= //
    std::array<std::mutex, 256> r4_locks;
#pragma omp parallel for schedule(dynamic, 1) num_threads(xpno_threads_ro_)
    for (int canon_kl = 0; canon_kl < n_pairs; ++canon_kl) {
        const auto& tasks = xpno_tasks[canon_kl];
        if (tasks.empty()) continue;
        const int nxpno = n_xpno_ro_[canon_kl];
        if (nxpno == 0) continue;

        // Collect unique neighbor T_sq and all needed QNO <-> XPNO overlap tensors for canon_kl
        std::unordered_map<int, Tensor<double, 4>> T_xpno_local;
        std::unordered_map<int, Tensor<double, 2>> S_xpno_qno_cache;
        auto get_S_xpno_view = [&](int dom) -> const Tensor<double, 2>& {
            auto it = S_xpno_qno_cache.find(dom);
            if (it != S_xpno_qno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_xpno_ro_[canon_kl],
                subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_ro_[canon_kl],
                                        lmoquadruplet_to_paos_ro_[dom]),
                X_qno_ro_[dom]);
            return S_xpno_qno_cache.emplace(dom, std::move(S)).first->second;
        };

        std::vector<int> unique_nb_sqs;
        for (const auto& task : tasks) {
            get_S_xpno_view(spin_quadruplets_[task.target_sq].domain);
            for (const auto& [nb_sq, coeff] : task.terms) {
                if (T_xpno_local.find(nb_sq) != T_xpno_local.end()) continue;
                get_S_xpno_view(spin_quadruplets_[nb_sq].domain);
                T_xpno_local.emplace(nb_sq, Tensor<double, 4>("RO T_xpno", nxpno, nxpno, nxpno, nxpno));
                unique_nb_sqs.push_back(nb_sq);
            }
        }

        // Fuse ALL unique neighbor T_sq QNO -> XPNO 4-index projections for canon_kl into ONE ComputeGraph
        if (!unique_nb_sqs.empty()) {
            cg::Graph proj_graph("ro_ccsdtq_r4_xpno_project_t4");
            {
                cg::CaptureGuard guard(proj_graph);
                for (const int nb_sq : unique_nb_sqs) {
                    const int nb_dom = spin_quadruplets_[nb_sq].domain;
                    emit_ro_project_4d_into(proj_graph, T_sq_ro_[nb_sq], S_xpno_qno_cache.at(nb_dom),
                                            n_qno_ro_[nb_dom], nxpno, T_xpno_local.at(nb_sq),
                                            "xp_" + std::to_string(nb_sq));
                }
            }
            run_dlpno_graph(proj_graph);
        }

        // For each task, fuse G_ijmn * T_xpno accumulation + 4-index XPNO -> QNO back-projection into ONE ComputeGraph
        for (const auto& task : tasks) {
            const int target_sq = task.target_sq;
            const int target_dom = spin_quadruplets_[target_sq].domain;
            const int nqno_target = n_qno_ro_[target_dom];
            Tensor<double, 4> R_qno("RO R_qno_xpno", nqno_target, nqno_target, nqno_target, nqno_target);
            {
                cg::Graph ladder_graph("ro_ccsdtq_r4_xpno_hh_ladder_task");
                {
                    cg::CaptureGuard guard(ladder_graph);
                    auto& R_xpno = ladder_graph.scratch<double, 4>("RO R_xpno", nxpno, nxpno, nxpno, nxpno);
                    for (size_t t = 0; t < task.terms.size(); ++t) {
                        const auto& [nb_sq, coeff] = task.terms[t];
                        cg::permute("abcd <- abcd", t == 0 ? 0.0 : 1.0, &R_xpno, coeff, T_xpno_local.at(nb_sq));
                    }
                    emit_ro_project_4d_transpose_into(ladder_graph, R_xpno, S_xpno_qno_cache.at(target_dom),
                                                      nxpno, nqno_target, R_qno, "back");
                }
                run_dlpno_graph(ladder_graph);
            }
            {
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(target_sq) & 255]);
                R_sq[target_sq] += R_qno;
            }
        }
    }

    // Reimpose exact fermionic antisymmetry and SOMO spin-enforcement after XPNO ladder accumulation.
    const int n_sq = static_cast<int>(spin_quadruplets_.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int sq = 0; sq < n_sq; ++sq) {
        const auto& meta = spin_quadruplets_[sq];
        antisymmetrize_ro_t4_tensor(R_sq[sq], meta.spin);
        enforce_qno_t4(R_sq[sq], meta.spin, n_qno_ro_[meta.domain], nsomo);
    }
}

void RO_DLPNOCCSDTQ::ro_lccsdtq_iterations() {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_triplets = static_cast<int>(ijk_to_i_j_k_ro_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int n_sq = static_cast<int>(spin_quadruplets_.size());

    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};
    const std::array<Tensor<double, 2>, 2> F_lmo_pao_spin = {
        tensor_overlap(C_lmo_, F_reference_a_, C_pao_, "F_lmo_pao_a"),
        tensor_overlap(C_lmo_, F_reference_b_, C_pao_, "F_lmo_pao_b")};
    constexpr std::array<DoubleSpinCase, 3> kDoubleSpins = {
        DoubleSpinCase::AA, DoubleSpinCase::AB, DoubleSpinCase::BB};
    constexpr std::array<TripleSpinCase, 4> kTripleSpins = {
        TripleSpinCase::AAA, TripleSpinCase::AAB, TripleSpinCase::BBA, TripleSpinCase::BBB};

    // Precompute F_ia in diagonal PNO space for non-Brillouin correlation energy
    std::array<std::vector<Tensor<double, 1>>, 2> Fia_energy_spin;
    for (const SpinCase sigma : kSpins) {
        const int s = static_cast<int>(sigma);
        Fia_energy_spin[s].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            const int ii = i_j_to_ij_[i][i];
            const int npno_ii = n_pno_[ii];
            auto F_row = subtensor_rows_and_cols(F_lmo_pao_spin[s], {i}, lmopair_to_paos_[ii]);
            auto F_col = tensor_gemm<false, false>(F_row, X_pno_[ii], "Fia_col");
            Tensor<double, 1> F_vec("RO Fia_energy", npno_ii);
            ::memcpy(F_vec.data(), F_col.data(), static_cast<size_t>(npno_ii) * sizeof(double));
            Fia_energy_spin[s][i] = std::move(F_vec);
        }
        spin_enforcer(Fia_energy_spin[s], sigma);
    }

    // Initialize residual containers across T1, T2, T3, T4
    std::array<std::vector<Tensor<double, 1>>, 2> R_ia_spin;
    std::array<std::vector<std::vector<Tensor<double, 1>>>, 2> R_ia_buffer;
    for (int s = 0; s < 2; ++s) {
        R_ia_spin[s].resize(naocc);
        for (int i = 0; i < naocc; ++i) {
            R_ia_spin[s][i] = Tensor<double, 1>("RO R_ia", n_pno_[i_j_to_ij_[i][i]]);
            R_ia_spin[s][i].zero();
        }
        R_ia_buffer[s].resize(nthread_ro_);
        for (int th = 0; th < nthread_ro_; ++th) {
            R_ia_buffer[s][th].resize(naocc);
            for (int i = 0; i < naocc; ++i) {
                R_ia_buffer[s][th][i] = Tensor<double, 1>("RO R_ia_buf", n_pno_[i_j_to_ij_[i][i]]);
                R_ia_buffer[s][th][i].zero();
            }
        }
    }

    std::array<std::vector<Tensor<double, 2>>, 3> R_iajb_spin, Rn_iajb_spin;
    std::array<std::vector<std::vector<Tensor<double, 2>>>, 3> R_iajb_buffer;
    for (int ds = 0; ds < 3; ++ds) {
        R_iajb_spin[ds].resize(n_pairs);
        Rn_iajb_spin[ds].resize(n_pairs);
        for (int ij = 0; ij < n_pairs; ++ij) {
            R_iajb_spin[ds][ij] = Tensor<double, 2>("RO R_iajb", n_pno_[ij], n_pno_[ij]);
            R_iajb_spin[ds][ij].zero();
            Rn_iajb_spin[ds][ij] = Tensor<double, 2>("RO Rn_iajb", n_pno_[ij], n_pno_[ij]);
            Rn_iajb_spin[ds][ij].zero();
        }
        R_iajb_buffer[ds].resize(nthread_ro_);
        for (int th = 0; th < nthread_ro_; ++th) {
            R_iajb_buffer[ds][th].resize(n_pairs);
            for (int ij = 0; ij < n_pairs; ++ij) {
                R_iajb_buffer[ds][th][ij] = Tensor<double, 2>("RO R_iajb_buf", n_pno_[ij], n_pno_[ij]);
                R_iajb_buffer[ds][th][ij].zero();
            }
        }
    }

    std::array<std::vector<Tensor<double, 3>>, 4> R_iajbkc_spin;
    size_t n_active_t3 = 0;
    for (int ts = 0; ts < 4; ++ts) {
        R_iajbkc_spin[ts].resize(n_triplets);
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
            const int nt = n_tno_ro_[ijk];
            R_iajbkc_spin[ts][ijk] = Tensor<double, 3>("RO R3", nt, nt, nt);
            ++n_active_t3;
        }
    }

    std::vector<Tensor<double, 4>> R_sq(n_sq);
    for (int sq = 0; sq < n_sq; ++sq) {
        const int nq = n_qno_ro_[spin_quadruplets_[sq].domain];
        R_sq[sq] = Tensor<double, 4>("RO R4", nq, nq, nq, nq);
    }

    for (int s = 0; s < 2; ++s) T_m_qno_spin_[s].resize(n_domains);

    outfile->Printf("\n  ==> Local RO-CCSDTQ <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                           Corr. Energy    Delta E    RMS R1     RMS R2     RMS R3     RMS R4     Time (s)\n");

    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    const int n_microiterations = options_.get_int("DLPNO_QUADS_MICROITERATIONS");
    int iteration = 1;
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    double r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0, r_curr4 = 1.0;
    bool e_converged = false, r_converged = false;

    DIISManager diis(options_.get_int("DIIS_MAX_VECS"), "RO-LCCSDTQ DIIS",
                     DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::OnDisk);

    std::array<std::vector<double>, 2> R_ia_rms = {std::vector<double>(naocc, 0.0), std::vector<double>(naocc, 0.0)};
    std::array<std::vector<double>, 3> R_iajb_rms = {
        std::vector<double>(n_pairs, 0.0), std::vector<double>(n_pairs, 0.0), std::vector<double>(n_pairs, 0.0)};
    std::array<std::vector<double>, 4> R_iajbkc_rms = {
        std::vector<double>(n_triplets, 0.0), std::vector<double>(n_triplets, 0.0),
        std::vector<double>(n_triplets, 0.0), std::vector<double>(n_triplets, 0.0)};
    std::vector<double> R_sq_rms(n_sq, 0.0);

    while (!(e_converged && r_converged)) {
        const auto time_start = std::chrono::steady_clock::now();

        for (int miter = 0; miter < n_microiterations; ++miter) {
            // Project T1 into pair, triplet, and quadruplet virtual spaces
            form_projected_singles();

#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk_sorted = 0; ijk_sorted < n_triplets; ++ijk_sorted) {
                const int ijk = sorted_triplets_ro_[ijk_sorted];
                const int nlmo_ijk = static_cast<int>(lmotriplet_to_lmos_ro_[ijk].size());
                const int ntno_ijk = n_tno_ro_[ijk];
                for (int s = 0; s < 2; ++s) {
                    T_n_ijk_spin_[s][ijk] = Tensor<double, 2>("RO T_n_ijk", nlmo_ijk, ntno_ijk);
                    T_n_ijk_spin_[s][ijk].zero();
                }
                if (ntno_ijk == 0) continue;
                for (int l_loc = 0; l_loc < nlmo_ijk; ++l_loc) {
                    const int l = lmotriplet_to_lmos_ro_[ijk][l_loc];
                    const int ll = i_j_to_ij_[l][l];
                    auto S_ijk_ll = tensor_overlap(
                        X_tno_ro_[ijk],
                        subtensor_rows_and_cols(S_pao_, lmotriplet_to_paos_ro_[ijk], lmopair_to_paos_[ll]),
                        X_pno_[ll]);
                    for (const SpinCase sigma : kSpins) {
                        const int s = static_cast<int>(sigma);
                        if (sigma == SpinCase::Beta && l >= nbocc) continue;
                        auto row = T_n_ijk_spin_[s][ijk](l_loc, All);
                        cg::einsum("a <- ap ; p", &row, S_ijk_ll, T_ia_spin_[s][l]);
                        if (sigma == SpinCase::Alpha && nsomo > 0) {
                            for (int a = ntno_ijk - nsomo; a < ntno_ijk; ++a) T_n_ijk_spin_[s][ijk](l_loc, a) = 0.0;
                        }
                    }
                }
            }

            if (miter == 0) {
#pragma omp parallel for schedule(dynamic, 1)
                for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
                    const int q_dom = sorted_quadruplets_ro_[dom_sorted];
                    const int nlmo_q = static_cast<int>(lmoquadruplet_to_lmos_ro_[q_dom].size());
                    const int nqno_q = n_qno_ro_[q_dom];
                    for (int s = 0; s < 2; ++s) {
                        T_m_qno_spin_[s][q_dom] = Tensor<double, 2>("RO T_m_qno", nlmo_q, nqno_q);
                        T_m_qno_spin_[s][q_dom].zero();
                    }
                    if (nqno_q == 0) continue;
                    for (int m_loc = 0; m_loc < nlmo_q; ++m_loc) {
                        const int m = lmoquadruplet_to_lmos_ro_[q_dom][m_loc];
                        const int mm = i_j_to_ij_[m][m];
                        auto S_q_mm = tensor_overlap(
                            X_qno_ro_[q_dom],
                            subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_ro_[q_dom], lmopair_to_paos_[mm]),
                            X_pno_[mm]);
                        for (const SpinCase sigma : kSpins) {
                            const int s = static_cast<int>(sigma);
                            if (sigma == SpinCase::Beta && m >= nbocc) continue;
                            auto row = T_m_qno_spin_[s][q_dom](m_loc, All);
                            cg::einsum("a <- ap ; p", &row, S_q_mm, T_ia_spin_[s][m]);
                            if (sigma == SpinCase::Alpha && nsomo > 0) {
                                for (int a = nqno_q - nsomo; a < nqno_q; ++a) T_m_qno_spin_[s][q_dom](m_loc, a) = 0.0;
                            }
                        }
                    }
                }
            }

            // Update spin-resolved T1-dressed CCSD pair intermediates
            t1_ints_spin();
            t1_fock_spin(F_lmo_pao_spin);

            // (1) Quadruples residual and Jacobi update (on miter == 0)
            timer_on("RO-DLPNO-CCSDTQ : R_sq");
            if (miter == 0) {
                ro_compute_quadruples_residual(R_sq);

                r_curr4 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr4)
                for (int sq = 0; sq < n_sq; ++sq) {
                    const auto& meta = spin_quadruplets_[sq];
                    const QuadrupleSpinCase qs = meta.spin;
                    const int q_dom = meta.domain;
                    const auto& occ = meta.occ;
                    const auto spins = quad_spin_slots(qs);
                    const int nqno = n_qno_ro_[q_dom];
                    if (nqno == 0) continue;

                    const double nqno_sq = static_cast<double>(nqno) * nqno;
                    const double rms = std::sqrt(linear_algebra::dot(R_sq[sq], R_sq[sq])) / nqno_sq;
                    const double alpha = (std::fabs(rms) > std::fabs(R_sq_rms[sq])) ? quadruples_damping_ratio_ro_ : 0.0;
                    const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                             (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                             (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                             (*F_lmo_spin[spins[3]])(occ[3], occ[3]);

                    std::array<std::vector<double>, 4> f_vir_diag;
                    for (int ax = 0; ax < 4; ++ax) {
                        f_vir_diag[ax].resize(nqno);
                        const auto& Fv = F_qno_spin_[spins[ax]][q_dom];
                        for (int a = 0; a < nqno; ++a) f_vir_diag[ax][a] = Fv(a, a);
                    }

                    double* t_ptr = T_sq_ro_[sq].data();
                    const double* r_ptr = R_sq[sq].data();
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
                                    if (std::fabs(denom) > 1.0e-14) {
                                        t_ptr[base + d] -= (1.0 - alpha) * r_ptr[base + d] / denom;
                                    }
                                }
                            }
                        }
                    }
                    antisymmetrize_ro_t4_tensor(T_sq_ro_[sq], qs);
                    enforce_qno_t4(T_sq_ro_[sq], qs, nqno, nsomo);

                    R_sq_rms[sq] = rms;
                    r_curr4 += rms * rms;
                }
                r_curr4 = (n_sq > 0) ? std::sqrt(r_curr4 / n_sq) : 0.0;
            }
            timer_off("RO-DLPNO-CCSDTQ : R_sq");

            // (2) Triples residual (CCSDT + T4 -> R3) and Jacobi update (on miter == 0)
            timer_on("RO-DLPNO-CCSDTQ : R_iajbkc");
            if (miter == 0) {
                ro_add_t4_to_triples_residual(R_iajbkc_spin);

                r_curr3 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr3)
                for (int ijk_sorted = 0; ijk_sorted < n_triplets; ++ijk_sorted) {
                    const int ijk = sorted_triplets_ro_[ijk_sorted];
                    const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                    const int ntno = n_tno_ro_[ijk];
                    if (ntno == 0) continue;
                    const int ntno_alpha = ntno - nsomo;

                    for (const TripleSpinCase spin : kTripleSpins) {
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        const auto spins = get_spin_triple(spin);
                        const int s0 = static_cast<int>(spins[0]);
                        const int s1 = static_cast<int>(spins[1]);
                        const int s2 = static_cast<int>(spins[2]);
                        const double rms = tensor_rms(R_iajbkc_spin[ts][ijk]);
                        const double alpha =
                            (std::fabs(rms) > std::fabs(R_iajbkc_rms[ts][ijk])) ? quadruples_damping_ratio_ro_ : 0.0;
                        const double F_ijk =
                            (*F_lmo_spin[s0])(i, i) + (*F_lmo_spin[s1])(j, j) + (*F_lmo_spin[s2])(k, k);
                        const auto& Fa = F_tno_spin_[s0][ijk];
                        const auto& Fb = F_tno_spin_[s1][ijk];
                        const auto& Fc = F_tno_spin_[s2][ijk];
                        const int a_end = (spins[0] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int b_end = (spins[1] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int c_end = (spins[2] == SpinCase::Alpha) ? ntno_alpha : ntno;

                        for (int a = 0; a < a_end; ++a) {
                            const double f_a = Fa(a, a);
                            for (int b = 0; b < b_end; ++b) {
                                const double f_ab = f_a + Fb(b, b);
                                for (int c = 0; c < c_end; ++c) {
                                    const double denom = f_ab + Fc(c, c) - F_ijk;
                                    if (std::fabs(denom) > 1.0e-14) {
                                        T_iajbkc_spin_[ts][ijk](a, b, c) -=
                                            (1.0 - alpha) * R_iajbkc_spin[ts][ijk](a, b, c) / denom;
                                    }
                                }
                            }
                        }
                        antisymmetrize_ro_t3(T_iajbkc_spin_[ts][ijk], spin);
                        triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
                        R_iajbkc_rms[ts][ijk] = rms;
                        r_curr3 += rms * rms;
                    }
                }
                r_curr3 = (n_active_t3 > 0) ? std::sqrt(r_curr3 / n_active_t3) : 0.0;
            }
            timer_off("RO-DLPNO-CCSDTQ : R_iajbkc");

            // (3) Doubles residual (CCSDT + T4 -> R2) and Jacobi update
            timer_on("RO-DLPNO-CCSDTQ : R_iajb");
            ro_add_t4_to_doubles_residual(R_iajb_spin, Rn_iajb_spin, R_iajb_buffer);

            r_curr2 = 0.0;
            size_t n_strong_blocks = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr2, n_strong_blocks)
            for (int ij = 0; ij < n_pairs; ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                const int alpha_virtual_end = n_pno_[ij] - nsomo;

                for (const DoubleSpinCase ds_enum : kDoubleSpins) {
                    const int ds = static_cast<int>(ds_enum);
                    const auto spin_pair = get_spin_pair(ds_enum);
                    const SpinCase sigma1 = spin_pair.first, sigma2 = spin_pair.second;
                    const int s1 = static_cast<int>(sigma1), s2 = static_cast<int>(sigma2);
                    if (sigma1 == SpinCase::Beta && i >= nbocc) continue;
                    if (sigma2 == SpinCase::Beta && j >= nbocc) continue;

                    const double rms = tensor_rms(R_iajb_spin[ds][ij]);
                    const double alpha =
                        (std::fabs(rms) > std::fabs(R_iajb_rms[ds][ij])) ? quadruples_damping_ratio_ro_ : 0.0;
                    const int a_end = (sigma1 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];
                    const int b_end = (sigma2 == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ij];

                    for (int a = 0; a < a_end; ++a) {
                        for (int b = 0; b < b_end; ++b) {
                            const double denom = F_pno_spin_[s1][ij](a, a) + F_pno_spin_[s2][ij](b, b) -
                                                 (*F_lmo_spin[s1])(i, i) - (*F_lmo_spin[s2])(j, j);
                            if (std::fabs(denom) > 1.0e-14) {
                                T_iajb_spin_[ds][ij](a, b) -= (1.0 - alpha) * R_iajb_spin[ds][ij](a, b) / denom;
                            }
                        }
                    }
                    R_iajb_rms[ds][ij] = rms;
                    r_curr2 += rms * rms;
                    ++n_strong_blocks;
                }
            }
            for (const DoubleSpinCase ds_enum : kDoubleSpins) {
                double_spin_enforcer(T_iajb_spin_[static_cast<int>(ds_enum)], ds_enum);
            }
            restore_srolmp2_weak_amplitudes();
            r_curr2 = (n_strong_blocks > 0) ? std::sqrt(r_curr2 / n_strong_blocks) : 0.0;
            timer_off("RO-DLPNO-CCSDTQ : R_iajb");

            // (4) Singles residual (CCSDT; no direct T4 -> R1) and Jacobi update
            timer_on("RO-DLPNO-CCSDTQ : R_ia");
            ro_ccsdt_compute_R_ia(R_ia_spin, R_ia_buffer);

            r_curr1 = 0.0;
            size_t n_singles_blocks = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : r_curr1, n_singles_blocks)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const int alpha_virtual_end = n_pno_[ii] - nsomo;
                for (const SpinCase sigma : kSpins) {
                    const int s = static_cast<int>(sigma);
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;

                    const double rms = tensor_rms(R_ia_spin[s][i]);
                    const double alpha =
                        (std::fabs(rms) > std::fabs(R_ia_rms[s][i])) ? quadruples_damping_ratio_ro_ : 0.0;
                    const int a_end = (sigma == SpinCase::Alpha) ? alpha_virtual_end : n_pno_[ii];
                    for (int a = 0; a < a_end; ++a) {
                        const double denom = F_pno_spin_[s][ii](a, a) - (*F_lmo_spin[s])(i, i);
                        if (std::fabs(denom) > 1.0e-14) {
                            T_ia_spin_[s][i](a) -= (1.0 - alpha) * R_ia_spin[s][i](a) / denom;
                        }
                    }
                    R_ia_rms[s][i] = rms;
                    r_curr1 += rms * rms;
                    ++n_singles_blocks;
                }
            }
            for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
            r_curr1 = (n_singles_blocks > 0) ? std::sqrt(r_curr1 / n_singles_blocks) : 0.0;
            timer_off("RO-DLPNO-CCSDTQ : R_ia");
        }

        // Chunked DIIS over T1, strong-pair small-space T2, active T3, and optional T4.
        // Large-space T2 is lifted after DIIS solely for the completed energy.
        std::vector<std::pair<const double*, size_t>> T_read_blocks, R_read_blocks;
        std::vector<std::pair<double*, size_t>> T_write_blocks;
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < naocc; ++i) {
                T_read_blocks.emplace_back(T_ia_spin_[s][i].data(), T_ia_spin_[s][i].size());
                T_write_blocks.emplace_back(T_ia_spin_[s][i].data(), T_ia_spin_[s][i].size());
                R_read_blocks.emplace_back(R_ia_spin[s][i].data(), R_ia_spin[s][i].size());
            }
        }
        for (int ds = 0; ds < 3; ++ds) {
            for (int ij = 0; ij < n_pairs; ++ij) {
                const auto [i, j] = ij_to_i_j_[ij];
                if (i_j_to_ij_strong_[i][j] == -1) continue;
                T_read_blocks.emplace_back(T_iajb_spin_[ds][ij].data(), T_iajb_spin_[ds][ij].size());
                T_write_blocks.emplace_back(T_iajb_spin_[ds][ij].data(), T_iajb_spin_[ds][ij].size());
                R_read_blocks.emplace_back(R_iajb_spin[ds][ij].data(), R_iajb_spin[ds][ij].size());
            }
        }
        for (int ts = 0; ts < 4; ++ts) {
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
                auto& T3 = T_iajbkc_spin_[ts][ijk];
                const auto& R3 = R_iajbkc_spin[ts][ijk];
                T_read_blocks.emplace_back(T3.data(), T3.size());
                T_write_blocks.emplace_back(T3.data(), T3.size());
                R_read_blocks.emplace_back(R3.data(), R3.size());
            }
        }

        auto T_lower_chunks = flatten_diis_blocks(T_read_blocks, "RO-LCCSDTQ T123 DIIS");
        auto R_lower_chunks = flatten_diis_blocks(R_read_blocks, "RO-LCCSDTQ R123 DIIS");
        std::vector<SharedVector> T4_chunks, R4_chunks;
        if (extrapolate_t4_ro_) {
            T4_chunks = flatten_tensors_diis_chunked(T_sq_ro_, "RO-LCCSDTQ T4 DIIS");
            R4_chunks = flatten_tensors_diis_chunked(R_sq, "RO-LCCSDTQ R4 DIIS");
        }

        std::vector<SharedVector> T_diis_items, R_diis_items;
        T_diis_items.reserve(T_lower_chunks.size() + T4_chunks.size());
        T_diis_items.insert(T_diis_items.end(), T_lower_chunks.begin(), T_lower_chunks.end());
        T_diis_items.insert(T_diis_items.end(), T4_chunks.begin(), T4_chunks.end());
        R_diis_items.reserve(R_lower_chunks.size() + R4_chunks.size());
        R_diis_items.insert(R_diis_items.end(), R_lower_chunks.begin(), R_lower_chunks.end());
        R_diis_items.insert(R_diis_items.end(), R4_chunks.begin(), R4_chunks.end());

        if (iteration == 1) {
            diis.set_error_vector_size_from_list(R_diis_items);
            diis.set_vector_size_from_list(T_diis_items);
        }
        diis.add_entry_from_lists(R_diis_items, T_diis_items);
        R_diis_items.clear();
        R4_chunks.clear();
        R_lower_chunks.clear();
        diis.extrapolate_from_list(T_diis_items);

        copy_diis_blocks(T_lower_chunks, T_write_blocks);
        if (extrapolate_t4_ro_) copy_tensors_diis_chunked(T4_chunks, T_sq_ro_);

        // Re-impose spin masks, fermionic antisymmetry, and fixed weak-pair amplitudes after DIIS
        for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
        for (const DoubleSpinCase ds_enum : kDoubleSpins) {
            const int ds = static_cast<int>(ds_enum);
            if (ds_enum == DoubleSpinCase::AA || ds_enum == DoubleSpinCase::BB) {
                antisymmetrize_same_spin_doubles(T_iajb_spin_[ds]);
            }
            double_spin_enforcer(T_iajb_spin_[ds], ds_enum);
        }
        restore_srolmp2_weak_amplitudes();
        if (schur_) {
            for (int ds = 0; ds < 3; ++ds) lift_doubles(T_iajb_spin_[ds], T_iajb_large_spin_[ds], ds);
        }
        for (const TripleSpinCase spin : kTripleSpins) {
            const int ts = static_cast<int>(spin);
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk] || n_tno_ro_[ijk] == 0) continue;
                const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                antisymmetrize_ro_t3(T_iajbkc_spin_[ts][ijk], spin);
                triples_spin_enforcer(T_iajbkc_spin_[ts][ijk], spin, i, j, k);
            }
        }
        if (extrapolate_t4_ro_) {
#pragma omp parallel for schedule(dynamic, 1)
            for (int sq = 0; sq < n_sq; ++sq) {
                const auto& meta = spin_quadruplets_[sq];
                const int nqno = n_qno_ro_[meta.domain];
                if (nqno == 0) continue;
                antisymmetrize_ro_t4_tensor(T_sq_ro_[sq], meta.spin);
                enforce_qno_t4(T_sq_ro_[sq], meta.spin, nqno, nsomo);
            }
        }

        // Evaluate ROHF correlation energy (doubles + singles + non-Brillouin Fia term)
        e_prev = e_curr;
        std::tie(e_curr, e_weak) = ro_correlation_energy(Fia_energy_spin);

        const double r_tol = options_.get_double("R_CONVERGENCE");
        const double e_tol = options_.get_double("E_CONVERGENCE");
        r_converged = (std::fabs(r_curr1) < r_tol) && (std::fabs(r_curr2) < r_tol) &&
                      (std::fabs(r_curr3) < r_tol) && (std::fabs(r_curr4) < r_tol);
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        e_lccsdtq_ro_ = e_curr - e_weak;
        de_weak_ = e_weak;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
        outfile->Printf("  @RO-LCCSDTQ iter %3d: %16.12f %10.3e %10.3e %10.3e %10.3e %10.3e %8.2f\n",
                        iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2, r_curr3, r_curr4, iter_elapsed);

        ++iteration;
        if (iteration > max_iteration) {
            throw PSIEXCEPTION("Maximum RO-DLPNO-CCSDTQ iterations exceeded.");
        }
    }
}

double RO_DLPNOCCSDTQ::compute_energy() { return DLPNOCCSD::compute_energy(); }

double RO_DLPNOCCSDTQ::compute_orbital_reference_energy() {
    RO_DLPNOCCSDT::compute_orbital_reference_energy();
    if (brueckner_reference_rank_ == 4) {
        compute_ro_quadruples_correction_energy();
        compute_ro_full_quadruples_energy();
    }
    return scalar_variable("CURRENT ENERGY");
}

void RO_DLPNOCCSDTQ::post_ccsd_correction(DLPNOCCSDPhase phase) {
    if (brueckner_reference_rank_ < 4) {
        RO_DLPNOCCSDT_Q::post_ccsd_correction(phase);
        compute_ro_full_quadruples_energy();
    } else if (phase == DLPNOCCSDPhase::FinalBrueckner) {
        set_scalar_variable("BCCDTQ TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("BCCDTQ CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
        set_scalar_variable("DLPNO-BCCDTQ TOTAL ENERGY", scalar_variable("CURRENT ENERGY"));
        set_scalar_variable("DLPNO-BCCDTQ CORRELATION ENERGY", scalar_variable("CURRENT CORRELATION ENERGY"));
    }
}

double RO_DLPNOCCSDTQ::compute_ro_full_quadruples_energy() {
    require_converged_brueckner_reference(4, "RO-CCSDTQ");
    timer_on("RO-DLPNO-CCSDTQ");

    // Reset per-macro-iteration state cleanly (supports multiple RO-DLPNO-BCCDTQ orbital updates)
    disk_qno_integrals_ro_ = options_.get_bool("DLPNO_CCSDTQ_DISK_INTS");
    extrapolate_t4_ro_ = options_.get_bool("EXTRAPOLATE_T4");
    q_io_qno_ro_.clear();
    q_iv_qno_ro_.clear();
    q_ov_qno_ro_.clear();
    q_vv_qno_ro_.clear();

    ro_ccsdtq_print_header();

    const double xpno_tolerance = options_.get_double("T_CUT_XPNO");
    ro_xpno_transform(xpno_tolerance);

    timer_on("RO-DLPNO-CCSDTQ : Estimate Memory");
    ro_ccsdtq_estimate_memory();
    timer_off("RO-DLPNO-CCSDTQ : Estimate Memory");

    if (disk_qno_integrals_ro_) {
        qno_ints_etn_ro_.open_write(dlpno_etn_scratch_path("ro_dlpno_qno_ints", PSIF_DLPNO_QIA_QNO, this));
    }

    try {
        timer_on("RO-DLPNO-CCSDTQ : Compute Integrals");
        ro_ccsdtq_compute_integrals();
        release_df_integrals();
        timer_off("RO-DLPNO-CCSDTQ : Compute Integrals");

        timer_on("RO-DLPNO-CCSDTQ : RO-LCCSDTQ iterations");
        ro_lccsdtq_iterations();
        timer_off("RO-DLPNO-CCSDTQ : RO-LCCSDTQ iterations");
    } catch (...) {
        pno_qia_etn_.cleanup();
        pno_qab_etn_.cleanup();
        tno_ints_etn_ro_.cleanup();
        qno_ints_etn_ro_.cleanup();
        throw;
    }

    pno_qia_etn_.cleanup();
    pno_qab_etn_.cleanup();
    tno_ints_etn_ro_.cleanup();
    qno_ints_etn_ro_.cleanup();

    timer_off("RO-DLPNO-CCSDTQ");

    const double e_ccsdtq_corr = e_lccsdtq_ro_ + de_lccsdt_q_screened_ro_ +
                                 de_lccsd_t_screened_ro_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    const double e_ccsdtq_total = reference_energy_ + e_ccsdtq_corr;

    set_scalar_variable("CURRENT REFERENCE ENERGY", reference_energy_);
    set_scalar_variable("CCSDTQ CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsdtq_corr);
    set_scalar_variable("CCSDTQ TOTAL ENERGY", e_ccsdtq_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsdtq_total);
    set_scalar_variable("Q CORRECTION ENERGY", e_ccsdtq_total - variables_["CCSDT TOTAL ENERGY"]);

    if (schur_) set_scalar_variable("DLPNO LMP2 WEAK PAIR ENERGY", de_weak_);
    ro_ccsdtq_print_results();

    return e_ccsdtq_total;
}

void RO_DLPNOCCSDTQ::ro_ccsdtq_print_results() {
    const double t1diag = ro_t1_diagnostic();
    outfile->Printf("\n  ROHF T1 Diagnostic: %8.8f \n", t1diag);
    if (t1diag > 0.02) {
        outfile->Printf("    WARNING: ROHF T1 Diagnostic is greater than 0.02; single-reference "
                        "coupled-cluster results may be unreliable.\n");
    }
    set_scalar_variable("CC T1 DIAGNOSTIC", t1diag);

    const double total_correlation = e_lccsdtq_ro_ + de_lccsdt_q_screened_ro_ +
                                     de_lccsd_t_screened_ro_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ +
                                     de_pno_total_;
    const double total_energy = reference_energy_ + total_correlation;
    const double ccsdtq_minus_ccsdt = total_energy - variables_["CCSDT TOTAL ENERGY"];
    const double ccsdtq_minus_ccsdt_q = total_energy - variables_["CCSDT(Q) TOTAL ENERGY"];

    outfile->Printf("\n  Total RO-DLPNO-CCSDTQ Correlation Energy: %16.12f \n", total_correlation);
    outfile->Printf("    RO-LCCSDTQ Correlation Energy:            %16.12f \n", e_lccsdtq_ro_);
    outfile->Printf("    Screened Triplets Contribution:           %16.12f \n", de_lccsd_t_screened_ro_);
    outfile->Printf("    Screened Quadruplets Contribution:        %16.12f \n", de_lccsdt_q_screened_ro_);
    outfile->Printf("    Weak Pair Contribution:                   %16.12f \n", de_weak_);
    outfile->Printf("    Eliminated Pair MP2 Correction:           %16.12f \n", de_lmp2_eliminated_);
    outfile->Printf("    Dipole Pair Correction:                   %16.12f \n", de_dipole_);
    outfile->Printf("    PNO Truncation Correction:                %16.12f \n", de_pno_total_);
    outfile->Printf("    RO-CCSDTQ - RO-CCSDT Energy:              %16.12f \n", ccsdtq_minus_ccsdt);
    outfile->Printf("    RO-CCSDTQ - RO-CCSDT(Q) Energy:           %16.12f \n", ccsdtq_minus_ccsdt_q);
    outfile->Printf("\n\n  @Total RO-DLPNO-CCSDTQ Energy: %16.12f \n\n", total_energy);
}

}  // namespace dlpno
}  // namespace psi
