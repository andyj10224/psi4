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
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

using einsums::All;
using einsums::RuntimeTensor;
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
    if (nsomo <= 0) return;
    const int nqno_ext = nqno - nsomo;
    auto spins = quad_spin_slots(qs);
    if (spins[0] == 1 && spins[1] == 1 && spins[2] == 1 && spins[3] == 1) return;
    // Walk contiguous rows from the slowest to the fastest axis. Psi4 uses
    // row-major storage, but a column-major QNO block has a contiguous first axis.
    if (!T.is_row_major()) std::reverse(spins.begin(), spins.end());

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

/// Direct 4-index overlap projection via 4 cyclic left-shift DGEMMs on thread-local scratch:
/// 4-index QNO/XPNO overlap projection via Einsums cg::einsum:
///   transpose_X == false: out(i,j,k,l) = beta * out + alpha * sum_{a,b,c,d} X(i,a) X(j,b) X(k,c) X(l,d) A(a,b,c,d)
///   transpose_X == true:  out(i,j,k,l) = beta * out + alpha * sum_{a,b,c,d} X(a,i) X(b,j) X(c,k) X(d,l) A(a,b,c,d)
void ro_project_4d_into(const Tensor<double, 4>& A, const Tensor<double, 2>& X,
                        int dim_old, int dim_new, double alpha, double beta,
                        TensorView<double, 4> out, bool transpose_X = false) {
    const size_t n_old = static_cast<size_t>(dim_old);
    const size_t n_new = static_cast<size_t>(dim_new);
    if (n_old == 0 || n_new == 0) {
        if (beta == 0.0 && n_new > 0) out.zero();
        return;
    }
    Tensor<double, 4> t1("ro_q4_proj_1", n_new, n_old, n_old, n_old);
    Tensor<double, 4> t2("ro_q4_proj_2", n_new, n_new, n_old, n_old);
    Tensor<double, 4> t3("ro_q4_proj_3", n_new, n_new, n_new, n_old);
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

// Two free occupied labels cost L^2 q^3 per spin and occupied position.
// Target 8 MiB per panel, retaining at least one complete row of projected triples.
size_t ro_t3_panel_rows(size_t nlmo, size_t nqno) {
    const size_t row = checked_mul_size(checked_mul_size(nlmo, nqno), checked_mul_size(nqno, nqno));
    constexpr size_t panel_words = (8 * 1024 * 1024) / sizeof(double);
    return std::max<size_t>(1, std::min(nlmo, panel_words / std::max<size_t>(1, row)));
}

// T3-dependent terms of A_ss and A_os (analogue of Eq. (37)).
// The first stored occupied index is m in the first three terms, n in the fourth.
struct RoQuadAT3Graph : DlpnoSymbolicGraph {
    Tensor<double, 4> g_ss{"g_ss", 1, 1, 1, 1}, g_sb{"g_sb", 1, 1, 1, 1};
    Tensor<double, 4> g_bb{"g_bb", 1, 1, 1, 1}, g_bs{"g_bs", 1, 1, 1, 1};
    Tensor<double, 5> T_sss{"T_sss", 1, 1, 1, 1, 1}, T_ssb{"T_ssb", 1, 1, 1, 1, 1}, T_bbs{"T_bbs", 1, 1, 1, 1, 1};
    Tensor<double, 3> A_ss{"A_ss", 1, 1, 1}, A_os{"A_os", 1, 1, 1};

    RoQuadAT3Graph() : DlpnoSymbolicGraph("ro_ccsdtq_A_T3") {
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("abe <- menf ; mnabf", 1.0, &A_ss, -1.0, g_ss, T_sss);
            cg::einsum("abe <- menf ; mnabf", 1.0, &A_ss,  1.0, g_sb, T_ssb);
            cg::einsum("abe <- menf ; mnbfa", 1.0, &A_os, -1.0, g_bb, T_bbs);
            // +(me|nf)^{sb,s} T3_ssb[s](n, pa, m, a, f, b): here m_loc is axis 1 of T3_mn_mid(n, pa, m)!
            cg::einsum("abe <- menf ; nmafb", 1.0, &A_os,  1.0, g_bs, T_ssb);
        }
        for (auto* g : {&g_ss, &g_sb, &g_bb}) graph.annotate_dims(*g, {"panel", "q", "L", "q"});
        graph.annotate_dims(g_bs, {"L", "q", "panel", "q"});
        for (auto* T : {&T_sss, &T_ssb, &T_bbs}) graph.annotate_dims(*T, {"panel", "L", "q", "q", "q"});
        graph.annotate_dims(A_ss, {"q", "q", "q"});
        graph.annotate_dims(A_os, {"q", "q", "q"});
        finalize_symbolic();
    }
};

/// Direct 4-index virtual basis projection returning a newly allocated rank-4 tensor.
Tensor<double, 4> ro_project_4d(const Tensor<double, 4>& A, const Tensor<double, 2>& X,
                                int dim_old, int dim_new, std::optional<DlpnoQuadProj4Graph>& projection) {
    const size_t n_new = static_cast<size_t>(dim_new);
    Tensor<double, 4> out("ro_proj4", n_new, n_new, n_new, n_new);
    // Small domains favor four eager contractions. Reuse the RHF template for larger projections.
    if (std::min(dim_old, dim_new) >= 16) {
        if (!projection) projection.emplace();
        projection->run(A, X, out);
    } else {
        ro_project_4d_into(A, X, dim_old, dim_new, 1.0, 0.0,
                           TensorView<double, 4>(out.data(), Dim<4>{n_new, n_new, n_new, n_new}));
    }
    return out;
}

/// Factored exact S4 virtual antisymmetrizer A_{abcd} (Template 1: AAAA / BBBB).
/// Uses 7 Einsums 2.0 permute calls instead of 24:
///   Y = (1 - P_ab) G; Z = (1 - P_cd) Y;
///   A(G) = scale * (1 - P_bc + P_bc P_cd + P_ab P_bc - P_ab P_bc P_cd + P_ac P_bd) Z.
void antisymmetrize_t4_same(Tensor<double, 4>& G, double scale = 1.0) {
    const size_t n = static_cast<size_t>(G.dim(0));
    Tensor<double, 4> Y("RO asym_Y", n, n, n, n);
    Tensor<double, 4> Z("RO asym_Z", n, n, n, n);

    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &Z,  1.0, Y);
    cg::permute("abcd <- abdc", 1.0, &Z, -1.0, Y);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Z);
    cg::permute("abcd <- acbd", 1.0, &G, -scale, Z);
    cg::permute("abcd <- adbc", 1.0, &G,  scale, Z);
    cg::permute("abcd <- bcad", 1.0, &G,  scale, Z);
    cg::permute("abcd <- bdac", 1.0, &G, -scale, Z);
    cg::permute("abcd <- cdab", 1.0, &G,  scale, Z);
}

/// Factored exact S3 virtual antisymmetrizer A_{abc} with d fixed (Template 2: AAAB / BBBA).
void antisymmetrize_t4_31(Tensor<double, 4>& G, double scale = 1.0) {
    const size_t n = static_cast<size_t>(G.dim(0));
    Tensor<double, 4> Y("RO asym_Y", n, n, n, n);

    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Y);
    cg::permute("abcd <- acbd", 1.0, &G, -scale, Y);
    cg::permute("abcd <- bcad", 1.0, &G,  scale, Y);
}

/// Factored exact S2 x S2 virtual antisymmetrizer A_{ab} A_{cd} (Template 3: AABB).
void antisymmetrize_t4_22(Tensor<double, 4>& G, double scale = 1.0) {
    const size_t n = static_cast<size_t>(G.dim(0));
    Tensor<double, 4> Y("RO asym_Y", n, n, n, n);

    cg::permute("abcd <- abcd", 0.0, &Y,  1.0, G);
    cg::permute("abcd <- bacd", 1.0, &Y, -1.0, G);

    cg::permute("abcd <- abcd", 0.0, &G,  scale, Y);
    cg::permute("abcd <- abdc", 1.0, &G, -scale, Y);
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

/// Ordered equal-spin virtual tuples for the spin-integrated form of Jiang (2026),
/// Eqs. (33), (35) and (37)--(50). Only alpha excludes the trailing SOMOs. Both T4 and R4 store
/// sqrt(n_alpha! n_beta!) times each representative, preserving the dense Pulay
/// metric. The layout is also used for XPNOs, where no intermediate axis is masked.
struct ROQuadSpace {
    // The tuple loops supply valid indices. Use fixed-rank strides to avoid building
    // a dynamic index vector per signed image, in either Einsums storage order.
    template <typename Block, typename... Indices>
    static auto& element(Block& tensor, Indices... indices) {
        return tensor.data()[einsums::indices_to_sentinel(tensor.strides(), indices...)];
    }

    const std::array<int, 4> spins;
    const int n, nsomo;
    const double weight;

    ROQuadSpace(QuadrupleSpinCase spin, int rank, int somo)
        : spins(quad_spin_slots(spin)), n(rank), nsomo(somo),
          weight(std::sqrt(spins[0] == spins[3] ? 24.0 : spins[1] == spins[2] ? 6.0 : 4.0)) {}

    // C(n - nsomo, n_alpha) C(n, n_beta)
    size_t size() const {
        size_t words = 1;
        for (const int sigma : {0, 1}) {
            const int extent = sigma == 0 ? n - nsomo : n;
            const int k = std::count(spins.begin(), spins.end(), sigma);
            if (extent < k) return 0;
            size_t combinations = 1;
            for (int i = 1; i <= k; ++i) combinations = checked_mul_size(combinations, extent - i + 1) / i;
            words = checked_mul_size(words, combinations);
        }
        return words;
    }

    template <typename Operation>
    void ordered(Operation apply) const {
        const int ab = spins[0] == 0 ? n - nsomo : n;
        const int nc = spins[2] == 0 ? n - nsomo : n;
        const int nd = spins[3] == 0 ? n - nsomo : n;
        size_t pos = 0;
        for (int a = 0; a < ab; ++a)
            for (int b = a + 1; b < ab; ++b)
                for (int c = spins[1] == spins[2] ? b + 1 : 0; c < nc; ++c)
                    for (int d = spins[2] == spins[3] ? c + 1 : 0; d < nd; ++d)
                        apply(pos++, a, b, c, d);
        assert(pos == size());
    }

    // Visit the 24, 6 or 4 signed images without storing a fourth-power index map.
    // Dividing by the same weight gives both expansion and its adjoint (projection).
    template <typename Operation>
    void images(Operation apply) const {
        // For AABB apply (1-P_ab)(1-P_cd) directly.
        if (spins[1] != spins[2]) {
            ordered([&](size_t pos, int a, int b, int c, int d) {
                apply(pos, a, b, c, d, 0.5);
                apply(pos, b, a, c, d, -0.5);
                apply(pos, a, b, d, c, -0.5);
                apply(pos, b, a, d, c, 0.5);
            });
            return;
        }
        // AAAB/BBBA have the six signed permutations of abc. For AAAA/BBBB,
        // cyclically move each virtual into the last slot (a four-cycle is odd).
        const int rotations = spins[0] == spins[3] ? 4 : 1;
        const double scale = 1.0 / weight;
        ordered([&](size_t pos, int a, int b, int c, int d) {
            for (int r = 0; r < rotations; ++r) {
                const double sign = r % 2 ? -scale : scale;
                apply(pos, a, b, c, d, sign);
                apply(pos, b, a, c, d, -sign);
                apply(pos, b, c, a, d, sign);
                apply(pos, c, b, a, d, -sign);
                apply(pos, c, a, b, d, sign);
                apply(pos, a, c, b, d, -sign);
                const int first = a;
                a = b;
                b = c;
                c = d;
                d = first;
            }
        });
    }

    // Only the current source is expanded for dense A--M and Eq. (95) contractions.
    Tensor<double, 4> expand(const Tensor<double, 1>& packed) const {
        Tensor<double, 4> T("RO T4", n, n, n, n);
        T.zero();
        assert(packed.size() == size());
        if (!packed.size()) return T;
        const auto* values = packed.data();
        images([&](size_t pos, int a, int b, int c, int d, double factor) {
            element(T, a, b, c, d) = factor * values[pos];
        });
        return T;
    }

    // Project the raw A--M residual (Eqs. (37)--(50)), including exchange, before discarding it.
    // E.g. Rhat_abcd = (R_abcd - R_bacd - R_abdc + R_badc)/2 for AABB.
    void project(const Tensor<double, 4>& R, Tensor<double, 1>& packed) const {
        assert(packed.size() == size());
        if (!packed.size()) return;
        packed.zero();
        auto* values = packed.data();
        images([&](size_t pos, int a, int b, int c, int d, double factor) {
            values[pos] += factor * element(R, a, b, c, d);
        });
    }
};

// The 2+2 spin case has the largest ordered space at a given common rank.
size_t ro_xpno_words(int nx) { return ROQuadSpace(QuadrupleSpinCase::AABB, nx, 0).size(); }

/// Eqs. (83)--(85). Transform CD with I = (A<B) fixed, then AB with J = (c,d)
/// fixed. Each pass has two cubic-index matrix products, retaining O(n^5) work.
/// The same S acts on all four slots, so the transformed block stays antisymmetric.
struct ROQuadPairProjection : DlpnoSymbolicGraph {
    Tensor<double, 3> T{"T", 1, 1, 1}, U{"U", 1, 1, 1};
    Tensor<double, 2> S{"S", 1, 1};

    ROQuadPairProjection() : DlpnoSymbolicGraph("RO packed XPNO pair projection") {
        auto& W = graph.scratch<double, 3>("W", 1, 1, 1);
        {
            const cg::CaptureGuard guard(graph);
            cg::einsum("dIC <- dD ; ICD", 0.0, &W, 1.0, S, T);
            cg::einsum("cdI <- cC ; dIC", 0.0, &U, 1.0, S, W);
        }
        graph.annotate_dims(T, {"pairs", "old", "old"});
        graph.annotate_dims(S, {"new", "old"});
        graph.annotate_dims(U, {"new", "new", "pairs"});
        finalize_symbolic();
    }

    Tensor<double, 1> run(const Tensor<double, 1>& src, const Tensor<double, 2>& overlap,
                          QuadrupleSpinCase spin, int old_somo, int new_somo) {
        const int q = overlap.dim(1), x = overlap.dim(0);
        const ROQuadSpace in(spin, q, old_somo), out(spin, x, new_somo);
        Tensor<double, 1> dst("Projected RO T4", out.size());
        if (!src.size() || !dst.size()) {
            if (dst.size()) dst.zero();
            return dst;
        }
        // AB are always equal-spin. CD are unlike only for AAAB and BBBA.
        const int nab = q * (q - 1) / 2;
        const bool like_cd = in.spins[2] == in.spins[3];
        const int ncd = like_cd ? x * (x - 1) / 2 : x * x;
        Tensor<double, 3> T_Icd("T_Icd", x, x, nab);
        {
            Tensor<double, 3> T_ICD("T_ICD", nab, q, q);
            T_ICD.zero();
            const auto* values = src.data();
            in.images([&](size_t pos, int a, int b, int c, int d, double factor) {
                if (a < b) ROQuadSpace::element(T_ICD, b * (b - 1) / 2 + a, c, d) = factor * values[pos];
            });
            execute_bound("T", T_ICD, "S", overlap, "U", T_Icd);
        }
        Tensor<double, 3> T_JAB("T_JAB", ncd, q, q);
        T_JAB.zero();
        for (int c = 0; c < x; ++c)
            for (int d = like_cd ? c + 1 : 0; d < x; ++d) {
                const int j = like_cd ? d * (d - 1) / 2 + c : c * x + d;
                for (int b = 1; b < q; ++b)
                    for (int a = 0; a < b; ++a) {
                        const double v = ROQuadSpace::element(T_Icd, c, d, b * (b - 1) / 2 + a);
                        ROQuadSpace::element(T_JAB, j, a, b) = v;
                        ROQuadSpace::element(T_JAB, j, b, a) = -v;
                    }
            }
        Tensor<double, 3> T_abJ("T_abJ", x, x, ncd);
        execute_bound("T", T_JAB, "S", overlap, "U", T_abJ);
        auto* values = dst.data();
        out.ordered([&](size_t pos, int a, int b, int c, int d) {
            const int j = like_cd ? d * (d - 1) / 2 + c : c * x + d;
            values[pos] = out.weight * ROQuadSpace::element(T_abJ, a, b, j);
        });
        return dst;
    }
};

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
    print_pno_convergence();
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
    save_quads_record(label, quad_tensor_offsets_, sq, tensor.data());
}

Tensor<double, 4> RO_DLPNOCCSDT_Q::load_ro_quadruples_tensor(const std::string& label, int sq) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
    Tensor<double, 4> tensor(label, nq, nq, nq, nq);
    load_quads_record(label, quad_tensor_offsets_, sq, tensor.data());
    return tensor;
}

void RO_DLPNOCCSDT_Q::save_ro_quadruplet_energy_intermediates(
    const ROQuadrupletEnergyIntermediates& intermediates, int q_dom) {
    const size_t words = quad_energy_offsets_[q_dom + 1] - quad_energy_offsets_[q_dom];
    std::vector<double> buffer;
    buffer.reserve(words);
    for (const auto& block : intermediates.K_iabe) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& block : intermediates.K_iajm) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& block : intermediates.K_iajb) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    for (const auto& spin : intermediates.T2_qno) {
        for (const auto& block : spin) buffer.insert(buffer.end(), block.data(), block.data() + block.size());
    }
    if (buffer.size() != words) throw PSIEXCEPTION("Inconsistent DLPNO quadruplet energy record size.");
    save_quads_record("Energy Intermediates", quad_energy_offsets_, q_dom, buffer.data());
}

RO_DLPNOCCSDT_Q::ROQuadrupletEnergyIntermediates RO_DLPNOCCSDT_Q::load_ro_quadruplet_energy_intermediates(int q_dom) {
    const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
    const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
    ROQuadrupletEnergyIntermediates intermediates;
    std::vector<double> buffer(quad_energy_offsets_[q_dom + 1] - quad_energy_offsets_[q_dom]);
    load_quads_record("Energy Intermediates", quad_energy_offsets_, q_dom, buffer.data());
    const double* in = buffer.data();
    for (auto& block : intermediates.K_iabe) {
        block = Tensor<double, 3>("K_iabe", nq, nq, nq);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& block : intermediates.K_iajm) {
        block = Tensor<double, 2>("K_iajm", nq, nlmo);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& block : intermediates.K_iajb) {
        block = Tensor<double, 2>("K_iajb", nq, nq);
        std::copy_n(in, block.size(), block.data());
        in += block.size();
    }
    for (auto& spin : intermediates.T2_qno) {
        for (auto& block : spin) {
            block = Tensor<double, 2>("T2_qno", nq, nq);
            std::copy_n(in, block.size(), block.data());
            in += block.size();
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

    const size_t spin_bytes = spin_quadruplets_.size() *
        (sizeof(spin_quadruplets_[0]) + sizeof(int) + sizeof(std::pair<const size_t, int>));
    const size_t domain_bytes = ijkl_to_i_j_k_l_ro_.size() *
        (sizeof(ijkl_to_i_j_k_l_ro_[0]) + 4 * sizeof(std::vector<int>)) +
        i_j_k_l_to_ijkl_ro_.size() * sizeof(*i_j_k_l_to_ijkl_ro_.begin()) + spin_bytes;
    quadruplet_domain_words_ = (domain_bytes + sizeof(double) - 1) / sizeof(double);
    check_quadruples_memory(checked_add_size(retained_lower_rank_memory_, quadruplet_domain_words_),
                             "DLPNO quadruplet domains");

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
    const size_t workspace = qno_workspace(lmoquadruplet_to_paos_ro_, lmoquadruplet_to_lmos_ro_,
                                           lmoquadruplet_to_ribfs_ro_, nthread_ro_) + F_pao_a_.size();
    std::atomic<size_t> transform_words{workspace};
    const size_t budget = 0.9 * memory_ / sizeof(double);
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
    cg::axpy(1.0, F_pao_b_, &F_pao_avg);
    cg::scale(0.5, &F_pao_avg);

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

        std::vector<int> paos_ext(paos_dom.begin(), paos_dom.begin() + npao_ext);
        auto S_pao_ext = subtensor_rows_and_cols(S_pao_, paos_ext, paos_ext);
        auto F_pao_ext = subtensor_rows_and_cols(F_pao_avg, paos_ext, paos_ext);

        Tensor<double, 2> X_pao_ext;
        Tensor<double, 1> e_pao_ext;
        std::tie(X_pao_ext, e_pao_ext) = orthocanonicalizer_tensor(S_pao_ext, F_pao_ext);
        F_pao_ext = tensor_project(X_pao_ext, F_pao_ext, true, "F_pao_ext");

        const int nvir_ext = static_cast<int>(F_pao_ext.dim(0));
        // Six-pair spin-averaged quadruplet density D_ijkl = (1/6) sum_{p<q} S_pq^T D_pq S_pq,
        // open-shell analogue of closed-shell Eq. (41). Because S_pao_ is block-diagonal
        // between external PAOs and SOMOs, subtensor_rows_and_cols(..., paos_ext) projects
        // cleanly into the external virtual span.
        std::array<Tensor<double, 2>, 6> S_pq_pao_list;
        for (int p = 0; p < 6; ++p) {
            S_pq_pao_list[p] = subtensor_rows_and_cols(S_pao_, lmopair_to_paos_[pair_ids[p]], paos_ext);
        }
        Tensor<double, 2> D_ijkl("D_ijkl", nvir_ext, nvir_ext);
        D_ijkl.zero();
        for (int p = 0; p < 6; ++p) {
            const int pq = pair_ids[p];
            const auto S_mid = tensor_gemm<true, false>(X_pno_[pq], S_pq_pao_list[p]);
            const auto S_pq = tensor_gemm<false, false>(S_mid, X_pao_ext);
            const auto SD = tensor_gemm<true, false>(S_pq, D_ij_list[pq]);
            cg::gemm<false, false>(1.0 / 6.0, SD, S_pq, 1.0, &D_ijkl);
        }

        Tensor<double, 1> qno_occ;
        Tensor<double, 2> U_qno = tensor_syev_descending(D_ijkl, qno_occ);

        double occ_total = 0.0;
        for (int a = 0; a < nvir_ext; ++a) occ_total += std::max(0.0, qno_occ(a));

        double qno_cutoff = use_tuple_cutoffs ? qno_cutoff_ro_[q_dom] : t_cut_qno;
        if (i == j || i == k || i == l || j == k || j == l || k == l) qno_cutoff *= t_cut_qno_diag_scale;

        const int minimum_ext = std::min(nvir_ext, min_qnos_ext);
        int nqno_ext = minimum_ext;
        while (nqno_ext < nvir_ext && qno_occ(nqno_ext) >= qno_cutoff) ++nqno_ext;

        double occ_curr = 0.0;
        for (int a = 0; a < nqno_ext; ++a) occ_curr += std::max(0.0, qno_occ(a));

        U_qno = tensor_subcols(U_qno, static_cast<size_t>(nqno_ext), "U_qno");

        Tensor<double, 2> qno_canon;
        Tensor<double, 1> e_qno_ext;
        std::tie(qno_canon, e_qno_ext) = canonicalizer_tensor(U_qno, F_pao_ext);
        Tensor<double, 2> X_qno_ext =
            tensor_gemm<false, false>(X_pao_ext, tensor_gemm<false, false>(U_qno, qno_canon), "X_qno_ext");

        occ_qno[q_dom] = std::max(0.0, qno_occ(nqno_ext - 1));
        trace_qno[q_dom] = occ_total > 0.0 ? occ_curr / occ_total : 1.0;

        // Assemble ONE shared SOMO-augmented QNO basis X_qno_ro_[q_dom] (npao x (nqno_ext + nsomo)),
        // preserving trailing SOMO columns with unit weights (identical to RO_DLPNOCCSD_T::ro_tno_transform).
        const int nqno = nqno_ext + nsomo;

        const size_t words = static_cast<size_t>(nqno) * (npao + 2 * static_cast<size_t>(nqno));
        if (transform_words.fetch_add(words, std::memory_order_relaxed) + words > budget) continue;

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

    check_quadruples_memory(transform_words.load(), "the retained DLPNO QNO transforms");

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

void RO_DLPNOCCSDT_Q::ro_q_estimate_memory(bool q0_only) {
    const size_t n_domains = ijkl_to_i_j_k_l_ro_.size();
    const size_t n_spin_quads = spin_quadruplets_.size();
    const size_t nthreads = static_cast<size_t>(std::max(1, nthread_ro_));

    size_t qno_basis_memory = quadruplet_domain_words_;
    size_t max_energy_record = 0;
    size_t energy_intermediate_memory = 0;
    size_t t4_memory = 0, gamma_memory = 0;
    size_t gamma_workspace_per_thread = 0;
    size_t in_core_workspace = 0, disk_workspace = 0;

    size_t max_tno3 = 0;
    for (const size_t n : n_tno_ro_) max_tno3 = std::max(max_tno3, checked_mul_size(n, checked_mul_size(n, n)));
    size_t max_nqno = 0;
    for (const int nq : n_qno_ro_) max_nqno = std::max(max_nqno, static_cast<size_t>(nq));

    for (size_t q_dom = 0; q_dom < n_domains; ++q_dom) {
        const size_t naux = lmoquadruplet_to_ribfs_ro_[q_dom].size();
        const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
        const size_t npao = lmoquadruplet_to_paos_ro_[q_dom].size();
        const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
        const size_t nq2 = checked_mul_size(nq, nq);
        const size_t nq3 = checked_mul_size(nq2, nq);
        const size_t nq4 = checked_mul_size(nq2, nq2);

        qno_basis_memory = checked_add_size(
            qno_basis_memory, checked_add_size(checked_mul_size(npao, nq), checked_mul_size(2, nq2)));
        const size_t dom_energy_ints = checked_add_size(
            checked_mul_size(4, nq3),
            checked_add_size(checked_mul_size(16, checked_mul_size(nq, nlmo)), checked_mul_size(58, nq2)));
        max_energy_record = std::max(max_energy_record, dom_energy_ints);
        energy_intermediate_memory = checked_add_size(energy_intermediate_memory, dom_energy_ints);

        size_t df_ws = checked_mul_size(8, checked_mul_size(naux, nlmo));
        df_ws = checked_add_size(df_ws, checked_mul_size(4, checked_mul_size(naux, checked_add_size(npao, nq))));
        df_ws = checked_add_size(df_ws, checked_mul_size(2, checked_mul_size(naux, checked_mul_size(nlmo, nq))));
        df_ws = checked_add_size(df_ws, checked_mul_size(2, checked_mul_size(naux, nq2)));
        df_ws = checked_add_size(df_ws, checked_mul_size(2, checked_mul_size(naux, naux)));
        df_ws = checked_add_size(df_ws, checked_mul_size(npao, npao));
        const size_t t3_ws = checked_add_size(checked_mul_size(24, checked_mul_size(nlmo, nq3)),
                                              checked_add_size(max_tno3, checked_mul_size(4, nq4)));
        const size_t t2_ws = checked_add_size(
            checked_mul_size(24, checked_mul_size(nlmo, nq2)),
            checked_add_size(checked_mul_size(10, checked_mul_size(nlmo, nlmo)), checked_mul_size(4, nq4)));
        gamma_workspace_per_thread = std::max(
            gamma_workspace_per_thread,
            checked_add_size(df_ws, checked_add_size(dom_energy_ints, std::max(t3_ws, t2_ws))));

        const size_t old_dim = max_nqno;
        const size_t old2 = checked_mul_size(old_dim, old_dim);
        const size_t old4 = checked_mul_size(old2, old2);
        const size_t residual_ws = checked_add_size(
            checked_mul_size(3, nq4),
            checked_add_size(checked_mul_size(2, checked_mul_size(old_dim, nq3)), checked_mul_size(old_dim, nq)));
        in_core_workspace = std::max(in_core_workspace, residual_ws);
        disk_workspace = std::max(
            disk_workspace,
            checked_add_size(residual_ws, checked_add_size(nq4, checked_add_size(old4, dom_energy_ints))));
    }
    for (size_t sq = 0; sq < n_spin_quads; ++sq) {
        const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
        const size_t nq2 = checked_mul_size(nq, nq);
        const ROQuadSpace space(spin_quadruplets_[sq].spin, nq, nalpha_ - nbeta_);
        t4_memory = checked_add_size(t4_memory, checked_mul_size(nq2, nq2));
        gamma_memory = checked_add_size(gamma_memory, space.size());
    }

    if (q0_only) {
        // The prescreen and the final (Q0) pass stream Gamma and T4 one domain at a time.
        const size_t resident = checked_add_size(retained_lower_rank_memory_, qno_basis_memory);
        const size_t peak = checked_add_size(resident, checked_mul_size(nthreads, gamma_workspace_per_thread));
        outfile->Printf("    Estimated RO-DLPNO-(Q0) build peak: %8.3f [GiB]\n", peak * sizeof(double) * BYTES_TO_GIB);
        check_quadruples_memory(peak, "the RO-DLPNO-(Q0) build");
        return;
    }

    if (algorithm_ == DLPNOMethod::CCSDTQ) {
        // After Eq. (82), ordered T4 + R4 occupy at most half of the dense (Q) guess.
        // No extra dense R4 is needed. Check actual ranks and scratch after XPNO construction.
        preflight_ccsdtq(i_j_k_l_to_ijkl_ro_, lmoquadruplet_to_paos_ro_,
                          checked_add_size(retained_lower_rank_memory_, qno_basis_memory),
                          t4_memory, 0, max_nqno, nthreads);
    }

    const size_t quadruples_tensor_memory = checked_add_size(t4_memory, gamma_memory);
    const char* title = "RO-DLPNO-CCSDT(Q) Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        // CCSDTQ consumes T4 directly. Only Gamma and the energy intermediates can be evicted.
        const size_t resident_t4 = algorithm_ == DLPNOMethod::CCSDTQ ? t4_memory : 0;
        const size_t packing = write_quadruples_intermediates_ro_ ? max_energy_record : 0;
        const size_t directory = (2 * n_spin_quads + 1) * sizeof(size_t) / sizeof(double);
        const size_t disk_eligible = write_quadruples_intermediates_ro_
                                         ? checked_add_size(resident_t4, directory)
                                         : checked_add_size(energy_intermediate_memory, quadruples_tensor_memory);
        const size_t resident =
            checked_add_size(retained_lower_rank_memory_, checked_add_size(qno_basis_memory, disk_eligible));
        const size_t build_peak = checked_add_size(resident, checked_mul_size(nthreads, checked_add_size(gamma_workspace_per_thread, packing)));
        const size_t iter_ws = write_quadruples_intermediates_ro_ ? checked_add_size(disk_workspace, packing) : in_core_workspace;
        const size_t iter_peak = checked_add_size(resident, checked_mul_size(nthreads, iter_ws));

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Retained lower-rank RO-CCSDT state",
                        retained_lower_rank_memory_ * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Shared QNO transforms and spin Fock matrices",
                        qno_basis_memory * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Reusable per-domain energy intermediates",
                        (write_quadruples_intermediates_ro_ ? 0 : energy_intermediate_memory) * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", write_quadruples_intermediates_ro_ ? "Ordered Gamma (disk)" : "Ordered Gamma (memory)",
                        gamma_memory * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "In-core ordered Gamma and dense T4 tensors",
                        (write_quadruples_intermediates_ro_ ? resident_t4 : quadruples_tensor_memory) * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Estimated Gamma/(Q0) build peak",
                        build_peak * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Estimated iterative-(Q) peak",
                        iter_peak * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);

        required_memory = std::max(build_peak, iter_peak);
        if (!toggle_memory_ || write_quadruples_intermediates_ro_ || required_memory * sizeof(double) <= 0.9 * memory_) {
            break;
        }
        outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
        outfile->Printf("    Switching eligible RO iterative-(Q) intermediates to disk...\n");
        write_quadruples_intermediates_ro_ = true;
        title = "Updated RO-DLPNO-CCSDT(Q) Memory Requirements";
    }

    if (required_memory * sizeof(double) > 0.9 * memory_) {
        throw PSIEXCEPTION("Too little memory given for the RO-DLPNO-CCSDT(Q) algorithm.");
    }

    if (write_quadruples_intermediates_ro_) {
        outfile->Printf("    Writing Gamma and reusable iterative-(Q) energy intermediates to disk.\n"
                        "    T4 amplitudes %s.\n\n", write_t4_to_disk() ? "are stored on disk" : "stay in memory for CCSDTQ");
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
    if (posA <= posB) return cg::dot(M, K);
    const int nqno = static_cast<int>(M.dim(0));
    Tensor<double, 2> Mt("Mt", nqno, nqno);
    cg::permute("ab <- ba", &Mt, M);
    return cg::dot(Mt, K);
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

    // Lazy cache of PAO->QNO/TNO overlaps S_qno_tno[t_idx] and canonical projected T3 cubes within q_dom.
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

    std::array<std::unordered_map<int, Tensor<double, 3>>, 4> T_tno_canon_cache;
    auto get_canon_t3 = [&](TripleSpinCase spin, int t_idx) -> const Tensor<double, 3>& {
        const int ts = static_cast<int>(spin);
        auto it = T_tno_canon_cache[ts].find(t_idx);
        if (it != T_tno_canon_cache[ts].end()) return it->second;
        auto proj = DLPNOCCSD::matmul_3d_einsums(ro_triples_block(ts, t_idx, lambda_requested_),
                                                 get_S_tno(t_idx), n_tno_ro_[t_idx], nqno);
        return T_tno_canon_cache[ts].emplace(t_idx, std::move(proj)).first->second;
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
        if (t_idx == -1) return out;
        const auto& canon = get_canon_t3(spin, t_idx);
        const char* order = (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB)
                                ? DLPNOCCSDT::triples_perm_order(p, q, r)
                                : ((p > q) ? "bac" : "abc");
        if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') {
            std::memcpy(out.data(), canon.data(), static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
        } else {
            cg::permute(cg::PermuteFormatString(std::string("abc <- ") + order), 0.0, &out, 1.0, canon);
        }
        return out;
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
        } else if (write_t4_to_disk()) {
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

            Tensor<double, 2> q5_out("q5_red", nqno, nqno);
            Tensor<double, 2> q6o_out("q6o_red", nqno, nlmo);
            Tensor<double, 2> kdiff_out("K_diff", nqno, nlmo);
            for (int p = 0; p < 6; ++p) {
                const int p0 = pos[parts6[p][0]], p1 = pos[parts6[p][1]];
                const int p2 = pos[parts6[p][2]], p3 = pos[parts6[p][3]];
                const double sgn = parts6_sgn[p];
                const auto t2_p = fetch_spin_t2_qno(intermediates.T2_qno, s, s, p2, p3);
                // E_[Q]: +(1/2) sum_6 sgn * (p0 a | p1 b) T2_ss(p2,p3, c,d) T4(a,b,c,d)
                cg::einsum("ab <- abcd ; cd", &q5_out, T4, t2_p);
                e_q5 += (0.5 * sgn) * dot_upper_k_iajb(intermediates.K_iajb, q5_out, p0, p1);
                // E_Q6o: -(1/6) sum_6 sgn * [(p3 d | p2 m) - (p2 d | p3 m)] T3_sss(p0,p1,m, a,b,c) T4(a,b,c,d)
                // Note T3_sss(p0,p1,m) == T3_sss(m,p0,p1) (even cyclic shift)!
                cg::einsum("dm <- mabc ; abcd", &q6o_out, get_t3_bank(spin_sss, 0, p0, p1), T4);
                cg::axpby(1.0, intermediates.K_iajm[p3 * 4 + p2], 0.0, &kdiff_out);
                cg::axpy(-1.0, intermediates.K_iajm[p2 * 4 + p3], &kdiff_out);
                e_q6o -= (sgn / 6.0) * cg::dot(q6o_out, kdiff_out);
            }
            Tensor<double, 3> q6v_out("q6v_red", nqno, nqno, nqno);
            Tensor<double, 3> fov_out("fov_red", nqno, nqno, nqno);
            for (int c = 0; c < 4; ++c) {
                const int p0 = pos[choices4[c][0]], p1 = pos[choices4[c][1]];
                const int p2 = pos[choices4[c][2]], p3 = pos[choices4[c][3]];
                const double sgn_end = choices4_sgn_end[c];
                const auto& t3_cube = get_t3_cube(spin_sss, p1, p2, p3);
                // E_Q6v: -(1/2) sum_4 sgn_end * (p0 c | d e) T3_sss(p1,p2,p3, a,b,e) T4(a,b,c,d)
                cg::einsum("cde <- abe ; abcd", &q6v_out, t3_cube, T4);
                e_q6v -= (0.5 * sgn_end) * cg::dot(q6v_out, intermediates.K_iabe[p0]);
                // E_Fov: +(1/6) sum_4 sgn_end * T3_sss(p1,p2,p3, a,b,c) F_ov[s](p0, d) T4(a,b,c,d)
                cg::einsum("abc <- abcd ; d", &fov_out, T4, F_ov_dom[s](p0, All));
                e_fov += (sgn_end / 6.0) * cg::dot(t3_cube, fov_out);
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

            Tensor<double, 2> q5_out("q5_red", nqno, nqno);
            Tensor<double, 2> q6o_out("q6o_red", nqno, nlmo);
            Tensor<double, 2> kdiff_out("K_diff", nqno, nlmo);
            Tensor<double, 3> q6v_out("q6v_red", nqno, nqno, nqno);
            Tensor<double, 3> fov_out("fov_red", nqno, nqno, nqno);

            for (int c = 0; c < 3; ++c) {
                const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                const double sgn = split3_sgn[c];
                // E_[Q]:
                //   (a) +sgn * (p1 a | p2 b) T2_sb(p0, l, c, d) T4(a,b,c,d)
                //   (b) +(1/2)*sgn * (p0 a | l d) T2_ss(p1, p2, b, c) T4(a,b,c,d)
                cg::einsum("ab <- abcd ; cd", &q5_out, T4, fetch_spin_t2_qno(intermediates.T2_qno, s, sb, p0, pl));
                e_q5 += sgn * dot_upper_k_iajb(intermediates.K_iajb, q5_out, p1, p2);
                cg::einsum("ad <- abcd ; bc", &q5_out, T4, fetch_spin_t2_qno(intermediates.T2_qno, s, s, p1, p2));
                e_q5 += (0.5 * sgn) * dot_upper_k_iajb(intermediates.K_iajb, q5_out, p0, pl);

                // E_Q6v parts (2, 3) & E_Fov part (2)
                const auto& t3_p12l = get_t3_cube(spin_ssb, p1, p2, pl);
                cg::einsum("bce <- aed ; abcd", &q6v_out, t3_p12l, T4);
                e_q6v -= sgn * cg::dot(q6v_out, intermediates.K_iabe[p0]);
                cg::einsum("cde <- abe ; abcd", &q6v_out, t3_p12l, T4);
                e_q6v += (0.5 * sgn) * cg::dot(q6v_out, intermediates.K_iabe[p0]);
                cg::einsum("abd <- abcd ; c", &fov_out, T4, F_ov_dom[s](p0, All));
                e_fov += (0.5 * sgn) * cg::dot(t3_p12l, fov_out);

                // E_Q6o parts (1, 2, 3):
                //   (1) -(1/6)*sgn * (l d | p0 m) T3_sss(p1, p2, m, a,b,c) T4
                cg::einsum("dm <- mabc ; abcd", &q6o_out, get_t3_bank(spin_sss, 0, p1, p2), T4);
                e_q6o -= (sgn / 6.0) * cg::dot(q6o_out, intermediates.K_iajm[pl * 4 + p0]);
                //   (2) -(1/2)*sgn * [(p2 c | p1 m) - (p1 c | p2 m)] T3_ssb(p0, m, l, a,b,d) T4
                //       Note T3_ssb(p0, m, l) = -T3_ssb(m, p0, l), hence +0.5*sgn with mode-0 bank!
                cg::einsum("cm <- mabd ; abcd", &q6o_out, get_t3_bank(spin_ssb, 0, p0, pl), T4);
                cg::axpby(1.0, intermediates.K_iajm[p2 * 4 + p1], 0.0, &kdiff_out);
                cg::axpy(-1.0, intermediates.K_iajm[p1 * 4 + p2], &kdiff_out);
                e_q6o += (0.5 * sgn) * cg::dot(q6o_out, kdiff_out);
                //   (3) -(1/2)*sgn * (p0 c | l m) T3_ssb(p1, p2, m, a,b,d) T4
                cg::einsum("cm <- mabd ; abcd", &q6o_out, get_t3_bank(spin_ssb, 1, p1, p2), T4);
                e_q6o -= (0.5 * sgn) * cg::dot(q6o_out, intermediates.K_iajm[p0 * 4 + pl]);
            }
            // E_Q6v part (1) & E_Fov part (1): single (i < j < k) term
            const auto& T3_ijk = get_t3_cube(spin_sss, pos[0], pos[1], pos[2]);
            cg::einsum("dce <- abe ; abcd", &q6v_out, T3_ijk, T4);
            e_q6v += 0.5 * cg::dot(q6v_out, intermediates.K_iabe[pl]);
            cg::einsum("abc <- abcd ; d", &fov_out, T4, F_ov_dom[sb](pl, All));
            e_fov += (1.0 / 6.0) * cg::dot(T3_ijk, fov_out);
        } else {
            // === TEMPLATE 3: 2+2 mixed-spin AABB (unique i < j alpha, k < l beta) ===
            const int pi = pos[0], pj = pos[1], pk = pos[2], pl = pos[3];
            const std::array<std::tuple<int, int, double>, 2> ab_pairs = {
                std::make_tuple(pi, pj, +1.0), std::make_tuple(pj, pi, -1.0)};
            const std::array<std::tuple<int, int, double>, 2> cd_pairs = {
                std::make_tuple(pk, pl, +1.0), std::make_tuple(pl, pk, -1.0)};

            Tensor<double, 2> q5_out("q5_red", nqno, nqno);
            Tensor<double, 2> q6o_out("q6o_red", nqno, nlmo);
            Tensor<double, 2> kdiff_out("K_diff", nqno, nlmo);
            Tensor<double, 3> q6v_out("q6v_red", nqno, nqno, nqno);
            Tensor<double, 3> fov_out("fov_red", nqno, nqno, nqno);

            // E_[Q]:
            cg::einsum("ab <- abcd ; cd", &q5_out, T4, fetch_spin_t2_qno(intermediates.T2_qno, 1, 1, pk, pl));
            e_q5 += 0.5 * dot_upper_k_iajb(intermediates.K_iajb, q5_out, pi, pj);
            cg::einsum("cd <- abcd ; ab", &q5_out, T4, fetch_spin_t2_qno(intermediates.T2_qno, 0, 0, pi, pj));
            e_q5 += 0.5 * dot_upper_k_iajb(intermediates.K_iajb, q5_out, pk, pl);

            // E_Q6v & E_Fov (alpha-hole channel with T3_bba, beta-hole channel with T3_aab):
            for (const auto& [p, q, sp] : ab_pairs) {
                const auto& t3_klp = get_t3_cube(TripleSpinCase::BBA, pk, pl, p);
                cg::einsum("abe <- cde ; abcd", &q6v_out, t3_klp, T4);
                e_q6v -= (0.5 * sp) * cg::dot(q6v_out, intermediates.K_iabe[q]);
                cg::einsum("ade <- ceb ; abcd", &q6v_out, t3_klp, T4);
                e_q6v -= sp * cg::dot(q6v_out, intermediates.K_iabe[q]);
                cg::einsum("cda <- abcd ; b", &fov_out, T4, F_ov_dom[0](q, All));
                e_fov += (0.5 * sp) * cg::dot(t3_klp, fov_out);
                for (const auto& [r, s_, sr] : cd_pairs) {
                    cg::einsum("ac <- abcd ; bd", &q5_out, T4, fetch_spin_t2_qno(intermediates.T2_qno, 0, 1, q, s_));
                    e_q5 += (sp * sr) * dot_upper_k_iajb(intermediates.K_iajb, q5_out, p, r);
                    // T3_bba(r, m, p) = -T3_bba(m, r, p) -> +0.5*sp*sr with mode-0 bank!
                    cg::einsum("bm <- mcda ; abcd", &q6o_out, get_t3_bank(TripleSpinCase::BBA, 0, r, p), T4);
                    e_q6o += (0.5 * sp * sr) * cg::dot(q6o_out, intermediates.K_iajm[q * 4 + s_]);
                    // T3_aab(p, m, r) = -T3_aab(m, p, r) -> +0.5*sp*sr with mode-0 bank!
                    cg::einsum("dm <- mabc ; abcd", &q6o_out, get_t3_bank(TripleSpinCase::AAB, 0, p, r), T4);
                    e_q6o += (0.5 * sp * sr) * cg::dot(q6o_out, intermediates.K_iajm[s_ * 4 + q]);
                }
            }
            for (const auto& [r, s_, sr] : cd_pairs) {
                const auto& t3_ijr = get_t3_cube(TripleSpinCase::AAB, pi, pj, r);
                cg::einsum("cde <- abe ; abcd", &q6v_out, t3_ijr, T4);
                e_q6v -= (0.5 * sr) * cg::dot(q6v_out, intermediates.K_iabe[s_]);
                cg::einsum("cbe <- aed ; abcd", &q6v_out, t3_ijr, T4);
                e_q6v -= sr * cg::dot(q6v_out, intermediates.K_iabe[s_]);
                cg::einsum("abc <- abcd ; d", &fov_out, T4, F_ov_dom[1](s_, All));
                e_fov += (0.5 * sr) * cg::dot(t3_ijr, fov_out);
            }
            // E_Q6o same-spin alpha & beta channels:
            cg::einsum("bm <- mcda ; abcd", &q6o_out, get_t3_bank(TripleSpinCase::BBA, 1, pk, pl), T4);
            cg::axpby(1.0, intermediates.K_iajm[pj * 4 + pi], 0.0, &kdiff_out);
            cg::axpy(-1.0, intermediates.K_iajm[pi * 4 + pj], &kdiff_out);
            e_q6o -= 0.5 * cg::dot(q6o_out, kdiff_out);

            cg::einsum("dm <- mabc ; abcd", &q6o_out, get_t3_bank(TripleSpinCase::AAB, 1, pi, pj), T4);
            cg::axpby(1.0, intermediates.K_iajm[pl * 4 + pk], 0.0, &kdiff_out);
            cg::axpy(-1.0, intermediates.K_iajm[pk * 4 + pl], &kdiff_out);
            e_q6o -= 0.5 * cg::dot(q6o_out, kdiff_out);
        }

        const double e_sq = e_q5 + e_q6v + e_q6o + e_fov;
        e_sq_ro_[sq] = e_sq;
        e_dom_total += e_sq;
    }

    e_ijkl_ro_[q_dom] = e_dom_total;
    return e_dom_total;
}

double RO_DLPNOCCSDT_Q::ro_compute_gamma_ijkl(bool store_amplitudes) {
    if (!store_amplitudes) ro_q_estimate_memory(true);
    timer_on("RO gamma ijkl");

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int n_spin_quads = static_cast<int>(spin_quadruplets_.size());
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);

    quadruplet_energy_intermediates_ro_.clear();
    e_ijkl_ro_.assign(n_domains, 0.0);
    e_sq_ro_.assign(n_spin_quads, 0.0);
    e_spin_ro_.fill(0.0);

    gamma_sq_ro_.clear();
    T_sq_ro_.clear();
    if (store_amplitudes && !write_quadruples_intermediates_ro_) {
        quadruplet_energy_intermediates_ro_.resize(n_domains);
        gamma_sq_ro_.resize(n_spin_quads);
    } else if (store_amplitudes) {
        std::vector<int> spin_ranks;
        spin_ranks.reserve(n_spin_quads);
        for (const auto& sq : spin_quadruplets_) spin_ranks.push_back(n_qno_ro_[sq.domain]);
        initialize_quadruples_records(spin_ranks, n_qno_ro_, lmoquadruplet_to_lmos_ro_, 58);
    }
    if (store_amplitudes && !write_t4_to_disk()) T_sq_ro_.resize(n_spin_quads);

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
    // Reusable per-thread symbolic ComputeGraph for RO-(Q0)/(Q0)_L shared-domain DF 4-index integrals
    // (K_iabe, K_iajm, K_iajb, K_minj, K_iame, K_mibe, G_maei).
    struct RoQuadGammaIntGraph {
        cg::Graph graph{"ro_ccsdt_q_ints_tpl"};
        Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
        Tensor<double, 3> q_vv{"q_vv", 1, 1, 1};
        std::array<Tensor<double, 2>, 4> q_io;
        std::array<Tensor<double, 2>, 4> q_iv;
        std::array<Tensor<double, 3>, 4> K_iabe;
        std::array<Tensor<double, 2>, 16> K_iajm;
        std::array<Tensor<double, 2>, 10> K_iajb;
        std::array<Tensor<double, 2>, 10> K_minj;
        std::array<Tensor<double, 3>, 4> K_iame;
        std::array<Tensor<double, 3>, 4> K_mibe;
        std::array<Tensor<double, 3>, 4> G_maei;

        RoQuadGammaIntGraph() {
            auto pair_pos = [](int p, int q) -> int {
                if (p > q) std::swap(p, q);
                constexpr int row_off[4] = {0, 4, 7, 9};
                return row_off[p] + (q - p);
            };
            for (int p = 0; p < 4; ++p) {
                const std::string s = std::to_string(p);
                q_io[p] = Tensor<double, 2>("q_io_" + s, 1, 1);
                q_iv[p] = Tensor<double, 2>("q_iv_" + s, 1, 1);
                K_iabe[p] = Tensor<double, 3>("K_iabe_" + s, 1, 1, 1);
                K_iame[p] = Tensor<double, 3>("K_iame_" + s, 1, 1, 1);
                K_mibe[p] = Tensor<double, 3>("K_mibe_" + s, 1, 1, 1);
                G_maei[p] = Tensor<double, 3>("G_maei_" + s, 1, 1, 1);
            }
            for (int p = 0; p < 16; ++p) K_iajm[p] = Tensor<double, 2>("K_iajm_" + std::to_string(p), 1, 1);
            for (int p = 0; p < 10; ++p) {
                K_iajb[p] = Tensor<double, 2>("K_iajb_" + std::to_string(p), 1, 1);
                K_minj[p] = Tensor<double, 2>("K_minj_" + std::to_string(p), 1, 1);
            }
            {
                cg::CaptureGuard const guard(graph);
                for (int p = 0; p < 4; ++p) {
                    cg::einsum("abe <- Qa ; Qbe", 0.0, &K_iabe[p], 1.0, q_iv[p], q_vv);
                    for (int q = 0; q < 4; ++q) {
                        cg::einsum("am <- Qa ; Qm", 0.0, &K_iajm[p * 4 + q], 1.0, q_iv[p], q_io[q]);
                        if (p <= q) {
                            cg::einsum("ab <- Qa ; Qb", 0.0, &K_iajb[pair_pos(p, q)], 1.0, q_iv[p], q_iv[q]);
                            cg::einsum("mn <- Qm ; Qn", 0.0, &K_minj[pair_pos(p, q)], 1.0, q_io[p], q_io[q]);
                        }
                    }
                    cg::einsum("ame <- Qa ; Qme", 0.0, &K_iame[p], 1.0, q_iv[p], q_ov);
                    cg::einsum("mbe <- Qm ; Qbe", 0.0, &K_mibe[p], 1.0, q_io[p], q_vv);
                    cg::axpby(1.0, K_iame[p], 0.0, &G_maei[p]);
                    cg::permute("ame <- mae", 1.0, &G_maei[p], -1.0, K_mibe[p]);
                }
            }
            graph.annotate_dims(q_ov, {"naux", "nlmo", "nqno"});
            graph.annotate_dims(q_vv, {"naux", "nqno", "nqno"});
            for (int p = 0; p < 4; ++p) {
                graph.annotate_dims(q_io[p], {"naux", "nlmo"});
                graph.annotate_dims(q_iv[p], {"naux", "nqno"});
                graph.annotate_dims(K_iabe[p], {"nqno", "nqno", "nqno"});
                graph.annotate_dims(K_iame[p], {"nqno", "nlmo", "nqno"});
                graph.annotate_dims(K_mibe[p], {"nlmo", "nqno", "nqno"});
                graph.annotate_dims(G_maei[p], {"nqno", "nlmo", "nqno"});
            }
            for (int p = 0; p < 16; ++p) graph.annotate_dims(K_iajm[p], {"nqno", "nlmo"});
            for (int p = 0; p < 10; ++p) {
                graph.annotate_dims(K_iajb[p], {"nqno", "nqno"});
                graph.annotate_dims(K_minj[p], {"nlmo", "nlmo"});
            }
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>();
        }
    };

#pragma omp parallel reduction(+ : E_Q0)
    {
        RoQuadGammaIntGraph ro_q_ints_tpl;
        DlpnoRoQuadUpdateGraph q0_upd_tpl;
#pragma omp for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const int nqno = n_qno_ro_[q_dom];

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
            cg::gemm<false, false>(1.0, q_ov_tmp, X_qno_ro_[q_dom], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_idx = 0; u_idx < npao; ++u_idx) {
                const int u = paos_dom[u_idx];
                for (int v_idx = 0; v_idx < npao; ++v_idx) {
                    const int uv = riatom_to_pao_pairs_dense_[centerq][u][paos_dom[v_idx]];
                    if (uv != -1) q_vv_tmp(u_idx, v_idx) = qab_[q](uv);
                }
            }
            auto q_vv_slice = q_vv_raw(q_idx, All, All);
            cg::gemm<false, false>(1.0, q_vv_tmp, X_qno_ro_[q_dom], 0.0, &q_vv_half);
            cg::gemm<true, false>(1.0, X_qno_ro_[q_dom], q_vv_half, 0.0, &q_vv_slice);
        }

        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, ribfs_dom, ribfs_dom);
        std::array<Tensor<double, 2>, 4> q_io_v, q_iv_v;
        Tensor<double, 3> q_ov_v, q_vv_v;
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inv_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            for (int p = 0; p < 4; ++p) {
                q_io_v[p] = Tensor<double, 2>("q_io", naux, nlmo);
                q_iv_v[p] = Tensor<double, 2>("q_iv", naux, nqno);
            }
            q_ov_v = Tensor<double, 3>("q_ov", naux, nlmo, nqno);
            q_vv_v = Tensor<double, 3>("q_vv", naux, nqno, nqno);
            Tensor<double, 2> q_iv_qno("q_iv_qno", naux, nqno);
            for (int p = 0; p < 4; ++p) {
                cg::gemm<false, false>(1.0, metric_inv_sqrt, q_io_raw[p], 0.0, &q_io_v[p]);
                cg::gemm<false, false>(1.0, q_iv_pao[p], X_qno_ro_[q_dom], 0.0, &q_iv_qno);
                cg::gemm<false, false>(1.0, metric_inv_sqrt, q_iv_qno, 0.0, &q_iv_v[p]);
            }
            {
                const TensorView<double, 2> qov_in(const_cast<double*>(q_ov_raw.data()),
                                                   Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nlmo) * nqno});
                TensorView<double, 2> qov_out(q_ov_v.data(),
                                              Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nlmo) * nqno});
                cg::gemm<false, false>(1.0, metric_inv_sqrt, qov_in, 0.0, &qov_out);

                const TensorView<double, 2> qvv_in(const_cast<double*>(q_vv_raw.data()),
                                                   Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nqno) * nqno});
                TensorView<double, 2> qvv_out(q_vv_v.data(),
                                              Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nqno) * nqno});
                cg::gemm<false, false>(1.0, metric_inv_sqrt, qvv_in, 0.0, &qvv_out);
            }
        } else {
            const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
            for (int p = 0; p < 4; ++p) {
                fac.whiten_2d_inplace(q_io_raw[p]);
                q_io_v[p] = std::move(q_io_raw[p]);
                auto q_iv_qno = tensor_gemm<false, false>(q_iv_pao[p], X_qno_ro_[q_dom], "q_iv_qno");
                fac.whiten_2d_inplace(q_iv_qno);
                q_iv_v[p] = std::move(q_iv_qno);
            }
            fac.whiten_3d_inplace(q_ov_raw);
            fac.whiten_3d_inplace(q_vv_raw);
            q_ov_v = std::move(q_ov_raw);
            q_vv_v = std::move(q_vv_raw);
        }
        if (use_naf) {
            std::vector<Tensor<double, 1>*> b1;
            std::vector<Tensor<double, 2>*> b2 = {&q_io_v[0], &q_io_v[1], &q_io_v[2], &q_io_v[3],
                                                  &q_iv_v[0], &q_iv_v[1], &q_iv_v[2], &q_iv_v[3]};
            std::vector<Tensor<double, 3>*> b3 = {&q_ov_v, &q_vv_v};
            (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf);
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
        // Build all shared-domain 4-index DF integrals via per-thread symbolic RoQuadGammaIntGraph.
        {
            ro_q_ints_tpl.graph.clear_bindings();
            ro_q_ints_tpl.graph.bind_begin();
            ro_q_ints_tpl.graph.bind_add("q_ov", q_ov_v);
            ro_q_ints_tpl.graph.bind_add("q_vv", q_vv_v);
            for (int p = 0; p < 4; ++p) {
                const std::string s = std::to_string(p);
                ro_q_ints_tpl.graph.bind_add("q_io_" + s, q_io_v[p]);
                ro_q_ints_tpl.graph.bind_add("q_iv_" + s, q_iv_v[p]);
                ro_q_ints_tpl.graph.bind_add("K_iabe_" + s, energy_ints.K_iabe[p]);
                ro_q_ints_tpl.graph.bind_add("K_iame_" + s, K_iame[p]);
                ro_q_ints_tpl.graph.bind_add("K_mibe_" + s, K_mibe[p]);
                ro_q_ints_tpl.graph.bind_add("G_maei_" + s, G_maei[p]);
            }
            for (int p = 0; p < 16; ++p) {
                ro_q_ints_tpl.graph.bind_add("K_iajm_" + std::to_string(p), energy_ints.K_iajm[p]);
            }
            for (int p = 0; p < 10; ++p) {
                const std::string s = std::to_string(p);
                ro_q_ints_tpl.graph.bind_add("K_iajb_" + s, energy_ints.K_iajb[p]);
                ro_q_ints_tpl.graph.bind_add("K_minj_" + s, K_minj[p]);
            }
            ro_q_ints_tpl.graph.bind_commit();
            ro_q_ints_tpl.graph.execute();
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

        // Lazy canonical T3 projection cache within q_dom (reused across all spin quadruplets sharing q_dom)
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

        std::array<std::unordered_map<int, Tensor<double, 3>>, 4> T_tno_canon_cache;
        auto get_canon_t3 = [&](TripleSpinCase spin, int t_idx) -> const Tensor<double, 3>& {
            const int ts = static_cast<int>(spin);
            auto it = T_tno_canon_cache[ts].find(t_idx);
            if (it != T_tno_canon_cache[ts].end()) return it->second;
            auto proj = DLPNOCCSD::matmul_3d_einsums(ro_triples_block(ts, t_idx), get_S_tno(t_idx), n_tno_ro_[t_idx], nqno);
            return T_tno_canon_cache[ts].emplace(t_idx, std::move(proj)).first->second;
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
            if (t_idx == -1) return out;
            const auto& canon = get_canon_t3(spin, t_idx);
            const char* order = (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB)
                                    ? DLPNOCCSDT::triples_perm_order(p, q, r)
                                    : ((p > q) ? "bac" : "abc");
            if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') {
                std::memcpy(out.data(), canon.data(), static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
            } else {
                cg::permute(cg::PermuteFormatString(std::string("abc <- ") + order), 0.0, &out, 1.0, canon);
            }
            return out;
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
        if (!store_amplitudes || write_t4_to_disk()) {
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
            Tensor<double, 2> K_diff("K_diff", nqno, nlmo);
            Tensor<double, 3> tmp_n("tmp_n", nlmo, nqno, nqno);
            Tensor<double, 3> tmp_am("tmp_am", nqno, nlmo, nqno);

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
                    cg::axpby(1.0, energy_ints.K_iajm[p0 * 4 + p1], 0.0, &K_diff);
                    cg::axpy(-1.0, energy_ints.K_iajm[p1 * 4 + p0], &K_diff);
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
                constexpr std::array<std::array<int, 3>, 6> perms3 = {
                    std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 1}, std::array<int, 3>{1, 0, 2},
                    std::array<int, 3>{1, 2, 0}, std::array<int, 3>{2, 0, 1}, std::array<int, 3>{2, 1, 0}};
                constexpr std::array<double, 6> perms3_sgn = {+1.0, -1.0, -1.0, +1.0, +1.0, -1.0};

                // Term 1 (1a, 1b, 1c) & Term 2 (2a, 2b, 2c) & reduced Term 4/5 & Term 6 (6a, 6b)
                for (int c = 0; c < 3; ++c) {
                    const int p0 = pos[split3[c][0]], p1 = pos[split3[c][1]], p2 = pos[split3[c][2]];
                    const double sgn = split3_sgn[c];

                    // Term 1 (1a, 1b)
                    const auto& T3_p12l = get_t3_cube(spin_ssb, p1, p2, pl);
                    cg::einsum("abcd <- abe ; ecd", 1.0, &G, sgn, energy_ints.K_iabe[p0], T3_p12l);
                    cg::einsum("abcd <- ade ; bce", 1.0, &G, 0.5 * sgn, energy_ints.K_iabe[p0], T3_p12l);

                    // Term 2 (2a, 2b, 2c)
                    cg::axpby(1.0, energy_ints.K_iajm[p1 * 4 + p2], 0.0, &K_diff);
                    cg::axpy(-1.0, energy_ints.K_iajm[p2 * 4 + p1], &K_diff);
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
                cg::axpby(1.0, energy_ints.K_iajm[pi * 4 + pj], 0.0, &K_diff);
                cg::axpy(-1.0, energy_ints.K_iajm[pj * 4 + pi], &K_diff);
                cg::einsum("abcd <- am ; mcdb", 1.0, &G, -0.5, K_diff, get_t3_bank(TripleSpinCase::BBA, 1, pk, pl));

                cg::axpby(1.0, energy_ints.K_iajm[pk * 4 + pl], 0.0, &K_diff);
                cg::axpy(-1.0, energy_ints.K_iajm[pl * 4 + pk], &K_diff);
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

            // Semicanonical (Q0) initial amplitudes T4 = Gamma4 / (f_occ - f_vir) = -Gamma4 / (f_vir - f_occ)
            // via per-thread symbolic DlpnoRoQuadUpdateGraph (DenominatorFusion).
            const auto spins = quad_spin_slots(qs);
            const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                     (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                     (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                     (*F_lmo_spin[spins[3]])(occ[3], occ[3]);
            const double f_occ_quarter = 0.25 * f_occ_sum;
            std::array<RuntimeTensor<double>, 4> e_vir;
            double min_sum = 0.0;
            for (int ax = 0; ax < 4; ++ax) {
                e_vir[ax] = RuntimeTensor<double>("e" + std::to_string(ax), {static_cast<size_t>(nqno)});
                const auto& Fv = F_qno_spin_[spins[ax]][q_dom];
                const int end = (spins[ax] == 0) ? nqno_ext : nqno;
                double min_ax = std::numeric_limits<double>::infinity();
                for (int a = 0; a < nqno; ++a) {
                    const double d = (a < end) ? (Fv(a, a) - f_occ_quarter) : 1.0;
                    e_vir[ax](a) = d;
                    min_ax = std::min(min_ax, d);
                }
                min_sum += min_ax;
            }

            Tensor<double, 4> T4("T4_sq", nqno, nqno, nqno, nqno);
            T4.zero();
            if (min_sum > 1.0e-12) {
                q0_upd_tpl.run(G, e_vir[0], e_vir[1], e_vir[2], e_vir[3], T4);
            } else {
                for (int a = 0; a < nqno; ++a) {
                    const double da = f_occ_sum - F_qno_spin_[spins[0]][q_dom](a, a);
                    for (int b = 0; b < nqno; ++b) {
                        const double dab = da - F_qno_spin_[spins[1]][q_dom](b, b);
                        for (int c = 0; c < nqno; ++c) {
                            const double dabc = dab - F_qno_spin_[spins[2]][q_dom](c, c);
                            for (int d = 0; d < nqno; ++d) {
                                const double denom = dabc - F_qno_spin_[spins[3]][q_dom](d, d);
                                T4(a, b, c, d) = (std::fabs(denom) > 1.0e-14) ? (G(a, b, c, d) / denom) : 0.0;
                            }
                        }
                    }
                }
            }
            enforce_qno_t4(T4, qs, nqno, nsomo);

            if (store_amplitudes) {
                // Jiang et al. (2025), Eq. (19). After the 4, 3+1 or 2+2
                // antisymmetrizer and SOMO mask, Gamma has the CCSDTQ spin metric.
                const ROQuadSpace space(qs, nqno, nsomo);
                Tensor<double, 1> gamma("Gamma", space.size());
                space.project(G, gamma);
                if (write_quadruples_intermediates_ro_) save_gamma_record(sq, gamma);
                else gamma_sq_ro_[sq] = std::move(gamma);
                if (write_t4_to_disk()) {
                    save_ro_quadruples_tensor(T4, "T4", sq);
                    local_T4.push_back(std::move(T4));
                } else {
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
            (!store_amplitudes || write_t4_to_disk()) ? &local_T4 : nullptr);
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
    } // end omp parallel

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
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);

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

    // Reusable per-thread symbolic ComputeGraph for RO-LCCSDT(Q)/(Q)_L spin-dependent virtual Fock action:
    //   R_sq += Fv0*T + Fv1*T + Fv2*T + Fv3*T, keyed by QuadrupleSpinCase so same-spin axes share 1 Fv slot.
    struct RoQuadFockActionGraph {
        cg::Graph graph{"ro_q_fock_tpl"};
        bool mixed;
        Tensor<double, 2> Fa{"Fa", 1, 1};
        Tensor<double, 2> Fb{"Fb", 1, 1};
        Tensor<double, 4> T_in{"T_in", 1, 1, 1, 1};
        Tensor<double, 4> R_io{"R_io", 1, 1, 1, 1};

        explicit RoQuadFockActionGraph(QuadrupleSpinCase qs) {
            const auto sp = quad_spin_slots(qs);
            mixed = !(sp[0] == sp[1] && sp[1] == sp[2] && sp[2] == sp[3]);
            const Tensor<double, 2>& F0 = (!mixed || sp[0] == 0) ? Fa : Fb;
            const Tensor<double, 2>& F1 = (!mixed || sp[1] == 0) ? Fa : Fb;
            const Tensor<double, 2>& F2 = (!mixed || sp[2] == 0) ? Fa : Fb;
            const Tensor<double, 2>& F3 = (!mixed || sp[3] == 0) ? Fa : Fb;
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum("abcd <- ae ; ebcd", 1.0, &R_io, 1.0, F0, T_in);
                cg::einsum("abcd <- be ; aecd", 1.0, &R_io, 1.0, F1, T_in);
                cg::einsum("abcd <- ce ; abed", 1.0, &R_io, 1.0, F2, T_in);
                cg::einsum("abcd <- de ; abce", 1.0, &R_io, 1.0, F3, T_in);
            }
            graph.annotate_dims(Fa, {"nqno", "nqno"});
            if (mixed) graph.annotate_dims(Fb, {"nqno", "nqno"});
            graph.annotate_dims(T_in, {"nqno", "nqno", "nqno", "nqno"});
            graph.annotate_dims(R_io, {"nqno", "nqno", "nqno", "nqno"});
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>();
        }
    };

    // Shared residual evaluation for RO-LCCSDT(Q)/(Q)_L, reused by both the colored sweep
    // and the unscreened read-only fixed-state check on tentative convergence.
    auto eval_ro_quadruplet_residual = [&](int sq, const Tensor<double, 4>& T_sq, Tensor<double, 4>& R_sq,
                                           std::array<std::unique_ptr<RoQuadFockActionGraph>, 5>& fock_tpls,
                                           DlpnoQuadProj4Graph& proj4_tpl) {
        const auto& meta = spin_quadruplets_[sq];
        const QuadrupleSpinCase qs = meta.spin;
        const int q_dom = meta.domain;
        const auto& occ = meta.occ;
        const auto spins = quad_spin_slots(qs);
        const int nqno = n_qno_ro_[q_dom];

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

        // Restore only the current source for Eq. (62). Leave the full
        // spin-dependent Fock action, neighbor T4 and RMS denominator intact.
        const ROQuadSpace space(qs, nqno, nsomo);
        if (write_quadruples_intermediates_ro_) R_sq = space.expand(load_gamma_record(sq));
        else R_sq = space.expand(gamma_sq_ro_[sq]);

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
            const int qs_idx = static_cast<int>(qs);
            if (!fock_tpls[qs_idx]) {
                fock_tpls[qs_idx] = std::make_unique<RoQuadFockActionGraph>(qs);
            }
            auto& ftpl = *fock_tpls[qs_idx];
            ftpl.graph.clear_bindings();
            ftpl.graph.bind_begin();
            if (ftpl.mixed) {
                ftpl.graph.bind_add("Fa", F_qno_spin_[0][q_dom]);
                ftpl.graph.bind_add("Fb", F_qno_spin_[1][q_dom]);
            } else {
                ftpl.graph.bind_add("Fa", F_qno_spin_[spins[0]][q_dom]);
            }
            ftpl.graph.bind_add("T_in", T_sq);
            ftpl.graph.bind_add("R_io", R_sq);
            ftpl.graph.bind_commit();
            ftpl.graph.execute();
            cg::axpy(-f_occ_sum, T_sq, &R_sq);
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

                Tensor<double, 4> T_nb_disk;
                if (write_t4_to_disk()) T_nb_disk = load_ro_quadruples_tensor("T4", nb_sq);
                const Tensor<double, 4>& T_nb =
                    write_t4_to_disk() ? T_nb_disk : T_sq_ro_[nb_sq];
                const double coeff = sgn * f_mip;

                if (nb_dom == q_dom) {
                    // Neighbor shares the EXACT same QNO domain (e.g. different spin orientation)
                    cg::axpy(-coeff, T_nb, &R_sq);
                } else {
                    auto it = S_nb_cache.find(nb_dom);
                    if (it == S_nb_cache.end()) {
                        auto idx_nb = index_list(ext_paos, lmoquadruplet_to_paos_ro_[nb_dom]);
                        auto S_dom_nb = tensor_gemm<true, false>(
                            subtensor_rows(S_dom_ext, idx_nb), X_qno_ro_[nb_dom], "S_dom_nb");
                        it = S_nb_cache.emplace(nb_dom, std::move(S_dom_nb)).first;
                    }
                    const auto& S_nb = it->second;
                    Tensor<double, 4> T_nb_proj("RO T_nb_proj", nqno, nqno, nqno, nqno);
                    proj4_tpl.run(T_nb, S_nb, T_nb_proj);
                    cg::axpy(-coeff, T_nb_proj, &R_sq);
                }
            }
        }

        enforce_qno_t4(R_sq, qs, nqno, nsomo);
    };

    const double e_tol = options_.get_double("E_CONVERGENCE");
    const double r_tol = options_.get_double("R_CONVERGENCE");
    // OpenMP workers reset distinct flags concurrently. Packed vector<bool> would share words.
    std::vector<uint8_t> force_unscreened(n_spin_quads, false);

    while (!(e_converged && r_converged)) {
        if (!write_t4_to_disk()) prime_tensor_liveness_tokens(T_sq_ro_);
        if (!write_quadruples_intermediates_ro_) {
            prime_tensor_liveness_tokens(gamma_sq_ro_);
        }
        std::vector<double> R_sq_rms(n_spin_quads, 0.0);
        int active_count = 0;
        int skipped_count = 0;
        OmpFirstError omp_err;
        const auto time_start = std::chrono::steady_clock::now();

#pragma omp parallel reduction(+ : active_count, skipped_count)
        {
            std::array<std::unique_ptr<RoQuadFockActionGraph>, 5> fock_tpls;
            DlpnoQuadProj4Graph proj4_tpl;
            DlpnoRoQuadUpdateGraph upd_tpl;
            for (const auto& color_quads : spin_quads_by_color) {
#pragma omp for schedule(dynamic, 1)
                for (int rank = 0; rank < static_cast<int>(color_quads.size()); ++rank) {
                    if (omp_err.has_error()) continue;
                    const int sq = color_quads[rank];
                    if (!force_unscreened[sq] &&
                        std::fabs(e_sq_ro_[sq] - e_sq_old[sq]) < std::fabs(e_sq_old[sq] * t_cut_iter)) {
                        ++skipped_count;
                        continue;
                    }
                    ++active_count;
                    force_unscreened[sq] = false;

                    const auto& meta = spin_quadruplets_[sq];
                    const QuadrupleSpinCase qs = meta.spin;
                    const int q_dom = meta.domain;
                    const auto& occ = meta.occ;
                    const auto spins = quad_spin_slots(qs);
                    const int nqno = n_qno_ro_[q_dom];

                    try {
                        Tensor<double, 4> T_disk;
                        if (write_t4_to_disk()) T_disk = load_ro_quadruples_tensor("T4", sq);
                        Tensor<double, 4>& T_sq = write_t4_to_disk() ? T_disk : T_sq_ro_[sq];

                        Tensor<double, 4> R_sq;
                        eval_ro_quadruplet_residual(sq, T_sq, R_sq, fock_tpls, proj4_tpl);

                        const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                                 (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                                 (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                                 (*F_lmo_spin[spins[3]])(occ[3], occ[3]);

                        // Diagonal Jacobi update: R = Gamma + (F_vv - F_oo) T = 0  =>  T -= R / (F_vv_diag - F_oo_diag)
                        // via per-thread symbolic DlpnoRoQuadUpdateGraph (DenominatorFusion).
                        const int nqno_ext = nqno - nsomo;
                        const double f_occ_quarter = 0.25 * f_occ_sum;
                        std::array<RuntimeTensor<double>, 4> e_vir;
                        double min_sum = 0.0;
                        bool finite_e = std::isfinite(f_occ_sum);
                        for (int ax = 0; ax < 4; ++ax) {
                            e_vir[ax] = RuntimeTensor<double>("e" + std::to_string(ax), {static_cast<size_t>(nqno)});
                            const auto& Fv = F_qno_spin_[spins[ax]][q_dom];
                            const int end = (spins[ax] == 0) ? nqno_ext : nqno;
                            double min_ax = std::numeric_limits<double>::infinity();
                            for (int a = 0; a < nqno; ++a) {
                                const double d = (a < end) ? (Fv(a, a) - f_occ_quarter) : 1.0;
                                finite_e = finite_e && std::isfinite(d);
                                e_vir[ax](a) = d;
                                min_ax = std::min(min_ax, d);
                            }
                            min_sum += min_ax;
                        }
                        double r_norm2 = 0.0;
                        if (finite_e && min_sum > 1.0e-12) {
                            r_norm2 = upd_tpl.run(R_sq, e_vir[0], e_vir[1], e_vir[2], e_vir[3], T_sq);
                        } else {
                            r_norm2 = cg::dot(R_sq, R_sq);
                            for (int a = 0; a < nqno; ++a) {
                                const double da = F_qno_spin_[spins[0]][q_dom](a, a) - f_occ_sum;
                                for (int b = 0; b < nqno; ++b) {
                                    const double dab = da + F_qno_spin_[spins[1]][q_dom](b, b);
                                    for (int c = 0; c < nqno; ++c) {
                                        const double dabc = dab + F_qno_spin_[spins[2]][q_dom](c, c);
                                        for (int d = 0; d < nqno; ++d) {
                                            const double denom = dabc + F_qno_spin_[spins[3]][q_dom](d, d);
                                            if (std::isfinite(denom) && std::fabs(denom) > 1.0e-14) {
                                                T_sq(a, b, c, d) -= R_sq(a, b, c, d) / denom;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!std::isfinite(r_norm2)) {
                            omp_err.record_message("Nonfinite residual encountered in RO-LCCSDT(Q) for spin quadruplet " +
                                                   std::to_string(sq) + " (nqno=" + std::to_string(nqno) + ").");
                            continue;
                        }
                        antisymmetrize_ro_t4_tensor(T_sq, qs);
                        enforce_qno_t4(T_sq, qs, nqno, nsomo);

                        if (write_t4_to_disk()) save_ro_quadruples_tensor(T_sq, "T4", sq);
                        R_sq_rms[sq] = std::sqrt(r_norm2) / (static_cast<double>(nqno) * nqno);
                    } catch (const std::exception& e) {
                        omp_err.record("RO-LCCSDT(Q) iteration failed for spin quadruplet " + std::to_string(sq) +
                                           " (nqno=" + std::to_string(nqno) + ")",
                                       e);
                    } catch (...) {
                        omp_err.record_unknown("RO-LCCSDT(Q) iteration failed for spin quadruplet " +
                                               std::to_string(sq));
                    }
                }
            }
        }
        omp_err.rethrow_if_failed();

        e_prev = e_curr;
        e_sq_old = e_sq_ro_;

        timer_on("RO Compute (Q) Energy");
        e_curr = 0.0;
        OmpFirstError ene_err;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : e_curr)
        for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
            if (ene_err.has_error()) continue;
            const int q_dom = sorted_quadruplets_ro_[dom_sorted];
            try {
                if (write_quadruples_intermediates_ro_) {
                    auto energy_ints = load_ro_quadruplet_energy_intermediates(q_dom);
                    e_curr += ro_compute_domain_energy(q_dom, energy_ints, F_lmo_pao_spin);
                } else {
                    e_curr += ro_compute_domain_energy(q_dom, quadruplet_energy_intermediates_ro_[q_dom], F_lmo_pao_spin);
                }
            } catch (const std::exception& e) {
                ene_err.record("RO-LCCSDT(Q) energy evaluation failed for domain " + std::to_string(q_dom), e);
            } catch (...) {
                ene_err.record_unknown("RO-LCCSDT(Q) energy evaluation failed for domain " + std::to_string(q_dom));
            }
        }
        timer_off("RO Compute (Q) Energy");
        ene_err.rethrow_if_failed();

        double r_curr = R_sq_rms.empty() ? 0.0 : *std::max_element(R_sq_rms.begin(), R_sq_rms.end());
        if (!std::isfinite(e_curr) || !std::isfinite(r_curr)) {
            throw PSIEXCEPTION("Nonfinite energy or residual encountered in RO-LCCSDT(Q) iterations.");
        }
        r_converged = std::fabs(r_curr) < r_tol;
        e_converged = std::fabs(e_curr - e_prev) < e_tol;

        const double iter_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - time_start).count();
        outfile->Printf("  @RO-LCCSDT(Q)%s iter %3d: %16.12f %10.3e %10.3e %8.2f\n",
                        lambda_requested_ ? "_L" : "", iteration, e_curr, e_curr - e_prev, r_curr, iter_elapsed);

        // On tentative convergence, evaluate an unscreened, read-only residual at this fixed
        // amplitude state across every active spin quadruplet.
        if (e_converged && r_converged && n_spin_quads > 0) {
            std::vector<double> R_check_rms(n_spin_quads, 0.0);
            OmpFirstError check_err;
#pragma omp parallel
            {
                std::array<std::unique_ptr<RoQuadFockActionGraph>, 5> fock_tpls;
                DlpnoQuadProj4Graph proj4_tpl;
#pragma omp for schedule(dynamic, 1)
                for (int sq = 0; sq < n_spin_quads; ++sq) {
                    if (check_err.has_error()) continue;
                    const int nqno = n_qno_ro_[spin_quadruplets_[sq].domain];
                    try {
                        Tensor<double, 4> T_disk;
                        if (write_t4_to_disk()) T_disk = load_ro_quadruples_tensor("T4", sq);
                        const Tensor<double, 4>& T_sq = write_t4_to_disk() ? T_disk : T_sq_ro_[sq];
                        Tensor<double, 4> R_sq;
                        eval_ro_quadruplet_residual(sq, T_sq, R_sq, fock_tpls, proj4_tpl);
                        const double r_norm2 = cg::dot(R_sq, R_sq);
                        if (!std::isfinite(r_norm2)) {
                            check_err.record_message("Nonfinite unscreened residual in RO-LCCSDT(Q) for spin quadruplet " +
                                                     std::to_string(sq) + ".");
                            continue;
                        }
                        R_check_rms[sq] = std::sqrt(r_norm2) / (static_cast<double>(nqno) * nqno);
                    } catch (const std::exception& e) {
                        check_err.record("RO-LCCSDT(Q) unscreened check failed for spin quadruplet " +
                                             std::to_string(sq),
                                         e);
                    } catch (...) {
                        check_err.record_unknown("RO-LCCSDT(Q) unscreened check failed for spin quadruplet " +
                                                 std::to_string(sq));
                    }
                }
            }
            check_err.rethrow_if_failed();

            double max_checked_rms = 0.0;
            int worst_sq = 0;
            int reactivated = 0;
            for (int sq = 0; sq < n_spin_quads; ++sq) {
                if (R_check_rms[sq] > max_checked_rms) {
                    max_checked_rms = R_check_rms[sq];
                    worst_sq = sq;
                }
                if (R_check_rms[sq] >= r_tol) {
                    ++reactivated;
                    force_unscreened[sq] = true;
                    const auto& meta = spin_quadruplets_[sq];
                    const auto spins = quad_spin_slots(meta.spin);
                    for (int p = 0; p < 4; ++p) {
                        const int sp = spins[p];
                        const int ip = meta.occ[p];
                        for (int m = 0; m < nocc_spin[sp]; ++m) {
                            if (m == ip || std::fabs((*F_lmo_spin[sp])(m, ip)) < f_cut) continue;
                            std::array<int, 4> nb_occ = meta.occ;
                            nb_occ[p] = m;
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, meta.spin, nb_occ[0], nb_occ[1], nb_occ[2], nb_occ[3], naocc);
                            if (nb_sq != -1) force_unscreened[nb_sq] = true;
                        }
                    }
                }
            }
            if (reactivated > 0) {
                r_curr = max_checked_rms;
                r_converged = false;
                outfile->Printf(
                    "    Unscreened residual check: active=%d skipped=%d reactivated=%d max_R=%.3e (spin quadruplet %d) -> resuming\n",
                    active_count, skipped_count, reactivated, max_checked_rms, worst_sq);
            } else {
                outfile->Printf(
                    "    Unscreened residual check passed: active=%d skipped=%d reactivated=0 max_R=%.3e (spin quadruplet %d)\n",
                    active_count, skipped_count, max_checked_rms, worst_sq);
            }
        }

        if (!(e_converged && r_converged) && iteration >= max_iteration) {
            throw ConvergenceError<int>("RO-DLPNO-CCSDT(Q)", max_iteration, r_converged ? e_tol : r_tol,
                                        r_converged ? std::abs(e_curr - e_prev) : r_curr,
                                        __FILE__, __LINE__);
        }
        ++iteration;
    }

    e_spin_ro_.fill(0.0);
    for (int sq = 0; sq < n_spin_quads; ++sq) {
        e_spin_ro_[static_cast<int>(spin_quadruplets_[sq].spin)] += e_sq_ro_[sq];
    }

    timer_off("RO LCCSDT(Q) Iterations");
    return e_curr;
}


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
    // Restore the physical Lambda3 blocks on projection. The energy templates already
    // include 1/3! (AAA, BBB) or 1/2! (AAB, BBA) for the virtual permutations.
    // Gamma and the QNO densities continue to use the right amplitudes.
    if (lambda_requested_) {
        for (auto& Z : Z_ia_) Z.clear();
        for (auto& Z : Z_iajb_) Z.clear();
        for (auto& Z : Z_iajbkc_) Z.clear();
    }

    // Keep the compressed dual through (Q)_L. No second bank of L3 cubes.
    for (int ts = 0; ts < 4; ++ts) {
        if (algorithm_ == DLPNOMethod::CCSDT_Q) {
            W_iajbkc_spin_[ts].clear();
            V_iajbkc_spin_[ts].clear();
        }
    }
    if (algorithm_ == DLPNOMethod::CCSDT_Q) {
        for (auto& vec : T_n_ijk_spin_) vec.clear();
    }

    // The shared resident count includes both pair spaces and the TNO bases.
    retained_lower_rank_memory_ = ro_triples_fixed_memory();
    for (size_t ijk = 0; ijk < ijk_to_i_j_k_ro_.size(); ++ijk) {
        for (int ts = 0; ts < 4; ++ts) {
            if (!active_ijk_spin_[ts][ijk]) continue;
            const size_t count = T3_packed_[ts][ijk].size();
            retained_lower_rank_memory_ = checked_add_size(retained_lower_rank_memory_, lambda_requested_ ? 2 * count : count);
        }
    }

    if (algorithm_ == DLPNOMethod::CCSDTQ)
        retained_lower_rank_memory_ = std::max(retained_lower_rank_memory_, ro_ccsdt_resident_memory_doubles_);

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
    double q0_energy = 0.0;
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

        ScopedPsioFile quads_psio;
        if (write_quadruples_intermediates_ro_) {
            quads_psio.open(psio_, PSIF_DLPNO_QUADS, PSIO_OPEN_NEW, false);
        }

        const double E_Q0_iter = ro_compute_gamma_ijkl(true);
        q0_energy = E_Q0_iter;
        const double E_Q = ro_lccsdt_q_iterations();
        e_lccsdt_q_ro_ = E_Q;
        e_spin_final = e_spin_ro_;

        if (write_quadruples_intermediates_ro_) quads_psio.close(false);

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
        q0_energy = E_Q0;
        const std::array<double, 5> e_spin_q0 = e_spin_ro_;
        e_lccsdt_q_ro_ = E_Q0;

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

            ScopedPsioFile quads_psio;
            if (write_quadruples_intermediates_ro_) {
                quads_psio.open(psio_, PSIF_DLPNO_QUADS, PSIO_OPEN_NEW, false);
            }

            const double E_Q0_iter_domains = ro_compute_gamma_ijkl(true);
            const std::array<double, 5> e_spin_q0_iter = e_spin_ro_;
            const double E_Q = ro_lccsdt_q_iterations();
            const double dE_Q = E_Q - E_Q0_iter_domains;
            e_lccsdt_q_ro_ = E_Q0 + dE_Q;
            for (int qs = 0; qs < 5; ++qs) {
                e_spin_final[qs] = e_spin_q0[qs] + (e_spin_ro_[qs] - e_spin_q0_iter[qs]);
            }

            if (write_quadruples_intermediates_ro_) {
                quads_psio.close(false);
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

    set_quadruples_energies(q0_energy, de_lccsdt_q_screened_ro_, e_ccsdt_q_corr, e_ccsdt_q_total);
    std::string quadruples_correction_label = q0_only ? "(Q0)" : "(Q)";
    if (lambda_requested_) quadruples_correction_label += "_L";
    for (const QuadrupleSpinCase qs : kQuadSpins) {
        set_scalar_variable(std::string(quad_spin_label(qs)) + " " + quadruples_correction_label + " CORRECTION ENERGY",
                            e_spin_ro_[static_cast<int>(qs)]);
    }

    if (lambda_requested_) {
        for (auto& vec : lambda_iajbkc_) vec.clear();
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
    extrapolate_t4_ro_ = diis_max_rank_ >= 4 && options_.get_bool("EXTRAPOLATE_T4");
    quadruples_damping_ratio_ro_ = ccsdtq_damping_;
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
    outfile->Printf("    MIN_XPNOS                   = %d\n", options_.get_int("MIN_XPNOS"));
    outfile->Printf("    DLPNO_CCSDTQ_MICROITERATIONS = %d\n", ccsdtq_microiterations_);
    outfile->Printf("    DLPNO_CCSDTQ_DAMPING    = %.3f\n", quadruples_damping_ratio_ro_);
    outfile->Printf("    DLPNO_CCSDTQ_DISK_INTS      = %s\n", disk_qno_integrals_ro_ ? "true" : "false");
    outfile->Printf("    EXTRAPOLATE_T4              = %s\n", extrapolate_t4_ro_ ? "true" : "false");
    outfile->Printf("    NTHREADS                    = %d\n\n", nthread_ro_);
}

void RO_DLPNOCCSDTQ::ro_xpno_transform(double xpno_tolerance) {
    timer_on("RO XPNO transform");

    // When DLPNO_SCHUR is active, form the extended pair densities from the
    // larger (T_CUT_PNO_MP2) pair amplitudes and PNOs to minimize information loss.
    swap_ro_pair_space();

    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const int min_xpnos_ext = std::max(1, options_.get_int("MIN_XPNOS") - nsomo);
    const double xpno_diag_scale = options_.get_double("T_CUT_XPNO_DIAG_SCALE");
    const double xpno_occ_tolerance = options_.get_double("T_CUT_TRACE_XPNO");

    // Spin-averaged pair densities D_ij (exact match to RO_DLPNOCCSD::tno_pair_density
    // and RO_DLPNOCCSDT_Q::ro_qno_transform; identical to closed-shell when nsomo == 0).
    std::vector<Tensor<double, 2>> D_ij_list(n_lmo_pairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        D_ij_list[ij] = tno_pair_density(ij);
    }

    // Surviving spatial-quadruplet T4 Frobenius norm weights (summed across all active spin cases).
    std::vector<double> dom_weight(n_domains, 1.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q_dom = 0; q_dom < n_domains; ++q_dom) {
        double norm_sq = 0.0;
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            norm_sq += cg::dot(T_sq_ro_[sq], T_sq_ro_[sq]);
        }
        dom_weight[q_dom] = (norm_sq > 0.0) ? std::sqrt(norm_sq) : 0.0;
    }

    // Build shared spin-averaged Fock matrix in PAO space for canonicalizing external XPNOs
    Tensor<double, 2> F_pao_avg(F_pao_a_);
    cg::axpy(1.0, F_pao_b_, &F_pao_avg);
    cg::scale(0.5, &F_pao_avg);

    X_xpno_ro_.clear();
    X_xpno_ro_.resize(n_lmo_pairs);
    n_xpno_ro_.assign(n_lmo_pairs, 0);

    std::vector<double> occ_xpno(n_lmo_pairs, 0.0);
    std::vector<double> trace_xpno(n_lmo_pairs, 0.0);
    std::vector<uint8_t> pair_active(n_lmo_pairs, 0);

    // Construct ONE shared SOMO-augmented XPNO space per active canonical spatial pair (k <= l),
    // mirroring Jiang 2026 Eq. (82) with T4-norm convex weighting over surviving quadruplets and
    // quartic marginal-cost selection above the pair's weighted external QNO count.
    // Inactive pairs (not appearing in any surviving quadruplet) remain empty (n_xpno_ro_ = 0).
#pragma omp parallel for schedule(dynamic, 1)
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        const auto [k, l] = ij_to_i_j_[kl];
        if (k > l) continue;

        const auto& active_mn_doms = active_mnkl_[kl];
        if (active_mn_doms.empty()) continue;
        pair_active[kl] = 1;
        const int npao_ext_total = static_cast<int>(lmopair_to_paos_ext_[kl].size());
        const int npao_ext = npao_ext_total - nsomo;

        std::vector<int> paos_ext_only(lmopair_to_paos_ext_[kl].begin(),
                                       lmopair_to_paos_ext_[kl].begin() + npao_ext);
        auto S_pao_ext = subtensor_rows_and_cols(S_pao_, paos_ext_only, paos_ext_only);
        auto F_pao_ext = subtensor_rows_and_cols(F_pao_avg, paos_ext_only, paos_ext_only);

        Tensor<double, 2> X_pao_ext;
        Tensor<double, 1> e_pao_ext;
        std::tie(X_pao_ext, e_pao_ext) = orthocanonicalizer_tensor(S_pao_ext, F_pao_ext);
        F_pao_ext = tensor_project(X_pao_ext, F_pao_ext, true, "F_pao_ext");

        const int nvir_ext = static_cast<int>(F_pao_ext.dim(0));

        double weight_sum = 0.0;
        for (const auto& [m, n, q_dom] : active_mn_doms) weight_sum += dom_weight[q_dom];
        const bool use_t4_weights = weight_sum > 0.0;
        const double total_w = use_t4_weights ? weight_sum : static_cast<double>(active_mn_doms.size());

        std::unordered_map<int, double> pair_weights;
        double weighted_nqno_ext = 0.0;
        for (const auto& [m, n, q_dom] : active_mn_doms) {
            const double w = use_t4_weights ? dom_weight[q_dom] : 1.0;
            weighted_nqno_ext += w * static_cast<double>(std::max(1, n_qno_ro_[q_dom] - nsomo));
            const std::array<int, 6> pair_ids = {
                kl, i_j_to_ij_[m][n], i_j_to_ij_[m][k], i_j_to_ij_[m][l], i_j_to_ij_[n][k], i_j_to_ij_[n][l]};
            for (const int pid : pair_ids) {
                if (pid != -1) pair_weights[pid] += w;
            }
        }
        const double nqno_ext_ref = std::max(1.0, weighted_nqno_ext / total_w);

        Tensor<double, 2> D_ext("D_ext", nvir_ext, nvir_ext);
        D_ext.zero();
        for (const auto& [pid, weight] : pair_weights) {
            const auto& paos_p = lmopair_to_paos_[pid];
            const int npao_p_ext = static_cast<int>(paos_p.size()) - nsomo;
            const int npno_p_ext = n_pno_[pid] - nsomo;
            if (npao_p_ext <= 0 || npno_p_ext <= 0) continue;
            std::vector<int> paos_p_only(paos_p.begin(), paos_p.begin() + npao_p_ext);
            Tensor<double, 2> X_p_ext("X_p_ext", npao_p_ext, npno_p_ext);
            for (int r = 0; r < npao_p_ext; ++r) {
                ::memcpy(&X_p_ext(r, 0), &X_pno_[pid](r, 0), static_cast<size_t>(npno_p_ext) * sizeof(double));
            }
            auto S_pq = tensor_overlap(
                X_pao_ext, subtensor_rows_and_cols(S_pao_, paos_ext_only, paos_p_only), X_p_ext);
            Tensor<double, 2> D_p_ext("D_p_ext", npno_p_ext, npno_p_ext);
            for (int r = 0; r < npno_p_ext; ++r) {
                ::memcpy(&D_p_ext(r, 0), &D_ij_list[pid](r, 0), static_cast<size_t>(npno_p_ext) * sizeof(double));
            }
            auto contrib = tensor_project(S_pq, D_p_ext);
            cg::axpy(weight / (6.0 * total_w), contrib, &D_ext);
        }

        Tensor<double, 1> xpno_occ;
        Tensor<double, 2> U_xpno = tensor_syev_descending(D_ext, xpno_occ);

        double occ_total = 0.0;
        for (int a = 0; a < nvir_ext; ++a) occ_total += std::max(0.0, xpno_occ(a));

        const int minimum_ext = std::min(nvir_ext, min_xpnos_ext);
        const double xpno_scale = (k == l) ? xpno_diag_scale : 1.0;

        int nxpno_ext = 0;
        double occ_curr = 0.0;
        if (xpno_tolerance <= 0.0) {
            nxpno_ext = nvir_ext;
            occ_curr = occ_total;
        } else {
            for (int a = 0; a < nvir_ext; ++a) {
                const bool below_trace_target =
                    occ_total > 0.0 && occ_curr / occ_total < xpno_occ_tolerance;
                const double over =
                    (static_cast<double>(a + 1) > nqno_ext_ref) ? (static_cast<double>(a + 1) / nqno_ext_ref) : 1.0;
                const double eff_tol = xpno_scale * xpno_tolerance * over * over * over;
                if (a < minimum_ext || xpno_occ(a) >= eff_tol || below_trace_target) {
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
        Tensor<double, 2> X_xpno_ext =
            tensor_gemm<false, false>(X_pao_ext, tensor_gemm<false, false>(U_sub, xpno_canon), "X_xpno_ext");

        occ_xpno[kl] = std::max(0.0, xpno_occ(nxpno_ext - 1));
        trace_xpno[kl] = (occ_total > 0.0) ? (occ_curr / occ_total) : 1.0;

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
        lmopair_to_paos_ext_[kl] = lmopair_to_paos_ext_[lk];
        if (X_xpno_ro_[lk].size() > 0) X_xpno_ro_[kl] = X_xpno_ro_[lk];
        n_xpno_ro_[kl] = n_xpno_ro_[lk];
    }

    swap_ro_pair_space();

    int n_active = 0, xpno_total = 0, xpno_min = static_cast<int>(C_pao_.dim(1)), xpno_max = 0;
    double occ_sum = 0.0, trace_sum = 0.0;
    for (int kl = 0; kl < n_lmo_pairs; ++kl) {
        if (!pair_active[kl]) continue;
        ++n_active;
        xpno_total += n_xpno_ro_[kl];
        xpno_min = std::min(xpno_min, n_xpno_ro_[kl]);
        xpno_max = std::max(xpno_max, n_xpno_ro_[kl]);
        occ_sum += occ_xpno[kl];
        trace_sum += trace_xpno[kl];
    }

    if (n_active > 0) {
        outfile->Printf("    Shared SOMO-Augmented XPNOs per Active Canonical Pair (%d pairs):\n", n_active);
        outfile->Printf("      Avg: %3d NOs (includes %d SOMOs)\n", xpno_total / n_active, nsomo);
        outfile->Printf("      Min: %3d NOs\n", xpno_min);
        outfile->Printf("      Max: %3d NOs\n", xpno_max);
        outfile->Printf("      Avg Occ Number Tol: %.3e\n", occ_sum / n_active);
        outfile->Printf("      Avg Trace Sum:      %.6f\n\n", trace_sum / n_active);
    }

    active_mnkl_.clear();
    timer_off("RO XPNO transform");
}

void RO_DLPNOCCSDTQ::ro_ccsdtq_estimate_memory() {
    const size_t n_domains = ijkl_to_i_j_k_l_ro_.size();
    const size_t n_spin_quads = spin_quadruplets_.size();
    const size_t n_pairs = ij_to_i_j_.size();
    const size_t nthreads = static_cast<size_t>(std::max(1, nthread_ro_));

    size_t small_qno_ints = 0;
    size_t large_qno_ints = 0;
    size_t dense_t4 = 0, packed_t4 = 0, frozen_r2 = 0;
    std::vector<size_t> triplet_ws(ijk_to_i_j_k_ro_.size());
    size_t delta_lm_memory = 0;
    const size_t max_qno = n_domains ? *std::max_element(n_qno_ro_.begin(), n_qno_ro_.end()) : 0;
    const size_t max_q4 = checked_mul_size(max_qno * max_qno, max_qno * max_qno);
    size_t max_tno3 = 0;
    for (const size_t n : n_tno_ro_) max_tno3 = std::max(max_tno3, checked_mul_size(n, checked_mul_size(n, n)));
    std::vector<size_t> domain_ws(n_domains), domain_disk_ws(n_domains), pair_ws(n_pairs);

    for (size_t q_dom = 0; q_dom < n_domains; ++q_dom) {
        const size_t naux = lmoquadruplet_to_ribfs_ro_[q_dom].size();
        const size_t nlmo = lmoquadruplet_to_lmos_ro_[q_dom].size();
        const size_t nq = static_cast<size_t>(n_qno_ro_[q_dom]);
        const size_t nq2 = checked_mul_size(nq, nq), nq3 = checked_mul_size(nq2, nq), nq4 = checked_mul_size(nq2, nq2);
        const size_t lq = checked_mul_size(nlmo, nq);
        const size_t qov_vv = checked_mul_size(naux, checked_add_size(lq, nq2));
        small_qno_ints = checked_add_size(small_qno_ints, 4 * naux * (nlmo + nq) + 2 * lq);
        large_qno_ints = checked_add_size(large_qno_ints, qov_vv);

        // A and K share the canonical T3 cache. A needs three panels and the (me|nf) slice over n.
        const size_t rows = ro_t3_panel_rows(nlmo, nq);
        const size_t panel = checked_mul_size(checked_mul_size(rows, nlmo), checked_add_size(3 * nq3, nq2));
        // Four spin cases, two positions of m in (m,i,j), four choices per fixed occupied label.
        const size_t cubes = checked_add_size(checked_mul_size(4, checked_mul_size(nlmo, nlmo)), 128 * nlmo + 256);
        const size_t triples = checked_add_size(max_tno3, checked_mul_size(cubes, nq3));
        const size_t neighbors = checked_add_size(checked_mul_size(nlmo, nq4), quad_projection_workspace(max_qno, nq));
        // Dressed DF, ovov/T2, ovvv, A--M intermediates, permutation and antisymmetrization scratch.
        size_t work = checked_mul_size(4, qov_vv);
        work = checked_add_size(work, checked_mul_size(10, checked_mul_size(lq, lq)));
        work = checked_add_size(work, checked_mul_size(8 * nlmo + 16, nq3));
        work = checked_add_size(work, checked_mul_size(12, nq4));
        work = checked_add_size(work, checked_add_size(triples, neighbors));
        // A--M temporarily need the current T4 and R4 and one expanded neighbor.
        work = checked_add_size(work, checked_add_size(2 * nq4, max_q4));
        domain_ws[q_dom] = checked_add_size(work, panel);
        domain_disk_ws[q_dom] = checked_add_size(domain_ws[q_dom], qov_vv);
    }

    std::vector<size_t> xpno_ws(n_pairs, 0);
    for (size_t sq = 0; sq < n_spin_quads; ++sq) {
        const size_t nq = static_cast<size_t>(n_qno_ro_[spin_quadruplets_[sq].domain]);
        dense_t4 = checked_add_size(dense_t4, checked_mul_size(nq * nq, nq * nq));
        const ROQuadSpace space(spin_quadruplets_[sq].spin, nq, nalpha_ - nbeta_);
        packed_t4 = checked_add_size(packed_t4, space.size());
        const auto& occ = spin_quadruplets_[sq].occ;
        std::unordered_set<int> seen_kl;
        for (int u = 0; u < 4; ++u) {
            for (int v = u + 1; v < 4; ++v) {
                const int kl = i_j_to_ij_[occ[u]][occ[v]];
                if (kl == -1) continue;
                const int canon_kl = (occ[u] <= occ[v]) ? kl : ij_to_ji_[kl];
                if (seen_kl.insert(canon_kl).second) ++xpno_ws[canon_kl];
            }
        }
    }
    for (size_t kl = 0; kl < n_pairs; ++kl) {
        if (xpno_ws[kl] == 0) continue;
        const size_t nx = static_cast<size_t>(n_xpno_ro_[kl]);
        const size_t overlaps = checked_mul_size(xpno_ws[kl] + 1, nx * max_qno);
        const size_t target = ro_xpno_words(nx);
        const size_t outputs = std::max(target, ro_xpno_words(max_qno));
        // Upper bound for the two half transformations, including graph scratch.
        const size_t projection = checked_mul_size(4, std::max(max_q4, checked_mul_size(nx * nx, nx * nx)));
        const size_t tile = std::min(xpno_ws[kl], xpno_tile_capacity(target, memory_, nthreads));
        xpno_ws[kl] = checked_add_size(checked_add_size(overlaps, checked_mul_size(tile, target)),
                                       checked_add_size(outputs, projection));
    }

    for (size_t ij = 0; ij < n_pairs; ++ij) {
        const size_t nlmo = lmopair_to_lmos_[ij].size();
        const size_t np = static_cast<size_t>(n_pno_[ij]);
        const size_t np2 = checked_mul_size(np, np), np4 = checked_mul_size(np2, np2);
        const auto [i, j] = ij_to_i_j_[ij];
        frozen_r2 = checked_add_size(frozen_r2, 3 * np2);
        const size_t n_dm = (i < j) ? 6 : 2;
        const size_t n_dl = (i < j) ? 6 : 2;
        delta_lm_memory = checked_add_size(delta_lm_memory, checked_mul_size(n_dm, np4));
        delta_lm_memory = checked_add_size(delta_lm_memory, checked_mul_size(n_dl * nlmo * nlmo, np2));
        pair_ws[ij] = checked_add_size(quad_projection_workspace(max_qno, np), checked_mul_size(nlmo, np4));
        pair_ws[ij] = checked_add_size(pair_ws[ij], checked_add_size(max_q4, checked_mul_size(5 * nlmo, np2)));
    }

    size_t orbital_words = quadruplet_domain_words_;
    for (const auto& X : X_xpno_ro_) orbital_words = checked_add_size(orbital_words, X.size());
    for (const auto& X : X_qno_ro_) orbital_words = checked_add_size(orbital_words, X.size());
    for (const auto& spin : F_qno_spin_)
        for (const auto& F : spin) orbital_words = checked_add_size(orbital_words, F.size());
    // Convert the iterative (Q) guess one block at a time, before allocating R4.
    const size_t conversion_peak = checked_add_size(checked_add_size(ro_ccsdt_resident_memory_doubles_, orbital_words),
                                                    checked_add_size(dense_t4, ro_xpno_words(max_qno)));
    const size_t t4_r4_memory = checked_mul_size(2, packed_t4);
    const size_t base_resident = checked_add_size(checked_add_size(ro_ccsdt_resident_memory_doubles_, small_qno_ints),
                                                  checked_add_size(t4_r4_memory, orbital_words));

    // Eqs. (94)--(96). Charge the dressed DF tensors (including disk reads),
    // four K_vvov blocks, twelve K_ooov blocks, signed vectors and overlaps.
    // There are at most 3 L^2 + L spatial neighbors for L occupied LMOs.
    for (size_t ijk = 0; ijk < triplet_ws.size(); ++ijk) {
        const size_t t = n_tno_ro_[ijk], l = lmotriplet_to_lmos_ro_[ijk].size();
        const size_t aux = lmotriplet_to_ribfs_ro_[ijk].size();
        const size_t rank = std::max(t, max_qno);
        const size_t df = checked_mul_size(aux, 6 * (t * t + l * t) + 12 * (l + t) + 2 * l * l);
        const size_t integrals = checked_mul_size(4 * l, t * t * t) + (36 * l * l + 10 * l + 6) * t;
        const size_t overlaps = checked_mul_size(3 * l * l + l, t * max_qno);
        const size_t dense = reuse_t4_projection(max_qno, t, 2)
                                 ? t * t * t * t + quad_projection_workspace(max_qno, t) : 0;
        const size_t scratch = std::max(dense + t * t * t, checked_mul_size(6 * rank, rank * rank));
        // Eq. (95) expands one source at a time, shared by both particle contractions.
        triplet_ws[ijk] = checked_add_size(checked_add_size(df, integrals),
                                           checked_add_size(checked_add_size(overlaps, checked_mul_size(4, checked_mul_size(t, t * t))), checked_add_size(max_q4, scratch)));
    }

    // Each dynamic team owns distinct pairs, triplets or quadruplets. Sum the largest simultaneous workspaces.
    for (auto* sizes : {&domain_ws, &domain_disk_ws, &pair_ws, &triplet_ws, &xpno_ws}) {
        std::sort(sizes->begin(), sizes->end(), std::greater<size_t>());
        sizes->resize(nthreads, 0);
        for (size_t w = 1; w < nthreads; ++w) (*sizes)[w] = checked_add_size((*sizes)[w], (*sizes)[w - 1]);
    }
    const int diis_max_vecs = options_.get_int("DIIS_MAX_VECS");
    size_t lower_words = 0;
    const int naocc = nalpha_ - nfrzc();
    for (int i = 0; i < naocc; ++i) lower_words += 2 * static_cast<size_t>(n_pno_[i_j_to_ij_[i][i]]);
    const size_t singles_words = lower_words;
    for (size_t ij = 0; ij < n_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        const size_t np = static_cast<size_t>(n_pno_[ij]);
        lower_words += 3 * np * np;
    }
    for (size_t ijk = 0; ijk < ijk_to_i_j_k_ro_.size(); ++ijk) {
        for (int ts = 0; ts < 4; ++ts)
            if (diis_max_rank_ >= 3 && active_ijk_spin_[ts][ijk]) lower_words += T3_packed_[ts][ijk].size();
    }

    const double budget_words = 0.9 * memory_ / sizeof(double);
    r3_threads_ro_ = static_cast<int>(nthreads);
    r4_threads_ro_ = static_cast<int>(nthreads);
    xpno_threads_ro_ = static_cast<int>(nthreads);
    const char* title = "RO-DLPNO-CCSDTQ Memory Requirements";
    size_t required_memory = 0;
    while (true) {
        const size_t qno_int_mem = disk_qno_integrals_ro_ ? 0 : large_qno_ints;
        const size_t resident = checked_add_size(base_resident, qno_int_mem);
        // Both DIIS backends use the ordered representatives from the live T4/R4 pair.
        const size_t t4_words = extrapolate_t4_ro_ ? packed_t4 : 0;
        const size_t iteration = checked_add_size(checked_add_size(resident, ro_ccsdt_iteration_workspace_doubles_),
                                                  frozen_r2 + singles_words) +
            (dynamic_damping_ ? singles_words : 0);
        const size_t with_delta = checked_add_size(iteration, delta_lm_memory);
        const auto& domains = disk_qno_integrals_ro_ ? domain_disk_ws : domain_ws;
        const size_t worker = r4_threads_ro_ - 1;
        const size_t r4_mem = std::max(pair_ws[worker], domains[worker]);
        const size_t xpno_mem = xpno_ws[xpno_threads_ro_ - 1];
        const size_t r3_mem = triplet_ws[r3_threads_ro_ - 1];
        // The CCSDT residual and T4 contractions run in separate phases.
        const size_t residual_workspace = std::max({ro_ccsdt_residual_workspace_doubles_, r3_mem, xpno_mem});
        const size_t residual_peak = std::max(checked_add_size(iteration, residual_workspace),
                                              checked_add_size(with_delta, r4_mem));

        const size_t vector_words = checked_add_size(lower_words, t4_words);
        const size_t history = diis_memory_words(vector_words, diis_max_vecs);
        const size_t core_peak = checked_add_size(residual_peak, history);
        in_core_diis_ro_ = diis_max_vecs < 2 || core_peak <= 0.85 * memory_ / sizeof(double);
        const size_t packing = in_core_diis_ro_ ? 0 : diis_memory_words(vector_words, diis_max_vecs, true);
        const size_t iter_peak = in_core_diis_ro_ ? core_peak
                                                 : std::max(residual_peak, checked_add_size(iteration, packing));

        outfile->Printf("\n  ==> %s <==\n\n", title);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Retained RO-CCSDT state & small QNO integrals",
                        (ro_ccsdt_resident_memory_doubles_ + small_qno_ints) * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Resident QNO 3-index integrals",
                        qno_int_mem * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Quadruplet domains, transforms and virtual Focks",
                        orbital_words * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Inherited RO-CCSDT iteration workspace",
                        ro_ccsdt_iteration_workspace_doubles_ * sizeof(double) * BYTES_TO_GIB);
        print_memory_line("RO-CCSDT residual workspace", ro_ccsdt_residual_workspace_doubles_);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Frozen T4-to-R2 contribution", frozen_r2 * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Dense (Q) to ordered T4 conversion peak", conversion_peak * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n",
                        ("T4-to-R3 workspace (" + std::to_string(r3_threads_ro_) + " threads)").c_str(),
                        r3_mem * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Ordered T4 and R4 tensors",
                        t4_r4_memory * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n",
                        ("kl-batched XPNO ladder peak (" + std::to_string(xpno_threads_ro_) + " threads)").c_str(),
                        xpno_mem * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Pair-PNO delta_L and delta_M banks",
                        delta_lm_memory * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n",
                        ("R4 workspace (" + std::to_string(r4_threads_ro_) + " threads)").c_str(), r4_mem * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", in_core_diis_ro_ ? "Resident T/R DIIS history" : "Disk DIIS packing and reads",
                        (in_core_diis_ro_ ? history : packing) * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n", "Estimated RO-LCCSDTQ iteration peak",
                        iter_peak * sizeof(double) * BYTES_TO_GIB);
        outfile->Printf("    %-48s : %8.3f [GiB]\n\n", "Total memory given", memory_ * BYTES_TO_GIB);

        required_memory = std::max(conversion_peak, iter_peak);
        if (!toggle_memory_ || required_memory <= budget_words) break;

        if (r3_threads_ro_ > 1 && iteration + double(r3_mem) > budget_words) {
            do {
                --r3_threads_ro_;
            } while (r3_threads_ro_ > 1 && iteration + double(triplet_ws[r3_threads_ro_ - 1]) > budget_words);
            outfile->Printf("    Capping T4-to-R3 concurrency to %d threads...\n", r3_threads_ro_);
            title = "Updated RO-DLPNO-CCSDTQ Memory Requirements";
            continue;
        }

        if (r4_threads_ro_ > 1 && with_delta + double(r4_mem) > budget_words) {
            do {
                --r4_threads_ro_;
            } while (r4_threads_ro_ > 1 && with_delta + double(std::max(pair_ws[r4_threads_ro_ - 1],
                                                                         domains[r4_threads_ro_ - 1])) > budget_words);
            outfile->Printf("    Capping R4 concurrency to %d threads...\n", r4_threads_ro_);
            title = "Updated RO-DLPNO-CCSDTQ Memory Requirements";
            continue;
        }

        if (!disk_qno_integrals_ro_) {
            outfile->Printf("  Total required memory exceeds 90%% of available memory.\n");
            outfile->Printf("    Enabling disk-backed QNO integrals (DLPNO_CCSDTQ_DISK_INTS)...\n");
            disk_qno_integrals_ro_ = true;
            title = "Updated RO-DLPNO-CCSDTQ Memory Requirements";
            continue;
        }
        if (xpno_threads_ro_ > 1 && iteration + double(xpno_mem) > budget_words) {
            do {
                --xpno_threads_ro_;
            } while (xpno_threads_ro_ > 1 && iteration + double(xpno_ws[xpno_threads_ro_ - 1]) > budget_words);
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
        break;
    }
    if (required_memory > budget_words)
        throw PSIEXCEPTION("Too little memory given for the RO-DLPNO-CCSDTQ algorithm.");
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
            cg::gemm<false, false>(1.0, q_ov_tmp, X_qno_ro_[q_dom], 0.0, &q_ov_slice);

            q_vv_tmp.zero();
            for (int u_loc = 0; u_loc < npao; ++u_loc) {
                const int u = paos_dom[u_loc];
                for (int v_loc = 0; v_loc < npao; ++v_loc) {
                    const int uv_idx = pp_dense[u][paos_dom[v_loc]];
                    if (uv_idx != -1) q_vv_tmp(u_loc, v_loc) = qab_[q](uv_idx);
                }
            }
            auto q_vv_slice = q_vv_raw(q_loc, All, All);
            cg::gemm<false, false>(1.0, q_vv_tmp, X_qno_ro_[q_dom], 0.0, &q_vv_half);
            cg::gemm<true, false>(1.0, X_qno_ro_[q_dom], q_vv_half, 0.0, &q_vv_slice);
        }

        const auto metric_mode = parse_metric_solve_mode(options_.get_str("DLPNO_METRIC_SOLVE"));
        const bool use_naf = options_.get_bool("DLPNO_NAF");
        const double t_cut_naf = options_.get_double("T_CUT_NAF");
        const auto J_PQ = subtensor_rows_and_cols(full_metric_, ribfs_dom, ribfs_dom);
        Tensor<double, 3> q_ov_t, q_vv_t;
        if (metric_mode == MetricSolveMode::Spectral) {
            const auto metric_inv_sqrt = cg::pow(J_PQ, -0.5, 1.0e-14);
            for (int a = 0; a < 4; ++a) {
                q_io_qno_ro_[q_dom][a] = Tensor<double, 2>("RO (Q | m i)", naux, nlmo);
                q_iv_qno_ro_[q_dom][a] = Tensor<double, 2>("RO (Q | i a)", naux, nqno);
            }
            q_ov_t = Tensor<double, 3>(q_ov_name.str(), naux, nlmo, nqno);
            q_vv_t = Tensor<double, 3>(q_vv_name.str(), naux, nqno, nqno);

            Tensor<double, 2> q_iv_qno("q_iv_qno", naux, nqno);
            for (int a = 0; a < 4; ++a) {
                cg::gemm<false, false>(1.0, metric_inv_sqrt, q_io_raw[a], 0.0, &q_io_qno_ro_[q_dom][a]);
                cg::gemm<false, false>(1.0, q_iv_pao[a], X_qno_ro_[q_dom], 0.0, &q_iv_qno);
                cg::gemm<false, false>(1.0, metric_inv_sqrt, q_iv_qno, 0.0, &q_iv_qno_ro_[q_dom][a]);
            }
            {
                const TensorView<double, 2> qov_in(const_cast<double*>(q_ov_raw.data()),
                                                   Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nlmo) * nqno});
                TensorView<double, 2> qov_out(q_ov_t.data(),
                                              Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nlmo) * nqno});
                cg::gemm<false, false>(1.0, metric_inv_sqrt, qov_in, 0.0, &qov_out);

                const TensorView<double, 2> qvv_in(const_cast<double*>(q_vv_raw.data()),
                                                   Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nqno) * nqno});
                TensorView<double, 2> qvv_out(q_vv_t.data(),
                                              Dim<2>{static_cast<size_t>(naux), static_cast<size_t>(nqno) * nqno});
                cg::gemm<false, false>(1.0, metric_inv_sqrt, qvv_in, 0.0, &qvv_out);
            }
        } else {
            const auto fac = LocalMetricFactor::build(J_PQ, metric_mode);
            for (int a = 0; a < 4; ++a) {
                fac.whiten_2d_inplace(q_io_raw[a]);
                q_io_qno_ro_[q_dom][a] = std::move(q_io_raw[a]);
                auto q_iv_qno = tensor_gemm<false, false>(q_iv_pao[a], X_qno_ro_[q_dom], "q_iv_qno");
                fac.whiten_2d_inplace(q_iv_qno);
                q_iv_qno_ro_[q_dom][a] = std::move(q_iv_qno);
            }
            fac.whiten_3d_inplace(q_ov_raw);
            fac.whiten_3d_inplace(q_vv_raw);
            q_ov_t = std::move(q_ov_raw);
            q_vv_t = std::move(q_vv_raw);
        }
        if (use_naf) {
            std::vector<Tensor<double, 1>*> b1;
            std::vector<Tensor<double, 2>*> b2 = {&q_io_qno_ro_[q_dom][0], &q_io_qno_ro_[q_dom][1],
                                                  &q_io_qno_ro_[q_dom][2], &q_io_qno_ro_[q_dom][3],
                                                  &q_iv_qno_ro_[q_dom][0], &q_iv_qno_ro_[q_dom][1],
                                                  &q_iv_qno_ro_[q_dom][2], &q_iv_qno_ro_[q_dom][3]};
            std::vector<Tensor<double, 3>*> b3 = {&q_ov_t, &q_vv_t};
            (void)compress_df_blocks_naf(b1, b2, b3, t_cut_naf);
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

// Pair-domain delta_L and delta_M across all spin cases (open-shell analogue of Jiang 2026
// Eqs. (98)--(102) and SI Eqs. (S13),(S15)), eliminating O(N^10)/O(N^11) worst-case cost.
RO_DLPNOCCSDTQ::RODeltaLM RO_DLPNOCCSDTQ::ro_compute_delta_L_M() {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    prime_tensor_liveness_tokens(T4_packed_);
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

    OmpFirstError pair_error;
#pragma omp parallel num_threads(r4_threads_ro_)
    {
        std::optional<DlpnoQuadProj4Graph> qno_projection;
#pragma omp for schedule(dynamic, 1)
    for (int ij = 0; ij < n_pairs; ++ij) {
        if (pair_error.has_error()) continue;
        try {
        const auto [i, j] = ij_to_i_j_[ij];
        const int nlmo_ij = static_cast<int>(lmopair_to_lmos_[ij].size());
        const int naux_ij = static_cast<int>(naux_pno(ij));
        const int npno_ij = n_pno_[ij];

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
            TensorView<double, 2> q_n = q_qme(All, n_loc, All);
            cg::einsum("mef <- Qme ; Qf", &g_mef_raw, q_qme, q_n);

            std::array<std::array<Tensor<double, 3>, 2>, 2> g_mef_spin;
            for (int sm = 0; sm < 2; ++sm) {
                for (int sn = 0; sn < 2; ++sn) {
                    if (sn == 1 && n >= nbocc) continue;
                    g_mef_spin[sm][sn] = mask_pno_g_mef(g_mef_raw, lmopair_to_lmos_[ij], nbocc, nsomo, sm, sn);
                }
            }

            // Deduplicate 4-index T4 projections across all dM/dL contractions for this n_loc
            std::unordered_map<int, Tensor<double, 4>> proj_t4_cache;
            auto get_proj_t4 = [&](int sq) -> const Tensor<double, 4>& {
                auto it = proj_t4_cache.find(sq);
                if (it != proj_t4_cache.end()) return it->second;
                const int q_dom = spin_quadruplets_[sq].domain;
                if (proj_t4_cache.size() >= static_cast<size_t>(nlmo_ij)) proj_t4_cache.clear();
                // Eqs. (98)--(102) share the PNO projection. Release its QNO source immediately.
                const ROQuadSpace space(spin_quadruplets_[sq].spin, n_qno_ro_[q_dom], nsomo);
                return proj_t4_cache.emplace(
                    sq, ro_project_4d(space.expand(T4_packed_[sq]), get_S_pno_qno_view(q_dom), space.n,
                                      npno_ij, qno_projection)).first->second;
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
                            cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_s_ss_sss[s][ij], sgn,
                                       g_mef_spin[s][s](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                    if (m < no_s && n < no_sb) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, m, i, j, n, naocc);
                        if (sq != -1) {
                            cg::einsum("eabc <- ef ; abcf", 1.0, &out.dM_s_ss_sss[s][ij], -sgn,
                                       g_mef_spin[s][sb](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                    if (m < no_sb && n < no_s) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j, m, naocc);
                        if (sq != -1) {
                            cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_sb_ss_ssb[s][ij], -sgn,
                                       g_mef_spin[sb][s](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                    if (m < no_sb && n < no_sb) {
                        const auto [sq, sgn] = (s == 0)
                            ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, m, n, naocc)
                            : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, n, i, j, naocc);
                        if (sq != -1) {
                            const char* spec = (s == 0) ? "eabc <- ef ; abfc" : "eabc <- ef ; fcab";
                            cg::einsum(cg::EinsumFormatString(spec), 1.0, &out.dM_sb_ss_ssb[s][ij], sgn,
                                       g_mef_spin[sb][sb](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                }

                // dL_s_sss_ss and dL_sb_ssb_ss over k_loc
                for (int k_loc = 0; k_loc < nlmo_ij; ++k_loc) {
                    const int kk = lmopair_to_lmos_[ij][k_loc];
                    if (kk < no_s) {
                        auto dL_k = out.dL_s_sss_ss[s][ij](k_loc, All, All, All);
                        if (n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, n, i, j, kk, naocc);
                            if (sq != -1) {
                                cg::einsum("mab <- mef ; efab", 1.0, &dL_k, -sgn, g_mef_spin[s][s], get_proj_t4(sq));
                            }
                        }
                        if (n < no_sb) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, kk, n, naocc);
                            if (sq != -1) {
                                cg::einsum("mab <- mef ; eabf", 1.0, &dL_k, sgn, g_mef_spin[s][sb], get_proj_t4(sq));
                            }
                        }
                    }
                    if (kk < no_sb) {
                        auto dL_k = out.dL_sb_ssb_ss[s][ij](k_loc, All, All, All);
                        if (n < no_s) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j, kk, naocc);
                            if (sq != -1) {
                                cg::einsum("mab <- mef ; fabe", 1.0, &dL_k, sgn, g_mef_spin[sb][s], get_proj_t4(sq));
                            }
                        }
                        if (n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, n, kk, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, kk, i, j, naocc);
                            if (sq != -1) {
                                const char* spec = (s == 0) ? "mab <- mef ; abef" : "mab <- mef ; efab";
                                cg::einsum(cg::EinsumFormatString(spec), 1.0, &dL_k, -sgn, g_mef_spin[sb][sb], get_proj_t4(sq));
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
                            cg::einsum("eabc <- ef ; fabc", 1.0, &out.dM_s_os_ssb[s][ij], sgn,
                                       g_mef_spin[s][s](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                    if (m < no_s && n < no_sb) {
                        const auto [sq, sgn] = (s == 0)
                            ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, i, n, j, naocc)
                            : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, j, m, i, naocc);
                        if (sq != -1) {
                            const char* spec = (s == 0) ? "eabc <- ef ; abfc" : "eabc <- ef ; fcab";
                            cg::einsum(cg::EinsumFormatString(spec), 1.0, &out.dM_s_os_ssb[s][ij], -sgn,
                                       g_mef_spin[s][sb](m_loc, All, All), get_proj_t4(sq));
                        }
                    }
                }

                // dL_s_ssb_os on pair (i_s, j_sb) indexed by (j2_loc, m_loc, a_s, b_sb)
                for (int j2_loc = 0; j2_loc < nlmo_ij; ++j2_loc) {
                    const int j2 = lmopair_to_lmos_[ij][j2_loc];
                    if (j2 >= no_s) continue;
                    auto dL_j2 = out.dL_s_ssb_os[s][ij](j2_loc, All, All, All);
                    if (n < no_s) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, n, i, j2, j, naocc);
                        if (sq != -1) {
                            cg::einsum("mab <- mef ; efab", 1.0, &dL_j2, -sgn, g_mef_spin[s][s], get_proj_t4(sq));
                        }
                    }
                    if (n < no_sb) {
                        const auto [sq, sgn] = (s == 0)
                            ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j2, n, j, naocc)
                            : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, j, i, j2, naocc);
                        if (sq != -1) {
                            const char* spec = (s == 0) ? "mab <- mef ; eafb" : "mab <- mef ; fbea";
                            cg::einsum(cg::EinsumFormatString(spec), 1.0, &dL_j2, sgn, g_mef_spin[s][sb], get_proj_t4(sq));
                        }
                    }
                }
            }
        }
        } catch (const std::exception& e) {
            pair_error.record("RO-CCSDTQ delta_L/M pair " + std::to_string(ij), e);
        } catch (...) {
            pair_error.record_unknown("RO-CCSDTQ delta_L/M");
        }
    }
    }
    pair_error.rethrow_if_failed();
    return out;
}

void RO_DLPNOCCSDTQ::ro_add_t4_to_doubles_residual(
    std::array<std::vector<Tensor<double, 2>>, 3>& R_iajb,
    std::array<std::vector<std::vector<Tensor<double, 2>>>, 3>& R_iajb_buffer) {
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());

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

#pragma omp parallel for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        const int nqno = n_qno_ro_[q_dom];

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

        std::array<Tensor<double, 2>, 16> K_ovov;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                K_ovov[a * 4 + b] = Tensor<double, 2>("K_ovov", nqno, nqno);
                cg::gemm<true, false>(1.0, q_iv_qno_ro_[q_dom][a], q_iv_qno_ro_[q_dom][b],
                                                  0.0, &K_ovov[a * 4 + b]);
            }
        }
        size_t entry_idx = 0;
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            const auto& meta = spin_quadruplets_[sq];
            const auto& occ = meta.occ;
            const auto& pos = meta.dom_pos;
            // Eq. (93). Scatter all six pair contractions in a single pass over T4.
            // ab <- abcd ; cd, ac <- abcd ; bd, ad <- abcd ; bc,
            // bc <- abcd ; ad, bd <- abcd ; ac, cd <- abcd ; ab.
            std::array<Tensor<double, 2>*, 6> R_pair{};
            for (int p = 0; p < 6; ++p) {
                const auto [u, v, x, y] = kPairs6[p];
                const int ou = occ[u], ov = occ[v];
                if (i_j_to_ij_[ou][ov] == -1 || i_j_to_ij_strong_[ou][ov] == -1) continue;
                R_pair[p] = &scatter_entries[entry_idx++].R_uv_qno;
                R_pair[p]->zero();
            }
            if (!T4_packed_[sq].size()) continue;
            const auto* T = T4_packed_[sq].data();
            const ROQuadSpace space(meta.spin, nqno, nalpha_ - nbeta_);
            space.images([&](size_t idx, int a, int b, int c, int d, double sign) {
                const int abcd[] = {a, b, c, d};
                const double t = sign * T[idx];
                for (int p = 0; p < 6; ++p) {
                    if (!R_pair[p]) continue;
                    const auto [u, v, x, y] = kPairs6[p];
                    ROQuadSpace::element(*R_pair[p], abcd[u], abcd[v]) +=
                        t * ROQuadSpace::element(K_ovov[4 * pos[x] + pos[y]], abcd[x], abcd[y]);
                }
            });
        }

        // Build ONE local half-transform S_qno_ext over the union of active pair PAOs (strictly local O(1))
        std::vector<int> pair_ext_paos;
        for (const auto& entry : scatter_entries) {
            const auto& p = lmopair_to_paos_[entry.uv];
            pair_ext_paos.insert(pair_ext_paos.end(), p.begin(), p.end());
        }
        std::sort(pair_ext_paos.begin(), pair_ext_paos.end());
        pair_ext_paos.erase(std::unique(pair_ext_paos.begin(), pair_ext_paos.end()), pair_ext_paos.end());
        auto S_qno_ext = tensor_gemm<true, false>(
            X_qno_ro_[q_dom], subtensor_rows_and_cols(S_pao_, lmoquadruplet_to_paos_ro_[q_dom], pair_ext_paos),
            "S_qno_ext");

        std::unordered_map<int, Tensor<double, 2>> S_pno_cache;
        for (const auto& entry : scatter_entries) {
            auto it = S_pno_cache.find(entry.uv);
            if (it == S_pno_cache.end()) {
                const auto cols = index_list(pair_ext_paos, lmopair_to_paos_[entry.uv]);
                auto S = tensor_gemm<false, false>(subtensor_cols(S_qno_ext, cols), X_pno_[entry.uv], "S_qno_pno");
                it = S_pno_cache.emplace(entry.uv, std::move(S)).first;
            }
            auto R_uv_pno = tensor_project(it->second, entry.R_uv_qno, true, "R_uv_pno");

            if (entry.su == entry.sv) {
                const int ds = (entry.su == 0) ? 0 : 2;  // AA or BB
                cg::axpy(1.0, R_uv_pno, &R_iajb_buffer[ds][thread][entry.uv]);
                if (entry.vu != -1) {
                    cg::permute("ba <- ab", 1.0, &R_iajb_buffer[ds][thread][entry.vu], 1.0, R_uv_pno);
                }
            } else if (entry.su == 0 && entry.sv == 1) {
                cg::axpy(1.0, R_uv_pno, &R_iajb_buffer[1][thread][entry.uv]);
            } else {  // su == 1, sv == 0
                if (entry.vu != -1) {
                    cg::permute("ba <- ab", 1.0, &R_iajb_buffer[1][thread][entry.vu], 1.0, R_uv_pno);
                }
            }
        }
    }

    // Flush thread-local buffers into strong-pair R_iajb. Re-enforce spin masks after addition.
#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_pairs; ++ij) {
        const auto [i, j] = ij_to_i_j_[ij];
        if (i_j_to_ij_strong_[i][j] == -1) continue;
        for (int ds = 0; ds < 3; ++ds) {
            for (int thread = 0; thread < nthread_ro_; ++thread) {
                cg::axpy(1.0, R_iajb_buffer[ds][thread][ij], &R_iajb[ds][ij]);
            }
        }
    }
}

void RO_DLPNOCCSDTQ::ro_add_t4_to_triples_residual(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                                   std::array<std::vector<Tensor<double, 3>>, 4>& R_iajbkc, bool source_only) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_triplets = static_cast<int>(ijk_to_i_j_k_ro_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};

    // Start from the full non-Brillouin RO-DLPNO-CCSDT triples residual.
    auto phase_start = std::chrono::steady_clock::now();
    // Matthews (2020), Eqs. (28)-(30): Q4,3 contains only Eqs. (94)-(96).
    if (source_only) {
        for (auto& spin : R3_packed_)
            for (auto& R : spin)
                if (R.size()) R.zero();
    } else {
        RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajbkc(F_lmo_pao_spin, R_iajbkc);
        report_ccsdtq_phase("CCSDT triples residual", phase_start, options_.get_int("PRINT"));
    }
    if (spin_quadruplets_.empty()) return;
    prime_tensor_liveness_tokens(T4_packed_);

    // Spin-integrated T4 -> R3 (analogue of Jiang 2026 Eq. (35) and Eqs. (94)--(96)):
    //   R_{IJK}^{ABC} += sum_{ME} F_tilde_{ME} t_{IJKM}^{ABCE}
    //                  + 1/2 P(A/BC) sum_{MEF} <AM||EF>_t1 t_{IJKM}^{EFBC}
    //                  + 1/2 P(I/JK) sum_{MNE} <MN||IE>_t1 t_{MNJK}^{EABC}
    OmpFirstError r3_error;
#pragma omp parallel num_threads(r3_threads_ro_)
    {
    RoQuadT4ToTriplesIntGraph df_int_tpl;
    DlpnoQuadProj4Graph proj4_tpl;
    // Source slots of (a,b,c,e) in Eqs. (94),(96), including both AABB orientations.
    using VirtualOrder = std::array<int, 4>;
    constexpr VirtualOrder eabc{1, 2, 3, 0}, abce{0, 1, 2, 3}, abec{0, 1, 3, 2},
                           ecab{2, 3, 1, 0}, ceab{2, 3, 0, 1};
    QuadT4ToR3ParticleGraph efbc("Efa <- eE ; fae", "aBC <- FaE ; EFBC", "abc <- bB ; caB"),
        ebcf("Efa <- eE ; fae", "aBC <- FaE ; EBCF", "abc <- bB ; caB"),
        ebfc("Efa <- eE ; fae", "aBC <- FaE ; EBFC", "abc <- bB ; caB"),
        fceb("Efa <- eE ; fae", "aBC <- FaE ; FCEB", "abc <- bB ; caB"),
        abfe("Efa <- eE ; fae", "aBC <- FaE ; BCFE", "bca <- bB ; caB"),
        abef("Efa <- eE ; fae", "aBC <- FaE ; BCEF", "bca <- bB ; caB"),
        efab("Efa <- eE ; fae", "aBC <- FaE ; EFBC", "bca <- bB ; caB");
#pragma omp for schedule(dynamic, 1)
    for (int ijk_sorted = 0; ijk_sorted < n_triplets; ++ijk_sorted) {
        if (r3_error.has_error()) continue;
        try {
        const int ijk = sorted_triplets_ro_[ijk_sorted];
        const int ntno = n_tno_ro_[ijk];

        bool any_active = false;
        for (int ts = 0; ts < 4; ++ts) any_active |= active_ijk_spin_[ts][ijk];
        if (!any_active) continue;
        // Eqs. (94)-(96) accumulate into one target triplet per worker.
        for (int ts = 0; ts < 4; ++ts)
            if (active_ijk_spin_[ts][ijk])
                R_iajbkc[ts][ijk] = ROTriplesSpace(ts, ntno, nsomo).expand(R3_packed_[ts][ijk]);

        const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
        const std::array<int, 3> ijk_occ = {i, j, k};
        const auto& lmos_ijk = lmotriplet_to_lmos_ro_[ijk];
        const auto& paos_ijk = lmotriplet_to_paos_ro_[ijk];
        const int nlmo = static_cast<int>(lmos_ijk.size());
        const int naux = static_cast<int>(q_io_ro_[ijk].dim(0));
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

        df_int_tpl.execute_bound("q_ov", q_ov_ro_[ijk],
                                 "T_n_a", T_n_ijk_spin_[0][ijk], "T_n_b", T_n_ijk_spin_[1][ijk],
                                 "T_o_a0", T_o_spin[0][0], "T_o_a1", T_o_spin[0][1], "T_o_a2", T_o_spin[0][2],
                                 "T_o_b0", T_o_spin[1][0], "T_o_b1", T_o_spin[1][1], "T_o_b2", T_o_spin[1][2],
                                 "q_io_a0", q_io_t1[0][0], "q_io_a1", q_io_t1[0][1], "q_io_a2", q_io_t1[0][2],
                                 "q_io_b0", q_io_t1[1][0], "q_io_b1", q_io_t1[1][1], "q_io_b2", q_io_t1[1][2],
                                 "q_vv_a", q_vv_t1[0], "q_vv_b", q_vv_t1[1],
                                 "F_me_a", F_me[0], "F_me_b", F_me[1]);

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
        // and K_vvov[s1][s2](m, f, a, e) = (a e | m f)_t1^{s1, s2} via Einsums cg::einsum.
        std::array<std::array<std::array<Tensor<double, 3>, 3>, 2>, 2> K_ooov;
        std::array<std::array<Tensor<double, 4>, 2>, 2> K_vvov;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int idx = 0; idx < 3; ++idx) {
                    K_ooov[s1][s2][idx] = Tensor<double, 3>("RO K_ooov", nlmo, nlmo, ntno);
                    cg::einsum("mne <- Qm ; Qne", 0.0, &K_ooov[s1][s2][idx], 1.0, q_io_t1[s1][idx], q_ov_s[s2]);
                }
                K_vvov[s1][s2] = Tensor<double, 4>("RO K_vvov", nlmo, ntno, ntno, ntno);
                cg::einsum("mfae <- Qmf ; Qae", 0.0, &K_vvov[s1][s2], 1.0, q_ov_s[s2], q_vv_t1[s1]);
            }
        }

        // Share only the small overlaps across spin orientations. All consumers
        // contract the canonical T4 in QNOs, with no fourth-power TNO cache.
        std::unordered_map<int, Tensor<double, 2>> S_tno_qno_cache;
        auto get_S_tno_qno = [&](int sq) -> const Tensor<double, 2>& {
            const int q_dom = spin_quadruplets_[sq].domain;
            auto it_s = S_tno_qno_cache.find(q_dom);
            if (it_s == S_tno_qno_cache.end()) {
                auto S = tensor_overlap(
                    X_tno_ro_[ijk], subtensor_rows_and_cols(S_pao_, paos_ijk, lmoquadruplet_to_paos_ro_[q_dom]),
                    X_qno_ro_[q_dom], "S_tno_qno");
                it_s = S_tno_qno_cache.emplace(q_dom, std::move(S)).first;
            }
            return it_s->second;
        };

        Tensor<double, 3> tmp3("RO R3_t4_tmp", ntno, ntno, ntno);
        // Eqs. (94) and (96) share a signed vector only for the same spin block,
        // destination and virtual order. In particular, (m,n) and (n,m) subtract
        // for equal spins. Mixed-spin orders retain their own parity.
        using VectorKey = std::tuple<int, int, VirtualOrder>;
        std::map<VectorKey, Tensor<double, 1>> F_K_signed;
        auto add_vector = [&](int sq, int ts, const VirtualOrder& order, double sign, const auto& K) {
            auto [it, first] = F_K_signed.try_emplace({sq, ts, order}, "F and K", ntno);
            if (first) it->second.zero();
            cg::axpy(sign, K, &it->second);
        };

        // (1) Same-spin R3 terms: AAA (s = 0) and BBB (s = 1) (spin-integrated analogues of Eqs. (94)--(96))
        for (int s = 0; s < 2; ++s) {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const int ts = static_cast<int>(spin_sss);
            if (!active_ijk_spin_[ts][ijk]) continue;

            auto& R_dst = R_iajbkc[ts][ijk];
            const int sb = 1 - s;
            const QuadrupleSpinCase qs_same = (s == 0) ? QuadrupleSpinCase::AAAA : QuadrupleSpinCase::BBBB;
            const QuadrupleSpinCase qs_mix = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
            const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                const int m = lmos_ijk[m_loc];
                if (m < no_s) {
                    const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_same, i, j, k, m, naocc);
                    if (sq != -1) {
                        const auto& S = get_S_tno_qno(sq);
                        const ROQuadSpace space(spin_quadruplets_[sq].spin, S.dim(1), nsomo);
                        const auto T_qno = space.expand(T4_packed_[sq]);
                        // F_me (Eq. (94)) and (ae|mf) (Eq. (95)) same-spin contributions
                        add_vector(sq, ts, abce, sgn, F_me[s](m_loc, All));
                        efbc.execute_bound("S", S, "T", T_qno, "K", K_vvov[s][s](m_loc, All, All, All), "R", tmp3);
                        add_perm_a_bc(R_dst, tmp3, sgn);
                    }
                }
                if (m < no_sb) {
                    const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_mix, i, j, k, m, naocc);
                    if (sq != -1) {
                        const auto& S = get_S_tno_qno(sq);
                        const ROQuadSpace space(spin_quadruplets_[sq].spin, S.dim(1), nsomo);
                        const auto T_qno = space.expand(T4_packed_[sq]);
                        // F_me (Eq. (94)) and (ae|mf) (Eq. (95)) mixed-spin contributions
                        add_vector(sq, ts, abce, sgn, F_me[sb](m_loc, All));
                        ebcf.execute_bound("S", S, "T", T_qno, "K", K_vvov[s][sb](m_loc, All, All, All), "R", tmp3);
                        add_perm_a_bc(R_dst, tmp3, sgn);
                    }
                }
            }

            // (me|ni) contribution (Eq. (96)): P(i/jk) over the 3 same-spin holes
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
                                add_vector(sq, ts, eabc, c_sgn * sgn, K_ooov[s][s][idx_free](m_loc, n_loc, All));
                            }
                        }
                        if (n < no_sb) {
                            const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_mix, m, p1, p2, n, naocc);
                            if (sq != -1) {
                                add_vector(sq, ts, abce, -c_sgn * sgn, K_ooov[s][sb][idx_free](m_loc, n_loc, All));
                            }
                        }
                    }
                }
            }
        }

        // (2) Mixed-spin R3 terms: AAB (s = 0) and BBA (s = 1) (spin-integrated analogues of Eqs. (94)--(96))
        for (int s = 0; s < 2; ++s) {
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const int ts = static_cast<int>(spin_ssb);
            if (!active_ijk_spin_[ts][ijk]) continue;

            auto& R_dst = R_iajbkc[ts][ijk];
            const int sb = 1 - s;
            const QuadrupleSpinCase qs_31 = (s == 0) ? QuadrupleSpinCase::AAAB : QuadrupleSpinCase::BBBA;
            const int no_s = nocc_spin[s], no_sb = nocc_spin[sb];

            // Eq. (95). The s and sb particle terms share a source but differ
            // in virtual order. Only the s term carries -P(ab).
            auto add_vvov = [&](int sq, double sign, int sm, int m_loc, QuadT4ToR3ParticleGraph& particle_a,
                                QuadT4ToR3ParticleGraph& particle_c, const char* order_a, const char* order_c) {
                const auto& S = get_S_tno_qno(sq);
                const ROQuadSpace space(spin_quadruplets_[sq].spin, S.dim(1), nsomo);
                const auto T_qno = space.expand(T4_packed_[sq]);
                auto K_a = K_vvov[s][sm](m_loc, All, All, All);
                auto K_c = K_vvov[sb][sm](m_loc, All, All, All);
                if (reuse_t4_projection(S.dim(1), ntno, 2)) {
                    Tensor<double, 4> T4("RO T_q_tno", ntno, ntno, ntno, ntno);
                    proj4_tpl.run(T_qno, S, T4);
                    cg::einsum(cg::EinsumFormatString(order_a), &tmp3, K_a, T4);
                    add_perm_ab(R_dst, tmp3, -sign);
                    cg::einsum(cg::EinsumFormatString(order_c), 1.0, &R_dst, sign, K_c, T4);
                } else {
                    particle_a.execute_bound("S", S, "T", T_qno, "K", K_a, "R", tmp3);
                    add_perm_ab(R_dst, tmp3, -sign);
                    particle_c.execute_bound("S", S, "T", T_qno, "K", K_c, "R", tmp3);
                    cg::axpy(sign, tmp3, &R_dst);
                }
            };

            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                const int m = lmos_ijk[m_loc];
                if (m < no_s) {
                    const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, m, k, naocc);
                    if (sq != -1) {
                        add_vector(sq, ts, abec, sgn, F_me[s](m_loc, All));
                        add_vvov(sq, sgn, s, m_loc, efbc, abfe, "abc <- fae ; efbc", "abc <- fce ; abfe");
                    }
                }
                if (m < no_sb) {
                    const auto [sq, sgn] = (s == 0)
                        ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, i, j, k, m, naocc)
                        : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, k, m, i, j, naocc);
                    if (sq != -1) {
                        if (s == 0) {
                            add_vector(sq, ts, abce, sgn, F_me[sb](m_loc, All));
                            add_vvov(sq, sgn, sb, m_loc, ebfc, abef, "abc <- fae ; ebfc", "abc <- fce ; abef");
                        } else {
                            add_vector(sq, ts, ceab, sgn, F_me[sb](m_loc, All));
                            add_vvov(sq, sgn, sb, m_loc, fceb, efab, "abc <- fae ; fceb", "abc <- fce ; efab");
                        }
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
                                add_vector(sq, ts, eabc, p_sgn * sgn, K_ooov[s][s][idx_free](m_loc, n_loc, All));
                            }
                        }
                        if (n < no_sb) {
                            const auto [sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, p_other, n, k, naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, n, k, m, p_other, naocc);
                            if (sq != -1) {
                                add_vector(sq, ts, s == 0 ? abec : ecab, -p_sgn * sgn, K_ooov[s][sb][idx_free](m_loc, n_loc, All));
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
                            add_vector(sq, ts, s == 0 ? abec : ecab, sgn, K_ooov[sb][sb][2](m_loc, n_loc, All));
                        }
                    }
                    if (n < no_s) {
                        const auto [sq, sgn] = lookup_spin_quadruplet(spin_quad_map_, qs_31, i, j, n, m, naocc);
                        if (sq != -1) {
                            add_vector(sq, ts, eabc, -sgn, K_ooov[sb][s][2](m_loc, n_loc, All));
                        }
                    }
                }
            }
        }

        for (const auto& [key, K] : F_K_signed) {
            const auto& [sq, ts, order] = key;
            // Eqs. (94),(96): u_E = sum_e S_eE K_e, W_ABC = sum_E u_E T_EABC.
            // Scatter directly into the QNO cube. No fourth-power expansion is needed.
            if (!T4_packed_[sq].size()) continue;
            const auto& S = get_S_tno_qno(sq);
            const int nq = S.dim(1);
            const ROQuadSpace space(spin_quadruplets_[sq].spin, nq, nsomo);
            Tensor<double, 1> u("u_E", nq);
            cg::einsum("E <- eE ; e", 0.0, &u, 1.0, S, K);
            Tensor<double, 3> W("W_ABC", nq, nq, nq);
            W.zero();
            const auto* T = T4_packed_[sq].data();
            space.images([&](size_t idx, int a, int b, int c, int d, double sign) {
                const int v[] = {a, b, c, d};
                ROQuadSpace::element(W, v[order[0]], v[order[1]], v[order[2]]) += sign * T[idx] * u.data()[v[order[3]]];
            });
            auto R_term = DLPNOCCSD::matmul_3d_einsums(W, S, nq, ntno);
            cg::axpy(1.0, R_term, &R_iajbkc[ts][ijk]);
        }

        constexpr std::array<TripleSpinCase, 4> kAllTriSpins = {
            TripleSpinCase::AAA, TripleSpinCase::AAB, TripleSpinCase::BBA, TripleSpinCase::BBB};
        for (const TripleSpinCase spin : kAllTriSpins) {
            const int ts = static_cast<int>(spin);
            if (!active_ijk_spin_[ts][ijk]) continue;
            antisymmetrize_ro_t3(R_iajbkc[ts][ijk], spin);
            triples_spin_enforcer(R_iajbkc[ts][ijk], spin, i, j, k);
            if (source_only) {
                // Matthews (2020), Eq. (9): apply D3^-1 before the two chained contractions.
                const auto spins = get_spin_triple(spin);
                const int s = static_cast<int>(spins[0]), t = static_cast<int>(spins[1]), u = static_cast<int>(spins[2]);
                const std::array<const Tensor<double, 2>*, 2> F = {&F_lmo_a_, &F_lmo_b_};
                const double Fijk = (*F[s])(i, i) + (*F[t])(j, j) + (*F[u])(k, k);
                auto& Q43 = R_iajbkc[ts][ijk];
                for (int a = 0; a < ntno - (s ? 0 : nsomo); ++a)
                    for (int b = 0; b < ntno - (t ? 0 : nsomo); ++b)
                        for (int c = 0; c < ntno - (u ? 0 : nsomo); ++c) {
                            const double D = Fijk - F_tno_spin_[s][ijk](a, a) - F_tno_spin_[t][ijk](b, b) -
                                             F_tno_spin_[u][ijk](c, c);
                            Q43(a, b, c) = std::abs(D) > 1.e-14 ? Q43(a, b, c) / D : 0.0;
                        }
            }
            ROTriplesSpace(ts, ntno, nsomo).transform<false>(R_iajbkc[ts][ijk], R3_packed_[ts][ijk]);
            R_iajbkc[ts][ijk] = Tensor<double, 3>();
        }

        if (disk_ints_ro_) {
            q_ov_ro_[ijk] = Tensor<double, 3>(q_ov_ro_[ijk].name(), 0, 0, 0);
            q_vv_ro_[ijk] = Tensor<double, 3>(q_vv_ro_[ijk].name(), 0, 0, 0);
        }
        } catch (const std::exception& e) {
            r3_error.record("CCSDTQ T4 to R3", e);
        } catch (...) {
            r3_error.record_unknown("CCSDTQ T4 to R3");
        }
    }
    } // end omp parallel
    r3_error.rethrow_if_failed();
    report_ccsdtq_phase("T4 -> R3", phase_start, options_.get_int("PRINT"));
}

void RO_DLPNOCCSDTQ::ro_compute_quadruples_residual(const std::array<Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                                    std::vector<Tensor<double, 1>>& R_sq) {
    const int naocc = nalpha_ - nfrzc();
    const int nbocc = nbeta_ - nfrzc();
    const int nsomo = naocc - nbocc;
    const int n_pairs = static_cast<int>(ij_to_i_j_.size());
    const int n_domains = static_cast<int>(ijkl_to_i_j_k_l_ro_.size());
    const std::array<int, 2> nocc_spin = {naocc, nbocc};
    const std::array<const Tensor<double, 2>*, 2> F_lmo_spin = {&F_lmo_a_, &F_lmo_b_};

    if (n_domains == 0) return;

    prime_tensor_liveness_tokens(T4_packed_);
    for (int ts = 0; ts < 4; ++ts) prime_tensor_liveness_tokens(T3_packed_[ts]);
    prime_tensor_liveness_tokens(q_ov_qno_ro_);
    prime_tensor_liveness_tokens(q_vv_qno_ro_);

    // Precompute pair-domain delta_L and delta_M across all spin cases (Jiang 2026 Eqs. (98)--(102)).
    auto phase_start = std::chrono::steady_clock::now();
    RODeltaLM delta_lm = ro_compute_delta_L_M();
    report_ccsdtq_phase("Delta L / Delta M", phase_start, options_.get_int("PRINT"));
    for (int s = 0; s < 2; ++s) {
        prime_tensor_liveness_tokens(delta_lm.dL_s_sss_ss[s]);
        prime_tensor_liveness_tokens(delta_lm.dL_sb_ssb_ss[s]);
        prime_tensor_liveness_tokens(delta_lm.dL_s_ssb_os[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_s_ss_sss[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_sb_ss_ssb[s]);
        prime_tensor_liveness_tokens(delta_lm.dM_s_os_ssb[s]);
    }

    // Deferred kl-batched XPNO hole-hole ladder tasks (Eqs. (83)--(85)):
    // Keep the signed coefficients until each canon_kl streams its sources into target tiles.
    struct ROXpnoTask {
        int target_sq;
        std::vector<std::pair<int, double>> terms;
    };
    std::vector<std::vector<ROXpnoTask>> xpno_tasks(n_pairs);
    std::vector<std::mutex> xpno_task_locks(n_pairs);

    // Reusable per-thread symbolic ComputeGraph for RO-DLPNO-CCSDTQ Step 1 T1-dressing and spin Fock build.
    struct RoQuadT1DressGraph {
        cg::Graph graph{"ro_ccsdtq_t1_dress_tpl"};
        Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
        Tensor<double, 3> q_vv{"q_vv", 1, 1, 1};
        std::array<Tensor<double, 2>, 4> q_io_raw;
        std::array<Tensor<double, 2>, 2> T_m;
        std::array<std::array<Tensor<double, 1>, 4>, 2> T_o;
        std::array<Tensor<double, 3>, 2> q_vv_t1;
        std::array<std::array<Tensor<double, 2>, 4>, 2> q_io_t1;
        std::array<std::array<Tensor<double, 2>, 4>, 2> q_iv_t1;
        std::array<Tensor<double, 2>, 2> F_me;
        std::array<std::array<Tensor<double, 1>, 4>, 2> F_mi;
        std::array<Tensor<double, 2>, 2> F_ae;

        RoQuadT1DressGraph() {
            for (int a = 0; a < 4; ++a) {
                q_io_raw[a] = Tensor<double, 2>("q_io_raw_" + std::to_string(a), 1, 1);
            }
            for (int s = 0; s < 2; ++s) {
                const std::string ss = std::to_string(s);
                T_m[s] = Tensor<double, 2>("T_m_" + ss, 1, 1);
                q_vv_t1[s] = Tensor<double, 3>("q_vv_t1_" + ss, 1, 1, 1);
                F_me[s] = Tensor<double, 2>("F_me_" + ss, 1, 1);
                F_ae[s] = Tensor<double, 2>("F_ae_" + ss, 1, 1);
                for (int a = 0; a < 4; ++a) {
                    const std::string tag = ss + "_" + std::to_string(a);
                    T_o[s][a] = Tensor<double, 1>("T_o_" + tag, 1);
                    q_io_t1[s][a] = Tensor<double, 2>("q_io_t1_" + tag, 1, 1);
                    q_iv_t1[s][a] = Tensor<double, 2>("q_iv_t1_" + tag, 1, 1);
                    F_mi[s][a] = Tensor<double, 1>("F_mi_" + tag, 1);
                }
            }
            auto& gamma_Q = graph.scratch<double, 1>("ro_gamma_Q", 1);
            auto& F_K_om = graph.scratch<double, 3>("ro_F_K_om", 1, 1, 1);
            auto& F_K_vm = graph.scratch<double, 3>("ro_F_K_vm", 1, 1, 1);
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_m[0]);
                cg::einsum("Q <- Qme ; me", 1.0, &gamma_Q, 1.0, q_ov, T_m[1]);
                for (int s = 0; s < 2; ++s) {
                    for (int a = 0; a < 4; ++a) {
                        cg::einsum("Qm <- Qme ; e", 1.0, &q_io_t1[s][a], 1.0, q_ov, T_o[s][a]);
                    }
                    cg::einsum("Qab <- Qmb ; ma", 1.0, &q_vv_t1[s], -1.0, q_ov, T_m[s]);
                    for (int a = 0; a < 4; ++a) {
                        cg::einsum("Qa <- Qae ; e", 1.0, &q_iv_t1[s][a], 1.0, q_vv_t1[s], T_o[s][a]);
                        cg::einsum("Qa <- Qm ; ma", 1.0, &q_iv_t1[s][a], -1.0, q_io_raw[a], T_m[s]);
                    }
                    cg::einsum("Qmn <- Qme ; ne", 0.0, &F_K_om, 1.0, q_ov, T_m[s]);
                    cg::einsum("me <- Qme ; Q", 1.0, &F_me[s], 1.0, q_ov, gamma_Q);
                    cg::einsum("me <- Qmn ; Qne", 1.0, &F_me[s], -1.0, F_K_om, q_ov);
                    for (int a = 0; a < 4; ++a) {
                        cg::einsum("m <- Qm ; Q", 1.0, &F_mi[s][a], 1.0, q_io_raw[a], gamma_Q);
                        cg::einsum("m <- Qmn ; Qn", 1.0, &F_mi[s][a], -1.0, F_K_om, q_io_raw[a]);
                        cg::einsum("m <- me ; e", 1.0, &F_mi[s][a], 1.0, F_me[s], T_o[s][a]);
                    }
                    cg::einsum("Qam <- Qae ; me", 0.0, &F_K_vm, 1.0, q_vv, T_m[s]);
                    cg::einsum("ae <- Qae ; Q", 1.0, &F_ae[s], 1.0, q_vv, gamma_Q);
                    cg::einsum("ae <- Qam ; Qme", 1.0, &F_ae[s], -1.0, F_K_vm, q_ov);
                    cg::einsum("ae <- ma ; me", 1.0, &F_ae[s], -1.0, T_m[s], F_me[s]);
                }
            }
            graph.annotate_dims(q_ov, {"naux", "nlmo", "nqno"});
            graph.annotate_dims(q_vv, {"naux", "nqno", "nqno"});
            for (int a = 0; a < 4; ++a) graph.annotate_dims(q_io_raw[a], {"naux", "nlmo"});
            for (int s = 0; s < 2; ++s) {
                graph.annotate_dims(T_m[s], {"nlmo", "nqno"});
                graph.annotate_dims(q_vv_t1[s], {"naux", "nqno", "nqno"});
                graph.annotate_dims(F_me[s], {"nlmo", "nqno"});
                graph.annotate_dims(F_ae[s], {"nqno", "nqno"});
                for (int a = 0; a < 4; ++a) {
                    graph.annotate_dims(T_o[s][a], {"nqno"});
                    graph.annotate_dims(q_io_t1[s][a], {"naux", "nlmo"});
                    graph.annotate_dims(q_iv_t1[s][a], {"naux", "nqno"});
                    graph.annotate_dims(F_mi[s][a], {"nlmo"});
                }
            }
            graph.apply<cg::passes::ScaleAbsorption>();
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>();
        }
    };

    // Reusable per-thread symbolic ComputeGraph for RO-DLPNO-CCSDTQ Step 3 T1-dressed 4-index DF integrals
    // (same_spin == true avoids aliasing q_ov_s[s] / q_io_t1[s] across two distinct graph slots).
    struct RoQuadFourIdxGraph {
        bool same_spin_ = false;
        cg::Graph graph;
        Tensor<double, 3> q_ov1{"q_ov1", 1, 1, 1};
        Tensor<double, 3> q_ov2{"q_ov2", 1, 1, 1};
        Tensor<double, 3> q_vv2{"q_vv2", 1, 1, 1};
        std::array<Tensor<double, 2>, 4> q_io1, q_io2, q_iv2;
        Tensor<double, 4> g_ovov{"g_ovov", 1, 1, 1, 1};
        Tensor<double, 4> g_ovvv{"g_ovvv", 1, 1, 1, 1};
        std::array<Tensor<double, 3>, 4> g_ooov, g_ovoo, g_ovvo, g_oovv;

        explicit RoQuadFourIdxGraph(bool same_spin)
            : same_spin_(same_spin), graph(same_spin ? "ro_ccsdtq_4idx_same_tpl" : "ro_ccsdtq_4idx_os_tpl") {
            for (int pa = 0; pa < 4; ++pa) {
                const std::string p = std::to_string(pa);
                q_io1[pa] = Tensor<double, 2>("q_io1_" + p, 1, 1);
                q_io2[pa] = Tensor<double, 2>("q_io2_" + p, 1, 1);
                q_iv2[pa] = Tensor<double, 2>("q_iv2_" + p, 1, 1);
                g_ooov[pa] = Tensor<double, 3>("g_ooov_" + p, 1, 1, 1);
                g_ovoo[pa] = Tensor<double, 3>("g_ovoo_" + p, 1, 1, 1);
                g_ovvo[pa] = Tensor<double, 3>("g_ovvo_" + p, 1, 1, 1);
                g_oovv[pa] = Tensor<double, 3>("g_oovv_" + p, 1, 1, 1);
            }
            auto& q_ov_rhs = same_spin_ ? q_ov1 : q_ov2;
            {
                cg::CaptureGuard const guard(graph);
                cg::einsum("menf <- Qme ; Qnf", 0.0, &g_ovov, 1.0, q_ov1, q_ov_rhs);
                cg::einsum("mfae <- Qmf ; Qae", 0.0, &g_ovvv, 1.0, q_ov1, q_vv2);
                for (int pa = 0; pa < 4; ++pa) {
                    auto& q_io_rhs = same_spin_ ? q_io1[pa] : q_io2[pa];
                    cg::einsum("mne <- Qm ; Qne", 0.0, &g_ooov[pa], 1.0, q_io1[pa], q_ov_rhs);
                    cg::einsum("men <- Qme ; Qn", 0.0, &g_ovoo[pa], 1.0, q_ov1, q_io_rhs);
                    cg::einsum("mea <- Qme ; Qa", 0.0, &g_ovvo[pa], 1.0, q_ov1, q_iv2[pa]);
                    cg::einsum("mae <- Qm ; Qae", 0.0, &g_oovv[pa], 1.0, q_io1[pa], q_vv2);
                }
            }
            graph.annotate_dims(q_ov1, {"naux", "nlmo", "nqno"});
            if (!same_spin_) graph.annotate_dims(q_ov2, {"naux", "nlmo", "nqno"});
            graph.annotate_dims(q_vv2, {"naux", "nqno", "nqno"});
            graph.annotate_dims(g_ovov, {"nlmo", "nqno", "nlmo", "nqno"});
            graph.annotate_dims(g_ovvv, {"nlmo", "nqno", "nqno", "nqno"});
            for (int pa = 0; pa < 4; ++pa) {
                graph.annotate_dims(q_io1[pa], {"naux", "nlmo"});
                if (!same_spin_) graph.annotate_dims(q_io2[pa], {"naux", "nlmo"});
                graph.annotate_dims(q_iv2[pa], {"naux", "nqno"});
                graph.annotate_dims(g_ooov[pa], {"nlmo", "nlmo", "nqno"});
                graph.annotate_dims(g_ovoo[pa], {"nlmo", "nqno", "nlmo"});
                graph.annotate_dims(g_ovvo[pa], {"nlmo", "nqno", "nqno"});
                graph.annotate_dims(g_oovv[pa], {"nlmo", "nqno", "nqno"});
            }
            graph.apply<cg::passes::PermuteFusion>();
            graph.apply<cg::passes::Materialization>();
            graph.apply<cg::passes::FreeInsertion>();
        }
    };

    OmpFirstError r4_error;
#pragma omp parallel num_threads(r4_threads_ro_)
    {
        std::optional<RoQuadT1DressGraph> t1_dress;
        std::optional<RoQuadFourIdxGraph> four_idx_same, four_idx_os;
        std::optional<RoQuadAT3Graph> A_t3;
        std::optional<DlpnoQuadProj4Graph> qno_projection;
        try {
            t1_dress.emplace();
            four_idx_same.emplace(true);
            four_idx_os.emplace(false);
            A_t3.emplace();
        } catch (const std::exception& e) {
            r4_error.record("RO-CCSDTQ graph setup", e);
        } catch (...) {
            r4_error.record_unknown("RO-CCSDTQ graph setup");
        }
#pragma omp barrier
#pragma omp for schedule(dynamic, 1)
    for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
        if (r4_error.has_error()) continue;
        const int q_dom = sorted_quadruplets_ro_[dom_sorted];
        try {
        auto& t1_dress_tpl = *t1_dress;
        const auto [p0, p1, p2, p3] = ijkl_to_i_j_k_l_ro_[q_dom];
        const std::array<int, 4> dom_occ = {p0, p1, p2, p3};
        const auto& lmos_dom = lmoquadruplet_to_lmos_ro_[q_dom];
        const auto& paos_dom = lmoquadruplet_to_paos_ro_[q_dom];
        const int nlmo = static_cast<int>(lmos_dom.size());
        const int naux = static_cast<int>(q_io_qno_ro_[q_dom][0].dim(0));
        const int nqno = n_qno_ro_[q_dom];
        const int nqno_ext = nqno - nsomo;

        // Load (Q_{q_dom} | m_{q_dom} a_{q_dom}) and (Q_{q_dom} | a_{q_dom} b_{q_dom}).
        // Keep disk buffers local to the worker, including on a failed read or replay.
        Tensor<double, 3> q_ov_disk, q_vv_disk;
        if (disk_qno_integrals_ro_) {
            qno_ints_etn_ro_.read("qov_" + std::to_string(q_dom), q_ov_disk);
            qno_ints_etn_ro_.read("qvv_" + std::to_string(q_dom), q_vv_disk);
        }
        const auto& q_ov = disk_qno_integrals_ro_ ? q_ov_disk : q_ov_qno_ro_[q_dom];
        const auto& q_vv = disk_qno_integrals_ro_ ? q_vv_disk : q_vv_qno_ro_[q_dom];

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
            t1_dress_tpl.graph.clear_bindings();
            t1_dress_tpl.graph.bind_begin();
            t1_dress_tpl.graph.bind_add("q_ov", q_ov);
            t1_dress_tpl.graph.bind_add("q_vv", q_vv);
            for (int a = 0; a < 4; ++a) {
                t1_dress_tpl.graph.bind_add("q_io_raw_" + std::to_string(a), q_io_qno_ro_[q_dom][a]);
            }
            for (int s = 0; s < 2; ++s) {
                const std::string ss = std::to_string(s);
                t1_dress_tpl.graph.bind_add("T_m_" + ss, T_m_qno_spin_[s][q_dom]);
                t1_dress_tpl.graph.bind_add("q_vv_t1_" + ss, q_vv_t1[s]);
                t1_dress_tpl.graph.bind_add("F_me_" + ss, F_me[s]);
                t1_dress_tpl.graph.bind_add("F_ae_" + ss, F_ae[s]);
                for (int a = 0; a < 4; ++a) {
                    const std::string tag = ss + "_" + std::to_string(a);
                    t1_dress_tpl.graph.bind_add("T_o_" + tag, T_o_spin[s][a]);
                    t1_dress_tpl.graph.bind_add("q_io_t1_" + tag, q_io_t1[s][a]);
                    t1_dress_tpl.graph.bind_add("q_iv_t1_" + tag, q_iv_t1[s][a]);
                    t1_dress_tpl.graph.bind_add("F_mi_" + tag, F_mi[s][a]);
                }
            }
            t1_dress_tpl.graph.bind_commit();
            t1_dress_tpl.graph.execute();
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

        const size_t vv_bytes = static_cast<size_t>(nqno) * nqno * sizeof(double);
        // Project T_mn once per unique (m, n): use antisymmetry for same-spin AA/BB (m < n) and
        // transpose T_mn[0][1] -> T_mn[1][0], then extract T_ij, T_mi, T_im directly from T_mn.
        for (int s = 0; s < 2; ++s) {
            T_mn_spin[s][s] = Tensor<double, 4>("RO T_mn", nlmo, nlmo, nqno, nqno);
            T_mn_spin[s][s].zero();
            for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                for (int n_loc = m_loc + 1; n_loc < nlmo; ++n_loc) {
                    auto M = project_t2_block(s, s, lmos_dom[m_loc], lmos_dom[n_loc]);
                    ::memcpy(&T_mn_spin[s][s](m_loc, n_loc, 0, 0), M.data(), vv_bytes);
                    double* dst_nm = &T_mn_spin[s][s](n_loc, m_loc, 0, 0);
                    const double* src_mn = M.data();
                    for (size_t idx = 0; idx < static_cast<size_t>(nqno) * nqno; ++idx) dst_nm[idx] = -src_mn[idx];
                }
            }
        }
        T_mn_spin[0][1] = Tensor<double, 4>("RO T_mn", nlmo, nlmo, nqno, nqno);
        T_mn_spin[1][0] = Tensor<double, 4>("RO T_mn", nlmo, nlmo, nqno, nqno);
        for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
            for (int n_loc = 0; n_loc < nlmo; ++n_loc) {
                auto M = project_t2_block(0, 1, lmos_dom[m_loc], lmos_dom[n_loc]);
                ::memcpy(&T_mn_spin[0][1](m_loc, n_loc, 0, 0), M.data(), vv_bytes);
                auto dst_ba = T_mn_spin[1][0](n_loc, m_loc, All, All);
                cg::permute("ba <- ab", 0.0, &dst_ba, 1.0, M);
            }
        }
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                for (int a = 0; a < 4; ++a) {
                    const int pa = dom_lmo_pos[a];
                    for (int b = 0; b < 4; ++b) {
                        T_ij_spin[s1][s2][a * 4 + b] = Tensor<double, 2>("RO T2_qno", nqno, nqno);
                        ::memcpy(T_ij_spin[s1][s2][a * 4 + b].data(),
                                 &T_mn_spin[s1][s2](pa, dom_lmo_pos[b], 0, 0), vv_bytes);
                    }
                    T_mi_spin[s1][s2][a] = Tensor<double, 3>("RO T_mi", nlmo, nqno, nqno);
                    T_im_spin[s1][s2][a] = Tensor<double, 3>("RO T_im", nlmo, nqno, nqno);
                    for (int m_loc = 0; m_loc < nlmo; ++m_loc) {
                        ::memcpy(&T_mi_spin[s1][s2][a](m_loc, 0, 0), &T_mn_spin[s1][s2](m_loc, pa, 0, 0), vv_bytes);
                        ::memcpy(&T_im_spin[s1][s2][a](m_loc, 0, 0), &T_mn_spin[s1][s2](pa, m_loc, 0, 0), vv_bytes);
                    }
                }
            }
        }

        // Cached QNO <- TNO overlaps and canonical 3D T3 projections (reused across all permutations of each triplet)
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

        std::array<std::unordered_map<int, Tensor<double, 3>>, 4> T_tno_canon_cache;
        auto get_canon_t3 = [&](TripleSpinCase spin, int ijk) -> const Tensor<double, 3>& {
            const int ts = static_cast<int>(spin);
            auto it = T_tno_canon_cache[ts].find(ijk);
            if (it != T_tno_canon_cache[ts].end()) return it->second;
            // Each canonical cube is copied or permuted before the next lookup.
            // Bound the cache by one (m,n) plane per spin when many triplets survive.
            if (T_tno_canon_cache[ts].size() >= static_cast<size_t>(nlmo) * nlmo) T_tno_canon_cache[ts].clear();
            auto proj = DLPNOCCSD::matmul_3d_einsums(ro_triples_block(ts, ijk), get_S_tno(ijk), n_tno_ro_[ijk], nqno);
            if (nsomo > 0) {
                const auto sp = get_spin_triple(spin);
                for (int a = 0; a < nqno; ++a) {
                    const bool za = (sp[0] == SpinCase::Alpha && a >= nqno_ext);
                    for (int b = 0; b < nqno; ++b) {
                        const bool zab = za || (sp[1] == SpinCase::Alpha && b >= nqno_ext);
                        if (zab) {
                            std::memset(&proj(a, b, 0), 0, nqno * sizeof(double));
                        } else if (sp[2] == SpinCase::Alpha) {
                            std::memset(&proj(a, b, nqno_ext), 0, nsomo * sizeof(double));
                        }
                    }
                }
            }
            return T_tno_canon_cache[ts].emplace(ijk, std::move(proj)).first->second;
        };

        auto project_t3_cube = [&](TripleSpinCase spin, int o1, int o2, int o3) -> Tensor<double, 3> {
            Tensor<double, 3> out("RO T3_qno", nqno, nqno, nqno);
            out.zero();
            const int ts = static_cast<int>(spin);
            const int ijk = domain_index(i_j_k_to_ijk_spin_[ts], triplet_key(o1, o2, o3, naocc));
            if (ijk == -1 || !active_ijk_spin_[ts][ijk]) return out;
            const auto& canon = get_canon_t3(spin, ijk);
            const char* order = (spin == TripleSpinCase::AAA || spin == TripleSpinCase::BBB)
                                    ? DLPNOCCSDT::triples_perm_order(o1, o2, o3)
                                    : ((o1 > o2) ? "bac" : "abc");
            if (order[0] == 'a' && order[1] == 'b' && order[2] == 'c') {
                std::memcpy(out.data(), canon.data(), static_cast<size_t>(nqno) * nqno * nqno * sizeof(double));
            } else {
                cg::permute(cg::PermuteFormatString(std::string("abc <- ") + order), 0.0, &out, 1.0, canon);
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

        // T3_mn_last(m,n,a,b,c) = T3(m,n,p_a), T3_mn_mid(m,n,a,b,c) = T3(m,p_a,n).
        // A and K gather the same canonical TNO -> QNO cubes in panels of the first index.
        const int panel_rows = static_cast<int>(ro_t3_panel_rows(nlmo, nqno));
        auto t3_mn_panel = [&](TripleSpinCase spin, int pa, bool middle, int begin, int count) {
            Tensor<double, 5> T_mn("RO T3_mn", count, nlmo, nqno, nqno, nqno);
            for (int m = 0; m < count; ++m) {
                for (int n = 0; n < nlmo; ++n) {
                    const int i = lmos_dom[begin + m], j = lmos_dom[n], p = dom_occ[pa];
                    const auto cube = project_t3_cube(spin, i, middle ? p : j, middle ? j : p);
                    std::memcpy(&T_mn(m, n, 0, 0, 0), cube.data(), cube.size() * sizeof(double));
                }
            }
            return T_mn;
        };

        // K*T3 contributes either to tmp4 before the virtual permutation or directly to R.
        // For nmcdb and nmabd the T3 panel is over n, the SECOND occupied axis of K.
        auto contract_K_T3 = [&](const char* equation, const Tensor<double, 3>& K, TripleSpinCase spin, int pa,
                                 bool middle, bool nm, Tensor<double, 4>& out, double alpha = 1.0, double beta = 0.0) {
            for (int begin = 0; begin < nlmo; begin += panel_rows) {
                const int count = std::min(panel_rows, nlmo - begin);
                const auto T_mn = t3_mn_panel(spin, pa, middle, begin, count);
                const einsums::Range panel{begin, begin + count};
                const auto K_mn = nm ? K(All, panel, All) : K(panel, All, All);
                cg::einsum(cg::EinsumFormatString(equation), begin ? 1.0 : beta, &out, alpha, K_mn, T_mn);
            }
        };

        // => STEP 3 & STEP 4: Canonical T1-dressed 4-index integrals and spin-integrated
        //    intermediates F_ae_t, F_mi_t, E, F, G, H, A, B per shared spatial domain <= //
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

        const size_t nqno_sz = static_cast<size_t>(nqno);
        const size_t ov_sz = static_cast<size_t>(nlmo) * nqno_sz;
        const size_t vv_sz = nqno_sz * nqno_sz;
        const size_t oo_sz = static_cast<size_t>(nlmo) * static_cast<size_t>(nlmo);

        // Step 3: Canonical T1-dressed 4-index integrals via symbolic ComputeGraphs (mirroring QuadResidualPrepGraph)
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
                const bool same = (s1 == s2);
                auto& tpl = same ? *four_idx_same : *four_idx_os;
                tpl.graph.clear_bindings();
                tpl.graph.bind_begin();
                tpl.graph.bind_add("q_ov1", q_ov_s[s1]);
                if (!same) tpl.graph.bind_add("q_ov2", q_ov_s[s2]);
                tpl.graph.bind_add("q_vv2", q_vv_t1[s2]);
                tpl.graph.bind_add("g_ovov", g_ovov[s1][s2]);
                tpl.graph.bind_add("g_ovvv", g_ovvv[s1][s2]);
                for (int pa = 0; pa < 4; ++pa) {
                    const std::string p = std::to_string(pa);
                    tpl.graph.bind_add("q_io1_" + p, q_io_t1[s1][pa]);
                    if (!same) tpl.graph.bind_add("q_io2_" + p, q_io_t1[s2][pa]);
                    tpl.graph.bind_add("q_iv2_" + p, q_iv_t1[s2][pa]);
                    tpl.graph.bind_add("g_ooov_" + p, g_ooov[s1][s2][pa]);
                    tpl.graph.bind_add("g_ovoo_" + p, g_ovoo[s1][s2][pa]);
                    tpl.graph.bind_add("g_ovvo_" + p, g_ovvo[s1][s2][pa]);
                    tpl.graph.bind_add("g_oovv_" + p, g_oovv[s1][s2][pa]);
                }
                tpl.graph.bind_commit();
                tpl.graph.execute();
            }
            g_ovov_asym[s1] = Tensor<double, 4>("RO g_ovov_asym", nlmo, nqno, nlmo, nqno);
            std::memcpy(g_ovov_asym[s1].data(), g_ovov[s1][s1].data(), ov_sz * ov_sz * sizeof(double));
            cg::permute("menf <- mfne", 1.0, &g_ovov_asym[s1], -1.0, g_ovov[s1][s1]);

            // <m_s a_s || e_s f_s>_t1 = (me|af) - (mf|ae) stored as (m, a, e, f)
            g_maef_ss[s1] = Tensor<double, 4>("RO g_maef_ss", nlmo, nqno, nqno, nqno);
            cg::permute("maef <- meaf", 0.0, &g_maef_ss[s1],  1.0, g_ovvv[s1][s1]);
            cg::permute("maef <- mfae", 1.0, &g_maef_ss[s1], -1.0, g_ovvv[s1][s1]);

            // <a_s m_s || e_s f_s>_t1 = -<m_s a_s || e_s f_s>_t1 stored as (a, m, e, f)
            g_amef_ss[s1] = Tensor<double, 4>("RO g_amef_ss", nqno, nlmo, nqno, nqno);
            cg::permute("amef <- maef", 0.0, &g_amef_ss[s1], -1.0, g_maef_ss[s1]);

            for (int pa = 0; pa < 4; ++pa) {
                // <m_s n_s || p_a e_s>_t1 = (m p_a | n e) - (m e | n p_a) stored as (m, n, e)
                g_mnie_ss[s1][pa] = Tensor<double, 3>("RO g_mnie_ss", nlmo, nlmo, nqno);
                std::memcpy(g_mnie_ss[s1][pa].data(), g_ooov[s1][s1][pa].data(), oo_sz * nqno_sz * sizeof(double));
                cg::permute("mne <- men", 1.0, &g_mnie_ss[s1][pa], -1.0, g_ovoo[s1][s1][pa]);
            }
        }

        // Step 4: Spin-integrated intermediates F_ae_t, F_mi_t, E, F, G, H, A, B
        Tensor<double, 3> tmp_A("RO tmp_A", nqno, nqno, nqno);

        for (int s = 0; s < 2; ++s) {
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;

            // F_ae_tilde[s](a, e) (analogue of Eq. (39))
            F_ae_t[s] = F_ae[s];
            cg::einsum("ae <- menf ; mnaf", 1.0, &F_ae_t[s], -1.0, g_ovov[s][s], T_mn_spin[s][s]);
            cg::einsum("ae <- menf ; mnaf", 1.0, &F_ae_t[s], -1.0, g_ovov[s][sb], T_mn_spin[s][sb]);

            // F_mi_tilde[s][pa](m) (analogue of Eq. (40))
            for (int pa = 0; pa < 4; ++pa) {
                F_mi_t[s][pa] = F_mi[s][pa];
                cg::einsum("m <- menf ; nef", 1.0, &F_mi_t[s][pa], 1.0, g_ovov[s][s], T_im_spin[s][s][pa]);
                cg::einsum("m <- menf ; nef", 1.0, &F_mi_t[s][pa], 1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);
            }

            // E_ss[s][pa](m,a,e), E_os[s][pa](m,a,e), F_os[s][pa](m,a,e) (analogues of Eqs. (41)--(42))
            for (int pa = 0; pa < 4; ++pa) {
                E_ss[s][pa] = Tensor<double, 3>("RO E_ss", nlmo, nqno, nqno);
                cg::permute("mae <- mea", 0.0, &E_ss[s][pa],  1.0, g_ovvo[s][s][pa]);
                cg::axpy(-1.0, g_oovv[s][s][pa], &E_ss[s][pa]);
                cg::einsum("mae <- menf ; naf", 1.0, &E_ss[s][pa], 1.0, g_ovov_asym[s], T_im_spin[s][s][pa]);
                cg::einsum("mae <- menf ; naf", 1.0, &E_ss[s][pa], 1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);

                E_os[s][pa] = Tensor<double, 3>("RO E_os", nlmo, nqno, nqno);
                cg::permute("mae <- mea", 0.0, &E_os[s][pa], 1.0, g_ovvo[s][sb][pa]);
                cg::einsum("mae <- menf ; nfa", 1.0, &E_os[s][pa], 1.0, g_ovov_asym[s], T_mi_spin[s][sb][pa]);
                cg::einsum("mae <- menf ; naf", 1.0, &E_os[s][pa], 1.0, g_ovov[s][sb], T_im_spin[sb][sb][pa]);

                F_os[s][pa] = Tensor<double, 3>(g_oovv[s][sb][pa]);
                cg::einsum("mae <- mfne ; nfa", 1.0, &F_os[s][pa], -1.0, g_ovov[s][sb], T_im_spin[s][sb][pa]);
            }

            // G_ss[s][pa,pb](m,n) and G_os[s][pa,pb](m,n) (analogue of Eq. (43))
            for (int pa = 0; pa < 4; ++pa) {
                for (int pb = 0; pb < 4; ++pb) {
                    G_ss[s][pa * 4 + pb] = Tensor<double, 2>("RO G_ss", nlmo, nlmo);
                    auto& Gs = G_ss[s][pa * 4 + pb];
                    cg::gemm<true, false>( 1.0, q_io_t1[s][pa], q_io_t1[s][pb], 0.0, &Gs);
                    cg::gemm<true, false>(-1.0, q_io_t1[s][pb], q_io_t1[s][pa], 1.0, &Gs);
                    cg::einsum("mn <- menf ; ef", 1.0, &Gs, 1.0, g_ovov[s][s], T_ij_spin[s][s][pa * 4 + pb]);

                    G_os[s][pa * 4 + pb] = Tensor<double, 2>("RO G_os", nlmo, nlmo);
                    auto& Go = G_os[s][pa * 4 + pb];
                    cg::gemm<true, false>(1.0, q_io_t1[s][pa], q_io_t1[sb][pb], 0.0, &Go);
                    cg::einsum("mn <- menf ; ef", 1.0, &Go, 1.0, g_ovov[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
                }
            }

            // H_ss[s](a,b,e,f) and H_os[s](a,b,e,f) (analogue of Eq. (44)):
            H_ss[s] = Tensor<double, 4>("RO H_ss", nqno, nqno, nqno, nqno);
            H_os[s] = Tensor<double, 4>("RO H_os", nqno, nqno, nqno, nqno);
            // H_ss[s]: (ae|bf) - (af|be) + sum_{mn} g(m,e,n,f) T_mn(m,n,a,b)
            cg::einsum("abef <- Qae ; Qbf", 0.0, &H_ss[s],  1.0, q_vv_t1[s], q_vv_t1[s]);
            cg::einsum("abef <- Qaf ; Qbe", 1.0, &H_ss[s], -1.0, q_vv_t1[s], q_vv_t1[s]);
            cg::einsum("abef <- mnab ; menf", 1.0, &H_ss[s], 1.0, T_mn_spin[s][s], g_ovov[s][s]);
            // H_os[s]: (ae|bf)^{s,sb} + sum_{mn} g^{s,sb}(m,e,n,f) T_mn^{s,sb}(m,n,a,b)
            cg::einsum("abef <- Qae ; Qbf", 0.0, &H_os[s],  1.0, q_vv_t1[s], q_vv_t1[sb]);
            cg::einsum("abef <- mnab ; menf", 1.0, &H_os[s], 1.0, T_mn_spin[s][sb], g_ovov[s][sb]);

            // A_ss[s][pa](a,b,e) and A_os[s][pa](a,b,e) (analogue of Eq. (37))
            for (int pa = 0; pa < 4; ++pa) {
                A_ss[s][pa] = Tensor<double, 3>("RO A_ss", nqno, nqno, nqno);
                cg::einsum("abe <- Qa ; Qbe", 0.0, &A_ss[s][pa],  1.0, q_iv_t1[s][pa], q_vv_t1[s]);
                cg::einsum("abe <- Qae ; Qb", 1.0, &A_ss[s][pa], -1.0, q_vv_t1[s], q_iv_t1[s][pa]);
                cg::einsum("abe <- me ; mab", 1.0, &A_ss[s][pa], 1.0, F_me[s], T_mi_spin[s][s][pa]);
                cg::einsum("abe <- mne ; mnab", 1.0, &A_ss[s][pa], 1.0, g_ooov[s][s][pa], T_mn_spin[s][s]);
                cg::einsum("abe <- amef ; mfb", 0.0, &tmp_A,  1.0, g_amef_ss[s], T_im_spin[s][s][pa]);
                cg::einsum("abe <- mfae ; mbf", 1.0, &tmp_A, -1.0, g_ovvv[sb][s], T_im_spin[s][sb][pa]);
                cg::axpy(1.0, tmp_A, &A_ss[s][pa]);
                cg::permute("abe <- bae", 1.0, &A_ss[s][pa], -1.0, tmp_A);

                A_os[s][pa] = Tensor<double, 3>("RO A_os", nqno, nqno, nqno);
                cg::einsum("abe <- Qa ; Qbe", 0.0, &A_os[s][pa], 1.0, q_iv_t1[s][pa], q_vv_t1[sb]);
                cg::einsum("abe <- me ; mab", 1.0, &A_os[s][pa], -1.0, F_me[sb], T_im_spin[s][sb][pa]);
                cg::einsum("abe <- mne ; mnab", 1.0, &A_os[s][pa], 1.0, g_ooov[s][sb][pa], T_mn_spin[s][sb]);
                cg::einsum("abe <- meaf ; mfb", 1.0, &A_os[s][pa], -1.0, g_ovvv[sb][s], T_im_spin[s][sb][pa]);
                cg::einsum("abe <- bmef ; maf", 1.0, &A_os[s][pa],  1.0, g_amef_ss[sb], T_im_spin[s][sb][pa]);
                cg::einsum("abe <- mfbe ; mfa", 1.0, &A_os[s][pa], -1.0, g_ovvv[s][sb], T_im_spin[s][s][pa]);

                // Eq. (37), T3 terms. The mixed-spin middle panel supplies both A_ss and A_os.
                for (int begin = 0; begin < nlmo; begin += panel_rows) {
                    const int count = std::min(panel_rows, nlmo - begin);
                    const einsums::Range panel{begin, begin + count};
                    const auto T_sss = t3_mn_panel(spin_sss, pa, false, begin, count);
                    const auto T_ssb = t3_mn_panel(spin_ssb, pa, true, begin, count);
                    const auto T_bbs = t3_mn_panel(spin_sbsbs, pa, false, begin, count);
                    const auto g_ss = g_ovov[s][s](panel, All, All, All);
                    const auto g_sb = g_ovov[s][sb](panel, All, All, All);
                    const auto g_bb = g_ovov[sb][sb](panel, All, All, All);
                    // Pack only the non-contiguous n slice for the transposed occupied order.
                    Tensor<double, 4> g_bs("RO (me|nf)", nlmo, nqno, count, nqno);
                    for (int m = 0; m < nlmo; ++m)
                        for (int e = 0; e < nqno; ++e)
                            std::memcpy(&g_bs(m, e, 0, 0), &g_ovov[sb][s](m, e, begin, 0),
                                        static_cast<size_t>(count) * nqno * sizeof(double));
                    A_t3->execute_bound("g_ss", g_ss, "g_sb", g_sb, "g_bb", g_bb, "g_bs", g_bs,
                                        "T_sss", T_sss, "T_ssb", T_ssb, "T_bbs", T_bbs,
                                        "A_ss", A_ss[s][pa], "A_os", A_os[s][pa]);
                }
            }

            // B_ss[s][pa,pb](a,m) and B_os[s][pa,pb](a,m) (analogue of Eq. (38))
            for (int pa = 0; pa < 4; ++pa) {
                for (int pb = 0; pb < 4; ++pb) {
                    B_ss[s][pa * 4 + pb] = Tensor<double, 2>("RO B_ss", nqno, nlmo);
                    auto& Bs = B_ss[s][pa * 4 + pb];
                    cg::gemm<true, false>( 1.0, q_iv_t1[s][pa], q_io_t1[s][pb], 0.0, &Bs);
                    cg::gemm<true, false>(-1.0, q_iv_t1[s][pb], q_io_t1[s][pa], 1.0, &Bs);
                    cg::gemm<false, true>(1.0, T_ij_spin[s][s][pa * 4 + pb], F_me[s], 1.0, &Bs);
                    cg::einsum("am <- mfae ; ef", 1.0, &Bs, 1.0, g_ovvv[s][s], T_ij_spin[s][s][pa * 4 + pb]);
                    // + P(pa, pb) [ g_mnie_ss[s][pa](m,n,e) T_mi[s][s][pb](n,a,e) - g_ooov[s][sb][pa](m,n,e) T_im[s][sb][pb](n,a,e) ]
                    cg::einsum("am <- mne ; nae", 1.0, &Bs,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][s][pb]);
                    cg::einsum("am <- mne ; nae", 1.0, &Bs, -1.0, g_mnie_ss[s][pb], T_mi_spin[s][s][pa]);
                    cg::einsum("am <- mne ; nae", 1.0, &Bs, -1.0, g_ooov[s][sb][pa], T_im_spin[s][sb][pb]);
                    cg::einsum("am <- mne ; nae", 1.0, &Bs,  1.0, g_ooov[s][sb][pb], T_im_spin[s][sb][pa]);
                    cg::einsum("am <- menf ; naef", 1.0, &Bs, 1.0, g_ovov[s][s], get_t3_m_last(spin_sss, pa, pb));
                    cg::einsum("am <- menf ; naef", 1.0, &Bs, 1.0, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));

                    B_os[s][pa * 4 + pb] = Tensor<double, 2>("RO B_os", nqno, nlmo);
                    auto& Bo = B_os[s][pa * 4 + pb];
                    cg::gemm<true, false>(1.0, q_iv_t1[s][pa], q_io_t1[sb][pb], 0.0, &Bo);
                    cg::gemm<false, true>(1.0, T_ij_spin[s][sb][pa * 4 + pb], F_me[sb], 1.0, &Bo);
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

        // => STEP 5: Spin-resolved I, J, K, L, M builders (analogous to Jiang 2026 Eqs. (90)-(100)) <= //
        // Spin/slot map: s in {0 (alpha), 1 (beta)}, sb = 1 - s; occupied indices pa, pb, pi, pj, pk in {0..3}
        // index the 4 occupied orbitals of this shared spatial domain.
        auto build_I_s_ss = [&](int s, int pa, int pb) -> Tensor<double, 4> {
            const int sb = 1 - s;
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 4> I("I_sss", nlmo, nqno, nqno, nqno);
            Tensor<double, 4> I_sss_vir_term("I_sss_vir_term", nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- maef ; fb", &I_sss_vir_term, g_maef_ss[s], T_ij_spin[s][s][pa * 4 + pb]);
            std::memcpy(I.data(), I_sss_vir_term.data(), static_cast<size_t>(nlmo) * nqno * nqno * nqno * sizeof(double));
            cg::permute("meab <- meba", 1.0, &I, -1.0, I_sss_vir_term);
            cg::einsum("meab <- mne ; nab", 1.0, &I,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][s][pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &I, -1.0, g_mnie_ss[s][pb], T_mi_spin[s][s][pa]);
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_first(spin_sss, pa, pb));
            cg::einsum("meab <- menf ; nabf", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));
            return I;
        };

        auto build_I_s_ssb = [&](int s, int pa, int pb) -> Tensor<double, 4> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            Tensor<double, 4> I("I_ssb", nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- maef ; fb", 0.0, &I,  1.0, g_maef_ss[s], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::einsum("meab <- mebf ; af", 1.0, &I,  1.0, g_ovvv[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &I,  1.0, g_mnie_ss[s][pa], T_mi_spin[s][sb][pb]);
            cg::einsum("meab <- men ; nab", 1.0, &I, -1.0, g_ovoo[s][sb][pb], T_im_spin[s][sb][pa]);
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_first(spin_ssb, pa, pb));
            cg::einsum("meab <- menf ; nfba", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbs, pb, pa));
            return I;
        };

        auto build_I_s_sbsb = [&](int s, int pa, int pb) -> Tensor<double, 4> {
            const int sb = 1 - s;
            const TripleSpinCase spin_sbsbsb = (sb == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            const TripleSpinCase spin_sbsbs = (sb == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 4> I("I_sbsb", nlmo, nqno, nqno, nqno);
            Tensor<double, 4> I_sbsb_vir_term("I_sbsb_vir_term", nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- meaf ; fb", &I_sbsb_vir_term, g_ovvv[s][sb], T_ij_spin[sb][sb][pa * 4 + pb]);
            std::memcpy(I.data(), I_sbsb_vir_term.data(), static_cast<size_t>(nlmo) * nqno * nqno * nqno * sizeof(double));
            cg::permute("meab <- meba", 1.0, &I, -1.0, I_sbsb_vir_term);
            cg::einsum("meab <- men ; nab", 1.0, &I, -1.0, g_ovoo[s][sb][pa], T_mi_spin[sb][sb][pb]);
            cg::einsum("meab <- men ; nab", 1.0, &I,  1.0, g_ovoo[s][sb][pb], T_mi_spin[sb][sb][pa]);
            cg::einsum("meab <- menf ; nabf", 1.0, &I, 0.5, g_ovov_asym[s], get_t3_m_last(spin_sbsbs, pa, pb));
            cg::einsum("meab <- menf ; nfab", 1.0, &I, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbsb, pa, pb));
            return I;
        };

        auto build_J1 = [&](int s, int pa, int pb) -> Tensor<double, 4> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 4> J("J1", nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- mfbe ; fa", 0.0, &J,  1.0, g_ovvv[s][sb], T_ij_spin[s][s][pa * 4 + pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &J, -1.0, g_ooov[s][sb][pa], T_im_spin[s][sb][pb]);
            cg::einsum("meab <- mne ; nab", 1.0, &J,  1.0, g_ooov[s][sb][pb], T_im_spin[s][sb][pa]);
            cg::einsum("meab <- mfne ; nfab", 1.0, &J, -0.5, g_ovov[s][sb], get_t3_m_last(spin_ssb, pa, pb));
            return J;
        };

        auto build_J2 = [&](int s, int pa, int pb) -> Tensor<double, 4> {
            const int sb = 1 - s;
            const TripleSpinCase spin_sbsbs = (s == 0) ? TripleSpinCase::BBA : TripleSpinCase::AAB;
            Tensor<double, 4> J("J2", nlmo, nqno, nqno, nqno);
            Tensor<double, 4> J2_vir_term("J2_vir_term", nlmo, nqno, nqno, nqno);
            cg::einsum("meab <- mfae ; fb", &J2_vir_term, g_ovvv[s][sb], T_ij_spin[s][sb][pa * 4 + pb]);
            cg::permute("meab <- meab", 0.0, &J, -1.0, J2_vir_term);
            cg::permute("meab <- meba", 1.0, &J,  1.0, J2_vir_term);
            cg::einsum("meab <- mne ; nab", 1.0, &J, 1.0, g_ooov[s][sb][pa], T_mi_spin[sb][sb][pb]);
            cg::einsum("meab <- mfne ; nabf", 1.0, &J, 0.5, g_ovov[s][sb], get_t3_m_first(spin_sbsbs, pb, pa));
            return J;
        };

        auto build_K_ss_sss = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            Tensor<double, 3> K("K_sss", nlmo, nlmo, nqno);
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

        auto build_K_ss_ssb = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 3> K("K_ssb", nlmo, nlmo, nqno);
            cg::einsum("mna <- mne ; ea", 0.0, &K, -1.0, g_mnie_ss[s][pi], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("mna <- mne ; ea", 1.0, &K,  1.0, g_mnie_ss[s][pj], T_ij_spin[s][sb][pi * 4 + pk]);
            cg::einsum("mna <- menf ; efa", 1.0, &K, -1.0, g_ovov[s][s], get_t3_cube(spin_ssb, pi, pj, pk));
            return K;
        };

        auto build_K_os_ssb = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 3> K("K_os", nlmo, nlmo, nqno);
            cg::einsum("mna <- men ; ae", 0.0, &K, -1.0, g_ovoo[s][sb][pk], T_ij_spin[s][s][pi * 4 + pj]);
            cg::einsum("mna <- mne ; ae", 1.0, &K,  1.0, g_ooov[s][sb][pi], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("mna <- mne ; ae", 1.0, &K, -1.0, g_ooov[s][sb][pj], T_ij_spin[s][sb][pi * 4 + pk]);
            cg::einsum("mna <- menf ; aef", 1.0, &K, -1.0, g_ovov[s][sb], get_t3_cube(spin_ssb, pi, pj, pk));
            return K;
        };

        // Helper to gather & project a pair-PNO delta_L slice (nlmo x npno x npno) into QNO(q_dom)
        auto add_pair_dL_to_qno = [&](Tensor<double, 3>& L_dst,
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
            const auto& S_view = get_S_pno(pair_id);
            Tensor<double, 3> tmp_qp("dL_qp", nlmo, nqno, npno);
            cg::einsum("mcb <- ca ; mab", 0.0, &tmp_qp, 1.0, S_view, dL_g);
            cg::einsum("mcd <- mcb ; db", 1.0, &L_dst, scale, tmp_qp, S_view);
        };

        auto build_L_sss = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const TripleSpinCase spin_sss = (s == 0) ? TripleSpinCase::AAA : TripleSpinCase::BBB;
            Tensor<double, 3> L("L_sss", nlmo, nqno, nqno);
            Tensor<double, 3> tmp("tL_sss", nlmo, nqno, nqno);
            cg::einsum("mab <- meaf ; bef", &tmp, g_ovvv[s][s], get_t3_cube(spin_sss, pi, pj, pk));
            std::memcpy(L.data(), tmp.data(), static_cast<size_t>(nlmo) * nqno * nqno * sizeof(double));
            cg::permute("mab <- mba", 1.0, &L, -1.0, tmp);
            const std::array<std::array<int, 3>, 3> cyc = {
                std::array<int, 3>{pk, pi, pj}, std::array<int, 3>{pi, pk, pj}, std::array<int, 3>{pj, pi, pk}};
            constexpr std::array<double, 3> csgn = {+1.0, -1.0, -1.0};
            for (int c = 0; c < 3; ++c) {
                const int ck = cyc[c][0], ci = cyc[c][1], cj = cyc[c][2];
                cg::einsum("mab <- mae ; eb", &tmp, E_ss[s][ck], T_ij_spin[s][s][ci * 4 + cj]);
                cg::axpy(-csgn[c], tmp, &L);
                cg::permute("mab <- mba", 1.0, &L, csgn[c], tmp);
                cg::einsum("mab <- mn ; nab", 1.0, &L, -0.5 * csgn[c], G_ss[s][ci * 4 + cj], T_mi_spin[s][s][ck]);
            }
            // Average pair-PNO delta_L over the 3 canonical pairs of {oi, oj, ok} (exact at zero cutoff,
            // preserves exact (i, j, k) antisymmetry and full virtual coverage at finite cutoffs!)
            const int oi = dom_occ[pi], oj = dom_occ[pj], ok = dom_occ[pk];
            const std::array<std::tuple<int, int, int, double>, 3> pair_terms = {{
                {oi, oj, ok,  1.0 / 3.0},
                {oi, ok, oj, -1.0 / 3.0},
                {oj, ok, oi,  1.0 / 3.0},
            }};
            for (const auto& [a_o, b_o, c_o, w] : pair_terms) {
                if (a_o < b_o) {
                    const int ab = i_j_to_ij_[a_o][b_o];
                    add_pair_dL_to_qno(L, delta_lm.dL_s_sss_ss[s][ab], ab, c_o, w);
                } else if (b_o < a_o) {
                    const int ba = i_j_to_ij_[b_o][a_o];
                    add_pair_dL_to_qno(L, delta_lm.dL_s_sss_ss[s][ba], ba, c_o, -w);
                }
            }
            return L;
        };

        auto build_L_sb_ssb_ss = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 3> L("L_sb", nlmo, nqno, nqno);
            Tensor<double, 3> tmp("tL_sb", nlmo, nqno, nqno);
            cg::einsum("mab <- meaf ; bfe", 0.0, &tmp, -1.0, g_ovvv[sb][s], get_t3_cube(spin_ssb, pi, pj, pk));
            cg::einsum("mab <- mae ; eb",  1.0, &tmp,  1.0, F_os[sb][pk], T_ij_spin[s][s][pi * 4 + pj]);
            std::memcpy(L.data(), tmp.data(), static_cast<size_t>(nlmo) * nqno * nqno * sizeof(double));
            cg::permute("mab <- mba", 1.0, &L, -1.0, tmp);
            const std::array<std::array<int, 2>, 2> p2 = {std::array<int, 2>{pi, pj}, std::array<int, 2>{pj, pi}};
            constexpr std::array<double, 2> psgn = {+1.0, -1.0};
            for (int c = 0; c < 2; ++c) {
                const int ci = p2[c][0], cj = p2[c][1];
                cg::einsum("mab <- mae ; be", &tmp, E_os[sb][ci], T_ij_spin[s][sb][cj * 4 + pk]);
                cg::axpy(psgn[c], tmp, &L);
                cg::permute("mab <- mba", 1.0, &L, -psgn[c], tmp);
                cg::einsum("mab <- mn ; nab", 1.0, &L, 0.5 * psgn[c], G_os[sb][pk * 4 + cj], T_mi_spin[s][s][ci]);
            }
            const int oi = dom_occ[pi], oj = dom_occ[pj], ok = dom_occ[pk];
            if (oi < oj) {
                add_pair_dL_to_qno(L, delta_lm.dL_sb_ssb_ss[s][i_j_to_ij_[oi][oj]], i_j_to_ij_[oi][oj], ok, 1.0);
            } else if (oj < oi) {
                add_pair_dL_to_qno(L, delta_lm.dL_sb_ssb_ss[s][i_j_to_ij_[oj][oi]], i_j_to_ij_[oj][oi], ok, -1.0);
            }
            return L;
        };

        auto build_L_s_ssb_os = [&](int s, int pi, int pj, int pk) -> Tensor<double, 3> {
            const int sb = 1 - s;
            const TripleSpinCase spin_ssb = (s == 0) ? TripleSpinCase::AAB : TripleSpinCase::BBA;
            Tensor<double, 3> L("L_os", nlmo, nqno, nqno);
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
            add_pair_dL_to_qno(L, delta_lm.dL_s_ssb_os[s][ik], ik, oj,  0.5);
            add_pair_dL_to_qno(L, delta_lm.dL_s_ssb_os[s][jk], jk, oi, -0.5);
            return L;
        };

        // Helpers for M intermediates (with pair-PNO delta_M projected to QNO(q_dom) via cyclic BLAS DGEMM)
        auto add_pair_dM_to_qno = [&](Tensor<double, 4>& M_dst,
                                      const Tensor<double, 4>& dM_pair, int pair_id, double scale) {
            if (pair_id == -1 || dM_pair.size() == 0) return;
            ro_project_4d_into(dM_pair, get_S_pno(pair_id), n_pno_[pair_id], nqno, scale, 1.0,
                               TensorView<double, 4>(M_dst.data(), Dim<4>{nqno_sz, nqno_sz, nqno_sz, nqno_sz}));
        };

        auto build_M_s_ss_sss = [&](int s, int pj, int pk) -> Tensor<double, 4> {
            Tensor<double, 4> M("M_sss", nqno, nqno, nqno, nqno);
            Tensor<double, 4> tmp("tM_sss", nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- abef ; fc", 0.0, &tmp, 0.5, H_ss[s], T_ij_spin[s][s][pj * 4 + pk]);
            // P(c/ab) = 1 - (ca) - (cb) on axes (1, 2, 3) -> c is axis 3!
            std::memcpy(M.data(), tmp.data(), vv_sz * vv_sz * sizeof(double));
            cg::permute("eabc <- ecba", 1.0, &M, -1.0, tmp);
            cg::permute("eabc <- eacb", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            if (oj < ok) {
                add_pair_dM_to_qno(M, delta_lm.dM_s_ss_sss[s][i_j_to_ij_[oj][ok]], i_j_to_ij_[oj][ok], 1.0);
            } else if (ok < oj) {
                add_pair_dM_to_qno(M, delta_lm.dM_s_ss_sss[s][i_j_to_ij_[ok][oj]], i_j_to_ij_[ok][oj], -1.0);
            }
            return M;
        };

        auto build_M_sb_ss_ssb = [&](int s, int pj, int pk) -> Tensor<double, 4> {
            const int sb = 1 - s;
            Tensor<double, 4> M("M_sb", nqno, nqno, nqno, nqno);
            Tensor<double, 4> tmp("tM_sb", nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- cbef ; fa", 0.0, &tmp, -0.5, H_os[sb], T_ij_spin[s][s][pj * 4 + pk]);
            std::memcpy(M.data(), tmp.data(), vv_sz * vv_sz * sizeof(double));
            cg::permute("eabc <- ebac", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            if (oj < ok) {
                add_pair_dM_to_qno(M, delta_lm.dM_sb_ss_ssb[s][i_j_to_ij_[oj][ok]], i_j_to_ij_[oj][ok], 1.0);
            } else if (ok < oj) {
                add_pair_dM_to_qno(M, delta_lm.dM_sb_ss_ssb[s][i_j_to_ij_[ok][oj]], i_j_to_ij_[ok][oj], -1.0);
            }
            return M;
        };

        auto build_M_s_os_ssb = [&](int s, int pj, int pk) -> Tensor<double, 4> {
            const int sb = 1 - s;
            Tensor<double, 4> M("M_os", nqno, nqno, nqno, nqno);
            Tensor<double, 4> tmp("tM_os", nqno, nqno, nqno, nqno);
            cg::einsum("eabc <- abef ; fc", 0.0, &M,   0.5, H_ss[s], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::einsum("eabc <- bcef ; af", 0.0, &tmp, -0.5, H_os[s], T_ij_spin[s][sb][pj * 4 + pk]);
            cg::axpy(1.0, tmp, &M);
            cg::permute("eabc <- ebac", 1.0, &M, -1.0, tmp);
            const int oj = dom_occ[pj], ok = dom_occ[pk];
            const int jk = i_j_to_ij_[oj][ok];
            add_pair_dM_to_qno(M, delta_lm.dM_s_os_ssb[s][jk], jk, 1.0);
            return M;
        };

        // Cached QNO <- QNO neighbor overlaps and projected neighbor T4 amplitudes shared across spin quads of q_dom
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
        std::unordered_map<int, Tensor<double, 4>> nb_t4_cache;
        auto get_nb_t4 = [&](int nb_sq) -> const Tensor<double, 4>& {
            const int nb_dom = spin_quadruplets_[nb_sq].domain;
            auto it = nb_t4_cache.find(nb_sq);
            if (it != nb_t4_cache.end()) return it->second;
            // Each reference is consumed before the next neighbor lookup.
            if (nb_t4_cache.size() >= static_cast<size_t>(nlmo)) nb_t4_cache.clear();
            const int n_old = n_qno_ro_[nb_dom];
            const ROQuadSpace space(spin_quadruplets_[nb_sq].spin, n_old, nsomo);
            auto T_nb = space.expand(T4_packed_[nb_sq]);
            if (nb_dom == q_dom) return nb_t4_cache.emplace(nb_sq, std::move(T_nb)).first->second;
            const auto& S = get_S_nb_qno_view(nb_dom);
            return nb_t4_cache.emplace(nb_sq, ro_project_4d(T_nb, S, n_old, nqno, qno_projection)).first->second;
        };

        // Zero-permutation Shared-XPNO hole-hole ladder contraction G*T4 (Jiang 2026 Eqs. (83)--(85)):
        // Accumulates factor * sum_{m,n} G_mat(m, n) * sgn * T_xpno[canon_kl][nb_sq] in shared XPNO(canon_kl),
        // then performs one back-projection to QNO(q_dom) via two pair transformations.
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

        // => STEP 6: Assemble R_sq across all active oriented spin quadruplets in q_dom (3 structural templates) <= //
        Tensor<double, 4> tmp4("RO R4_tmp", nqno, nqno, nqno, nqno);
        for (const int sq : domain_to_spin_quads_[q_dom]) {
            const auto& meta = spin_quadruplets_[sq];
            const QuadrupleSpinCase qs = meta.spin;
            const auto& occ = meta.occ;
            const auto& pos = meta.dom_pos;
            // Jiang (2026), Eqs. (37)--(50). Only this target needs dense A--M scratch.
            const ROQuadSpace space(qs, nqno, nsomo);
            if (!R_sq[sq].size()) continue;
            const auto T4 = space.expand(T4_packed_[sq]);
            Tensor<double, 4> R("RO R4 domain", nqno, nqno, nqno, nqno);
            R.zero();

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

                // 1. F_ae_t
                cg::einsum("abcd <- ae ; ebcd", &tmp4, F_ae_t[s], T4);
                add_P_v_a_bcd(R, tmp4, 1.0);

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

                                cg::einsum("abcd <- ae ; ebcd", &tmp4, E_ss[s][pp](m_loc, All, All), T_nb);
                                add_P_v_a_bcd(R, tmp4, sgn);
                            }
                        }
                        if (m < no_sb) {
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, qs_31, rem3[0], rem3[1], rem3[2], m, naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                cg::einsum("abcd <- ae ; bcde", &tmp4, E_os[sb][pp](m_loc, All, All), T_nb);
                                add_P_v_a_bcd(R, tmp4, p_sgn * sgn);
                            }
                        }
                    }
                }

                // 5. H
                cg::einsum("abcd <- abef ; efcd", 0.0, &tmp4, 0.5, H_ss[s], T4);
                add_P_v_ab_cd_6(R, tmp4, 1.0);

                // 6. A (4 occ choices)
                for (int p = 0; p < 4; ++p) {
                    std::array<int, 3> rem3_p{};
                    int t_idx = 0;
                    for (int q = 0; q < 4; ++q) {
                        if (q != p) rem3_p[t_idx++] = pos[q];
                    }
                    const double p_sgn = (p % 2) ? -1.0 : 1.0;
                    cg::einsum("abcd <- abe ; ecd", &tmp4, A_ss[s][pos[p]],
                               get_t3_cube(spin_sss, rem3_p[0], rem3_p[1], rem3_p[2]));
                    add_P_v_ab_cd_6(R, tmp4, p_sgn);
                }

                // 7. B, 8. I, 11. M (6 occ pairs)
                for (int p = 0; p < 6; ++p) {
                    const int pu = pos[kPairCosets[p][0]], pv = pos[kPairCosets[p][1]];
                    const int px = pos[kPairCosets[p][2]], py = pos[kPairCosets[p][3]];
                    const double c_sgn = kPairCosetSgn[p];

                    const auto& T3_mxy_sss = get_t3_m_first(spin_sss, px, py);
                    const auto& T3_xym_ssb = get_t3_m_last(spin_ssb, px, py);

                    cg::einsum("abcd <- am ; mbcd", &tmp4, B_ss[s][pu * 4 + pv], T3_mxy_sss);
                    add_P_v_a_bcd(R, tmp4, -c_sgn);

                    cg::einsum("abcd <- meab ; mecd", 0.0, &tmp4, 1.0, build_I_s_ss(s, pu, pv), T3_mxy_sss);
                    cg::einsum("abcd <- meab ; mcde", 1.0, &tmp4, 1.0, build_I_s_sbsb(sb, pu, pv), T3_xym_ssb);
                    add_P_v_ab_cd_6(R, tmp4, c_sgn);

                    cg::einsum("abcd <- eabc ; de", &tmp4, build_M_s_ss_sss(s, pu, pv), T_ij_spin[s][s][px * 4 + py]);
                    add_P_v_d_abc(R, tmp4, -c_sgn);
                }

                // 9. K, 10. L (4 choices of L = occ[p])
                for (int p = 0; p < 4; ++p) {
                    std::array<int, 3> rem3_p{};
                    int t_idx = 0;
                    for (int q = 0; q < 4; ++q) {
                        if (q != p) rem3_p[t_idx++] = pos[q];
                    }
                    const double l_sgn = ((3 - p) % 2) ? -1.0 : 1.0;

                    contract_K_T3("abcd <- mna ; mnbcd", build_K_ss_sss(s, rem3_p[0], rem3_p[1], rem3_p[2]),
                                  spin_sss, pos[p], false, false, tmp4);
                    add_P_v_a_bcd(R, tmp4, -0.5 * l_sgn);

                    cg::einsum("abcd <- mab ; mcd", &tmp4,
                               build_L_sss(s, rem3_p[0], rem3_p[1], rem3_p[2]),
                               T_mi_spin[s][s][pos[p]]);
                    add_P_v_ab_cd_6(R, tmp4, -l_sgn);
                }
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

                // 1. F_ae_t
                cg::einsum("abcd <- ae ; ebcd", &tmp4, F_ae_t[s], T4);
                add_P_v_a_bc(R, tmp4, 1.0);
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

                                cg::einsum("abcd <- ae ; ebcd", &tmp4, E_ss[s][pp](m_loc, All, All), T_nb);
                                add_P_v_a_bc(R, tmp4, sgn);

                                cg::einsum("abcd <- de ; abce", 1.0, &R, -sgn, F_os[s][pp](m_loc, All, All), T_nb);
                            }
                        }
                        if (m < no_sb) {
                            const auto [nb_sq, sgn] = (s == 0)
                                ? lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, rem2[0], rem2[1], m, occ[3], naocc)
                                : lookup_spin_quadruplet(spin_quad_map_, QuadrupleSpinCase::AABB, m, occ[3], rem2[0], rem2[1], naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                const char* spec = (s == 0) ? "abcd <- ae ; bced" : "abcd <- ae ; edbc";
                                cg::einsum(cg::EinsumFormatString(spec), &tmp4, E_os[sb][pp](m_loc, All, All), T_nb);
                                add_P_v_a_bc(R, tmp4, p_sgn * sgn);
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

                            cg::einsum("abcd <- de ; abce", 1.0, &R, sgn, E_ss[sb][pl0](m_loc, All, All), T_nb);

                            cg::einsum("abcd <- ae ; ebcd", &tmp4, F_os[sb][pl0](m_loc, All, All), T_nb);
                            add_P_v_a_bc(R, tmp4, -sgn);
                        }
                    }
                    if (m < no_s) {
                        const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                            spin_quad_map_, qs_same, occ[0], occ[1], occ[2], m, naocc);
                        if (nb_sq != -1) {
                            const auto& T_nb = get_nb_t4(nb_sq);
                            cg::einsum("abcd <- de ; abce", 1.0, &R, sgn, E_os[s][pl0](m_loc, All, All), T_nb);
                        }
                    }
                }

                // 5. H
                cg::einsum("abcd <- abef ; efcd", 0.0, &tmp4, 0.5, H_ss[s], T4);
                add_P_v_c_ab(R, tmp4, 1.0);
                cg::einsum("abcd <- cdef ; abef", 0.0, &tmp4, 1.0, H_os[s], T4);
                add_P_v_c_ab(R, tmp4, 1.0);

                // 6. A
                for (int p = 0; p < 3; ++p) {
                    std::array<int, 2> rem2_p{};
                    int t_idx = 0;
                    for (int q = 0; q < 3; ++q) {
                        if (q != p) rem2_p[t_idx++] = pos[q];
                    }
                    const double p_sgn = (p % 2) ? -1.0 : 1.0;
                    const auto& T3 = get_t3_cube(spin_ssb, rem2_p[0], rem2_p[1], pl0);
                    cg::einsum("abcd <- abe ; ecd", &tmp4, A_ss[s][pos[p]], T3);
                    add_P_v_c_ab(R, tmp4, p_sgn);
                    cg::einsum("abcd <- cde ; abe", &tmp4, A_os[s][pos[p]], T3);
                    add_P_v_c_ab(R, tmp4, p_sgn);
                }
                {
                    const auto& T3 = get_t3_cube(spin_sss, pi0, pj0, pk0);
                    cg::einsum("abcd <- dce ; eab", &tmp4, A_os[sb][pl0], T3);
                    add_P_v_c_ab(R, tmp4, 1.0);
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
                    cg::einsum("abcd <- am ; mbcd", &tmp4, B_ss[s][pi * 4 + pj], T3_mkl_ssb);
                    add_P_v_a_bc(R, tmp4, -tsgn);
                    cg::einsum("abcd <- am ; mbcd", &tmp4, B_os[s][pk * 4 + pl0], T3_ijm_ssb);
                    add_P_v_a_bc(R, tmp4, -tsgn);
                    cg::einsum("abcd <- dm ; mabc", 1.0, &R, -tsgn, B_os[sb][pl0 * 4 + pk], T3_mij_sss);

                    // I & J:
                    cg::einsum("abcd <- meab ; mecd", 0.0, &tmp4,  1.0, build_I_s_ss(s, pi, pj), T3_mkl_ssb);
                    cg::einsum("abcd <- meab ; medc", 1.0, &tmp4,  1.0, build_I_s_sbsb(sb, pi, pj), T3_mlk_sbs);
                    cg::einsum("abcd <- mecd ; meab", 1.0, &tmp4,  1.0, build_I_s_ssb(s, pk, pl0), T3_mij_sss);
                    cg::einsum("abcd <- medc ; mabe", 1.0, &tmp4,  1.0, build_I_s_ssb(sb, pl0, pk), T3_ijm_ssb);
                    cg::einsum("abcd <- mecd ; mabe", 1.0, &tmp4,  1.0, build_J1(s, pi, pj), T3_mkl_ssb);
                    cg::einsum("abcd <- meab ; mecd", 1.0, &tmp4, -1.0, build_J2(sb, pl0, pk), T3_ijm_ssb);
                    add_P_v_c_ab(R, tmp4, tsgn);

                    // K (pk as L):
                    contract_K_T3("abcd <- mna ; mnbcd", build_K_os_ssb(s, pi, pj, pl0),
                                  spin_ssb, pk, true, false, tmp4);
                    add_P_v_a_bc(R, tmp4, -tsgn);
                    contract_K_T3("abcd <- mnd ; mnabc", build_K_ss_ssb(s, pi, pj, pl0),
                                  spin_sss, pk, false, false, R, -0.5 * tsgn, 1.0);

                    // L (pk as L):
                    cg::einsum("abcd <- mab ; mcd", &tmp4, build_L_sb_ssb_ss(s, pi, pj, pl0), T_im_spin[s][sb][pk]);
                    add_P_v_c_ab(R, tmp4, -tsgn);
                    cg::einsum("abcd <- mcd ; mab", &tmp4, build_L_s_ssb_os(s, pi, pj, pl0), T_mi_spin[s][s][pk]);
                    add_P_v_c_ab(R, tmp4, tsgn);

                    // M:
                    cg::einsum("abcd <- eabc ; ed", 1.0, &R, tsgn,
                               build_M_s_ss_sss(s, pi, pj), T_ij_spin[s][sb][pk * 4 + pl0]);
                    cg::einsum("abcd <- eabd ; ce", &tmp4,
                               build_M_sb_ss_ssb(s, pi, pj), T_ij_spin[s][sb][pk * 4 + pl0]);
                    add_P_v_c_ab(R, tmp4, tsgn);
                    cg::einsum("abcd <- eabd ; ce", &tmp4,
                               build_M_s_os_ssb(s, pk, pl0), T_ij_spin[s][s][pi * 4 + pj]);
                    add_P_v_c_ab(R, tmp4, tsgn);
                }

                // K (pl as L) and L (pl as L):
                contract_K_T3("abcd <- mna ; mnbcd", build_K_ss_sss(s, pi0, pj0, pk0),
                              spin_ssb, pl0, false, false, tmp4);
                add_P_v_a_bc(R, tmp4, -0.5);
                cg::einsum("abcd <- mab ; mcd", &tmp4, build_L_sss(s, pi0, pj0, pk0), T_mi_spin[s][sb][pl0]);
                add_P_v_c_ab(R, tmp4, -1.0);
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

                // 1. F_ae_t
                cg::einsum("abcd <- ae ; ebcd", &tmp4, F_ae_t[0], T4);
                add_P_v_ab(R, tmp4, 1.0);
                cg::einsum("abcd <- ce ; abed", &tmp4, F_ae_t[1], T4);
                add_P_v_cd(R, tmp4, 1.0);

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

                                cg::einsum("abcd <- ae ; ebcd", &tmp4, E_ss[0][pp](m_loc, All, All), T_nb);
                                add_P_v_ab(R, tmp4, sgn);

                                cg::einsum("abcd <- ce ; abed", &tmp4, F_os[0][pp](m_loc, All, All), T_nb);
                                add_P_v_cd(R, tmp4, -sgn);
                            }
                        }
                        if (m < nbocc) {
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, QuadrupleSpinCase::BBBA, m, occ[2], occ[3], other_a, naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                cg::einsum("abcd <- ae ; ecdb", &tmp4, E_os[1][pp](m_loc, All, All), T_nb);
                                add_P_v_ab(R, tmp4, pa_s * sgn);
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

                                cg::einsum("abcd <- ce ; abed", &tmp4, E_ss[1][pp](m_loc, All, All), T_nb);
                                add_P_v_cd(R, tmp4, sgn);

                                cg::einsum("abcd <- ae ; ebcd", &tmp4, F_os[1][pp](m_loc, All, All), T_nb);
                                add_P_v_ab(R, tmp4, -sgn);
                            }
                        }
                        if (m < naocc) {
                            const auto [nb_sq, sgn] = lookup_spin_quadruplet(
                                spin_quad_map_, QuadrupleSpinCase::AAAB, occ[0], occ[1], m, other_b, naocc);
                            if (nb_sq != -1) {
                                const auto& T_nb = get_nb_t4(nb_sq);
                                cg::einsum("abcd <- ce ; abed", &tmp4, E_os[0][pp](m_loc, All, All), T_nb);
                                add_P_v_cd(R, tmp4, pb_s * sgn);
                            }
                        }
                    }
                }

                // 5. H (pre-permute T4 -> T_efbd for contiguous O(nqno^6) cg::einsum)
                cg::einsum("abcd <- abef ; efcd", 1.0, &R, 0.5, H_ss[0], T4);
                cg::einsum("abcd <- cdef ; abef", 1.0, &R, 0.5, H_ss[1], T4);
                {
                    Tensor<double, 4> T_efbd("RO T_efbd", nqno, nqno, nqno, nqno);
                    Tensor<double, 4> tmp_acbd("RO tmp_acbd", nqno, nqno, nqno, nqno);
                    cg::permute("efbd <- ebfd", 0.0, &T_efbd, 1.0, T4);
                    cg::einsum("acbd <- acef ; efbd", 0.0, &tmp_acbd, 1.0, H_os[0], T_efbd);
                    cg::permute("abcd <- acbd", 0.0, &tmp4, 1.0, tmp_acbd);
                    add_P_v_ab_cd(R, tmp4, 1.0);
                }

                // 6. A
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    const auto& T3_klq = get_t3_cube(TripleSpinCase::BBA, pk0, pl0, qa);
                    cg::einsum("abcd <- abe ; cde", 1.0, &R, sa, A_ss[0][pa], T3_klq);
                    cg::einsum("abcd <- ace ; edb", &tmp4, A_os[0][pa], T3_klq);
                    add_P_v_ab_cd(R, tmp4, sa);
                }
                for (int cb = 0; cb < 2; ++cb) {
                    const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                    const double sb_s = p2_sgn[cb];
                    const auto& T3_ijq = get_t3_cube(TripleSpinCase::AAB, pi0, pj0, qb);
                    cg::einsum("abcd <- cde ; abe", 1.0, &R, sb_s, A_ss[1][pb], T3_ijq);
                    cg::einsum("abcd <- cae ; ebd", &tmp4, A_os[1][pb], T3_ijq);
                    add_P_v_ab_cd(R, tmp4, sb_s);
                }

                // 7. B
                const auto& T3_klm_bba = get_t3_m_last(TripleSpinCase::BBA, pk0, pl0);
                const auto& T3_ijm_aab = get_t3_m_last(TripleSpinCase::AAB, pi0, pj0);
                cg::einsum("abcd <- am ; mcdb", &tmp4, B_ss[0][pi0 * 4 + pj0], T3_klm_bba);
                add_P_v_ab(R, tmp4, -1.0);
                cg::einsum("abcd <- cm ; mabd", &tmp4, B_ss[1][pk0 * 4 + pl0], T3_ijm_aab);
                add_P_v_cd(R, tmp4, -1.0);
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double s_ab = sa * p2_sgn[cb];
                        cg::einsum("abcd <- am ; mcdb", &tmp4, B_os[0][pa * 4 + pb],
                                   get_t3_m_first(TripleSpinCase::BBA, qb, qa));
                        add_P_v_ab(R, tmp4, -s_ab);
                        cg::einsum("abcd <- cm ; mabd", &tmp4, B_os[1][pb * 4 + pa],
                                   get_t3_m_first(TripleSpinCase::AAB, qa, qb));
                        add_P_v_cd(R, tmp4, -s_ab);
                    }
                }

                // 8. I & J
                cg::einsum("abcd <- meab ; mcde", 1.0, &R, 1.0, build_I_s_ss(0, pi0, pj0), T3_klm_bba);
                cg::einsum("abcd <- meab ; mecd", 1.0, &R, 1.0, build_I_s_sbsb(1, pi0, pj0),
                           get_t3_m_first(TripleSpinCase::BBB, pk0, pl0));
                cg::einsum("abcd <- mecd ; mabe", 1.0, &R, 1.0, build_I_s_ss(1, pk0, pl0), T3_ijm_aab);
                cg::einsum("abcd <- mecd ; meab", 1.0, &R, 1.0, build_I_s_sbsb(0, pk0, pl0),
                           get_t3_m_first(TripleSpinCase::AAA, pi0, pj0));
                cg::einsum("abcd <- meac ; medb", &tmp4, build_J1(0, pi0, pj0), T3_klm_bba);
                add_P_v_ab_cd(R, tmp4, 1.0);
                cg::einsum("abcd <- meca ; mebd", &tmp4, build_J1(1, pk0, pl0), T3_ijm_aab);
                add_P_v_ab_cd(R, tmp4, 1.0);
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double s_ab = sa * p2_sgn[cb];
                        const auto& T3_mqaqb_aab = get_t3_m_first(TripleSpinCase::AAB, qa, qb);
                        const auto& T3_mqbqa_bba = get_t3_m_first(TripleSpinCase::BBA, qb, qa);
                        cg::einsum("abcd <- meac ; mebd", 0.0, &tmp4, 1.0, build_I_s_ssb(0, pa, pb), T3_mqaqb_aab);
                        cg::einsum("abcd <- meca ; medb", 1.0, &tmp4, 1.0, build_I_s_ssb(1, pb, pa), T3_mqbqa_bba);
                        add_P_v_ab_cd(R, tmp4, s_ab);
                        cg::einsum("abcd <- meab ; mcde", 1.0, &R, -s_ab, build_J2(1, pb, pa), T3_mqbqa_bba);
                        cg::einsum("abcd <- mecd ; mabe", 1.0, &R, -s_ab, build_J2(0, pa, pb), T3_mqaqb_aab);
                    }
                }

                // 9. K
                for (int cb = 0; cb < 2; ++cb) {
                    const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                    const double sb_s = p2_sgn[cb];
                    contract_K_T3("abcd <- mna ; nmcdb", build_K_os_ssb(0, pi0, pj0, pb),
                                  TripleSpinCase::BBA, qb, true, true, tmp4);
                    add_P_v_ab(R, tmp4, -sb_s);
                    contract_K_T3("abcd <- mnc ; mnabd", build_K_ss_ssb(0, pi0, pj0, pb),
                                  TripleSpinCase::AAB, qb, false, false, tmp4);
                    add_P_v_cd(R, tmp4, -0.5 * sb_s);
                }
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    contract_K_T3("abcd <- mnc ; nmabd", build_K_os_ssb(1, pk0, pl0, pa),
                                  TripleSpinCase::AAB, qa, true, true, tmp4);
                    add_P_v_cd(R, tmp4, -sa);
                    contract_K_T3("abcd <- mna ; mncdb", build_K_ss_ssb(1, pk0, pl0, pa),
                                  TripleSpinCase::BBA, qa, false, false, tmp4);
                    add_P_v_ab(R, tmp4, -0.5 * sa);
                }

                // 10. L
                for (int cb = 0; cb < 2; ++cb) {
                    const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                    const double sb_s = p2_sgn[cb];
                    cg::einsum("abcd <- mab ; mcd", 1.0, &R, -sb_s,
                               build_L_sb_ssb_ss(0, pi0, pj0, pb), T_mi_spin[1][1][qb]);
                    cg::einsum("abcd <- mac ; mbd", &tmp4,
                               build_L_s_ssb_os(0, pi0, pj0, pb), T_mi_spin[0][1][qb]);
                    add_P_v_ab_cd(R, tmp4, sb_s);
                }
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    cg::einsum("abcd <- mcd ; mab", 1.0, &R, -sa,
                               build_L_sb_ssb_ss(1, pk0, pl0, pa), T_mi_spin[0][0][qa]);
                    cg::einsum("abcd <- mca ; mdb", &tmp4,
                               build_L_s_ssb_os(1, pk0, pl0, pa), T_mi_spin[1][0][qa]);
                    add_P_v_ab_cd(R, tmp4, sa);
                }

                // 11. M
                cg::einsum("abcd <- eabc ; de", &tmp4, build_M_sb_ss_ssb(0, pi0, pj0), T_ij_spin[1][1][pk0 * 4 + pl0]);
                add_P_v_cd(R, tmp4, -1.0);
                cg::einsum("abcd <- ecda ; be", &tmp4, build_M_sb_ss_ssb(1, pk0, pl0), T_ij_spin[0][0][pi0 * 4 + pj0]);
                add_P_v_ab(R, tmp4, -1.0);
                for (int ca = 0; ca < 2; ++ca) {
                    const int pa = pa_pairs[ca][0], qa = pa_pairs[ca][1];
                    const double sa = p2_sgn[ca];
                    for (int cb = 0; cb < 2; ++cb) {
                        const int pb = pb_pairs[cb][0], qb = pb_pairs[cb][1];
                        const double s_ab = sa * p2_sgn[cb];
                        cg::einsum("abcd <- eabc ; ed", &tmp4,
                                   build_M_s_os_ssb(0, pa, pb), T_ij_spin[0][1][qa * 4 + qb]);
                        add_P_v_cd(R, tmp4, -s_ab);
                        cg::einsum("abcd <- ecda ; eb", &tmp4,
                                   build_M_s_os_ssb(1, pb, pa), T_ij_spin[1][0][qb * 4 + qa]);
                        add_P_v_ab(R, tmp4, -s_ab);
                    }
                }
            }
            // Antisymmetrization is linear. Add the deferred ladder in the same ordered basis.
            // Projection is linear. Enforce fermionic antisymmetry and the SOMO mask
            // here and on the XPNO contribution separately, before accumulation.
            space.project(R, R_sq[sq]);
        }

        } catch (const std::exception& e) {
            r4_error.record("RO-CCSDTQ R4 domain " + std::to_string(q_dom), e);
        } catch (...) {
            r4_error.record_unknown("RO-CCSDTQ R4 domain " + std::to_string(q_dom));
        }
    }
    } // end omp parallel
    r4_error.rethrow_if_failed();

    // The deferred ladder owns its G coefficients. Release Eqs. (98)--(102)
    // before allocating any XPNO targets.
    delta_lm = {};
    report_ccsdtq_phase("R4 domain contractions", phase_start, options_.get_int("PRINT"));

    // => Execute kl-batched XPNO hole-hole ladder pass via symbolic ComputeGraphs (Eqs. (83)--(85)) <= //
    std::array<std::mutex, 256> r4_locks;
    const auto xpno_pairs = xpno_pair_order(xpno_tasks, n_xpno_ro_);
#pragma omp parallel num_threads(xpno_threads_ro_)
    {
        std::optional<ROQuadPairProjection> xpno_tpl;
#pragma omp for schedule(dynamic, 1)
    for (size_t pair = 0; pair < xpno_pairs.size(); ++pair) {
        const int canon_kl = xpno_pairs[pair].second;
        const auto& tasks = xpno_tasks[canon_kl];
        if (tasks.empty() || r4_error.has_error()) continue;
        try {
        if (!xpno_tpl) xpno_tpl.emplace();
        const int nxpno = n_xpno_ro_[canon_kl];

        // Repeated spatial labels can give several signed paths to the same spin target.
        std::map<int, std::vector<size_t>> by_target;
        for (size_t i = 0; i < tasks.size(); ++i) by_target[tasks[i].target_sq].push_back(i);
        std::unordered_map<int, Tensor<double, 2>> S_xpno_qno_cache;
        auto get_S_xpno_view = [&](int dom) -> const Tensor<double, 2>& {
            auto it = S_xpno_qno_cache.find(dom);
            if (it != S_xpno_qno_cache.end()) return it->second;
            auto S = tensor_overlap(
                X_xpno_ro_[canon_kl],
                subtensor_rows_and_cols(S_pao_, lmopair_to_paos_ext_[canon_kl],
                                        lmoquadruplet_to_paos_ro_[dom]),
                X_qno_ro_[dom]);
            return S_xpno_qno_cache.emplace(dom, std::move(S)).first->second;
        };

        // Keep complete R_xpno targets and stream one T_xpno per source and tile.
        // Combine identical spin orientations before the sparse G_ijmn * T_mnkl sum.
        const size_t tile = xpno_tile_capacity(ro_xpno_words(nxpno), memory_, nthread_ro_);
        auto next = by_target.begin();
        while (next != by_target.end()) {
            std::vector<int> targets;
            std::vector<Tensor<double, 1>> R_xpno;
            R_xpno.reserve(std::min(tile, by_target.size()));
            std::map<int, std::vector<std::pair<size_t, double>>> by_source;
            for (; next != by_target.end() && targets.size() < tile; ++next) {
                std::map<int, double> G;
                for (const auto i : next->second)
                    for (const auto& [sq, coeff] : tasks[i].terms) G[sq] += coeff;
                for (const auto& [sq, coeff] : G)
                    if (coeff != 0.0) by_source[sq].emplace_back(targets.size(), coeff);
                targets.push_back(next->first);
                const ROQuadSpace target(spin_quadruplets_[next->first].spin, nxpno, 0);
                R_xpno.emplace_back("RO R_xpno", target.size());
                if (target.size()) R_xpno.back().zero();
            }
            for (const auto& [sq, terms] : by_source) {
                // Eqs. (83)--(85) preserve the spin orientation. All XPNO slots
                // participate until the back-projection, even for non-square overlaps.
                const auto& meta = spin_quadruplets_[sq];
                if (!T4_packed_[sq].size()) continue;
                const auto T_xpno = xpno_tpl->run(T4_packed_[sq], get_S_xpno_view(meta.domain), meta.spin, nsomo, 0);
                if (!T_xpno.size()) continue;
                for (const auto& [t, coeff] : terms) cg::axpy(coeff, T_xpno, &R_xpno[t]);
            }
            for (size_t t = 0; t < targets.size(); ++t) {
                const int sq = targets[t];
                const auto& meta = spin_quadruplets_[sq];
                if (!R_sq[sq].size() || !R_xpno[t].size()) continue;
                const auto S = transpose_tensor(get_S_xpno_view(meta.domain), "S_qno_xpno");
                const auto R_qno = xpno_tpl->run(R_xpno[t], S, meta.spin, 0, nsomo);
                std::lock_guard<std::mutex> lock(r4_locks[static_cast<size_t>(sq) & 255]);
                cg::axpy(1.0, R_qno, &R_sq[sq]);
            }
        }
        } catch (const std::exception& e) {
            r4_error.record("RO-CCSDTQ XPNO pair " + std::to_string(canon_kl), e);
        } catch (...) {
            r4_error.record_unknown("RO-CCSDTQ XPNO");
        }
    }
    } // end omp parallel
    r4_error.rethrow_if_failed();
    report_ccsdtq_phase("XPNO ladder", phase_start, options_.get_int("PRINT"));

    // Each contribution already obeys fermionic antisymmetry and SOMO spin enforcement.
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
        Fia_energy_spin[s] = projected_fock(F_lmo_pao_spin[s]);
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

    std::array<std::vector<Tensor<double, 2>>, 3> R_iajb_spin, Rn_iajb_spin, R2_from_T4;
    std::array<std::vector<std::vector<Tensor<double, 2>>>, 3> R_iajb_buffer;
    for (int ds = 0; ds < 3; ++ds) {
        R_iajb_spin[ds].resize(n_pairs);
        R2_from_T4[ds].resize(n_pairs);
        Rn_iajb_spin[ds].resize(n_pairs);
        for (int ij = 0; ij < n_pairs; ++ij) {
            R2_from_T4[ds][ij] = Tensor<double, 2>("RO R2 from T4", n_pno_[ij], n_pno_[ij]);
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
    for (int ts = 0; ts < 4; ++ts) {
        R_iajbkc_spin[ts].resize(n_triplets);
        R3_packed_[ts].resize(n_triplets);
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            if (!active_ijk_spin_[ts][ijk]) continue;
            const int nt = n_tno_ro_[ijk];
            R3_packed_[ts][ijk] = Tensor<double, 1>("R3", ROTriplesSpace(ts, nt, nalpha_ - nbeta_).size());
        }
    }

    // The live residual from Eqs. (37)--(50) is also the Pulay error vector.
    std::vector<Tensor<double, 1>> R_sq;
    R_sq.reserve(n_sq);
    for (const auto& T : T4_packed_) R_sq.emplace_back("RO R4", T.size());

    for (int s = 0; s < 2; ++s) T_m_qno_spin_[s].resize(n_domains);

    outfile->Printf("\n  ==> Local RO-CCSDTQ <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                           Corr. Energy    Delta E    RMS R1     RMS R2     RMS R3     RMS R4     Time (s)\n");

    const int max_iteration = options_.get_int("DLPNO_MAXITER");
    // Eric Fowler (Georgia Tech) suggested 3:1 T1/T2. Generalize the
    // staggering of Matthews & Stanton (2015), Figs. 3-4, with the full
    // step last per Matthews, Mol. Phys. (2020), Sec. 2.4. One DIIS per cycle.
    JacobiSecant history;
    // Jiang Eq. (80) contains bare integrals and T3 only. Refresh this
    // source after DIIS and every T3 update (Matthews & Stanton 2015, Figs. 3-4).
    auto R1_from_T3 = R_ia_spin;
    const int singles_per_triple = t1_per_t2_ * ccsdtq_microiterations_;
    const int n_microiterations = singles_per_triple * t3_per_t4_;
    int iteration = 1;
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    double r_curr1 = 1.0, r_curr2 = 1.0, r_curr3 = 1.0, r_curr4 = 1.0;
    bool e_converged = false, r_converged = false;

    ScopedPsioFile diis_file;
    std::unique_ptr<DIISManager> disk_diis;
    DlpnoDiisGraph diis(options_.get_int("DIIS_MAX_VECS"), "dlpno_ro_lccsdtq_diis");
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < naocc; ++i) diis.add_pair(T_ia_spin_[s][i], R_ia_spin[s][i]);
    }
    for (int ds = 0; ds < 3; ++ds) {
        for (int ij = 0; ij < n_pairs; ++ij) {
            const auto [i, j] = ij_to_i_j_[ij];
            if (i_j_to_ij_strong_[i][j] == -1) continue;
            add_spin_doubles(diis, static_cast<DoubleSpinCase>(ds), ij, T_iajb_spin_[ds], R_iajb_spin[ds]);
        }
    }
    // Matthews, Mol. Phys. (2020), Sec. 2.4: lower-rank DIIS leaves the full equations intact.
    if (diis_max_rank_ >= 3) {
        for (int ts = 0; ts < 4; ++ts) {
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                if (!active_ijk_spin_[ts][ijk]) continue;
                diis.add_pair(T3_packed_[ts][ijk], R3_packed_[ts][ijk]);
            }
        }
    }
    if (extrapolate_t4_ro_) {
        for (int sq = 0; sq < n_sq; ++sq)
            if (T4_packed_[sq].size()) diis.add_pair(T4_packed_[sq], R_sq[sq]);
    }
    if (in_core_diis_ro_) {
        diis.finalize();
    } else {
        if (!psio_->open_check(PSIF_LIBDIIS)) diis_file.open(psio_, PSIF_LIBDIIS, PSIO_OPEN_NEW, false);
        disk_diis = std::make_unique<DIISManager>(
            options_.get_int("DIIS_MAX_VECS"), "RO-LCCSDTQ DIIS",
            DIISManager::RemovalPolicy::LargestError, DIISManager::StoragePolicy::OnDisk);
    }

    // Adaptive damping history persisted across macroiterations for each spin orbital/pair/triplet/quadruplet.
    // Initialized to +inf so iteration 1 takes an undamped step; subsequent updates damp a block
    // only when its RMS residual increases relative to its previous update.
    constexpr double kInfRms = std::numeric_limits<double>::infinity();
    std::array<std::vector<double>, 2> R_ia_rms = {std::vector<double>(naocc, kInfRms),
                                                   std::vector<double>(naocc, kInfRms)};
    std::array<std::vector<double>, 3> R_iajb_rms = {
        std::vector<double>(n_pairs, kInfRms), std::vector<double>(n_pairs, kInfRms),
        std::vector<double>(n_pairs, kInfRms)};
    std::array<std::vector<double>, 4> R_iajbkc_rms = {
        std::vector<double>(n_triplets, kInfRms), std::vector<double>(n_triplets, kInfRms),
        std::vector<double>(n_triplets, kInfRms), std::vector<double>(n_triplets, kInfRms)};
    std::vector<double> R_sq_rms(n_sq, kInfRms);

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
            // Project T1 into pair, triplet, and quadruplet virtual spaces
            form_projected_singles();
            // The TNO projection of singles enters R2 and higher. A singles-only
            // step uses the cached T3 -> R1 contribution (Matthews 2020, Sec. 2.4).
            if (update_t3 || (miter + 1) % t1_per_t2_ == 0) project_triples_amplitudes();

            if (update_t4) {
#pragma omp parallel for schedule(dynamic, 1)
                for (int dom_sorted = 0; dom_sorted < n_domains; ++dom_sorted) {
                    const int q_dom = sorted_quadruplets_ro_[dom_sorted];
                    const int nlmo_q = static_cast<int>(lmoquadruplet_to_lmos_ro_[q_dom].size());
                    const int nqno_q = n_qno_ro_[q_dom];
                    for (int s = 0; s < 2; ++s) {
                        T_m_qno_spin_[s][q_dom] = Tensor<double, 2>("RO T_m_qno", nlmo_q, nqno_q);
                        T_m_qno_spin_[s][q_dom].zero();
                    }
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

            // (1) Quadruples residual and Jacobi update
            timer_on("RO-DLPNO-CCSDTQ : R_sq");
            if (update_t4) {
                ro_compute_quadruples_residual(F_lmo_pao_spin, R_sq);

                // Matthews (2020), Eqs. (20)-(26), (28)-(30). Measure the
                // undamped output before DIIS. Replaying -alpha times the same
                // Jacobi increment avoids a second bank of high-rank amplitudes.
                const bool damp = dynamic_damping_ && !verify;
                double input = 0.0, fraction = 0.0;
                for (int trial = 0; trial <= int(damp); ++trial) {
                    if (damp) {
                        // Eqs. (29)-(30): feed D3^-1 R3[T4] through the existing
                        // spin-adapted T3 -> R1,R2 maps, using the idle R3 storage.
                        ro_add_t4_to_triples_residual(F_lmo_pao_spin, R_iajbkc_spin, true);
                        T3_packed_.swap(R3_packed_);
                        ro_ccsdt_compute_R_ia(R_ia_spin, R_ia_buffer);
                        ro_ccsdt_compute_R_iajb(F_lmo_pao_spin, R_iajb_spin, Rn_iajb_spin, R_iajb_buffer, true);
                        T3_packed_.swap(R3_packed_);
                        // Add the direct Q4,2 numerator. The first lower step may
                        // already have built it for this input T4 (Jiang Eq. 93).
                        if (trial || miter < t1_per_t2_) {
                            for (auto& spin : R2_from_T4)
                                for (auto& R : spin) R.zero();
                            ro_add_t4_to_doubles_residual(R2_from_T4, R_iajb_buffer);
                        }
                        for (int ds = 0; ds < 3; ++ds)
                            for (int ij = 0; ij < n_pairs; ++ij)
                                cg::axpy(1.0, R2_from_T4[ds][ij], &R_iajb_spin[ds][ij]);
                        const double A = partial_energy(R_ia_spin, R_iajb_spin, Fia_energy_spin);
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
    #pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr4)
                    for (int sq = 0; sq < n_sq; ++sq) {
                        const auto& meta = spin_quadruplets_[sq];
                        const QuadrupleSpinCase qs = meta.spin;
                        const int q_dom = meta.domain;
                        const auto& occ = meta.occ;
                        const auto spins = quad_spin_slots(qs);
                        const int nqno = n_qno_ro_[q_dom];
                        if (R_sq[sq].size() == 0) continue;

                        // Weighted representatives reproduce the dense norm. Keep the
                        // original q^4 normalization, including forbidden virtual tuples.
                        const double nqno_sq = static_cast<double>(nqno) * nqno;
                        const double rms = std::sqrt(cg::dot(R_sq[sq], R_sq[sq])) / nqno_sq;
                        if (verify) {
                            r_curr4 = std::max(r_curr4, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                            continue;
                        }
                        const double alpha = (std::fabs(rms) > std::fabs(R_sq_rms[sq])) ? quadruples_damping_ratio_ro_ : 0.0;
                        const double step = damp ? (trial ? -fraction : 1.0) : 1.0 - alpha;
                        const double f_occ_sum = (*F_lmo_spin[spins[0]])(occ[0], occ[0]) +
                                                 (*F_lmo_spin[spins[1]])(occ[1], occ[1]) +
                                                 (*F_lmo_spin[spins[2]])(occ[2], occ[2]) +
                                                 (*F_lmo_spin[spins[3]])(occ[3], occ[3]);
                        // As in the noncanonical (Q) update (Eq. (62)), the Jacobi
                        // denominator is invariant under equal-spin virtual permutations.
                        // T <- T - (1-alpha) R / (sum f_aa - sum f_ii) in the ordered basis.
                        const ROQuadSpace space(qs, nqno, nsomo);
                        auto* T = T4_packed_[sq].data();
                        const auto* R = R_sq[sq].data();
                        bool finite = std::isfinite(rms) && std::isfinite(alpha) && std::isfinite(f_occ_sum);
                        space.ordered([&](size_t idx, int a, int b, int c, int d) {
                            const double denom = ROQuadSpace::element(F_qno_spin_[spins[0]][q_dom], a, a) - f_occ_sum +
                                                 ROQuadSpace::element(F_qno_spin_[spins[1]][q_dom], b, b) +
                                                 ROQuadSpace::element(F_qno_spin_[spins[2]][q_dom], c, c) +
                                                 ROQuadSpace::element(F_qno_spin_[spins[3]][q_dom], d, d);
                            if (std::fabs(denom) > 1.0e-14) T[idx] -= step * R[idx] / denom;
                            finite = finite && std::isfinite(denom) && std::isfinite(T[idx]);
                        });
                        if (!finite) {
                            r_curr4 = std::numeric_limits<double>::infinity();
                            continue;
                        }

                        R_sq_rms[sq] = rms;
                        r_curr4 = std::max(r_curr4, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                    }
                }
            }
            timer_off("RO-DLPNO-CCSDTQ : R_sq");
            if (!std::isfinite(r_curr4)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDTQ R_sq residual or update.");

            // (2) Triples residual (CCSDT + T4 -> R3) and Jacobi update
            timer_on("RO-DLPNO-CCSDTQ : R_iajbkc");
            if (update_t3) {
                ro_add_t4_to_triples_residual(F_lmo_pao_spin, R_iajbkc_spin);

                r_curr3 = 0.0;
#pragma omp parallel reduction(max : r_curr3)
                {
                    DlpnoRoTripletUpdateGraph t3_upd_tpl;
#pragma omp for schedule(dynamic, 1)
                for (int ijk_sorted = 0; ijk_sorted < n_triplets; ++ijk_sorted) {
                    const int ijk = sorted_triplets_ro_[ijk_sorted];
                    const auto [i, j, k] = ijk_to_i_j_k_ro_[ijk];
                    const int ntno = n_tno_ro_[ijk];
                    const int ntno_alpha = ntno - nsomo;

                    for (const TripleSpinCase spin : kTripleSpins) {
                        const int ts = static_cast<int>(spin);
                        if (!active_ijk_spin_[ts][ijk]) continue;
                        const auto spins = get_spin_triple(spin);
                        const int s0 = static_cast<int>(spins[0]);
                        const int s1 = static_cast<int>(spins[1]);
                        const int s2 = static_cast<int>(spins[2]);
                        const ROTriplesSpace space(ts, ntno, nsomo);
                        auto T3 = ro_triples_block(ts, ijk);
                        auto R3 = space.expand(R3_packed_[ts][ijk]);
                        const double rms = tensor_rms(R3);
                        if (verify) {
                            r_curr3 = std::max(r_curr3, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                            continue;
                        }
                        const double alpha =
                            (std::fabs(rms) > std::fabs(R_iajbkc_rms[ts][ijk])) ? quadruples_damping_ratio_ro_ : 0.0;
                        const double inv_scale = 1.0 / (1.0 - alpha);
                        const double F_ijk =
                            (*F_lmo_spin[s0])(i, i) + (*F_lmo_spin[s1])(j, j) + (*F_lmo_spin[s2])(k, k);
                        const double f_occ_third = F_ijk / 3.0;
                        const auto& Fa = F_tno_spin_[s0][ijk];
                        const auto& Fb = F_tno_spin_[s1][ijk];
                        const auto& Fc = F_tno_spin_[s2][ijk];
                        const int a_end = (spins[0] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int b_end = (spins[1] == SpinCase::Alpha) ? ntno_alpha : ntno;
                        const int c_end = (spins[2] == SpinCase::Alpha) ? ntno_alpha : ntno;

                        RuntimeTensor<double> ea("e0", {static_cast<size_t>(ntno)});
                        RuntimeTensor<double> eb("e1", {static_cast<size_t>(ntno)});
                        RuntimeTensor<double> ec("e2", {static_cast<size_t>(ntno)});
                        bool finite_e = std::isfinite(rms) && std::isfinite(inv_scale);
                        double min_a = std::numeric_limits<double>::infinity();
                        double min_b = std::numeric_limits<double>::infinity();
                        double min_c = std::numeric_limits<double>::infinity();
                        for (int a = 0; a < ntno; ++a) {
                            const double da = (a < a_end) ? (Fa(a, a) - f_occ_third) : 1.0;
                            const double db = (a < b_end) ? (Fb(a, a) - f_occ_third) : 1.0;
                            const double dc = (a < c_end) ? (Fc(a, a) - f_occ_third) : 1.0;
                            finite_e = finite_e && std::isfinite(da) && std::isfinite(db) && std::isfinite(dc);
                            min_a = std::min(min_a, da);
                            min_b = std::min(min_b, db);
                            min_c = std::min(min_c, dc);
                            ea(a) = da * inv_scale;
                            eb(a) = db * inv_scale;
                            ec(a) = dc * inv_scale;
                        }
                        if (!finite_e) {
                            r_curr3 = std::numeric_limits<double>::infinity();
                            continue;
                        }
                        if (min_a + min_b + min_c > 1.0e-12) {
                            t3_upd_tpl.run(R3, ea, eb, ec, T3);
                        } else {
                            for (int a = 0; a < a_end; ++a) {
                                const double f_a = Fa(a, a);
                                for (int b = 0; b < b_end; ++b) {
                                    const double f_ab = f_a + Fb(b, b);
                                    for (int c = 0; c < c_end; ++c) {
                                        const double denom = f_ab + Fc(c, c) - F_ijk;
                                        if (std::fabs(denom) > 1.0e-14) {
                                            T3(a, b, c) -=
                                                (1.0 - alpha) * R3(a, b, c) / denom;
                                        }
                                    }
                                }
                            }
                        }
                        antisymmetrize_ro_t3(T3, spin);
                        triples_spin_enforcer(T3, spin, i, j, k);
                        space.transform<false>(T3, T3_packed_[ts][ijk]);
                        R_iajbkc_rms[ts][ijk] = rms;
                        r_curr3 = std::max(r_curr3, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                    }
                }
                } // end omp parallel
            }
            timer_off("RO-DLPNO-CCSDTQ : R_iajbkc");
            if (!std::isfinite(r_curr3)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDTQ R_iajbkc residual or update.");

            // (3) Doubles residual (CCSDT + T4 -> R2) and Jacobi update
            if ((miter + 1) % t1_per_t2_ == 0) {
                timer_on("RO-DLPNO-CCSDTQ : R_iajb");
                // Start from the full non-Brillouin RO-DLPNO-CCSDT doubles residual.
                RO_DLPNOCCSDT::ro_ccsdt_compute_R_iajb(F_lmo_pao_spin, R_iajb_spin, Rn_iajb_spin, R_iajb_buffer);
                // Only Eq. (93) stays fixed between the T4 update and macroiteration DIIS.
                // Seed Eq. (93) after DIIS and refresh whenever T4 changes.
                if (!reuse_trial && (miter + 1 == t1_per_t2_ || update_t4)) {
                    auto phase_start = std::chrono::steady_clock::now();
                    for (auto& spin : R2_from_T4)
                        for (auto& block : spin) block.zero();
                    ro_add_t4_to_doubles_residual(R2_from_T4, R_iajb_buffer);
                    report_ccsdtq_phase("T4 -> R2", phase_start, options_.get_int("PRINT"));
                }
                for (const auto spin : kDoubleSpins) {
                    const int ds = static_cast<int>(spin);
#pragma omp parallel for schedule(static)
                    for (int ij = 0; ij < n_pairs; ++ij)
                        cg::axpy(1.0, R2_from_T4[ds][ij], &R_iajb_spin[ds][ij]);
                    double_spin_enforcer(R_iajb_spin[ds], spin);
                }

                r_curr2 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr2)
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
                        if (verify) {
                            r_curr2 = std::max(r_curr2, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                            continue;
                        }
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
                        r_curr2 = std::max(r_curr2, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                    }
                }
                for (const DoubleSpinCase ds_enum : kDoubleSpins) {
                    double_spin_enforcer(T_iajb_spin_[static_cast<int>(ds_enum)], ds_enum);
                }
                restore_srolmp2_weak_amplitudes();
                timer_off("RO-DLPNO-CCSDTQ : R_iajb");
                if (!std::isfinite(r_curr2)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDTQ R_iajb residual or update.");
            }

            // (4) Singles residual (CCSDT; no direct T4 -> R1) and Jacobi update
            timer_on("RO-DLPNO-CCSDTQ : R_ia");
            RO_DLPNOCCSD::compute_R_ia(R_ia_spin, R_ia_buffer);
            if (miter == 0 || update_t3) ro_ccsdt_compute_R_ia(R1_from_T3, R_ia_buffer);
            for (int s = 0; s < 2; ++s)
                for (int i = 0; i < naocc; ++i) cg::axpy(1.0, R1_from_T3[s][i], &R_ia_spin[s][i]);

            r_curr1 = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : r_curr1)
            for (int i = 0; i < naocc; ++i) {
                const int ii = i_j_to_ij_[i][i];
                const int alpha_virtual_end = n_pno_[ii] - nsomo;
                for (const SpinCase sigma : kSpins) {
                    const int s = static_cast<int>(sigma);
                    if (sigma == SpinCase::Beta && i >= nbocc) continue;

                    const double rms = tensor_rms(R_ia_spin[s][i]);
                    if (verify) {
                        r_curr1 = std::max(r_curr1, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                        continue;
                    }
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
                    r_curr1 = std::max(r_curr1, std::isfinite(rms) ? rms : std::numeric_limits<double>::infinity());
                }
            }
            for (const SpinCase sigma : kSpins) spin_enforcer(T_ia_spin_[static_cast<int>(sigma)], sigma);
            timer_off("RO-DLPNO-CCSDTQ : R_ia");
            if (!std::isfinite(r_curr1)) throw PSIEXCEPTION("Nonfinite RO-DLPNO-CCSDTQ R_ia residual or update.");
        }

        if (verify) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3, r_curr4});
            const double tolerance = options_.get_double("R_CONVERGENCE");
            outfile->Printf("    RO-DLPNO-CCSDTQ final-state maximum RMS = %.3e\n", residual);
            if (residual < tolerance) break;
            if (iteration > max_iteration)
                throw ConvergenceError<int>("RO-DLPNO-CCSDTQ", max_iteration, tolerance, residual, __FILE__, __LINE__);
            r_converged = false;
            continue;
        }

        auto phase_start = std::chrono::steady_clock::now();
        // Chunked DIIS over T1, strong-pair small-space T2, active T3, and optional T4.
        // Large-space T2 is lifted after DIIS solely for the completed energy.
        // Pulay DIIS: in-core ComputeGraph DIIS on T1--T3 and packed T4 when memory permits,
        // chunked OnDisk DIIS fallback otherwise.
        if (disk_diis)
            ccsdt_diis_step(diis, disk_diis, iteration);
        else
            diis.step();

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
        report_ccsdtq_phase("DIIS and spin enforcement", phase_start, options_.get_int("PRINT"));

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
        if (!(e_converged && r_converged) && iteration > max_iteration) {
            const double residual = std::max({r_curr1, r_curr2, r_curr3, r_curr4});
            throw ConvergenceError<int>("RO-DLPNO-CCSDTQ", max_iteration,
                                        options_.get_double(r_converged ? "E_CONVERGENCE" : "R_CONVERGENCE"),
                                        r_converged ? std::abs(e_curr - e_prev) : residual, __FILE__, __LINE__);
        }
    }
}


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
    extrapolate_t4_ro_ = diis_max_rank_ >= 4 && options_.get_bool("EXTRAPOLATE_T4");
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

    // The iterative (Q) guess (Eq. (62)) is the last dense generation.
    // Convert one block at a time before allocating the full CCSDTQ intermediates.
    T4_packed_.clear();
    T4_packed_.reserve(spin_quadruplets_.size());
    for (size_t sq = 0; sq < spin_quadruplets_.size(); ++sq) {
        const auto& meta = spin_quadruplets_[sq];
        const ROQuadSpace space(meta.spin, n_qno_ro_[meta.domain], nalpha_ - nbeta_);
        T4_packed_.emplace_back("RO T4", space.size());
        space.project(T_sq_ro_[sq], T4_packed_.back());
        T_sq_ro_[sq] = Tensor<double, 4>("RO T4", 0, 0, 0, 0);
    }
    T_sq_ro_.clear();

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
        T4_packed_.clear();
        for (auto& R : R3_packed_) R.clear();
        timer_off("RO-DLPNO-CCSDTQ : RO-LCCSDTQ iterations");
    } catch (...) {
        T4_packed_.clear();
        for (auto& R : R3_packed_) R.clear();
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
    set_scalar_variable("Q CORRECTION ENERGY", e_ccsdtq_total - variables_.at("CCSDT TOTAL ENERGY"));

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
    const double ccsdtq_minus_ccsdt = total_energy - variables_.at("CCSDT TOTAL ENERGY");
    const double ccsdtq_minus_ccsdt_q = total_energy - variables_.at("CCSDT(Q) TOTAL ENERGY");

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
