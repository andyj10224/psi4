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

#ifndef PSI4_SRC_DLPNO_H_
#define PSI4_SRC_DLPNO_H_

#include "sparse.h"

#include "psi4/libmints/wavefunction.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/typedefs.h"
#include "psi4/libmints/vector.h"
#include "psi4/libfock/jk.h"
#include "psi4/libqt/qt.h"
#include "psi4/libpsio/psio.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/psifiles.h"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <cstddef>
#include <exception>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <functional>
#include <limits>
#include <cmath>
#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "Einsums/ComputeGraph.hpp"
#include "Einsums/Tensor.hpp"
#include "Einsums/TensorIO.hpp"
#include "Einsums/LinearAlgebra.hpp"

namespace psi {
class DIISManager;
namespace dlpno {

enum class DLPNOMethod { MP2, CCSD, CCSD_T, CCSDT, CCSDT_Q, CCSDTQ };

inline bool compare_pair_energy(const std::pair<int, double>& a, const std::pair<int, double>& b) {
    return std::fabs(a.second) > std::fabs(b.second);
}

/// Flatten an occupied-orbital triplet into a dense, size-safe lookup key.
/// Shared by the triples and quadruples implementations so unity builds do not
/// define two same-named anonymous-namespace helpers in one translation unit.
inline size_t triplet_key(int i, int j, int k, size_t nocc) {
    return (static_cast<size_t>(i) * nocc + j) * nocc + k;
}

/// Read the triplet or quadruplet index without inserting screened domains in a shared map.
inline int domain_index(const std::unordered_map<size_t, int>& domains, size_t key) {
    const auto it = domains.find(key);
    return it == domains.end() ? -1 : it->second;
}

constexpr double BYTES_TO_GIB = 1.0 / (size_t{1} << 30);
constexpr double DOUBLES_TO_GIB = sizeof(double) * BYTES_TO_GIB;

/// Maximum number of doubles in one Psi4 Vector used as a DLPNO DIIS item.
/// Keeping chunks at 1 GiB avoids the signed-int Vector dimension limit and
/// prevents PyDIIS from loading multi-gigabyte logical vectors contiguously.
constexpr size_t DLPNO_DIIS_CHUNK_WORDS = size_t{1} << 27;
static_assert(DLPNO_DIIS_CHUNK_WORDS <= static_cast<size_t>(std::numeric_limits<int>::max()),
              "A DLPNO DIIS chunk must fit in one Psi4 Vector.");

/// Optimize a symbolic per-thread DLPNO ComputeGraph ONCE at construction time.
/// Applies only extent-polymorphic CPU passes (optional DenominatorFusion + PermuteFusion +
/// Materialization + FreeInsertion). Fixed-extent resource passes (GEMMBatching, MemoryPlanning)
/// are intentionally omitted here because each domain rebinds distinct (naux, nlmo, npno) extents.
inline void optimize_dlpno_symbolic_graph(einsums::compute_graph::Graph& graph,
                                          bool with_denominator_fusion = false) {
    namespace cg = einsums::compute_graph;
    if (with_denominator_fusion) {
        graph.apply<cg::passes::DenominatorFusion>();
    }
    graph.apply<cg::passes::PermuteFusion>();
    graph.apply<cg::passes::Materialization>();
    // Symbolic placeholders have unit extent at capture. Apply the lifetime pass
    // even to apparently tiny scratch (Turney, ComputeGraph review, item 4).
    graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
}

/// Lightweight reusable base for physically named per-thread symbolic DLPNO ComputeGraphs.
/// Subclasses declare 1-extent interface placeholders, capture operations once in their
/// constructor, annotate symbolic dimension names, call finalize_symbolic(...), and
/// invoke execute_bound(...) inside OpenMP domain loops with zero per-domain capture cost.
struct DlpnoSymbolicGraph {
    einsums::compute_graph::Graph graph;

    explicit DlpnoSymbolicGraph(std::string name) : graph(std::move(name)) {}

    void finalize_symbolic(bool with_denominator_fusion = false) {
        optimize_dlpno_symbolic_graph(graph, with_denominator_fusion);
    }

    // Bind the spin sum only on graphs captured with a shared density.
    template <typename... Args>
    void execute_with_density(const einsums::Tensor<double, 1>* density, Args&&... args) {
        if (density) execute_bound("density_q", *density, std::forward<Args>(args)...);
        else execute_bound(std::forward<Args>(args)...);
    }

    template <typename... Args>
    void execute_bound(Args&&... args) {
        graph.clear_bindings();
        graph.bind(std::forward<Args>(args)...);
        graph.execute();
    }
};

/// Transpose a rank-2 einsums::Tensor<double, 2> into a new contiguous einsums::Tensor<double, 2>.
inline einsums::Tensor<double, 2> transpose_tensor(const einsums::Tensor<double, 2>& A, const std::string& name = "T") {
    einsums::Tensor<double, 2> out(name, A.dim(1), A.dim(0));
    if (A.size() > 0) {
        einsums::compute_graph::permute("ba <- ab", 0.0, &out, 1.0, A);
    }
    return out;
}

/// Checked size_t arithmetic helpers for peak memory preflight estimates.
inline size_t checked_mul_size(size_t a, size_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<size_t>::max() / b) {
        throw PSIEXCEPTION("DLPNO memory estimate overflowed size_t.");
    }
    return a * b;
}

inline size_t checked_add_size(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw PSIEXCEPTION("DLPNO memory estimate overflowed size_t.");
    }
    return a + b;
}

struct EtnTensorStore;

// Stationary right-hand intermediates of Eqs. (101)-(109) for one Lambda solve.
// Each triplet is owned by one worker per sweep. Fill the selected blocks on
// the first visit, after T has converged. Adjoint sources always stay local.
template <size_t Spins>
struct Lambda3Intermediates {
    template <typename T>
    using SpinBlocks = std::conditional_t<Spins == 1, T, std::array<std::array<T, Spins>, Spins>>;
    using Particle = SpinBlocks<std::array<einsums::Tensor<double, 3>, 3>>;
    using Hole = SpinBlocks<std::array<einsums::Tensor<double, 2>, 6>>;
    using Ladder = std::array<einsums::Tensor<double, 4>, Spins == 1 ? 1 : 3>;  // RHF or AA, BB, AB
    struct Ring {
        using Positions = std::array<einsums::Tensor<double, 3>, 3>;
        std::array<Positions, Spins> direct, exchange;
        std::array<Positions, Spins == 1 ? 0 : 2> same_spin;
    };
    struct Block {
        Hole ljck;
        std::array<einsums::Tensor<double, 2>, Spins> ad;
        std::array<std::array<einsums::Tensor<double, 1>, 3>, Spins> li;
        std::array<std::array<einsums::Tensor<double, 2>, 3>, Spins> lmjk;
        std::array<std::array<einsums::Tensor<double, 2>, 2>, Spins == 1 ? 0 : 2> lmjk_mix;
        std::unique_ptr<Ring> ring;
        std::unique_ptr<Particle> dbck;
        std::unique_ptr<Ladder> ladder;
        size_t chi_offset = 0;  // first double in the reserved ETN entry
        int chi_rank = 0;       // zero unless this triplet spills
        bool ready = false;
    };
    std::vector<std::unique_ptr<Block>> blocks;
    size_t retained_ladders = 0;
    size_t disk_ladders = 0, disk_words = 0;
    std::unique_ptr<EtnTensorStore> chi_store;

    void open_chi(const std::string& path);
    void write_chi(int ijk, const Ladder& chi);
    void read_chi(int ijk, int v, Ladder& chi) const;
    void finish_chi(int threads);
    // Estimate the saving per spin block in seconds. The two contractions
    // cost about 2 v^4 (naux + nocc^2) flops. Each stored spin block needs
    // one write and one read per subsequent visit. AA, BB and AB scale both
    // costs equally. Use conservative local scratch estimates for this trial.
    static double chi_saving(size_t v, size_t naux, size_t nocc, int workers, int maxiter) {
        const int reuse = std::min(10, maxiter) - 1;
        if (reuse <= 0 || !v || !naux) return 0.0;
        const double elements = static_cast<double>(v) * v * v * v;
        const double bytes = elements * sizeof(double);
        const double flops = 2.0 * elements * (naux + static_cast<double>(nocc) * nocc);
        const double rebuild = flops / (20.0e9 * std::max(1, workers));
        const double read = 0.00025 + bytes / 1.25e9;
        const double write = 0.00025 + bytes / 0.8e9;
        return reuse * (rebuild - read) - write;
    }

    size_t plan_spill(size_t available, size_t scratch, int threads, const std::vector<int>& order,
                      const std::vector<int>& ranks, const SparseMap& domains,
                      const std::vector<einsums::Tensor<double, 2>>& q_io, int maxiter);

    // Give small blocks priority across all strong triplets before admitting
    // rings, particle rho and finally the four-virtual ladder. A triplet can
    // retain a prefix of these groups. The rest use the same local builders.
    // Include lookup and tensor objects in the 10% cap and the 90% peak limit.
    size_t plan(size_t memory, size_t peak_words, const std::vector<int>& order, const std::vector<uint8_t>& weak,
                const std::vector<int>& ranks, const SparseMap& domains,
                int threads, size_t ladder_budget, size_t scratch,
                const std::vector<einsums::Tensor<double, 2>>& q_io, int maxiter) {
        const size_t limit = static_cast<size_t>(0.9 * memory / sizeof(double));
        if (!peak_words || peak_words >= limit) return 0;
        const size_t budget = std::min(limit - peak_words, memory / (10 * sizeof(double)));
        size_t words = checked_mul_size(order.size(), sizeof(std::unique_ptr<Block>)) / sizeof(double);
        if (words >= budget) return 0;

        for (const int ijk : order) {
            if (weak[ijk] || ranks[ijk] <= 0) continue;
            const size_t v = ranks[ijk], o = domains[ijk].size();
            const size_t hole = checked_mul_size(6 * Spins * Spins * v, o);
            const size_t fock = checked_mul_size(Spins, checked_add_size(checked_mul_size(v, v), checked_mul_size(3, o)));
            const size_t lmjk = checked_mul_size(Spins == 1 ? 3 : 10, checked_mul_size(o, o));
            const size_t cost = checked_add_size((sizeof(Block) + sizeof(double) - 1) / sizeof(double),
                                                 checked_add_size(hole, checked_add_size(fock, lmjk)));
            if (cost > budget - words) continue;
            if (blocks.empty()) blocks.resize(order.size());
            blocks[ijk] = std::make_unique<Block>();
            words += cost;
        }
        if (blocks.empty()) return 0;
        for (const int ijk : order) {
            if (!blocks[ijk]) continue;
            const size_t v = ranks[ijk], o = domains[ijk].size();
            const size_t cost = checked_add_size(sizeof(Ring) / sizeof(double),
                                                 checked_mul_size(checked_mul_size(Spins == 1 ? 6 : 18, o), v * v));
            if (cost > budget - words) continue;
            blocks[ijk]->ring = std::make_unique<Ring>();
            words += cost;
        }
        for (const int ijk : order) {
            if (!blocks[ijk] || !blocks[ijk]->ring) continue;
            const size_t v = ranks[ijk];
            const size_t cost = checked_add_size(sizeof(Particle) / sizeof(double),
                                                 checked_mul_size(3 * Spins * Spins * v, v * v));
            if (cost > budget - words) continue;
            blocks[ijk]->dbck = std::make_unique<Particle>();
            words += cost;
        }
        // Only after all particle rho candidates have been considered. Test
        // against the remaining words before forming the quartic product.
        constexpr size_t spin_blocks = std::tuple_size_v<Ladder>;
        constexpr size_t metadata = (sizeof(Ladder) + sizeof(double) - 1) / sizeof(double);
        for (const int ijk : order) {
            if (!blocks[ijk] || !blocks[ijk]->dbck) continue;
            const size_t v2 = checked_mul_size(ranks[ijk], ranks[ijk]);
            const size_t remaining = std::min(budget - words, ladder_budget);
            if (remaining <= metadata || v2 > (remaining - metadata) / spin_blocks / v2) continue;
            blocks[ijk]->ladder = std::make_unique<Ladder>();
            const size_t cost = metadata + spin_blocks * v2 * v2;
            ladder_budget -= cost;
            words += cost;
            ++retained_ladders;
        }
        if (scratch && maxiter > 1)
            words += plan_spill(budget - words, scratch, threads, order, ranks, domains, q_io, maxiter);
        return words;
    }

    Block& get(int ijk, Block& scratch) const {
        return !blocks.empty() && blocks[ijk] ? *blocks[ijk] : scratch;
    }
};

// Additional double storage for a DIIS vector of independent amplitudes.
// Einsums DiisAccelerator recycles the oldest (T,R) snapshot. Psi4 disk DIIS
// packs one (T,R) pair and loads at most two chunks for a residual dot product.
inline size_t diis_memory_words(size_t words, int max_vecs, bool disk = false) {
    if (max_vecs < 2 || !words) return 0;
    const size_t k = max_vecs;
    const size_t vectors = disk ? checked_add_size(words, std::min(words, DLPNO_DIIS_CHUNK_WORDS))
                                : checked_mul_size(k, words);
    // Cached inner products, augmented Pulay matrix, right-hand side and pivots.
    const size_t solve = checked_add_size(checked_mul_size(k, k + 1) / 2, checked_mul_size(k + 1, k + 3));
    return checked_add_size(checked_mul_size(2, vectors), solve);
}

// Project locally, then lock only the destination of the adjoint accumulation.
// The singles/doubles and triples solvers own separate pools.
#ifdef _OPENMP
struct StripedOmpLocks {
    std::array<std::mutex, 64> locks;
    std::mutex& for_ptr(const void* target) {
        return locks[(reinterpret_cast<std::uintptr_t>(target) >> 6) % locks.size()];
    }
};
#endif

/// RAII guard ensuring a PSIO unit opened for DLPNO scratch is closed cleanly on every exit path.
struct ScopedPsioFile {
    std::shared_ptr<PSIO> psio;
    size_t unit = 0;
    bool keep_on_close = false;
    bool active = false;

    ScopedPsioFile() = default;
    ScopedPsioFile(std::shared_ptr<PSIO> p, size_t u, int status, bool keep = false)
        : psio(std::move(p)), unit(u), keep_on_close(keep) {
        psio->open(unit, status);
        active = true;
    }
    ~ScopedPsioFile() {
        try {
            close(keep_on_close);
        } catch (...) {
        }
    }

    ScopedPsioFile(const ScopedPsioFile&) = delete;
    ScopedPsioFile& operator=(const ScopedPsioFile&) = delete;

    void open(std::shared_ptr<PSIO> p, size_t u, int status, bool keep = false) {
        close(keep_on_close);
        psio = std::move(p);
        unit = u;
        keep_on_close = keep;
        psio->open(unit, status);
        active = true;
    }

    void close(bool keep) {
        if (active && psio) {
            if (psio->open_check(unit)) psio->close(unit, keep ? 1 : 0);
            active = false;
        }
    }
};

/// Thread-safe first-error capture for OpenMP parallel regions so exceptions never escape a worker.
struct OmpFirstError {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::string message;

    bool has_error() const { return failed.load(std::memory_order_relaxed); }

    void record(const std::string& context, const std::exception& e) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failed.exchange(true, std::memory_order_relaxed)) {
            message = context + ": " + e.what();
        }
    }

    void record_message(const std::string& msg) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failed.exchange(true, std::memory_order_relaxed)) {
            message = msg;
        }
    }

    void record_unknown(const std::string& context) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failed.exchange(true, std::memory_order_relaxed)) {
            message = context + ": unknown exception";
        }
    }

    void rethrow_if_failed() const {
        if (failed.load(std::memory_order_relaxed)) {
            throw PSIEXCEPTION(message);
        }
    }
};

/// Reusable per-thread symbolic ComputeGraph for closed-shell and open-shell T1-dressing
/// of local pair DF integrals (Jiang 2024 Eqs. 91--92; Jiang & Toth Eqs. 1, 3):
///   q_ok(Q,k)   += Qma(Q,k,a) t_i(a)
///   q_ov_o(Q,a) -= q_ok(Q,k) T_n(k,a) - Qab(Q,a,b) t_i(b).
struct CcsdT1DressDfGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> Qma{"Qma", 1, 1, 1};
    einsums::Tensor<double, 3> Qab{"Qab", 1, 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 1> t_i{"t_i", 1};
    einsums::Tensor<double, 2> q_ok{"q_ok", 1, 1};
    einsums::Tensor<double, 2> q_ov_o{"q_ov_o", 1, 1};

    CcsdT1DressDfGraph() : DlpnoSymbolicGraph("ccsd_t1_dress_df_integrals") {
        namespace cg = einsums::compute_graph;
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("Qk <- Qka ; a", 1.0, &q_ok, 1.0, Qma, t_i);
            cg::einsum("Qa <- Qk ; ka", 1.0, &q_ov_o, -1.0, q_ok, T_n);
            cg::einsum("Qa <- Qab ; b", 1.0, &q_ov_o, 1.0, Qab, t_i);
        }
        graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
        graph.annotate_dims(Qab, {"naux", "npno", "npno"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(t_i, {"npno"});
        graph.annotate_dims(q_ok, {"naux", "nlmo"});
        graph.annotate_dims(q_ov_o, {"naux", "npno"});
        finalize_symbolic(false);
    }

    void run(const einsums::Tensor<double, 3>& qma, const einsums::Tensor<double, 3>& qab,
             const einsums::Tensor<double, 2>& tn, einsums::Tensor<double, 1>& ti,
             einsums::Tensor<double, 2>& qok, einsums::Tensor<double, 2>& qovo) {
        execute_bound("Qma", qma, "Qab", qab, "T_n", tn, "t_i", ti, "q_ok", qok, "q_ov_o", qovo);
    }
};

/// Jiang Eqs. 99--101 and their ROHF counterparts. Both spins use the same
/// Coulomb density (including multiplicity), with separate exchange amplitudes.
struct CcsdT1FockGraph : DlpnoSymbolicGraph {
    bool diag_pair = false;
    einsums::Tensor<double, 3> Qma{"Qma", 1, 1, 1};
    einsums::Tensor<double, 3> Qab{"Qab", 1, 1, 1};
    einsums::Tensor<double, 1> density_q{"density_q", 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> Fkc_bar{"Fkc_bar", 1, 1};
    einsums::Tensor<double, 2> Fab_bar{"Fab_bar", 1, 1};
    einsums::Tensor<double, 2> i_Qa{"i_Qa", 1, 1};
    einsums::Tensor<double, 2> i_Qk{"i_Qk", 1, 1};
    einsums::Tensor<double, 1> Fai_bar{"Fai_bar", 1};

    explicit CcsdT1FockGraph(bool is_diag)
        : DlpnoSymbolicGraph(is_diag ? "ccsd_t1_fock_diag" : "ccsd_t1_fock_offdiag"),
          diag_pair(is_diag) {
        namespace cg = einsums::compute_graph;
        auto& qkm = graph.scratch<double, 3>("fock_qkm", 1, 1, 1);
        auto& lam_qam = graph.scratch<double, 3>("fock_qam", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ka <- q ; qka", 1.0, &Fkc_bar, 1.0, density_q, Qma);
            cg::einsum("ab <- q ; qab", 1.0, &Fab_bar, 1.0, density_q, Qab);
            cg::einsum("Qkm <- Qke ; me", 0.0, &qkm, 1.0, Qma, T_n);
            cg::einsum("kc <- Qkm ; Qmc", 1.0, &Fkc_bar, -1.0, qkm, Qma);
            cg::einsum("Qam <- Qae ; me", 0.0, &lam_qam, 1.0, Qab, T_n);
            cg::einsum("ab <- Qam ; Qmb", 1.0, &Fab_bar, -1.0, lam_qam, Qma);
            if (diag_pair) {
                cg::einsum("a <- q ; qa", 1.0, &Fai_bar, 1.0, density_q, i_Qa);
                cg::einsum("a <- Qam ; Qm", 1.0, &Fai_bar, -1.0, lam_qam, i_Qk);
            }
        }
        graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
        graph.annotate_dims(Qab, {"naux", "npno", "npno"});
        graph.annotate_dims(density_q, {"naux"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(Fkc_bar, {"nlmo", "npno"});
        graph.annotate_dims(Fab_bar, {"npno", "npno"});
        if (diag_pair) {
            graph.annotate_dims(i_Qa, {"naux", "npno"});
            graph.annotate_dims(i_Qk, {"naux", "nlmo"});
            graph.annotate_dims(Fai_bar, {"npno"});
        }
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for the CCSD beta_ijkl (oooo) intermediate
/// (Jiang 2024 Eq. 82; Jiang & Toth Eq. 13), aliasing-safe across diagonal & off-diagonal pairs.
struct CcsdBetaOoooGraph : DlpnoSymbolicGraph {
    bool same_qok = false;
    einsums::Tensor<double, 2> q_ik{"q_ik", 1, 1};
    einsums::Tensor<double, 2> q_jk{"q_jk", 1, 1};
    einsums::Tensor<double, 3> Qma{"Qma", 1, 1, 1};
    einsums::Tensor<double, 2> T2{"T2", 1, 1};
    einsums::Tensor<double, 2> beta{"beta", 1, 1};

    CcsdBetaOoooGraph(bool same_q, double t2_prefactor)
        : DlpnoSymbolicGraph(same_q ? "ccsd_beta_oooo_diag" : "ccsd_beta_oooo_offdiag"),
          same_qok(same_q) {
        namespace cg = einsums::compute_graph;
        auto& Qma_T = graph.scratch<double, 3>("beta_Qma_T", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            if (same_qok) {
                cg::einsum("kl <- Qk ; Ql", 0.0, &beta, 1.0, q_ik, q_ik);
            } else {
                cg::einsum("kl <- Qk ; Ql", 0.0, &beta, 1.0, q_ik, q_jk);
            }
            cg::einsum("Qkd <- Qkc ; cd", 0.0, &Qma_T, 1.0, Qma, T2);
            cg::einsum("kl <- Qkd ; Qld", 1.0, &beta, t2_prefactor, Qma_T, Qma);
        }
        graph.annotate_dims(q_ik, {"naux", "nlmo"});
        if (!same_qok) graph.annotate_dims(q_jk, {"naux", "nlmo"});
        graph.annotate_dims(Qma, {"naux", "nlmo", "npno"});
        graph.annotate_dims(T2, {"npno", "npno"});
        graph.annotate_dims(beta, {"nlmo", "nlmo"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD gamma local terms (Eqs. 83a--b / 14a--b).
struct CcsdGammaLocalGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> J_ijmb{"J_ijmb", 1, 1};
    einsums::Tensor<double, 2> S_ki_ii{"S_ki_ii", 1, 1};
    einsums::Tensor<double, 1> T_i{"T_i", 1};
    einsums::Tensor<double, 3> K_ivvv{"K_ivvv", 1, 1, 1};
    einsums::Tensor<double, 2> gamma{"gamma", 1, 1};

    CcsdGammaLocalGraph() : DlpnoSymbolicGraph("ccsd_gamma_local_terms") {
        namespace cg = einsums::compute_graph;
        auto& T_i_ki = graph.scratch<double, 1>("gamma_T_i_ki", 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ac <- la ; lc", 0.0, &gamma, -1.0, T_n, J_ijmb);
            cg::einsum("b <- bp ; p", 0.0, &T_i_ki, 1.0, S_ki_ii, T_i);
            cg::einsum("ac <- b ; bac", 1.0, &gamma, 1.0, T_i_ki, K_ivvv);
        }
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(J_ijmb, {"nlmo", "npno"});
        graph.annotate_dims(S_ki_ii, {"npno", "npno_ii"});
        graph.annotate_dims(T_i, {"npno_ii"});
        graph.annotate_dims(K_ivvv, {"npno", "npno", "npno"});
        graph.annotate_dims(gamma, {"npno", "npno"});
        finalize_symbolic(false);
    }
};

/// Jiang 2024 Eqs. 83c, 84c and Jiang & Toth Eqs. 14c, 15c:
///   gamma(a,c) -= T_l(ki,a) S_ki_kl(c,d) K_kl(b,d) T_i(kl,b)
///   delta(a,c) -= T_l(ik,a) S_lk_ik(d,c) L_lk(b,d) T_i(lk,b).
/// Eq. 70 already projected both singles. The same three retained pairs
/// guarantee l belongs to the target domain and i to the source domain.
struct CcsdSinglesRingGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 1> T_l{"T_l", 1}, T_i{"T_i", 1};
    einsums::Tensor<double, 2> K{"K", 1, 1}, S{"S", 1, 1}, result{"result", 1, 1};

    explicit CcsdSinglesRingGraph(bool transpose_overlap)
        : DlpnoSymbolicGraph(transpose_overlap ? "ccsd_delta_singles_ring" : "ccsd_gamma_singles_ring") {
        namespace cg = einsums::compute_graph;
        auto& K_t = graph.scratch<double, 1>("K_t", 1);
        auto& SK_t = graph.scratch<double, 1>("SK_t", 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("d <- bd ; b", 0.0, &K_t, 1.0, K, T_i);
            if (transpose_overlap)
                cg::einsum("c <- dc ; d", 0.0, &SK_t, 1.0, S, K_t);
            else
                cg::einsum("c <- cd ; d", 0.0, &SK_t, 1.0, S, K_t);
            cg::einsum("ac <- a ; c", 1.0, &result, -1.0, T_l, SK_t);
        }
        graph.annotate_dims(T_l, {"target"});
        graph.annotate_dims(T_i, {"source"});
        graph.annotate_dims(K, {"source", "source"});
        if (transpose_overlap)
            graph.annotate_dims(S, {"source", "target"});
        else
            graph.annotate_dims(S, {"target", "source"});
        graph.annotate_dims(result, {"target", "target"});
        finalize_symbolic();
    }

    void run(const einsums::Tensor<double, 2>& target, int l, const einsums::Tensor<double, 2>& source, int i,
             const einsums::Tensor<double, 2>& integral, const einsums::Tensor<double, 2>& overlap,
             einsums::Tensor<double, 2>& out) {
        auto t_l = target(l, einsums::All);
        auto t_i = source(i, einsums::All);
        // The graph has two independent input slots even when the rows coincide.
        if (t_l.data() == t_i.data()) {
            einsums::Tensor<double, 1> copy(t_l);
            execute_bound("T_l", copy, "T_i", t_i, "K", integral, "S", overlap, "result", out);
        } else {
            execute_bound("T_l", t_l, "T_i", t_i, "K", integral, "S", overlap, "result", out);
        }
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD gamma doubles-ring term
/// (Jiang 2024 Eq. 83d; Jiang & Toth Eq. 14d):
///   gamma(a,c) -= 0.5 * (S_ki_li * T_li * S_li_kl * K_kl * S_kl_ki)(a,c).
struct CcsdGammaDoublesRingGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> S_ki_li{"S_ki_li", 1, 1};
    einsums::Tensor<double, 2> T_li{"T_li", 1, 1};
    einsums::Tensor<double, 2> S_li_kl{"S_li_kl", 1, 1};
    einsums::Tensor<double, 2> K_kl{"K_kl", 1, 1};
    einsums::Tensor<double, 2> S_kl_ki{"S_kl_ki", 1, 1};
    einsums::Tensor<double, 2> gamma{"gamma", 1, 1};

    CcsdGammaDoublesRingGraph() : DlpnoSymbolicGraph("ccsd_gamma_doubles_ring") {
        namespace cg = einsums::compute_graph;
        auto& T_S = graph.scratch<double, 2>("T_li_S_li_kl", 1, 1);
        auto& T_K = graph.scratch<double, 2>("T_li_K_kl", 1, 1);
        auto& S_TK = graph.scratch<double, 2>("S_ki_li_T_K", 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ad <- ae ; ed", 0.0, &T_S, 1.0, T_li, S_li_kl);
            cg::einsum("ac <- ad ; dc", 0.0, &T_K, 1.0, T_S, K_kl);
            cg::einsum("ac <- ae ; ec", 0.0, &S_TK, 1.0, S_ki_li, T_K);
            cg::einsum("ac <- ae ; ec", 1.0, &gamma, -0.5, S_TK, S_kl_ki);
        }
        graph.annotate_dims(S_ki_li, {"npno_ki", "npno_li"});
        graph.annotate_dims(T_li, {"npno_li", "npno_li"});
        graph.annotate_dims(S_li_kl, {"npno_li", "npno_kl"});
        graph.annotate_dims(K_kl, {"npno_kl", "npno_kl"});
        graph.annotate_dims(S_kl_ki, {"npno_kl", "npno_ki"});
        graph.annotate_dims(gamma, {"npno_ki", "npno_ki"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD delta doubles-ring term
/// (Jiang 2024 Eq. 84d; Jiang & Toth Eq. 16):
///   delta(a,c) += 0.5 * (S_ik_il * U_il * S_il_lk * L_lk * S_lk_ik)(a,c).
struct CcsdDeltaDoublesRingGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> S_ik_il{"S_ik_il", 1, 1};
    einsums::Tensor<double, 2> U_il{"U_il", 1, 1};
    einsums::Tensor<double, 2> S_il_lk{"S_il_lk", 1, 1};
    einsums::Tensor<double, 2> L_lk{"L_lk", 1, 1};
    einsums::Tensor<double, 2> S_lk_ik{"S_lk_ik", 1, 1};
    einsums::Tensor<double, 2> delta{"delta", 1, 1};

    CcsdDeltaDoublesRingGraph() : DlpnoSymbolicGraph("ccsd_delta_doubles_ring") {
        namespace cg = einsums::compute_graph;
        auto& U_S = graph.scratch<double, 2>("U_il_S_il_lk", 1, 1);
        auto& U_L = graph.scratch<double, 2>("U_il_L_lk", 1, 1);
        auto& S_UL = graph.scratch<double, 2>("S_ik_il_U_L", 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ad <- ae ; ed", 0.0, &U_S, 1.0, U_il, S_il_lk);
            cg::einsum("ac <- ad ; dc", 0.0, &U_L, 1.0, U_S, L_lk);
            cg::einsum("ac <- ae ; ec", 0.0, &S_UL, 1.0, S_ik_il, U_L);
            cg::einsum("ac <- ae ; ec", 1.0, &delta, 0.5, S_UL, S_lk_ik);
        }
        graph.annotate_dims(S_ik_il, {"npno_ik", "npno_il"});
        graph.annotate_dims(U_il, {"npno_il", "npno_il"});
        graph.annotate_dims(S_il_lk, {"npno_il", "npno_lk"});
        graph.annotate_dims(L_lk, {"npno_lk", "npno_lk"});
        graph.annotate_dims(S_lk_ik, {"npno_lk", "npno_ik"});
        graph.annotate_dims(delta, {"npno_ik", "npno_ik"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for Lambda higher-order gamma_ho intermediate
/// (Toth 2026 Eq. 103): gamma_ho += S_jn_kn * T_kn * S_kn_ik * K_ik * S_ik_ij.
struct LambdaGammaHoGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> S_jn_kn{"S_jn_kn", 1, 1};
    einsums::Tensor<double, 2> T_kn{"T_kn", 1, 1};
    einsums::Tensor<double, 2> S_kn_ik{"S_kn_ik", 1, 1};
    einsums::Tensor<double, 2> K_ik{"K_ik", 1, 1};
    einsums::Tensor<double, 2> S_ik_ij{"S_ik_ij", 1, 1};
    einsums::Tensor<double, 2> gamma_ho{"gamma_ho", 1, 1};

    LambdaGammaHoGraph() : DlpnoSymbolicGraph("lambda_gamma_ho") {
        namespace cg = einsums::compute_graph;
        auto& S_T = graph.scratch<double, 2>("S_jn_kn_T_kn", 1, 1);
        auto& T_proj = graph.scratch<double, 2>("T_kn_proj", 1, 1);
        auto& K_proj = graph.scratch<double, 2>("K_ik_proj", 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ab <- ac ; cb", 0.0, &S_T, 1.0, S_jn_kn, T_kn);
            cg::einsum("ab <- ac ; cb", 0.0, &T_proj, 1.0, S_T, S_kn_ik);
            cg::einsum("ab <- ac ; cb", 0.0, &K_proj, 1.0, K_ik, S_ik_ij);
            cg::einsum("ab <- ac ; cb", 1.0, &gamma_ho, 1.0, T_proj, K_proj);
        }
        graph.annotate_dims(S_jn_kn, {"npno_jn", "npno_kn"});
        graph.annotate_dims(T_kn, {"npno_kn", "npno_kn"});
        graph.annotate_dims(S_kn_ik, {"npno_kn", "npno_ik"});
        graph.annotate_dims(K_ik, {"npno_ik", "npno_ik"});
        graph.annotate_dims(S_ik_ij, {"npno_ik", "npno_ij"});
        graph.annotate_dims(gamma_ho, {"npno_jn", "npno_ij"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for Lambda higher-order delta_ho intermediate
/// (Toth 2026 Eq. 105): delta_ho += S_ni_nk * U_nk * S_nk_kj * L_kj * S_kj_ij.
struct LambdaDeltaHoGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> S_ni_nk{"S_ni_nk", 1, 1};
    einsums::Tensor<double, 2> U_nk{"U_nk", 1, 1};
    einsums::Tensor<double, 2> S_nk_kj{"S_nk_kj", 1, 1};
    einsums::Tensor<double, 2> L_kj{"L_kj", 1, 1};
    einsums::Tensor<double, 2> S_kj_ij{"S_kj_ij", 1, 1};
    einsums::Tensor<double, 2> delta_ho{"delta_ho", 1, 1};

    LambdaDeltaHoGraph() : DlpnoSymbolicGraph("lambda_delta_ho") {
        namespace cg = einsums::compute_graph;
        auto& S_U = graph.scratch<double, 2>("S_ni_nk_U_nk", 1, 1);
        auto& U_proj = graph.scratch<double, 2>("U_nk_proj", 1, 1);
        auto& L_proj = graph.scratch<double, 2>("L_kj_proj", 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ab <- ac ; cb", 0.0, &S_U, 1.0, S_ni_nk, U_nk);
            cg::einsum("ab <- ac ; cb", 0.0, &U_proj, 1.0, S_U, S_nk_kj);
            cg::einsum("ab <- ac ; cb", 0.0, &L_proj, 1.0, L_kj, S_kj_ij);
            cg::einsum("ab <- ac ; cb", 1.0, &delta_ho, 1.0, U_proj, L_proj);
        }
        graph.annotate_dims(S_ni_nk, {"npno_ni", "npno_nk"});
        graph.annotate_dims(U_nk, {"npno_nk", "npno_nk"});
        graph.annotate_dims(S_nk_kj, {"npno_nk", "npno_kj"});
        graph.annotate_dims(L_kj, {"npno_kj", "npno_kj"});
        graph.annotate_dims(S_kj_ij, {"npno_kj", "npno_ij"});
        graph.annotate_dims(delta_ho, {"npno_ni", "npno_ij"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD delta local terms (Eqs. 84a--b / 15a--b).
struct CcsdDeltaLocalGraph : DlpnoSymbolicGraph {
    bool with_exchange = true;
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> K_mibj{"K_mibj", 1, 1};
    einsums::Tensor<double, 2> J_ijmb{"J_ijmb", 1, 1};
    einsums::Tensor<double, 2> S_ik_ii{"S_ik_ii", 1, 1};
    einsums::Tensor<double, 1> T_i{"T_i", 1};
    einsums::Tensor<double, 3> K_ivvv{"K_ivvv", 1, 1, 1};
    einsums::Tensor<double, 2> delta{"delta", 1, 1};

    CcsdDeltaLocalGraph(double k_scale, double j_scale, double cab_scale, double bac_scale)
        : DlpnoSymbolicGraph("ccsd_delta_local_terms"), with_exchange(j_scale != 0.0 || bac_scale != 0.0) {
        namespace cg = einsums::compute_graph;
        auto& T_i_ik = graph.scratch<double, 1>("delta_T_i_ik", 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ac <- la ; lc", 0.0, &delta, -k_scale, T_n, K_mibj);
            if (j_scale != 0.0) {
                cg::einsum("ac <- la ; lc", 1.0, &delta, -j_scale, T_n, J_ijmb);
            }
            cg::einsum("b <- bp ; p", 0.0, &T_i_ik, 1.0, S_ik_ii, T_i);
            cg::einsum("ac <- b ; cab", 1.0, &delta, cab_scale, T_i_ik, K_ivvv);
            if (bac_scale != 0.0) {
                cg::einsum("ac <- b ; bac", 1.0, &delta, bac_scale, T_i_ik, K_ivvv);
            }
        }
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(K_mibj, {"nlmo", "npno"});
        if (j_scale != 0.0) graph.annotate_dims(J_ijmb, {"nlmo", "npno"});
        graph.annotate_dims(S_ik_ii, {"npno", "npno_ii"});
        graph.annotate_dims(T_i, {"npno_ii"});
        graph.annotate_dims(K_ivvv, {"npno", "npno", "npno"});
        graph.annotate_dims(delta, {"npno", "npno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD singles A(3-ext) + C(F*T2) terms
/// (Jiang 2024 Eqs. 88a, 90; Jiang & Toth Eq. 12).
struct CcsdSinglesACGraph : DlpnoSymbolicGraph {
    bool same_amp = false;
    einsums::Tensor<double, 3> K_ivvv{"K_ivvv", 1, 1, 1};
    einsums::Tensor<double, 2> U_ki{"U_ki", 1, 1};
    einsums::Tensor<double, 2> S_ki_ii{"S_ki_ii", 1, 1};
    einsums::Tensor<double, 2> T_ik{"T_ik", 1, 1};
    einsums::Tensor<double, 1> Fkc{"Fkc", 1};
    einsums::Tensor<double, 2> S_ik_ii{"S_ik_ii", 1, 1};
    einsums::Tensor<double, 1> R_buf{"R_buf", 1};

    explicit CcsdSinglesACGraph(bool same_t = false, double k_pref = 1.0)
        : DlpnoSymbolicGraph(same_t ? "ccsd_singles_ac_diag" : "ccsd_singles_ac_offdiag"),
          same_amp(same_t) {
        namespace cg = einsums::compute_graph;
        auto& K_U = graph.scratch<double, 1>("r1_K_U", 1);
        auto& U_F = graph.scratch<double, 1>("r1_U_F", 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("a <- cda ; cd", 0.0, &K_U, k_pref, K_ivvv, U_ki);
            cg::einsum("p <- ap ; a", 1.0, &R_buf, 1.0, S_ki_ii, K_U);
            if (same_amp) {
                cg::einsum("a <- ac ; c", 0.0, &U_F, 1.0, U_ki, Fkc);
                cg::einsum("p <- ap ; a", 1.0, &R_buf, 1.0, S_ki_ii, U_F);
            } else {
                cg::einsum("a <- ac ; c", 0.0, &U_F, 1.0, T_ik, Fkc);
                cg::einsum("p <- ap ; a", 1.0, &R_buf, 1.0, S_ik_ii, U_F);
            }
        }
        graph.annotate_dims(K_ivvv, {"npno_ik", "npno_ik", "npno_ik"});
        graph.annotate_dims(U_ki, {"npno_ik", "npno_ik"});
        graph.annotate_dims(S_ki_ii, {"npno_ik", "npno_ii"});
        if (!same_amp) {
            graph.annotate_dims(T_ik, {"npno_ik", "npno_ik"});
            graph.annotate_dims(S_ik_ii, {"npno_ik", "npno_ii"});
        }
        graph.annotate_dims(Fkc, {"npno_ik"});
        graph.annotate_dims(R_buf, {"npno_ii"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for CCSD singles B-term (Jiang Eq. 89 / Jiang & Toth Eq. 12):
///   B_ia(i_kl, a_kl) = pref * (K_mibj + T_n * K_iajb) * U_kl^T.
struct CcsdSinglesBGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> K_mibj{"K_mibj", 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> K_iajb{"K_iajb", 1, 1};
    einsums::Tensor<double, 2> U_kl{"U_kl", 1, 1};
    einsums::Tensor<double, 2> B_ia{"B_ia", 1, 1};

    explicit CcsdSinglesBGraph(double pref = 1.0, bool projected = false) : DlpnoSymbolicGraph("ccsd_singles_b_residual") {
        namespace cg = einsums::compute_graph;
        auto& K_kilc = graph.scratch<double, 2>("r1_K_kilc", 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            // The closed-shell solver shares T_n K with both singles rings.
            if (projected)
                cg::axpby(1.0, T_n, 0.0, &K_kilc);
            else
                cg::einsum("ic <- ib ; bc", 0.0, &K_kilc, 1.0, T_n, K_iajb);
            cg::axpby(1.0, K_mibj, 1.0, &K_kilc);
            cg::einsum("ia <- ic ; ac", 0.0, &B_ia, pref, K_kilc, U_kl);
        }
        graph.annotate_dims(K_mibj, {"nlmo", "npno"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        if (!projected) graph.annotate_dims(K_iajb, {"npno", "npno"});
        graph.annotate_dims(U_kl, {"npno", "npno"});
        graph.annotate_dims(B_ia, {"nlmo", "npno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for Lambda1 K''(ma,ef) DF kernel (Toth 2026 Eqs. 59a--b).
struct LambdaKMaefDfGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> Qov{"Qov", 1, 1, 1};
    einsums::Tensor<double, 3> Qvv{"Qvv", 1, 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> i_Qa_t1{"i_Qa_t1", 1, 1};
    einsums::Tensor<double, 2> i_Qk_t1{"i_Qk_t1", 1, 1};
    einsums::Tensor<double, 3> K_mi{"K_mi", 1, 1, 1};
    einsums::Tensor<double, 3> g_tilde{"g_tilde", 1, 1, 1};

    LambdaKMaefDfGraph() : DlpnoSymbolicGraph("lambda_K_maef_df") {
        namespace cg = einsums::compute_graph;
        auto& Qvv_t1 = graph.scratch<double, 3>("lkm_Qvv_t1", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::axpby(1.0, Qvv, 0.0, &Qvv_t1);
            cg::einsum("Qfa <- kf ; Qka", 1.0, &Qvv_t1, -1.0, T_n, Qov);
            cg::einsum("aef <- Qe ; Qfa", 0.0, &K_mi, 1.0, i_Qa_t1, Qvv_t1);
            cg::einsum("kla <- Qk ; Qla", 0.0, &g_tilde, 1.0, i_Qk_t1, Qov);
        }
        graph.annotate_dims(Qov, {"naux", "nlmo", "npno"});
        graph.annotate_dims(Qvv, {"naux", "npno", "npno"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(i_Qa_t1, {"naux", "npno"});
        graph.annotate_dims(i_Qk_t1, {"naux", "nlmo"});
        graph.annotate_dims(K_mi, {"npno", "npno", "npno"});
        graph.annotate_dims(g_tilde, {"nlmo", "nlmo", "npno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for Lambda1 K''(ei,mn) DF kernel (Toth 2026 Eqs. 60a--c).
struct LambdaKEimnDfGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> Qov{"Qov", 1, 1, 1};
    einsums::Tensor<double, 3> Qvv{"Qvv", 1, 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> T2{"T2", 1, 1};
    einsums::Tensor<double, 2> i_Qa_t1{"i_Qa_t1", 1, 1};
    einsums::Tensor<double, 2> i_Qk_t1{"i_Qk_t1", 1, 1};
    einsums::Tensor<double, 2> Fkc_bar{"Fkc_bar", 1, 1};
    einsums::Tensor<double, 2> K_eimn{"K_eimn", 1, 1};

    LambdaKEimnDfGraph() : DlpnoSymbolicGraph("lambda_K_eimn_df") {
        namespace cg = einsums::compute_graph;
        auto& Qvv_t1 = graph.scratch<double, 3>("lke_Qvv_t1", 1, 1, 1);
        auto& Q_T = graph.scratch<double, 3>("lke_Q_T", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("ei <- Qe ; Qi", 0.0, &K_eimn, 1.0, i_Qa_t1, i_Qk_t1);
            cg::axpby(1.0, Qvv, 0.0, &Qvv_t1);
            cg::einsum("Qec <- ke ; Qkc", 1.0, &Qvv_t1, -1.0, T_n, Qov);
            cg::einsum("Qed <- Qec ; cd", 0.0, &Q_T, 1.0, Qvv_t1, T2);
            cg::einsum("ei <- Qed ; Qid", 1.0, &K_eimn, 1.0, Q_T, Qov);
            cg::einsum("ei <- ec ; ic", 1.0, &K_eimn, 1.0, T2, Fkc_bar);
        }
        graph.annotate_dims(Qov, {"naux", "nlmo", "npno"});
        graph.annotate_dims(Qvv, {"naux", "npno", "npno"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(T2, {"npno", "npno"});
        graph.annotate_dims(i_Qa_t1, {"naux", "npno"});
        graph.annotate_dims(i_Qk_t1, {"naux", "nlmo"});
        graph.annotate_dims(Fkc_bar, {"nlmo", "npno"});
        graph.annotate_dims(K_eimn, {"npno", "nlmo"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for Lambda1 rho^VV DF residual (Toth 2026 Eq. 68a + orbital response).
struct LambdaSinglesRhoVvGraph : DlpnoSymbolicGraph {
    bool orbital_resp = false;
    einsums::Tensor<double, 3> Qov{"Qov", 1, 1, 1};
    einsums::Tensor<double, 3> Qvv{"Qvv", 1, 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 2> rho_vv{"rho_vv", 1, 1};
    einsums::Tensor<double, 2> lambda_ij{"lambda_ij", 1, 1};
    einsums::Tensor<double, 2> T2{"T2", 1, 1};
    einsums::Tensor<double, 2> L_ia_mn{"L_ia_mn", 1, 1};

    explicit LambdaSinglesRhoVvGraph(bool with_orbital_response = false)
        : DlpnoSymbolicGraph(with_orbital_response ? "lambda_singles_rho_vv_orb_resp" : "lambda_singles_rho_vv_df"),
          orbital_resp(with_orbital_response) {
        namespace cg = einsums::compute_graph;
        auto& Qvv_t1 = graph.scratch<double, 3>("lrv_Qvv_t1", 1, 1, 1);
        auto& w_q = graph.scratch<double, 1>("lrv_w_q", 1);
        auto& Qov_rho = graph.scratch<double, 3>("lrv_Qov_rho", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::axpby(1.0, Qvv, 0.0, &Qvv_t1);
            cg::einsum("Qfc <- kf ; Qkc", 1.0, &Qvv_t1, -1.0, T_n, Qov);
            cg::einsum("Q <- fc ; Qfc", 0.0, &w_q, 2.0, rho_vv, Qvv_t1);
            cg::einsum("ia <- Q ; Qia", 1.0, &L_ia_mn, 1.0, w_q, Qov);
            cg::einsum("Qif <- Qic ; fc", 0.0, &Qov_rho, 1.0, Qov, rho_vv);
            cg::einsum("ia <- Qif ; Qfa", 1.0, &L_ia_mn, -1.0, Qov_rho, Qvv_t1);
            if (orbital_resp) {
                auto& Q_lam = graph.scratch<double, 3>("lrv_Q_lam", 1, 1, 1);
                auto& Q_vv_T = graph.scratch<double, 3>("lrv_Q_vv_T", 1, 1, 1);
                cg::einsum("Qif <- Qie ; ef", 0.0, &Q_lam, 1.0, Qov, lambda_ij);
                cg::einsum("Qfa <- Qfg ; ag", 0.0, &Q_vv_T, 1.0, Qvv_t1, T2);
                cg::einsum("ia <- Qif ; Qfa", 1.0, &L_ia_mn, -1.0, Q_lam, Q_vv_T);
            }
        }
        graph.annotate_dims(Qov, {"naux", "nlmo", "npno"});
        graph.annotate_dims(Qvv, {"naux", "npno", "npno"});
        graph.annotate_dims(T_n, {"nlmo", "npno"});
        graph.annotate_dims(rho_vv, {"npno", "npno"});
        if (orbital_resp) {
            graph.annotate_dims(lambda_ij, {"npno", "npno"});
            graph.annotate_dims(T2, {"npno", "npno"});
        }
        graph.annotate_dims(L_ia_mn, {"nlmo", "npno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for closed-shell T4 -> R3 Step 0 DF integral dressing
/// (Jiang 2026 Eqs. 94--96): builds q_io_t1[0..2], q_vv_t1, F_ld, K_menj[0..2], and K_ledb.
struct QuadT4ToTriplesIntGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    einsums::Tensor<double, 2> T_n{"T_n", 1, 1};
    einsums::Tensor<double, 1> T_o0{"T_o0", 1};
    einsums::Tensor<double, 1> T_o1{"T_o1", 1};
    einsums::Tensor<double, 1> T_o2{"T_o2", 1};
    einsums::Tensor<double, 2> q_io0{"q_io0", 1, 1};
    einsums::Tensor<double, 2> q_io1{"q_io1", 1, 1};
    einsums::Tensor<double, 2> q_io2{"q_io2", 1, 1};
    einsums::Tensor<double, 3> q_vv_t1{"q_vv_t1", 1, 1, 1};
    einsums::Tensor<double, 2> F_ld{"F_ld", 1, 1};
    einsums::Tensor<double, 3> K_menj0{"K_menj0", 1, 1, 1};
    einsums::Tensor<double, 3> K_menj1{"K_menj1", 1, 1, 1};
    einsums::Tensor<double, 3> K_menj2{"K_menj2", 1, 1, 1};
    einsums::Tensor<double, 4> K_ledb{"K_ledb", 1, 1, 1, 1};

    einsums::Tensor<double, 1> density_q{"density_q", 1};
    explicit QuadT4ToTriplesIntGraph(bool shared) : DlpnoSymbolicGraph("quads_t4_to_r3_df_ints") {
        namespace cg = einsums::compute_graph;
        auto& gamma_Q = shared ? density_q : graph.scratch<double, 1>("q4r3_gamma_Q", 1);
        auto& F_ld_K = graph.scratch<double, 3>("q4r3_F_ld_K", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("Ql <- Qla ; a", 1.0, &q_io0, 1.0, q_ov, T_o0);
            cg::einsum("Ql <- Qla ; a", 1.0, &q_io1, 1.0, q_ov, T_o1);
            cg::einsum("Ql <- Qla ; a", 1.0, &q_io2, 1.0, q_ov, T_o2);
            cg::einsum("Qab <- Qla ; lb", 1.0, &q_vv_t1, -1.0, q_ov, T_n);
            if (!shared) cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_n);
            cg::einsum("ld <- Qld ; Q", 1.0, &F_ld, shared ? 1.0 : 2.0, q_ov, gamma_Q);
            cg::einsum("Qlm <- Qle ; me", 0.0, &F_ld_K, 1.0, q_ov, T_n);
            cg::einsum("ld <- Qlm ; Qmd", 1.0, &F_ld, -1.0, F_ld_K, q_ov);
            cg::einsum("mne <- Qme ; Qn", 0.0, &K_menj0, 1.0, q_ov, q_io0);
            cg::einsum("mne <- Qme ; Qn", 0.0, &K_menj1, 1.0, q_ov, q_io1);
            cg::einsum("mne <- Qme ; Qn", 0.0, &K_menj2, 1.0, q_ov, q_io2);
            cg::einsum("ledb <- Qle ; Qdb", 0.0, &K_ledb, 1.0, q_ov, q_vv_t1);
        }
        if (shared) graph.annotate_dims(density_q, {"naux"});
        graph.annotate_dims(q_ov, {"naux", "nlmo", "ntno"});
        graph.annotate_dims(T_n, {"nlmo", "ntno"});
        graph.annotate_dims(T_o0, {"ntno"});
        graph.annotate_dims(T_o1, {"ntno"});
        graph.annotate_dims(T_o2, {"ntno"});
        graph.annotate_dims(q_io0, {"naux", "nlmo"});
        graph.annotate_dims(q_io1, {"naux", "nlmo"});
        graph.annotate_dims(q_io2, {"naux", "nlmo"});
        graph.annotate_dims(q_vv_t1, {"naux", "ntno", "ntno"});
        graph.annotate_dims(F_ld, {"nlmo", "ntno"});
        graph.annotate_dims(K_menj0, {"nlmo", "nlmo", "ntno"});
        graph.annotate_dims(K_menj1, {"nlmo", "nlmo", "ntno"});
        graph.annotate_dims(K_menj2, {"nlmo", "nlmo", "ntno"});
        graph.annotate_dims(K_ledb, {"nlmo", "ntno", "ntno", "ntno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for open-shell T4 -> R3 Step 0 spin-resolved DF dressing
/// (spin-integrated analogue of Jiang 2026 Eqs. 94--96).
struct RoQuadT4ToTriplesIntGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    einsums::Tensor<double, 2> T_n_a{"T_n_a", 1, 1};
    einsums::Tensor<double, 2> T_n_b{"T_n_b", 1, 1};
    einsums::Tensor<double, 1> T_o_a0{"T_o_a0", 1};
    einsums::Tensor<double, 1> T_o_a1{"T_o_a1", 1};
    einsums::Tensor<double, 1> T_o_a2{"T_o_a2", 1};
    einsums::Tensor<double, 1> T_o_b0{"T_o_b0", 1};
    einsums::Tensor<double, 1> T_o_b1{"T_o_b1", 1};
    einsums::Tensor<double, 1> T_o_b2{"T_o_b2", 1};
    einsums::Tensor<double, 2> q_io_a0{"q_io_a0", 1, 1};
    einsums::Tensor<double, 2> q_io_a1{"q_io_a1", 1, 1};
    einsums::Tensor<double, 2> q_io_a2{"q_io_a2", 1, 1};
    einsums::Tensor<double, 2> q_io_b0{"q_io_b0", 1, 1};
    einsums::Tensor<double, 2> q_io_b1{"q_io_b1", 1, 1};
    einsums::Tensor<double, 2> q_io_b2{"q_io_b2", 1, 1};
    einsums::Tensor<double, 3> q_vv_a{"q_vv_a", 1, 1, 1};
    einsums::Tensor<double, 3> q_vv_b{"q_vv_b", 1, 1, 1};
    einsums::Tensor<double, 2> F_me_a{"F_me_a", 1, 1};
    einsums::Tensor<double, 2> F_me_b{"F_me_b", 1, 1};

    einsums::Tensor<double, 1> density_q{"density_q", 1};
    explicit RoQuadT4ToTriplesIntGraph(bool shared) : DlpnoSymbolicGraph("ro_quads_t4_to_r3_df_ints") {
        namespace cg = einsums::compute_graph;
        auto& gamma_Q = shared ? density_q : graph.scratch<double, 1>("roq4r3_gamma_Q", 1);
        auto& F_K_a = graph.scratch<double, 3>("roq4r3_F_K_a", 1, 1, 1);
        auto& F_K_b = graph.scratch<double, 3>("roq4r3_F_K_b", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            if (!shared) cg::einsum("Q <- Qme ; me", 0.0, &gamma_Q, 1.0, q_ov, T_n_a);
            if (!shared) cg::einsum("Q <- Qme ; me", 1.0, &gamma_Q, 1.0, q_ov, T_n_b);

            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_a0, 1.0, q_ov, T_o_a0);
            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_a1, 1.0, q_ov, T_o_a1);
            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_a2, 1.0, q_ov, T_o_a2);
            cg::einsum("Qab <- Qmb ; ma", 1.0, &q_vv_a, -1.0, q_ov, T_n_a);
            cg::einsum("me <- Qme ; Q", 1.0, &F_me_a, 1.0, q_ov, gamma_Q);
            cg::einsum("Qmn <- Qme ; ne", 0.0, &F_K_a, 1.0, q_ov, T_n_a);
            cg::einsum("me <- Qmn ; Qne", 1.0, &F_me_a, -1.0, F_K_a, q_ov);

            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_b0, 1.0, q_ov, T_o_b0);
            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_b1, 1.0, q_ov, T_o_b1);
            cg::einsum("Qm <- Qme ; e", 1.0, &q_io_b2, 1.0, q_ov, T_o_b2);
            cg::einsum("Qab <- Qmb ; ma", 1.0, &q_vv_b, -1.0, q_ov, T_n_b);
            cg::einsum("me <- Qme ; Q", 1.0, &F_me_b, 1.0, q_ov, gamma_Q);
            cg::einsum("Qmn <- Qme ; ne", 0.0, &F_K_b, 1.0, q_ov, T_n_b);
            cg::einsum("me <- Qmn ; Qne", 1.0, &F_me_b, -1.0, F_K_b, q_ov);
        }
        if (shared) graph.annotate_dims(density_q, {"naux"});
        graph.annotate_dims(q_ov, {"naux", "nlmo", "ntno"});
        graph.annotate_dims(T_n_a, {"nlmo", "ntno"});
        graph.annotate_dims(T_n_b, {"nlmo", "ntno"});
        graph.annotate_dims(T_o_a0, {"ntno"});
        graph.annotate_dims(T_o_a1, {"ntno"});
        graph.annotate_dims(T_o_a2, {"ntno"});
        graph.annotate_dims(T_o_b0, {"ntno"});
        graph.annotate_dims(T_o_b1, {"ntno"});
        graph.annotate_dims(T_o_b2, {"ntno"});
        graph.annotate_dims(q_io_a0, {"naux", "nlmo"});
        graph.annotate_dims(q_io_a1, {"naux", "nlmo"});
        graph.annotate_dims(q_io_a2, {"naux", "nlmo"});
        graph.annotate_dims(q_io_b0, {"naux", "nlmo"});
        graph.annotate_dims(q_io_b1, {"naux", "nlmo"});
        graph.annotate_dims(q_io_b2, {"naux", "nlmo"});
        graph.annotate_dims(q_vv_a, {"naux", "ntno", "ntno"});
        graph.annotate_dims(q_vv_b, {"naux", "ntno", "ntno"});
        graph.annotate_dims(F_me_a, {"nlmo", "ntno"});
        graph.annotate_dims(F_me_b, {"nlmo", "ntno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for triplet spatial DF integrals entering T3 -> R2
/// (Jiang 2025 Eqs. 87--90; shared by closed-shell DLPNOCCSDT and open-shell RO_DLPNOCCSDT).
struct TripletDoublesDfIntGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 2> q_io{"q_io", 1, 1};
    einsums::Tensor<double, 2> q_jo{"q_jo", 1, 1};
    einsums::Tensor<double, 2> q_ko{"q_ko", 1, 1};
    einsums::Tensor<double, 2> q_iv{"q_iv", 1, 1};
    einsums::Tensor<double, 2> q_jv{"q_jv", 1, 1};
    einsums::Tensor<double, 2> q_kv{"q_kv", 1, 1};
    einsums::Tensor<double, 3> q_ov{"q_ov", 1, 1, 1};
    einsums::Tensor<double, 2> K_iojv{"K_iojv", 1, 1};
    einsums::Tensor<double, 2> K_joiv{"K_joiv", 1, 1};
    einsums::Tensor<double, 2> K_jokv{"K_jokv", 1, 1};
    einsums::Tensor<double, 2> K_kojv{"K_kojv", 1, 1};
    einsums::Tensor<double, 2> K_iokv{"K_iokv", 1, 1};
    einsums::Tensor<double, 2> K_koiv{"K_koiv", 1, 1};
    einsums::Tensor<double, 3> K_ivov{"K_ivov", 1, 1, 1};
    einsums::Tensor<double, 3> K_jvov{"K_jvov", 1, 1, 1};
    einsums::Tensor<double, 3> K_kvov{"K_kvov", 1, 1, 1};

    TripletDoublesDfIntGraph() : DlpnoSymbolicGraph("triples_t3_to_r2_df_ints") {
        namespace cg = einsums::compute_graph;
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_iojv, 1.0, q_io, q_jv);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_joiv, 1.0, q_jo, q_iv);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_jokv, 1.0, q_jo, q_kv);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_kojv, 1.0, q_ko, q_jv);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_iokv, 1.0, q_io, q_kv);
            cg::einsum("la <- Ql ; Qa", 0.0, &K_koiv, 1.0, q_ko, q_iv);
            cg::einsum("mab <- Qma ; Qb", 0.0, &K_ivov, 1.0, q_ov, q_iv);
            cg::einsum("mab <- Qma ; Qb", 0.0, &K_jvov, 1.0, q_ov, q_jv);
            cg::einsum("mab <- Qma ; Qb", 0.0, &K_kvov, 1.0, q_ov, q_kv);
        }
        graph.annotate_dims(q_io, {"naux", "nlmo"});
        graph.annotate_dims(q_jo, {"naux", "nlmo"});
        graph.annotate_dims(q_ko, {"naux", "nlmo"});
        graph.annotate_dims(q_iv, {"naux", "ntno"});
        graph.annotate_dims(q_jv, {"naux", "ntno"});
        graph.annotate_dims(q_kv, {"naux", "ntno"});
        graph.annotate_dims(q_ov, {"naux", "nlmo", "ntno"});
        graph.annotate_dims(K_iojv, {"nlmo", "ntno"});
        graph.annotate_dims(K_joiv, {"nlmo", "ntno"});
        graph.annotate_dims(K_jokv, {"nlmo", "ntno"});
        graph.annotate_dims(K_kojv, {"nlmo", "ntno"});
        graph.annotate_dims(K_iokv, {"nlmo", "ntno"});
        graph.annotate_dims(K_koiv, {"nlmo", "ntno"});
        graph.annotate_dims(K_ivov, {"nlmo", "ntno", "ntno"});
        graph.annotate_dims(K_jvov, {"nlmo", "ntno", "ntno"});
        graph.annotate_dims(K_kvov, {"nlmo", "ntno", "ntno"});
        finalize_symbolic(false);
    }
};

/// Reusable per-thread symbolic ComputeGraph for closed-shell 2D T2/L2 Jacobi updates via DenominatorFusion:
///   T_io(a,b) -= R_in(a,b) / (e_shift(a) + e_shift(b)).
struct DlpnoPairUpdateGraph {
    einsums::compute_graph::Graph graph{"dlpno_T2_update_tpl"};
    einsums::Tensor<double, 2> R_in{"R_in", 1, 1};
    einsums::RuntimeTensor<double> e_shift{"e_shift", {1}};
    einsums::Tensor<double, 2> T_io{"T_io", 1, 1};

    DlpnoPairUpdateGraph() {
        namespace cg = einsums::compute_graph;
        auto& D_ij = graph.declare_runtime_tensor<double>("D_ij", {1, 1}, true);
        auto& step_ij = graph.declare_runtime_tensor<double>("step_ij", {1, 1}, true);
        {
            cg::CaptureGuard const guard(graph);
            cg::outer_sum(&D_ij, std::vector<einsums::RuntimeTensor<double> const*>{&e_shift, &e_shift}, {1.0, 1.0});
            cg::direct_division(1.0, R_in, D_ij, 0.0, &step_ij);
            cg::axpby(-1.0, step_ij, 1.0, &T_io);
        }
        graph.annotate_dims(R_in, {"npno", "npno"});
        graph.annotate_dims(e_shift, {"npno"});
        graph.annotate_dims(T_io, {"npno", "npno"});
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    void run(einsums::Tensor<double, 2>& R_ij, einsums::RuntimeTensor<double>& e_s,
             einsums::Tensor<double, 2>& T_ij) {
        graph.clear_bindings();
        graph.bind("R_in", R_ij, "e_shift", e_s, "T_io", T_ij);
        graph.execute();
    }
};

/// Reusable per-thread symbolic ComputeGraph for closed-shell 3D T3/L3 Jacobi updates via DenominatorFusion:
///   T_io(a,b,c) -= R_in(a,b,c) / (e_shift(a) + e_shift(b) + e_shift(c)).
struct DlpnoTripletUpdateGraph {
    einsums::compute_graph::Graph graph{"dlpno_T3_update_tpl"};
    einsums::Tensor<double, 3> R_in{"R_in", 1, 1, 1};
    einsums::RuntimeTensor<double> e_shift{"e_shift", {1}};
    einsums::Tensor<double, 3> T_io{"T_io", 1, 1, 1};

    DlpnoTripletUpdateGraph() {
        namespace cg = einsums::compute_graph;
        auto& D_ijk = graph.declare_runtime_tensor<double>("D_ijk", {1, 1, 1}, true);
        auto& step_ijk = graph.declare_runtime_tensor<double>("step_ijk", {1, 1, 1}, true);
        {
            cg::CaptureGuard const guard(graph);
            cg::outer_sum(&D_ijk, std::vector<einsums::RuntimeTensor<double> const*>{&e_shift, &e_shift, &e_shift},
                          {1.0, 1.0, 1.0});
            cg::direct_division(1.0, R_in, D_ijk, 0.0, &step_ijk);
            cg::axpby(-1.0, step_ijk, 1.0, &T_io);
        }
        graph.annotate_dims(R_in, {"ntno", "ntno", "ntno"});
        graph.annotate_dims(e_shift, {"ntno"});
        graph.annotate_dims(T_io, {"ntno", "ntno", "ntno"});
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    void run(const einsums::Tensor<double, 3>& R_ijk, const einsums::RuntimeTensor<double>& e_s,
             einsums::Tensor<double, 3>& T_ijk) {
        graph.clear_bindings();
        graph.bind("R_in", R_ijk, "e_shift", e_s, "T_io", T_ijk);
        graph.execute();
    }
};

/// Reusable per-thread symbolic ComputeGraph for open-shell spin-resolved 3D T3 updates via DenominatorFusion:
///   T_io(a,b,c) -= R_in(a,b,c) / (e0(a) + e1(b) + e2(c)).
struct DlpnoRoTripletUpdateGraph {
    einsums::compute_graph::Graph graph{"dlpno_ro_T3_update_tpl"};
    einsums::Tensor<double, 3> R_in{"R_in", 1, 1, 1};
    einsums::RuntimeTensor<double> e0{"e0", {1}};
    einsums::RuntimeTensor<double> e1{"e1", {1}};
    einsums::RuntimeTensor<double> e2{"e2", {1}};
    einsums::Tensor<double, 3> T_io{"T_io", 1, 1, 1};

    DlpnoRoTripletUpdateGraph() {
        namespace cg = einsums::compute_graph;
        auto& D_ijk = graph.declare_runtime_tensor<double>("D_ijk", {1, 1, 1}, true);
        auto& step_ijk = graph.declare_runtime_tensor<double>("step_ijk", {1, 1, 1}, true);
        {
            cg::CaptureGuard const guard(graph);
            cg::outer_sum(&D_ijk, std::vector<einsums::RuntimeTensor<double> const*>{&e0, &e1, &e2}, {1.0, 1.0, 1.0});
            cg::direct_division(1.0, R_in, D_ijk, 0.0, &step_ijk);
            cg::axpby(-1.0, step_ijk, 1.0, &T_io);
        }
        graph.annotate_dims(R_in, {"ntno", "ntno", "ntno"});
        graph.annotate_dims(e0, {"ntno"});
        graph.annotate_dims(e1, {"ntno"});
        graph.annotate_dims(e2, {"ntno"});
        graph.annotate_dims(T_io, {"ntno", "ntno", "ntno"});
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    void run(const einsums::Tensor<double, 3>& R_ijk, const einsums::RuntimeTensor<double>& ea,
             const einsums::RuntimeTensor<double>& eb, const einsums::RuntimeTensor<double>& ec,
             einsums::Tensor<double, 3>& T_ijk) {
        graph.clear_bindings();
        graph.bind("R_in", R_ijk, "e0", ea, "e1", eb, "e2", ec, "T_io", T_ijk);
        graph.execute();
    }
};

// A symbolic replay can hold all three intermediate tensors simultaneously.
// Retain the two-buffer bound for permutations and the destination as well.
inline size_t quad_projection_workspace(size_t n_old, size_t n_new) {
    const size_t old2 = checked_mul_size(n_old, n_old), new2 = checked_mul_size(n_new, n_new);
    const size_t cross = checked_mul_size(n_old, n_new);
    const size_t first = checked_mul_size(cross, old2), last = checked_mul_size(cross, new2);
    const size_t scratch = checked_add_size(checked_add_size(first, last), checked_mul_size(old2, new2));
    return std::max(scratch, checked_mul_size(2, std::max({first, last, checked_mul_size(new2, new2)})));
}

void report_ccsdtq_phase(const char* phase, std::chrono::steady_clock::time_point& start, int print);

/// Eqs. (83)--(85). Reserve at most one eighth of the job memory for
/// simultaneous XPNO target tiles, with a minimum of one target per worker.
/// Preflight also charges projection scratch and the streamed source separately.
inline size_t xpno_tile_capacity(size_t target_words, size_t memory, size_t threads) {
    const size_t bytes = checked_mul_size(sizeof(double), target_words);
    return bytes ? std::max<size_t>(1, memory / 8 / threads / bytes) : 1;
}

inline size_t xpno_tile_size(size_t nx, size_t memory, size_t threads) {
    const size_t nx2 = checked_mul_size(nx, nx);
    return xpno_tile_capacity(checked_mul_size(nx2, nx2), memory, threads);
}

/// Dispatch the heaviest canonical pairs first. Only the pair owner modifies its task list.
template <typename Tasks, typename Ranks>
auto xpno_pair_order(const Tasks& tasks, const Ranks& ranks) {
    std::vector<std::pair<size_t, int>> pairs;
    for (int kl = 0; kl < static_cast<int>(tasks.size()); ++kl) {
        if (tasks[kl].empty()) continue;
        const size_t nx = ranks[kl];
        pairs.emplace_back(checked_mul_size(tasks[kl].size(), nx * nx * nx * nx), kl);
    }
    std::sort(pairs.rbegin(), pairs.rend());
    return pairs;
}

/// Jiang 2026, Eqs. (94) and (96). With S(a,A) = <TNO a|QNO A>, contract
/// u(E) = sum_e S(e,E) K(e) before lifting the three free indices to the TNOs.
/// K is F_me or (me|ni). The spin case fixes the position of E in T4.
struct QuadT4ToR3VectorGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 4> T{"T", 1, 1, 1, 1};
    einsums::Tensor<double, 2> S{"S", 1, 1};
    einsums::Tensor<double, 1> K{"K", 1};
    einsums::Tensor<double, 3> R{"R", 1, 1, 1};

    explicit QuadT4ToR3VectorGraph(const char* contraction) : DlpnoSymbolicGraph("T4_to_R3_vector") {
        namespace cg = einsums::compute_graph;
        auto& u = graph.scratch<double, 1>("u", 1);
        auto& W_ABC = graph.scratch<double, 3>("W_ABC", 1, 1, 1);
        auto& W_cAB = graph.scratch<double, 3>("W_cAB", 1, 1, 1);
        auto& W_bcA = graph.scratch<double, 3>("W_bcA", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("E <- eE ; e", 0.0, &u, 1.0, S, K);
            cg::einsum(cg::EinsumFormatString(contraction), 0.0, &W_ABC, 1.0, u, T);
            cg::einsum("cAB <- cC ; ABC", 0.0, &W_cAB, 1.0, S, W_ABC);
            cg::einsum("bcA <- bB ; cAB", 0.0, &W_bcA, 1.0, S, W_cAB);
            cg::einsum("abc <- aA ; bcA", 0.0, &R, 1.0, S, W_bcA);
        }
        graph.annotate_dims(T, {"nq", "nq", "nq", "nq"});
        graph.annotate_dims(S, {"nt", "nq"});
        graph.annotate_dims(K, {"nt"});
        graph.annotate_dims(R, {"nt", "nt", "nt"});
        finalize_symbolic();
    }
};

/// Eq. (95) only. A small TNO projection can be cheaper when reused for
/// several particle terms. Use a conservative rank crossover of q/t >= 1 + 1/uses.
/// Never retain this four-index scratch across sources or use it for Eqs. (94),(96).
inline bool reuse_t4_projection(size_t q, size_t t, size_t uses) {
    return t > 0 && q > t && uses * (q - t) >= t;
}

/// Eq. (95). Transform the two contracted legs of (ae|mf) instead of all four
/// legs of T4. W(a,B,C) = sum_{EF} K(F,a,E) T(E,F,B,C), then lift B and C.
/// The output order implements the corresponding term of P(a/bc).
struct QuadT4ToR3ParticleGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 4> T{"T", 1, 1, 1, 1};
    einsums::Tensor<double, 2> S{"S", 1, 1};
    einsums::Tensor<double, 3> K{"K", 1, 1, 1};
    einsums::Tensor<double, 3> R{"R", 1, 1, 1};

    QuadT4ToR3ParticleGraph(const char* integrals, const char* contraction, const char* output)
        : DlpnoSymbolicGraph("T4_to_R3_particle") {
        namespace cg = einsums::compute_graph;
        auto& K_Efa = graph.scratch<double, 3>("K_Efa", 1, 1, 1);
        auto& K_FaE = graph.scratch<double, 3>("K_FaE", 1, 1, 1);
        auto& W_aBC = graph.scratch<double, 3>("W_aBC", 1, 1, 1);
        auto& W_caB = graph.scratch<double, 3>("W_caB", 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum(cg::EinsumFormatString(integrals), 0.0, &K_Efa, 1.0, S, K);
            cg::einsum("FaE <- fF ; Efa", 0.0, &K_FaE, 1.0, S, K_Efa);
            cg::einsum(cg::EinsumFormatString(contraction), 0.0, &W_aBC, 1.0, K_FaE, T);
            cg::einsum("caB <- cC ; aBC", 0.0, &W_caB, 1.0, S, W_aBC);
            cg::einsum(cg::EinsumFormatString(output), 0.0, &R, 1.0, S, W_caB);
        }
        graph.annotate_dims(T, {"nq", "nq", "nq", "nq"});
        graph.annotate_dims(S, {"nt", "nq"});
        graph.annotate_dims(K, {"nt", "nt", "nt"});
        graph.annotate_dims(R, {"nt", "nt", "nt"});
        finalize_symbolic();
    }
};

// Invert the sorted domains built by invert_map, chain_maps and the ij
// intersection. Use direct addressing for compact spans and binary search
// on the original labels when a few remote orbitals would dominate storage.
class DomainIndex {
    std::vector<int> entries_;
    int first_ = -1;

   public:
    void reset(const std::vector<int>& labels) {
        assert(std::is_sorted(labels.begin(), labels.end()));
        const size_t span = labels.empty() ? 0 : static_cast<size_t>(labels.back() - labels.front()) + 1;
        if (span == 0 || span > 4 * labels.size()) {
            first_ = -1;
            entries_ = labels;
        } else {
            first_ = labels.front();
            entries_.assign(span, -1);
            for (size_t i = 0; i < labels.size(); ++i) entries_[labels[i] - first_] = i;
        }
    }

    int operator[](int global) const {
        if (first_ >= 0) {
            const size_t offset = static_cast<size_t>(global) - first_;
            return offset < entries_.size() ? entries_[offset] : -1;
        }
        const auto it = std::lower_bound(entries_.begin(), entries_.end(), global);
        return it != entries_.end() && *it == global ? static_cast<int>(it - entries_.begin()) : -1;
    }

    size_t bytes() const { return sizeof(*this) + entries_.capacity() * sizeof(int); }
};

/// Gather one sparse DF row into a contiguous Einsums tensor. Index only
/// the active domain, without constructing a dynamic index vector per element.
inline void gather_df_row(einsums::Tensor<double, 2>& dest, size_t row,
                          const einsums::Tensor<double, 2>& src, int source_row,
                          const std::vector<int>& domain, const DomainIndex& dense) {
    // A semi-internal block may follow the gathered PAOs in the destination.
    assert(domain.size() <= dest.dim(1));
    auto* out = dest.data() + row * dest.dim(1);
    // A screened row or column is a structural zero, as in gather_df_uv.
    if (source_row < 0) {
        std::fill_n(out, domain.size(), 0.0);
        return;
    }
    const auto* values = src.data() + source_row * src.dim(1);
    for (size_t u = 0; u < domain.size(); ++u) {
        const int col = dense[domain[u]];
        out[u] = col < 0 ? 0.0 : values[col];
    }
}

// Symmetric PAO address within one RI center, after translating both global indices.
inline size_t local_pao_pair(size_t u, size_t v) {
    const size_t hi = std::max(u, v);
    return hi * (hi + 1) / 2 + std::min(u, v);
}

/// Expand (Q|uv) from the symmetric sparse PAO-pair map. Both triangles
/// share one lookup. The extended CCSD domain can also be rectangular.
inline void gather_df_uv(einsums::Tensor<double, 2>& Q_uv, const einsums::Tensor<double, 1>& packed,
                         const std::vector<int>& pairs, const DomainIndex& local, const std::vector<int>& paos_u,
                         const std::vector<int>& paos_v) {
    const bool symmetric = &paos_u == &paos_v;
    const size_t nv = paos_v.size();
    assert(paos_u.size() == Q_uv.dim(0) && nv == Q_uv.dim(1));
    const auto* values = packed.data();
    auto* out = Q_uv.data();
    for (size_t u = 0; u < paos_u.size(); ++u) {
        const int a = local[paos_u[u]];
        const size_t end = symmetric ? u + 1 : nv;
        for (size_t v = 0; v < end; ++v) {
            const int b = local[paos_v[v]];
            const int uv = a < 0 || b < 0 ? -1 : pairs[local_pao_pair(a, b)];
            const double value = uv < 0 ? 0.0 : values[uv];
            out[u * nv + v] = value;
            if (symmetric) out[v * nv + u] = value;
        }
    }
}

// Retain at most this many neighbor projections per spin and one shared streaming buffer.
// The self block is pinned separately because it spans multiple neighbor contractions.
inline constexpr size_t t3_neighbor_slots = 4;

/// Per-worker upper bound in doubles. Count the source, both QNO
/// permutations, all symbolic scratch and up to one overlap per (n,x).
/// The shared L and M banks and the input DF slices are charged separately.
inline size_t delta_lm_workspace_words(size_t l, size_t p, size_t q) {
    const size_t pp = checked_mul_size(p, p), qq = checked_mul_size(q, q), pq = checked_mul_size(p, q);
    const size_t source = checked_mul_size(3, checked_mul_size(qq, qq));
    const size_t mixed = checked_mul_size(pq, checked_add_size(pp, checked_add_size(pq, qq)));
    const size_t slices = checked_mul_size(l, checked_mul_size(2, checked_add_size(pp, checked_add_size(pq, qq))));
    const size_t overlaps = checked_mul_size(checked_add_size(1, checked_mul_size(l, l)), pq);
    return checked_add_size(checked_add_size(source, mixed), checked_add_size(slices, overlaps));
}

/// SI Eqs. (S13), (S15) and the corresponding RO spin blocks. Upper-case
/// virtual indices are QNOs and lower-case indices are pair PNOs. Transform
/// the contracted legs of (me|nf) instead of expanding T4 to PNO^4. Both
/// equations consume one QNO source and accumulate directly in their banks.
struct QuadDeltaLMGraph : DlpnoSymbolicGraph {
    einsums::Tensor<double, 4> T{"T", 1, 1, 1, 1}, M{"M", 1, 1, 1, 1};
    einsums::Tensor<double, 3> g{"g", 1, 1, 1}, L{"L", 1, 1, 1};
    einsums::Tensor<double, 2> S{"S", 1, 1}, gx{"gx", 1, 1};

    QuadDeltaLMGraph(const char* order_L, double factor_L, const char* order_M, double factor_M)
        : DlpnoSymbolicGraph("ccsdtq_delta_L_M") {
        namespace cg = einsums::compute_graph;
        auto& Fme = graph.scratch<double, 3>("Fme", 1, 1, 1);
        auto& EFm = graph.scratch<double, 3>("EFm", 1, 1, 1);
        auto& EFAB = graph.scratch<double, 4>("EFAB", 1, 1, 1, 1);
        auto& mAB = graph.scratch<double, 3>("mAB", 1, 1, 1);
        auto& bmA = graph.scratch<double, 3>("bmA", 1, 1, 1);
        auto& abm = graph.scratch<double, 3>("abm", 1, 1, 1);
        auto& eF = graph.scratch<double, 2>("eF", 1, 1);
        auto& FABC = graph.scratch<double, 4>("FABC", 1, 1, 1, 1);
        auto& cFAB = graph.scratch<double, 4>("cFAB", 1, 1, 1, 1);
        auto& bcFA = graph.scratch<double, 4>("bcFA", 1, 1, 1, 1);
        auto& abcF = graph.scratch<double, 4>("abcF", 1, 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            // L_xmab += (me|nf) S_eE S_fF T_EFAB S_aA S_bB.
            cg::einsum("Fme <- fF ; mef", &Fme, S, g);
            cg::einsum("EFm <- eE ; Fme", &EFm, S, Fme);
            cg::permute(cg::PermuteFormatString(order_L), 0.0, &EFAB, 1.0, T);
            cg::einsum("mAB <- EFm ; EFAB", &mAB, EFm, EFAB);
            cg::einsum("bmA <- bB ; mAB", &bmA, S, mAB);
            cg::einsum("abm <- aA ; bmA", &abm, S, bmA);
            cg::permute("mab <- abm", 1.0, &L, factor_L, abm);

            // M_eabc += (xe|nf) S_fF T_FABC S_aA S_bB S_cC.
            // Each step contracts a trailing contiguous axis. Only the
            // final multiply touches the PNO^4 destination.
            cg::einsum("eF <- ef ; fF", &eF, gx, S);
            cg::permute(cg::PermuteFormatString(order_M), 0.0, &FABC, 1.0, T);
            cg::einsum("cFAB <- cC ; FABC", &cFAB, S, FABC);
            cg::einsum("bcFA <- bB ; cFAB", &bcFA, S, cFAB);
            cg::einsum("abcF <- aA ; bcFA", &abcF, S, bcFA);
            cg::einsum("eabc <- eF ; abcF", 1.0, &M, factor_M, eF, abcF);
        }
        graph.annotate_dims(T, {"q", "q", "q", "q"});
        graph.annotate_dims(S, {"p", "q"});
        graph.annotate_dims(g, {"l", "p", "p"});
        graph.annotate_dims(gx, {"p", "p"});
        // gx is the read-only x slice of g on every replay.
        graph.declare_alias(graph.find_tensor_id_by_ptr(&gx), graph.find_tensor_id_by_ptr(&g));
        graph.annotate_dims(L, {"l", "p", "p"});
        graph.annotate_dims(M, {"p", "p", "p", "p"});
        // Keep the two explicit permutations in the small QNO space.
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    void run(const einsums::Tensor<double, 4>& source, const einsums::Tensor<double, 2>& overlap,
             const einsums::Tensor<double, 3>& integrals, int x, einsums::Tensor<double, 4>& delta_L,
             einsums::Tensor<double, 4>& delta_M) {
        auto g_x = integrals(x, einsums::All, einsums::All);
        auto L_x = delta_L(x, einsums::All, einsums::All, einsums::All);
        execute_bound("T", source, "S", overlap, "g", integrals, "gx", g_x, "L", L_x, "M", delta_M);
    }
};

/// Project all three indices with the same overlap. The output can be a residual view.
void project_3d_tno_into(const einsums::Tensor<double, 3>& A, const einsums::Tensor<double, 2>& X,
                         int dim_old, int dim_new, double alpha, double beta, einsums::TensorView<double, 3> out);
void project_3d_tno_permuted_into(const einsums::Tensor<double, 3>& A, const einsums::Tensor<double, 2>& X,
                                  int dim_old, int dim_new, const char* order, einsums::Tensor<double, 3>& out);

/// Reverse-mode projection shared by the RHF and ROHF Lambda3 scatters.
/// One graph per worker, independent of triplet count and of the spin case.
struct Lambda3Projection : DlpnoSymbolicGraph {
    einsums::Tensor<double, 3> source{"source", 1, 1, 1};
    einsums::Tensor<double, 2> overlap{"overlap", 1, 1};
    einsums::Tensor<double, 3> destination{"destination", 1, 1, 1};
    einsums::Tensor<double, 3> projected{"projected", 1, 1, 1};
    einsums::Tensor<double, 3> permuted{"permuted", 1, 1, 1};

    Lambda3Projection();
    // The returned cube remains valid until the next projection on this worker.
    const einsums::Tensor<double, 3>& run(const einsums::Tensor<double, 3>& density,
                                          const einsums::Tensor<double, 2>& S);
};

/// Reusable per-thread symbolic ComputeGraph for 4-index QNO/XPNO overlap projection:
///   T_out(a,b,c,d) = sum_{I,J,K,L} S(a,I) S(b,J) S(c,K) S(d,L) T_in(I,J,K,L).
struct DlpnoQuadProj4Graph {
    einsums::compute_graph::Graph graph{"dlpno_q4_proj_tpl"};
    einsums::Tensor<double, 4> T_in{"T_in", 1, 1, 1, 1};
    einsums::Tensor<double, 2> S{"S", 1, 1};
    einsums::Tensor<double, 4> T_out{"T_out", 1, 1, 1, 1};

    DlpnoQuadProj4Graph() {
        namespace cg = einsums::compute_graph;
        auto& t1 = graph.scratch<double, 4>("q4_proj_t1", 1, 1, 1, 1);
        auto& t2 = graph.scratch<double, 4>("q4_proj_t2", 1, 1, 1, 1);
        auto& t3 = graph.scratch<double, 4>("q4_proj_t3", 1, 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("dIJK <- dL ; IJKL", 0.0, &t1, 1.0, S, T_in);
            cg::einsum("cdIJ <- cK ; dIJK", 0.0, &t2, 1.0, S, t1);
            cg::einsum("bcdI <- bJ ; cdIJ", 0.0, &t3, 1.0, S, t2);
            cg::einsum("abcd <- aI ; bcdI", 0.0, &T_out, 1.0, S, t3);
        }
        graph.annotate_dims(T_in, {"n_old", "n_old", "n_old", "n_old"});
        graph.annotate_dims(S, {"n_new", "n_old"});
        graph.annotate_dims(T_out, {"n_new", "n_new", "n_new", "n_new"});
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    template <typename OutTensor>
    void run(const einsums::Tensor<double, 4>& A, const einsums::Tensor<double, 2>& S_ovlp, OutTensor& out) {
        graph.clear_bindings();
        graph.bind("T_in", A, "S", S_ovlp, "T_out", out);
        graph.execute();
    }
};

/// Reusable per-thread symbolic ComputeGraph for transposed 4-index XPNO -> QNO back-projection:
///   T_out(a,b,c,d) = sum_{I,J,K,L} S(I,a) S(J,b) S(K,c) S(L,d) T_in(I,J,K,L).
struct DlpnoQuadProj4TransGraph {
    einsums::compute_graph::Graph graph{"dlpno_q4_proj_trans_tpl"};
    einsums::Tensor<double, 4> T_in{"T_in", 1, 1, 1, 1};
    einsums::Tensor<double, 2> S{"S", 1, 1};
    einsums::Tensor<double, 4> T_out{"T_out", 1, 1, 1, 1};

    DlpnoQuadProj4TransGraph() {
        namespace cg = einsums::compute_graph;
        auto& t1 = graph.scratch<double, 4>("q4_proj_t1", 1, 1, 1, 1);
        auto& t2 = graph.scratch<double, 4>("q4_proj_t2", 1, 1, 1, 1);
        auto& t3 = graph.scratch<double, 4>("q4_proj_t3", 1, 1, 1, 1);
        {
            cg::CaptureGuard const guard(graph);
            cg::einsum("dIJK <- Ld ; IJKL", 0.0, &t1, 1.0, S, T_in);
            cg::einsum("cdIJ <- Kc ; dIJK", 0.0, &t2, 1.0, S, t1);
            cg::einsum("bcdI <- Jb ; cdIJ", 0.0, &t3, 1.0, S, t2);
            cg::einsum("abcd <- Ia ; bcdI", 0.0, &T_out, 1.0, S, t3);
        }
        graph.annotate_dims(T_in, {"n_old", "n_old", "n_old", "n_old"});
        graph.annotate_dims(S, {"n_old", "n_new"});
        graph.annotate_dims(T_out, {"n_new", "n_new", "n_new", "n_new"});
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    template <typename OutTensor>
    void run(const einsums::Tensor<double, 4>& A, const einsums::Tensor<double, 2>& S_ovlp, OutTensor& out) {
        graph.clear_bindings();
        graph.bind("T_in", A, "S", S_ovlp, "T_out", out);
        graph.execute();
    }
};

/// Reusable per-thread symbolic ComputeGraph for closed-shell 4D T4 Jacobi update (+ optional ||R||^2)
/// via DenominatorFusion. Pass compute_norm = false when the caller already computed ||R||^2 before damping.
struct DlpnoQuadUpdateGraph {
    einsums::compute_graph::Graph graph{"dlpno_T4_update_tpl"};
    einsums::Tensor<double, 4> R_in{"R_in", 1, 1, 1, 1};
    einsums::RuntimeTensor<double> e_shift{"e_shift", {1}};
    einsums::Tensor<double, 4> T_io{"T_io", 1, 1, 1, 1};
    double r_norm2 = 0.0;

    explicit DlpnoQuadUpdateGraph(bool compute_norm = true) {
        namespace cg = einsums::compute_graph;
        auto& D_upd = graph.declare_runtime_tensor<double>("D_upd", {1, 1, 1, 1}, true);
        auto& step_ijkl = graph.declare_runtime_tensor<double>("step_ijkl", {1, 1, 1, 1}, true);
        {
            cg::CaptureGuard const guard(graph);
            cg::outer_sum(&D_upd,
                          std::vector<einsums::RuntimeTensor<double> const*>{&e_shift, &e_shift, &e_shift, &e_shift},
                          {1.0, 1.0, 1.0, 1.0});
            cg::direct_division(1.0, R_in, D_upd, 0.0, &step_ijkl);
            cg::axpby(-1.0, step_ijkl, 1.0, &T_io);
            if (compute_norm) cg::dot(&r_norm2, R_in, R_in);
        }
        graph.annotate_dims(R_in, {"nqno", "nqno", "nqno", "nqno"});
        graph.annotate_dims(e_shift, {"nqno"});
        graph.annotate_dims(T_io, {"nqno", "nqno", "nqno", "nqno"});
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    double run(const einsums::Tensor<double, 4>& R_ijkl, const einsums::RuntimeTensor<double>& e_s,
               einsums::Tensor<double, 4>& T_ijkl) {
        graph.clear_bindings();
        graph.bind("R_in", R_ijkl, "e_shift", e_s, "T_io", T_ijkl);
        graph.execute();
        return r_norm2;
    }
};

/// Reusable per-thread symbolic ComputeGraph for open-shell spin-resolved 4D T4 Jacobi update (+ optional ||R||^2)
/// via DenominatorFusion: T_io(a,b,c,d) -= R_in(a,b,c,d) / (e0(a) + e1(b) + e2(c) + e3(d)).
struct DlpnoRoQuadUpdateGraph {
    einsums::compute_graph::Graph graph{"dlpno_ro_T4_update_tpl"};
    einsums::Tensor<double, 4> R_in{"R_in", 1, 1, 1, 1};
    einsums::RuntimeTensor<double> e0{"e0", {1}};
    einsums::RuntimeTensor<double> e1{"e1", {1}};
    einsums::RuntimeTensor<double> e2{"e2", {1}};
    einsums::RuntimeTensor<double> e3{"e3", {1}};
    einsums::Tensor<double, 4> T_io{"T_io", 1, 1, 1, 1};
    double r_norm2 = 0.0;

    explicit DlpnoRoQuadUpdateGraph(bool compute_norm = true) {
        namespace cg = einsums::compute_graph;
        auto& D_upd = graph.declare_runtime_tensor<double>("D_upd", {1, 1, 1, 1}, true);
        auto& step_ijkl = graph.declare_runtime_tensor<double>("step_ijkl", {1, 1, 1, 1}, true);
        {
            cg::CaptureGuard const guard(graph);
            cg::outer_sum(&D_upd,
                          std::vector<einsums::RuntimeTensor<double> const*>{&e0, &e1, &e2, &e3},
                          {1.0, 1.0, 1.0, 1.0});
            cg::direct_division(1.0, R_in, D_upd, 0.0, &step_ijkl);
            cg::axpby(-1.0, step_ijkl, 1.0, &T_io);
            if (compute_norm) cg::dot(&r_norm2, R_in, R_in);
        }
        graph.annotate_dims(R_in, {"nqno", "nqno", "nqno", "nqno"});
        graph.annotate_dims(e0, {"nqno"});
        graph.annotate_dims(e1, {"nqno"});
        graph.annotate_dims(e2, {"nqno"});
        graph.annotate_dims(e3, {"nqno"});
        graph.annotate_dims(T_io, {"nqno", "nqno", "nqno", "nqno"});
        graph.apply<cg::passes::DenominatorFusion>();
        graph.apply<cg::passes::Materialization>();
        graph.apply<cg::passes::FreeInsertion>(std::size_t{0});
    }

    double run(const einsums::Tensor<double, 4>& R_ijkl, const einsums::RuntimeTensor<double>& ea,
               const einsums::RuntimeTensor<double>& eb, const einsums::RuntimeTensor<double>& ec,
               const einsums::RuntimeTensor<double>& ed, einsums::Tensor<double, 4>& T_ijkl) {
        graph.clear_bindings();
        graph.bind("R_in", R_ijkl, "e0", ea, "e1", eb, "e2", ec, "e3", ed, "T_io", T_ijkl);
        graph.execute();
        return r_norm2;
    }
};

/// Reusable Einsums ComputeGraph Pulay DIIS driver backed by cg::DiisAccelerator<double>
/// and a captured cg::Graph containing cg::accelerator_step.
/// Eliminates flattening/copying into Psi4 Vectors for all in-core DLPNO iterative solves.
/// All registered amplitude/residual tensors must keep stable storage across iterations.
struct DlpnoDiisGraph {
    std::string name_;
    int max_vecs_ = 0;
    bool finalized_ = false;
    // Destroy the graph and accelerator before the views registered with them.
    std::vector<einsums::RuntimeTensorView<double>> amp_views_;
    std::vector<einsums::RuntimeTensorView<double>> err_views_;
    std::shared_ptr<einsums::compute_graph::DiisAccelerator<double>> acc_;
    std::unique_ptr<einsums::compute_graph::Graph> graph_;

    DlpnoDiisGraph(int max_vecs, std::string name)
        : name_(std::move(name)), max_vecs_(max_vecs) {}

    DlpnoDiisGraph(const DlpnoDiisGraph&) = delete;
    DlpnoDiisGraph& operator=(const DlpnoDiisGraph&) = delete;

    bool enabled() const { return max_vecs_ >= 2; }

    template <size_t Rank>
    void add_pair(einsums::Tensor<double, Rank>& amp, const einsums::Tensor<double, Rank>& err) {
        if (amp.size() == 0) return;
        amp_views_.emplace_back(amp);
        err_views_.emplace_back(err);
    }

    // Only the orthonormal prefix is live during Pulay extrapolation.
    template <size_t Rank, size_t ErrorRank>
    void add_prefix(einsums::Tensor<double, Rank>& T, einsums::Tensor<double, ErrorRank>& R, size_t words) {
        if (!words) return;
        assert(words <= T.size() && words <= R.size());
        const einsums::Dim<1> dim{words};
        amp_views_.emplace_back(einsums::TensorView<double, 1>(T.data(), dim));
        err_views_.emplace_back(einsums::TensorView<double, 1>(R.data(), dim));
    }

    // Dense contractions, independent Pulay coordinates. The ij and ji blocks
    // share one PNO frame. AB(ji) is independent of AB(ij), unlike AA and BB.
    using Pair = einsums::Tensor<double, 2>;
    struct Doubles {
        Pair *T, *R, *Tji, *Rji;
        size_t n, allowed;
        bool same_spin, mixed_spin, dense = false;

        size_t words() const {
            if (mixed_spin || (!same_spin && T != Tji)) return allowed * n;
            if (same_spin) return allowed ? allowed * (allowed - 1) / 2 : 0;
            return n * (n + 1) / 2;
        }

        // Never impose a symmetry on a nonconforming amplitude or residual.
        bool symmetric(const double* X, const double* Y) const {
            for (size_t a = 0; a < n; ++a) {
                for (size_t b = 0; b < n; ++b) {
                    const double x = X[a * n + b];
                    if (!std::isfinite(x)) return false;
                    if (a >= allowed || (same_spin && b >= allowed)) {
                        if (x != 0.0) return false;
                    }
                    if (mixed_spin) continue;
                    if (!(std::abs(x - Y[b * n + a]) <= 1.e-14)) return false;
                    if (same_spin && std::abs(x + X[b * n + a]) > 1.e-14) return false;
                }
            }
            return true;
        }

        // sqrt(multiplicity) on BOTH sides preserves the dense Pulay Gram
        // matrix, including relative weights against singles and higher ranks.
        // Gather forward, scatter backward so no second T2/R2 bank is needed.
        void transform(double* X, double* Y, bool expand) const {
            if (mixed_spin || dense) return;
            const double root2 = std::sqrt(2.0);
            if (!same_spin && X != Y) {
                for (size_t ab = 0; ab < n * n; ++ab) X[ab] *= expand ? 1.0 / root2 : root2;
            } else if (!expand) {
                size_t p = 0;
                for (size_t a = 0; a < allowed; ++a)
                    for (size_t b = a + same_spin; b < allowed; ++b)
                        X[p++] = X[a * n + b] * (same_spin ? 2.0 : a == b ? 1.0 : root2);
            } else {
                size_t p = words();
                for (size_t a = allowed; a-- > 0;)
                    for (size_t b = allowed; b-- > a + same_spin;)
                        X[a * n + b] = X[--p] / (same_spin ? 2.0 : a == b ? 1.0 : root2);
                for (size_t a = 0; a < allowed; ++a) {
                    if (same_spin) X[a * n + a] = 0.0;
                    std::fill(X + a * n + allowed, X + (a + 1) * n, 0.0);
                    for (size_t b = 0; b < a; ++b)
                        X[a * n + b] = same_spin ? -X[b * n + a] : X[b * n + a];
                }
            }
            if (expand && X != Y)
                for (size_t a = 0; a < n; ++a)
                    for (size_t b = 0; b < n; ++b) Y[b * n + a] = X[a * n + b];
        }
    };
    std::vector<Doubles> doubles_;
    size_t doubles_begin_ = 0;
    bool registered_ = false;

    void add_doubles(Pair& T, Pair& R, Pair& Tji, Pair& Rji, bool same_spin = false,
                     bool mixed_spin = false, int excluded = 0) {
        if (!enabled()) return;
        if (!T.size() || !Tji.size()) {
            add_pair(T, R);
            if (&T != &Tji) add_pair(Tji, Rji);
            return;
        }
        const size_t n = T.dim(0);
        if (T.stride(1) != 1 || T.size() != Tji.size() || excluded < 0 || n < static_cast<size_t>(excluded)) {
            add_pair(T, R);
            if (&T != &Tji) add_pair(Tji, Rji);
            return;
        }
        doubles_.push_back({&T, &R, &Tji, &Rji, n, same_spin && &T == &Tji ? 0 : n - excluded,
                            same_spin, mixed_spin});
    }

    bool pack_doubles() {
        if (doubles_.empty()) return false;
        bool changed = false;
#pragma omp parallel for reduction(|| : changed) schedule(dynamic, 16) if(doubles_.size() > 128)
        for (size_t k = 0; k < doubles_.size(); ++k) {
            auto& ij = doubles_[k];
            if (!ij.dense && (!ij.symmetric(ij.T->data(), ij.Tji->data()) ||
                              !ij.symmetric(ij.R->data(), ij.Rji->data()))) {
                ij.dense = true;
                changed = true;
            }
        }
        // A changed coordinate space invalidates both disk and graph histories.
        const bool restart = registered_ && changed;
        if (!registered_ || changed) {
            if (!registered_) doubles_begin_ = amp_views_.size();
            graph_.reset();
            acc_.reset();
            finalized_ = false;
            amp_views_.erase(amp_views_.begin() + doubles_begin_, amp_views_.end());
            err_views_.erase(err_views_.begin() + doubles_begin_, err_views_.end());
            for (auto& ij : doubles_) {
                if (!ij.dense) {
                    add_prefix(*ij.T, *ij.R, ij.words());
                } else {
                    add_pair(*ij.T, *ij.R);
                    if (ij.T != ij.Tji) add_pair(*ij.Tji, *ij.Rji);
                }
            }
            registered_ = true;
        }
        transform_doubles(false);
        return restart;
    }

    void transform_doubles(bool expand) {
        if (doubles_.empty()) return;
#pragma omp parallel for schedule(dynamic, 16) if(doubles_.size() > 128)
        for (size_t k = 0; k < doubles_.size(); ++k) {
            const auto& ij = doubles_[k];
            ij.transform(ij.T->data(), ij.Tji->data(), expand);
            ij.transform(ij.R->data(), ij.Rji->data(), expand);
        }
    }

    void finalize() {
        if (finalized_ || (!doubles_.empty() && !registered_)) return;
        finalized_ = true;
        if (!enabled() || amp_views_.empty()) return;
        namespace cg = einsums::compute_graph;
        acc_ = std::make_shared<cg::DiisAccelerator<double>>(max_vecs_);
        for (size_t i = 0; i < amp_views_.size(); ++i) {
            cg::accelerator_add_pair(acc_.get(), &amp_views_[i], &err_views_[i]);
        }
        graph_ = std::make_unique<cg::Graph>(name_);
        {
            cg::CaptureGuard const guard(*graph_);
            cg::accelerator_step(acc_);
        }
    }

    void step() {
        pack_doubles();
        if (!finalized_) finalize();
        if (graph_) graph_->execute();
        transform_doubles(true);
    }

    void reset() {
        if (acc_) acc_->reset();
    }

    size_t subspace_size() const {
        return acc_ ? acc_->history_size() : 0;
    }
};

// D. A. Matthews, Mol. Phys. (2020), doi:10.1080/00268976.2020.1757774,
// Eqs. (20)-(26). One signed input/output pair for the entire highest
// rank. Neither DIIS nor a damped iterate is the raw Jacobi output.
struct JacobiSecant {
    double input = std::numeric_limits<double>::quiet_NaN(), output = 0.0;

    double damping(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) throw PSIEXCEPTION("Nonfinite DLPNO partial energy.");
        const double dx = x - input, dy = y - output;
        const double noise = 64 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::abs(x), std::abs(input)});
        input = x;
        output = y;
        if (!std::isfinite(dx) || !std::isfinite(dy) || std::abs(dx) <= noise) return 0.0;
        // m/(m-1) = dy/(dy-dx), avoiding a large intermediate slope.
        return std::signbit(dx) != std::signbit(dy) ? dy / (dy - dx) : 0.0;
    }

    template <size_t Rank>
    static double energy(const einsums::Tensor<double, Rank>& F, size_t a) {
        if constexpr (Rank == 1) return F(a);
        else return F(a, a);
    }

    // A = sum_ab K_ab T_ab. For same-spin pairs the antisymmetric T
    // automatically selects the antisymmetric part of K.
    template <size_t Rank>
    double pair(const DlpnoDiisGraph::Pair& T, const DlpnoDiisGraph::Pair& R, const DlpnoDiisGraph::Pair& K,
                const einsums::Tensor<double, Rank>& Fa, const einsums::Tensor<double, Rank>& Fb,
                double Fij, double shift = 0.0) {
        double x = 0.0, delta = 0.0;
        for (size_t a = 0; a < T.dim(0); ++a)
            for (size_t b = 0; b < T.dim(1); ++b) {
                const double gap = energy(Fa, a) + energy(Fb, b) - Fij;
                const double D = gap >= 0.0 ? gap + shift : gap - shift;
                x += K(a, b) * T(a, b);
                if (std::abs(D) > 1.e-14) delta -= K(a, b) * R(a, b) / D;
            }
        // Pair updates can run inside an OpenMP region. The outer residual check reports failures.
        // Retain at least 20% of the CCSD step for this local extension of Matthews (2020).
        return std::isfinite(x) && std::isfinite(x + delta) ? std::min(0.8, damping(x, x + delta)) : 0.0;
    }

};

/// Eagerly initialize Einsums 2.0 Tensor liveness tokens serially before OpenMP parallel
/// loops that capture the same shared const Tensor into multiple per-thread ComputeGraphs.
template <typename T>
inline void prime_tensor_liveness_tokens(const std::vector<T>& tensors) {
    for (const auto& t : tensors) {
        (void)t.liveness_token();
    }
}
template <typename T>
inline void prime_tensor_liveness_tokens(const std::vector<std::vector<T>>& nested) {
    for (const auto& row : nested) {
        for (const auto& t : row) {
            (void)t.liveness_token();
        }
    }
}
template <typename T, size_t N>
inline void prime_tensor_liveness_tokens(const std::array<std::vector<T>, N>& arr) {
    for (const auto& vec : arr) {
        for (const auto& t : vec) {
            (void)t.liveness_token();
        }
    }
}

/// Build a unique Einsums 2.0 .etn scratch file path inside Psi4's configured scratch directory.
inline std::string dlpno_etn_scratch_path(const std::string& tag, int fileno, const void* owner) {
    std::string dir = _default_psio_manager_ ? _default_psio_manager_->get_file_path(fileno) : "/tmp/";
    if (!dir.empty() && dir.back() != '/') dir.push_back('/');
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return dir + "psi." + tag + "." + std::to_string(reinterpret_cast<std::uintptr_t>(owner)) + "." +
           std::to_string(stamp) + ".etn";
}

/// Single-writer / lock-free multi-threaded reader Einsums 2.0 .etn binary tensor store
/// for disk-backed TNO and QNO 3-index density-fitted integrals (replaces serialized PSIO reads).
struct EtnTensorStore {
    std::string path;
    std::unique_ptr<einsums::tensor_io::TensorFile> writer;
    std::vector<std::unique_ptr<einsums::tensor_io::TensorFile>> readers;
    std::mutex write_mutex;
    std::exception_ptr write_error;

    // Only packed DF blocks need a separate directory. Standalone entries
    // carry their own rank, dimensions and storage order in the ETN file.
    struct Block {
        size_t record, offset;
        einsums::Dim<3> dims;
    };
    std::unordered_map<std::string, Block> blocks;
    std::vector<double> buffer;
    size_t record = 0, pending = 0;

    ~EtnTensorStore() { cleanup(); }

    void flush_record() {
        if (!pending) return;
        einsums::Tensor<double, 1> packed("DF", buffer.size());
        std::copy(buffer.begin(), buffer.end(), packed.data());
        writer->write("DF_" + std::to_string(record), packed);
        ++record;
        pending = 0;
        buffer.clear();
    }

    void open_write(const std::string& file_path) {
        cleanup();
        path = file_path;
        try {
            writer = std::make_unique<einsums::tensor_io::TensorFile>(
                path, einsums::tensor_io::TensorFile::Mode::Write);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    template <size_t Rank>
    void write(std::string_view name, const einsums::Tensor<double, Rank>& tensor) {
        std::lock_guard<std::mutex> lock(write_mutex);
        // Writes may originate inside an OpenMP loop. Propagate the first failure after the join.
        if (write_error) return;
        try {
            if (!writer) {
                throw PSIEXCEPTION("EtnTensorStore::write called before open_write (or after finish_writes).");
            }
            if constexpr (Rank == 3) {
                // At most 64 blocks, 64 KiB per block and 1 MiB per record.
                constexpr size_t max_words = (1024 * 1024) / sizeof(double);
                if (tensor.size() && tensor.size() <= max_words / 16) {
                    if (pending == 64 || buffer.size() + tensor.size() > max_words) flush_record();
                    blocks.insert_or_assign(std::string(name), Block{record, buffer.size(), tensor.dims()});
                    buffer.insert(buffer.end(), tensor.data(), tensor.data() + tensor.size());
                    ++pending;
                    return;
                }
                blocks.erase(std::string(name));
                if (tensor.size() && tensor.is_row_major()) {
                    // ETN stores the first axis fastest. Reverse only the on-disk
                    // order so Qia and Qab transfer contiguously in their original shape.
                    const size_t naux = tensor.dim(0), n1 = tensor.dim(1), n2 = tensor.dim(2);
                    writer->reserve<double>(name, {naux, n1, n2}, {2, 1, 0});
                    writer->write_slice(name, tensor, {{{0, naux}, {0, n1}, {0, n2}}});
                    return;
                }
            }
            writer->write(name, tensor);
        } catch (...) {
#ifdef _OPENMP
            if (omp_get_level() > 0) {
                write_error = std::current_exception();
                return;
            }
#endif
            throw;
        }
    }

    void finish_writes_and_open_readers(int nthreads) {
        if (path.empty()) {
            throw PSIEXCEPTION("EtnTensorStore::finish_writes_and_open_readers called without an open store.");
        }
        if (write_error) std::rethrow_exception(write_error);
        if (writer) {
            flush_record();
            std::vector<double>().swap(buffer);
            writer->close();
            writer.reset();
        }
        int nr = std::max(1, nthreads);
#ifdef _OPENMP
        nr = std::max(nr, omp_get_max_threads());
#endif
        readers.clear();
        readers.reserve(static_cast<size_t>(nr));
        try {
            for (int t = 0; t < nr; ++t) {
                readers.push_back(std::make_unique<einsums::tensor_io::TensorFile>(
                    path, einsums::tensor_io::TensorFile::Mode::Read));
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    template <size_t Rank>
    void read(std::string_view name, einsums::Tensor<double, Rank>& tensor) const {
        if (readers.empty()) {
            throw PSIEXCEPTION("EtnTensorStore::read called before finish_writes_and_open_readers.");
        }
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid < 0 || static_cast<size_t>(tid) >= readers.size() || !readers[static_cast<size_t>(tid)]) {
            throw PSIEXCEPTION("EtnTensorStore::read thread id " + std::to_string(tid) +
                               " exceeds configured unique reader pool size " + std::to_string(readers.size()) + ".");
        }
        if constexpr (Rank == 3) {
            if (const auto it = blocks.find(std::string(name)); it != blocks.end()) {
                const auto& [id, offset, dims] = it->second;
                if (!tensor.data() || tensor.dims() != dims)
                    tensor = einsums::Tensor<double, 3>("etn_read_buf", dims);
                readers[tid]->read_slab("DF_" + std::to_string(id), tensor.data(), {{offset, offset + tensor.size()}});
                return;
            }
        }
        // Guard against Einsums Tensor::resize(Dim<Rank>) returning early on a default-constructed
        // tensor whose internal _impl.dims() vector is empty (3-arg std::equal vacuously returns true).
        if (tensor.data() == nullptr) {
            einsums::Dim<Rank> one_dims;
            one_dims.fill(1);
            tensor = einsums::Tensor<double, Rank>("etn_read_buf", one_dims);
        }
        readers[static_cast<size_t>(tid)]->read(name, tensor);
    }

    void cleanup() noexcept {
        try {
            readers.clear();
            writer.reset();
            write_error = nullptr;
            blocks.clear();
            std::vector<double>().swap(buffer);
            record = pending = 0;
        } catch (...) {
        }
        if (!path.empty()) {
            std::remove(path.c_str());
            path.clear();
        }
    }
};

// One reserved ETN entry for the entire solve. Count the stream and its
// single directory entry per handle. Offsets are already part of Block.
// The current triplet uses the same worker scratch as the ordinary builder.
template <size_t Spins>
size_t Lambda3Intermediates<Spins>::plan_spill(size_t available, size_t scratch, int threads,
                                              const std::vector<int>& order, const std::vector<int>& ranks,
                                              const SparseMap& domains,
                                              const std::vector<einsums::Tensor<double, 2>>& q_io, int maxiter) {
    const int workers = std::min<size_t>(std::max(threads, 1), order.size());
#ifdef _OPENMP
    threads = std::max(threads, omp_get_max_threads());
#endif
    const size_t handles = std::max(threads, 1) + 1UL;
    constexpr size_t spins = std::tuple_size_v<Ladder>;
    const size_t memory = checked_mul_size(handles, (65536 + 2048) / sizeof(double));
    constexpr size_t header = 4096 / sizeof(double);
    if (memory > available || scratch <= header) return 0;
    scratch -= header;
    for (const int ijk : order) {
        auto& b = blocks[ijk];
        if (!b || !b->dbck || b->ladder) continue;
        const size_t v2 = checked_mul_size(ranks[ijk], ranks[ijk]);
        if (!v2 || v2 > scratch / spins / v2) continue;
        if (chi_saving(ranks[ijk], q_io[ijk].dim(0), domains[ijk].size(), workers, maxiter) <= 0.0) continue;
        const size_t payload = spins * v2 * v2;
        b->chi_offset = disk_words;
        b->chi_rank = ranks[ijk];
        disk_words += payload;
        scratch -= payload;
        ++disk_ladders;
    }
    if (!disk_ladders) return 0;
    chi_store = std::make_unique<EtnTensorStore>();
    return memory;
}

template <size_t Spins>
void Lambda3Intermediates<Spins>::open_chi(const std::string& path) {
    chi_store->open_write(path);
    chi_store->writer->reserve<double>("chi", {disk_words});
}

template <size_t Spins>
void Lambda3Intermediates<Spins>::write_chi(int ijk, const Ladder& chi) {
    // One worker owns each triplet. Only disjoint slab writes occur between
    // reserve and the OpenMP join. No worker changes the ETN directory.
    const auto& block = *blocks[ijk];
    size_t offset = block.chi_offset;
    for (const auto& spin : chi) {
        for (int axis = 0; axis < 4; ++axis)
            if (spin.dim(axis) != static_cast<size_t>(block.chi_rank))
                throw PSIEXCEPTION("Lambda3 ETN ladder extent mismatch for triplet " + std::to_string(ijk));
        chi_store->writer->write_slab("chi", spin.data(), {{offset, offset + spin.size()}});
        offset += spin.size();
    }
}

template <size_t Spins>
void Lambda3Intermediates<Spins>::read_chi(int ijk, int v, Ladder& chi) const {
    const auto& block = *blocks[ijk];
    if (block.chi_rank != v || v <= 0)
        throw PSIEXCEPTION("Lambda3 ETN ladder rank mismatch for triplet " + std::to_string(ijk));
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    const auto& reader = chi_store->readers.at(tid);
    const auto n = static_cast<size_t>(v);
    const einsums::Dim<4> dims{n, n, n, n};
    size_t offset = block.chi_offset;
    for (auto& spin : chi) {
        if (!spin.data() || spin.dims() != dims) spin = einsums::Tensor<double, 4>("chi_bdce", dims);
        reader->read_slab("chi", spin.data(), {{offset, offset + spin.size()}});
        offset += spin.size();
    }
}

template <size_t Spins>
void Lambda3Intermediates<Spins>::finish_chi(int threads) {
    if (chi_store && chi_store->writer) chi_store->finish_writes_and_open_readers(threads);
}

/// Convert a Psi4 C1 Matrix to a row-major Einsums 2.0 Tensor<double, 2>.
inline einsums::Tensor<double, 2> matrix_to_tensor(const Matrix& mat, const std::string& name = "") {
    if (mat.nirrep() != 1) {
        throw PSIEXCEPTION("DLPNO matrix_to_tensor requires C1 symmetry (nirrep == 1), got nirrep=" +
                           std::to_string(mat.nirrep()) + ".");
    }
    const size_t nr = static_cast<size_t>(mat.nrow());
    const size_t nc = static_cast<size_t>(mat.ncol());
    einsums::Tensor<double, 2> out(name.empty() ? mat.name() : name, nr, nc);
    if (nr > 0 && nc > 0) {
        ::memcpy(out.data(), mat.pointer()[0], nr * nc * sizeof(double));
    }
    return out;
}

/// Convert a Psi4 C1 Vector to an Einsums 2.0 Tensor<double, 1>.
inline einsums::Tensor<double, 1> vector_to_tensor(const Vector& vec, const std::string& name = "") {
    if (vec.nirrep() != 1) {
        throw PSIEXCEPTION("DLPNO vector_to_tensor requires C1 symmetry (nirrep == 1), got nirrep=" +
                           std::to_string(vec.nirrep()) + ".");
    }
    const size_t n = static_cast<size_t>(vec.dim());
    einsums::Tensor<double, 1> out(name.empty() ? vec.name() : name, n);
    if (n > 0) {
        ::memcpy(out.data(), vec.pointer(), n * sizeof(double));
    }
    return out;
}

/// Convert a row-major Einsums 2.0 Tensor<double, 2> to a Psi4 C1 SharedMatrix (for external Psi4 boundaries).
inline SharedMatrix tensor_to_matrix(const einsums::Tensor<double, 2>& tensor, const std::string& name = "") {
    const size_t nr_sz = tensor.dim(0);
    const size_t nc_sz = tensor.dim(1);
    const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
    if (nr_sz > max_int || nc_sz > max_int) {
        throw PSIEXCEPTION("DLPNO tensor_to_matrix dimension exceeds int range.");
    }
    const int nr = static_cast<int>(nr_sz);
    const int nc = static_cast<int>(nc_sz);
    auto out = std::make_shared<Matrix>(name.empty() ? tensor.name() : name, nr, nc);
    if (nr_sz > 0 && nc_sz > 0) {
        const bool contiguous_rm =
            tensor.is_row_major() && tensor.stride(1) == 1 && (nr_sz == 1 || tensor.stride(0) == nc_sz);
        if (contiguous_rm) {
            ::memcpy(out->pointer()[0], tensor.data(), nr_sz * nc_sz * sizeof(double));
        } else {
            for (size_t r = 0; r < nr_sz; ++r) {
                for (size_t c = 0; c < nc_sz; ++c) {
                    out->set(static_cast<int>(r), static_cast<int>(c), tensor(r, c));
                }
            }
        }
    }
    return out;
}

/// Convert an Einsums 2.0 Tensor<double, 1> to a Psi4 C1 SharedVector (for external Psi4 boundaries).
inline SharedVector tensor_to_vector(const einsums::Tensor<double, 1>& tensor, const std::string& name = "") {
    const size_t n_sz = tensor.dim(0);
    if (n_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw PSIEXCEPTION("DLPNO tensor_to_vector dimension exceeds int range.");
    }
    const int n = static_cast<int>(n_sz);
    auto out = std::make_shared<Vector>(name.empty() ? tensor.name() : name, n);
    if (n_sz > 0) {
        if (tensor.stride(0) == 1) {
            ::memcpy(out->pointer(), tensor.data(), n_sz * sizeof(double));
        } else {
            for (size_t i = 0; i < n_sz; ++i) out->set(static_cast<int>(i), tensor(i));
        }
    }
    return out;
}

/// Extract contiguous columns [first, first + count) of a row-major Tensor<double, 2>.
inline einsums::Tensor<double, 2> tensor_col_block(const einsums::Tensor<double, 2>& A, size_t first, size_t count,
                                                   const std::string& name = "col_block") {
    const size_t nr = A.dim(0);
    const size_t nc = A.dim(1);
    if (first > nc || count > nc - first) {
        throw PSIEXCEPTION("DLPNO tensor_col_block column range out of bounds.");
    }
    einsums::Tensor<double, 2> out(name, nr, count);
    if (nr == 0 || count == 0) return out;
    const bool unit_col_stride = A.is_row_major() && A.stride(1) == 1;
    for (size_t r = 0; r < nr; ++r) {
        if (unit_col_stride) {
            ::memcpy(&out(r, 0), &A(r, first), count * sizeof(double));
        } else {
            for (size_t c = 0; c < count; ++c) out(r, c) = A(r, first + c);
        }
    }
    return out;
}

/// Horizontal concatenation [A, B] of two row-major Tensor<double, 2> with matching row counts.
inline einsums::Tensor<double, 2> tensor_horzcat(const einsums::Tensor<double, 2>& A,
                                                 const einsums::Tensor<double, 2>& B,
                                                 const std::string& name = "horzcat") {
    const size_t nr_a = A.dim(0);
    const size_t nr_b = B.dim(0);
    if (nr_a > 0 && nr_b > 0 && nr_a != nr_b) {
        throw PSIEXCEPTION("DLPNO tensor_horzcat requires matching row counts.");
    }
    const size_t nr = nr_a > 0 ? nr_a : nr_b;
    const size_t nc_a = A.dim(1);
    const size_t nc_b = B.dim(1);
    einsums::Tensor<double, 2> out(name, nr, nc_a + nc_b);
    if (nr == 0 || (nc_a + nc_b) == 0) return out;
    const bool a_unit = A.is_row_major() && A.stride(1) == 1;
    const bool b_unit = B.is_row_major() && B.stride(1) == 1;
    for (size_t r = 0; r < nr; ++r) {
        if (nc_a > 0) {
            if (a_unit) ::memcpy(&out(r, 0), &A(r, 0), nc_a * sizeof(double));
            else for (size_t c = 0; c < nc_a; ++c) out(r, c) = A(r, c);
        }
        if (nc_b > 0) {
            if (b_unit) ::memcpy(&out(r, nc_a), &B(r, 0), nc_b * sizeof(double));
            else for (size_t c = 0; c < nc_b; ++c) out(r, nc_a + c) = B(r, c);
        }
    }
    return out;
}

/// Extract leading `ncols` columns of a row-major Tensor<double, 2> as a contiguous Tensor<double, 2>.
inline einsums::Tensor<double, 2> tensor_subcols(const einsums::Tensor<double, 2>& A, size_t ncols,
                                                 const std::string& name = "subcols") {
    return tensor_col_block(A, 0, ncols, name);
}

/// Maximum absolute element value of an Einsums Tensor<double, Rank>.
template <size_t Rank>
inline double tensor_absmax(const einsums::Tensor<double, Rank>& t) {
    double m = 0.0;
    const double* p = t.data();
    const size_t n = t.size();
    for (size_t i = 0; i < n; ++i) {
        const double v = std::fabs(p[i]);
        if (v > m) m = v;
    }
    return m;
}

/// Zero-dimension-safe matrix multiplication C = op(A) * op(B) via Einsums 2.0 BLAS gemm.
template <bool TransA, bool TransB, typename MatA, typename MatB>
inline einsums::Tensor<double, 2> tensor_gemm(const MatA& A, const MatB& B, const std::string& name = "gemm") {
    const size_t m = TransA ? A.dim(1) : A.dim(0);
    const size_t k = TransA ? A.dim(0) : A.dim(1);
    const size_t n = TransB ? B.dim(0) : B.dim(1);
    einsums::Tensor<double, 2> C(name, m, n);
    if (m == 0 || n == 0 || k == 0) {
        C.zero();
        return C;
    }
    einsums::compute_graph::gemm<TransA, TransB>(1.0, A, B, 0.0, &C);
    return C;
}

/// Zero-dimension-safe orbital overlap transform S = X_left^T * S_mid * X_right via Einsums 2.0 BLAS gemm.
template <typename MatL, typename MatM, typename MatR>
inline einsums::Tensor<double, 2> tensor_overlap(const MatL& X_left, const MatM& S_mid, const MatR& X_right,
                                                 const std::string& name = "S_overlap") {
    const size_t nl = X_left.dim(1);
    const size_t nr = X_right.dim(1);
    const size_t m1 = S_mid.dim(0);
    const size_t m2 = S_mid.dim(1);
    einsums::Tensor<double, 2> out(name, nl, nr);
    if (nl == 0 || nr == 0 || m1 == 0 || m2 == 0) {
        out.zero();
        return out;
    }
    if (nl * m2 <= m1 * nr) {
        einsums::Tensor<double, 2> tmp("S_tmp", nl, m2);
        einsums::compute_graph::gemm<true, false>(1.0, X_left, S_mid, 0.0, &tmp);
        einsums::compute_graph::gemm<false, false>(1.0, tmp, X_right, 0.0, &out);
    } else {
        einsums::Tensor<double, 2> tmp("S_tmp", m1, nr);
        einsums::compute_graph::gemm<false, false>(1.0, S_mid, X_right, 0.0, &tmp);
        einsums::compute_graph::gemm<true, false>(1.0, X_left, tmp, 0.0, &out);
    }
    return out;
}

/// Pair density before spin or diagonal scaling (DOI 10.1063/1.3086717, Eqs. 17--24).
/// Accumulate U T^T + U^T T without a second square temporary.
inline einsums::Tensor<double, 2> pair_density(const einsums::Tensor<double, 2>& U,
                                               const einsums::Tensor<double, 2>& T) {
    auto D = tensor_gemm<false, true>(U, T, "D_ij");
    if (D.size()) einsums::compute_graph::gemm<true, false>(1.0, U, T, 1.0, &D);
    return D;
}

einsums::Tensor<double, 2> truncate_pair_density(const einsums::Tensor<double, 2>& X,
                                                  const einsums::Tensor<double, 1>& occ,
                                                  const einsums::Tensor<double, 2>& F, int& keep);

/// Zero-dimension-safe similarity transform S * A * S^T (transpose_S=false) or S^T * A * S (transpose_S=true).
template <typename MatS, typename MatA>
inline einsums::Tensor<double, 2> tensor_project(const MatS& S, const MatA& A, bool transpose_S = false,
                                                 const std::string& name = "proj") {
    const size_t n_out = transpose_S ? S.dim(1) : S.dim(0);
    const size_t n_in = transpose_S ? S.dim(0) : S.dim(1);
    einsums::Tensor<double, 2> out(name, n_out, n_out);
    if (n_out == 0 || n_in == 0) {
        out.zero();
        return out;
    }
    einsums::Tensor<double, 2> tmp("proj_tmp", n_out, n_in);
    if (transpose_S) {
        einsums::compute_graph::gemm<true, false>(1.0, S, A, 0.0, &tmp);
        einsums::compute_graph::gemm<false, false>(1.0, tmp, S, 0.0, &out);
    } else {
        einsums::compute_graph::gemm<false, false>(1.0, S, A, 0.0, &tmp);
        einsums::compute_graph::gemm<false, true>(1.0, tmp, S, 0.0, &out);
    }
    return out;
}

/// Zero-dimension-safe asymmetric triple product op(L) * M * op(R),
/// where op(L) = L^T if trans_L else L, and op(R) = R^T if trans_R else R.
template <typename MatL, typename MatM, typename MatR>
inline einsums::Tensor<double, 2> tensor_project(const MatL& L, const MatM& M, const MatR& R,
                                                 bool trans_L, bool trans_R,
                                                 const std::string& name = "proj") {
    const size_t n_left = trans_L ? L.dim(1) : L.dim(0);
    const size_t m1 = M.dim(0);
    const size_t m2 = M.dim(1);
    const size_t n_right = trans_R ? R.dim(0) : R.dim(1);
    einsums::Tensor<double, 2> out(name, n_left, n_right);
    if (n_left == 0 || m1 == 0 || m2 == 0 || n_right == 0) {
        out.zero();
        return out;
    }
    if (n_left * m2 <= m1 * n_right) {
        einsums::Tensor<double, 2> tmp("proj_tmp", n_left, m2);
        if (trans_L) {
            einsums::compute_graph::gemm<true, false>(1.0, L, M, 0.0, &tmp);
        } else {
            einsums::compute_graph::gemm<false, false>(1.0, L, M, 0.0, &tmp);
        }
        if (trans_R) {
            einsums::compute_graph::gemm<false, true>(1.0, tmp, R, 0.0, &out);
        } else {
            einsums::compute_graph::gemm<false, false>(1.0, tmp, R, 0.0, &out);
        }
    } else {
        einsums::Tensor<double, 2> tmp("proj_tmp", m1, n_right);
        if (trans_R) {
            einsums::compute_graph::gemm<false, true>(1.0, M, R, 0.0, &tmp);
        } else {
            einsums::compute_graph::gemm<false, false>(1.0, M, R, 0.0, &tmp);
        }
        if (trans_L) {
            einsums::compute_graph::gemm<true, false>(1.0, L, tmp, 0.0, &out);
        } else {
            einsums::compute_graph::gemm<false, false>(1.0, L, tmp, 0.0, &out);
        }
    }
    return out;
}

/// Root-mean-square element norm of an Einsums Tensor<double, Rank>.
template <size_t Rank>
inline double tensor_rms(const einsums::Tensor<double, Rank>& t) {
    const size_t n = t.size();
    if (n == 0) return 0.0;
    const double nrm = einsums::linear_algebra::vec_norm(t);
    // A NaN can disappear in std::max (including the RO spin reduction).
    // Propagate a nonfinite block through the maximum to the solver's convergence check.
    return std::isfinite(nrm) ? nrm / std::sqrt(static_cast<double>(n)) : std::numeric_limits<double>::infinity();
}

/// Symmetric eigendecomposition via Einsums 2.0 syev returning eigenvectors in columns
/// ordered by ASCENDING eigenvalues (matching Matrix::diagonalize(..., ascending)).
inline einsums::Tensor<double, 2> tensor_syev_ascending(const einsums::Tensor<double, 2>& A,
                                                        einsums::Tensor<double, 1>& evals) {
    const size_t n = A.dim(0);
    einsums::Tensor<double, 2> evecs(A);
    evals = einsums::Tensor<double, 1>("evals", n);
    if (n == 0) return evecs;
    einsums::compute_graph::syev(&evecs, &evals);
    return evecs;
}

/// Symmetric eigendecomposition via Einsums 2.0 syev returning eigenvectors in columns
/// ordered by DESCENDING eigenvalues (matching Matrix::diagonalize(..., descending)).
inline einsums::Tensor<double, 2> tensor_syev_descending(const einsums::Tensor<double, 2>& A,
                                                         einsums::Tensor<double, 1>& evals) {
    einsums::Tensor<double, 2> evecs = tensor_syev_ascending(A, evals);
    const size_t n = A.dim(0);
    for (size_t k = 0; k < n / 2; ++k) {
        const size_t opp = n - 1 - k;
        std::swap(evals(k), evals(opp));
        for (size_t r = 0; r < n; ++r) {
            std::swap(evecs(r, k), evecs(r, opp));
        }
    }
    return evecs;
}

/// Throw PSIEXCEPTION on the first non-empty error recorded inside an OpenMP parallel region.
inline void check_parallel_errors(const std::vector<std::string>& errors) {
    for (const auto& msg : errors) {
        if (!msg.empty()) {
            throw PSIEXCEPTION(msg);
        }
    }
}

/// Solve A X = B for X in-place (overwriting B) using vendor LAPACK via column-major Einsums gesv.
/// Returns 0 on success, negative for invalid arguments/dimensions, or positive LAPACK info on
/// singular factorization. Leaves B completely unchanged whenever a nonzero status is returned.
[[nodiscard]] inline int solve_linear_system(const einsums::Tensor<double, 2>& A,
                                             einsums::Tensor<double, 2>& B,
                                             std::string* error_msg = nullptr) {
    const size_t na0 = A.dim(0);
    const size_t na1 = A.dim(1);
    const size_t nb0 = B.dim(0);
    const size_t nb1 = B.dim(1);
    if (na0 != na1) {
        if (error_msg) {
            *error_msg = "non-square coefficient matrix A (" + std::to_string(na0) + "x" +
                         std::to_string(na1) + ") for B (" + std::to_string(nb0) + "x" +
                         std::to_string(nb1) + "), status=-1";
        }
        return -1;
    }
    if (nb0 != na0) {
        if (error_msg) {
            *error_msg = "incompatible RHS row dimension: A is " + std::to_string(na0) + "x" +
                         std::to_string(na1) + " but B is " + std::to_string(nb0) + "x" +
                         std::to_string(nb1) + ", status=-2";
        }
        return -2;
    }
    if (na0 == 0 || nb1 == 0) return 0;

    einsums::Tensor<double, 2> A_col(false, "A_col", na0, na0);
    einsums::Tensor<double, 2> B_col(false, "B_col", na0, nb1);
    for (size_t c = 0; c < na0; ++c) {
        double* dst = &A_col(0, c);
        for (size_t r = 0; r < na0; ++r) dst[r] = A(r, c);
    }
    for (size_t c = 0; c < nb1; ++c) {
        double* dst = &B_col(0, c);
        for (size_t r = 0; r < na0; ++r) dst[r] = B(r, c);
    }
    int info = 0;
    try {
        info = einsums::compute_graph::gesv(&A_col, &B_col);
    } catch (const std::invalid_argument& e) {
        if (error_msg) {
            *error_msg = "gesv invalid argument for A (" + std::to_string(na0) + "x" +
                         std::to_string(na1) + "), B (" + std::to_string(nb0) + "x" +
                         std::to_string(nb1) + "): " + e.what();
        }
        return -3;
    } catch (const std::runtime_error& e) {
        if (error_msg) {
            *error_msg = "gesv singular/failed for A (" + std::to_string(na0) + "x" +
                         std::to_string(na1) + "), B (" + std::to_string(nb0) + "x" +
                         std::to_string(nb1) + "): " + e.what();
        }
        return 1;
    } catch (const std::exception& e) {
        if (error_msg) {
            *error_msg = "gesv exception for A (" + std::to_string(na0) + "x" +
                         std::to_string(na1) + "), B (" + std::to_string(nb0) + "x" +
                         std::to_string(nb1) + "): " + e.what();
        }
        return -4;
    }
    if (info != 0) {
        if (error_msg) {
            *error_msg = "gesv failed with info=" + std::to_string(info) +
                         " for A (" + std::to_string(na0) + "x" + std::to_string(na1) +
                         "), B (" + std::to_string(nb0) + "x" + std::to_string(nb1) + ")";
        }
        return info;
    }
    for (size_t r = 0; r < na0; ++r) {
        for (size_t c = 0; c < nb1; ++c) {
            B(r, c) = B_col(r, c);
        }
    }
    return 0;
}

/// Auxiliary Coulomb metric whitening mode (opt-in Experiment 01A).
enum class MetricSolveMode { Spectral, Cholesky, CholeskyEinsums };

inline MetricSolveMode parse_metric_solve_mode(const std::string& s) {
    if (s == "CHOLESKY") return MetricSolveMode::Cholesky;
    if (s == "CHOLESKY_EINSUMS") return MetricSolveMode::CholeskyEinsums;
    return MetricSolveMode::Spectral;
}

/// Local auxiliary Coulomb metric factor: either lower Cholesky L (J = L L^T, RowMajor)
/// with automatic conditioning/finiteness fallback, or spectral J^{-1/2}.
struct LocalMetricFactor {
    einsums::Tensor<double, 2> factor;  ///< L (RowMajor lower) when use_cholesky, else J^{-1/2}
    bool use_cholesky = false;
    bool use_einsums_trtrs = false;
    bool fell_back = false;

    static LocalMetricFactor build(const einsums::Tensor<double, 2>& J, MetricSolveMode mode,
                                   double cond_tol = 1.0e-14) {
        LocalMetricFactor out;
        const size_t n = J.dim(0);
        if (mode == MetricSolveMode::Spectral || n == 0) {
            out.factor = einsums::compute_graph::pow(J, -0.5, cond_tol);
            return out;
        }

        double max_diag = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = J(i, i);
            if (!std::isfinite(d) || d <= 0.0) {
                out.factor = einsums::compute_graph::pow(J, -0.5, cond_tol);
                out.fell_back = true;
                return out;
            }
            max_diag = std::max(max_diag, d);
        }
        const double min_l_diag = std::sqrt(cond_tol * max_diag);

        // Compute 1-norm of symmetric J before factorization for O(n^2) dpocon conditioning guard.
        std::vector<double> pocon_work(std::max<size_t>(1, 3 * n));
        std::vector<int> pocon_iwork(std::max<size_t>(1, n));
        const double anorm = einsums::blas::lange<double>(
            '1', static_cast<einsums::blas::int_t>(n), static_cast<einsums::blas::int_t>(n),
            J.data(), static_cast<einsums::blas::int_t>(n), pocon_work.data());

        einsums::Tensor<double, 2> L(J);
        int info = 0;
        if (mode == MetricSolveMode::Cholesky) {
            // J is symmetric RowMajor, so its ColMajor view is J^T = J.
            // ColMajor dpotrf('U') computes upper U with J = U^T U; U in ColMajor IS lower L in RowMajor.
            info = static_cast<int>(
                einsums::blas::potrf<double>('U', static_cast<einsums::blas::int_t>(n), L.data(),
                                             static_cast<einsums::blas::int_t>(n)));
        } else {
            info = einsums::compute_graph::potrf(&L);
        }

        bool ok = (info == 0 && std::isfinite(anorm) && anorm > 0.0);
        if (ok) {
            for (size_t i = 0; i < n; ++i) {
                const double lii = L(i, i);
                if (!std::isfinite(lii) || lii < min_l_diag) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            // O(n^2) LAPACK 1-norm condition estimate: catches general near-singular directions
            // even when individual Cholesky diagonals stay above min_l_diag.
            // RowMajor lower L viewed as ColMajor is upper U = L^T, matching uplo = 'U'.
            double rcond = 0.0;
            const int pocon_info = C_DPOCON('U', static_cast<int>(n), L.data(), static_cast<int>(n),
                                            anorm, &rcond, pocon_work.data(), pocon_iwork.data());
            if (pocon_info != 0 || !std::isfinite(rcond) || rcond < cond_tol) {
                ok = false;
            }
        }
        if (!ok) {
            out.factor = einsums::compute_graph::pow(J, -0.5, cond_tol);
            out.fell_back = true;
            return out;
        }
        // Zero strict upper triangle in RowMajor so L is cleanly lower triangular.
        if (mode == MetricSolveMode::Cholesky) {
            for (size_t r = 0; r < n; ++r) {
                for (size_t c = r + 1; c < n; ++c) L(r, c) = 0.0;
            }
        }
        out.factor = std::move(L);
        out.use_cholesky = true;
        out.use_einsums_trtrs = (mode == MetricSolveMode::CholeskyEinsums);
        return out;
    }

    /// Whiten a (naux x ncols) RowMajor matrix in place: B <- L^{-1} B (Cholesky) or J^{-1/2} B (Spectral).
    void whiten_2d_inplace(einsums::Tensor<double, 2>& B) const {
        const size_t naux = B.dim(0);
        const size_t ncols = B.dim(1);
        if (naux == 0 || ncols == 0) return;
        if (!use_cholesky) {
            einsums::Tensor<double, 2> tmp(B.name(), naux, ncols);
            einsums::compute_graph::gemm<false, false>(1.0, factor, B, 0.0, &tmp);
            B = std::move(tmp);
            return;
        }
        if (!use_einsums_trtrs) {
            // RowMajor L X = B  <=>  ColMajor X^T U = B^T with U = L^T (upper in ColMajor).
            einsums::blas::trsm<double>('R', 'U', 'N', 'N',
                                        static_cast<einsums::blas::int_t>(ncols),
                                        static_cast<einsums::blas::int_t>(naux),
                                        1.0, factor.data(), static_cast<einsums::blas::int_t>(naux),
                                        B.data(), static_cast<einsums::blas::int_t>(ncols));
        } else {
            (void)einsums::compute_graph::trtrs(factor, &B, true, einsums::linear_algebra::Transpose::N, false);
        }
    }

    /// Whiten a (naux x d1 x d2) RowMajor 3D tensor in place along mode 0.
    void whiten_3d_inplace(einsums::Tensor<double, 3>& B) const {
        const size_t naux = B.dim(0);
        const size_t ncols = B.dim(1) * B.dim(2);
        if (naux == 0 || ncols == 0) return;
        if (!use_cholesky) {
            einsums::Tensor<double, 3> tmp(B.name(), naux, B.dim(1), B.dim(2));
            einsums::TensorView<double, 2> src_2d(B.data(), einsums::Dim<2>{naux, ncols});
            einsums::TensorView<double, 2> dst_2d(tmp.data(), einsums::Dim<2>{naux, ncols});
            einsums::compute_graph::gemm<false, false>(1.0, factor, src_2d, 0.0, &dst_2d);
            B = std::move(tmp);
            return;
        }
        if (!use_einsums_trtrs) {
            einsums::blas::trsm<double>('R', 'U', 'N', 'N',
                                        static_cast<einsums::blas::int_t>(ncols),
                                        static_cast<einsums::blas::int_t>(naux),
                                        1.0, factor.data(), static_cast<einsums::blas::int_t>(naux),
                                        B.data(), static_cast<einsums::blas::int_t>(ncols));
        } else {
            einsums::TensorView<double, 2> B_2d(B.data(), einsums::Dim<2>{naux, ncols});
            (void)einsums::compute_graph::trtrs(factor, &B_2d, true, einsums::linear_algebra::Transpose::N, false);
        }
    }

    /// Apply W or its Lambda transpose to a length-naux vector in place.
    void whiten_1d_inplace(einsums::Tensor<double, 1>& v, bool transpose = false) const {
        const size_t naux = v.dim(0);
        if (naux == 0) return;
        if (!use_cholesky) {
            einsums::Tensor<double, 1> tmp(v.name(), naux);
            if (transpose) einsums::compute_graph::einsum("P <- QP ; Q", 0.0, &tmp, 1.0, factor, v);
            else einsums::compute_graph::einsum("P <- PQ ; Q", 0.0, &tmp, 1.0, factor, v);
            v = std::move(tmp);
            return;
        }
        if (!use_einsums_trtrs) {
            einsums::blas::trsm<double>('R', 'U', transpose ? 'T' : 'N', 'N', 1,
                                        static_cast<einsums::blas::int_t>(naux),
                                        1.0, factor.data(), static_cast<einsums::blas::int_t>(naux),
                                        v.data(), 1);
        } else {
            using einsums::linear_algebra::Transpose;
            (void)einsums::compute_graph::trtrs(factor, &v, true, transpose ? Transpose::T : Transpose::N, false);
        }
    }

    /// Given already-whitened B = L^{-1} V (or J^{-1/2} V), return X = J^{-1} V.
    einsums::Tensor<double, 2> solve_from_whitened(const einsums::Tensor<double, 2>& B,
                                                   const std::string& name = "metric_solved") const {
        const size_t naux = B.dim(0);
        const size_t ncols = B.dim(1);
        if (!use_cholesky) {
            einsums::Tensor<double, 2> out(name, naux, ncols);
            if (naux > 0 && ncols > 0) {
                einsums::compute_graph::gemm<false, false>(1.0, factor, B, 0.0, &out);
            }
            return out;
        }
        einsums::Tensor<double, 2> out(B);
        if (naux == 0 || ncols == 0) return out;
        if (!use_einsums_trtrs) {
            // RowMajor L^T X = B  <=>  ColMajor X^T U^T = B^T.
            einsums::blas::trsm<double>('R', 'U', 'T', 'N',
                                        static_cast<einsums::blas::int_t>(ncols),
                                        static_cast<einsums::blas::int_t>(naux),
                                        1.0, factor.data(), static_cast<einsums::blas::int_t>(naux),
                                        out.data(), static_cast<einsums::blas::int_t>(ncols));
        } else {
            (void)einsums::compute_graph::trtrs(factor, &out, true, einsums::linear_algebra::Transpose::T, false);
        }
        return out;
    }

    // Preserve the original RHS for the LU fallback, including on a cache hit.
    bool try_solve(einsums::Tensor<double, 2>& rhs) const {
        if (!use_cholesky) return false;
        einsums::Tensor<double, 2> tmp(rhs);
        whiten_2d_inplace(tmp);
        auto solved = solve_from_whitened(tmp, rhs.name());
        for (size_t k = 0; k < solved.size(); ++k) {
            if (!std::isfinite(solved.data()[k])) return false;
        }
        rhs = std::move(solved);
        return true;
    }
};

/// Solve SPD linear system A X = B in place (overwriting B) using Cholesky (when mode != Spectral)
/// with automatic conditioning/finiteness fallback to solve_linear_system (LU gesv).
[[nodiscard]] inline int solve_spd_linear_system(const einsums::Tensor<double, 2>& A,
                                                 einsums::Tensor<double, 2>& B,
                                                 MetricSolveMode mode,
                                                 std::string* error_msg = nullptr,
                                                 bool* fell_back = nullptr) {
    if (mode == MetricSolveMode::Spectral) {
        return solve_linear_system(A, B, error_msg);
    }
    const size_t n = A.dim(0);
    if (n != A.dim(1) || B.dim(0) != n) {
        return solve_linear_system(A, B, error_msg);
    }
    if (n == 0 || B.dim(1) == 0) return 0;
    const auto fac = LocalMetricFactor::build(A, mode);
    if (fac.try_solve(B)) return 0;
    if (fell_back) *fell_back = true;
    return solve_linear_system(A, B, error_msg);
}

/// Optional binary snapshot writer for Experiment 04 (T3/T4 Tucker/SVD compressibility analysis).
/// Active ONLY when DLPNO_DUMP_AMP_DIR is non-empty; zero overhead otherwise.
template <size_t Rank>
inline void dump_tensor_snapshot(const std::string& dir, const std::string& tag,
                                 const std::vector<einsums::Tensor<double, Rank>>& tensors) {
    if (dir.empty()) return;
    const std::string path = dir + "/" + tag + ".bin";
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return;
    const int64_t count = static_cast<int64_t>(tensors.size());
    const int64_t rank = static_cast<int64_t>(Rank);
    std::fwrite(&count, sizeof(int64_t), 1, fp);
    std::fwrite(&rank, sizeof(int64_t), 1, fp);
    for (const auto& t : tensors) {
        std::array<int64_t, Rank> dims{};
        for (size_t d = 0; d < Rank; ++d) dims[d] = static_cast<int64_t>(t.dim(d));
        std::fwrite(dims.data(), sizeof(int64_t), Rank, fp);
        if (t.size() > 0) std::fwrite(t.data(), sizeof(double), t.size(), fp);
    }
    std::fclose(fp);
}

// Extra live NAF storage in doubles per worker. The primal Gram and retained
// columns cost at most 2 q^2 plus q eigenvalues. In the dual case, c <= q/2
// gives 2 qc + 2 c^2 <= 1.5 q^2. The triangular VV temporary fits within
// the existing full-size DF transformation buffer. Folding the singles map
// also needs at most two q by h temporaries (h < q) in a separate phase.
inline size_t naf_workspace(size_t q) {
    return checked_add_size(checked_mul_size(2, checked_mul_size(q, q)), q);
}

// Ascending Gram spectrum. Do not split a numerically degenerate cluster at the boundary.
inline size_t naf_rank(const einsums::Tensor<double, 1>& spectrum, double cutoff) {
    const size_t n = spectrum.size();
    if (cutoff <= 0.0 || n < 2) return n;
    const auto* w = spectrum.data();
    double total = 0.0, tail = 0.0;
    for (size_t q = 0; q < n; ++q) total += std::max(0.0, w[q]);
    if (!(total > 0.0)) return n;
    size_t first = 0;
    while (first + 1 < n && tail + std::max(0.0, w[first]) <= cutoff * total)
        tail += std::max(0.0, w[first++]);
    const double gap = 32 * std::numeric_limits<double>::epsilon() * n * w[n - 1];
    while (first && w[first] - w[first - 1] <= gap) --first;
    return n - first;
}

/// Joint Natural Auxiliary Function (NAF, Kallay JCP 141, 244113, 2014) compression of a
/// domain's whitened DF blocks sharing auxiliary dimension naux.
/// Forms G = sum_s B_s B_s^T, diagonalizes G = U diag(lambda) U^T, keeps smallest r with
/// discarded relative spectral weight <= t_cut_naf (or full rank if t_cut_naf <= 0), and
/// replaces every block B_s by F_s = U_r^T B_s.
inline size_t compress_df_blocks_naf(std::vector<einsums::Tensor<double, 1>*>& blocks_1d,
                                     std::vector<einsums::Tensor<double, 2>*>& blocks_2d,
                                     std::vector<einsums::Tensor<double, 3>*>& blocks_3d,
                                     double t_cut_naf, einsums::Tensor<double, 2>* retained = nullptr) {
    size_t naux = 0;
    for (auto* b : blocks_2d) {
        if (b && b->size() > 0) { naux = b->dim(0); break; }
    }
    if (naux == 0) {
        for (auto* b : blocks_3d) {
            if (b && b->size() > 0) { naux = b->dim(0); break; }
        }
    }
    if (naux == 0) return 0;

    // Kallay joint NAFs, evaluated on the smaller side of the local block.
    // B^T B and B B^T have the same nonzero spectrum. Avoid packing a wide B.
    size_t cols = 0;
    for (auto* b : blocks_1d) if (b && b->size() == naux) ++cols;
    for (auto* b : blocks_2d) if (b && b->size()) cols += b->dim(1);
    for (auto* b : blocks_3d) if (b && b->size()) cols += b->dim(1) * b->dim(2);
    bool dual = t_cut_naf > 0.0 && cols > 0 && cols <= naux / 2;
    einsums::Tensor<double, 2> U_r;
    size_t r = naux;
    for (;;) {
        const size_t n = dual ? cols : naux;
        einsums::Tensor<double, 2> G("naf_gram", n, n), B;
        if (dual) {
            // All ranks share the same leading auxiliary index. Each entry
            // describes one row-major block with its remaining axes flattened.
            std::vector<std::pair<const double*, size_t>> columns;
            columns.reserve(blocks_1d.size() + blocks_2d.size() + blocks_3d.size());
            for (const auto* b : blocks_1d) if (b && b->size() == naux) columns.emplace_back(b->data(), 1);
            for (const auto* b : blocks_2d) if (b && b->size()) columns.emplace_back(b->data(), b->dim(1));
            for (const auto* b : blocks_3d) if (b && b->size()) columns.emplace_back(b->data(), b->dim(1) * b->dim(2));
            B = einsums::Tensor<double, 2>("naf_columns", naux, n);
            size_t offset = 0;
            for (const auto& [data, width] : columns) {
                for (size_t q = 0; q < naux; ++q)
                    std::copy_n(data + q * width, width, B.data() + q * n + offset);
                offset += width;
            }
            einsums::compute_graph::gemm<true, false>(1.0, B, B, 0.0, &G);
        } else {
            G.zero();
            for (auto* v : blocks_1d) {
                if (v && v->dim(0) == naux) {
                    einsums::TensorView<double, 2> v2(v->data(), einsums::Dim<2>{naux, 1});
                    einsums::compute_graph::gemm<false, true>(1.0, v2, v2, 1.0, &G);
                }
            }
            for (auto* b : blocks_2d) {
                if (b && b->dim(0) == naux && b->dim(1) > 0) {
                    einsums::compute_graph::gemm<false, true>(1.0, *b, *b, 1.0, &G);
                }
            }
            for (auto* b : blocks_3d) {
                if (b && b->dim(0) == naux && b->dim(1) > 0 && b->dim(2) > 0) {
                    const size_t ncols = b->dim(1) * b->dim(2);
                    einsums::TensorView<double, 2> b2(b->data(), einsums::Dim<2>{naux, ncols});
                    einsums::compute_graph::gemm<false, true>(1.0, b2, b2, 1.0, &G);
                }
            }

        }
        einsums::Tensor<double, 1> evals("naf_evals", n);
        einsums::compute_graph::syev(&G, &evals);
        r = naf_rank(evals, t_cut_naf);
        // Near the numerical null space, avoid division by poorly resolved singular values.
        if (dual && evals.data()[n - r] <= 1.e-10 * evals.data()[n - 1]) {
            dual = false;
            continue;
        }
        einsums::Tensor<double, 2> V("NAF modes", n, r);
        for (size_t q = 0; q < n; ++q)
            std::reverse_copy(G.data() + (q + 1) * n - r, G.data() + (q + 1) * n, V.data() + q * r);
        if (dual) {
            for (size_t a = 0; a < r; ++a) {
                const double scale = 1.0 / std::sqrt(evals.data()[n - a - 1]);
                for (size_t q = 0; q < n; ++q) V.data()[q * r + a] *= scale;
            }
            U_r = tensor_gemm<false, false>(B, V, "U_naf");
        } else {
            U_r = std::move(V);
        }
        break;
    }
    for (auto* v : blocks_1d) {
        if (v && v->dim(0) == naux) {
            einsums::Tensor<double, 1> out(v->name(), r);
            einsums::compute_graph::einsum("R <- QR ; Q", 0.0, &out, 1.0, U_r, *v);
            *v = std::move(out);
        }
    }
    for (auto* b : blocks_2d) {
        if (b && b->dim(0) == naux && b->dim(1) > 0) {
            einsums::Tensor<double, 2> out(b->name(), r, b->dim(1));
            einsums::compute_graph::gemm<true, false>(1.0, U_r, *b, 0.0, &out);
            *b = std::move(out);
        }
    }
    for (auto* b : blocks_3d) {
        if (b && b->dim(0) == naux && b->dim(1) > 0 && b->dim(2) > 0) {
            const size_t d1 = b->dim(1), d2 = b->dim(2);
            einsums::Tensor<double, 3> out(b->name(), r, d1, d2);
            einsums::TensorView<double, 2> src_2d(b->data(), einsums::Dim<2>{naux, d1 * d2});
            einsums::TensorView<double, 2> dst_2d(out.data(), einsums::Dim<2>{r, d1 * d2});
            einsums::compute_graph::gemm<true, false>(1.0, U_r, src_2d, 0.0, &dst_2d);
            *b = std::move(out);
        }
    }
    if (retained) *retained = std::move(U_r);
    return r;
}

// Local adaptation of Kallay's joint NAF construction above for Jiang's TNO/QNO
// integral blocks. Unlike (T0), the connected ladders and (Q0) term 6 need
// (ae|bf), so an OV-only span is insufficient. Include all OO, OV and VV legs.
// The symmetric VV block contributes B_aa B_aa^T + 2 sum_{a>b} B_ab B_ab^T
// (sum over diagonal a understood). Pack once for both the Gram and projection.
// Restore the full shape for ComputeGraph, disk records and the Lambda equations.
inline size_t compress_tuple_naf(std::vector<einsums::Tensor<double, 2>*> occupied,
                                 einsums::Tensor<double, 3>& ov, einsums::Tensor<double, 3>& vv,
                                 double cutoff, einsums::Tensor<double, 2>* retained = nullptr) {
    using einsums::Tensor;
    const size_t q = vv.dim(0), v = vv.dim(1);
    assert(vv.dim(2) == v && ov.dim(0) == q && ov.dim(2) == v);
    std::vector<Tensor<double, 1>*> scalars;
    std::vector<Tensor<double, 3>*> blocks{&ov};
    if (cutoff <= 0.0 || v < 2) {
        blocks.push_back(&vv);
        return compress_df_blocks_naf(scalars, occupied, blocks, cutoff, retained);
    }

    const std::string name(vv.name());
    const double inv_sqrt_two = 1.0 / std::sqrt(2.0);
    const size_t pairs = v * (v + 1) / 2;
    Tensor<double, 2> packed("weighted VV", q, pairs);
    for (size_t Q = 0; Q < q; ++Q) {
        const auto* src = vv.data() + Q * v * v;
        auto* dst = packed.data() + Q * pairs;
        for (size_t a = 0; a < v; ++a) {
            for (size_t b = 0; b < a; ++b)
                *dst++ = (src[a * v + b] + src[b * v + a]) * inv_sqrt_two;
            *dst++ = src[a * v + a];
        }
    }
    vv = Tensor<double, 3>(name, 0, 0, 0);
    occupied.push_back(&packed);
    const size_t r = compress_df_blocks_naf(scalars, occupied, blocks, cutoff, retained);
    vv = Tensor<double, 3>(name, r, v, v);
    for (size_t R = 0; R < r; ++R) {
        const auto* src = packed.data() + R * pairs;
        auto* dst = vv.data() + R * v * v;
        for (size_t a = 0; a < v; ++a) {
            for (size_t b = 0; b < a; ++b)
                dst[a * v + b] = dst[b * v + a] = *src++ * inv_sqrt_two;
            dst[a * v + a] = *src++;
        }
    }
    return r;
}

/**
 * @enum SpinCase
 *
 * @brief An enum class to represent alpha and beta spin cases
 *
 */
enum class SpinCase { Alpha = 0, Beta = 1 };

/**
  *
  * @enum DoubleSpinCase
  *
  * @brief Denotes a doubles spin case alpha, beta, alpha/beta
  */
enum class DoubleSpinCase { AA = 0, AB = 1, BB = 2 };

/**
 * @enum TripleSpinCase
 *
 * @brief Denotes the four unique triples spin cases.
 */
enum class TripleSpinCase { AAA = 0, AAB = 1, BBA = 2, BBB = 3 };

// A spin mask alone does not establish permutation symmetry. Only discard
// roundoff from a change of coordinates, never a component of the raw residual.
template <size_t Rank>
bool moment_reproduced(const einsums::Tensor<double, Rank>& X, const einsums::Tensor<double, Rank>& image) {
    assert(X.size() == image.size());
    double scale = 0.0, error = 0.0;
    for (size_t i = 0; i < X.size(); ++i) {
        const double delta = std::abs(X.data()[i] - image.data()[i]);
        if (!std::isfinite(delta)) return false;
        scale = std::max(scale, std::abs(X.data()[i]));
        error = std::max(error, delta);
    }
    return error <= 64 * std::numeric_limits<double>::epsilon() * scale;
}

/// Independent spatial-orbital components for Pulay DIIS. Matthews and Stanton,
/// JCP 142, 064108 (2015), Eqs. (27),(28), and Jiang (2026), Eqs. (30),(31).
/// On a permutation orbit the spin sum followed by its pseudoinverse removes
/// the symmetric representation and, for rank four, the standard representation.
/// Their combined projector has coefficients 1/6 (S3) or (3 fix(p) - 2)/24 (S4).
/// Sum over all slot permutations even when some virtual labels coincide.
template <size_t Rank>
struct RHFSpinSpace {
    using Tuple = std::array<int, Rank>;
    static constexpr int order = Rank == 3 ? 6 : 24;
    std::array<Tuple, order> labels{};
    std::array<std::array<double, order>, order> basis{};
    int count = 0, rank = 0;

    RHFSpinSpace(Tuple pattern, int equal) {
        do {
            labels[count++] = pattern;
        } while (std::next_permutation(pattern.begin(), pattern.end()));

        // Orthonormalize the projected unit vectors once per equality pattern.
        // For the unique-triplet dual also apply (1 + P_ab)/2 or (1 + P_bc)/2.
        for (int j = 0; j < count; ++j) {
            std::array<double, order> v{};
            const int images = equal < 0 ? 1 : 2;
            for (int image = 0; image < images; ++image) {
                auto source = labels[j];
                if (image) std::swap(source[equal], source[equal + 1]);
                Tuple p{};
                std::iota(p.begin(), p.end(), 0);
                do {
                    Tuple target{};
                    size_t fixed = 0;
                    for (size_t i = 0; i < Rank; ++i) {
                        target[i] = source[p[i]];
                        fixed += p[i] == static_cast<int>(i);
                    }
                    const int k = std::lower_bound(labels.begin(), labels.begin() + count, target) - labels.begin();
                    v[k] += (fixed == Rank) - (Rank == 3 ? 1.0 / 6.0 : (3.0 * fixed - 2.0) / 24.0);
                } while (std::next_permutation(p.begin(), p.end()));
            }
            for (int r = 0; r < rank; ++r) {
                const double dot = std::inner_product(v.begin(), v.begin() + count, basis[r].begin(), 0.0);
                for (int i = 0; i < count; ++i) v[i] -= dot * basis[r][i];
            }
            const double norm = std::sqrt(std::inner_product(v.begin(), v.begin() + count, v.begin(), 0.0));
            if (norm < 1.e-12) continue;
            for (int i = 0; i < count; ++i) basis[rank][i] = v[i] / norm;
            ++rank;
        }
    }

    static size_t size(size_t n, int equal = -1) {
        const size_t pairs = n < 2 ? 0 : checked_mul_size(n, n - 1) / 2;
        const size_t triples = n < 3 ? 0 : checked_mul_size(pairs, n - 2) / 3;
        if constexpr (Rank == 3) {
            return equal < 0 ? checked_add_size(checked_mul_size(5, triples), checked_mul_size(4, pairs))
                             : checked_mul_size(2, checked_add_size(triples, pairs));
        }
        const size_t quads = n < 4 ? 0 : checked_mul_size(triples, n - 3) / 4;
        return checked_add_size(checked_mul_size(14, quads),
                                checked_add_size(checked_mul_size(15, triples), checked_mul_size(2, pairs)));
    }

    // Gather a single permutation orbit and apply B^T or B locally.
    template <bool expand, typename Scalar>
    void transform_orbit(const Tuple& values, einsums::Tensor<double, Rank>& X, Scalar* packed, size_t& pos) const {
        const auto& strides = X.strides();
        auto* dense = X.data();
        std::array<double, order> v{};
        std::array<size_t, order> offsets;
        for (int i = 0; i < count; ++i) {
            size_t offset = 0;
            for (size_t k = 0; k < Rank; ++k) offset += strides[k] * values[labels[i][k]];
            offsets[i] = offset;
            if (!expand) v[i] = dense[offset];
        }
        for (int r = 0; r < rank; ++r, ++pos) {
            const auto& b = basis[r];
            if constexpr (expand) {
                for (int i = 0; i < count; ++i) v[i] += b[i] * packed[pos];
            } else {
                const double dot = std::inner_product(v.begin(), v.begin() + count, b.begin(), 0.0);
                packed[pos] = dot;
            }
        }
        if (expand)
            for (int i = 0; i < count; ++i) dense[offsets[i]] = v[i];
    }

    // Pack B^T X, or reconstruct B x. The XPNO ladder adds B^T delta R4
    // directly to the domain contribution by linearity (Jiang 2026, Eqs. 83-85).
    template <bool expand, typename Scalar>
    static void transform(einsums::Tensor<double, Rank>& X, Scalar* packed, int equal = -1) {
        const int n = X.dim(0);
        if (expand) X.zero();
        size_t pos = 0;
        if constexpr (Rank == 3) {
            static const RHFSpinSpace abc[] = {{{0, 1, 2}, -1}, {{0, 1, 2}, 0}, {{0, 1, 2}, 1}};
            static const RHFSpinSpace aab[] = {{{0, 0, 1}, -1}, {{0, 0, 1}, 0}, {{0, 0, 1}, 1}};
            for (int a = 0; a < n; ++a)
                for (int b = a + 1; b < n; ++b) {
                    aab[equal + 1].template transform_orbit<expand>({a, b, 0}, X, packed, pos);
                    aab[equal + 1].template transform_orbit<expand>({b, a, 0}, X, packed, pos);
                    for (int c = b + 1; c < n; ++c)
                        abc[equal + 1].template transform_orbit<expand>({a, b, c}, X, packed, pos);
                }
        } else {
            static const RHFSpinSpace abcd({0, 1, 2, 3}, -1), aabc({0, 0, 1, 2}, -1), aabb({0, 0, 1, 1}, -1);
            for (int a = 0; a < n; ++a)
                for (int b = a + 1; b < n; ++b) {
                    aabb.template transform_orbit<expand>({a, b, 0, 0}, X, packed, pos);
                    for (int c = b + 1; c < n; ++c) {
                        aabc.template transform_orbit<expand>({a, b, c, 0}, X, packed, pos);
                        aabc.template transform_orbit<expand>({b, a, c, 0}, X, packed, pos);
                        aabc.template transform_orbit<expand>({c, a, b, 0}, X, packed, pos);
                        for (int d = c + 1; d < n; ++d)
                            abcd.template transform_orbit<expand>({a, b, c, d}, X, packed, pos);
                    }
                }
        }
        assert(pos == size(n, equal));
    }

    // During DIIS use the prefix of the existing tensor. Its address stays
    // fixed and only one temporary coordinate vector per worker is needed.
    static void in_place(einsums::Tensor<double, Rank>& X, bool expand, int equal = -1) {
        const size_t words = size(X.dim(0), equal);
        if (words == 0) return;
        std::vector<double> work(words);
        if (expand) {
            std::copy_n(X.data(), words, work.data());
            transform<true>(X, work.data(), equal);
        } else {
            transform<false>(X, work.data(), equal);
            std::copy_n(work.data(), words, X.data());
        }
    }
};

/**
 * @brief Converts a pair of SpinCases to a DoubleSpinCase
 */
constexpr DoubleSpinCase to_double_spin(SpinCase spin1, SpinCase spin2) {
   if (static_cast<int>(spin1) == 0 && static_cast<int>(spin2) == 0) {
      return DoubleSpinCase::AA;
   } else if (static_cast<int>(spin1) == 0 && static_cast<int>(spin2) == 1) {
      return DoubleSpinCase::AB;
   } else if (static_cast<int>(spin1) == 1 && static_cast<int>(spin2) == 0) { // TODO: Handle this smarter in the future
      return DoubleSpinCase::AB;
   } else {
      return DoubleSpinCase::BB;
   }
}

/**
 * @brief Converts a DoubleSpinCase to a pair of SpinCase
 */
constexpr std::pair<SpinCase,SpinCase> get_spin_pair(DoubleSpinCase double_spin_case) {
   if (static_cast<int>(double_spin_case) == 0) {
      return std::make_pair(SpinCase::Alpha, SpinCase::Alpha);
   } else if (static_cast<int>(double_spin_case) == 1) {
      return std::make_pair(SpinCase::Alpha, SpinCase::Beta);
   } else {
      return std::make_pair(SpinCase::Beta, SpinCase::Beta);
   }
}

/**
 * @brief Converts a TripleSpinCase to three SpinCases
 */
constexpr std::array<SpinCase, 3> get_spin_triple(TripleSpinCase triple_spin_case) {
    if (triple_spin_case == TripleSpinCase::AAA) {
        return {SpinCase::Alpha, SpinCase::Alpha, SpinCase::Alpha};
    } else if (triple_spin_case == TripleSpinCase::AAB) {
        return {SpinCase::Alpha, SpinCase::Alpha, SpinCase::Beta};
    } else if (triple_spin_case == TripleSpinCase::BBA) {
        return {SpinCase::Beta, SpinCase::Beta, SpinCase::Alpha};
    } else {
        return {SpinCase::Beta, SpinCase::Beta, SpinCase::Beta};
    }
}

/// Spin-integrated triples, Jiang (2025), Eqs. (37)-(50), (99)-(110).
/// Store sqrt(6) T_abc for AAA/BBB or sqrt(2) T_abc for AAB/BBA.
/// Only alpha slots exclude the trailing SOMOs. The same metric applies to Lambda3.
struct ROTriplesSpace {
    int n, nab, nc;
    bool same;

    ROTriplesSpace(int ts, int rank, int nsomo) : n(rank) {
        const auto spins = get_spin_triple(static_cast<TripleSpinCase>(ts));
        nab = n - (spins[0] == SpinCase::Alpha ? nsomo : 0);
        nc = n - (spins[2] == SpinCase::Alpha ? nsomo : 0);
        same = spins[0] == spins[2];
    }

    size_t size() const {
        if (nab < 2 || nc < 1) return 0;
        const size_t pairs = checked_mul_size(nab, nab - 1) / 2;
        return same ? checked_mul_size(pairs, nab - 2) / 3 : checked_mul_size(pairs, nc);
    }

    template <bool expand, bool project = false, typename Coefficients>
    void transform(einsums::Tensor<double, 3>& X, Coefficients& packed) const {
        assert(packed.size() == size());
        const double weight = std::sqrt(same ? 6.0 : 2.0);
        if (expand) X.zero();
        const auto& s = X.strides();
        auto* t = X.data();
        size_t pos = 0;
        for (int a = 0; a < nab; ++a)
            for (int b = a + 1; b < nab; ++b)
                for (int c = same ? b + 1 : 0; c < nc; ++c, ++pos) {
                    auto& abc = t[einsums::indices_to_sentinel(s, a, b, c)];
                    // For (T), apply B^T to the raw iterate. Sampling a single
                    // orientation is sufficient only after explicit antisymmetrization.
                    if constexpr (project) {
                        double value = abc - t[einsums::indices_to_sentinel(s, b, a, c)];
                        if (same) {
                            value += t[einsums::indices_to_sentinel(s, b, c, a)] + t[einsums::indices_to_sentinel(s, c, a, b)]
                                   - t[einsums::indices_to_sentinel(s, a, c, b)] - t[einsums::indices_to_sentinel(s, c, b, a)];
                        }
                        packed.data()[pos] = value / weight;
                        continue;
                    } else if constexpr (!expand) {
                        packed.data()[pos] = weight * abc;
                        continue;
                    }
                    const double v = packed.data()[pos] / weight;
                    abc = v;
                    t[einsums::indices_to_sentinel(s, b, a, c)] = -v;
                    if (same) {
                        t[einsums::indices_to_sentinel(s, b, c, a)] = v;
                        t[einsums::indices_to_sentinel(s, c, a, b)] = v;
                        t[einsums::indices_to_sentinel(s, a, c, b)] = -v;
                        t[einsums::indices_to_sentinel(s, c, b, a)] = -v;
                    }
                }
        assert(pos == size());
    }

    einsums::Tensor<double, 3> expand(const einsums::Tensor<double, 1>& packed) const {
        einsums::Tensor<double, 3> X("RO triples", n, n, n);
        transform<true>(X, packed);
        return X;
    }
};

/// Identifies the point at which an optional post-CCSD correction is evaluated.
enum class DLPNOCCSDPhase { SinglePoint, FinalBrueckner };

// A pair can cross a discrete truncation boundary repeatedly as the
// Brueckner orbitals move. On A -> B -> A (allowing repeated iterates),
// retain the larger rank in the *current* eigensystem. A one-way change
// never locks a rank. No old orbitals or amplitudes are carried forward.
struct BruecknerPairRanks {
    struct Rank {
        int older = -1, last = -1, floor = 0;
        bool raised = false;
        int retain(int requested, int available) {
            if (requested != last) {
                if (requested == older && std::max(last, requested) > floor) {
                    floor = std::max(last, requested);
                    raised = true;
                }
                older = last;
                last = requested;
            }
            return std::min(available, std::max(requested, floor));
        }
    };
    int i = -1, j = -1;
    Rank baseline, delta, guard;
};

class DLPNOOrbitalWriter;

// Equations refer to Pinski et al. (JCP 143, 034108, 2015; DOI: 10.1063/1.4926879)

class DLPNO : public Wavefunction {
   private:
    /// Auxiliary-metric shell diagonal used in AO ERI screening.
    std::vector<double> J_metric_shell_diag_;
    /// Atoms carrying the auxiliary functions in each LMO-pair domain.
    SparseMap lmopair_to_riatoms_;
    /// Atoms carrying the PAOs in each LMO-pair domain.
    SparseMap lmopair_to_paoatoms_;

   protected:
    // All solvers enter through compute_energy() so failed iterations unwind nested timers.
    std::vector<std::string> active_timers_;
    void timer_on(const std::string& label);
    void timer_off(const std::string& label);
    virtual double compute_energy_impl() = 0;

    /// what quantum chemistry module are we running
    DLPNOMethod algorithm_;
    void print_pno_convergence() const;
    bool is_post_ccsd_t() const {
        return algorithm_ == DLPNOMethod::CCSDT || algorithm_ == DLPNOMethod::CCSDT_Q ||
               algorithm_ == DLPNOMethod::CCSDTQ;
    }

    /// Energy classes of active domains are independent of the weak-pair mask.
    enum class EnergyClass { Leading, Tail };
    double iterative_no_cutoff(const std::string& prefix, EnergyClass group) const;

    int ccsdt_microiterations_, ccsdtq_microiterations_;
    int t1_per_t2_, t3_per_t4_, lambda1_per_lambda2_, lambda2_per_lambda3_;
    int diis_max_rank_, lambda_diis_max_rank_;
    bool nested_triples_, nested_quads_, dynamic_damping_, lambda_dynamic_damping_;
    double ccsdt_damping_, ccsdtq_damping_;
    /// Using Brueckner orbitals?
    bool brueckner_orbs_;
    /// Iterative rank whose singles define the optimized reference (0, 2, 3, 4).
    int brueckner_reference_rank_ = 0;
    /// Performing a Brueckner iteration?
    bool brueckner_iter_ = false;
    /// Had brueckner converged yet?
    bool brueckner_converged_ = false;
    
    /// threshold for PAO domain size
    double T_CUT_DO_;
    double T_CUT_DO_PRE_, T_CUT_MKN_PRE_; ///< Shared preliminary domains at every rank
    /// threshold for PNO truncation
    double T_CUT_PNO_;
    /// trace threshold for PNO truncation (CC only)
    double T_CUT_TRACE_;
    /// pair energy threshold for PNO truncation (CC only)
    double T_CUT_ENERGY_;
    /// threshold for PNO truncation for MP2 pairs (for DLPNO-CC methods)
    double T_CUT_PNO_MP2_;
    /// trace threshold for PNO truncation for MP2 pairs (for DLPNO-CC methods)
    double T_CUT_TRACE_MP2_;
    /// pair energy threshold for PNO truncation for MP2 pairs (for DLPNO-CC methods)
    double T_CUT_ENERGY_MP2_;
    /// tolerance to separate pairs into CCSD and MP2 pairs
    double T_CUT_PAIRS_;
    /// tolerance to separate MP2 pairs in between crude and refined prescreening
    double T_CUT_PAIRS_MP2_;
    /// tolerance for energy of a pair for it to be considered a "dipole pair"
    double T_CUT_PRE_;
    /// tolerance for local density fitting (by Mulliken population)
    double T_CUT_MKN_;
    double T_CUT_MKN_DIAG_;  ///< Effective Mulliken cutoff for diagonal pair fitting domains
    /// T_CUT_PNO scaling factor for diagonal PNOs
    double T_CUT_PNO_DIAG_SCALE_;
    /// T_CUT_PNO scaling for core orbitals
    double T_CUT_PNO_CORE_SCALE_;
    /// toggle core and disk options based on available memory
    bool toggle_memory_;
    /// number of core orbitals (0 if freeze_core = True)
    int ncore_;

    /// auxiliary basis
    std::shared_ptr<BasisSet> ribasis_;
    einsums::Tensor<double, 2> full_metric_;

    // => Prepared restricted reference <= //

    /// True when an unrestricted input has been converted to a common-spatial-orbital QRO determinant.
    bool qro_reference_ = false;
    /// True once the input reference quantities (and, for UHF, QRO quantities) are ready for use.
    bool reference_prepared_ = false;
    /// Input SCF energy.  This remains the value of the SCF TOTAL ENERGY variable for provenance.
    double input_scf_energy_ = 0.0;
    /// Determinant energy used to normal order the correlation problem (SCF for RHF/ROHF, QRO for UHF).
    double reference_energy_ = 0.0;
    /// Common frozen-core, alpha-occupied, active-alpha, and active-beta orbital spaces used by the local machinery.
    SharedMatrix C_reference_core_;
    SharedMatrix C_reference_occ_;
    SharedMatrix C_reference_active_a_;
    SharedMatrix C_reference_active_b_;
    /// Spin-resolved Fock matrices belonging to the determinant used by the correlation problem.
    einsums::Tensor<double, 2> F_reference_a_;
    einsums::Tensor<double, 2> F_reference_b_;
    /// UHF natural occupations used to diagnose the UHF -> QRO projection.
    SharedVector qro_noons_;

    /// JK object (used to form the Fock matrix if Brueckner orbitals are requested)
    std::shared_ptr<JK> jk_;

    /// Orbital-independent AO collocation factor for THC ER localization
    SharedMatrix er_thc_x_ao_;
    /// Orbital-independent THC coupling factor for ER localization
    SharedMatrix er_thc_Z_;

    /// AO Fock matrix (this changes with Brueckner orbitals)
    einsums::Tensor<double, 2> F_ao_;
    /// localized molecular orbitals (LMOs)
    einsums::Tensor<double, 2> C_lmo_;
    /// accepted localized occupied frame from the preceding Brueckner macroiteration
    einsums::Tensor<double, 2> C_lmo_previous_;
    /// signals that localization continuity was too poor for the current orbital-DIIS history
    bool brueckner_localization_frame_discontinuous_ = false;
    einsums::Tensor<double, 2> F_lmo_;
    einsums::Tensor<double, 2> F_lmo_a_;
    einsums::Tensor<double, 2> F_lmo_b_;

    /// projected atomic orbitals (PAOs)
    einsums::Tensor<double, 2> C_pao_;
    einsums::Tensor<double, 2> F_pao_;
    einsums::Tensor<double, 2> F_pao_a_;
    einsums::Tensor<double, 2> F_pao_b_;
    einsums::Tensor<double, 2> F_lmo_pao_; //< needed for non-canonical Brueckner orbitals
    einsums::Tensor<double, 2> S_pao_;

    /// differential overlap integrals (EQ 4)
    einsums::Tensor<double, 2> DOI_ij_; // LMO/LMO
    einsums::Tensor<double, 2> DOI_iu_; // LMO/PAO
    einsums::Tensor<double, 2> DOI_uv_; // PAO/PAO

    // approximate LMO/LMO pair energies from dipole integrals (EQ 17)
    // used to screen out and estimate weakly interacting LMO/LMO pairs
    // One-center data for reconstructing distant amplitudes on demand.
    bool schur_ = true;
    SparseMap dipole_paos_, fock_neighbors_;

    // Pinski Eq. (13). Only retained Fock couplings have a PNO overlap.
    struct LMP2Coupling {
        int k, source;
        bool left;  // replace i in ij (both i and j for diagonal targets)
        size_t block;
        bool operator<(const LMP2Coupling& other) const {
            return k != other.k ? k < other.k : left > other.left;
        }
    };
    struct LMP2Overlaps {
        std::vector<std::vector<LMP2Coupling>> rows;
        std::vector<einsums::Tensor<double, 2>> blocks;
        size_t count = 0, history = 0;
        bool direct = false, disk_diis = false;
    };
    // One half-transformed row, shared by successive Fock-connected partners.
    struct PairProjectionRow {
        std::vector<int> paos;
        einsums::Tensor<double, 2> half;
        size_t end = 0;
    };
    void project_lmp2_block(int ij, const einsums::Tensor<double, 2>& X, const std::vector<LMP2Coupling>& row,
                            PairProjectionRow& projection) const;
    einsums::Tensor<double, 2> finish_lmp2_projection(const PairProjectionRow& projection, int mn,
                                                      const einsums::Tensor<double, 2>& X) const;
    void disk_diis_step(DlpnoDiisGraph& diis, std::unique_ptr<DIISManager>& disk, int iteration) const;
    void register_lmp2_diis(DlpnoDiisGraph& diis, std::vector<einsums::Tensor<double, 2>>& T,
                            std::vector<einsums::Tensor<double, 2>>& R) const;
    LMP2Overlaps lmp2_neighbors() const;
    size_t plan_lmp2_overlaps(LMP2Overlaps& couplings, const std::vector<einsums::Tensor<double, 2>>& X,
                              size_t resident) const;
    void compute_lmp2_overlaps(LMP2Overlaps& couplings, const std::vector<einsums::Tensor<double, 2>>& X) const;
    static void add_pair_projection(const einsums::Tensor<double, 2>& S, const einsums::Tensor<double, 2>& T,
                                    double f, bool transpose_S, bool transpose_T, einsums::Tensor<double, 2>& R);
    void add_lmp2_couplings(int ij, double F_CUT, const LMP2Overlaps& couplings,
                            const std::vector<einsums::Tensor<double, 2>>& X,
                            const std::vector<einsums::Tensor<double, 2>>& T, einsums::Tensor<double, 2>& R) const;
    void project_pno_row(int ij, const std::vector<einsums::Tensor<double, 2>>& X,
                         const std::vector<std::pair<int, einsums::Tensor<double, 2>*>>& overlaps) const;

    std::vector<einsums::Tensor<double, 2>> X_dipole_, mu_dipole_;
    std::vector<einsums::Tensor<double, 1>> eps_dipole_;
    einsums::Tensor<double, 2> dipole_centers_;
    einsums::Tensor<double, 2> dipole_pair_e_; ///< actual approximate pair energy (used in final energy calculation)
    einsums::Tensor<double, 2> dipole_pair_e_bound_; ///< upper bound to approximate pair energies (used for screening)

    /// How much memory is used by storing each of the DF integral types
    size_t qij_memory_;
    size_t qia_memory_;
    size_t qab_memory_;

    /// LMO/LMO three-index integrals
    std::vector<einsums::Tensor<double, 2>> qij_;
    /// LMO/PAO three-index integrals
    std::vector<einsums::Tensor<double, 2>> qia_;
    /// PAO/PAO three-index integrals (packed per-atom screened PAO pairs)
    std::vector<einsums::Tensor<double, 1>> qab_;

    /// pair natural orbitals (PNOs)
    std::vector<einsums::Tensor<double, 2>> K_iajb_;  ///< exchange operators (i.e. (ia|jb) integrals)
    std::vector<einsums::Tensor<double, 2>> T_iajb_;  ///< amplitudes
    std::vector<einsums::Tensor<double, 2>> Tt_iajb_; ///< antisymmetrized amplitudes
    std::vector<einsums::Tensor<double, 2>> X_pno_;   ///< global PAO -> canonical PNO transforms
    std::vector<einsums::Tensor<double, 1>> e_pno_;   ///< PNO orbital energies
    std::vector<int> n_pno_;       ///< number of pnos
    /// true once the PNO space has been augmented by the SOMOs (open-shell only).  Quantities
    /// cached by recompute_pnos() are stale in that case and must be rebuilt in the new basis.
    bool somo_augmented_ = false;
    std::vector<double> de_pno_;   ///< PNO truncation energy error
    std::vector<double> de_pno_os_;   ///< opposite-spin contributions to de_pno_
    std::vector<double> de_pno_ss_;   ///< same-spin contributions to de_pno_

    /// singles amplitudes
    std::vector<einsums::Tensor<double, 1>> T_ia_; ///< singles amplitudes [naocc x (npno_ii)]
    std::vector<einsums::Tensor<double, 2>> T_n_ij_; ///< projected singles amplitudes [n_lmo_pairs x (nlmo_ij, npno_ij)] (Jiang Eq. 70)

    /// pre-screening energies
    double de_dipole_; ///< energy correction for distant (LMO, LMO) pairs
    double de_pno_total_; ///< energy correction for PNO truncation (total)
    double de_pno_total_os_; ///< energy correction for PNO truncation (opposite-spin)
    double de_pno_total_ss_; ///< energy correction for PNO truncation (same-spin)
    double de_lmp2_eliminated_; ///< LMP2 correction for eliminated pairs (surviving pairs after dipole screening that
    // are neither weak nor strong)
    double de_weak_; ///< Energy contribution for weak pairs

    // => Sparse Maps <= //

    // orbital / aux bases
    std::vector<int> bf_to_atom_;  ///< Inverse map for expanding selected PAOs to complete atoms.
    SparseMap atom_to_bf_; ///< which orbital BFs are on a given atom?
    SparseMap atom_to_ribf_; ///< which aux BFs are on a given atom?
    SparseMap atom_to_shell_; ///< which orbital basis shells are on a given atom?
    SparseMap atom_to_rishell_; ///< which aux basis shells are on a given atom?

    // AO to LMO/PAO
    SparseMap lmo_to_bfs_;
    SparseMap lmo_to_atoms_;
    SparseMap pao_to_bfs_;
    SparseMap pao_to_atoms_;

    // LMO domains
    SparseMap lmo_to_ribfs_; ///< which aux BFs are needed for density-fitting a LMO?
    SparseMap lmo_to_riatoms_; ///< aux BFs on which atoms are needed for density-fitting a LMO?
    SparseMap lmo_to_paos_; ///< which PAOs span the virtual space of a LMO?
    SparseMap lmo_to_paoatoms_; ///< PAOs on which atoms span the virtual space of a LMO?
    std::vector<std::vector<int>> i_j_to_ij_; ///< LMO indices (i, j) to significant LMO pair index (ij); insignificant (i, j) maps to -1
    std::vector<std::pair<int,int>> ij_to_i_j_; ///< LMO pair index (ij) to both LMO indices (i, j)
    std::vector<int> ij_to_ji_; ///< LMO pair index (ij) to LMO pair index (ji)

    // LMO Pair Domains
    SparseMap lmopair_to_ribfs_; ///< which aux BFs are needed for density-fitting a pair of LMOs?
    SparseMap lmopair_to_paos_; ///< which PAOs span the virtual space of a pair of LMOs?
    SparseMap lmopair_to_lmos_; ///< Which LMOs "interact" with an LMO pair (determined by DOI integrals)

    // Extended LMO Domains 
    SparseMap lmo_to_riatoms_ext_; ///< aux BFs on which atoms are needed for density-fitting a LMO and all connected LMOs
    SparseMap riatom_to_lmos_ext_; ///< the extended DF domains of which LMOs include aux BFs on an atom
    SparseMap riatom_to_paos_ext_; ///< the extended DF domains of which PAOs include aux BFs on an atom
    SparseMap riatom_to_atoms1_; ///< orbital BFs on which atoms are needed for DF int transform (first index)
    SparseMap riatom_to_shells1_; ///< which shells of orbital BFs are needed for DF int transform (first index)
    SparseMap riatom_to_bfs1_; ///< which orbital BFs are needed for DF int transform (first index)
    SparseMap riatom_to_atoms2_; ///< orbital BFs on which atoms are needed for DF int transform (second index)
    SparseMap riatom_to_shells2_; ///< which shells of orbital BFs are needed for DF int transform (second index)
    SparseMap riatom_to_bfs2_; ///< which orbital BFs are needed for DF int transform (second index)

    // Dense analogues of some sparse maps for quick lookup

    /* Takes an atom index and a global LMO index 
    to return the sparse LMO index on that atom,
    (-1) if that LMO is not on the riatom's extended domain */
    std::vector<DomainIndex> riatom_to_lmos_ext_dense_;
    /* Takes an atom index and a global PAO index 
    to return the sparse PAO index on that atom,
    (-1) if that PAO is not on the riatom's extended domain */
    std::vector<DomainIndex> riatom_to_paos_ext_dense_;
    std::vector<std::vector<bool>> riatom_to_atoms1_dense_;
    std::vector<std::vector<bool>> riatom_to_atoms2_dense_;
    std::vector<DomainIndex> lmopair_to_lmos_dense_;

    std::vector<std::vector<std::pair<int,int>>> riatom_to_pao_pairs_; ///< Which (u,v) pao pairs belong to an riatom
    std::vector<std::vector<int>> riatom_to_pao_pairs_dense_; ///< Packed Qab addresses in each RI center's extended PAO triangle

    void common_init();

    /// Prepare common restricted orbitals and spin Focks; constructs QROs when the input reference is UHF.
    void prepare_reference();
    /// Build a high-spin QRO determinant from an unrestricted input without modifying the input wavefunction.
    void build_qro_reference();

    /// Native Einsums 2.0 orbital canonicalization (X^T F X = diag(e), descending eigenvalues).
    std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> canonicalizer_tensor(
        const einsums::Tensor<double, 2>& C, const einsums::Tensor<double, 2>& F);
    /// Native Einsums 2.0 PAO orthogonalization (PartialCholesky at S_CUT) + canonicalization.
    std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> orthocanonicalizer_tensor(
        const einsums::Tensor<double, 2>& S, const einsums::Tensor<double, 2>& F);

    using SharedTensor2 = std::shared_ptr<const einsums::Tensor<double, 2>>;
    using SharedTensor1 = std::shared_ptr<const einsums::Tensor<double, 1>>;
    /// Shared immutable PAO coefficients/energies or TNO coefficients/eigenvalues (one payload per repeated group).
    using TensorOrbitalEigenpairs = std::vector<std::pair<SharedTensor2, SharedTensor1>>;

    /// Cache only repeated ordered domains within the memory budget. The caller builds uncached blocks.
    SparseMap repeated_domains(const SparseMap& domains, size_t words, bool pairs) const;
    std::pair<einsums::Tensor<double, 2>, einsums::Tensor<double, 1>> canonical_paos_tensor(
        const std::vector<int>& paos, const einsums::Tensor<double, 2>& F_pao);
    TensorOrbitalEigenpairs pair_pao_cache(size_t& words);

    /// Pack/scatter arbitrary contiguous blocks through bounded DIIS vectors.
    std::vector<SharedVector> flatten_diis_blocks(
        const std::vector<std::pair<const double*, size_t>>& blocks,
        const std::string& label) const;
    void copy_diis_blocks(const std::vector<SharedVector>& chunks,
                          const std::vector<std::pair<double*, size_t>>& blocks) const;

    /// Flatten native Einsums Tensor<double, Rank> vectors into a single Psi4 Vector for DIIS.
    template <size_t Rank>
    SharedVector flatten_tensors_diis(const std::vector<einsums::Tensor<double, Rank>>& tensors) const {
        size_t total_size = 0;
        for (const auto& t : tensors) {
            if (t.size() > std::numeric_limits<size_t>::max() - total_size) {
                throw PSIEXCEPTION("DLPNO flattened tensor-list size overflow.");
            }
            total_size += t.size();
        }
        if (total_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw PSIEXCEPTION("DLPNO tensor list exceeds Psi4 Vector dimension limit; use chunked DIIS.");
        }
        auto flat = std::make_shared<Vector>("flattened tensor list", static_cast<int>(total_size));
        double* flatp = flat->pointer();
        size_t offset = 0;
        for (const auto& t : tensors) {
            if (t.size() == 0) continue;
            ::memcpy(flatp + offset, t.data(), t.size() * sizeof(double));
            offset += t.size();
        }
        return flat;
    }

    /// Scatter a flattened DIIS Vector back into native Einsums Tensor<double, Rank> vectors.
    template <size_t Rank>
    void copy_tensors_diis(const SharedVector& flat, std::vector<einsums::Tensor<double, Rank>>& tensors) const {
        size_t total_size = 0;
        for (const auto& t : tensors) total_size += t.size();
        if (total_size != static_cast<size_t>(flat->dim())) {
            throw PSIEXCEPTION("DLPNO flattened tensor layout does not match amplitude layout.");
        }
        const double* flatp = flat->pointer();
        size_t offset = 0;
        for (auto& t : tensors) {
            if (t.size() == 0) continue;
            ::memcpy(t.data(), flatp + offset, t.size() * sizeof(double));
            offset += t.size();
        }
    }

    /// Rebuilds the active occupied orbitals from an accumulated rotation in a fixed reference frame
    void brueckner_rotation(const SharedMatrix &C_brueckner_ref, const SharedMatrix &kappa_total);

    /// recanonicalize LMOs after Brueckner rotation
    void lmo_canonicalize();

    /// Form LMOs, PAOs, etc.
    void setup_orbitals();

    /// Export once, after the final energy stage, only when DLPNO_WRITE_ORBITALS is set.
    void write_orbitals() const;
    /// Append the retained natural-orbital spaces available at this solver rank.
    virtual void write_natural_orbitals(DLPNOOrbitalWriter& writer) const;
    /// Transform a local PAO-domain orbital set (including ROHF SOMOs) to AOs.
    einsums::Tensor<double, 2> orbital_coefficients_ao(const std::vector<int>& domain,
                                                       const einsums::Tensor<double, 2>& X) const;
    
    /// Compute differential overlap integrals between LMO/LMO and LMO/PAO pairs (EQ 4), DOI_ij and DOI_iu
    void compute_overlap_ints();

    /// Compute approximate MP2 pair energies for distant LMOs using dipole integrals (EQ 17)
    void compute_dipole_ints();

    einsums::Tensor<double, 2> lmo_populations_;  ///< Rebuilt with each new set of localized orbitals
    einsums::Tensor<double, 2> lmo_populations() const;
    /// LMO fitting and PAO domains for triples and quadruples.
    std::pair<SparseMap, SparseMap> lmo_domains(double t_cut_mkn, double t_cut_do) const;

    /// Use dipole and overlap integrals to assess sparsity relationships between LMOs and estimate
    /// energy contribution of weakly interacting LMO pairs. Additionally, the overlap integrals
    /// and LMO sparsity are used to construct domains of PAOs, RI basis functions, and orbital
    /// basis functions for each LMO. These domains are necessary for efficient evaluation of
    /// three-index integrals.
    void prep_sparsity(bool initial, bool final);

    /// Compute the auxiliary metric
    void compute_metric();
    /// Compute three-index integrals in LMO/LMO basis with linear scaling
    void compute_qij();
    /// Compute three-index integrals in LMO/PAO basis with linear scaling (EQ 11)
    void compute_qia(bool build_qij = false);
    std::vector<einsums::Tensor<double, 2>> fitted_lmos(bool missing_only);
    /// Compute three-index integrals in PAO/PAO basis with linear scaling
    void compute_qab();

    /// form pair exch operators (EQ 15) and SC amplitudes (EQ 18); transform to PNO basis
    void pno_transform();

    void print_aux_domains();
    void print_pao_domains();
    void print_lmo_domains(bool initial);
    void print_aux_pair_domains();
    void print_lmo_pair_domains();
    void print_pao_pair_domains();

   public:
    DLPNO(SharedWavefunction ref_wfn, Options& options);
    ~DLPNO() override;

    double compute_energy() final;
};

// Equations refer to Pinski et al. (JCP 143, 034108, 2015; DOI: 10.1063/1.4926879)

class DLPNOMP2 : public DLPNO {
   protected:
    // final energies
    double e_lmp2_; ///< raw (uncorrected) local MP2 correlation energy
    double e_lmp2_ss_; ///< same-spin component of e_lmp2_
    double e_lmp2_os_; ///< opposite-spin component of e_lmp2_


    
    /// compute MP2 correlation energy w/ current amplitudes (EQ 14)
    double compute_iteration_energy(const std::vector<einsums::Tensor<double, 2>>& R_iajb);

    /// iteratively solve local MP2 equations  (EQ 13)
    void lmp2_iterations(const LMP2Overlaps& couplings);

    void print_header();
    void print_results();
    void print_integral_sparsity();

   public:
    DLPNOMP2(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOMP2() override;

    double compute_energy_impl() override;
};

// Right-hand DLPNO-CCSD equations refer to Jiang et al.
// (JCP 161, 082502, 2024; DOI: 10.1063/5.0219963).
// Lambda and OPDM equations refer to Toth et al.
// (JCTC 22, 7667-7681, 2026; DOI: 10.1021/acs.jctc.6c00758).
class PSI_API DLPNOCCSD : public DLPNO {
   protected:
    // Frozen SC-LMP2 sources are indexed by the original crude pair map.
    SparseMap sc_pairs_, sc_paos_;
    std::vector<einsums::Tensor<double, 2>> T_sc_uv_;
    // Fixed occupied-Fock contribution in each strong pair's final CC frame.
    // RHF uses only the first block. ROHF uses the AA, AB and BB ordering.
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> R2_screened_;
    // Semi-internal ROHF selector amplitudes, retained only between the two PNO selections.
    std::vector<einsums::Tensor<double, 2>> T_iajS_;
    // Frozen source directions in the first PNO frame (RHF).
    std::vector<einsums::Tensor<double, 2>> dT_sc_uv_, R_sc_mp2_, dR_sc_mp2_;
    std::vector<einsums::Tensor<double, 1>> e_pno_large_;
    std::vector<double> de_sc_dipole_;
    bool need_pair_integrals(int i, int j) const;
    einsums::Tensor<double, 2> project_dipole_pair(int m, int n, const std::vector<int>& paos,
                                                   const einsums::Tensor<double, 2>& X) const;
    void prepare_crude_pair_domains();
    void prepare_refined_pair_domains(double final_mkn, double final_do);
    void summarize_pno_selection(const std::vector<double>& de_pno_singles);
    SparseMap spin_fock_neighbors_;  ///< Union of the alpha and beta Fock screens, through both R2 projections.
    void build_screened_R2(bool open_shell, bool parent = false);
    void dress_screened_pair(int ij, const einsums::Tensor<double, 2>& X, const einsums::Tensor<double, 1>& eps,
                             einsums::Tensor<double, 2>& T);
    std::vector<einsums::Tensor<double, 2>> screened_pair_residual();

    // U_ij maps the final PNO frame into the original PNO-LMP2 frame.
    std::vector<einsums::Tensor<double, 2>> U_ij_, X_pno_large_, K_iajb_large_, T_iajb_mp2_large_, T_iajb_mp2_small_;
    std::vector<einsums::Tensor<double, 2>> T_iajb_large_, lambda_iajb_large_;
    void lift_doubles(const std::vector<einsums::Tensor<double, 2>>& small,
                      std::vector<einsums::Tensor<double, 2>>& large, int spin = -1);
    double large_pair_energy(int ij, const einsums::Tensor<double, 2>& T, const einsums::Tensor<double, 1>& ti,
                             const einsums::Tensor<double, 1>& tj, int spin = -1) const;
    void swap_pair_space();
    std::vector<einsums::Tensor<double, 2>> Tt_iajb_large_;
    std::vector<einsums::Tensor<double, 1>> T_ia_large_, lambda_ia_large_;
    std::vector<int> n_pno_large_;

    using TripletTensors = std::array<einsums::Tensor<double, 2>, 3>;
    using TripletVecs = std::array<einsums::Tensor<double, 1>, 3>;
    /// Return the source-axis label ordering ("abc", ..., "cba") for P_(i,j,k).
    static const char* triples_perm_order(int i, int j, int k);
    /// Transform all three virtual indices of a rank-3 tensor between orbital spaces via Einsums 2.0.
    static einsums::Tensor<double, 3> matmul_3d_einsums(const einsums::Tensor<double, 3>& A,
                                                        const einsums::Tensor<double, 2>& X,
                                                        int dim_old, int dim_new);
    /// Transform all three virtual indices and apply P_(i,j,k) in one Einsums 2.0 ComputeGraph.
    static einsums::Tensor<double, 3> matmul_3d_permuted(const einsums::Tensor<double, 3>& A,
                                                         const einsums::Tensor<double, 2>& X,
                                                         int dim_old, int dim_new, int i, int j, int k);
    // Domains unchanged by the FULL cutoff can use the iteration seed for both energies.
    std::vector<uint8_t> reusable_tnos(const TensorOrbitalEigenpairs& cache, const std::vector<int>& ranks) const;
    virtual einsums::Tensor<double, 2> tno_pair_density(int ij);
    void build_tnos(const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k, const SparseMap& lmotriplet_to_paos,
                     const einsums::Tensor<double, 2>& F_pao, int nsomo, size_t words,
                     const std::vector<double>& tno_cutoff, TensorOrbitalEigenpairs* tno_cache,
                     std::vector<einsums::Tensor<double, 2>>& X_tno, std::vector<einsums::Tensor<double, 1>>& e_tno);
    // Share the same active spin blocks and weak-pair exclusions as in-core ComputeGraph DIIS.
    bool ccsdt_disk_diis_ = false;
    void add_spin_doubles(DlpnoDiisGraph& diis, DoubleSpinCase spin, int ij,
                          std::vector<einsums::Tensor<double, 2>>& T, std::vector<einsums::Tensor<double, 2>>& R) const;
    // Called when final TNO dimensions are known, before allocating the iterative (T) guess.
    virtual void estimate_ccsdt_memory() {}
    void set_quadruples_energies(double q0, double screened, double correlation, double total);
    size_t retained_lower_rank_memory_ = 0, quadruplet_domain_words_ = 0;
    void check_quadruples_memory(size_t words, const char* stage) const;
    size_t qno_workspace(const SparseMap& paos, const SparseMap& lmos, const SparseMap& ribfs,
                         size_t nthreads) const;

    // Spatial domains shared by the RHF and ROHF XPNO transformations (Jiang Eq. 82).
    SparseMap lmopair_to_paos_ext_;
    std::vector<std::vector<std::tuple<int, int, int>>> active_mnkl_;
    void preflight_ccsdtq(const std::unordered_map<size_t, int>& quadruplets, const SparseMap& paos,
                          size_t resident, size_t t4, size_t extra_r4, size_t max_nqno, size_t nthreads);

    void save_triples_moment(const einsums::Tensor<double, 1>& moment);
    einsums::Tensor<double, 1> load_triples_moment(const std::string& name, size_t words);

    // Fixed T4 and energy records. ROHF shares the energy integrals across spin quadruplets.
    // Gamma is written once, with a variable number of independent components per domain.
    std::vector<size_t> gamma_offsets_, gamma_index_;
    void save_gamma_record(size_t q, const einsums::Tensor<double, 1>& gamma);
    einsums::Tensor<double, 1> load_gamma_record(size_t q);
    std::vector<size_t> quad_tensor_offsets_, quad_energy_offsets_;
    void initialize_quadruples_records(const std::vector<int>& tensor_ranks, const std::vector<int>& n_qno,
                                       const SparseMap& lmos, size_t pair_blocks);
    void save_quads_record(const std::string& name, const std::vector<size_t>& offsets, int q, const double* data);
    void load_quads_record(const std::string& name, const std::vector<size_t>& offsets, int q, double* data);

    void print_memory_line(const std::string& label, size_t words) const;
    void release_df_integrals();
    [[nodiscard]] int solve_metric_tensor(const einsums::Tensor<double, 2>& metric,
                                          std::initializer_list<einsums::Tensor<double, 2>*> blocks,
                                          std::string* error_msg = nullptr);
    using PairMetricFactors = std::vector<std::shared_ptr<const LocalMetricFactor>>;
    PairMetricFactors pair_metric_factors(MetricSolveMode mode, size_t words, size_t& fallbacks) const;
    int solve_pair_metric(int ij, einsums::Tensor<double, 2>& rhs, MetricSolveMode mode,
                          const PairMetricFactors& factors, std::string& error) const;
    std::vector<SharedTensor2> metric_cache_tensor(const SparseMap& domains, bool pairs);
    einsums::Tensor<double, 2> tno_q_vv(const std::vector<int>& paos_ijk, const std::vector<int>& ribfs_ijk,
                                        const einsums::Tensor<double, 2>& X_tno_ijk);
    static size_t compress_t0_naf(const std::array<einsums::Tensor<double, 2>*, 3>& ov,
                                  const std::array<einsums::Tensor<double, 2>*, 3>& solved,
                                  const std::array<einsums::Tensor<double, 2>*, 3>& oo, einsums::Tensor<double, 2>& vv, double cutoff);
    static einsums::Tensor<double, 3> contract_vv(const einsums::Tensor<double, 2>& q_ov,
                                                  const einsums::Tensor<double, 2>& q_vv, int ntno_ijk);
    struct CoulombTNO {
        std::string error;
        einsums::Tensor<double, 2> X_pao, X_tno, S_pao_tno, q_vv;
        TripletTensors q_ov_metric, q_ov, q_oo;
        std::array<einsums::Tensor<double, 1>, 2> e_pao;
        // Projected left amplitudes are supplied only for asymmetric triples.
        TripletVecs lambda1;
        TripletTensors lambda2;
        std::array<std::array<std::vector<einsums::Tensor<double, 2>>, 2>, 3> lambda_pl;
        // T_pl[p][spin_q][l] carries the spins of p and q for the (jl|ka) contraction.
        std::array<std::array<std::vector<einsums::Tensor<double, 2>>, 2>, 3> T_pl;
        std::pair<double, double> energy(
            double focc, const TripletVecs& T1, const TripletTensors& T2, const TripletTensors& K,
            const TripletTensors& Fov, const TripletVecs& eps, const std::array<int, 3>& spin,
            const std::array<int, 3>& nvir) const;
    };
    CoulombTNO prepare_coulomb_tno(const std::vector<int>& domain, const einsums::Tensor<double, 2>& X_tno,
                                   const einsums::Tensor<double, 2>& metric, const TripletTensors& q_pao,
                                   const TripletTensors& q_oo, const einsums::Tensor<double, 2>& q_vv, bool ro);

    /// Solve the left-hand CCSD equations for an explicitly requested Lambda-dependent result.
    bool lambda_requested_ = false;
    bool lambda_includes_triples() const {
        return algorithm_ == DLPNOMethod::CCSDT || algorithm_ == DLPNOMethod::CCSDT_Q;
    }
    /// Build the correlated one-particle density needed by the properties driver.
    bool onepdm_requested_ = false;
    /// Whether the Lambda amplitudes correspond to the current CCSD amplitudes/orbitals.
    bool lambda_solved_ = false;

    /// Use low memory algorithm to store PNO overlaps?
    bool low_memory_overlap_;
    /// Write (Q_ij | m_ij a_ij) integrals to disk?
    bool write_qia_pno_;
    /// Write (Q_ij | a_ij b_ij) integrals to disk?
    bool write_qab_pno_;
    /// Lock-free Einsums 2.0 .etn binary stores for disk-backed PNO DF integrals.
    EtnTensorStore pno_qia_etn_;
    EtnTensorStore pno_qab_etn_;

    /// PNO overlap integrals
    std::vector<std::vector<einsums::Tensor<double, 2>>> S_pno_ij_kj_; ///< pno overlaps
    std::vector<std::vector<einsums::Tensor<double, 2>>> S_pno_ij_nn_; ///< pno overlaps
    std::vector<std::vector<einsums::Tensor<double, 2>>> S_pno_ij_mn_; ///< pno overlaps

    /// CC-specific PNO truncation diagnostics.
    std::vector<double> occ_pno_;     ///< lowest retained PNO occupation number per pair
    std::vector<double> trace_pno_;   ///< fraction of trace(Dij) recovered per pair
    std::vector<double> e_ratio_pno_; ///< fraction of pair correlation energy recovered by PNOs

    // => Strong and Weak Pair Info <=//

    std::vector<double> e_ij_mp2_scale_; ///< how much to scale MP2 energies for scaled approximation to PAO-LMP2

    std::vector<std::vector<int>> i_j_to_ij_strong_; ///< LMO indices (i, j) to significant strong pair index (ij); insignificant (i, j) maps to -1
    std::vector<std::pair<int,int>> ij_to_i_j_strong_;  ///< LMO strong pair index (ij) to both LMO indices (i, j)
    std::vector<int> ij_to_ji_strong_; ///< LMO strong pair index (ij) to LMO pair index (ji)

    std::vector<std::vector<int>> i_j_to_ij_weak_; ///< LMO indices (i, j) to significant weak pair index (ij); insignificant (i, j) maps to -1
    std::vector<std::pair<int,int>> ij_to_i_j_weak_;  ///< LMO weak pair index (ij) to both LMO indices (i, j)
    std::vector<int> ij_to_ji_weak_; ///< LMO weak pair index (ij) to LMO pair index (ji)

    // => CCSD Integrals <= //

    // Uses the notation of Jiang et al. Eq. 71-74
    // J_pqrs_ => J_{pq}^{rs} = (pq|rs), K_prqs_ => K_{pq}^{rs} = (pr|qs)
    // L_prqs_ => L_{pq}^{rs} = 2(pr|qs) - (ps|qr), M_{pq}^{rs} = 2(pr|qs) - (pq|rs)
    
    /// 1-external integrals
    std::vector<einsums::Tensor<double, 2>> K_mibj_; /// (m_{ij} i | b_{ij} j)
    std::vector<einsums::Tensor<double, 2>> J_ijmb_; /// (i j | m_{ij} b_{ij})
    std::vector<einsums::Tensor<double, 2>> L_mibj_; /// 2.0 (m_{ij} i | b_{ij} j) - (m_{ij} j | b_{ij} i)

    /// 2-external integrals
    std::vector<einsums::Tensor<double, 2>> L_iajb_; /// 2.0 * (i a_{ij} | j b_{ij}) - (i b_{ij} | j a_{ij})

    /// 2-external non-projected integrals
    std::vector<std::vector<einsums::Tensor<double, 2>>> J_ikac_non_proj_; /// (i k | a_{ij} c_{kj})
    std::vector<std::vector<einsums::Tensor<double, 2>>> K_iakc_non_proj_; /// (i a_{ij} | k c_{kj})

    /// 3-external integrals
    std::vector<einsums::Tensor<double, 3>> K_ivvv_; /// (i e_{ij} | a_{ij} f_{ij}) as (e, a, f)

    // Density-fitted integrals (only computed over strong pairs)
    std::vector<einsums::Tensor<double, 3>> Qma_ij_; // (Q_{ij}, m_{ij}, a_{ij})
    std::vector<einsums::Tensor<double, 3>> Qab_ij_; // (Q_{ij}, a_{ij}, b_{ij})

    // Contiguous segments of the sparse gather and its transpose. The neighbor
    // is an orbital in the forward list and a density owner in the reverse list.
    struct DensityRange {
        int neighbor, orbital_row, domain_row, length;
    };
    struct DiagonalSource {
        std::vector<int> auxiliary;
        std::vector<DensityRange> domains;
        einsums::Tensor<double, 2> Qe;  // Raw (Q | m e_mm), shared across ranks
    };
    std::vector<DiagonalSource> diagonal_sources_;

    // Jiang Eqs. 98--101. Ordered (Q,m) lists determine density sharing.
    // Only Q determines metric sharing. NAF rotations remain target-specific.
    struct DiagonalFock {
        int owner = -1, metric_owner = -1;
        int rank = 2, target = -1;
        std::vector<int> auxiliary, occupied;  // Only for domains absent at lower ranks
        std::vector<DensityRange> sources;
        std::unique_ptr<LocalMetricFactor> metric;
        einsums::Tensor<double, 2> naf;
        einsums::Tensor<double, 1> Qij;  // Eq. 98, specific to i <= j even when rho is shared
    };
    using SinglesList = std::vector<einsums::Tensor<double, 1>>;
    std::vector<DiagonalFock> diagonal_fock_;
    std::vector<int> triplet_density_, quadruplet_density_;
    SinglesList rho_Q_;  // Spin sum for the current singles, refreshed by the CCSD Fock pass
    size_t plan_densities(int rank, const SparseMap& aux, const SparseMap& occupied);
    size_t plan_density_sources(int rank);
    void build_density_sources();
    void fold_naf_sources(int rank);
    DiagonalFock* tuple_density_block(int rank, int target);
    void add_triplet_density_adjoint(int ijk, const einsums::Tensor<double, 1>& seed, SinglesList& drho,
                                      double scale) const;
    void add_triplet_singles_row(const einsums::Tensor<double, 2>& S, const einsums::Tensor<double, 2>& dT_n,
                                 int l, einsums::Tensor<double, 1>& Z) const;
    bool diagonal_singles() const;
    std::vector<int> density_owners() const;
    SinglesList diagonal_density(const SinglesList* alpha = nullptr, const SinglesList* beta = nullptr) const;
    void diagonal_density_adjoint(const SinglesList& drho, SinglesList& alpha, SinglesList* beta = nullptr) const;

    std::vector<einsums::Tensor<double, 2>> i_Qk_ij_;   // (Q_{ij} | k_{ij} i)
    std::vector<einsums::Tensor<double, 2>> i_Qa_ij_;   // (Q_{ij} | a_{ij} i)
    std::vector<size_t> n_aux_pno_;                      // effective auxiliary dimension per pair (equals naux_ij unless NAF active)
    size_t naux_pno(int ij) const {
        return (static_cast<size_t>(ij) < n_aux_pno_.size() && n_aux_pno_[ij] > 0)
                   ? n_aux_pno_[ij]
                   : lmopair_to_ribfs_[ij].size();
    }
    std::vector<einsums::Tensor<double, 2>> i_Qk_t1_;   // (Q_{ij} | k_{ij} i) [T1-dressed] (Jiang Eq. 91)
    std::vector<einsums::Tensor<double, 2>> i_Qa_t1_;   // (Q_{ij} | a_{ij} i) [T1-dressed] (Jiang Eq. 92)

    // Dressed Fock matrices (used in DLPNO-T1-CCSD)
    einsums::Tensor<double, 2> Fkj_; // Jiang Eq. 94
    std::vector<einsums::Tensor<double, 1>> Fkc_; // Jiang Eq. 95
    std::vector<einsums::Tensor<double, 1>> Fai_; // Jiang Eq. 96
    std::vector<einsums::Tensor<double, 2>> Fab_; // Jiang Eq. 97
    std::vector<einsums::Tensor<double, 2>> Fkc_bar_; // Additional occupied-virtual Fock term used by Lambda.

    double e_lmp2_; ///< raw (uncorrected) local MP2 correlation energy
    double e_lmp2_singles_ = 0.0;       ///< retained non-Brillouin F_ia contribution to PNO-LMP2
    double de_pno_singles_total_ = 0.0; ///< singles part of the accumulated MP2 PNO correction
    double e_lccsd_; ///< raw (uncorrected) local CCSD correlation energy
    /// Baseline and temporary-memory estimates retained from DLPNOCCSD::estimate_memory(), in doubles
    size_t ccsd_baseline_memory_doubles_ = 0;
    size_t brueckner_memory_doubles_ = 0;
    size_t ro_lambda_workspace_doubles_ = 0;
    size_t ccsd_iteration_workspace_doubles_ = 0;
    size_t ccsd_peak_memory_doubles_ = 0;

    // => Optional Lambda-CCSD state <= //

    /// Lambda singles [i](a_ii). Unallocated unless a Lambda-dependent result is requested.
    std::vector<einsums::Tensor<double, 1>> lambda_ia_;
    /// Lambda doubles [ij](a_ij, b_ij), stored for ordered retained pairs.
    std::vector<einsums::Tensor<double, 2>> lambda_iajb_;
    /// Spin-adapted doubles: 1/2 lambda_ij^ab + lambda_ij^ba (Toth Eq. 55).
    std::vector<einsums::Tensor<double, 2>> lambda_iajb_bar_;

    // Lambda-CCSD integrals and intermediates
    std::vector<einsums::Tensor<double, 2>> delta_imae_tilde_;  ///< Toth Eq. 57
    einsums::Tensor<double, 2> F_im_double_tilde_;              ///< Jiang Eq. 86
    std::vector<einsums::Tensor<double, 2>> F_vv_double_tilde_; ///< Jiang Eq. 85
    std::vector<einsums::Tensor<double, 2>> beta_;              ///< Jiang Eq. 82
    std::vector<std::vector<einsums::Tensor<double, 2>>> gamma_ij_n_; ///< Toth Eq. 88 (Jiang Eq. 83 and Toth Eq. 103)
    std::vector<std::vector<einsums::Tensor<double, 2>>> delta_ij_n_; ///< Toth Eq. 89 (Jiang Eq. 84 and Toth Eq. 105)
    einsums::Tensor<double, 2> rho_oo_;                         ///< Toth Eq. 53
    std::vector<einsums::Tensor<double, 2>> rho_vv_;             ///< Toth Eq. 54
    std::vector<std::vector<einsums::Tensor<double, 3>>> F_fcia_hat_; ///< Toth Eq. 65 (formerly 33, contracted directly)
    std::vector<std::vector<einsums::Tensor<double, 1>>> F_knia_hat_; ///< Toth Eq. 66 (formerly 34)
    std::vector<einsums::Tensor<double, 3>> K_maef_dt_;          ///< Toth Eq. 59
    std::vector<einsums::Tensor<double, 2>> K_eimn_dt_;          ///< Toth Eq. 60
    std::vector<einsums::Tensor<double, 3>> M_kace_bar_;         ///< Toth Eq. 61
    std::vector<einsums::Tensor<double, 2>> M_mkic_bar_;         ///< Toth Eq. 62
    std::vector<einsums::Tensor<double, 2>> J_kmic_bar_;         ///< Toth Eq. 63
    std::vector<einsums::Tensor<double, 3>> J_kaec_bar_;         ///< Toth Eq. 64
    std::vector<einsums::Tensor<double, 3>> L_ieab_bar_;         ///< Toth Eq. 73
    std::vector<einsums::Tensor<double, 2>> K_ijmb_bar_;         ///< Toth Eq. 74

    // Local blocks of the correlated one-particle density matrix
    einsums::Tensor<double, 2> Doo_;                     ///< Occupied-occupied block, Toth Eq. A2
    std::vector<einsums::Tensor<double, 1>> Dov_;         ///< Occupied-virtual blocks, Toth Eq. A3
    std::vector<einsums::Tensor<double, 2>> Dvv_singles_; ///< Singles virtual-virtual blocks, Toth Eq. A5
    std::vector<einsums::Tensor<double, 2>> Dvv_pair_;    ///< Pair virtual-virtual blocks, Toth Eq. A4

    /// Borrow resident Eq. 65 blocks. Only a semi-direct or missing block needs caller storage.
    const einsums::Tensor<double, 2>& stored_pno_overlap(int ij, int mn) const;
    const einsums::Tensor<double, 2>& pair_overlap(int ij, int kl, einsums::Tensor<double, 2>& scratch,
                                                  const einsums::Tensor<double, 2>& S_ij,
                                                  const std::vector<int>& paos) const;
    /// Returns the appropriate overlap matrix given two LMO pairs
    einsums::Tensor<double, 2> S_PNO(const int ij, const int mn);
    /// Half-transform the PAO overlap once per target pair for Jiang Eqs. 77, 85 and the Lambda equations.
    einsums::Tensor<double, 2> half_transform_overlap(int ij, std::vector<int>& paos) const;

    /// Count pair occurrences, including both copies of a weak pair for repeated spatial indices.
    int triplet_weak_pairs(int i, int j, int k) const {
        return (i_j_to_ij_weak_[i][j] != -1) + (i_j_to_ij_weak_[i][k] != -1) + (i_j_to_ij_weak_[j][k] != -1);
    }

    int quadruplet_weak_pairs(int i, int j, int k, int l) const {
        return triplet_weak_pairs(i, j, k) + (i_j_to_ij_weak_[i][l] != -1) +
               (i_j_to_ij_weak_[j][l] != -1) + (i_j_to_ij_weak_[k][l] != -1);
    }

    // Shared spatial indices remain valid for frozen sources in every spin map.
    // These masks are independent of the 90% energy ranking used for TNO/QNO cutoffs.
    std::vector<uint8_t> weak_triplets_, weak_quadruplets_;

    // All admitted domains contribute to (T0) or (Q0). Only Schur retains
    // the frozen amplitudes as sources. Neither mode iterates a frozen row.
    bool triplet_source(size_t ijk) const { return schur_ || !weak_triplets_[ijk]; }
    bool quadruplet_source(size_t ijkl) const { return schur_ || !weak_quadruplets_[ijkl]; }

    // Connected R3/R4 contractions and their transposes use only active sources.
    // Keep the complete maps for perturbative moments and same-rank bare Fock action.
    // Include each frozen (T0)/(Q0) energy once. Exclude those amplitudes
    // from lower-rank residuals and their transposes (local approximation).
    int connected_pair(int i, int j) const {
        return i_j_to_ij_strong_[i][j] >= 0 ? i_j_to_ij_[i][j] : -1;
    }

    int connected_triplet(const std::unordered_map<size_t, int>& domains, size_t key) const {
        const int ijk = domain_index(domains, key);
        return ijk >= 0 && weak_triplets_[ijk] ? -1 : ijk;
    }

    // Jiang Eq. (111) for triples and Eq. (62) for quadruples. The replacement
    // orbital need not belong to the local occupied domain of the target.
    using FockNeighbors = std::vector<std::vector<std::pair<int, double>>>;
    static FockNeighbors off_diagonal_fock(const einsums::Tensor<double, 2>& F, int nocc, double cutoff) {
        FockNeighbors neighbors(nocc);
        for (int i = 0; i < nocc; ++i) {
            for (int m = 0; m < nocc; ++m) {
                if (m == i) continue;
                const double f = F.data()[m * F.dim(1) + i];
                if (std::abs(f) >= cutoff) neighbors[i].emplace_back(m, f);
            }
        }
        return neighbors;
    }

    // Build once per right-hand solve. The frozen drive has no active-amplitude
    // derivative, so the Lambda equations never need these lists.
    using SpinFockNeighbors = std::array<FockNeighbors, 2>;
    SpinFockNeighbors frozen_fock_neighbors(const std::vector<uint8_t>& weak, double cutoff) const {
        if (!schur_ || std::find(weak.begin(), weak.end(), 1) == weak.end()) return {};
        SpinFockNeighbors neighbors;
        neighbors[0] = off_diagonal_fock(somo_augmented_ ? F_lmo_a_ : F_lmo_, nalpha_ - nfrzc(), cutoff);
        if (somo_augmented_) neighbors[1] = off_diagonal_fock(F_lmo_b_, nbeta_ - nfrzc(), cutoff);
        return neighbors;
    }

    bool has_active_triplets() const {
        return std::find(weak_triplets_.begin(), weak_triplets_.end(), 0) != weak_triplets_.end();
    }
    bool has_active_quadruplets() const {
        return std::find(weak_quadruplets_.begin(), weak_quadruplets_.end(), 0) != weak_quadruplets_.end();
    }

    /// Zero-copy (in RAM) or lock-free .etn disk read of (Q_{ij}|m_{ij} a_{ij}) integrals.
    const einsums::Tensor<double, 3>& QIA_PNO(int ij, einsums::Tensor<double, 3>& scratch) const;
    /// Zero-copy (in RAM) or lock-free .etn disk read of (Q_{ij}|a_{ij} b_{ij}) integrals.
    const einsums::Tensor<double, 3>& QAB_PNO(int ij, einsums::Tensor<double, 3>& scratch) const;

    /// These functions split up pairs that survive the initial dipole screening
    // The "crude" pre-screening step splits up semi-canonical MP2 pairs from the rest,
    // while the non-crude splits up strong/weak pairs (see Riplinger 2016 for more details)
    template<bool crude> void pair_prescreening();
    template<bool crude> std::vector<double> compute_pair_energies();
    bool track_brueckner_ranks_ = false;
    std::vector<BruecknerPairRanks> brueckner_mp2_ranks_, brueckner_cc_ranks_;
    void transport_pair_ranks(std::vector<BruecknerPairRanks>& ranks);
    void add_diagonal_density(int ij, const einsums::Tensor<double, 2>& X,
                              const std::vector<einsums::Tensor<double, 2>>& diagonal,
                              einsums::Tensor<double, 2>& density);
    struct MP2Parent {
        const TensorOrbitalEigenpairs& orbitals;
        LMP2Overlaps links;
        EtnTensorStore store;
        struct Projection {
            bool pending = false;
            std::unique_ptr<einsums::Tensor<double, 2>> overlap;
        };
        std::vector<Projection> projections;
        std::mutex projection_mutex;
        size_t free_words = 0;
        std::vector<einsums::Tensor<double, 2>> amplitudes;
        double cutoff = 0.0, budget = 0.0;
        bool guard = false;
        std::vector<einsums::Tensor<double, 2>> diagonal;
    };
    int select_mp2_pnos(int ij, const einsums::Tensor<double, 2>& X_pao_ij, const einsums::Tensor<double, 1>& e_pao_ij,
                        const einsums::Tensor<double, 2>& K_pao_ij, const einsums::Tensor<double, 2>& T_pao_ij,
                        const einsums::Tensor<double, 2>& Tt_pao_ij, double e_ij_initial, double e_ij_singles_initial,
                        double& singles_loss, MP2Parent* parent);
    template<bool crude> double filter_pairs(const std::vector<double>& e_ijs);

    /// Semicanonical non-Brillouin MP2 singles energy in an orthonormal virtual
    /// subspace (manuscript Eq. 20)
    double compute_mp2_singles_energy(int i, const einsums::Tensor<double, 2>& X_virtual,
                                      const einsums::Tensor<double, 1>& epsilon_virtual) const;

    /// Runs preceeding DLPNO-MP2 computation before DLPNO-CCSD iterations
    std::vector<double> pno_lmp2_iterations(const std::vector<einsums::Tensor<double, 2>>& adjoint_source = {});
    /// Recompute PNOs after DLPNO-MP2 converges
    void recompute_pnos();

    /// compute PNO/PNO overlap matrices for DLPNO-CCSD
    void compute_pno_overlaps();

    // => Computing integrals <= //

    /// Count retained orbital matrices and refresh the sparse Qij and Qia sizes.
    size_t df_memory();
    size_t retained_pair_memory() const;
    /// Estimate the peak storage during integral formation and CCSD iterations.
    void estimate_memory();
    void prepare_ccsd_integrals();
    /// Compute PNO integrals for CC computations
    void compute_pno_integrals();

    // => CCSD intermediates <= //

    struct CCSDTimings;
    struct CCSDGraphs;
    std::vector<std::unique_ptr<CCSDGraphs>> ccsd_graphs_;
    void ensure_worker_graphs();
    CCSDGraphs& worker_graphs();

    // Cache only over an unchanged set of amplitudes (Jiang Eqs. 83c, 84c, 86, 88, 89).
    using PairMatrices = std::vector<einsums::Tensor<double, 2>>;
    struct CCSDContractions {
        std::vector<double> occupied;  ///< Delta F_ij in ordered pair storage
        PairMatrices singles_K;
    };
    PairMatrices singles_times_K() const;
    PairMatrices virtual_fock_products() const;
    void project_pair_products(int ij, const PairMatrices& products, einsums::Tensor<double, 2>& F,
                               const einsums::Tensor<double, 2>* beta = nullptr,
                               einsums::Tensor<double, 2>* R = nullptr) const;

    /// Jiang Equation 82
    std::vector<einsums::Tensor<double, 2>> compute_beta();
    /// Jiang Equation 83
    PairMatrices compute_gamma(const PairMatrices& singles_K);
    /// Jiang Equation 84
    PairMatrices compute_delta(const PairMatrices& singles_K);
    /// Jiang Equation 86
    std::vector<double> occupied_fock_correction();
    einsums::Tensor<double, 2> compute_Fkj_double_tilde(const std::vector<double>& correction) const;

    /// Project singles into each pair domain (Jiang Eq. 70).
    void project_t1();
    /// compute T1-dressed DF integrals (Jiang Eq. 91-92)
    void t1_ints();
    /// compute T1-dressed Fock matrix intermediates (Jiang Eq. 94-101)
    void t1_fock();

    /// computes singles residuals in LCCSD equations, using pre-allocated memory (Jiang Eq. 32)
    void compute_R_ia(std::vector<einsums::Tensor<double, 1>>& R_ia,
                      std::vector<std::vector<einsums::Tensor<double, 1>>>& R_ia_buffer,
                      CCSDContractions* shared = nullptr);
    /// computes doubles residuals in LCCSD equations, using pre-allocated memory (Jiang Eq. 19)
    void compute_R_iajb(std::vector<einsums::Tensor<double, 2>>& R_iajb,
                        std::vector<einsums::Tensor<double, 2>>& Rn_iajb,
                        CCSDTimings* timings = nullptr, const CCSDContractions* shared = nullptr);

    /// iteratively solve local CCSD equations
    void lccsd_iterations();
    /// computes DLPNO-CCSD energy (this function is kept separate from compute_energy function in case Brueckner orbitals are requested)
    virtual double compute_dlpno_ccsd_energy();
    /// Converge amplitudes only through the selected orbital-optimization rank.
    virtual double compute_orbital_reference_energy();
    /// Higher-rank stages must wait for convergence of the selected Brueckner reference.
    void require_converged_brueckner_reference(int stage_rank, const std::string& stage) const;
    // Reference the converged amplitudes at the selected orbital rank, without copying pair blocks.
    using OrbitalRows = std::vector<einsums::Tensor<double, 1>>;
    using OrbitalPairs = std::vector<einsums::Tensor<double, 2>>;
    struct BruecknerAmplitudes {
        const OrbitalRows &alpha, &beta;
        const OrbitalPairs &ab;
        const OrbitalPairs *aa, *bb;
    };
    virtual BruecknerAmplitudes brueckner_amplitudes() const {
        return {T_ia_, T_ia_, T_iajb_, nullptr, nullptr};
    }
    SharedMatrix brueckner_generator(const einsums::Tensor<double, 2>& S_ij,
                                     const einsums::Tensor<double, 2>& S_p_pao, const OrbitalRows& x, bool residual);
    OrbitalRows brueckner_doubles_action(const OrbitalRows& x, const std::vector<std::vector<int>>& pairs) const;
    void brueckner_stability(const std::vector<std::vector<int>>& pairs);
    std::vector<einsums::Tensor<double, 1>> projected_fock(const einsums::Tensor<double, 2>& F);
    double partial_energy(const std::vector<einsums::Tensor<double, 1>>& R1,
                          const std::vector<einsums::Tensor<double, 2>>& R2,
                          const std::vector<einsums::Tensor<double, 1>>& Fia, bool left = false);
    double singles_fock_energy(const std::vector<einsums::Tensor<double, 1>>& singles,
                               const std::vector<einsums::Tensor<double, 1>>& Fia) const;

    // => Optional Lambda-CCSD calculation <= //

    /// Clear Lambda quantities that became stale after an orbital update.
    void reset_lambda_state();
    /// Estimate the incremental memory required by the Lambda equations.
    size_t estimate_lambda_memory(bool include_singles, int nthreads, bool report = true) const;
    /// Compute occupied-occupied and virtual-virtual Lambda density intermediates (Toth Eqs. 53--54).
    void form_goo();
    /// Compute intermediates required by the Lambda equations.
    void compute_lambda_intermediates(bool include_singles);
    void compute_lambda1_intermediates();
    void clear_lambda_intermediates();
    /// Compute the Lambda singles residual (Toth Eq. 58, 67--72).
    void compute_L_ia(std::vector<einsums::Tensor<double, 1>>& L_ia,
                      std::vector<std::vector<einsums::Tensor<double, 1>>>& L_ia_buffer);
    /// Compute the Lambda doubles residual (Toth Eq. 75, 86--91).
    void compute_L_iajb(std::vector<einsums::Tensor<double, 2>>& L_iajb,
                        std::vector<einsums::Tensor<double, 2>>& Ln_iajb, bool include_singles);
    /// Compute the occupied-space Lambda contraction (Toth Eq. 81).
    std::vector<einsums::Tensor<double, 2>> compute_alpha_ijkl();
    /// Compute the density intermediates of the orbital response of Brueckner CCD from the current Lambda2.
    std::vector<einsums::Tensor<double, 2>> compute_brueckner_gamma(std::vector<einsums::Tensor<double, 2>>& V,
                                                                    std::vector<einsums::Tensor<double, 2>>& Z);
    /// Add the Lambda-independent part of the orbital response of Brueckner CCD to delta_imae_tilde_.
    void add_brueckner_delta_imae();
    /// Add the Brueckner CCD orbital response to L_ia when solving via the Schur adjoint path.
    void add_brueckner_schur_L_ia(std::vector<einsums::Tensor<double, 1>>& L_ia);
    /// Solve the Lambda equations for the current converged right-hand CCSD state.
    void schur_cc_adjoint(std::vector<einsums::Tensor<double, 1>>& L_ia,
                          std::vector<einsums::Tensor<double, 2>>& L_iajb,
                          bool run_triples = true,
                          std::vector<einsums::Tensor<double, 1>>* L3_ia_cache = nullptr,
                          std::vector<einsums::Tensor<double, 2>>* L3_iajb_cache = nullptr,
                          Lambda3Intermediates<1>* lambda3_ints = nullptr);
    void solve_mp2_adjoint(const std::vector<einsums::Tensor<double, 2>>& dL_dT);
    virtual void solve_lambda(bool include_singles);
    /// Form local blocks of the unrelaxed correlated one-particle density matrix (Toth Eqs. A2--A5).
    void compute_opdm();
    /// Assemble and publish the spin-summed AO one-particle density for OEProp.
    SharedMatrix compute_ao_opdm();

    /// Optional work performed after a converged CCSD solve. Derived triples methods override this hook.
    virtual void post_ccsd_correction(DLPNOCCSDPhase phase);

    void print_header();
    void print_results();
    void print_integral_sparsity();
    void print_ccsd_thresholds();
    void print_mp2_results(double e_corr, double e_total, bool ro) const;
    void print_ccsd_results(double t1diag) const;

   public:
    DLPNOCCSD(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOCCSD() override;

    double compute_energy_impl() override;
};

class PSI_API RO_DLPNOCCSD : public DLPNOCCSD {
   protected:
    einsums::Tensor<double, 2> tno_pair_density(int ij) override;
    using SpinPairTensorBlocks = std::array<std::array<std::vector<einsums::Tensor<double, 2>>, 2>, 2>;
    using SpinPairEnergies = std::array<std::vector<double>, 3>;

    // T1 amplitudes over A, B
    std::array<std::vector<einsums::Tensor<double, 1>>, 2> T_ia_spin_;
    // T1 amplitudes projected into every pair domain, over A, B
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> T_n_ij_spin_;
    // T2 amplitudes over AA, AB, BB
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> T_iajb_spin_;
    // Ordered-pair left amplitudes in the same spatial blocks as T.
    std::array<std::vector<einsums::Tensor<double, 1>>, 2> lambda_ia_spin_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> lambda_iajb_spin_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> lambda_iajb_large_spin_;
    void solve_lambda(bool include_singles) override;
    // Fixed spin-adapted SROLMP2 amplitudes.  These initialize every RCCSD
    // pair and remain fixed for weak pairs, so that weak pairs can couple to
    // strong-pair RCCSD amplitudes (and are available to a future ROHF (T)).
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> T_iajb_srolmp2_spin_;

    // Physical AA, AB, and BB pair-energy components obtained from the one
    // spin-free SROMP2 amplitude set used to select the common spatial PNOs.
    SpinPairEnergies sromp2_pair_energies_;

    // Spin-resolved T1-transformed DF integrals
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> i_Qk_t1_spin_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> i_Qa_t1_spin_;

    // Bare and T1-transformed spin Fock blocks
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> F_pno_spin_;
    std::array<einsums::Tensor<double, 2>, 2> Fki_tilde_spin_;
    std::array<std::vector<einsums::Tensor<double, 1>>, 2> Fkc_tilde_spin_;
    std::array<std::vector<einsums::Tensor<double, 1>>, 2> Fai_tilde_spin_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> Fab_tilde_spin_;

    /// ROHF/SROMP2 versions of the pair-prescreening pipeline.  These hide
    /// the closed-shell implementations intentionally (the base functions
    /// are non-virtual, and templated functions cannot be virtual).
    template<bool crude> void pair_prescreening();
    template<bool crude> std::vector<double> compute_pair_energies();
    template<bool crude> double filter_pairs(const std::vector<double>& e_ijs);
    std::vector<double> pno_lmp2_iterations();
    void recompute_pnos();

    /// Evaluate semicanonical spin-adapted pair energies in the current PAO
    /// domains without changing the common (closed-shell-form) PNO selector.
    std::vector<double> compute_semicanonical_sromp2_pair_energies(bool print_header);
    /// Recompute physical spin-channel energies from the current common
    /// SROMP2 amplitudes in the PNO basis.
    std::vector<double> update_sromp2_pair_energies();
    /// Cache the spin-adapted amplitudes in the pre-SOMO-augmentation PNO
    /// space for use as fixed weak-pair amplitudes in RCCSD.
    void cache_srolmp2_spin_amplitudes();
    /// Restore fixed weak amplitudes after DIIS, which otherwise has no
    /// knowledge of the strong/weak distinction.
    void restore_srolmp2_weak_amplitudes();
    double partial_energy(const std::array<std::vector<einsums::Tensor<double, 1>>, 2>& R1,
                          const std::array<std::vector<einsums::Tensor<double, 2>>, 3>& R2,
                          const std::array<std::vector<einsums::Tensor<double, 1>>, 2>& Fia, bool left = false);
    std::pair<double, double> ro_correlation_energy(
        const std::array<std::vector<einsums::Tensor<double, 1>>, 2>& Fia_energy_spin);

    /// extend PAO and PNO rank for each pair by nsomo (for open-shell case)... that is, by nalpha - nbeta
    /// see: https://doi.org/10.1063/1.4981521
    void extend_virtual_by_somo();
    /// Get the correct spin-case for doubles amplitudes
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> T_iajb_large_spin_;
    einsums::Tensor<double, 2> T_iajb_spin_helper(const int ij, const SpinCase& sigma1, const SpinCase& sigma2);
    /// A helper function to zero tensor elements by spin case for X_ia-like elements
    void spin_enforcer(std::vector<einsums::Tensor<double, 1>>& X_ia, const SpinCase& sigma);
    /// A helper function to zero tensor elements by spin case for X_iajb-like elements
    void double_spin_enforcer(std::vector<einsums::Tensor<double, 2>>& X_iajb, const DoubleSpinCase& double_sigma,
                              bool reverse_ab = false);
    /// Enforce spin mask on occupied columns of a (Q, k_ij) Tensor<double, 2>.
    void tensor_spin_enforcer_qo(einsums::Tensor<double, 2>& X, int ij, SpinCase sigma) const;
    /// Enforce spin mask on trailing SOMO columns of a (Q, a_ij) Tensor<double, 2>.
    void tensor_spin_enforcer_qv(einsums::Tensor<double, 2>& X, SpinCase sigma) const;
    /// Enforce spin mask on occupied rows/columns of an (o_ij, o_ij) Tensor<double, 2>.
    void tensor_spin_enforcer_oo(einsums::Tensor<double, 2>& X, int ij, SpinCase sigma) const;
    void tensor_spin_enforcer_oo(einsums::Tensor<double, 2>& X, int ij, SpinCase row_sigma, SpinCase col_sigma) const;
    /// Enforce spin mask on trailing SOMO rows and columns of a virtual-virtual Tensor<double, 2>.
    void tensor_spin_enforcer_vv(einsums::Tensor<double, 2>& X, SpinCase sigma) const {
        const int nsomo = (nalpha_ - nfrzc()) - (nbeta_ - nfrzc());
        if (sigma != SpinCase::Alpha || nsomo <= 0) return;
        const size_t nr = X.dim(0);
        const size_t nc = X.dim(1);
        const size_t r_ext = nr - static_cast<size_t>(nsomo);
        const size_t c_ext = nc - static_cast<size_t>(nsomo);
        for (size_t a = r_ext; a < nr; ++a) {
            std::memset(&X(a, 0), 0, nc * sizeof(double));
        }
        for (size_t a = 0; a < r_ext; ++a) {
            std::memset(&X(a, c_ext), 0, static_cast<size_t>(nsomo) * sizeof(double));
        }
    }
    /// Spin-masked PNO overlap S(ij, kl) in native Einsums Tensor<double, 2>.
    einsums::Tensor<double, 2> spin_pno_overlap(int ij, int kl, SpinCase sigma);
    /// Project alpha and beta singles amplitudes into every pair domain
    void form_projected_singles();
    /// Form spin-resolved T1-transformed DF integrals
    void t1_ints_spin();
    /// Form spin-resolved T1-transformed Fock intermediates
    void t1_fock_spin(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                      std::array<einsums::Tensor<double, 2>, 2>* Fki_lambda = nullptr,
                      std::array<std::vector<einsums::Tensor<double, 2>>, 2>* Fkc_lambda = nullptr);
    /// computes singles residuals in RO LCCSD equations
    void compute_R_ia(std::array<std::vector<einsums::Tensor<double, 1>>, 2>& R_ia,
                      std::array<std::vector<std::vector<einsums::Tensor<double, 1>>>, 2>& R_ia_buffer);
    /// computes doubles residuals in RO LCCSD equations
    void compute_R_iajb(std::array<std::vector<einsums::Tensor<double, 2>>, 3>& R_iajb,
                        std::array<std::vector<einsums::Tensor<double, 2>>, 3>& Rn_iajb,
                        CCSDTimings* timings = nullptr);

    /// Jiang and Toth Eq. 13 (analogous to Jiang 2024 Eq. 82)
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> compute_beta();
    /// Jiang and Toth Eq. 14 (analogous to Jiang 2024 Eq. 83)
    SpinPairTensorBlocks compute_gamma();
    /// Jiang and Toth Eqs. 15 and 16 (unbarred and barred delta; analogous to Jiang 2024 Eq. 84)
    std::array<SpinPairTensorBlocks, 2> compute_delta();
    /// Jiang and Toth Eq. 18 (analogous to Jiang 2024 Eq. 86)
    std::array<einsums::Tensor<double, 2>, 2> compute_Fki_double_tilde();

    /// Print the ROHF/SROMP2 method header and orbital-space dimensions.
    void print_header();
    double ro_t1_diagnostic() const;
    /// Print spin-resolved diagnostics and final ROHF-DLPNO-CCSD energies.
    void print_results();

    /// iteratively solves local CCSD equations for restricted open-shell case
    void lccsd_iterations();
    /// computes DLPNO-CCSD energy for restricted open-shell case (decoupled from compute_energy in case Brueckner orbitals are requested)
    double compute_dlpno_ccsd_energy() override;
    BruecknerAmplitudes brueckner_amplitudes() const override {
        return {T_ia_spin_[0], T_ia_spin_[1], T_iajb_spin_[1], &T_iajb_spin_[0], &T_iajb_spin_[2]};
    }

    public:
     RO_DLPNOCCSD(SharedWavefunction ref_wfn, Options& options);
     ~RO_DLPNOCCSD() override;

};

// Equations refer to Jiang et al. (JCP 161, 082502, 2024; DOI: 10.1063/5.0219963)
// Right-hand triples equations refer to Jiang et al. (JCP 161, 082502, 2024;
// DOI: 10.1063/5.0219963); asymmetric triples refer to Toth et al. (JCTC 22,
// 7667-7681, 2026; DOI: 10.1021/acs.jctc.6c00758).

class PSI_API DLPNOCCSD_T : public DLPNOCCSD {
   protected:
    // Sparsity information, NOTE: only unique triplets i <= j <= k are used
    SparseMap lmotriplet_to_ribfs_; ///< which ribfs are on an LMO triplet (i, j, k)
    SparseMap lmotriplet_to_lmos_; ///< which LMOs l form a significant pair with (i, j, or k)
    SparseMap lmotriplet_to_paos_; ///< which PAOs span the virtual space of a triplet of LMOs?
    std::unordered_map<size_t, int> i_j_k_to_ijk_; ///< LMO indices (i, j, k) to significant LMO triplet index (ijk), -1 if not found
    std::vector<std::tuple<int, int, int>> ijk_to_i_j_k_; ///< LMO triplet index (ijk) to LMO index tuple (i, j, k)

    /// triplet natural orbitals (TNOs)
    std::vector<einsums::Tensor<double, 3>> W_iajbkc_; ///< W3 intermediate for each lmo triplet (Jiang Eq. 109)
    /// V3 intermediate for each LMO triplet (Jiang Eq. 110), spin summed per Jiang Eq. 53.
    std::vector<einsums::Tensor<double, 1>> V_iajbkc_;
    /// Spin-summed left triples moment used by the asymmetric correction of Toth et al., in the same coordinates as V3.
    std::vector<einsums::Tensor<double, 1>> L_iajbkc_;
    std::vector<einsums::Tensor<double, 3>> T_iajbkc_; ///< Triples amplitude for each lmo triplet
    std::vector<einsums::Tensor<double, 2>> X_tno_; ///< global PAO -> canonical TNO transforms
    std::vector<einsums::Tensor<double, 1>> e_tno_; ///< TNO orbital energies
    std::vector<int> n_tno_; ///< number of tnos per triplet domain
    std::vector<double> e_ijk_; ///< energy of active triplet ijk for ranking and convergence
    std::vector<double> tno_cutoff_; ///< absolute TNO cutoff for each energy-ranked triplet in iterative (T)
    std::vector<double> e_ijk_right_; ///< ordinary (T) energies for asymmetric screening

    /// Write intermediates (W and V) to disk?
    bool write_intermediates_ = false;
    /// Write amplitudes to disk?
    bool write_amplitudes_ = false;

    /// final energies
    double de_lccsd_t_screened_ = 0.0; ///< ordinary (T) energy contribution from screened triplets
    double de_lccsd_t_l_screened_ = 0.0; ///< asymmetric (T)_L energy contribution from screened triplets
    double e_lccsd_t_ = 0.0; ///< local (T) correlation energy
    double E_T_ = 0.0; ///< raw iterative (T) energy at weaker triples cutoffs

    double e_lccsd_t_l_ = 0.0; ///< local (T)_Lambda correlation energy
    double E_T_L_ = 0.0; ///< raw iterative (T)_Lambda energy at weaker triples cutoffs
    double de_tno_ = 0.0; ///< semicanonical TNO truncation correction
    double de_tno_l_ = 0.0; ///< asymmetric TNO truncation correction

    /// Create sparsity maps for triples
    void triples_sparsity();
    /// Create TNOs (Triplet Natural Orbitals) for DLPNO-(T)
    void tno_transform(double tno_tolerance, bool use_tuple_cutoffs = false,
                       TensorOrbitalEigenpairs* tno_cache = nullptr);
    /// Sort triplets to split between "strong" and "weak" triplets (for (T) iterations)
    void sort_triplets(double e_total);

    /// Save/load rank-three triples tensors through PSIO.
    void save_triples_tensor(const einsums::Tensor<double, 3>& tensor, const std::string& label, int ijk);
    einsums::Tensor<double, 3> load_triples_tensor(const std::string& label, int ijk, int n);
    /// Contract both moments against the same right amplitudes for (T) (Jiang Eq. 53) and (T)_L.
    std::pair<double, double> compute_t_iteration_energy();

    /// Form right and left triples moments and their semicanonical (T0)/(T0)_L energies.
    std::pair<double, double> compute_lccsd_t0(bool save_memory = false, bool correct_tno = false,
                                               const std::vector<uint8_t>& reuse = {});
    /// A function to estimate (T) memory costs
    void estimate_triples_memory();
    void compute_triplet_residual(int ijk, const einsums::Tensor<double, 3>& T_ijk,
                                  einsums::Tensor<double, 3>& R_ijk, const std::vector<int>& neighbors, double F_CUT);
    /// L_CCSD(T) iterations (Jiang Eq. 111-112)
    std::pair<double, double> lccsd_t_iterations();

    void print_header(DLPNOCCSDPhase phase);

    void print_results(DLPNOCCSDPhase phase);

    /// Evaluate triples for a single-point solve, an inner CCSDT/Q solve, or converged BCCD orbitals.
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    /// Compute the requested symmetric and, optionally, asymmetric triples corrections.
    void compute_triples_correction(DLPNOCCSDPhase phase);
    void write_natural_orbitals(DLPNOOrbitalWriter& writer) const override;

   public:
    DLPNOCCSD_T(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOCCSD_T() override;

};

class PSI_API RO_DLPNOCCSD_T : public RO_DLPNOCCSD {
   protected:
    // Common sparsity information for all four triples spin cases.  Unlike the
    // closed-shell implementation, the occupied triples retain their oriented
    // ordering because mixed-spin amplitudes are not fully permutation symmetric.
    SparseMap lmotriplet_to_ribfs_ro_;
    SparseMap lmotriplet_to_lmos_ro_;
    SparseMap lmotriplet_to_paos_ro_;
    std::vector<std::tuple<int, int, int>> ijk_to_i_j_k_ro_;
    std::array<std::unordered_map<size_t, int>, 4> i_j_k_to_ijk_spin_;
    std::array<std::vector<bool>, 4> active_ijk_spin_;

    // Triples intermediates and amplitudes over AAA, AAB, BBA, and BBB.
    std::array<std::vector<einsums::Tensor<double, 1>>, 4> W_iajbkc_spin_;
    std::array<std::vector<einsums::Tensor<double, 1>>, 4> V_iajbkc_spin_, L_iajbkc_spin_;
    // Stored lengths of W, V and L. A failed exchange check retains the full cube.
    std::array<std::vector<std::array<size_t, 3>>, 4> moment_words_;
    std::vector<double> e_ijk_lambda_;
    double de_screened_lambda_ = 0.0, de_tno_lambda_ = 0.0;
    std::array<std::vector<einsums::Tensor<double, 3>>, 4> T_iajbkc_spin_;

    // A common spatial TNO basis is used for all spin cases; only its Fock
    // representation and orbital energies are spin resolved.
    std::vector<einsums::Tensor<double, 2>> X_tno_ro_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> F_tno_spin_;
    std::vector<int> n_tno_ro_;

    // Per-spin and spin-summed triplet energies used in screening/iterations.
    std::array<std::vector<double>, 4> e_ijk_spin_;
    std::vector<double> e_ijk_ro_;
    std::vector<double> tno_cutoff_ro_;

    bool write_intermediates_ro_ = false;
    bool write_amplitudes_ro_ = false;

    std::array<double, 4> de_lccsd_t_screened_spin_ro_{};
    double de_lccsd_t_screened_ro_ = 0.0;
    double de_tno_ro_ = 0.0;
    double e_lccsd_t_ro_ = 0.0;
    double E_T_ro_ = 0.0;

    einsums::Tensor<double, 2> project_T2(int ijk, int p, int q, SpinCase spin_p, SpinCase spin_q,
                                          std::unordered_map<size_t, einsums::Tensor<double, 2>>& T2_tno,
                                          bool left = false);
    void ro_triples_sparsity();
    void ro_sort_triplets(double E_T0);
    void ro_tno_transform(double tno_tolerance, TensorOrbitalEigenpairs* tno_cache = nullptr);
    void ro_estimate_memory();
    size_t ro_triples_fixed_memory() const;
    size_t ro_triples_init_workspace(bool correct_tno = false) const;
    std::string ro_t_amplitude_name(TripleSpinCase spin, int index) const;
    void save_ro_triples_tensor(const einsums::Tensor<double, 3>& tensor, const std::string& name);
    einsums::Tensor<double, 3> load_ro_triples_tensor(const std::string& name, int n);

    double compute_ro_lccsd_t0(bool save_memory = false, std::array<double, 4>* de_tno_spin = nullptr,
                               size_t tno_cache_words = 0, const std::vector<uint8_t>& reuse = {});
    double compute_ro_t_iteration_energy();
    struct RoTripletFockActionGraph;
    using TripletFockGraphs = std::array<std::unique_ptr<RoTripletFockActionGraph>, 4>;
    void compute_ro_triplet_residual(int ijk, TripleSpinCase spin, const einsums::Tensor<double, 3>& T_ijk,
                                     einsums::Tensor<double, 3>& R_ijk, const SpinFockNeighbors& fock_neighbors,
                                     TripletFockGraphs& fock_tpls);
    double ro_lccsd_t_iterations();

    void triples_spin_enforcer(einsums::Tensor<double, 3>& X, TripleSpinCase spin, int i, int j, int k);

    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    void swap_ro_pair_space();
    double compute_ro_triples_correction();
    void write_natural_orbitals(DLPNOOrbitalWriter& writer) const override;
    void ro_print_header();
    void ro_print_results();

   public:
    RO_DLPNOCCSD_T(SharedWavefunction ref_wfn, Options& options);
    ~RO_DLPNOCCSD_T() override;

};

// Densities of the T1-dressed intermediates for one spatial triplet.
// RHF has one spin-summed block. ROHF uses two blocks in the common TNO basis.
// Right amplitudes and integrals are views of the existing CCSDT intermediates.
struct TriplesAdjoint {
    using Vector = einsums::Tensor<double, 1>;
    using Matrix = einsums::Tensor<double, 2>;
    using Cube = einsums::Tensor<double, 3>;
    using Quartet = einsums::Tensor<double, 4>;
    int s, nspin, o, v, naux;
    std::array<int, 3> pos;
    const Cube &Qov, &Qvv;
    const Matrix& Fld;
    std::array<const Matrix*, 3> Qio, Qc;
    std::array<const Quartet*, 2> T, K;
    std::array<Quartet, 2> dT;
    Matrix dFld, dFad;
    std::array<Vector, 3> dFli;
    std::array<Matrix, 3> dQio, dQiv, dQc;
    Cube dQvv;

    TriplesAdjoint(int spin, int spins, const std::array<int, 3>& positions, const Cube& Q_ov, const Cube& Q_vv,
                    const Matrix& F_ld, std::array<const Matrix*, 3> Q_io, std::array<const Matrix*, 3> Q_c,
                    std::array<const Quartet*, 2> T_lm, std::array<const Quartet*, 2> K_ldme);
    void reverse_dressed_virtual(std::vector<TriplesAdjoint>& spins);
    void rho_particle(int k, Cube& D, TriplesAdjoint& t);
    using HoleSources = std::array<std::array<const Matrix*, 3>, 3>;
    void rho_exchange(const std::array<const Cube*, 3>& D, const HoleSources& holes, TriplesAdjoint& t);
    void rho_hole(int j, int k, const Matrix& D, TriplesAdjoint& t);
    void ladder(int j, int k, const Matrix& D, TriplesAdjoint& t);
    void ladder(const Quartet& D, TriplesAdjoint& t);
    void direct_ring(int i, const Cube& direct, TriplesAdjoint& t);
    void exchange_ring(int i, const Cube& exchange, TriplesAdjoint& t);
    void singles(const Matrix& Tn, const Cube& Qvv_bare, const std::array<const Matrix*, 3>& Qio_bare,
                 Matrix& dTn, Vector& dGamma);
};

// Equations for DLPNOCCSDT refer to Jiang et al. (JCTC 21, 2386, 2025;
// DOI: 10.1021/acs.jctc.4c01716) and its Supporting Information unless noted otherwise.
class DLPNOCCSDT : public DLPNOCCSD_T {
   protected:
    double compute_orbital_reference_energy() override;
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_full_triples_energy();
    friend class DLPNOCCSD;
    void project_triples_amplitudes(bool project_t3 = true);
    void initialize_lambda3(std::vector<einsums::Tensor<double, 1>*>& amplitudes,
                            std::vector<const einsums::Tensor<double, 1>*>& residuals);
    double update_lambda3(double step, std::vector<einsums::Tensor<double, 1>>* increment = nullptr);
    std::vector<einsums::Tensor<double, 3>> Z_iajbkc_;  ///< Temporary scatter target for the adjoint
    std::vector<einsums::Tensor<double, 1>> lambda_iajbkc_, Z3_packed_;
    std::vector<einsums::Tensor<double, 1>> Z_ia_;
    std::vector<einsums::Tensor<double, 2>> Z_iajb_;
    std::vector<einsums::Tensor<double, 2>> dT_n_ijk_;
    // Fixed right-hand diagonal-PNO contribution to rho_k(d,b,c), cached once for Lambda iterations.
    std::vector<einsums::Tensor<double, 3>> rho_dbck_cont_lambda_;

    // DF integrals in the domain of triplet ijk
    std::vector<einsums::Tensor<double, 2>> q_io_;
    std::vector<einsums::Tensor<double, 2>> q_jo_;
    std::vector<einsums::Tensor<double, 2>> q_ko_;

    std::vector<einsums::Tensor<double, 2>> q_iv_;
    std::vector<einsums::Tensor<double, 2>> q_jv_;
    std::vector<einsums::Tensor<double, 2>> q_kv_;

    std::vector<einsums::Tensor<double, 3>> q_ov_;
    std::vector<einsums::Tensor<double, 3>> q_vv_;

    // Write expensive integrals (q_{ijk}| m_{ijk} a_{ijk}) and (q_{ijk} | a_{ijk} b_{ijk}) to disk?
    bool disk_ints_;
    // Einsums 2.0 .etn binary store for lock-free parallel disk-backed TNO DF integrals.
    EtnTensorStore tno_ints_etn_;
    // Spill Lambda-CCSDT DIIS history to disk only when in-core DIIS exceeds the memory budget.
    bool lambda_disk_diis_ = false;
    // Damping ratio (how much of the original triples amplitude to keep)
    double damping_ratio_;

    // Singles Amplitudes
    std::vector<einsums::Tensor<double, 2>> T_n_ijk_;
    // Contravariant (spin-summed) triples amplitudes; manuscript Eq. (79)
    std::vector<einsums::Tensor<double, 3>> U_iajbkc_;

    /// Cached (ia|jb), (ia|kb), and (ja|kb) TNO-domain exchange matrices.
    /// They are invariant during the CCSDT iterations and are shared by the
    /// separate T3 -> R1 and T3 -> R2 contraction passes.
    std::vector<std::array<einsums::Tensor<double, 2>, 3>> K_ovov_tno_cache_;

    // List of triples sorted by number of TNOs
    std::vector<int> sorted_triplets_;
    // Number of threads
    int nthread_;
    // Energy expression
    double e_lccsdt_;

    size_t lambda_peak_words_ = 0;  ///< Before optional stationary intermediates
    /// Persistent in-core state at the end of the CCSDT stage, in doubles.
    /// The CCSDT(Q) estimator uses this when CCSDTQ must retain all lower-rank data.
    size_t ccsdt_resident_memory_doubles_ = 0;
    // Frozen TNO-to-XOSV overlaps per occupied orbital, keyed by active triplet.
    std::vector<std::unordered_map<int, einsums::Tensor<double, 2>>> S_tno_xosv_;
    using HoleBlocks = std::array<einsums::Tensor<double, 2>, 6>;
    void source_rho_blocks(std::vector<einsums::Tensor<double, 3>>& particle, std::vector<HoleBlocks>& hole,
                           std::vector<HoleBlocks>& d_hole, std::vector<einsums::Tensor<double, 3>>* adjoint);
    void project_source_hole(int t, int m, int j, int k, const std::vector<int>& target,
                             const einsums::Tensor<double, 2>& S, einsums::Tensor<double, 2>& block,
                             std::vector<HoleBlocks>& rows_by_source, bool reverse);
    void build_xosv();
    /// Largest temporary lower-rank residual workspace required by a CCSDT iteration, in doubles.
    /// The CCSDTQ estimator combines this with its T4-dependent residual workspaces.
    size_t ccsdt_iteration_workspace_doubles_ = 0;

    /// Load disk-backed (Q_{ijk}|m_{ijk} a_{ijk}) integrals into q_ov_[ijk].
    void load_qia_tno(int ijk);
    /// Load disk-backed (Q_{ijk}|a_{ijk} b_{ijk}) integrals into q_vv_[ijk].
    void load_qab_tno(int ijk);

    /// Apply the direct or conjugate triples permutation operators, manuscript Eqs. (81)-(86) or (91)-(96)
    einsums::Tensor<double, 3> triples_permuter_einsums(const einsums::Tensor<double, 3> &X, int i, int j, int k, bool reverse=false);
    /// Spin-sum a triples orbital tensor following Matthews and Stanton, JCP 142, 064108 (2015)
    einsums::Tensor<double, 3> triples_spin_summation(const einsums::Tensor<double, 3> &X);
    /// Recover an equivalent orbital triples tensor using Matthews and Stanton Eq. (27)
    einsums::Tensor<double, 3> triples_spin_desummation(const einsums::Tensor<double, 3> &X);

    /// Factorized cross-domain contribution implied by rho_k(d,b,c), manuscript Eq. (101) and SI Algorithm S3
    void rho_dbck_contribution(std::vector<einsums::Tensor<double, 3>>& rho_dbck_cont,
                               std::vector<einsums::Tensor<double, 3>>* Z_iajbkc);
    /// Add triples to the singles residual: canonical Eq. (32), DLPNO Eq. (80), Algorithm 1
    void compute_R_ia_triples(std::vector<einsums::Tensor<double, 1>>& R_ia,
                              std::vector<std::vector<einsums::Tensor<double, 1>>>& R_ia_buffer);
    /// Add triples to the doubles residual: canonical Eqs. (33)-(34), DLPNO Eqs. (87)-(90), Algorithm 2
    void compute_R_iajb_triples(std::vector<einsums::Tensor<double, 2>>& R_iajb,
                                std::vector<einsums::Tensor<double, 2>>& Rn_iajb,
                                std::vector<std::vector<einsums::Tensor<double, 2>>>& R_iajb_buffer, bool source_only = false);
    /// Form the triples residual: canonical Eqs. (37)-(50), DLPNO Eqs. (99)-(110), Algorithms 3-4
    void compute_R_iajbkc(std::vector<einsums::Tensor<double, 3>>& R_iajbkc,
                          const SpinFockNeighbors& weak_fock,
                          const std::vector<einsums::Tensor<double, 1>>* lambda_iajbkc = nullptr,
                          Lambda3Intermediates<1>* lambda3_ints = nullptr);
    /// d(lambda_1 R_1 + lambda_2 R_2 + lambda_3 R_3)/dT_3 in stored residual coordinates.
    /// Also add d(lambda_2 Delta R_2 + lambda_3 R_3)/d(T_1,T_2) to the lower-rank residuals.
    /// Inputs are dual coefficients (include multiplicities), Z is a separate, preallocated output.
    /// Requires the same T1, T2 and integral caches as a full triples macroiteration.
    /// Keep frozen pair duals zero. Use the T1-transformed Lagrangian of Toth et al.
    /// (2026, DOI 10.1021/acs.jctc.6c00758), extended here to CCSDT.
    void compute_lambda3(const std::vector<einsums::Tensor<double, 1>>& lambda_ia,
                         const std::vector<einsums::Tensor<double, 2>>& lambda_iajb,
                         const std::vector<einsums::Tensor<double, 1>>& lambda_iajbkc,
                         std::vector<einsums::Tensor<double, 3>>& Z_iajbkc, Lambda3Intermediates<1>* lambda3_ints);
    /// Forward T3 -> R2, or the adjoint of T3 -> (R1,R2) when Z_iajbkc is supplied.
    void contract_triples_doubles(std::vector<std::vector<einsums::Tensor<double, 2>>>* R_iajb_buffer,
                                  const std::vector<einsums::Tensor<double, 1>>& lambda_ia,
                                  const std::vector<einsums::Tensor<double, 2>>& lambda_iajb,
                                  std::vector<einsums::Tensor<double, 3>>* Z_iajbkc);

    void print_header();
    void estimate_ccsdt_memory() override;
    void compute_integrals();
    void lccsdt_iterations();
    void print_results();

   public:
    DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOCCSDT() override;


    /// Adjoint of the three-index basis change and occupied permutation, Eqs. (91)-(96).
    static void accumulate_lambda3(std::optional<Lambda3Projection>& projection, einsums::Tensor<double, 3>& Z,
                                   const einsums::Tensor<double, 3>& density,
                                   const einsums::Tensor<double, 2>& overlap, int i, int j, int k, double scale = 1.0,
                                   bool mixed_spin = false);
    /// Thread-safe striped-lock accumulation of a local TNO cube into Z.
    static void accumulate_lambda3_local(einsums::Tensor<double, 3>& Z, const einsums::Tensor<double, 3>& contribution,
                                         double scale = 1.0);
    /// Shared Einsums 2.0 3D virtual-space transformation utilities reused by RO_DLPNOCCSDT.
    using DLPNOCCSD::triples_perm_order;
    static einsums::Tensor<double, 3> transform_3d_tno_permuted(const einsums::Tensor<double, 3> &A,
                                                                const einsums::Tensor<double, 2> &X,
                                                                int dim_old, int dim_new,
                                                                int i, int j, int k) {
        return matmul_3d_permuted(A, X, dim_old, dim_new, i, j, k);
    }
};

// Spin-integrated open-shell ROHF DLPNO-CCSDT using the same T1-dressed
// factorization as closed-shell DLPNOCCSDT (Jiang et al., JCTC 21, 2386, 2025)
// over SOMO-augmented common spatial PNO/TNO bases, supporting general
// non-Brillouin references (ROHF DLPNO-BCCDT through ROHF DLPNO-BCCDTQ).
class PSI_API RO_DLPNOCCSDT : public RO_DLPNOCCSD_T {
   protected:
    double compute_orbital_reference_energy() override;
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_ro_full_triples_energy();
    void antisymmetrize_ro_t3(einsums::Tensor<double, 3>& X, TripleSpinCase spin) const;
    void antisymmetrize_same_spin_doubles(std::vector<einsums::Tensor<double, 2>>& X_iajb) const;
    friend class RO_DLPNOCCSD;
    void project_triples_amplitudes();
    void initialize_lambda3(std::vector<einsums::Tensor<double, 1>*>& amplitudes,
                            std::vector<const einsums::Tensor<double, 1>*>& residuals);
    double update_lambda3(double step, std::array<std::vector<einsums::Tensor<double, 1>>, 4>* increment = nullptr);
    std::array<std::vector<einsums::Tensor<double, 3>>, 4> Z_iajbkc_;  ///< Temporary scatter target for the adjoint
    std::array<std::vector<einsums::Tensor<double, 1>>, 4> lambda_iajbkc_, Z3_packed_;
    std::array<std::vector<einsums::Tensor<double, 1>>, 2> Z_ia_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 3> Z_iajb_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> dT_n_ijk_;


    // Shared spin-independent spatial DF integrals in the common RO TNO domain of triplet ijk
    std::vector<einsums::Tensor<double, 2>> q_io_ro_;
    std::vector<einsums::Tensor<double, 2>> q_jo_ro_;
    std::vector<einsums::Tensor<double, 2>> q_ko_ro_;

    std::vector<einsums::Tensor<double, 2>> q_iv_ro_;
    std::vector<einsums::Tensor<double, 2>> q_jv_ro_;
    std::vector<einsums::Tensor<double, 2>> q_kv_ro_;

    std::vector<einsums::Tensor<double, 3>> q_ov_ro_;
    std::vector<einsums::Tensor<double, 3>> q_vv_ro_;

    // Cached spatial (ia|jb), (ia|kb), and (ja|kb) TNO exchange matrices reused by T3 -> R1 and T3 -> R2
    std::vector<std::array<einsums::Tensor<double, 2>, 3>> K_ovov_tno_cache_ro_;

    // Spin-resolved projected singles amplitudes T_n_ijk[sigma][ijk](l_ijk, a_ijk)
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> T_n_ijk_spin_;
    std::array<std::vector<einsums::Tensor<double, 1>>, 4> T3_packed_, R3_packed_;
    einsums::Tensor<double, 3> ro_triples_block(int ts, int ijk, bool left = false) const;

    // Write large (Q_{ijk}|m_{ijk} a_{ijk}) and (Q_{ijk}|a_{ijk} b_{ijk}) TNO integrals to disk?
    bool disk_ints_ro_ = false;
    // Einsums 2.0 .etn binary store for lock-free parallel disk-backed RO TNO DF integrals.
    EtnTensorStore tno_ints_etn_ro_;
    // Spill RO-Lambda-CCSDT DIIS history to disk only when in-core DIIS exceeds the memory budget.
    bool lambda_disk_diis_ro_ = false;
    size_t lambda_peak_words_ro_ = 0;  ///< Before optional RO singles-adjoint intermediates
    // Damping ratio applied when a residual RMS increases during microiterations
    double damping_ratio_ro_ = 0.0;
    // Triplet indices sorted in descending order of TNO count for OpenMP load balance
    std::vector<int> sorted_triplets_ro_;
    int nthread_ro_ = 1;
    // Raw iterative strong-pair RO-LCCSDT correlation energy in the T_CUT_TNO_FULL space
    double e_lccsdt_ro_ = 0.0;

    // Persistent resident memory and peak workspace estimates (in doubles) for coupled RO-DLPNO-CCSDTQ iterations
    size_t ro_ccsdt_resident_memory_doubles_ = 0;
    size_t ro_ccsdt_iteration_workspace_doubles_ = 0;
    size_t ro_ccsdt_residual_workspace_doubles_ = 0;

    /// Load disk-backed (Q_{ijk}|m_{ijk} a_{ijk}) integrals into q_ov_ro_[ijk].
    void load_qia_tno_ro(int ijk);
    /// Load disk-backed (Q_{ijk}|a_{ijk} b_{ijk}) integrals into q_vv_ro_[ijk].
    void load_qab_tno_ro(int ijk);

    /// Transform a stored neighbor T3 cube into target TNO space and permute to (p, q, r) order.
    einsums::Tensor<double, 3> transform_ro_t3_neighbor(TripleSpinCase spin, int lmn,
                                                        const einsums::Tensor<double, 2>& S_target_lmn,
                                                        int dim_target, int p, int q, int r, bool left = false) const;

    /// Factorized cross-domain T3 contribution to rho_dbck[s1][s2][k](d, b, c) in diagonal PNO space.
    using ROTriplesDensity = std::array<std::array<std::vector<einsums::Tensor<double, 3>>, 2>, 2>;
    // Fixed right-hand diagonal-PNO contribution to rho_dbck[s1][s2][k], cached once for Lambda iterations.
    ROTriplesDensity rho_dbck_cont_lambda_ro_;
    void ro_ccsdt_rho_dbck_contribution(ROTriplesDensity& rho_cont,
                                        std::array<std::vector<einsums::Tensor<double, 3>>, 4>* Z_iajbkc);
    /// Add spin-integrated T3 contributions to the alpha/beta singles residuals R_ia[0..1].
    void ro_ccsdt_compute_R_ia(std::array<std::vector<einsums::Tensor<double, 1>>, 2>& R_ia,
                               std::array<std::vector<std::vector<einsums::Tensor<double, 1>>>, 2>& R_ia_buffer);
    /// Add spin-integrated T3 contributions to the AA/AB/BB doubles residuals R_iajb[0..2].
    void ro_ccsdt_compute_R_iajb(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                 std::array<std::vector<einsums::Tensor<double, 2>>, 3>& R_iajb,
                                 std::array<std::vector<einsums::Tensor<double, 2>>, 3>& Rn_iajb,
                                 std::array<std::vector<std::vector<einsums::Tensor<double, 2>>>, 3>& R_iajb_buffer, bool source_only = false);
    /// Form spin-integrated T3 residuals R_iajbkc[AAA/AAB/BBA/BBB] for all active triplets.
    void ro_ccsdt_compute_R_iajbkc(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                   std::array<std::vector<einsums::Tensor<double, 3>>, 4>& R_iajbkc,
                                   const SpinFockNeighbors& weak_fock,
                                   const std::array<std::vector<einsums::Tensor<double, 1>>, 4>* lambda_iajbkc = nullptr,
                                   Lambda3Intermediates<2>* lambda3_ints = nullptr);
    /// d(lambda_1 R_1 + lambda_2 R_2 + lambda_3 R_3)/dT_3 in stored residual coordinates.
    /// Also add d(lambda_2 Delta R_2 + lambda_3 R_3)/d(T_1,T_2) to the lower-rank residuals.
    /// Inputs are dual coefficients (include multiplicities), Z is a separate, preallocated output.
    /// Requires the same T1, T2 and integral caches as a full triples macroiteration.
    /// Keep frozen pair duals zero. Use the T1-transformed Lagrangian of Toth et al.
    /// (2026, DOI 10.1021/acs.jctc.6c00758), extended here to CCSDT.
    /// Ordered AA/BB pairs carry 1/4, AB carries 1. Unique AAA/BBB and AAB/BBA
    /// occupied triplets carry 1/6 and 1/2, respectively, for full virtual cubes.
    void compute_lambda3(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                         const std::array<std::vector<einsums::Tensor<double, 1>>, 2>& lambda_ia,
                         const std::array<std::vector<einsums::Tensor<double, 2>>, 3>& lambda_iajb,
                         const std::array<std::vector<einsums::Tensor<double, 1>>, 4>& lambda_iajbkc,
                         std::array<std::vector<einsums::Tensor<double, 3>>, 4>& Z_iajbkc, Lambda3Intermediates<2>* lambda3_ints);
    /// Forward T3 -> R2, or the adjoint of T3 -> (R1,R2) when Z_iajbkc is supplied.
    void contract_triples_doubles(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                  std::array<std::vector<std::vector<einsums::Tensor<double, 2>>>, 3>* R_iajb_buffer,
                                  const std::array<std::vector<einsums::Tensor<double, 1>>, 2>& lambda_ia,
                                  const std::array<std::vector<einsums::Tensor<double, 2>>, 3>& lambda_iajb,
                                  std::array<std::vector<einsums::Tensor<double, 3>>, 4>* Z_iajbkc);

    void ro_ccsdt_print_header();
    void estimate_ccsdt_memory() override;
    void ro_ccsdt_compute_integrals();
    void ro_lccsdt_iterations();
    void ro_ccsdt_print_results();

   public:
    RO_DLPNOCCSDT(SharedWavefunction ref_wfn, Options& options);
    ~RO_DLPNOCCSDT() override;

};

/// Five spin cases of spin-integrated open-shell quadruples amplitudes T4(i,j,k,l; a,b,c,d).
/// Storage conventions:
///   AAAA / BBBB : i < j < k < l, antisymmetric in (a,b,c,d)
///   AAAB / BBBA : i < j < k (spin sigma), l (spin bar{sigma}), antisymmetric in (a,b,c)
///   AABB        : i < j (alpha), k < l (beta), antisymmetric in (a,b) and in (c,d)
enum class QuadrupleSpinCase : int { AAAA = 0, AAAB = 1, AABB = 2, BBBA = 3, BBBB = 4 };

// Spin-integrated open-shell ROHF DLPNO-CCSDT(Q) and ROHF DLPNO-BCCDT(Q).
// Shares ONE SOMO-augmented QNO domain per spatial quadruplet (p <= q <= r <= s) across all
// five spin cases, mirroring closed-shell DLPNOCCSDT_Q (Jiang, Schaefer, and Turney,
// J. Chem. Phys. 162, 144102, 2025; DOI: 10.1063/5.0257672) and RO_DLPNOCCSD_T / RO_DLPNOCCSDT.
class PSI_API RO_DLPNOCCSDT_Q : public RO_DLPNOCCSDT {
   protected:
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_ro_quadruples_correction_energy();
    void write_natural_orbitals(DLPNOOrbitalWriter& writer) const override;

    struct ROSpinQuadruplet {
        QuadrupleSpinCase spin;
        int domain;                  ///< Shared spatial quadruplet domain index q_dom
        std::array<int, 4> occ;      ///< Canonical occupied LMO indices (i, j, k, l)
        std::array<int, 4> dom_pos;  ///< Positions in ijkl_to_i_j_k_l_ro_[domain] matching occ[0..3]
    };

    /// Reusable Algorithm 1 spatial DF and projected-T2 energy bundle, stored ONCE per spatial domain.
    struct ROQuadrupletEnergyIntermediates {
        /// Spatial (p_a c | d e) = (i'a|be) for the four domain occupied positions p_0..p_3.
        std::array<einsums::Tensor<double, 3>, 4> K_iabe;
        /// Spatial (p_a c | p_b m) = (i'a|j'm) for all 16 ordered pairs (p_a, p_b).
        std::array<einsums::Tensor<double, 2>, 16> K_iajm;
        /// Spatial (p_a c | p_b d) = (i'a|j'b) for the 10 upper-triangular positional pairs.
        std::array<einsums::Tensor<double, 2>, 10> K_iajb;
        /// Spin-resolved projected T2[s1][s2][a*4+b](c,d) in the shared domain QNO basis.
        /// Indexed by ds = 0 (AA), 1 (AB), 2 (BB) and ordered domain pair a*4 + b.
        std::array<std::array<einsums::Tensor<double, 2>, 16>, 3> T2_qno;
    };

    // Shared spatial quadruplet domains (p <= q <= r <= s, no triple repeats, at least one valid spin case)
    SparseMap lmoquadruplet_to_ribfs_ro_;
    SparseMap lmoquadruplet_to_lmos_ro_;
    SparseMap lmoquadruplet_to_paos_ro_;
    std::unordered_map<size_t, int> i_j_k_l_to_ijkl_ro_;
    std::vector<std::tuple<int, int, int, int>> ijkl_to_i_j_k_l_ro_;
    std::vector<int> sorted_quadruplets_ro_;

    // Shared SOMO-augmented QNO basis and spin-dependent virtual Fock matrices per spatial domain
    std::vector<einsums::Tensor<double, 2>> X_qno_ro_;
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> F_qno_spin_;
    std::vector<int> n_qno_ro_;
    std::vector<double> e_ijkl_ro_;            ///< Total (Q0)/(Q) energy per spatial domain (for screening/sorting)
    std::vector<double> qno_cutoff_ro_;        ///< Per-domain QNO cutoff for iterative (Q)

    // Unique oriented spin quadruplets mapped onto the shared spatial domains
    std::vector<ROSpinQuadruplet> spin_quadruplets_;
    std::vector<std::vector<int>> domain_to_spin_quads_;
    std::array<std::unordered_map<size_t, int>, 5> spin_quad_map_;
    std::vector<double> e_sq_ro_;              ///< Current (Q0)/(Q) energy per oriented spin quadruplet
    std::array<double, 5> e_spin_ro_{};        ///< Final (Q0)/(Q) energy breakdown by spin case

    // Persistent iterative-(Q) tensors (in-core or backed by PSIF_DLPNO_QUADS)
    std::vector<einsums::Tensor<double, 1>> gamma_sq_ro_;
    std::vector<einsums::Tensor<double, 4>> T_sq_ro_;
    std::vector<ROQuadrupletEnergyIntermediates> quadruplet_energy_intermediates_ro_;
    bool write_quadruples_intermediates_ro_ = false;
    bool write_t4_to_disk() const { return write_quadruples_intermediates_ro_ && algorithm_ != DLPNOMethod::CCSDTQ; }

    // Final RO-DLPNO-CCSDT(Q) energy components
    double de_lccsdt_q_screened_ro_ = 0.0;
    std::array<double, 5> de_lccsdt_q_screened_spin_ro_{};
    double de_qno_ro_ = 0.0;                   ///< QNO truncation error, E_(Q0)[T_CUT_QNO] - E_(Q0)[T_CUT_QNO_FULL]
    double e_lccsdt_q_ro_ = 0.0;

    /// Build shared spatial quadruplet domains and active oriented spin quadruplets.
    void ro_quadruples_sparsity();
    /// Partition surviving spatial domains into strong (90% energy) and weak for iterative (Q).
    void ro_sort_quadruplets();
    /// Construct ONE shared SOMO-augmented QNO basis per spatial quadruplet domain.
    void ro_qno_transform(double qno_tolerance, bool use_tuple_cutoffs = false, std::vector<uint8_t>* reuse = nullptr);
    /// Estimate resident and per-thread peaks for iterative RO-(Q) and select disk backing.
    void ro_q_estimate_memory(bool q0_only = false);

    /// Save/load rank-four spin-quadruplet tensors and per-domain energy bundles via PSIO.
    void save_ro_quadruples_tensor(const einsums::Tensor<double, 4>& tensor, const std::string& label, int sq);
    einsums::Tensor<double, 4> load_ro_quadruples_tensor(const std::string& label, int sq);
    void save_ro_quadruplet_energy_intermediates(const ROQuadrupletEnergyIntermediates& intermediates, int q_dom);
    ROQuadrupletEnergyIntermediates load_ro_quadruplet_energy_intermediates(int q_dom);

    /// Build Gamma4 and semicanonical T4 across all active spin quadruplets in one pass over shared domains.
    double ro_compute_gamma_ijkl(bool store_amplitudes = false, const std::vector<uint8_t>& reuse = {});
    /// Evaluate E_[Q] + E_Q6v + E_Q6o + E_Fov for all spin quadruplets sharing spatial domain q_dom.
    double ro_compute_domain_energy(int q_dom, const ROQuadrupletEnergyIntermediates& intermediates,
                                    const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                    const std::vector<einsums::Tensor<double, 4>>* T4_override = nullptr);
    struct TriplesInQNO;
    struct RoQuadFockActionGraph;
    using QuadFockGraphs = std::array<std::unique_ptr<RoQuadFockActionGraph>, 5>;
    void compute_ro_quadruplet_residual(int sq, const einsums::Tensor<double, 4>& T_sq,
                                        einsums::Tensor<double, 4>& R_sq, const SpinFockNeighbors& fock_neighbors,
                                        QuadFockGraphs& fock_tpls, DlpnoQuadProj4Graph& proj4_tpl);
    /// Iterate the non-semicanonical open-shell T4 equations using full spin-dependent F_qno and F_lmo.
    double ro_lccsdt_q_iterations();

    void ro_q_print_header();
    void ro_q_print_results();

   public:
    RO_DLPNOCCSDT_Q(SharedWavefunction ref_wfn, Options& options);
    ~RO_DLPNOCCSDT_Q() override;

};

// Spin-integrated open-shell ROHF DLPNO-CCSDTQ and ROHF DLPNO-BCCDTQ.
// Shares ONE SOMO-augmented QNO domain per spatial quadruplet and ONE SOMO-augmented
// XPNO domain per spatial pair across all spin cases, mirroring closed-shell DLPNOCCSDTQ
// (Jiang et al., J. Chem. Theory Comput. 22, 2825--2845, 2026; DOI: 10.1021/acs.jctc.5c01910).
// Supports general non-Brillouin references (including open-shell DLPNO-BCCDTQ) via
// exact spin-dependent T1-dressed DF integrals and Fock matrices.
class PSI_API RO_DLPNOCCSDTQ : public RO_DLPNOCCSDT_Q {
   protected:
    double compute_orbital_reference_energy() override;
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_ro_full_quadruples_energy();
    struct R4Intermediates;

    // Shared spin-independent spatial DF integrals in the common RO QNO domain of q_dom
    std::vector<std::array<einsums::Tensor<double, 2>, 4>> q_io_qno_ro_;  ///< (Q_{q_dom} | p_0..3 m_{q_dom})
    std::vector<std::array<einsums::Tensor<double, 2>, 4>> q_iv_qno_ro_;  ///< (Q_{q_dom} | p_0..3 a_{q_dom})
    std::vector<einsums::Tensor<double, 3>> q_ov_qno_ro_;                 ///< (Q_{q_dom} | m_{q_dom} a_{q_dom})
    std::vector<einsums::Tensor<double, 3>> q_vv_qno_ro_;                 ///< (Q_{q_dom} | a_{q_dom} b_{q_dom})

    // Shared SOMO-augmented Extended PNO (XPNO) spaces per spatial pair (same across all spin cases)
    std::vector<einsums::Tensor<double, 2>> X_xpno_ro_;  ///< Extended-PAO-to-XPNO transforms (with trailing nsomo SOMOs)
    std::vector<int> n_xpno_ro_;           ///< Number of shared SOMO-augmented XPNOs per spatial pair

    // Spin-resolved projected singles amplitudes T_m_qno_spin_[sigma][q_dom](m_qdom, a_qdom)
    std::array<std::vector<einsums::Tensor<double, 2>>, 2> T_m_qno_spin_;

    // Pair-domain delta_L and delta_M bundle (Jiang 2026 Eqs. (98)--(102), avoiding O(N^11))
    struct RODeltaLM {
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dL_s_sss_ss;   ///< [s][ij](k_ij, m_ij, a, b), i<j
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dL_sb_ssb_ss;  ///< [s][ij](k_ij, m_ij, a, b), i<j
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dL_s_ssb_os;   ///< [s][ik](j_ik, m_ik, a, b), all (i,k)
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dM_s_ss_sss;   ///< [s][jk](e, a, b, c), j<k
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dM_sb_ss_ssb;  ///< [s][jk](e, a, b, c), j<k
        std::array<std::vector<einsums::Tensor<double, 4>>, 2> dM_s_os_ssb;   ///< [s][jk](e, a, b, c), all (j,k)
    };

    // Storage and convergence controls (mirroring DLPNOCCSDTQ)
    bool disk_qno_integrals_ro_ = false;
    // Einsums 2.0 .etn binary store for lock-free parallel disk-backed RO QNO DF integrals.
    EtnTensorStore qno_ints_etn_ro_;
    std::vector<einsums::Tensor<double, 1>> T4_packed_;  ///< Weighted ordered virtual tuples during full CCSDTQ
    bool extrapolate_t4_ro_ = true;
    bool in_core_diis_ro_ = false;
    int r3_threads_ro_ = 1;  ///< Concurrent target triplets in Eqs. (94)--(96)
    int xpno_threads_ro_ = 1;
    int r4_threads_ro_ = 1;  ///< Concurrent spatial domains in the A--M/R4 build
    double quadruples_damping_ratio_ro_ = 0.0;
    double e_lccsdtq_ro_ = 0.0;


    std::pair<int, double> connected_spin_quadruplet(QuadrupleSpinCase spin, int i, int j, int k,
                                                     int l, size_t naocc) const;
    /// Construct ONE shared SOMO-augmented XPNO basis per active spatial pair via T4 1-RDM HOSVD.
    void ro_xpno_transform(double xpno_tolerance);
    /// Compute pair-domain delta_L and delta_M across all spin cases (Jiang 2026 Eqs. (98)--(102)).
    RODeltaLM ro_compute_delta_L_M();

    /// Add spin-integrated T4 contributions to doubles residuals R_iajb[AA/AB/BB] (Eq. (33)/(93)).
    void ro_add_t4_to_doubles_residual(std::array<std::vector<einsums::Tensor<double, 2>>, 3>& R_iajb,
                                       std::array<std::vector<std::vector<einsums::Tensor<double, 2>>>, 3>& R_iajb_buffer);
    /// Add spin-integrated T4 contributions to triples residuals R_iajbkc[AAA/AAB/BBA/BBB] (Eq. (35)/(94)-(96)).
    void ro_add_t4_to_triples_residual(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                       std::array<std::vector<einsums::Tensor<double, 3>>, 4>& R_iajbkc,
                                       const SpinFockNeighbors& weak_fock, bool source_only = false);
    /// Form spin-integrated quadruples residuals R_sq for all active oriented spin quadruplets (Eqs. (37)-(50)).
    void ro_compute_quadruples_residual(const std::array<einsums::Tensor<double, 2>, 2>& F_lmo_pao_spin,
                                        std::vector<einsums::Tensor<double, 1>>& R_sq,
                                        const SpinFockNeighbors& weak_fock);

    void ro_ccsdtq_print_header();
    void ro_ccsdtq_estimate_memory();
    void ro_ccsdtq_compute_integrals();
    void ro_lccsdtq_iterations();
    void ro_ccsdtq_print_results();

   public:
    RO_DLPNOCCSDTQ(SharedWavefunction ref_wfn, Options& options);
    ~RO_DLPNOCCSDTQ() override;

};

// Equations and algorithms for DLPNOCCSDT_Q refer to Jiang, Schaefer, and Turney,
// J. Chem. Phys. 162, 144102 (2025), DOI: 10.1063/5.0257672.
class DLPNOCCSDT_Q : public DLPNOCCSDT {
   protected:
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_quadruples_correction_energy();
    std::vector<einsums::Tensor<double, 3>> L_iajbkc_q_;  ///< Spin-desummed Lambda3 for (Q)_L
    void write_natural_orbitals(DLPNOOrbitalWriter& writer) const override;
    struct QuadrupletEnergyIntermediates {
        /// g_i'(a,b,e) = (i'a|be), Algorithm 1; used by Eq. (19), term 1, and Algorithm 4.
        std::array<einsums::Tensor<double, 3>, 4> K_iabe;
        /// g_i'j'(a,m) = (i'a|j'm), Algorithm 1; used by Eq. (19), term 2, and Algorithm 4.
        std::array<einsums::Tensor<double, 2>, 16> K_iajm;
        /// g_i'j'(a,b) = (i'a|j'b), Algorithm 1; used by canonical Eqs. (25)-(26).
        std::array<einsums::Tensor<double, 2>, 10> K_iajb;
        /// Projected contravariant doubles U_i'j'(a,b), Algorithm 1 and canonical Eq. (25).
        std::array<einsums::Tensor<double, 2>, 10> U_iajb;
    };

    // All 24 permutations of four occupied-orbital positions and their Einsums 2.0 index labels.
    constexpr static std::array<std::tuple<int, int, int, int>, 24> quadruple_permutations_ = {std::make_tuple(0, 1, 2, 3), std::make_tuple(0, 1, 3, 2), 
        std::make_tuple(0, 2, 1, 3), std::make_tuple(0, 2, 3, 1), std::make_tuple(0, 3, 1, 2), std::make_tuple(0, 3, 2, 1), 
        std::make_tuple(1, 0, 2, 3), std::make_tuple(1, 0, 3, 2), std::make_tuple(1, 2, 0, 3), std::make_tuple(1, 2, 3, 0), 
        std::make_tuple(1, 3, 0, 2), std::make_tuple(1, 3, 2, 0), std::make_tuple(2, 0, 1, 3), std::make_tuple(2, 0, 3, 1), 
        std::make_tuple(2, 1, 0, 3), std::make_tuple(2, 1, 3, 0), std::make_tuple(2, 3, 0, 1), std::make_tuple(2, 3, 1, 0), 
        std::make_tuple(3, 0, 1, 2), std::make_tuple(3, 0, 2, 1), std::make_tuple(3, 1, 0, 2), std::make_tuple(3, 1, 2, 0), 
        std::make_tuple(3, 2, 0, 1), std::make_tuple(3, 2, 1, 0)};
    constexpr static std::array<const char*, 24> quadruple_perm_labels_ = {
        "abcd", "abdc", "acbd", "acdb", "adbc", "adcb",
        "bacd", "badc", "bcad", "bcda", "bdac", "bdca",
        "cabd", "cadb", "cbad", "cbda", "cdab", "cdba",
        "dabc", "dacb", "dbac", "dbca", "dcab", "dcba"};

    // Packed upper triangle of the four occupied positions. Pair tensors use
    // X_ij(a,b) = X_ji(b,a), so ten components replace the former 4 x 4 arrays.
    constexpr static std::array<std::array<int, 4>, 4> pair_positions_ = {
        std::array<int, 4>{0, 1, 2, 3}, std::array<int, 4>{1, 4, 5, 6},
        std::array<int, 4>{2, 5, 7, 8}, std::array<int, 4>{3, 6, 8, 9}};
    constexpr static int pair_position(int i, int j) { return pair_positions_[i][j]; }

    SparseMap lmoquadruplet_to_ribfs_; ///< RI basis functions in each LMO quadruplet domain (i, j, k, l)
    SparseMap lmoquadruplet_to_lmos_; ///< which LMOs m form a significant pair with (i, j, k, or l)
    SparseMap lmoquadruplet_to_paos_; ///< which PAOs span the virtual space of a quadruplet of LMOs?
    std::unordered_map<size_t, int> i_j_k_l_to_ijkl_; ///< LMO indices (i, j, k, l) to significant LMO quadruplet index (ijkl), -1 if not found
    int connected_quadruplet(size_t key) const {
        const int ijkl = domain_index(i_j_k_l_to_ijkl_, key);
        return ijkl >= 0 && weak_quadruplets_[ijkl] ? -1 : ijkl;
    }
    std::vector<std::tuple<int, int, int, int>> ijkl_to_i_j_k_l_; ///< LMO quadruplet index (ijkl) to LMO index tuple (i, j, k, l)
    std::vector<int> sorted_quadruplets_; ///< quadruplets sorted by number of QNOs

    /// Quadruples natural orbitals (QNOs), formed from the six-pair density of Eq. (41).
    std::vector<einsums::Tensor<double, 4>> T_iajbkcld_; ///< T4 amplitudes, canonical Eqs. (20), (23)-(24)
    std::vector<einsums::Tensor<double, 1>> gamma_ijkl_; ///< T4 source term, canonical Eq. (19), DLPNO Algorithm 2
    /// Reusable inputs to the [Q] and (Q) energy contractions, grouped by quadruplet
    /// so their lifetime and optional disk backing can be managed as one unit.
    std::vector<QuadrupletEnergyIntermediates> quadruplet_energy_intermediates_;
    std::vector<einsums::Tensor<double, 2>> X_qno_; ///< PAO -> canonical QNO transforms
    std::vector<einsums::Tensor<double, 1>> e_qno_; ///< QNO orbital energies
    std::vector<int> n_qno_; ///< number of qnos per quadruplet domain
    std::vector<double> e_ijkl_; ///< energy of active quadruplet ijkl for ranking and convergence
    std::vector<double> ijkl_scale_; ///< Scaling factor applied to quadruplet energy ijkl based on MP2 scaling
    std::vector<double> qno_cutoff_; ///< absolute QNO cutoff for each energy-ranked quadruplet in iterative (Q)

    /// Store iterative-(Q) source, amplitudes, and reusable energy intermediates on disk.
    bool write_quadruples_intermediates_ = false;
    bool write_t4_to_disk() const { return write_quadruples_intermediates_ && algorithm_ != DLPNOMethod::CCSDTQ; }

    /// final energies
    double de_lccsdt_q_screened_; ///< energy contribution from screened quadruples
    double de_qno_ = 0.0; ///< QNO truncation error, E_(Q0)[T_CUT_QNO] - E_(Q0)[T_CUT_QNO_FULL]
    double e_lccsdt_q_; ///< local (Q) correlation energy

    /// Create sparsity maps for quadruples
    void quadruples_sparsity();
    /// Create QNOs (Quadruplet Natural Orbitals) for DLPNO-(Q)
    void qno_transform(double qno_tolerance, bool use_tuple_cutoffs = false, std::vector<uint8_t>* reuse = nullptr);
    /// Sort quadruplets to split between "strong" and "weak" quadruplets (for (Q) iterations)
    void sort_quadruplets();

    /// Apply the occupied/QNO permutation maps of Eqs. (51)-(55).
    einsums::Tensor<double, 4> quadruples_permuter(const einsums::Tensor<double, 4>& X, int i, int j, int k, int l);

    /// Save/load rank-four tensors and the reusable Algorithm 1 energy bundle through PSIO.
    void save_quadruples_tensor(const einsums::Tensor<double, 4>& tensor, const std::string& label, int ijkl);
    einsums::Tensor<double, 4> load_quadruples_tensor(const std::string& label, int ijkl);
    void save_quadruplet_energy_intermediates(const QuadrupletEnergyIntermediates& intermediates, int ijkl);
    QuadrupletEnergyIntermediates load_quadruplet_energy_intermediates(int ijkl);

    /// Accumulate the adjoint permutations for a family of Eq. (19) or the J contribution to R4.
    void add_quadruple_permutations(einsums::Tensor<double, 4>& result, const einsums::Tensor<double, 4>& X,
                                    const std::array<int, 4>& ijkl_list, size_t occupied_key, int term);

    /// Form Gamma and semicanonical T4 (canonical Eqs. (19)-(20), DLPNO Algorithms 1-2)
    /// and return the semicanonical (Q0) energy of Eqs. (25)-(26).
    double compute_gamma_ijkl(bool store_amplitudes = false, const std::vector<uint8_t>& reuse = {});
    /// Non-HF left-moment contribution <T3|F_ov T4> to (Q)/(Q0).
    double compute_quadruplet_fock_energy(int ijkl, const einsums::Tensor<double, 4>& T4);
    /// Evaluate the [Q] and (Q) energy contractions (canonical Eqs. (25)-(26), Algorithms 3-4).
    /// When preprojected_T_mkl is provided (from compute_gamma_ijkl in (Q0)), reuses the already
    /// QNO-projected triplets T_{mkl} -> T_{klm} without rebuilding S_ijkl_ext or re-projecting.
    double compute_quadruplet_energy(
        int ijkl, const einsums::Tensor<double, 4>& T4,
        const QuadrupletEnergyIntermediates& intermediates,
        const std::array<einsums::Tensor<double, 4>, 10>* preprojected_T_mkl = nullptr);
    /// Estimate iterative-(Q) resident and thread-workspace peaks and select disk backing.
    void estimate_memory(bool q0_only = false);
    void compute_quadruplet_residual(int ijkl, const einsums::Tensor<double, 4>& T_ijkl,
                                     const einsums::RuntimeTensor<double>& e_shift, einsums::Tensor<double, 4>& R_ijkl,
                                     const SparseMap& fock_neighbors, DlpnoQuadProj4Graph& proj4_tpl);
    /// Iterate the non-semicanonical T4 equations (canonical Eqs. (23)-(24), DLPNO Algorithm 5).
    double lccsdt_q_iterations();

    void print_header();
    void print_results();

   public:
    /// Transform all four virtual indices between QNO spaces (semidirect overlaps, Eqs. (58)-(61)).
    static einsums::Tensor<double, 4> matmul_4d(const einsums::Tensor<double, 4>& A,
                                                const einsums::Tensor<double, 2>& X, int dim_old, int dim_new);
    /// Transform in canonical storage order and apply the occupied-column
    /// permutation only in the smaller target space, avoiding a permuted
    /// dim_old^4 input copy while keeping all four contractions as GEMMs.
    static einsums::Tensor<double, 4> matmul_4d_permuted(
        const einsums::Tensor<double, 4>& A, const einsums::Tensor<double, 2>& X, int dim_old,
        int dim_new, int i, int j, int k, int l);
    /// Return the source-axis label ordering ("abcd", ..., "dcba") for P_(i,j,k,l).
    static const char* quadruples_perm_order(int i, int j, int k, int l);

    DLPNOCCSDT_Q(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOCCSDT_Q() override;

};

// Equations for DLPNOCCSDTQ refer to Jiang et al. (JCTC 22, 2825--2845, 2026;
// DOI: 10.1021/acs.jctc.5c01910) and its Supporting Information unless noted otherwise.
class DLPNOCCSDTQ : public DLPNOCCSDT_Q {
   protected:
    double compute_orbital_reference_energy() override;
    void post_ccsd_correction(DLPNOCCSDPhase phase) override;
    double compute_full_quadruples_energy();
    // DF domain integrals
    std::vector<std::array<einsums::Tensor<double, 2>, 4>> q_io_list_; ///< (Q_{ijkl} | [i, j, k, l] m_{ijkl})
    std::vector<std::array<einsums::Tensor<double, 2>, 4>> q_iv_list_; ///< (Q_{ijkl} | [i, j, k, l] a_{ijkl})
    std::vector<einsums::Tensor<double, 3>> q_ov_ijkl_; ///< (Q_{ijkl} | m_{ijkl} a_{ijkl})
    std::vector<einsums::Tensor<double, 3>> q_vv_ijkl_; ///< (Q_{ijkl} | a_{ijkl} b_{ijkl})

    // Extended PNO (XPNO) information
    std::vector<einsums::Tensor<double, 2>> X_xpno_;    ///< Extended-PAO-to-canonical-XPNO transforms
    std::vector<einsums::Tensor<double, 1>> e_xpno_;    ///< Canonical XPNO orbital energies
    std::vector<int> n_xpno_;                  ///< Number of XPNOs in each extended pair domain

    /// Load disk-backed (Q_{ijkl} | m_{ijkl} a_{ijkl}) integrals into q_ov_ijkl_[ijkl].
    void load_qia_qno(int ijkl);
    /// Load disk-backed (Q_{ijkl} | a_{ijkl} b_{ijkl}) integrals into q_vv_ijkl_[ijkl].
    void load_qab_qno(int ijkl);

    /// Write the largest QNO-basis integral tensors to disk.
    bool disk_qno_integrals_ = false;
    /// Einsums 2.0 .etn binary store for lock-free parallel disk-backed QNO DF integrals.
    EtnTensorStore qno_ints_etn_;
    /// Include T4 amplitudes and residuals in the DIIS vectors.
    bool extrapolate_t4_ = true;
    /// Keep CCSDTQ DIIS history in core when memory permits, falling back to OnDisk otherwise.
    bool in_core_diis_ = false;
    /// Maximum OpenMP threads for the kl-batched XPNO hole-hole ladder pass (sized to fit memory).
    int r3_threads_ = 1;  ///< Concurrent target triplets in Eqs. (94)--(96)
    int xpno_threads_ = 1;
    /// Fraction of the preceding T4 amplitude retained when damping is activated.
    double quadruples_damping_ratio_ = 0.0;
    /// Local CCSDTQ correlation energy.
    double e_lccsdtq_ = 0.0;

    /// Singles amplitudes t_m^a projected into the QNO space of ijkl.
    std::vector<einsums::Tensor<double, 2>> T_m_ijkl_;

    /// Form alpha_ijkl from T_ijkl (main-text Eq. (30)).
    inline einsums::Tensor<double, 4> form_alpha_ijkl(const einsums::Tensor<double, 4>& T_ijkl);
    /// Form beta_ijkl from alpha_ijkl (main-text Eq. (31)).
    inline einsums::Tensor<double, 4> form_beta_ijkl(const einsums::Tensor<double, 4>& alpha_ijkl);
    /// Form the spin-summed quadruples tensor used by the closed-shell equations.
    einsums::Tensor<double, 4> quadruples_spin_summation(const einsums::Tensor<double, 4> &X);
    /// Apply the minimum-norm spin pseudoinverse of Matthews and Stanton, Eq. (28)
    /// (JCP 142, 064108, 2015; DOI: 10.1063/1.4907278), removing the redundant
    /// components of the nonorthogonal spin-adapted quadruples representation.
    einsums::Tensor<double, 4> quadruples_spin_desummation(const einsums::Tensor<double, 4> &X);
    /// Fused single-pass S4 spin projection P_spin = desummation(summation(X)) = I - P_{[4]} - P_{[3,1]}
    /// (Matthews & Stanton Eq. (28) composed with Jiang et al. Eqs. (30)-(31)), operating in-place
    /// on each sorted virtual-index orbit a <= b <= c <= d without intermediate 4D copies.
    void quadruples_spin_project_inplace(einsums::Tensor<double, 4>& X);

    /// Create extended pair natural orbitals (XPNOs) via T4 1-RDM HOSVD for the T_mnkl contractions.
    void xpno_transform(double xpno_tolerance);

    /// Form the pair-domain delta-L and delta-M corrections together, sharing
    /// streamed (me|nf) slices (main-text Eqs. (98)--(102); SI Eqs. (S13),(S15)).
    std::pair<std::vector<einsums::Tensor<double, 4>>,
              std::vector<einsums::Tensor<double, 4>>>
    compute_delta_L_M();

    /// Add the T4-dependent doubles residual (main-text Eq. (93); SI Eq. (S16)).
    void add_t4_to_doubles_residual(std::vector<einsums::Tensor<double, 2>>& R_iajb,
                                    std::vector<std::vector<einsums::Tensor<double, 2>>>& R_iajb_buffer);
    /// Add the T4-dependent triples residual (main-text Eqs. (94)--(96); SI Eqs. (S17)--(S19)).
    void add_t4_to_triples_residual(std::vector<einsums::Tensor<double, 3>>& R_iajbkc,
                                    const SpinFockNeighbors& weak_fock, bool source_only = false);
    /// Form the local quadruples residual (main-text Eq. (50); SI Eqs. (S20)--(S34)).
    void compute_quadruples_residual(std::vector<einsums::Tensor<double, 1>>& R_iajbkcld,
                                     const SpinFockNeighbors& weak_fock);

    /// Print full-quadruples thresholds, iteration controls, and requested storage policy.
    void print_header();
    /// Estimate resident and per-thread peaks and select safe automatic storage fallbacks.
    void estimate_memory();
    /// Build the QNO-basis density-fitted integrals required by the CCSDTQ iteration.
    void compute_integrals();
    /// Iterate the coupled local T1/T2/T3/T4 amplitude equations.
    void lccsdtq_iterations();
    /// Print the final energy decomposition and post-CCSDT increments.
    void print_results();

   public:
    DLPNOCCSDTQ(SharedWavefunction ref_wfn, Options& options);
    ~DLPNOCCSDTQ() override;

};

}
}

#endif
