# Psi4 DLPNO coding guidelines

Follow the style of the original Psi4 DLPNO implementation throughout this directory and its subdirectories.
A reader should be able to follow the equations in the paper alongside the code.

1. Use C++ lambdas sparingly, only when they substantially improve readability.
2. Preserve all explicit mathematical expressions, equation numbers, and relevant explanatory comments,
   including equations written in comments. Move them with the corresponding code.
   Cite borrowed algorithms at each point of use. Identify the author and paper, section or
   equation where verified, credit suggestions from discussions, and label local adaptations.
3. Keep related mathematical contributions together whenever practical.
4. Avoid splitting a calculation into many small, single-use helper functions.
5. Introduce abstractions only when they provide meaningful reuse or substantially simplify the implementation.
6. Choose meaningful variable names that follow the existing mathematical notation and orbital and spin labels.
7. Prefer the tensor operations provided by `Einsums::Einsums`. Reuse Psi4 matrix routines where appropriate.
   Avoid direct BLAS calls when an existing operation expresses the equation.
8. Prioritize scientific readability, numerical correctness, and computational efficiency.
9. Prefer range-based `for` loops where practical and use `const` for values that should remain unchanged.
10. Avoid C++ contracts, concepts, and modules.
11. Check the existing Psi4 codebase before implementing new functionality. Reuse available routines
    instead of duplicating them.
12. Parallelize independent work with OpenMP where practical, following the surrounding code
    (e.g., `#pragma omp parallel for`). Keep scratch storage thread-local and use appropriate reductions
    or synchronization for shared updates to prevent data races.

## ComputeGraph and disk-backed tensors

- Use the public Einsums ComputeGraph API for expensive, repeated contractions and permutations.
  A `cg::` call can execute eagerly. Check which operations are captured and replayed.
  Keep screening, domain selection, and other inexpensive control flow easy to follow.
- Reuse a graph across compatible domains. Bind the current tensors and dimensions on each replay.
  Account for spin, occupied-index equalities, and permutations that change the equations.
  Give each worker its own mutable graph state and scratch. Keep bound storage and views valid
  through execution, including any outstanding I/O.
- For disk-backed intermediates, make read, compute, and write dependencies explicit.
  Reuse existing stores and bound the number of live blocks per worker. Use graph I/O when the
  dataset, buffer lifetime, and ordering are correct on every replay. Preserve color barriers
  when updating amplitudes in place.
- Estimate peak live storage, including projections, graph scratch, caches, DIIS, and I/O buffers.
  Distinguish shared storage from per-worker storage. Report memory in GiB.

## Verification

- Check changed contractions against a small independent reference, including unequal ranks and
  relevant spin and permutation cases. Compare residuals and energy components at unchanged
  thresholds. Check in-core and disk paths and one and multiple threads where applicable.
- For performance changes, record the Psi4 and Einsums revisions, input, thread settings, and
  memory budget. Compare capture and replay costs, wall time, peak memory, and disk traffic
  as relevant. Distinguish isolated kernel results from full calculation timings.
