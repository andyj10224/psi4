# Psi4 DLPNO coding guidelines

Follow the style of the original Psi4 DLPNO implementation throughout this directory and its subdirectories.
A reader should be able to follow the equations in the paper alongside the code.

1. Use C++ lambdas sparingly, only when they substantially improve readability.
2. Preserve all explicit mathematical expressions, equation numbers, and relevant explanatory comments,
   including equations written in comments. Move them with the corresponding code.
3. Keep related mathematical contributions together whenever practical.
4. Avoid splitting a calculation into many small, single-use helper functions.
5. Introduce abstractions only when they provide meaningful reuse or substantially simplify the implementation.
6. Choose meaningful variable names that follow the existing mathematical notation and orbital and spin labels.
7. Prefer `SharedMatrix`, `Matrix`, and existing tensor algebra facilities. For matrix products, prefer
   `linalg::doublet` or `linalg::triplet` over `Matrix::gemm` or direct BLAS calls when practical.
8. Prioritize scientific readability, numerical correctness, and computational efficiency.
9. Prefer range-based `for` loops where practical and use `const` for values that should remain unchanged.
10. Avoid C++ contracts, concepts, and modules.
11. Check the existing Psi4 codebase before implementing new functionality. Reuse available routines
    instead of duplicating them.
12. Parallelize independent work with OpenMP where practical, following the surrounding code
    (e.g., `#pragma omp parallel for`). Keep scratch storage thread-local and use appropriate reductions
    or synchronization for shared updates to prevent data races.
