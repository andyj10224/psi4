if(NOT TARGET Einsums::Einsums)
    message(FATAL_ERROR "Psi4 DLPNO module requires Einsums 2.0 (ENABLE_Einsums=ON).")
endif()

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)

cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES Einsums::Einsums)
check_cxx_source_compiles("
#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Profile/Profile.hpp>
#include <Einsums/TensorIO.hpp>
#include <memory>

int main() {
    namespace cg = einsums::compute_graph;
    einsums::Tensor<double, 2> A(\"A\", 2, 2);
    einsums::Tensor<double, 2> B(\"B\", 2, 2);
    (void)cg::potrf(&A);
    (void)cg::trtrs(A, &B, true, einsums::linear_algebra::Transpose::N, false);
    cg::Graph g(\"probe\");
    {
        cg::CaptureGuard const guard(g);
        cg::einsum(\"ij <- ik ; kj\", 0.0, &B, 1.0, A, A);
    }
    g.annotate_dims(A, {\"n\", \"n\"});
    g.annotate_dims(B, {\"n\", \"n\"});
    g.bind(\"A\", A, \"B\", B);
    einsums::RuntimeTensorView<double> va(A), vb(B);
    auto acc = std::make_shared<cg::DiisAccelerator<double>>(4);
    cg::accelerator_add_pair(acc.get(), &va, &vb);
    cg::Graph dg(\"diis_probe\");
    {
        cg::CaptureGuard const guard(dg);
        cg::accelerator_step(acc);
    }
    (void)sizeof(einsums::tensor_io::TensorFile);
#if defined(EINSUMS_HAVE_PROFILER)
    waggle_set_enabled(0);
#endif
    return 0;
}
" PSI4_DLPNO_EINSUMS_ACCELERATOR_API_OK)
cmake_pop_check_state()

if(NOT PSI4_DLPNO_EINSUMS_ACCELERATOR_API_OK)
    message(FATAL_ERROR
        "Installed Einsums::Einsums failed the Psi4 DLPNO API compile/link check "
        "(requires cg::potrf, cg::trtrs, symbolic Graph::bind, cg::DiisAccelerator, "
        "cg::accelerator_add_pair, cg::accelerator_step, "
        "TensorIO::TensorFile, and <Einsums/Profile/Profile.hpp>). "
        "Update Einsums to commit 602f2b35be2a76679fef3645743860a7f490b101 or newer.")
endif()

list(APPEND sources
  dlpno.cc
  orbitals.cc
  mp2.cc
  ccsd.cc
  ccsd_lambda.cc
  triples.cc
  ro_triples.cc
  quads.cc
  ro_quads.cc
  wrapper.cc
  sparse.cc
  )

psi4_add_module(bin dlpno sources)
if (psi4_ENABLE_PRECOMPILE_HEADERS)
    target_precompile_headers(dlpno REUSE_FROM psio)
endif()

target_link_libraries(dlpno PUBLIC diis Einsums::Einsums)
