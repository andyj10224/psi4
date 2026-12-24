if(NOT TARGET Einsums::Einsums)
    message(FATAL_ERROR "Psi4 DLPNO module requires Einsums 2.0 (ENABLE_Einsums=ON).")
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
