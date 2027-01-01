include(TestingMacros)

if(ENABLE_Einsums)
    add_regression_test(dlpnocc-7 "psi;dlpno;cc")
endif()
