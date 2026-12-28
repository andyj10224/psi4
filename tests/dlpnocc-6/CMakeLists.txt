include(TestingMacros)

if(ENABLE_Einsums)
    add_regression_test(dlpnocc-6 "psi;dlpno;cc;quicktests")
endif()
