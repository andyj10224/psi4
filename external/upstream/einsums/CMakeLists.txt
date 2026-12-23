if(${ENABLE_Einsums})
    find_package(Einsums 2.0.0 CONFIG)  # edit in codedeps

    if(TARGET Einsums::Einsums)
        get_property(_loc TARGET Einsums::Einsums PROPERTY LOCATION)
        message(STATUS "${Cyan}Found Einsums${ColourReset}: ${_loc} (found version ${Einsums_VERSION})")
        add_library(einsums_external INTERFACE)  # dummy

        # reset below necessary as find_package clears it. better solution sought
        set(TargetHDF5_DIR ${STAGED_INSTALL_PREFIX}/share/cmake/TargetHDF5 CACHE PATH "path to externally detected TargetHDF5Config.cmake" FORCE)

        if(${CMAKE_INSIST_FIND_PACKAGE_Einsums})
            message(VERBOSE "Suitable Einsums located externally as user insists")
        endif()

    else()
        if(${CMAKE_INSIST_FIND_PACKAGE_Einsums})
            message(FATAL_ERROR "Suitable Einsums could not be externally located as user insists")
        endif()

        include(ExternalProject)
        message(STATUS "Suitable Einsums could not be located, ${Magenta}Building Einsums${ColourReset} instead.")

        # The installed Einsums 2.0 targets require an exported mimalloc package.
        # Stage the same release as Einsums when none is installed.
        find_package(mimalloc CONFIG QUIET)
        if(NOT mimalloc_FOUND)
            ExternalProject_Add(mimalloc_external
                URL https://github.com/microsoft/mimalloc/archive/refs/tags/v3.3.2.tar.gz
                URL_HASH SHA256=ca02384e007f46950598500dfaebde5ff9948c1d231f5a81b058799afa64bbbb
                CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${STAGED_INSTALL_PREFIX}
                           -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}
                           -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
                           -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                           -DMI_BUILD_TESTS=OFF -DMI_BUILD_OBJECT=OFF -DMI_OVERRIDE=OFF)
            set(mimalloc_DIR ${STAGED_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/cmake/mimalloc-3.3)
            set(_mimalloc_dep mimalloc_external)
        endif()

        set(_einsums_dir "share/cmake/Einsums")

        ExternalProject_Add(einsums_external
            DEPENDS lapack_external
                    hdf5_external
                    ${_mimalloc_dep}
            URL https://github.com/Einsums/Einsums/archive/2607434361b1042c71e5fe7b12d86bae514aaecf.tar.gz  # edit in codedeps
            UPDATE_COMMAND ""
            CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${STAGED_INSTALL_PREFIX}
                       -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
                       -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                       -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                       -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}
                       -DCMAKE_INSTALL_INCLUDEDIR=${CMAKE_INSTALL_INCLUDEDIR}
                       -DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}
                       -Dmimalloc_DIR=${mimalloc_DIR}
                       -DEINSUMS_INSTALL_CMAKEDIR=${_einsums_dir}
                       -DTargetLAPACK_DIR=${TargetLAPACK_DIR}
                       -DTargetHDF5_DIR=${TargetHDF5_DIR}
                       -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
                       -DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT}
                       -DEINSUMS_WITH_TESTS=OFF
                       # Skip the Catch2 link probe when the test suite is disabled.
                       -DEINSUMS_CATCH2_HAS_STRING_VIEW_STRINGMAKER=ON
                       -DEINSUMS_FFT_LIBRARY=off
                       -DEINSUMS_WITH_DOCUMENTATION=OFF
                       -DEINSUMS_BUILD_PYTHON=OFF
                       -DEINSUMS_WITH_EXAMPLES=OFF
            CMAKE_CACHE_ARGS -DCMAKE_PREFIX_PATH:PATH=${_cmake_CMAKE_PREFIX_PATH}
                             -DCMAKE_C_FLAGS:STRING=${CMAKE_C_FLAGS}
                             -DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS}
                             -DCMAKE_C_COMPILER_ARG1:STRING=${CMAKE_C_COMPILER_ARG1}
                             -DCMAKE_CXX_COMPILER_ARG1:STRING=${CMAKE_CXX_COMPILER_ARG1}
                             -DTargetOpenMP_FIND_COMPONENTS:STRING=C;CXX)

        set(Einsums_DIR ${STAGED_INSTALL_PREFIX}/${_einsums_dir} CACHE PATH "path to internally built EinsumsConfig.cmake" FORCE)
    endif()
else()
    message(STATUS "Optional addon ${Blue}unsought: einsums${ColourReset}")
    add_library(einsums_external INTERFACE)  # dummy
endif()
