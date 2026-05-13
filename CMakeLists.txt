cmake_minimum_required(VERSION 3.16)
project(Daedalus)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

file(GLOB_RECURSE CORE_SOURCES src/*.cpp)

add_library(daedalus ${CORE_SOURCES})
target_include_directories(daedalus PUBLIC include)

# ---- Optional CPU SIMD kernels -------------------------------------------
option(WITH_AVX2 "Enable AVX2 SIMD on CPU" OFF)
message(STATUS "WITH_AVX2 = ${WITH_AVX2}")
if(WITH_AVX2)
    if(MSVC)
        target_compile_options(daedalus PRIVATE /arch:AVX2)
    else()
        target_compile_options(daedalus PRIVATE -mavx2)
    endif()
endif()

# ---- Optional CUDA kernels -----------------------------------------------
set(WITH_CUDA "AUTO" CACHE STRING "Build CUDA kernels: AUTO, ON, or OFF")
set_property(CACHE WITH_CUDA PROPERTY STRINGS AUTO ON OFF)
set(WITH_NCCL "AUTO" CACHE STRING "Build NCCL distributed collectives: AUTO, ON, or OFF")
set_property(CACHE WITH_NCCL PROPERTY STRINGS AUTO ON OFF)

string(TOUPPER "${WITH_CUDA}" _DAEDALUS_WITH_CUDA)
string(TOUPPER "${WITH_NCCL}" _DAEDALUS_WITH_NCCL)
set(_DAEDALUS_BOOL_MODES AUTO ON OFF)
if(NOT "${_DAEDALUS_WITH_CUDA}" IN_LIST _DAEDALUS_BOOL_MODES)
    message(FATAL_ERROR "WITH_CUDA must be AUTO, ON, or OFF (got '${WITH_CUDA}')")
endif()
if(NOT "${_DAEDALUS_WITH_NCCL}" IN_LIST _DAEDALUS_BOOL_MODES)
    message(FATAL_ERROR "WITH_NCCL must be AUTO, ON, or OFF (got '${WITH_NCCL}')")
endif()

set(_DAEDALUS_CUDA_ENABLED OFF)
if(_DAEDALUS_WITH_CUDA STREQUAL "ON")
    set(_DAEDALUS_CUDA_ENABLED ON)
elseif(_DAEDALUS_WITH_CUDA STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(_DAEDALUS_CUDA_ENABLED ON)
            message(STATUS "CUDA auto-detect: enabled (${CMAKE_CUDA_COMPILER})")
        else()
            message(STATUS "CUDA auto-detect: nvcc found but CUDAToolkit package was not found; building CPU-only")
        endif()
    else()
        message(STATUS "CUDA auto-detect: CUDA compiler not found; building CPU-only")
    endif()
else()
    message(STATUS "CUDA disabled by WITH_CUDA=OFF")
endif()

set(_DAEDALUS_NCCL_ENABLED OFF)

message(STATUS "WITH_CUDA = ${WITH_CUDA}")
message(STATUS "WITH_NCCL = ${WITH_NCCL}")
if(_DAEDALUS_CUDA_ENABLED)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    message(STATUS "CUDA compiler : ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

    # CUDAToolkit provides include dirs + CUDA::cudart for host-side
    # runtime API calls (cudaMemcpy, etc.) from plain .cpp files.
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "CUDAToolkit version: ${CUDAToolkit_VERSION}")
    message(STATUS "CUDAToolkit include: ${CUDAToolkit_INCLUDE_DIRS}")

    # Pick up all .cu sources under src/ (e.g. src/ops/cuda/*.cu).
    file(GLOB_RECURSE CUDA_SOURCES src/*.cu)
    message(STATUS "CUDA sources: ${CUDA_SOURCES}")
    target_sources(daedalus PRIVATE ${CUDA_SOURCES})

    # Expose CUDA include dirs so cl.exe can find cuda_runtime_api.h
    # in .cpp files compiled with WITH_CUDA.
    target_include_directories(daedalus PUBLIC ${CUDAToolkit_INCLUDE_DIRS})

    # Link cudart for runtime API calls and cuBLAS for optimized matmul paths.
    target_link_libraries(daedalus PUBLIC CUDA::cudart CUDA::cublas)

    # Propagate WITH_CUDA to all targets that link daedalus.
    # PUBLIC ensures _C (which links daedalus) also sees the definition.
    target_compile_definitions(daedalus PUBLIC WITH_CUDA)

    if(_DAEDALUS_WITH_NCCL STREQUAL "OFF")
        message(STATUS "NCCL support disabled by WITH_NCCL=OFF")
    else()
        find_path(NCCL_INCLUDE_DIR nccl.h)
        find_library(NCCL_LIBRARY nccl)
        if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
            set(_DAEDALUS_NCCL_ENABLED ON)
        endif()
    endif()

    if(_DAEDALUS_WITH_NCCL STREQUAL "ON" AND NOT _DAEDALUS_NCCL_ENABLED)
        message(FATAL_ERROR "WITH_NCCL=ON requires NCCL headers and library")
    endif()

    if(_DAEDALUS_NCCL_ENABLED)
        message(STATUS "NCCL include: ${NCCL_INCLUDE_DIR}")
        message(STATUS "NCCL library: ${NCCL_LIBRARY}")
        target_include_directories(daedalus PUBLIC ${NCCL_INCLUDE_DIR})
        target_link_libraries(daedalus PUBLIC ${NCCL_LIBRARY})
        target_compile_definitions(daedalus PUBLIC WITH_NCCL)
        message(STATUS "NCCL support enabled")
    elseif(_DAEDALUS_WITH_NCCL STREQUAL "AUTO")
        message(STATUS "NCCL auto-detect: headers/library not found; building without NCCL")
    endif()
    message(STATUS "CUDA support enabled")
else()
    if(_DAEDALUS_WITH_NCCL STREQUAL "ON")
        message(FATAL_ERROR "WITH_NCCL=ON requires WITH_CUDA=ON")
    endif()
    if(_DAEDALUS_WITH_NCCL STREQUAL "AUTO")
        message(STATUS "NCCL auto-detect: skipped because CUDA is disabled")
    endif()
    message(STATUS "CUDA support disabled")
endif()

# ---- GoogleTest C++ tests (skipped during pip/scikit-build-core installs) ----
if(NOT SKBUILD)
    # On Windows/MSVC the system GTest may come from an incompatible toolchain
    # (e.g. MSYS2/MinGW). Make it optional so a missing or incompatible GTest
    # just skips the C++ test targets rather than breaking the whole build.
    find_package(GTest QUIET)
    if(GTest_FOUND AND NOT MSVC)
        enable_testing()

        add_executable(test_tensor tests/cpp/test_tensor.cpp)
        add_executable(test_ops_binary tests/cpp/test_ops_binary.cpp)
        add_executable(test_ops_shape tests/cpp/test_ops_shape.cpp)
        add_executable(test_ops_reduce tests/cpp/test_ops_reduce.cpp)
        add_executable(test_ops_unary tests/cpp/test_ops_unary.cpp)
        add_executable(test_ops_to tests/cpp/test_ops_to.cpp)
        add_executable(test_ops_matmul tests/cpp/test_ops_matmul.cpp)
        add_executable(test_indexing tests/cpp/test_indexing.cpp)

        target_link_libraries(test_tensor PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_binary PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_shape PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_reduce PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_unary PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_to PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_ops_matmul PRIVATE daedalus GTest::gtest GTest::gtest_main)
        target_link_libraries(test_indexing PRIVATE daedalus GTest::gtest GTest::gtest_main)

        add_test(NAME test_tensor COMMAND test_tensor)
        add_test(NAME test_ops_binary COMMAND test_ops_binary)
        add_test(NAME test_ops_shape COMMAND test_ops_shape)
        add_test(NAME test_ops_reduce COMMAND test_ops_reduce)
        add_test(NAME test_ops_unary COMMAND test_ops_unary)
        add_test(NAME test_ops_to COMMAND test_ops_to)
        add_test(NAME test_ops_matmul COMMAND test_ops_matmul)
        add_test(NAME test_indexing COMMAND test_indexing)
    endif()
endif()

# ---- PyBind11 Python bindings ----
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)

if(BUILD_PYTHON_BINDINGS)
    # Locate pybind11 via the pip-installed copy, then fall back to system.
    execute_process(
        COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE _pybind11_cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _pybind11_result
    )
    if(_pybind11_result EQUAL 0)
        find_package(pybind11 CONFIG REQUIRED HINTS "${_pybind11_cmake_dir}")
    else()
        find_package(pybind11 CONFIG REQUIRED)
    endif()

    pybind11_add_module(_C
        bindings/module.cpp
        bindings/tensor_bindings.cpp
        bindings/ops_bindings.cpp
        bindings/dtype_bindings.cpp
        bindings/device_bindings.cpp
        bindings/nccl_bindings.cpp
    )
    target_link_libraries(_C PRIVATE daedalus)

    if(SKBUILD)
        # scikit-build-core uses install() to place the extension at daedalus/_C.*.so.
        install(TARGETS _C DESTINATION daedalus)
    else()
        # Plain cmake workflow: place extension in build/daedalus/ for PYTHONPATH=build use.
        # $<1:...> is a generator expression that evaluates to its argument unchanged,
        # preventing multi-config generators (MSVC) from appending a config subdirectory.
        set_target_properties(_C PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/daedalus>"
            RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/daedalus>"
        )
        configure_file(
            "${CMAKE_SOURCE_DIR}/python/daedalus/__init__.py"
            "${CMAKE_BINARY_DIR}/daedalus/__init__.py"
            COPYONLY
        )
    endif()
endif()
