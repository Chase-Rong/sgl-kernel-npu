cmake_minimum_required(VERSION 3.20)
project(sgl_fsa_extension LANGUAGES CXX)

include(../common/host.cmake)
find_package(OpenMP REQUIRED COMPONENTS CXX)
ascendc_library(fsa_shared_kernel STATIC external_plan_warmup_kernel.cpp)
ascendc_library(fsa_planner_kernel STATIC planner_prepare_kernel.cpp)
ascendc_library(fsa_resident_kernel STATIC resident_lifecycle_kernel.cpp)
ascendc_compile_options(fsa_planner_kernel PRIVATE --cce-auto-sync=off
    "SHELL:-mllvm -cce-vf-remove-membar=false" "SHELL:-mllvm -cce-aicore-hoist-movemask=false")
ascendc_compile_options(fsa_resident_kernel PRIVATE --cce-auto-sync=off
    "SHELL:-mllvm -cce-vf-remove-membar=false" "SHELL:-mllvm -cce-aicore-hoist-movemask=false")
add_library(sgl_fsa_extension SHARED registration.cpp fused_sparse_attention_overlap.cpp)
set(FSA_CONFIGURED_DIR "${CMAKE_CURRENT_BINARY_DIR}/configured")
add_custom_command(
    OUTPUT "${FSA_CONFIGURED_DIR}/configured_planner.cpp" "${FSA_CONFIGURED_DIR}/configured_planner.h"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_planner_launch.py"
        "${CMAKE_CURRENT_BINARY_DIR}" "${FSA_CONFIGURED_DIR}"
    DEPENDS fsa_planner_kernel "${CMAKE_CURRENT_SOURCE_DIR}/prepare_planner_launch.py"
    VERBATIM)
target_sources(sgl_fsa_extension PRIVATE planner_prepare.cpp "${FSA_CONFIGURED_DIR}/configured_planner.cpp")
add_custom_command(
    OUTPUT "${FSA_CONFIGURED_DIR}/configured_resident.cpp" "${FSA_CONFIGURED_DIR}/configured_resident.h"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_resident_launch.py"
        "${CMAKE_CURRENT_BINARY_DIR}" "${FSA_CONFIGURED_DIR}"
    DEPENDS fsa_resident_kernel "${CMAKE_CURRENT_SOURCE_DIR}/prepare_resident_launch.py"
    VERBATIM)
target_sources(sgl_fsa_extension PRIVATE resident_lifecycle.cpp shared_execution_adapter.cpp "${FSA_CONFIGURED_DIR}/configured_resident.cpp")
set_target_properties(sgl_fsa_extension PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON SKIP_BUILD_RPATH ON INSTALL_RPATH "")
target_include_directories(sgl_fsa_extension PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${FSA_CONFIGURED_DIR}"
    "${ASCEND_CANN_PACKAGE_PATH}/include/op_common")
target_link_libraries(sgl_fsa_extension PRIVATE sgl_hisparse_host fsa_shared_kernel fsa_planner_kernel
    fsa_resident_kernel OpenMP::OpenMP_CXX tiling_api platform Python3::Python)
