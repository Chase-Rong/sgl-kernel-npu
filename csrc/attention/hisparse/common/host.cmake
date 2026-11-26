# Build the shared host-registration code into the selected backend DSO so
# validation, DMA and allocation all see the same process-local mappings.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(SOC_VERSION "Ascend950DT_9582" CACHE STRING "Exact target SoC")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN root")
set(ASCEND_DRIVER_PATH "/usr/local/Ascend/driver" CACHE PATH "Ascend driver headers and libraries")

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import pathlib,torch,torch_npu; print(pathlib.Path(torch.__file__).parent); print(pathlib.Path(torch_npu.__file__).parent); print(int(torch.compiled_with_cxx11_abi()))"
    OUTPUT_VARIABLE torch_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" torch_paths "${torch_paths}")
list(GET torch_paths 0 torch_root)
list(GET torch_paths 1 torch_npu_root)
list(GET torch_paths 2 torch_cxx11_abi)
list(APPEND CMAKE_PREFIX_PATH "${torch_root}/share/cmake")
find_package(Torch REQUIRED)
file(GLOB ascendc_modules
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT ascendc_modules)
    message(FATAL_ERROR "CANN AscendC CMake module was not found")
endif()
list(GET ascendc_modules 0 ascendc_module)
include("${ascendc_module}")

set(host_dir "${CMAKE_CURRENT_LIST_DIR}")
get_filename_component(csrc "${host_dir}/../../.." ABSOLUTE)
set(offload "${csrc}/sparsity_driven_kv_offload")
ascendc_library(hisparse_unidex_kernel STATIC "${offload}/unidex_copy/op_kernel/unidex_copy_kernel.cpp")
ascendc_include_directories(hisparse_unidex_kernel PRIVATE "${csrc}/utils/kernel")

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/version.h" "#pragma once\n")
add_library(sgl_hisparse_host OBJECT
    "${host_dir}/registration.cpp" "${host_dir}/external_host_mapping.cpp" "${host_dir}/prefill_dma.cpp"
    "${offload}/shm_allocator/shm_allocator.cpp" "${offload}/shm_allocator/shm_allocator_op.cpp"
    "${offload}/unidex_copy/op_host/unidex_copy.cpp")
set_target_properties(sgl_hisparse_host PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(sgl_hisparse_host PUBLIC _GLIBCXX_USE_CXX11_ABI=${torch_cxx11_abi})
target_include_directories(sgl_hisparse_host PUBLIC
    "${host_dir}" "${CMAKE_CURRENT_BINARY_DIR}" "${csrc}" "${csrc}/utils"
    "${torch_npu_root}/include" "${torch_npu_root}/include/third_party/acl/inc"
    "${ASCEND_CANN_PACKAGE_PATH}/include" "${ASCEND_DRIVER_PATH}/include" ${Python3_INCLUDE_DIRS})
target_link_directories(sgl_hisparse_host PUBLIC "${torch_npu_root}/lib"
    "${ASCEND_CANN_PACKAGE_PATH}/lib64" "${ASCEND_DRIVER_PATH}/lib64/driver")
target_link_libraries(sgl_hisparse_host PUBLIC hisparse_unidex_kernel ${TORCH_LIBRARIES} torch_npu ascendcl ascend_hal dl)
