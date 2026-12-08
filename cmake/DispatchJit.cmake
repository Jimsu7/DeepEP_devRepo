# Dispatch payloads are compiled for the selected topology. Other kernels retain their AOT build.
find_package(Torch REQUIRED)
if(NOT IS_DIRECTORY "${TORCH_NPU_PATH}/include")
    message(FATAL_ERROR "Dispatch JIT requires TORCH_NPU_PATH pointing to torch_npu")
endif()
find_library(DEEPEP_TORCH_NPU NAMES torch_npu PATHS "${TORCH_NPU_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/DeepJIT.cmake")
set(_dispatch_adapter "${CMAKE_CURRENT_LIST_DIR}/patches/dispatch-deepjit.patch")
set(_dispatch_prepare "${CMAKE_SOURCE_DIR}/scripts/jit/prepare_deepjit.py")
file(SHA256 "${_dispatch_adapter}" _dispatch_patch_id)
set(_dispatch_include "${CMAKE_BINARY_DIR}/generated/dispatch-deepjit/${_dispatch_patch_id}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_dispatch_adapter}" "${_dispatch_prepare}" ${DEEPEP_DEEPJIT_HEADERS})
execute_process(COMMAND "${Python_EXECUTABLE}" "${_dispatch_prepare}"
    "${DEEPJIT_ROOT}/include" "${_dispatch_adapter}" "${_dispatch_include}"
    COMMAND_ERROR_IS_FATAL ANY)

function(deepep_apply_dispatch_jit target)
    deepep_apply_deepjit(${target})
    target_include_directories(${target} BEFORE PRIVATE "${_dispatch_include}")
    # Keep the adapted inline/template definitions distinct from MegaMoE's upstream runtime.
    target_compile_definitions(${target} PRIVATE deep_jit=deepep_dispatch_deepjit
        DEEPEP_DISPATCH_DEEPJIT_SIGNATURE="${DEEPEP_DEEPJIT_SIGNATURE}:${_dispatch_patch_id}")
endfunction()

set_target_properties(_C PROPERTIES CXX_STANDARD 20)
target_compile_definitions(_C PRIVATE DJ_DISABLE_GIL=1)
set(_shmem_mode_header "${SHMEM_ROOT}/include/host_device/shmem_common_macros.h")
if(EXISTS "${_shmem_mode_header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shmem_mode_header}")
    file(STRINGS "${_shmem_mode_header}" _jit_dynamic_meta REGEX "^#define ACLSHMEM_DYNAMIC_META 1$")
    if(_jit_dynamic_meta)
        target_compile_definitions(_C PRIVATE DEEPEP_JIT_DYNAMIC_SHMEM=1)
    endif()
endif()
separate_arguments(_torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(_C PRIVATE ${_torch_flags} -Wno-missing-field-initializers
    -Wno-attributes -Wno-deprecated-declarations -Wno-unused-function)
target_include_directories(_C SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS}
    "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/include/third_party/acl/inc")
deepep_apply_dispatch_jit(_C)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} "${DEEPEP_TORCH_NPU}")
# Only the device sources reachable from the Dispatch entries belong in the wheel.
set(_jit_manifest "${CMAKE_CURRENT_LIST_DIR}/DispatchJitSources.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_jit_manifest}")
file(STRINGS "${_jit_manifest}" _jit_sources)
foreach(_source IN LISTS _jit_sources)
    get_filename_component(_subdir "${_source}" DIRECTORY)
    install(FILES "${CMAKE_SOURCE_DIR}/csrc/${_source}" DESTINATION "jit/${_subdir}")
endforeach()
install(FILES "${CMAKE_SOURCE_DIR}/third-party/deepseek-deepjit.LICENSE" DESTINATION jit RENAME DeepJIT.LICENSE)
