cmake_minimum_required(VERSION 3.24)
project(llama_native_contracts LANGUAGES C CXX)

enable_testing()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

foreach(required LCB_COMPILE_ROOT LCB_PREPARED_SOURCE LCB_DAWN_PACKAGE)
    if(NOT IS_DIRECTORY "${${required}}")
        message(FATAL_ERROR "${required} must select an existing source input")
    endif()
endforeach()
option(LCB_NATIVE_GPU_PROFILE "Compile the current diagnostic provider" OFF)
option(LCB_NATIVE_CPU_CONTRACTS "Run CPU-backed model, graph, and retained BF16 cases" ON)
include(support/ggml.cmake)

set(webgpu "${LCB_PREPARED_SOURCE}/ggml/src/ggml-webgpu")
function(native_contract target)
    add_executable(${target} ${ARGN} support/allocation-fault.cpp support/native-abort.cpp)
    target_compile_definitions(${target} PRIVATE __wasi__ GGML_SCHED_MAX_COPIES=4 GGML_WEBGPU_BATCH_PARAM_UPLOADS BICORE_REAL_GGML)
    if(LCB_NATIVE_GPU_PROFILE)
        target_compile_definitions(${target} PRIVATE GGML_WEBGPU_GPU_PROFILE GGML_WEBGPU_CPU_PROFILE)
    endif()
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/support" "${webgpu}")
    target_include_directories(${target} SYSTEM PRIVATE
        "${LCB_PREPARED_SOURCE}/ggml/include" "${LCB_PREPARED_SOURCE}/ggml/src"
        "${LCB_DAWN_PACKAGE}/webgpu/include" "${LCB_DAWN_PACKAGE}/webgpu_cpp/include")
    target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(${target} PRIVATE -Wl,--gc-sections -Wl,--wrap=ggml_abort)
    target_link_libraries(${target} PRIVATE ggml-base)
    add_test(NAME ${target} COMMAND ${target} "${CMAKE_CURRENT_BINARY_DIR}/${target}-shaders")
endfunction()

native_contract(webgpu-provider provider.cpp)
native_contract(webgpu-transfer transfer.cpp)
if(LCB_NATIVE_GPU_PROFILE)
    target_sources(webgpu-transfer PRIVATE
        "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/diagnostics/webgpu-q8-diagnostic.cpp")
    target_compile_definitions(webgpu-transfer PRIVATE LCB_WEBGPU_Q8_DIAGNOSTIC=1)
    add_executable(grammar-rank-observation grammar-rank-observation.cpp)
    target_include_directories(grammar-rank-observation PRIVATE
        "${LCB_PREPARED_SOURCE}/src" "${LCB_PREPARED_SOURCE}/include" "${LCB_PREPARED_SOURCE}/ggml/include")
    add_test(NAME grammar-rank-observation COMMAND grammar-rank-observation)
endif()
native_contract(webgpu-readback readback.cpp)
target_compile_definitions(webgpu-readback PRIVATE __EMSCRIPTEN__)
# These fixtures each include the full WebGPU implementation. Keep their
# compiler peaks separate while allowing the CPU fixtures to build in parallel.
set_property(GLOBAL APPEND PROPERTY JOB_POOLS lcb_full_webgpu_compile=1)
set_target_properties(webgpu-provider webgpu-transfer webgpu-readback PROPERTIES
    JOB_POOL_COMPILE lcb_full_webgpu_compile)
if(NOT LCB_NATIVE_GPU_PROFILE)
    native_contract(hc-admission hc-admission.cpp)
    add_executable(qwen4-pair-backoff qwen4-pair-backoff.cpp)
    target_include_directories(qwen4-pair-backoff PRIVATE
        "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/qwen4-pair/src"
        "${LCB_PREPARED_SOURCE}/include" "${LCB_PREPARED_SOURCE}/ggml/include")
    add_test(NAME qwen4-pair-backoff COMMAND qwen4-pair-backoff)
    add_executable(qwen4-projection-reuse qwen4-projection-reuse.cpp)
    target_include_directories(qwen4-projection-reuse PRIVATE
        "${LCB_PREPARED_SOURCE}/src" "${LCB_PREPARED_SOURCE}/include" "${LCB_PREPARED_SOURCE}/ggml/include")
    add_test(NAME qwen4-projection-reuse COMMAND qwen4-projection-reuse)
endif()

if(LCB_NATIVE_CPU_CONTRACTS)
    # The real private class and complete prepared TU have one declaration universe.
    # Only external ggml backend/scheduler calls are replaced by the owned fixture.
    add_executable(mtmd-ownership mtmd-ownership.cpp support/allocation-fault.cpp
        "${LCB_PREPARED_SOURCE}/tools/mtmd/mtmd-subcontext.cpp")
    target_include_directories(mtmd-ownership PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LCB_PREPARED_SOURCE}/tools/mtmd" "${LCB_PREPARED_SOURCE}/ggml/include"
        "${LCB_PREPARED_SOURCE}/ggml/src" "${LCB_PREPARED_SOURCE}/include"
        "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/vision")
    target_compile_definitions(mtmd-ownership PRIVATE LCB_MTMD_WEBGPU_BF16_RUNTIME=0)
    target_compile_options(mtmd-ownership PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(mtmd-ownership PRIVATE -Wl,--gc-sections)
    add_test(NAME mtmd-ownership COMMAND mtmd-ownership)
    add_executable(mtmd-upload mtmd-upload.cpp)
    target_include_directories(mtmd-upload PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LCB_PREPARED_SOURCE}/tools/mtmd" "${LCB_PREPARED_SOURCE}/ggml/include"
        "${LCB_PREPARED_SOURCE}/ggml/src" "${LCB_PREPARED_SOURCE}/include"
        "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/vision")
    add_test(NAME mtmd-upload COMMAND mtmd-upload)
    add_subdirectory(cpu)
    add_subdirectory("${LCB_COMPILE_ROOT}/tests/runtimes/llama_cpp/inkling-output" inkling-output)

    function(model_contract target implementation)
        add_executable(${target} "${target}.cpp"
            "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/abi/${implementation}.cpp")
        target_include_directories(${target} PRIVATE "${LCB_COMPILE_ROOT}/runtimes/llama-cpp/native/abi"
            "${LCB_PREPARED_SOURCE}" "${LCB_PREPARED_SOURCE}/src" "${LCB_PREPARED_SOURCE}/common"
            "${LCB_PREPARED_SOURCE}/tests")
        target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(${target} PRIVATE -Wl,--gc-sections)
        target_link_libraries(${target} PRIVATE llama ggml-cpu)
        add_test(NAME ${target} COMMAND ${target} ${ARGN})
    endfunction()
    model_contract(sequence-removal sequence-removal)
    model_contract(weight-plan webgpu-memory "${CMAKE_CURRENT_BINARY_DIR}/weight-plan.gguf")

    add_executable(sampler-grammar-greedy sampler-grammar-greedy.cpp)
    # The fixture supplies the vocabulary-only model and context outputs. Keep the real
    # vocabulary loader and sampler independent of the model's virtual memory factories.
    foreach(unit llama llama-grammar llama-vocab llama-vocab-regex llama-model-loader llama-arch llama-mmap llama-impl
            unicode unicode-data llama-moe-cache)
        target_sources(sampler-grammar-greedy PRIVATE "${LCB_PREPARED_SOURCE}/src/${unit}.cpp")
    endforeach()
    get_target_property(llama_binary_dir llama BINARY_DIR)
    target_include_directories(sampler-grammar-greedy PRIVATE "${LCB_PREPARED_SOURCE}/src"
        "${LCB_PREPARED_SOURCE}/include" "${LCB_PREPARED_SOURCE}/ggml/src" "${llama_binary_dir}")
    target_compile_definitions(sampler-grammar-greedy PRIVATE GGML_SCHED_MAX_COPIES=4)
    target_compile_options(sampler-grammar-greedy PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(sampler-grammar-greedy PRIVATE -Wl,--gc-sections)
    target_link_libraries(sampler-grammar-greedy PRIVATE ggml)
    add_test(NAME sampler-grammar-greedy COMMAND sampler-grammar-greedy
        "${LCB_PREPARED_SOURCE}/models/ggml-vocab-qwen35.gguf")
endif()
