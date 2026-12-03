cmake_minimum_required(VERSION 3.24)
project(inkling_output_contracts LANGUAGES C CXX)

if(NOT EXISTS "${LCB_PREPARED_SOURCE}/include/llama.h")
    message(FATAL_ERROR "LCB_PREPARED_SOURCE must select a prepared llama.cpp tree")
endif()

set(CMAKE_CXX_STANDARD 17)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(option BUILD_COMMON BUILD_TESTS BUILD_TOOLS BUILD_EXAMPLES BUILD_SERVER BUILD_APP BUILD_MTMD OPENSSL)
    set(LLAMA_${option} OFF CACHE BOOL "" FORCE)
endforeach()
foreach(option NATIVE METAL ACCELERATE OPENMP BLAS BUILD_TESTS BUILD_EXAMPLES)
    set(GGML_${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(GGML_CPU ON CACHE BOOL "" FORCE)
add_subdirectory("${LCB_PREPARED_SOURCE}" llama EXCLUDE_FROM_ALL)

add_executable(inkling-output model.cpp)
target_include_directories(inkling-output PRIVATE "${LCB_PREPARED_SOURCE}/src"
    "${LCB_PREPARED_SOURCE}/common" "${LCB_PREPARED_SOURCE}/tests")
# Drop the unused entry point of the upstream synthetic model producer.
target_compile_options(inkling-output PRIVATE -ffunction-sections -fdata-sections)
target_link_options(inkling-output PRIVATE -Wl,--gc-sections)
target_link_libraries(inkling-output PRIVATE llama ggml-cpu)

enable_testing()
add_test(NAME inkling-output COMMAND inkling-output)
