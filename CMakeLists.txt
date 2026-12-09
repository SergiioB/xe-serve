cmake_minimum_required(VERSION 3.20)
project(xe_serve VERSION 0.12.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(XE_SERVE_SOURCES
    src/l0_runtime.cpp
    src/safetensors.cpp
    src/checkpoint_inspect.cpp
    src/tokenizer.cpp
    src/http_server.cpp
    src/structured_output.cpp
    src/gemma4_model.cpp
    src/gemma4_dflash.cpp
    src/gemma4_mtp.cpp
    src/llama_model.cpp
    src/qwen3_hybrid_model.cpp
    src/qwen3_dflash2.cpp
    src/qwen4_model.cpp
    src/qwen4_vision.cpp
    src/qwen4_dflash2.cpp
    src/inkling2_model.cpp
    src/inkling2_dspark.cpp
    src/main.cpp
)

add_executable(xe-serve ${XE_SERVE_SOURCES})
target_include_directories(xe-serve PRIVATE src)

if(MSVC)
    # Windows: MSVC + Intel Level Zero SDK (ze_loader.lib).  The loader DLL ships with the
    # Intel graphics driver in C:\Windows\System32.
    set(LEVEL_ZERO_ROOT "C:/Program Files/LevelZeroSDK/1.33.1" CACHE PATH "Intel Level Zero SDK root")
    find_path(LEVEL_ZERO_INCLUDE_DIR
        NAMES level_zero/ze_api.h
        HINTS "${LEVEL_ZERO_ROOT}/include" "$ENV{LEVEL_ZERO_ROOT}/include"
        REQUIRED)
    find_library(ZE_LOADER_LIB
        NAMES ze_loader ze_loader.lib
        HINTS "${LEVEL_ZERO_ROOT}/lib" "$ENV{LEVEL_ZERO_ROOT}/lib"
        REQUIRED)

    target_include_directories(xe-serve PRIVATE "${LEVEL_ZERO_INCLUDE_DIR}")
    # /O2 only for Release: an unconditional /O2 collides with the Debug default /RTC1 (D8016).
    target_compile_options(xe-serve PRIVATE
        $<$<CONFIG:Release>:/O2>
        /W3 /MP /EHsc /utf-8 /bigobj /Zc:__cplusplus /permissive-)
    target_compile_definitions(xe-serve PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
        UNICODE=0
    )
    target_link_libraries(xe-serve PRIVATE "${ZE_LOADER_LIB}" ws2_32)
else()
    find_package(Threads REQUIRED)
    target_compile_options(xe-serve PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(xe-serve PRIVATE ze_loader Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen3_tp_gpu.cpp")
    add_executable(test_qwen3_tp_gpu EXCLUDE_FROM_ALL
        tests/test_qwen3_tp_gpu.cpp
        src/qwen3_hybrid_model.cpp
        src/qwen4_model.cpp
        src/safetensors.cpp
        src/l0_runtime.cpp
    )
    target_include_directories(test_qwen3_tp_gpu PRIVATE src)
    if(MSVC)
        target_include_directories(test_qwen3_tp_gpu PRIVATE "${LEVEL_ZERO_INCLUDE_DIR}")
        target_compile_options(test_qwen3_tp_gpu PRIVATE
            $<$<CONFIG:Release>:/O2>
            /W3 /MP /EHsc /utf-8 /bigobj /Zc:__cplusplus /permissive-)
        target_compile_definitions(test_qwen3_tp_gpu PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS UNICODE=0)
        target_link_libraries(test_qwen3_tp_gpu PRIVATE "${ZE_LOADER_LIB}" ws2_32)
    else()
        find_package(Threads REQUIRED)
        target_compile_options(test_qwen3_tp_gpu PRIVATE -O3 -Wall -Wextra)
        target_link_libraries(test_qwen3_tp_gpu PRIVATE ze_loader Threads::Threads)
    endif()
endif()

# CPU-only unit test for runtime PEFT LoRA loading/validation/reference math (no GPU, no Level Zero).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_lora_cpu.cpp")
    add_executable(test_qwen4_lora_cpu EXCLUDE_FROM_ALL
        tests/test_qwen4_lora_cpu.cpp
        src/safetensors.cpp
    )
    target_include_directories(test_qwen4_lora_cpu PRIVATE src)
    target_compile_options(test_qwen4_lora_cpu PRIVATE -O2 -Wall -Wextra)
    target_compile_definitions(test_qwen4_lora_cpu PRIVATE XE_SAFETENSORS_CPU_ONLY)
endif()
