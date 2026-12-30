# The CPU test server: g9-server's own HTTP code with a scripted engine (fake_engine.h) and no GPU library. A project of its
# own, so the shipped build never sees it. Build with tests/testbed/build.sh.
cmake_minimum_required(VERSION 3.21)
project(ruby_testbed LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O1")
set(CMAKE_CXX_FLAGS_RELEASE "-O1")   # asserts stay on
get_filename_component(R ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
set(LCPP ${R}/third_party/llama.cpp)
foreach(o BUILD_SHARED_LIBS LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_OPENSSL MTMD_VIDEO GGML_LLAMAFILE)
    set(${o} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
add_subdirectory(${LCPP} ${CMAKE_BINARY_DIR}/lcpp EXCLUDE_FROM_ALL)
find_package(OpenMP REQUIRED)

add_executable(g9-testbed fake_server.cpp
    ${R}/src/core/gguf_file.cpp ${R}/src/core/adapter.cpp ${R}/src/core/adapter_stack.cpp ${R}/src/core/config.cpp ${R}/src/core/fit.cpp ${R}/src/core/mtp_head.cpp ${R}/src/core/planner.cpp ${R}/src/core/repack.cpp ${R}/src/models/nemochonk/nemochonk_config.cpp ${R}/src/models/gemma4/gemma4_config.cpp
    ${R}/src/text/text.cpp ${R}/src/text/vision.cpp ${R}/src/text/video.cpp ${R}/src/text/glimmer_chat.cpp ${R}/src/text/glimmer_vision.cpp)
add_executable(g9-grammar-test EXCLUDE_FROM_ALL ${R}/tools/g9-grammar-test.cpp ${R}/src/text/text.cpp)
target_link_libraries(g9-grammar-test PRIVATE llama-common)
target_include_directories(g9-grammar-test PRIVATE ${R}/src/text ${R}/tools)
target_include_directories(g9-testbed PRIVATE shim ${R}/tools ${R}/src/core ${R}/src/kernels ${R}/src/models/qwen3.8-27b
    ${R}/src/models/qwen4-35b-a3b ${R}/src/models/inkling-2-mini ${R}/src/models/flint ${R}/src/models/qwen3-embed
    ${R}/src/models/muse-glimmer ${R}/src/models/nemotron-cascade3 ${R}/src/models/nemochonk ${R}/src/models/gemma4 ${R}/src/models/clef ${R}/src/text ${LCPP}/ggml/include ${LCPP}/include ${LCPP}/common ${LCPP}/tools/mtmd
    ${LCPP}/vendor ${LCPP}/vendor/cpp-httplib)
target_link_libraries(g9-testbed PRIVATE llama-common llama ggml ggml-base mtmd cpp-httplib vendor::hash OpenMP::OpenMP_CXX)
# The GPU engines are compiled (they are in g9-server.cpp) but never made: their kernels stay undefined, and a call to one
# would stop the program at address 0.
target_compile_options(g9-testbed PRIVATE -fno-pie -w)
target_link_options(g9-testbed PRIVATE -no-pie -Wl,--unresolved-symbols=ignore-all)
# the WebSocket smoke module's client, where that feature is in the tree
if (EXISTS ${R}/tests/api81_ws_cpu.cpp)
    add_executable(g9-responses-ws-test ${R}/tests/api81_ws_cpu.cpp)
    target_link_libraries(g9-responses-ws-test PRIVATE cpp-httplib)
    target_include_directories(g9-responses-ws-test PRIVATE ${R}/tools ${LCPP}/vendor ${LCPP}/vendor/cpp-httplib)
endif()
# Responses compaction needs libcrypto. Without its development files: the headers that come with Node.js (same major
# version, plain EVP calls) and the installed library. Neither: compaction answers 501 and its module fails.
if (EXISTS ${R}/tools/responses-compact.h)
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if (TARGET OpenSSL::Crypto)
        target_link_libraries(g9-testbed PRIVATE OpenSSL::Crypto)
        target_compile_definitions(g9-testbed PRIVATE G9_COMPACTION_OPENSSL)
    else()
        find_path(NODE_SSL openssl/evp.h PATHS $ENV{HOME}/.local/opt/node/include/node /usr/include/node /usr/local/include/node NO_DEFAULT_PATH)
        find_library(CRYPTO3 NAMES libcrypto.so.3)
        if (NODE_SSL AND CRYPTO3)
            target_compile_options(g9-testbed PRIVATE "SHELL:-idirafter ${NODE_SSL}")
            target_link_libraries(g9-testbed PRIVATE ${CRYPTO3})
            target_compile_definitions(g9-testbed PRIVATE G9_COMPACTION_OPENSSL)
        endif()
    endif()
endif()
