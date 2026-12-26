cmake_minimum_required(VERSION 3.21)
project(g9 LANGUAGES C CXX HIP)

# g9: a gfx906 (MI50) inference engine. Our own GPU code; vendored llama.cpp provides the GGUF reader,
# the reference dequantisers (the correctness oracle), the tokenizer, chat templates and the sampler.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_HIP_ARCHITECTURES gfx906)
list(GET CMAKE_HIP_ARCHITECTURES 0 G9_KERNEL_ARCH)
add_compile_definitions(G9_KERNEL_TARGET="${G9_KERNEL_ARCH}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- vendored llama.cpp (optional HIP vision encoder) ----
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD      ON  CACHE BOOL "" FORCE)   # image input: the mmproj encoder
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS    OFF CACHE BOOL "" FORCE)
set(GGML_CUDA             OFF CACHE BOOL "" FORCE)
# RUBY_PORTABLE=ON (the published Docker image): the CPU parts (tokenizer, sampler, image encoder) for any x86-64
# CPU with AVX (Sandy Bridge / Bulldozer and newer). OFF (default): tuned for the CPU that builds it.
option(RUBY_PORTABLE "CPU parts for any x86-64 CPU with AVX instead of -march=native" OFF)
if (RUBY_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(f SSE42 AVX)
        set(GGML_${f} ON CACHE BOOL "" FORCE)
    endforeach()
    foreach(f AVX2 AVX_VNNI BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
        set(GGML_${f} OFF CACHE BOOL "" FORCE)
    endforeach()
else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()
set(GGML_OPENMP           ON  CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

set(LCPP ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)

# ---- our library ----
set(G9_SOURCES src/core/gguf_file.cpp src/core/config.cpp src/core/repack.cpp src/core/fit.cpp src/core/mtp_head.cpp
    src/models/nemochonk/nemochonk_config.cpp)
foreach(f src/models/nemotron-cascade3/cascade.hip src/core/planner.cpp src/core/ckpt.cpp src/core/device.hip src/core/dgraph.hip src/kernels/mv.hip src/kernels/gemm.hip src/kernels/muse_attn_fused.hip src/core/model.cpp
          src/models/qwen3.8-27b/qwen35.hip src/models/muse-glimmer/muse_spec.hip src/models/inkling-2-mini/inkling.hip
          src/models/qwen3-embed/embed.hip src/models/muse-glimmer/muse_diag.hip
           src/models/muse-glimmer/muse_qknorm.hip src/models/muse-glimmer/muse_block.hip
           src/models/muse-glimmer/muse_greedy_select.hip
           src/models/muse-glimmer/muse_dflash_bind.cpp
           src/models/nemochonk/nemochonk.hip)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
        list(APPEND G9_SOURCES ${f})
    endif()
endforeach()
find_package(OpenMP REQUIRED)
add_library(g9core STATIC ${G9_SOURCES})
target_include_directories(g9core PUBLIC src/core src/kernels src/models/qwen3.8-27b src/models/qwen4-35b-a3b src/models/inkling-2-mini src/models/qwen3-embed src/models/muse-glimmer src/models/nemochonk src/text ${LCPP}/ggml/include ${LCPP}/include ${LCPP}/common)
target_include_directories(g9core PRIVATE ${LCPP}/ggml/src ${LCPP}/ggml/src/ggml-cuda)
target_compile_definitions(g9core PRIVATE $<$<COMPILE_LANGUAGE:HIP>:GGML_USE_HIP>)
target_compile_options(g9core PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-function -Wno-pass-failed>)
# no fma contraction in the matvecs: fast and generic kernels must give bit-identical results
set_source_files_properties(src/kernels/mv.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# and none in the 128-wide QK norm either: the BL-60 band is derived against a stated arithmetic order,
# so contraction must be off at the source, not discovered later in the ISA (review 49, item iii)
set_source_files_properties(src/models/muse-glimmer/muse_qknorm.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# and none in the block code either: the reference builds each weighted norm as rms_norm and then a
# separate multiply, and rotates a rope pair as two products and a sum, so a contracted form is a
# different function at the last bit. muse_block.hip names both steps; the accepted rungs in
# muse_diag.hip keep their current flags so their compared bytes do not move.
set_source_files_properties(src/models/muse-glimmer/muse_block.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
set_source_files_properties(src/models/muse-glimmer/muse_greedy_select.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
find_package(hip REQUIRED)
find_package(rocblas REQUIRED)   # prefill GEMM (gemm.hip)
target_link_libraries(g9core PUBLIC ggml-base ggml llama hip::host roc::rocblas OpenMP::OpenMP_CXX)

# text side (tokenizer, templates, sampler) needs llama-common
add_library(g9text STATIC src/text/text.cpp src/text/vision.cpp src/text/video.cpp)
target_link_libraries(g9text PUBLIC g9core llama-common mtmd)
target_link_libraries(g9text PRIVATE vendor::hash)   # video ids: SHA-256 of the file
if (MTMD_VIDEO)   # mtmd's ffmpeg decoder is built: video input (src/text/video.cpp)
    target_compile_definitions(g9text PRIVATE G9_VIDEO)
endif()
target_include_directories(g9text PUBLIC ${LCPP}/tools/mtmd)

function(g9_tool name)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/${name}.cpp)
        add_executable(${name} tools/${name}.cpp)
        target_link_libraries(${name} PRIVATE g9core ${ARGN})
        set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endif()
endfunction()

g9_tool(g9-info)
g9_tool(g9-device)
g9_tool(g9-loader-test)   # CPU only: crafted / truncated / corrupted GGUF headers, split parts, load checks (tests/lib.sh UNIT)
g9_tool(g9-ggufscan llama-common vendor::hash)   # CPU only: the common GGUF validation policy standalone (tests/gguf_scan.py)
g9_tool(g9-device-test)   # the device eligibility rule and the record's failure paths (no model needed)
g9_tool(g9-nemochonk-test g9text)
g9_tool(g9-fit-test)   # the per-position cache charge shared by the fit plan and the DSA case (no GPU needed)
g9_tool(g9-checkpoint-test)
g9_tool(g9-repack-test)
g9_tool(g9-mvtest)
g9_tool(g9-dqtest)
g9_tool(g9-iq-skinny-test)
g9_tool(g9-q2route)   # the Q2_0 prefill route, per tensor, compared in full (no model needed for --synthetic)
g9_tool(g9-kvtest)   # BL-115: the bounded f16 KV cache against its published-rule expectations (synthetic, no model)
g9_tool(g9-cptest)   # BL-115: the bounded chunked-prefill schedule and byte accounting against published-rule literals (host-only, no model, no card)
g9_tool(g9-kv52test)   # BL-115/M176-S07: the all-layer 39+13 pattern walk at the real window - seam, second wrap, floor, accounting (device rows, no model)
g9_tool(g9-kvq8test)   # BL-116: the quantized (`q8_0`) KV planes - selection, per-plane admission, and every packed byte compared against the accepted codec (synthetic, no model)
g9_tool(g9-greedsel-test)
g9_tool(g9-muse-spec-test g9text)
g9_tool(g9-muse-attn)   # Muse DFlash-2 attention failure recovery and staging quarantine
g9_tool(g9-muse-attn-num)   # numerical parity for the Muse attention component against a double-precision CPU reference; --cpu validates the oracle with no GPU and no model
g9_tool(g9-muse-dflash-bind)   # sidecar binding check and VRAM charge of one drafter-target pair (metadata only, no card)
g9_tool(g9-kld llama-common)
g9_tool(g9-gen g9text)
g9_tool(g9-cascade3-test g9text)
g9_tool(g9-muse-diag)   # the parity ladder on its own; the generation path's two opt-ins are g9-gen --muse-greedy and g9-server --experimental-muse
g9_tool(g9-muse-graph-test)
g9_tool(g9-muse-fused-attn-test)
g9_tool(g9-muse-prefix-test)
g9_tool(g9-vbench g9text)   # check passes of 1 .. 8 columns: ms a pass, logits against decode()
g9_tool(g9-inkbatch-test g9text)   # Inkling slots: decode_batch vs solo decode, batch speed
g9_tool(g9-lab g9text)   # live kernel-swap bench (interposes hipLaunchKernel in this binary only; scripts/lab.sh)
if (TARGET g9-lab)
    target_link_libraries(g9-lab PRIVATE ${CMAKE_DL_LIBS})
endif()
g9_tool(g9-vkld g9text)   # image input quality gate vs llama.cpp (CPU reference)
g9_tool(g9-video-test g9text)   # video layout + encoder rows vs llama.cpp mtmd (CPU)
g9_tool(g9-server g9text cpp-httplib)
if (TARGET g9-server)
    target_include_directories(g9-server PRIVATE ${LCPP}/vendor ${LCPP}/vendor/cpp-httplib)
endif()
# Image identity regression on the device and host checkpoint stores.
add_executable(g9-ckpt-image-test EXCLUDE_FROM_ALL tools/g9-ckpt-image-test.cpp)
target_link_libraries(g9-ckpt-image-test PRIVATE g9core)
set_target_properties(g9-ckpt-image-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only (no GPU, no weights): Text::inkling_parse tool calls + the Inkling template's tool rendering
add_executable(g9-inktools-test EXCLUDE_FROM_ALL tools/g9-inktools-test.cpp src/text/text.cpp)
target_link_libraries(g9-inktools-test PRIVATE llama-common)
target_include_directories(g9-inktools-test PRIVATE src/text)
set_target_properties(g9-inktools-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-stream-test EXCLUDE_FROM_ALL tools/g9-stream-test.cpp)
target_link_libraries(g9-stream-test PRIVATE llama-common)
set_target_properties(g9-stream-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-inkstream-test EXCLUDE_FROM_ALL tools/g9-inkstream-test.cpp src/text/text.cpp)
target_link_libraries(g9-inkstream-test PRIVATE llama-common)
target_include_directories(g9-inkstream-test PRIVATE src/text)
set_target_properties(g9-inkstream-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4tools-test EXCLUDE_FROM_ALL tools/g9-q4tools-test.cpp src/text/text.cpp)
target_link_libraries(g9-q4tools-test PRIVATE llama-common)
target_include_directories(g9-q4tools-test PRIVATE src/text)
set_target_properties(g9-q4tools-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4fuzz EXCLUDE_FROM_ALL tools/g9-q4fuzz.cpp)
target_link_libraries(g9-q4fuzz PRIVATE llama-common)
set_target_properties(g9-q4fuzz PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4bool-test EXCLUDE_FROM_ALL tools/g9-q4bool-test.cpp src/text/text.cpp)
target_link_libraries(g9-q4bool-test PRIVATE llama-common)
target_include_directories(g9-q4bool-test PRIVATE src/text)
set_target_properties(g9-q4bool-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only: the Ollama / Anthropic request conversions and stream events of g9-server (tools/g9-api.h)
add_executable(g9-api-test EXCLUDE_FROM_ALL tools/g9-api-test.cpp)
target_link_libraries(g9-api-test PRIVATE llama-common)
target_include_directories(g9-api-test PRIVATE ${LCPP}/vendor)
set_target_properties(g9-api-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-grammar-test EXCLUDE_FROM_ALL tools/g9-grammar-test.cpp src/text/text.cpp)
target_link_libraries(g9-grammar-test PRIVATE llama-common)
target_include_directories(g9-grammar-test PRIVATE src/text)
set_target_properties(g9-grammar-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
