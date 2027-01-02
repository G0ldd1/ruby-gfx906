# Dory 2.0 (Nemotron-Labs-Dory2.0-4B). Ruby's own matrix kernels, a model file of its own. One object library for the server and the
# quality tool: the engine registers itself, which a static library would drop.
add_library(dory2eng OBJECT ${CMAKE_CURRENT_LIST_DIR}/dory2.hip ${CMAKE_CURRENT_LIST_DIR}/plug.cpp)
target_link_libraries(dory2eng PUBLIC g9core)
target_include_directories(dory2eng PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${LCPP}/ggml/src ${LCPP}/ggml/src/ggml-cuda)
target_compile_definitions(dory2eng PRIVATE $<$<COMPILE_LANGUAGE:HIP>:GGML_USE_HIP>)
target_compile_options(dory2eng PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off -Wno-unused-result -Wno-unused-function -Wno-pass-failed>)
foreach(t g9-server g9-kld)
    if (TARGET ${t})
        target_sources(${t} PRIVATE $<TARGET_OBJECTS:dory2eng>)
    endif()
endforeach()
