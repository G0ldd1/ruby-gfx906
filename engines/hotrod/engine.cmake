# hotrod, the fast Qwen4-35B-A3B engine (README.md here). Its own copy of the Ruby code it was tuned on is hidden inside one object, so nothing
# in it meets the Ruby around it. Rank 0: it runs only with --engine hotrod. -DG9_HOTROD=OFF leaves it out of the build.
option(G9_HOTROD "hotrod, the fast Qwen4 engine (--engine hotrod)" ON)
if (G9_HOTROD AND TARGET g9-server)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(Q4D ${CMAKE_CURRENT_LIST_DIR})
    set(Q4B ${CMAKE_CURRENT_BINARY_DIR}/hotrod)
    set(Q4O)
    function(q4_objects mode)
        foreach(s ${ARGN})
            string(REGEX REPLACE "[/.]" "_" n ${s})
            add_custom_command(OUTPUT ${Q4B}/${n}.o DEPFILE ${Q4B}/${n}.d DEPENDS ${Q4D}/${s} ${Q4D}/build.py ${Q4D}/code_fetch.py
                COMMAND ${Python3_EXECUTABLE} ${Q4D}/build.py obj ${Q4B}/${n}.o ${s} ${mode} COMMENT "hotrod: ${s}" VERBATIM)
            set(Q4O ${Q4O} ${Q4B}/${n}.o)
        endforeach()
        set(Q4O ${Q4O} PARENT_SCOPE)
    endfunction()
    q4_objects(fetch fast/qwen35.hip fast/stage.hip fast/mixjoin.hip fast/exjoin.hip fast/rerank245.hip fast/short330.hip fast/ext/mac80/panel.hip
        fast/ext/grid60/grid60.hip fast/ext/attn15/grid8.hip fast/ext/k/mv_qgrid.hip fast/ext/q2/qgrid_pad.hip fast/ext/m/qwen4_r25.hip)
    q4_objects(hip fast/ext/pf/gemm.hip fast/ext/pf/mv_tail4.hip fast/place.cpp ruby/src/core/device.hip ruby/src/core/dgraph.hip
        ruby/src/models/qwen4-35b-a3b/dflash2.hip ruby/src/models/flint/flint.hip ruby/src/kernels/draft_short.hip)
    q4_objects(exact ruby/src/kernels/mv.hip ruby/src/kernels/mv_kq.hip ruby/src/kernels/mv_r19.hip ruby/src/kernels/mv_share.hip)
    q4_objects(cpp plug/q4plug.cpp fast/glue.cpp fast/ple.cpp ruby/src/core/config.cpp ruby/src/core/fit.cpp ruby/src/core/gguf_file.cpp
        ruby/src/core/mtp_head.cpp ruby/src/core/repack.cpp)
    add_custom_command(OUTPUT ${Q4B}/q4fast.o DEPENDS ${Q4O} ${Q4D}/build.py
        COMMAND ${Python3_EXECUTABLE} ${Q4D}/build.py join ${Q4B}/q4fast.o ${Q4O} COMMENT "hotrod: joined" VERBATIM)
    add_custom_target(hotrod DEPENDS ${Q4B}/q4fast.o)   # a target of its own: it compiles beside the rest, not after it
    add_dependencies(g9-server hotrod)
    target_sources(g9-server PRIVATE ${Q4D}/register.cpp)
    target_link_libraries(g9-server PRIVATE ${Q4B}/q4fast.o)
    set_target_properties(g9-server PROPERTIES LINK_DEPENDS ${Q4B}/q4fast.o)
endif()
