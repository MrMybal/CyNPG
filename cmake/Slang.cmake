get_target_property(_cynnl_public cynnl_core CYNNL_PUBLIC_SLANG_DIR)
if(NOT _cynnl_public)
    set(_cynnl_public "${CYNNL_DIR}/shaders/public")
endif()
set(CYNPG_CYNNL_SLANG_DIR "${_cynnl_public}")
set(CYNPG_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public" CACHE PATH "CyNPG public Slang module directory")
set(CYNPG_SHADER_DIR "${PROJECT_BINARY_DIR}/generated" CACHE INTERNAL "Embedded shader directory")
file(MAKE_DIRECTORY "${CYNPG_SHADER_DIR}")
file(GLOB _cynpg_slang_deps CONFIGURE_DEPENDS "${CYNPG_PUBLIC_SLANG_DIR}/*.slang" "${CYNPG_CYNNL_SLANG_DIR}/*.slang")
function(cynpg_shader name source entry)
    set(output "${CYNPG_SHADER_DIR}/${name}.hpp")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CYNNL_SLANGC}" "${source}" -target spirv -profile spirv_1_6 -entry "${entry}" -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
            -I "${CYNPG_PUBLIC_SLANG_DIR}" -I "${CYNPG_CYNNL_SLANG_DIR}" ${ARGN} -o "${CYNPG_SHADER_DIR}/${name}.spv"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CYNPG_SHADER_DIR}/${name}.spv" "-DOUTPUT=${output}" "-DSYMBOL=${name}" -P "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
        DEPENDS "${source}" ${_cynpg_slang_deps} "${PROJECT_SOURCE_DIR}/cmake/EmbedSpv.cmake" VERBATIM)
    set_property(GLOBAL APPEND PROPERTY CYNPG_SHADER_HEADERS "${output}")
endfunction()
