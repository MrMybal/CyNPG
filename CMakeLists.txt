cmake_minimum_required(VERSION 3.24)
project(CyNPG VERSION 0.1.0 DESCRIPTION "Cy Neural Path Guiding" LANGUAGES C CXX)

option(CYNPG_ENABLE_VULKAN "Build the Vulkan 1.3 and Slang backend" ON)
option(CYNPG_BUILD_TESTS "Build numerical and integration tests" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_BUILD_BENCHMARKS "Build the door scene benchmark" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_INSTALL "Generate install rules and the CyNPG CMake package" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyNPG targets (/WX, -Werror)" OFF)
option(CYNPG_USE_INSTALLED_CYNNL "Use find_package(CyNNL 0.3) instead of the CYNNL_DIR source tree" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL 0.3 source directory (add_subdirectory)")
get_filename_component(CYNNL_DIR "${CYNNL_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT TARGET cynnl::core)
    if(CYNPG_USE_INSTALLED_CYNNL)
        find_package(CyNNL 0.3 CONFIG REQUIRED)
    else()
        if(NOT EXISTS "${CYNNL_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "CyNNL 0.3 is required. Set -DCYNNL_DIR=/path/to/CyNNL "
                                "or -DCYNPG_USE_INSTALLED_CYNNL=ON with CMAKE_PREFIX_PATH")
        endif()
        set(CYNNL_ENABLE_VULKAN ${CYNPG_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        # An installed CyNPG package needs its CyNNL dependency installed next to it.
        set(CYNNL_INSTALL ${CYNPG_INSTALL} CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cynnl")
    endif()
endif()
# The exact API level is checked at compile time with <cynnl/version.hpp> (src/core/session.cpp).

function(cynpg_configure target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus
            $<$<BOOL:${CYNPG_WARNINGS_AS_ERRORS}>:/WX>)
        target_compile_definitions(${target} PUBLIC NOMINMAX PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic
            $<$<BOOL:${CYNPG_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
endfunction()

add_library(cynpg_core STATIC src/core/math.cpp src/core/session.cpp src/core/scene.cpp)
add_library(cynpg::core ALIAS cynpg_core)
target_include_directories(cynpg_core PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>" "$<INSTALL_INTERFACE:include>")
target_link_libraries(cynpg_core PUBLIC cynnl::core)
set_target_properties(cynpg_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynpg_configure(cynpg_core)

if(CYNPG_ENABLE_VULKAN)
    if(NOT TARGET cynnl::vk)
        message(FATAL_ERROR "The Vulkan build requires cynnl::vk (CyNNL 0.3 built with CYNNL_ENABLE_VULKAN)")
    endif()
    set(CYNPG_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public" CACHE PATH "CyNPG public Slang module directory")
    set(CYNPG_SHADER_DIR "${PROJECT_BINARY_DIR}/generated" CACHE INTERNAL "Embedded shader directory")
    file(GLOB _cynpg_slang_deps CONFIGURE_DEPENDS "${CYNPG_PUBLIC_SLANG_DIR}/*.slang")
    # One entry point -> SPIR-V -> <generated>/<name>_spv.hpp (cynpg::shaders::k<Symbol>Spv), through
    # CyNNL's own helper: slangc resolution, CyNNL public modules and depfile tracking come from CyNNL.
    function(cynpg_shader name source entry)
        cynnl_add_slang_shader(NAME ${name} SOURCE "${source}" ENTRY ${entry}
            OUTPUT_DIR "${CYNPG_SHADER_DIR}" NAMESPACE cynpg::shaders
            INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}" DEPENDS ${_cynpg_slang_deps})
        set_property(GLOBAL APPEND PROPERTY CYNPG_SHADER_HEADERS "${${name}_SPV_HEADER}")
    endfunction()
    add_subdirectory(src/vk)
endif()
if(CYNPG_BUILD_TESTS)
    enable_testing()
    add_executable(cynpg-tests-cpu tests/cpu/main.cpp)
    target_link_libraries(cynpg-tests-cpu PRIVATE cynpg::core)
    cynpg_configure(cynpg-tests-cpu)
    add_test(NAME cynpg-tests-cpu COMMAND cynpg-tests-cpu)
    if(CYNPG_ENABLE_VULKAN)
        add_subdirectory(tests/vulkan)
    endif()
endif()
if(CYNPG_BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

# Install / export: find_package(CyNPG 0.1) -> cynpg::core, cynpg::vk
#   include/cynpg/...          public headers
#   lib/                       cynpg_core, cynpg_vk (Debug: *d)
#   lib/cmake/CyNPG/           CyNPGConfig*.cmake, CyNPGTargets*.cmake
#   share/cynpg/slang/         public Slang modules (cynpg, cynpg_math, cynpg_door)
# With the CyNNL source tree (default), CyNNL is installed into the same prefix.
if(CYNPG_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    set(CYNPG_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNPG" CACHE STRING
        "Install directory of the CyNPG CMake package (relative to CMAKE_INSTALL_PREFIX)")
    set(CYNPG_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynpg/slang" CACHE STRING
        "Install directory of the public Slang modules (relative to CMAKE_INSTALL_PREFIX)")
    set(_cynpg_install_targets cynpg_core)
    set(_cynpg_cfg_vulkan FALSE)
    if(TARGET cynpg_vk)
        set(_cynpg_cfg_vulkan TRUE)
        list(APPEND _cynpg_install_targets cynpg_vk)
    endif()
    install(TARGETS ${_cynpg_install_targets}
        EXPORT CyNPGTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    set(_cynpg_header_excludes "")
    if(NOT _cynpg_cfg_vulkan)
        set(_cynpg_header_excludes PATTERN "vk" EXCLUDE)
    endif()
    install(DIRECTORY include/cynpg DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp" ${_cynpg_header_excludes})
    install(DIRECTORY shaders/public/ DESTINATION "${CYNPG_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang")
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynpg/licenses" RENAME CyNPG-LICENSE)
    install(EXPORT CyNPGTargets NAMESPACE cynpg:: FILE CyNPGTargets.cmake
        DESTINATION "${CYNPG_INSTALL_CMAKEDIR}")
    set(CYNPG_CYNNL_VERSION 0.3)
    configure_package_config_file(cmake/CyNPGConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNPGConfig.cmake"
        INSTALL_DESTINATION "${CYNPG_INSTALL_CMAKEDIR}"
        PATH_VARS CYNPG_INSTALL_SLANGDIR)
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNPGConfigVersion.cmake"
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/CyNPGConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNPGConfigVersion.cmake"
        DESTINATION "${CYNPG_INSTALL_CMAKEDIR}")
endif()
