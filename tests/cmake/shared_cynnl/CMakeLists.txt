# SPDX-License-Identifier: MIT
# An application that builds CyNPG together with other libraries based on CyNNL. Configured only, by the
# ctests cynpg-cmake-*; nothing is compiled.
#   CASE=import   CyNPG adds CyNNL, then another library asks for it
#   CASE=present  the application already has CyNNL
#   CASE=old      the application has a CyNNL older than CyNPG accepts: configuration must fail
cmake_minimum_required(VERSION 3.24)
project(CyNPGSharedCyNNL LANGUAGES C CXX)
set(CYNPG_ENABLE_VULKAN OFF)

if(CASE STREQUAL "present")
    include("${CYNNL_DIR}/cmake/ImportCyNNL.cmake")
    cynnl_import(FOR Application VERSION 0.4.2 VULKAN OFF)
elseif(CASE STREQUAL "old")
    add_library(old_cynnl INTERFACE) # as CyNNL 0.4.1 and earlier: no CYNNL_VERSION property
    add_library(cynnl::core ALIAS old_cynnl)
endif()
# The application's own choices for CyNNL: CyNPG must leave the cache alone.
set(CYNNL_BUILD_BENCHMARKS ON CACHE BOOL "The application's choice")
set(CYNNL_ENABLE_VULKAN ON CACHE BOOL "The application's choice")

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../.." cynpg EXCLUDE_FROM_ALL)

if(NOT TARGET cynpg::core)
    message(FATAL_ERROR "cynpg::core is missing")
endif()
foreach(_option IN ITEMS CYNNL_BUILD_BENCHMARKS CYNNL_ENABLE_VULKAN)
    if(NOT $CACHE{${_option}})
        message(FATAL_ERROR "CyNPG changed ${_option} in the application's cache")
    endif()
endforeach()
if(TARGET cynnl::vk)
    message(FATAL_ERROR "CyNPG without Vulkan added CyNNL with Vulkan")
endif()
# The next library of the family finds the same CyNNL.
if(NOT COMMAND cynnl_import)
    message(FATAL_ERROR "CyNPG does not use CyNNL's shared import")
endif()
cynnl_import(FOR AnotherLibrary VERSION 0.4.2 VULKAN OFF)
message(STATUS "shared CyNNL: ok")
