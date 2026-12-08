# Consumer of an installed CyNPG package (CI and docs/validation.md):
#   cmake -S tests/package -B build/package -DCMAKE_PREFIX_PATH=<CyNPG install prefix>
cmake_minimum_required(VERSION 3.24)
project(CyNPGPackageConsumer LANGUAGES C CXX)
find_package(CyNPG 0.2 CONFIG REQUIRED)
add_executable(cynpg-package-consumer main.cpp)
target_link_libraries(cynpg-package-consumer PRIVATE cynpg::core)
if(CyNPG_vk_FOUND)
    # A host shader importing the public CyNPG and CyNNL Slang modules from the installed package.
    cynnl_add_slang_shader(NAME consumer_kernel SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/consumer.slang"
        ENTRY ConsumerMain OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated" NAMESPACE consumer
        INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}" DEPENDS ${CYNPG_PUBLIC_SLANG_DEPS})
    target_sources(cynpg-package-consumer PRIVATE "${consumer_kernel_SPV_HEADER}")
    target_include_directories(cynpg-package-consumer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(cynpg-package-consumer PRIVATE cynpg::vk)
    target_compile_definitions(cynpg-package-consumer PRIVATE CYNPG_CONSUMER_VK=1
        CYNPG_CONSUMER_SPIRV_DIR="${CYNPG_SPIRV_DIR}")
endif()
enable_testing()
add_test(NAME cynpg-package-consumer COMMAND cynpg-package-consumer)
