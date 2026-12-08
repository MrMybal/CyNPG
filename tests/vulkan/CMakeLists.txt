add_executable(cynpg-tests-vulkan main.cpp host.cpp)
add_dependencies(cynpg-tests-vulkan cynpg_test_spirv)
target_link_libraries(cynpg-tests-vulkan PRIVATE cynpg::vk)
target_include_directories(cynpg-tests-vulkan PRIVATE "${PROJECT_SOURCE_DIR}/src/vk")
# Where the host reads SPIR-V (each overridable by the environment variable of the same name).
target_compile_definitions(cynpg-tests-vulkan PRIVATE
    CYNPG_TEST_SPIRV_DIR="${CYNPG_TEST_SPIRV_OUTPUT_DIR}"
    CYNPG_SPIRV_DIR="${CYNPG_SPIRV_OUTPUT_DIR}"
    CYNNL_SPIRV_DIR="${CYNNL_SPIRV_OUTPUT_DIR}")
cynpg_configure(cynpg-tests-vulkan)
# Default device features; the forced common path (no CoopVec / CoopMat); descriptor arenas (no push
# descriptors); and every program of both libraries given by the host from its SPIR-V directories.
# Each run keeps a pipeline cache in the build directory: on a driver cache miss the CoopVec programs
# take minutes to compile (NVIDIA), later runs take seconds.
set(_cynpg_cache "${CMAKE_CURRENT_BINARY_DIR}/pipeline-cache")
add_test(NAME cynpg-tests-vulkan COMMAND cynpg-tests-vulkan)
set_tests_properties(cynpg-tests-vulkan PROPERTIES ENVIRONMENT "CYNPG_PIPELINE_CACHE=${_cynpg_cache}-default.bin")
add_test(NAME cynpg-tests-vulkan-common COMMAND cynpg-tests-vulkan)
set_tests_properties(cynpg-tests-vulkan-common PROPERTIES
    ENVIRONMENT "CYNPG_VK_DISABLE=coopvec,coopmat;CYNPG_PIPELINE_CACHE=${_cynpg_cache}-common.bin")
add_test(NAME cynpg-tests-vulkan-arena COMMAND cynpg-tests-vulkan)
set_tests_properties(cynpg-tests-vulkan-arena PROPERTIES
    ENVIRONMENT "CYNPG_VK_DISABLE=push;CYNPG_PIPELINE_CACHE=${_cynpg_cache}-arena.bin")
add_test(NAME cynpg-tests-vulkan-spirv-dir COMMAND cynpg-tests-vulkan)
set_tests_properties(cynpg-tests-vulkan-spirv-dir PROPERTIES
    ENVIRONMENT "CYNPG_SPIRV_FROM_DIRECTORY=1;CYNPG_PIPELINE_CACHE=${_cynpg_cache}-default.bin")
set_tests_properties(cynpg-tests-vulkan cynpg-tests-vulkan-common cynpg-tests-vulkan-arena
    cynpg-tests-vulkan-spirv-dir PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 2400 RUN_SERIAL TRUE)
add_test(NAME cynpg-tests-vulkan-scene COMMAND cynpg-tests-vulkan --scene-acceptance)
set_tests_properties(cynpg-tests-vulkan-scene PROPERTIES SKIP_RETURN_CODE 77 LABELS "hardware;scene"
    TIMEOUT 600 RUN_SERIAL TRUE ENVIRONMENT "CYNPG_PIPELINE_CACHE=${_cynpg_cache}-default.bin")
