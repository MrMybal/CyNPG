// SPDX-License-Identifier: MIT
//
// Compute programs of the Vulkan tests and the benchmark (never embedded: loaded at run time from
// CYNPG_TEST_SPIRV_DIR, see host.hpp testSpirv()). Same columns as src/vk/programs.inc, sources
// relative to the repository root, plus raw slangc arguments:
// CYNPG_TEST_PROGRAM(name, source, entry point, profile, capabilities, defines, slangc arguments)

CYNPG_TEST_PROGRAM(cynpg_test_math_parity, "tests/vulkan/math.slang", "MathParity", "spirv_1_6", "", "", "")
CYNPG_TEST_PROGRAM(cynpg_test_inline_buffers, "tests/vulkan/inline.slang", "InlineBuffers", "spirv_1_6", "", "", "-fvk-use-scalar-layout")
CYNPG_TEST_PROGRAM(cynpg_test_inline_addresses, "tests/vulkan/inline.slang", "InlineAddresses", "spirv_1_6", "", "", "-fvk-use-scalar-layout")
CYNPG_TEST_PROGRAM(cynpg_test_inline_buffers_coopvec, "tests/vulkan/inline.slang", "InlineBuffers", "spirv_1_6", "spvCooperativeVectorNV", "CYNPG_TEST_COOPVEC", "-fvk-use-scalar-layout")
CYNPG_TEST_PROGRAM(cynpg_test_inline_addresses_coopvec, "tests/vulkan/inline.slang", "InlineAddresses", "spirv_1_6", "spvCooperativeVectorNV", "CYNPG_TEST_COOPVEC", "-fvk-use-scalar-layout")
CYNPG_TEST_PROGRAM(cynpg_door_prepare, "shaders/kernels/door.slang", "PrepareDoor", "spirv_1_6", "", "", "")
CYNPG_TEST_PROGRAM(cynpg_door_render, "shaders/kernels/door.slang", "RenderDoor", "spirv_1_6", "", "", "")
