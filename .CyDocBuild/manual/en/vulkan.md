---
id: vulkan
title: Vulkan recording
description: Record guiding in an externally owned device and command buffer.
section: Manual
order: 4
parent: overview
revision: 3
---

## Own the device in the host {#ownership}

Include `<cynpg/vk/session.hpp>` and link `cynpg::vk`. Inject the host's shared CyNNL `VkContext`, wrapping its Vulkan 1.3 device: CyNPG never creates a `VkInstance`, `VkDevice` or context of its own, and its Vulkan objects go through the context's allocation callbacks and pipeline cache. `cynnl::vk::queryDeviceRequirements` lists the extensions and features to enable; `ExternalVkContext::disableCooperativeVector` / `disableCooperativeMatrix` force the common paths.

`VkNpgSession` never creates or destroys that device. Keep the context alive until the session and every inline use have completed. Serialize one session's recording/execution because it reuses scratch.

Positions and `NpgConfig::bounds` are in the host's stable world frame and units (a host with camera-relative positions adds the camera position back); normals and directions are unit world vectors; radiance is linear.

## Bootstrap and record {#record}

`create(ctx, info)` returns a Result. Then record the initial network into a command buffer: `recordInitialize(cmd, staging)` writes CyNPG's initial network (`NpgConfig::seed`) through a staging range the host owns (`StagingRange{buffer, mapped}`, host-visible, TRANSFER_SRC, at least `uploadStagingBytes()`; CyNPG writes it while recording). `initialize(queue, commandPool)` is the synchronous form for tools and tests. Check every Status.

The recording sequence is:

1. Make host/transfer writes visible to compute.
2. Call `recordQueryGuide(cmd, queries, lobes, count)`, or `recordQueryGuideIndirect(cmd, queries, lobes, counter, maxCount)`.
3. Trace rays using the returned lobes and their full mixture PDF.
4. Call `recordTrainStep(cmd, samples, count)`, or its GPU-counter overload.
5. Submit and fence in the host.
6. Only with `VkNpgCreateInfo::maxFramesInFlight > 0`: call `beginFrame(slot)` once per frame, after the frame that last used that slot has completed.

A GPU count slice contains one uint32; the count is capped to the declared maximum. Slice offsets obey storage-buffer alignment. Input/output allocations cover the maximum count. An indirect maxCount of zero selects the configured capacity. An indirect call dispatches its passes with `vkCmdDispatchIndirect`: its cost follows the counter, not the capacity.

## Transfers, freezing and reset {#transfers}

Nothing in the per-frame path submits or waits. Every transfer has a record form with host-owned staging:

| Need | Record form |
|---|---|
| Initial network / a seed's initial network | `recordInitialize(cmd, staging)`, `recordReset(cmd, staging, seed)` |
| Load a trained network | `recordUploadFromCpu(cmd, cpuNetwork, staging)` |
| Read the network back | `recordDownloadToCpu(cmd, staging)` (TRANSFER_DST, `downloadStagingBytes()`), then after completion `applyDownloadToCpu(bytes, size, cpuNetwork)` |
| Step count, loss | `recordTrainStateReadback(cmd, dst)` (`VkNetwork::kTrainStateBytes`), then `decodeTrainState` |

`setWeightsFrozen(true)` makes `recordTrainStep` check its arguments and record nothing: weights, EMA, Adam moments and the train state stay exactly as they are, so inference is bit-identical frame after frame. `recordReset(cmd, staging, seed)` returns to the initial state of `seed` (the same network as a fresh session created with that seed), for reproducible frames. The synchronous `readStepCount` and `downloadToCpu` remain for tools.

## Synchronization and limits {#synchronization}

The session records compute dependencies with `vkCmdPipelineBarrier2`. Cross-queue ownership, semaphores, host writes and non-compute consumers remain the host's responsibility. Every record call returns a Status and records nothing when its arguments are invalid. Descriptors use VK_KHR_push_descriptor when the device enables it; otherwise CyNNL descriptor arenas are recycled implicitly, or per frame with `maxFramesInFlight` and `beginFrame`. `VkNpgCreateInfo::pipelineCache` is used for every CyNPG and CyNNL pipeline.

The compute programs come from the embedded SPIR-V or from the host: `VkNpgCreateInfo::shaderSource`, then `ExternalVkContext::shaderSource`, then the embedded copy (`<cynpg/vk/shader_source.hpp>`, `cynpg::vk::SpirvLibrary`, `CYNPG_EMBED_SPIRV=OFF`).

`valid()` is false for a default-constructed or moved-from session; every call on it is safe (record/read calls return InvalidArgument, accessors return empty values). `network()` exposes read-only backend/capacity inspection. `inlineBindings()` and `inlineGuide()` expose the network to inline shaders (see the inline page).

Training uses CyNNL's split API: training-precision forward, KL output gradient, backward with Adam and EMA. A step with zero samples or non-finite gradients is skipped on the GPU: weights, Adam moments, EMA and the step counter do not change, so no host guard is needed for indirect batches. A direct zero-count CyNPG call records no work.
