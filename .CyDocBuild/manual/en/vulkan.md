---
id: vulkan
title: Vulkan recording
description: Record guiding in an externally owned device and command buffer.
section: Manual
order: 4
parent: overview
revision: 1
---

## Own the device in the host {#ownership}

Include `<cynpg/vk/session.hpp>` and link `cynpg::vk`. Inject a CyNNL `VkContext` wrapping the host's Vulkan 1.3 device. The host enables synchronization2 and the shader/16-bit storage features needed by the selected backend, plus cooperative-matrix/subgroup features when applicable.

`VkNpgSession` never creates or destroys that device. Keep the context alive until the session and every inline use have completed. Serialize one session's recording/execution because it reuses scratch.

## Bootstrap and record {#record}

`create(ctx, info)` returns a Result. `initialize(queue, commandPool)` performs an explicit synchronous weight upload using host-provided handles. Check every Status.

The recording sequence is:

1. Make host/transfer writes visible to compute.
2. Call `recordQueryGuide(cmd, queries, lobes, count)`, or `recordQueryGuideIndirect(cmd, queries, lobes, counter, maxCount)`.
3. Trace rays using the returned lobes and their full mixture PDF.
4. Call `recordTrainStep(cmd, samples, count)`, or its GPU-counter overload.
5. Submit and fence in the host.
6. Only with `VkNpgCreateInfo::maxFramesInFlight > 0`: call `beginFrame(slot)` once per frame, after the frame that last used that slot has completed.

A GPU count slice contains one uint32; the count is capped to the declared maximum. Slice offsets obey storage-buffer alignment. Input/output allocations cover the maximum count. An indirect maxCount of zero selects the configured capacity.

## Synchronization and limits {#synchronization}

The session records compute dependencies with `vkCmdPipelineBarrier2`. Cross-queue ownership, semaphores, host writes and non-compute consumers remain the host's responsibility. Every record call returns a Status and records nothing when its arguments are invalid. Descriptors use VK_KHR_push_descriptor when the device enables it; otherwise CyNNL descriptor arenas are recycled implicitly, or per frame with `maxFramesInFlight` and `beginFrame`. `VkNpgCreateInfo::pipelineCache` is used for every CyNPG and CyNNL pipeline.

`valid()` is false for a default-constructed or moved-from session; every call on it is safe (record/read calls return InvalidArgument, accessors return empty values). `network()` exposes read-only backend/capacity inspection. `inlineBindings()` exposes the inline descriptor, live EMA slices, lobe count, kappaMax and scene bounds. `readStepCount(queue,pool)` returns the optimizer steps actually applied. `downloadToCpu(queue,pool,cpuNetwork)` is an explicit synchronous transfer helper.

Training uses CyNNL's split API: training-precision forward, KL output gradient, backward with Adam and EMA. A step with zero samples or non-finite gradients is skipped on the GPU: weights, Adam moments, EMA and the step counter do not change, so no host guard is needed for indirect batches. A direct zero-count CyNPG call records no work.
