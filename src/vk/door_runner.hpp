// SPDX-License-Identifier: MIT
#pragma once
#include "door_prepare_spv.hpp"
#include "door_render_spv.hpp"
#include "pass.hpp"
#include <cynpg/core/scene.hpp>
#include <cynpg/vk/session.hpp>
#include <stdexcept>
namespace cynpg::vk::detail {
struct DoorPC {
    uint32_t width, height, spp, seed, lobeCount, guided, capacity, offset;
    float center, doorWidth, alpha;
    uint32_t analyticLight;
    Vec3 emission;
    uint32_t previousSpp;
    float kmax;
    uint32_t allBounces;
    float doorBottom, doorTop;
    Vec3 boundsLower;
    uint32_t pad4;
    Vec3 boundsUpper;
    uint32_t pad5;
};
static_assert(sizeof(DoorPC) == 112 && offsetof(DoorPC, boundsLower) == 80 &&
              offsetof(DoorPC, boundsUpper) == 96);
class DoorRunner {
  public:
    const cynnl::vk::VkContext& ctx;
    cynnl::vk::GpuBuffer queries, lobes, image, samples, count;
    ComputePass prepare, render;
    uint32_t width, height, capacity, lobeCount;
    InlineBindings inlineData{};
    bool allBounces = false;
    template <class T> static T take(cynnl::Result<T> r) {
        if (!r)
            throw std::runtime_error(r.status().message);
        return std::move(r).value();
    }
    static void must(cynnl::Status s) {
        if (!s)
            throw std::runtime_error(s.message);
    }
    DoorRunner(const cynnl::vk::VkContext& c, uint32_t w, uint32_t h, uint32_t cap, uint32_t k)
        : ctx(c), width(w), height(h), capacity(cap), lobeCount(k) {
        auto alloc = [&](uint64_t bytes) {
            return take(cynnl::vk::GpuBuffer::create(ctx, std::max<uint64_t>(16, bytes),
                                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        };
        queries = alloc(uint64_t(w) * h * 32);
        lobes = alloc(uint64_t(w) * h * k * 32);
        image = alloc(uint64_t(w) * h * 16);
        samples = alloc(uint64_t(cap) * 64);
        count = alloc(16);
        prepare = take(ComputePass::create(ctx, cynpg::shaders::getDoorPrepareSpv(), "PrepareDoor",
                                           11, sizeof(DoorPC)));
        render = take(ComputePass::create(ctx, cynpg::shaders::getDoorRenderSpv(), "RenderDoor", 11,
                                          sizeof(DoorPC)));
    }
    DoorPC pc(const scene::DoorScene& s, uint32_t spp, uint32_t seed, bool guided,
              float alpha) const {
        return {width,
                height,
                spp,
                seed,
                lobeCount,
                uint32_t(guided),
                capacity,
                (seed * 127u) % (width * height),
                s.doorCenter,
                s.doorWidth,
                alpha,
                uint32_t(s.analyticLight),
                s.emission,
                0,
                inlineData.kappaMax,
                uint32_t(allBounces),
                s.doorBottom,
                s.doorTop,
                inlineData.bounds.lower,
                0,
                inlineData.bounds.upper,
                0};
    }
    std::array<cynnl::vk::BufferSlice, 11> bindings() const {
        auto dummy = queries.slice();
        return {queries.slice(),
                lobes.slice(),
                image.slice(),
                samples.slice(),
                count.slice(),
                allBounces ? inlineData.slices : dummy,
                allBounces ? inlineData.gridLevels : dummy,
                allBounces ? inlineData.encodingHalf : dummy,
                allBounces ? inlineData.layers : dummy,
                allBounces ? inlineData.weightsHalf : dummy,
                allBounces ? inlineData.desc : dummy};
    }
    void recordPrepare(VkCommandBuffer cmd, const scene::DoorScene& scene, uint32_t seed = 1) {
        auto p = pc(scene, 1, seed, false, .5f);
        auto b = bindings();
        must(prepare.record(cmd, b, &p, (uint64_t(width) * height + 63) / 64));
        ctx.barrierComputeToCompute(cmd);
    }
    void recordRender(VkCommandBuffer cmd, const scene::DoorScene& scene, uint32_t spp,
                      uint32_t seed, bool guided, float alpha = .5f, uint32_t previousSpp = 0) {
        auto p = pc(scene, spp, seed, guided, alpha);
        p.previousSpp = previousSpp;
        auto b = bindings();
        must(render.record(cmd, b, &p, (uint64_t(width) * height + 63) / 64));
        ctx.barrierComputeToCompute(cmd);
    }
    scene::Image reference(VkQueue queue, VkCommandPool pool, const scene::DoorScene& scene,
                           uint32_t spp, uint32_t seed) {
        // Bound each submission to 16 SPP so software/integrated devices and
        // Windows display drivers do not execute a 1024-SPP monolithic kernel.
        for (uint32_t done = 0; done < spp;) {
            const uint32_t batch = std::min(16u, spp - done);
            must(cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
                if (!done)
                    recordPrepare(cmd, scene);
                recordRender(cmd, scene, batch, seed + done * 6271u, false, .5f, done);
            }));
            done += batch;
        }
        return download(queue, pool);
    }
    scene::Image download(VkQueue queue, VkCommandPool pool) const {
        auto staging = take(cynnl::vk::GpuBuffer::create(
            ctx, image.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
        must(cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            ctx.barrierComputeToTransfer(cmd);
            VkBufferCopy cp{0, 0, image.size()};
            ctx.table().vkCmdCopyBuffer(cmd, image.handle(), staging.handle(), 1, &cp);
        }));
        std::vector<std::array<float, 4>> rgba(size_t(width) * height);
        must(staging.downloadHost(rgba.data(), image.size()));
        scene::Image out{width, height, {}};
        out.pixels.resize(rgba.size());
        for (size_t i = 0; i < rgba.size(); ++i)
            out.pixels[i] = {rgba[i][0], rgba[i][1], rgba[i][2]};
        return out;
    }
};
} // namespace cynpg::vk::detail
