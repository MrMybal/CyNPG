// SPDX-License-Identifier: MIT
#include "host.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

#ifndef CYNPG_TEST_SPIRV_DIR
#define CYNPG_TEST_SPIRV_DIR ""
#endif
#ifndef CYNPG_SPIRV_DIR
#define CYNPG_SPIRV_DIR ""
#endif
#ifndef CYNNL_SPIRV_DIR
#define CYNNL_SPIRV_DIR ""
#endif

namespace cynpg::test {
namespace {
void vkMust(VkResult r, const char* msg) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(msg) + " VkResult=" + std::to_string(r));
}
// Zero-initialized Vulkan structure of the given type (no partial aggregate initializer: Clang's
// -Wmissing-field-initializers under -Wextra / /W4).
template <class T> T vkStruct(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}
std::string env(const char* name, const char* fallback = "") {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}
std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}
bool listed(const std::string& list, const char* item) {
    const std::string l = "," + lower(list) + ",";
    return l.find("," + std::string(item) + ",") != std::string::npos;
}

// Counting VkAllocationCallbacks: a header before each block keeps its base pointer and size.
std::atomic<int64_t> gAlive{0}, gTotal{0};
struct Header {
    void* base;
    size_t size;
};
void* VKAPI_PTR countAlloc(void*, size_t size, size_t alignment, VkSystemAllocationScope) {
    alignment = std::max<size_t>(alignment, alignof(Header));
    char* base = static_cast<char*>(std::malloc(size + alignment + sizeof(Header)));
    if (!base)
        return nullptr;
    uintptr_t p = reinterpret_cast<uintptr_t>(base) + sizeof(Header);
    p = (p + alignment - 1) / alignment * alignment;
    auto* h = reinterpret_cast<Header*>(p) - 1;
    h->base = base;
    h->size = size;
    gAlive.fetch_add(1);
    gTotal.fetch_add(1);
    return reinterpret_cast<void*>(p);
}
void VKAPI_PTR countFree(void*, void* memory) {
    if (!memory)
        return;
    auto* h = static_cast<Header*>(memory) - 1;
    gAlive.fetch_sub(1);
    std::free(h->base);
}
void* VKAPI_PTR countRealloc(void* user, void* original, size_t size, size_t alignment,
                             VkSystemAllocationScope scope) {
    if (!original)
        return countAlloc(user, size, alignment, scope);
    if (!size) {
        countFree(user, original);
        return nullptr;
    }
    void* fresh = countAlloc(user, size, alignment, scope);
    if (!fresh)
        return nullptr;
    std::memcpy(fresh, original, std::min(size, (static_cast<Header*>(original) - 1)->size));
    countFree(user, original);
    return fresh;
}
const VkAllocationCallbacks kCountingCallbacks{nullptr,   countAlloc, countRealloc,
                                               countFree, nullptr,    nullptr};
} // namespace

std::vector<uint32_t> testSpirv(const char* name) {
    const std::string dir = env("CYNPG_TEST_SPIRV_DIR", CYNPG_TEST_SPIRV_DIR);
    const std::string path = dir + "/" + name + ".spv";
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (!in.good() && !in.eof())
        throw std::runtime_error("cannot read " + path);
    if (bytes.empty() || bytes.size() % 4)
        throw std::runtime_error("missing or invalid SPIR-V " + path +
                                 " (build cynpg_test_spirv or set CYNPG_TEST_SPIRV_DIR)");
    std::vector<uint32_t> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    must(cynnl::vk::validateSpirv(words, name));
    return words;
}

Host::Host() {
    try {
        vkMust(volkInitialize(), "Vulkan loader");
        VkApplicationInfo app = vkStruct<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.pApplicationName = "CyNPG validation host";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici =
            vkStruct<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        ici.pApplicationInfo = &app;
        vkMust(vkCreateInstance(&ici, nullptr, &instance_), "create instance");
        volkLoadInstance(instance_);
        uint32_t count = 0;
        vkMust(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "enumerate devices");
        std::vector<VkPhysicalDevice> devices(count);
        vkMust(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "enumerate devices");
        VkPhysicalDevice selected = VK_NULL_HANDLE;
        uint32_t family = 0;
        int best = -1;
        const std::string filter = lower(env("CYNPG_VK_DEVICE"));
        for (auto pd : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.apiVersion < VK_API_VERSION_1_3)
                continue;
            if (!filter.empty() && lower(p.deviceName).find(filter) == std::string::npos)
                continue;
            uint32_t n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
            std::vector<VkQueueFamilyProperties> qs(n);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qs.data());
            for (uint32_t f = 0; f < n; ++f)
                if (qs[f].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10;
                    if (score > best) {
                        best = score;
                        selected = pd;
                        family = f;
                    }
                    break;
                }
        }
        if (!selected)
            throw std::runtime_error("no matching Vulkan 1.3 compute device");
        // CyNNL lists the extensions and features its backends need on this device; the exact
        // chain enabled below is handed back to VkContext so the detected capabilities match it.
        const std::string disable = env("CYNPG_VK_DISABLE");
        cynnl::vk::DeviceRequirementsRequest request;
        request.pushDescriptor =
            std::getenv("CYNPG_NO_PUSH_DESCRIPTOR") == nullptr && !listed(disable, "push");
        request.bufferDeviceAddress = !listed(disable, "bda");
        auto requirements = take(cynnl::vk::queryDeviceRequirements(instance_, selected, request,
                                                                    vkGetInstanceProcAddr));
        if (!requirements.usable())
            throw std::runtime_error("device lacks CyNNL baseline feature: " +
                                     requirements.missingRequired.front());
        for (const char* e : requirements.extensions)
            coopVecDevice_ = coopVecDevice_ || std::strcmp(e, "VK_NV_cooperative_vector") == 0;
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(selected, &supported);
        pipelineStatistics_ = supported.pipelineStatisticsQuery == VK_TRUE;
        requirements.features2.features.pipelineStatisticsQuery = supported.pipelineStatisticsQuery;
        void* chain = requirements.featureChain();
        float priority = 1;
        VkDeviceQueueCreateInfo qi =
            vkStruct<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkDeviceCreateInfo di = vkStruct<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        di.pNext = chain;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(requirements.extensions.size());
        di.ppEnabledExtensionNames =
            requirements.extensions.empty() ? nullptr : requirements.extensions.data();
        vkMust(vkCreateDevice(selected, &di, nullptr, &device_), "create device");
        volkLoadDevice(device_);
        vkGetDeviceQueue(device_, family, 0, &queue_);
        VkCommandPoolCreateInfo pi =
            vkStruct<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pi.queueFamilyIndex = family;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkMust(vkCreateCommandPool(device_, &pi, nullptr, &pool_), "create command pool");
        cachePath_ = env("CYNPG_PIPELINE_CACHE");
        if (!cachePath_.empty()) {
            std::ifstream in(cachePath_, std::ios::binary);
            std::vector<char> data{std::istreambuf_iterator<char>(in),
                                   std::istreambuf_iterator<char>()};
            VkPipelineCacheCreateInfo ci =
                vkStruct<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
            ci.initialDataSize = data.size();
            ci.pInitialData = data.empty() ? nullptr : data.data();
            if (vkCreatePipelineCache(device_, &ci, nullptr, &cache_) != VK_SUCCESS) {
                ci.initialDataSize = 0; // stale or foreign data: start empty
                ci.pInitialData = nullptr;
                vkMust(vkCreatePipelineCache(device_, &ci, nullptr, &cache_), "pipeline cache");
            }
        }
        cynnl::vk::ExternalVkContext ext{};
        ext.instance = instance_;
        ext.physicalDevice = selected;
        ext.device = device_;
        ext.computeQueueFamilyIndex = family;
        ext.getInstanceProcAddr = vkGetInstanceProcAddr;
        ext.enabledFeatureChain = chain;
        ext.enabledExtensionNames = requirements.extensions.data();
        ext.enabledExtensionCount = uint32_t(requirements.extensions.size());
        ext.allocationCallbacks = &kCountingCallbacks;
        ext.pipelineCache = cache_;
        ext.disableCooperativeVector = listed(disable, "coopvec");
        ext.disableCooperativeMatrix = listed(disable, "coopmat");
        // One IShaderBinarySource for both libraries, as an engine that compiles the programs
        // itself: CyNPG's library forwards every other name to CyNNL's.
        const bool fromDirectory = !env("CYNPG_SPIRV_FROM_DIRECTORY").empty();
        std::string spirvNote;
        if (fromDirectory || !cynnl::vk::hasEmbeddedSpirv()) {
            cynnlSpirv_ = std::make_unique<cynnl::vk::SpirvLibrary>();
            const std::string dir = env("CYNNL_SPIRV_DIR", CYNNL_SPIRV_DIR);
            const uint32_t n = take(cynnlSpirv_->loadDirectory(dir, false));
            spirvNote += " CyNNL SPIR-V: " + std::to_string(n) + " from " + dir;
        }
        if (fromDirectory || !cynpg::vk::hasEmbeddedSpirv()) {
            cynpgSpirv_ = std::make_unique<cynpg::vk::SpirvLibrary>(cynnlSpirv_.get());
            const std::string dir = env("CYNPG_SPIRV_DIR", CYNPG_SPIRV_DIR);
            const uint32_t n = take(cynpgSpirv_->loadDirectory(dir, true));
            spirvNote += " CyNPG SPIR-V: " + std::to_string(n) + " from " + dir;
        }
        if (cynpgSpirv_)
            ext.shaderSource = cynpgSpirv_.get();
        else if (cynnlSpirv_)
            ext.shaderSource = cynnlSpirv_.get();
        context_ = std::make_unique<cynnl::vk::VkContext>(take(cynnl::vk::VkContext::create(ext)));
        stagingAllocator_ = std::make_unique<cynnl::vk::DeviceAllocator>(
            take(cynnl::vk::DeviceAllocator::create(*context_)));
        const auto& caps = context_->capabilities();
        std::cout << "Vulkan device: " << caps.deviceName
                  << (caps.supportsPushDescriptor ? "" : " (no push descriptors)")
                  << (caps.supportsCoopVec ? " coopvec" : "")
                  << (caps.coopVecDisabledByHost ? " (coopvec disabled by host)" : "")
                  << (caps.supportsCoopMat ? " coopmat" : "")
                  << (caps.coopMatDisabledByHost ? " (coopmat disabled by host)" : "")
                  << (addressDevice() ? " bda" : "") << spirvNote << '\n';
    } catch (...) {
        cleanup();
        throw;
    }
}
bool Host::addressDevice() const {
    const auto& c = context_->capabilities();
    return c.supportsBufferDeviceAddress && c.supportsInt64;
}
std::pair<int64_t, int64_t> Host::releaseContext() {
    if (device_)
        vkDeviceWaitIdle(device_);
    stagingAllocator_.reset();
    context_.reset();
    if (cache_) {
        size_t size = 0;
        if (vkGetPipelineCacheData(device_, cache_, &size, nullptr) == VK_SUCCESS && size) {
            std::vector<char> data(size);
            if (vkGetPipelineCacheData(device_, cache_, &size, data.data()) == VK_SUCCESS)
                std::ofstream(cachePath_, std::ios::binary)
                    .write(data.data(), std::streamsize(size));
        }
        vkDestroyPipelineCache(device_, cache_, nullptr);
        cache_ = VK_NULL_HANDLE;
    }
    cynpgSpirv_.reset();
    cynnlSpirv_.reset();
    return {gAlive.load(), gTotal.load()};
}
void Host::cleanup() {
    if (device_) {
        releaseContext();
        if (pool_)
            vkDestroyCommandPool(device_, pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}
Host::~Host() {
    cleanup();
}
cynnl::vk::GpuBuffer Host::buffer(uint64_t bytes, VkBufferUsageFlags extra) const {
    return take(cynnl::vk::GpuBuffer::create(
        ctx(), std::max<uint64_t>(bytes, 16),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
}
Staging Host::staging(uint64_t bytes, bool upload) const {
    Staging s{take(cynnl::vk::GpuBuffer::createSuballocated(
        ctx(), *stagingAllocator_, std::max<uint64_t>(bytes, 16),
        upload ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))};
    if (!s.buffer.mappedData())
        throw std::runtime_error("staging buffer is not mapped");
    return s;
}
void Host::submit(const std::function<void(VkCommandBuffer)>& fn) const {
    must(cynnl::vk::submitOneShot(ctx(), queue_, pool_, fn));
}
std::optional<uint64_t>
Host::computeInvocations(const std::function<void(VkCommandBuffer)>& fn) const {
    if (!pipelineStatistics_)
        return std::nullopt;
    VkQueryPoolCreateInfo ci =
        vkStruct<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
    ci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    ci.queryCount = 1;
    ci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VkQueryPool queries = VK_NULL_HANDLE;
    vkMust(vkCreateQueryPool(device_, &ci, nullptr, &queries), "create query pool");
    uint64_t invocations = 0;
    VkResult result = VK_SUCCESS;
    try {
        submit([&](VkCommandBuffer cmd) {
            vkCmdResetQueryPool(cmd, queries, 0, 1);
            vkCmdBeginQuery(cmd, queries, 0, 0);
            fn(cmd);
            vkCmdEndQuery(cmd, queries, 0);
        });
        result = vkGetQueryPoolResults(device_, queries, 0, 1, sizeof(invocations), &invocations,
                                       sizeof(invocations),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    } catch (...) {
        vkDestroyQueryPool(device_, queries, nullptr);
        throw;
    }
    vkDestroyQueryPool(device_, queries, nullptr);
    vkMust(result, "read pipeline statistics");
    return invocations;
}
} // namespace cynpg::test
