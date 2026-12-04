// SPDX-License-Identifier: MIT
#include "host.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>

namespace cynpg::test {
namespace {
void vkMust(VkResult r, const char* msg) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(msg) + " VkResult=" + std::to_string(r));
}
} // namespace
Host::Host() {
    try {
        vkMust(volkInitialize(), "Vulkan loader");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "CyNPG validation host";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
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
        std::string filter = std::getenv("CYNPG_VK_DEVICE") ? std::getenv("CYNPG_VK_DEVICE") : "";
        std::transform(filter.begin(), filter.end(), filter.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        for (auto pd : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pd, &p);
            if (p.apiVersion < VK_API_VERSION_1_3)
                continue;
            std::string name = p.deviceName;
            std::transform(name.begin(), name.end(), name.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
            if (!filter.empty() && name.find(filter) == std::string::npos)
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
        // CyNNL 0.3 lists the extensions and features its backends need on this device; the exact
        // chain enabled below is handed back to VkContext so the detected capabilities match it.
        // CYNPG_NO_PUSH_DESCRIPTOR=1 leaves VK_KHR_push_descriptor disabled to exercise the
        // descriptor-arena path of CyNNL's ComputeKernel / VkNetwork.
        cynnl::vk::DeviceRequirementsRequest request;
        request.pushDescriptor = std::getenv("CYNPG_NO_PUSH_DESCRIPTOR") == nullptr;
        auto requirements = take(cynnl::vk::queryDeviceRequirements(instance_, selected, request,
                                                                    vkGetInstanceProcAddr));
        if (!requirements.usable())
            throw std::runtime_error("device lacks CyNNL baseline feature: " +
                                     requirements.missingRequired.front());
        void* chain = requirements.featureChain();
        float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.pNext = chain;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(requirements.extensions.size());
        di.ppEnabledExtensionNames =
            requirements.extensions.empty() ? nullptr : requirements.extensions.data();
        vkMust(vkCreateDevice(selected, &di, nullptr, &device_), "create device");
        volkLoadDevice(device_);
        vkGetDeviceQueue(device_, family, 0, &queue_);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkMust(vkCreateCommandPool(device_, &pi, nullptr, &pool_), "create command pool");
        cynnl::vk::ExternalVkContext ext{};
        ext.instance = instance_;
        ext.physicalDevice = selected;
        ext.device = device_;
        ext.computeQueueFamilyIndex = family;
        ext.getInstanceProcAddr = vkGetInstanceProcAddr;
        ext.enabledFeatureChain = chain;
        ext.enabledExtensionNames = requirements.extensions.data();
        ext.enabledExtensionCount = uint32_t(requirements.extensions.size());
        context_ = std::make_unique<cynnl::vk::VkContext>(take(cynnl::vk::VkContext::create(ext)));
        std::cout << "Vulkan device: " << context_->capabilities().deviceName
                  << (context_->capabilities().supportsPushDescriptor ? ""
                                                                      : " (no push descriptors)")
                  << '\n';
    } catch (...) {
        cleanup();
        throw;
    }
}
void Host::cleanup() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        context_.reset();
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
void Host::submit(const std::function<void(VkCommandBuffer)>& fn) const {
    must(cynnl::vk::submitOneShot(ctx(), queue_, pool_, fn));
}
} // namespace cynpg::test
