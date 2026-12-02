// SPDX-License-Identifier: MIT
#include "host.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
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
        uint32_t n = 0;
        vkMust(vkEnumerateDeviceExtensionProperties(selected, nullptr, &n, nullptr),
               "enumerate extensions");
        std::vector<VkExtensionProperties> exts(n);
        vkMust(vkEnumerateDeviceExtensionProperties(selected, nullptr, &n, exts.data()),
               "enumerate extensions");
        auto has = [&](const char* name) {
            return std::any_of(exts.begin(), exts.end(), [&](const auto& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
        };
        VkPhysicalDeviceVulkan11Features a11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features a12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features a13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR acm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceCooperativeVectorFeaturesNV acv{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        available.pNext = &a11;
        a11.pNext = &a12;
        a12.pNext = &a13;
        void** tail = &a13.pNext;
        if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            *tail = &acm;
            tail = &acm.pNext;
        }
        if (has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) {
            *tail = &acv;
            tail = &acv.pNext;
        }
        if (has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
            *tail = &af;
            tail = &af.pNext;
        }
        vkGetPhysicalDeviceFeatures2(selected, &available);
        if (!a13.synchronization2)
            throw std::runtime_error("synchronization2 unavailable");
        VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        e11.storageBuffer16BitAccess = a11.storageBuffer16BitAccess;
        e11.uniformAndStorageBuffer16BitAccess = a11.uniformAndStorageBuffer16BitAccess;
        VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        e12.shaderFloat16 = a12.shaderFloat16;
        e12.shaderInt8 = a12.shaderInt8;
        e12.storageBuffer8BitAccess = a12.storageBuffer8BitAccess;
        e12.uniformAndStorageBuffer8BitAccess = a12.uniformAndStorageBuffer8BitAccess;
        e12.bufferDeviceAddress = a12.bufferDeviceAddress;
        e12.vulkanMemoryModel = a12.vulkanMemoryModel;
        e12.vulkanMemoryModelDeviceScope = a12.vulkanMemoryModelDeviceScope;
        VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        e13.synchronization2 = true;
        e13.shaderIntegerDotProduct = a13.shaderIntegerDotProduct;
        e13.subgroupSizeControl = a13.subgroupSizeControl;
        e13.computeFullSubgroups = a13.computeFullSubgroups;
        VkPhysicalDeviceFeatures2 enabled{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        enabled.features.shaderInt16 = available.features.shaderInt16;
        enabled.pNext = &e11;
        e11.pNext = &e12;
        e12.pNext = &e13;
        tail = &e13.pNext;
        std::vector<const char*> names;
        acm.pNext = nullptr;
        acv.pNext = nullptr;
        af.pNext = nullptr;
        if (acm.cooperativeMatrix) {
            names.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            *tail = &acm;
            tail = &acm.pNext;
        }
        if (acv.cooperativeVector) {
            names.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
            *tail = &acv;
            tail = &acv.pNext;
        }
        if (af.shaderBufferFloat32AtomicAdd) {
            names.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            *tail = &af;
            tail = &af.pNext;
        }
        float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.pNext = &enabled;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = uint32_t(names.size());
        di.ppEnabledExtensionNames = names.data();
        vkMust(vkCreateDevice(selected, &di, nullptr, &device_), "create device");
        volkLoadDevice(device_);
        vkGetDeviceQueue(device_, family, 0, &queue_);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkMust(vkCreateCommandPool(device_, &pi, nullptr, &pool_), "create command pool");
        context_ = std::make_unique<cynnl::vk::VkContext>(take(cynnl::vk::VkContext::create(
            {instance_, selected, device_, family, vkGetInstanceProcAddr})));
        std::cout << "Vulkan device: " << context_->capabilities().deviceName << '\n';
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
