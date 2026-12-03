// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/buffer.hpp>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace cynpg::test {
inline void must(cynnl::Status s) {
    if (!s)
        throw std::runtime_error(s.message);
}
template <class T> T take(cynnl::Result<T> r) {
    if (!r)
        throw std::runtime_error(r.status().message);
    return std::move(r).value();
}
class Host {
  public:
    Host();
    ~Host();
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    const cynnl::vk::VkContext& ctx() const { return *context_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool pool() const { return pool_; }
    cynnl::vk::GpuBuffer buffer(uint64_t bytes, VkBufferUsageFlags extra = 0) const;
    template <class T> cynnl::vk::GpuBuffer upload(const std::vector<T>& data) const {
        auto b = buffer(data.size() * sizeof(T));
        must(b.uploadHost(data.data(), data.size() * sizeof(T)));
        return b;
    }
    template <class T> std::vector<T> read(const cynnl::vk::GpuBuffer& b, size_t count) const {
        std::vector<T> out(count);
        must(b.downloadHost(out.data(), count * sizeof(T)));
        return out;
    }
    void submit(const std::function<void(VkCommandBuffer)>& fn) const;

  private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    std::unique_ptr<cynnl::vk::VkContext> context_;
    void cleanup();
};
} // namespace cynpg::test
