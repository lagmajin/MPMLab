// Shared by the CUDA translation units.
#pragma once
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace mpm {

constexpr int GROUP = 256;  // threads per thread block

inline int groups(long long n) { return (int)((n + GROUP - 1) / GROUP); }

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* data = nullptr;
    size_t count = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void resize(size_t n) {
        if (n == count) return;
        cudaFree(data);
        data = nullptr;
        count = 0;
        if (n) check(cudaMalloc(&data, n * sizeof(T)), "GPU allocation");
        count = n;
    }
    void fill_bytes(int byte) {
        if (count) check(cudaMemset(data, byte, count * sizeof(T)), "clear");
    }
    void put(const std::vector<T>& v) {
        resize(v.size());
        if (count) check(cudaMemcpy(data, v.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void get(std::vector<T>& v) const {
        v.resize(count);
        if (count) check(cudaMemcpy(v.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
};

__device__ inline long long thread_id() { return blockIdx.x * (long long)blockDim.x + threadIdx.x; }

}  // namespace mpm
