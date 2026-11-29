/*
 * Copyright (c) 2024 by FlashInfer team.
 * Licensed under the Apache License, Version 2.0.
 * Adapted from SGL Kernel 0.3.15 (8c9670375).
 */
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <flashinfer/activation.cuh>
#include <torch/all.h>
#include <torch/library.h>

template <typename T>
__device__ __forceinline__ float silu(const float& x) {
  return x / (1.0f + expf(-x));
}

torch::Tensor silu_and_mul(torch::Tensor out, torch::Tensor input) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda(), "silu_and_mul requires CUDA tensors");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == out.scalar_type(), "input/out dtype mismatch");
  TORCH_CHECK(input.size(-1) == 2 * out.size(-1), "invalid output width");
  const int d = input.size(-1) / 2;
  const int64_t tokens = input.numel() / input.size(-1);
  if (tokens == 0) return out;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
#define LAUNCH(TYPE)                                                                       \
  do {                                                                                     \
    constexpr uint32_t vec_size = 16 / sizeof(TYPE);                                       \
    dim3 block(std::min(static_cast<uint32_t>(d / vec_size), 1024U));                       \
    flashinfer::activation::act_and_mul_kernel<TYPE, silu<TYPE>><<<tokens, block, 0, stream>>>( \
        static_cast<TYPE*>(out.data_ptr()), static_cast<TYPE*>(input.data_ptr()), d);        \
  } while (0)
  if (input.scalar_type() == at::kHalf) LAUNCH(half);
  else if (input.scalar_type() == at::kBFloat16) LAUNCH(__nv_bfloat16);
  else if (input.scalar_type() == at::kFloat) LAUNCH(float);
  else TORCH_CHECK(false, "unsupported dtype");
#undef LAUNCH
  return out;
}

// silu_and_mul into the order of a moe_align_block_size sort, for the fused MoE's down GEMM read through TMA:
// row p of out is the activation of input row sorted_token_ids[p]. Positions at or past num_tokens_post_padded[0],
// and padding positions (id >= num_valid), are skipped and keep what out held; the down GEMM never stores their
// rows. The per-element arithmetic is flashinfer's act_and_mul_kernel (silu_and_mul above), so a row has the bits
// silu_and_mul gives it.
template <typename T, float (*Activation)(const float&)>
__global__ void act_and_mul_sorted_kernel(T* __restrict__ out, const T* __restrict__ input,
                                          const int32_t* __restrict__ sorted_token_ids,
                                          const int32_t* __restrict__ num_tokens_post_padded,
                                          const int64_t num_valid, const int d) {
  constexpr uint32_t vec_size = 16 / sizeof(T);
  const int64_t pos = blockIdx.x;
  if (pos >= num_tokens_post_padded[0]) return;
  const int64_t token_idx = sorted_token_ids[pos];
  if (token_idx >= num_valid) return;
  const int64_t thread_idx = threadIdx.x;
  const int64_t stride = blockDim.x;
  const int64_t offset = token_idx * 2 * d;

#pragma unroll 1
  for (uint32_t idx = thread_idx; idx < d / vec_size; idx += stride) {
    flashinfer::vec_t<float, vec_size> x_vec, y_vec, out_vec;
    x_vec.cast_load(input + offset + idx * vec_size);
    y_vec.cast_load(input + offset + d + idx * vec_size);
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      out_vec[i] = Activation(x_vec[i]) * y_vec[i];
    }
    out_vec.cast_store(out + pos * d + idx * vec_size);
  }

  const int64_t remaining_offset = d - d % (stride * vec_size);
#pragma unroll 1
  for (int64_t idx = thread_idx; idx < d % (stride * vec_size); idx += stride) {
    float x = input[offset + remaining_offset + idx],
          y = input[offset + remaining_offset + d + idx];
    out[pos * d + remaining_offset + idx] = Activation(x) * y;
  }
}

torch::Tensor silu_and_mul_sorted(torch::Tensor out, torch::Tensor input, torch::Tensor sorted_token_ids,
                                  torch::Tensor num_tokens_post_padded, int64_t num_valid) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda(), "silu_and_mul_sorted requires CUDA tensors");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous(), "tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == out.scalar_type(), "input/out dtype mismatch");
  TORCH_CHECK(input.size(-1) == 2 * out.size(-1), "invalid output width");
  TORCH_CHECK(sorted_token_ids.is_cuda() && sorted_token_ids.is_contiguous() &&
                  sorted_token_ids.scalar_type() == at::kInt,
              "sorted_token_ids must be a contiguous int32 CUDA tensor");
  TORCH_CHECK(num_tokens_post_padded.is_cuda() && num_tokens_post_padded.scalar_type() == at::kInt &&
                  num_tokens_post_padded.numel() >= 1,
              "num_tokens_post_padded must be an int32 CUDA tensor");
  TORCH_CHECK(num_valid * input.size(-1) <= input.numel(), "num_valid exceeds input's rows");
  const int d = input.size(-1) / 2;
  // One block per row of out, as many as sort positions exist (the rest of out stays as it is).
  const int64_t positions = std::min<int64_t>(out.numel() / out.size(-1), sorted_token_ids.numel());
  if (positions == 0) return out;

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
#define LAUNCH(TYPE)                                                                                     \
  do {                                                                                                   \
    constexpr uint32_t vec_size = 16 / sizeof(TYPE);                                                     \
    dim3 block(std::min(static_cast<uint32_t>(d / vec_size), 1024U));                                     \
    act_and_mul_sorted_kernel<TYPE, silu<TYPE>><<<positions, block, 0, stream>>>(                        \
        static_cast<TYPE*>(out.data_ptr()), static_cast<TYPE*>(input.data_ptr()),                        \
        sorted_token_ids.data_ptr<int32_t>(), num_tokens_post_padded.data_ptr<int32_t>(), num_valid, d); \
  } while (0)
  if (input.scalar_type() == at::kHalf) LAUNCH(half);
  else if (input.scalar_type() == at::kBFloat16) LAUNCH(__nv_bfloat16);
  else if (input.scalar_type() == at::kFloat) LAUNCH(float);
  else TORCH_CHECK(false, "unsupported dtype");
#undef LAUNCH
  return out;
}

TORCH_LIBRARY_FRAGMENT(flux_kernel, m) {
  m.def("silu_and_mul(Tensor(a!) out, Tensor input) -> Tensor(a!)", &silu_and_mul);
  m.def("silu_and_mul_sorted(Tensor(a!) out, Tensor input, Tensor sorted_token_ids, Tensor num_tokens_post_padded, "
        "int num_valid) -> Tensor(a!)",
        &silu_and_mul_sorted);
}
