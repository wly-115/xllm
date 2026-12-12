/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/torch_npu.h>

#include <cstdint>
#include <limits>
#include <utility>

#include "acl/acl.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

extern "C" {

bool launch_dit_indexed_ada_rmsnorm(int32_t hidden_size,
                                    uint8_t* x,
                                    uint8_t* w,
                                    uint8_t* table,
                                    uint8_t* idx,
                                    uint8_t* y,
                                    int32_t seq_len,
                                    float eps,
                                    aclrtStream stream);

bool launch_dit_indexed_gated_add_ada_rmsnorm(int32_t hidden_size,
                                              uint8_t* x,
                                              uint8_t* a,
                                              uint8_t* w,
                                              uint8_t* table,
                                              uint8_t* idx,
                                              uint8_t* norm_out,
                                              uint8_t* h_out,
                                              int32_t seq_len,
                                              float eps,
                                              aclrtStream stream);

bool launch_dit_indexed_gated_add(int32_t hidden_size,
                                  uint8_t* h,
                                  uint8_t* ff,
                                  uint8_t* table,
                                  uint8_t* idx,
                                  uint8_t* out,
                                  int32_t seq_len,
                                  aclrtStream stream);

bool launch_dit_indexed_ada_scale_shift(int32_t hidden_size,
                                        uint8_t* x,
                                        uint8_t* table,
                                        uint8_t* idx,
                                        uint8_t* y,
                                        int32_t seq_len,
                                        int32_t shift_term,
                                        int32_t scale_term,
                                        aclrtStream stream);

bool launch_dit_indexed_gate_mul(int32_t hidden_size,
                                 uint8_t* x,
                                 uint8_t* table,
                                 uint8_t* idx,
                                 uint8_t* y,
                                 int32_t seq_len,
                                 int32_t gate_term,
                                 aclrtStream stream);

void launch_dit_qk_bsnd_to_bnsd_rmsnorm_rope_hd128_rd96(uint8_t* q_in,
                                                        uint8_t* k_in,
                                                        uint8_t* wq,
                                                        uint8_t* wk,
                                                        uint8_t* cos_p,
                                                        uint8_t* sin_p,
                                                        uint8_t* q_out,
                                                        uint8_t* k_out,
                                                        int32_t num_heads,
                                                        int32_t seq_len,
                                                        int32_t in_s_stride,
                                                        float eps,
                                                        aclrtStream stream);

void launch_dit_qk_bsnd_to_bnsd_rope_hd128_rd96(uint8_t* q_in,
                                                uint8_t* k_in,
                                                uint8_t* cos_p,
                                                uint8_t* sin_p,
                                                uint8_t* q_out,
                                                uint8_t* k_out,
                                                int32_t num_heads,
                                                int32_t seq_len,
                                                int32_t in_s_stride,
                                                aclrtStream stream);

}  // extern "C"

namespace xllm::kernel::npu::tilelang {
namespace {

constexpr int64_t kDiTModTerms = 6;
constexpr int64_t kMinIndexPad = 8;
constexpr int64_t kQkSupportedHeadDim = 128;
constexpr int64_t kQkSupportedRopeDim = 96;
constexpr int64_t kQkMaxShardHeads = 28;

uint8_t* to_byte_ptr(const torch::Tensor& tensor) {
  return reinterpret_cast<uint8_t*>(const_cast<void*>(tensor.data_ptr()));
}

bool is_npu_bf16_contiguous(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.device().type() == torch::kPrivateUse1 &&
         tensor.scalar_type() == torch::kBFloat16 && tensor.is_contiguous();
}

uint8_t* resolve_optional_indices_ptr(const torch::Tensor& indices_i32_padded,
                                      int64_t seq_len) {
  if (!indices_i32_padded.defined()) {
    return nullptr;
  }
  CHECK(indices_i32_padded.device().type() == torch::kPrivateUse1);
  CHECK_EQ(indices_i32_padded.scalar_type(), torch::kInt32);
  CHECK(indices_i32_padded.is_contiguous());
  CHECK_GE(indices_i32_padded.numel(), seq_len + kMinIndexPad);
  return to_byte_ptr(indices_i32_padded);
}

bool has_valid_rope_cos_sin(const torch::Tensor& cos,
                            const torch::Tensor& sin,
                            int64_t seq_len) {
  if (!is_npu_bf16_contiguous(cos) || !is_npu_bf16_contiguous(sin) ||
      cos.sizes() != sin.sizes()) {
    return false;
  }
  const bool valid_2d = cos.dim() == 2 && cos.size(0) == seq_len &&
                        cos.size(1) == kQkSupportedRopeDim;
  const bool valid_4d = cos.dim() == 4 && cos.size(0) == 1 &&
                        cos.size(1) == seq_len && cos.size(2) == 1 &&
                        cos.size(3) == kQkSupportedRopeDim;
  return valid_2d || valid_4d;
}

}  // namespace

bool has_dit_fused_adaln_specialization(int64_t hidden_size) {
  return hidden_size == 3072 || hidden_size == 4096 || hidden_size == 5120 ||
         hidden_size == 5376;
}

bool can_dit_fused_adaln(const torch::Tensor& hidden_states,
                         const torch::Tensor& weight1,
                         const torch::Tensor& weight2,
                         const torch::Tensor& table,
                         const torch::Tensor& indices_i32_padded) {
  if (!is_npu_bf16_contiguous(hidden_states) ||
      !is_npu_bf16_contiguous(weight1) || !is_npu_bf16_contiguous(weight2) ||
      !is_npu_bf16_contiguous(table)) {
    return false;
  }
  if (hidden_states.dim() != 3 || hidden_states.size(0) != 1) {
    return false;
  }
  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  if (seq_len <= 0 ||
      seq_len > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      !has_dit_fused_adaln_specialization(hidden_size)) {
    return false;
  }
  if (weight1.dim() != 1 || weight1.size(0) != hidden_size ||
      weight2.dim() != 1 || weight2.size(0) != hidden_size) {
    return false;
  }
  if (table.dim() != 3 || table.size(1) != kDiTModTerms ||
      table.size(2) != hidden_size) {
    return false;
  }
  if (indices_i32_padded.defined()) {
    if (indices_i32_padded.device().type() != torch::kPrivateUse1 ||
        indices_i32_padded.scalar_type() != torch::kInt32 ||
        !indices_i32_padded.is_contiguous() || indices_i32_padded.dim() != 1 ||
        indices_i32_padded.size(0) < seq_len + kMinIndexPad) {
      return false;
    }
  } else if (table.size(0) < 1) {
    return false;
  }
  return true;
}

void dit_indexed_ada_scale_shift_inplace(
    torch::Tensor& hidden_states,
    const torch::Tensor& table,
    const torch::Tensor& indices_i32_padded,
    int64_t shift_term,
    int64_t scale_term) {
  CHECK(is_npu_bf16_contiguous(hidden_states))
      << "DiT AdaScaleShift: hidden_states must be contiguous BF16 NPU tensor";
  CHECK(is_npu_bf16_contiguous(table))
      << "DiT AdaScaleShift: table must be contiguous BF16 NPU tensor";
  CHECK_EQ(hidden_states.dim(), 3);
  CHECK_EQ(hidden_states.size(0), 1);
  CHECK_GE(shift_term, 0);
  CHECK_LT(shift_term, kDiTModTerms);
  CHECK_GE(scale_term, 0);
  CHECK_LT(scale_term, kDiTModTerms);

  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  CHECK_GT(seq_len, 0);
  CHECK_EQ(table.size(1), kDiTModTerms);
  CHECK_EQ(table.size(2), hidden_size);
  uint8_t* idx_ptr = resolve_optional_indices_ptr(indices_i32_padded, seq_len);

  const int32_t device_id = hidden_states.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* x_ptr = to_byte_ptr(hidden_states);
  uint8_t* tbl_ptr = to_byte_ptr(table);
  const int32_t h_i32 = static_cast<int32_t>(hidden_size);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const int32_t shift_i32 = static_cast<int32_t>(shift_term);
  const int32_t scale_i32 = static_cast<int32_t>(scale_term);

  auto launch_call = [x_ptr,
                      tbl_ptr,
                      idx_ptr,
                      h_i32,
                      s_i32,
                      shift_i32,
                      scale_i32,
                      acl_stream]() -> int {
    const bool launched = launch_dit_indexed_ada_scale_shift(h_i32,
                                                             x_ptr,
                                                             tbl_ptr,
                                                             idx_ptr,
                                                             x_ptr,
                                                             s_i32,
                                                             shift_i32,
                                                             scale_i32,
                                                             acl_stream);
    CHECK(launched) << "Unsupported DiT AdaScaleShift hidden_size=" << h_i32;
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_indexed_ada_scale_shift_inplace");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
}

void dit_indexed_gate_mul_inplace(torch::Tensor& hidden_states,
                                  const torch::Tensor& table,
                                  const torch::Tensor& indices_i32_padded,
                                  int64_t gate_term) {
  CHECK(is_npu_bf16_contiguous(hidden_states))
      << "DiT GateMul: hidden_states must be contiguous BF16 NPU tensor";
  CHECK(is_npu_bf16_contiguous(table))
      << "DiT GateMul: table must be contiguous BF16 NPU tensor";
  CHECK_EQ(hidden_states.dim(), 3);
  CHECK_EQ(hidden_states.size(0), 1);
  CHECK_GE(gate_term, 0);
  CHECK_LT(gate_term, kDiTModTerms);

  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  CHECK_GT(seq_len, 0);
  CHECK_EQ(table.size(1), kDiTModTerms);
  CHECK_EQ(table.size(2), hidden_size);
  uint8_t* idx_ptr = resolve_optional_indices_ptr(indices_i32_padded, seq_len);

  const int32_t device_id = hidden_states.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* x_ptr = to_byte_ptr(hidden_states);
  uint8_t* tbl_ptr = to_byte_ptr(table);
  const int32_t h_i32 = static_cast<int32_t>(hidden_size);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const int32_t gate_i32 = static_cast<int32_t>(gate_term);

  auto launch_call =
      [x_ptr, tbl_ptr, idx_ptr, h_i32, s_i32, gate_i32, acl_stream]() -> int {
    const bool launched = launch_dit_indexed_gate_mul(
        h_i32, x_ptr, tbl_ptr, idx_ptr, x_ptr, s_i32, gate_i32, acl_stream);
    CHECK(launched) << "Unsupported DiT GateMul hidden_size=" << h_i32;
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_indexed_gate_mul_inplace");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
}

torch::Tensor dit_indexed_ada_rmsnorm(const torch::Tensor& hidden_states,
                                      const torch::Tensor& weight,
                                      const torch::Tensor& table,
                                      const torch::Tensor& indices_i32_padded,
                                      double eps) {
  CHECK(is_npu_bf16_contiguous(hidden_states));
  CHECK(is_npu_bf16_contiguous(weight));
  CHECK(is_npu_bf16_contiguous(table));
  CHECK_EQ(hidden_states.dim(), 3);
  CHECK_EQ(hidden_states.size(0), 1);

  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  uint8_t* idx_ptr = resolve_optional_indices_ptr(indices_i32_padded, seq_len);

  torch::Tensor output = torch::empty_like(hidden_states);
  const int32_t device_id = hidden_states.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* x_ptr = to_byte_ptr(hidden_states);
  uint8_t* w_ptr = to_byte_ptr(weight);
  uint8_t* tbl_ptr = to_byte_ptr(table);
  uint8_t* out_ptr = to_byte_ptr(output);
  const int32_t h_i32 = static_cast<int32_t>(hidden_size);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const float eps_f32 = static_cast<float>(eps);

  auto launch_call = [x_ptr,
                      w_ptr,
                      tbl_ptr,
                      idx_ptr,
                      out_ptr,
                      h_i32,
                      s_i32,
                      eps_f32,
                      acl_stream]() -> int {
    const bool launched = launch_dit_indexed_ada_rmsnorm(h_i32,
                                                         x_ptr,
                                                         w_ptr,
                                                         tbl_ptr,
                                                         idx_ptr,
                                                         out_ptr,
                                                         s_i32,
                                                         eps_f32,
                                                         acl_stream);
    CHECK(launched) << "Unsupported DiT AdaRMSNorm hidden_size=" << h_i32;
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_indexed_ada_rmsnorm");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
  return output;
}

std::pair<torch::Tensor, torch::Tensor> dit_indexed_gated_add_ada_rmsnorm(
    const torch::Tensor& hidden_states,
    const torch::Tensor& attn_update,
    const torch::Tensor& weight,
    const torch::Tensor& table,
    const torch::Tensor& indices_i32_padded,
    double eps) {
  CHECK(is_npu_bf16_contiguous(hidden_states));
  CHECK(is_npu_bf16_contiguous(weight));
  CHECK(is_npu_bf16_contiguous(table));
  CHECK_EQ(hidden_states.sizes(), attn_update.sizes());

  torch::Tensor attn_contig =
      attn_update.is_contiguous() ? attn_update : attn_update.contiguous();
  CHECK(is_npu_bf16_contiguous(attn_contig));

  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  uint8_t* idx_ptr = resolve_optional_indices_ptr(indices_i32_padded, seq_len);

  torch::Tensor norm_out = torch::empty_like(hidden_states);
  torch::Tensor h_out = torch::empty_like(hidden_states);
  const int32_t device_id = hidden_states.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* x_ptr = to_byte_ptr(hidden_states);
  uint8_t* a_ptr = to_byte_ptr(attn_contig);
  uint8_t* w_ptr = to_byte_ptr(weight);
  uint8_t* tbl_ptr = to_byte_ptr(table);
  uint8_t* norm_ptr = to_byte_ptr(norm_out);
  uint8_t* h_ptr = to_byte_ptr(h_out);
  const int32_t h_i32 = static_cast<int32_t>(hidden_size);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const float eps_f32 = static_cast<float>(eps);

  auto launch_call = [x_ptr,
                      a_ptr,
                      w_ptr,
                      tbl_ptr,
                      idx_ptr,
                      norm_ptr,
                      h_ptr,
                      h_i32,
                      s_i32,
                      eps_f32,
                      acl_stream]() -> int {
    const bool launched = launch_dit_indexed_gated_add_ada_rmsnorm(h_i32,
                                                                   x_ptr,
                                                                   a_ptr,
                                                                   w_ptr,
                                                                   tbl_ptr,
                                                                   idx_ptr,
                                                                   norm_ptr,
                                                                   h_ptr,
                                                                   s_i32,
                                                                   eps_f32,
                                                                   acl_stream);
    CHECK(launched) << "Unsupported DiT GatedAddAdaRMSNorm hidden_size="
                    << h_i32;
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_indexed_gated_add_ada_rmsnorm");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
  return {std::move(norm_out), std::move(h_out)};
}

torch::Tensor dit_indexed_gated_add(const torch::Tensor& residual_h,
                                    const torch::Tensor& ff_output,
                                    const torch::Tensor& table,
                                    const torch::Tensor& indices_i32_padded) {
  CHECK(is_npu_bf16_contiguous(residual_h))
      << "DiT GatedAdd: residual_h must be contiguous BF16 NPU";
  CHECK(is_npu_bf16_contiguous(table))
      << "DiT GatedAdd: table must be contiguous BF16 NPU";
  CHECK_EQ(residual_h.sizes(), ff_output.sizes());

  torch::Tensor ff_contig =
      ff_output.is_contiguous() ? ff_output : ff_output.contiguous();
  CHECK(is_npu_bf16_contiguous(ff_contig));

  const int64_t seq_len = residual_h.size(1);
  const int64_t hidden_size = residual_h.size(2);
  uint8_t* idx_ptr = resolve_optional_indices_ptr(indices_i32_padded, seq_len);

  torch::Tensor output = torch::empty_like(residual_h);
  const int32_t device_id = residual_h.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* res_ptr = to_byte_ptr(residual_h);
  uint8_t* ff_ptr = to_byte_ptr(ff_contig);
  uint8_t* tbl_ptr = to_byte_ptr(table);
  uint8_t* out_ptr = to_byte_ptr(output);
  const int32_t h_i32 = static_cast<int32_t>(hidden_size);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);

  auto launch_call =
      [res_ptr, ff_ptr, tbl_ptr, idx_ptr, out_ptr, h_i32, s_i32, acl_stream]()
      -> int {
    const bool launched = launch_dit_indexed_gated_add(
        h_i32, res_ptr, ff_ptr, tbl_ptr, idx_ptr, out_ptr, s_i32, acl_stream);
    CHECK(launched) << "Unsupported DiT GatedAdd hidden_size=" << h_i32;
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_indexed_gated_add");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
  return output;
}

bool can_dit_qk_bsnd_to_bnsd_rope(const torch::Tensor& q,
                                  const torch::Tensor& k,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin) {
  if (!q.defined() || !k.defined()) {
    return false;
  }
  if (q.device().type() != torch::kPrivateUse1 ||
      k.device().type() != torch::kPrivateUse1 ||
      q.scalar_type() != torch::kBFloat16 ||
      k.scalar_type() != torch::kBFloat16) {
    return false;
  }
  if (q.dim() != 4 || k.dim() != 4 || q.sizes() != k.sizes() ||
      q.size(0) != 1) {
    return false;
  }
  const int64_t seq_len = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_dim = q.size(3);
  if (seq_len <= 0 || num_heads <= 0 || num_heads > kQkMaxShardHeads ||
      head_dim != kQkSupportedHeadDim) {
    return false;
  }
  if (q.stride(3) != 1 || q.stride(2) != head_dim || k.stride(3) != 1 ||
      k.stride(2) != head_dim || q.stride(1) != k.stride(1) ||
      q.stride(1) < num_heads * head_dim || (q.stride(1) % 16) != 0) {
    return false;
  }
  return has_valid_rope_cos_sin(cos, sin, seq_len);
}

std::pair<torch::Tensor, torch::Tensor> dit_qk_bsnd_to_bnsd_rope(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& cos,
    const torch::Tensor& sin) {
  CHECK(can_dit_qk_bsnd_to_bnsd_rope(q, k, cos, sin))
      << "Unsupported inputs for DiT fused QK BSND->BNSD RoPE kernel";
  const int64_t seq_len = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_dim = q.size(3);
  const int64_t in_s_stride = q.stride(1);

  torch::Tensor q_out =
      torch::empty({1, num_heads, seq_len, head_dim}, q.options());
  torch::Tensor k_out =
      torch::empty({1, num_heads, seq_len, head_dim}, k.options());
  const int32_t device_id = q.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* q_ptr = to_byte_ptr(q);
  uint8_t* k_ptr = to_byte_ptr(k);
  uint8_t* cos_ptr = to_byte_ptr(cos);
  uint8_t* sin_ptr = to_byte_ptr(sin);
  uint8_t* qo_ptr = to_byte_ptr(q_out);
  uint8_t* ko_ptr = to_byte_ptr(k_out);
  const int32_t h_i32 = static_cast<int32_t>(num_heads);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const int32_t stride_i32 = static_cast<int32_t>(in_s_stride);

  auto launch_call = [q_ptr,
                      k_ptr,
                      cos_ptr,
                      sin_ptr,
                      qo_ptr,
                      ko_ptr,
                      h_i32,
                      s_i32,
                      stride_i32,
                      acl_stream]() -> int {
    launch_dit_qk_bsnd_to_bnsd_rope_hd128_rd96(q_ptr,
                                               k_ptr,
                                               cos_ptr,
                                               sin_ptr,
                                               qo_ptr,
                                               ko_ptr,
                                               h_i32,
                                               s_i32,
                                               stride_i32,
                                               acl_stream);
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_qk_bsnd_to_bnsd_rope");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
  return {std::move(q_out), std::move(k_out)};
}

bool can_dit_qk_bsnd_to_bnsd_rmsnorm_rope(const torch::Tensor& q,
                                          const torch::Tensor& k,
                                          const torch::Tensor& q_weight,
                                          const torch::Tensor& k_weight,
                                          const torch::Tensor& cos,
                                          const torch::Tensor& sin) {
  if (!is_npu_bf16_contiguous(q_weight) || !is_npu_bf16_contiguous(k_weight) ||
      q_weight.numel() != kQkSupportedHeadDim ||
      k_weight.numel() != kQkSupportedHeadDim) {
    return false;
  }
  return can_dit_qk_bsnd_to_bnsd_rope(q, k, cos, sin);
}

std::pair<torch::Tensor, torch::Tensor> dit_qk_bsnd_to_bnsd_rmsnorm_rope(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    double eps) {
  CHECK(
      can_dit_qk_bsnd_to_bnsd_rmsnorm_rope(q, k, q_weight, k_weight, cos, sin))
      << "Unsupported inputs for DiT fused QK BSND->BNSD RMSNorm+RoPE kernel";
  const int64_t seq_len = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_dim = q.size(3);
  const int64_t in_s_stride = q.stride(1);

  torch::Tensor q_out =
      torch::empty({1, num_heads, seq_len, head_dim}, q.options());
  torch::Tensor k_out =
      torch::empty({1, num_heads, seq_len, head_dim}, k.options());
  const int32_t device_id = q.device().index();
  aclrtStream acl_stream =
      c10_npu::getCurrentNPUStream(device_id).stream(false);
  uint8_t* q_ptr = to_byte_ptr(q);
  uint8_t* k_ptr = to_byte_ptr(k);
  uint8_t* wq_ptr = to_byte_ptr(q_weight);
  uint8_t* wk_ptr = to_byte_ptr(k_weight);
  uint8_t* cos_ptr = to_byte_ptr(cos);
  uint8_t* sin_ptr = to_byte_ptr(sin);
  uint8_t* qo_ptr = to_byte_ptr(q_out);
  uint8_t* ko_ptr = to_byte_ptr(k_out);
  const int32_t h_i32 = static_cast<int32_t>(num_heads);
  const int32_t s_i32 = static_cast<int32_t>(seq_len);
  const int32_t stride_i32 = static_cast<int32_t>(in_s_stride);
  const float eps_f32 = static_cast<float>(eps);

  auto launch_call = [q_ptr,
                      k_ptr,
                      wq_ptr,
                      wk_ptr,
                      cos_ptr,
                      sin_ptr,
                      qo_ptr,
                      ko_ptr,
                      h_i32,
                      s_i32,
                      stride_i32,
                      eps_f32,
                      acl_stream]() -> int {
    launch_dit_qk_bsnd_to_bnsd_rmsnorm_rope_hd128_rd96(q_ptr,
                                                       k_ptr,
                                                       wq_ptr,
                                                       wk_ptr,
                                                       cos_ptr,
                                                       sin_ptr,
                                                       qo_ptr,
                                                       ko_ptr,
                                                       h_i32,
                                                       s_i32,
                                                       stride_i32,
                                                       eps_f32,
                                                       acl_stream);
    return 0;
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("dit_qk_bsnd_to_bnsd_rmsnorm_rope");
  cmd.SetCustomHandler(launch_call);
  cmd.Run();
  return {std::move(q_out), std::move(k_out)};
}

}  // namespace xllm::kernel::npu::tilelang
