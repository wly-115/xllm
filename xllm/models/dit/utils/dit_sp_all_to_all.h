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

#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <utility>

#include "framework/parallel_state/parallel_state.h"

namespace xllm::dit {

// Zero-copy batch_size==1 Ulysses sequence-parallel 4D all-to-all helper
// shared across DiT attention modules and DiTParallelLinear.
// Eliminates one full [B, S, H, D] HBM transpose on both scatter=2,gather=1
// (seq-to-head) and scatter=1,gather=2 (head-to-seq), and releases send/recv
// buffers immediately after completion.
inline std::function<torch::Tensor()> sp_all_to_all_4d(
    const torch::Tensor& input,
    int64_t scatter_idx,
    int64_t gather_idx,
    bool async_ops,
    ProcessGroup* process_group) {
  CHECK_EQ(input.dim(), 4) << "sp_all_to_all_4d expects 4D tensor [B, S, H, D]";
  if (process_group == nullptr || process_group->world_size() <= 1) {
    return [input]() -> torch::Tensor { return input; };
  }

  const int64_t sp_size = process_group->world_size();
  const int64_t batch_size = input.size(0);
  if (batch_size == 1 && scatter_idx == 2 && gather_idx == 1) {
    const int64_t local_seq = input.size(1);
    const int64_t num_heads = input.size(2);
    const int64_t head_dim = input.size(3);
    CHECK_EQ(num_heads % sp_size, 0)
        << "sp_all_to_all_4d: num_heads must be divisible by sp_size";
    const int64_t shard_heads = num_heads / sp_size;
    const int64_t full_seq = local_seq * sp_size;

    torch::Tensor send_buf =
        input.reshape({local_seq, sp_size, shard_heads, head_dim})
            .transpose(/*dim0=*/0, /*dim1=*/1)
            .contiguous();
    torch::Tensor recv_buf = torch::empty_like(send_buf);
    if (!async_ops) {
      process_group->all_to_all_single(recv_buf,
                                       send_buf,
                                       /*output_split_sizes=*/{},
                                       /*input_split_sizes=*/{},
                                       /*async_op=*/false);
      send_buf.reset();
      torch::Tensor out_view =
          recv_buf.view({1, full_seq, shard_heads, head_dim});
      return [out_view = std::move(out_view)]() mutable -> torch::Tensor {
        return std::move(out_view);
      };
    }

    c10::intrusive_ptr<c10d::Work> work;
    process_group->all_to_all_single(recv_buf,
                                     send_buf,
                                     /*output_split_sizes=*/{},
                                     /*input_split_sizes=*/{},
                                     /*async_op=*/true,
                                     &work);
    return [recv_buf = std::move(recv_buf),
            send_buf = std::move(send_buf),
            work = std::move(work),
            full_seq,
            shard_heads,
            head_dim]() mutable -> torch::Tensor {
      if (work != nullptr) {
        work->wait();
      }
      send_buf.reset();
      torch::Tensor out_buf = std::move(recv_buf);
      return out_buf.view({1, full_seq, shard_heads, head_dim});
    };
  }

  if (batch_size == 1 && scatter_idx == 1 && gather_idx == 2) {
    const int64_t full_seq = input.size(1);
    const int64_t shard_heads = input.size(2);
    const int64_t head_dim = input.size(3);
    CHECK_EQ(full_seq % sp_size, 0)
        << "sp_all_to_all_4d: full_seq must be divisible by sp_size";
    const int64_t local_seq = full_seq / sp_size;
    const int64_t full_heads = shard_heads * sp_size;

    torch::Tensor send_buf = input.is_contiguous() ? input : input.contiguous();
    torch::Tensor send_view =
        send_buf.view({sp_size, local_seq, shard_heads, head_dim});
    torch::Tensor recv_buf = torch::empty_like(send_view);
    if (!async_ops) {
      process_group->all_to_all_single(recv_buf,
                                       send_view,
                                       /*output_split_sizes=*/{},
                                       /*input_split_sizes=*/{},
                                       /*async_op=*/false);
      send_view.reset();
      send_buf.reset();
      torch::Tensor out_tensor =
          recv_buf.transpose(/*dim0=*/0, /*dim1=*/1)
              .contiguous()
              .view({1, local_seq, full_heads, head_dim});
      return [out_tensor = std::move(out_tensor)]() mutable -> torch::Tensor {
        return std::move(out_tensor);
      };
    }

    c10::intrusive_ptr<c10d::Work> work;
    process_group->all_to_all_single(recv_buf,
                                     send_view,
                                     /*output_split_sizes=*/{},
                                     /*input_split_sizes=*/{},
                                     /*async_op=*/true,
                                     &work);
    return [recv_buf = std::move(recv_buf),
            send_buf = std::move(send_buf),
            send_view = std::move(send_view),
            work = std::move(work),
            local_seq,
            full_heads,
            head_dim]() mutable -> torch::Tensor {
      if (work != nullptr) {
        work->wait();
      }
      send_view.reset();
      send_buf.reset();
      torch::Tensor out_buf = std::move(recv_buf);
      return out_buf.transpose(/*dim0=*/0, /*dim1=*/1)
          .contiguous()
          .view({1, local_seq, full_heads, head_dim});
    };
  }

  return parallel_state::all_to_all_4D(
      input, scatter_idx, gather_idx, async_ops, process_group);
}

}  // namespace xllm::dit
