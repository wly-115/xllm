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

#include <runtime/rt_ffts.h>

#include <cstdint>

#include "acl/acl.h"
#include "kernel_operator.h"

namespace {

#define XLLM_ASCENDC_ENQ_IDENT En##Que
template <typename QueT, typename TensorT>
__aicore__ inline void push_queue(QueT& que, const TensorT& tensor) {
  que.XLLM_ASCENDC_ENQ_IDENT(tensor);
}
#undef XLLM_ASCENDC_ENQ_IDENT

constexpr int32_t kVecCores = 48;
constexpr int32_t kModTerms = 6;

constexpr int32_t kQkHeadDim = 128;
constexpr int32_t kQkRopeDim = 96;
constexpr int32_t kQkHalfRopeDim = 48;
constexpr int32_t kQkMaxShardHeads = 28;
constexpr int32_t kQkBatchS = 4;

template <int32_t kHidden>
__aicore__ inline void dit_indexed_ada_scale_shift_impl(GM_ADDR x_gm,
                                                        GM_ADDR table_gm,
                                                        GM_ADDR idx_gm,
                                                        GM_ADDR y_gm,
                                                        int32_t seq_len,
                                                        int32_t shift_term,
                                                        int32_t scale_term) {
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t rows_per_core =
      (((seq_len + kVecCores - 1) / kVecCores) + 7) & ~7;
  const int32_t r0 = tid * rows_per_core;
  if (r0 >= seq_len) {
    return;
  }
  const int32_t nrows =
      (r0 + rows_per_core <= seq_len) ? rows_per_core : (seq_len - r0);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> x_gt;
  AscendC::GlobalTensor<bfloat16_t> tbl_gt;
  AscendC::GlobalTensor<bfloat16_t> y_gt;
  x_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
  tbl_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(table_gm));
  y_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_gm));

  const bool has_indices = (idx_gm != nullptr);
  AscendC::GlobalTensor<int32_t> idx_gt;
  if (has_indices) {
    idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_gm));
    AscendC::DataCacheCleanAndInvalid<int32_t,
                                      AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(idx_gt);
  }

  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_q;
  AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_q;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calc_buf;
  pipe.InitBuffer(in_q, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(out_q, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(calc_buf, 90112);

  AscendC::LocalTensor<float> sh_f = calc_buf.GetWithOffset<float>(kHidden, 0);
  AscendC::LocalTensor<float> sc_f =
      calc_buf.GetWithOffset<float>(kHidden, 1 * kHidden * 4);
  AscendC::LocalTensor<float> xf =
      calc_buf.GetWithOffset<float>(kHidden, 2 * kHidden * 4);
  AscendC::LocalTensor<bfloat16_t> mod_h =
      calc_buf.GetWithOffset<bfloat16_t>(kHidden, 3 * kHidden * 4);

  int32_t cached_m = -1;
  {
    AscendC::LocalTensor<bfloat16_t> xh = in_q.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(xh, x_gt[static_cast<int64_t>(r0) * kHidden], kHidden);
    push_queue(in_q, xh);
  }

  for (int32_t i = 0; i < nrows; ++i) {
    if (i + 1 < nrows) {
      AscendC::LocalTensor<bfloat16_t> xh_next = in_q.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(
          xh_next, x_gt[static_cast<int64_t>(r0 + i + 1) * kHidden], kHidden);
      push_queue(in_q, xh_next);
    }

    const int32_t m = has_indices ? idx_gt.GetValue(r0 + i) : 0;
    if (m != cached_m) {
      cached_m = m;
      const int32_t base = m * kModTerms * kHidden;
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + shift_term * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(sh_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + scale_term * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(sc_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::Adds(sc_f, sc_f, 1.0f, kHidden);
      AscendC::Cast(mod_h, sc_f, AscendC::RoundMode::CAST_RINT, kHidden);
      AscendC::Cast(sc_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::LocalTensor<bfloat16_t> xh = in_q.DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> yh = out_q.AllocTensor<bfloat16_t>();
    AscendC::Cast(xf, xh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_q.FreeTensor(xh);

    AscendC::Mul(xf, xf, sc_f, kHidden);
    AscendC::Add(xf, xf, sh_f, kHidden);
    AscendC::Cast(yh, xf, AscendC::RoundMode::CAST_RINT, kHidden);

    push_queue(out_q, yh);
    yh = out_q.DeQue<bfloat16_t>();
    AscendC::DataCopy(
        y_gt[static_cast<int64_t>(r0 + i) * kHidden], yh, kHidden);
    out_q.FreeTensor(yh);
  }
}

template <int32_t kHidden>
__aicore__ inline void dit_indexed_gate_mul_impl(GM_ADDR x_gm,
                                                 GM_ADDR table_gm,
                                                 GM_ADDR idx_gm,
                                                 GM_ADDR y_gm,
                                                 int32_t seq_len,
                                                 int32_t gate_term) {
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t rows_per_core =
      (((seq_len + kVecCores - 1) / kVecCores) + 7) & ~7;
  const int32_t r0 = tid * rows_per_core;
  if (r0 >= seq_len) {
    return;
  }
  const int32_t nrows =
      (r0 + rows_per_core <= seq_len) ? rows_per_core : (seq_len - r0);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> x_gt;
  AscendC::GlobalTensor<bfloat16_t> tbl_gt;
  AscendC::GlobalTensor<bfloat16_t> y_gt;
  x_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
  tbl_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(table_gm));
  y_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_gm));

  const bool has_indices = (idx_gm != nullptr);
  AscendC::GlobalTensor<int32_t> idx_gt;
  if (has_indices) {
    idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_gm));
    AscendC::DataCacheCleanAndInvalid<int32_t,
                                      AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(idx_gt);
  }

  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_q;
  AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_q;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calc_buf;
  pipe.InitBuffer(in_q, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(out_q, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(calc_buf, 65536);

  AscendC::LocalTensor<float> gf = calc_buf.GetWithOffset<float>(kHidden, 0);
  AscendC::LocalTensor<float> xf =
      calc_buf.GetWithOffset<float>(kHidden, 1 * kHidden * 4);
  AscendC::LocalTensor<bfloat16_t> mod_h =
      calc_buf.GetWithOffset<bfloat16_t>(kHidden, 2 * kHidden * 4);

  int32_t cached_m = -1;
  {
    AscendC::LocalTensor<bfloat16_t> xh = in_q.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(xh, x_gt[static_cast<int64_t>(r0) * kHidden], kHidden);
    push_queue(in_q, xh);
  }

  for (int32_t i = 0; i < nrows; ++i) {
    if (i + 1 < nrows) {
      AscendC::LocalTensor<bfloat16_t> xh_next = in_q.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(
          xh_next, x_gt[static_cast<int64_t>(r0 + i + 1) * kHidden], kHidden);
      push_queue(in_q, xh_next);
    }

    const int32_t m = has_indices ? idx_gt.GetValue(r0 + i) : 0;
    if (m != cached_m) {
      cached_m = m;
      const int32_t base = m * kModTerms * kHidden;
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + gate_term * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(gf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::LocalTensor<bfloat16_t> xh = in_q.DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> yh = out_q.AllocTensor<bfloat16_t>();
    AscendC::Cast(xf, xh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_q.FreeTensor(xh);

    AscendC::Mul(xf, xf, gf, kHidden);
    AscendC::Cast(yh, xf, AscendC::RoundMode::CAST_RINT, kHidden);

    push_queue(out_q, yh);
    yh = out_q.DeQue<bfloat16_t>();
    AscendC::DataCopy(
        y_gt[static_cast<int64_t>(r0 + i) * kHidden], yh, kHidden);
    out_q.FreeTensor(yh);
  }
}

template <int32_t kHidden>
__aicore__ inline void dit_indexed_gated_add_impl(GM_ADDR h_gm,
                                                  GM_ADDR ff_gm,
                                                  GM_ADDR table_gm,
                                                  GM_ADDR idx_gm,
                                                  GM_ADDR out_gm,
                                                  int32_t seq_len) {
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t rows_per_core =
      (((seq_len + kVecCores - 1) / kVecCores) + 7) & ~7;
  const int32_t r0 = tid * rows_per_core;
  if (r0 >= seq_len) {
    return;
  }
  const int32_t nrows =
      (r0 + rows_per_core <= seq_len) ? rows_per_core : (seq_len - r0);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> h_gt;
  AscendC::GlobalTensor<bfloat16_t> ff_gt;
  AscendC::GlobalTensor<bfloat16_t> tbl_gt;
  AscendC::GlobalTensor<bfloat16_t> out_gt;
  h_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_gm));
  ff_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ff_gm));
  tbl_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(table_gm));
  out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

  const bool has_indices = (idx_gm != nullptr);
  AscendC::GlobalTensor<int32_t> idx_gt;
  if (has_indices) {
    idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_gm));
    AscendC::DataCacheCleanAndInvalid<int32_t,
                                      AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(idx_gt);
  }

  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_qh;
  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_qf;
  AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_q;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calc_buf;
  pipe.InitBuffer(in_qh, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(in_qf, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(out_q, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(calc_buf, 90112);

  AscendC::LocalTensor<float> gf = calc_buf.GetWithOffset<float>(kHidden, 0);
  AscendC::LocalTensor<float> hf =
      calc_buf.GetWithOffset<float>(kHidden, 1 * kHidden * 4);
  AscendC::LocalTensor<float> ff_f =
      calc_buf.GetWithOffset<float>(kHidden, 2 * kHidden * 4);
  AscendC::LocalTensor<bfloat16_t> mod_h =
      calc_buf.GetWithOffset<bfloat16_t>(kHidden, 3 * kHidden * 4);

  int32_t cached_m = -1;
  {
    AscendC::LocalTensor<bfloat16_t> hh = in_qh.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(hh, h_gt[static_cast<int64_t>(r0) * kHidden], kHidden);
    push_queue(in_qh, hh);
    AscendC::LocalTensor<bfloat16_t> fh = in_qf.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(fh, ff_gt[static_cast<int64_t>(r0) * kHidden], kHidden);
    push_queue(in_qf, fh);
  }

  for (int32_t i = 0; i < nrows; ++i) {
    if (i + 1 < nrows) {
      AscendC::LocalTensor<bfloat16_t> hh_next =
          in_qh.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(
          hh_next, h_gt[static_cast<int64_t>(r0 + i + 1) * kHidden], kHidden);
      push_queue(in_qh, hh_next);
      AscendC::LocalTensor<bfloat16_t> fh_next =
          in_qf.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(
          fh_next, ff_gt[static_cast<int64_t>(r0 + i + 1) * kHidden], kHidden);
      push_queue(in_qf, fh_next);
    }

    const int32_t m = has_indices ? idx_gt.GetValue(r0 + i) : 0;
    if (m != cached_m) {
      cached_m = m;
      const int32_t base = m * kModTerms * kHidden;
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + 5 * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(gf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::LocalTensor<bfloat16_t> hh = in_qh.DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> fh = in_qf.DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> yh = out_q.AllocTensor<bfloat16_t>();

    AscendC::Cast(hf, hh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_qh.FreeTensor(hh);
    AscendC::Cast(ff_f, fh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_qf.FreeTensor(fh);

    AscendC::Mul(ff_f, ff_f, gf, kHidden);
    AscendC::Add(hf, hf, ff_f, kHidden);
    AscendC::Cast(yh, hf, AscendC::RoundMode::CAST_RINT, kHidden);

    push_queue(out_q, yh);
    yh = out_q.DeQue<bfloat16_t>();
    AscendC::DataCopy(
        out_gt[static_cast<int64_t>(r0 + i) * kHidden], yh, kHidden);
    out_q.FreeTensor(yh);
  }
}

}  // namespace

#define DEFINE_DIT_ADALN_MOD_KERNELS(HIDDEN)                                   \
  extern "C" __global__ __aicore__ void dit_indexed_ada_scale_shift_h##HIDDEN( \
      GM_ADDR x_gm,                                                            \
      GM_ADDR table_gm,                                                        \
      GM_ADDR idx_gm,                                                          \
      GM_ADDR y_gm,                                                            \
      int32_t seq_len,                                                         \
      int32_t shift_term,                                                      \
      int32_t scale_term,                                                      \
      uint64_t ffts_addr) {                                                    \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    (void)ffts_addr;                                                           \
    if ASCEND_IS_AIC {                                                         \
      return;                                                                  \
    }                                                                          \
    dit_indexed_ada_scale_shift_impl<HIDDEN>(                                  \
        x_gm, table_gm, idx_gm, y_gm, seq_len, shift_term, scale_term);        \
  }                                                                            \
  extern "C" __global__ __aicore__ void dit_indexed_gate_mul_h##HIDDEN(        \
      GM_ADDR x_gm,                                                            \
      GM_ADDR table_gm,                                                        \
      GM_ADDR idx_gm,                                                          \
      GM_ADDR y_gm,                                                            \
      int32_t seq_len,                                                         \
      int32_t gate_term,                                                       \
      uint64_t ffts_addr) {                                                    \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    (void)ffts_addr;                                                           \
    if ASCEND_IS_AIC {                                                         \
      return;                                                                  \
    }                                                                          \
    dit_indexed_gate_mul_impl<HIDDEN>(                                         \
        x_gm, table_gm, idx_gm, y_gm, seq_len, gate_term);                     \
  }                                                                            \
  extern "C" __global__ __aicore__ void dit_indexed_gated_add_h##HIDDEN(       \
      GM_ADDR h_gm,                                                            \
      GM_ADDR ff_gm,                                                           \
      GM_ADDR table_gm,                                                        \
      GM_ADDR idx_gm,                                                          \
      GM_ADDR out_gm,                                                          \
      int32_t seq_len,                                                         \
      uint64_t ffts_addr) {                                                    \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    (void)ffts_addr;                                                           \
    if ASCEND_IS_AIC {                                                         \
      return;                                                                  \
    }                                                                          \
    dit_indexed_gated_add_impl<HIDDEN>(                                        \
        h_gm, ff_gm, table_gm, idx_gm, out_gm, seq_len);                       \
  }

DEFINE_DIT_ADALN_MOD_KERNELS(3072)
DEFINE_DIT_ADALN_MOD_KERNELS(4096)
DEFINE_DIT_ADALN_MOD_KERNELS(5120)
DEFINE_DIT_ADALN_MOD_KERNELS(5376)

#undef DEFINE_DIT_ADALN_MOD_KERNELS

extern "C" __global__ __aicore__ void dit_qk_bsnd_to_bnsd_rope_hd128_rd96(
    GM_ADDR q_in_gm,
    GM_ADDR k_in_gm,
    GM_ADDR cos_gm,
    GM_ADDR sin_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    int32_t num_heads,
    int32_t seq_len,
    int32_t in_s_stride,
    uint64_t ffts_addr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  (void)ffts_addr;
  if ASCEND_IS_AIC {
    return;
  }
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t s_per_core = (seq_len + kVecCores - 1) / kVecCores;
  const int32_t s_start = tid * s_per_core;
  if (s_start >= seq_len) {
    return;
  }
  const int32_t my_s =
      (s_start + s_per_core <= seq_len) ? s_per_core : (seq_len - s_start);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> q_in_gt;
  AscendC::GlobalTensor<bfloat16_t> k_in_gt;
  AscendC::GlobalTensor<bfloat16_t> cos_gt;
  AscendC::GlobalTensor<bfloat16_t> sin_gt;
  AscendC::GlobalTensor<bfloat16_t> q_out_gt;
  AscendC::GlobalTensor<bfloat16_t> k_out_gt;
  q_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_in_gm));
  k_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_in_gm));
  cos_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_gm));
  sin_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin_gm));
  q_out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
  k_out_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out_gm));

  constexpr int32_t kMaxTileElems = kQkBatchS * 32 * kQkHeadDim;
  AscendC::TQue<AscendC::TPosition::VECIN, 1> in_q;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_q;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calc_buf;
  pipe.InitBuffer(in_q, 1, kMaxTileElems * sizeof(bfloat16_t));
  pipe.InitBuffer(out_q, 1, kMaxTileElems * sizeof(bfloat16_t));
  pipe.InitBuffer(calc_buf, 122880);

  constexpr int32_t kTileCap = kQkBatchS * kQkMaxShardHeads * kQkHeadDim;
  AscendC::LocalTensor<float> xf = calc_buf.GetWithOffset<float>(kTileCap, 0);
  AscendC::LocalTensor<float> tmp_f =
      calc_buf.GetWithOffset<float>(kTileCap, kTileCap * 4);
  constexpr int32_t kMetaOff = 2 * kTileCap * 4;
  AscendC::LocalTensor<float> cf =
      calc_buf.GetWithOffset<float>(kQkBatchS * kQkRopeDim, kMetaOff);
  AscendC::LocalTensor<float> sf =
      calc_buf.GetWithOffset<float>(kQkBatchS * kQkRopeDim, kMetaOff + 1536);

  const int32_t row_elems = num_heads * kQkHeadDim;
  const bool contiguous_rows = (in_s_stride == row_elems);
  const AscendC::BinaryRepeatParams rope_mul_p(1, 1, 1, 8, 16, 0);
  const AscendC::BinaryRepeatParams rope_add_p(1, 1, 1, 16, 8, 8);

  for (int32_t sb = 0; sb < my_s; sb += kQkBatchS) {
    const int32_t cur_bs = (sb + kQkBatchS <= my_s) ? kQkBatchS : (my_s - sb);
    const int32_t s0 = s_start + sb;
    const int32_t aligned_cs = ((cur_bs * kQkRopeDim + 15) / 16) * 16;

    {
      AscendC::LocalTensor<bfloat16_t> csh = in_q.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(csh, cos_gt[s0 * kQkRopeDim], aligned_cs);
      push_queue(in_q, csh);
      csh = in_q.DeQue<bfloat16_t>();
      AscendC::Cast(
          cf, csh, AscendC::RoundMode::CAST_NONE, cur_bs * kQkRopeDim);
      in_q.FreeTensor(csh);

      csh = in_q.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(csh, sin_gt[s0 * kQkRopeDim], aligned_cs);
      push_queue(in_q, csh);
      csh = in_q.DeQue<bfloat16_t>();
      AscendC::Cast(
          sf, csh, AscendC::RoundMode::CAST_NONE, cur_bs * kQkRopeDim);
      in_q.FreeTensor(csh);

      for (int32_t r = 0; r < cur_bs; ++r) {
        AscendC::Muls(
            sf[r * kQkRopeDim], sf[r * kQkRopeDim], -1.0f, kQkHalfRopeDim);
      }
    }

    const int32_t n_heads_tile = cur_bs * num_heads;
    const int32_t tile_elems = n_heads_tile * kQkHeadDim;
    const uint8_t rep_h = static_cast<uint8_t>(num_heads);
    const AscendC::UnaryRepeatParams tr_cast_p(
        1, 1, static_cast<uint8_t>(cur_bs * 8), 16, true);

    AscendC::LocalTensor<float> t0 = tmp_f[0];
    AscendC::LocalTensor<float> t1 = tmp_f[2048];
    AscendC::LocalTensor<float> t2 = tmp_f[4096];
    AscendC::LocalTensor<float> t3 = tmp_f[6144];

    for (int32_t is_k = 0; is_k < 2; ++is_k) {
      AscendC::GlobalTensor<bfloat16_t>& in_gt =
          (is_k == 0) ? q_in_gt : k_in_gt;
      AscendC::LocalTensor<bfloat16_t> xh = in_q.AllocTensor<bfloat16_t>();
      if (contiguous_rows) {
        AscendC::DataCopy(
            xh, in_gt[static_cast<int64_t>(s0) * row_elems], tile_elems);
      } else {
        for (int32_t r = 0; r < cur_bs; ++r) {
          AscendC::DataCopy(xh[r * row_elems],
                            in_gt[static_cast<int64_t>(s0 + r) * in_s_stride],
                            row_elems);
        }
      }
      push_queue(in_q, xh);

      xh = in_q.DeQue<bfloat16_t>();
      AscendC::LocalTensor<bfloat16_t> yh = out_q.AllocTensor<bfloat16_t>();
      AscendC::Cast(xf, xh, AscendC::RoundMode::CAST_NONE, tile_elems);
      in_q.FreeTensor(xh);

      for (int32_t r = 0; r < cur_bs; ++r) {
        const int32_t base = r * row_elems;
        const int32_t co = r * kQkRopeDim;
        AscendC::Mul(t0,
                     xf[base + 0],
                     cf[co + 0],
                     /*mask=*/kQkHalfRopeDim,
                     rep_h,
                     rope_mul_p);
        AscendC::Mul(t1,
                     xf[base + kQkHalfRopeDim],
                     sf[co + 0],
                     /*mask=*/kQkHalfRopeDim,
                     rep_h,
                     rope_mul_p);
        AscendC::Mul(t2,
                     xf[base + kQkHalfRopeDim],
                     cf[co + kQkHalfRopeDim],
                     /*mask=*/kQkHalfRopeDim,
                     rep_h,
                     rope_mul_p);
        AscendC::Mul(t3,
                     xf[base + 0],
                     sf[co + kQkHalfRopeDim],
                     /*mask=*/kQkHalfRopeDim,
                     rep_h,
                     rope_mul_p);
        AscendC::Add(
            xf[base + 0], t0, t1, /*mask=*/kQkHalfRopeDim, rep_h, rope_add_p);
        AscendC::Add(xf[base + kQkHalfRopeDim],
                     t2,
                     t3,
                     /*mask=*/kQkHalfRopeDim,
                     rep_h,
                     rope_add_p);
        AscendC::Cast(yh[r * kQkHeadDim + 0],
                      xf[base + 0],
                      AscendC::RoundMode::CAST_RINT,
                      /*mask=*/64,
                      rep_h,
                      tr_cast_p);
        AscendC::Cast(yh[r * kQkHeadDim + 64],
                      xf[base + 64],
                      AscendC::RoundMode::CAST_RINT,
                      /*mask=*/64,
                      rep_h,
                      tr_cast_p);
      }

      push_queue(out_q, yh);
      yh = out_q.DeQue<bfloat16_t>();
      AscendC::GlobalTensor<bfloat16_t>& out_gt =
          (is_k == 0) ? q_out_gt : k_out_gt;
      for (int32_t h = 0; h < num_heads; ++h) {
        const int64_t dst_off =
            (static_cast<int64_t>(h) * seq_len + s0) * kQkHeadDim;
        AscendC::DataCopy(
            out_gt[dst_off], yh[h * cur_bs * kQkHeadDim], cur_bs * kQkHeadDim);
      }
      out_q.FreeTensor(yh);
    }
  }
}

extern "C" bool launch_dit_indexed_ada_scale_shift(int32_t hidden_size,
                                                   uint8_t* x,
                                                   uint8_t* table,
                                                   uint8_t* idx,
                                                   uint8_t* y,
                                                   int32_t seq_len,
                                                   int32_t shift_term,
                                                   int32_t scale_term,
                                                   aclrtStream stream) {
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_ada_scale_shift_h3072<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, shift_term, scale_term, ffts_addr);
      return true;
    case 4096:
      dit_indexed_ada_scale_shift_h4096<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, shift_term, scale_term, ffts_addr);
      return true;
    case 5120:
      dit_indexed_ada_scale_shift_h5120<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, shift_term, scale_term, ffts_addr);
      return true;
    case 5376:
      dit_indexed_ada_scale_shift_h5376<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, shift_term, scale_term, ffts_addr);
      return true;
    default:
      return false;
  }
}

extern "C" bool launch_dit_indexed_gate_mul(int32_t hidden_size,
                                            uint8_t* x,
                                            uint8_t* table,
                                            uint8_t* idx,
                                            uint8_t* y,
                                            int32_t seq_len,
                                            int32_t gate_term,
                                            aclrtStream stream) {
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_gate_mul_h3072<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, gate_term, ffts_addr);
      return true;
    case 4096:
      dit_indexed_gate_mul_h4096<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, gate_term, ffts_addr);
      return true;
    case 5120:
      dit_indexed_gate_mul_h5120<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, gate_term, ffts_addr);
      return true;
    case 5376:
      dit_indexed_gate_mul_h5376<<<kVecCores, nullptr, stream>>>(
          x, table, idx, y, seq_len, gate_term, ffts_addr);
      return true;
    default:
      return false;
  }
}

extern "C" bool launch_dit_indexed_gated_add(int32_t hidden_size,
                                             uint8_t* h,
                                             uint8_t* ff,
                                             uint8_t* table,
                                             uint8_t* idx,
                                             uint8_t* out,
                                             int32_t seq_len,
                                             aclrtStream stream) {
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_gated_add_h3072<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 4096:
      dit_indexed_gated_add_h4096<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 5120:
      dit_indexed_gated_add_h5120<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 5376:
      dit_indexed_gated_add_h5376<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    default:
      return false;
  }
}

extern "C" void launch_dit_qk_bsnd_to_bnsd_rope_hd128_rd96(uint8_t* q_in,
                                                           uint8_t* k_in,
                                                           uint8_t* cos_p,
                                                           uint8_t* sin_p,
                                                           uint8_t* q_out,
                                                           uint8_t* k_out,
                                                           int32_t num_heads,
                                                           int32_t seq_len,
                                                           int32_t in_s_stride,
                                                           aclrtStream stream) {
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  dit_qk_bsnd_to_bnsd_rope_hd128_rd96<<<kVecCores, nullptr, stream>>>(
      q_in,
      k_in,
      cos_p,
      sin_p,
      q_out,
      k_out,
      num_heads,
      seq_len,
      in_s_stride,
      ffts_addr);
}
