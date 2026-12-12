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
constexpr int32_t kIdxChunk = 512;
constexpr int32_t kModTerms = 6;

constexpr int32_t kQkHeadDim = 128;
constexpr int32_t kQkRopeDim = 96;
constexpr int32_t kQkHalfRopeDim = 48;
constexpr int32_t kQkMaxShardHeads = 28;
constexpr int32_t kQkBatchS = 4;
constexpr float kInvQkHeadDim = 1.0f / 128.0f;

template <int32_t kHidden>
__aicore__ inline void reduce_sum_row_pipev(
    const AscendC::LocalTensor<float>& sum_f,
    const AscendC::LocalTensor<float>& sq,
    const AscendC::LocalTensor<float>& work_f) {
  constexpr int32_t kBlocks64 = kHidden / 64;
  AscendC::WholeReduceSum<float>(work_f, sq, /*mask=*/64, kBlocks64, 1, 1, 8);
  if constexpr (kBlocks64 > 64) {
    AscendC::WholeReduceSum<float>(
        sum_f[0], work_f[0], /*mask=*/64, 1, 1, 1, 8);
    AscendC::WholeReduceSum<float>(
        sum_f[8], work_f[64], /*mask=*/kBlocks64 - 64, 1, 1, 1, 8);
    AscendC::Add(sum_f[0], sum_f[0], sum_f[8], 8);
  } else {
    AscendC::WholeReduceSum<float>(
        sum_f[0], work_f[0], /*mask=*/kBlocks64, 1, 1, 1, 8);
  }
}

template <int32_t kHidden>
__aicore__ inline void dit_indexed_ada_rmsnorm_impl(GM_ADDR x_gm,
                                                    GM_ADDR w_gm,
                                                    GM_ADDR table_gm,
                                                    GM_ADDR idx_gm,
                                                    GM_ADDR y_gm,
                                                    int32_t seq_len,
                                                    float eps) {
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t rows_per_core =
      (((seq_len + kVecCores - 1) / kVecCores) + 7) & ~7;
  const int32_t r0 = tid * rows_per_core;
  if (r0 >= seq_len) {
    return;
  }
  const int32_t nrows =
      (r0 + rows_per_core <= seq_len) ? rows_per_core : (seq_len - r0);
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> x_gt;
  AscendC::GlobalTensor<bfloat16_t> w_gt;
  AscendC::GlobalTensor<bfloat16_t> tbl_gt;
  AscendC::GlobalTensor<bfloat16_t> y_gt;
  x_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
  w_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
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
  pipe.InitBuffer(calc_buf, 131072);

  AscendC::LocalTensor<float> wf = calc_buf.GetWithOffset<float>(kHidden, 0);
  AscendC::LocalTensor<float> sh_f =
      calc_buf.GetWithOffset<float>(kHidden, 1 * kHidden * 4);
  AscendC::LocalTensor<float> sc_f =
      calc_buf.GetWithOffset<float>(kHidden, 2 * kHidden * 4);
  AscendC::LocalTensor<float> xf =
      calc_buf.GetWithOffset<float>(kHidden, 3 * kHidden * 4);
  AscendC::LocalTensor<float> sq =
      calc_buf.GetWithOffset<float>(kHidden, 4 * kHidden * 4);
  AscendC::LocalTensor<bfloat16_t> mod_h =
      calc_buf.GetWithOffset<bfloat16_t>(kHidden, 5 * kHidden * 4);
  constexpr int32_t kScratchOff = 5 * kHidden * 4 + kHidden * 2;
  AscendC::LocalTensor<float> sum_f =
      calc_buf.GetWithOffset<float>(128, kScratchOff);
  AscendC::LocalTensor<float> work_f =
      calc_buf.GetWithOffset<float>(256, kScratchOff + 512);

  {
    AscendC::LocalTensor<bfloat16_t> wh = in_q.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(wh, w_gt, kHidden);
    push_queue(in_q, wh);
    wh = in_q.DeQue<bfloat16_t>();
    AscendC::Cast(wf, wh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_q.FreeTensor(wh);
  }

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
      AscendC::DataCopy(mod_h, tbl_gt[base + 0 * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(sh_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + 1 * kHidden], kHidden);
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

    AscendC::Mul(sq, xf, xf, kHidden);
    reduce_sum_row_pipev<kHidden>(sum_f, sq, work_f);
    AscendC::Muls(sum_f, sum_f, kInvHidden, 8);
    AscendC::Adds(sum_f, sum_f, eps, 8);
    AscendC::Rsqrt(sum_f[16], sum_f, 8);
    AscendC::Mul(sum_f[24], sum_f[16], sum_f[16], 8);
    AscendC::Mul(sum_f[24], sum_f[24], sum_f, 8);
    AscendC::Muls(sum_f[24], sum_f[24], -0.5f, 8);
    AscendC::Adds(sum_f[24], sum_f[24], 1.5f, 8);
    AscendC::Mul(sum_f[16], sum_f[16], sum_f[24], 8);
    AscendC::Mul(sum_f[24], sum_f[16], sum_f[16], 8);
    AscendC::Mul(sum_f[24], sum_f[24], sum_f, 8);
    AscendC::Muls(sum_f[24], sum_f[24], -0.5f, 8);
    AscendC::Adds(sum_f[24], sum_f[24], 1.5f, 8);
    AscendC::Mul(sum_f, sum_f[16], sum_f[24], 8);
    AscendC::Brcb(sum_f[64], sum_f, 1, AscendC::BrcbRepeatParams(1, 8));
    AscendC::Mul(xf,
                 xf,
                 sum_f[64],
                 /*mask=*/64,
                 static_cast<uint8_t>(kHidden / 64),
                 AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
    AscendC::Mul(xf, xf, wf, kHidden);
    AscendC::Cast(mod_h, xf, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(xf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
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
__aicore__ inline void dit_indexed_gated_add_ada_rmsnorm_impl(GM_ADDR x_gm,
                                                              GM_ADDR a_gm,
                                                              GM_ADDR w_gm,
                                                              GM_ADDR table_gm,
                                                              GM_ADDR idx_gm,
                                                              GM_ADDR norm_gm,
                                                              GM_ADDR h_gm,
                                                              int32_t seq_len,
                                                              float eps) {
  const int32_t tid = AscendC::GetBlockIdx();
  const int32_t rows_per_core =
      (((seq_len + kVecCores - 1) / kVecCores) + 7) & ~7;
  const int32_t r0 = tid * rows_per_core;
  if (r0 >= seq_len) {
    return;
  }
  const int32_t nrows =
      (r0 + rows_per_core <= seq_len) ? rows_per_core : (seq_len - r0);
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

  AscendC::TPipe pipe;
  AscendC::GlobalTensor<bfloat16_t> x_gt;
  AscendC::GlobalTensor<bfloat16_t> a_gt;
  AscendC::GlobalTensor<bfloat16_t> w_gt;
  AscendC::GlobalTensor<bfloat16_t> tbl_gt;
  AscendC::GlobalTensor<bfloat16_t> norm_gt;
  AscendC::GlobalTensor<bfloat16_t> h_gt;
  x_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
  a_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
  w_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
  tbl_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(table_gm));
  norm_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_gm));
  h_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_gm));

  const bool has_indices = (idx_gm != nullptr);
  AscendC::GlobalTensor<int32_t> idx_gt;
  if (has_indices) {
    idx_gt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_gm));
    AscendC::DataCacheCleanAndInvalid<int32_t,
                                      AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(idx_gt);
  }

  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_qx;
  AscendC::TQue<AscendC::TPosition::VECIN, 1> in_qa;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_qn;
  AscendC::TQue<AscendC::TPosition::VECOUT, 1> out_qh;
  AscendC::TBuf<AscendC::TPosition::VECCALC> calc_buf;
  pipe.InitBuffer(in_qx, 2, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(in_qa, 1, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(out_qn, 1, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(out_qh, 1, kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(calc_buf, 141312);

  AscendC::LocalTensor<float> wf = calc_buf.GetWithOffset<float>(kHidden, 0);
  AscendC::LocalTensor<float> gf =
      calc_buf.GetWithOffset<float>(kHidden, 1 * kHidden * 4);
  AscendC::LocalTensor<float> sh_f =
      calc_buf.GetWithOffset<float>(kHidden, 2 * kHidden * 4);
  AscendC::LocalTensor<float> sc_f =
      calc_buf.GetWithOffset<float>(kHidden, 3 * kHidden * 4);
  AscendC::LocalTensor<float> xf =
      calc_buf.GetWithOffset<float>(kHidden, 4 * kHidden * 4);
  AscendC::LocalTensor<float> af =
      calc_buf.GetWithOffset<float>(kHidden, 5 * kHidden * 4);
  AscendC::LocalTensor<bfloat16_t> mod_h =
      calc_buf.GetWithOffset<bfloat16_t>(kHidden, 6 * kHidden * 4);
  constexpr int32_t kScratchOff = 6 * kHidden * 4 + kHidden * 2;
  AscendC::LocalTensor<float> sum_f =
      calc_buf.GetWithOffset<float>(128, kScratchOff);
  AscendC::LocalTensor<float> work_f =
      calc_buf.GetWithOffset<float>(256, kScratchOff + 512);

  {
    AscendC::LocalTensor<bfloat16_t> wh = in_qx.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(wh, w_gt, kHidden);
    push_queue(in_qx, wh);
    wh = in_qx.DeQue<bfloat16_t>();
    AscendC::Cast(wf, wh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_qx.FreeTensor(wh);
  }

  int32_t cached_m = -1;
  {
    AscendC::LocalTensor<bfloat16_t> xh = in_qx.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(xh, x_gt[static_cast<int64_t>(r0) * kHidden], kHidden);
    push_queue(in_qx, xh);
  }

  for (int32_t i = 0; i < nrows; ++i) {
    AscendC::LocalTensor<bfloat16_t> ah = in_qa.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(
        ah, a_gt[static_cast<int64_t>(r0 + i) * kHidden], kHidden);
    push_queue(in_qa, ah);
    if (i + 1 < nrows) {
      AscendC::LocalTensor<bfloat16_t> xh_next =
          in_qx.AllocTensor<bfloat16_t>();
      AscendC::DataCopy(
          xh_next, x_gt[static_cast<int64_t>(r0 + i + 1) * kHidden], kHidden);
      push_queue(in_qx, xh_next);
    }

    const int32_t m = has_indices ? idx_gt.GetValue(r0 + i) : 0;
    if (m != cached_m) {
      cached_m = m;
      const int32_t base = m * kModTerms * kHidden;
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + 2 * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(gf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + 3 * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(sh_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopy(mod_h, tbl_gt[base + 4 * kHidden], kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(sc_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::Adds(sc_f, sc_f, 1.0f, kHidden);
      AscendC::Cast(mod_h, sc_f, AscendC::RoundMode::CAST_RINT, kHidden);
      AscendC::Cast(sc_f, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
      AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::LocalTensor<bfloat16_t> xh = in_qx.DeQue<bfloat16_t>();
    ah = in_qa.DeQue<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> hh = out_qh.AllocTensor<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> nh = out_qn.AllocTensor<bfloat16_t>();

    AscendC::Cast(xf, xh, AscendC::RoundMode::CAST_NONE, kHidden);
    in_qx.FreeTensor(xh);
    AscendC::Cast(af, ah, AscendC::RoundMode::CAST_NONE, kHidden);
    in_qa.FreeTensor(ah);

    AscendC::Mul(af, af, gf, kHidden);
    AscendC::Cast(mod_h, af, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(af, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Add(xf, xf, af, kHidden);
    AscendC::Cast(hh, xf, AscendC::RoundMode::CAST_RINT, kHidden);

    push_queue(out_qh, hh);
    hh = out_qh.DeQue<bfloat16_t>();
    AscendC::DataCopy(
        h_gt[static_cast<int64_t>(r0 + i) * kHidden], hh, kHidden);
    out_qh.FreeTensor(hh);

    AscendC::Mul(af, xf, xf, kHidden);
    reduce_sum_row_pipev<kHidden>(sum_f, af, work_f);
    AscendC::Muls(sum_f, sum_f, kInvHidden, 8);
    AscendC::Adds(sum_f, sum_f, eps, 8);
    AscendC::Rsqrt(sum_f[16], sum_f, 8);
    AscendC::Mul(sum_f[24], sum_f[16], sum_f[16], 8);
    AscendC::Mul(sum_f[24], sum_f[24], sum_f, 8);
    AscendC::Muls(sum_f[24], sum_f[24], -0.5f, 8);
    AscendC::Adds(sum_f[24], sum_f[24], 1.5f, 8);
    AscendC::Mul(sum_f[16], sum_f[16], sum_f[24], 8);
    AscendC::Mul(sum_f[24], sum_f[16], sum_f[16], 8);
    AscendC::Mul(sum_f[24], sum_f[24], sum_f, 8);
    AscendC::Muls(sum_f[24], sum_f[24], -0.5f, 8);
    AscendC::Adds(sum_f[24], sum_f[24], 1.5f, 8);
    AscendC::Mul(sum_f, sum_f[16], sum_f[24], 8);
    AscendC::Brcb(sum_f[64], sum_f, 1, AscendC::BrcbRepeatParams(1, 8));
    AscendC::Mul(xf,
                 xf,
                 sum_f[64],
                 /*mask=*/64,
                 static_cast<uint8_t>(kHidden / 64),
                 AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
    AscendC::Cast(mod_h, xf, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(xf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Mul(xf, xf, wf, kHidden);
    AscendC::Cast(mod_h, xf, AscendC::RoundMode::CAST_RINT, kHidden);
    AscendC::Cast(xf, mod_h, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::Mul(xf, xf, sc_f, kHidden);
    AscendC::Add(xf, xf, sh_f, kHidden);
    AscendC::Cast(nh, xf, AscendC::RoundMode::CAST_RINT, kHidden);

    push_queue(out_qn, nh);
    nh = out_qn.DeQue<bfloat16_t>();
    AscendC::DataCopy(
        norm_gt[static_cast<int64_t>(r0 + i) * kHidden], nh, kHidden);
    out_qn.FreeTensor(nh);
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

}  // namespace

#define DEFINE_DIT_ADALN_KERNELS(HIDDEN)                                       \
  extern "C" __global__ __aicore__ void dit_indexed_ada_rmsnorm_k##HIDDEN(     \
      GM_ADDR x_gm,                                                            \
      GM_ADDR w_gm,                                                            \
      GM_ADDR table_gm,                                                        \
      GM_ADDR idx_gm,                                                          \
      GM_ADDR y_gm,                                                            \
      int32_t seq_len,                                                         \
      float eps,                                                               \
      uint64_t ffts_addr) {                                                    \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    (void)ffts_addr;                                                           \
    if ASCEND_IS_AIC {                                                         \
      return;                                                                  \
    }                                                                          \
    dit_indexed_ada_rmsnorm_impl<HIDDEN>(                                      \
        x_gm, w_gm, table_gm, idx_gm, y_gm, seq_len, eps);                     \
  }                                                                            \
  extern "C" __global__ __aicore__ void                                        \
      dit_indexed_gated_add_ada_rmsnorm_k##HIDDEN(GM_ADDR x_gm,                \
                                                  GM_ADDR a_gm,                \
                                                  GM_ADDR w_gm,                \
                                                  GM_ADDR table_gm,            \
                                                  GM_ADDR idx_gm,              \
                                                  GM_ADDR norm_gm,             \
                                                  GM_ADDR h_gm,                \
                                                  int32_t seq_len,             \
                                                  float eps,                   \
                                                  uint64_t ffts_addr) {        \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                            \
    (void)ffts_addr;                                                           \
    if ASCEND_IS_AIC {                                                         \
      return;                                                                  \
    }                                                                          \
    dit_indexed_gated_add_ada_rmsnorm_impl<HIDDEN>(                            \
        x_gm, a_gm, w_gm, table_gm, idx_gm, norm_gm, h_gm, seq_len, eps);      \
  }                                                                            \
  extern "C" __global__ __aicore__ void dit_indexed_gated_add_k##HIDDEN(       \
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
  }                                                                            \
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
  }

DEFINE_DIT_ADALN_KERNELS(3072)
DEFINE_DIT_ADALN_KERNELS(4096)
DEFINE_DIT_ADALN_KERNELS(5120)
DEFINE_DIT_ADALN_KERNELS(5376)

#undef DEFINE_DIT_ADALN_KERNELS

extern "C" __global__ __aicore__ void
dit_qk_bsnd_to_bnsd_rmsnorm_rope_hd128_rd96(GM_ADDR q_in_gm,
                                            GM_ADDR k_in_gm,
                                            GM_ADDR wq_gm,
                                            GM_ADDR wk_gm,
                                            GM_ADDR cos_gm,
                                            GM_ADDR sin_gm,
                                            GM_ADDR q_out_gm,
                                            GM_ADDR k_out_gm,
                                            int32_t num_heads,
                                            int32_t seq_len,
                                            int32_t in_s_stride,
                                            float eps,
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
  AscendC::GlobalTensor<bfloat16_t> wq_gt;
  AscendC::GlobalTensor<bfloat16_t> wk_gt;
  AscendC::GlobalTensor<bfloat16_t> cos_gt;
  AscendC::GlobalTensor<bfloat16_t> sin_gt;
  AscendC::GlobalTensor<bfloat16_t> q_out_gt;
  AscendC::GlobalTensor<bfloat16_t> k_out_gt;
  q_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_in_gm));
  k_in_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_in_gm));
  wq_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wq_gm));
  wk_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wk_gm));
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
  pipe.InitBuffer(calc_buf, 131072);

  constexpr int32_t kTileCap = kQkBatchS * kQkMaxShardHeads * kQkHeadDim;
  AscendC::LocalTensor<float> xf = calc_buf.GetWithOffset<float>(kTileCap, 0);
  AscendC::LocalTensor<float> sq =
      calc_buf.GetWithOffset<float>(kTileCap, kTileCap * 4);
  AscendC::LocalTensor<bfloat16_t> tmp_bf16 =
      calc_buf.GetWithOffset<bfloat16_t>(kTileCap, kTileCap * 4);
  constexpr int32_t kMetaOff = 2 * kTileCap * 4;
  AscendC::LocalTensor<float> wqf =
      calc_buf.GetWithOffset<float>(kQkHeadDim, kMetaOff);
  AscendC::LocalTensor<float> wkf =
      calc_buf.GetWithOffset<float>(kQkHeadDim, kMetaOff + 512);
  AscendC::LocalTensor<float> cf =
      calc_buf.GetWithOffset<float>(kQkBatchS * kQkRopeDim, kMetaOff + 1024);
  AscendC::LocalTensor<float> sf =
      calc_buf.GetWithOffset<float>(kQkBatchS * kQkRopeDim, kMetaOff + 2560);
  AscendC::LocalTensor<float> rms_v =
      calc_buf.GetWithOffset<float>(128, kMetaOff + 4096);
  AscendC::LocalTensor<float> brc_v =
      calc_buf.GetWithOffset<float>(128 * 8, kMetaOff + 4608);

  {
    AscendC::LocalTensor<bfloat16_t> wh = in_q.AllocTensor<bfloat16_t>();
    AscendC::DataCopy(wh, wq_gt, kQkHeadDim);
    AscendC::DataCopy(wh[kQkHeadDim], wk_gt, kQkHeadDim);
    push_queue(in_q, wh);
    wh = in_q.DeQue<bfloat16_t>();
    AscendC::Cast(wqf, wh, AscendC::RoundMode::CAST_NONE, kQkHeadDim);
    AscendC::Cast(
        wkf, wh[kQkHeadDim], AscendC::RoundMode::CAST_NONE, kQkHeadDim);
    in_q.FreeTensor(wh);
  }

  const int32_t row_elems = num_heads * kQkHeadDim;
  const bool contiguous_rows = (in_s_stride == row_elems);
  const AscendC::BinaryRepeatParams fold_p(1, 1, 1, 8, 16, 16);
  const AscendC::BinaryRepeatParams norm_p(1, 1, 0, 16, 16, 1);
  const AscendC::BinaryRepeatParams w_p(1, 1, 1, 16, 16, 0);
  const AscendC::BinaryRepeatParams rope_mul_p(1, 1, 1, 8, 16, 0);
  const AscendC::BinaryRepeatParams rope_add_p(1, 1, 1, 16, 8, 8);
  const AscendC::BrcbRepeatParams brcb_p(1, 8);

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
    const uint8_t rep_all = static_cast<uint8_t>(n_heads_tile);
    const uint8_t rep_h = static_cast<uint8_t>(num_heads);
    const uint8_t brc_reps = static_cast<uint8_t>((n_heads_tile + 7) / 8);
    const AscendC::UnaryRepeatParams tr_cast_p(
        1, 1, static_cast<uint8_t>(cur_bs * 8), 16, true);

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
      AscendC::Mul(sq, xf, xf, tile_elems);
      AscendC::Add(sq[0], sq[0], sq[64], /*mask=*/64, rep_all, fold_p);
      AscendC::WholeReduceSum<float>(
          rms_v, sq, /*mask=*/64, n_heads_tile, 1, 1, 8);
      AscendC::Muls(rms_v, rms_v, kInvQkHeadDim, n_heads_tile);
      AscendC::Adds(rms_v, rms_v, eps, n_heads_tile);
      AscendC::Rsqrt(sq[0], rms_v, n_heads_tile);
      AscendC::Mul(sq[128], sq[0], sq[0], n_heads_tile);
      AscendC::Mul(sq[128], sq[128], rms_v, n_heads_tile);
      AscendC::Muls(sq[128], sq[128], -0.5f, n_heads_tile);
      AscendC::Adds(sq[128], sq[128], 1.5f, n_heads_tile);
      AscendC::Mul(sq[0], sq[0], sq[128], n_heads_tile);
      AscendC::Mul(sq[128], sq[0], sq[0], n_heads_tile);
      AscendC::Mul(sq[128], sq[128], rms_v, n_heads_tile);
      AscendC::Muls(sq[128], sq[128], -0.5f, n_heads_tile);
      AscendC::Adds(sq[128], sq[128], 1.5f, n_heads_tile);
      AscendC::Mul(rms_v, sq[0], sq[128], n_heads_tile);
      AscendC::Brcb(brc_v, rms_v, brc_reps, brcb_p);

      AscendC::Mul(xf[0], xf[0], brc_v, /*mask=*/64, rep_all, norm_p);
      AscendC::Mul(xf[64], xf[64], brc_v, /*mask=*/64, rep_all, norm_p);
      if (is_k == 0) {
        AscendC::Mul(xf[0], xf[0], wqf[0], /*mask=*/64, rep_all, w_p);
        AscendC::Mul(xf[64], xf[64], wqf[64], /*mask=*/64, rep_all, w_p);
      } else {
        AscendC::Mul(xf[0], xf[0], wkf[0], /*mask=*/64, rep_all, w_p);
        AscendC::Mul(xf[64], xf[64], wkf[64], /*mask=*/64, rep_all, w_p);
      }

      AscendC::Cast(tmp_bf16, xf, AscendC::RoundMode::CAST_RINT, tile_elems);
      AscendC::Cast(xf, tmp_bf16, AscendC::RoundMode::CAST_NONE, tile_elems);

      AscendC::LocalTensor<float> t0 = sq[0];
      AscendC::LocalTensor<float> t1 = sq[2048];
      AscendC::LocalTensor<float> t2 = sq[4096];
      AscendC::LocalTensor<float> t3 = sq[6144];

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
      const int32_t burst_elems = cur_bs * kQkHeadDim;
      for (int32_t h = 0; h < num_heads; ++h) {
        const int64_t gm_off =
            (static_cast<int64_t>(h) * seq_len + s0) * kQkHeadDim;
        AscendC::DataCopy(out_gt[gm_off], yh[h * burst_elems], burst_elems);
      }
      out_q.FreeTensor(yh);
    }
  }
}

extern "C" bool launch_dit_indexed_ada_rmsnorm(int32_t hidden_size,
                                               uint8_t* x,
                                               uint8_t* w,
                                               uint8_t* table,
                                               uint8_t* idx,
                                               uint8_t* y,
                                               int32_t seq_len,
                                               float eps,
                                               aclrtStream stream) {
  uint32_t ffts_len = 0;
  uint64_t ffts_addr = 0;
  rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_ada_rmsnorm_k3072<<<kVecCores, nullptr, stream>>>(
          x, w, table, idx, y, seq_len, eps, ffts_addr);
      return true;
    case 4096:
      dit_indexed_ada_rmsnorm_k4096<<<kVecCores, nullptr, stream>>>(
          x, w, table, idx, y, seq_len, eps, ffts_addr);
      return true;
    case 5120:
      dit_indexed_ada_rmsnorm_k5120<<<kVecCores, nullptr, stream>>>(
          x, w, table, idx, y, seq_len, eps, ffts_addr);
      return true;
    case 5376:
      dit_indexed_ada_rmsnorm_k5376<<<kVecCores, nullptr, stream>>>(
          x, w, table, idx, y, seq_len, eps, ffts_addr);
      return true;
    default:
      return false;
  }
}

extern "C" bool launch_dit_indexed_gated_add_ada_rmsnorm(int32_t hidden_size,
                                                         uint8_t* x,
                                                         uint8_t* a,
                                                         uint8_t* w,
                                                         uint8_t* table,
                                                         uint8_t* idx,
                                                         uint8_t* norm_out,
                                                         uint8_t* h_out,
                                                         int32_t seq_len,
                                                         float eps,
                                                         aclrtStream stream) {
  uint32_t ffts_len = 0;
  uint64_t ffts_addr = 0;
  rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_gated_add_ada_rmsnorm_k3072<<<kVecCores, nullptr, stream>>>(
          x, a, w, table, idx, norm_out, h_out, seq_len, eps, ffts_addr);
      return true;
    case 4096:
      dit_indexed_gated_add_ada_rmsnorm_k4096<<<kVecCores, nullptr, stream>>>(
          x, a, w, table, idx, norm_out, h_out, seq_len, eps, ffts_addr);
      return true;
    case 5120:
      dit_indexed_gated_add_ada_rmsnorm_k5120<<<kVecCores, nullptr, stream>>>(
          x, a, w, table, idx, norm_out, h_out, seq_len, eps, ffts_addr);
      return true;
    case 5376:
      dit_indexed_gated_add_ada_rmsnorm_k5376<<<kVecCores, nullptr, stream>>>(
          x, a, w, table, idx, norm_out, h_out, seq_len, eps, ffts_addr);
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
  uint32_t ffts_len = 0;
  uint64_t ffts_addr = 0;
  rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  switch (hidden_size) {
    case 3072:
      dit_indexed_gated_add_k3072<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 4096:
      dit_indexed_gated_add_k4096<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 5120:
      dit_indexed_gated_add_k5120<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    case 5376:
      dit_indexed_gated_add_k5376<<<kVecCores, nullptr, stream>>>(
          h, ff, table, idx, out, seq_len, ffts_addr);
      return true;
    default:
      return false;
  }
}

extern "C" void launch_dit_qk_bsnd_to_bnsd_rmsnorm_rope_hd128_rd96(
    uint8_t* q_in,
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
    aclrtStream stream) {
  uint32_t ffts_len = 0;
  uint64_t ffts_addr = 0;
  rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
  dit_qk_bsnd_to_bnsd_rmsnorm_rope_hd128_rd96<<<kVecCores, nullptr, stream>>>(
      q_in,
      k_in,
      wq,
      wk,
      cos_p,
      sin_p,
      q_out,
      k_out,
      num_heads,
      seq_len,
      in_s_stride,
      eps,
      ffts_addr);
}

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
