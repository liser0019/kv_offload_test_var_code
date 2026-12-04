/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef VLLM_ASCEND_SPARSE_KV_LRU_TORCH_ADPT_H
#define VLLM_ASCEND_SPARSE_KV_LRU_TORCH_ADPT_H

#include <dlfcn.h>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {
namespace {
inline bool HasCurrentSparseKvPlanApi() {
  Dl_info launch{};
  Dl_info workspace{};
  Dl_info rowwise{};
  // The old vendor package exports the same Plan name with a different signature.
  // The replacement and the renamed compatibility op must come from one package.
  return dladdr(GetOpApiFuncAddr("aclnnSparseKvPlan"), &launch) != 0 &&
         dladdr(GetOpApiFuncAddr("aclnnSparseKvPlanGetWorkspaceSize"), &workspace) != 0 &&
         dladdr(GetOpApiFuncAddr("aclnnSparseKvPlanRowwiseGetWorkspaceSize"), &rowwise) != 0 &&
         launch.dli_fbase == workspace.dli_fbase && launch.dli_fbase == rowwise.dli_fbase;
}

inline void RunSparseKvTransfer(const at::Tensor& missCount, const at::Tensor& missTokens, const at::Tensor& missSlots,
                                const at::Tensor& tokenToReq, const at::Tensor& blockTable,
                                const at::Tensor& hostCacheBases, const at::Tensor& activeRows,
                                const at::Tensor& stablePrefixLens,
                                const at::Tensor& residentK, const at::Tensor& residentV, int64_t topk,
                                int64_t capacity, int64_t blockSize, int64_t hostNumBlocks, int64_t tokenSizeBytesK,
                                int64_t tokenSizeBytesV, int64_t copyMode, int64_t aivBlocks) {
  EXEC_NPU_CMD(aclnnSparseKvTransfer, missCount, missTokens, missSlots, tokenToReq, blockTable, hostCacheBases,
               activeRows, stablePrefixLens, residentK, residentV, topk, capacity, blockSize, hostNumBlocks,
               tokenSizeBytesK, tokenSizeBytesV, copyMode, aivBlocks);
}
}  // namespace

inline void npu_sparse_kv_plan(const at::Tensor& reqIds, const at::Tensor& indices,
                               const at::Tensor& stable, const at::Tensor& visible,
                               const at::Tensor& requests, const at::Tensor& activeRows,
                               at::Tensor lastIds, at::Tensor cache, at::Tensor lru, at::Tensor slots,
                               at::Tensor counts, at::Tensor tokens, at::Tensor destinations,
                               at::Tensor workspace, at::Tensor modes, at::Tensor owners, at::Tensor pages,
                               int64_t capacity, int64_t maxToken, int64_t blockSize) {
  static const bool hasCurrentApi = HasCurrentSparseKvPlanApi();
  TORCH_CHECK(hasCurrentApi, "SparseKvPlan requires matching A5 custom operators and vLLM Ascend extension. "
                             "Rebuild and install them together.");
  EXEC_NPU_CMD(aclnnSparseKvPlan, reqIds, indices, stable, visible, requests, activeRows,
               capacity, maxToken, blockSize, lastIds, cache, lru, slots, counts, tokens,
               destinations, workspace, modes, owners, pages);
}

inline void npu_sparse_kv_plan_transfer(const at::Tensor& reqIds, const at::Tensor& topkIndices,
                                        const at::Tensor& stablePrefixLens, const at::Tensor& visibleSeqLens,
                                        const at::Tensor& tokenToReq, const at::Tensor& blockTable,
                                        const at::Tensor& activeRows, const at::Tensor& lastReqIds,
                                        const at::Tensor& slotToToken, const at::Tensor& lruSlots,
                                        const at::Tensor& currentSlots, const at::Tensor& missCount,
                                        const at::Tensor& missTokens, const at::Tensor& missSlots,
                                        const at::Tensor& compactWorkspace, const at::Tensor& hostCacheBases,
                                        const at::Tensor& residentK, const at::Tensor& residentV, int64_t topk,
                                        int64_t capacity, int64_t maxToken, int64_t blockSize, int64_t hostNumBlocks,
                                        int64_t tokenSizeBytesK, int64_t tokenSizeBytesV) {
  EXEC_NPU_CMD(aclnnSparseKvPlanRowwise, reqIds, topkIndices, stablePrefixLens, visibleSeqLens, tokenToReq, blockTable,
               activeRows, lastReqIds, slotToToken, lruSlots, currentSlots, missCount, missTokens, missSlots,
               compactWorkspace, topk, capacity, maxToken, blockSize, hostNumBlocks);
  // The full-copy tiling does not read the stable prefix input.
  RunSparseKvTransfer(missCount, missTokens, missSlots, tokenToReq, blockTable, hostCacheBases, activeRows, activeRows,
                      residentK, residentV, topk, capacity, blockSize, hostNumBlocks, tokenSizeBytesK, tokenSizeBytesV,
                      0, 64);
}

inline void npu_sparse_kv_transfer(const at::Tensor& missCount, const at::Tensor& missTokens,
                                   const at::Tensor& missSlots, const at::Tensor& tokenToReq,
                                   const at::Tensor& blockTable, const at::Tensor& hostCacheBases,
                                   const at::Tensor& activeRows, const at::Tensor& residentK,
                                   const at::Tensor& residentV, int64_t topk, int64_t capacity, int64_t blockSize,
                                   int64_t hostNumBlocks, int64_t tokenSizeBytesK, int64_t tokenSizeBytesV) {
  RunSparseKvTransfer(missCount, missTokens, missSlots, tokenToReq, blockTable, hostCacheBases, activeRows, activeRows,
                      residentK, residentV, topk, capacity, blockSize, hostNumBlocks, tokenSizeBytesK, tokenSizeBytesV,
                      0, 64);
}

inline void npu_sparse_kv_transfer_subset(
    const at::Tensor& missCount, const at::Tensor& missTokens, const at::Tensor& missSlots,
    const at::Tensor& tokenToReq, const at::Tensor& blockTable, const at::Tensor& hostCacheBases,
    const at::Tensor& activeRows, const at::Tensor& stablePrefixLens, const at::Tensor& residentK,
    const at::Tensor& residentV, int64_t topk, int64_t capacity, int64_t blockSize, int64_t hostNumBlocks,
    int64_t tokenSizeBytesK, int64_t tokenSizeBytesV, int64_t copyMode, int64_t aivBlocks) {
  RunSparseKvTransfer(missCount, missTokens, missSlots, tokenToReq, blockTable, hostCacheBases, activeRows,
                      stablePrefixLens, residentK, residentV, topk, capacity, blockSize, hostNumBlocks,
                      tokenSizeBytesK, tokenSizeBytesV, copyMode, aivBlocks);
}
}  // namespace vllm_ascend

#endif
