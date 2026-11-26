/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef SPARSE_KV_JOINT_PLAN_DEVICE_H
#define SPARSE_KV_JOINT_PLAN_DEVICE_H
#include <climits>
#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_functions.h"
#include "sparse_kv_joint_plan_tiling.h"

namespace sparse_plan {
// Request buffers and unified-buffer layout.
using sparse_kv_joint_plan_config::kPlanThreads;
using sparse_kv_joint_plan_config::kBaselineBitmapTokens;
using sparse_kv_joint_plan_config::kGroupControlWords;
using sparse_kv_joint_plan_config::kLongContextLimit;
using sparse_kv_joint_plan_config::kResidentBitmapLimit;
using sparse_kv_joint_plan_config::kScanBankWords;
using sparse_kv_joint_plan_config::kScanStorageWords;
using sparse_kv_joint_plan_config::kTokensPerBitmapWord;
using sparse_kv_joint_plan_config::kWarpSize;
constexpr uint32_t kWarpsPerBlock = kPlanThreads / kWarpSize;
static_assert(kWarpsPerBlock <= kWarpSize && (kWarpsPerBlock & (kWarpsPerBlock - 1U)) == 0U);
static_assert(kWarpsPerBlock <= kScanBankWords);

struct PlanBuffers {
    __gm__ int64_t *reqIds, *lastReqIds;
    __gm__ int32_t *topkIndices, *stablePrefixLens, *visibleSeqLens, *tokenToReq;
    __gm__ int32_t *slotToToken, *lruSlots, *currentSlots, *missCount, *missTokens, *missSlots;
    __gm__ int32_t *rowModes, *residentRows, *residentBlockTable;
    uint32_t topk, capacity;
    int32_t maxToken, blockSize;
    int64_t maxRequests;
};
enum RowMode : int32_t {
    kSingleRow = 0,
    kSharedLeader = 1,
    kSharedFollower = 2,
};
__simt_callee__ __aicore__ inline uint32_t ResidentPageCount(const PlanBuffers &buffers)
{
    const uint32_t blockSize = static_cast<uint32_t>(buffers.blockSize);
    if ((blockSize & (blockSize - 1U)) != 0U) {
        return buffers.capacity / blockSize;
    }
    uint32_t shift = 0U;
    for (uint32_t remaining = blockSize; remaining > 1U; remaining >>= 1U) {
        ++shift;
    }
    return buffers.capacity >> shift;
}

template <typename P>
__simt_callee__ __aicore__ inline uint32_t LowerBoundToken(P p, uint32_t n, int32_t token)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1U);
        if (p[mid] < token) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}
// Word offsets in the UB control region shared by Scalar, SIMT, and SIMD.
enum GroupWord : uint32_t {
    kGroupStatus = 0,
    kUniqueCount = 1,
    kRecordsPerSource = 3,
    kMergeRecordCount = 4,
    kNeedsQueryPacking = 6,
    kRowSplit = 8,
    kPivotToken = 12,
    kActiveSourceCount = 28,
    kMergeOutputOffset = 30,
    kVictimScanEnd = 31,
    kEvictableSlots = 43,
    kHitSlots = 44,
    kMissingTokens = 45,
    kDescriptorTailCount = 46,
    kDescriptorCount = 47,
    kValidBegin = 48,
    kValidEnd = 56,
    kSourceRow = 64,
    kSourceLength = 72,
    kRowPacketOffset = 96,
};

constexpr int32_t kGroupRejected = 0;
constexpr int32_t kGroupReady = 1;
constexpr int32_t kGroupCommitted = 2;
constexpr uint32_t kInvalidUid = 65535U;
constexpr uint32_t kLruFlagsWordOffset = 12288U;
constexpr uint32_t kReclaimedSlotsWordOffset = 16384U;
constexpr uint32_t kSlotOwnerMask = UINT16_MAX;
constexpr uint32_t kOwnerRankShift = 16U;
constexpr uint32_t kPackedSlotIndexMask = 0x3fffU;
constexpr uint32_t kResidentHitFlag = 0x4000U;
constexpr uint32_t kResidentInvalidFlag = 0x8000U;
constexpr uint32_t kPartitionInvalidFlag = 0x4000U;
constexpr uint32_t kMissOwnerFlag = 0x40000000U;

constexpr int32_t kNeedsReclaim = -2;
constexpr uint32_t kDefaultBitmapWords = kBaselineBitmapTokens / kTokensPerBitmapWord;
constexpr uint32_t kResidentDirectoryBins = 1024U;
static_assert(2U * kDefaultBitmapWords + 4096U / 2U <= sparse_kv_joint_plan_config::kTwoWayMergeWorkspaceWords);
static_assert(2U * kDefaultBitmapWords + 8192U / 2U <= sparse_kv_joint_plan_config::kFourWayMergeWorkspaceWords);
static_assert(kResidentDirectoryBins + 1U <= 2U * kDefaultBitmapWords);
// For the largest cache, the partition ends where the two reclaim buffers begin.
// The reclaim buffers are disjoint from the slot lookup that remains live.
static_assert(8192U + 8192U / 2U <= kLruFlagsWordOffset);
static_assert(kLruFlagsWordOffset + 8192U / 2U <= kReclaimedSlotsWordOffset);
static_assert(kReclaimedSlotsWordOffset + 8192U / 2U <= 2U * kDefaultBitmapWords);

} // namespace sparse_plan
#endif
