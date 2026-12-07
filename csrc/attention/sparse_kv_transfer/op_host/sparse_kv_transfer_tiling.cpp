/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sparse_kv_transfer_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t TRANSFER_BLOCKS = 64U;

ge::graphStatus Fail(gert::TilingContext* context, const char* message) {
  OP_LOGE(context->GetNodeName(), "%s", message);
  return ge::GRAPH_FAILED;
}
}  // namespace

static ge::graphStatus SparseKvTransferTiling(gert::TilingContext* context) {
  const gert::StorageShape* missShape = context->GetInputShape(0);
  const gert::StorageShape* blockTableShape = context->GetInputShape(4);
  const gert::StorageShape* stableShape = context->GetInputShape(7);
  const auto* attrs = context->GetAttrs();
  if (missShape == nullptr || blockTableShape == nullptr || stableShape == nullptr || attrs == nullptr) {
    return Fail(context, "SparseKvTransfer requires shapes and attributes");
  }
  const gert::Shape& missOrigin = missShape->GetOriginShape();
  const gert::Shape& blockTableOrigin = blockTableShape->GetOriginShape();
  if (missOrigin.GetDimNum() != 1 || blockTableOrigin.GetDimNum() != 2) {
    return Fail(context, "SparseKvTransfer expects miss_count rank 1 and block_table rank 2");
  }

  const int64_t maxRows = missOrigin.GetDim(0);
  const int64_t maxRequests = blockTableOrigin.GetDim(0);
  const int64_t maxNumBlocks = blockTableOrigin.GetDim(1);
  const int64_t topk = *attrs->GetInt(0);
  const int64_t capacity = *attrs->GetInt(1);
  const int64_t blockSize = *attrs->GetInt(2);
  const int64_t hostNumBlocks = *attrs->GetInt(3);
  const int64_t tokenSizeBytesK = *attrs->GetInt(4);
  const int64_t tokenSizeBytesV = *attrs->GetInt(5);
  const int64_t copyMode = *attrs->GetInt(6);  // 0: all, 1: history, 2: tail, 3: sorted tail.
  const int64_t aivBlocks = *attrs->GetInt(7);
  if (maxRows <= 0 || maxRequests <= 0 || maxNumBlocks <= 0 || topk <= 0 || capacity <= 0 || blockSize <= 0 ||
      hostNumBlocks <= 0 || tokenSizeBytesK <= 0 || tokenSizeBytesV <= 0) {
    return Fail(context, "SparseKvTransfer received a non-positive shape or attribute");
  }
  if (tokenSizeBytesK > std::numeric_limits<int32_t>::max() || tokenSizeBytesV > std::numeric_limits<int32_t>::max()) {
    return Fail(context, "SparseKvTransfer token size exceeds int32 kernel limits");
  }

  if (copyMode < 0 || copyMode > 3 || aivBlocks <= 0 || aivBlocks > TRANSFER_BLOCKS) {
    return Fail(context, "SparseKvTransfer received an invalid copy mode or AIV limit");
  }

  int32_t queryWidth = 0;
  if (copyMode != 0) {
    // Partitioned transfer uses compact Joint Plan descriptor rows indexed by request.
    const auto& stable = stableShape->GetOriginShape();
    if (stable.GetDimNum() != 2 || stable.GetDim(0) != maxRows || maxRows != maxRequests ||
        stable.GetDim(1) < 1 || stable.GetDim(1) > 8) {
      return Fail(context, "Partitioned SparseKvTransfer requires stable prefixes shaped [requests, query_width]");
    }
    queryWidth = static_cast<int32_t>(stable.GetDim(1));
  }

  SparseKvTransferTilingData tiling;
  tiling.set_maxRows(maxRows);
  tiling.set_maxRequests(maxRequests);
  tiling.set_maxNumBlocks(maxNumBlocks);
  tiling.set_topk(topk);
  tiling.set_capacity(capacity);
  tiling.set_hostNumBlocks(hostNumBlocks);
  tiling.set_blockSize(static_cast<int32_t>(blockSize));
  tiling.set_tokenSizeBytesK(static_cast<int32_t>(tokenSizeBytesK));
  tiling.set_tokenSizeBytesV(static_cast<int32_t>(tokenSizeBytesV));
  tiling.set_queryWidth(queryWidth);

  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    return Fail(context, "SparseKvTransfer cannot query platform information");
  }
  const platform_ascendc::PlatformAscendC platform(platformInfo);
  const uint32_t blockDim = std::min<uint32_t>(static_cast<uint32_t>(aivBlocks), platform.GetCoreNumAiv());
  if (blockDim == 0) {
    return Fail(context, "SparseKvTransfer found zero AIV cores");
  }
  context->SetBlockDim(blockDim);
  context->SetTilingKey(static_cast<uint64_t>(copyMode));
  size_t* workspaceSize = context->GetWorkspaceSizes(1);
  workspaceSize[0] = platform.GetLibApiWorkSpaceSize();
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseSparseKvTransfer(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(SparseKvTransfer)
    .Tiling(SparseKvTransferTiling)
    .TilingParse<SparseKvTransferCompileInfo>(ParseSparseKvTransfer);
}  // namespace optiling
