/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef QUANT_LIGHTNING_INDEXER_SPLIT_S2_H
#define QUANT_LIGHTNING_INDEXER_SPLIT_S2_H

#include <cstdint>

namespace QLIKernel {
constexpr uint32_t S2_SHARDS = 2;
constexpr uint32_t SPLIT_S2_MIN_LENGTH = 32768;
constexpr uint32_t SPLIT_S2_TOPK = 2048;
constexpr uint32_t SPLIT_S2_TILE = 128;
constexpr uint32_t SPLIT_S2_ROWS = 2;

struct SplitS2Task {
    bool enabled = false;
    uint32_t batch = 0;
    uint32_t group = 0;
    uint32_t firstTile = 0;
    uint32_t lastTile = 0;
    uint32_t shard = S2_SHARDS; // An unsplit task writes the final output itself.
    uint32_t firstQueryRow = 0;
    uint32_t queryRows = 0;
};

// Assign one task per core. Every core walks the same request lengths and makes
// the same decision about whether the full launch can use split-S2.
struct SplitS2Plan {
    SplitS2Task task{};
    uint32_t taskCount = 0;
    uint32_t queryStart = 0;
    bool hasSplit = false;

    __aicore__ inline bool AddRequest(uint32_t batch, uint32_t queryEnd, uint32_t kLen, bool causal,
                                     uint32_t coreIndex, uint32_t coreCount)
    {
        if (queryEnd < queryStart) {
            return false;
        }
        if (queryEnd == queryStart) {
            return true;
        }
        const uint32_t qLen = queryEnd - queryStart;
        if (kLen == 0 || (causal && kLen < qLen)) {
            return false;
        }
        const uint32_t shards = kLen >= SPLIT_S2_MIN_LENGTH ? S2_SHARDS : 1U;
        const uint32_t groups = (qLen + SPLIT_S2_ROWS - 1U) / SPLIT_S2_ROWS;
        const uint32_t firstTask = taskCount;
        taskCount += groups * shards;
        if (taskCount > coreCount) {
            return false;
        }
        hasSplit |= shards == S2_SHARDS;

        if (coreIndex >= firstTask && coreIndex < taskCount) {
            const uint32_t taskIndex = coreIndex - firstTask;
            const uint32_t group = taskIndex / shards;
            const uint32_t groupStart = group * SPLIT_S2_ROWS;
            const uint32_t groupRows = qLen - groupStart < SPLIT_S2_ROWS ? qLen - groupStart : SPLIT_S2_ROWS;
            const uint32_t groupKEnd = causal ? (kLen - qLen) + groupStart + groupRows : kLen;
            task.enabled = true;
            task.batch = batch;
            task.group = group;
            task.firstTile = 0;
            task.lastTile = (groupKEnd - 1U) / SPLIT_S2_TILE;
            if (shards == S2_SHARDS) {
                // The second shard starts at a 256-token cube load and PA page boundary.
                const uint32_t splitTile = (kLen / (4U * SPLIT_S2_TILE)) * 2U;
                task.shard = taskIndex % shards;
                if (task.shard == 0) {
                    task.lastTile = splitTile - 1U;
                } else {
                    task.firstTile = splitTile;
                }
                task.firstQueryRow = queryStart + groupStart;
                task.queryRows = groupRows;
            }
        }
        queryStart = queryEnd;
        return true;
    }
};

// Flatten the two-query groups and their 128-token KV tiles into one range.
// A core owns a contiguous interval and can finish one group and start the next.
struct GlobalS2Plan {
    static constexpr uint32_t MAX_CORES = 64;
    static constexpr uint32_t MAX_ROWS = 64;
    static constexpr uint32_t MIN_LENGTH = 64U * 1024U;
    static constexpr uint32_t MIN_TILES = 18;
    // A final partial page and the shorter causal query row must still leave K valid candidates.
    static_assert(MIN_TILES * SPLIT_S2_TILE - (SPLIT_S2_TILE - 1) - (SPLIT_S2_ROWS - 1) >= SPLIT_S2_TOPK,
                  "the minimum split segment must contain at least K visible tokens");

    uint32_t groupCount = 0;
    uint32_t coreCount = 0;
    uint32_t maxSegments = 0;
    uint32_t queryStart = 0;

    __aicore__ inline bool AddRequest(uint32_t batch, uint32_t queryEnd, uint32_t kLen, bool causal)
    {
        coreCount = 0;
        maxSegments = 0;
        if (!valid_ || queryEnd < queryStart || queryEnd > MAX_ROWS) {
            valid_ = false;
            return false;
        }
        const uint32_t qLen = queryEnd - queryStart;
        if (qLen == 0) {
            return true;
        }
        if (kLen < MIN_LENGTH || (causal && kLen < qLen)) {
            valid_ = false;
            return false;
        }
        uint32_t end = groupCount == 0 ? 0 : groups_[groupCount - 1].end;
        for (uint32_t row = 0; row < qLen; row += SPLIT_S2_ROWS) {
            const uint32_t rowEnd = qLen - row < SPLIT_S2_ROWS ? qLen : row + SPLIT_S2_ROWS;
            const uint32_t visible = causal ? kLen - (qLen - rowEnd) : kLen;
            // At most 64 groups of ceil(UINT32_MAX / 128) tiles fit in uint32.
            end += (visible - 1) / SPLIT_S2_TILE + 1;
            Group &g = groups_[groupCount++];
            g.end = end;
            g.batch = batch;
            g.firstRow = static_cast<uint8_t>(queryStart + row);
            g.requestGroup = static_cast<uint8_t>(row / SPLIT_S2_ROWS);
        }
        queryStart = queryEnd;
        return true;
    }

    __aicore__ inline bool Build(uint32_t availableCores, uint32_t totalQueryRows)
    {
        coreCount = 0;
        maxSegments = 0;
        if (!valid_ || groupCount == 0 || totalQueryRows != queryStart || availableCores > MAX_CORES ||
            groupCount >= availableCores) {
            return false;
        }
        const uint32_t total = groups_[groupCount - 1].end;
        const uint32_t capacity = total / MIN_TILES;
        const uint32_t count = capacity < availableCores ? capacity : availableCores;
        if (count <= groupCount) {
            return false;
        }
        const uint32_t perCore = total / count;
        const uint32_t remainder = total % count;
        uint32_t group = 0;
        cuts_[0] = 0;
        for (uint32_t core = 1; core < count; ++core) {
            // This sum never exceeds total.
            const uint32_t raw = core * perCore + (core < remainder ? core : remainder);
            while (raw > groups_[group].end) {
                ++group;
            }
            const uint32_t start = GroupStart(group);
            const uint32_t end = groups_[group].end;
            uint32_t cut;
            if (raw - start < MIN_TILES) {
                cut = start;
            } else if (end - raw < MIN_TILES) {
                cut = end;
            } else {
                // Two KV tiles share a 256-token Key transfer in L1.
                cut = start + ((raw - start) & ~1U);
            }
            if (cut < cuts_[core - 1] + MIN_TILES) {
                return false;
            }
            cuts_[core] = cut;
        }
        if (total - cuts_[count - 1] < MIN_TILES) {
            return false;
        }
        cuts_[count] = total;
        uint32_t first = 0;
        uint32_t largest = 0;
        for (group = 0; group < groupCount; ++group) {
            Group &g = groups_[group];
            uint32_t last = first;
            while (cuts_[last + 1] < g.end) {
                ++last;
            }
            // Interior intervals have already been checked. The edge intervals
            // must each leave K visible tokens even for a partial causal tail.
            if (first != last &&
                (cuts_[first + 1] - GroupStart(group) < MIN_TILES || g.end - cuts_[last] < MIN_TILES)) {
                return false;
            }
            g.firstCore = static_cast<uint8_t>(first);
            g.segments = static_cast<uint8_t>(last - first + 1);
            if (g.segments > largest) {
                largest = g.segments;
            }
            first = cuts_[last + 1] == g.end ? last + 1 : last;
        }
        maxSegments = largest;
        coreCount = count;
        return true;
    }

    __aicore__ inline bool GetTask(uint32_t group, uint32_t core, SplitS2Task &out) const
    {
        out.enabled = false;
        if (core >= coreCount || group >= groupCount) {
            return false;
        }
        const Group &g = groups_[group];
        if (core < g.firstCore || core - g.firstCore >= g.segments) {
            return false;
        }
        const uint32_t start = GroupStart(group);
        const uint32_t begin = cuts_[core] > start ? cuts_[core] : start;
        const uint32_t end = cuts_[core + 1] < g.end ? cuts_[core + 1] : g.end;
        out.batch = g.batch;
        out.group = g.requestGroup;
        out.firstQueryRow = g.firstRow;
        out.queryRows = QueryRows(group);
        out.firstTile = begin - start;
        out.lastTile = end - start - 1;
        out.shard = core - g.firstCore;
        out.enabled = true;
        return true;
    }

    __aicore__ inline uint32_t FirstCore(uint32_t group) const
    {
        return groups_[group].firstCore;
    }
    __aicore__ inline uint32_t SegmentCount(uint32_t group) const
    {
        return groups_[group].segments;
    }
    __aicore__ inline uint32_t FirstQueryRow(uint32_t group) const
    {
        return groups_[group].firstRow;
    }
    __aicore__ inline uint32_t QueryRows(uint32_t group) const
    {
        const uint32_t end = group + 1 < groupCount ? groups_[group + 1].firstRow : queryStart;
        return end - groups_[group].firstRow;
    }

private:
    struct Group {
        uint32_t end;
        uint32_t batch;
        uint8_t firstRow;
        uint8_t requestGroup;
        uint8_t firstCore;
        uint8_t segments;
    };
    __aicore__ inline uint32_t GroupStart(uint32_t group) const
    {
        return group == 0 ? 0 : groups_[group - 1].end;
    }
    Group groups_[MAX_ROWS];
    uint32_t cuts_[MAX_CORES + 1];
    bool valid_ = true;
};
} // namespace QLIKernel

#endif
