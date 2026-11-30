#pragma once

#include "closed_plan.h"
#include "live_identity_pack.h"

namespace FsaA3DirectoryDma {
using namespace AscendC;

__aicore__ inline bool Ensure(const FsaA3ClosedPlan::Inputs &input,
    const FsaA3ClosedPlan::Geometry &g, uint32_t batch, FsaA3ClosedPlan::Scratch scratch) {
    const int64_t request = input.owners[batch];
    const int32_t begin = batch == 0 ? 0 : input.ends[batch - 1], end = input.ends[batch];
    if (request <= 0 || request >= g.requests || begin < 0 || end <= begin || end > g.rows ||
        end - begin > g.routes || input.inflight[request] != 0 || input.blocked[request] ||
        input.release[request] != 0) return false;
    for (uint32_t other = 0; other < g.batches; ++other)
        if (other != batch && input.owners[other] == request && input.ends[other] >
            (other == 0 ? 0 : input.ends[other - 1])) return false;
    auto control = input.control + uint64_t(request) * 8;
    if (ResidentDirectory::LookupReady(control, g.capacity, g.directoryWidth, input.generation[request], input.epoch[request],
        input.version[request], input.serial[request])) return true;
    if (control[ResidentDirectory::kState] == ResidentDirectory::kBypass &&
        control[ResidentDirectory::kCooldown] > 0) return false;
    auto entries = reinterpret_cast<__ubuf__ int32_t *>(scratch.hash.GetPhyAddr());
    FsaA3Dma::Fill32(scratch.hash, g.directoryWidth, UINT32_MAX);
    uint32_t live = 0;
    FsaA3LiveIdentityPack::Scratch pack{scratch.memory};
    for (uint32_t offset = 0; offset < g.capacity; offset += FsaA3LiveIdentityPack::kTile) {
        const uint32_t count = g.capacity - offset < FsaA3LiveIdentityPack::kTile ?
            g.capacity - offset : FsaA3LiveIdentityPack::kTile;
        FsaA3Dma::Load(pack.Keys(), input.identity + uint64_t(request) * g.capacity + offset, count);
        const uint32_t selected = FsaA3LiveIdentityPack::Pack(pack, count, int32_t(offset));
        FsaA3LiveIdentityPack::Hash(pack, selected);
        const auto slots = reinterpret_cast<__ubuf__ const int32_t *>(pack.Slots().GetPhyAddr());
        const auto hashes = reinterpret_cast<__ubuf__ const uint32_t *>(pack.Hashes().GetPhyAddr());
        for (uint32_t index = 0; index < selected; ++index) {
            ++live;
            const uint32_t start = hashes[index];
            bool inserted = false;
            for (uint32_t probe = 0; probe < 128 && probe < g.directoryWidth; ++probe) {
                const uint32_t bucket = (start + probe) & (g.directoryWidth - 1);
                if (entries[bucket] < 0) {
                    entries[bucket] = slots[index];
                    inserted = true;
                    break;
                }
            }
            if (!inserted) return false;
        }
    }
    FsaA3Dma::Store(const_cast<__gm__ int32_t *>(input.directory) +
        uint64_t(request) * g.directoryWidth, scratch.hash.ReinterpretCast<int32_t>(), g.directoryWidth);
    auto values = FsaA3ClosedPlan::Pointer(scratch.Small());
    values[0] = ResidentDirectory::kReady;
    values[1] = input.generation[request];
    values[2] = input.epoch[request];
    values[3] = input.version[request];
    values[4] = input.serial[request];
    values[5] = live;
    values[6] = 0;
    values[7] = 0;
    FsaA3Dma::Store(const_cast<__gm__ int64_t *>(control), scratch.Small(), 8);
    FsaA3Control::Flush(const_cast<__gm__ int64_t *>(control));
    return true;
}
}
