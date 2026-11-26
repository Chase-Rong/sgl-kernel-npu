#pragma once

#if defined(FSA_V4_SIMT_CACHE) && FSA_V4_SIMT_CACHE
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#endif

namespace FsaSimtStageCache {
// A preceding stage may have changed GM through another VF, the scalar core,
// or DMA. Scalar DCCI and TPipe::Reset do not invalidate the SIMT data cache.
// Call on every thread at VF entry, before any GM read or early return. The
// caller's existing event/global barriers still order producer completion.
__simt_callee__ inline void Begin(__gm__ void *anchor)
{
#if defined(FSA_V4_SIMT_CACHE) && FSA_V4_SIMT_CACHE
    asc_threadfence();
    asc_dcci_entire(anchor);
    asc_syncthreads();
#else
    (void)anchor;
#endif
}
}  // namespace FsaSimtStageCache
