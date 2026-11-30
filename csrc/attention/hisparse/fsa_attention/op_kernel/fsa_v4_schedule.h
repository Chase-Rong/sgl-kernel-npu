#pragma once

namespace FsaV4 {
// All participants execute every rendezvous, including AIC and idle AIVs.
// Stage methods may return locally but may not bypass this outer schedule.
template <bool RetainPublicationUb, class Stages>
__aicore__ inline void ResetBetweenPublicationStages(Stages &stage, TPipe &pipe)
{
    if ASCEND_IS_AIV {
        if constexpr (RetainPublicationUb) {
            if (!stage.RetainPublicationUb()) pipe.Reset();
        } else {
            pipe.Reset();
        }
    }
}

template <bool RetainPublicationUb = false, class Stages>
__aicore__ inline void RunSchedule(Stages &stage, TPipe &pipe)
{
    stage.Prepare(pipe);
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        pipe.Reset();
    }

    stage.Attention(pipe);
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    ResetBetweenPublicationStages<RetainPublicationUb>(stage, pipe);

    bool fuseOwnerTail = false;
    bool runPost = true;
    if constexpr (RetainPublicationUb) {
        runPost = stage.HasPostStores();
        fuseOwnerTail = runPost && stage.CanFuseOwnerTail();
    }
    if (!fuseOwnerTail) {
        if (runPost) {
            stage.Post(pipe);
            PipeBarrier<PIPE_ALL>();
            stage.FlushScalarCache();
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            ResetBetweenPublicationStages<RetainPublicationUb>(stage, pipe);
        }
        stage.Finish(pipe);
        PipeBarrier<PIPE_ALL>();
        stage.FlushScalarCache();
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        ResetBetweenPublicationStages<RetainPublicationUb>(stage, pipe);
    }

    if constexpr (RetainPublicationUb) {
        stage.CompleteAndPublish(pipe, fuseOwnerTail);
    } else {
        stage.CompleteAndPublish(pipe);
    }
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        pipe.Reset();
    }
}
}  // namespace FsaV4
