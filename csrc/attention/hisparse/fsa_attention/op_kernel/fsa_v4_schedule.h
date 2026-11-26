#pragma once

namespace FsaV4 {
// All participants execute every rendezvous, including AIC and idle AIVs.
// Stage methods may return locally but may not bypass this outer schedule.
template <class Stages>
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
    if ASCEND_IS_AIV {
        pipe.Reset();
    }

    stage.Post(pipe);
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        pipe.Reset();
    }

    stage.Finish(pipe);
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        pipe.Reset();
    }

    stage.CompleteAndPublish(pipe);
    PipeBarrier<PIPE_ALL>();
    stage.FlushScalarCache();
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        pipe.Reset();
    }
}
}  // namespace FsaV4
