#pragma once
#include "control_runtime.h"

namespace FsaA3StageCache {
__aicore__ inline void Begin(__gm__ void *anchor) {
    FsaA3Control::Flush(anchor);
}
}
