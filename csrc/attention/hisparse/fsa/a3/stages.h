#pragma once

#include "fsa_consumer_stages.h"
#include "checked_resident_complete_stages.h"
#include "resident_publication_stage.h"
#include "fsa_finish_kernel.h"

namespace A3Stages {
using FsaConsumerStages::RunPrepare;
using FsaConsumerStages::RunPost;
using FsaFinish::RunSelected;
using CheckedResidentCompleteStages::CompleteAndPublish;
}
