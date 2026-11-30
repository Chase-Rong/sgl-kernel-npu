"""Derive the configured launch from the SDK's exact generated argument ABI.

Planner scratch is 2*W*4 + protectedWords*4 + 256*4 bytes, rounded up to
16 KiB. protectedWords includes the shared-column map when C+K <= 16384.
The public 216 KiB capability remains an upper bound: 256 KiB total less
8 KiB system reserve and at least 32 KiB SIMT DCache. Supported geometry
uses at most 193 KiB scratch / 208 KiB configured UB; W=16384, C=12416
with K=2051 uses 185.5 KiB scratch / 192 KiB configured UB.
Geometry checks stay upstream.
"""

import re
import sys
from pathlib import Path


def configured_function(stub, name, configured_name):
    anchor = f'extern "C" uint32_t aclrtlaunch_{name}('
    start = stub.index(anchor)
    body = stub.index("{", start)
    depth, end = 1, body + 1
    while depth:
        depth += (stub[end] == "{") - (stub[end] == "}")
        end += 1
    function = stub[start:end].replace(f"aclrtlaunch_{name}", configured_name, 1)
    declaration = function[: function.index("{")]
    parameters = declaration[
        declaration.index("(") + 1 : declaration.rindex(")")
    ].split(",")
    for parameter_name in ("W", "C", "K"):
        matches = [
            parameter
            for parameter in parameters
            if re.search(rf"\b{parameter_name}\b", parameter)
        ]
        if len(matches) != 1 or not re.fullmatch(
            rf"\s*uint32_t\s+{parameter_name}\s*", matches[0]
        ):
            raise ValueError(
                f"SDK external planner geometry ABI changed: {name}: {parameter_name}"
            )
    pattern = rf"launch_and_profiling_{name}\((\d+), numBlocks, stream, \(void \*\*\)&__ascendc_args, sizeof\(__ascendc_args\)\)"
    function, count = re.subn(
        pattern,
        lambda m: f'ExternalPlanLaunch(numBlocks, stream, &__ascendc_args, sizeof(__ascendc_args), "{name}_{m[1]}", W, C, K)',
        function,
    )
    if count != 1:
        raise ValueError(f"SDK external planner launch ABI changed: {name}")
    function = function.replace("    KernelHandleGradUnregister::GetInstance();\n", "")
    return function


SHARED_LAUNCH = """
static uint32_t ExternalPlanLaunch(uint32_t blocks, void *stream, const void *args,
                                   uint32_t size, const char *name,
                                   [[maybe_unused]] uint32_t W, [[maybe_unused]] uint32_t C,
                                   [[maybe_unused]] uint32_t K) {
#if defined(FSA_TARGET_A3)
    return sglang::npu_kernel::LaunchConfigured(plannerBinary, sizeof(plannerBinary), blocks, stream,
                                                args, size, name);
#else
    constexpr uint32_t ubUpperBound = 216U * 1024U;
    constexpr uint32_t systemReserve = 8U * 1024U;
    constexpr uint32_t minimumDCache = 32U * 1024U;
    constexpr uint32_t alignment = 16U * 1024U;
    static_assert(ubUpperBound + systemReserve + minimumDCache == 256U * 1024U);
    const uint64_t protectedWords = uint64_t(C) + K <= 16384U ? uint64_t(C) + K : C;
    const uint64_t hashBytes = 2ULL * W * 4ULL < 17408ULL ? 17408ULL : 2ULL * W * 4ULL;
    const bool fused = std::string(name).find("external_plan_prepare_fused_") == 0;
    const uint64_t used = (fused ? 2ULL * W * 4ULL : hashBytes) + protectedWords * 4ULL + 256ULL * 4ULL;
    const uint64_t configured = (used + alignment - 1U) / alignment * alignment;
    if (configured > ubUpperBound) return 1U;
    return sglang::npu_kernel::LaunchConfigured(plannerBinary, sizeof(plannerBinary), blocks, stream,
                                                args, size, name, static_cast<uint32_t>(configured));
#endif
}
"""


def prepare(build, destination):
    stub = (build / "auto_gen/fsa_planner_kernel/host_stub.cpp").read_text()
    functions = [
        configured_function(stub, name, configured_name)
        for name, configured_name in (
            ("external_plan_prepare", "external_plan_configured"),
            ("external_plan_prepare_cached", "external_plan_cached_configured"),
            ("external_plan_prepare_execution", "external_plan_execution_configured"),
            ("external_plan_prepare_fused", "external_plan_fused_configured"),
        )
    ]
    binary = (build / "fsa_planner_kernel_merge_obj_dir/device.o").read_bytes()
    if not binary.startswith(b"\x7fELF"):
        raise ValueError("expected independently built planner ELF")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "configured_planner.h").write_text(
        "#pragma once\n#include <cstdint>\n"
        + "\n".join(
            function[: function.index("{")].strip() + ";" for function in functions
        )
        + "\n"
    )
    payload = ",\n".join(
        ",".join(map(str, binary[i : i + 32])) for i in range(0, len(binary), 32)
    )
    (destination / "configured_planner.cpp").write_text(
        '#include "configured_launch.h"\n'
        'extern "C" uint32_t AllocAscendMemDevice(void **, uint64_t);\n'
        'extern "C" uint32_t FreeAscendMemDevice(void *);\n'
        'extern "C" uint32_t GetAscendCoreSyncAddr(void **);\n'
        "static const unsigned char plannerBinary[] = {\n"
        + payload
        + "\n};\n"
        + SHARED_LAUNCH
        + "\n".join(functions)
        + "\n"
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
