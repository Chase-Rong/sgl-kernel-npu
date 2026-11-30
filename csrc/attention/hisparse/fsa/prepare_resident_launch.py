"""Generate resident launchers from the SDK's exact argument ABI.

The integration target is fsa_resident_kernel. A5 uses 216 KiB dynamic UB
and schedule mode 1. A3 uses its statically allocated UB and a single block.
No planner binary, argument layout, or mutable device state is reused.
"""

import re
import sys
from pathlib import Path

ENTRY_NAMES = (
    "resident_snapshot",
    "resident_union_snapshot",
    "resident_acquire",
    "resident_complete",
    "resident_union_publish",
    "resident_union_publish_directory",
    "resident_prepare",
    "resident_prepare_gather",
    "shared_adapter_preflight",
    "shared_adapter_inputs",
    "shared_adapter_complete",
    "shared_checked_resident_complete",
)


def configured_function(stub, name):
    anchor = f'extern "C" uint32_t aclrtlaunch_{name}('
    if stub.count(anchor) != 1:
        raise ValueError(f"SDK resident launch declaration changed: {name}")
    start = stub.index(anchor)
    body = stub.index("{", start)
    depth, end = 1, body + 1
    while depth and end < len(stub):
        depth += (stub[end] == "{") - (stub[end] == "}")
        end += 1
    if depth:
        raise ValueError(f"SDK resident launch body is incomplete: {name}")
    function = stub[start:end].replace(f"aclrtlaunch_{name}", f"{name}_configured", 1)
    pattern = (
        rf"launch_and_profiling_{name}\((\d+), numBlocks, stream, "
        r"\(void \*\*\)&__ascendc_args, sizeof\(__ascendc_args\)\)"
    )
    function, count = re.subn(
        pattern,
        lambda match: (
            "ResidentConfiguredLaunch(numBlocks, stream, &__ascendc_args, "
            f'sizeof(__ascendc_args), "{name}_{match[1]}")'
        ),
        function,
    )
    if count != 1:
        raise ValueError(f"SDK resident launch ABI changed: {name}")
    function = function.replace("    KernelHandleGradUnregister::GetInstance();\n", "")
    return function


def prepare(build, destination):
    build = Path(build)
    destination = Path(destination)
    stub = (build / "auto_gen/fsa_resident_kernel/host_stub.cpp").read_text(
        encoding="utf-8"
    )
    functions = [configured_function(stub, name) for name in ENTRY_NAMES]
    binary = (build / "fsa_resident_kernel_merge_obj_dir/device.o").read_bytes()
    if not binary.startswith(b"\x7fELF"):
        raise ValueError("expected independently built resident ELF")
    declarations = [
        function[: function.index("{")].strip() + ";" for function in functions
    ]
    payload = ",\n".join(
        ",".join(map(str, binary[offset : offset + 32]))
        for offset in range(0, len(binary), 32)
    )
    header = "#pragma once\n#include <cstdint>\n" + "\n".join(declarations) + "\n"
    source = (
        '#include "configured_launch.h"\n'
        'extern "C" uint32_t AllocAscendMemDevice(void **, uint64_t);\n'
        'extern "C" uint32_t FreeAscendMemDevice(void *);\n'
        'extern "C" uint32_t GetAscendCoreSyncAddr(void **);\n'
        "static const unsigned char residentBinary[] = {\n" + payload + "\n};\n"
        "static uint32_t ResidentConfiguredLaunch(uint32_t blocks, void *stream, "
        "const void *args, uint32_t size, const char *name) {\n"
        "#if defined(FSA_TARGET_A3)\n"
        "blocks = 1;\n"
        "#endif\n"
        "return sglang::npu_kernel::LaunchConfigured(residentBinary, sizeof(residentBinary), "
        "blocks, stream, args, size, name);\n}\n" + "\n".join(functions) + "\n"
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "configured_resident.h").write_text(header, encoding="utf-8")
    (destination / "configured_resident.cpp").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
