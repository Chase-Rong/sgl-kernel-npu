"""Package the current three-stage V4 sparse Attention implementation."""

import argparse
import pathlib
import re
import shutil

DEVICE_HEADERS = (
    "fsa/fsa_consumer_stages.h",
    "fsa/v4_parallel_preload.h",
    "fsa/fsa_finish_kernel.h",
    "fsa/resident_publication_stage.h",
    "fsa/shared_execution_stages.h",
    "fsa/checked_resident_complete_stages.h",
    "fsa/a3/stages.h",
)


def copy_device_headers(native_root, output, roots):
    """Keep native relative includes intact in the standalone OPP project.

    Only the transitive device headers are copied. SDK headers remain provided
    by CANN; missing application headers fail packaging before compilation.
    """
    native_root = pathlib.Path(native_root).resolve()
    destination = pathlib.Path(output) / "op_kernel/native"
    pending = [native_root / name for name in roots]
    visited = set()
    while pending:
        source = pending.pop().resolve()
        if not source.is_relative_to(native_root):
            raise ValueError(f"Device include escapes native source: {source}")
        if source in visited:
            continue
        if not source.is_file():
            raise FileNotFoundError(source)
        visited.add(source)
        target = destination / source.relative_to(native_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        for name in re.findall(
            r'^\s*#\s*include\s*"([^"\n]+)"', source.read_text(), re.MULTILINE
        ):
            if name == "kernel_operator.h" or name.startswith("simt_api/"):
                continue
            pending.append(source.parent / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann", type=pathlib.Path, required=True)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    a = parser.parse_args()
    template = a.cann / "tools/op_project_templates/ascendc/customize"
    if a.output.exists():
        raise FileExistsError(a.output)
    required = a.source / "op_kernel/fused_sparse_attention_overlap_v4.cpp"
    if not required.is_file():
        raise FileNotFoundError(required)
    shutil.copytree(template, a.output)
    for folder in ("op_host", "op_kernel", "common"):
        shutil.copytree(a.source / folder, a.output / folder, dirs_exist_ok=True)
    sparse_kernel = a.source.parents[1] / "sparse_flash_attention/op_kernel"
    shutil.copytree(
        sparse_kernel / "common", a.output / "op_kernel/common", dirs_exist_ok=True
    )
    arch35 = a.output / "op_kernel/arch35"
    shutil.copy2(sparse_kernel / "arch35/util_regbase.h", arch35)
    shutil.copy2(a.source.parent / "common/device/util.h", arch35)
    copy_device_headers(a.source.parent, a.output, DEVICE_HEADERS)
    f = a.output / "cmake/intf.cmake"
    s = f.read_text().replace("-std=c++11", "-std=c++17")
    s += "\ntarget_include_directories(intf_pub INTERFACE ${ASCEND_CANN_PACKAGE_PATH}/include/op_common ${CMAKE_SOURCE_DIR}/op_host/include)\n"
    f.write_text(s)
    f = a.output / "cmake/func.cmake"
    s = (
        f.read_text()
        .replace("-std=c++11", "-std=c++17")
        .replace(
            "-I ${ASCEND_CANN_PACKAGE_PATH}/include -I",
            "-I ${ASCEND_CANN_PACKAGE_PATH}/include -I ${ASCEND_CANN_PACKAGE_PATH}/include/op_common -I ${CMAKE_SOURCE_DIR}/op_host/include -I",
        )
    )
    f.write_text(s)
    print(a.output)


if __name__ == "__main__":
    main()
