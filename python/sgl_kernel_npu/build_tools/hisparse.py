"""Package the external planner and V4 sparse attention operators."""

import shutil
import sys

from build_tools.cann import run
from build_tools.hisparse_native import SOC, SOURCES, build_native, record_build

BUILD = {
    "backend": "external_plan",
    "soc": SOC,
    "library": "libsgl_fsa_extension.so",
    "vendor": "sgl_fsa_overlap",
}


def build_hisparse(package, directory, jobs):
    sdk = build_native(package, directory, "fsa", BUILD["library"], jobs)
    vendor_name = BUILD["vendor"]
    source = SOURCES / "fsa_attention"
    project = directory / "opp"
    build = project / "build"
    install = directory / "install"
    run(
        [
            sys.executable,
            source / "build_fused_sparse_attention_overlap.py",
            "--cann",
            sdk,
            "--source",
            source,
            "--output",
            project,
        ],
        directory / "opp-stage.log",
    )
    run(
        [
            "cmake",
            "-S",
            project,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DASCEND_CANN_PACKAGE_PATH={sdk}",
            "-DASCEND_COMPUTE_UNIT=ascend950",
            f"-Dvendor_name={vendor_name}",
            "-DENABLE_BINARY_PACKAGE=ON",
            "-DENABLE_SOURCE_PACKAGE=ON",
            "-DENABLE_TEST=OFF",
            f"-DCMAKE_INSTALL_PREFIX={install}",
        ],
        directory / "opp-configure.log",
    )
    run(["cmake", "--build", build, "--parallel", jobs], directory / "opp-build.log")
    run(
        ["cmake", "--build", build, "--target", "binary", "--parallel", jobs],
        directory / "opp-binary.log",
    )
    run(["cmake", "--install", build], directory / "opp-install.log")
    vendor = install / "packages/vendors" / vendor_name
    kernels = vendor / "op_impl/ai_core/tbe/kernel/ascend950"
    if not (vendor / "op_api/lib/libcust_opapi.so").is_file() or not any(
        kernels.rglob("*.o")
    ):
        raise RuntimeError(
            f"Incomplete FusedSparseAttentionOverlapV4 vendor at {vendor}"
        )
    shutil.copytree(vendor, package / "_cann/vendors" / vendor_name)
    record_build(package, BUILD)
