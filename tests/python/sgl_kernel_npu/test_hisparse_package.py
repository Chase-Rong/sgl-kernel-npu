"""HiSparse packaging and load contracts which can be checked without CANN."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "csrc/attention/hisparse"


def test_stage_attention_project(tmp_path):
    template = tmp_path / "sdk/tools/op_project_templates/ascendc/customize/cmake"
    template.mkdir(parents=True)
    (template / "intf.cmake").write_text("set(CXXFLAGS -std=c++11)\n")
    (template / "func.cmake").write_text("set(CXXFLAGS -std=c++11)\n")
    project = tmp_path / "opp"
    source = NATIVE / "fsa_attention"
    subprocess.run(
        [
            sys.executable,
            source / "build_fused_sparse_attention_overlap.py",
            "--cann",
            tmp_path / "sdk",
            "--source",
            source,
            "--output",
            project,
        ],
        check=True,
    )
    for path in (
        "common/fused_sparse_attention_overlap_v4_contract.h",
        "op_host/fsa_v4_attention_tiling.cpp",
        "op_host/fsa_v4_attention_tiling.h",
        "op_host/fused_sparse_attention_overlap_v4_def.cpp",
        "op_kernel/fused_sparse_attention_overlap_v4.cpp",
        "op_kernel/native/fsa/fsa_consumer_stages.h",
        "op_kernel/native/fsa/a3/stages.h",
        "op_kernel/native/fsa/a3/fsa_consumer_prepare_device.h",
        "op_kernel/native/fsa_attention/op_kernel/arch35/fsa_prepared_plan.h",
        "op_kernel/arch22/fsa_a3_attention.h",
        "op_kernel/fsa_v4_a3_pipeline.h",
        "op_kernel/common/CopyInL1.h",
        "op_kernel/arch35/util_regbase.h",
        "op_kernel/arch35/util.h",
    ):
        assert (project / path).is_file()
    common = ROOT / "csrc/attention/sparse_flash_attention/op_kernel/common/matmul.h"
    assert (project / "op_kernel/common/matmul.h").read_bytes() == common.read_bytes()


def test_library_selection(tmp_path, monkeypatch):
    calls = []
    ops = SimpleNamespace(
        load_library=calls.append, sgl_fsa=object(), sgl_hisparse_host=object()
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(ops=ops))
    directory = ROOT / "python/sgl_kernel_npu/sgl_kernel_npu/hisparse"
    spec = importlib.util.spec_from_file_location(
        "hisparse_loader", directory / "__init__.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.delitem(sys.modules, "hisparse_loader._library", raising=False)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys.modules["hisparse_loader._library"], "_library_dir", tmp_path
    )
    monkeypatch.delenv("SGLANG_NPU_FSA_EXTENSION", raising=False)
    with pytest.raises(RuntimeError, match="--with-hisparse"):
        module.load_host()
    library = tmp_path / "libsgl_fsa_extension.so"
    library.touch()
    assert module.load_host() is ops.sgl_hisparse_host
    monkeypatch.setenv("SGLANG_NPU_FSA_EXTENSION", str(library))
    assert module.load_fsa() is ops.sgl_fsa
    assert calls == [str(library)]
    monkeypatch.setenv("SGLANG_NPU_FSA_EXTENSION", str(tmp_path / "other.so"))
    with pytest.raises(RuntimeError, match="already loaded"):
        module.load_fsa()


def test_hisparse_wheel_identity(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    from build_tools.torch_wheel import wheel_build_tag

    manifest = {
        "arch_version": "3510",
        "selection_kind": "custom",
        "operators": ["add_example"],
    }
    regular = wheel_build_tag(manifest)
    assert (
        wheel_build_tag(
            dict(
                manifest,
                hisparse={"backend": "external_plan", "soc": "Ascend950DT_9582"},
            )
        )
        == regular + "_hisparse_external_plan"
    )


@pytest.mark.parametrize(
    ("arch_version", "soc", "compute_unit"),
    [
        ("2201", "Ascend910_9382", "ascend910_93"),
        ("3510", "Ascend950DT_9582", "ascend950"),
    ],
)
def test_build_stages_attention_wheel(
    tmp_path, monkeypatch, arch_version, soc, compute_unit
):
    import json

    monkeypatch.syspath_prepend(str(ROOT / "python/sgl_kernel_npu"))
    from build_tools import hisparse, hisparse_native

    package = tmp_path / "package/sgl_kernel_npu"
    (package / "lib").mkdir(parents=True)
    (package / "_build_manifest.json").write_text(
        json.dumps({"arch_version": arch_version})
    )
    directory = tmp_path / "build"
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "sdk"))
    vendor_name = "sgl_fsa_overlap"

    def simulate_toolchain(command, log):
        command = list(map(str, command))
        if command[:2] == ["cmake", "-S"]:
            if Path(command[2]).name == "fsa":
                assert f"-DSOC_VERSION={soc}" in command
            else:
                assert f"-DASCEND_COMPUTE_UNIT={compute_unit}" in command
        if command[:2] == ["cmake", "--build"]:
            build = Path(command[2])
            if build.name == "fsa":
                build.mkdir()
                (build / "libsgl_fsa_extension.so").write_bytes(b"host fixture")
        elif command[:2] == ["cmake", "--install"]:
            vendor = directory / "install/packages/vendors" / vendor_name
            for relative in (
                "op_api/lib/libcust_opapi.so",
                f"op_impl/ai_core/tbe/kernel/{compute_unit}/FusedSparseAttentionOverlapV4.o",
            ):
                path = vendor / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"opp fixture")

    monkeypatch.setattr(hisparse, "run", simulate_toolchain)
    monkeypatch.setattr(hisparse_native, "run", simulate_toolchain)
    hisparse.build_hisparse(package, directory, jobs=3, arch_version=arch_version)
    assert [p.name for p in (package / "lib").iterdir()] == ["libsgl_fsa_extension.so"]
    assert json.loads((package / "_build_manifest.json").read_text())[
        "hisparse"
    ] == hisparse.build_info(arch_version)
    assert (
        package / "_cann/vendors" / vendor_name / "op_api/lib/libcust_opapi.so"
    ).is_file()
