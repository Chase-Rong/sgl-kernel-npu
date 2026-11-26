"""Build an Ascend 950 HiSparse DSO into the staged Torch wheel."""

import json
import os
import shutil
import sys
from pathlib import Path

from build_tools.cann import PROJECT_ROOT, _remove_tree, run

SOURCES = PROJECT_ROOT / "csrc/attention/hisparse"
SOC = "Ascend950DT_9582"


def build_native(package, directory, source, filename, jobs):
    sdk = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    _remove_tree(directory)
    directory.mkdir()
    build = directory / source
    run(
        [
            "cmake",
            "-S",
            SOURCES / source,
            "-B",
            build,
            f"-DSOC_VERSION={SOC}",
            f"-DASCEND_CANN_PACKAGE_PATH={sdk}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        directory / f"{source}-configure.log",
    )
    run(
        ["cmake", "--build", build, "--parallel", jobs],
        directory / f"{source}-build.log",
    )
    shutil.copy2(build / filename, package / "lib" / filename)
    return sdk


def record_build(package, metadata):
    path = package / "_build_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["hisparse"] = metadata
    path.write_text(json.dumps(manifest, indent=2) + "\n")
