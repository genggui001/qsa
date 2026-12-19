"""Build and inspect the committed source distribution and its Linux wheel."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from setuptools import build_meta

ROOT = Path(__file__).resolve().parents[1]


def verify(source, sdist, wheel):
    # Check the tarball too. An omitted CUDA header can break downstream source builds.
    required = {"README.md", "LICENSE", "NOTICE", "THIRD_PARTY.md", "setup.py", "pyproject.toml"}
    for folder in ("csrc", "third_party", "licenses", "src/qsa", "tests", "benchmarks", "docs"):
        required.update(
            p.relative_to(source).as_posix() for p in (source / folder).rglob("*") if p.is_file()
        )
    with tarfile.open(sdist) as archive:
        names = {m.name.partition("/")[2] for m in archive if m.isfile()}
    if missing := required - names:
        raise RuntimeError(f"Missing source files: {sorted(missing)}")
    if any(name.endswith((".so", ".o", ".pyc", ".whl")) for name in names):
        raise RuntimeError("Build products found in the source distribution")

    with ZipFile(wheel) as archive:
        files = archive.namelist()
        metadata = BytesParser().parsebytes(
            archive.read(next(n for n in files if n.endswith("/METADATA")))
        )
        if metadata["Name"] != "qsa" or metadata["License-Expression"] != "Apache-2.0":
            raise RuntimeError("Unexpected package metadata")
        for name in ("LICENSE", "NOTICE", *(p for p in required if p.startswith("licenses/"))):
            if not any(f.endswith("/licenses/" + name) for f in files):
                raise RuntimeError(f"Missing wheel license file: {name}")
        for path in (source / "src/qsa").glob("*.py"):
            if path.read_bytes() != archive.read(f"qsa/{path.name}"):
                raise RuntimeError(f"Wheel and source disagree on {path.name}")
        (native,) = [n for n in files if n.startswith("qsa/_native") and n.endswith(".so")]
        binary = archive.read(native)
        for path in (ROOT, source, Path.home(), Path(sys.prefix)):
            if (
                len(path.parts) > 1
                and str(path) not in ("/usr", "/usr/local")
                and os.fsencode(path) in binary
            ):
                raise RuntimeError(
                    "A local path is embedded in the extension. Check host linker flags."
                )
        lib = source / Path(native).name
        lib.write_bytes(binary)
        dynamic = subprocess.check_output(["readelf", "-d", lib], text=True)
        if "(RPATH)" in dynamic or "(RUNPATH)" in dynamic:
            raise RuntimeError(
                "Unexpected runtime search path. Check the host compiler and linker."
            )
    return metadata["Version"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    out = args.out.resolve()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise SystemExit("Commit or set aside pending changes before building HEAD.")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "source"
        artifacts = Path(tmp) / "artifacts"
        artifacts.mkdir()
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(source)], check=True)
        os.chdir(source)
        try:
            sdist = artifacts / build_meta.build_sdist(str(artifacts))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-index",
                    "--no-build-isolation",
                    "--no-cache-dir",
                    "-w",
                    str(artifacts),
                    str(sdist),
                ],
                check=True,
            )
            (wheel,) = artifacts.glob("*.whl")
            version = verify(source, sdist, wheel)
        finally:
            os.chdir(ROOT)
        dest = out / version
        dest.mkdir(exist_ok=False, parents=True)
        sums = []
        for path in (sdist, wheel):
            shutil.copy2(path, dest)
            sums.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}")
        (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        print(f"Verified release files in {dest}")


if __name__ == "__main__":
    main()
