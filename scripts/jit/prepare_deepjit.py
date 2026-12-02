"""Apply Dispatch's SHMEM/cache changes to build-local copies of locked DeepJIT headers."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def prepare(include: Path, patch: Path, output: Path) -> None:
    # Only the changed files precede the submodule in Dispatch's include search path.
    # The original headers remain available to other extensions in the same build.
    patch = patch.resolve()
    headers = [
        Path(line.removeprefix("+++ b/"))
        for line in patch.read_text(encoding="utf-8").splitlines()
        if line.startswith("+++ b/")
    ]
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work)
        for header in headers:
            target = stage / header
            target.parent.mkdir(parents=True, exist_ok=True)
            # Git stores LF even if the user's checkout uses CRLF.
            target.write_bytes((include / header).read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch)],
            cwd=stage,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(stage.parent)},
            check=True,
        )
        for header in headers:
            data = (stage / header).read_bytes()
            target = output / header
            if not target.is_file() or target.read_bytes() != data:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
