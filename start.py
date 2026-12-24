#!/usr/bin/env python3
"""One-command startup for a downloaded checkout. Uses only the standard library."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".makeithuman"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STAMP = ENV / "installed"


def fingerprint():
    """Reinstall after source or Python changes, never because of an input document."""
    digest = hashlib.sha256(sys.version.encode())
    paths = [ROOT / "pyproject.toml", ROOT / "src/abstract_v1.npz"]
    for folder in (ROOT / "src", ROOT / "src/handlers"):
        paths.extend(sorted(folder.glob("*.py")))
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    if sys.version_info < (3, 9):
        print("Install Python 3.9 or newer from https://www.python.org/downloads/ and try again.")
        return 1
    try:
        key = fingerprint()
        if not (PYTHON.is_file() and STAMP.is_file() and STAMP.read_text() == key):
            print("Preparing MakeItHuman in this folder. The first run needs internet.", flush=True)
            if not PYTHON.is_file():
                venv.create(ENV, with_pip=True)
            subprocess.run([str(PYTHON), "-I", "-m", "pip", "--disable-pip-version-check",
                            "install", "--no-input", "--quiet", "--upgrade", str(ROOT)], check=True)
            STAMP.write_text(key)
        return subprocess.call([str(PYTHON), "-I", "-m", "src.cli", *sys.argv[1:]])
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print("Setup could not finish. Check your connection, Python installation and folder permissions.")
        print("Keep the whole project together in a writable folder, then run the same command again.")
        print(exc)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
