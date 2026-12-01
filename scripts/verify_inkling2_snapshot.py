#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the pinned Hub manifest, then make the model files read-only."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["revision"] != REVISION:
        raise SystemExit(f"Unexpected checkpoint revision {manifest['revision']}")
    validated = []
    for item in manifest["files"]:
        name, size = item["rfilename"], item["size"]
        path = args.snapshot / name
        if path.stat().st_size != size:
            raise SystemExit(f"Size mismatch for {name}")
        with path.open("rb") as stream:
            if "lfs" in item:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                expected = item["lfs"]["sha256"]
                algorithm = "sha256"
            else:
                digest = hashlib.sha1(usedforsecurity=False)
                digest.update(f"blob {size}\0".encode())
                actual = hashlib.file_digest(stream, lambda: digest).hexdigest()
                expected = item["blobId"]
                algorithm = "git-blob-sha1"
        if actual != expected:
            raise SystemExit(f"Hash mismatch for {name}: {actual} != {expected}")
        validated.append({"path": name, "size": size, "algorithm": algorithm, "digest": actual})
        print(algorithm, actual, name, flush=True)
    for entry in validated:
        path = args.snapshot / entry["path"]
        path.chmod(path.stat().st_mode & ~0o222)
    with args.receipt.open("x") as output:
        json.dump({"revision": REVISION, "files": validated}, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
