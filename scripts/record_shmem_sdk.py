# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Record or verify a prebuilt SDK; never download/build dependencies.

Header checks establish the expected public API, not binary provenance. The SDK
provider must attest that the library was built from the pinned commit.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_support import shmem_sdk_inputs, validate_shmem_headers, validate_shmem_sdk


def record(sdk, revision, *, build_info=None, metadata_mode="fixed"):
    sdk = Path(sdk).resolve()
    lock = json.loads((Path(__file__).resolve().parents[1] / "dependencies.lock.json").read_text())
    expected = lock["shmem"]
    if revision != expected["revision"]:
        raise ValueError("SHMEM SDK source revision must match dependencies.lock.json")
    validate_shmem_headers(sdk, expected)
    if metadata_mode not in ("fixed", "dynamic") or (
        build_info is not None and build_info.get("metadata_mode", metadata_mode) != metadata_mode
    ):
        raise ValueError("Invalid SHMEM metadata mode")
    files = shmem_sdk_inputs(sdk, metadata_mode)
    hashes = {}
    for path in files:
        if not path.resolve().is_relative_to(sdk) or not path.is_file():
            raise ValueError("SDK files must stay inside the selected root")
        hashes[path.relative_to(sdk).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = sdk / "deepep-sdk.json"
    if manifest.exists():
        raise FileExistsError("SDK manifest already exists; do not overwrite an existing SDK identity")
    identity = {"revision": revision, "metadata_mode": metadata_mode, "sha256": hashes}
    if build_info is not None:
        identity["build"] = build_info
    manifest.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return manifest


def check(sdk):
    """Validate an existing SDK identity without changing its files."""
    sdk = Path(sdk).resolve()
    lock = json.loads((Path(__file__).resolve().parents[1] / "dependencies.lock.json").read_text())["shmem"]
    validate_shmem_sdk(sdk, lock)
    return sdk / "deepep-sdk.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--revision", help="SDK provider's source revision attestation")
    mode.add_argument("--check", action="store_true", help="verify an existing SDK identity without modifying it")
    parser.add_argument("--enable-device-symbol", action="store_true", help="Record dynamic SHMEM metadata")
    args = parser.parse_args()
    if args.check:
        if args.enable_device_symbol:
            parser.error("--enable-device-symbol requires --revision")
        print(check(args.sdk))
    else:
        print(record(args.sdk, args.revision, metadata_mode="dynamic" if args.enable_device_symbol else "fixed"))
