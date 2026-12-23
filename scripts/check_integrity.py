#!/usr/bin/env python3
"""Verify the archived file manifest without third-party dependencies."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"


def main() -> int:
    seen = set()
    failures = []
    for number, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            failures.append(f"Malformed manifest entry on line {number}")
            continue
        expected, name = match.groups()
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or ":" in name or name in seen or name == MANIFEST.name):
            failures.append(f"Invalid or duplicate manifest path: {name}")
            continue
        seen.add(name)
        path = ROOT.joinpath(*relative.parts)
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            failures.append(f"Missing or external file: {name}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            failures.append(f"Checksum mismatch: {name}")
    if not seen:
        failures.append("Empty file manifest")
    if failures:
        for item in failures:
            print(f"[FAIL] {item}", file=sys.stderr)
        return 1
    print(f"[PASS] SHA-256 matches for all {len(seen)} archived files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
