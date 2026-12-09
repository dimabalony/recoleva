"""Check indexed paths and contents for the retired private identifier."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

# Store a fingerprint so the check itself can be published.
RETIRED_NAME = "f844ad6231ada5aa202a39fe48b28f113d32dfb0ab109e3d75110335b462e1a0"
WORDS = re.compile(rb"[a-zA-Z]+")
CAMEL_PARTS = re.compile(rb"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+")


def is_retired(word: bytes) -> bool:
    # Also recognize the possessive form used in older snake_case identifiers.
    value = word.lower().removesuffix(b"s")
    return len(value) == 3 and hashlib.sha256(value).hexdigest() == RETIRED_NAME


def contains_retired_name(data: bytes) -> bool:
    for word in WORDS.findall(data):
        if is_retired(word):
            return True
        if not word.islower() and any(is_retired(part) for part in CAMEL_PARTS.findall(word)):
            return True
    return False


def main() -> int:
    root = Path(os.fsdecode(subprocess.check_output(["git", "rev-parse", "--show-toplevel"]).rstrip(b"\n")))
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
    failed = False
    for path in filter(None, paths):
        # Read the indexed blob, including a symlink's target text without following it.
        blob = subprocess.check_output(["git", "cat-file", "blob", b":" + path], cwd=root)
        if contains_retired_name(path) or contains_retired_name(blob):
            print(f"Retired identifier in tracked path or content: {os.fsdecode(path)!r}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
