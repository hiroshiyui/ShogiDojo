#!/usr/bin/env python3
"""Does an archive really contain everything in a folder?

    python check_archive.py data/wdoor/2026 data/incoming-*/wdoor2026.7z data/wdoor2026.7z

Two archives can have the same name but different contents, so the name proves
nothing. This compares every file in the folder with the archive's list: name,
size and checksum (CRC32, which 7z stores for each file).

The archives are tried in the given order. The first complete one is printed, and
the exit code is 0. If none is complete, the exit code is 1: do not delete the
folder then. This does not test whether the archive is damaged; "7z t" does that.
"""

import argparse
import subprocess
import sys
import zlib
from pathlib import Path


def archive_contents(archive: Path) -> dict[str, tuple[int, int]]:
    """Size and checksum of each file in the archive, by its path."""
    listing = subprocess.run(
        ["7z", "l", "-slt", "--", str(archive)], capture_output=True, text=True, check=True
    ).stdout
    contents = {}
    # One block of "Name = value" lines for each entry, separated by empty lines.
    for block in listing.split("\n\n"):
        entry = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        if entry.get("CRC"):  # folders have none
            contents[entry["Path"]] = (int(entry["Size"]), int(entry["CRC"], 16))
        elif entry.get("Size") == "0" and "Path" in entry:
            contents[entry["Path"]] = (0, 0)  # an empty file has no CRC either
    return contents


def folder_contents(folder: Path) -> dict[str, tuple[int, int]]:
    """The same for a folder. Paths start with the folder's own name, as in our archives."""
    contents = {}
    for path in folder.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            contents[path.relative_to(folder.parent).as_posix()] = (len(data), zlib.crc32(data))
    return contents


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Does an archive contain everything in a folder?")
    parser.add_argument("folder", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args(argv)

    files = folder_contents(args.folder.resolve())
    if not files:
        print(f"{args.folder} has no files: nothing to compare")
        return 1
    for archive in args.archives:
        known = archive_contents(archive)
        missing = [path for path in files if path not in known]
        different = [path for path in files if path in known and known[path] != files[path]]
        if not missing and not different:
            print(f"COMPLETE: {archive} contains all {len(files)} files")
            return 0
        example = (missing + different)[0]
        print(
            f"not complete: {archive}: of {len(files)} files, {len(missing)} are missing and "
            f"{len(different)} are different, e.g. {example}"
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
