"""The dataset download scripts, run on tiny local files instead of 185 GB."""

import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

DATA = Path(__file__).parents[1] / "data"
CONTENT = {"shuffled.bin": b"validation" * 100, "shuffled.7z.001": b"part one" * 1000}

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "curl", "flock", "sha256sum")),
    reason="needs bash, curl, flock and sha256sum",
)


def prepare(tmp_path, name):
    """Returns a function that runs a script with the given answers."""
    server = tmp_path / "server"
    server.mkdir()
    (server / "README.md").write_text("dataset card")
    lines = []
    for file, data in CONTENT.items():
        (server / file).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()} {len(data)} {file}")
    text = (DATA / name).read_text()
    text, urls = re.subn(r"(?m)^URL=.*$", f"URL=file://{server}", text)
    text, lists = re.subn(r'(?ms)^FILES="\n.*?^"$', 'FILES="\n' + "\n".join(lines) + '\n"', text)
    text, sizes = re.subn(r"(?m)^UNPACKED_SIZE=.*$", "UNPACKED_SIZE=1000", text)
    assert (urls, lists, sizes) == (1, 1, 1)
    shutil.copy(DATA / "fetch_common.sh", tmp_path)
    script = tmp_path / name
    script.write_text(text)

    def run(answers, free=None, default=None):
        env = {k: v for k, v in os.environ.items() if k != "SHOGIDOJO_DATA_DIR"}
        if default:
            env["SHOGIDOJO_DATA_DIR"] = str(default)
        if free is not None:  # pretend that the disk has this many bytes left
            fake = tmp_path / "bin"
            fake.mkdir(exist_ok=True)
            (fake / "df").write_text(f"#!/bin/sh\necho Avail\necho {free}\n")
            (fake / "df").chmod(0o755)
            env["PATH"] = f"{fake}:{env['PATH']}"
        return subprocess.run(
            ["bash", str(script)], input=answers, env=env, capture_output=True, text=True, timeout=60
        )

    return run


@pytest.fixture
def fetch(tmp_path):
    return prepare(tmp_path, "fetch_shogi_suisho5_depth9.sh")


@pytest.fixture
def disk(tmp_path):
    path = tmp_path / "big disk"  # with a space, as mounted disks often have
    path.mkdir()
    return path


def files_in(disk):
    folder = disk / "shogi_suisho5_depth9"
    return {name: (folder / name).read_bytes() for name in CONTENT if (folder / name).exists()}


def test_asks_for_the_parent_folder_and_downloads(fetch, disk):
    result = fetch(f"{disk}\n")
    assert result.returncode == 0, result.stderr
    assert files_in(disk) == CONTENT
    assert f'export SHOGIDOJO_DATA_DIR="{disk}"' in result.stdout
    assert "already here" in fetch(f"{disk}\n").stdout


def test_an_empty_answer_uses_the_environment_variable(fetch, disk):
    assert fetch("\n", default=disk).returncode == 0
    assert files_in(disk) == CONTENT
    assert "no folder given" in fetch("\n").stderr


def test_a_missing_folder_is_not_created(fetch, tmp_path):
    result = fetch(f"{tmp_path}/not_mounted\n")
    assert result.returncode != 0 and "does not exist" in result.stderr
    assert not (tmp_path / "not_mounted").exists()


def test_too_little_space(fetch, disk):
    needed = sum(map(len, CONTENT.values()))
    result = fetch(f"{disk}\n", free=needed - 1)
    assert result.returncode != 0 and "not enough space" in result.stderr
    # Room for the download but not for unpacking: the user decides.
    assert fetch(f"{disk}\nn\n", free=needed).returncode != 0
    assert files_in(disk) == {}
    assert fetch(f"{disk}\ny\n", free=needed).returncode == 0
    assert files_in(disk) == CONTENT


def test_continues_a_partial_file_but_not_an_active_one(fetch, disk):
    folder = disk / "shogi_suisho5_depth9"
    folder.mkdir()
    part = folder / "shuffled.7z.001.part"
    part.write_bytes(CONTENT["shuffled.7z.001"][:3000])
    assert "Another download may be running" in fetch(f"{disk}\n").stderr
    old = time.time() - 120
    os.utime(part, (old, old))
    assert fetch(f"{disk}\n").returncode == 0
    assert files_in(disk) == CONTENT and not part.exists()


def test_a_damaged_file_is_removed(fetch, disk):
    folder = disk / "shogi_suisho5_depth9"
    folder.mkdir()
    part = folder / "shuffled.7z.001.part"
    part.write_bytes(b"x" * len(CONTENT["shuffled.7z.001"]))
    os.utime(part, (0, 0))
    result = fetch(f"{disk}\n")
    assert result.returncode != 0 and "damaged" in result.stderr
    assert not part.exists() and "shuffled.7z.001" not in files_in(disk)


def test_a_different_version_is_left_alone(fetch, disk):
    folder = disk / "shogi_suisho5_depth9"
    folder.mkdir()
    (folder / "shuffled.bin").write_bytes(b"something newer")
    result = fetch(f"{disk}\n")
    assert result.returncode != 0 and "another size" in result.stderr
    assert files_in(disk) == {**CONTENT, "shuffled.bin": b"something newer"}


def test_wdoor_goes_into_the_chosen_folder(tmp_path, disk):
    fetch = prepare(tmp_path, "fetch_wdoor.sh")
    assert fetch(f"{disk}\n", free=10**12).returncode == 0
    assert {name: (disk / name).read_bytes() for name in CONTENT} == CONTENT
    # Without an answer, the files go next to the script.
    assert fetch("\n", free=10**12).returncode == 0
    assert (tmp_path / "shuffled.bin").exists()


@pytest.mark.parametrize("name, count", [("fetch_shogi_suisho5_depth9.sh", 9), ("fetch_wdoor.sh", 16)])
def test_the_file_lists_are_well_formed(name, count):
    files = re.search(r'(?ms)^FILES="\n(.*?)^"$', (DATA / name).read_text()).group(1).splitlines()
    assert len(files) == count
    assert all(re.fullmatch(r"[0-9a-f]{64} [1-9]\d+ \S+", line) for line in files)
