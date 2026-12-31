"""The check that the clean-up skill makes before it deletes an unpacked folder."""

import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / ".claude/skills/compact-disk-usage/check_archive.py"
main = runpy.run_path(str(SCRIPT))["main"]

pytestmark = pytest.mark.skipif(shutil.which("7z") is None, reason="needs 7z")


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "wdoor" / "2026"
    (folder / "03" / "04").mkdir(parents=True)
    (folder / "03" / "04" / "game 1.csa").write_text("V2\n+7776FU\n")
    (folder / "game2.csa").write_text("V2\n+2726FU\n")
    (folder / "empty.csa").touch()
    return folder


def pack(folder, archive):
    command = ["7z", "a", str(archive), folder.name]
    subprocess.run(command, cwd=folder.parent, check=True, capture_output=True)
    return str(archive)


def test_accepts_an_archive_with_all_files(folder, tmp_path, capsys):
    archive = pack(folder, tmp_path / "all.7z")
    # The archive may contain more than the folder.
    (folder / "game2.csa").unlink()
    assert main([str(folder), archive]) == 0
    assert "contains all 2 files" in capsys.readouterr().out


def test_rejects_an_archive_with_the_right_name_but_old_contents(folder, tmp_path, capsys):
    archive = pack(folder, tmp_path / "wdoor2026.7z")
    (folder / "game3.csa").write_text("V2\n")
    assert main([str(folder), archive]) == 1
    assert "1 are missing and 0 are different, e.g. 2026/game3.csa" in capsys.readouterr().out


def test_rejects_changed_contents_of_the_same_size(folder, tmp_path, capsys):
    archive = pack(folder, tmp_path / "all.7z")
    (folder / "game2.csa").write_text("V2\n+2625FU\n")
    assert main([str(folder), archive]) == 1
    assert "0 are missing and 1 are different" in capsys.readouterr().out


def test_finds_the_complete_one_of_several_archives(folder, tmp_path, capsys):
    old = pack(folder, tmp_path / "old.7z")
    (folder / "game3.csa").write_text("V2\n")
    new = pack(folder, tmp_path / "new.7z")
    assert main([str(folder), old, new]) == 0
    assert f"COMPLETE: {new}" in capsys.readouterr().out


def test_an_empty_folder_proves_nothing(folder, tmp_path):
    archive = pack(folder, tmp_path / "all.7z")
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty"), archive]) == 1
