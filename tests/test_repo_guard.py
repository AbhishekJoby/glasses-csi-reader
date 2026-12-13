"""Tests for tools/repo_guard.py using temporary git repositories."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from tools import repo_guard


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "tools").mkdir()
    (repo / "tools" / "repo_guard_allow.txt").write_text(
        "# allow-list\nsamples/esp32s3_raw.log\n", encoding="utf-8"
    )
    (repo / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return repo


def _run_guard(
    repo: Path, *extra_args: str, stdin_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    script = Path(repo_guard.__file__).resolve()
    return subprocess.run(
        [sys.executable, str(script), "--repo-root", str(repo), *extra_args],
        cwd=str(repo),
        input=stdin_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def test_allows_normal_source_and_config_placeholders(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "app.py").write_text(
        "import os\n"
        "token_env = 'SILKROAD_BOT_TOKEN'\n"
        "webhook = '<SET_ME_IN_ENV>'\n"
        "def add(a, b):\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    _git(repo, "add", "app.py")

    staged = _run_guard(repo)
    assert staged.returncode == 0, staged.stderr

    full = _run_guard(repo, "--all")
    assert full.returncode == 0, full.stderr


@pytest.mark.parametrize(
    "ext",
    [
        ".h5",
        ".hdf5",
        ".pth",
        ".pt",
        ".ckpt",
        ".npz",
        ".npy",
        ".zip",
        ".7z",
        ".tar",
        ".gz",
        ".pkl",
        ".onnx",
    ],
)
def test_blocks_forbidden_extensions_staged_and_all(tmp_path: Path, ext: str) -> None:
    repo = _init_repo(tmp_path)
    rel = f"artifact{ext}"
    (repo / rel).write_bytes(b"dummy payload")
    _git(repo, "add", rel)

    staged = _run_guard(repo)
    assert staged.returncode != 0
    assert rel in staged.stderr

    full = _run_guard(repo, "--all")
    assert full.returncode != 0
    assert rel in full.stderr


def test_csv_size_limit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    small_csv = repo / "small.csv"
    small_csv.write_text("col1,col2\n1,2\n", encoding="utf-8")
    _git(repo, "add", "small.csv")
    assert _run_guard(repo).returncode == 0

    big_csv = repo / "large.csv"
    big_csv.write_bytes(b"a" * (repo_guard.MAX_CSV_BYTES + 1))
    _git(repo, "add", "large.csv")
    res = _run_guard(repo)
    assert res.returncode != 0
    assert "large.csv" in res.stderr


def test_blocks_any_file_over_5mb(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    big_log = repo / "huge.log"
    big_log.write_bytes(b"x" * (repo_guard.MAX_FILE_BYTES + 1))
    _git(repo, "add", "huge.log")

    res = _run_guard(repo)
    assert res.returncode != 0
    assert "huge.log" in res.stderr


@pytest.mark.parametrize(
    "folder",
    [
        "abhiram_export",
        "export_v2",
        "csi_bench",
        "Esp_Training_Data_Sample",
        "sub_Human",
        "checkpoints",
    ],
)
def test_blocks_forbidden_path_components(tmp_path: Path, folder: str) -> None:
    repo = _init_repo(tmp_path)
    target = repo / folder / "notes.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("hello\n", encoding="utf-8")
    rel = f"{folder}/notes.txt"
    _git(repo, "add", rel)

    res = _run_guard(repo)
    assert res.returncode != 0
    assert rel in res.stderr


def _fake_secret_cases() -> list[tuple[str, str]]:
    ghp = "ghp" + "_" + ("A1b2C3d4E5f6G7h8I9j0" * 1)
    gh_pat = "github_pat" + "_" + "11ABCDEFG_0123456789abcdef"
    tg = "123456789:" + "AA" + "FakeBotTokenChars0123456789abcdef"
    pem = "-----BEGIN " + "PRIVATE " + "KEY-----\nFAKE\n-----END " + "PRIVATE " + "KEY-----"
    aws = "AK" + "IA" + "0123456789ABCDEF"
    return [
        ("gh_classic.py", f'k = "{ghp}"\n'),
        ("gh_pat.py", f'k = "{gh_pat}"\n'),
        ("telegram.py", f'tg = "{tg}"\n'),
        ("key.pem", f"{pem}\n"),
        ("aws.env", f"AWS_ACCESS_KEY_ID={aws}\n"),
        ("assign_token.py", "api_" + 'token = "fake_long_token_' + 'value_123456"\n'),
        ("assign_secret.py", "client_" + 'secret = "fake_long_secret_' + 'value_123456"\n'),
        ("assign_password.py", "db_" + 'password = "fake_long_password_' + 'value_123"\n'),
        (
            "assign_webhook.toml",
            "web" + 'hook = "https://example.invalid/hooks/' + 'abc123456789"\n',
        ),
    ]


@pytest.mark.parametrize(("filename", "content"), _fake_secret_cases())
def test_blocks_secret_patterns(tmp_path: Path, filename: str, content: str) -> None:
    repo = _init_repo(tmp_path)
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)

    res = _run_guard(repo)
    assert res.returncode != 0
    assert filename in res.stderr


def test_allows_allow_listed_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    sample = repo / "samples" / "esp32s3_raw.log"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_bytes(b"CSI_DATA," * 700_000)  # > 5 MB if not allow-listed
    _git(repo, "add", "samples/esp32s3_raw.log")

    assert _run_guard(repo).returncode == 0
    assert _run_guard(repo, "--all").returncode == 0


def test_pre_push_catches_violation_in_earlier_commit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()

    # Commit 1 adds a forbidden checkpoint, Commit 2 deletes it.
    (repo / "model.pth").write_bytes(b"weights")
    _git(repo, "add", "model.pth")
    _git(repo, "commit", "-m", "add weights")
    _git(repo, "rm", "model.pth")
    _git(repo, "commit", "-m", "remove weights")
    head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()

    # Working tree is clean under --all, but --pre-push inspects the pushed commits.
    assert _run_guard(repo, "--all").returncode == 0
    pre_push = _run_guard(
        repo,
        "--pre-push",
        stdin_text=f"refs/heads/main {head_sha} refs/heads/main {base_sha}\n",
    )
    assert pre_push.returncode != 0
    assert "model.pth" in pre_push.stderr


def test_binary_file_under_limit_does_not_fail_secret_scan(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "preview.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    _git(repo, "add", "preview.png")
    assert _run_guard(repo).returncode == 0
