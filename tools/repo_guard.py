"""Repository safety guard for staged files, working tree, and pushed commits.

Blocks accidental commits of datasets, model checkpoints, archives, large files,
restricted directories, and secrets. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, Sequence

MAX_CSV_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB

ALWAYS_FORBIDDEN_EXTENSIONS = frozenset(
    {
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
    }
)
SIZE_LIMITED_EXTENSIONS = {".csv": MAX_CSV_BYTES}

FORBIDDEN_PATH_TERMS = (
    "abhiram_export",
    "export_v2",
    "csi_bench",
    "esp_training_data_sample",
    "sub_human",
    "checkpoints",
)

DEFAULT_ALLOW_FILE = Path("tools") / "repo_guard_allow.txt"

# Construct secret regex prefixes dynamically so this source file never matches itself.
_GHP_PREFIX = "ghp" + "_"
_GH_PAT_PREFIX = "github_pat" + "_"
_BEGIN_MARKER = "BEGIN "
_PRIVATE_KEY_MARKER = "PRIVATE " + "KEY"
_AWS_PREFIXES = ("AK" + "IA", "AS" + "IA")

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub classic token", re.compile(rf"\b{_GHP_PREFIX}[A-Za-z0-9]{{12,}}\b")),
    ("GitHub fine-grained token", re.compile(rf"\b{_GH_PAT_PREFIX}[A-Za-z0-9_]{{12,}}\b")),
    ("Telegram bot token", re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{25,}\b")),
    (
        "Private key block",
        re.compile(rf"{_BEGIN_MARKER}(?:[A-Z0-9]+ )?{_PRIVATE_KEY_MARKER}"),
    ),
    ("AWS access key ID", re.compile(rf"\b(?:{'|'.join(_AWS_PREFIXES)})[0-9A-Z]{{16}}\b")),
)

ASSIGNMENT_SECRET_RE = re.compile(
    r"""(?i)\b([a-z0-9_]*(?:token|secret|password|passwd|webhook)[a-z0-9_]*)\b\s*[:=]\s*(['"])([^\r\n'"]{16,})\2"""
)
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")
PLACEHOLDER_RE = re.compile(r"^(?:<[^>]+>|\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*)$")


@dataclass(frozen=True)
class Violation:
    """A single policy violation detected by the repository guard."""

    path: str
    reason: str
    commit: str | None = None

    def format(self) -> str:
        prefix = f"[{self.commit[:8]}] " if self.commit else ""
        return f"{prefix}{self.path}: {self.reason}"


def _run_git(
    repo_root: Path, args: Sequence[str], *, check: bool = True, stdin_text: str | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        input=stdin_text.encode("utf-8") if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def normalize_rel_path(path: str | Path) -> str:
    """Normalize a path to forward-slash repo-relative form."""
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def load_allow_patterns(allow_file: Path | None) -> list[str]:
    """Load allow-list patterns from disk if the allow-list file exists."""
    if allow_file is None or not allow_file.is_file():
        return []
    patterns: list[str] = []
    for raw_line in allow_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(normalize_rel_path(line))
    return patterns


def is_allow_listed(rel_path: str, allow_patterns: Sequence[str]) -> bool:
    """Return True when rel_path matches any entry in allow_patterns."""
    normalized = normalize_rel_path(rel_path)
    return any(
        normalized == pattern or fnmatch.fnmatchcase(normalized, pattern)
        for pattern in allow_patterns
    )


def _is_binary_bytes(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _is_non_secret_placeholder(var_name: str, value: str) -> bool:
    if var_name.lower().endswith("_env"):
        return True
    stripped = value.strip()
    if ENV_NAME_RE.match(stripped) or PLACEHOLDER_RE.match(stripped):
        return True
    return False


def scan_text_for_secrets(rel_path: str, text: str, commit: str | None = None) -> list[Violation]:
    """Scan decoded text lines for secret patterns without echoing secret values."""
    violations: list[Violation] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        matched_pattern = False
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                violations.append(
                    Violation(
                        path=rel_path,
                        reason=f"possible {label} on line {line_no}",
                        commit=commit,
                    )
                )
                matched_pattern = True
                break
        if matched_pattern:
            continue
        for match in ASSIGNMENT_SECRET_RE.finditer(line):
            var_name, _, value = match.groups()
            if _is_non_secret_placeholder(var_name, value):
                continue
            violations.append(
                Violation(
                    path=rel_path,
                    reason=(
                        f"long secret-like string assigned to '{var_name}' on line {line_no}"
                    ),
                    commit=commit,
                )
            )
            break
    return violations


def check_entry(
    rel_path: str,
    size_bytes: int,
    read_content: callable,
    allow_patterns: Sequence[str],
    commit: str | None = None,
) -> list[Violation]:
    """Evaluate a single file/blob entry against all guard rules."""
    normalized = normalize_rel_path(rel_path)
    if is_allow_listed(normalized, allow_patterns):
        return []

    violations: list[Violation] = []
    lower_path = normalized.lower()
    suffix = Path(lower_path).suffix

    for term in FORBIDDEN_PATH_TERMS:
        if term in lower_path:
            violations.append(
                Violation(
                    path=normalized,
                    reason=f"forbidden path component '{term}'",
                    commit=commit,
                )
            )
            break

    if suffix in ALWAYS_FORBIDDEN_EXTENSIONS:
        violations.append(
            Violation(
                path=normalized,
                reason=f"forbidden file extension '{suffix}'",
                commit=commit,
            )
        )
    elif suffix in SIZE_LIMITED_EXTENSIONS:
        limit = SIZE_LIMITED_EXTENSIONS[suffix]
        if size_bytes > limit:
            violations.append(
                Violation(
                    path=normalized,
                    reason=f"'{suffix}' file exceeds 1 MB ({size_bytes} > {limit} bytes)",
                    commit=commit,
                )
            )

    if size_bytes > MAX_FILE_BYTES:
        violations.append(
            Violation(
                path=normalized,
                reason=f"file exceeds 5 MB ({size_bytes} > {MAX_FILE_BYTES} bytes)",
                commit=commit,
            )
        )
        return violations

    raw = read_content()
    if raw and not _is_binary_bytes(raw):
        text = raw.decode("utf-8", errors="replace")
        violations.extend(scan_text_for_secrets(normalized, text, commit=commit))

    return violations


def _split_nul(raw: bytes) -> list[str]:
    if not raw:
        return []
    return [item.decode("utf-8", errors="surrogateescape") for item in raw.split(b"\x00") if item]


def scan_staged(repo_root: Path, allow_patterns: Sequence[str]) -> list[Violation]:
    """Scan files currently staged in the git index."""
    proc = _run_git(
        repo_root,
        ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        check=True,
    )
    violations: list[Violation] = []
    for rel_path in _split_nul(proc.stdout):
        norm = normalize_rel_path(rel_path)
        size_proc = _run_git(repo_root, ["cat-file", "-s", f":{norm}"], check=False)
        if size_proc.returncode == 0:
            size_bytes = int(size_proc.stdout.decode("ascii").strip())

            def _read_blob(p: str = norm) -> bytes:
                return _run_git(repo_root, ["cat-file", "-p", f":{p}"], check=True).stdout

            violations.extend(
                check_entry(norm, size_bytes, _read_blob, allow_patterns)
            )
        else:
            disk_path = repo_root / norm
            if disk_path.is_file():
                violations.extend(
                    check_entry(
                        norm,
                        disk_path.stat().st_size,
                        disk_path.read_bytes,
                        allow_patterns,
                    )
                )
    return violations


def _iter_tree_paths(repo_root: Path) -> Iterable[str]:
    git_proc = _run_git(
        repo_root,
        ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=False,
    )
    if git_proc.returncode == 0:
        for rel_path in _split_nul(git_proc.stdout):
            yield normalize_rel_path(rel_path)
        return

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for filename in filenames:
            full = Path(dirpath) / filename
            yield normalize_rel_path(full.relative_to(repo_root))


def scan_all(repo_root: Path, allow_patterns: Sequence[str]) -> list[Violation]:
    """Scan all tracked and non-ignored files in the repository tree."""
    violations: list[Violation] = []
    for rel_path in sorted(set(_iter_tree_paths(repo_root))):
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        violations.extend(
            check_entry(
                rel_path,
                full_path.stat().st_size,
                full_path.read_bytes,
                allow_patterns,
            )
        )
    return violations


def _commits_in_range(repo_root: Path, revspec: str) -> list[str]:
    proc = _run_git(repo_root, ["rev-list", revspec], check=True)
    return [line.strip() for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]


def scan_commits(
    repo_root: Path, commits: Sequence[str], allow_patterns: Sequence[str]
) -> list[Violation]:
    """Scan every file added or modified across the specified commits."""
    violations: list[Violation] = []
    seen_commits: set[str] = set()
    for commit in commits:
        if commit in seen_commits:
            continue
        seen_commits.add(commit)
        files_proc = _run_git(
            repo_root,
            ["diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "--diff-filter=ACMR", "-z", commit],
            check=True,
        )
        for rel_path in _split_nul(files_proc.stdout):
            norm = normalize_rel_path(rel_path)
            size_proc = _run_git(
                repo_root, ["cat-file", "-s", f"{commit}:{norm}"], check=False
            )
            if size_proc.returncode != 0:
                continue
            size_bytes = int(size_proc.stdout.decode("ascii").strip())

            def _read_commit_blob(c: str = commit, p: str = norm) -> bytes:
                return _run_git(repo_root, ["cat-file", "-p", f"{c}:{p}"], check=True).stdout

            violations.extend(
                check_entry(norm, size_bytes, _read_commit_blob, allow_patterns, commit=commit)
            )
    return violations


def scan_pre_push(
    repo_root: Path, stdin_lines: Iterable[str], allow_patterns: Sequence[str]
) -> list[Violation]:
    """Parse git pre-push stdin lines and scan all commits being pushed."""
    zero_sha = "0" * 40
    commits: list[str] = []
    for raw_line in stdin_lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            continue
        _, local_sha, _, remote_sha = parts
        if local_sha == zero_sha:
            continue
        if remote_sha == zero_sha:
            proc = _run_git(
                repo_root, ["rev-list", local_sha, "--not", "--remotes"], check=False
            )
            if proc.returncode == 0:
                found = [
                    c.strip() for c in proc.stdout.decode("utf-8").splitlines() if c.strip()
                ]
                commits.extend(found)
            else:
                commits.extend(_commits_in_range(repo_root, local_sha))
        else:
            commits.extend(_commits_in_range(repo_root, f"{remote_sha}..{local_sha}"))
    return scan_commits(repo_root, commits, allow_patterns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Block data files, checkpoints, archives, restricted paths, and secrets."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="Scan all tracked and non-ignored files in the repository tree.",
    )
    mode.add_argument(
        "--commits",
        metavar="REVSPEC",
        help="Scan files touched by commits in REVSPEC (e.g. origin/main..HEAD).",
    )
    mode.add_argument(
        "--pre-push",
        action="store_true",
        help="Read git pre-push ref updates from stdin and scan commits being pushed.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (default: git top-level or current directory).",
    )
    parser.add_argument(
        "--allow-file",
        type=Path,
        default=None,
        help="Path to allow-list file (default: <repo-root>/tools/repo_guard_allow.txt).",
    )
    return parser


def resolve_repo_root(explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        return explicit_root.resolve()
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode == 0:
        return Path(proc.stdout.decode("utf-8").strip()).resolve()
    return Path.cwd().resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = resolve_repo_root(args.repo_root)
    allow_path = args.allow_file if args.allow_file is not None else repo_root / DEFAULT_ALLOW_FILE
    allow_patterns = load_allow_patterns(allow_path)

    if args.all:
        violations = scan_all(repo_root, allow_patterns)
    elif args.commits:
        commits = _commits_in_range(repo_root, args.commits)
        violations = scan_commits(repo_root, commits, allow_patterns)
    elif args.pre_push:
        violations = scan_pre_push(repo_root, sys.stdin, allow_patterns)
    else:
        violations = scan_staged(repo_root, allow_patterns)

    if violations:
        print("repo_guard FAILED — blocked potential data, checkpoint, or secret leak:", file=sys.stderr)
        for v in violations:
            print(f"  - {v.format()}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
