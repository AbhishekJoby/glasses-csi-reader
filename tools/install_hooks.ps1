$ErrorActionPreference = "Stop"

$repoRoot = (git rev-parse --show-toplevel).Trim()
if (-not $repoRoot) {
    throw "Not inside a git repository."
}

$hooksPathRaw = (git -C $repoRoot rev-parse --git-path hooks).Trim()
if ([System.IO.Path]::IsPathRooted($hooksPathRaw)) {
    $hooksDir = $hooksPathRaw
} else {
    $hooksDir = Join-Path $repoRoot $hooksPathRaw
}
New-Item -ItemType Directory -Path $hooksDir -Force | Out-Null

$pythonResolve = @'
find_python() {
    for candidate in python python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done
    if command -v py >/dev/null 2>&1 && py -3 -c "import sys" >/dev/null 2>&1; then
        echo "py -3"
        return 0
    fi
    echo "repo_guard: no working Python interpreter found in PATH." >&2
    return 1
}
'@

$preCommit = @"
#!/bin/sh
set -eu
$pythonResolve
PY_CMD=`$(find_python)
exec `$PY_CMD tools/repo_guard.py
"@ -replace "`r`n", "`n"

$prePush = @"
#!/bin/sh
set -eu
$pythonResolve
PY_CMD=`$(find_python)
exec `$PY_CMD tools/repo_guard.py --pre-push
"@ -replace "`r`n", "`n"

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$preCommitPath = Join-Path $hooksDir "pre-commit"
$prePushPath = Join-Path $hooksDir "pre-push"

[System.IO.File]::WriteAllText($preCommitPath, $preCommit + "`n", $utf8NoBom)
[System.IO.File]::WriteAllText($prePushPath, $prePush + "`n", $utf8NoBom)

Write-Host "Installed git hooks in $hooksDir (pre-commit, pre-push)."
