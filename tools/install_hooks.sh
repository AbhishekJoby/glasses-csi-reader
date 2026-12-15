#!/bin/sh
set -eu

repo_root=$(git rev-parse --show-toplevel)
hooks_path=$(git -C "$repo_root" rev-parse --git-path hooks)
case "$hooks_path" in
    /*|[A-Za-z]:/*|[A-Za-z]:\\*) hooks_dir="$hooks_path" ;;
    *) hooks_dir="$repo_root/$hooks_path" ;;
esac

mkdir -p "$hooks_dir"

cat <<'EOF' > "$hooks_dir/pre-commit"
#!/bin/sh
set -eu
find_python() {
    for candidate in python3 python; do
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
PY_CMD=$(find_python)
exec $PY_CMD tools/repo_guard.py
EOF

cat <<'EOF' > "$hooks_dir/pre-push"
#!/bin/sh
set -eu
find_python() {
    for candidate in python3 python; do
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
PY_CMD=$(find_python)
exec $PY_CMD tools/repo_guard.py --pre-push
EOF

chmod +x "$hooks_dir/pre-commit" "$hooks_dir/pre-push"
echo "Installed git hooks in $hooks_dir (pre-commit, pre-push)."
