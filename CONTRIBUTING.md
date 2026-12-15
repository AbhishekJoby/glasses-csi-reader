# Contributing to glasses-csi-reader

This repository is **public**. Both human contributors and AI agents must follow these rules so raw CSI recordings, licensed datasets, model checkpoints, and secrets never enter git history.

## Golden Rules

1. **Never commit data, checkpoints, recordings, or secrets.**
   - Do not stage or commit `.h5`, `.hdf5`, `.pth`, `.pt`, `.ckpt`, `.npz`, `.npy`, `.zip`, `.7z`, `.tar`, `.gz`, `.pkl`, `.onnx`, or `.csv` files over 1 MB, or any file over 5 MB.
   - Do not commit folders such as `abhiram_export/`, `export_v2/`, `csi_bench/`, `Esp_Training_Data_Sample/`, `sub_Human/`, or `checkpoints/`.
   - **CSI-Bench licence:** CSI-Bench is licensed under **CC BY-NC-ND 4.0**. Never upload or redistribute its data, metadata, or split indexes to this public repository.
   - **Secrets:** Never commit GitHub tokens, Telegram bot tokens, private keys, AWS keys, webhook URLs, or passwords. Keep runtime secrets in environment variables referenced by local untracked configs (e.g., `alerts.toml`).
2. **Branch naming and pull requests.**
   - Branch from the task's base branch (for example `feature/dataset-export`) using `feature/t<number>-<short-name>` (e.g., `feature/t14-guard`).
   - **Never push directly to `main`.** Open a pull request into the target branch specified by your task.
   - Keep changes strictly within the task scope; leave upstream `csiread` files (`visualization.py`, `examples/`) untouched unless explicitly tasked.
3. **Small commits and tests.**
   - Commit logical units separately and run tests after each commit.

## Install Git Hooks

Install the local `pre-commit` and `pre-push` safety hooks right after cloning:

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\tools\install_hooks.ps1
  ```
- **Linux / macOS / Git Bash:**
  ```sh
  sh tools/install_hooks.sh
  ```

`pre-commit` checks staged files before every commit; `pre-push` checks all commits in the pushed range before sending them to the remote.

## Run the Safety Guard Manually

Check staged changes:

```sh
python tools/repo_guard.py
```

Check the entire working tree (also run by GitHub Actions in `.github/workflows/guard.yml`):

```sh
python tools/repo_guard.py --all
```

Deliberate exceptions (such as `samples/esp32s3_raw.log`) are listed one repo-relative path or glob per line in `tools/repo_guard_allow.txt`. Do not add secrets, checkpoints, or dataset directories to the allow-list.

## Run the Test Suite

Install dev/test dependencies (`pytest`, `pyserial`, plus `numpy`, `scipy`, `matplotlib`, `h5py`) and run:

```sh
python -m pytest
```
