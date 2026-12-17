# Copyright 2026 GaiaLogic, Unipessoal Lda.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automated open-source licensing, attribution, and zero-leak hygiene audit tests.

Ensures the standalone Bartleby 2.0 repository:
    1. Contains valid Apache-2.0 `LICENSE` and `NOTICE` files attributed solely to
       `GaiaLogic, Unipessoal Lda.` and linking `https://github.com/Evercursion/bartleby-os`.
    2. Contains ZERO personal contributor names, local workstation paths, or legacy
       internal development identifiers across all text files, `.safetensors` binary
       headers, and Git commit history (when `.git` is present).
    3. Keeps every bundled artifact file well below GitHub's 100 MB non-LFS limit.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden case-insensitive substrings encoded in hex so not even this test file
# embeds personal names, workstation paths, or internal workspace identifiers.
_FORBIDDEN_HEX_PATTERNS: Tuple[str, ...] = (
    "73696d6f6e",              # personal first name
    "686567656c",              # surname / internal project prefix
    "686162696261",            # personal name
    "73617268616e",            # personal surname
    "6d6f7274657a61",          # personal name
    "7368616872657a617965",    # personal surname
    "6b6f6c6a61",              # personal name
    "7363686e6569646572",      # personal surname
    "6d6f727279",              # nickname
    "74726164656f66665f6a6576",# legacy internal package name
    "74726164656f66666a6576",  # legacy internal repo name
    "2f686f6d652f",            # Linux home path prefix
    "2f75736572732f",          # macOS/Windows users path prefix
    "637572736f722f",          # local workspace parent directory
    "636f727075735f7631",      # internal dataset tag 1
    "636f727075735f7632",      # internal dataset tag 2
    "636f6e7665726765645f",    # internal training checkpoint tag
    "323631312e3336363930",    # preprint identifier carrying personal author list
)

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "build", "dist"}


def _decoded_forbidden_tokens() -> Tuple[str, ...]:
    return tuple(bytes.fromhex(h).decode("utf-8") for h in _FORBIDDEN_HEX_PATTERNS)


def test_apache_license_and_gaialogic_attribution() -> None:
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "GaiaLogic, Unipessoal Lda." in license_text
    assert "GaiaLogic, Unipessoal Lda." in notice_text
    assert "https://github.com/Evercursion/bartleby-os" in notice_text
    assert "https://github.com/Evercursion/bartleby-os" in readme_text
    assert "GaiaLogic, Unipessoal Lda." in pyproject_text


def test_all_python_files_carry_apache_gaialogic_header() -> None:
    py_files = list((REPO_ROOT / "bartleby").rglob("*.py")) + list(
        (REPO_ROOT / "tests").rglob("*.py")
    )
    assert len(py_files) >= 10
    for py_path in py_files:
        head = py_path.read_text(encoding="utf-8")[:400]
        assert "Copyright 2026 GaiaLogic, Unipessoal Lda." in head, f"Missing header in {py_path}"
        assert "Apache License, Version 2.0" in head, f"Missing Apache header in {py_path}"


def test_zero_personal_names_or_internal_paths_across_all_files() -> None:
    forbidden = _decoded_forbidden_tokens()

    for path in REPO_ROOT.rglob("*"):
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file():
            continue

        rel = path.relative_to(REPO_ROOT)
        size_mb = path.stat().st_size / (1024 * 1024)
        assert size_mb < 95.0, f"File {rel} ({size_mb:.1f} MB) exceeds GitHub 100 MB non-LFS limit"

        if path.suffix == ".safetensors":
            with path.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header_raw = handle.read(header_len).decode("utf-8")
            header_json = json.loads(header_raw)
            assert header_json.get("__metadata__") is None, (
                f"Unexpected embedded __metadata__ in {rel}: {header_json.get('__metadata__')}"
            )
            lowered = header_raw.lower()
        else:
            lowered = path.read_text(encoding="utf-8").lower()

        for token in forbidden:
            assert token not in lowered, f"Forbidden leak pattern found in {rel}"


def test_git_commit_history_hygiene_if_initialized() -> None:
    git_dir = REPO_ROOT / ".git"
    if not git_dir.exists():
        return

    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "log", "--format=%an <%ae>%n%cn <%ce>%n%B"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return

    log_lower = proc.stdout.lower()
    for token in _decoded_forbidden_tokens():
        assert token not in log_lower, "Forbidden personal/internal token found in Git commit metadata"
