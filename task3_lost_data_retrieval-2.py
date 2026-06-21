"""
Task 3: Lost Data Retrieval (Safe Simulation)
------------------------------------------------
Description:
    This script simulates accidental file deletion and recovery inside a
    controlled, local test environment using only the Python standard
    library. It does NOT perform low-level forensic recovery on real disks
    or other people's devices. Instead, it demonstrates the core concepts
    behind data recovery that a security analyst relies on:

        1. Metadata cataloguing  (what existed, and where)
        2. Backup creation       (a safe copy to recover from)
        3. Simulated data loss   (accidental deletion)
        4. Restoration           (copying from backup)
        5. Integrity verification (SHA-256 hash comparison)

Usage:
    python task3_lost_data_retrieval.py

Output:
    A "recovery_lab" folder is created in the current directory containing:
        original_files/    - the working files
        .backup_store/      - hidden backup copies
        recovered_files/    - files restored after simulated deletion
        file_catalog.json   - metadata + hashes recorded before deletion
        recovery_results.json - integrity verification results
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path("recovery_lab")
ORIGINAL_DIR = BASE_DIR / "original_files"
BACKUP_DIR = BASE_DIR / ".backup_store"
RECOVERED_DIR = BASE_DIR / "recovered_files"
CATALOG_FILE = BASE_DIR / "file_catalog.json"
RESULTS_FILE = BASE_DIR / "recovery_results.json"


def ensure_directories() -> None:
    """Create the lab directory structure if it does not already exist."""
    for directory in (BASE_DIR, ORIGINAL_DIR, BACKUP_DIR, RECOVERED_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def sha256_file(file_path: Path) -> str:
    """Compute the SHA-256 hash of a file, reading it in 4 KB chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_sample_files() -> list[Path]:
    """Create a small set of sample files that represent user data."""
    samples = {
        "report1.txt": "This is an internship report draft for Cyber Security Task 3.\n",
        "notes.txt": "These notes describe data loss, deletion, and recovery basics.\n",
        "client_data.csv": "id,name,status\n1,Ali,active\n2,Sara,inactive\n3,John,active\n",
    }

    created_files = []
    for filename, content in samples.items():
        file_path = ORIGINAL_DIR / filename
        file_path.write_text(content, encoding="utf-8")
        created_files.append(file_path)

    return created_files


def create_catalog_and_backup(files: list[Path]) -> dict:
    """Record metadata + hash for each file, then copy it into the backup store."""
    catalog = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": [],
    }

    for file_path in files:
        backup_path = BACKUP_DIR / file_path.name
        shutil.copy2(file_path, backup_path)

        catalog["files"].append(
            {
                "filename": file_path.name,
                "original_path": str(file_path),
                "backup_path": str(backup_path),
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
        )

    CATALOG_FILE.write_text(json.dumps(catalog, indent=4), encoding="utf-8")
    return catalog


def simulate_deletion(filenames: list[str]) -> None:
    """Delete the named files from the original (active) folder."""
    for filename in filenames:
        file_path = ORIGINAL_DIR / filename
        if file_path.exists():
            file_path.unlink()
            print(f"[DELETED]  {filename}")
        else:
            print(f"[SKIPPED]  {filename} not found")


def restore_files() -> list[dict]:
    """Restore every catalogued file from backup and verify its hash."""
    if not CATALOG_FILE.exists():
        raise FileNotFoundError("Catalog file not found. Run the backup phase first.")

    catalog = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    results = []

    for item in catalog["files"]:
        backup_path = Path(item["backup_path"])
        restored_path = RECOVERED_DIR / item["filename"]

        if backup_path.exists():
            shutil.copy2(backup_path, restored_path)
            restored_hash = sha256_file(restored_path)
            integrity_ok = restored_hash == item["sha256"]

            results.append(
                {
                    "filename": item["filename"],
                    "restored_to": str(restored_path),
                    "expected_hash": item["sha256"],
                    "restored_hash": restored_hash,
                    "integrity_ok": integrity_ok,
                }
            )
            print(f"[RESTORED] {item['filename']} | Integrity OK: {integrity_ok}")
        else:
            results.append(
                {
                    "filename": item["filename"],
                    "restored_to": None,
                    "expected_hash": item["sha256"],
                    "restored_hash": None,
                    "integrity_ok": False,
                }
            )
            print(f"[FAILED]   Backup missing for {item['filename']}")

    return results


def save_recovery_report(results: list[dict]) -> None:
    """Persist the recovery outcome to a JSON report."""
    RESULTS_FILE.write_text(
        json.dumps(
            {"generated_at": datetime.now(timezone.utc).isoformat(), "results": results},
            indent=4,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED]    Recovery report -> {RESULTS_FILE}")


def main() -> None:
    print("=== Task 3: Lost Data Retrieval Simulation ===")

    print("\n[1] Preparing lab directories...")
    ensure_directories()

    print("[2] Creating sample files...")
    files = create_sample_files()

    print("[3] Cataloguing metadata and creating backups...")
    create_catalog_and_backup(files)

    print("[4] Simulating accidental deletion...")
    simulate_deletion(["report1.txt", "client_data.csv"])

    print("[5] Restoring files from backup...")
    results = restore_files()

    print("[6] Saving recovery report...")
    save_recovery_report(results)

    print(f"\nCompleted successfully. Workspace: {BASE_DIR.resolve()}")


if __name__ == "__main__":
    main()
