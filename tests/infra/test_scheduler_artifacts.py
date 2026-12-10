from __future__ import annotations

from pathlib import Path

from src.common.scheduler.artifacts import build_manifest, verify_manifest, write_manifest


def test_manifest_roundtrip_and_verification(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    sub = root / "sub"
    sub.mkdir()
    (sub / "b.bin").write_bytes(b"beta")

    files = build_manifest(root)
    assert set(files) == {"a.txt", "sub/b.bin"}
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, root, files)

    result = verify_manifest(manifest_path, root)
    assert result == {"ok": True, "checked": 2, "missing": [], "mismatched": []}

    (root / "a.txt").write_text("changed", encoding="utf-8")
    (sub / "b.bin").unlink()
    result = verify_manifest(manifest_path, root)
    assert not result["ok"]
    assert result["missing"] == ["sub/b.bin"]
    assert result["mismatched"][0]["path"] == "a.txt"


def test_build_manifest_skips_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    (root / "real.txt").write_text("x", encoding="utf-8")
    (root / "link.txt").symlink_to(root / "real.txt")

    assert set(build_manifest(root)) == {"real.txt"}
