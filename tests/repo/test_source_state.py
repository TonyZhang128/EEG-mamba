import json
import tarfile

from src.common.utils import env


def test_git_state_falls_back_to_source_state(tmp_path, monkeypatch):
    (tmp_path / ".source-state.json").write_text(
        json.dumps({"commit": "abc123", "dirty": True, "generated_at": "2026-12-02T00:00:00Z"})
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env, "_git", lambda *args: None)
    state = env.git_state()
    assert state["commit"] == "abc123"
    assert state["dirty"] is True
    assert state["source_state"] == "2026-12-02T00:00:00Z"


def test_snapshot_source_without_git(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "model.py").write_text("VALUE = 1\n")
    (tmp_path / ".source-state.json").write_text('{"commit": "abc123", "dirty": true}\n')
    monkeypatch.chdir(tmp_path)

    def no_git():
        raise OSError("git unavailable")

    monkeypatch.setattr(env, "_git_files", no_git)

    target = tmp_path / "source.tar.gz"
    env.snapshot_source(target)
    with tarfile.open(target) as archive:
        names = archive.getnames()
    assert "src/model.py" in names
    assert ".source-state.json" in names
