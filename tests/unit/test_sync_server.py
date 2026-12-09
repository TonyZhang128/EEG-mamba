import json

from tools import sync_server


def test_autodl_config_parses_section(tmp_path):
    config = tmp_path / "AGENTS.md"
    config.write_text(
        "# x\n\n## 5. AutoDL\n"
        "- instance_id: abc-123\n"
        "- ssh_alias: autodl-demo\n"
        "- data_dir: /root/autodl-tmp\n"
        "- idle_minutes: 15\n"
    )
    parsed = sync_server.autodl_config(config)
    assert parsed["instance_id"] == "abc-123"
    assert parsed["remote_root"] == "/root/autodl-tmp/eeg-mamba"


def test_manifest_is_stable_and_skips_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(sync_server, "ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("VALUE = 1\n")
    (tmp_path / "src" / "__pycache__").mkdir()
    (tmp_path / "src" / "__pycache__" / "a.pyc").write_bytes(b"cache")
    first = sync_server.manifest(("src",))
    second = sync_server.manifest(("src",))
    assert first == second
    assert [item["path"] for item in first] == ["src/a.py"]


def test_source_state_records_commit_and_dirty(tmp_path, monkeypatch):
    monkeypatch.setattr(sync_server, "ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("VALUE = 1\n")

    def fake_git(*args):
        if args[0] == "status":
            return " M src/a.py"
        if args[0] == "rev-parse" and args[1] == "HEAD":
            return "abc123"
        if args[0] == "rev-parse" and args[1] == "--abbrev-ref":
            return "dev"
        return None

    monkeypatch.setattr(sync_server, "git", fake_git)
    state = sync_server.write_source_state()
    written = json.loads((tmp_path / ".source-state.json").read_text())
    assert state["commit"] == "abc123"
    assert state["dirty"] is True
    assert written["dirty_files"] == [" M src/a.py"]


def test_run_files_exclude_weights_and_tensorboards(tmp_path, monkeypatch):
    monkeypatch.setattr(sync_server, "ROOT", tmp_path)
    run = tmp_path / "runs" / "run-1"
    (run / "s01" / "figures").mkdir(parents=True)
    (run / "tensorboards").mkdir()
    (run / "s01" / "figures" / "loss.png").write_bytes(b"png")
    (run / "s01" / "model.pt").write_bytes(b"weights")
    (run / "s01" / "history.csv").write_text("epoch,loss\n")
    (run / "s01" / "standardizer.npz").write_bytes(b"stats")
    (run / "tensorboards" / "event").write_bytes(b"tb")
    (run / "weights.json").write_text("{}")
    selected = {str(path.relative_to(run)) for path in sync_server.run_files("run-1")}
    assert selected == {"s01/figures/loss.png", "s01/history.csv", "s01/standardizer.npz"}
