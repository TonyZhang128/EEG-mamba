from tools.guard_runs import check


def payload(tool, path):
    return {"tool_name": tool, "tool_input": {"file_path": str(path)}}


def test_blocks_overwriting_existing_run_file(tmp_path):
    target = tmp_path / "runs" / "run-1" / "summary.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}")
    code, message = check(payload("Write", target), root=tmp_path)
    assert code == 2
    assert "immutable" in message


def test_allows_new_run_file(tmp_path):
    target = tmp_path / "runs" / "run-2" / "summary.json"
    code, message = check(payload("Write", target), root=tmp_path)
    assert code == 0
    assert message == ""


def test_blocks_editing_existing_run_file(tmp_path):
    target = tmp_path / "runs" / "run-1" / "run.log"
    target.parent.mkdir(parents=True)
    target.write_text("log")
    code, _ = check(payload("Edit", target), root=tmp_path)
    assert code == 2


def test_ignores_paths_outside_runs(tmp_path):
    target = tmp_path / "docs" / "note.md"
    target.parent.mkdir()
    target.write_text("x")
    code, _ = check(payload("Write", target), root=tmp_path)
    assert code == 0


def test_ignores_non_file_tools(tmp_path):
    target = tmp_path / "runs" / "run-1" / "summary.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}")
    code, _ = check({"tool_name": "Bash", "tool_input": {"file_path": str(target)}}, root=tmp_path)
    assert code == 0


def bash(command):
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def test_blocks_removing_existing_run_dir(tmp_path):
    target = tmp_path / "runs" / "run-1"
    target.mkdir(parents=True)
    (target / "summary.json").write_text("{}")
    code, message = check(bash("rm -rf runs/run-1"), root=tmp_path)
    assert code == 2
    assert "immutable" in message


def test_blocks_removing_existing_run_file(tmp_path):
    target = tmp_path / "runs" / "run-1" / "summary.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}")
    code, _ = check(bash("rm runs/run-1/summary.json"), root=tmp_path)
    assert code == 2


def test_blocks_moving_run_artifact(tmp_path):
    target = tmp_path / "runs" / "run-1" / "run.log"
    target.parent.mkdir(parents=True)
    target.write_text("log")
    code, _ = check(bash("mv runs/run-1/run.log /tmp/elsewhere.log"), root=tmp_path)
    assert code == 2


def test_blocks_removing_run_glob(tmp_path):
    target = tmp_path / "runs" / "run-1"
    target.mkdir(parents=True)
    code, _ = check(bash("rm -rf runs/*"), root=tmp_path)
    assert code == 2


def test_allows_removing_missing_run_path(tmp_path):
    (tmp_path / "runs").mkdir()
    code, _ = check(bash("rm runs/does-not-exist"), root=tmp_path)
    assert code == 0


def test_allows_non_destructive_use_of_runs(tmp_path):
    target = tmp_path / "runs" / "run-1"
    target.mkdir(parents=True)
    code, _ = check(bash("rg summary runs/run-1"), root=tmp_path)
    assert code == 0
    code, _ = check(bash("echo 'rm runs/run-1'"), root=tmp_path)
    assert code == 0


def test_allows_removing_outside_runs(tmp_path):
    other = tmp_path / "tmp" / "x.log"
    other.parent.mkdir()
    other.write_text("x")
    code, _ = check(bash("rm tmp/x.log"), root=tmp_path)
    assert code == 0
