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
