import json

from tools import check_docs, new_record


def agent_root(tmp_path):
    (tmp_path / "AGENTS.md").write_text("# 规则\n\n见 [protocol](docs/01_benchmark/README.md)。\n")
    (tmp_path / "CLAUDE.md").write_text("@AGENTS.md\n@.autodl/autodl.local.md\n")
    docs = tmp_path / "docs"
    docs.mkdir()
    benchmark = docs / "01_benchmark"
    benchmark.mkdir()
    (benchmark / "README.md").write_text("# Protocol\n")
    settings = {
        "permissions": {"ask": list(check_docs.REQUIRED_ASKS), "deny": []},
        "hooks": {
            "PreToolUse": [
                {"matcher": "Write", "hooks": [{"command": "python -m tools.guard_runs"}]}
            ]
        },
    }
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/settings.json").write_text(json.dumps(settings))
    for name in check_docs.REQUIRED_SKILLS:
        skill = tmp_path / f".claude/skills/{name}"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: demo skill\n---\n"
        )
    return tmp_path


def test_links_resolve_and_code_fences_are_ignored(tmp_path):
    (tmp_path / "a.md").write_text("[ok](b.md)\n```\n[bad](missing.md)\n```\n")
    (tmp_path / "b.md").write_text("# b\n")
    assert check_docs.check_links(tmp_path) == []

    (tmp_path / "a.md").write_text("[bad](missing.md)\n")
    assert "broken link" in check_docs.check_links(tmp_path)[0]


def test_links_into_runs_are_skipped(tmp_path):
    (tmp_path / "a.md").write_text("[run](runs/x/summary.json)\n")
    assert check_docs.check_links(tmp_path) == []


def test_benchmark_heading_anchors_are_checked(tmp_path):
    benchmark = tmp_path / "docs" / "01_benchmark"
    benchmark.mkdir(parents=True)
    article = benchmark / "01_datasets.md"
    article.write_text("# 数据集\n\n## 1. 数据来源\n\n[本节](#1-数据来源)\n")
    index = tmp_path / "README.md"
    index.write_text("[数据](docs/01_benchmark/01_datasets.md#1-数据来源)\n")
    assert check_docs.check_links(tmp_path) == []

    index.write_text("[数据](docs/01_benchmark/01_datasets.md#1-旧标题)\n")
    assert check_docs.check_links(tmp_path) == [
        "README.md: broken anchor -> docs/01_benchmark/01_datasets.md#1-旧标题"
    ]


def test_duplicate_experiment_ids_are_rejected(tmp_path):
    records = tmp_path / "docs/03_Methods_Experiments"
    records.mkdir(parents=True)
    (records / "EXP-001_one.md").write_text("# EXP-001\n")
    (records / "EXP-001_two.md").write_text("# EXP-001\n")
    assert any("duplicate EXP-001" in error for error in check_docs.check_ids(tmp_path))


def test_undefined_reference_is_rejected(tmp_path):
    records = tmp_path / "docs/03_Methods_Experiments"
    records.mkdir(parents=True)
    (records / "EXP-001_one.md").write_text("# EXP-001\n")
    (tmp_path / "note.md").write_text("see EXP-009\n")
    assert any("undefined EXP-009" in error for error in check_docs.check_ids(tmp_path))


def test_agent_contract_catches_missing_rule_and_dated_state(tmp_path):
    root = agent_root(tmp_path)
    assert check_docs.check_agent_contract(root) == []

    settings = json.loads((root / ".claude/settings.json").read_text())
    settings["permissions"]["ask"].remove("Bash(git push *)")
    (root / ".claude/settings.json").write_text(json.dumps(settings))
    assert any("git push" in error for error in check_docs.check_agent_contract(root))

    (root / "AGENTS.md").write_text("# 规则\n状态：2026-12-09\n")
    assert any("dated state" in error for error in check_docs.check_agent_contract(root))


def test_agent_contract_rejects_dead_write_rule(tmp_path):
    root = agent_root(tmp_path)
    settings = json.loads((root / ".claude/settings.json").read_text())
    settings["permissions"]["ask"].append("Write(./AGENTS.md)")
    (root / ".claude/settings.json").write_text(json.dumps(settings))
    errors = check_docs.check_agent_contract(root)
    assert any("never matches" in error for error in errors)


def test_agent_contract_catches_unregistered_skill(tmp_path):
    root = agent_root(tmp_path)
    (root / ".claude/skills/broken").mkdir()
    errors = check_docs.check_agent_contract(root)
    assert any("SKILL.md not found" in error for error in errors)


def test_template_sections_are_required(tmp_path):
    (tmp_path / ".agents/templates").mkdir(parents=True)
    (tmp_path / ".agents/templates/Method.md").write_text("# M-xxx\n")
    errors = check_docs.check_templates(tmp_path)
    assert any("missing section" in error for error in errors)


def test_results_matrix_header_must_match_builder(tmp_path):
    from tools.build_results_matrix import FIELDS

    path = tmp_path / "docs/06_Results_Matrix.csv"
    path.parent.mkdir()
    path.write_text(",".join(FIELDS) + "\n")
    assert check_docs.check_results_matrix(tmp_path) == []

    path.write_text("wrong,header\n")
    assert check_docs.check_results_matrix(tmp_path)


def test_new_record_allocates_and_refuses_overwrite(tmp_path):
    (tmp_path / "docs/03_Methods_Experiments").mkdir(parents=True)
    (tmp_path / ".agents/templates").mkdir(parents=True)
    (tmp_path / ".agents/templates/Method.md").write_text(
        "# M-xxx：方法名称\n\n## 实验索引\n\n| EXP | 目的 | 记录 |\n| --- | --- | --- |\n"
    )
    (tmp_path / ".agents/templates/Experiment.md").write_text("# EXP-xxx：实验名称\n")

    method = new_record.create_method(tmp_path, "emotion", "demo", "演示方法")
    assert method.read_text().startswith("# M-001：演示方法")
    experiment = new_record.create_experiment(tmp_path, "M-001_demo", "demo", "演示实验")
    assert experiment.read_text().startswith("# EXP-001：演示实验")
    assert "| EXP-001 | 演示实验 | [EXP-001](EXP-001_demo.md) |" in method.read_text()
    assert new_record.next_id(tmp_path, "EXP") == "EXP-002"

    task_dir = tmp_path / "docs/03_Methods_Experiments/seizure"
    task_dir.mkdir()
    (task_dir / "README.md").write_text(
        "# 癫痫检测\n\n## 实验索引\n\n| EXP | 目的 | 记录 |\n| --- | --- | --- |\n"
    )
    task_experiment = new_record.create_task_experiment(tmp_path, "seizure", "demo", "任务实验")
    assert task_experiment.read_text().startswith("# EXP-002：任务实验")
    assert "| EXP-002 | 任务实验 | [EXP-002](EXP-002_demo.md) |" in (
        task_dir / "README.md"
    ).read_text()
    assert new_record.next_id(tmp_path, "EXP") == "EXP-003"


def test_record_names_require_slug(tmp_path):
    records = tmp_path / "docs/03_Methods_Experiments/emotion"
    records.mkdir(parents=True)
    (records / "EXP-001.md").write_text("# EXP-001\n")
    method = records / "M-001_demo"
    method.mkdir()
    (method / "Method.md").write_text("# M-001\n")
    errors = check_docs.check_record_names(tmp_path)
    assert errors and "EXP-001.md" in errors[0]
    (records / "EXP-001.md").rename(records / "EXP-001_demo.md")
    assert check_docs.check_record_names(tmp_path) == []


def test_completed_record_with_placeholder_is_rejected(tmp_path):
    records = tmp_path / "docs/03_Methods_Experiments"
    records.mkdir(parents=True)
    (records / "EXP-001.md").write_text("# EXP-001\n\n状态：完成\n\n待填写\n")
    (records / "EXP-002.md").write_text("# EXP-002\n\n状态：计划\n\n待填写\n")
    errors = check_docs.check_records(tmp_path)
    assert len(errors) == 1 and "EXP-001" in errors[0]
