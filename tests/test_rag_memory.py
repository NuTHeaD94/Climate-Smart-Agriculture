import logging

from rag import memory_diagnostics


def test_read_cgroup_memory_parses_v2_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_diagnostics.sys, "platform", "linux")
    (tmp_path / "memory.current").write_text("12345\n", encoding="ascii")
    (tmp_path / "memory.peak").write_text("23456\n", encoding="ascii")
    (tmp_path / "memory.max").write_text("536870912\n", encoding="ascii")
    (tmp_path / "memory.events").write_text(
        "low 0\nhigh 1\nmax 2\noom 0\noom_kill 0\n",
        encoding="ascii",
    )

    metrics = memory_diagnostics.read_cgroup_memory(tmp_path)

    assert metrics == {
        "memory.current": 12345,
        "memory.peak": 23456,
        "memory.max": 536870912,
        "memory.events": {
            "low": 0,
            "high": 1,
            "max": 2,
            "oom": 0,
            "oom_kill": 0,
        },
    }


def test_read_cgroup_memory_handles_unlimited_memory_max(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_diagnostics.sys, "platform", "linux")
    (tmp_path / "memory.max").write_text("max\n", encoding="ascii")

    assert memory_diagnostics.read_cgroup_memory(tmp_path) == {
        "memory.max": "max"
    }


def test_memory_diagnostic_logs_unavailable_cgroup_fallback(
    monkeypatch, caplog, tmp_path
):
    monkeypatch.setattr(memory_diagnostics.sys, "platform", "linux")

    with caplog.at_level(logging.INFO, logger="rag.memory_diagnostics"):
        metrics = memory_diagnostics.log_cgroup_memory(
            "gemini_embedding_documents_before",
            0.125,
            tmp_path / "missing-cgroup",
        )

    assert metrics == {}
    assert "phase=gemini_embedding_documents_before" in caplog.text
    assert "elapsed_seconds=0.125" in caplog.text
    assert "cgroup_memory=unavailable" in caplog.text


def test_memory_diagnostic_logs_numeric_values(monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(memory_diagnostics.sys, "platform", "linux")
    (tmp_path / "memory.current").write_text("12345\n", encoding="ascii")
    (tmp_path / "memory.peak").write_text("23456\n", encoding="ascii")
    (tmp_path / "memory.max").write_text("536870912\n", encoding="ascii")
    (tmp_path / "memory.events").write_text("oom 0\noom_kill 1\n", encoding="ascii")

    with caplog.at_level(logging.INFO, logger="rag.memory_diagnostics"):
        memory_diagnostics.log_cgroup_memory("groq_generation_after", 1.25, tmp_path)

    assert "phase=groq_generation_after" in caplog.text
    assert "elapsed_seconds=1.250" in caplog.text
    assert "memory_current=12345" in caplog.text
    assert "memory_peak=23456" in caplog.text
    assert "memory_max=536870912" in caplog.text
    assert "memory_events=oom:0,oom_kill:1" in caplog.text


def test_read_cgroup_memory_skips_files_off_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_diagnostics.sys, "platform", "win32")
    (tmp_path / "memory.current").write_text("12345\n", encoding="ascii")

    assert memory_diagnostics.read_cgroup_memory(tmp_path) == {}
