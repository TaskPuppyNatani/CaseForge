"""Tests for storage management."""

import pytest
import json
import hashlib
import multiprocessing
import tempfile
import subprocess
import sys
from pathlib import Path

from benchmark_case_generator.storage import GeneratorState, OutputManager
from benchmark_case_generator.models import CasePlan, GeneratedCase, ExpectedConclusion, Difficulty
from benchmark_case_generator import storage as storage_module
from benchmark_case_generator.storage import StateRecoveryError, WriterLockError


def _make_case(filename="001_commit_case.md", markdown=None):
    markdown = markdown or "# Commit case\n\n```python\nprint('validated')\n```\n"
    plan = CasePlan(
        title="Commit case",
        language="Python",
        technical_domain="storage",
        primary_concept="journaled case commit",
        failure_mechanism="interrupted publication",
        expected_conclusion=ExpectedConclusion.BUG,
        difficulty=Difficulty.MEDIUM,
        code_shape="function",
        semantic_signature="journaled-commit-signature",
        case_summary="tests the case commit boundary",
    )
    return GeneratedCase(
        filename=filename,
        markdown_content=markdown,
        markdown_sha256="",
        plan=plan,
        ground_truth_explanation="private expected result",
        evidence_description="private evidence",
        timestamp="2026-12-11T00:00:00Z",
        model_identifier="test-model",
    )


def _run_config():
    return {
        "base_url": "http://localhost:1234/v1",
        "model": "test-model",
        "languages": ["Python"],
        "difficulty": "medium",
        "max_retries": 3,
        "conclusion_distribution": {"BUG": 1.0},
    }


def _hold_pending_commit(state_file, output_dir, published, ready):
    state = GeneratorState(str(state_file))
    output = OutputManager(str(output_dir))

    def pause(*args):
        ready.set()
        multiprocessing.Event().wait(60)
        raise TimeoutError("Parent did not terminate the writer")

    if published:
        state._finalize_pending_case = pause
    else:
        state._publish_pending_case = pause
    with state.writer(output):
        state.initialize("test-model")
        state.begin_run(_run_config(), count=2)
        state.commit_case(_make_case(), output)


class TestGeneratorState:
    def test_load_nonexistent(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            state_file = f.name
        
        # Remove the file so it doesn't exist
        Path(state_file).unlink()
        
        state = GeneratorState(state_file)
        cases = state.load()
        
        assert cases == []
        assert state.case_count == 0
    
    def test_load_existing(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix=".json", delete=False) as f:
            data = {
                "version": "1.0",
                "generated_at": "2024-01-01T00:00:00Z",
                "model_identifier": "test-model",
                "cases": [
                    {
                        "filename": "001_test.md",
                        "markdown_sha256": "abc123",
                        "title": "Test Case",
                        "language": "Python",
                        "technical_domain": "error handling",
                        "primary_concept": "test concept",
                        "failure_mechanism": "test mechanism",
                        "expected_conclusion": "BUG",
                        "difficulty": "medium",
                        "semantic_signature": "sig",
                        "ground_truth_explanation": "explanation",
                        "evidence_description": "evidence",
                        "timestamp": "2024-01-01T00:00:00Z",
                        "model_identifier": "test-model",
                    }
                ]
            }
            json.dump(data, f)
            state_file = f.name
        
        state = GeneratorState(state_file)
        cases = state.load()
        
        assert len(cases) == 1
        assert cases[0].filename == "001_test.md"
        assert cases[0].markdown_content is None
        assert state.case_count == 1
        assert state.model_identifier == "test-model"
    
    def test_save(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state.json"
            
            state = GeneratorState(str(state_file))
            state.initialize("test-model")
            
            plan = CasePlan(
                title="Save Test",
                language="Java",
                technical_domain="validation",
                primary_concept="save concept",
                failure_mechanism="validation error",
                expected_conclusion=ExpectedConclusion.CORRECT,
                difficulty=Difficulty.EASY,
                code_shape="class",
                semantic_signature="save_sig",
                case_summary="summary",
            )
            
            case = GeneratedCase(
                filename="001_save.md",
                markdown_content="# Save Test\n```python\nreturn 1\n```",
                markdown_sha256="save123",
                plan=plan,
                ground_truth_explanation="explanation",
                evidence_description="evidence",
                timestamp="2024-01-01T00:00:00Z",
                model_identifier="test-model",
            )
            
            state.add_case(case)
            state.save()
            
            # Verify file was created
            assert state_file.exists()
            
            # Verify content
            with open(state_file) as f:
                data = json.load(f)
            
            assert data["model_identifier"] == "test-model"
            assert len(data["cases"]) == 1
            assert data["cases"][0]["filename"] == "001_save.md"
            assert data["cases"][0]["markdown_content"] == case.markdown_content

            restored = GeneratorState(str(state_file)).load()[0]
            assert restored.markdown_content == case.markdown_content
    
    def test_initialize_sets_timestamp(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            state_file = f.name
        
        Path(state_file).unlink()
        
        state = GeneratorState(state_file)
        state.initialize("test-model")
        
        assert state._data["generated_at"] is not None
        assert state._data["model_identifier"] == "test-model"

    def test_model_identity_mismatch_is_rejected_without_mutating_state(self, tmp_path):
        state_file = tmp_path / "state.json"
        state = GeneratorState(str(state_file))
        state.initialize("model-a")
        state.save()

        loaded = GeneratorState(str(state_file))
        loaded.load()
        with pytest.raises(ValueError, match="different model"):
            loaded.ensure_model_compatible("model-b")
        assert loaded.model_identifier == "model-a"

        loaded.ensure_model_compatible("model-a")


class TestOutputManager:
    def test_initialize_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "output"
            
            manager = OutputManager(str(output_dir))
            manager.initialize()
            
            assert output_dir.exists()
    
    def test_get_next_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            filename = manager.get_next_filename("test case")
            
            assert filename.startswith("001_")
            assert filename.endswith(".md")
            assert "test_case" in filename.lower()
    
    def test_write_case_returns_sha256(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            content = "# Test\n```python\ncode\n```"
            sha256 = manager.write_case("001_test.md", content)
            
            # Verify SHA-256 is correct
            expected = hashlib.sha256(content.encode("utf-8")).hexdigest()
            assert sha256 == expected
            
            # Verify file was written
            filepath = Path(tmpdir) / "001_test.md"
            assert filepath.exists()
            with open(filepath) as f:
                assert f.read() == content
    
    def test_write_case_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            content1 = "# First"
            manager.write_case("001_test.md", content1)
            
            content2 = "# Second"
            with pytest.raises(FileExistsError):
                manager.write_case("001_test.md", content2)
    
    def test_file_exists_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            assert manager.file_exists("nonexistent.md") is False
            
            manager.write_case("001_exists.md", "# Exists")
            
            assert manager.file_exists("001_exists.md") is True
    
    def test_numbering_continues_after_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create existing files
            Path(tmpdir).joinpath("001_first.md").write_text("# First")
            Path(tmpdir).joinpath("002_second.md").write_text("# Second")
            
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            # Next should be 003
            filename = manager.get_next_filename("third")
            assert filename.startswith("003_")
    
    def test_sanitizes_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = OutputManager(tmpdir)
            manager.initialize()
            
            # Filename with special chars
            filename = manager.get_next_filename("Test@Case#With$Special%Chars!")
            
            # Should only contain alphanumeric, dash, underscore
            stem = filename.replace(".md", "").replace("001_", "")
            assert all(c.isalnum() or c == '_' for c in stem)


class TestRecoverableGenerationCommits:
    def test_discovery_checks_ownership_and_pending_without_publishing(self, tmp_path, monkeypatch):
        state = GeneratorState(str(tmp_path / "state.json"))
        scan = GeneratorState(str(state.state_file))
        output = OutputManager(str(tmp_path / "output"))
        case = _make_case()
        config = _run_config()

        def interrupted(*args):
            raise OSError("interrupted after journaling")

        with state.writer(output):
            # An owner may hold both locks before its first run hits disk.
            with pytest.raises(WriterLockError):
                scan.inspect_incomplete_runs(output, config, case.model_identifier)
            state.initialize(case.model_identifier)
            run = state.begin_run(config, 2)
            with monkeypatch.context() as fault:
                fault.setattr(state, "_publish_pending_case", interrupted)
                with pytest.raises(OSError, match="interrupted"):
                    state.commit_case(case, output)
            with pytest.raises(WriterLockError):
                scan.inspect_incomplete_runs(output, config, case.model_identifier)

        original = state.state_file.read_bytes()
        missing = OutputManager(str(tmp_path / "missing"))
        with pytest.raises(StateRecoveryError, match="original output folder"):
            scan.inspect_incomplete_runs(missing, config, case.model_identifier)
        assert not missing.output_dir.exists()
        rows = scan.inspect_incomplete_runs(output, config, case.model_identifier)
        assert len(rows) == 1
        row = rows[0]
        assert row["run_id"] == run["run_id"]
        assert row["completed"] == 0 and row["total"] == 2
        assert row["interrupted"] and row["pending"] and not row["incompatibility"]
        assert state.state_file.read_bytes() == original
        assert not (output.output_dir / case.filename).exists()
        with scan.writer(output):
            assert scan.active_run["completed"] == [case.filename]
            assert (output.output_dir / case.filename).read_text() == case.markdown_content

    def test_direct_output_write_rejects_concurrent_generation_writer(self, tmp_path):
        state = GeneratorState(str(tmp_path / "state.json"))
        output = OutputManager(str(tmp_path / "output"))
        with state.writer(output):
            with pytest.raises(WriterLockError):
                OutputManager(str(output.output_dir)).write_case("001_test.md", "test")
        assert not (output.output_dir / "001_test.md").exists()

    def test_invalid_completed_case_reference_is_rejected(self, tmp_path):
        state = GeneratorState(str(tmp_path / "state.json"))
        output = OutputManager(str(tmp_path / "output"))
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
        data = json.loads(state.state_file.read_text(encoding="utf-8"))
        data["generation_runs"][0]["completed"] = ["missing.md"]
        state.state_file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(StateRecoveryError, match="invalid case or run"):
            GeneratorState(str(state.state_file)).load()

    def test_commit_records_run_and_publishes_without_overwrite(self, tmp_path):
        state_file = tmp_path / "private" / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        case = _make_case()

        with state.writer(output):
            state.initialize("test-model")
            run = state.begin_run(_run_config(), count=1)
            assert run["total"] == 1
            assert run["completed"] == []
            assert "config" not in run
            state.commit_case(case, output)
            state.set_run_status("completed")

        restored = GeneratorState(str(state_file))
        loaded = restored.load()
        assert len(loaded) == 1
        assert loaded[0].filename == case.filename
        assert loaded[0].markdown_sha256 == hashlib.sha256(
            case.markdown_content.encode("utf-8")
        ).hexdigest()
        assert (output.output_dir / case.filename).read_text(encoding="utf-8") == case.markdown_content
        run_record = restored.active_run
        assert run_record["completed"] == [case.filename]
        assert run_record["status"] == "completed"
        assert "test-model" not in json.dumps(run_record)

        with state.writer(output):
            with pytest.raises(ValueError, match="already committed"):
                state.commit_case(case, output)
        assert len(GeneratorState(str(state_file)).load()) == 1

    def test_recovery_finishes_commit_after_output_publish_before_state_finalize(
        self, tmp_path, monkeypatch
    ):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        case = _make_case()
        original_finalize = state._finalize_pending_case

        def fail_finalize(_pending):
            raise OSError("simulated crash boundary")

        monkeypatch.setattr(state, "_finalize_pending_case", fail_finalize)
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=2)
            with pytest.raises(OSError, match="crash boundary"):
                state.commit_case(case, output)
        assert (output.output_dir / case.filename).read_text(encoding="utf-8") == case.markdown_content
        assert GeneratorState(str(state_file)).case_count == 0

        monkeypatch.setattr(state, "_finalize_pending_case", original_finalize)
        with state.writer(output):
            assert state.case_count == 1
            assert state.active_run["completed"] == [case.filename]
            assert state.active_run["status"] == "stopped"
        assert len(GeneratorState(str(state_file)).load()) == 1

    def test_recovery_rejects_matching_bytes_without_staged_inode_ownership(
        self, tmp_path, monkeypatch
    ):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        case = _make_case()

        def fail_before_publish(_pending, _output):
            raise OSError("simulated stop after journal")

        monkeypatch.setattr(state, "_publish_pending_case", fail_before_publish)
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
            with pytest.raises(OSError, match="after journal"):
                state.commit_case(case, output)

        # Same bytes do not establish that the user's file belongs to this tx.
        target = output.output_dir / case.filename
        target.write_bytes(case.markdown_content.encode("utf-8"))
        monkeypatch.undo()
        with pytest.raises(StateRecoveryError, match="without proof"):
            with state.writer(output):
                pass
        assert target.read_text(encoding="utf-8") == case.markdown_content
        assert GeneratorState(str(state_file)).case_count == 0

    def test_pending_recovery_rejects_a_different_output_directory(self, tmp_path, monkeypatch):
        state = GeneratorState(str(tmp_path / "state.json"))
        original = OutputManager(str(tmp_path / "original"))
        other = OutputManager(str(tmp_path / "other"))
        case = _make_case()

        def interrupted(_pending, _output):
            raise OSError("interrupted after journal")

        monkeypatch.setattr(state, "_publish_pending_case", interrupted)
        with state.writer(original):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
            with pytest.raises(OSError):
                state.commit_case(case, original)
        monkeypatch.undo()

        with pytest.raises(StateRecoveryError, match="different output folder"):
            with state.writer(other):
                pass
        assert not (other.output_dir / case.filename).exists()
        with state.writer(original):
            assert state.case_count == 1

    def test_recovery_fails_closed_if_stage_identity_changes(self, tmp_path, monkeypatch):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        case = _make_case()

        def fail_before_publish(_pending, _output):
            raise OSError("leave journal and stage")

        monkeypatch.setattr(state, "_publish_pending_case", fail_before_publish)
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
            with pytest.raises(OSError):
                state.commit_case(case, output)
        pending = json.loads(state_file.read_text(encoding="utf-8"))["pending_case"]
        stage = output.output_dir / pending["stage_file"]
        # Keep the old file alive so the filesystem cannot recycle its identity.
        stage.rename(stage.with_suffix(".original"))
        stage.write_bytes(pending["markdown"].encode("utf-8"))
        monkeypatch.undo()

        with pytest.raises(StateRecoveryError, match="identity changed"):
            with state.writer(output):
                pass
        assert not (output.output_dir / case.filename).exists()

    def test_run_resume_requires_exact_compatible_secret_free_configuration(self, tmp_path):
        state = GeneratorState(str(tmp_path / "state.json"))
        output = OutputManager(str(tmp_path / "output"))
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=3)
            state.set_run_status("stopped")
            with pytest.raises(ValueError, match="different generation configuration"):
                state.begin_run(_run_config(), count=4, resume=True)
            changed = dict(_run_config(), model="other-model")
            with pytest.raises(ValueError, match="different generation configuration"):
                state.begin_run(changed, count=3, resume=True)
            resumed = state.begin_run(_run_config(), count=3, resume=True)
            assert resumed["status"] == "resuming"
            assert resumed["completed"] == []
            with pytest.raises(ValueError, match="credential field"):
                state.begin_run(dict(_run_config(), api_key="never persist"), count=1)
            for base_url in (
                "https://user:password@example.test/v1",
                "https://example.test/v1?api_key=hidden",
                "https://example.test/v1#secret",
            ):
                with pytest.raises(ValueError, match="URL"):
                    state.begin_run(dict(_run_config(), base_url=base_url), count=1)
        raw = (tmp_path / "state.json").read_text(encoding="utf-8")
        assert "never persist" not in raw
        assert "password" not in raw

    def test_legacy_run_can_change_execution_settings_after_proving_default(self, tmp_path):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        original_config = dict(_run_config(), max_tokens=4096)
        changed_config = dict(
            original_config,
            max_tokens=16384,
            reasoning_effort="high",
            reasoning_budget_tokens=0,
        )
        state = GeneratorState(str(state_file))
        case = _make_case()

        with state.writer(output):
            state.initialize("test-model")
            original_run = state.begin_run(original_config, count=3)
            state.commit_case(case, output)
            state.set_run_status("stopped")
            legacy_run = state._active_run_mutable()
            legacy_run["config_fingerprint"] = storage_module._secret_free_fingerprint_config(
                original_config
            )
            legacy_run.pop("benchmark_fingerprint")
            legacy_run.pop("execution_history")
            state.save()

        before_inspection = state_file.read_bytes()
        rows = GeneratorState(str(state_file)).inspect_incomplete_runs(
            output, changed_config, "test-model"
        )
        assert rows[0]["run_id"] == original_run["run_id"]
        assert rows[0]["execution_changed"] is True
        assert rows[0]["incompatibility"] == ""
        assert state_file.read_bytes() == before_inspection

        resumed_state = GeneratorState(str(state_file))
        with resumed_state.writer(output):
            resumed = resumed_state.begin_run(changed_config, count=3, resume=True)

        assert resumed["run_id"] == original_run["run_id"]
        assert resumed["execution_changed"] is True
        assert resumed["config_fingerprint"] == original_run["config_fingerprint"]
        assert resumed["completed"] == [case.filename]
        assert resumed["execution_history"] == [
            {
                "start": 0,
                "max_tokens": 4096,
                "reasoning_effort": None,
                "reasoning_budget_tokens": None,
            },
            {
                "start": 1,
                "max_tokens": 16384,
                "reasoning_effort": "high",
                "reasoning_budget_tokens": 0,
            },
        ]
        loaded_case = GeneratorState(str(state_file)).load()[0]
        assert loaded_case.filename == case.filename
        assert loaded_case.markdown_sha256 == hashlib.sha256(
            case.markdown_content.encode("utf-8")
        ).hexdigest()
        assert (output.output_dir / case.filename).read_text(encoding="utf-8") == case.markdown_content

    def test_execution_history_records_changed_settings_at_same_offset(self, tmp_path):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        initial = dict(_run_config(), max_tokens=4096)
        first_change = dict(
            initial,
            max_tokens=16384,
            reasoning_effort="none",
            reasoning_budget_tokens=0,
        )
        second_change = dict(
            initial,
            max_tokens=8192,
            reasoning_effort="high",
        )

        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(initial, count=2)
            state.set_run_status("stopped")
            state.begin_run(first_change, count=2, resume=True)
            state.set_run_status("stopped")
            state.begin_run(second_change, count=2, resume=True)
            state.set_run_status("stopped")
            unchanged = state.begin_run(second_change, count=2, resume=True)

        history = unchanged["execution_history"]
        assert [entry["start"] for entry in history] == [0, 0, 0]
        assert history[-1]["reasoning_budget_tokens"] is None
        assert unchanged["execution_changed"] is False

    def test_pending_case_is_finalized_before_execution_history_offset(self, tmp_path, monkeypatch):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        original = dict(_run_config(), max_tokens=4096)
        changed = dict(original, max_tokens=16384)
        case = _make_case()

        def interrupted(*args):
            raise OSError("interrupted after journaling")

        with pytest.raises(OSError, match="interrupted"):
            with state.writer(output):
                state.initialize("test-model")
                state.begin_run(original, count=2)
                with monkeypatch.context() as fault:
                    fault.setattr(state, "_publish_pending_case", interrupted)
                    state.commit_case(case, output)

        resumed_state = GeneratorState(str(state_file))
        with resumed_state.writer(output):
            resumed = resumed_state.begin_run(changed, count=2, resume=True)

        assert resumed["completed"] == [case.filename]
        assert resumed["execution_history"][-1]["start"] == 1
        assert resumed["execution_history"][-1]["max_tokens"] == 16384
        assert (output.output_dir / case.filename).read_text(encoding="utf-8") == case.markdown_content

    def test_non_execution_mismatch_and_bad_provenance_fail_closed(self, tmp_path):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        original = dict(_run_config(), max_tokens=4096, temperature=0.2)
        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(original, count=2)
            state.set_run_status("stopped")

        before_inspection = state_file.read_bytes()
        changed = dict(original, max_tokens=16384, temperature=0.7)
        row = GeneratorState(str(state_file)).inspect_incomplete_runs(
            output, changed, "test-model"
        )[0]
        assert row["execution_changed"] is False
        assert row["incompatibility"]
        assert state_file.read_bytes() == before_inspection

        with pytest.raises(ValueError, match="different generation configuration"):
            with GeneratorState(str(state_file)).writer(output) as loaded:
                loaded.begin_run(changed, count=2, resume=True)
        assert state_file.read_bytes() == before_inspection

        data = json.loads(before_inspection)
        data["generation_runs"][0]["execution_history"][0]["max_tokens"] = True
        invalid = (json.dumps(data) + "\n").encode("utf-8")
        state_file.write_bytes(invalid)
        with pytest.raises(StateRecoveryError, match="invalid case or run"):
            GeneratorState(str(state_file)).load()
        assert state_file.read_bytes() == invalid

    def test_run_provenance_mutation_requires_writer_ownership(self, tmp_path):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        with pytest.raises(RuntimeError, match="requires.*writer"):
            state.begin_run(_run_config(), count=1)
        assert not state_file.exists()

        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
            state.set_run_status("stopped")
        before = state_file.read_bytes()
        reloaded = GeneratorState(str(state_file))
        reloaded.load()
        with pytest.raises(RuntimeError, match="requires.*writer"):
            reloaded.begin_run(_run_config(), count=1, resume=True)
        assert state_file.read_bytes() == before

    def test_corrupt_or_ambiguous_state_is_not_reset(self, tmp_path):
        state_file = tmp_path / "state.json"
        original = b'{"version":"1.0","cases":'
        state_file.write_bytes(original)
        state = GeneratorState(str(state_file))
        with pytest.raises(StateRecoveryError, match="malformed"):
            state.load()
        assert state_file.read_bytes() == original
        with pytest.raises(StateRecoveryError, match="malformed"):
            with state.writer(OutputManager(str(tmp_path / "output"))):
                pass
        assert state_file.read_bytes() == original

    def test_state_replace_with_open_reader(self, tmp_path):
        path = tmp_path / "state.json"
        state = GeneratorState(str(path))
        state.initialize("before")
        state.save()
        original = path.read_bytes()
        state.initialize("after")
        with path.open("rb") as reader:
            if sys.platform == "win32":
                # A standard Windows reader does not share delete access.
                with pytest.raises(PermissionError):
                    state.save()
                assert path.read_bytes() == original
                assert not list(tmp_path.glob(".state.json.*.tmp"))
            else:
                state.save()
            assert reader.read() == original
        if sys.platform == "win32":
            state.save()
        assert json.loads(path.read_bytes())["model_identifier"] == "after"

    @pytest.mark.parametrize("failure", ["install", "finalize", "sync-final"])
    def test_failed_snapshot_exposes_only_installed_progress(self, tmp_path, monkeypatch, failure):
        state = GeneratorState(str(tmp_path / "state.json"))
        output = OutputManager(str(tmp_path / "output"))
        case = _make_case()
        target = output.output_dir / case.filename
        replace = storage_module.os.replace
        sync = storage_module._fsync_directory

        def fail_replace(src, dst):
            if target.exists() == (failure == "finalize"):
                raise OSError("interrupted replace")
            replace(src, dst)

        def fail_sync(directory):
            if directory == tmp_path and target.exists():
                raise OSError("interrupted sync")
            sync(directory)

        with state.writer(output):
            state.initialize("test-model")
            state.begin_run(_run_config(), count=1)
            with monkeypatch.context() as fault:
                if failure == "sync-final":
                    fault.setattr(storage_module, "_fsync_directory", fail_sync)
                else:
                    fault.setattr(storage_module.os, "replace", fail_replace)
                with pytest.raises(OSError, match="interrupted"):
                    state.commit_case(case, output)
            installed = json.loads(state.state_file.read_bytes())
            assert state.case_count == len(installed["cases"]) == int(failure == "sync-final")
            assert state.active_run == installed["generation_runs"][0]
            assert ("pending_case" in installed) == (failure == "finalize")
            assert target.exists() == (failure != "install")
        with state.writer(output):
            assert state.case_count == int(failure != "install")
            assert state.active_run["status"] == ("stopped" if failure == "install" else "completed")

    def test_atomic_state_replace_preserves_old_file_on_replace_failure(self, tmp_path, monkeypatch):
        state_file = tmp_path / "state.json"
        state = GeneratorState(str(state_file))
        state.initialize("model-before")
        state.save()
        original = state_file.read_bytes()
        state.initialize("model-after")

        def fail_replace(_source, _destination):
            raise OSError("simulated replace failure")

        monkeypatch.setattr(storage_module.os, "replace", fail_replace)
        with pytest.raises(OSError, match="replace failure"):
            state.save()
        assert state_file.read_bytes() == original
        assert not list(tmp_path.glob(".state.json.*.tmp"))

    @pytest.mark.parametrize("published", [False, True])
    def test_killed_writer_recovers_pending_commit(self, tmp_path, published):
        state_file = tmp_path / "state.json"
        output = OutputManager(str(tmp_path / "output"))
        state = GeneratorState(str(state_file))
        case = _make_case()
        target = output.output_dir / case.filename
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Event()
        child = ctx.Process(
            target=_hold_pending_commit,
            args=(state_file, output.output_dir, published, ready),
        )
        child.start()
        try:
            assert ready.wait(15)
            pending = json.loads(state_file.read_bytes())["pending_case"]
            stage = output.output_dir / pending["stage_file"]
            assert target.exists() == published
            if published:
                assert target.samefile(stage)
            with pytest.raises(WriterLockError):
                state.save()
            with pytest.raises(WriterLockError):
                output.write_case("other.md", "contender")
        finally:
            child.kill()
            child.join(10)
        assert child.exitcode not in (None, 0)
        with state.writer(output):
            assert state.case_count == 1
            assert state.active_run["completed"] == [case.filename]
            assert state.active_run["status"] == "stopped"
            assert not stage.exists()
            assert target.read_bytes() == case.markdown_content.encode("utf-8")
            assert "pending_case" not in json.loads(state_file.read_bytes())

    def test_same_process_contention_releases_partial_pair(self, tmp_path):
        first = GeneratorState(str(tmp_path / "first.json"))
        second = GeneratorState(str(tmp_path / "second.json"))
        output = tmp_path / "output"
        with first.writer(output):
            with pytest.raises(WriterLockError):
                GeneratorState(str(first.state_file)).save()
            with pytest.raises(WriterLockError):
                with second.writer(output):
                    pytest.fail("competing output writer admitted")
            second.save()
        with second.writer(output):
            assert second.case_count == 0

    def test_subprocess_writer_lock_is_nonblocking_and_released_on_process_exit(self, tmp_path):
        state_file = tmp_path / "state.json"
        output_dir = tmp_path / "output"
        output = OutputManager(str(output_dir))
        state = GeneratorState(str(state_file))
        busy_script = (
            "from benchmark_case_generator.storage import GeneratorState, OutputManager, WriterLockError; "
            f"s=GeneratorState({str(state_file)!r}); o=OutputManager({str(output_dir)!r}); "
            "\ntry:\n with s.writer(o): pass\nexcept WriterLockError:\n print('busy')\n"
        )
        state_busy_script = (
            "from benchmark_case_generator.storage import GeneratorState, OutputManager, WriterLockError; "
            f"s=GeneratorState({str(state_file)!r}); o=OutputManager({str(tmp_path / 'other-output')!r}); "
            "\ntry:\n with s.writer(o): pass\nexcept WriterLockError:\n print('busy')\n"
        )
        with state.writer(output):
            for script in (busy_script, state_busy_script):
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                assert result.returncode == 0, result.stderr
                assert "busy" in result.stdout

        exit_script = (
            "import os\n"
            "from benchmark_case_generator.storage import GeneratorState, OutputManager\n"
            f"s=GeneratorState({str(state_file)!r}); o=OutputManager({str(output_dir)!r})\n"
            "with s.writer(o): os._exit(0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", exit_script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        with state.writer(output):
            assert state.case_count == 0
