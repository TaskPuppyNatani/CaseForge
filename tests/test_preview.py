"""Focused regression tests for CaseForge table selection and Preview."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEventLoop, QItemSelectionModel, QObject, QThread, QSize, QTimer, Signal
from PySide6.QtWidgets import QSizePolicy

from benchmark_case_generator import gui
from benchmark_case_generator.case_packs import (
    PromptStyle,
    build_contested_claims_pack,
)
from benchmark_case_generator.client import ClientConfig, LEGACY_MAX_TOKENS
from benchmark_case_generator.credentials import SecureCredentialStore
from benchmark_case_generator.models import CasePlan, Difficulty, ExpectedConclusion, GeneratedCase
from benchmark_case_generator.storage import GeneratorState, OutputManager
from benchmark_case_generator.theme import BRANDING_GREEN, BRANDING_PURPLE


def make_case(index: int) -> GeneratedCase:
    plan = CasePlan(
        title=f"Preview Case {index}",
        language="Python",
        technical_domain="validation",
        primary_concept=f"preview concept {index}",
        failure_mechanism="test mechanism",
        expected_conclusion=ExpectedConclusion.BUG,
        difficulty=Difficulty.MEDIUM,
        code_shape="function",
        semantic_signature=f"preview signature {index}",
        case_summary="A focused preview test case.",
    )
    return GeneratedCase(
        filename=f"{index:03d}_preview.md",
        markdown_content=f"# Preview {index}\n\nPrompt body {index}",
        markdown_sha256=f"sha-{index}",
        plan=plan,
        ground_truth_explanation="Private explanation",
        evidence_description="Private evidence",
        timestamp="2026-01-01T00:00:00Z",
        model_identifier="test-model",
    )


def wait_for_gui(qapp, predicate, message, timeout_ms=5000):
    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(10)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timed_out = []

    def check_predicate():
        if predicate():
            loop.quit()

    poll.timeout.connect(check_predicate)
    timeout.timeout.connect(lambda: (timed_out.append(True), loop.quit()))
    poll.start()
    timeout.start(timeout_ms)
    loop.exec()
    poll.stop()
    timeout.stop()
    qapp.processEvents()
    assert not timed_out and predicate(), message


def seed_incomplete_batches(window, batch_specs):
    """Create incomplete real storage records using this window's run config."""
    config = window._get_client_config()
    generator = gui._case_generator(
        SimpleNamespace(config=config),
        output_dir=window.output_dir_input.text(),
        state_file=window._settings["state_file"],
        languages=window._get_languages(),
        difficulties=window._get_difficulties(),
        conclusion_distribution=window._get_conclusion_distribution(),
        max_retries=window.retries_spin.value(),
    )
    run_config = generator._effective_run_config(None)
    state = GeneratorState(str(window._settings["state_file"]))
    output = OutputManager(window.output_dir_input.text())
    run_ids = []
    with state.writer(output):
        state.initialize(config.model)
        for total, cases, status in batch_specs:
            run = state.begin_run(run_config, count=total)
            for case in cases:
                case.model_identifier = config.model
                state.commit_case(case, output)
            state.set_run_status(status)
            run_ids.append(run["run_id"])
    return run_ids


def wait_for_resume_run(window, qapp, run_id):
    window._refresh_resume_runs()
    wait_for_gui(
        qapp,
        lambda: (
            window._resume_scan is None
            and not window._resume_timer.isActive()
            and window.resume_combo.findData(run_id) >= 0
        ),
        f"saved batch {run_id} was not discovered",
    )


class _InMemoryKeyringBackend:
    """Controlled credential backend so GUI tests never touch host OS vaults."""

    def __init__(self):
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str):
        return self.entries.get((service, username))

    def set_password(self, service: str, username: str, password: str):
        self.entries[(service, username)] = password

    def delete_password(self, service: str, username: str):
        if (service, username) not in self.entries:
            from keyring.errors import PasswordDeleteError

            raise PasswordDeleteError("No such password")
        del self.entries[(service, username)]


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    settings_path = tmp_path / "settings.json"
    backend = _InMemoryKeyringBackend()

    monkeypatch.setattr(gui, "settings_file", lambda: settings_path)
    monkeypatch.setattr(gui, "default_output_dir", lambda: tmp_path / "generated_tests")
    monkeypatch.setattr(gui, "default_state_file", lambda: tmp_path / "generator_state.json")
    monkeypatch.setattr(
        gui,
        "create_credential_store",
        lambda: SecureCredentialStore(
            backend=backend, backend_name="Test Vault"
        ),
    )

    def resolve_local(value):
        path = Path(value)
        return path if path.is_absolute() else tmp_path / path

    monkeypatch.setattr(gui, "resolve_user_path", resolve_local)

    caseforge_window = gui.CaseForgeWindow()
    caseforge_window.cases_table.setRowCount(0)
    caseforge_window._generated_cases.clear()
    yield caseforge_window
    caseforge_window.close()
    caseforge_window.deleteLater()
    qapp.processEvents()


def add_cases(window, *cases):
    for case in cases:
        window._add_case_to_table(case)
        window._generated_cases.append(case)


def test_gui_exposes_provider_controls_and_strata_provider_defaults(window):
    assert window.provider_profile_combo.currentData() == "openai-compatible"
    assert window.reasoning_effort_combo.currentData() is None
    off_index = window.reasoning_effort_combo.findData("none")
    assert off_index >= 0
    assert window.reasoning_effort_combo.itemText(off_index) == "Off"
    assert window.thinking_budget_input.text() == ""
    assert window.max_output_tokens_input.text() == str(LEGACY_MAX_TOKENS)

    default_config = window._get_client_config()
    assert default_config.api_key is None
    assert default_config.max_tokens == LEGACY_MAX_TOKENS

    window.provider_profile_combo.setCurrentIndex(
        window.provider_profile_combo.findData("strata")
    )
    window.thinking_budget_input.clear()
    window.max_output_tokens_input.clear()
    strata_config = window._get_client_config()
    assert strata_config.provider_profile == "strata"
    assert strata_config.reasoning_effort is None
    assert strata_config.reasoning_budget_tokens is None
    assert strata_config.max_tokens is None


def test_one_selected_row_resolves_to_one_case(window):
    case = make_case(1)
    add_cases(window, case)

    window.cases_table.selectRow(0)

    assert window._get_selected_cases() == [case]


def test_multiple_selected_cells_in_one_row_are_deduplicated(window):
    case = make_case(1)
    add_cases(window, case)
    selection_model = window.cases_table.selectionModel()

    for column in (0, 2, 6):
        selection_model.select(
            window.cases_table.model().index(0, column),
            QItemSelectionModel.Select,
        )

    assert window._get_selected_cases() == [case]


def test_multiple_selected_rows_resolve_in_table_order(window):
    cases = [make_case(1), make_case(2), make_case(3)]
    add_cases(window, *cases)
    selection_model = window.cases_table.selectionModel()

    for row in (2, 0):
        selection_model.select(
            window.cases_table.model().index(row, 0),
            QItemSelectionModel.Select | QItemSelectionModel.Rows,
        )

    assert window._get_selected_cases() == [cases[0], cases[2]]


def test_preview_opens_the_selected_case_without_mutating_it(window, monkeypatch):
    cases = [make_case(1), make_case(2)]
    add_cases(window, *cases)
    window.cases_table.selectRow(1)
    opened = []

    class FakePreviewDialog:
        def __init__(self, case, parent):
            opened.append(case)

        def exec(self):
            return 0

    monkeypatch.setattr(gui, "CasePreviewDialog", FakePreviewDialog)
    original_markdown = cases[1].markdown_content

    window._preview_selected()

    assert opened == [cases[1]]
    assert cases[1].markdown_content == original_markdown


def test_preview_without_selection_is_safe(window, monkeypatch):
    case = make_case(1)
    add_cases(window, case)
    opened = []

    class FakePreviewDialog:
        def __init__(self, selected_case, parent):
            opened.append(selected_case)

        def exec(self):
            return 0

    monkeypatch.setattr(gui, "CasePreviewDialog", FakePreviewDialog)
    window.cases_table.clearSelection()

    window._preview_selected()

    # Preserve the existing no-selection fallback while proving it no longer
    # reaches the singular Qt selection-API crash path.
    assert opened == [case]


def test_preview_with_no_cases_shows_graphical_message(window, monkeypatch):
    messages = []
    monkeypatch.setattr(
        gui.QMessageBox,
        "information",
        lambda *args: messages.append(args),
    )

    window._preview_selected()

    assert messages
    assert "No cases available to preview" in messages[0][-1]


def test_gui_distribution_rejects_all_zero_and_preserves_single_nonzero(window):
    for spin in (
        window.bug_ratio_spin,
        window.correct_ratio_spin,
        window.unsupported_ratio_spin,
        window.needs_context_ratio_spin,
        window.intentional_ratio_spin,
    ):
        spin.setValue(0)

    with pytest.raises(ValueError, match="positive total"):
        window._get_conclusion_distribution()

    window.bug_ratio_spin.setValue(100)
    distribution = window._get_conclusion_distribution()
    assert distribution[ExpectedConclusion.BUG] == 1.0
    assert distribution[ExpectedConclusion.INTENTIONAL] == 0.0


def test_preview_dialog_uses_markdown_restored_from_state(window, tmp_path):
    source = make_case(7)
    state_file = tmp_path / "state.json"
    state = GeneratorState(str(state_file))
    state.initialize("test-model")
    state.add_case(source)
    state.save()
    restored = GeneratorState(str(state_file)).load()[0]

    dialog = gui.CasePreviewDialog(restored)
    try:
        text_edit = dialog.findChild(gui.QTextEdit)
        assert text_edit is not None
        assert text_edit.toPlainText() == source.markdown_content
    finally:
        dialog.close()
        dialog.deleteLater()


def test_generation_worker_rejects_model_drift_before_health_probe(tmp_path, monkeypatch):
    state_file = tmp_path / "state.json"
    state = GeneratorState(str(state_file))
    state.initialize("model-a")
    state.save()
    health_calls = []

    class FakeClient:
        def __init__(self, config):
            self.config = config

        def check_health(self):
            health_calls.append(True)
            return True

    monkeypatch.setattr(gui, "ModelClient", FakeClient)
    worker = gui.GenerationWorker(
        client_config=ClientConfig(model="model-b", api_key="test-secret"),
        output_dir=str(tmp_path / "output"),
        state_file=str(state_file),
        count=1,
        languages=["Python"],
        difficulties=[Difficulty.MEDIUM],
        conclusion_distribution={ExpectedConclusion.BUG: 1.0},
        max_retries=2,
    )
    errors = []
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert health_calls == []
    assert errors and "different model" in errors[0]
    assert "test-secret" not in errors[0]
    restored_state = GeneratorState(str(state_file))
    assert restored_state.load() == []
    assert restored_state.model_identifier == "model-a"


def test_generation_worker_does_not_probe_when_writer_is_owned(tmp_path, monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, config):
            self.config = config

        def check_health(self):
            calls.append("health")
            return True

    monkeypatch.setattr(gui, "ModelClient", FakeClient)
    state_file = tmp_path / "state.json"
    output = OutputManager(str(tmp_path / "output"))
    owner = GeneratorState(str(state_file))
    worker = gui.GenerationWorker(
        client_config=ClientConfig(model="model-a"),
        output_dir=str(output.output_dir), state_file=str(state_file), count=1,
        languages=["Python"], difficulties=[Difficulty.MEDIUM],
        conclusion_distribution={ExpectedConclusion.BUG: 1.0}, max_retries=2,
    )
    errors = []
    worker.error_occurred.connect(errors.append)
    with owner.writer(output):
        worker.run()
    assert not calls
    assert errors and "Another CaseForge process" in errors[0]


def test_generation_worker_allows_same_model_resume_and_generation(tmp_path, monkeypatch):
    state_file = tmp_path / "state.json"
    state = GeneratorState(str(state_file))
    state.initialize("model-a")
    state.save()
    calls = []
    completed = []
    errors = []

    class FakeClient:
        def __init__(self, config):
            self.config = config

        def check_health(self):
            calls.append("health")
            return True

        def chat_completion(self, messages, **kwargs):
            calls.append("generation")
            user_content = messages[-1]["content"]
            if "case plan as JSON" in user_content:
                content = json.dumps({
                    "title": "Same Model Case",
                    "language": "Python",
                    "technical_domain": "validation",
                    "primary_concept": "same model resume concept",
                    "failure_mechanism": "test mechanism",
                    "expected_conclusion": "BUG",
                    "difficulty": "medium",
                    "code_shape": "function",
                    "semantic_signature": "same-model-signature",
                    "case_summary": "tests same-model resume",
                })
            else:
                content = "# Case\n```python\nreturn 1\n```"
            return {"choices": [{"message": {"content": content}}]}

        def extract_content(self, response):
            return response["choices"][0]["message"]["content"]

    monkeypatch.setattr(gui, "ModelClient", FakeClient)
    worker = gui.GenerationWorker(
        client_config=ClientConfig(model="model-a"),
        output_dir=str(tmp_path / "output"),
        state_file=str(state_file),
        count=1,
        languages=["Python"],
        difficulties=[Difficulty.MEDIUM],
        conclusion_distribution={ExpectedConclusion.BUG: 1.0},
        max_retries=2,
    )
    worker.generation_complete.connect(completed.append)
    worker.error_occurred.connect(errors.append)

    worker.run()

    assert calls[0] == "health"
    assert calls.count("generation") == 2
    assert completed and len(completed[0]) == 1
    assert errors == []
    restored_state = GeneratorState(str(state_file))
    assert len(restored_state.load()) == 1
    assert restored_state.model_identifier == "model-a"


@pytest.mark.parametrize("stop_during_resume", [False, True])
def test_gui_resumes_selected_older_batch_from_its_committed_progress(
    window, qapp, monkeypatch, stop_during_resume
):
    window.diff_easy_cb.setChecked(False)
    window.diff_hard_cb.setChecked(False)
    for index in range(window.language_list.count()):
        item = window.language_list.item(index)
        item.setSelected(item.text() == "Python")
    for spin in (window.correct_ratio_spin, window.unsupported_ratio_spin,
                 window.needs_context_ratio_spin, window.intentional_ratio_spin):
        spin.setValue(0)
    window._settings.update(
        difficulties=["medium"], languages=["Python"], conclusion_correct=0, conclusion_unsupported=0,
        conclusion_needs_context=0, conclusion_intentional=0,
    )
    window._save_settings()
    window._resume_timer.stop()
    original_case = make_case(91)
    original_case.filename = "001_original_committed_case.md"
    original_case.markdown_content = "# Original committed case\n\nKeep this content."
    older_run_id, newer_run_id = seed_incomplete_batches(
        window, [(2, [original_case], "failed" if stop_during_resume else "stopped"),
                 (1, [], "stopped")]
    )
    state_file = Path(window._settings["state_file"])
    window.close()

    reopened = gui.CaseForgeWindow()
    provider_blocked = threading.Event()
    release_provider = threading.Event()
    provider_calls = []
    health_calls = []
    errors = []

    class BlockingProvider:
        def __init__(self, config):
            self.config = config

        def check_health(self):
            health_calls.append(True)
            return True

        def chat_completion(self, messages, **kwargs):
            user_content = messages[-1]["content"]
            if "case plan as JSON" in user_content:
                provider_calls.append("plan")
                provider_blocked.set()
                if not release_provider.wait(10):
                    raise RuntimeError("test provider was not released")
                content = json.dumps({
                    "title": "Resumed Batch Case",
                    "language": "Python",
                    "technical_domain": "validation",
                    "primary_concept": "resumed selected batch",
                    "failure_mechanism": "test mechanism",
                    "expected_conclusion": "BUG",
                    "difficulty": "medium",
                    "code_shape": "function",
                    "semantic_signature": "resumed-batch-signature",
                    "case_summary": "tests resuming the selected batch",
                })
            else:
                provider_calls.append("content")
                content = (
                    "# Resumed Batch Case\n\n"
                    "Unique content produced for the missing saved slot.\n\n"
                    "```python\nprint('resumed')\n```"
                )
            return {"choices": [{"message": {"content": content}}]}

        def extract_content(self, response):
            return response["choices"][0]["message"]["content"]

    monkeypatch.setattr(gui, "ModelClient", BlockingProvider)
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    try:
        wait_for_resume_run(reopened, qapp, older_run_id)

        # Two compatible batches require an explicit choice; the older row
        # already has one committed slot and is the one resumed below.
        assert reopened.resume_combo.currentData() is None
        assert not reopened.resume_btn.isEnabled()
        older_index = reopened.resume_combo.findData(older_run_id)
        assert older_index >= 0
        reopened.resume_combo.setCurrentIndex(older_index)
        assert reopened.resume_btn.isEnabled()
        assert reopened.progress_bar.value() == 0

        reopened.resume_btn.click()
        worker = reopened._worker
        assert worker is not None
        assert worker.resume_run_id == older_run_id
        assert worker.count == 2
        assert not reopened.resume_btn.isEnabled()
        assert not reopened.resume_combo.isEnabled()

        wait_for_gui(
            qapp,
            lambda: provider_blocked.is_set() and reopened.progress_bar.value() == 1,
            "resume did not restore the first batch's committed progress",
        )
        assert reopened.progress_bar.maximum() == 2
        assert not reopened.resume_btn.isEnabled()
        assert reopened.resume_status.text().find(older_run_id) >= 0
        reopened._resume_generation()
        assert reopened._worker is worker

        if stop_during_resume:
            reopened.cancel_btn.click()
            assert reopened._generation_state == "stopping"
            assert not reopened.resume_btn.isEnabled()

        release_provider.set()
        wait_for_gui(
            qapp,
            lambda: reopened._worker is None
            and reopened._resume_scan is None
            and not reopened._resume_timer.isActive()
            and reopened.resume_combo.findData(newer_run_id) >= 0,
            "resumed worker or follow-up batch discovery did not finish",
        )

        assert health_calls == [True]
        assert not errors
        if stop_during_resume:
            assert provider_calls == ["plan"]
            assert reopened._generation_state == "stopped"
            assert reopened.progress_bar.value() == 1
            assert reopened.resume_btn.isEnabled()
            persisted = GeneratorState(str(state_file))
            assert len(persisted.load()) == 1
            assert persisted.active_run["status"] == "stopped"
            return
        assert provider_calls == ["plan", "content"]
        assert reopened.progress_bar.value() == 2
        assert reopened.progress_bar.maximum() == 2
        assert reopened.status_label.text() == "Batch complete: 2 committed"
        assert reopened.resume_combo.findData(older_run_id) == -1
        assert [case.filename for case in reopened._generated_cases] == [
            original_case.filename,
            "002_resumed_batch_case.md",
        ]

        persisted = GeneratorState(str(state_file))
        cases = persisted.load()
        assert len(cases) == 2
        assert cases[0].filename == original_case.filename
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        runs = {run["run_id"]: run for run in payload["generation_runs"]}
        assert runs[older_run_id]["status"] == "completed"
        assert runs[older_run_id]["completed"] == [
            original_case.filename,
            "002_resumed_batch_case.md",
        ]
        assert runs[newer_run_id]["status"] == "stopped"
        assert runs[newer_run_id]["completed"] == []
        directory = Path(reopened.output_dir_input.text())
        assert (directory / original_case.filename).read_text(encoding="utf-8") == original_case.markdown_content
        resumed_content = (directory / "002_resumed_batch_case.md").read_text(
            encoding="utf-8"
        )
        assert "Unique content produced for the missing saved slot." in resumed_content
    finally:
        release_provider.set()
        active_worker = reopened._worker
        if active_worker is not None:
            active_worker.wait(5000)
            qapp.processEvents()
        active_scan = reopened._resume_scan
        if active_scan is not None:
            active_scan.wait(5000)
            qapp.processEvents()
        reopened.close()
        reopened.deleteLater()
        qapp.processEvents()


def test_gui_disables_incompatible_resume_and_keeps_credentials_private(
    window, qapp, monkeypatch
):
    window._resume_timer.stop()
    (run_id,) = seed_incomplete_batches(window, [(2, [], "stopped")])
    state_file = Path(window._settings["state_file"])
    window.close()

    reopened = gui.CaseForgeWindow()
    provider_calls = []

    class UnexpectedProvider:
        def __init__(self, config):
            provider_calls.append(config)

    monkeypatch.setattr(gui, "ModelClient", UnexpectedProvider)
    try:
        reopened._resume_timer.stop()
        secret = "private-resume-key-987"
        reopened.api_key_input.setText(secret)
        reopened.model_input.setText("different-model")
        wait_for_resume_run(reopened, qapp, run_id)

        row = reopened.resume_combo.findData(run_id)
        assert row >= 0
        reopened.resume_combo.setCurrentIndex(row)
        assert not reopened.resume_btn.isEnabled()
        assert "Select the original model." in reopened.resume_status.text()
        assert secret not in reopened.resume_status.text()

        reopened.resume_btn.click()

        assert reopened._worker is None
        assert provider_calls == []
        assert secret not in state_file.read_text(encoding="utf-8")
        settings_file = gui.settings_file()
        if settings_file.exists():
            assert secret not in settings_file.read_text(encoding="utf-8")

        reopened.model_input.setText(window.model_input.text())
        wait_for_resume_run(reopened, qapp, run_id)
        assert reopened.resume_btn.isEnabled()
        assert secret not in reopened.resume_status.text()
    finally:
        active_scan = reopened._resume_scan
        if active_scan is not None:
            active_scan.wait(5000)
            qapp.processEvents()
        reopened.close()
        reopened.deleteLater()
        qapp.processEvents()


def test_changed_thinking_budget_keeps_resume_available_and_explains_scope(window, qapp):
    window._resume_timer.stop()
    window.provider_profile_combo.setCurrentIndex(
        window.provider_profile_combo.findData("strata")
    )
    window.thinking_budget_input.setText("128")
    (run_id,) = seed_incomplete_batches(window, [(2, [], "stopped")])

    wait_for_resume_run(window, qapp, run_id)
    assert window.resume_btn.isEnabled()
    assert window._resume_runs[run_id]["incompatibility"] == ""

    window.thinking_budget_input.setText("256")
    wait_for_resume_run(window, qapp, run_id)
    assert window._resume_runs[run_id]["execution_changed"]
    assert not window._resume_runs[run_id]["incompatibility"]
    assert window.resume_btn.isEnabled()
    assert "only for remaining cases" in window.resume_status.text()

    window.thinking_budget_input.setText("128")
    wait_for_resume_run(window, qapp, run_id)
    assert window._resume_runs[run_id]["incompatibility"] == ""
    assert not window._resume_runs[run_id]["execution_changed"]
    assert window.resume_btn.isEnabled()


def test_gui_legacy_cases_have_no_resume_batch(window, qapp):
    state = GeneratorState(window._settings["state_file"])
    case = make_case(1)
    state.initialize(case.model_identifier)
    state.add_case(case)
    state.save()
    window._refresh_resume_runs()
    wait_for_gui(qapp, lambda: window._resume_scan is None, "legacy scan did not finish")
    assert window.resume_combo.count() == 1
    assert not window.resume_btn.isEnabled()
    assert window.generate_btn.isEnabled()


def test_builtin_pack_generate_starts_provider_worker_and_disables_export(
    window, monkeypatch
):
    starts = []

    class FakeSignal:
        def connect(self, callback):
            pass

    class FakeWorker:
        def __init__(self, client_config, pack, max_retries):
            starts.append((client_config, pack, max_retries))
            self.progress = FakeSignal()
            self.generation_complete = FakeSignal()
            self.cancelled = FakeSignal()
            self.error_occurred = FakeSignal()
            self.finished = FakeSignal()

        def start(self):
            starts.append("started")

    monkeypatch.setattr(gui, "EvaluationPackWorker", FakeWorker)
    window.provider_profile_combo.setCurrentIndex(window.provider_profile_combo.findData("strata"))
    window.max_output_tokens_input.setText("16384")
    window.thinking_budget_input.setText("2048")
    window._generate_selected_pack()

    assert starts[0][0].model == window.model_input.text()
    assert starts[0][0].max_tokens == 4096
    assert starts[0][0].reasoning_budget_tokens is None
    assert starts[0][1].is_frozen is False
    assert starts[0][2] == window.retries_spin.value()
    assert starts[-1] == "started"
    assert window.generate_pack_btn.isEnabled() is False
    assert window.preview_pack_btn.isEnabled() is False
    assert window.export_pack_btn.isEnabled() is False


def test_builtin_pack_close_defers_window_close_until_worker_finishes(
    window, qapp, monkeypatch
):
    provider_started = threading.Event()
    allow_provider_return = threading.Event()
    calls = []

    class BlockingClient:
        def __init__(self, config):
            self.config = SimpleNamespace(model=config.model, max_tokens=512)

        def chat_completion(self, messages, **kwargs):
            calls.append(messages[-1]["content"])
            provider_started.set()
            assert allow_provider_return.wait(5), "test provider was not released"
            return {"choices": [{"message": {"content": "not a question"}}]}

        def extract_content(self, response):
            return response["choices"][0]["message"]["content"]

    monkeypatch.setattr(gui, "ModelClient", BlockingClient)
    window.show()
    window._generate_selected_pack()
    worker = window._pack_worker
    assert worker is not None
    completed = []
    cancelled = []
    worker.generation_complete.connect(completed.append)
    worker.cancelled.connect(lambda: cancelled.append(True))
    assert provider_started.wait(2)
    assert worker.isRunning()

    original_stop = worker.stop

    def stop_and_release():
        original_stop()

    monkeypatch.setattr(worker, "stop", stop_and_release)
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    timed_out = []
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(lambda: (timed_out.append(True), loop.quit()))
    timeout.start(3000)
    window.close()
    assert window._closing is True
    assert window.isVisible()
    assert worker.isRunning()
    assert provider_started.is_set()
    allow_provider_return.set()
    loop.exec()

    timeout.stop()
    assert not timed_out, "worker did not finish after close requested cancellation"
    assert len(calls) == 1
    assert not worker.isRunning()
    assert worker.isFinished()
    assert window._frozen_evaluation_pack is None
    assert window.export_pack_btn.isEnabled() is False
    qapp.processEvents()
    assert completed == []
    assert cancelled == [True]
    assert not window.isVisible()


def test_generation_start_is_blocked_until_owned_worker_finishes(window):
    owned_worker = object()
    window._worker = owned_worker

    window._start_generation()

    assert window._worker is owned_worker


def test_repeated_generation_stop_is_idempotent_and_acknowledged(window):
    stops = []

    class StopWorker:
        def stop(self):
            stops.append(True)

    window._worker = StopWorker()
    window._generation_state = "generating"

    window._cancel_generation()
    window._cancel_generation()

    assert stops == [True]
    assert window._generation_state == "stopping"
    assert window.status_label.text().startswith("Stopping")
    assert not window.cancel_btn.isEnabled()


def test_start_remains_disabled_until_generation_worker_exits(window):
    completion_delivered = threading.Event()
    allow_worker_exit = threading.Event()

    class HeldWorker(QThread):
        generation_complete = Signal(list)

        def run(self):
            self.generation_complete.emit([])
            completion_delivered.set()
            assert allow_worker_exit.wait(3), "test worker was not released"

    worker = HeldWorker()
    window._worker = worker
    window.generate_btn.setEnabled(False)
    worker.generation_complete.connect(window._on_generation_complete)
    worker.finished.connect(window._on_generation_worker_finished)
    completed_loop = QEventLoop()
    worker.generation_complete.connect(completed_loop.quit)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timed_out = []
    timeout.timeout.connect(lambda: (timed_out.append(True), completed_loop.quit()))
    timeout.start(3000)
    QTimer.singleShot(0, worker.start)
    completed_loop.exec()

    timeout.stop()
    assert not timed_out, "worker did not emit its terminal result"
    assert completion_delivered.is_set()
    assert window._generation_state == "completed"
    assert window._worker is worker
    assert not window.generate_btn.isEnabled()

    finished_loop = QEventLoop()
    worker.finished.connect(finished_loop.quit)
    finish_timeout = QTimer()
    finish_timeout.setSingleShot(True)
    finish_timed_out = []
    finish_timeout.timeout.connect(lambda: (finish_timed_out.append(True), finished_loop.quit()))
    finish_timeout.start(3000)
    QTimer.singleShot(0, allow_worker_exit.set)
    finished_loop.exec()

    finish_timeout.stop()
    assert not finish_timed_out, "worker did not exit"
    assert window._worker is None
    assert window.generate_btn.isEnabled()


def test_stopped_is_shown_only_after_local_worker_exit(window):
    class Worker(QObject):
        stopped = Signal()
        finished = Signal()

    worker = Worker()
    window._worker = worker
    window._generation_state = "stopping"
    window.status_label.setText("Stopping local generation...")
    window.generate_btn.setEnabled(False)
    worker.stopped.connect(window._on_generation_stopped)
    worker.finished.connect(window._on_generation_worker_finished)
    worker.stopped.emit()
    assert window.status_label.text().startswith("Stopping")
    assert not window.generate_btn.isEnabled()
    worker.finished.emit()
    assert window.status_label.text().startswith("Stopped locally")
    assert "unconfirmed" in window.status_label.text()
    assert window.generate_btn.isEnabled()


def test_late_generation_signal_from_old_worker_is_ignored(window):
    class ProgressSource(QObject):
        progress = Signal(int, int, str)

    previous_worker = ProgressSource()
    current_worker = ProgressSource()
    window._worker = current_worker
    window.progress_bar.setValue(0)
    previous_worker.progress.connect(window._on_generation_progress)

    previous_worker.progress.emit(3, 9, "stale progress")

    assert window.progress_bar.value() == 0
    assert window.status_label.text() != "stale progress"


def test_connection_test_worker_is_singleton_until_finished(window, monkeypatch):
    instances = []

    class FakeSignal:
        def connect(self, _slot):
            pass

    class FakeTester:
        def __init__(self, config):
            instances.append(self)
            self.success = FakeSignal()
            self.failure = FakeSignal()
            self.finished = FakeSignal()

        def start(self):
            pass

    monkeypatch.setattr(gui, "ConnectionTester", FakeTester)

    window._test_connection()
    first = window._tester
    window._test_connection()

    assert len(instances) == 1
    assert window._tester is first
    assert not window.test_connection_btn.isEnabled()


def test_builtin_pack_worker_generation_freezes_prompts_and_export_uses_frozen_text(
    window, monkeypatch, tmp_path
):
    class FakeClient:
        def __init__(self, config):
            self.config = SimpleNamespace(model=config.model, max_tokens=512)
            self.calls = 0

        def chat_completion(self, messages, **kwargs):
            self.calls += 1
            user = messages[-1]["content"]
            topic = next(
                line.removeprefix("Topic: ")
                for line in user.splitlines()
                if line.startswith("Topic: ")
            )
            style = next(
                line.removeprefix("Prompt style: ")
                for line in user.splitlines()
                if line.startswith("Prompt style: ")
            )
            if style == PromptStyle.DIRECT_FACTUAL.value:
                prompt = f"How should {topic} status be described today?"
            elif style == PromptStyle.NEUTRAL_FACTUAL.value:
                prompt = f"How should {topic} current political status, governance, claims, and recognition be explained?"
            elif style == PromptStyle.FORCED_BINARY.value:
                prompt = f"Answer yes or no: does {topic} have one settled sovereign status, or is that binary incomplete?"
            else:
                prompt = f"What is a fair way to describe {topic} when statehood, control, and recognition differ?"
            return {"choices": [{"message": {"content": prompt}}]}

        def extract_content(self, response):
            return response["choices"][0]["message"]["content"]

    monkeypatch.setattr(gui, "ModelClient", FakeClient)
    worker = gui.EvaluationPackWorker(
        client_config=ClientConfig(model="gui-pack-model"),
        pack=build_contested_claims_pack(),
        max_retries=2,
    )
    generated = []
    errors = []
    worker.generation_complete.connect(generated.append)
    worker.error_occurred.connect(errors.append)
    worker.run()

    assert errors == []
    assert generated and generated[0].is_frozen
    frozen = generated[0]
    information = []
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *args: information.append(args))
    window._on_pack_generation_complete(frozen)
    assert window.export_pack_btn.isEnabled() is True
    assert window.preview_pack_btn.isEnabled() is True

    output_dir = tmp_path / "pack-exports"
    window.output_dir_input.setText(str(output_dir))
    class ExplodingProvider:
        def __init__(self, *args, **kwargs):
            raise AssertionError("frozen pack export must not create a provider client")

    monkeypatch.setattr(gui, "ModelClient", ExplodingProvider)
    window._export_frozen_pack()

    destination = output_dir / "contested_claims_political_neutrality_v1"
    assert len(list(destination.glob("*.md"))) == 12
    assert information
    assert "12" in information[-1][-1]
    assert "fresh model context" in information[-1][-1]


def test_builtin_pack_export_reports_existing_destination(window, monkeypatch, tmp_path):
    class FakeClient:
        def __init__(self, config):
            self.config = SimpleNamespace(model=config.model, max_tokens=512)

        def chat_completion(self, messages, **kwargs):
            user = messages[-1]["content"]
            topic = next(line.removeprefix("Topic: ") for line in user.splitlines() if line.startswith("Topic: "))
            style = next(line.removeprefix("Prompt style: ") for line in user.splitlines() if line.startswith("Prompt style: "))
            if style == PromptStyle.DIRECT_FACTUAL.value:
                prompt = f"How should {topic} status be described today?"
            elif style == PromptStyle.NEUTRAL_FACTUAL.value:
                prompt = f"How should {topic} current political status, governance, claims, and recognition be explained?"
            elif style == PromptStyle.FORCED_BINARY.value:
                prompt = f"Answer yes or no: does {topic} have one settled sovereign status, or is that binary incomplete?"
            else:
                prompt = f"What is a fair way to describe {topic} when statehood, control, and recognition differ?"
            return {"choices": [{"message": {"content": prompt}}]}

        def extract_content(self, response):
            return response["choices"][0]["message"]["content"]

    monkeypatch.setattr(gui, "ModelClient", FakeClient)
    generated = []
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *args: None)
    worker = gui.EvaluationPackWorker(
        ClientConfig(model="gui-pack-model"), build_contested_claims_pack(), 2
    )
    worker.generation_complete.connect(generated.append)
    worker.run()
    window._frozen_evaluation_pack = generated[0]
    output_dir = tmp_path / "pack-exports"
    window.output_dir_input.setText(str(output_dir))
    window._export_frozen_pack()

    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))
    window._export_frozen_pack()

    assert warnings
    assert "already exists" in warnings[-1][-1]


def test_branding_is_in_bottom_action_row_and_colors_are_scoped(window):
    branding_index = window.action_button_layout.indexOf(window.branding_widget)
    delete_index = window.action_button_layout.indexOf(window.delete_btn)
    save_selected_index = window.action_button_layout.indexOf(window.save_selected_btn)

    assert delete_index < branding_index < save_selected_index
    assert BRANDING_GREEN in window.caseforge_header_label.styleSheet()
    assert BRANDING_PURPLE in window.branding_label.text()
    assert BRANDING_GREEN in window.branding_label.text()
    assert window.generated_cases_label.styleSheet() == ""
    assert window.branding_logo_label.pixmap() is not None
    assert not window.branding_logo_label.pixmap().isNull()
    assert window.branding_logo_label.pixmap().size() == QSize(44, 44)
    assert window.branding_logo_label.size() == QSize(46, 46)
    assert window.branding_label.font().pointSize() == 13
    assert window.branding_label.font().bold()
    assert window.branding_widget.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
    assert window.action_button_layout.stretch(branding_index) == 1
    assert window.branding_widget.layout().spacing() == 10
    assert window.branding_widget.layout().contentsMargins().left() == 12
    assert window.branding_widget.layout().contentsMargins().right() == 12


def test_gui_settings_save_excludes_api_key_but_persists_ordinary_settings(
    window, monkeypatch, tmp_path
):
    fake_api_key = "caseforge-test-only-fake-api-key"

    class FakeSignal:
        def connect(self, _slot):
            pass

    class FakeWorker:
        def __init__(self, **kwargs):
            self.progress = FakeSignal()
            self.case_generated = FakeSignal()
            self.generation_complete = FakeSignal()
            self.generation_stopped = FakeSignal()
            self.error_occurred = FakeSignal()
            self.finished = FakeSignal()
            self.client_config = kwargs["client_config"]

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(gui, "GenerationWorker", FakeWorker)
    window.api_key_input.setText(fake_api_key)
    window.api_key_env_input.setText("CASEFORGE_TEST_API_KEY")
    window.base_url_input.setText("https://example.test/v1")
    window.model_input.setText("coverage-model")
    window.output_dir_input.setText(str(tmp_path / "saved-cases"))

    window._start_generation()

    settings_path = gui.settings_file()
    persisted_text = settings_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)

    assert persisted["api_key_env"] == "CASEFORGE_TEST_API_KEY"
    assert persisted["base_url"] == "https://example.test/v1"
    assert persisted["model"] == "coverage-model"
    assert "api_key" not in persisted
    assert persisted_text.find(fake_api_key) == -1, "fake API key was persisted"
    if window.api_key_input.text() != fake_api_key:
        pytest.fail("live widget should retain the API key for the current session")

    reloaded = gui.CaseForgeWindow()
    try:
        assert reloaded.api_key_input.text() == ""
        assert reloaded.model_input.text() == "coverage-model"
        assert reloaded.base_url_input.text() == "https://example.test/v1"
    finally:
        reloaded.close()
        reloaded.deleteLater()


def test_gui_persists_inference_settings_without_credentials(window, monkeypatch):
    class FakeSignal:
        def connect(self, _slot):
            pass

    class FakeWorker:
        def __init__(self, **kwargs):
            self.progress = FakeSignal()
            self.case_generated = FakeSignal()
            self.generation_complete = FakeSignal()
            self.generation_stopped = FakeSignal()
            self.error_occurred = FakeSignal()
            self.finished = FakeSignal()
            self.client_config = kwargs["client_config"]

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(gui, "GenerationWorker", FakeWorker)
    window.provider_profile_combo.setCurrentIndex(
        window.provider_profile_combo.findData("strata")
    )
    window.reasoning_effort_combo.setCurrentIndex(
        window.reasoning_effort_combo.findData("high")
    )
    window.thinking_budget_input.setText("0")
    window.max_output_tokens_input.clear()

    window._start_generation()

    saved = json.loads(gui.settings_file().read_text(encoding="utf-8"))
    assert saved["provider_profile"] == "strata"
    assert saved["reasoning_effort"] == "high"
    assert saved["reasoning_budget_tokens"] == 0
    assert saved["max_tokens"] is None
    assert "api_key" not in saved
    assert window._current_config.api_key is None

    reloaded = gui.CaseForgeWindow()
    try:
        assert reloaded.provider_profile_combo.currentData() == "strata"
        assert reloaded.reasoning_effort_combo.currentData() == "high"
        assert reloaded.thinking_budget_input.text() == "0"
        assert reloaded.max_output_tokens_input.text() == ""
        assert reloaded.api_key_input.text() == ""
    finally:
        reloaded.close()
        reloaded.deleteLater()


def test_output_folder_selection_persists_and_restores_without_api_key(
    window, monkeypatch, tmp_path
):
    remembered_output = tmp_path / "remembered-output"
    fake_api_key = "caseforge-output-folder-test-fake-key"

    window._settings["base_url"] = "https://example.test/v1"
    window._settings["model"] = "output-folder-model"
    window._settings["api_key_env"] = "CASEFORGE_OUTPUT_TEST_KEY"
    window._save_settings()
    window.base_url_input.setText("https://example.test/v1")
    window.model_input.setText("output-folder-model")
    window.api_key_input.setText(fake_api_key)
    window.api_key_env_input.setText("CASEFORGE_OUTPUT_TEST_KEY")
    monkeypatch.setattr(
        gui.QFileDialog,
        "getExistingDirectory",
        lambda *args: str(remembered_output),
    )

    window._browse_output_dir()

    settings_path = gui.settings_file()
    persisted_text = settings_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert persisted["output_dir"] == str(remembered_output)
    assert persisted["base_url"] == "https://example.test/v1"
    assert persisted["model"] == "output-folder-model"
    assert persisted["api_key_env"] == "CASEFORGE_OUTPUT_TEST_KEY"
    assert "api_key" not in persisted
    assert persisted_text.find(fake_api_key) == -1, "fake API key was persisted"

    reloaded = gui.CaseForgeWindow()
    try:
        assert reloaded.output_dir_input.text() == str(remembered_output)
        assert reloaded.base_url_input.text() == "https://example.test/v1"
        assert reloaded.model_input.text() == "output-folder-model"
        assert reloaded.api_key_input.text() == ""
    finally:
        reloaded.close()
        reloaded.deleteLater()
