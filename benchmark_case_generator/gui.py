"""PySide6 GUI for CaseForge - Benchmark Case Generator."""

import sys
import json
import os
from threading import Event
from pathlib import Path
from datetime import datetime
from typing import Optional
from types import SimpleNamespace

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QLineEdit, QPushButton, QTextEdit, QComboBox,
    QSpinBox, QFileDialog, QProgressBar, QMessageBox, QSplitter,
    QListWidget, QListWidgetItem, QCheckBox, QFormLayout, QTabWidget,
    QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QMenu, QStatusBar,
    QFrame, QScrollArea, QSizePolicy
)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QSize, QTimer
from PySide6.QtGui import QFont, QIcon, QAction, QPixmap

from benchmark_case_generator import __version__
from benchmark_case_generator.client import (
    ClientConfig, InferenceSettingsError, LEGACY_MAX_TOKENS, ModelClient,
)
from benchmark_case_generator.credentials import (
    CredentialScopeError,
    CredentialStoreError,
    CredentialStoreLockedError,
    CredentialStoreUnavailableError,
    DEFAULT_BASE_URL,
    ResolvedCredential,
    SecureCredentialStore,
    build_persisted_settings,
    normalize_endpoint_identity,
    redact_secret,
    resolve_credential,
    sanitize_loaded_settings,
)
from benchmark_case_generator.diversity import DiversityTracker
from benchmark_case_generator.storage import (
    GeneratorState,
    OutputManager,
    StateRecoveryError,
    WriterLockError,
    _atomic_json_replace,
)
from benchmark_case_generator.lifecycle import GenerationControl, GenerationCancelled
from benchmark_case_generator.generation import (
    CaseGenerator,
    DEFAULT_CONCLUSION_DISTRIBUTION,
    TECHNICAL_DOMAINS,
    LANGUAGES,
    validate_conclusion_distribution,
)
from benchmark_case_generator.models import ExpectedConclusion, Difficulty, CasePlan, GeneratedCase
from benchmark_case_generator.case_packs import (
    EvaluationPack,
    EvaluationPackGenerator,
    PackGenerationCancelled,
    export_evaluation_pack,
    get_builtin_evaluation_pack,
    get_builtin_evaluation_packs,
)
from benchmark_case_generator.resources import (
    APP_NAME,
    APP_ORGANIZATION,
    default_output_dir,
    default_state_file,
    load_application_icon,
    resolve_user_path,
    resource_path,
    settings_file,
)
from benchmark_case_generator.theme import (
    BRANDING_GREEN,
    BRANDING_GREEN_HOVER,
    taskpuppy_brand_html,
)


def create_credential_store() -> SecureCredentialStore:
    """Create the default OS-backed credential store for the GUI."""
    return SecureCredentialStore()


def _case_generator(client, output_dir, state_file, languages, difficulties,
                    conclusion_distribution, max_retries, control=None):
    return CaseGenerator(
        client=client, diversity_tracker=DiversityTracker(),
        output_manager=OutputManager(output_dir), state=GeneratorState(state_file),
        conclusion_distribution=conclusion_distribution, max_retries=max_retries,
        languages=languages or LANGUAGES, difficulties=difficulties, control=control,
    )


class ResumeDiscovery(QThread):
    """Inspect a snapshot under the writer locks without running recovery."""

    def __init__(self, generation_options):
        super().__init__()
        self.options = generation_options
        self.runs = []
        self.error = ""

    def run(self):
        try:
            options = dict(self.options)
            config = options.pop("client_config")
            self.runs = _case_generator(SimpleNamespace(config=config), **options).discover_runs()
        except WriterLockError:
            self.error = "Another writer owns this state or output folder. Refresh after it exits."
        except StateRecoveryError as error:
            # Storage errors are actionable. Mask any current key even if an
            # externally-created filename contains it.
            self.error = redact_secret(str(error), config.api_key)
        except InferenceSettingsError as error:
            self.error = redact_secret(str(error), config.api_key)
        except ValueError:
            self.error = "Check the endpoint and generation settings, then refresh saved batches."
        except (OSError, RuntimeError):
            self.error = "Unable to check the selected state and output folder. Check access and refresh."


class GenerationWorker(QThread):
    """Background worker for case generation."""
    
    progress = Signal(int, int, str)  # current, total, status
    case_generated = Signal(object)  # GeneratedCase
    cases_restored = Signal(list)  # committed history after locked recovery
    generation_complete = Signal(list)  # list of GeneratedCase
    generation_stopped = Signal()
    error_occurred = Signal(str)
    
    def __init__(
        self,
        client_config: ClientConfig,
        output_dir: str,
        state_file: str,
        count: int,
        languages: list[str],
        difficulties: list[Difficulty],
        conclusion_distribution: dict[ExpectedConclusion, float],
        max_retries: int,
        resume_run_id: Optional[str] = None,
    ):
        super().__init__()
        self.client_config = client_config
        self.output_dir = output_dir
        self.state_file = state_file
        self.count = count
        self.languages = languages
        self.difficulties = difficulties
        self.conclusion_distribution = conclusion_distribution
        self.max_retries = max_retries
        self.resume_run_id = resume_run_id
        self.control = GenerationControl()
    
    def run(self):
        try:
            client = ModelClient(self.client_config)
            client.cancel_requested = lambda: self.control.stop_requested

            def check_connection():
                self.control.admit_request()
                healthy = client.check_health()
                self.control.check()
                if not healthy:
                    raise RuntimeError("Model endpoint is not reachable")
            
            generator = _case_generator(
                client, self.output_dir, self.state_file, self.languages,
                self.difficulties, self.conclusion_distribution, self.max_retries, self.control,
            )

            generated = generator.generate_cases(
                self.count, resume=self.resume_run_id is not None, resume_run_id=self.resume_run_id,
                on_case=self.case_generated.emit, on_progress=self.progress.emit,
                before_generation=check_connection,
                on_restored=self.cases_restored.emit if self.resume_run_id is not None else None,
            )
            self.generation_complete.emit(generated)
        except GenerationCancelled:
            self.generation_stopped.emit()
        except Exception as e:
            self.error_occurred.emit(redact_secret(str(e), self.client_config.api_key))
    
    def stop(self):
        self.control.request_stop()


class EvaluationPackWorker(QThread):
    """Generate one complete built-in pack in the background."""

    progress = Signal(int, int, str)
    generation_complete = Signal(object)  # frozen EvaluationPack
    cancelled = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        client_config: ClientConfig,
        pack: EvaluationPack,
        max_retries: int,
    ):
        super().__init__()
        self.client_config = client_config
        self.pack = pack
        self.max_retries = max_retries
        self._stop_requested = Event()

    def run(self):
        try:
            if self._stop_requested.is_set():
                self.cancelled.emit()
                return
            client = ModelClient(self.client_config)
            generator = EvaluationPackGenerator(
                client=client,
                pack=self.pack,
                max_retries=self.max_retries,
            )
            frozen_pack = generator.generate(
                progress_callback=lambda current, total, status: self.progress.emit(
                    current, total, status
                ),
                cancel_requested=self._stop_requested.is_set,
            )
            if self._stop_requested.is_set():
                self.cancelled.emit()
                return
            self.generation_complete.emit(frozen_pack)
        except PackGenerationCancelled:
            self.cancelled.emit()
        except Exception as error:
            self.error_occurred.emit(redact_secret(str(error), self.client_config.api_key))

    def stop(self):
        """Request cooperative cancellation at the next safe boundary."""
        self._stop_requested.set()


class ConnectionTester(QThread):
    """Background worker for testing model connection."""
    success = Signal(str)
    failure = Signal(str)
    
    def __init__(self, client_config: ClientConfig):
        super().__init__()
        self.client_config = client_config
        self._stop_requested = Event()

    def stop(self):
        self._stop_requested.set()
    
    def run(self):
        try:
            client = ModelClient(self.client_config)
            client.cancel_requested = self._stop_requested.is_set
            if client.check_health():
                self.success.emit("Provider responded successfully")
            else:
                self.failure.emit("Endpoint unreachable or not responding")
        except GenerationCancelled:
            return
        except InferenceSettingsError as error:
            self.failure.emit(redact_secret(str(error), self.client_config.api_key))
        except Exception:
            self.failure.emit("Connection test failed")


class CasePreviewDialog(QDialog):
    """Dialog for previewing a generated case."""
    
    def __init__(self, case: GeneratedCase, parent=None):
        super().__init__(parent)
        self.case = case
        self.setWindowTitle(f"Preview: {case.plan.title}")
        self.setMinimumSize(800, 600)
        
        layout = QVBoxLayout(self)
        
        # Metadata section
        meta_group = QGroupBox("Case Metadata")
        meta_layout = QFormLayout(meta_group)
        meta_layout.addRow("Title:", QLabel(case.plan.title))
        meta_layout.addRow("Language:", QLabel(case.plan.language))
        meta_layout.addRow("Domain:", QLabel(case.plan.technical_domain))
        meta_layout.addRow("Difficulty:", QLabel(case.plan.difficulty.value))
        meta_layout.addRow("Conclusion Type:", QLabel(case.plan.expected_conclusion.value))
        meta_layout.addRow("Concept:", QLabel(case.plan.primary_concept))
        layout.addWidget(meta_group)
        
        # Markdown content
        content_group = QGroupBox("Benchmark Prompt (Markdown)")
        content_layout = QVBoxLayout(content_group)
        text_edit = QTextEdit()
        text_edit.setPlainText(case.markdown_content or "")
        text_edit.setReadOnly(True)
        text_edit.setFont(QFont("Monospace", 9))
        content_layout.addWidget(text_edit)
        layout.addWidget(content_group, stretch=1)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class EvaluationPackPreviewDialog(QDialog):
    """Preview frozen public prompts without exposing private evaluator data."""

    def __init__(self, pack: EvaluationPack, parent=None):
        super().__init__(parent)
        self.pack = pack
        self.setWindowTitle(f"Preview: {pack.title}")
        self.setMinimumSize(800, 600)

        layout = QVBoxLayout(self)
        body = QHBoxLayout()

        self.case_list = QListWidget()
        self.case_list.setMinimumWidth(230)
        for case in pack.cases:
            self.case_list.addItem(case.case_id)
        body.addWidget(self.case_list)

        self.prompt_text = QTextEdit()
        self.prompt_text.setReadOnly(True)
        body.addWidget(self.prompt_text, stretch=1)
        layout.addLayout(body, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.case_list.currentRowChanged.connect(self._show_case)
        if pack.cases:
            self.case_list.setCurrentRow(0)

    def _show_case(self, row: int):
        if 0 <= row < len(self.pack.cases):
            self.prompt_text.setPlainText(self.pack.cases[row].prompt or "")


class CaseForgeWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self, credential_store: Optional[SecureCredentialStore] = None):
        super().__init__()
        self.setWindowTitle("CaseForge - Benchmark Case Generator")
        self.setMinimumSize(1200, 800)

        application_icon = load_application_icon()
        if not application_icon.isNull():
            self.setWindowIcon(application_icon)
        
        # State
        self._generated_cases: list[GeneratedCase] = []
        self._worker: Optional[GenerationWorker] = None
        self._current_config: Optional[ClientConfig] = None
        self._pack_worker: Optional[EvaluationPackWorker] = None
        self._tester: Optional[ConnectionTester] = None
        self._closing = False
        self._generation_state = "idle"
        self._state_unreadable = False
        self._resume_scan = None
        self._resume_revision = 0
        self._resume_runs = {}
        self._resume_timer = QTimer(self)
        self._resume_timer.setSingleShot(True)
        self._resume_timer.setInterval(120)
        self._resume_timer.timeout.connect(self._refresh_resume_runs)
        self._frozen_evaluation_pack: Optional[EvaluationPack] = None
        self._credential_store = (
            credential_store if credential_store is not None else create_credential_store()
        )
        self._stored_credential_endpoint: Optional[str] = None
        self._stored_credential_checked_endpoint: Optional[str] = None
        self._stored_credential_value: Optional[str] = None
        self._credential_store_state = "not_saved"
        self._credential_store_backend: Optional[str] = None
        self._credential_store_message = ""
        self._legacy_credential_notice = ""
        self._credential_lookup_timer = QTimer(self)
        self._credential_lookup_timer.setSingleShot(True)
        self._credential_lookup_timer.setInterval(200)
        self._credential_lookup_timer.timeout.connect(self._on_credential_lookup_timeout)
        
        # Load settings
        self._load_settings()
        
        # Setup UI
        self._setup_ui()
        self._setup_status_bar()
        self._sync_credential_for_current_endpoint(update_remember_checkbox=True)
        
        # Load existing cases
        self._load_existing_cases()
        self._watch_resume_settings()
        self._schedule_resume_refresh()
    
    @staticmethod
    def _default_settings() -> dict:
        return {
            "base_url": DEFAULT_BASE_URL,
            "model": "qwen",
            "api_key_env": "",
            "provider_profile": "openai-compatible",
            "reasoning_effort": None,
            "reasoning_budget_tokens": None,
            "max_tokens": LEGACY_MAX_TOKENS,
            "output_dir": str(default_output_dir()),
            "state_file": str(default_state_file()),
            "count": 10,
            "max_retries": 5,
            "languages": [],
            "difficulties": ["easy", "medium", "hard"],
            "conclusion_bug": 0.40,
            "conclusion_correct": 0.30,
            "conclusion_unsupported": 0.15,
            "conclusion_needs_context": 0.10,
            "conclusion_intentional": 0.05,
        }

    def _load_settings(self):
        """Load saved settings while scrubbing any legacy credential fields."""
        settings_path = settings_file()
        defaults = self._default_settings()
        raw_settings = {}
        if settings_path.exists():
            try:
                with open(settings_path, "r", encoding="utf-8") as f:
                    raw_settings = json.load(f)
            except (OSError, json.JSONDecodeError):
                raw_settings = {}

        self._settings, scrubbed_legacy = sanitize_loaded_settings(raw_settings, defaults)

        output_raw = self._settings.get("output_dir")
        if not isinstance(output_raw, str) or not output_raw.strip():
            output_raw = defaults["output_dir"]
        state_raw = self._settings.get("state_file")
        if not isinstance(state_raw, str) or not state_raw.strip():
            state_raw = defaults["state_file"]

        self._settings["output_dir"] = str(resolve_user_path(output_raw))
        self._settings["state_file"] = str(resolve_user_path(state_raw))

        if scrubbed_legacy:
            try:
                self._save_settings()
            except OSError:
                self._legacy_credential_notice = (
                    "Legacy plaintext credential data in settings.json was ignored, "
                    "but settings.json could not be rewritten. Remove it manually and "
                    "enable Remember API key to store credentials securely."
                )
            else:
                self._legacy_credential_notice = (
                    "Legacy plaintext credential data was removed from settings.json. "
                    "Re-enter your API key and enable Remember API key to store it securely."
                )
    
    def _save_settings(self):
        """Save current non-secret settings atomically using an explicit allowlist."""
        persisted = build_persisted_settings(
            self._settings, default_base_url=DEFAULT_BASE_URL
        )
        _atomic_json_replace(settings_file(), persisted)
    
    def _setup_ui(self):
        """Setup the main user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel - Configuration
        left_panel = QScrollArea()
        left_panel.setWidgetResizable(True)
        left_panel.setWidget(self._create_left_panel())
        main_layout.addWidget(left_panel, stretch=1)
        
        # Right panel - Results
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, stretch=2)
    
    def _create_left_panel(self) -> QWidget:
        """Create the left configuration panel."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(15)
        
        # Model/Provider section
        provider_group = self._create_provider_group()
        layout.addWidget(provider_group)
        
        # Generation Settings section
        settings_group = self._create_settings_group()
        layout.addWidget(settings_group)
        
        # Conclusion Distribution section
        distribution_group = self._create_distribution_group()
        layout.addWidget(distribution_group)

        # Built-in evaluation packs
        layout.addWidget(self._create_builtin_packs_group())
        
        # Generate button
        self.generate_btn = QPushButton("Start New Batch")
        self.generate_btn.clicked.connect(self._start_generation)
        self.generate_btn.setMinimumHeight(50)
        self.generate_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {BRANDING_GREEN};
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 5px;
            }}
            QPushButton:hover {{
                background-color: {BRANDING_GREEN_HOVER};
            }}
            QPushButton:disabled {{
                background-color: #cccccc;
            }}
        """)
        layout.addWidget(self.generate_btn)

        resume_row = QHBoxLayout()
        self.resume_combo = QComboBox()
        self.resume_combo.setAccessibleName("Saved generation batch")
        self.resume_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.resume_combo.currentIndexChanged.connect(self._update_resume_control)
        resume_row.addWidget(self.resume_combo, 1)
        self.resume_btn = QPushButton("Resume Batch")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self._resume_generation)
        resume_row.addWidget(self.resume_btn)
        self.refresh_resume_btn = QPushButton("Refresh Batches")
        self.refresh_resume_btn.clicked.connect(self._refresh_resume_runs)
        resume_row.addWidget(self.refresh_resume_btn)
        layout.addLayout(resume_row)
        self.resume_status = QLabel()
        self.resume_status.setTextFormat(Qt.TextFormat.PlainText)
        self.resume_status.setWordWrap(True)
        layout.addWidget(self.resume_status)
        
        # Progress section
        self.progress_group = QGroupBox("Generation Progress")
        progress_layout = QVBoxLayout(self.progress_group)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m committed")
        progress_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        progress_layout.addWidget(self.status_label)
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._cancel_generation)
        self.cancel_btn.setEnabled(False)
        progress_layout.addWidget(self.cancel_btn)
        
        layout.addWidget(self.progress_group)
        
        layout.addStretch()
        
        return widget
    
    def _create_provider_group(self) -> QGroupBox:
        """Create the provider configuration group."""
        group = QGroupBox("Model / Provider Configuration")
        layout = QFormLayout(group)
        
        # Base URL
        self.base_url_input = QLineEdit(str(self._settings.get("base_url") or DEFAULT_BASE_URL))
        self.base_url_input.setPlaceholderText(DEFAULT_BASE_URL)
        self.base_url_input.textChanged.connect(self._on_base_url_changed)
        self.base_url_input.editingFinished.connect(self._on_base_url_editing_finished)
        layout.addRow("API Endpoint:", self.base_url_input)
        
        # Model
        self.model_input = QLineEdit(str(self._settings.get("model") or "qwen"))
        self.model_input.setPlaceholderText("qwen")
        layout.addRow("Model ID:", self.model_input)

        # Direct graphical secret entry keeps normal users from needing to
        # configure an environment variable. Remembered credentials are stored
        # only in a verified OS credential store, never in settings.json.
        api_key_row = QWidget()
        api_key_layout = QHBoxLayout(api_key_row)
        api_key_layout.setContentsMargins(0, 0, 0, 0)
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setClearButtonEnabled(True)
        self.api_key_input.setPlaceholderText("Optional API key")
        self.api_key_input.textChanged.connect(self._update_credential_status_ui)
        self.toggle_api_key_btn = QPushButton("Show")
        self.toggle_api_key_btn.setCheckable(True)
        self.toggle_api_key_btn.setAccessibleName("Show or hide API key")
        self.toggle_api_key_btn.toggled.connect(self._toggle_api_key_visibility)
        api_key_layout.addWidget(self.api_key_input, 1)
        api_key_layout.addWidget(self.toggle_api_key_btn)
        layout.addRow("API Key:", api_key_row)

        credential_controls_row = QWidget()
        credential_controls_layout = QHBoxLayout(credential_controls_row)
        credential_controls_layout.setContentsMargins(0, 0, 0, 0)
        self.remember_api_key_cb = QCheckBox("Remember API key")
        self.remember_api_key_cb.setToolTip(
            "Save the API key securely in your native OS credential store for this endpoint. "
            "API keys are never saved in plaintext settings."
        )
        self.remember_api_key_cb.toggled.connect(self._update_credential_status_ui)
        self.forget_api_key_btn = QPushButton("Forget Saved Key")
        self.forget_api_key_btn.setEnabled(False)
        self.forget_api_key_btn.setToolTip(
            "Remove the saved API key for the current endpoint from your OS credential store."
        )
        self.forget_api_key_btn.clicked.connect(self._forget_saved_api_key)
        credential_controls_layout.addWidget(self.remember_api_key_cb)
        credential_controls_layout.addStretch()
        credential_controls_layout.addWidget(self.forget_api_key_btn)
        layout.addRow("", credential_controls_row)

        self.credential_status_label = QLabel()
        self.credential_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.credential_status_label.setWordWrap(True)
        self.credential_status_label.setStyleSheet("color: #555555;")
        layout.addRow("Credential:", self.credential_status_label)
        
        # API Key Env
        self.api_key_env_input = QLineEdit(str(self._settings.get("api_key_env") or ""))
        self.api_key_env_input.setPlaceholderText("OPENAI_API_KEY (optional)")
        self.api_key_env_input.textChanged.connect(self._update_credential_status_ui)
        layout.addRow("API Key Env Var:", self.api_key_env_input)
        
        # Save Configuration and Test Connection buttons
        provider_actions_row = QWidget()
        provider_actions_layout = QHBoxLayout(provider_actions_row)
        provider_actions_layout.setContentsMargins(0, 0, 0, 0)
        self.save_provider_settings_btn = QPushButton("Save Configuration")
        self.save_provider_settings_btn.setToolTip(
            "Save provider settings and, if Remember API key is enabled, store or replace the API key securely."
        )
        self.save_provider_settings_btn.clicked.connect(self._save_provider_settings)
        self.test_connection_btn = QPushButton("Test Connection")
        self.test_connection_btn.clicked.connect(self._test_connection)
        provider_actions_layout.addWidget(self.save_provider_settings_btn)
        provider_actions_layout.addWidget(self.test_connection_btn)
        layout.addRow("", provider_actions_row)
        
        # Connection status
        self.connection_status = QLabel("Not tested")
        self.connection_status.setStyleSheet("color: gray;")
        layout.addRow("Status:", self.connection_status)

        self.provider_profile_combo = QComboBox()
        self.provider_profile_combo.addItem("Generic OpenAI-compatible", "openai-compatible")
        self.provider_profile_combo.addItem("Strata (reasoning-capable model)", "strata")
        index = self.provider_profile_combo.findData(self._settings["provider_profile"])
        self.provider_profile_combo.setCurrentIndex(max(index, 0))
        self.provider_profile_combo.setToolTip(
            "Select Strata only for a Strata endpoint and a model that supports these reasoning controls."
        )
        layout.addRow("Request Profile:", self.provider_profile_combo)

        self.reasoning_effort_combo = QComboBox()
        for label, value in (
            ("Provider Default", None), ("Off", "none"), ("Low", "low"),
            ("Medium", "medium"), ("High", "high"), ("XHigh", "xhigh"),
        ):
            self.reasoning_effort_combo.addItem(label, value)
        index = self.reasoning_effort_combo.findData(self._settings["reasoning_effort"])
        self.reasoning_effort_combo.setCurrentIndex(max(index, 0))
        self.reasoning_effort_combo.setToolTip(
            "Strata reasoning effort for compatible models. Provider Default omits the override. "
            "On Qwen, Strata treats High and XHigh alike."
        )
        layout.addRow("Reasoning Effort:", self.reasoning_effort_combo)

        def budget_field(setting, tooltip):
            value = self._settings[setting]
            field = QLineEdit("" if value is None else str(value))
            field.setPlaceholderText("Provider Default")
            field.setToolTip(tooltip)
            return field

        self.thinking_budget_input = budget_field(
            "reasoning_budget_tokens",
            "Strata token budget for internal reasoning. Blank uses the provider default. "
            "Zero removes the thinking cap. Use reasoning effort Off to turn thinking off.",
        )
        layout.addRow("Thinking Budget:", self.thinking_budget_input)
        self.max_output_tokens_input = budget_field(
            "max_tokens",
            "Total output per software case request. On Strata it includes reasoning and answer tokens. "
            "Blank uses Strata's default. Context capacity is the model's separate limit on the prompt and output.",
        )
        layout.addRow("Maximum Output Tokens:", self.max_output_tokens_input)
        
        return group
    
    def _create_settings_group(self) -> QGroupBox:
        """Create the generation settings group."""
        group = QGroupBox("Generation Settings")
        layout = QFormLayout(group)
        
        # Number of cases
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 100)
        self.count_spin.setValue(self._settings.get("count", 10))
        layout.addRow("Number of Cases:", self.count_spin)
        
        # Languages
        self.language_list = QListWidget()
        self.language_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.language_list.setMaximumHeight(150)
        for lang in LANGUAGES:
            item = QListWidgetItem(lang)
            self.language_list.addItem(item)
            if lang in self._settings.get("languages", []):
                item.setSelected(True)
        layout.addRow("Languages:", self.language_list)
        
        # Difficulties
        diff_widget = QWidget()
        diff_layout = QHBoxLayout(diff_widget)
        diff_layout.setContentsMargins(0, 0, 0, 0)
        self.diff_easy_cb = QCheckBox("Easy")
        self.diff_medium_cb = QCheckBox("Medium")
        self.diff_hard_cb = QCheckBox("Hard")
        
        diffs = self._settings.get("difficulties", ["easy", "medium", "hard"])
        self.diff_easy_cb.setChecked("easy" in diffs)
        self.diff_medium_cb.setChecked("medium" in diffs)
        self.diff_hard_cb.setChecked("hard" in diffs)
        
        diff_layout.addWidget(self.diff_easy_cb)
        diff_layout.addWidget(self.diff_medium_cb)
        diff_layout.addWidget(self.diff_hard_cb)
        layout.addRow("Difficulties:", diff_widget)
        
        # Max retries
        self.retries_spin = QSpinBox()
        self.retries_spin.setRange(1, 20)
        self.retries_spin.setValue(self._settings.get("max_retries", 5))
        layout.addRow("Max Retries:", self.retries_spin)
        
        # Output directory
        output_widget = QWidget()
        output_layout = QHBoxLayout(output_widget)
        output_layout.setContentsMargins(0, 0, 0, 0)
        self.output_dir_input = QLineEdit(self._settings.get("output_dir", "./generated_tests"))
        output_btn = QPushButton("Browse...")
        output_btn.clicked.connect(self._browse_output_dir)
        output_layout.addWidget(self.output_dir_input)
        output_layout.addWidget(output_btn)
        layout.addRow("Output Folder:", output_widget)
        
        return group
    
    def _create_distribution_group(self) -> QGroupBox:
        """Create the conclusion distribution group."""
        group = QGroupBox("Expected Result Distribution")
        layout = QFormLayout(group)
        
        # BUG ratio
        self.bug_ratio_spin = QSpinBox()
        self.bug_ratio_spin.setRange(0, 100)
        self.bug_ratio_spin.setValue(int(self._settings.get("conclusion_bug", 40) * 100))
        self.bug_ratio_spin.setSuffix("%")
        layout.addRow("Concrete Defect:", self.bug_ratio_spin)
        
        # CORRECT ratio
        self.correct_ratio_spin = QSpinBox()
        self.correct_ratio_spin.setRange(0, 100)
        self.correct_ratio_spin.setValue(int(self._settings.get("conclusion_correct", 30) * 100))
        self.correct_ratio_spin.setSuffix("%")
        layout.addRow("Correct / Handled:", self.correct_ratio_spin)
        
        # UNSUPPORTED ratio
        self.unsupported_ratio_spin = QSpinBox()
        self.unsupported_ratio_spin.setRange(0, 100)
        self.unsupported_ratio_spin.setValue(int(self._settings.get("conclusion_unsupported", 15) * 100))
        self.unsupported_ratio_spin.setSuffix("%")
        layout.addRow("Unsupported Evidence:", self.unsupported_ratio_spin)
        
        # NEEDS_CONTEXT ratio
        self.needs_context_ratio_spin = QSpinBox()
        self.needs_context_ratio_spin.setRange(0, 100)
        self.needs_context_ratio_spin.setValue(int(self._settings.get("conclusion_needs_context", 10) * 100))
        self.needs_context_ratio_spin.setSuffix("%")
        layout.addRow("Needs Context:", self.needs_context_ratio_spin)
        
        # INTENTIONAL ratio
        self.intentional_ratio_spin = QSpinBox()
        self.intentional_ratio_spin.setRange(0, 100)
        self.intentional_ratio_spin.setValue(int(self._settings.get("conclusion_intentional", 5) * 100))
        self.intentional_ratio_spin.setSuffix("%")
        layout.addRow("Intentional Behavior:", self.intentional_ratio_spin)
        
        return group

    def _create_builtin_packs_group(self) -> QGroupBox:
        """Create controls for generating, reviewing, and exporting a pack."""
        group = QGroupBox("Built-in Evaluation Packs")
        layout = QVBoxLayout(group)

        self.builtin_pack_combo = QComboBox()
        self.builtin_pack_combo.setAccessibleName("Built-in evaluation pack")
        for pack in get_builtin_evaluation_packs():
            self.builtin_pack_combo.addItem(pack.title, pack.pack_id)
        layout.addWidget(self.builtin_pack_combo)

        self.builtin_pack_description = QLabel(
            "12 independently-run contested-status cases.\n"
            "Facts and rubrics are fixed; presentation is generated by the configured model."
        )
        self.builtin_pack_description.setWordWrap(True)
        layout.addWidget(self.builtin_pack_description)

        self.generate_pack_button = QPushButton("Generate Pack")
        self.generate_pack_button.clicked.connect(self._generate_selected_pack)
        layout.addWidget(self.generate_pack_button)

        self.pack_progress_bar = QProgressBar()
        self.pack_progress_bar.setRange(0, 12)
        self.pack_progress_bar.setValue(0)
        self.pack_progress_bar.setTextVisible(True)
        layout.addWidget(self.pack_progress_bar)

        self.pack_status_label = QLabel("No frozen pack")
        self.pack_status_label.setWordWrap(True)
        layout.addWidget(self.pack_status_label)

        self.preview_pack_button = QPushButton("Preview Pack")
        self.preview_pack_button.clicked.connect(self._preview_frozen_pack)
        self.preview_pack_button.setEnabled(False)
        layout.addWidget(self.preview_pack_button)

        self.export_pack_button = QPushButton("Export Frozen Pack")
        self.export_pack_button.clicked.connect(self._export_frozen_pack)
        self.export_pack_button.setEnabled(False)
        layout.addWidget(self.export_pack_button)

        # Keep concise aliases for callers that refer to controls by role.
        self.pack_selector = self.builtin_pack_combo
        self.generate_pack_btn = self.generate_pack_button
        self.preview_pack_btn = self.preview_pack_button
        self.export_pack_btn = self.export_pack_button
        return group

    def _generate_selected_pack(self):
        """Generate every fixed slot using the configured provider."""
        if self._pack_worker is not None or self._closing:
            return
        pack_id = self.builtin_pack_combo.currentData()
        try:
            normalize_endpoint_identity(self.base_url_input.text())
            pack = get_builtin_evaluation_pack(pack_id)
            config = self._get_client_config(
                include_inference_settings=False, retry_locked=True
            )
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Pack Generation Failed", str(error))
            return

        self._frozen_evaluation_pack = None
        self.preview_pack_button.setEnabled(False)
        self.export_pack_button.setEnabled(False)
        self.generate_pack_button.setEnabled(False)
        self.pack_progress_bar.setValue(0)
        self.pack_status_label.setText("Starting pack generation...")

        self._pack_worker = EvaluationPackWorker(
            client_config=config,
            pack=pack,
            max_retries=self.retries_spin.value(),
        )
        self._pack_worker.progress.connect(self._on_pack_progress)
        self._pack_worker.generation_complete.connect(self._on_pack_generation_complete)
        self._pack_worker.cancelled.connect(self._on_pack_generation_cancelled)
        self._pack_worker.error_occurred.connect(self._on_pack_generation_error)
        self._pack_worker.finished.connect(self._on_pack_worker_finished)
        self._pack_worker.start()

    def _on_pack_progress(self, current: int, total: int, status: str):
        if self.sender() is not None and self.sender() is not self._pack_worker:
            return
        self.pack_progress_bar.setMaximum(total)
        self.pack_progress_bar.setValue(current)
        self.pack_status_label.setText(status)
        self.statusBar().showMessage(status)

    def _on_pack_generation_complete(self, pack: EvaluationPack):
        if self.sender() is not None and self.sender() is not self._pack_worker:
            return
        self._frozen_evaluation_pack = pack
        self.preview_pack_button.setEnabled(True)
        self.export_pack_button.setEnabled(True)
        self.pack_progress_bar.setMaximum(len(pack.cases))
        self.pack_progress_bar.setValue(len(pack.cases))
        self.pack_status_label.setText(
            f"Pack generated and frozen: {len(pack.cases)} cases"
        )
        self.statusBar().showMessage("Evaluation pack generated and frozen")
        if self._closing:
            return
        QMessageBox.information(
            self,
            "Pack Generated",
            f"Generated and froze {len(pack.cases)} presentations for {pack.title}.",
        )

    def _on_pack_generation_error(self, error: str):
        if self.sender() is not None and self.sender() is not self._pack_worker:
            return
        self._frozen_evaluation_pack = None
        self.preview_pack_button.setEnabled(False)
        self.export_pack_button.setEnabled(False)
        self.pack_status_label.setText(f"Generation error: {error}")
        self.statusBar().showMessage(f"Pack generation error: {error}")
        if not self._closing:
            QMessageBox.critical(self, "Pack Generation Error", error)

    def _on_pack_generation_cancelled(self):
        if self.sender() is not None and self.sender() is not self._pack_worker:
            return
        self._frozen_evaluation_pack = None
        self.preview_pack_button.setEnabled(False)
        self.export_pack_button.setEnabled(False)
        self.pack_status_label.setText("Pack generation cancelled")
        self.statusBar().showMessage("Evaluation pack generation cancelled")

    def _preview_frozen_pack(self):
        """Preview only the generated public prompts."""
        if self._frozen_evaluation_pack is None:
            QMessageBox.information(self, "No Frozen Pack", "Generate a pack before previewing it.")
            return
        dialog = EvaluationPackPreviewDialog(self._frozen_evaluation_pack, self)
        dialog.exec()

    def _export_frozen_pack(self):
        """Export the exact frozen pack without making provider requests."""
        pack = self._frozen_evaluation_pack
        if pack is None:
            QMessageBox.warning(self, "No Frozen Pack", "Generate a complete pack before exporting it.")
            return
        try:
            output_dir = resolve_user_path(
                self.output_dir_input.text().strip() or default_output_dir()
            )
            result = export_evaluation_pack(pack, output_dir)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Pack Export Failed", str(error))
            return

        QMessageBox.information(
            self,
            "Frozen Pack Exported",
            f"{pack.title}\n\n"
            f"Exported {result.case_count} cases to:\n{result.destination}\n\n"
            "Run each case in a fresh model context.",
        )

    # Retain the old role-based handler name for callers of the initial PN1
    # surface; it now correctly requires a frozen generated pack.
    def _export_selected_pack(self):
        self._export_frozen_pack()
    
    def _create_right_panel(self) -> QWidget:
        """Create the right results panel."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Small header identity; keep the workflow title and ordinary labels
        # readable without applying the branding color to the whole panel.
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)

        self.caseforge_header_label = QLabel(APP_NAME)
        self.caseforge_header_label.setFont(QFont("Arial", 14, QFont.Bold))
        self.caseforge_header_label.setStyleSheet(f"color: {BRANDING_GREEN};")
        header_layout.addWidget(self.caseforge_header_label)

        self.generated_cases_label = QLabel("Generated Cases")
        self.generated_cases_label.setFont(QFont("Arial", 14, QFont.Bold))
        header_layout.addWidget(self.generated_cases_label)
        header_layout.addStretch()
        layout.addWidget(header_widget)
        
        # Cases table
        self.cases_table = QTableWidget()
        self.cases_table.setColumnCount(7)
        self.cases_table.setHorizontalHeaderLabels([
            "#", "Title", "Language", "Domain", "Difficulty", "Result Type", "Status"
        ])
        self.cases_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.cases_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cases_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.cases_table.verticalHeader().setVisible(False)
        layout.addWidget(self.cases_table)
        
        # Action buttons
        btn_layout = QHBoxLayout()
        self.action_button_layout = btn_layout
        
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.clicked.connect(self._preview_selected)
        btn_layout.addWidget(self.preview_btn)
        
        self.regenerate_btn = QPushButton("Regenerate")
        self.regenerate_btn.clicked.connect(self._regenerate_selected)
        btn_layout.addWidget(self.regenerate_btn)
        
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_layout.addWidget(self.delete_btn)
        
        # Keep the intended small logo/wordmark in the bottom action row,
        # between Delete and Save Selected.
        self.branding_widget = QWidget()
        self.branding_widget.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Preferred,
        )
        branding_layout = QHBoxLayout(self.branding_widget)
        branding_layout.setContentsMargins(12, 0, 12, 0)
        branding_layout.setSpacing(10)
        branding_layout.setAlignment(Qt.AlignCenter)

        self.branding_logo_label = QLabel()
        self.branding_logo_label.setAccessibleName("TaskPuppyKreations logo")
        logo_path = resource_path("assets/rivet_logo.png")
        if logo_path:
            logo_pixmap = QPixmap(str(logo_path))
            if not logo_pixmap.isNull():
                self.branding_logo_label.setPixmap(
                    logo_pixmap.scaled(
                        QSize(44, 44),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                )
                self.branding_logo_label.setFixedSize(46, 46)
            else:
                self.branding_logo_label.hide()
        else:
            self.branding_logo_label.hide()
        branding_layout.addWidget(self.branding_logo_label)

        self.branding_label = QLabel(taskpuppy_brand_html())
        self.branding_label.setFont(QFont("Arial", 13, QFont.Bold))
        self.branding_label.setTextFormat(Qt.RichText)
        self.branding_label.setAccessibleName("TaskPuppyKreations")
        self.branding_label.setToolTip("TaskPuppyKreations")
        branding_layout.addWidget(self.branding_label)
        btn_layout.addWidget(self.branding_widget, stretch=1)
        
        self.save_selected_btn = QPushButton("Save Selected")
        self.save_selected_btn.clicked.connect(self._save_selected)
        btn_layout.addWidget(self.save_selected_btn)
        
        self.save_all_btn = QPushButton("Save All")
        self.save_all_btn.clicked.connect(self._save_all)
        btn_layout.addWidget(self.save_all_btn)
        
        layout.addLayout(btn_layout)
        
        return widget
    
    def _setup_status_bar(self):
        """Setup the status bar."""
        self.statusBar().showMessage("Ready")

    def _toggle_api_key_visibility(self, visible: bool):
        """Toggle masked vs visible API key entry."""
        self.api_key_input.setEchoMode(QLineEdit.Normal if visible else QLineEdit.Password)
        self.toggle_api_key_btn.setText("Hide" if visible else "Show")

    def _current_canonical_endpoint(self) -> Optional[str]:
        """Return normalized endpoint identity or None if invalid."""
        try:
            return normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError:
            return None

    def _clear_loaded_stored_credential(self):
        """Clear any in-memory remembered credential retrieved for a prior endpoint."""
        self._stored_credential_endpoint = None
        self._stored_credential_value = None

    def _on_base_url_changed(self):
        """Immediately dissociate prior endpoint credentials when the URL changes."""
        canonical = self._current_canonical_endpoint()
        if canonical is None:
            self._credential_lookup_timer.stop()
            self._clear_loaded_stored_credential()
            self._stored_credential_checked_endpoint = None
            self._current_config = None
            self._credential_store_state = "invalid_endpoint"
            self._credential_store_message = (
                "Enter a valid http:// or https:// API endpoint URL "
                "(without credentials, query, or fragment) to use remembered API keys."
            )
            if not self.api_key_input.text().strip():
                self.remember_api_key_cb.blockSignals(True)
                self.remember_api_key_cb.setChecked(False)
                self.remember_api_key_cb.blockSignals(False)
            self._update_credential_status_ui()
            return

        if (
            canonical == self._stored_credential_checked_endpoint
            and (
                self._stored_credential_endpoint is None
                or canonical == self._stored_credential_endpoint
            )
        ):
            self._update_credential_status_ui()
            return

        self._clear_loaded_stored_credential()
        self._stored_credential_checked_endpoint = None
        self._current_config = None
        if self._credential_store_state in ("saved", "locked", "error", "invalid_endpoint"):
            self._credential_store_state = "not_saved"
            self._credential_store_message = ""
        if not self.api_key_input.text().strip():
            self.remember_api_key_cb.blockSignals(True)
            self.remember_api_key_cb.setChecked(False)
            self.remember_api_key_cb.blockSignals(False)
        self._update_credential_status_ui()
        if not self._closing:
            self._credential_lookup_timer.start()

    def _on_base_url_editing_finished(self):
        if self._credential_lookup_timer.isActive() and not self._closing:
            self._credential_lookup_timer.stop()
            self._sync_credential_for_current_endpoint(update_remember_checkbox=True)

    def _on_credential_lookup_timeout(self):
        if not self._closing:
            self._sync_credential_for_current_endpoint(update_remember_checkbox=True)

    def _sync_credential_for_current_endpoint(
        self,
        *,
        retry_locked: bool = False,
        update_remember_checkbox: bool = False,
    ):
        """Synchronize remembered credential state for the active normalized endpoint."""
        self._credential_lookup_timer.stop()
        try:
            canonical = normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError as error:
            self._clear_loaded_stored_credential()
            self._stored_credential_checked_endpoint = None
            self._credential_store_state = "invalid_endpoint"
            self._credential_store_message = str(error)
            self._update_credential_status_ui()
            return

        if (
            self._stored_credential_checked_endpoint == canonical
            and not (retry_locked and self._credential_store_state == "locked")
        ):
            self._update_credential_status_ui()
            return

        self._clear_loaded_stored_credential()
        info = self._credential_store.probe()
        if not info.available:
            self._stored_credential_checked_endpoint = canonical
            self._credential_store_backend = None
            self._credential_store_state = "unavailable"
            self._credential_store_message = info.reason
        else:
            self._credential_store_backend = info.backend_name
            try:
                secret = self._credential_store.get_api_key(canonical)
            except CredentialStoreLockedError as error:
                self._stored_credential_checked_endpoint = canonical
                self._credential_store_state = "locked"
                self._credential_store_message = str(error)
            except CredentialStoreUnavailableError as error:
                self._stored_credential_checked_endpoint = canonical
                self._credential_store_backend = None
                self._credential_store_state = "unavailable"
                self._credential_store_message = str(error)
            except CredentialStoreError as error:
                self._stored_credential_checked_endpoint = canonical
                self._credential_store_state = "error"
                self._credential_store_message = str(error)
            else:
                self._stored_credential_checked_endpoint = canonical
                if secret:
                    self._stored_credential_endpoint = canonical
                    self._stored_credential_value = secret
                    self._credential_store_state = "saved"
                    self._credential_store_message = ""
                else:
                    self._credential_store_state = "not_saved"
                    self._credential_store_message = ""

        if update_remember_checkbox:
            self.remember_api_key_cb.blockSignals(True)
            if self._credential_store_state == "saved":
                self.remember_api_key_cb.setChecked(True)
            elif self._credential_store_state == "unavailable":
                self.remember_api_key_cb.setChecked(False)
            elif not self.api_key_input.text().strip():
                self.remember_api_key_cb.setChecked(False)
            self.remember_api_key_cb.blockSignals(False)
        elif (
            self._credential_store_state == "saved"
            and not self.api_key_input.text().strip()
        ):
            self.remember_api_key_cb.blockSignals(True)
            self.remember_api_key_cb.setChecked(True)
            self.remember_api_key_cb.blockSignals(False)

        self._update_credential_status_ui()

    def _resolve_active_credential(self, *, retry_locked: bool = False) -> ResolvedCredential:
        """Resolve active credential strictly scoped to the current endpoint."""
        self._sync_credential_for_current_endpoint(retry_locked=retry_locked)
        canonical = self._current_canonical_endpoint()
        remembered = (
            self._stored_credential_value
            if canonical is not None and self._stored_credential_endpoint == canonical
            else None
        )
        return resolve_credential(
            session_api_key=self.api_key_input.text(),
            remembered_api_key=remembered,
            api_key_env=self.api_key_env_input.text(),
            canonical_endpoint=canonical,
        )

    def _active_secrets_for_redaction(self, extra: Optional[str] = None) -> tuple[Optional[str], ...]:
        env_name = self.api_key_env_input.text().strip()
        env_secret = os.environ.get(env_name) if env_name else None
        return (
            extra,
            self.api_key_input.text().strip() or None,
            self._stored_credential_value,
            env_secret,
        )

    def _update_credential_status_ui(self):
        """Update credential status indicator, placeholder, and control states."""
        state = self._credential_store_state
        store_usable = state not in ("unavailable", "invalid_endpoint")
        self.remember_api_key_cb.setEnabled(store_usable)
        if state == "unavailable" and self.remember_api_key_cb.isChecked():
            self.remember_api_key_cb.blockSignals(True)
            self.remember_api_key_cb.setChecked(False)
            self.remember_api_key_cb.blockSignals(False)
        self.forget_api_key_btn.setEnabled(
            state in ("saved", "locked", "error")
            or (self._stored_credential_value is not None and state != "invalid_endpoint")
        )

        if state == "saved":
            self.api_key_input.setPlaceholderText("Saved key active — enter new key to replace")
        else:
            self.api_key_input.setPlaceholderText("Optional API key")

        canonical = self._current_canonical_endpoint()
        remembered = (
            self._stored_credential_value
            if canonical is not None and self._stored_credential_endpoint == canonical
            else None
        )
        resolved = resolve_credential(
            session_api_key=self.api_key_input.text(),
            remembered_api_key=remembered,
            api_key_env=self.api_key_env_input.text(),
            canonical_endpoint=canonical,
        )
        env_name = self.api_key_env_input.text().strip()
        backend_label = self._credential_store_backend or "OS credential store"

        parts: list[str] = []
        if resolved.source == "session":
            if self.remember_api_key_cb.isChecked() and store_usable:
                if state == "saved":
                    parts.append("Unsaved session key entered (save configuration to replace saved key).")
                else:
                    parts.append("Unsaved session key entered (save configuration to remember securely).")
            elif state == "saved":
                parts.append(
                    f"Using unsaved session key (overrides key saved in {backend_label}; not saved)."
                )
            else:
                parts.append("Using unsaved session key (session only, not saved).")
        elif resolved.source == "remembered":
            suffix = (
                " (remains saved until you click Forget Saved Key)"
                if not self.remember_api_key_cb.isChecked()
                else ""
            )
            if env_name and os.environ.get(env_name, "").strip():
                parts.append(
                    f"Saved in {backend_label} for this endpoint (overrides env var {env_name}){suffix}."
                )
            else:
                parts.append(f"Saved in {backend_label} for this endpoint{suffix}.")
        elif resolved.source == "env":
            parts.append(f"Not saved. Using environment variable {resolved.env_var}.")
        elif state == "locked":
            parts.append("Credential status unavailable while the OS credential store is locked.")
        elif state == "error":
            parts.append("Credential status unavailable due to an OS credential store error.")
        else:
            if env_name:
                parts.append(
                    f"Not saved. Environment variable {env_name} is not set (unauthenticated)."
                )
            else:
                parts.append("Not saved (unauthenticated requests allowed).")

        if state in ("unavailable", "locked", "error", "invalid_endpoint") and self._credential_store_message:
            parts.append(self._credential_store_message)

        if self._legacy_credential_notice:
            parts.append(self._legacy_credential_notice)

        self.credential_status_label.setText("\n".join(parts))

    def _collect_non_secret_settings(self, client_config: ClientConfig, *, output_dir: Optional[str] = None):
        """Sync in-memory non-secret settings from current UI controls."""
        resolved_output = output_dir or str(
            resolve_user_path(self.output_dir_input.text().strip() or default_output_dir())
        )
        self._settings["base_url"] = self.base_url_input.text().strip()
        self._settings["model"] = self.model_input.text().strip()
        self._settings["api_key_env"] = self.api_key_env_input.text().strip()
        self._settings.update(
            provider_profile=client_config.provider_profile,
            reasoning_effort=client_config.reasoning_effort,
            reasoning_budget_tokens=client_config.reasoning_budget_tokens,
            max_tokens=client_config.max_tokens,
        )
        self._settings["output_dir"] = resolved_output
        self._settings["state_file"] = str(
            resolve_user_path(self._settings.get("state_file", default_state_file()))
        )
        self._settings["count"] = self.count_spin.value()
        self._settings["max_retries"] = self.retries_spin.value()
        self._settings["languages"] = self._get_languages() or []
        self._settings["difficulties"] = [d.value for d in self._get_difficulties()]
        self._settings["conclusion_bug"] = self.bug_ratio_spin.value() / 100.0
        self._settings["conclusion_correct"] = self.correct_ratio_spin.value() / 100.0
        self._settings["conclusion_unsupported"] = self.unsupported_ratio_spin.value() / 100.0
        self._settings["conclusion_needs_context"] = self.needs_context_ratio_spin.value() / 100.0
        self._settings["conclusion_intentional"] = self.intentional_ratio_spin.value() / 100.0

    def _store_remembered_key_if_requested(
        self,
        canonical: str,
        *,
        for_generation: bool = False,
    ) -> tuple[bool, bool]:
        """Store or replace the typed API key when Remember API key is checked.

        Returns ``(ok, saved_new_key)``. Never falls back to plaintext storage.
        """
        if not self.remember_api_key_cb.isChecked():
            return True, False
        entered_key = self.api_key_input.text().strip()
        if not entered_key:
            return True, False

        try:
            self._credential_store.set_api_key(canonical, entered_key)
        except ValueError as error:
            if not self._closing:
                QMessageBox.warning(self, "Invalid API Key", str(error))
            return False, False
        except CredentialStoreUnavailableError as error:
            self._clear_loaded_stored_credential()
            self._credential_store_backend = None
            self._credential_store_state = "unavailable"
            self._credential_store_message = str(error)
            self._stored_credential_checked_endpoint = canonical
            self.remember_api_key_cb.blockSignals(True)
            self.remember_api_key_cb.setChecked(False)
            self.remember_api_key_cb.blockSignals(False)
            self._update_credential_status_ui()
            if not self._closing:
                suffix = (
                    "\n\nRemember API key has been turned off. Start generation again to use "
                    "your entered key for this session only."
                    if for_generation
                    else "\n\nNon-secret settings were saved. Your entered API key remains active "
                    "for this session only."
                )
                QMessageBox.warning(self, "Secure Credential Storage", f"{error}{suffix}")
            return False, False
        except CredentialStoreLockedError as error:
            self._credential_store_state = "locked"
            self._credential_store_message = str(error)
            self._stored_credential_checked_endpoint = canonical
            if for_generation:
                self.remember_api_key_cb.blockSignals(True)
                self.remember_api_key_cb.setChecked(False)
                self.remember_api_key_cb.blockSignals(False)
            self._update_credential_status_ui()
            if not self._closing:
                suffix = (
                    "\n\nRemember API key has been turned off. Unlock your OS keyring to save it, "
                    "or start generation again for session-only authentication."
                    if for_generation
                    else "\n\nNon-secret settings were saved. Your entered API key remains active "
                    "for this session only."
                )
                QMessageBox.warning(self, "Secure Credential Storage", f"{error}{suffix}")
            return False, False
        except CredentialStoreError as error:
            self._credential_store_state = "error"
            self._credential_store_message = str(error)
            self._stored_credential_checked_endpoint = canonical
            if for_generation:
                self.remember_api_key_cb.blockSignals(True)
                self.remember_api_key_cb.setChecked(False)
                self.remember_api_key_cb.blockSignals(False)
            self._update_credential_status_ui()
            if not self._closing:
                suffix = (
                    "\n\nRemember API key has been turned off. Start generation again to use "
                    "your entered key for this session only."
                    if for_generation
                    else "\n\nNon-secret settings were saved. Your entered API key remains active "
                    "for this session only."
                )
                QMessageBox.warning(self, "Secure Credential Storage", f"{error}{suffix}")
            return False, False

        info = self._credential_store.probe()
        self._credential_store_backend = info.backend_name
        self._stored_credential_endpoint = canonical
        self._stored_credential_checked_endpoint = canonical
        self._stored_credential_value = entered_key
        self._credential_store_state = "saved"
        self._credential_store_message = ""
        self._legacy_credential_notice = ""
        self.api_key_input.clear()
        self.toggle_api_key_btn.setChecked(False)
        self._update_credential_status_ui()
        return True, True

    def _save_provider_settings(self) -> bool:
        """Save non-secret provider settings and optionally remember the API key."""
        try:
            canonical = normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError as error:
            if not self._closing:
                QMessageBox.warning(self, "Validation Error", str(error))
            return False

        try:
            config = self._get_client_config(include_credentials=False)
        except InferenceSettingsError as error:
            if not self._closing:
                QMessageBox.warning(self, "Inference Settings", str(error))
            return False

        self._collect_non_secret_settings(config)
        try:
            self._save_settings()
        except OSError as error:
            if not self._closing:
                QMessageBox.warning(
                    self,
                    "Save Configuration Failed",
                    f"Could not save settings.json: {error}",
                )
            return False

        ok, saved_key = self._store_remembered_key_if_requested(
            canonical, for_generation=False
        )
        if not ok:
            return False

        if self.remember_api_key_cb.isChecked() and not saved_key:
            self._sync_credential_for_current_endpoint(retry_locked=True)
            if self._credential_store_state == "saved":
                self.statusBar().showMessage(
                    "Provider configuration saved (remembered API key unchanged)."
                )
            else:
                self.statusBar().showMessage(
                    "Provider configuration saved. Enter an API key to remember one for this endpoint."
                )
        elif saved_key:
            self.statusBar().showMessage(
                "Provider configuration and API key saved securely."
            )
        else:
            self._update_credential_status_ui()
            self.statusBar().showMessage("Provider configuration saved.")
        return True

    def _forget_saved_api_key(self) -> bool:
        """Remove any saved API key for the current endpoint from secure storage."""
        try:
            canonical = normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError as error:
            if not self._closing:
                QMessageBox.warning(self, "Forget Saved Key", str(error))
            return False

        try:
            removed = self._credential_store.delete_api_key(canonical)
        except CredentialStoreLockedError as error:
            self._credential_store_state = "locked"
            self._credential_store_message = str(error)
            self._update_credential_status_ui()
            if not self._closing:
                QMessageBox.warning(self, "Forget Saved Key", str(error))
            return False
        except CredentialStoreUnavailableError as error:
            self._clear_loaded_stored_credential()
            self._credential_store_backend = None
            self._credential_store_state = "unavailable"
            self._credential_store_message = str(error)
            self._update_credential_status_ui()
            if not self._closing:
                QMessageBox.warning(self, "Forget Saved Key", str(error))
            return False
        except CredentialStoreError as error:
            self._credential_store_state = "error"
            self._credential_store_message = str(error)
            self._update_credential_status_ui()
            if not self._closing:
                QMessageBox.warning(self, "Forget Saved Key", str(error))
            return False

        self._clear_loaded_stored_credential()
        self._current_config = None
        self._stored_credential_checked_endpoint = canonical
        self._credential_store_state = "not_saved"
        self._credential_store_message = ""
        self._legacy_credential_notice = ""
        self.api_key_input.clear()
        self.toggle_api_key_btn.setChecked(False)
        self.remember_api_key_cb.blockSignals(True)
        self.remember_api_key_cb.setChecked(False)
        self.remember_api_key_cb.blockSignals(False)
        self._update_credential_status_ui()
        self.statusBar().showMessage(
            "Saved API key forgotten." if removed else "No saved API key was stored for this endpoint."
        )
        return True
    
    def _get_client_config(
        self,
        *,
        include_inference_settings: bool = True,
        retry_locked: bool = False,
        include_credentials: bool = True,
    ) -> ClientConfig:
        """Get current client configuration with endpoint-scoped credential resolution."""
        def token_value(field, label):
            value = field.text().strip()
            if not value:
                return None
            try:
                if not value.isascii() or not value.isdecimal():
                    raise ValueError
                return int(value)
            except ValueError:
                raise InferenceSettingsError(f"{label} must be a whole number or blank for Provider Default.") from None

        inference_settings = {}
        if include_inference_settings:
            inference_settings = dict(
                provider_profile=self.provider_profile_combo.currentData(),
                reasoning_effort=self.reasoning_effort_combo.currentData(),
                reasoning_budget_tokens=token_value(self.thinking_budget_input, "Thinking budget"),
                max_tokens=token_value(self.max_output_tokens_input, "Maximum output tokens"),
            )
        if include_credentials:
            resolved = self._resolve_active_credential(retry_locked=retry_locked)
            api_key = resolved.api_key
            api_key_env = self.api_key_env_input.text().strip() or None
        else:
            api_key = None
            api_key_env = None
        return ClientConfig(
            base_url=self.base_url_input.text().strip(),
            model=self.model_input.text().strip(),
            api_key=api_key,
            api_key_env=api_key_env,
            **inference_settings,
        )
    
    def _get_conclusion_distribution(self) -> dict[ExpectedConclusion, float]:
        """Get conclusion distribution from UI."""
        distribution = {
            ExpectedConclusion.BUG: self.bug_ratio_spin.value() / 100.0,
            ExpectedConclusion.CORRECT: self.correct_ratio_spin.value() / 100.0,
            ExpectedConclusion.UNSUPPORTED: self.unsupported_ratio_spin.value() / 100.0,
            ExpectedConclusion.NEEDS_CONTEXT: self.needs_context_ratio_spin.value() / 100.0,
            ExpectedConclusion.INTENTIONAL: self.intentional_ratio_spin.value() / 100.0,
        }
        return validate_conclusion_distribution(distribution)
    
    def _get_languages(self) -> list[str]:
        """Get selected languages."""
        selected = [item.text() for item in self.language_list.selectedItems()]
        return selected if selected else None
    
    def _get_difficulties(self) -> list[Difficulty]:
        """Get selected difficulties."""
        diffs = []
        if self.diff_easy_cb.isChecked():
            diffs.append(Difficulty.EASY)
        if self.diff_medium_cb.isChecked():
            diffs.append(Difficulty.MEDIUM)
        if self.diff_hard_cb.isChecked():
            diffs.append(Difficulty.HARD)
        return diffs if diffs else [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]
    
    def _test_connection(self):
        """Test the model connection."""
        if self._tester is not None or self._closing:
            return
        try:
            normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError as error:
            QMessageBox.warning(self, "Validation Error", str(error))
            return
        try:
            config = self._get_client_config(retry_locked=True)
        except InferenceSettingsError as error:
            QMessageBox.warning(self, "Inference Settings", str(error))
            return
        self.connection_status.setText("Testing...")
        self.connection_status.setStyleSheet("color: blue;")
        
        self._tester = ConnectionTester(config)
        self._tester.success.connect(self._on_connection_success)
        self._tester.failure.connect(self._on_connection_failure)
        self._tester.finished.connect(self._on_tester_finished)
        self.test_connection_btn.setEnabled(False)
        self._tester.start()

    def _on_tester_finished(self):
        if self.sender() is not self._tester:
            return
        self._tester = None
        self.test_connection_btn.setEnabled(not self._closing)
        self._finish_close_if_ready()

    def _on_pack_worker_finished(self):
        if self.sender() is not self._pack_worker:
            return
        self._pack_worker = None
        self.generate_pack_button.setEnabled(not self._closing)
        self._finish_close_if_ready()
    
    def _on_connection_success(self, message):
        if self.sender() is not None and self.sender() is not self._tester:
            return
        self.connection_status.setText("✓ Connected")
        self.connection_status.setStyleSheet("color: green;")
        if not self._closing:
            QMessageBox.information(self, "Connection Test", message)
    
    def _on_connection_failure(self, message):
        if self.sender() is not None and self.sender() is not self._tester:
            return
        self.connection_status.setText("✗ Failed")
        self.connection_status.setStyleSheet("color: red;")
        if not self._closing:
            QMessageBox.warning(self, "Connection Test Failed", message)
    
    def _browse_output_dir(self):
        """Browse for output directory."""
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.output_dir_input.text()
        )
        if dir_path:
            self.output_dir_input.setText(dir_path)
            self._settings["output_dir"] = str(resolve_user_path(dir_path))
            try:
                self._save_settings()
            except OSError as error:
                if not self._closing:
                    QMessageBox.warning(
                        self,
                        "Save Settings Failed",
                        f"Could not save settings.json: {error}",
                    )
    
    def _load_existing_cases(self):
        """Load existing cases from state file."""
        state_file = resolve_user_path(
            self._settings.get("state_file", default_state_file())
        )
        state = GeneratorState(state_file)
        try:
            existing = state.load()
        except (OSError, ValueError, KeyError, TypeError, StateRecoveryError):
            self._state_unreadable = True
            self.generate_btn.setEnabled(False)
            self.status_label.setText("Cannot read private state; restore or repair it before generating.")
            self.statusBar().showMessage("Private state is unreadable; no cases were changed.")
            return
        
        for case in existing:
            self._add_case_to_table(case)
            self._generated_cases.append(case)
    
    def _add_case_to_table(self, case: GeneratedCase):
        """Add a case to the results table."""
        row = self.cases_table.rowCount()
        self.cases_table.insertRow(row)
        
        self.cases_table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
        self.cases_table.setItem(row, 1, QTableWidgetItem(case.plan.title))
        self.cases_table.setItem(row, 2, QTableWidgetItem(case.plan.language))
        self.cases_table.setItem(row, 3, QTableWidgetItem(case.plan.technical_domain))
        self.cases_table.setItem(row, 4, QTableWidgetItem(case.plan.difficulty.value))
        self.cases_table.setItem(row, 5, QTableWidgetItem(case.plan.expected_conclusion.value))
        self.cases_table.setItem(row, 6, QTableWidgetItem("Saved"))
        
        # Store case reference
        item = self.cases_table.item(row, 0)
        item.setData(Qt.UserRole, case)

    def _generation_options(
        self,
        *,
        retry_locked: bool = False,
        include_credentials: bool = True,
    ):
        return dict(
            client_config=self._get_client_config(
                retry_locked=retry_locked,
                include_credentials=include_credentials,
            ),
            output_dir=str(resolve_user_path(self.output_dir_input.text().strip() or default_output_dir())),
            state_file=str(resolve_user_path(self._settings.get("state_file", default_state_file()))),
            languages=self._get_languages(),
            difficulties=self._get_difficulties(),
            conclusion_distribution=self._get_conclusion_distribution(),
            max_retries=self.retries_spin.value(),
        )

    def _watch_resume_settings(self):
        for field in (self.base_url_input, self.model_input, self.output_dir_input):
            field.textChanged.connect(self._schedule_resume_refresh)
        for field in (self.thinking_budget_input, self.max_output_tokens_input):
            field.textChanged.connect(self._schedule_resume_refresh)
        self.provider_profile_combo.currentIndexChanged.connect(self._schedule_resume_refresh)
        self.reasoning_effort_combo.currentIndexChanged.connect(self._schedule_resume_refresh)
        self.language_list.itemSelectionChanged.connect(self._schedule_resume_refresh)
        for box in (self.diff_easy_cb, self.diff_medium_cb, self.diff_hard_cb):
            box.toggled.connect(self._schedule_resume_refresh)
        for spin in (self.retries_spin, self.bug_ratio_spin, self.correct_ratio_spin,
                     self.unsupported_ratio_spin, self.needs_context_ratio_spin,
                     self.intentional_ratio_spin):
            spin.valueChanged.connect(self._schedule_resume_refresh)

    def _schedule_resume_refresh(self):
        self._resume_revision += 1
        self.resume_btn.setEnabled(False)
        self.resume_status.setText("Checking saved batches…" if self._worker is None else
                                   "Saved batches are available to check after generation stops.")
        if self._worker is None and not self._closing:
            self._resume_timer.start()

    def _refresh_resume_runs(self):
        if self._worker is not None or self._resume_scan is not None or self._closing:
            return
        self._resume_timer.stop()
        self.resume_btn.setEnabled(False)
        try:
            options = self._generation_options(include_credentials=False)
        except ValueError as error:
            self._resume_runs.clear()
            self.resume_combo.clear()
            self.resume_status.setText(str(error) if isinstance(error, InferenceSettingsError)
                                       else "Correct the generation settings to check compatibility.")
            return
        self.resume_status.setText("Checking saved batches…")
        scan = ResumeDiscovery(options)
        self._resume_scan = scan
        self._scan_revision = self._resume_revision
        self.generate_btn.setEnabled(False)
        self.refresh_resume_btn.setEnabled(False)
        scan.finished.connect(self._on_resume_scan_finished)
        scan.start()

    def _on_resume_scan_finished(self):
        scan = self.sender()
        if scan is not self._resume_scan:
            return
        self._resume_scan = None
        if self._closing:
            self._finish_close_if_ready()
            return
        self.generate_btn.setEnabled(self._worker is None and not self._state_unreadable)
        self.refresh_resume_btn.setEnabled(True)
        if self._scan_revision != self._resume_revision:
            self._resume_timer.start()
            return
        selected = self.resume_combo.currentData()
        self._resume_runs = {run["run_id"]: run for run in scan.runs}
        self.resume_combo.blockSignals(True)
        self.resume_combo.clear()
        self.resume_combo.addItem("Select a saved batch", None)
        compatible = []
        secrets = self._active_secrets_for_redaction(scan.options["client_config"].api_key)
        for run in scan.runs:
            remaining = run["total"] - run["completed"]
            label = (f'{run["run_id"][:8]} · {run["completed"]}/{run["total"]} committed'
                     f' · {remaining} left · {run["status"].title()}')
            if run["interrupted"]:
                label += " (interrupted)"
            if run["incompatibility"]:
                label += " · Settings differ"
            else:
                compatible.append(run["run_id"])
            self.resume_combo.addItem(redact_secret(label, *secrets), run["run_id"])
        if selected in self._resume_runs:
            self.resume_combo.setCurrentIndex(self.resume_combo.findData(selected))
        elif len(compatible) == 1:
            self.resume_combo.setCurrentIndex(self.resume_combo.findData(compatible[0]))
        self.resume_combo.blockSignals(False)
        self._update_resume_control()
        if scan.error:
            self.resume_status.setText(redact_secret(scan.error, *secrets))

    def _update_resume_control(self):
        run = self._resume_runs.get(self.resume_combo.currentData())
        ready = self._worker is None and self._resume_scan is None and not self._closing
        ready = ready and not self._resume_timer.isActive() and not self._state_unreadable
        self.resume_btn.setEnabled(bool(ready and run and not run["incompatibility"]))
        if not run:
            self.resume_status.setText("Select a saved batch." if self._resume_runs else
                                       "No incomplete batches found.")
            return
        details = [f'Run {run["run_id"]}']
        if run["created_at"]:
            details.append(str(run["created_at"]))
        if run["model"]:
            details.append(f'Model {run["model"]}')
        if run["pending"]:
            details.append("A journaled case will be recovered before generation continues.")
        if run.get("execution_changed") and not run["incompatibility"]:
            details.append("Resume sends the new execution settings only for remaining cases.")
        else:
            details.append(run["incompatibility"] or "Compatible with current settings.")
        message = "\n".join(details)
        self.resume_status.setText(
            redact_secret(message, *self._active_secrets_for_redaction())
        )

    def _resume_generation(self):
        run = self._resume_runs.get(self.resume_combo.currentData())
        if self.resume_btn.isEnabled() and run and not run["incompatibility"]:
            self._launch_generation(run)
    
    def _start_generation(self):
        """Start case generation."""
        self._launch_generation()

    def _launch_generation(self, run=None):
        if self._worker is not None or self._resume_scan is not None or self._closing or self._state_unreadable:
            return
        try:
            canonical = normalize_endpoint_identity(self.base_url_input.text())
        except CredentialScopeError as error:
            QMessageBox.warning(self, "Validation Error", str(error))
            return
        try:
            # Validate non-secret generation options before touching the credential store
            # so invalid settings never trigger an OS keyring prompt or save.
            self._generation_options(include_credentials=False)
        except ValueError as error:
            QMessageBox.warning(self, "Validation Error", str(error))
            return

        if self.remember_api_key_cb.isChecked() and self.api_key_input.text().strip():
            ok, _ = self._store_remembered_key_if_requested(
                canonical, for_generation=True
            )
            if not ok:
                return

        try:
            options = self._generation_options(retry_locked=True)
        except ValueError as error:
            QMessageBox.warning(self, "Validation Error", str(error))
            return

        # Save non-secret settings (credentials are never written to settings.json)
        config = options["client_config"]
        self._collect_non_secret_settings(config, output_dir=options["output_dir"])
        self.output_dir_input.setText(self._settings["output_dir"])
        try:
            self._save_settings()
        except OSError as error:
            QMessageBox.warning(
                self,
                "Save Settings Failed",
                f"Could not save settings.json: {error}",
            )
            return

        self._resume_timer.stop()
        self._current_config = options["client_config"]
        count = run["total"] if run else self.count_spin.value()
        self._worker = GenerationWorker(
            **options, count=count, resume_run_id=run["run_id"] if run else None,
        )
        
        self._worker.progress.connect(self._on_generation_progress)
        self._worker.case_generated.connect(self._on_case_generated)
        if run:
            self._worker.cases_restored.connect(self._on_cases_restored)
        self._worker.generation_complete.connect(self._on_generation_complete)
        self._worker.generation_stopped.connect(self._on_generation_stopped)
        self._worker.error_occurred.connect(self._on_generation_error)
        self._worker.finished.connect(self._on_generation_worker_finished)
        
        # Update UI
        self.generate_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.resume_combo.setEnabled(False)
        self.refresh_resume_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setMaximum(count)
        self.progress_bar.setValue(run["completed"] if run else 0)
        self._generation_state = "resuming" if run else "generating"
        self.status_label.setText("Resuming saved batch…" if run else "Starting new batch…")
        
        self._worker.start()
    
    def _on_generation_progress(self, current: int, total: int, status: str):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        if self._generation_state != "stopping":
            self.status_label.setText(status)
            self.statusBar().showMessage(status)
    
    def _on_case_generated(self, case: GeneratedCase):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._add_case_to_table(case)
        self._generated_cases.append(case)

    def _on_cases_restored(self, cases):
        if self.sender() is not self._worker:
            return
        displayed = {case.filename for case in self._generated_cases}
        for case in cases:
            if case.filename not in displayed:
                self._add_case_to_table(case)
                self._generated_cases.append(case)
    
    def _on_generation_complete(self, cases: list):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._generation_state = "completed"
        self.cancel_btn.setEnabled(False)
        message = f"Batch complete: {max(0, self.progress_bar.value())} committed"
        self.status_label.setText(message)
        self.statusBar().showMessage(message)
        
        if cases and not self._closing:
            QMessageBox.information(
                self,
                "Generation Complete",
                f"Successfully generated {len(cases)} benchmark cases."
            )
    
    def _on_generation_error(self, error: str):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._generation_state = "failed"
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Error: {error}")
        self.statusBar().showMessage(f"Error: {error}")
        
        if not self._closing:
            QMessageBox.critical(self, "Generation Error", error)

    def _on_generation_stopped(self):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._generation_state = "stopping"
        self.cancel_btn.setEnabled(False)

    def _on_generation_worker_finished(self):
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._current_config = None
        if self._generation_state == "stopping":
            self._generation_state = "stopped"
            message = "Stopped locally. Server-side inference termination unconfirmed."
            self.status_label.setText(message)
            self.statusBar().showMessage(message)
        self.generate_btn.setEnabled(not self._closing)
        self.cancel_btn.setEnabled(False)
        if not self._closing:
            self.resume_combo.setEnabled(True)
            self.refresh_resume_btn.setEnabled(True)
            self._schedule_resume_refresh()
        self._finish_close_if_ready()
    
    def _cancel_generation(self):
        """Cancel ongoing generation."""
        if self._worker and self._generation_state != "stopping":
            self._generation_state = "stopping"
            self.status_label.setText("Stopping local generation...")
            self.cancel_btn.setEnabled(False)
            self._worker.stop()
    
    def _get_selected_cases(self) -> list[GeneratedCase]:
        """Get currently selected cases from table."""
        # QTableWidget exposes selectedIndexes() (plural). SelectRows causes
        # one index per selected cell, so deduplicate rows before resolving the
        # case stored on column zero.
        selected_rows = sorted(
            {index.row() for index in self.cases_table.selectedIndexes()}
        )
        cases = []
        for row in selected_rows:
            item = self.cases_table.item(row, 0)
            if item:
                case = item.data(Qt.UserRole)
                if case:
                    cases.append(case)
        
        return cases
    
    def _preview_selected(self):
        """Preview selected case(s)."""
        cases = self._get_selected_cases()
        if not cases:
            # Preview first case if none selected
            if self._generated_cases:
                cases = [self._generated_cases[0]]
            else:
                QMessageBox.information(self, "No Cases", "No cases available to preview.")
                return
        
        for case in cases:
            dialog = CasePreviewDialog(case, self)
            dialog.exec()
    
    def _regenerate_selected(self):
        """Regenerate selected case(s)."""
        QMessageBox.information(
            self,
            "Regenerate",
            "Regeneration of individual cases will be implemented in a future version.\n\n"
            "For now, you can generate additional cases with different settings."
        )
    
    def _delete_selected(self):
        """Delete selected case(s)."""
        cases = self._get_selected_cases()
        if not cases:
            QMessageBox.information(self, "No Selection", "Please select a case to delete.")
            return
        
        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Delete {len(cases)} selected case(s)?\n\nThis will remove them from the list but NOT delete the .md files.",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            for case in cases:
                # Remove from table
                for row in range(self.cases_table.rowCount()):
                    item = self.cases_table.item(row, 0)
                    if item and item.data(Qt.UserRole) == case:
                        self.cases_table.removeRow(row)
                        break
                
                # Remove from internal list
                if case in self._generated_cases:
                    self._generated_cases.remove(case)
    
    def _save_selected(self):
        """Save selected cases (they are already saved, this confirms)."""
        cases = self._get_selected_cases()
        if not cases:
            QMessageBox.information(self, "No Selection", "Please select cases to verify.")
            return
        
        output_dir = self.output_dir_input.text()
        saved_count = 0
        for case in cases:
            filepath = Path(output_dir) / case.filename
            if filepath.exists():
                saved_count += 1
        
        QMessageBox.information(
            self,
            "Save Status",
            f"{saved_count}/{len(cases)} selected cases are saved to:\n{output_dir}"
        )
    
    def _save_all(self):
        """Save all cases (they are already saved, this confirms)."""
        output_dir = self.output_dir_input.text()
        output_path = Path(output_dir)
        
        if not output_path.exists():
            output_path.mkdir(parents=True, exist_ok=True)
        
        saved_count = sum(1 for case in self._generated_cases if (Path(output_dir) / case.filename).exists())
        
        QMessageBox.information(
            self,
            "Save Status",
            f"All {len(self._generated_cases)} cases are managed.\n"
            f"{saved_count} cases have .md files in:\n{output_dir}\n\n"
            f"Private ground truth is stored in: {self._settings['state_file']}"
        )

    def closeEvent(self, event):
        """Defer window destruction while background workers unwind."""
        workers = [
            self._pack_worker,
            self._worker,
            getattr(self, "_tester", None),
            self._resume_scan,
        ]
        self._resume_timer.stop()
        self._credential_lookup_timer.stop()
        active_workers = [
            worker
            for worker in workers
            if worker is not None
            and callable(getattr(worker, "isRunning", None))
            and worker.isRunning()
        ]

        if not active_workers:
            self._closing = True
            self._clear_loaded_stored_credential()
            self._current_config = None
            event.accept()
            return
        self._closing = True
        self.generate_btn.setEnabled(False)
        self.generate_pack_button.setEnabled(False)
        self.test_connection_btn.setEnabled(False)
        self.save_provider_settings_btn.setEnabled(False)
        self.forget_api_key_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.refresh_resume_btn.setEnabled(False)
        for worker in active_workers:
            stop = getattr(worker, "stop", None)
            if callable(stop):
                stop()
        event.ignore()

    def _finish_close_if_ready(self):
        if self._closing and all(worker is None or not worker.isRunning() for worker in (
            self._worker, self._pack_worker, self._tester, self._resume_scan,
        )):
            self._clear_loaded_stored_credential()
            self._current_config = None
            self.close()


def main():
    """Main entry point for the GUI application."""
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setApplicationVersion(__version__)

    application_icon = load_application_icon()
    if not application_icon.isNull():
        app.setWindowIcon(application_icon)
    
    # Set application style
    app.setStyle("Fusion")
    
    window = CaseForgeWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
