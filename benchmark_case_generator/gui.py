"""PySide6 GUI for CaseForge - Benchmark Case Generator."""

import sys
import json
import math
import os
import re
from threading import Event
from pathlib import Path
from datetime import datetime
from typing import Optional
from types import SimpleNamespace

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QButtonGroup, QStackedWidget,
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
    apply_theme,
    fixed_width_font,
    taskpuppy_brand_html,
)


def _refresh_widget_style(widget: QWidget) -> None:
    """Re-polish a widget after updating dynamic QSS properties."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


def _set_variant(widget: QWidget, variant: str) -> None:
    widget.setProperty("variant", variant)
    _refresh_widget_style(widget)


def _set_badge(label: QLabel, text: str, tone: str = "neutral") -> None:
    label.setText(text)
    label.setProperty("badge", True)
    label.setProperty("tone", tone)
    _refresh_widget_style(label)


def _set_progress_tone(bar: QProgressBar, tone: str = "active") -> None:
    bar.setProperty("tone", tone)
    _refresh_widget_style(bar)


def _make_card(
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
) -> tuple[QFrame, QVBoxLayout]:
    """Create a rounded dark panel card with consistent padding and hierarchy."""
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    if title:
        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")
        layout.addWidget(title_label)
    if subtitle:
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("helperText")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)
    return card, layout


def _make_page_header(
    title: str,
    subtitle: str,
    *,
    right_widget: Optional[QWidget] = None,
) -> tuple[QWidget, QLabel]:
    """Create a consistent page header with title, subtitle, and optional right slot."""
    header = QWidget()
    outer = QHBoxLayout(header)
    outer.setContentsMargins(0, 0, 0, 4)
    outer.setSpacing(12)

    text_col = QVBoxLayout()
    text_col.setContentsMargins(0, 0, 0, 0)
    text_col.setSpacing(3)
    title_label = QLabel(title)
    title_label.setObjectName("pageTitle")
    subtitle_label = QLabel(subtitle)
    subtitle_label.setObjectName("pageSubtitle")
    subtitle_label.setWordWrap(True)
    text_col.addWidget(title_label)
    text_col.addWidget(subtitle_label)
    outer.addLayout(text_col, stretch=1)

    if right_widget is not None:
        outer.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignTop)

    return header, title_label


TOKEN_BUDGET_PRESETS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)
_FORMATTED_INT_RE = re.compile(r"^(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)$")


def _wrap_scroll_page(content: QWidget) -> QScrollArea:
    """Wrap a page body in a full-width responsive scroll area."""
    content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    container = QWidget()
    container_layout = QVBoxLayout(container)
    container_layout.setContentsMargins(24, 20, 24, 24)
    container_layout.setSpacing(0)
    container_layout.addWidget(content)
    container_layout.addStretch()

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(container)
    return scroll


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
        self.setMinimumSize(760, 560)
        if parent is None:
            apply_theme(self)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(14)
        
        # Metadata section
        meta_group = QGroupBox("Case Metadata")
        meta_layout = QFormLayout(meta_group)
        meta_layout.setSpacing(8)
        for label_text, value_text in (
            ("Title:", case.plan.title),
            ("Language:", case.plan.language),
            ("Domain:", case.plan.technical_domain),
            ("Difficulty:", case.plan.difficulty.value),
            ("Conclusion Type:", case.plan.expected_conclusion.value),
            ("Concept:", case.plan.primary_concept),
        ):
            val = QLabel(value_text)
            val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            meta_layout.addRow(label_text, val)
        layout.addWidget(meta_group)
        
        # Markdown content
        content_group = QGroupBox("Benchmark Prompt (Markdown)")
        content_layout = QVBoxLayout(content_group)
        text_edit = QTextEdit()
        text_edit.setPlainText(case.markdown_content or "")
        text_edit.setReadOnly(True)
        text_edit.setFont(fixed_width_font(9))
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
        self.setMinimumSize(760, 560)
        if parent is None:
            apply_theme(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(14)

        body = QHBoxLayout()
        body.setSpacing(12)

        self.case_list = QListWidget()
        self.case_list.setMinimumWidth(220)
        self.case_list.setMaximumWidth(280)
        for case in pack.cases:
            self.case_list.addItem(case.case_id)
        body.addWidget(self.case_list)

        self.prompt_text = QTextEdit()
        self.prompt_text.setReadOnly(True)
        self.prompt_text.setFont(fixed_width_font(9))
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
        self.setMinimumSize(960, 680)
        self.resize(1280, 800)

        application_icon = load_application_icon()
        if not application_icon.isNull():
            self.setWindowIcon(application_icon)
        apply_theme(self)
        
        # State
        self._generated_cases: list[GeneratedCase] = []
        self._worker: Optional[GenerationWorker] = None
        self._current_config: Optional[ClientConfig] = None
        self._pack_worker: Optional[EvaluationPackWorker] = None
        self._tester: Optional[ConnectionTester] = None
        self._closing = False
        self._generation_state = "idle"
        self._connection_state = "untested"
        self._connection_revision = 0
        self._tester_revision = 0
        self._progress_committed = 0
        self._progress_total = 0
        self._has_run_progress = False
        self._state_unreadable = False
        self._resume_scan = None
        self._resume_revision = 0
        self._resume_runs = {}
        self._resume_error = ""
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
        self._page_keys = ("overview", "code_cases", "case_packs", "generated", "settings")
        self._page_indices: dict[str, int] = {}
        self.nav_buttons: dict[str, QPushButton] = {}
        self._layout_mode: Optional[str] = None
        self._branding_logo_cache_key: Optional[tuple[int, int, float]] = None
        
        # Load settings
        self._load_settings()
        
        # Setup UI
        self._setup_ui()
        self._setup_status_bar()
        self._sync_credential_for_current_endpoint(update_remember_checkbox=True)
        
        # Load existing cases
        self._load_existing_cases()
        self._watch_resume_settings()
        self._update_responsive_layouts(force=True)
        self._sync_lifecycle_views()
        self._sync_overview_and_headers()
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
        """Setup the main 5-page workspace with persistent sidebar navigation."""
        central_widget = QWidget()
        central_widget.setObjectName("centralWorkspace")
        self.setCentralWidget(central_widget)

        root_layout = QHBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.sidebar_frame = self._create_sidebar()
        root_layout.addWidget(self.sidebar_frame)

        self.pages = QStackedWidget()
        self.pages.setObjectName("workspacePages")

        # Create settings controls first so overview/header summaries can read
        # authoritative widget values immediately while keeping page order clean.
        self.page_settings = self._create_settings_page()
        self.page_code_cases = self._create_code_cases_page()
        self.page_case_packs = self._create_case_packs_page()
        self.page_generated = self._create_generated_page()
        self.page_overview = self._create_overview_page()

        ordered_pages = (
            ("overview", self.page_overview),
            ("code_cases", self.page_code_cases),
            ("case_packs", self.page_case_packs),
            ("generated", self.page_generated),
            ("settings", self.page_settings),
        )
        for key, page in ordered_pages:
            self._page_indices[key] = self.pages.addWidget(page)

        root_layout.addWidget(self.pages, stretch=1)
        self.navigate_to("overview")

    def current_page_key(self) -> str:
        """Return the active navigation page identifier."""
        current_index = self.pages.currentIndex()
        for key, index in self._page_indices.items():
            if index == current_index:
                return key
        return "overview"

    def navigate_to(self, page_key: str) -> None:
        """Switch workspace pages without disturbing active workers or exposing secrets."""
        if page_key not in self._page_indices:
            return
        if page_key != "settings" and self.toggle_api_key_btn.isChecked():
            self.toggle_api_key_btn.setChecked(False)
        self.pages.setCurrentIndex(self._page_indices[page_key])
        button = self.nav_buttons.get(page_key)
        if button is not None and not button.isChecked():
            button.blockSignals(True)
            button.setChecked(True)
            button.blockSignals(False)
        if button is not None and self.focusWidget() in self.nav_buttons.values():
            button.setFocus()

    def _create_sidebar(self) -> QFrame:
        """Create the persistent navigation sidebar with preserved branding."""
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(236)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(10)

        # Top CaseForge application title + authoritative version badge
        header_block = QVBoxLayout()
        header_block.setContentsMargins(4, 0, 4, 2)
        header_block.setSpacing(4)
        self.caseforge_header_label = QLabel(APP_NAME)
        self.caseforge_header_label.setObjectName("brandTitle")
        header_block.addWidget(self.caseforge_header_label)

        version_row = QHBoxLayout()
        version_row.setContentsMargins(0, 0, 0, 0)
        version_row.setSpacing(6)
        self.version_label = QLabel(f"v{__version__}")
        self.version_label.setObjectName("versionBadge")
        self.version_label.setAccessibleName(f"CaseForge version {__version__}")
        version_row.addWidget(self.version_label)
        subtitle_label = QLabel("Benchmark Studio")
        subtitle_label.setObjectName("sidebarCaption")
        version_row.addWidget(subtitle_label)
        version_row.addStretch()
        header_block.addLayout(version_row)
        layout.addLayout(header_block)

        top_divider = QFrame()
        top_divider.setObjectName("sidebarDivider")
        layout.addWidget(top_divider)

        # Navigation buttons
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = (
            ("overview", "Overview"),
            ("code_cases", "Code Cases"),
            ("case_packs", "Case Packs"),
            ("generated", "Generated"),
            ("settings", "Settings"),
        )
        nav_container = QVBoxLayout()
        nav_container.setContentsMargins(0, 4, 0, 4)
        nav_container.setSpacing(4)
        for key, label in nav_items:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setAccessibleName(f"{label} page")
            _set_variant(btn, "nav")
            btn.clicked.connect(lambda _checked=False, target=key: self.navigate_to(target))
            self.nav_group.addButton(btn)
            self.nav_buttons[key] = btn
            nav_container.addWidget(btn)
        layout.addLayout(nav_container)

        layout.addStretch()

        # Live lifecycle status box (visible on every page)
        self.sidebar_status_card = QFrame()
        self.sidebar_status_card.setObjectName("sidebarStatusCard")
        status_layout = QVBoxLayout(self.sidebar_status_card)
        status_layout.setContentsMargins(12, 10, 12, 10)
        status_layout.setSpacing(6)

        status_header = QHBoxLayout()
        status_header.setContentsMargins(0, 0, 0, 0)
        status_title = QLabel("Generation")
        status_title.setObjectName("sectionLabel")
        self.sidebar_lifecycle_badge = QLabel("Idle")
        _set_badge(self.sidebar_lifecycle_badge, "Idle", "neutral")
        status_header.addWidget(status_title)
        status_header.addStretch()
        status_header.addWidget(self.sidebar_lifecycle_badge)
        status_layout.addLayout(status_header)

        self.sidebar_progress_label = QLabel("No active batch")
        self.sidebar_progress_label.setObjectName("helperText")
        self.sidebar_progress_label.setWordWrap(True)
        status_layout.addWidget(self.sidebar_progress_label)

        self.sidebar_stop_btn = QPushButton("Stop Generation")
        _set_variant(self.sidebar_stop_btn, "danger")
        self.sidebar_stop_btn.setEnabled(False)
        self.sidebar_stop_btn.setVisible(False)
        self.sidebar_stop_btn.clicked.connect(self._cancel_generation)
        status_layout.addWidget(self.sidebar_stop_btn)
        layout.addWidget(self.sidebar_status_card)

        bottom_divider = QFrame()
        bottom_divider.setObjectName("sidebarDivider")
        layout.addWidget(bottom_divider)

        # Standardized TaskPuppyKreations sidebar branding (uses assets/TPK-Logo.png
        # verbatim, preserving original aspect ratio, transparency, and colors).
        self.branding_widget = QWidget()
        self.branding_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        branding_layout = QVBoxLayout(self.branding_widget)
        branding_layout.setContentsMargins(0, 0, 0, 0)
        branding_layout.setSpacing(0)
        branding_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.branding_logo_label = QLabel()
        self.branding_logo_label.setAccessibleName("TaskPuppyKreations logo")
        self.branding_logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._branding_logo_source: Optional[QPixmap] = None
        logo_path = resource_path("assets/TPK-Logo.png")
        if logo_path:
            logo_pixmap = QPixmap(str(logo_path))
            if not logo_pixmap.isNull():
                self._branding_logo_source = logo_pixmap
                self._update_branding_logo_pixmap()
            else:
                self.branding_logo_label.hide()
        else:
            self.branding_logo_label.hide()
        branding_layout.addWidget(
            self.branding_logo_label, 0, Qt.AlignmentFlag.AlignHCenter
        )

        self.branding_label = QLabel(taskpuppy_brand_html())
        brand_font = QFont(self.font())
        brand_font.setPointSize(10)
        brand_font.setBold(True)
        self.branding_label.setFont(brand_font)
        self.branding_label.setTextFormat(Qt.RichText)
        self.branding_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.branding_label.setAccessibleName("TaskPuppyKreations")
        self.branding_label.setToolTip("TaskPuppyKreations")
        branding_layout.addWidget(self.branding_label)
        layout.addWidget(self.branding_widget)

        return sidebar

    def _update_branding_logo_pixmap(self):
        """Scale the TaskPuppyKreations logo responsively (~50% larger when room permits)."""
        source = getattr(self, "_branding_logo_source", None)
        if source is None or source.isNull():
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        stop_visible = bool(
            hasattr(self, "sidebar_stop_btn") and self.sidebar_stop_btn.isVisible()
        )
        reserved_height = 532 if stop_visible else 486
        available_height = max(116, self.height() - reserved_height)
        target_height = min(238, available_height)
        aspect = source.width() / max(1, source.height())
        target_width = min(192, max(92, round(target_height * aspect)))
        cache_key = (target_width, target_height, round(dpr, 3))
        if self._branding_logo_cache_key == cache_key:
            return
        self._branding_logo_cache_key = cache_key

        physical_bounds = QSize(
            max(1, round(target_width * dpr)),
            max(1, round(target_height * dpr)),
        )
        scaled = source.scaled(
            physical_bounds,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled.setDevicePixelRatio(dpr)
        logical_size = QSize(
            max(1, math.ceil(scaled.width() / dpr)),
            max(1, math.ceil(scaled.height() / dpr)),
        )
        self.branding_logo_label.setPixmap(scaled)
        self.branding_logo_label.setFixedSize(logical_size)

    def _create_overview_page(self) -> QScrollArea:
        """Create the Overview summary dashboard page."""
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        header, _ = _make_page_header(
            "Overview",
            "Current provider connection evidence, generation lifecycle, and recoverable batches.",
        )
        layout.addWidget(header)

        self._overview_grid = QGridLayout()
        self._overview_grid.setHorizontalSpacing(14)
        self._overview_grid.setVerticalSpacing(14)

        # Card 1: Provider & Connection
        self._overview_provider_card, provider_layout = _make_card("Provider & Connection")
        conn_row = QHBoxLayout()
        conn_row.setSpacing(8)
        conn_caption = QLabel("Status:")
        conn_caption.setObjectName("sectionLabel")
        self.overview_connection_badge = QLabel("Not tested")
        _set_badge(self.overview_connection_badge, "Not tested", "neutral")
        conn_row.addWidget(conn_caption)
        conn_row.addWidget(self.overview_connection_badge)
        conn_row.addStretch()
        provider_layout.addLayout(conn_row)

        self.overview_model_label = QLabel()
        self.overview_model_label.setObjectName("metricValue")
        self.overview_model_label.setTextFormat(Qt.TextFormat.PlainText)
        self.overview_model_label.setWordWrap(True)
        provider_layout.addWidget(self.overview_model_label)

        self.overview_provider_detail_label = QLabel()
        self.overview_provider_detail_label.setObjectName("helperText")
        self.overview_provider_detail_label.setWordWrap(True)
        self.overview_provider_detail_label.setTextFormat(Qt.TextFormat.PlainText)
        provider_layout.addWidget(self.overview_provider_detail_label)
        provider_layout.addStretch()

        # Card 2: Generation Lifecycle
        self._overview_lifecycle_card, lifecycle_layout = _make_card("Generation Lifecycle")
        life_row = QHBoxLayout()
        life_row.setSpacing(8)
        life_caption = QLabel("State:")
        life_caption.setObjectName("sectionLabel")
        self.overview_lifecycle_badge = QLabel("Idle")
        _set_badge(self.overview_lifecycle_badge, "Idle", "neutral")
        life_row.addWidget(life_caption)
        life_row.addWidget(self.overview_lifecycle_badge)
        life_row.addStretch()
        lifecycle_layout.addLayout(life_row)

        self.overview_progress_label = QLabel("No batch started yet")
        self.overview_progress_label.setObjectName("metricValue")
        lifecycle_layout.addWidget(self.overview_progress_label)

        self.overview_progress_bar = QProgressBar()
        self.overview_progress_bar.setRange(0, 1)
        self.overview_progress_bar.setValue(0)
        self.overview_progress_bar.setFormat("%v / %m committed")
        lifecycle_layout.addWidget(self.overview_progress_bar)

        self.overview_status_detail_label = QLabel("Ready")
        self.overview_status_detail_label.setObjectName("helperText")
        self.overview_status_detail_label.setWordWrap(True)
        self.overview_status_detail_label.setTextFormat(Qt.TextFormat.PlainText)
        lifecycle_layout.addWidget(self.overview_status_detail_label)
        lifecycle_layout.addStretch()

        # Card 3: Recoverable Batches
        self._overview_resume_card, resume_layout = _make_card("Recoverable Batches")
        self.overview_resume_headline = QLabel("Checking saved batches…")
        self.overview_resume_headline.setObjectName("metricValue")
        self.overview_resume_headline.setWordWrap(True)
        resume_layout.addWidget(self.overview_resume_headline)

        self.overview_resume_detail = QLabel("Inspecting local generation state.")
        self.overview_resume_detail.setObjectName("helperText")
        self.overview_resume_detail.setWordWrap(True)
        self.overview_resume_detail.setTextFormat(Qt.TextFormat.PlainText)
        resume_layout.addWidget(self.overview_resume_detail)
        resume_layout.addStretch()

        # Card 4: Generated Library & Packs
        self._overview_library_card, library_layout = _make_card("Generated Output")
        self.overview_cases_headline = QLabel("0 generated cases")
        self.overview_cases_headline.setObjectName("metricValue")
        library_layout.addWidget(self.overview_cases_headline)

        self.overview_library_detail = QLabel()
        self.overview_library_detail.setObjectName("helperText")
        self.overview_library_detail.setWordWrap(True)
        self.overview_library_detail.setTextFormat(Qt.TextFormat.PlainText)
        library_layout.addWidget(self.overview_library_detail)
        library_layout.addStretch()

        layout.addLayout(self._overview_grid)

        # Quick Navigation Card
        shortcuts_card, shortcuts_layout = _make_card(
            "Workspace Shortcuts",
            "Jump directly to generation controls, fixed-slot packs, generated results, or provider settings.",
        )
        shortcuts_row = QHBoxLayout()
        shortcuts_row.setSpacing(10)

        self.overview_code_cases_btn = QPushButton("Open Code Cases")
        _set_variant(self.overview_code_cases_btn, "primary")
        self.overview_code_cases_btn.clicked.connect(lambda: self.navigate_to("code_cases"))
        shortcuts_row.addWidget(self.overview_code_cases_btn)

        self.overview_case_packs_btn = QPushButton("Open Case Packs")
        self.overview_case_packs_btn.clicked.connect(lambda: self.navigate_to("case_packs"))
        shortcuts_row.addWidget(self.overview_case_packs_btn)

        self.overview_generated_btn = QPushButton("View Generated")
        self.overview_generated_btn.clicked.connect(lambda: self.navigate_to("generated"))
        shortcuts_row.addWidget(self.overview_generated_btn)

        self.overview_settings_btn = QPushButton("Provider Settings")
        _set_variant(self.overview_settings_btn, "subtle")
        self.overview_settings_btn.clicked.connect(lambda: self.navigate_to("settings"))
        shortcuts_row.addWidget(self.overview_settings_btn)

        shortcuts_row.addStretch()
        shortcuts_layout.addLayout(shortcuts_row)
        layout.addWidget(shortcuts_card)

        layout.addStretch()
        return _wrap_scroll_page(content)

    def _create_code_cases_page(self) -> QScrollArea:
        """Create the primary Code Cases generation, progress, and resume page."""
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        # Compact right-aligned provider pill in header
        target_pill = QWidget()
        target_pill_layout = QHBoxLayout(target_pill)
        target_pill_layout.setContentsMargins(0, 0, 0, 0)
        target_pill_layout.setSpacing(8)
        self.code_cases_provider_badge = QLabel("Model: qwen · Not tested")
        self.code_cases_provider_badge.setTextFormat(Qt.TextFormat.PlainText)
        _set_badge(self.code_cases_provider_badge, "Model: qwen · Not tested", "neutral")
        self.code_cases_settings_link = QPushButton("Settings")
        _set_variant(self.code_cases_settings_link, "subtle")
        self.code_cases_settings_link.clicked.connect(lambda: self.navigate_to("settings"))
        target_pill_layout.addWidget(self.code_cases_provider_badge)
        target_pill_layout.addWidget(self.code_cases_settings_link)

        header, _ = _make_page_header(
            "Code Cases",
            "Configure small benchmark batches, monitor committed progress, and safely stop or resume runs.",
            right_widget=target_pill,
        )
        layout.addWidget(header)

        # Prominent Generation Controls & Progress card at the top
        self.progress_group, progress_layout = _make_card("Generation Control & Progress")

        lifecycle_row = QHBoxLayout()
        lifecycle_row.setSpacing(12)
        self.lifecycle_badge = QLabel("Idle")
        _set_badge(self.lifecycle_badge, "Idle", "neutral")
        lifecycle_row.addWidget(self.lifecycle_badge)

        self.committed_metric_label = QLabel("Committed: 0")
        self.committed_metric_label.setObjectName("sectionLabel")
        self.requested_metric_label = QLabel("Requested: —")
        self.requested_metric_label.setObjectName("helperText")
        self.remaining_metric_label = QLabel("Remaining: —")
        self.remaining_metric_label.setObjectName("helperText")
        lifecycle_row.addWidget(self.committed_metric_label)
        lifecycle_row.addWidget(self.requested_metric_label)
        lifecycle_row.addWidget(self.remaining_metric_label)
        lifecycle_row.addStretch()
        progress_layout.addLayout(lifecycle_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m committed")
        progress_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("helperText")
        self.status_label.setWordWrap(True)
        progress_layout.addWidget(self.status_label)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(10)
        self.generate_btn = QPushButton("Start New Batch")
        _set_variant(self.generate_btn, "primary")
        self.generate_btn.setMinimumHeight(38)
        self.generate_btn.clicked.connect(self._start_generation)
        actions_row.addWidget(self.generate_btn)

        self.cancel_btn = QPushButton("Stop")
        _set_variant(self.cancel_btn, "danger")
        self.cancel_btn.setMinimumHeight(38)
        self.cancel_btn.setToolTip(
            "Stop local generation and interrupt the active HTTP request at the earliest safe boundary."
        )
        self.cancel_btn.clicked.connect(self._cancel_generation)
        self.cancel_btn.setEnabled(False)
        actions_row.addWidget(self.cancel_btn)
        actions_row.addStretch()
        progress_layout.addLayout(actions_row)
        progress_layout.addStretch()

        # Distinct Recoverable Batches card
        self._code_cases_resume_card, resume_layout = _make_card(
            "Recoverable Batches",
            "Resume an interrupted or failed batch from its committed progress without overwriting completed cases.",
        )
        resume_row = QHBoxLayout()
        resume_row.setSpacing(10)
        self.resume_combo = QComboBox()
        self.resume_combo.setAccessibleName("Saved generation batch")
        self.resume_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.resume_combo.setMinimumContentsLength(24)
        self.resume_combo.currentIndexChanged.connect(self._update_resume_control)
        resume_row.addWidget(self.resume_combo, 1)

        self.resume_btn = QPushButton("Resume Batch")
        _set_variant(self.resume_btn, "resume")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self._resume_generation)
        resume_row.addWidget(self.resume_btn)

        self.refresh_resume_btn = QPushButton("Refresh Batches")
        _set_variant(self.refresh_resume_btn, "subtle")
        self.refresh_resume_btn.clicked.connect(self._refresh_resume_runs)
        resume_row.addWidget(self.refresh_resume_btn)
        resume_layout.addLayout(resume_row)

        self.resume_status = QLabel()
        self.resume_status.setObjectName("statusSurface")
        self.resume_status.setTextFormat(Qt.TextFormat.PlainText)
        self.resume_status.setWordWrap(True)
        resume_layout.addWidget(self.resume_status)
        resume_layout.addStretch()

        self._code_cases_settings_card = self._create_settings_group()
        self._code_cases_distribution_card = self._create_distribution_group()

        # Responsive multi-card grid (1->2->3 columns across compact/wide/ultrawide)
        self._code_cases_grid = QGridLayout()
        self._code_cases_grid.setHorizontalSpacing(14)
        self._code_cases_grid.setVerticalSpacing(14)
        layout.addLayout(self._code_cases_grid)

        layout.addStretch()
        return _wrap_scroll_page(content)

    def _create_settings_group(self) -> QFrame:
        """Create the batch configuration, scope, and output location card."""
        card, card_layout = _make_card(
            "Batch Configuration",
            "Target count, language/difficulty scope, retry limit, and output destination.",
        )
        layout = QFormLayout()
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(10)

        # Number of cases
        count_row = QWidget()
        count_layout = QHBoxLayout(count_row)
        count_layout.setContentsMargins(0, 0, 0, 0)
        count_layout.setSpacing(10)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 100)
        self.count_spin.setValue(self._settings.get("count", 10))
        self.count_spin.setMinimumWidth(96)
        self.count_spin.setMaximumWidth(116)
        count_hint = QLabel("Practical small batches (e.g. 5–20) work best.")
        count_hint.setObjectName("mutedText")
        count_hint.setWordWrap(True)
        count_layout.addWidget(self.count_spin)
        count_layout.addWidget(count_hint, 1)
        layout.addRow("Number of Cases:", count_row)

        # Max retries
        self.retries_spin = QSpinBox()
        self.retries_spin.setRange(1, 20)
        self.retries_spin.setValue(self._settings.get("max_retries", 5))
        self.retries_spin.setMinimumWidth(96)
        self.retries_spin.setMaximumWidth(116)
        self.retries_spin.valueChanged.connect(self._sync_overview_and_headers)
        layout.addRow("Max Retries:", self.retries_spin)

        # Difficulties
        diff_widget = QWidget()
        diff_layout = QHBoxLayout(diff_widget)
        diff_layout.setContentsMargins(0, 0, 0, 0)
        diff_layout.setSpacing(14)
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
        diff_layout.addStretch()
        layout.addRow("Difficulties:", diff_widget)

        # Output directory
        output_widget = QWidget()
        output_layout = QHBoxLayout(output_widget)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.setSpacing(8)
        self.output_dir_input = QLineEdit(self._settings.get("output_dir", "./generated_tests"))
        self.output_dir_input.textChanged.connect(self._sync_overview_and_headers)
        output_btn = QPushButton("Browse...")
        _set_variant(output_btn, "subtle")
        output_btn.clicked.connect(self._browse_output_dir)
        output_layout.addWidget(self.output_dir_input, 1)
        output_layout.addWidget(output_btn)
        layout.addRow("Output Folder:", output_widget)

        # Languages
        lang_col = QWidget()
        lang_layout = QVBoxLayout(lang_col)
        lang_layout.setContentsMargins(0, 0, 0, 0)
        lang_layout.setSpacing(4)
        self.language_list = QListWidget()
        self.language_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.language_list.setUniformItemSizes(True)
        self.language_list.setSpacing(2)
        self.language_list.setMaximumHeight(140)
        self.language_list.setMinimumHeight(105)
        language_row_height = max(26, self.language_list.fontMetrics().height() + 10)
        for lang in LANGUAGES:
            item = QListWidgetItem(lang)
            item.setSizeHint(QSize(0, language_row_height))
            self.language_list.addItem(item)
            if lang in self._settings.get("languages", []):
                item.setSelected(True)
        lang_hint = QLabel("Leave unselected to include all supported languages.")
        lang_hint.setObjectName("mutedText")
        lang_layout.addWidget(self.language_list)
        lang_layout.addWidget(lang_hint)
        layout.addRow("Languages:", lang_col)

        card_layout.addLayout(layout)
        return card

    def _create_distribution_group(self) -> QFrame:
        """Create the expected conclusion distribution card."""
        card, card_layout = _make_card(
            "Expected Result Distribution",
            "Target mix of defect and non-defect benchmark conclusions.",
        )
        layout = QFormLayout()
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(10)

        def make_ratio_spin(setting_key: str, default_ratio: float) -> QSpinBox:
            spin = QSpinBox()
            spin.setRange(0, 100)
            spin.setValue(int(round(self._settings.get(setting_key, default_ratio) * 100)))
            spin.setSuffix("%")
            spin.setMinimumWidth(96)
            spin.setMaximumWidth(136)
            spin.valueChanged.connect(self._update_distribution_summary)
            return spin

        self.bug_ratio_spin = make_ratio_spin("conclusion_bug", 0.40)
        layout.addRow("Concrete Defect:", self.bug_ratio_spin)

        self.correct_ratio_spin = make_ratio_spin("conclusion_correct", 0.30)
        layout.addRow("Correct / Handled:", self.correct_ratio_spin)

        self.unsupported_ratio_spin = make_ratio_spin("conclusion_unsupported", 0.15)
        layout.addRow("Unsupported Evidence:", self.unsupported_ratio_spin)

        self.needs_context_ratio_spin = make_ratio_spin("conclusion_needs_context", 0.10)
        layout.addRow("Needs Context:", self.needs_context_ratio_spin)

        self.intentional_ratio_spin = make_ratio_spin("conclusion_intentional", 0.05)
        layout.addRow("Intentional Behavior:", self.intentional_ratio_spin)

        card_layout.addLayout(layout)

        self.distribution_total_label = QLabel()
        self.distribution_total_label.setObjectName("helperText")
        self.distribution_total_label.setWordWrap(True)
        card_layout.addWidget(self.distribution_total_label)
        card_layout.addStretch()
        self._update_distribution_summary()
        return card

    def _update_distribution_summary(self):
        total = (
            self.bug_ratio_spin.value()
            + self.correct_ratio_spin.value()
            + self.unsupported_ratio_spin.value()
            + self.needs_context_ratio_spin.value()
            + self.intentional_ratio_spin.value()
        )
        if total == 0:
            self.distribution_total_label.setText(
                "Total: 0% — set at least one conclusion weight above 0%."
            )
        elif total == 100:
            self.distribution_total_label.setText("Total: 100% (exact proportions).")
        else:
            self.distribution_total_label.setText(
                f"Total: {total}% (automatically normalized when generating)."
            )

    def _create_case_packs_page(self) -> QScrollArea:
        """Create the dedicated Built-in Evaluation Packs page."""
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        header, _ = _make_page_header(
            "Case Packs",
            "Generate, preview, and export fixed-slot evaluation packs with deterministic rubrics.",
        )
        layout.addWidget(header)

        pack_card, pack_layout = _make_card(
            "Built-in Evaluation Pack",
            "Fixed-slot evaluation packs are distinct from open-ended Code Cases and always generate a complete frozen set.",
        )

        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        self.builtin_pack_combo = QComboBox()
        self.builtin_pack_combo.setAccessibleName("Built-in evaluation pack")
        self.builtin_pack_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.builtin_pack_combo.setMinimumContentsLength(24)
        for pack in get_builtin_evaluation_packs():
            self.builtin_pack_combo.addItem(pack.title, pack.pack_id)
        form.addRow("Evaluation Pack:", self.builtin_pack_combo)
        pack_layout.addLayout(form)

        self.builtin_pack_description = QLabel(
            "12 independently-run contested-status cases.\n"
            "Facts and rubrics are fixed; presentation is generated by the configured model."
        )
        self.builtin_pack_description.setObjectName("statusSurface")
        self.builtin_pack_description.setWordWrap(True)
        pack_layout.addWidget(self.builtin_pack_description)

        self.pack_target_hint_label = QLabel()
        self.pack_target_hint_label.setObjectName("helperText")
        self.pack_target_hint_label.setWordWrap(True)
        self.pack_target_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        pack_layout.addWidget(self.pack_target_hint_label)

        pack_actions = QHBoxLayout()
        pack_actions.setSpacing(10)
        self.generate_pack_button = QPushButton("Generate Pack")
        _set_variant(self.generate_pack_button, "primary")
        self.generate_pack_button.clicked.connect(self._generate_selected_pack)
        pack_actions.addWidget(self.generate_pack_button)

        self.preview_pack_button = QPushButton("Preview Pack")
        self.preview_pack_button.clicked.connect(self._preview_frozen_pack)
        self.preview_pack_button.setEnabled(False)
        pack_actions.addWidget(self.preview_pack_button)

        self.export_pack_button = QPushButton("Export Frozen Pack")
        self.export_pack_button.clicked.connect(self._export_frozen_pack)
        self.export_pack_button.setEnabled(False)
        pack_actions.addWidget(self.export_pack_button)
        pack_actions.addStretch()
        pack_layout.addLayout(pack_actions)
        pack_layout.addStretch()

        self._case_packs_select_card = pack_card
        self._case_packs_progress_card, progress_layout = _make_card("Pack Generation Progress")
        self.pack_progress_bar = QProgressBar()
        self.pack_progress_bar.setRange(0, 12)
        self.pack_progress_bar.setValue(0)
        self.pack_progress_bar.setTextVisible(True)
        self.pack_progress_bar.setFormat("%v / %m slots")
        progress_layout.addWidget(self.pack_progress_bar)

        self.pack_status_label = QLabel("No frozen pack")
        self.pack_status_label.setObjectName("helperText")
        self.pack_status_label.setWordWrap(True)
        progress_layout.addWidget(self.pack_status_label)
        progress_layout.addStretch()

        self._case_packs_grid = QGridLayout()
        self._case_packs_grid.setHorizontalSpacing(14)
        self._case_packs_grid.setVerticalSpacing(14)
        layout.addLayout(self._case_packs_grid)

        # Keep concise aliases for callers that refer to controls by role.
        self.pack_selector = self.builtin_pack_combo
        self.generate_pack_btn = self.generate_pack_button
        self.preview_pack_btn = self.preview_pack_button
        self.export_pack_btn = self.export_pack_button

        layout.addStretch()
        return _wrap_scroll_page(content)

    def _create_generated_page(self) -> QWidget:
        """Create the Generated cases inspection and verification page."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        self.generated_count_badge = QLabel("0 cases")
        _set_badge(self.generated_count_badge, "0 cases", "neutral")

        header, self.generated_cases_label = _make_page_header(
            "Generated Cases",
            "Review committed cases, open Markdown previews, and verify saved file locations.",
            right_widget=self.generated_count_badge,
        )
        layout.addWidget(header)

        self.generated_output_location_label = QLabel()
        self.generated_output_location_label.setObjectName("mutedText")
        self.generated_output_location_label.setWordWrap(True)
        self.generated_output_location_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.generated_output_location_label)

        # Helpful empty-state banner when no cases are loaded yet
        self.generated_empty_card = QFrame()
        self.generated_empty_card.setObjectName("emptyStateCard")
        empty_layout = QHBoxLayout(self.generated_empty_card)
        empty_layout.setContentsMargins(16, 12, 16, 12)
        empty_layout.setSpacing(12)
        self.generated_empty_label = QLabel(
            "No generated cases in this session yet. Start or resume a batch in Code Cases to populate this table."
        )
        self.generated_empty_label.setObjectName("helperText")
        self.generated_empty_label.setWordWrap(True)
        empty_go_btn = QPushButton("Go to Code Cases")
        _set_variant(empty_go_btn, "subtle")
        empty_go_btn.clicked.connect(lambda: self.navigate_to("code_cases"))
        empty_layout.addWidget(self.generated_empty_label, 1)
        empty_layout.addWidget(empty_go_btn)
        layout.addWidget(self.generated_empty_card)

        # Cases table
        self.cases_table = QTableWidget()
        self.cases_table.setColumnCount(7)
        self.cases_table.setHorizontalHeaderLabels([
            "#", "Title", "Language", "Domain", "Difficulty", "Result Type", "Status"
        ])
        header_view = self.cases_table.horizontalHeader()
        header_view.setMinimumSectionSize(44)
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.cases_table.setColumnWidth(0, 48)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5, 6):
            header_view.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.cases_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cases_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.cases_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cases_table.setAlternatingRowColors(True)
        self.cases_table.setShowGrid(False)
        self.cases_table.verticalHeader().setVisible(False)
        self.cases_table.verticalHeader().setDefaultSectionSize(34)
        self.cases_table.cellDoubleClicked.connect(lambda _row, _col: self._preview_selected())
        table_model = self.cases_table.model()
        table_model.rowsInserted.connect(self._update_generated_empty_state)
        table_model.rowsRemoved.connect(self._update_generated_empty_state)
        table_model.modelReset.connect(self._update_generated_empty_state)
        layout.addWidget(self.cases_table, stretch=1)

        # Action buttons row
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)
        self.action_button_layout = btn_layout

        self.preview_btn = QPushButton("Preview")
        _set_variant(self.preview_btn, "primary")
        self.preview_btn.clicked.connect(self._preview_selected)
        btn_layout.addWidget(self.preview_btn)

        self.regenerate_btn = QPushButton("Regenerate")
        _set_variant(self.regenerate_btn, "subtle")
        self.regenerate_btn.clicked.connect(self._regenerate_selected)
        btn_layout.addWidget(self.regenerate_btn)

        self.delete_btn = QPushButton("Delete")
        _set_variant(self.delete_btn, "danger")
        self.delete_btn.setToolTip(
            "Remove selected case rows from this list without deleting the saved .md files."
        )
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_layout.addWidget(self.delete_btn)

        btn_layout.addStretch()

        self.save_selected_btn = QPushButton("Save Selected")
        self.save_selected_btn.clicked.connect(self._save_selected)
        btn_layout.addWidget(self.save_selected_btn)

        self.save_all_btn = QPushButton("Save All")
        self.save_all_btn.clicked.connect(self._save_all)
        btn_layout.addWidget(self.save_all_btn)

        layout.addLayout(btn_layout)
        self._update_generated_empty_state()
        return page

    def _create_settings_page(self) -> QScrollArea:
        """Create the grouped Provider, Credential, and Inference Settings page."""
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        header, _ = _make_page_header(
            "Settings",
            "Configure your model provider endpoint, OS-backed API key storage, and inference budgets.",
        )
        layout.addWidget(header)

        # Card 1: Provider Connection
        self._settings_conn_card, conn_layout = _make_card(
            "Provider Connection",
            "Select a request profile, endpoint URL, and model identifier, then test connectivity.",
        )
        conn_form = QFormLayout()
        conn_form.setHorizontalSpacing(14)
        conn_form.setVerticalSpacing(10)

        self.provider_profile_combo = QComboBox()
        self.provider_profile_combo.addItem("Generic OpenAI-compatible", "openai-compatible")
        self.provider_profile_combo.addItem("Strata (reasoning-capable model)", "strata")
        index = self.provider_profile_combo.findData(self._settings["provider_profile"])
        self.provider_profile_combo.setCurrentIndex(max(index, 0))
        self.provider_profile_combo.setToolTip(
            "Select Strata only for a Strata endpoint and a model that supports these reasoning controls."
        )
        self.provider_profile_combo.currentIndexChanged.connect(self._on_provider_profile_changed)
        conn_form.addRow("Request Profile:", self.provider_profile_combo)

        self.base_url_input = QLineEdit(str(self._settings.get("base_url") or DEFAULT_BASE_URL))
        self.base_url_input.setPlaceholderText(DEFAULT_BASE_URL)
        self.base_url_input.textChanged.connect(self._on_base_url_changed)
        self.base_url_input.editingFinished.connect(self._on_base_url_editing_finished)
        conn_form.addRow("API Endpoint:", self.base_url_input)

        self.model_input = QLineEdit(str(self._settings.get("model") or "qwen"))
        self.model_input.setPlaceholderText("qwen")
        self.model_input.textChanged.connect(self._mark_connection_untested)
        conn_form.addRow("Model ID:", self.model_input)

        conn_action_row = QWidget()
        conn_action_layout = QHBoxLayout(conn_action_row)
        conn_action_layout.setContentsMargins(0, 2, 0, 0)
        conn_action_layout.setSpacing(12)
        self.test_connection_btn = QPushButton("Test Connection")
        self.test_connection_btn.clicked.connect(self._test_connection)
        self.connection_status = QLabel("Not tested")
        _set_badge(self.connection_status, "Not tested", "neutral")
        conn_action_layout.addWidget(self.test_connection_btn)
        conn_action_layout.addWidget(self.connection_status)
        conn_action_layout.addStretch()
        conn_form.addRow("Connection:", conn_action_row)

        conn_layout.addLayout(conn_form)
        conn_layout.addStretch()

        # Card 2: Credentials & Secure Storage
        self._settings_cred_card, cred_layout = _make_card(
            "Credentials & Secure Storage",
            "Precedence: Unsaved session key → Remembered OS vault key (endpoint-scoped) → "
            "Environment variable → Unauthenticated. Keys are never stored in settings.json.",
        )
        cred_form = QFormLayout()
        cred_form.setHorizontalSpacing(14)
        cred_form.setVerticalSpacing(10)

        api_key_row = QWidget()
        api_key_layout = QHBoxLayout(api_key_row)
        api_key_layout.setContentsMargins(0, 0, 0, 0)
        api_key_layout.setSpacing(8)
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setClearButtonEnabled(True)
        self.api_key_input.setPlaceholderText("Optional API key")
        self.api_key_input.textChanged.connect(self._on_credential_inputs_changed)
        self.toggle_api_key_btn = QPushButton("Show")
        _set_variant(self.toggle_api_key_btn, "subtle")
        self.toggle_api_key_btn.setCheckable(True)
        self.toggle_api_key_btn.setAccessibleName("Show or hide API key")
        self.toggle_api_key_btn.toggled.connect(self._toggle_api_key_visibility)
        api_key_layout.addWidget(self.api_key_input, 1)
        api_key_layout.addWidget(self.toggle_api_key_btn)
        cred_form.addRow("API Key:", api_key_row)

        credential_controls_row = QWidget()
        credential_controls_layout = QHBoxLayout(credential_controls_row)
        credential_controls_layout.setContentsMargins(0, 0, 0, 0)
        credential_controls_layout.setSpacing(12)
        self.remember_api_key_cb = QCheckBox("Remember API key")
        self.remember_api_key_cb.setToolTip(
            "Save the API key securely in your native OS credential store for this endpoint. "
            "API keys are never saved in plaintext settings."
        )
        self.remember_api_key_cb.toggled.connect(self._update_credential_status_ui)
        self.forget_api_key_btn = QPushButton("Forget Saved Key")
        _set_variant(self.forget_api_key_btn, "danger")
        self.forget_api_key_btn.setEnabled(False)
        self.forget_api_key_btn.setToolTip(
            "Remove the saved API key for the current endpoint from your OS credential store."
        )
        self.forget_api_key_btn.clicked.connect(self._forget_saved_api_key)
        credential_controls_layout.addWidget(self.remember_api_key_cb)
        credential_controls_layout.addStretch()
        credential_controls_layout.addWidget(self.forget_api_key_btn)
        cred_form.addRow("", credential_controls_row)

        self.credential_status_label = QLabel()
        self.credential_status_label.setObjectName("statusSurface")
        self.credential_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.credential_status_label.setWordWrap(True)
        cred_form.addRow("Credential Status:", self.credential_status_label)

        self.api_key_env_input = QLineEdit(str(self._settings.get("api_key_env") or ""))
        self.api_key_env_input.setPlaceholderText("OPENAI_API_KEY (optional)")
        self.api_key_env_input.textChanged.connect(self._on_credential_inputs_changed)
        cred_form.addRow("API Key Env Var:", self.api_key_env_input)

        cred_layout.addLayout(cred_form)
        cred_layout.addStretch()

        # Card 3: Inference & Reasoning Controls
        self._settings_inf_card, inf_layout = _make_card(
            "Inference & Reasoning Controls",
            "Reasoning overrides and provider-default output apply to the Strata profile. "
            "Generic OpenAI-compatible endpoints use provider-default reasoning and an explicit output token limit.",
        )
        inf_form = QFormLayout()
        inf_form.setHorizontalSpacing(14)
        inf_form.setVerticalSpacing(10)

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
        self.reasoning_effort_combo.currentIndexChanged.connect(self._on_reasoning_effort_changed)
        inf_form.addRow("Reasoning Effort:", self.reasoning_effort_combo)

        def token_dropdown(setting, accessible_name, tooltip):
            value = self._settings[setting]
            combo = QComboBox()
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            combo.setAccessibleName(accessible_name)
            combo.setToolTip(tooltip)
            editor = combo.lineEdit()
            editor.setPlaceholderText("Provider Default")
            editor.setToolTip(tooltip)
            editor.setText("" if value is None else str(value))
            editor.textChanged.connect(self._clear_settings_feedback)
            combo.activated.connect(
                lambda idx, box=combo: self._on_token_preset_activated(box, idx)
            )
            return combo, editor

        self.thinking_budget_combo, self.thinking_budget_input = token_dropdown(
            "reasoning_budget_tokens",
            "Thinking budget tokens",
            "Strata token budget for internal reasoning. Select a preset or type a custom whole number. "
            "Blank or Provider Default omits the override; zero removes the thinking cap.",
        )
        inf_form.addRow("Thinking Budget:", self.thinking_budget_combo)

        self.max_output_tokens_combo, self.max_output_tokens_input = token_dropdown(
            "max_tokens",
            "Maximum output tokens",
            "Total output per software case request. Select a preset or type a custom whole number. "
            "On Strata it includes reasoning and answer tokens and allows Provider Default.",
        )
        inf_form.addRow("Maximum Output Tokens:", self.max_output_tokens_combo)
        self._refresh_token_dropdown_presets()

        inf_layout.addLayout(inf_form)
        inf_layout.addStretch()

        self._settings_grid = QGridLayout()
        self._settings_grid.setHorizontalSpacing(14)
        self._settings_grid.setVerticalSpacing(14)
        layout.addLayout(self._settings_grid)

        # Bottom Save Configuration bar
        save_row = QHBoxLayout()
        save_row.setSpacing(12)
        self.save_provider_settings_btn = QPushButton("Save Configuration")
        _set_variant(self.save_provider_settings_btn, "primary")
        self.save_provider_settings_btn.setToolTip(
            "Save provider settings and, if Remember API key is enabled, store or replace the API key securely."
        )
        self.save_provider_settings_btn.clicked.connect(self._save_provider_settings)
        save_row.addWidget(self.save_provider_settings_btn)

        self.settings_feedback_label = QLabel("")
        self.settings_feedback_label.setObjectName("helperText")
        self.settings_feedback_label.setTextFormat(Qt.TextFormat.PlainText)
        self.settings_feedback_label.setWordWrap(True)
        save_row.addWidget(self.settings_feedback_label, 1)
        layout.addLayout(save_row)

        layout.addStretch()
        return _wrap_scroll_page(content)

    def _on_provider_profile_changed(self):
        self._refresh_token_dropdown_presets()
        self._mark_connection_untested()

    def _on_reasoning_effort_changed(self):
        self._refresh_token_dropdown_presets()
        self._clear_settings_feedback()

    @staticmethod
    def _populate_token_combo(
        combo: QComboBox,
        *,
        include_provider_default: bool,
        presets: tuple[int, ...],
    ) -> None:
        """Rebuild dropdown presets while preserving the current typed/saved value."""
        editor = combo.lineEdit()
        current_text = editor.text()
        combo.blockSignals(True)
        editor.blockSignals(True)
        try:
            combo.clear()
            if include_provider_default:
                combo.addItem("Provider Default", None)
            for amount in presets:
                combo.addItem(f"{amount:,}", amount)
            combo.setCurrentIndex(-1)
            editor.setText(current_text)
        finally:
            editor.blockSignals(False)
            combo.blockSignals(False)

    def _refresh_token_dropdown_presets(self) -> None:
        """Expose only token presets valid for the active provider profile and reasoning mode."""
        if not hasattr(self, "thinking_budget_combo"):
            return
        profile = self.provider_profile_combo.currentData()
        effort = self.reasoning_effort_combo.currentData()
        is_strata = profile == "strata"

        # Generic OpenAI-compatible rejects all non-None thinking budgets and rejects
        # Provider Default (None) max_tokens. Strata with reasoning Off ("none") rejects
        # positive thinking budgets.
        thinking_presets = TOKEN_BUDGET_PRESETS if (is_strata and effort != "none") else ()
        self._populate_token_combo(
            self.thinking_budget_combo,
            include_provider_default=True,
            presets=thinking_presets,
        )
        self._populate_token_combo(
            self.max_output_tokens_combo,
            include_provider_default=is_strata,
            presets=TOKEN_BUDGET_PRESETS,
        )
        self.max_output_tokens_input.setPlaceholderText(
            "Provider Default" if is_strata else str(LEGACY_MAX_TOKENS)
        )

    @staticmethod
    def _on_token_preset_activated(combo: QComboBox, index: int) -> None:
        """Apply a selected dropdown preset cleanly into the editable line edit."""
        if index < 0:
            return
        value = combo.itemData(index)
        editor = combo.lineEdit()
        if value is None:
            editor.setText("")
        else:
            editor.setText(f"{value:,}")

    @staticmethod
    def _parse_token_field(field: QLineEdit, label: str) -> Optional[int]:
        """Parse Provider Default, formatted preset, or custom whole-number token value."""
        raw = field.text().strip()
        if not raw or raw.casefold() == "provider default":
            return None
        if not raw.isascii() or not _FORMATTED_INT_RE.fullmatch(raw):
            raise InferenceSettingsError(
                f"{label} must be a whole number or blank for Provider Default."
            )
        return int(raw.replace(",", ""))

    def _clear_grid(self, grid: QGridLayout) -> None:
        while grid.count():
            grid.takeAt(0)
        for col in range(grid.columnCount()):
            grid.setColumnStretch(col, 0)
        for row in range(grid.rowCount()):
            grid.setRowStretch(row, 0)

    def _update_responsive_layouts(self, *, force: bool = False) -> None:
        """Reflow Overview, Code Cases, Case Packs, and Settings cards for available width."""
        if not hasattr(self, "pages"):
            return
        available_width = max(
            self.pages.width(),
            self.width() - self.sidebar_frame.width(),
        )
        if available_width >= 2100:
            mode = "ultrawide"
        elif available_width >= 1480:
            mode = "wide"
        else:
            mode = "compact"
        if not force and mode == self._layout_mode:
            return
        self._layout_mode = mode

        # 1. Overview grid: 4-across on ultrawide, 2x2 on compact/wide.
        self._clear_grid(self._overview_grid)
        overview_cards = (
            self._overview_provider_card,
            self._overview_lifecycle_card,
            self._overview_resume_card,
            self._overview_library_card,
        )
        if mode == "ultrawide":
            for col, card in enumerate(overview_cards):
                self._overview_grid.addWidget(card, 0, col)
                self._overview_grid.setColumnStretch(col, 1)
        else:
            self._overview_grid.addWidget(overview_cards[0], 0, 0)
            self._overview_grid.addWidget(overview_cards[1], 0, 1)
            self._overview_grid.addWidget(overview_cards[2], 1, 0)
            self._overview_grid.addWidget(overview_cards[3], 1, 1)
            self._overview_grid.setColumnStretch(0, 1)
            self._overview_grid.setColumnStretch(1, 1)

        # 2. Code Cases grid: stacked top + 2-col config on compact, 2x2 on wide, 3-col on ultrawide.
        self._clear_grid(self._code_cases_grid)
        if mode == "ultrawide":
            self._code_cases_grid.addWidget(self.progress_group, 0, 0)
            self._code_cases_grid.addWidget(self._code_cases_resume_card, 1, 0)
            self._code_cases_grid.addWidget(self._code_cases_settings_card, 0, 1, 2, 1)
            self._code_cases_grid.addWidget(self._code_cases_distribution_card, 0, 2, 2, 1)
            self._code_cases_grid.setColumnStretch(0, 5)
            self._code_cases_grid.setColumnStretch(1, 5)
            self._code_cases_grid.setColumnStretch(2, 2)
            self.language_list.setMaximumHeight(240)
        elif mode == "wide":
            self._code_cases_grid.addWidget(self.progress_group, 0, 0)
            self._code_cases_grid.addWidget(self._code_cases_resume_card, 0, 1)
            self._code_cases_grid.addWidget(self._code_cases_settings_card, 1, 0)
            self._code_cases_grid.addWidget(self._code_cases_distribution_card, 1, 1)
            self._code_cases_grid.setColumnStretch(0, 3)
            self._code_cases_grid.setColumnStretch(1, 2)
            self.language_list.setMaximumHeight(165)
        else:
            self._code_cases_grid.addWidget(self.progress_group, 0, 0, 1, 2)
            self._code_cases_grid.addWidget(self._code_cases_resume_card, 1, 0, 1, 2)
            self._code_cases_grid.addWidget(self._code_cases_settings_card, 2, 0)
            self._code_cases_grid.addWidget(self._code_cases_distribution_card, 2, 1)
            self._code_cases_grid.setColumnStretch(0, 3)
            self._code_cases_grid.setColumnStretch(1, 2)
            self.language_list.setMaximumHeight(140)

        # 3. Case Packs grid: side-by-side on wide/ultrawide, stacked on compact.
        self._clear_grid(self._case_packs_grid)
        if mode in ("wide", "ultrawide"):
            self._case_packs_grid.addWidget(self._case_packs_select_card, 0, 0)
            self._case_packs_grid.addWidget(self._case_packs_progress_card, 0, 1)
            self._case_packs_grid.setColumnStretch(0, 3)
            self._case_packs_grid.setColumnStretch(1, 2)
        else:
            self._case_packs_grid.addWidget(self._case_packs_select_card, 0, 0)
            self._case_packs_grid.addWidget(self._case_packs_progress_card, 1, 0)
            self._case_packs_grid.setColumnStretch(0, 1)

        # 4. Settings grid: 3-col on wide/ultrawide, stacked on compact.
        self._clear_grid(self._settings_grid)
        if mode in ("wide", "ultrawide"):
            self._settings_grid.addWidget(self._settings_conn_card, 0, 0)
            self._settings_grid.addWidget(self._settings_cred_card, 0, 1)
            self._settings_grid.addWidget(self._settings_inf_card, 0, 2)
            self._settings_grid.setColumnStretch(0, 5)
            self._settings_grid.setColumnStretch(1, 6)
            self._settings_grid.setColumnStretch(2, 5)
        else:
            self._settings_grid.addWidget(self._settings_conn_card, 0, 0)
            self._settings_grid.addWidget(self._settings_cred_card, 1, 0)
            self._settings_grid.addWidget(self._settings_inf_card, 2, 0)
            self._settings_grid.setColumnStretch(0, 1)

    def _clear_settings_feedback(self):
        if hasattr(self, "settings_feedback_label"):
            self.settings_feedback_label.setText("")

    def _on_credential_inputs_changed(self):
        self._mark_connection_untested()
        self._update_credential_status_ui()

    def _mark_connection_untested(self):
        """Invalidate prior or in-flight connection evidence when target or credentials change."""
        self._connection_revision += 1
        self._connection_state = "untested"
        self._clear_settings_feedback()
        if hasattr(self, "connection_status"):
            _set_badge(self.connection_status, "Not tested", "neutral")
        if self._tester is not None:
            self._tester.stop()
        self._sync_overview_and_headers()

    def _update_generated_empty_state(self, *_args):
        """Keep Generated empty-state banner and case count badge accurate."""
        if not hasattr(self, "cases_table"):
            return
        row_count = self.cases_table.rowCount()
        if hasattr(self, "generated_empty_card"):
            self.generated_empty_card.setVisible(row_count == 0)
        if hasattr(self, "generated_count_badge"):
            suffix = "case" if row_count == 1 else "cases"
            _set_badge(
                self.generated_count_badge,
                f"{row_count} {suffix}",
                "active" if row_count > 0 else "neutral",
            )
        self._sync_overview_and_headers()

    def _lifecycle_badge_spec(self) -> tuple[str, str]:
        mapping = {
            "idle": ("Idle", "neutral"),
            "generating": ("Generating", "active"),
            "resuming": ("Generating", "active"),
            "retrying": ("Retrying", "warning"),
            "stopping": ("Stopping", "warning"),
            "stopped": ("Stopped", "warning"),
            "failed": ("Failed", "error"),
            "completed": ("Completed", "success"),
        }
        return mapping.get(self._generation_state, ("Idle", "neutral"))

    def _sync_lifecycle_views(self):
        """Synchronize Code Cases, Sidebar, and Overview with authoritative lifecycle state."""
        if not hasattr(self, "lifecycle_badge"):
            return
        label, tone = self._lifecycle_badge_spec()
        committed = max(0, self._progress_committed)
        total = max(0, self._progress_total)
        remaining = max(0, total - committed)

        _set_badge(self.lifecycle_badge, label, tone)
        _set_badge(self.sidebar_lifecycle_badge, label, tone)
        _set_badge(self.overview_lifecycle_badge, label, tone)

        bar_tone = tone if tone in ("success", "warning", "error") else "active"
        _set_progress_tone(self.progress_bar, bar_tone)
        _set_progress_tone(self.overview_progress_bar, bar_tone)

        self.committed_metric_label.setText(f"Committed: {committed}")
        if self._has_run_progress and total > 0:
            self.requested_metric_label.setText(f"Requested: {total}")
            self.remaining_metric_label.setText(f"Remaining: {remaining}")
            progress_summary = f"{committed} / {total} committed · {remaining} remaining"
            self.progress_bar.setFormat("%v / %m committed")
            self.overview_progress_bar.setFormat("%v / %m committed")
            self.overview_progress_bar.setMaximum(total)
            self.overview_progress_bar.setValue(min(committed, total))
        else:
            self.requested_metric_label.setText("Requested: —")
            self.remaining_metric_label.setText("Remaining: —")
            progress_summary = "No active batch" if self._generation_state == "idle" else f"{committed} committed"
            self.progress_bar.setFormat("No active batch")
            self.overview_progress_bar.setFormat("No active batch")
            self.overview_progress_bar.setMaximum(1)
            self.overview_progress_bar.setValue(0)

        self.sidebar_progress_label.setText(progress_summary)
        self.overview_progress_label.setText(progress_summary)
        status_text = redact_secret(
            self.status_label.text(), *self._active_secrets_for_redaction()
        )
        self.overview_status_detail_label.setText(status_text)

        stop_available = self.cancel_btn.isEnabled() and not self._closing
        self.sidebar_stop_btn.setEnabled(stop_available)
        self.sidebar_stop_btn.setVisible(stop_available)
        self._update_branding_logo_pixmap()

    def _safe_credential_summary(self) -> str:
        """Return a short non-secret credential summary for Overview (never exposes keys)."""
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
        if resolved.source == "session":
            return "Credential: Unsaved session key"
        if resolved.source == "remembered":
            vault = self._credential_store_backend or "OS credential store"
            return f"Credential: Saved in {vault}"
        if resolved.source == "env":
            return f"Credential: Env var {resolved.env_var}"
        if self._credential_store_state == "locked":
            return "Credential: OS vault locked"
        if self._credential_store_state == "error":
            return "Credential: OS vault error"
        if self._credential_store_state == "invalid_endpoint":
            return "Credential: Invalid endpoint URL"
        if self._credential_store_state == "unavailable":
            return "Credential: Unauthenticated (vault unavailable)"
        return "Credential: Unauthenticated"

    def _sync_overview_and_headers(self):
        """Refresh Overview cards and page headers from existing authoritative state."""
        if not hasattr(self, "overview_model_label"):
            return

        model_name = self.model_input.text().strip() or "(no model configured)"
        display_model = (
            f"{model_name[:37]}…" if len(model_name) > 40 else model_name
        )
        profile_label = self.provider_profile_combo.currentText()
        conn_specs = {
            "untested": ("Not tested", "neutral"),
            "testing": ("Testing…", "active"),
            "connected": ("Connected", "success"),
            "failed": ("Failed", "error"),
        }
        conn_text, conn_tone = conn_specs.get(self._connection_state, ("Not tested", "neutral"))
        _set_badge(self.overview_connection_badge, conn_text, conn_tone)
        _set_badge(
            self.code_cases_provider_badge,
            f"Model: {display_model} · {conn_text}",
            conn_tone,
        )

        self.overview_model_label.setText(model_name)
        self.overview_provider_detail_label.setText(
            f"Profile: {profile_label}\n{self._safe_credential_summary()}"
        )

        # Recoverable batches summary
        if self._resume_scan is not None or self._resume_timer.isActive():
            self.overview_resume_headline.setText("Checking batches…")
            self.overview_resume_detail.setText("Inspecting saved generation state.")
        elif self._resume_error:
            self.overview_resume_headline.setText("Batch check needs attention")
            self.overview_resume_detail.setText(
                redact_secret(self._resume_error, *self._active_secrets_for_redaction())
            )
        elif not self._resume_runs:
            self.overview_resume_headline.setText("No incomplete batches")
            self.overview_resume_detail.setText(
                "Interrupted or failed runs will appear in Code Cases for safe resumption."
            )
        else:
            compatible_runs = [
                r for r in self._resume_runs.values() if not r.get("incompatibility")
            ]
            total_runs = len(self._resume_runs)
            if compatible_runs:
                self.overview_resume_headline.setText(
                    f"{len(compatible_runs)} compatible batch"
                    + ("" if len(compatible_runs) == 1 else "es")
                )
                top = compatible_runs[0]
                remaining = max(0, top["total"] - top["completed"])
                detail = (
                    f'Run {top["run_id"][:8]} · {top["completed"]}/{top["total"]} committed '
                    f'({remaining} remaining · {top["status"].title()})'
                )
                if total_runs > len(compatible_runs):
                    detail += f"\n{total_runs - len(compatible_runs)} other batch(es) require matching settings."
                self.overview_resume_detail.setText(
                    redact_secret(detail, *self._active_secrets_for_redaction())
                )
            else:
                self.overview_resume_headline.setText(
                    f"{total_runs} batch" + ("" if total_runs == 1 else "es") + " (settings differ)"
                )
                self.overview_resume_detail.setText(
                    "Open Code Cases to inspect why saved batches differ from current settings."
                )

        # Generated library & pack summary
        case_count = self.cases_table.rowCount() if hasattr(self, "cases_table") else len(self._generated_cases)
        case_word = "case" if case_count == 1 else "cases"
        self.overview_cases_headline.setText(f"{case_count} generated {case_word}")
        output_text = self.output_dir_input.text().strip() or str(default_output_dir())
        pack_summary = (
            f"Frozen pack ready ({len(self._frozen_evaluation_pack.cases)} cases)"
            if self._frozen_evaluation_pack is not None
            else "No frozen evaluation pack"
        )
        self.overview_library_detail.setText(f"Output: {output_text}\n{pack_summary}")
        if hasattr(self, "generated_output_location_label"):
            self.generated_output_location_label.setText(f"Output folder: {output_text}")
        if hasattr(self, "pack_target_hint_label"):
            self.pack_target_hint_label.setText(
                f"Target model: {model_name} · Max retries: {self.retries_spin.value()} · Export folder: {output_text}"
            )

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
        _set_progress_tone(self.pack_progress_bar, "active")
        self.pack_status_label.setText("Starting pack generation...")
        self._sync_overview_and_headers()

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
        _set_progress_tone(self.pack_progress_bar, "success")
        self.pack_status_label.setText(
            f"Pack generated and frozen: {len(pack.cases)} cases"
        )
        self.statusBar().showMessage("Evaluation pack generated and frozen")
        self._sync_overview_and_headers()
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
        _set_progress_tone(self.pack_progress_bar, "error")
        self.pack_status_label.setText(f"Generation error: {error}")
        self.statusBar().showMessage(f"Pack generation error: {error}")
        self._sync_overview_and_headers()
        if not self._closing:
            QMessageBox.critical(self, "Pack Generation Error", error)

    def _on_pack_generation_cancelled(self):
        if self.sender() is not None and self.sender() is not self._pack_worker:
            return
        self._frozen_evaluation_pack = None
        self.preview_pack_button.setEnabled(False)
        self.export_pack_button.setEnabled(False)
        _set_progress_tone(self.pack_progress_bar, "warning")
        self.pack_status_label.setText("Pack generation cancelled")
        self.statusBar().showMessage("Evaluation pack generation cancelled")
        self._sync_overview_and_headers()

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
        self._mark_connection_untested()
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

        previous_secret = self._stored_credential_value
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

        if self._stored_credential_value != previous_secret and self._connection_state != "untested":
            self._mark_connection_untested()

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
        self._sync_overview_and_headers()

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
                feedback = "Provider configuration saved (remembered API key unchanged)."
            else:
                feedback = "Provider configuration saved. Enter an API key to remember one for this endpoint."
        elif saved_key:
            feedback = "Provider configuration and API key saved securely."
        else:
            self._update_credential_status_ui()
            feedback = "Provider configuration saved."
        self.statusBar().showMessage(feedback)
        if hasattr(self, "settings_feedback_label"):
            self.settings_feedback_label.setText(feedback)
        self._sync_overview_and_headers()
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
        self._mark_connection_untested()
        self._update_credential_status_ui()
        feedback = (
            "Saved API key forgotten."
            if removed
            else "No saved API key was stored for this endpoint."
        )
        self.statusBar().showMessage(feedback)
        if hasattr(self, "settings_feedback_label"):
            self.settings_feedback_label.setText(feedback)
        return True
    
    def _get_client_config(
        self,
        *,
        include_inference_settings: bool = True,
        retry_locked: bool = False,
        include_credentials: bool = True,
    ) -> ClientConfig:
        """Get current client configuration with endpoint-scoped credential resolution."""
        inference_settings = {}
        if include_inference_settings:
            inference_settings = dict(
                provider_profile=self.provider_profile_combo.currentData(),
                reasoning_effort=self.reasoning_effort_combo.currentData(),
                reasoning_budget_tokens=self._parse_token_field(
                    self.thinking_budget_input, "Thinking budget"
                ),
                max_tokens=self._parse_token_field(
                    self.max_output_tokens_input, "Maximum output tokens"
                ),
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
        self._connection_state = "testing"
        self._tester_revision = self._connection_revision
        _set_badge(self.connection_status, "Testing…", "active")
        self._sync_overview_and_headers()
        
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
        if self._tester is not None and self._tester_revision != self._connection_revision:
            return
        self._connection_state = "connected"
        _set_badge(self.connection_status, "✓ Connected", "success")
        self._sync_overview_and_headers()
        if not self._closing:
            QMessageBox.information(self, "Connection Test", message)
    
    def _on_connection_failure(self, message):
        if self.sender() is not None and self.sender() is not self._tester:
            return
        if self._tester is not None and self._tester_revision != self._connection_revision:
            return
        self._connection_state = "failed"
        _set_badge(self.connection_status, "✗ Failed", "error")
        self._sync_overview_and_headers()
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
            self._sync_lifecycle_views()
            return
        
        for case in existing:
            self._add_case_to_table(case)
            self._generated_cases.append(case)
        self._update_generated_empty_state()
    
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
        self._sync_overview_and_headers()

    def _refresh_resume_runs(self):
        if self._worker is not None or self._resume_scan is not None or self._closing:
            return
        self._resume_timer.stop()
        self.resume_btn.setEnabled(False)
        self._resume_error = ""
        try:
            options = self._generation_options(include_credentials=False)
        except ValueError as error:
            self._resume_runs.clear()
            self.resume_combo.clear()
            error_msg = (
                str(error)
                if isinstance(error, InferenceSettingsError)
                else "Correct the generation settings to check compatibility."
            )
            self._resume_error = error_msg
            self.resume_status.setText(error_msg)
            self._sync_overview_and_headers()
            return
        self.resume_status.setText("Checking saved batches…")
        scan = ResumeDiscovery(options)
        self._resume_scan = scan
        self._scan_revision = self._resume_revision
        self.generate_btn.setEnabled(False)
        self.refresh_resume_btn.setEnabled(False)
        self._sync_overview_and_headers()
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
        self._resume_error = redact_secret(scan.error, *secrets) if scan.error else ""
        self._update_resume_control()
        if scan.error:
            self.resume_status.setText(self._resume_error)
        self._sync_overview_and_headers()

    def _update_resume_control(self):
        run = self._resume_runs.get(self.resume_combo.currentData())
        ready = self._worker is None and self._resume_scan is None and not self._closing
        ready = ready and not self._resume_timer.isActive() and not self._state_unreadable
        self.resume_btn.setEnabled(bool(ready and run and not run["incompatibility"]))
        if not run:
            self.resume_status.setText("Select a saved batch." if self._resume_runs else
                                       "No incomplete batches found.")
            self._sync_overview_and_headers()
            return
        remaining = max(0, run["total"] - run["completed"])
        details = [
            f'Run {run["run_id"]} · {run["status"].title()}'
            + (" (interrupted)" if run["interrupted"] else ""),
            f'Progress: {run["completed"]} committed / {run["total"]} requested ({remaining} remaining)',
        ]
        if run["created_at"]:
            details.append(f'Created: {run["created_at"]}')
        if run["model"]:
            details.append(f'Model: {run["model"]}')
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
        self._sync_overview_and_headers()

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
        initial_committed = run["completed"] if run else 0
        self._progress_committed = initial_committed
        self._progress_total = count
        self._has_run_progress = True
        self.progress_bar.setMaximum(count)
        self.progress_bar.setValue(initial_committed)
        self._generation_state = "resuming" if run else "generating"
        self.status_label.setText("Resuming saved batch…" if run else "Starting new batch…")
        self._sync_lifecycle_views()
        
        self._worker.start()
    
    def _on_generation_progress(self, current: int, total: int, status: str):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._progress_committed = current
        self._progress_total = total
        self._has_run_progress = True
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        if self._generation_state != "stopping":
            if status.startswith("Retrying"):
                self._generation_state = "retrying"
            elif self._generation_state == "retrying":
                self._generation_state = "generating"
            self.status_label.setText(status)
            self.statusBar().showMessage(status)
        self._sync_lifecycle_views()
    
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
        committed = max(0, self.progress_bar.value())
        self._progress_committed = committed
        if self.progress_bar.maximum() > 0:
            self._progress_total = self.progress_bar.maximum()
            self._has_run_progress = True
        message = f"Batch complete: {committed} committed"
        self.status_label.setText(message)
        self.statusBar().showMessage(message)
        self._sync_lifecycle_views()
        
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
        self._sync_lifecycle_views()
        
        if not self._closing:
            QMessageBox.critical(self, "Generation Error", error)

    def _on_generation_stopped(self):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self._generation_state = "stopping"
        self.cancel_btn.setEnabled(False)
        self._sync_lifecycle_views()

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
        self.generate_btn.setEnabled(not self._closing and not self._state_unreadable)
        self.cancel_btn.setEnabled(False)
        self._sync_lifecycle_views()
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
            self._sync_lifecycle_views()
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
        self.cancel_btn.setEnabled(False)
        self.generate_pack_button.setEnabled(False)
        self.test_connection_btn.setEnabled(False)
        self.save_provider_settings_btn.setEnabled(False)
        self.forget_api_key_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.refresh_resume_btn.setEnabled(False)
        if hasattr(self, "sidebar_stop_btn"):
            self.sidebar_stop_btn.setEnabled(False)
            self.sidebar_stop_btn.setVisible(False)
        if self._worker in active_workers and self._generation_state != "stopping":
            self._generation_state = "stopping"
            self.status_label.setText("Stopping local generation...")
        self._sync_lifecycle_views()
        for worker in active_workers:
            stop = getattr(worker, "stop", None)
            if callable(stop):
                stop()
        event.ignore()

    def showEvent(self, event):
        super().showEvent(event)
        self._update_responsive_layouts()
        self._update_branding_logo_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_responsive_layouts()
        self._update_branding_logo_pixmap()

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
    
    # Apply cohesive dark Fusion palette and stylesheet application-wide
    apply_theme(app)
    
    window = CaseForgeWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
