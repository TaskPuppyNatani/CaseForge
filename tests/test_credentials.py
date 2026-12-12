"""Security, backend-contract, settings-hygiene, and GUI tests for CF-G1D."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from keyring.errors import InitError, KeyringLocked, PasswordDeleteError, PasswordSetError
from PySide6.QtWidgets import QLineEdit

from benchmark_case_generator import gui
from benchmark_case_generator.case_packs import (
    EvaluationPackGenerator,
    PromptStyle,
    build_contested_claims_pack,
    export_evaluation_pack,
)
from benchmark_case_generator.client import ClientConfig, LEGACY_MAX_TOKENS, ModelClient
from benchmark_case_generator.credentials import (
    CREDENTIAL_SERVICE,
    CredentialScopeError,
    CredentialStoreError,
    CredentialStoreLockedError,
    CredentialStoreUnavailableError,
    ResolvedCredential,
    SecureCredentialStore,
    build_persisted_settings,
    credential_account_for_endpoint,
    inspect_keyring_backend,
    normalize_endpoint_identity,
    redact_secret,
    resolve_credential,
    sanitize_loaded_settings,
)
from benchmark_case_generator.diversity import DiversityTracker
from benchmark_case_generator.generation import CaseGenerator
from benchmark_case_generator.models import Difficulty, ExpectedConclusion
from benchmark_case_generator.storage import GeneratorState, OutputManager


class ControlledVaultBackend:
    """Deterministic in-memory credential vault fixture with lock/error controls."""

    def __init__(self):
        self.entries: dict[tuple[str, str], str] = {}
        self.locked = False
        self.unavailable = False
        self.fail_with_secret_echo = False

    def get_password(self, service: str, username: str):
        if self.unavailable:
            raise InitError("D-Bus secret service daemon not available")
        if self.locked:
            raise KeyringLocked("Failed to unlock the collection!")
        return self.entries.get((service, username))

    def set_password(self, service: str, username: str, password: str):
        if self.unavailable:
            raise InitError("D-Bus secret service daemon not available")
        if self.locked:
            raise PasswordSetError("Cancelled by user")
        if self.fail_with_secret_echo:
            raise RuntimeError(f"Vault write failed for secret {password}")
        self.entries[(service, username)] = password

    def delete_password(self, service: str, username: str):
        if self.unavailable:
            raise InitError("D-Bus secret service daemon not available")
        if self.locked:
            raise PasswordDeleteError("Cancelled by user")
        if (service, username) not in self.entries:
            raise PasswordDeleteError("No such password!")
        del self.entries[(service, username)]


def _make_fake_backend_class(module_name: str, class_name: str):
    """Create a synthetic backend class with exact module and qualname."""
    cls = type(class_name, (), {})
    cls.__module__ = module_name
    cls.__qualname__ = class_name
    return cls


def _make_gui_env(monkeypatch, tmp_path, store_factory):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(gui, "settings_file", lambda: settings_path)
    monkeypatch.setattr(gui, "default_output_dir", lambda: tmp_path / "generated_tests")
    monkeypatch.setattr(gui, "default_state_file", lambda: tmp_path / "generator_state.json")

    def resolve_local(value):
        path = Path(value)
        return path if path.is_absolute() else tmp_path / path

    monkeypatch.setattr(gui, "resolve_user_path", resolve_local)
    monkeypatch.setattr(gui, "create_credential_store", store_factory)
    return settings_path


class TestEndpointNormalizationAndIsolation:
    def test_normalizes_harmless_equivalences(self):
        assert normalize_endpoint_identity("HTTPS://API.Example.COM:443/v1/") == (
            "https://api.example.com/v1"
        )
        assert normalize_endpoint_identity("  http://LOCALHOST:80/v1///  ") == (
            "http://localhost/v1"
        )
        assert normalize_endpoint_identity("http://[::1]:8080/v1/") == (
            "http://[::1]:8080/v1"
        )
        assert normalize_endpoint_identity("https://api.example.com/") == (
            "https://api.example.com"
        )

    def test_preserves_distinct_authentication_boundaries(self):
        endpoints = [
            "https://api.example.com/v1",
            "http://api.example.com/v1",  # scheme downgrade
            "https://api.example.com:8443/v1",  # non-default port
            "https://other.example.com/v1",  # different host
            "https://api.example.com/tenant-a/v1",  # tenant path A
            "https://api.example.com/tenant-b/v1",  # tenant path B
            "https://api.example.com/V1",  # case-sensitive path
            "http://localhost:1234/v1",
            "http://127.0.0.1:1234/v1",
            "http://[::1]:1234/v1",
        ]
        accounts = [credential_account_for_endpoint(url)[1] for url in endpoints]
        assert len(set(accounts)) == len(endpoints)
        # Keep account IDs compact for Windows Credential Manager UserName limit (513).
        assert all(account.startswith("provider-v1:") and len(account) < 128 for account in accounts)

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "ftp://api.example.com/v1",
            "api.example.com/v1",
            "https://user:super-secret@api.example.com/v1",
            "https://user@api.example.com/v1",
            "https://api.example.com/v1?api_key=super-secret",
            "https://api.example.com/v1?",
            "https://api.example.com/v1#super-secret",
            "https://api.example.com/v1#",
            "https://api.example.com:0/v1",
            "https://api.example.com:99999/v1",
            "https://api.example.com/v1/../admin",
            "https://api.example.com/v1\nX-Injected: true",
        ],
    )
    def test_rejects_ambiguous_or_unsafe_endpoints_without_echoing_secrets(self, bad_url):
        with pytest.raises(CredentialScopeError) as exc_info:
            normalize_endpoint_identity(bad_url)
        assert "super-secret" not in str(exc_info.value)


class TestKeyringBackendContract:
    @pytest.mark.parametrize(
        "module_name,class_name,platform,expected_label",
        [
            ("keyring.backends.SecretService", "Keyring", "linux", "Linux Secret Service"),
            ("keyring.backends.libsecret", "Keyring", "linux", "Linux Secret Service (libsecret)"),
            ("keyring.backends.kwallet", "DBusKeyring", "linux", "KDE KWallet"),
            ("keyring.backends.kwallet", "DBusKeyringKWallet4", "linux", "KDE KWallet"),
            ("keyring.backends.Windows", "WinVaultKeyring", "win32", "Windows Credential Manager"),
            ("keyring.backends.macOS", "Keyring", "darwin", "macOS Keychain"),
        ],
    )
    def test_accepts_allowlisted_native_backends_for_matching_platform(
        self, module_name, class_name, platform, expected_label
    ):
        backend = _make_fake_backend_class(module_name, class_name)()
        fake_keyring = SimpleNamespace(get_keyring=lambda: backend)

        resolved, info = inspect_keyring_backend(fake_keyring, platform=platform)

        assert resolved is backend
        assert info.available is True
        assert info.backend_name == expected_label

    @pytest.mark.parametrize(
        "module_name,class_name,platform",
        [
            ("keyring.backends.fail", "Keyring", "linux"),
            ("keyring.backends.null", "Keyring", "linux"),
            ("keyrings.alt.file", "PlaintextKeyring", "linux"),
            ("keyrings.alt.file", "EncryptedKeyring", "linux"),
            ("keyrings.alt.file", "PlaintextKeyring", "win32"),
            ("custom.insecure", "Keyring", "linux"),
            ("keyring.backends.Windows", "WinVaultKeyring", "linux"),
            ("keyring.backends.SecretService", "Keyring", "win32"),
        ],
    )
    def test_rejects_insecure_fail_null_and_mismatched_backends(
        self, module_name, class_name, platform
    ):
        backend = _make_fake_backend_class(module_name, class_name)()
        fake_keyring = SimpleNamespace(get_keyring=lambda: backend)

        resolved, info = inspect_keyring_backend(fake_keyring, platform=platform)

        assert resolved is None
        assert info.available is False
        assert "session-only" in info.reason.lower()

    def test_unwraps_chainer_and_never_uses_insecure_chained_backends(self):
        plaintext_cls = _make_fake_backend_class("keyrings.alt.file", "PlaintextKeyring")
        secret_service_cls = _make_fake_backend_class("keyring.backends.SecretService", "Keyring")
        chainer_cls = _make_fake_backend_class("keyring.backends.chainer", "ChainerBackend")

        # Chainer containing an insecure backend before a native backend still selects
        # ONLY the native backend directly, never the chainer or plaintext backend.
        native_backend = secret_service_cls()
        chainer = chainer_cls()
        chainer.backends = [plaintext_cls(), native_backend]
        fake_keyring = SimpleNamespace(get_keyring=lambda: chainer)

        resolved, info = inspect_keyring_backend(fake_keyring, platform="linux")
        assert resolved is native_backend
        assert info.available is True
        assert info.backend_name == "Linux Secret Service"

        # Chainer with only insecure backends is rejected completely.
        insecure_chainer = chainer_cls()
        insecure_chainer.backends = [plaintext_cls()]
        resolved2, info2 = inspect_keyring_backend(
            SimpleNamespace(get_keyring=lambda: insecure_chainer), platform="linux"
        )
        assert resolved2 is None
        assert info2.available is False
        assert "not an os-backed secure vault" in info2.reason.lower()

    def test_unavailable_backend_refuses_plaintext_fallback(self):
        plaintext = _make_fake_backend_class("keyrings.alt.file", "PlaintextKeyring")()
        store = SecureCredentialStore(
            keyring_module=SimpleNamespace(get_keyring=lambda: plaintext),
            platform="linux",
        )
        with pytest.raises(CredentialStoreUnavailableError):
            store.set_api_key("https://api.example.com/v1", "sk-synth-no-fallback")
        with pytest.raises(CredentialStoreUnavailableError):
            store.get_api_key("https://api.example.com/v1")
        with pytest.raises(CredentialStoreUnavailableError):
            store.delete_api_key("https://api.example.com/v1")

    def test_locked_and_failing_backend_errors_redact_secrets(self):
        backend = ControlledVaultBackend()
        store = SecureCredentialStore(backend=backend, backend_name="Test Vault")
        synthetic_secret = "sk-synth-never-leak-999"

        backend.locked = True
        with pytest.raises(CredentialStoreLockedError) as lock_set:
            store.set_api_key("https://api.example.com/v1", synthetic_secret)
        assert synthetic_secret not in str(lock_set.value)
        assert "locked" in str(lock_set.value).lower()

        with pytest.raises(CredentialStoreLockedError):
            store.get_api_key("https://api.example.com/v1")

        # KWallet cancellation during delete must raise locked error, not silent False.
        with pytest.raises(CredentialStoreLockedError):
            store.delete_api_key("https://api.example.com/v1")

        backend.locked = False
        backend.fail_with_secret_echo = True
        with pytest.raises(CredentialStoreError) as generic_err:
            store.set_api_key("https://api.example.com/v1", synthetic_secret)
        assert synthetic_secret not in str(generic_err.value)

        # Deleting a non-existent entry returns False idempotently.
        backend.fail_with_secret_echo = False
        assert store.delete_api_key("https://api.example.com/v1") is False

    def test_rejects_empty_and_control_character_api_keys(self):
        store = SecureCredentialStore(backend=ControlledVaultBackend())
        with pytest.raises(ValueError):
            store.set_api_key("https://api.example.com/v1", "   ")
        with pytest.raises(ValueError):
            store.set_api_key("https://api.example.com/v1", "sk-good\r\nX-Evil: 1")

    def test_delete_distinguishes_missing_entry_from_real_delete_failure_and_winvault_missing(self):
        class CustomDeleteBackend:
            def __init__(self, exc):
                self.exc = exc

            def delete_password(self, service: str, username: str):
                raise self.exc

        # WinVaultKeyring raises PasswordDeleteError(service) when entry is absent.
        win_missing_store = SecureCredentialStore(
            backend=CustomDeleteBackend(PasswordDeleteError(CREDENTIAL_SERVICE))
        )
        assert win_missing_store.delete_api_key("https://api.example.com/v1") is False

        # SecretService / KWallet missing-entry messages return False idempotently.
        for msg in ("No such password!", "Password not found"):
            store = SecureCredentialStore(backend=CustomDeleteBackend(PasswordDeleteError(msg)))
            assert store.delete_api_key("https://api.example.com/v1") is False

        # macOS / OS user-cancel delete errors raise CredentialStoreLockedError.
        cancel_store = SecureCredentialStore(
            backend=CustomDeleteBackend(
                PasswordDeleteError("Can't delete password in keychain: (-128, 'User canceled the operation.')")
            )
        )
        with pytest.raises(CredentialStoreLockedError):
            cancel_store.delete_api_key("https://api.example.com/v1")

        # Non-missing deletion errors (access denied / I/O failure) must NOT silently succeed!
        denied_store = SecureCredentialStore(
            backend=CustomDeleteBackend(PasswordDeleteError("Access denied by OS vault"))
        )
        with pytest.raises(CredentialStoreError):
            denied_store.delete_api_key("https://api.example.com/v1")


class TestPrecedenceRedactionAndSettingsHygiene:
    def test_credential_precedence_session_over_remembered_over_env_over_none(self):
        env = {"PROVIDER_KEY": "sk-env-3"}

        r1 = resolve_credential(
            session_api_key="sk-session-1",
            remembered_api_key="sk-remembered-2",
            api_key_env="PROVIDER_KEY",
            canonical_endpoint="https://api.example.com/v1",
            environ=env,
        )
        assert r1.api_key == "sk-session-1"
        assert r1.source == "session"
        assert "sk-session-1" not in repr(r1)

        r2 = resolve_credential(
            session_api_key="",
            remembered_api_key="sk-remembered-2",
            api_key_env="PROVIDER_KEY",
            canonical_endpoint="https://api.example.com/v1",
            environ=env,
        )
        assert r2.api_key == "sk-remembered-2"
        assert r2.source == "remembered"

        r3 = resolve_credential(
            session_api_key="",
            remembered_api_key=None,
            api_key_env="PROVIDER_KEY",
            canonical_endpoint="https://api.example.com/v1",
            environ=env,
        )
        assert r3.api_key == "sk-env-3"
        assert r3.source == "env"
        assert r3.env_var == "PROVIDER_KEY"

        r4 = resolve_credential(
            session_api_key="",
            remembered_api_key=None,
            api_key_env="UNSET_VAR",
            canonical_endpoint="https://api.example.com/v1",
            environ=env,
        )
        assert r4.api_key is None
        assert r4.source == "none"

    def test_client_config_repr_and_redact_secret_hide_credentials(self):
        secret = "sk-synth-repr-check-42"
        config = ClientConfig(base_url="https://api.example.com/v1", api_key=secret)
        assert secret not in repr(config)
        assert secret not in str(config)

        msg = f"Failed Authorization: Bearer {secret} and raw={secret}"
        redacted = redact_secret(msg, secret)
        assert secret not in redacted
        assert "Bearer [redacted]" in redacted
        assert "[redacted]" in redacted

        # Control characters in session or env API keys are rejected without echoing the key.
        from benchmark_case_generator.client import InferenceSettingsError

        with pytest.raises(InferenceSettingsError) as exc_info:
            ClientConfig(base_url="https://api.example.com/v1", api_key="sk-bad \nsecret-tail")
        assert "secret-tail" not in str(exc_info.value)

    def test_sanitize_handles_schemeless_url_secrets_and_corrupt_types(self):
        defaults = gui.CaseForgeWindow._default_settings()
        bad_raw = {
            "base_url": "user:legacy-secret@api.example.com/v1",
            "model": "kept-model",
            "count": None,
            "max_retries": "5",
            "languages": None,
            "difficulties": "easy",
            "conclusion_bug": None,
            "max_tokens": True,
        }
        sanitized, scrubbed = sanitize_loaded_settings(bad_raw, defaults)
        assert scrubbed is True
        assert sanitized["base_url"] == defaults["base_url"]
        assert "legacy-secret" not in json.dumps(sanitized)
        assert sanitized["model"] == "kept-model"
        assert sanitized["count"] == defaults["count"]
        assert sanitized["max_retries"] == defaults["max_retries"]
        assert sanitized["languages"] == defaults["languages"]
        assert sanitized["difficulties"] == defaults["difficulties"]
        assert sanitized["conclusion_bug"] == defaults["conclusion_bug"]
        assert sanitized["max_tokens"] == defaults["max_tokens"]

        malformed_url_raw = {"base_url": "https://u:bad-ipv6-secret@[invalid:ipv6/v1"}
        sanitized2, scrubbed2 = sanitize_loaded_settings(malformed_url_raw, defaults)
        assert scrubbed2 is True
        assert sanitized2["base_url"] == defaults["base_url"]

        with pytest.raises(CredentialScopeError):
            normalize_endpoint_identity("https://api.example.com\\evil/v1")

    def test_sanitize_loaded_settings_scrubs_legacy_credentials_preserving_other_config(self):
        defaults = {
            "base_url": "http://localhost:1234/v1",
            "model": "qwen",
            "api_key_env": "",
            "provider_profile": "openai-compatible",
            "reasoning_effort": None,
            "reasoning_budget_tokens": None,
            "max_tokens": LEGACY_MAX_TOKENS,
            "output_dir": "./generated_tests",
            "state_file": "./generator_state.json",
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
        legacy_raw = {
            "base_url": "https://user:legacy-pass@strata.example:8443/v1?api_key=leak",
            "model": "qwen-custom",
            "api_key": "sk-legacy-plaintext-1",
            "auth_token": "sk-legacy-plaintext-2",
            "custom_headers": {"Authorization": "Bearer sk-legacy-plaintext-3"},
            "unknown_extra": "should-not-serialize",
            "count": 25,
            "max_tokens": 2048,
            "api_key_env": "STRATA_API_KEY",
            "languages": ["Python", "Go"],
        }

        loaded, scrubbed = sanitize_loaded_settings(legacy_raw, defaults)
        assert scrubbed is True
        assert loaded["base_url"] == "https://strata.example:8443/v1"
        assert loaded["model"] == "qwen-custom"
        assert loaded["count"] == 25
        assert loaded["max_tokens"] == 2048
        assert loaded["api_key_env"] == "STRATA_API_KEY"
        assert loaded["languages"] == ["Python", "Go"]
        assert "api_key" not in loaded
        assert "auth_token" not in loaded
        assert "custom_headers" not in loaded
        assert "unknown_extra" not in loaded

        # Even if a caller mutates settings with a secret key before saving,
        # build_persisted_settings strips it strictly via the allowlist.
        mutated = dict(loaded, api_key="sk-injected", bearer_secret="sk-injected-2")
        persisted = build_persisted_settings(mutated)
        serialized = json.dumps(persisted)
        assert "sk-injected" not in serialized
        assert "legacy-pass" not in serialized
        assert "api_key" not in persisted
        assert persisted["api_key_env"] == "STRATA_API_KEY"
        assert persisted["max_tokens"] == 2048


class TestGUICredentialPersistenceAndSecurity:
    def test_remember_restart_replace_forget_and_show_hide_workflow(
        self, qapp, monkeypatch, tmp_path
    ):
        backend = ControlledVaultBackend()
        settings_path = _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: None)

        secret_v1 = "sk-synth-remember-v1"
        secret_v2 = "sk-synth-remember-v2"

        win1 = gui.CaseForgeWindow()
        try:
            # Default masked entry and Show/Hide toggle.
            assert win1.api_key_input.echoMode() == QLineEdit.Password
            assert win1.toggle_api_key_btn.text() == "Show"
            win1.toggle_api_key_btn.setChecked(True)
            assert win1.api_key_input.echoMode() == QLineEdit.Normal
            assert win1.toggle_api_key_btn.text() == "Hide"
            win1.toggle_api_key_btn.setChecked(False)
            assert win1.api_key_input.echoMode() == QLineEdit.Password

            # 1-3: Enter endpoint, model, Strata settings, API key; enable Remember; Save.
            win1.base_url_input.setText("https://strata.test/v1")
            win1.model_input.setText("qwen-32b")
            win1.provider_profile_combo.setCurrentIndex(
                win1.provider_profile_combo.findData("strata")
            )
            win1.reasoning_effort_combo.setCurrentIndex(
                win1.reasoning_effort_combo.findData("medium")
            )
            win1.thinking_budget_input.setText("512")
            win1.max_output_tokens_input.setText("4096")
            win1.api_key_input.setText(secret_v1)
            win1.remember_api_key_cb.setChecked(True)
            assert "save configuration to remember" in win1.credential_status_label.text().lower()

            assert win1._save_provider_settings() is True
            assert win1.api_key_input.text() == ""
            assert win1.api_key_input.echoMode() == QLineEdit.Password
            assert win1.forget_api_key_btn.isEnabled() is True
            assert "saved in test os vault" in win1.credential_status_label.text().lower()

            # settings.json has non-secret settings and ZERO trace of secret_v1.
            raw_settings = settings_path.read_text(encoding="utf-8")
            assert secret_v1 not in raw_settings
            saved_json = json.loads(raw_settings)
            assert saved_json["base_url"] == "https://strata.test/v1"
            assert saved_json["model"] == "qwen-32b"
            assert saved_json["provider_profile"] == "strata"
            assert saved_json["reasoning_effort"] == "medium"
            assert saved_json["reasoning_budget_tokens"] == 512
            assert saved_json["max_tokens"] == 4096
            assert "api_key" not in saved_json
        finally:
            win1.close()
            win1.deleteLater()
            qapp.processEvents()

        # 4-6: Reopen CaseForge -> saved key securely retrieved and available.
        win2 = gui.CaseForgeWindow()
        try:
            assert win2.base_url_input.text() == "https://strata.test/v1"
            assert win2.model_input.text() == "qwen-32b"
            assert win2.reasoning_effort_combo.currentData() == "medium"
            assert win2.thinking_budget_input.text() == "512"
            assert win2.max_output_tokens_input.text() == "4096"
            assert win2.api_key_input.text() == ""
            assert win2.remember_api_key_cb.isChecked() is True
            assert win2.forget_api_key_btn.isEnabled() is True
            assert "saved in test os vault" in win2.credential_status_label.text().lower()

            cfg = win2._get_client_config()
            assert cfg.api_key == secret_v1

            # Replace saved credential.
            win2.api_key_input.setText(secret_v2)
            assert "replace saved key" in win2.credential_status_label.text().lower()
            assert win2._save_provider_settings() is True
            assert win2.api_key_input.text() == ""
            assert win2._get_client_config().api_key == secret_v2
            assert secret_v2 not in settings_path.read_text(encoding="utf-8")
        finally:
            win2.close()
            win2.deleteLater()
            qapp.processEvents()

        # Reopen again -> replacement key persists, then Forget removes it.
        win3 = gui.CaseForgeWindow()
        try:
            assert win3._get_client_config().api_key == secret_v2
            assert win3._forget_saved_api_key() is True
            assert win3.forget_api_key_btn.isEnabled() is False
            assert win3.remember_api_key_cb.isChecked() is False
            assert win3._get_client_config().api_key is None
            assert not backend.entries
        finally:
            win3.close()
            win3.deleteLater()
            qapp.processEvents()

        # Reopen after Forget -> unauthenticated.
        win4 = gui.CaseForgeWindow()
        try:
            assert win4._get_client_config().api_key is None
            assert win4.remember_api_key_cb.isChecked() is False
            assert win4.forget_api_key_btn.isEnabled() is False
        finally:
            win4.close()
            win4.deleteLater()
            qapp.processEvents()

    def test_provider_endpoint_isolation_in_gui(self, qapp, monkeypatch, tmp_path):
        backend = ControlledVaultBackend()
        _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        key_a = "sk-synth-provider-a"
        key_b = "sk-synth-provider-b"

        win = gui.CaseForgeWindow()
        try:
            win.base_url_input.setText("https://provider-a.test/v1")
            win.api_key_input.setText(key_a)
            win.remember_api_key_cb.setChecked(True)
            assert win._save_provider_settings() is True
            assert win._get_client_config().api_key == key_a

            # Switching to another host immediately isolates key_a.
            win.base_url_input.setText("https://provider-b.test/v1")
            assert win._get_client_config().api_key is None
            assert win.forget_api_key_btn.isEnabled() is False

            # Save separate key for provider B.
            win.api_key_input.setText(key_b)
            win.remember_api_key_cb.setChecked(True)
            assert win._save_provider_settings() is True
            assert win._get_client_config().api_key == key_b

            # Scheme downgrade, port change, and distinct path prefix never receive key_a.
            for unrelated in (
                "http://provider-a.test/v1",
                "https://provider-a.test:8443/v1",
                "https://provider-a.test/tenant-2/v1",
            ):
                win.base_url_input.setText(unrelated)
                assert win._get_client_config().api_key is None

            # Equivalent normalized URL retrieves key_a cleanly.
            win.base_url_input.setText("HTTPS://PROVIDER-A.TEST:443/v1/")
            assert win._get_client_config().api_key == key_a
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_gui_precedence_session_override_and_env_var_fallback(
        self, qapp, monkeypatch, tmp_path
    ):
        backend = ControlledVaultBackend()
        _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        monkeypatch.setenv("CASEFORGE_PRECEDENCE_KEY", "sk-env-fallback")

        win = gui.CaseForgeWindow()
        try:
            win.base_url_input.setText("https://precedence.test/v1")
            win.api_key_env_input.setText("CASEFORGE_PRECEDENCE_KEY")
            assert win._get_client_config().api_key == "sk-env-fallback"
            assert "environment variable CASEFORGE_PRECEDENCE_KEY" in win.credential_status_label.text()

            # Save a remembered key -> overrides env var for this endpoint.
            win.api_key_input.setText("sk-remembered-endpoint")
            win.remember_api_key_cb.setChecked(True)
            assert win._save_provider_settings() is True
            assert win._get_client_config().api_key == "sk-remembered-endpoint"
            assert "overrides env var CASEFORGE_PRECEDENCE_KEY" in win.credential_status_label.text()

            # Session-only override (Remember unchecked) wins for current session
            # without overwriting the remembered credential in the vault.
            win.remember_api_key_cb.setChecked(False)
            win.api_key_input.setText("sk-session-override")
            assert win._get_client_config().api_key == "sk-session-override"
            assert "unsaved session key" in win.credential_status_label.text().lower()
            assert win._save_provider_settings() is True

            # Clearing session input reveals the intact remembered key.
            win.api_key_input.clear()
            assert win._get_client_config().api_key == "sk-remembered-endpoint"

            # Forgetting remembered key falls back cleanly to the env var.
            assert win._forget_saved_api_key() is True
            assert win._get_client_config().api_key == "sk-env-fallback"
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_unavailable_and_locked_backends_permit_session_only_without_plaintext(
        self, qapp, monkeypatch, tmp_path
    ):
        # Part 1: Unavailable (plaintext-only) backend -> Remember disabled, no fallback.
        plaintext_cls = _make_fake_backend_class("keyrings.alt.file", "PlaintextKeyring")
        settings_path = _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(
                keyring_module=SimpleNamespace(get_keyring=lambda: plaintext_cls()),
                platform="linux",
            ),
        )
        warnings = []
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))

        win_unavail = gui.CaseForgeWindow()
        try:
            assert win_unavail.remember_api_key_cb.isEnabled() is False
            assert "unavailable" in win_unavail.credential_status_label.text().lower()
            assert "session-only" in win_unavail.credential_status_label.text().lower()

            # Session-only authentication still works.
            win_unavail.api_key_input.setText("sk-session-when-unavail")
            assert win_unavail._get_client_config().api_key == "sk-session-when-unavail"
            assert win_unavail._save_provider_settings() is True
            assert "sk-session-when-unavail" not in settings_path.read_text(encoding="utf-8")
        finally:
            win_unavail.close()
            win_unavail.deleteLater()
            qapp.processEvents()

        # Part 2: Locked backend -> actionable explanation, session-only works,
        # and unlocking later allows immediate retrieval on action.
        backend = ControlledVaultBackend()
        _, account = credential_account_for_endpoint("https://locked.test/v1")
        backend.entries[(CREDENTIAL_SERVICE, account)] = "sk-stored-behind-lock"
        backend.locked = True

        settings_path.write_text(
            json.dumps({"base_url": "https://locked.test/v1", "model": "qwen"}),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            gui,
            "create_credential_store",
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )

        win_locked = gui.CaseForgeWindow()
        try:
            assert "locked" in win_locked.credential_status_label.text().lower()
            assert win_locked._get_client_config().api_key is None

            # Attempt to save while locked -> warns, preserves session key, zero plaintext.
            win_locked.api_key_input.setText("sk-session-while-locked")
            win_locked.remember_api_key_cb.setChecked(True)
            assert win_locked._save_provider_settings() is False
            assert warnings and "locked" in warnings[-1][-1].lower()
            assert "sk-session-while-locked" not in warnings[-1][-1]
            assert "sk-session-while-locked" not in settings_path.read_text(encoding="utf-8")
            assert win_locked._get_client_config().api_key == "sk-session-while-locked"

            # Unlock backend -> retry retrieves stored credential without restart.
            win_locked.api_key_input.clear()
            backend.locked = False
            assert win_locked._get_client_config(retry_locked=True).api_key == "sk-stored-behind-lock"
            assert "saved in test os vault" in win_locked.credential_status_label.text().lower()
        finally:
            win_locked.close()
            win_locked.deleteLater()
            qapp.processEvents()

    def test_gui_startup_scrubs_legacy_credential_settings_without_losing_preferences(
        self, qapp, monkeypatch, tmp_path
    ):
        backend = ControlledVaultBackend()
        settings_path = _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        legacy_secret = "sk-legacy-settings-secret"
        settings_path.write_text(
            json.dumps(
                {
                    "base_url": f"https://u:{legacy_secret}@legacy.test/v1?key={legacy_secret}",
                    "model": "preserved-model",
                    "api_key": legacy_secret,
                    "count": 17,
                    "max_tokens": 3000,
                    "unknown_secret_blob": f"Bearer {legacy_secret}",
                }
            ),
            encoding="utf-8",
        )

        win = gui.CaseForgeWindow()
        try:
            assert win.base_url_input.text() == "https://legacy.test/v1"
            assert win.model_input.text() == "preserved-model"
            assert win.count_spin.value() == 17
            assert win.max_output_tokens_input.text() == "3000"
            assert win._get_client_config().api_key is None
            assert "legacy plaintext credential" in win.credential_status_label.text().lower()
            assert legacy_secret not in win.credential_status_label.text()

            rewritten = settings_path.read_text(encoding="utf-8")
            assert legacy_secret not in rewritten
            parsed = json.loads(rewritten)
            assert parsed["model"] == "preserved-model"
            assert parsed["count"] == 17
            assert parsed["base_url"] == "https://legacy.test/v1"
            assert "api_key" not in parsed
            assert "unknown_secret_blob" not in parsed
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_remembered_key_transmitted_through_model_client_and_never_in_artifacts(
        self, qapp, monkeypatch, tmp_path
    ):
        received_headers = []
        synthetic_key = "sk-synth-e2e-transmission-777"

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                received_headers.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps(
                    {"choices": [{"message": {"content": "ok"}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"

        try:
            backend = ControlledVaultBackend()
            settings_path = _make_gui_env(
                monkeypatch,
                tmp_path,
                lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
            )

            win1 = gui.CaseForgeWindow()
            try:
                win1.base_url_input.setText(endpoint)
                win1.model_input.setText("synth-model")
                win1.api_key_input.setText(synthetic_key)
                win1.remember_api_key_cb.setChecked(True)
                assert win1._save_provider_settings() is True
            finally:
                win1.close()
                win1.deleteLater()
                qapp.processEvents()

            # Reopen and transmit through BOTH direct and cancellable subprocess transport.
            win2 = gui.CaseForgeWindow()
            try:
                config = win2._get_client_config()
                assert config.api_key == synthetic_key
                client = ModelClient(config)
                assert client.check_health() is True
                response = client.chat_completion(
                    [{"role": "user", "content": "ping"}],
                    cancel_requested=lambda: False,
                )
                assert client.extract_content(response) == "ok"
                assert received_headers == [
                    f"Bearer {synthetic_key}",
                    f"Bearer {synthetic_key}",
                ]

                # Unauthenticated endpoint sends no Authorization header.
                win2._forget_saved_api_key()
                unauth_config = win2._get_client_config()
                assert unauth_config.api_key is None
                unauth_client = ModelClient(unauth_config)
                assert unauth_client.check_health() is True
                assert received_headers[-1] is None
            finally:
                win2.close()
                win2.deleteLater()
                qapp.processEvents()
        finally:
            server.shutdown()
            server.server_close()

        # Verify zero credential leakage in run records, generated cases, and pack exports.
        output_dir = tmp_path / "artifacts-out"
        state_file = tmp_path / "artifacts-state.json"

        class StubAuthClient:
            def __init__(self):
                self.config = ClientConfig(
                    base_url="https://api.example.com/v1",
                    model="synth-model",
                    api_key=synthetic_key,
                )
                self.calls = 0

            def chat_completion(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    content = json.dumps(
                        {
                            "title": "Null Guard Check",
                            "language": "Python",
                            "technical_domain": "validation",
                            "primary_concept": "missing null guard in parser",
                            "failure_mechanism": "attribute error on None",
                            "expected_conclusion": "BUG",
                            "difficulty": "easy",
                            "code_shape": "function",
                            "semantic_signature": "null_guard_parser_v1",
                            "case_summary": "Parser dereferences optional header value without checking None.",
                        }
                    )
                else:
                    content = (
                        "Review the supplied code for concrete defects.\n\n"
                        "Report only findings directly supported by the visible code and stated contract.\n\n"
                        "Code sample:\n\n"
                        "```python\n"
                        "def parse_header(val):\n"
                        "    return val.strip()\n"
                        "```\n"
                    )
                return {"choices": [{"message": {"content": content}}]}

            def extract_content(self, response):
                return response["choices"][0]["message"]["content"]

        gen = CaseGenerator(
            client=StubAuthClient(),
            diversity_tracker=DiversityTracker(),
            output_manager=OutputManager(str(output_dir)),
            state=GeneratorState(str(state_file)),
            languages=["Python"],
            difficulties=[Difficulty.EASY],
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            max_retries=2,
        )
        cases = gen.generate_cases(1)
        assert len(cases) == 1

        # Also export a frozen evaluation pack created with an authenticated client.
        class StubPackClient:
            def __init__(self):
                self.config = ClientConfig(
                    base_url="https://api.example.com/v1",
                    model="synth-model",
                    api_key=synthetic_key,
                )

            def chat_completion(self, messages, **kwargs):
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

        pack_out = tmp_path / "pack-out"
        frozen = EvaluationPackGenerator(
            client=StubPackClient(),
            pack=build_contested_claims_pack(),
            max_retries=2,
        ).generate()
        export_evaluation_pack(frozen, pack_out)

        # Scan EVERY file under tmp_path to confirm zero secret leakage anywhere on disk.
        scanned = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert settings_path in scanned
        assert state_file in scanned
        assert any(p.suffix == ".md" for p in scanned)
        for path in scanned:
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert synthetic_key not in text, f"Synthetic secret leaked into {path}"

    def test_workers_redact_api_key_in_error_messages(self, monkeypatch):
        secret = "sk-synth-worker-leak-123"
        config = ClientConfig(base_url="https://api.example.com/v1", api_key=secret)

        class ExplodingPackGenerator:
            def __init__(self, **kwargs):
                pass

            def generate(self, **kwargs):
                raise RuntimeError(f"Upstream rejected Bearer {secret} ({secret})")

        monkeypatch.setattr(gui, "EvaluationPackGenerator", ExplodingPackGenerator)
        pack_errors = []
        pack_worker = gui.EvaluationPackWorker(
            client_config=config,
            pack=build_contested_claims_pack(),
            max_retries=1,
        )
        pack_worker.error_occurred.connect(pack_errors.append)
        pack_worker.run()
        assert len(pack_errors) == 1
        assert secret not in pack_errors[0]
        assert "[redacted]" in pack_errors[0]

        class ExplodingGenClient:
            def __init__(self, cfg):
                self.config = cfg
                self.cancel_requested = None

            def check_health(self):
                raise RuntimeError(f"Auth failure with {secret}")

        monkeypatch.setattr(gui, "ModelClient", ExplodingGenClient)
        gen_errors = []
        gen_worker = gui.GenerationWorker(
            client_config=config,
            output_dir="/tmp/unused",
            state_file="/tmp/unused.json",
            count=1,
            languages=["Python"],
            difficulties=[Difficulty.EASY],
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            max_retries=1,
        )
        gen_worker.error_occurred.connect(gen_errors.append)
        gen_worker.run()
        assert len(gen_errors) == 1
        assert secret not in gen_errors[0]
        assert "[redacted]" in gen_errors[0]

    def test_start_generation_saves_remembered_key_and_handles_locked_vault(
        self, qapp, monkeypatch, tmp_path
    ):
        backend = ControlledVaultBackend()
        settings_path = _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        warnings = []
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))

        started_configs = []

        class FakeSignal:
            def connect(self, _slot):
                pass

        class FakeWorker:
            def __init__(self, **kwargs):
                started_configs.append(kwargs["client_config"])
                self.progress = FakeSignal()
                self.case_generated = FakeSignal()
                self.generation_complete = FakeSignal()
                self.generation_stopped = FakeSignal()
                self.error_occurred = FakeSignal()
                self.finished = FakeSignal()

            def start(self):
                pass

            def stop(self):
                pass

        monkeypatch.setattr(gui, "GenerationWorker", FakeWorker)

        win = gui.CaseForgeWindow()
        try:
            win.base_url_input.setText("https://start-save.test/v1")
            win.api_key_input.setText("sk-synth-start-locked")
            win.remember_api_key_cb.setChecked(True)

            # Locked vault during Start warns, turns Remember off, and does not persist plaintext.
            backend.locked = True
            win._start_generation()
            assert started_configs == []
            assert warnings and "locked" in warnings[-1][-1].lower()
            assert win.remember_api_key_cb.isChecked() is False
            assert win.api_key_input.text() == "sk-synth-start-locked"
            if settings_path.exists():
                assert "sk-synth-start-locked" not in settings_path.read_text(encoding="utf-8")

            # Unlocking and enabling Remember persists to vault (not settings.json) and launches.
            backend.locked = False
            win.remember_api_key_cb.setChecked(True)
            win._start_generation()
            assert len(started_configs) == 1
            assert started_configs[0].api_key == "sk-synth-start-locked"
            assert win.api_key_input.text() == ""
            assert "sk-synth-start-locked" not in settings_path.read_text(encoding="utf-8")
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_security_review_regressions_timers_invalid_urls_and_error_recovery(
        self, qapp, monkeypatch, tmp_path
    ):
        backend = ControlledVaultBackend()
        _, acc_a = credential_account_for_endpoint("https://ep-a.test/v1")
        _, acc_b = credential_account_for_endpoint("https://ep-b.test/v1")
        backend.entries[(CREDENTIAL_SERVICE, acc_a)] = "sk-ep-a"
        backend.entries[(CREDENTIAL_SERVICE, acc_b)] = "sk-ep-b"

        settings_path = _make_gui_env(
            monkeypatch,
            tmp_path,
            lambda: SecureCredentialStore(backend=backend, backend_name="Test OS Vault"),
        )
        settings_path.write_text(
            json.dumps({"base_url": "https://ep-a.test/v1", "model": "qwen"}),
            encoding="utf-8",
        )
        warnings = []
        monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))

        win = gui.CaseForgeWindow()
        try:
            # P1-1: _refresh_resume_runs must NOT query keyring or race remember_api_key_cb.
            assert win.remember_api_key_cb.isChecked() is True
            win.base_url_input.setText("https://ep-b.test/v1")
            assert win._credential_lookup_timer.isActive() is True
            win._refresh_resume_runs()
            # Resume scan did not stop the credential lookup timer or prematurely sync vault.
            assert win._credential_lookup_timer.isActive() is True
            win._on_credential_lookup_timeout()
            assert win.remember_api_key_cb.isChecked() is True
            assert win._get_client_config().api_key == "sk-ep-b"

            # P2-1: Transitioning from an unsaved endpoint to an invalid URL sets invalid_endpoint.
            win.base_url_input.setText("https://ep-unsaved.test/v1")
            win._on_credential_lookup_timeout()
            assert win._credential_store_state == "not_saved"
            win.base_url_input.setText("https://user:pass@ep-unsaved.test/v1")
            assert win._credential_store_state == "invalid_endpoint"
            assert win.remember_api_key_cb.isEnabled() is False
            assert win._credential_lookup_timer.isActive() is False

            # P2-2: _test_connection and _generate_selected_pack reject unsafe URLs.
            warnings.clear()
            win._test_connection()
            assert warnings and win._tester is None
            warnings.clear()
            win._generate_selected_pack()
            assert warnings and win._pack_worker is None

            # P2-3: Transient error on Forget keeps Forget button enabled so user can retry.
            win.base_url_input.setText("https://ep-a.test/v1")
            win._on_credential_lookup_timeout()
            assert win._get_client_config().api_key == "sk-ep-a"
            monkeypatch.setattr(
                backend,
                "delete_password",
                lambda s, u: (_ for _ in ()).throw(PasswordDeleteError("Transient I/O failure")),
            )
            assert win._forget_saved_api_key() is False
            assert win._credential_store_state == "error"
            assert win.forget_api_key_btn.isEnabled() is True

            # P2-4: OSError while scrubbing legacy settings gives honest warning, not false removal.
            monkeypatch.setattr(
                gui,
                "_atomic_json_replace",
                lambda *args, **kwargs: (_ for _ in ()).throw(OSError("read-only")),
            )
            settings_path.write_text(
                json.dumps({"base_url": "https://ep-a.test/v1", "api_key": "sk-legacy-ro"}),
                encoding="utf-8",
            )
            win_ro = gui.CaseForgeWindow()
            try:
                assert "could not be rewritten" in win_ro.credential_status_label.text().lower()
                assert "sk-legacy-ro" not in win_ro.credential_status_label.text()
            finally:
                win_ro.close()
                win_ro.deleteLater()
                qapp.processEvents()
        finally:
            if win._resume_scan is not None:
                win._resume_scan.wait(2000)
            win.close()
            win.deleteLater()
            qapp.processEvents()
