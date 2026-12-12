"""Secure OS-backed credential storage, endpoint scoping, and settings hygiene.

CaseForge stores remembered provider API keys only in a verified native OS
credential backend (Linux Secret Service / KDE KWallet or Windows Credential
Manager) via Python ``keyring``. It never falls back to plaintext files,
reversible encoding, or application settings.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit


CREDENTIAL_SERVICE = "CaseForge"
CREDENTIAL_ACCOUNT_PREFIX = "provider-v1:"
DEFAULT_BASE_URL = "http://localhost:1234/v1"

# Strict allowlist of non-secret keys permitted in CaseForge's settings.json.
# Generic settings serialization must never persist unknown or secret fields.
PERSISTED_SETTINGS_KEYS = frozenset(
    {
        "base_url",
        "model",
        "api_key_env",
        "provider_profile",
        "reasoning_effort",
        "reasoning_budget_tokens",
        "max_tokens",
        "output_dir",
        "state_file",
        "count",
        "max_retries",
        "languages",
        "difficulties",
        "conclusion_bug",
        "conclusion_correct",
        "conclusion_unsupported",
        "conclusion_needs_context",
        "conclusion_intentional",
    }
)

# Exact runtime (module, qualname) allowlist for native OS-backed keyring
# backends. Every other backend (including fail, null, chainer, and third-party
# file/plaintext backends such as keyrings.alt) is rejected.
ALLOWED_KEYRING_BACKENDS: dict[tuple[str, str], tuple[tuple[str, ...], str]] = {
    ("keyring.backends.SecretService", "Keyring"): (
        ("linux",),
        "Linux Secret Service",
    ),
    ("keyring.backends.libsecret", "Keyring"): (
        ("linux",),
        "Linux Secret Service (libsecret)",
    ),
    ("keyring.backends.kwallet", "DBusKeyring"): (
        ("linux",),
        "KDE KWallet",
    ),
    ("keyring.backends.kwallet", "DBusKeyringKWallet4"): (
        ("linux",),
        "KDE KWallet",
    ),
    ("keyring.backends.Windows", "WinVaultKeyring"): (
        ("win32",),
        "Windows Credential Manager",
    ),
    ("keyring.backends.macOS", "Keyring"): (
        ("darwin",),
        "macOS Keychain",
    ),
}

_CHAINER_BACKEND_KEY = ("keyring.backends.chainer", "ChainerBackend")

_NON_SECRET_SETTING_EXCEPTIONS = frozenset(
    {
        "api_key_env",
        "max_tokens",
        "reasoning_budget_tokens",
    }
)

_CREDENTIAL_KEY_MARKERS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "passphrase",
    "credential",
    "credentials",
    "authorization",
    "bearer",
    "token",
    "private_key",
    "access_key",
    "auth_header",
    "auth",
    "key",
)

_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+\S+")


class CredentialScopeError(ValueError):
    """Provider endpoint cannot form an unambiguous credential scope."""


class CredentialStoreError(RuntimeError):
    """Base error for secure credential store operations."""


class CredentialStoreUnavailableError(CredentialStoreError):
    """No supported native OS credential store is active."""


class CredentialStoreLockedError(CredentialStoreError):
    """The native OS credential store is locked or unlock was cancelled."""


@dataclass(frozen=True)
class CredentialBackendInfo:
    """Inspection result for the active OS credential backend."""

    available: bool
    backend_name: Optional[str] = None
    backend_class: Optional[str] = None
    reason: str = ""


@dataclass(frozen=True)
class ResolvedCredential:
    """Resolved API credential and its explicit provenance source.

    Precedence order:
    1. ``session``: unsaved API key typed for the current session.
    2. ``remembered``: saved credential scoped to the normalized endpoint.
    3. ``env``: non-empty environment variable named in ``api_key_env``.
    4. ``none``: unauthenticated request.
    """

    api_key: Optional[str] = field(default=None, repr=False)
    source: str = "none"
    env_var: Optional[str] = None
    canonical_endpoint: Optional[str] = None


def redact_secret(text: Any, *secrets: Optional[str]) -> str:
    """Return ``text`` with supplied secret values and Bearer tokens redacted."""
    result = "" if text is None else str(text)
    candidates: list[str] = []
    for secret in secrets:
        if not isinstance(secret, str):
            continue
        for candidate in (secret, secret.strip()):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
    # Replace longer secrets first to avoid partial leakage when one secret
    # contains another.
    for candidate in sorted(candidates, key=len, reverse=True):
        result = result.replace(candidate, "[redacted]")
    return _BEARER_PATTERN.sub("Bearer [redacted]", result)


def normalize_endpoint_identity(endpoint: str) -> str:
    """Normalize a provider endpoint without merging distinct auth boundaries.

    Preserves scheme (http vs https), host (without collapsing localhost and IP
    literals), non-default port, and case-sensitive path prefix while removing
    harmless default ports (:80 for http, :443 for https) and trailing slashes.
    Rejects embedded credentials, query strings, fragments, and path traversal.
    """
    if not isinstance(endpoint, str):
        raise CredentialScopeError(
            "Enter a valid http:// or https:// API endpoint URL."
        )
    text = endpoint.strip()
    if not text or "\\" in text or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text):
        raise CredentialScopeError(
            "Enter a valid http:// or https:// API endpoint URL."
        )
    try:
        parsed = urlsplit(text)
    except ValueError:
        raise CredentialScopeError(
            "Enter a valid http:// or https:// API endpoint URL."
        ) from None

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise CredentialScopeError(
            "API endpoint URL must start with http:// or https://."
        )
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or parsed.query
        or "?" in text
        or parsed.fragment
        or "#" in text
    ):
        raise CredentialScopeError(
            "Remove credentials, query parameters, and fragments from the API endpoint URL."
        )

    hostname = parsed.hostname
    if not hostname:
        raise CredentialScopeError(
            "API endpoint URL must include a host name."
        )
    normalized_host = hostname.lower()

    try:
        port = parsed.port
    except ValueError:
        raise CredentialScopeError(
            "API endpoint URL contains an invalid port number."
        ) from None
    if port is not None and port < 1:
        raise CredentialScopeError(
            "API endpoint URL contains an invalid port number."
        )

    default_port = 80 if scheme == "http" else 443
    if port == default_port:
        port = None

    host_part = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    netloc = f"{host_part}:{port}" if port is not None else host_part

    path = parsed.path or ""
    if any(segment in (".", "..") for segment in path.split("/")):
        raise CredentialScopeError(
            "API endpoint URL path must not contain relative dot segments."
        )
    path = path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def credential_account_for_endpoint(endpoint: str) -> tuple[str, str]:
    """Return ``(canonical_endpoint, scoped_account_id)`` for an endpoint."""
    canonical = normalize_endpoint_identity(endpoint)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, f"{CREDENTIAL_ACCOUNT_PREFIX}{digest}"


def _unavailable_guidance(platform: str, rejected_class: Optional[str] = None) -> str:
    if platform.startswith("win32"):
        target = "Windows Credential Manager"
    elif platform.startswith("darwin"):
        target = "macOS Keychain"
    else:
        target = "Linux Secret Service (for example GNOME Keyring) or KDE KWallet"

    if rejected_class and (
        rejected_class.startswith("keyrings.alt.")
        or "plaintext" in rejected_class.casefold()
    ):
        return (
            f"Secure credential storage is unavailable because the active keyring "
            f"backend ({rejected_class}) is not an OS-backed secure vault. "
            f"Enable {target}, or use a session-only API key or API Key Env Var."
        )
    return (
        f"Secure credential storage is unavailable (no supported {target} backend "
        "is active). You can still enter a session-only API key or use API Key Env Var."
    )


def _match_allowed_backend(backend: Any, platform: str) -> Optional[str]:
    cls = type(backend)
    key = (cls.__module__, cls.__qualname__)
    entry = ALLOWED_KEYRING_BACKENDS.get(key)
    if entry is None:
        return None
    platforms, label = entry
    if any(platform.startswith(prefix) for prefix in platforms):
        return label
    return None


def inspect_keyring_backend(
    keyring_module: Optional[Any] = None,
    *,
    platform: Optional[str] = None,
) -> tuple[Optional[Any], CredentialBackendInfo]:
    """Inspect and return only a verified native OS-backed keyring backend.

    Never allows plaintext, null, fail, or unverified third-party backends.
    When ``keyring.get_keyring()`` returns ``ChainerBackend``, its priority-ordered
    member backends are inspected directly and only an allowlisted native backend
    is returned (never the chainer wrapper itself).
    """
    effective_platform = platform or sys.platform
    if keyring_module is None:
        try:
            import keyring as keyring_module  # type: ignore[no-redef]
        except Exception:
            return None, CredentialBackendInfo(
                available=False,
                reason=_unavailable_guidance(effective_platform),
            )

    try:
        active = keyring_module.get_keyring()
    except Exception:
        return None, CredentialBackendInfo(
            available=False,
            reason=_unavailable_guidance(effective_platform),
        )

    if active is None:
        return None, CredentialBackendInfo(
            available=False,
            reason=_unavailable_guidance(effective_platform),
        )

    active_cls = type(active)
    active_key = (active_cls.__module__, active_cls.__qualname__)
    active_name = f"{active_cls.__module__}.{active_cls.__qualname__}"

    if active_key == _CHAINER_BACKEND_KEY:
        try:
            chained = list(getattr(active, "backends", ()))
        except Exception:
            chained = []
        rejected_name: Optional[str] = None
        for candidate in chained:
            label = _match_allowed_backend(candidate, effective_platform)
            if label is not None:
                cand_cls = type(candidate)
                return candidate, CredentialBackendInfo(
                    available=True,
                    backend_name=label,
                    backend_class=f"{cand_cls.__module__}.{cand_cls.__qualname__}",
                )
            if rejected_name is None:
                cand_cls = type(candidate)
                rejected_name = f"{cand_cls.__module__}.{cand_cls.__qualname__}"
        return None, CredentialBackendInfo(
            available=False,
            backend_class=rejected_name or active_name,
            reason=_unavailable_guidance(effective_platform, rejected_name),
        )

    label = _match_allowed_backend(active, effective_platform)
    if label is not None:
        return active, CredentialBackendInfo(
            available=True,
            backend_name=label,
            backend_class=active_name,
        )

    return None, CredentialBackendInfo(
        available=False,
        backend_class=active_name,
        reason=_unavailable_guidance(effective_platform, active_name),
    )


def _is_locked_exception(error: BaseException) -> bool:
    cls_name = type(error).__name__.casefold()
    if cls_name in {"keyringlocked", "lockedexception", "promptdismissedexception"}:
        return True
    message = str(error).casefold()
    return any(
        marker in message
        for marker in (
            "locked",
            "unlock",
            "cancelled by user",
            "canceled by user",
            "user canceled",
            "user cancelled",
            "interaction is not allowed",
            "-128",
            "-25308",
            "dismissed",
        )
    )


def _is_unavailable_exception(error: BaseException) -> bool:
    cls_name = type(error).__name__.casefold()
    if cls_name in {
        "initerror",
        "nokeyringerror",
        "secretservicenotavailableexception",
        "secretstorageexception",
        "dbusexception",
    }:
        return True
    message = str(error).casefold()
    return any(
        marker in message
        for marker in (
            "not available",
            "no recommended backend",
            "d-bus",
            "dbus",
            "daemon",
            "failed to create the collection",
            "default collection",
            "connect",
        )
    )


def _is_delete_missing_exception(error: BaseException, service_name: str) -> bool:
    if type(error).__name__ != "PasswordDeleteError":
        return False
    if _is_locked_exception(error) or _is_unavailable_exception(error):
        return False
    message = str(error).strip().casefold()
    if message == service_name.strip().casefold():
        # WinVaultKeyring.delete_password raises PasswordDeleteError(service)
        # when neither the target nor compound target exists.
        return True
    return any(
        marker in message
        for marker in (
            "not found",
            "no such",
            "does not exist",
            "doesn't exist",
            "cannot find",
            "element not found",
            "-25300",
            "1168",
        )
    )


class SecureCredentialStore:
    """Endpoint-scoped API key persistence backed only by a verified OS vault."""

    def __init__(
        self,
        *,
        service_name: str = CREDENTIAL_SERVICE,
        backend: Optional[Any] = None,
        backend_name: Optional[str] = None,
        keyring_module: Optional[Any] = None,
        platform: Optional[str] = None,
    ):
        self.service_name = service_name
        self._explicit_backend = backend
        self._explicit_backend_name = backend_name or (
            "Controlled Test Credential Store" if backend is not None else None
        )
        self._keyring_module = keyring_module
        self._platform = platform or sys.platform

    def _resolve_backend(self) -> tuple[Any, CredentialBackendInfo]:
        if self._explicit_backend is not None:
            cls = type(self._explicit_backend)
            info = CredentialBackendInfo(
                available=True,
                backend_name=self._explicit_backend_name,
                backend_class=f"{cls.__module__}.{cls.__qualname__}",
            )
            return self._explicit_backend, info

        backend, info = inspect_keyring_backend(
            self._keyring_module, platform=self._platform
        )
        if backend is None or not info.available:
            raise CredentialStoreUnavailableError(
                info.reason or _unavailable_guidance(self._platform)
            )
        return backend, info

    def probe(self) -> CredentialBackendInfo:
        """Return availability details for the OS credential backend."""
        if self._explicit_backend is not None:
            cls = type(self._explicit_backend)
            return CredentialBackendInfo(
                available=True,
                backend_name=self._explicit_backend_name,
                backend_class=f"{cls.__module__}.{cls.__qualname__}",
            )
        _, info = inspect_keyring_backend(
            self._keyring_module, platform=self._platform
        )
        return info

    def get_api_key(self, endpoint: str) -> Optional[str]:
        """Retrieve a remembered API key scoped to ``endpoint``."""
        _, account = credential_account_for_endpoint(endpoint)
        backend, info = self._resolve_backend()
        try:
            value = backend.get_password(self.service_name, account)
        except Exception as error:
            self._raise_mapped_error(error, action="retrieve", backend_name=info.backend_name)
        if not isinstance(value, str):
            return None
        cleaned = value.strip()
        return cleaned or None

    def set_api_key(self, endpoint: str, api_key: str) -> str:
        """Store or replace an API key scoped to ``endpoint``."""
        canonical, account = credential_account_for_endpoint(endpoint)
        if not isinstance(api_key, str):
            raise ValueError("Enter a valid API key to remember it.")
        cleaned = api_key.strip()
        if not cleaned:
            raise ValueError("Enter a non-empty API key to remember it.")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
            raise ValueError("API key must not contain control characters or line breaks.")

        backend, info = self._resolve_backend()
        try:
            backend.set_password(self.service_name, account, cleaned)
        except Exception as error:
            self._raise_mapped_error(error, action="save", backend_name=info.backend_name)
        return canonical

    def delete_api_key(self, endpoint: str) -> bool:
        """Forget a remembered API key scoped to ``endpoint``."""
        _, account = credential_account_for_endpoint(endpoint)
        backend, info = self._resolve_backend()
        try:
            backend.delete_password(self.service_name, account)
        except Exception as error:
            if _is_delete_missing_exception(error, self.service_name):
                return False
            self._raise_mapped_error(error, action="remove", backend_name=info.backend_name)
        return True

    def _raise_mapped_error(
        self,
        error: BaseException,
        *,
        action: str,
        backend_name: Optional[str],
    ) -> None:
        vault_label = backend_name or "the OS credential store"
        if _is_locked_exception(error):
            raise CredentialStoreLockedError(
                f"Could not {action} the API key because {vault_label} is locked or "
                "unlock was cancelled. Unlock your OS keyring and try again, or enter "
                "an API key for this session only."
            ) from None
        if _is_unavailable_exception(error):
            raise CredentialStoreUnavailableError(
                _unavailable_guidance(self._platform)
            ) from None
        raise CredentialStoreError(
            f"Could not {action} the API key in {vault_label}. "
            "Check your OS credential store, or use a session-only API key."
        ) from None


def resolve_credential(
    *,
    session_api_key: Optional[str],
    remembered_api_key: Optional[str],
    api_key_env: Optional[str],
    canonical_endpoint: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> ResolvedCredential:
    """Resolve the active credential with explicit source precedence.

    Precedence:
    1. Unsaved session API key (typed in the current session).
    2. Remembered API key (stored in the OS credential vault for this endpoint).
    3. Environment variable named by ``api_key_env`` (when non-empty).
    4. None (unauthenticated).
    """
    session_clean = session_api_key.strip() if isinstance(session_api_key, str) else ""
    env_name = api_key_env.strip() if isinstance(api_key_env, str) else ""
    if session_clean:
        return ResolvedCredential(
            api_key=session_clean,
            source="session",
            env_var=env_name or None,
            canonical_endpoint=canonical_endpoint,
        )

    remembered_clean = (
        remembered_api_key.strip() if isinstance(remembered_api_key, str) else ""
    )
    if remembered_clean:
        return ResolvedCredential(
            api_key=remembered_clean,
            source="remembered",
            env_var=env_name or None,
            canonical_endpoint=canonical_endpoint,
        )

    if env_name:
        env_map = os.environ if environ is None else environ
        env_val = env_map.get(env_name, "")
        env_clean = env_val.strip() if isinstance(env_val, str) else ""
        if env_clean:
            return ResolvedCredential(
                api_key=env_clean,
                source="env",
                env_var=env_name,
                canonical_endpoint=canonical_endpoint,
            )

    return ResolvedCredential(
        api_key=None,
        source="none",
        env_var=env_name or None,
        canonical_endpoint=canonical_endpoint,
    )


def is_credential_setting_key(key: str) -> bool:
    """Return True if a settings key looks credential-bearing."""
    if not isinstance(key, str) or key in _NON_SECRET_SETTING_EXCEPTIONS:
        return False
    normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
    if not normalized:
        return False
    return any(
        normalized == marker
        or normalized.endswith(f"_{marker}")
        or normalized.startswith(f"{marker}_")
        or marker in normalized
        for marker in _CREDENTIAL_KEY_MARKERS
    )


def _contains_credential_payload(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str) and is_credential_setting_key(key):
                return True
            if _contains_credential_payload(nested):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_credential_payload(item) for item in value)
    if isinstance(value, str):
        if _BEARER_PATTERN.search(value):
            return True
        if "://" in value:
            try:
                parsed = urlsplit(value.strip())
            except ValueError:
                return any(ch in value for ch in ("@", "?", "#"))
            if (
                parsed.username is not None
                or parsed.password is not None
                or "@" in parsed.netloc
                or bool(parsed.query)
                or "?" in value
                or bool(parsed.fragment)
                or "#" in value
            ):
                return True
    return False


def sanitize_base_url_for_settings(
    raw_url: Any,
    default_url: str = DEFAULT_BASE_URL,
) -> tuple[str, bool]:
    """Strip embedded credentials/query/fragment from a settings base_url."""
    if not isinstance(raw_url, str):
        return default_url, False
    text = raw_url.strip()
    if not text:
        return default_url, False
    if _BEARER_PATTERN.search(text):
        return default_url, True
    try:
        parsed = urlsplit(text)
    except ValueError:
        has_secret_like = any(ch in text for ch in ("@", "?", "#"))
        return default_url, has_secret_like

    scheme = parsed.scheme.lower()
    has_forbidden = (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or "@" in text
        or bool(parsed.query)
        or "?" in text
        or bool(parsed.fragment)
        or "#" in text
        or "\\" in text
    )
    if scheme not in ("http", "https"):
        if has_forbidden:
            return default_url, True
        return default_url, False

    if not has_forbidden:
        return text, False

    hostname = parsed.hostname
    if not hostname:
        return default_url, True
    try:
        port = parsed.port
    except ValueError:
        return default_url, True

    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_part}:{port}" if port is not None else host_part
    clean = urlunsplit((scheme, netloc, parsed.path, "", ""))
    return clean, True


def _is_valid_setting_value(key: str, value: Any) -> bool:
    if key in ("model", "api_key_env", "provider_profile", "output_dir", "state_file"):
        return isinstance(value, str)
    if key == "reasoning_effort":
        return value is None or isinstance(value, str)
    if key in ("reasoning_budget_tokens", "max_tokens"):
        return value is None or (isinstance(value, int) and not isinstance(value, bool))
    if key in ("count", "max_retries"):
        return isinstance(value, int) and not isinstance(value, bool)
    if key in ("languages", "difficulties"):
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if key in (
        "conclusion_bug",
        "conclusion_correct",
        "conclusion_unsupported",
        "conclusion_needs_context",
        "conclusion_intentional",
    ):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def sanitize_loaded_settings(
    raw: Any,
    defaults: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Load only known non-secret settings and flag scrubbed legacy credentials.

    Unrelated valid configuration is preserved even if legacy credential fields
    or URL userinfo were present in settings.json. Corrupt field types fall back
    safely to defaults.
    """
    sanitized = dict(defaults)
    if not isinstance(raw, dict):
        return sanitized, False

    scrubbed_credentials = False
    default_base_url = str(defaults.get("base_url", DEFAULT_BASE_URL))

    for key, value in raw.items():
        if key in PERSISTED_SETTINGS_KEYS:
            if key == "base_url":
                clean_url, url_scrubbed = sanitize_base_url_for_settings(
                    value, default_base_url
                )
                sanitized["base_url"] = clean_url
                if url_scrubbed:
                    scrubbed_credentials = True
            elif _is_valid_setting_value(key, value):
                sanitized[key] = value
        else:
            if is_credential_setting_key(str(key)) or _contains_credential_payload(value):
                scrubbed_credentials = True

    return sanitized, scrubbed_credentials


def build_persisted_settings(
    settings: Mapping[str, Any],
    *,
    default_base_url: str = DEFAULT_BASE_URL,
) -> dict[str, Any]:
    """Build a strictly allowlisted, credential-free dictionary for settings.json."""
    persisted: dict[str, Any] = {}
    for key in sorted(PERSISTED_SETTINGS_KEYS):
        if key not in settings:
            continue
        value = settings[key]
        if key == "base_url":
            value, _ = sanitize_base_url_for_settings(value, default_base_url)
        persisted[key] = value

    # Defense-in-depth invariant check.
    for key in persisted:
        if is_credential_setting_key(key):
            raise ValueError(f"Refusing to persist credential field: {key}")
    return persisted
