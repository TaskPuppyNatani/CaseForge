"""OpenAI-compatible client for Qwen models."""

import os
import multiprocessing
import time
from collections.abc import Callable
from typing import Optional, Any
from dataclasses import dataclass, field

import requests

from .lifecycle import GenerationCancelled


LEGACY_MAX_TOKENS = 4096
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")


class InferenceSettingsError(ValueError):
    """Invalid or rejected execution settings that should not be retried."""


class ProviderHTTPError(requests.HTTPError):
    """HTTP status from the cancellable request process."""

    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"Provider returned HTTP {status_code}")


def _post(session, url, payload, timeout):
    response = session.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _request_process(channel, url, headers, payload, timeout):
    """The child owns only this POST. No keys or prompts in command arguments."""
    with channel:
        channel.send("ready")
        if not channel.recv():
            return
        try:
            with requests.Session() as session:
                session.headers.update(headers)
                result = _post(session, url, payload, timeout)
        except requests.Timeout:
            channel.send(("timeout", None))
        except requests.HTTPError as exc:
            channel.send(("http", exc.response.status_code))
        except ValueError:
            channel.send(("invalid", None))
        except Exception:
            channel.send(("error", None))
        else:
            channel.send(("ok", result))


class TransportCleanupError(RuntimeError):
    """The OS did not confirm HTTP child exit. Do not retry the request."""


def _reap_request(process, received):
    if received:
        process.join(0.2)
    for _ in range(2):
        if not process.is_alive():
            break
        process.kill()
        process.join(3)
    if process.is_alive():
        raise TransportCleanupError("Could not confirm local HTTP worker exit. Stop and check the system.")
    process.close()


def _interruptible_post(url, headers, payload, timeout, cancelled):
    """Only the calling worker starts, interrupts and reaps its HTTP child.

    Polling covers DNS, connect/TLS, upload, headers and response reads.
    Spawn and local result transfer are synchronous. The total HTTP deadline
    also bounds a peer that keeps sending bytes below the read timeout.
    """
    if cancelled():
        raise GenerationCancelled()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_request_process, args=(child, url, headers, payload, timeout))
    with parent, child:
        received = False
        process.start()
        try:
            child.close()
            deadline = time.monotonic() + 15
            while True:
                if cancelled():
                    raise GenerationCancelled()
                if time.monotonic() >= deadline:
                    raise requests.Timeout("Provider request timed out")
                if not parent.poll(0.025):
                    continue
                message = parent.recv()
                if cancelled():
                    raise GenerationCancelled()
                if message == "ready":
                    deadline = time.monotonic() + timeout
                    parent.send(True)
                    continue
                status, result = message
                received = True
                if status == "ok":
                    return result
                if status == "timeout":
                    raise requests.Timeout("Provider request timed out")
                if status == "http":
                    raise ProviderHTTPError(result)
                if status == "invalid":
                    raise ValueError("Invalid provider request or JSON response")
                raise requests.ConnectionError("Provider request failed")
        except EOFError:
            if cancelled():
                raise GenerationCancelled() from None
            raise requests.ConnectionError("HTTP worker exited without a result") from None
        finally:
            _reap_request(process, received)
            if cancelled():
                raise GenerationCancelled() from None


@dataclass
class ClientConfig:
    """Configuration for the API client."""
    base_url: str = "http://localhost:1234/v1"
    model: str = "qwen"
    api_key: Optional[str] = field(default=None, repr=False)
    api_key_env: Optional[str] = None
    timeout: int = 120
    temperature: float = 0.7
    max_tokens: Optional[int] = LEGACY_MAX_TOKENS
    provider_profile: str = "openai-compatible"
    reasoning_effort: Optional[str] = None
    reasoning_budget_tokens: Optional[int] = None

    def __post_init__(self):
        self.validate_execution_settings()
        if isinstance(self.api_key, str):
            self.api_key = self.api_key.strip() or None
        if self.api_key is None and self.api_key_env:
            env_value = os.environ.get(self.api_key_env)
            self.api_key = env_value.strip() or None if isinstance(env_value, str) else None
        if self.api_key is not None and any(
            ord(ch) < 0x20 or ord(ch) == 0x7F for ch in self.api_key
        ):
            raise InferenceSettingsError(
                "API key must not contain control characters or line breaks."
            )

    def validate_execution_settings(self):
        if self.provider_profile not in ("openai-compatible", "strata"):
            raise InferenceSettingsError("Select a supported provider request profile.")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise InferenceSettingsError("Maximum output tokens must be a positive whole number.")
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise InferenceSettingsError("Select a supported reasoning effort.")
        budget = self.reasoning_budget_tokens
        if budget is not None and (type(budget) is not int or budget < 0):
            raise InferenceSettingsError("Thinking budget must be a nonnegative whole number.")
        if self.provider_profile != "strata" and (
            self.max_tokens is None or self.reasoning_effort is not None or budget is not None
        ):
            raise InferenceSettingsError(
                "Reasoning overrides and provider-default output require the Strata profile. "
                "For a generic endpoint, use provider-default reasoning and an explicit output limit."
            )
        if budget:
            if self.reasoning_effort == "none":
                raise InferenceSettingsError("Use Provider Default for the thinking budget when reasoning is Off.")
            if self.max_tokens is not None and budget >= self.max_tokens:
                raise InferenceSettingsError("Set the thinking budget below the output limit to leave room for the answer.")


class ModelClient:
    """Client for OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: ClientConfig):
        self.config = config
        self.cancel_requested: Optional[Callable[[], bool]] = None
        self.base_url = config.base_url.rstrip("/")
        self.session = requests.Session()
        if config.api_key:
            self.session.headers["Authorization"] = f"Bearer {config.api_key}"
        self.session.headers["Content-Type"] = "application/json"

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[dict[str, str]] = None,
        *,
        cancel_requested: Optional[Callable[[], bool]] = None,
        _health_probe: bool = False,
    ) -> dict[str, Any]:
        """Call the chat completions endpoint."""
        self.config.validate_execution_settings()
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
        }
        limit = self.config.max_tokens if max_tokens is None else max_tokens
        if limit is not None:
            payload["max_tokens"] = limit
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        budget = None if _health_probe else self.config.reasoning_budget_tokens
        if budget is not None:
            if budget and limit is not None and budget >= limit:
                raise InferenceSettingsError("Set the thinking budget below this request's output limit.")
            payload["reasoning_budget_tokens"] = budget
        
        if response_format:
            payload["response_format"] = response_format
        
        cancelled = cancel_requested or self.cancel_requested
        try:
            if cancelled is None:
                return _post(self.session, url, payload, self.config.timeout)
            return _interruptible_post(url, dict(self.session.headers), payload,
                                       self.config.timeout, cancelled)
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else getattr(error, "status_code", None)
            if status in (400, 422):
                raise InferenceSettingsError(
                    f"Provider rejected the request (HTTP {status}). Check the selected model, "
                    "request profile, and inference limits. Try Provider Default for unsupported overrides."
                ) from None
            raise

    def extract_content(self, response: dict[str, Any]) -> str:
        """Extract the assistant's message content from a response."""
        choices = response.get("choices", [])
        if not choices:
            raise ValueError("No choices in response")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not content:
            raise ValueError("Empty content in response")
        return content

    def check_health(self) -> bool:
        """Check if the endpoint is reachable."""
        try:
            # Try a minimal request
            response = self.chat_completion(
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=5,
                _health_probe=True,
            )
            return bool(response.get("choices"))
        except (GenerationCancelled, TransportCleanupError, InferenceSettingsError):
            raise
        except Exception:
            return False
