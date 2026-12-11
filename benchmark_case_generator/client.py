"""OpenAI-compatible client for Qwen models."""

import os
import multiprocessing
import time
from collections.abc import Callable
from typing import Optional, Any
from dataclasses import dataclass

import requests

from .lifecycle import GenerationCancelled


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
                    raise requests.HTTPError(f"Provider returned HTTP {result}")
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
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    timeout: int = 120
    temperature: float = 0.7
    max_tokens: int = 4096

    def __post_init__(self):
        if self.api_key is None and self.api_key_env:
            self.api_key = os.environ.get(self.api_key_env)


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
    ) -> dict[str, Any]:
        """Call the chat completions endpoint."""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
            "max_tokens": (
                self.config.max_tokens if max_tokens is None else max_tokens
            ),
        }
        
        if response_format:
            payload["response_format"] = response_format
        
        cancelled = cancel_requested or self.cancel_requested
        if cancelled is None:
            return _post(self.session, url, payload, self.config.timeout)
        return _interruptible_post(url, dict(self.session.headers), payload,
                                   self.config.timeout, cancelled)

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
            )
            return bool(response.get("choices"))
        except (GenerationCancelled, TransportCleanupError):
            raise
        except Exception:
            return False
