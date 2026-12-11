"""Tests for the model client."""

import pytest
from unittest.mock import Mock, patch, MagicMock
import json
import multiprocessing
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

from benchmark_case_generator.client import (
    ClientConfig,
    InferenceSettingsError,
    LEGACY_MAX_TOKENS,
    ModelClient,
    TransportCleanupError,
    _reap_request,
)
from benchmark_case_generator.lifecycle import GenerationCancelled


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    entered = threading.Event()
    disconnected = threading.Event()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle(self):
            self.request.settimeout(6)
            if self.server.phase == "tls":
                self.request.recv(1)
                self.wait_for_disconnect()
            else:
                super().handle()

        def wait_for_disconnect(self):
            entered.set()
            try:
                while self.request.recv(65536):
                    pass
            except ConnectionResetError:
                pass
            disconnected.set()

        def do_POST(self):
            if self.server.phase == "upload":
                entered.set()
                if not self.server.drain.wait(6):
                    return
                self.wait_for_disconnect()
                return
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, data, self.headers.get("Authorization") == "Bearer synthetic"))
            if self.server.phase == "headers" or (self.server.phase == "plan" and len(calls) > 1):
                self.wait_for_disconnect()
                return
            body = b'{"choices":[{"message":{"content":"ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.server.phase == "body":
                self.wfile.write(body[:8])
                self.wait_for_disconnect()
            else:
                self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.phase = "normal"
        server.drain = threading.Event()
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server, entered, disconnected, calls
        finally:
            server.drain.set()
            server.shutdown()
            thread.join(2)
            assert not thread.is_alive()


@pytest.mark.parametrize("phase", ["headers", "body", "tls", "upload"])
def test_stop_disconnects_owned_post(provider, phase):
    server, entered, disconnected, calls = provider
    server.phase = phase
    url = f"http://127.0.0.1:{server.server_port}/custom/v1"
    config = ClientConfig(base_url=url.replace("http:", "https:") if phase == "tls" else url,
                          api_key="synthetic", timeout=10)
    client = ModelClient(config)
    stop = threading.Event()
    outcomes = []
    children = set(multiprocessing.active_children())
    messages = [{"role": "user", "content": "x" * (12_000_000 if phase == "upload" else 1)}]

    def run():
        try:
            client.chat_completion(messages, cancel_requested=stop.is_set)
        except Exception as exc:
            outcomes.append(type(exc))

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert entered.wait(10)
        start = time.monotonic()
        stop.set()
        worker.join(3)
        elapsed = time.monotonic() - start
        print(f"{phase} Stop to local worker exit: {elapsed * 1000:.2f} ms")
        assert not worker.is_alive()
        assert outcomes == [GenerationCancelled]
        assert not set(multiprocessing.active_children()) - children
    finally:
        stop.set()
        server.drain.set()
        worker.join(4)
    assert disconnected.wait(4)
    server.phase = "normal"
    config.base_url = url
    next_client = ModelClient(config)
    result = next_client.chat_completion([], response_format={"type": "json_object"},
                                         cancel_requested=lambda: False)
    assert next_client.extract_content(result) == "ok"
    path, payload, authenticated = calls[-1]
    assert path == "/custom/v1/chat/completions" and authenticated
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["model"] == config.model and "stream" not in payload


def test_delayed_child_exit_is_reaped_before_close():
    child = Mock()
    child.is_alive.side_effect = [True, True, False]
    _reap_request(child, False)
    assert child.kill.call_count == child.join.call_count == 2
    child.close.assert_called_once()

    stuck = Mock()
    stuck.is_alive.return_value = True
    with pytest.raises(TransportCleanupError):
        _reap_request(stuck, False)
    stuck.close.assert_not_called()


def test_stop_during_startup_prevents_post(provider, monkeypatch):
    server, entered, disconnected, calls = provider
    client = ModelClient(ClientConfig(base_url=f"http://127.0.0.1:{server.server_port}"))
    stop = threading.Event()
    process_type = multiprocessing.get_context("spawn").Process
    start = process_type.start

    def start_then_stop(process):
        start(process)
        stop.set()

    monkeypatch.setattr(process_type, "start", start_then_stop)
    with pytest.raises(GenerationCancelled):
        client.chat_completion([], cancel_requested=stop.is_set)
    assert not calls


def test_timeout_disconnects_local_request(provider):
    server, entered, disconnected, calls = provider
    server.phase = "headers"
    client = ModelClient(ClientConfig(base_url=f"http://127.0.0.1:{server.server_port}", timeout=0.5))
    with pytest.raises(requests.Timeout):
        client.chat_completion([], cancel_requested=lambda: False)
    assert entered.is_set() and disconnected.wait(3) and len(calls) == 1


def test_strata_execution_overrides_are_sent_through_authenticated_child(provider):
    server, _entered, _disconnected, calls = provider
    config = ClientConfig(
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        api_key="synthetic",
        provider_profile="strata",
        reasoning_effort="medium",
        reasoning_budget_tokens=0,
        max_tokens=777,
    )

    result = ModelClient(config).chat_completion(
        [{"role": "user", "content": "synthetic request"}],
        cancel_requested=lambda: False,
    )

    assert result["choices"]
    path, payload, authenticated = calls[-1]
    assert path == "/v1/chat/completions"
    assert authenticated
    assert payload["max_tokens"] == 777
    assert payload["reasoning_effort"] == "medium"
    assert payload["reasoning_budget_tokens"] == 0


@pytest.mark.parametrize("kind", ["plan", "pack", "tester"])
def test_real_qthread_stop_reaps_transport(qapp, provider, tmp_path, kind):
    from benchmark_case_generator import gui
    from benchmark_case_generator.models import Difficulty, ExpectedConclusion
    from benchmark_case_generator.case_packs import build_contested_claims_pack

    server, entered, disconnected, calls = provider
    server.phase = "plan" if kind == "plan" else "headers"
    config = ClientConfig(base_url=f"http://127.0.0.1:{server.server_port}/v1", timeout=10)
    events = []
    if kind == "plan":
        worker = gui.GenerationWorker(config, str(tmp_path / "output"), str(tmp_path / "state.json"),
                                      2, ["Python"], [Difficulty.MEDIUM], {ExpectedConclusion.BUG: 1}, 3)
        worker.generation_stopped.connect(lambda: events.append("stopped"))
    elif kind == "pack":
        worker = gui.EvaluationPackWorker(config, build_contested_claims_pack(), 3)
        worker.cancelled.connect(lambda: events.append("stopped"))
    else:
        worker = gui.ConnectionTester(config)
        worker.failure.connect(lambda _: events.append("failed"))
        worker.success.connect(lambda _: events.append("success"))
    if kind != "tester":
        worker.error_occurred.connect(lambda _: events.append("failed"))
        worker.generation_complete.connect(lambda _: events.append("completed"))
    worker.start()
    try:
        assert entered.wait(10)
        start = time.monotonic()
        worker.stop()
        worker.stop()
        assert worker.wait(3000)
        print(f"{kind} Stop to QThread exit: {(time.monotonic()-start)*1000:.2f} ms")
    finally:
        worker.stop()
        worker.wait(12000)
    qapp.processEvents()
    assert disconnected.wait(3)
    assert len(calls) == (2 if kind == "plan" else 1)
    assert events == ([] if kind == "tester" else ["stopped"])
    if kind == "plan":
        state = json.loads((tmp_path / "state.json").read_bytes())
        assert state["generation_runs"][0]["status"] == "stopped"
        assert not state["cases"] and not list(tmp_path.rglob("*.md"))


class TestClientConfig:
    def test_default_values(self):
        config = ClientConfig()
        
        assert config.base_url == "http://localhost:1234/v1"
        assert config.model == "qwen"
        assert config.api_key is None
        assert config.timeout == 120
        assert config.max_tokens == LEGACY_MAX_TOKENS == 4096
        assert config.provider_profile == "openai-compatible"
        assert config.reasoning_effort is None
        assert config.reasoning_budget_tokens is None

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"max_tokens": None}, id="provider-default-output"),
            pytest.param({"reasoning_effort": "low"}, id="reasoning-effort"),
            pytest.param({"reasoning_budget_tokens": 0}, id="thinking-budget"),
        ],
    )
    def test_generic_profile_rejects_strata_only_options(self, overrides):
        with pytest.raises(InferenceSettingsError, match="Strata profile"):
            ClientConfig(**overrides)

    def test_strata_profile_accepts_omitted_overrides_and_zero_budget(self):
        config = ClientConfig(provider_profile="strata", max_tokens=None)
        assert config.reasoning_effort is None
        assert config.reasoning_budget_tokens is None

        zero_budget = ClientConfig(
            provider_profile="strata",
            reasoning_effort="none",
            reasoning_budget_tokens=0,
            max_tokens=None,
        )
        assert zero_budget.reasoning_budget_tokens == 0
    
    def test_api_key_from_env(self):
        with patch.dict("os.environ", {"TEST_API_KEY": "secret123"}):
            config = ClientConfig(api_key_env="TEST_API_KEY")
            assert config.api_key == "secret123"
    
    def test_explicit_api_key_overrides_env(self):
        with patch.dict("os.environ", {"TEST_API_KEY": "env_secret"}):
            config = ClientConfig(api_key="explicit_secret", api_key_env="TEST_API_KEY")
            assert config.api_key == "explicit_secret"


class TestModelClient:
    def test_health_does_not_send_generation_budget_with_five_token_probe(self, mock_session):
        client = ModelClient(ClientConfig(provider_profile="strata", reasoning_budget_tokens=512))
        mock_session.post.return_value.json.return_value = {"choices": [{}]}
        assert client.check_health()
        payload = mock_session.post.call_args.kwargs["json"]
        assert payload["max_tokens"] == 5
        assert "reasoning_budget_tokens" not in payload

    def test_shorter_request_limit_rejects_incompatible_budget_without_request(self, mock_session):
        client = ModelClient(ClientConfig(provider_profile="strata", reasoning_budget_tokens=1024))
        with pytest.raises(InferenceSettingsError, match="this request's output limit"):
            client.chat_completion([], max_tokens=1024)
        mock_session.post.assert_not_called()

    @pytest.fixture
    def mock_session_class(self):
        with patch("benchmark_case_generator.client.requests.Session") as mock:
            # Create a proper mock session that supports header assignment
            session_instance = Mock()
            session_instance.headers = {}
            mock.return_value = session_instance
            yield mock
    
    @pytest.fixture
    def mock_session(self, mock_session_class):
        yield mock_session_class.return_value
    
    def test_initialization_without_api_key(self):
        config = ClientConfig()
        client = ModelClient(config)
        
        assert client.base_url == "http://localhost:1234/v1"
        assert "Authorization" not in client.session.headers
    
    def test_initialization_with_api_key(self):
        config = ClientConfig(api_key="test_key")
        client = ModelClient(config)
        
        assert client.session.headers.get("Authorization") == "Bearer test_key"
    
    def test_chat_completion_sends_correct_payload(self, mock_session):
        config = ClientConfig()
        client = ModelClient(config)
        
        mock_response = Mock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Test response"}}]
        }
        mock_session.post.return_value = mock_response
        
        messages = [{"role": "user", "content": "Hello"}]
        response = client.chat_completion(messages)
        
        # Verify request was made
        mock_session.post.assert_called_once()
        call_args = mock_session.post.call_args
        
        # Check URL
        assert call_args[0][0] == "http://localhost:1234/v1/chat/completions"
        
        # Check payload
        payload = call_args[1]["json"]
        assert payload["model"] == "qwen"
        assert payload["messages"] == messages
        assert payload["temperature"] == config.temperature
        assert payload["max_tokens"] == config.max_tokens
    
    def test_chat_completion_with_custom_params(self, mock_session):
        config = ClientConfig()
        client = ModelClient(config)
        
        mock_response = Mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_session.post.return_value = mock_response
        
        client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.9,
            max_tokens=100,
        )
        
        payload = mock_session.post.call_args[1]["json"]
        assert payload["temperature"] == 0.9
        assert payload["max_tokens"] == 100

    def test_optional_numeric_values_preserve_explicit_zero(self, mock_session):
        config = ClientConfig(temperature=0.7, max_tokens=4096)
        client = ModelClient(config)
        mock_response = Mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_session.post.return_value = mock_response

        client.chat_completion(
            messages=[{"role": "user", "content": "Deterministic"}],
            temperature=0.0,
            max_tokens=0,
        )

        payload = mock_session.post.call_args[1]["json"]
        assert payload["temperature"] == 0.0
        assert payload["max_tokens"] == 0

    def test_strata_omitted_overrides_are_absent_and_zero_budget_is_preserved(self, mock_session):
        config = ClientConfig(provider_profile="strata", max_tokens=None)
        client = ModelClient(config)
        mock_response = Mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_session.post.return_value = mock_response

        client.chat_completion([{"role": "user", "content": "Defaults"}])

        payload = mock_session.post.call_args[1]["json"]
        assert "max_tokens" not in payload
        assert "reasoning_effort" not in payload
        assert "reasoning_budget_tokens" not in payload

        config.reasoning_effort = "none"
        config.reasoning_budget_tokens = 0
        client.chat_completion([{"role": "user", "content": "No reasoning"}])

        payload = mock_session.post.call_args[1]["json"]
        assert "max_tokens" not in payload
        assert payload["reasoning_effort"] == "none"
        assert payload["reasoning_budget_tokens"] == 0

    @pytest.mark.parametrize("status", [400, 422])
    def test_provider_rejection_is_sanitized(self, mock_session, status):
        secret = "synthetic-private-key"
        mock_session.post.side_effect = requests.HTTPError(
            f"provider body leaked {secret}", response=Mock(status_code=status)
        )
        client = ModelClient(ClientConfig(api_key=secret))

        with pytest.raises(InferenceSettingsError) as exc_info:
            client.chat_completion([{"role": "user", "content": "Hello"}])

        assert f"HTTP {status}" in str(exc_info.value)
        assert secret not in str(exc_info.value)
        assert "provider body" not in str(exc_info.value)
    
    def test_chat_completion_with_response_format(self, mock_session):
        config = ClientConfig()
        client = ModelClient(config)
        
        mock_response = Mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_session.post.return_value = mock_response
        
        client.chat_completion(
            messages=[{"role": "user", "content": "JSON please"}],
            response_format={"type": "json_object"},
        )
        
        payload = mock_session.post.call_args[1]["json"]
        assert payload["response_format"] == {"type": "json_object"}
    
    def test_extract_content_success(self):
        config = ClientConfig()
        client = ModelClient(config)
        
        response = {
            "choices": [
                {"message": {"content": "Hello, world!"}}
            ]
        }
        
        content = client.extract_content(response)
        assert content == "Hello, world!"
    
    def test_extract_content_no_choices(self):
        config = ClientConfig()
        client = ModelClient(config)
        
        response = {"choices": []}
        
        with pytest.raises(ValueError, match="No choices"):
            client.extract_content(response)
    
    def test_extract_content_empty_message(self):
        config = ClientConfig()
        client = ModelClient(config)
        
        response = {"choices": [{"message": {}}]}
        
        with pytest.raises(ValueError, match="Empty content"):
            client.extract_content(response)
    
    def test_check_health_success(self, mock_session):
        config = ClientConfig()
        client = ModelClient(config)
        
        mock_response = Mock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}
        mock_session.post.return_value = mock_response
        
        assert client.check_health() is True
    
    def test_check_health_failure(self, mock_session):
        config = ClientConfig()
        client = ModelClient(config)
        
        mock_session.post.side_effect = Exception("Connection error")
        
        assert client.check_health() is False
    
    def test_base_url_trailing_slash_handling(self):
        config = ClientConfig(base_url="http://example.com/v1/")
        client = ModelClient(config)
        
        assert client.base_url == "http://example.com/v1"
