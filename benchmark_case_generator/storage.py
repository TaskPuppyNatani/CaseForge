"""Private generation state and output persistence.

The generation writer uses nonblocking POSIX flock or Windows byte locks on
stable sidecar files next to both the state file and output directory. This
coordinates cooperating CaseForge processes on local filesystems that honor
advisory locks. Lock files are deliberately retained: unlinking one while a
process holds it can let another process lock a different inode.

After validation, reservation only arbitrates Stop. Until the private pending
journal is installed, a crash may leave hidden temporary files, never a
published prompt. Resume regenerates the missing slot. Atomic installation
of the synced journal commits the candidate for process-crash recovery.
Only final state replacement advances progress and removes the journal in
the same operation. Removing the redundant staging link is best effort.

Each case commit uses a journal entry in the private state. The state is
atomically replaced and synced before the Markdown output is published with an
exclusive same-filesystem hard link; state is then atomically replaced again
to mark the case committed and clear the journal. Recovery verifies a pending
output byte-for-byte before finalizing it. Both platforms fsync file contents
and close temporary files before replacement or linking. Linux additionally
fsyncs directories. On local Windows NTFS we support process-crash recovery
once the journal is installed, without a directory metadata flush or power-loss
guarantee. Use a private, access-controlled state directory on Windows (file
permissions inherit its ACL). Network and shared filesystems are unverified.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlsplit

if os.name == "nt":
    import msvcrt
else:
    try:
        import fcntl
    except ImportError:  # Keep non-writing operations available on other hosts.
        fcntl = None

from .models import CasePlan, GeneratedCase


class WriterLockError(RuntimeError):
    """The state/output pair is already owned by another writer."""


class StateRecoveryError(RuntimeError):
    """Private state or a pending case cannot be recovered safely."""


_RUN_STATUSES = {
    "generating",
    "retrying",
    "stopping",
    "stopped",
    "failed",
    "completed",
    "resuming",
}
_LIVE_RUN_STATUSES = {"generating", "retrying", "stopping", "resuming"}
_CREDENTIAL_SUFFIXES = (
    "api_key",
    "authorization",
    "credential",
    "credentials",
    "password",
    "secret",
    "bearer",
    "access_token",
    "refresh_token",
    "auth_token",
    "token",
)
_EXECUTION_SETTINGS = ("max_tokens", "reasoning_effort", "reasoning_budget_tokens")
_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh"}
_LEGACY_MAX_TOKENS = 4096


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        # The Windows CRT cannot open a directory for fsync. See module contract.
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json_replace(path: Path, data: dict) -> None:
    """Replace one JSON file using a synced temporary in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        # Keep one owner even if stream construction fails. Windows requires
        # the temporary handle closed before replacement or cleanup.
        try:
            if os.name != "nt":
                os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb", closefd=False) as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()
        raise


@contextmanager
def _lock_file(path: Path, *, create_parent=True) -> Iterator[None]:
    """Own a stable sidecar via an independent, non-inheritable descriptor."""
    if os.name != "nt" and fcntl is None:
        raise OSError("Generation requires Windows byte locks or POSIX flock support.")
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            if os.name == "nt":
                # Fresh descriptor stays at offset zero. Locking past EOF is valid.
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise WriterLockError(
                "Another CaseForge process is using this generation state or output folder."
            ) from error
        try:
            yield
        finally:
            if os.name == "nt":
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _output_path(output: "OutputManager | str | Path") -> Path:
    return output.output_dir if isinstance(output, OutputManager) else Path(output)


def _secret_free_fingerprint_config(config: dict) -> str:
    if not isinstance(config, dict):
        raise ValueError("Generation configuration must be an object")

    def inspect(value, path: str = "") -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                if not isinstance(key, str):
                    raise ValueError("Generation configuration keys must be text")
                normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
                if any(
                    normalized == suffix or normalized.endswith(f"_{suffix}")
                    for suffix in _CREDENTIAL_SUFFIXES
                ):
                    raise ValueError(
                        "Generation configuration contains a credential field; remove credentials before starting a run."
                    )
                inspect(nested, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                inspect(nested, f"{path}[{index}]")
        elif isinstance(value, str):
            endpoint_value = "url" in path.casefold() or "endpoint" in path.casefold()
            if "://" in value:
                try:
                    parsed = urlsplit(value)
                except ValueError as error:
                    raise ValueError("Generation endpoint URL is invalid") from error
                if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
                    raise ValueError("Generation endpoint URL must not contain user information")
            else:
                parsed = None
            if endpoint_value and ("?" in value or "#" in value):
                raise ValueError("Generation endpoint URL must not contain a query or fragment")
            if parsed is not None and ("?" in value or "#" in value):
                raise ValueError("Generation endpoint URL must not contain a query or fragment")

    inspect(config)
    try:
        canonical = json.dumps(
            config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Generation configuration must contain only JSON values") from error
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _execution_settings(config: dict) -> dict:
    """Return validated, effective request settings without benchmark fields."""
    if not isinstance(config, dict):
        raise ValueError("Generation configuration must be an object")
    max_tokens = config.get("max_tokens")
    if max_tokens is not None and (
        not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
    ):
        raise ValueError("max_tokens must be a positive integer or None")

    reasoning_effort = config.get("reasoning_effort")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or reasoning_effort not in _REASONING_EFFORTS
    ):
        raise ValueError("reasoning_effort must be none, low, medium, high, or xhigh")

    reasoning_budget = config.get("reasoning_budget_tokens")
    if reasoning_budget is not None and (
        not isinstance(reasoning_budget, int)
        or isinstance(reasoning_budget, bool)
        or reasoning_budget < 0
    ):
        raise ValueError("reasoning_budget_tokens must be a nonnegative integer")

    return {
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "reasoning_budget_tokens": reasoning_budget,
    }


def _run_fingerprints(config: dict) -> tuple[str, str, str, dict]:
    """Return exact, benchmark-only, and legacy-default hashes plus settings."""
    settings = _execution_settings(config)
    exact_fingerprint = _secret_free_fingerprint_config(config)
    benchmark_config = {key: value for key, value in config.items() if key not in _EXECUTION_SETTINGS}
    benchmark_fingerprint = _secret_free_fingerprint_config(benchmark_config)
    legacy_config = dict(benchmark_config, max_tokens=_LEGACY_MAX_TOKENS)
    legacy_fingerprint = _secret_free_fingerprint_config(legacy_config)
    return exact_fingerprint, benchmark_fingerprint, legacy_fingerprint, settings


def _validate_execution_history(run: dict) -> None:
    benchmark_fingerprint = run.get("benchmark_fingerprint")
    history = run.get("execution_history")
    has_fingerprint = "benchmark_fingerprint" in run
    has_history = "execution_history" in run
    if not has_fingerprint and not has_history:
        return  # Original schema: the full config fingerprint is the only proof.
    if (
        not has_fingerprint
        or not has_history
        or not isinstance(benchmark_fingerprint, str)
        or not re.fullmatch(r"[0-9a-f]{64}", benchmark_fingerprint)
        or not isinstance(history, list)
        or not history
    ):
        raise ValueError("execution provenance is malformed")

    previous_start = -1
    previous_settings = None
    for entry in history:
        if not isinstance(entry, dict) or set(entry) != {
            "start", "max_tokens", "reasoning_effort", "reasoning_budget_tokens"
        }:
            raise ValueError("execution history entry is malformed")
        start = entry["start"]
        max_tokens = entry["max_tokens"]
        effort = entry["reasoning_effort"]
        budget = entry["reasoning_budget_tokens"]
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or start < 0
            or start > len(run["completed"])
            or start < previous_start
            or (max_tokens is not None and (
                not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
            ))
            or (effort is not None and (
                not isinstance(effort, str) or effort not in _REASONING_EFFORTS
            ))
            or (budget is not None and (
                not isinstance(budget, int) or isinstance(budget, bool) or budget < 0
            ))
        ):
            raise ValueError("execution history entry is malformed")
        settings = {key: entry[key] for key in _EXECUTION_SETTINGS}
        if previous_settings == settings:
            raise ValueError("execution history contains an unchanged transition")
        previous_start = start
        previous_settings = settings
    if history[0]["start"] != 0:
        raise ValueError("execution history does not establish initial settings")


def _assess_run_compatibility(run: dict, fingerprints: tuple[str, str, str, dict]) -> dict:
    """Assess compatibility once for discovery and for a writer resume."""
    exact_fingerprint, benchmark_fingerprint, legacy_fingerprint, current_settings = fingerprints
    if "benchmark_fingerprint" in run:
        if run["benchmark_fingerprint"] != benchmark_fingerprint:
            return {
                "compatible": False,
                "execution_changed": False,
                "mismatch": "Match the original endpoint, output folder and non-execution generation settings.",
            }
        previous_settings = {key: run["execution_history"][-1][key] for key in _EXECUTION_SETTINGS}
    else:
        # Old records hashed every field. Permit a settings change only if the
        # caller can prove either the exact old config or the historical 4096
        # default with no reasoning settings.
        if exact_fingerprint == run["config_fingerprint"]:
            previous_settings = current_settings
        elif legacy_fingerprint == run["config_fingerprint"]:
            previous_settings = {
                "max_tokens": _LEGACY_MAX_TOKENS,
                "reasoning_effort": None,
                "reasoning_budget_tokens": None,
            }
        else:
            return {
                "compatible": False,
                "execution_changed": False,
                "mismatch": (
                    "Match the original endpoint, output folder and non-execution settings; "
                    "legacy execution settings cannot be verified."
                ),
            }
    return {
        "compatible": True,
        "execution_changed": previous_settings != current_settings,
        "previous_settings": previous_settings,
        "current_settings": current_settings,
        "benchmark_fingerprint": benchmark_fingerprint,
    }


def _execution_history_entry(start: int, settings: dict) -> dict:
    return {"start": start, **settings}


class GeneratorState:
    """Manages private ground truth, run metadata, and recoverable case commits."""

    def __init__(self, state_file: str):
        self.state_file = Path(state_file)
        self._data: dict = self._empty_data()
        self._loaded = False
        self._writer_output: Optional[OutputManager] = None

    @staticmethod
    def _empty_data() -> dict:
        return {
            "version": "1.0",
            "generated_at": None,
            "model_identifier": None,
            "cases": [],
        }

    def load(self) -> list[GeneratedCase]:
        """Load existing state; malformed state is an error, never an empty run."""
        if not self.state_file.exists():
            self._data = self._empty_data()
            self._loaded = False
            return []

        try:
            with self.state_file.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise StateRecoveryError(
                "Private generation state is unreadable or malformed; preserve the file and recover it before generating."
            ) from error

        if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
            raise StateRecoveryError(
                "Private generation state has an invalid structure; it was not reset."
            )
        cases: list[GeneratedCase] = []
        names: set[str] = set()
        try:
            for case_data in data["cases"]:
                if not isinstance(case_data, dict):
                    raise ValueError("case entry is not an object")
                case = GeneratedCase.from_dict(case_data)
                if not isinstance(case.filename, str) or not case.filename:
                    raise ValueError("case filename is invalid")
                if case.filename in names:
                    raise ValueError("case filename is duplicated")
                names.add(case.filename)
                cases.append(case)
            self._validate_run_records(data)
            if "pending_case" in data and data["pending_case"] is not None:
                if not isinstance(data["pending_case"], dict):
                    raise ValueError("pending case is not an object")
        except (KeyError, TypeError, ValueError) as error:
            raise StateRecoveryError(
                "Private generation state contains invalid case or run data; it was not reset."
            ) from error

        self._data = data
        self._loaded = True
        return cases

    @staticmethod
    def _validate_run_records(data: dict) -> None:
        runs = data.get("generation_runs", [])
        if not isinstance(runs, list):
            raise ValueError("generation_runs must be a list")
        ids: set[str] = set()
        case_names = {item.get("filename") for item in data["cases"]}
        assigned: set[str] = set()
        for run in runs:
            if not isinstance(run, dict):
                raise ValueError("run is not an object")
            run_id = run.get("run_id")
            total = run.get("total")
            completed = run.get("completed")
            status = run.get("status")
            fingerprint = run.get("config_fingerprint")
            if (
                not isinstance(run_id, str)
                or run.get("schema_version") != 1
                or not run_id
                or run_id in ids
                or not isinstance(total, int)
                or isinstance(total, bool)
                or total < 1
                or not isinstance(completed, list)
                or any(not isinstance(name, str) or not name for name in completed)
                or len(set(completed)) != len(completed)
                or len(completed) > total
                or (status == "completed" and len(completed) != total)
                or any(name not in case_names or name in assigned for name in completed)
                or status not in _RUN_STATUSES
                or not isinstance(fingerprint, str)
                or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
            ):
                raise ValueError("run metadata is malformed")
            _validate_execution_history(run)
            ids.add(run_id)
            assigned.update(completed)
        active_id = data.get("active_run_id")
        if active_id is not None and active_id not in ids:
            raise ValueError("active run is missing")
        if runs and active_id is None:
            raise ValueError("run history has no active run")

    @property
    def cases(self) -> list[GeneratedCase]:
        """Return committed private cases represented by the current state."""
        return [GeneratedCase.from_dict(item) for item in self._data.get("cases", [])]

    def save(self) -> None:
        """Atomically save state, locking the state boundary if needed."""
        if self._writer_output is not None:
            _atomic_json_replace(self.state_file, self._data)
            self._loaded = True
            return
        lock_path = self.state_file.with_name(f".{self.state_file.name}.caseforge.lock")
        with _lock_file(lock_path):
            _atomic_json_replace(self.state_file, self._data)
        self._loaded = True

    @contextmanager
    def _locked_output(self, output_manager, *, create_dirs=True):
        if self._writer_output is not None:
            raise RuntimeError("Generation writer context is not reentrant")
        output_dir = output_manager.output_dir
        lock_paths = {
            output_dir / ".caseforge.lock",
            self.state_file.with_name(f".{self.state_file.name}.caseforge.lock"),
        }
        with contextlib.ExitStack() as locks:
            for lock_path in sorted(lock_paths, key=lambda item: str(item.resolve())):
                locks.enter_context(_lock_file(lock_path, create_parent=create_dirs))
            yield

    @contextmanager
    def writer(self, output: "OutputManager | str | Path") -> Iterator["GeneratorState"]:
        """Own and recover the state/output pair for one generation session."""
        output_manager = output if isinstance(output, OutputManager) else OutputManager(str(output))
        with self._locked_output(output_manager):
            self._writer_output = output_manager
            try:
                self.load()
                output_manager.initialize()
                self._recover_pending_case(output_manager)
                self._recover_interrupted_run()
                yield self
            finally:
                self._writer_output = None

    def initialize(self, model_identifier: str) -> None:
        """Initialize state with model information without assigning legacy runs."""
        self._data["generated_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self._data["model_identifier"] = model_identifier
        self._loaded = True

    def add_case(self, case: GeneratedCase) -> None:
        """Add a legacy case record, rejecting duplicate filenames."""
        if any(item.get("filename") == case.filename for item in self._data["cases"]):
            raise ValueError("A case with this filename is already committed")
        self._data["cases"].append(case.to_dict())

    @property
    def case_count(self) -> int:
        return len(self._data.get("cases", []))

    @property
    def model_identifier(self) -> Optional[str]:
        return self._data.get("model_identifier")

    @property
    def active_run(self) -> Optional[dict]:
        run_id = self._data.get("active_run_id")
        for run in self._data.get("generation_runs", []):
            if run.get("run_id") == run_id:
                return dict(run, completed=list(run["completed"]))
        return None

    def inspect_incomplete_runs(self, output, config, model):
        """Check recovery and compatibility without publishing or saving state."""
        fingerprints = _run_fingerprints(config)
        if not output.output_dir.is_dir():
            self.load()
            if self._data.get("pending_case") or any(
                run["status"] != "completed" for run in self._data.get("generation_runs", [])
            ):
                raise StateRecoveryError("Select the original output folder to check saved batches.")
            return []
        if not self.state_file.parent.is_dir():
            return []
        with self._locked_output(output, create_dirs=False):
            self.load()
            self._recover_pending_case(output, inspect_only=True)
            pending = self._data.get("pending_case") or {}
            summaries = []
            for run in self._data.get("generation_runs", []):
                completed = len(run["completed"])
                if run["status"] == "completed":
                    continue
                recover_pending = run["run_id"] == pending.get("run_id")
                if completed == run["total"] and not recover_pending:
                    continue
                assessment = None
                if self.model_identifier not in (None, model):
                    reason = "Select the original model."
                else:
                    assessment = _assess_run_compatibility(run, fingerprints)
                    reason = assessment.get("mismatch", "")
                execution_changed = bool(
                    assessment
                    and assessment.get("compatible", False)
                    and assessment["execution_changed"]
                )
                summaries.append(dict(
                    run_id=run["run_id"], created_at=run.get("created_at"),
                    total=run["total"], completed=completed, status=run["status"],
                    interrupted=run["status"] in _LIVE_RUN_STATUSES,
                    pending=recover_pending, model=self.model_identifier, incompatibility=reason,
                    execution_changed=execution_changed,
                ))
            return summaries

    def begin_run(self, config: dict, count: int, resume: bool = False, *, run_id: Optional[str] = None) -> dict:
        """Create a run or resume its latest compatible incomplete batch."""
        self._require_writer()
        if self._data.get("pending_case") is not None:
            raise StateRecoveryError("Reopen the writer to recover the pending case first.")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("Generation case count must be a positive integer")
        fingerprints = _run_fingerprints(config)
        fingerprint, benchmark_fingerprint, _, current_settings = fingerprints
        if run_id is not None and not resume:
            raise ValueError("A run identifier can only be selected when resuming")
        run = self.active_run
        if run_id is not None:
            run = next((dict(item, completed=list(item["completed"])) for item in self._data.get("generation_runs", []) if item["run_id"] == run_id), None)
        if resume:
            if run is None:
                raise ValueError("There is no generation batch available to resume")
            assessment = _assess_run_compatibility(run, fingerprints)
            if not assessment["compatible"] or run["total"] != count:
                raise ValueError("Cannot resume this batch with a different generation configuration")
            if run["status"] == "completed":
                return run
            if "benchmark_fingerprint" not in run:
                run["benchmark_fingerprint"] = benchmark_fingerprint
                run["execution_history"] = [
                    _execution_history_entry(0, assessment["previous_settings"])
                ]
            if assessment["execution_changed"]:
                run["execution_history"].append(
                    _execution_history_entry(len(run["completed"]), current_settings)
                )
            self._data["active_run_id"] = run["run_id"]
            run["status"] = "resuming"
            self._replace_active_run(run)
        else:
            run = {
                "schema_version": 1,
                "run_id": str(uuid.uuid4()),
                "total": count,
                "completed": [],
                "status": "generating",
                "config_fingerprint": fingerprint,
                "benchmark_fingerprint": benchmark_fingerprint,
                "execution_history": [_execution_history_entry(0, current_settings)],
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            self._data.setdefault("generation_runs", []).append(run)
            self._data["active_run_id"] = run["run_id"]
        self.save()
        return dict(
            run,
            completed=list(run["completed"]),
            execution_changed=bool(resume and assessment["execution_changed"]),
        )

    def set_run_status(self, status: str) -> None:
        """Persist the active run lifecycle state."""
        self._require_writer()
        if self._data.get("pending_case") is not None:
            raise StateRecoveryError("Reopen the writer to recover the pending case first.")
        if status not in _RUN_STATUSES:
            raise ValueError(f"Unknown generation run status: {status}")
        run = self._active_run_mutable()
        run["status"] = status
        self.save()

    def commit_case(self, case: GeneratedCase, output: "OutputManager") -> GeneratedCase:
        """Journal and publish a validated case as one recoverable commit."""
        self._require_writer()
        if output.output_dir.resolve() != self._writer_output.output_dir.resolve():
            raise ValueError("Case output does not match the active generation writer")
        run = self._active_run_mutable()
        if self._data.get("pending_case") is not None:
            raise StateRecoveryError("Recover the pending transaction before committing another case.")
        if case.model_identifier != self.model_identifier:
            raise ValueError("Case model differs from private state")
        if any(item.get("filename") == case.filename for item in self._data["cases"]):
            raise ValueError("A case with this filename is already committed")
        if run["status"] not in {"generating", "retrying", "stopping", "resuming"}:
            raise ValueError("The active generation run cannot accept a case")
        if len(run["completed"]) >= run["total"]:
            raise ValueError("The active generation run already has all requested cases")
        if not isinstance(case.filename, str) or Path(case.filename).name != case.filename:
            raise ValueError("Case filename must be a single safe filename")
        if not case.filename.lower().endswith(".md"):
            raise ValueError("Case output filename must use the .md extension")
        if not isinstance(case.markdown_content, str):
            raise ValueError("A case must contain validated Markdown before it can be committed")
        target = output.output_dir / case.filename
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing case output: {case.filename}")

        markdown_hash = hashlib.sha256(case.markdown_content.encode("utf-8")).hexdigest()
        case.markdown_sha256 = markdown_hash
        transaction_id = str(uuid.uuid4())
        staged = output._stage_case(
            transaction_id, case.markdown_content.encode("utf-8")
        )
        pending = {
            "schema_version": 1,
            "transaction_id": transaction_id,
            "run_id": run["run_id"],
            "output_dir": str(output.output_dir.expanduser().resolve()),
            "filename": case.filename,
            "sha256": markdown_hash,
            "markdown": case.markdown_content,
            "case": case.to_dict(),
            "stage_file": staged["filename"],
            "stage_device": staged["device"],
            "stage_inode": staged["inode"],
        }
        self._install_snapshot(dict(self._data, pending_case=pending))
        self._publish_pending_case(pending, output)
        self._finalize_pending_case(pending)
        with contextlib.suppress(OSError):
            output._remove_stage(pending["stage_file"])
        output._record_published(case.filename)
        return case

    def _install_snapshot(self, snapshot: dict) -> None:
        """Expose only installed state, including on a post-replace sync error."""
        try:
            _atomic_json_replace(self.state_file, snapshot)
        except OSError:
            self.load()
            raise
        self._data = snapshot

    def ensure_model_compatible(self, active_model: str) -> None:
        """Reject resuming persisted cases with a different model identity."""
        persisted_model = self.model_identifier
        if persisted_model is not None and persisted_model != active_model:
            raise ValueError(
                "Cannot resume this generation state with a different model; "
                "start a new run for a different model."
            )

    def _require_writer(self) -> None:
        if self._writer_output is None:
            raise RuntimeError("This operation requires `with state.writer(output):`")

    def _active_run_mutable(self) -> dict:
        run_id = self._data.get("active_run_id")
        for run in self._data.get("generation_runs", []):
            if run.get("run_id") == run_id:
                return run
        raise ValueError("There is no active generation run")

    def _replace_active_run(self, replacement: dict) -> None:
        for index, run in enumerate(self._data.get("generation_runs", [])):
            if run.get("run_id") == replacement["run_id"]:
                self._data["generation_runs"][index] = replacement
                return
        raise ValueError("The active generation run is missing")

    def _recover_interrupted_run(self) -> None:
        run = self.active_run
        if run is None or run["status"] not in _LIVE_RUN_STATUSES:
            return
        status = "completed" if len(run["completed"]) == run["total"] else "stopped"
        self._active_run_mutable()["status"] = status
        self.save()

    def _recover_pending_case(self, output: "OutputManager", *, inspect_only=False) -> None:
        pending = self._data.get("pending_case")
        if pending is None:
            return
        try:
            if pending.get("schema_version") != 1:
                raise ValueError("unknown journal version")
            transaction_id = str(uuid.UUID(pending["transaction_id"]))
            filename = pending["filename"]
            run_id = pending["run_id"]
            if pending["output_dir"] != str(output.output_dir.expanduser().resolve()):
                raise StateRecoveryError(
                    "The pending case belongs to a different output folder; select the original folder to recover it."
                )
            markdown = pending["markdown"]
            expected_hash = pending["sha256"]
            case_data = pending["case"]
            if (not isinstance(filename, str) or Path(filename).name != filename or
                    any(char in filename for char in ("/", "\\", "\x00"))):
                raise ValueError("unsafe filename")
            if not filename.lower().endswith(".md") or not isinstance(markdown, str):
                raise ValueError("invalid output data")
            if not isinstance(expected_hash, str) or hashlib.sha256(markdown.encode("utf-8")).hexdigest() != expected_hash:
                raise ValueError("journal content hash mismatch")
            expected_stage_name = f".caseforge-stage-{transaction_id}.tmp"
            if pending["stage_file"] != expected_stage_name:
                raise ValueError("stage filename does not match transaction")
            if (
                not isinstance(pending["stage_device"], int)
                or isinstance(pending["stage_device"], bool)
                or not isinstance(pending["stage_inode"], int)
                or isinstance(pending["stage_inode"], bool)
            ):
                raise ValueError("stage identity is invalid")
            case = GeneratedCase.from_dict(case_data)
            if (
                case.filename != filename
                or case.markdown_content != markdown
                or case.markdown_sha256 != expected_hash
            ):
                raise ValueError("journal case does not match its output")
            run = next(
                (item for item in self._data.get("generation_runs", []) if item["run_id"] == run_id),
                None,
            )
            if run is None or run_id != self._data.get("active_run_id"):
                raise ValueError("journal run is not active")
            if run["status"] not in _LIVE_RUN_STATUSES or len(run["completed"]) >= run["total"]:
                raise ValueError("pending case has no available run slot")
            if case.model_identifier != self.model_identifier:
                raise ValueError("pending case model differs from private state")
            if filename in run["completed"]:
                raise ValueError("pending filename is already marked complete")
            if any(item.get("filename") == filename for item in self._data["cases"]):
                raise ValueError("pending filename is already committed")
            target = output.output_dir / filename
            stage = output.output_dir / pending["stage_file"]
            stage_identity = output._file_identity(stage)
            expected_stage_identity = (pending["stage_device"], pending["stage_inode"])
            if stage_identity is not None and stage_identity != expected_stage_identity:
                raise StateRecoveryError(
                    "Cannot recover a pending case because its staged file identity changed. Preserve all files and resolve manually."
                )
            target_identity = output._file_identity(target)
            if target_identity is not None:
                if target_identity != expected_stage_identity:
                    raise StateRecoveryError(
                        f"Cannot recover case {filename}: an output already exists without proof that this transaction created it. Preserve both and resolve the conflict manually."
                    )
                if target.read_bytes() != markdown.encode("utf-8"):
                    raise StateRecoveryError(
                        f"Cannot recover case {filename}: the staged output inode has unexpected contents. Preserve all files and resolve manually."
                    )
                # A crash may have occurred between link and directory sync.
                if not inspect_only:
                    _fsync_directory(output.output_dir)
            else:
                if stage_identity is not None and stage.read_bytes() != markdown.encode("utf-8"):
                    raise StateRecoveryError(
                        "Cannot recover a pending case because its staged bytes do not match the private journal. Preserve all files and resolve manually."
                    )
                if inspect_only:
                    return
                if stage_identity is None:
                    # The journal is present and the output is absent, so its
                    # exact validated bytes can be staged again safely.
                    staged = output._stage_case(transaction_id, markdown.encode("utf-8"))
                    pending["stage_device"] = staged["device"]
                    pending["stage_inode"] = staged["inode"]
                    self.save()
                self._publish_pending_case(pending, output)
            if inspect_only:
                return
            self._finalize_pending_case(pending)
            with contextlib.suppress(OSError):
                output._remove_stage(pending["stage_file"])
            output._record_published(filename)
        except StateRecoveryError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise StateRecoveryError(
                "A pending case transaction is invalid or ambiguous; preserve the private state and outputs for recovery."
            ) from error

    @staticmethod
    def _publish_pending_case(pending: dict, output: "OutputManager") -> None:
        filename = pending["filename"]
        stage = pending["stage_file"]
        output._publish_stage(
            stage,
            filename,
            (pending["stage_device"], pending["stage_inode"]),
        )

    def _finalize_pending_case(self, pending: dict) -> None:
        case = GeneratedCase.from_dict(pending["case"])
        run = next(
            (item for item in self._data.get("generation_runs", []) if item["run_id"] == pending["run_id"]),
            None,
        )
        if run is None:
            raise StateRecoveryError("Pending case refers to a missing generation run")
        if case.filename in run["completed"]:
            raise StateRecoveryError("Pending case is already marked complete")
        if any(item.get("filename") == case.filename for item in self._data["cases"]):
            raise StateRecoveryError("Pending case is already committed")
        completed = [*run["completed"], case.filename]
        if len(completed) > run["total"]:
            raise StateRecoveryError("Pending case exceeds the generation run's requested count")
        updated = dict(run, completed=completed)
        if len(completed) == run["total"]:
            updated["status"] = "completed"
        snapshot = dict(self._data, cases=[*self._data["cases"], case.to_dict()])
        snapshot["generation_runs"] = [
            updated if item is run else item for item in self._data["generation_runs"]
        ]
        del snapshot["pending_case"]
        self._install_snapshot(snapshot)


class OutputManager:
    """Manages output directory and exclusive Markdown file publication."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self._next_index: int = 1
        self._existing_files: set[str] = set()

    def initialize(self) -> None:
        """Create output directory and scan numbered Markdown files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing: list[int] = []
        markdown_files = list(self.output_dir.glob("*.md"))
        self._existing_files = {path.name for path in markdown_files}
        for path in markdown_files:
            stem = path.stem
            if "_" in stem:
                try:
                    existing.append(int(stem.split("_")[0]))
                except ValueError:
                    pass
        self._next_index = max(existing, default=0) + 1

    def get_next_filename(self, name_hint: str) -> str:
        """Generate the next numbered filename."""
        safe_name = "".join(c for c in name_hint if c.isalnum() or c in " -_").strip()
        safe_name = safe_name.replace(" ", "_").lower()[:30]
        if not safe_name:
            safe_name = "case"
        return f"{self._next_index:03d}_{safe_name}.md"

    def write_case(self, filename: str, content: str) -> str:
        """Write a Markdown file without replacement and return its SHA-256."""
        if not isinstance(content, str):
            raise TypeError("Case content must be text")
        with _lock_file(self.output_dir / ".caseforge.lock"):
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            transaction_id = str(uuid.uuid4())
            staged = self._stage_case(transaction_id, content.encode("utf-8"))
            self._publish_stage(
                staged["filename"], filename, (staged["device"], staged["inode"])
            )
            with contextlib.suppress(OSError):
                self._remove_stage(staged["filename"])
            self._record_published(filename)
            return digest

    def _stage_case(self, transaction_id: str, content: bytes) -> dict:
        if str(uuid.UUID(transaction_id)) != transaction_id:
            raise ValueError("Invalid output transaction identifier")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stage_name = f".caseforge-stage-{transaction_id}.tmp"
        stage = self.output_dir / stage_name
        with stage.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            file_stat = os.fstat(stream.fileno())
        _fsync_directory(self.output_dir)
        return {"filename": stage_name, "device": file_stat.st_dev, "inode": file_stat.st_ino}

    @staticmethod
    def _file_identity(path: Path) -> Optional[tuple[int, int]]:
        try:
            file_stat = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(file_stat.st_mode):
            raise StateRecoveryError(f"Expected a regular file at {path.name}")
        return file_stat.st_dev, file_stat.st_ino

    def _publish_stage(
        self, stage_name: str, filename: str, identity: tuple[int, int]
    ) -> None:
        if not filename or filename in {".", ".."} or Path(filename).name != filename or "/" in filename or "\\" in filename or "\x00" in filename:
            raise ValueError("Output filename must be a single safe filename")
        stage = self.output_dir / stage_name
        if self._file_identity(stage) != identity:
            raise StateRecoveryError("Staged output identity does not match its transaction")
        destination = self.output_dir / filename
        os.link(stage, destination)  # Atomic, exclusive: never replaces a target.
        _fsync_directory(self.output_dir)

    def _remove_stage(self, stage_name: str) -> None:
        stage = self.output_dir / stage_name
        try:
            stage.unlink()
        except FileNotFoundError:
            return
        _fsync_directory(self.output_dir)

    def _record_published(self, filename: str) -> None:
        self._existing_files.add(filename)
        match = re.match(r"^(\d+)_", filename)
        if match:
            self._next_index = max(self._next_index, int(match.group(1)) + 1)

    def file_exists(self, filename: str) -> bool:
        """Check whether a named output exists on disk or in the current scan."""
        return filename in self._existing_files or (self.output_dir / filename).exists()
