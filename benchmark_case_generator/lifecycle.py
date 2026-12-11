"""Thread-safe cancellation primitives for generation workflows."""

from __future__ import annotations

from threading import Event, Lock


class GenerationCancelled(Exception):
    """Raised when a generation stop request wins before an operation starts."""


class GenerationFailed(RuntimeError):
    """Raised when a required case cannot be generated within its retry budget."""


class GenerationCommitError(RuntimeError):
    """Raised when a reserved case commit cannot be completed safely."""


class GenerationControl:
    """Serialize Stop against request admission and publication reservation.

    ``admit_request`` and ``begin_commit`` are short admission boundaries. If
    either wins the lock before ``request_stop``, that operation has already
    started for lifecycle purposes and must unwind or finish safely. Once
    ``request_stop`` returns, neither boundary admits further work.

    This does not interrupt an HTTP request that was admitted before stop.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._stop_requested = Event()

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested.is_set()

    def request_stop(self) -> None:
        """Request cooperative cancellation; safe to call repeatedly."""

        with self._lock:
            self._stop_requested.set()

    def check(self) -> None:
        """Raise if cancellation has been requested."""

        if self._stop_requested.is_set():
            raise GenerationCancelled("Generation stopped by user")

    def admit_request(self) -> None:
        """Admit one provider request unless stop already won the boundary."""

        with self._lock:
            self.check()

    def begin_commit(self) -> None:
        """Reserve publication of a validated candidate against Stop only.

        This lock never covers I/O. A later Stop cannot revoke permission,
        but a crash before journal installation leaves the slot uncommitted.
        """

        with self._lock:
            self.check()
