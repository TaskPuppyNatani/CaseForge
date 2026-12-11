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
    """Linearize stop requests against provider admission and case commitment.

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
        """Reserve the durable case commit unless stop already won the boundary.

        The storage transaction must run to completion after this method
        returns. A later stop request cannot revoke a reserved commit.
        """

        with self._lock:
            self.check()
