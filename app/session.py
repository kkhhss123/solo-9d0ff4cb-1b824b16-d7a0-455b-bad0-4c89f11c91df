"""Generation session: ordered token buffer + cumulative-ack sliding window.

State machine per session:

    running  --(unacked == window)-->  paused  --(ack frees space)-->  running
    running  --(generated == max_tokens)-->  completed

The token limit (``max_tokens``) can be adjusted at runtime via
:meth:`Session.set_max_tokens`.  Lowering it truncates tokens that were
generated but have never been returned; raising it reopens a previously
completed session.  In every case the surviving stream is byte-for-byte
identical to generating straight from the prompt up to the final limit,
because the deterministic model stream is rebuilt and replayed up to the
kept prefix whenever tokens are trimmed.

Sequence numbers are 1-based.  For each session we track:

    generated_seq  highest token produced by the model (== len(buffer))
    returned_seq   highest token ever included in a read response
    acked_seq      cumulative position confirmed by the client

Invariants:  acked_seq <= returned_seq <= generated_seq <= max_tokens
             generated_seq - acked_seq <= window   (enforced by pausing)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .model import TinyMarkov, TokenStream


class AckOutOfRange(Exception):
    """Client tried to acknowledge beyond what has been returned."""

    def __init__(self, upto_seq: int, returned_seq: int) -> None:
        self.upto_seq = upto_seq
        self.returned_seq = returned_seq
        super().__init__(
            f"cannot ack up to {upto_seq}: only {returned_seq} tokens returned so far"
        )


class LimitBelowReturned(Exception):
    """Client tried to lower the token limit past already returned tokens."""

    def __init__(self, new_limit: int, returned_seq: int) -> None:
        self.new_limit = new_limit
        self.returned_seq = returned_seq
        super().__init__(
            f"cannot lower max_tokens to {new_limit}: {returned_seq} tokens have "
            "already been returned"
        )


class Session:
    def __init__(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int,
        window: int,
        token_delay: float,
        model: TinyMarkov,
    ) -> None:
        self.request_id = request_id
        self.prompt = prompt
        # Current adjustable limit and the limit given at creation time.
        # The latter keeps idempotent re-attach semantics stable after
        # the limit has been adjusted at runtime.
        self.max_tokens = max_tokens
        self.original_max_tokens = max_tokens
        self.window = window
        self.created_at = time.time()
        self._tokens: list[str] = []  # seq = index + 1
        self._acked = 0
        self._returned = 0
        self._done = False
        self._closed = False
        self._token_delay = token_delay
        self._model = model
        self._stream: TokenStream = model.stream(prompt)
        self._cond = asyncio.Condition()
        # The task stays alive for the whole session lifecycle, including
        # while completed, so raising the limit later can resume generation.
        self._task = asyncio.create_task(self._generate(), name=f"gen:{request_id}")

    # ---- derived state -------------------------------------------------

    @property
    def generated_seq(self) -> int:
        return len(self._tokens)

    @property
    def returned_seq(self) -> int:
        return self._returned

    @property
    def acked_seq(self) -> int:
        return self._acked

    @property
    def unacked(self) -> int:
        return self.generated_seq - self._acked

    @property
    def done(self) -> bool:
        return self._done

    @property
    def status(self) -> str:
        if self._done:
            return "completed"
        if self.unacked >= self.window:
            return "paused"
        return "running"

    def state(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "max_unacked": self.window,
            "generated_seq": self.generated_seq,
            "returned_seq": self.returned_seq,
            "acked_seq": self.acked_seq,
            "unacked": self.unacked,
            "done": self.done,
        }

    # ---- generation loop ------------------------------------------------

    def _has_work(self) -> bool:
        """True when the generator may append another token right now."""
        return (
            not self._closed
            and not self._done
            and self.generated_seq < self.max_tokens
            and self.unacked < self.window
        )

    async def _generate(self) -> None:
        try:
            while not self._closed:
                async with self._cond:
                    # Park here while paused (window full), completed at the
                    # current limit, or trimmed to it.  Any state change
                    # (ack / limit adjustment / close) notifies us again.
                    await self._cond.wait_for(self._has_work)
                    self._tokens.append(self._stream.next_token())
                    if self.generated_seq >= self.max_tokens:
                        self._done = True
                    self._cond.notify_all()
                if self._token_delay:
                    await asyncio.sleep(self._token_delay)
                else:
                    await asyncio.sleep(0)  # stay a fair asyncio citizen
        except asyncio.CancelledError:
            raise

    def _restore_stream(self, prefix_len: int) -> None:
        """Rebuild the deterministic stream and replay ``prefix_len`` tokens.

        After trimming the buffer, replaying the kept prefix puts the RNG
        in exactly the state it would have reached if the prompt had been
        generated straight to the new limit, so continuation tokens and
        sequence numbers stay identical to a from-scratch run.
        """
        self._stream = self._model.stream(self.prompt)
        for _ in range(prefix_len):
            self._stream.next_token()

    # ---- client operations ----------------------------------------------

    async def read(self, wait: float = 0.0) -> dict[str, Any]:
        """Return tokens from the first unacknowledged position.

        With wait > 0, long-poll until at least one unacknowledged token is
        available (or generation finished), up to `wait` seconds.
        """
        async with self._cond:
            if wait > 0 and self.generated_seq == self._acked and not self._done:
                try:
                    await asyncio.wait_for(
                        self._cond.wait_for(
                            lambda: self.generated_seq > self._acked or self._done
                        ),
                        timeout=wait,
                    )
                except TimeoutError:
                    pass
            start = self._acked + 1
            end = self.generated_seq
            if end > self._returned:
                self._returned = end
            tokens = [
                {"seq": seq, "text": self._tokens[seq - 1]}
                for seq in range(start, end + 1)
            ]
            return {
                "request_id": self.request_id,
                "status": self.status,
                "done": self._done,
                "start_seq": start,
                "end_seq": end,
                "tokens": tokens,
            }

    async def ack(self, upto_seq: int) -> dict[str, Any]:
        """Cumulatively acknowledge all tokens up to `upto_seq`.

        Duplicate or stale acks are accepted as no-ops; acks beyond the
        returned range are rejected with AckOutOfRange.
        """
        async with self._cond:
            if upto_seq > self._returned:
                raise AckOutOfRange(upto_seq, self._returned)
            if upto_seq > self._acked:
                self._acked = upto_seq
                self._cond.notify_all()  # wake the generator if it was paused
            return {
                "request_id": self.request_id,
                "acked_seq": self._acked,
                "status": self.status,
                "unacked": self.unacked,
                "done": self._done,
            }

    async def set_max_tokens(self, new_limit: int) -> dict[str, Any]:
        """Adjust the generation limit while a session is in flight.

        * ``new_limit < returned_seq`` -> :class:`LimitBelowReturned`; the
          previous limit and all progress are left untouched.
        * Lowering above ``returned_seq`` immediately removes tokens that
          were generated but have never been returned; completion takes
          effect at once when the new limit is reached.
        * Raising reopens a completed session; the original ack window
          still gates further generation.
        """
        async with self._cond:
            if new_limit < self._returned:
                raise LimitBelowReturned(new_limit, self._returned)

            if new_limit < self.generated_seq:
                # Trim the unreturned overshoot; returned tokens (seq <=
                # returned_seq) are always within the new limit by the
                # check above, so no client-visible sequence can disappear.
                keep = new_limit
                del self._tokens[keep:]
                self._restore_stream(keep)
            elif new_limit > self.max_tokens and self._done:
                # Reopen a finished session so the parked generator resumes.
                self._done = False

            self.max_tokens = new_limit
            if self.generated_seq >= self.max_tokens:
                self._done = True
            self._cond.notify_all()
            return self.state()

    async def close(self) -> None:
        async with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


class SessionManager:
    def __init__(self, model: TinyMarkov, token_delay: float, default_window: int, max_sessions: int) -> None:
        self._model = model
        self._token_delay = token_delay
        self._default_window = default_window
        self._max_sessions = max_sessions
        self._sessions: dict[str, Session] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, request_id: str) -> Session | None:
        return self._sessions.get(request_id)

    def create(
        self, request_id: str, prompt: str, max_tokens: int, window: int | None
    ) -> tuple[Session, bool]:
        """Idempotent create: same request_id + same params returns the
        existing session so a reconnecting client can re-attach."""
        existing = self._sessions.get(request_id)
        if existing is not None:
            return existing, False
        session = Session(
            request_id=request_id,
            prompt=prompt,
            max_tokens=max_tokens,
            window=window or self._default_window,
            token_delay=self._token_delay,
            model=self._model,
        )
        self._sessions[request_id] = session
        return session, True

    @property
    def full(self) -> bool:
        return len(self._sessions) >= self._max_sessions

    async def delete(self, request_id: str) -> bool:
        session = self._sessions.pop(request_id, None)
        if session is None:
            return False
        await session.close()
        return True

    async def shutdown(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            await session.close()
