"""Tests for runtime token-limit adjustment.

Covers:
  * lowering the limit trims unreturned overshoot and completes immediately
  * limits below returned_seq are rejected while old limit/progress survive
  * raising the limit resumes a completed session under the same ack window
  * repeated adjustments stay equivalent to generating to the final limit
  * idempotent re-attach (original params or current limit) reports the limit
  * read/adjust concurrency is serialized by server-side ordering
"""

from __future__ import annotations

import asyncio
import functools

from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.model import TinyMarkov
from app.settings import Settings

BASE = "/v1/generations"


def asynctest(fn):
    @functools.wraps(fn)
    def wrapper():
        asyncio.run(fn())

    return wrapper


def make_client(**overrides) -> tuple[AsyncClient, object]:
    overrides.setdefault("token_delay_ms", 0)
    settings = Settings(**overrides)
    app = create_app(settings)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return client, app


async def wait_for_state(client: AsyncClient, rid: str, pred, timeout: float = 5.0):
    import time

    deadline = time.monotonic() + timeout
    while True:
        resp = await client.get(f"{BASE}/{rid}")
        assert resp.status_code == 200
        state = resp.json()
        if pred(state):
            return state
        assert time.monotonic() < deadline, f"timed out waiting; last state: {state}"
        await asyncio.sleep(0.01)


def expected_tokens(prompt: str, n: int) -> list[str]:
    """Reference: what the deterministic model yields for a fresh run."""
    stream = TinyMarkov().stream(prompt)
    return [stream.next_token() for _ in range(n)]


@asynctest
async def test_lower_limit_trims_unreturned_tokens_and_completes():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "trim",
                "prompt": "the system keeps a journal",
                "max_tokens": 10,
                "max_unacked": 3,
            },
        )
        # Window 3 -> generation stalls with 3 generated, unreturned tokens.
        paused = await wait_for_state(client, "trim", lambda s: s["status"] == "paused")
        assert paused["generated_seq"] == 3

        # Lower the limit below the generated prefix but nothing is returned
        # yet, so the whole overshoot is discarded and completion is immediate.
        resp = await client.post(f"{BASE}/trim/limit", json={"max_tokens": 2})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["max_tokens"] == 2
        assert body["generated_seq"] == 2
        assert body["returned_seq"] == 0
        assert body["done"] is True
        assert body["status"] == "completed"

        read = (await client.get(f"{BASE}/trim/tokens", params={"wait": 1})).json()
        assert read["done"] is True
        assert [t["seq"] for t in read["tokens"]] == [1, 2]
        assert [t["text"] for t in read["tokens"]] == expected_tokens(
            "the system keeps a journal", 2
        )
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_lower_limit_below_returned_is_rejected_with_side_effect_free_state():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "reject",
                "prompt": "hello world",
                "max_tokens": 8,
                "max_unacked": 4,
            },
        )
        await wait_for_state(client, "reject", lambda s: s["generated_seq"] >= 4)
        read = (await client.get(f"{BASE}/reject/tokens")).json()
        returned = read["end_seq"]
        assert returned >= 4
        before = (await client.get(f"{BASE}/reject")).json()

        resp = await client.post(
            f"{BASE}/reject/limit", json={"max_tokens": returned - 1}
        )
        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert detail["error"] == "limit_below_returned"
        assert detail["returned_seq"] == returned
        assert detail["current_max_tokens"] == 8

        # Original limit and progress are preserved exactly.
        after = (await client.get(f"{BASE}/reject")).json()
        assert after == before
        assert after["max_tokens"] == 8
        assert after["returned_seq"] == returned
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_lower_limit_keeps_returned_tokens_and_trims_only_overshoot():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "partial",
                "prompt": "the quick brown fox",
                "max_tokens": 12,
                "max_unacked": 6,
            },
        )
        await wait_for_state(client, "partial", lambda s: s["generated_seq"] >= 6)
        read = (await client.get(f"{BASE}/partial/tokens")).json()
        assert read["end_seq"] == 6
        returned_texts = [t["text"] for t in read["tokens"]]

        # Ack part of the batch: generation continues past what was ever
        # returned, creating unreturned overshoot (seqs 7..8).
        await client.post(f"{BASE}/partial/ack", json={"upto_seq": 2})
        state = await wait_for_state(
            client, "partial", lambda s: s["generated_seq"] == 8
        )
        assert state["returned_seq"] == 6

        # Lower to 7: above returned_seq (6) so accepted; only seq 8, which
        # was never returned, is removed.
        resp = await client.post(f"{BASE}/partial/limit", json={"max_tokens": 7})
        assert resp.status_code == 200
        body = resp.json()
        assert body["generated_seq"] == 7
        assert body["returned_seq"] == 6  # returned progress is untouched
        assert body["done"] is True

        # Replay starts at the first unacked token (seq 3); the previously
        # returned tokens 3..6 keep their identity and seq 7 survives.
        again = (await client.get(f"{BASE}/partial/tokens")).json()
        seqs = [t["seq"] for t in again["tokens"]]
        assert seqs == [3, 4, 5, 6, 7]
        assert [t["text"] for t in again["tokens"]] == expected_tokens(
            "the quick brown fox", 7
        )[2:]
        assert again["end_seq"] == 7
        assert again["done"] is True
        # Sanity: returned tokens seen earlier (seq 1..6) match the reference.
        assert returned_texts == expected_tokens("the quick brown fox", 6)
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_raise_limit_resumes_completed_session_under_same_window():
    client, app = make_client()
    try:
        await client.post(
            BASE,
            json={
                "request_id": "grow",
                "prompt": "small boats drift slowly",
                "max_tokens": 4,
                "max_unacked": 4,
            },
        )
        done = await wait_for_state(client, "grow", lambda s: s["done"])
        assert done["generated_seq"] == 4

        # Acknowledge the completed prefix so the window is empty; the
        # window size itself remains 4 and still governs the resumed work.
        read = (await client.get(f"{BASE}/grow/tokens")).json()
        await client.post(f"{BASE}/grow/ack", json={"upto_seq": read["end_seq"]})

        resp = await client.post(f"{BASE}/grow/limit", json={"max_tokens": 10})
        assert resp.status_code == 200
        assert resp.json()["done"] is False
        # The original ack window still applies: only 4 new unacked tokens
        # can be produced before the request pauses again (at seq 4+4=8).
        state = await wait_for_state(client, "grow", lambda s: s["status"] == "paused")
        assert state["generated_seq"] == 8
        assert state["unacked"] == 4
        assert state["acked_seq"] == 4
        assert state["max_unacked"] == 4

        # Drain with acks; the resumed tokens continue the original sequence.
        # Seqs 1..4 were already acked, so collect that prefix from the read
        # above and expect the drain loop to deliver only seqs 5..10.
        seen: list[dict] = list(read["tokens"])
        while True:
            chunk = (
                await client.get(f"{BASE}/grow/tokens", params={"wait": 2})
            ).json()
            seen.extend(chunk["tokens"])
            if chunk["tokens"]:
                ack = await client.post(
                    f"{BASE}/grow/ack", json={"upto_seq": chunk["end_seq"]}
                )
                assert ack.status_code == 200
            if chunk["done"]:
                break
        assert [t["seq"] for t in seen] == list(range(1, 11))
        assert [t["text"] for t in seen] == expected_tokens(
            "small boats drift slowly", 10
        )
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_repeated_adjustments_match_a_single_run_to_final_limit():
    client, app = make_client()
    prompt = "a careful engineer measures twice"
    try:
        await client.post(
            BASE,
            json={"request_id": "zigzag", "prompt": prompt, "max_tokens": 6},
        )
        await wait_for_state(client, "zigzag", lambda s: s["done"])

        # Raise, then lower, then raise again across different boundaries.
        for limit in (10, 3, 12, 7, 14):
            resp = await client.post(
                f"{BASE}/zigzag/limit", json={"max_tokens": limit}
            )
            assert resp.status_code == 200, resp.text
            await wait_for_state(
                client, "zigzag", lambda s, lim=limit: s["generated_seq"] == lim
            )

        final = (await client.get(f"{BASE}/zigzag")).json()
        assert final["generated_seq"] == 14
        assert final["max_tokens"] == 14
        assert final["done"] is True

        read = (await client.get(f"{BASE}/zigzag/tokens", params={"wait": 1})).json()
        assert [t["seq"] for t in read["tokens"]] == list(range(1, 15))
        assert [t["text"] for t in read["tokens"]] == expected_tokens(prompt, 14)

        # A brand-new session generated straight to 14 must be identical.
        await client.post(
            BASE, json={"request_id": "fresh", "prompt": prompt, "max_tokens": 14}
        )
        await wait_for_state(client, "fresh", lambda s: s["done"])
        fresh = (await client.get(f"{BASE}/fresh/tokens", params={"wait": 1})).json()
        assert fresh["tokens"] == read["tokens"]
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_reattach_with_original_or_current_limit_reports_current_limit():
    client, app = make_client()
    try:
        payload = {
            "request_id": "reattach",
            "prompt": "same prompt",
            "max_tokens": 5,
            "max_unacked": 8,
        }
        await client.post(BASE, json=payload)
        await wait_for_state(client, "reattach", lambda s: s["done"])

        await client.post(f"{BASE}/reattach/limit", json={"max_tokens": 9})
        # Raising a finished session resumes generation; poll until progress
        # beyond the original 5 tokens proves the new limit took effect.
        await wait_for_state(
            client, "reattach", lambda s: s["generated_seq"] >= 6
        )

        # Reconnect with the *original* creation parameters -> 200 and the
        # response carries the current (adjusted) limit.
        resp = await client.post(BASE, json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["max_tokens"] == 9
        assert body["max_unacked"] == 8

        # Reconnect posting the current limit instead -> also accepted.
        resp = await client.post(
            BASE, json={**payload, "max_tokens": 9}
        )
        assert resp.status_code == 200
        assert resp.json()["max_tokens"] == 9

        # A third, unrelated limit is still a conflict.
        resp = await client.post(
            BASE, json={**payload, "max_tokens": 11}
        )
        assert resp.status_code == 409
        resp = await client.post(
            BASE, json={**payload, "prompt": "different prompt"}
        )
        assert resp.status_code == 409
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_adjust_validation_and_unknown_session():
    client, app = make_client(max_tokens_cap=64)
    try:
        # Unknown id -> 404.
        assert (
            await client.post(f"{BASE}/ghost/limit", json={"max_tokens": 3})
        ).status_code == 404
        # Out of range (schema ge=1) -> 422.
        await client.post(
            BASE, json={"request_id": "val", "prompt": "x", "max_tokens": 4}
        )
        assert (
            await client.post(f"{BASE}/val/limit", json={"max_tokens": 0})
        ).status_code == 422
        # Above the server cap -> 422.
        resp = await client.post(f"{BASE}/val/limit", json={"max_tokens": 65})
        assert resp.status_code == 422
        assert "64" in resp.json()["detail"]
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_concurrent_read_and_adjust_never_expose_gaps():
    client, app = make_client(token_delay_ms=2)
    try:
        await client.post(
            BASE,
            json={
                "request_id": "race",
                "prompt": "every token travels in order",
                "max_tokens": 30,
            },
        )
        # Fire reads and a limit adjustment concurrently.  Whichever order
        # the server serializes them in, every returned seq must be valid
        # and the final buffer must be a clean 1..limit prefix.
        async def read_loop() -> list[dict]:
            collected: list[dict] = []
            for _ in range(20):
                chunk = (
                    await client.get(
                        f"{BASE}/race/tokens", params={"wait": 0.5}
                    )
                ).json()
                collected.extend(chunk["tokens"])
                if chunk["done"]:
                    break
            return collected

        async def adjust_soon() -> None:
            await asyncio.sleep(0.05)
            resp = await client.post(f"{BASE}/race/limit", json={"max_tokens": 8})
            assert resp.status_code == 200

        collected, _ = await asyncio.gather(read_loop(), adjust_soon())

        # Sequence numbers seen over the wire are always contiguous from 1,
        # and no token beyond the new limit can survive after adjustment.
        seqs = sorted({t["seq"] for t in collected})
        assert seqs == list(range(1, len(seqs) + 1))
        assert seqs[-1] <= 8
        state = await wait_for_state(client, "race", lambda s: s["done"])
        assert state["generated_seq"] == 8
        assert state["max_tokens"] == 8
        final = (await client.get(f"{BASE}/race/tokens")).json()
        assert [t["seq"] for t in final["tokens"]] == list(range(1, 9))
        assert [t["text"] for t in final["tokens"]] == expected_tokens(
            "every token travels in order", 8
        )
    finally:
        await client.aclose()
        await app.state.manager.shutdown()


@asynctest
async def test_downward_trim_wakes_a_blocking_long_poll():
    # A slow generator makes the ordering deterministic: the long-poll is
    # parked with no unacked tokens, and the trim completes the session
    # before the next token tick, so the poll must return done immediately.
    client, app = make_client(token_delay_ms=200)
    try:
        await client.post(
            BASE,
            json={
                "request_id": "wake",
                "prompt": "wake me when trimmed",
                "max_tokens": 50,
                "max_unacked": 4,
            },
        )
        await wait_for_state(client, "wake", lambda s: s["generated_seq"] >= 4)
        chunk = (await client.get(f"{BASE}/wake/tokens")).json()
        await client.post(
            f"{BASE}/wake/ack", json={"upto_seq": chunk["end_seq"]}
        )
        assert (await client.get(f"{BASE}/wake")).json()["unacked"] == 0

        async def trim_soon() -> None:
            await asyncio.sleep(0.05)  # well before the 200ms token tick
            resp = await client.post(
                f"{BASE}/wake/limit", json={"max_tokens": 4}
            )
            assert resp.status_code == 200
            assert resp.json()["done"] is True

        poll = asyncio.create_task(
            client.get(f"{BASE}/wake/tokens", params={"wait": 5})
        )
        _, resp = await asyncio.gather(trim_soon(), poll)
        body = resp.json()
        assert body["done"] is True
        assert body["tokens"] == []
        assert body["start_seq"] == 5
    finally:
        await client.aclose()
        await app.state.manager.shutdown()
