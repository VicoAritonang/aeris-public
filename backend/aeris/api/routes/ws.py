"""WebSocket event streams /ws/runs/{rid} and /ws/jobs/{jid} (docs/11 §9)."""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from aeris.services.context import get_app

router = APIRouter()


async def _stream(ws: WebSocket, channel: str) -> None:
    app = get_app()
    tok = app.settings.api_token
    if tok is not None and ws.query_params.get("token") != tok.get_secret_value():
        await ws.close(code=4401)
        return
    await ws.accept()
    q = app.bus.subscribe(channel)
    last_seq = 0
    try:
        # first message may be {"type":"subscribe","after_seq":n}
        try:
            first = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
            if first.get("type") == "subscribe":
                last_seq = int(first.get("after_seq", 0))
        except TimeoutError:
            pass
        for ev in app.bus.history(channel, last_seq):
            await ws.send_json(ev)
            last_seq = max(last_seq, ev.get("seq", 0))

        async def receiver():
            while True:
                msg = await ws.receive_json()
                if msg.get("type") == "ping":
                    await ws.send_json({"type": "pong"})

        recv = asyncio.create_task(receiver())
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                except TimeoutError:
                    await ws.send_json({"type": "heartbeat"})
                    continue
                if ev.get("seq", 0) and ev["seq"] <= last_seq:
                    continue
                last_seq = max(last_seq, ev.get("seq", 0))
                await ws.send_json(ev)
                if recv.done():
                    break
        finally:
            recv.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        app.bus.unsubscribe(channel, q)
        with contextlib.suppress(Exception):
            await ws.close()


@router.websocket("/ws/runs/{rid}")
async def ws_run(ws: WebSocket, rid: str):
    await _stream(ws, rid)


@router.websocket("/ws/jobs/{jid}")
async def ws_job(ws: WebSocket, jid: str):
    await _stream(ws, jid)
