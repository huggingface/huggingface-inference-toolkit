import json
from functools import partial

import anyio
import pytest
from starlette.requests import Request

from huggingface_inference_toolkit import webservice_starlette as ws
from huggingface_inference_toolkit.async_utils import MAX_THREADS_GUARD

HANDLER_SECONDS = 0.05
HELD_SECONDS = 0.5


def _handler(body):
    anyio.from_thread.run(anyio.sleep, HANDLER_SECONDS)
    return {"ok": True}


@pytest.fixture(autouse=True)
def loaded(monkeypatch):
    async def no_download():
        pass

    async def handler_loaded(task):
        return _handler

    monkeypatch.setattr(ws, "ensure_model_downloaded", no_download)
    monkeypatch.setattr(ws, "ensure_handler_loaded", handler_loaded)
    monkeypatch.setattr(ws, "HF_TASK", "text-classification")


def _request(body: dict, disconnected: bool = False):
    payload = json.dumps(body).encode()
    messages = [{"type": "http.request", "body": payload, "more_body": False}]

    async def receive():
        if messages:
            return messages.pop(0)
        if disconnected:
            return {"type": "http.disconnect"}
        await anyio.sleep_forever()

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "path_params": {},
    }
    return Request(scope, receive)


def test_a_prediction_reports_how_long_the_handler_ran():
    response = anyio.run(partial(ws._predict, _request({"inputs": "x"})))

    assert response.status_code == 200
    assert HANDLER_SECONDS <= float(response.headers["x-compute-time"]) < HELD_SECONDS
    assert 0 <= float(response.headers["x-queued-time"]) < HANDLER_SECONDS


def test_the_wait_for_a_slot_is_reported_apart_from_the_run():
    async def predict_behind_a_busy_slot():
        responses = []

        async def predict():
            responses.append(await ws._predict(_request({"inputs": "x"})))

        async with anyio.create_task_group() as tg:
            async with MAX_THREADS_GUARD:
                tg.start_soon(predict)
                await anyio.sleep(HELD_SECONDS)
        return responses[0]

    response = anyio.run(predict_behind_a_busy_slot)

    assert response.status_code == 200
    assert HANDLER_SECONDS <= float(response.headers["x-compute-time"]) < HELD_SECONDS
    assert float(response.headers["x-queued-time"]) >= HELD_SECONDS


def test_an_error_carries_no_timing():
    response = anyio.run(partial(ws._predict, _request({"not_inputs": "x"})))

    assert response.status_code == 400
    assert "x-compute-time" not in response.headers
    assert "x-queued-time" not in response.headers


def test_a_discarded_request_carries_no_timing(monkeypatch):
    monkeypatch.setattr(ws, "should_discard_left", lambda: True)

    response = anyio.run(partial(ws._predict, _request({"inputs": "x"}, disconnected=True)))

    assert response.status_code == 204
    assert "x-compute-time" not in response.headers
    assert "x-queued-time" not in response.headers
