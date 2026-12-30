import base64
import json
from functools import partial
from io import BytesIO

import anyio
import pytest
from PIL import Image
from starlette.requests import Request

from huggingface_inference_toolkit import webservice_starlette as ws


class _Handler:
    """Stands in for the pipeline handler: records the body it is given and answers nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, body):
        self.calls.append(body)
        return {"ok": True}


@pytest.fixture
def handler(monkeypatch):
    handler = _Handler()

    async def no_download():
        pass

    async def loaded(task):
        return handler

    monkeypatch.setattr(ws, "ensure_model_downloaded", no_download)
    monkeypatch.setattr(ws, "ensure_handler_loaded", loaded)
    monkeypatch.setattr(ws, "HF_TASK", "image-classification")
    return handler


def _post(body, query_string: bytes = b""):
    payload = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(b"content-type", b"application/json")],
        "query_string": query_string,
        "path_params": {},
    }
    return anyio.run(partial(ws._predict, Request(scope, receive)))


def _b64_png():
    buffer = BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_a_media_string_under_inputs_is_decoded_before_the_handler(handler):
    response = _post({"inputs": {"images": _b64_png()}})
    assert response.status_code == 200
    assert isinstance(handler.calls[0]["inputs"]["images"], Image.Image)


@pytest.mark.parametrize("shape", [{"images": "/var/lib/nonexistent"}, ["/var/lib/nonexistent"]])
def test_a_media_string_under_inputs_never_reaches_the_handler(handler, shape):
    response = _post({"inputs": shape})
    assert response.status_code == 400
    assert b"must be the media content itself" in response.body
    assert handler.calls == []


def test_instances_are_walked_the_same_way(handler):
    # The Vertex AI body carries one input per instance and is not `inputs`: the guard has to
    # run on it too, or a Vertex deployment gets none of the protection.
    response = _post({"instances": [{"images": _b64_png()}, "/var/lib/nonexistent"]})
    assert response.status_code == 400
    assert "'instances[1]' for task 'image-classification'" in json.loads(response.body)["error"]
    assert handler.calls == []


def test_instances_are_decoded_before_the_handler(handler):
    response = _post({"instances": [{"images": _b64_png()}, _b64_png()]})
    assert response.status_code == 200
    instances = handler.calls[0]["instances"]
    assert isinstance(instances[0]["images"], Image.Image)
    assert isinstance(instances[1], Image.Image)


def test_a_media_keyword_in_parameters_never_reaches_the_handler(handler):
    # `parameters` is splatted into the pipeline call next to the input, and `images` there
    # overrides the input for image-classification: the guard has to cover it too.
    response = _post({"inputs": _b64_png(), "parameters": {"images": "/var/lib/nonexistent"}})
    assert response.status_code == 400
    assert "'parameters[\"images\"]' for task 'image-classification'" in json.loads(response.body)["error"]
    assert handler.calls == []


def test_a_media_keyword_in_the_query_string_never_reaches_the_handler(handler):
    # The query string becomes `parameters` when the body carries none, so it is walked after
    # that merge, not before
    response = _post({"inputs": _b64_png()}, query_string=b"images=http%3A%2F%2F127.0.0.1%3A8080%2Finternal")
    assert response.status_code == 400
    assert "'parameters[\"images\"]' for task 'image-classification'" in json.loads(response.body)["error"]
    assert handler.calls == []


def test_ordinary_parameters_still_reach_the_handler(handler):
    response = _post({"inputs": _b64_png()}, query_string=b"top_k=3")
    assert response.status_code == 200
    assert handler.calls[0]["parameters"] == {"top_k": 3}


@pytest.mark.parametrize(
    "task,body,where",
    [
        # With `instances` present and no `inputs`, the handler splats the whole body into the
        # pipeline, so a media keyword next to `instances` is a pipeline argument like any other
        (
            "zero-shot-image-classification",
            {"instances": [], "image": "/var/lib/nonexistent", "candidate_labels": ["a"]},
            "'image' for task 'zero-shot-image-classification'",
        ),
        ("image-classification", {"instances": [], "images": "/var/lib/nonexistent"}, "'images' for task"),
    ],
)
def test_a_media_keyword_beside_instances_never_reaches_the_handler(handler, monkeypatch, task, body, where):
    monkeypatch.setattr(ws, "HF_TASK", task)
    response = _post(body)
    assert response.status_code == 400
    assert where in json.loads(response.body)["error"]
    assert handler.calls == []


def test_text_keys_at_the_top_level_still_pass(handler):
    # Only media keywords are decoded; any other top-level string is left for the handler
    response = _post({"inputs": _b64_png(), "candidate_labels": ["/var/lib/nonexistent"], "note": "http://x"})
    assert response.status_code == 200
    body = handler.calls[0]
    assert isinstance(body["inputs"], Image.Image)
    assert body["candidate_labels"] == ["/var/lib/nonexistent"] and body["note"] == "http://x"


def test_invalid_body_is_rejected_without_serializing_it(handler):
    nested = 18446744073709551615
    for _ in range(253):
        nested = [nested]
    body = ["A" * 1000] * 118 + [18446744073709551615] * 521 + [nested]

    response = _post(body)

    assert response.status_code == 400
    assert json.loads(response.body) == {"error": "Body must be an object containing 'inputs' or 'instances'."}
    assert handler.calls == []


@pytest.mark.parametrize("media_type", ["audio", "video"])
@pytest.mark.parametrize("reference", ["http://127.0.0.1:8080/internal", "/tmp/media.wav", "Zm9v"])
@pytest.mark.parametrize("shape", ["named", "positional", "instances"])
def test_unsupported_chat_media_never_reaches_the_handler(handler, monkeypatch, media_type, reference, shape):
    monkeypatch.setattr(ws, "HF_TASK", "image-text-to-text")
    chat = [{"role": "user", "content": [{"type": media_type, media_type: reference}]}]
    if shape == "named":
        body = {"inputs": {"text": chat}}
    elif shape == "positional":
        body = {"inputs": chat}
    else:
        body = {"instances": [{"text": chat}]}

    response = _post(body)

    assert response.status_code == 400
    assert f"unsupported {media_type} chat content" in json.loads(response.body)["error"]
    assert handler.calls == []


def test_image_chat_is_decoded_before_the_handler(handler, monkeypatch):
    monkeypatch.setattr(ws, "HF_TASK", "image-text-to-text")
    chat = [{"role": "user", "content": [{"type": "image", "image": _b64_png()}, {"type": "text", "text": "describe"}]}]

    response = _post({"inputs": {"text": chat}})

    assert response.status_code == 200
    content = handler.calls[0]["inputs"]["text"][0]["content"]
    assert isinstance(content[0]["image"], Image.Image)
    assert content[1] == {"type": "text", "text": "describe"}
