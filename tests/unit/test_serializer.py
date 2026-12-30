import json
import os

import numpy as np
import pytest
from PIL import Image

from huggingface_inference_toolkit.serialization import Audioer, Imager, Jsoner


def test_json_serialization():
    t = {"res": np.array([2.0]), "text": "I like you.", "float": 1.2}
    assert b'{"res":[2.0],"text":"I like you.","float":1.2}' == Jsoner.serialize(t)


def test_json_serialization_nested_arrays():
    nested = 18446744073709551615
    for _ in range(253):
        nested = [nested]
    body = ["A" * 1000] * 118 + [18446744073709551615] * 521 + [nested]

    assert json.loads(Jsoner.serialize(body)) == body


def test_json_serialization_wide_float64_array():
    values = np.full(1000, -np.finfo(np.float64).tiny)
    assert json.loads(Jsoner.serialize(values)) == values.tolist()


def test_json_serialization_preserves_float32_precision():
    values = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)[:, :1]
    assert Jsoner.serialize(values) == b"[[0.1],[0.3]]"


def test_json_image_serialization():
    t = [
        {"label": "refrigerator", "mask": Image.new("RGB", (60, 30), color="red"), "score": 0.9803440570831299},
        {"label": "LABEL_200", "mask": Image.new("RGB", (60, 30), color="red"), "score": 0.9631735682487488},
        {"label": "cat", "mask": Image.new("RGB", (60, 30), color="red"), "score": 0.9995332956314087},
    ]
    Jsoner.serialize(t)


def test_image_serialization():
    image = Image.new("RGB", (60, 30), color="red")
    Imager.serialize(image, accept="image/png")


def test_json_deserialization():
    raw_content = b'{\n\t"inputs": "i like you"\n}'
    assert {"inputs": "i like you"} == Jsoner.deserialize(raw_content)

@pytest.mark.usefixtures('cache_test_dir')
def test_image_deserialization(cache_test_dir):

    image_files_path = f"{cache_test_dir}/resources/image"

    for image_file in os.listdir(image_files_path):
        image_bytes = open(os.path.join(image_files_path, image_file), "rb").read()
        decoded_data = Imager.deserialize(bytearray(image_bytes))

        assert isinstance(decoded_data, dict)
        assert isinstance(decoded_data["inputs"], Image.Image)

@pytest.mark.usefixtures('cache_test_dir')
def test_audio_deserialization(cache_test_dir):

    audio_files_path = f"{cache_test_dir}/resources/audio"

    for audio_file in os.listdir(audio_files_path):
        audio_bytes = open(os.path.join(audio_files_path, audio_file), "rb").read()
        decoded_data = Audioer.deserialize(bytearray(audio_bytes))

        assert {"inputs": audio_bytes} == decoded_data
