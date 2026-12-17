from types import SimpleNamespace

import pytest
import transformers

from huggingface_inference_toolkit import legacy_transformers_utils

# A config.json without task_specific_params: transformers v5 then leaves the attribute unset
MISSING = object()


class RecordingPipeline:
    def __init__(self, task, **kwargs):
        self.task = task


@pytest.fixture
def load_model_with(monkeypatch):
    def load(task_specific_params):
        config = SimpleNamespace() if task_specific_params is MISSING else SimpleNamespace(
            task_specific_params=task_specific_params
        )
        model = SimpleNamespace(config=config)
        monkeypatch.setattr(
            transformers.AutoModelForSeq2SeqLM, "from_pretrained", classmethod(lambda cls, *a, **k: model)
        )
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: None))
        monkeypatch.setitem(
            legacy_transformers_utils.LEGACY_TRANSFORMERS_TASKS,
            "translation",
            (RecordingPipeline, "AutoModelForSeq2SeqLM"),
        )

    return load


@pytest.mark.parametrize(
    "task,task_specific_params,expected",
    [
        # mbart-large-cc25's config: a bare task takes the pair of its first translation entry
        ("translation", {"summarization": {}, "translation_en_to_ro": {}}, "translation_en_to_ro"),
        ("translation", None, "translation"),
        ("translation", MISSING, "translation"),
        ("translation", {"summarization": {}}, "translation"),
        ("translation_en_to_fr", {"translation_en_to_ro": {}}, "translation_en_to_fr"),
    ],
)
def test_bare_translation_task_defaults_to_the_models_language_pair(
    load_model_with, task, task_specific_params, expected
):
    load_model_with(task_specific_params)

    pipeline = legacy_transformers_utils.get_legacy_transformers_pipeline(task=task, model_dir="unused")

    assert pipeline.task == expected
