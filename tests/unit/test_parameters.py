import pytest

from huggingface_inference_toolkit.handler import HuggingFaceHandler, VertexAIHandler
from huggingface_inference_toolkit.parameters import GENERATION_PARAMETERS, TASK_INPUT_KEYS, TASK_PARAMETERS


class FakePipeline:
    """A transformers-pipeline stand-in: a task name and a recorded call."""

    def __init__(self, task):
        self.task = task
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args[0] if args else None, kwargs))
        return []


class FakeDiffusersPipeline:
    """The diffusers wrapper has no `task` attribute."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args[0] if args else None, kwargs))
        return "image"


REMOTE_CODE = {"custom_generate": "someone/some-repo", "trust_remote_code": True}


@pytest.mark.parametrize(
    "task,body",
    [
        # top-level parameters
        ("text-generation", {"inputs": "hi", "parameters": REMOTE_CODE}),
        ("summarization", {"inputs": "hi", "parameters": REMOTE_CODE}),
        ("translation_en_to_fr", {"inputs": "hi", "parameters": REMOTE_CODE}),
        # flattened into the top-level parameters by the handler
        ("text-generation", {"inputs": "hi", "parameters": {"generate_kwargs": REMOTE_CODE}}),
        ("text-generation", {"inputs": "hi", "parameters": {"generation_parameters": REMOTE_CODE}}),
        ("translation", {"inputs": "hi", "parameters": {"generate_kwargs": REMOTE_CODE}}),
        # handed to the pipeline as a nested dict
        ("automatic-speech-recognition", {"inputs": b"", "parameters": {"generate_kwargs": REMOTE_CODE}}),
        ("image-to-text", {"inputs": b"", "parameters": {"generation_parameters": REMOTE_CODE}}),
        ("text-to-speech", {"inputs": "hi", "parameters": {"generate_kwargs": REMOTE_CODE}}),
        # a dict `inputs` is spread into the call as well
        ("text-generation", {"inputs": {"text_inputs": "hi", **REMOTE_CODE}}),
        ("automatic-speech-recognition", {"inputs": {"generate_kwargs": REMOTE_CODE}}),
        # so is the whole body when it carries no `inputs`
        ("text-generation", {"instances": ["hi"], **REMOTE_CODE}),
        # a task with nothing listed accepts no keyword
        ("some-future-task", {"inputs": "hi", "parameters": {"anything": 1}}),
    ],
)
def test_an_unlisted_keyword_never_reaches_the_pipeline(task, body):
    handler = HuggingFaceHandler(FakePipeline(task))

    with pytest.raises(ValueError, match="not supported for task"):
        handler(body)
    assert handler.pipeline.calls == []


def test_generate_kwargs_must_be_a_dict():
    handler = HuggingFaceHandler(FakePipeline("automatic-speech-recognition"))

    with pytest.raises(ValueError, match="`generate_kwargs` must be a dict"):
        handler({"inputs": b"", "parameters": {"generate_kwargs": "custom_generate"}})
    assert handler.pipeline.calls == []


def test_the_error_names_the_keyword_and_what_the_task_accepts():
    handler = HuggingFaceHandler(FakePipeline("fill-mask"))

    with pytest.raises(ValueError) as error:
        handler({"inputs": "a [MASK]", "parameters": {"top_k": 2, "custom_generate": "x"}})
    assert str(error.value) == (
        "Parameters ['custom_generate'] not supported for task `fill-mask`. Supported: ['targets', 'top_k']."
    )


@pytest.mark.parametrize(
    "task,body,expected_call",
    [
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": 2}}, ("a [MASK]", {"top_k": 2})),
        (
            "text-generation",
            {"inputs": "hi", "parameters": {"return_full_text": False, "generate_kwargs": {"max_new_tokens": 5}}},
            ("hi", {"return_full_text": False, "max_new_tokens": 5}),
        ),
        (
            "translation_en_to_fr",
            {"inputs": "hi", "parameters": {"generation_parameters": {"num_beams": 2}}},
            ("hi", {"num_beams": 2}),
        ),
        (
            "automatic-speech-recognition",
            {
                "inputs": b"",
                "parameters": {"return_timestamps": True, "generate_kwargs": {"language": "french", "num_beams": 2}},
            },
            (b"", {"return_timestamps": True, "generate_kwargs": {"language": "french", "num_beams": 2}}),
        ),
        (
            "question-answering",
            {"inputs": {"question": "q", "context": "c"}, "parameters": {"top_k": 2}},
            (None, {"question": "q", "context": "c", "top_k": 2}),
        ),
        (
            "table-question-answering",
            {"inputs": {"question": "q", "table": {}}},
            (None, {"query": "q", "table": {}}),
        ),
        (
            "zero-shot-classification",
            {"inputs": "hi", "parameters": {"candidateLabels": ["a", "b"], "multi_label": True}},
            (None, {"sequences": "hi", "candidate_labels": ["a", "b"], "multi_label": True}),
        ),
    ],
)
def test_listed_keywords_reach_the_pipeline_untouched(task, body, expected_call):
    handler = HuggingFaceHandler(FakePipeline(task))

    handler(body)
    assert handler.pipeline.calls == [expected_call]


def test_text_to_image_parameters_are_checked_too():
    handler = HuggingFaceHandler(FakeDiffusersPipeline())

    assert handler({"inputs": "a cat", "parameters": {"num_inference_steps": 2, "seed": 1}}) == "image"
    assert handler.pipeline.calls == [("a cat", {"num_inference_steps": 2, "seed": 1})]

    with pytest.raises(ValueError, match=r"Parameters \['custom_pipeline'\] not supported for task `text-to-image`"):
        handler({"inputs": "a cat", "parameters": {"custom_pipeline": "someone/some-repo"}})
    assert len(handler.pipeline.calls) == 1


def test_vertex_instances_are_checked_one_by_one():
    handler = VertexAIHandler(FakePipeline("text-generation"))

    assert handler({"instances": ["a", "b"], "parameters": {"max_new_tokens": 5}}) == {"predictions": [[], []]}

    with pytest.raises(ValueError, match="not supported for task"):
        handler({"instances": ["a"], "parameters": REMOTE_CODE})
    with pytest.raises(ValueError, match="not supported for task"):
        handler({"instances": [{"text_inputs": "a", **REMOTE_CODE}]})
    assert len(handler.pipeline.calls) == 2


def test_no_list_accepts_a_keyword_that_loads_code_or_objects():
    # Keywords of `generate()` and of the pipelines whose value is, or names, something to load
    never = {
        "assistant_model",
        "custom_generate",
        "custom_pipeline",
        "forward_params",
        "generation_config",
        "logits_processor",
        "stopping_criteria",
        "streamer",
        "tokenize_kwargs",
        "tokenizer",
        "trust_remote_code",
    }
    listed = set(GENERATION_PARAMETERS)
    for keys in (*TASK_PARAMETERS.values(), *TASK_INPUT_KEYS.values()):
        listed |= keys
    assert not listed & never
