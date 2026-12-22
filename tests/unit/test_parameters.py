import pytest

from huggingface_inference_toolkit.handler import HuggingFaceHandler, VertexAIHandler
from huggingface_inference_toolkit.parameters import (
    GENERATION_PARAMETERS,
    KEYWORD_TYPES,
    SPEECH_GENERATION_PARAMETERS,
    TASK_IGNORED_PARAMETERS,
    TASK_INPUT_KEYS,
    TASK_PARAMETERS,
)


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
    assert not _listed() & never


def _listed():
    listed = set(SPEECH_GENERATION_PARAMETERS)
    for keys in (*TASK_PARAMETERS.values(), *TASK_IGNORED_PARAMETERS.values(), *TASK_INPUT_KEYS.values()):
        listed |= keys
    return listed


def test_every_listed_keyword_has_a_type():
    # `generate_kwargs` is a dict of keywords, each checked against its own type
    assert _listed() - {"generate_kwargs"} == set(KEYWORD_TYPES)
    assert GENERATION_PARAMETERS < SPEECH_GENERATION_PARAMETERS


@pytest.mark.parametrize(
    "task,body,message",
    [
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": "two"}}, "`top_k` must be an integer"),
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": "2.0"}}, "`top_k` must be an integer"),
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": " 2"}}, "`top_k` must be an integer"),
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": "1_0"}}, "`top_k` must be an integer"),
        ("text-generation", {"inputs": "hi", "parameters": {"temperature": "nan"}}, "`temperature` must be a number"),
        ("text-generation", {"inputs": "hi", "parameters": {"do_sample": "1"}}, "`do_sample` must be a boolean"),
        # only numbers and booleans are read from a string
        ("text-classification", {"inputs": "hi", "parameters": {"truncation": "true"}}, "`truncation` must be one of"),
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"top_k": True}}, "`top_k` must be an integer"),
        ("fill-mask", {"inputs": "a [MASK]", "parameters": {"targets": [{"a": 1}]}}, "`targets` must be a string or a list"),
        ("text-generation", {"inputs": "hi", "parameters": {"temperature": "hot"}}, "`temperature` must be a number"),
        ("text-generation", {"inputs": "hi", "parameters": {"max_new_tokens": {"a": 1}}}, "`max_new_tokens` must be"),
        ("text-generation", {"inputs": "hi", "parameters": {"do_sample": 1}}, "`do_sample` must be a boolean"),
        (
            "text-generation",
            {"inputs": "hi", "parameters": {"generate_kwargs": {"num_beams": [1]}}},
            "`num_beams` must be an integer",
        ),
        (
            "automatic-speech-recognition",
            {"inputs": b"", "parameters": {"generate_kwargs": {"task": "anything"}}},
            "`task` must be one of",
        ),
        (
            "token-classification",
            {"inputs": "hi", "parameters": {"aggregation_strategy": "other"}},
            "`aggregation_strategy` must be one of",
        ),
        ("text-classification", {"inputs": "hi", "parameters": {"truncation": 1}}, "`truncation` must be one of"),
        (
            "zero-shot-classification",
            {"inputs": "hi", "parameters": {"candidate_labels": ["a"], "hypothesis_template": "{0.__class__}"}},
            "`hypothesis_template` must be a string whose only placeholder",
        ),
        # a string in a media position is a path or a URL to the pipeline
        ("image-classification", {"inputs": {"images": "/etc/passwd"}}, "`images` must be the media content itself"),
        ("image-classification", {"inputs": {"images": [b"", "http://x"]}}, "`images` must be the media content itself"),
        (
            "visual-question-answering",
            {"inputs": {"image": "http://x", "question": "q"}},
            "`image` must be the media content itself",
        ),
        ("question-answering", {"inputs": {"question": {"a": 1}, "context": "c"}}, "`question` must be a string"),
        (
            "table-question-answering",
            {"inputs": {"query": "q", "table": {"a": "/etc/passwd"}}},
            "`table` must be a dict of column name",
        ),
    ],
)
def test_a_listed_keyword_with_a_value_of_another_type_never_reaches_the_pipeline(task, body, message):
    handler = HuggingFaceHandler(FakePipeline(task))

    with pytest.raises(ValueError, match=message):
        handler(body)
    assert handler.pipeline.calls == []


def test_text_to_image_values_are_checked_too():
    handler = HuggingFaceHandler(FakeDiffusersPipeline())

    with pytest.raises(ValueError, match="`num_inference_steps` must be an integer"):
        handler({"inputs": "a cat", "parameters": {"num_inference_steps": "two"}})
    with pytest.raises(ValueError, match="`target_size` must be a dict"):
        handler({"inputs": "a cat", "parameters": {"target_size": {"height": 8, "width": 8, "other": 1}}})
    assert handler.pipeline.calls == []


def test_null_asks_for_the_default():
    handler = HuggingFaceHandler(FakePipeline("text-classification"))

    handler({"inputs": "hi", "parameters": {"top_k": None}})
    assert handler.pipeline.calls == [("hi", {"top_k": None})]


def test_decoded_media_and_plain_templates_are_accepted():
    handler = HuggingFaceHandler(FakePipeline("visual-question-answering"))
    handler({"inputs": {"image": b"png", "question": "q"}, "parameters": {"top_k": 1}})
    assert handler.pipeline.calls == [(None, {"image": b"png", "question": "q", "top_k": 1})]

    handler = HuggingFaceHandler(FakePipeline("zero-shot-classification"))
    handler({"inputs": "hi", "parameters": {"candidate_labels": "a, b", "hypothesis_template": "About {}."}})
    assert handler.pipeline.calls[0][1]["hypothesis_template"] == "About {}."


def test_a_number_or_a_boolean_sent_as_a_string_reaches_the_pipeline_as_the_value():
    handler = HuggingFaceHandler(FakePipeline("text-generation"))

    handler(
        {
            "inputs": "hi",
            "parameters": {
                "max_new_tokens": "5",
                "temperature": "0.7",
                "top_p": "1",
                "repetition_penalty": "1e0",
                "do_sample": "True",
                "generate_kwargs": {"num_beams": "-2", "use_cache": "false"},
            },
        }
    )
    kwargs = handler.pipeline.calls[0][1]
    assert kwargs == {
        "max_new_tokens": 5,
        "temperature": 0.7,
        "top_p": 1,
        "repetition_penalty": 1.0,
        "do_sample": True,
        "num_beams": -2,
        "use_cache": False,
    }
    assert [type(value) for value in kwargs.values()] == [int, float, int, float, bool, int, bool]


def test_a_nested_generation_setting_sent_as_a_string_is_converted_in_place():
    handler = HuggingFaceHandler(FakePipeline("automatic-speech-recognition"))

    handler({"inputs": b"", "parameters": {"generate_kwargs": {"num_beams": "2", "language": "french"}}})
    assert handler.pipeline.calls == [(b"", {"generate_kwargs": {"num_beams": 2, "language": "french"}})]


@pytest.mark.parametrize(
    "parameters,expected_kwargs",
    [
        ({"return_all_scores": True}, {"top_k": None}),
        ({"return_all_scores": "true"}, {"top_k": None}),
        # an explicit `top_k` wins
        ({"return_all_scores": True, "top_k": 2}, {"top_k": 2}),
        ({"return_all_scores": False, "top_k": 2}, {"top_k": 2}),
        # false and `null` ask for nothing: the default applies, as if it had not been sent
        ({"return_all_scores": False}, {}),
        ({"return_all_scores": "false"}, {}),
        ({"return_all_scores": None}, {}),
    ],
)
def test_return_all_scores_is_read_as_top_k_and_never_forwarded(parameters, expected_kwargs):
    handler = HuggingFaceHandler(FakePipeline("text-classification"))

    handler({"inputs": ["hi"], "parameters": parameters})
    assert handler.pipeline.calls == [(["hi"], expected_kwargs)]


def test_return_all_scores_is_read_ahead_of_the_api_inference_default_top_k(monkeypatch):
    monkeypatch.setenv("API_INFERENCE_COMPAT", "true")
    handler = HuggingFaceHandler(FakePipeline("text-classification"))

    handler({"inputs": "hi", "parameters": {"return_all_scores": True}})
    assert handler.pipeline.calls == [(["hi"], {"top_k": None})]

    # false leaves that default in place
    handler({"inputs": "hi", "parameters": {"return_all_scores": False}})
    assert handler.pipeline.calls[1] == (["hi"], {"top_k": 5})


def test_return_all_scores_must_be_a_boolean_and_belongs_to_text_classification_only():
    handler = HuggingFaceHandler(FakePipeline("text-classification"))
    with pytest.raises(ValueError, match="`return_all_scores` must be a boolean"):
        handler({"inputs": "hi", "parameters": {"return_all_scores": "/etc/passwd"}})
    assert handler.pipeline.calls == []

    handler = HuggingFaceHandler(FakePipeline("fill-mask"))
    with pytest.raises(ValueError, match="not supported for task"):
        handler({"inputs": "a [MASK]", "parameters": {"return_all_scores": True}})
    assert handler.pipeline.calls == []


def test_feature_extraction_settings_of_other_servers_are_accepted_and_left_out_of_the_call():
    handler = HuggingFaceHandler(FakePipeline("feature-extraction"))

    handler(
        {
            "inputs": "hi",
            "parameters": {
                "normalize": "true",
                "prompt_name": "query",
                "truncate": True,
                "truncation_direction": "Right",
                "truncation": True,
            },
        }
    )
    assert handler.pipeline.calls == [("hi", {"truncation": True})]


@pytest.mark.parametrize(
    "task,parameters,message",
    [
        ("feature-extraction", {"normalize": "yes"}, "`normalize` must be a boolean"),
        ("feature-extraction", {"prompt_name": ["query"]}, "`prompt_name` must be a string"),
        ("feature-extraction", {"truncation_direction": "up"}, "`truncation_direction` must be one of"),
        # ignored for feature-extraction only
        ("fill-mask", {"normalize": True}, "not supported for task"),
    ],
)
def test_an_ignored_keyword_is_still_checked(task, parameters, message):
    handler = HuggingFaceHandler(FakePipeline(task))

    with pytest.raises(ValueError, match=message):
        handler({"inputs": "hi", "parameters": parameters})
    assert handler.pipeline.calls == []
