"""
The keyword arguments a request may reach a pipeline with, and the values each may carry.

The handler spreads the request's `parameters`, and `inputs` when it is a dict, into the pipeline
call as keyword arguments. A pipeline hands the ones it does not know to the tokenizer or to
`model.generate()`, and what those accept grows with every library release: transformers 4.52
added `custom_generate`, which downloads and runs code from a Hub repository. So nothing is
forwarded unless it is listed here, for the task being served: an unknown keyword is an error, and
a task that is not listed accepts no keyword at all.

A known keyword is not enough either: the libraries read more than one kind of value under the
same name, a string where an image is expected being opened as a path or a URL. So every keyword
has a type in `KEYWORD_TYPES`, and a value of any other shape is an error too.

Only add a keyword whose value, in the type given to it, cannot make the library load code, read
a file or open a URL.
"""

import math
import re
from typing import Any, Callable, Dict, FrozenSet, NamedTuple, Optional

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")


class _Type(NamedTuple):
    description: str
    accepts: Callable[[Any], bool]
    # Turns the string form of a value into the value, or raises `ValueError`. Callers do send
    # `"2"` for `2`: what reaches the pipeline is then the number, never the string.
    from_str: Optional[Callable[[str], Any]] = None


def _int_from_str(value: str) -> int:
    # Not `int()` alone: it also takes spaces, underscores and non-ASCII digits
    if not _INT.fullmatch(value):
        raise ValueError(value)
    return int(value)


def _number_from_str(value: str) -> Any:
    if _INT.fullmatch(value):
        return int(value)
    if not _FLOAT.fullmatch(value):
        raise ValueError(value)
    return float(value)


def _bool_from_str(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise ValueError(value)
    return value.lower() == "true"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    # Finite: `"1e999"` spells infinity, and so does a bare `Infinity` in a JSON body
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_str(value: Any) -> bool:
    return isinstance(value, str)


def _is_list_of(accepts: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, list) and all(accepts(item) for item in value)


def _has_no_str(value: Any) -> bool:
    # Decoded media is bytes, an image or an array, alone or in a list: never a string, which the
    # pipeline would open as a path or a URL
    if isinstance(value, (list, tuple)):
        return all(_has_no_str(item) for item in value)
    if isinstance(value, dict):
        return all(_has_no_str(item) for item in value.values())
    return not isinstance(value, str)


def _one_of(*choices: Any) -> _Type:
    # Compared with the type, so that `1` is not taken for `True`
    return _Type(
        f"one of {list(choices)}",
        lambda value: any(type(value) is type(choice) and value == choice for choice in choices),
    )


def _is_plain_template(value: Any) -> bool:
    # The pipeline fills the template with `str.format`, which also resolves attribute and index
    # lookups (`{0.__class__}`): only the bare `{}` placeholder is accepted
    return isinstance(value, str) and "{" not in value.replace("{}", "") and "}" not in value.replace("{}", "")


BOOL = _Type("a boolean", lambda value: isinstance(value, bool), _bool_from_str)
INT = _Type("an integer", _is_int, _int_from_str)
NUMBER = _Type("a number", _is_number, _number_from_str)
STR = _Type("a string", _is_str)
STR_LIST = _Type("a list of strings", _is_list_of(_is_str))
STR_OR_STR_LIST = _Type("a string or a list of strings", lambda value: _is_str(value) or _is_list_of(_is_str)(value))
MEDIA = _Type("the media content itself, not a string", _has_no_str)

KEYWORD_TYPES: Dict[str, _Type] = {
    # generation
    "do_sample": BOOL,
    "compression_ratio_threshold": NUMBER,
    "condition_on_prev_tokens": BOOL,
    "early_stopping": _one_of(True, False, "never"),
    "eos_token_id": _Type("an integer or a list of integers", lambda value: _is_int(value) or _is_list_of(_is_int)(value)),
    "epsilon_cutoff": NUMBER,
    "eta_cutoff": NUMBER,
    "language": STR,
    "length_penalty": NUMBER,
    "logprob_threshold": NUMBER,
    "max_length": INT,
    "max_new_tokens": INT,
    "max_time": NUMBER,
    "min_length": INT,
    "min_new_tokens": INT,
    "min_p": NUMBER,
    "no_repeat_ngram_size": INT,
    "no_speech_threshold": NUMBER,
    "num_beam_groups": INT,
    "num_beams": INT,
    "num_return_sequences": INT,
    "penalty_alpha": NUMBER,
    "repetition_penalty": NUMBER,
    "task": _one_of("transcribe", "translate"),
    # Whisper also takes the list of temperatures to fall back through
    "temperature": _Type(
        "a number or a list of numbers", lambda value: _is_number(value) or _is_list_of(_is_number)(value), _number_from_str
    ),
    "top_k": INT,
    "top_p": NUMBER,
    "typical_p": NUMBER,
    "use_cache": BOOL,
    # tokenizer
    "add_special_tokens": BOOL,
    "clean_up_tokenization_spaces": BOOL,
    "padding": _one_of(True, False, "longest", "max_length", "do_not_pad"),
    "truncation": _one_of(True, False, "longest_first", "only_first", "only_second", "do_not_truncate"),
    # pipelines
    "aggregation_strategy": _one_of("none", "simple", "first", "average", "max"),
    "align_to_words": BOOL,
    "candidate_labels": STR_OR_STR_LIST,
    "chunk_length_s": NUMBER,
    "continue_final_message": BOOL,
    "doc_stride": INT,
    "frame_sampling_rate": INT,
    "function_to_apply": _one_of("sigmoid", "softmax", "none"),
    "handle_impossible_answer": BOOL,
    "handle_long_generation": _one_of("hole"),
    "hypothesis_template": _Type("a string whose only placeholder is `{}`", _is_plain_template),
    "ignore_labels": STR_LIST,
    "lang": STR,
    "mask_threshold": NUMBER,
    "max_answer_len": INT,
    "max_question_len": INT,
    "max_seq_len": INT,
    "model": STR,
    "multi_label": BOOL,
    "normalize": BOOL,
    "num_frames": INT,
    "overlap_mask_area_threshold": NUMBER,
    "prefix": STR,
    "prompt_name": STR,
    "return_all_scores": BOOL,
    "return_full_text": BOOL,
    "return_language": BOOL,
    "return_timestamps": _one_of(True, False, "word", "char"),
    "sequential": BOOL,
    "skip_special_tokens": BOOL,
    "src_lang": STR,
    "stop_sequence": STR,
    "stride": INT,
    "stride_length_s": _Type(
        "a number or a list of two numbers",
        lambda value: _is_number(value) or (_is_list_of(_is_number)(value) and len(value) == 2),
    ),
    "subtask": _one_of("semantic", "instance", "panoptic"),
    "targets": STR_OR_STR_LIST,
    "tgt_lang": STR,
    "threshold": NUMBER,
    "truncate": BOOL,
    "truncation_direction": _one_of("left", "right", "Left", "Right"),
    "word_boxes": _Type(
        "a list of [word, [x0, y0, x1, y1]] pairs",
        _is_list_of(
            lambda pair: isinstance(pair, list)
            and len(pair) == 2
            and _is_str(pair[0])
            and _is_list_of(_is_number)(pair[1])
        ),
    ),
    # text-to-image
    "guidance_scale": NUMBER,
    "height": INT,
    "max_sequence_length": INT,
    "negative_prompt": STR,
    "num_images_per_prompt": INT,
    "num_inference_steps": INT,
    "output_type": STR,
    "seed": INT,
    "target_size": _Type(
        "a dict with an integer `height` and `width`",
        lambda value: isinstance(value, dict)
        and set(value) == {"height", "width"}
        and all(_is_int(item) for item in value.values()),
    ),
    "width": INT,
    # keys of a dict `inputs`
    "context": STR_OR_STR_LIST,
    "image": MEDIA,
    "images": MEDIA,
    "inputs": MEDIA,
    "prompt": STR,
    "query": STR_OR_STR_LIST,
    "question": STR_OR_STR_LIST,
    "sequences": STR_OR_STR_LIST,
    "table": _Type(
        "a dict of column name to list of string or number cells",
        lambda value: isinstance(value, dict)
        and all(
            _is_str(k) and _is_list_of(lambda cell: _is_str(cell) or _is_number(cell))(v) for k, v in value.items()
        ),
    ),
    # A plain prompt or chat messages. The media a chat message carries is resolved by
    # `decode_media_string_input` before the handler runs.
    "text": _Type("a string or a list", lambda value: isinstance(value, (str, list))),
}

# Sampling and search settings of `model.generate()`
GENERATION_PARAMETERS = frozenset(
    {
        "do_sample",
        "early_stopping",
        "eos_token_id",
        "epsilon_cutoff",
        "eta_cutoff",
        "length_penalty",
        "max_length",
        "max_new_tokens",
        "max_time",
        "min_length",
        "min_new_tokens",
        "min_p",
        "no_repeat_ngram_size",
        "num_beam_groups",
        "num_beams",
        "num_return_sequences",
        "penalty_alpha",
        "repetition_penalty",
        "temperature",
        "top_k",
        "top_p",
        "typical_p",
        "use_cache",
    }
)

# Whisper reads these from its generation arguments as well
SPEECH_GENERATION_PARAMETERS = GENERATION_PARAMETERS | {
    "compression_ratio_threshold",
    "condition_on_prev_tokens",
    "language",
    "logprob_threshold",
    "no_speech_threshold",
    "return_timestamps",
    "task",
}

_TOKENIZER = frozenset({"truncation", "padding", "max_length"})
_CLASSIFICATION = frozenset({"function_to_apply", "top_k"})
_TEXT2TEXT = GENERATION_PARAMETERS | {"clean_up_tokenization_spaces", "truncation"}
_QUESTION_ANSWERING = frozenset(
    {
        "doc_stride",
        "handle_impossible_answer",
        "max_answer_len",
        "max_question_len",
        "max_seq_len",
        "top_k",
    }
)

# Per task, the keywords accepted in `parameters`
TASK_PARAMETERS: Dict[str, FrozenSet[str]] = {
    "audio-classification": _CLASSIFICATION,
    # The pipeline takes any keyword it does not name as a generation argument
    "automatic-speech-recognition": SPEECH_GENERATION_PARAMETERS
    | {"chunk_length_s", "generate_kwargs", "return_language", "stride_length_s"},
    "depth-estimation": frozenset(),
    "document-question-answering": _QUESTION_ANSWERING | {"lang", "word_boxes"},
    "feature-extraction": frozenset({"truncation"}),
    "fill-mask": frozenset({"targets", "top_k"}),
    "image-classification": _CLASSIFICATION,
    "image-segmentation": frozenset({"mask_threshold", "overlap_mask_area_threshold", "subtask", "threshold"}),
    "image-text-to-text": frozenset(
        {"continue_final_message", "generate_kwargs", "max_new_tokens", "return_full_text", "stop_sequence"}
    ),
    "image-to-image": frozenset(),
    "image-to-text": frozenset({"generate_kwargs", "max_new_tokens", "prompt"}),
    "object-detection": frozenset({"threshold"}),
    "question-answering": _QUESTION_ANSWERING | {"align_to_words"},
    "summarization": _TEXT2TEXT,
    "table-question-answering": frozenset({"padding", "sequential", "truncation"}),
    # `return_all_scores`: see where the handler reads it
    "text-classification": _CLASSIFICATION | _TOKENIZER | {"return_all_scores"},
    "text-generation": GENERATION_PARAMETERS
    | {
        "add_special_tokens",
        "clean_up_tokenization_spaces",
        "continue_final_message",
        "handle_long_generation",
        "prefix",
        "return_full_text",
        "skip_special_tokens",
        "stop_sequence",
        "truncation",
    },
    "text-to-audio": frozenset({"generate_kwargs"}),
    "text-to-image": frozenset(
        {
            "guidance_scale",
            "height",
            "max_sequence_length",
            "negative_prompt",
            "num_images_per_prompt",
            "num_inference_steps",
            "output_type",
            "seed",
            "target_size",
            "width",
        }
    ),
    "text-to-speech": frozenset({"generate_kwargs"}),
    "text2text-generation": _TEXT2TEXT,
    "token-classification": frozenset({"aggregation_strategy", "ignore_labels", "stride"}),
    "translation": _TEXT2TEXT | {"src_lang", "tgt_lang"},
    "video-classification": _CLASSIFICATION | {"frame_sampling_rate", "num_frames"},
    "visual-question-answering": frozenset({"top_k"}),
    "zero-shot-audio-classification": frozenset({"candidate_labels", "hypothesis_template"}),
    "zero-shot-classification": frozenset({"candidate_labels", "hypothesis_template", "multi_label", "truncation"}),
    "zero-shot-image-classification": frozenset({"candidate_labels", "hypothesis_template"}),
    "zero-shot-object-detection": frozenset({"candidate_labels", "threshold", "top_k"}),
}

# Per task, the keywords accepted in `parameters` and left out of the pipeline call. The Hub lists
# them for the task and clients send them, but they are settings of another server: the
# transformers pipeline has no use for them, and used to drop them without a word.
TASK_IGNORED_PARAMETERS: Dict[str, FrozenSet[str]] = {
    "feature-extraction": frozenset({"normalize", "prompt_name", "truncate", "truncation_direction"}),
    "image-to-image": frozenset({"guidance_scale", "negative_prompt", "num_inference_steps", "prompt", "target_size"}),
    # `InferenceClient.table_question_answering()` sends the model id with every request
    "table-question-answering": frozenset({"model"}),
}

# Per task, the keywords a dict `inputs` may carry
TASK_INPUT_KEYS: Dict[str, FrozenSet[str]] = {
    "depth-estimation": frozenset({"inputs"}),
    "document-question-answering": frozenset({"image", "question"}),
    "image-classification": frozenset({"inputs"}),
    "image-segmentation": frozenset({"inputs"}),
    "image-text-to-text": frozenset({"images", "text"}),
    "image-to-image": frozenset({"images"}),
    "image-to-text": frozenset({"inputs"}),
    "object-detection": frozenset({"images"}),
    "question-answering": frozenset({"context", "question"}),
    "table-question-answering": frozenset({"query", "table"}),
    "text-to-image": frozenset({"prompt"}),
    "visual-question-answering": frozenset({"image", "question"}),
    "zero-shot-classification": frozenset({"sequences"}),
    "zero-shot-image-classification": frozenset({"candidate_labels", "image"}),
    "zero-shot-object-detection": frozenset({"candidate_labels", "image"}),
}


def _check(task: str, where: str, kwargs: Dict[str, Any], allowed: FrozenSet[str]) -> None:
    unknown = sorted(str(key) for key in kwargs if key not in allowed)
    if unknown:
        message = f"{where} {unknown} not supported for task `{task}`. Supported: {sorted(allowed) or 'none'}."
        if task == "text-generation":
            # The sentence `generate()` refuses a keyword with. `InferenceClient.text_generation()`
            # looks for it in a 400, drops the keywords it names and sends the request again.
            message += f" The following `model_kwargs` are not used by the model: {unknown}"
        raise ValueError(message)
    for key, value in list(kwargs.items()):
        # `null` asks for the default, as leaving the keyword out does. `generate_kwargs` is a
        # dict of keywords, checked on its own.
        if value is None or key == "generate_kwargs":
            continue
        expected = KEYWORD_TYPES[key]
        if isinstance(value, str) and expected.from_str is not None:
            try:
                value = kwargs[key] = expected.from_str(value)
            except ValueError:
                pass
        if not expected.accepts(value):
            raise ValueError(f"`{key}` must be {expected.description} for task `{task}`.")


def read_bool(name: str, value: Any) -> Optional[bool]:
    """
    The boolean `value` is or spells, `None` for `null`, and a `ValueError` for anything else.
    For a keyword the handler reads itself instead of forwarding it.
    """
    if isinstance(value, str):
        try:
            value = _bool_from_str(value)
        except ValueError:
            pass
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"`{name}` must be a boolean.")
    return value


def check_pipeline_kwargs(task: str, inputs: Any, parameters: Any) -> None:
    """
    Raise a `ValueError` unless every keyword about to reach the pipeline is accepted for `task`
    and carries a value of the type that keyword takes. A number or a boolean sent as a string is
    replaced, in `inputs` and `parameters` themselves, by the value it spells. A keyword of
    `TASK_IGNORED_PARAMETERS` is checked like any other, then removed from `parameters`.

    Call it last, on what the pipeline is about to be called with: after the handler has renamed
    and flattened the request's keys.
    """
    if task.startswith("translation"):
        # transformers also names the language pair in the task: `translation_en_to_fr`
        task = "translation"

    if not isinstance(parameters, dict):
        raise ValueError(f"`parameters` must be a dict, but a `{type(parameters).__name__}` was provided instead.")
    ignored = TASK_IGNORED_PARAMETERS.get(task, frozenset())
    _check(task, "Parameters", parameters, TASK_PARAMETERS.get(task, frozenset()) | ignored)
    for key in ignored:
        parameters.pop(key, None)

    if "generate_kwargs" in parameters:
        generate_kwargs = parameters["generate_kwargs"]
        if not isinstance(generate_kwargs, dict):
            raise ValueError("`generate_kwargs` must be a dict.")
        _check(
            task,
            "Generation parameters",
            generate_kwargs,
            SPEECH_GENERATION_PARAMETERS if task == "automatic-speech-recognition" else GENERATION_PARAMETERS,
        )

    if isinstance(inputs, dict):
        _check(task, "Input keys", inputs, TASK_INPUT_KEYS.get(task, frozenset()))
