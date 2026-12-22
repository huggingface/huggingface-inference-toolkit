"""
The keyword arguments a request may reach a pipeline with.

The handler spreads the request's `parameters`, and `inputs` when it is a dict, into the pipeline
call as keyword arguments. A pipeline hands the ones it does not know to the tokenizer or to
`model.generate()`, and what those accept grows with every library release: transformers 4.52
added `custom_generate`, which downloads and runs code from a Hub repository. So nothing is
forwarded unless it is listed here, for the task being served: an unknown keyword is an error, and
a task that is not listed accepts no keyword at all.

Only add a keyword whose value cannot make the library load code, read a file or open a URL.
"""

from typing import Any, Dict, FrozenSet

# Sampling and search settings of `model.generate()`: numbers and booleans only
GENERATION_PARAMETERS = frozenset(
    {
        "do_sample",
        "early_stopping",
        "epsilon_cutoff",
        "eta_cutoff",
        "length_penalty",
        "max_length",
        "max_new_tokens",
        "min_length",
        "min_new_tokens",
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

# Whisper reads these two from its generation arguments
SPEECH_GENERATION_PARAMETERS = GENERATION_PARAMETERS | {"language", "task"}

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
    "automatic-speech-recognition": frozenset(
        {"chunk_length_s", "generate_kwargs", "max_new_tokens", "return_timestamps", "stride_length_s"}
    ),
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
    "text-classification": _CLASSIFICATION | _TOKENIZER,
    "text-generation": GENERATION_PARAMETERS
    | {
        "add_special_tokens",
        "clean_up_tokenization_spaces",
        "continue_final_message",
        "handle_long_generation",
        "prefix",
        "return_full_text",
        "stop_sequence",
        "truncation",
    },
    "text-to-audio": frozenset({"generate_kwargs"}),
    "text-to-image": frozenset(
        {
            "guidance_scale",
            "height",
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
    "zero-shot-classification": frozenset({"candidate_labels", "hypothesis_template", "multi_label"}),
    "zero-shot-image-classification": frozenset({"candidate_labels", "hypothesis_template"}),
    "zero-shot-object-detection": frozenset({"candidate_labels", "threshold", "top_k"}),
}

# Per task, the keywords a dict `inputs` may carry
TASK_INPUT_KEYS: Dict[str, FrozenSet[str]] = {
    "depth-estimation": frozenset({"images"}),
    "document-question-answering": frozenset({"image", "question"}),
    "image-classification": frozenset({"images"}),
    "image-segmentation": frozenset({"images"}),
    "image-text-to-text": frozenset({"images", "text"}),
    "image-to-image": frozenset({"images"}),
    "image-to-text": frozenset({"images"}),
    "object-detection": frozenset({"images"}),
    "question-answering": frozenset({"context", "question"}),
    "table-question-answering": frozenset({"query", "table"}),
    "text-to-image": frozenset({"prompt"}),
    "visual-question-answering": frozenset({"image", "question"}),
    "zero-shot-classification": frozenset({"sequences"}),
}


def _reject_unknown(task: str, where: str, keys: Any, allowed: FrozenSet[str]) -> None:
    unknown = sorted(str(key) for key in keys if key not in allowed)
    if unknown:
        raise ValueError(
            f"{where} {unknown} not supported for task `{task}`. Supported: {sorted(allowed) or 'none'}."
        )


def check_pipeline_kwargs(task: str, inputs: Any, parameters: Any) -> None:
    """
    Raise a `ValueError` unless every keyword about to reach the pipeline is accepted for `task`.

    Call it last, on what the pipeline is about to be called with: after the handler has renamed
    and flattened the request's keys.
    """
    if task.startswith("translation"):
        # transformers also names the language pair in the task: `translation_en_to_fr`
        task = "translation"
    allowed = TASK_PARAMETERS.get(task, frozenset())

    if not isinstance(parameters, dict):
        raise ValueError(f"`parameters` must be a dict, but a `{type(parameters).__name__}` was provided instead.")
    _reject_unknown(task, "Parameters", parameters, allowed)

    if "generate_kwargs" in parameters:
        generate_kwargs = parameters["generate_kwargs"]
        if not isinstance(generate_kwargs, dict):
            raise ValueError("`generate_kwargs` must be a dict.")
        _reject_unknown(
            task,
            "Generation parameters",
            generate_kwargs,
            SPEECH_GENERATION_PARAMETERS if task == "automatic-speech-recognition" else GENERATION_PARAMETERS,
        )

    if isinstance(inputs, dict):
        _reject_unknown(task, "Input keys", inputs, TASK_INPUT_KEYS.get(task, frozenset()))
