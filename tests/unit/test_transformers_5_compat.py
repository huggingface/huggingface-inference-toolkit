"""The toolkit must import on transformers 5.x, which removed the helpers it used to import.

transformers 5.x deleted the availability helpers from `transformers.file_utils` and dropped
TensorFlow support, so `is_tf_available` no longer exists anywhere in the package. These tests hide
those symbols and then import the toolkit, which failed before the fix with
`ImportError: cannot import name 'is_tf_available' from 'transformers.file_utils'`.
"""

import importlib
import sys
import types

import pytest
import transformers


# transformers 4.x still imports `transformers.file_utils` from its own modules, so hiding it breaks
# transformers itself there: this test then passed only when another test had already imported
# `heavy_utils`, and failed when run on its own.
@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason="transformers 4.x imports transformers.file_utils internally",
)
def test_heavy_utils_imports_without_the_removed_file_utils_helpers(monkeypatch):
    # `None` in sys.modules makes any import of the submodule raise ImportError, which is what
    # transformers 5.x does with the helpers it removed from transformers.file_utils.
    monkeypatch.setitem(sys.modules, "transformers.file_utils", None)
    monkeypatch.delitem(sys.modules, "huggingface_inference_toolkit.heavy_utils", raising=False)

    heavy_utils = importlib.import_module("huggingface_inference_toolkit.heavy_utils")

    assert isinstance(heavy_utils.is_tf_available(), bool)
    assert isinstance(heavy_utils.is_torch_available(), bool)


def test_is_tf_available_falls_back_when_transformers_has_no_helper(monkeypatch):
    # A transformers whose utils module carries no TensorFlow helper, as in 5.x. The stand-in is
    # only in place for this test, so transformers' own modules keep working.
    monkeypatch.setitem(sys.modules, "transformers.utils", types.ModuleType("transformers.utils"))

    from huggingface_inference_toolkit.utils import is_tf_available

    assert is_tf_available() is False
