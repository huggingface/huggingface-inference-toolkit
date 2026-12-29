"""`is_tf_available` must keep working on transformers 5.x, which no longer has the helper.

transformers 5.x dropped TensorFlow support, so `is_tf_available` no longer exists anywhere in the
package. The toolkit carries its own, which asks transformers while it still exposes the helper and
answers False otherwise.
"""

import sys
import types


def test_is_tf_available_falls_back_when_transformers_has_no_helper(monkeypatch):
    # A transformers whose utils module carries no TensorFlow helper, as in 5.x. The stand-in is
    # only in place for this test, so transformers' own modules keep working.
    monkeypatch.setitem(sys.modules, "transformers.utils", types.ModuleType("transformers.utils"))

    from huggingface_inference_toolkit.utils import is_tf_available

    assert is_tf_available() is False
