# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

__version__ = "0.1"

import os as _os
import sys as _sys

# The request policy lives in flux-scheduler/python/flux_policy (moved from fluxserve/backend/scheduling, 2026-11-02): put
# that directory on the path when it is not importable already. Appended, so that an installed flux_scheduler (the native
# core, e.g. pyenv/site_q35) keeps precedence over the source package next to it.
_POLICY_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
                            "flux-scheduler", "python")
if _os.path.isdir(_os.path.join(_POLICY_DIR, "flux_policy")) and _POLICY_DIR not in _sys.path:
    _sys.path.append(_POLICY_DIR)

# An editable install of flux-scheduler elsewhere in the venv (scikit-build-core's finder, first on sys.meta_path)
# serves its own tree's flux_policy before any sys.path entry. The policy is pure Python, so it is taken from this
# tree (FLUX_POLICY_FROM_VENV=1 keeps the installed one); the native core, flux_scheduler, stays the installed build.
class _TreePolicyFinder:
    root = _POLICY_DIR

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname != "flux_policy" and not fullname.startswith("flux_policy."):
            return None
        from importlib.machinery import PathFinder
        return PathFinder.find_spec(fullname, [cls.root] if fullname == "flux_policy" else path, target)


if (_os.path.isdir(_os.path.join(_POLICY_DIR, "flux_policy")) and _os.environ.get("FLUX_POLICY_FROM_VENV") != "1"
        and "flux_policy" not in _sys.modules
        and not any(getattr(f, "root", None) == _POLICY_DIR for f in _sys.meta_path)):
    _sys.meta_path.insert(0, _TreePolicyFinder)

# Register FluxServe-native configs before any CLI calls AutoConfig.from_pretrained.
from fluxserve.backend.configs.diffusion_gemma import (  # noqa: E402,F401
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from fluxserve.backend.configs.nemotron_diffusion import (  # noqa: E402,F401
    NemotronLabsDiffusionConfig,
)

__all__ = ["__version__"]
