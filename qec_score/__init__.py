"""Novelty-weighted LDPC search score (single CSS code, gamma fixed to 1).

Implements S(C) = gamma * (k/n) * d^2 * G  (d = QDistEvol distance),
with the noise model and BP+OSD decoding setup taken from the SCE paper
(arXiv:2606.24808) and the QDistEvol distance from the codeDistance paper
(arXiv:2603.22532).

gamma (Tanner-graph novelty) is set to 1.0 by default, and we restrict to
single CSS codes.

Note: importing the score pipeline (`score_css_code`) requires the `ldpc`
package. The GF(2) helpers and example codes only need numpy, so they are kept
importable on their own (`from qec_score import gf2, examples`).
"""

from .config import Config
from .weights import css_weight_report

__all__ = ["Config", "css_weight_report", "score_css_code"]


def score_css_code(*args, **kwargs):
    """Lazy wrapper so that `import qec_score` does not require ldpc."""
    from .scoring import score_css_code as _impl
    return _impl(*args, **kwargs)
