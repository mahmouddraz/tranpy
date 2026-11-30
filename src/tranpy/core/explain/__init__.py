"""Model explanations; SHAP, LIME, break-down need [explain] extra."""

from tranpy.core.explain.base import Explanation
from tranpy.core.explain.breakdown import explain_breakdown
from tranpy.core.explain.lime import explain_lime
from tranpy.core.explain.shapley import explain_shap
from tranpy.core.explain.surrogate import GlobalSurrogate, fit_surrogate

__all__ = [
    "Explanation",
    "GlobalSurrogate",
    "explain_breakdown",
    "explain_lime",
    "explain_shap",
    "fit_surrogate",
]
