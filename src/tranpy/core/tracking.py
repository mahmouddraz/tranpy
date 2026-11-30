"""MLflow tracking and Unity Catalog registration of the benchmark."""

from __future__ import annotations

import importlib.metadata
import json
import warnings
from collections.abc import Mapping
from typing import Any

import pandas as pd

from tranpy.core.benchmark import CandidateResult, promotion_decision
from tranpy.core.optional import is_available, require

__all__ = ["log_candidate", "register_model_version"]

CHALLENGER = "challenger"
CHAMPION = "champion"
_METRICS_TAG = "cv_metrics"
_CI_TAG = "cv_metrics_ci"


def _mlflow() -> Any:
    return require("mlflow", "mlflow")


def log_candidate(
    result: CandidateResult,
    *,
    tags: Mapping[str, str] | None = None,
    nested: bool = True,
) -> str:
    """Log a cross-validated candidate as MLflow run; return id."""
    mlflow = _mlflow()
    cand = result.candidate
    with mlflow.start_run(run_name=f"{result.feature_set}/{cand.name}", nested=nested) as run:
        mlflow.set_tags({**dict(tags or {}), "feature_set": result.feature_set})
        mlflow.log_params(
            {
                "model": cand.model,
                "feature_set": result.feature_set,
                "imbalance_method": cand.imbalance.method,
                "threshold_metric": cand.imbalance.threshold or "fixed_0.5",
                **{f"param_{k}": v for k, v in cand.params.items()},
                **{f"sampler_{k}": v for k, v in cand.imbalance.sampler_params.items()},
                "tuned": result.tuned,
                **(
                    {f"tuning_{k}": result.tuning[k] for k in ("n_trials", "inner_folds", "metric")}
                    if result.tuning
                    else {}
                ),
            }
        )
        mlflow.log_metrics(result.metrics())
        if result.tuning:
            mlflow.log_metric("tuning_time_s", float(result.tuning["time_s"]))
            mlflow.log_text(result.tuning["trials"].to_csv(index=False), "tuning_trials.csv")
            mlflow.log_text(
                json.dumps(
                    {
                        "inner_groups": result.tuning["inner_groups"],
                        "best_params": result.tuning["best_params"],
                        "best_value": result.tuning["best_value"],
                    },
                    indent=1,
                    default=str,
                ),
                "tuning_best_params.json",
            )
        folds = pd.DataFrame(
            [
                {"held_out": g, "threshold": t, **s.as_dict()}
                for g, t, s in zip(result.fold_groups, result.thresholds, result.folds, strict=True)
            ]
        )
        mlflow.log_text(folds.to_csv(index=False), "folds.csv")
        for col, table in result.by_stratum.items():
            mlflow.log_text(table.to_csv(index_label=col), f"by_{col}.csv")
        return str(run.info.run_id)


def _gate_metrics(primary_metric: str) -> list[str]:
    keys = [primary_metric, "miss_rate", "average_precision", "roc_auc", "recall", "precision"]
    return list(dict.fromkeys([*keys, "mcc", "balanced_accuracy", "brier"]))


def _gate_bounds(primary_metric: str) -> list[str]:
    return [f"{m}_{b}" for m in dict.fromkeys((primary_metric, "miss_rate")) for b in ("lo", "hi")]


def _metric_tags(metrics: Mapping[str, float], primary_metric: str) -> dict[str, str]:
    tags = {}
    groups = {_METRICS_TAG: _gate_metrics(primary_metric), _CI_TAG: _gate_bounds(primary_metric)}
    for tag, keys in groups.items():
        values = {k: round(float(metrics[k]), 4) for k in keys if k in metrics}
        if values:
            tags[tag] = json.dumps(values, separators=(",", ":"))
    return tags


def _version_metrics(client: Any, name: str, alias: str) -> dict[str, float] | None:
    try:
        version = client.get_model_version_by_alias(name, alias)
    except Exception as exc:
        if "RESOURCE_DOES_NOT_EXIST" in str(exc) or "not found" in str(exc).lower():
            return None
        raise
    raw = version.tags.get(_METRICS_TAG)
    if raw is None:
        return None
    merged = {**json.loads(raw), **json.loads(version.tags.get(_CI_TAG, "{}"))}
    return {k: float(v) for k, v in merged.items()}


def register_model_version(
    model: Any,
    X: pd.DataFrame,
    *,
    registered_name: str,
    metrics: Mapping[str, float],
    primary_metric: str,
    tags: Mapping[str, str],
    pip_requirements: list[str] | None = None,
) -> dict[str, Any]:
    """Log, register and alias a model; needs an active run."""
    mlflow = _mlflow()
    signature = mlflow.models.infer_signature(X.head(50), model.predict_proba(X.head(50))[:, 1])
    fmt, extra = _serialization(mlflow, model, pip_requirements)
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        input_example=X.head(3),
        registered_model_name=registered_name,
        pyfunc_predict_fn="predict_proba",
        **extra,
    )
    client = mlflow.MlflowClient()
    version = str(info.registered_model_version)
    champion = _version_metrics(client, registered_name, CHAMPION)
    promote, reason = promotion_decision(metrics, champion, primary_metric=primary_metric)
    for key, value in {
        **dict(tags),
        **_metric_tags(metrics, primary_metric),
        "serialization_format": fmt,
        "gate": "promoted" if promote else "kept_champion",
        "gate_reason": reason,
    }.items():
        client.set_model_version_tag(registered_name, version, key, value)
    client.set_registered_model_alias(registered_name, CHALLENGER, version)
    if promote:
        client.set_registered_model_alias(registered_name, CHAMPION, version)
    return {"version": version, "promoted": promote, "reason": reason, "serialization_format": fmt}


def _serialization(
    mlflow: Any, model: Any, pip_requirements: list[str] | None
) -> tuple[str, dict[str, Any]]:
    skops_format = getattr(mlflow.sklearn, "SERIALIZATION_FORMAT_SKOPS", None)
    cloudpickle = getattr(mlflow.sklearn, "SERIALIZATION_FORMAT_CLOUDPICKLE", "cloudpickle")
    if skops_format is None:
        warnings.warn(
            "the installed mlflow cannot save scikit-learn models with skops; "
            f"falling back to {cloudpickle} (loading it executes pickled code)",
            RuntimeWarning,
            stacklevel=3,
        )
        return str(cloudpickle), {
            "serialization_format": cloudpickle,
            "pip_requirements": pip_requirements,
        }
    if not is_available("skops.io"):
        warnings.warn(
            f"skops is not installed; falling back to {cloudpickle} "
            "(install 'tranpy-ai[persistence]' to save models safely)",
            RuntimeWarning,
            stacklevel=3,
        )
        return str(cloudpickle), {
            "serialization_format": cloudpickle,
            "pip_requirements": pip_requirements,
        }
    skops_io = require("skops.io", "persistence")
    trusted = list(skops_io.get_untrusted_types(data=skops_io.dumps(model)))
    requirements = pip_requirements
    if requirements is not None and not any(r.strip().startswith("skops") for r in requirements):
        requirements = [*requirements, f"skops=={importlib.metadata.version('skops')}"]
    return str(skops_format), {
        "serialization_format": skops_format,
        "skops_trusted_types": trusted,
        "pip_requirements": requirements,
    }
