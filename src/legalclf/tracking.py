"""MLflow logging. The tracking store is always the project's own mlruns/ folder."""

from __future__ import annotations

from pathlib import Path

from . import config

EXPERIMENT = "legal-citation-classifier"


def log_run(name: str, params: dict, val: dict, test: dict | None = None, artifacts: tuple[Path, ...] = ()) -> None:
    import mlflow

    mlflow.set_tracking_uri((config.ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({"val_macro_f1": val["macro_f1"], "val_accuracy": val["accuracy"]})
        if test is not None:
            mlflow.log_metrics({"test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
                                "test_weighted_f1": test["weighted_f1"]})
            for lab, v in test["per_class"].items():
                mlflow.log_metric(f"test_f1_{lab.replace(' ', '_')}", v["f1"])
        for a in artifacts:
            mlflow.log_artifact(str(a))
