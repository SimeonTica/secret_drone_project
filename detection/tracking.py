"""Local MLflow experiment tracking (no server needed).

Runs are stored in `mlflow.db` (SQLite) and artifacts in `mlartifacts/` at the repo
root; both are git-ignored. Browse them with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

then open http://127.0.0.1:5000.
"""

from contextlib import contextmanager
from pathlib import Path

import mlflow

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (REPO_ROOT / "mlartifacts").as_uri()


def setup(experiment: str = "person-detection") -> None:
    """Point MLflow at the local store and select (or create) the experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(experiment)


@contextmanager
def run(name: str, params: dict | None = None, experiment: str = "person-detection"):
    """Start a run, log params, and yield it. Use `mlflow.log_metric(s)` inside."""
    setup(experiment)
    with mlflow.start_run(run_name=name) as active:
        if params:
            mlflow.log_params(params)
        yield active
