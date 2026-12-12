"""Формат и загрузка доверенного локального артефакта Experiment 5."""

import hashlib
import io
import json
from math import isfinite
from importlib.metadata import version

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from avito_price_extraction.models import transport_top2 as top2
from avito_price_extraction.models.inference import digest
from avito_price_extraction.paths import PROJECT_ROOT


TAU_STAR = 0.23165361640504603
LR_PARAMS = {"C": 1.0, "solver": "liblinear", "class_weight": None, "max_iter": 500,
             "random_state": 42, "l1_ratio": 0.0, "fit_intercept": True}
FEATURE_CODE = (
    "data/dialogue_data.py", "extraction/baseline.py", "extraction/candidate_generator.py",
    "features/candidate_features.py", "models/transport_top2.py", "models/inference.py",
)


class ArtifactError(ValueError):
    """Ошибка совместимости или чтения артефакта второго уровня."""


def feature_contract():
    return {"format_version": 1, "feature_schema_version": 1, "names": list(top2.FEATURE_NAMES),
            "dtype": "float64", "orientation": "top2_relative_to_top1", "positive_class": 1}


def feature_code_hashes():
    paths = [f"src/avito_price_extraction/{name}" for name in FEATURE_CODE]
    return {name: digest(PROJECT_ROOT / name) for name in paths}


def best_binding(stage):
    path = stage / "frozen_config.json"
    raw = path.read_bytes()
    spec = json.loads(raw)["models"]["BEST"]
    best_sha256 = digest(stage / "BEST.joblib")
    if spec["sha256"] != best_sha256 or spec["thresholds"][top2.TRANSPORT] != TAU_STAR:
        raise ArtifactError("BEST Stage 4.2 расходится с замороженной конфигурацией")
    return {"best_sha256": best_sha256, "frozen_config_sha256": hashlib.sha256(raw).hexdigest(),
            "thresholds": spec["thresholds"]}


def thresholds(tau_fit):
    return {"tau_fit": tau_fit, "tau_star": TAU_STAR, "swap_probability": top2.SWAP_THRESHOLD,
            "candidate_comparison": ">", "probability_comparison": ">"}


def verify_estimator(model):
    n = len(top2.FEATURE_NAMES)
    if (type(model) is not LogisticRegression
            or model.get_params() != LogisticRegression(**LR_PARAMS).get_params()
            or getattr(model, "n_features_in_", None) != n
            or not np.array_equal(getattr(model, "classes_", None), [0, 1])
            or getattr(model, "coef_", np.empty(0)).shape != (1, n)
            or getattr(model, "intercept_", np.empty(0)).shape != (1,)
            or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
        raise ArtifactError("Некорректная или несовместимая Logistic Regression")


def load_reranker(directory, best):
    """Проверяет манифест и байты модели до загрузки joblib."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        policy = manifest["thresholds"]
        tau_fit = policy["tau_fit"]
        if (type(tau_fit) not in (int, float) or not isfinite(tau_fit) or not 0 <= tau_fit <= 1
                or policy != thresholds(tau_fit)
                or manifest["feature_contract"] != feature_contract()
                or manifest["training_parameters"] != {**LR_PARAMS, "regularization": "L2"}
                or manifest["best"] != best or manifest["feature_code_sha256"] != feature_code_hashes()
                or manifest["environment"]["scikit-learn"] != version("scikit-learn")):
            raise ArtifactError("Манифест переранжировщика несовместим с рабочим контрактом")
        raw = (directory / "reranker.joblib").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["model_sha256"]:
            raise ArtifactError("Расходится SHA-256 reranker.joblib")
        try:
            model = joblib.load(io.BytesIO(raw))
        except Exception as error:
            raise ArtifactError("Не удалось десериализовать reranker.joblib") from error
        verify_estimator(model)
        return model
    except ArtifactError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ArtifactError("Ошибка структуры или чтения артефакта переранжировщика") from error
