import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.model_selection import StratifiedKFold, train_test_split

__all__ = [
    "PreparedData",
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "METRICS",
    "prepare_data",
    "split_data",
    "split_xy",
    "make_cv_splits",
    "draw_metrics",
    "save_cv_result",
]

_SEED = 42
_HOLDOUT_SIZE = 0.20
_CV_FOLDS = 5
_X_COLUMN_NAMES = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
}
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]
NUMERIC_FEATURES = [
    name for name in _X_COLUMN_NAMES.values() if name not in CATEGORICAL_FEATURES
]
METRICS = ["accuracy", "recall", "roc_auc", "average_precision"]
_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "recall": "Recall (дефолт = 1)",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
}


def prepare_data() -> PreparedData:
    data = pd.read_csv("/Users/sasii/mephi/ml-tuesday/project/data/credit_card_default.csv")
    data = data.rename(columns=_X_COLUMN_NAMES)
    dev, holdout = split_data(data)
    X_dev, y_dev = split_xy(dev)
    return PreparedData(
        X_dev=X_dev,
        y_dev=y_dev,
        folds=make_cv_splits(dev),
        holdout=holdout,
    )

@dataclass
class PreparedData:

    X_dev: pd.DataFrame
    y_dev: pd.Series
    folds: list[tuple[np.ndarray, np.ndarray]]
    holdout: pd.DataFrame


def save_cv_result(search, model_name: str) -> Path:
    best_index = search.best_index_
    metrics = {}

    for metric in METRICS:
        fold_values = np.array(
            [
                search.cv_results_[f"split{fold}_test_{metric}"][best_index]
                for fold in range(search.n_splits_)
            ],
            dtype=float,
        )
        metrics[metric] = {
            "folds": fold_values.tolist(),
            "mean": float(fold_values.mean()),
            "std": float(fold_values.std()),
        }

    result = {
        "model_name": model_name,
        "refit": search.refit,
        "best_params": search.best_params_,
        "metrics": metrics,
    }
    output_path = Path(__file__).resolve().parent / "results" / f"{model_name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")

    return output_path


def draw_metrics(scores: Mapping[str, np.ndarray]) -> Figure:
    metric_values = {
        key: np.asarray(values, dtype=float)
        for key, values in scores.items()
        if key not in {"fit_time", "score_time"}
    }
    if not metric_values:
        raise ValueError("В scores нет метрик")

    metric_names = list(metric_values)
    n_folds = len(metric_values[metric_names[0]])
    if n_folds == 0 or any(
        len(values) != n_folds for values in metric_values.values()
    ):
        raise ValueError("Все метрики должны содержать одинаковое ненулевое число фолдов")

    with sns.axes_style("whitegrid"), sns.plotting_context("notebook"):
        fig, ax = plt.subplots(figsize=(11, 1.9 + 0.85 * len(metric_names)))
        colors = sns.color_palette("deep", n_colors=len(metric_names))

        for position, (name, values) in enumerate(metric_values.items()):
            mean = values.mean()
            std = values.std()
            jitter = (
                np.linspace(-0.13, 0.13, n_folds)
                if n_folds > 1
                else np.array([0.0])
            )
            ax.scatter(
                values,
                position + jitter,
                s=55,
                color=colors[position],
                alpha=0.45,
                edgecolor="white",
                linewidth=0.7,
                zorder=2,
            )
            ax.errorbar(
                mean,
                position,
                xerr=std,
                fmt="o",
                markersize=10,
                color=colors[position],
                ecolor=colors[position],
                elinewidth=2.5,
                capsize=5,
                capthick=2,
                markeredgecolor="white",
                markeredgewidth=1.2,
                zorder=3,
            )
            ax.text(
                1.03,
                position,
                f"{mean:.4f} ± {std:.4f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=11,
                fontweight="bold",
                color=colors[position],
            )

        ax.set_yticks(
            range(len(metric_names)),
            [
                _METRIC_LABELS.get(name, name.replace("_", " ").title())
                for name in metric_names
            ],
        )
        ax.invert_yaxis()
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Значение метрики", labelpad=10)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=11, pad=8)
        sns.despine(ax=ax, left=True)

        fig.suptitle(
            "Качество модели на кросс-валидации",
            x=0.02,
            y=0.97,
            ha="left",
            fontsize=17,
            fontweight="bold",
        )
        fig.text(
            0.02,
            0.905,
            f"{n_folds} фолдов · среднее ± стандартное отклонение",
            ha="left",
            fontsize=11,
            color="#5f6368",
        )
        fig.text(
            0.02,
            0.025,
            "Маленькие точки — отдельные фолды; крупные точки — среднее; линии — ±1 std",
            ha="left",
            fontsize=9,
            color="#5f6368",
        )
        fig.subplots_adjust(left=0.23, right=0.80, top=0.79, bottom=0.20)

    return fig


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev, holdout = train_test_split(
        data,
        test_size=_HOLDOUT_SIZE,
        stratify=data["Y"],
        random_state=_SEED,
    )
    return dev, holdout


def split_xy(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = data.drop(columns=["ID", "Y"])
    y = data["Y"]
    return X, y


def make_cv_splits(dev_data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=_CV_FOLDS, shuffle=True, random_state=_SEED)
    return list(splitter.split(dev_data, dev_data["Y"]))

