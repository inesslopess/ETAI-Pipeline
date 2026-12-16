import numpy as np
import pandas as pd
import optuna

from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate import with_tuned_threshold


def tune_pipeline(pipeline, X, y, cv, scorer,
                  search_space: dict, n_trials: int,
                  random_state: int, n_jobs: int = 1):
    """
    Optuna study (seeded TPE sampler). Each trial draws one value per
    entry of `search_space`, sets them on a fresh copy of `pipeline`,
    and returns its mean CV score with `scorer` (the selection metric's).

    Returns an unfitted copy of `pipeline` with the best
    hyperparameters, and the study.
    """

    def objective(trial):
        params = {}

        for name, spec in search_space.items():

            if spec["type"] == "int":
                params[name] = trial.suggest_int(
                    name,
                    spec["low"],
                    spec["high"],
                    step=spec.get("step", 1),
                    log=spec.get("log", False)
            )

            elif spec["type"] == "float":
                params[name] = trial.suggest_float(
                    name, spec["low"], spec["high"],
                    log=spec.get("log", False)
                )

            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(
                    name, spec["choices"]
                )

            else:
                raise ValueError(
                    f"Unknown search-space type for {name}: {spec['type']}. "
                    "Options: int, float, categorical"
                )

        candidate = clone(pipeline).set_params(**params)

        scores = cross_val_score(
            candidate, X, y,
            cv=cv,
            scoring=scorer,
            n_jobs=n_jobs
        )

        trial.set_user_attr("std", float(scores.std(ddof=1)))

        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state)
    )

    study.optimize(objective, n_trials=n_trials)

    best_pipeline = clone(pipeline).set_params(
        **study.best_params
    )

    return best_pipeline, study



def nested_cross_validate(pipeline, X, y, outer_cv, inner_cv, scorers: dict,
                          selection_metric: str, search_space: dict,
                          n_trials: int, random_state: int, n_jobs: int = 1,
                          threshold_scorer=None):
    """
    Honest estimate of the tuning procedure.

    For every outer fold: tune on the outer-training rows (on
    `selection_metric`), refit, and score every metric on the
    outer-validation rows, which took no part in the tuning.

    Threshold tuning (`threshold_scorer` given, two classes only): after
    the hyperparameters are chosen, the yes/no threshold is chosen too,
    with `inner_cv` on the same outer-training rows, to maximise
    `threshold_scorer`. The fold's metrics use that threshold, and the
    row gets a `threshold` column.

    Returns (fold_scores, oof_proba), like cross_validate_pipeline,
    plus `inner_best` and the chosen hyperparameters per fold.
    """
    selection_scorer = scorers[selection_metric]
    rows = []
    classes = np.unique(y)
    oof_proba = np.empty((len(X), len(classes)))


    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        best_pipeline, study = tune_pipeline(
            pipeline, X_train, y_train, inner_cv, selection_scorer,
            search_space, n_trials, random_state, n_jobs
        )

        if threshold_scorer is not None:
            # Second step: the threshold, on this fold's training rows only.
            best_pipeline = with_tuned_threshold(best_pipeline, threshold_scorer, inner_cv)

        best_pipeline.fit(X_train, y_train)

        train_score = selection_scorer(best_pipeline, X_train, y_train)
        val_scores = {
            name: scorer(best_pipeline, X_val, y_val)
            for name, scorer in scorers.items()
        }

        oof_proba[val_idx] = best_pipeline.predict_proba(X_val)

        rows.append({
            "fold": fold,
            "train": train_score,
            "validation": val_scores[selection_metric],
            "gap": train_score - val_scores[selection_metric],
            **val_scores,
            **({"threshold": best_pipeline.best_threshold_} if threshold_scorer is not None else {}),
            "inner_best": study.best_value,
            **study.best_params
        })

    oof_proba = pd.DataFrame(oof_proba, index=X.index, columns=classes)
    return pd.DataFrame(rows), oof_proba



def tuning_report(study, nested_scores: pd.DataFrame,
                  selection_metric: str, top: int = 5) -> str:

    trials = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs")
    )

    trials = trials.rename(
        columns=lambda c: c.replace("params_", "").replace("user_attrs_", "")
    )

    trials = trials.rename(
        columns={"number": "trial", "value": f"mean {selection_metric}"}
    )

    inner = nested_scores["inner_best"].mean()
    outer = nested_scores["validation"].mean()

    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score: {study.best_value:.3f} (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False)
              .head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]

    return "\n".join(lines)
