"""
Entry point for the predictive pipeline.

Run with:
    python main.py                          (binary COMPAS: config.yaml)
    python main.py config_multiclass.yaml   (3 classes: score_text)


This orchestrates the full pipeline:
    load config
    -> load data
    -> clean data
    -> remove duplicate training rows
    -> split features/target
    -> lock final test set
    then, for EVERY model in config.yaml -> models, one after another:
    -> stratified 5-fold cross-validation on development data
       (every metric in cv.metrics, out-of-fold probabilities)
    -> no-model floor (dummy) on the same folds
    -> optional tuning on cv.selection_metric (nested CV)
    -> optional threshold tuning (two classes): the yes/no threshold is
       chosen on each fold's training rows, after the hyperparameters
    -> out-of-fold evaluation (confusion matrix, fairness)
    -> refit final model on the full development set
    -> save the report and add one row to the scoreboard
    finally: save the best model's fitted pipeline (output.model_path),
    which predict.py loads to predict new people (and, for two
    classes, its yes/no threshold next to it: model_threshold.json),
    and explain it (W13, explain.enabled): permutation importance,
    SHAP and LIME, plots in results/explain_<run>/.
"""
import os
import sys

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import shutil
import tempfile
from datetime import datetime

import optuna
import yaml

from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    split_features_target,
    split_dev_test,
)
from src.model import build_pipeline
from src.evaluate import (
    build_scorers,
    cross_validate_pipeline,
    cv_report,
    oof_classification_report,
    fairness_report,
    corrected_paired_test,
    with_tuned_threshold,
    oof_thresholds,
    threshold_comparison_report,
)
from src.explain import explain_global, explain_rows
from src.results import save_model, save_run, save_scores, save_threshold, threshold_path, versions_path
from src.tuning import (
    tune_pipeline,
    nested_cross_validate,
    tuning_report,
)



def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():

    #   python main.py                        -> config.yaml (binary COMPAS)
    #   python main.py config_multiclass.yaml -> the 3-class problem

    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    print(f"Config: {config_path}")
    config = load_config(config_path)

    # 1. LOAD DATA ---------------------------------------------------

    df_raw = load_data(config["data"]["path"])

    # 2. CLEAN DATA  -----------------------------------------------
    # General cleaning only:
    # placeholders -> NaN, category cleanup, invalid values,
    # redundant-column removal.
    # clean_dataset() does NOT remove rows anymore.
    df_clean = clean_dataset(
        df_raw,
        config["diagnostics"],
    )

    # 3. REMOVE DUPLICATES -------------------------------------------
    # Duplicate removal is training-dataset preparation.
    # It is kept separate from general cleaning.
    df_clean = drop_duplicate_rows(
        df_clean,
        id_column=config["diagnostics"].get("id_column"),
    )


    # 4. SPLIT FEATURES / TARGET / EXTRAS ---------------------------------------------------------
    mnar_sources = config["preprocessing"].get(
        "mnar_indicator_sources",
        [],
    )

    X, y, extras = split_features_target(
        df_clean,
        config["data"],
        mnar_sources,
    )

    # 4b. TARGET AS NUMBERS 0, 1, 2, ... ------------------------------
    # XGBoost only accepts classes written as 0, 1, 2, ..., so every
    # model gets the target as numbers.
    #   binary COMPAS: 0/1 stays 0/1 (nothing changes)
    #   three classes: High/Low/Medium -> 0/1/2 (alphabetical order)
    # class_names remembers the names, so the reports can show them.
    label_encoder = LabelEncoder().fit(y)
    y = pd.Series(label_encoder.transform(y), index=y.index, name=y.name)
    class_names = label_encoder.classes_
    print("Classes: " + ", ".join(f"{i} = {name}" for i, name in enumerate(class_names)))


    # 5. LOCK FINAL TEST SET ---------------------------------------------
    # The 20% test set is created once and remains untouched.
    # Cross-validation happens ONLY on X_dev / y_dev.
    (
        X_dev,
        X_test,
        y_dev,
        y_test,
        extras_dev,
        extras_test,
    ) = split_dev_test(
        X,
        y,
        extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

    # ---------------------------------------------------------
    # RUN EVERY MODEL IN config.yaml -> models, ONE AFTER ANOTHER
    # ---------------------------------------------------------
    # The data above is loaded, cleaned and split ONCE.
    # Each model then goes through steps 6-13 in run_model(),
    # with the same folds, so all runs stay comparable.
    model_configs = config.get("models") or [config["model"]]
    summary = []

    for i, model_config in enumerate(model_configs, start=1):
        print("\n" + "=" * 70)
        print(f"[{i}/{len(model_configs)}] {model_config['type']}")
        print("=" * 70)

        # Same config, with "model" set to the model of this round.
        run_config = {**config, "model": model_config}
        summary.append(run_model(run_config, X_dev, y_dev, extras_dev, len(X_test), class_names))

    selection_metric = config["cv"]["selection_metric"]
    print("\n" + "=" * 70)
    print(f"Done: {len(summary)} models   ({selection_metric}, mean ± std over the folds; best first)")
    print("=" * 70)
    for s in sorted(summary, key=lambda s: s["mean"], reverse=True):
        print(f"  {s['model']:<24s} {s['mean']:.3f} ± {s['std']:.3f}"
              f"   {'tuned' if s['tuned'] else 'untuned'}   report: {s['report']}")

    # ---------------------------------------------------------
    # SAVE THE BEST MODEL (W10): what predict.py loads
    # ---------------------------------------------------------
    # Every model above was refit on all development rows. The one
    # with the best cross-validated score is saved: the whole fitted
    # Pipeline (cleaning rules aside), with every learned value
    # (imputer, encoder, scaler, model).
    best = max(summary, key=lambda s: s["mean"])
    # The library versions are saved next to it (B4): a model should be
    # loaded with the same scikit-learn / XGBoost it was saved with.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    save_model(best["pipeline"], model_path)
    print(f"\nSaved the best model ({best['model']}, {selection_metric} {best['mean']:.3f}) -> {model_path}"
          f"   (library versions -> {versions_path(model_path)})")

    # Two classes: its yes/no threshold is saved next to it (0.5 when not
    # tuned), so predict.py answers yes/no like the evaluated model.
    if len(class_names) == 2:
        save_threshold(best["threshold"], best["threshold_metric"], model_path)
        print(f"Saved its threshold ({best['threshold']:.3f}, "
              f"{'tuned on ' + best['threshold_metric'] if best['threshold_metric'] else 'not tuned'})"
              f" -> {threshold_path(model_path)}")

    # ---------------------------------------------------------
    # EXPLAIN THE SAVED MODEL (W13)
    # ---------------------------------------------------------
    # The model that predict.py uses is the one worth explaining.
    # Global: permutation importance (on the same folds) and mean |SHAP|.
    # Local: SHAP and LIME for the people in explain.ids.
    # Plots -> results/explain_<run>/; the text is printed and added
    # to that model's report.
    explain_config = config.get("explain") or {}
    if explain_config.get("enabled", False):
        if len(class_names) != 2:
            print("\nexplain: only for two classes (probability of class 1); skipped.")
        else:
            print(f"\nExplaining the saved model ({best['model']}) ... permutation importance refits it once per fold",
                  flush=True)
            explain_dir = os.path.join(config.get("output", {}).get("results_dir", "results"),
                                       f"explain_{best['run']}")
            explanations = explain_global(best["pipeline"], X_dev, y_dev, build_cv(config["cv"]),
                                          config, explain_dir)

            # The people to explain, found by their id in the cleaned data.
            id_column = config["diagnostics"].get("id_column")
            ids = df_clean[id_column].loc[X_dev.index]
            wanted = explain_config.get("ids") or []
            rows = X_dev[ids.isin(wanted).to_numpy()]
            rows.index = ids[rows.index]
            missing = [i for i in wanted if i not in set(rows.index)]
            if missing:
                explanations += f"\nids not in the development set (skipped): {missing}\n"
            explanations += explain_rows(best["pipeline"], X_dev, rows, config, explain_dir)

            print(explanations)
            with open(best["report"], "a", encoding="utf-8") as f:
                f.write("\n" + explanations)


def build_cv(cv_config: dict) -> StratifiedKFold:
    """The outer folds from config.yaml -> cv. Same settings = the same folds every time."""
    shuffle = cv_config.get("shuffle", True)
    return StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=shuffle,
        random_state=cv_config.get("random_state") if shuffle else None,
    )


def run_model(config, X_dev, y_dev, extras_dev, n_test, class_names):
    """
    Steps 6-13 for ONE model (config["model"]): cross-validation,
    no-model floor, optional tuning (nested CV), reports, refit,
    scoreboard row and saved report. Returns a short summary.
    """
    model_type = config["model"]["type"]
    # The model name is in the run id, so two models that finish
    # in the same second do not overwrite each other's report.
    run = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{model_type}"
    selection_config = config.get("feature_selection", {})
    selection_enabled = selection_config.get("enabled", False)
    imputation = config["preprocessing"].get("imputation", {})
    imputer = imputation.get("numeric_strategy", "median")
    if imputation.get("use_categorical", False):
        imputer += "+categorical"       # B2: the imputer also sees the categorical columns
    # W11: which anomaly detector adds the anomaly_score column ("none" = no column)
    anomaly_config = config.get("anomaly") or {}
    anomaly = anomaly_config.get("method", "none")
    # Threshold tuning: two classes only. With 3+ classes the answer stays
    # the class with the highest probability.
    threshold_config = config.get("threshold") or {}
    threshold_metric = threshold_config.get("metric", "balanced_accuracy")
    threshold_enabled = threshold_config.get("enabled", False) and len(class_names) == 2

    # ---------------------------------------------------------
    # 6. METRICS AND STRATIFIED CROSS-VALIDATION
    # ---------------------------------------------------------
    # Every metric in cv.metrics is reported;
    # cv.selection_metric is the one tuning maximises
    # and runs are ranked by.
    cv_config = config["cv"]
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)

    cv = build_cv(cv_config)

    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   imputer: {imputer}   |   anomaly: {anomaly}"
          + ("   |   feature selection: on" if selection_enabled else "")
          + (f"   |   threshold: tuned on {threshold_metric}" if threshold_enabled else ""))
    print(f"Data:  {len(X_dev)} development rows   |   "
          f"{n_test} test rows locked away (not used)")

    # ---------------------------------------------------------
    # 7. BUILD THE WHOLE PIPELINE
    # ---------------------------------------------------------
    # Preprocessing (and feature selection, if enabled) MUST be
    # inside the sklearn Pipeline, so every CV fold learns its own
    # imputations, encoding, scaling and selected features
    # using only that fold's training data.
    #
    # Cache folder: a new, empty folder for this run (deleted at the
    # end). The Pipeline stores each fitted prep/select step there and
    # reuses it when the same step is fitted on the same rows again
    # (a later tuning trial on the same fold). Same results, less time.
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")

    pipeline = build_pipeline(
        config["preprocessing"],
        config["model"],
        selection_config,
        memory=cache_dir,
        anomaly_config=anomaly_config,
    )

    # Inner folds: Optuna tunes on them (step 9), and the threshold is
    # chosen with them. Created here, so threshold tuning also works
    # with tuning off.
    tuning_config = config.get("tuning", {})
    inner_cv = StratifiedKFold(
        n_splits=tuning_config.get("n_splits", cv_config["n_splits"]),
        shuffle=True,
        random_state=tuning_config.get("random_state"),
    )
    threshold_scorer = build_scorers([threshold_metric])[threshold_metric] if threshold_enabled else None

    # ---------------------------------------------------------
    # 8. CROSS-VALIDATE ON DEVELOPMENT SET (+ NO-MODEL FLOOR)
    # ---------------------------------------------------------
    # With threshold tuning, each fold's copy also chooses its threshold
    # with the inner folds of that fold's training rows; its metrics use it.
    floor_pipeline = build_pipeline(
        config["preprocessing"],
        {"type": "dummy"},
    )

    floor_scores, _ = cross_validate_pipeline(
        floor_pipeline, X_dev, y_dev, cv,
        {selection_metric: scorers[selection_metric]},
        selection_metric, n_jobs,
    )

    fold_scores, oof_proba = cross_validate_pipeline(
        with_tuned_threshold(pipeline, threshold_scorer, inner_cv) if threshold_enabled else pipeline,
        X_dev, y_dev, cv,
        scorers, selection_metric, n_jobs,
    )

    floor = floor_scores["validation"].mean()
    untuned = fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")

    report = (
        f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
        + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
        + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}"
    )

    final_scores = fold_scores

    # ---------------------------------------------------------
    # 9. HYPERPARAMETER TUNING (OPTIONAL)
    # ---------------------------------------------------------
    tuning_enabled = tuning_config.get("enabled", False)
    search_spaces = tuning_config.get("search_spaces") or {}

    # With many models in one go, a model without a search space is
    # run untuned instead of stopping all the models after it.
    if tuning_enabled and model_type not in search_spaces:
        print(f"\nNo tuning.search_spaces for '{model_type}' in config.yaml: "
              f"this model is run untuned.")
        tuning_enabled = False

    if tuning_enabled:

        search_space = dict(search_spaces[model_type] or {})

        # Feature selection's own hyperparameters are tuned with the model.
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})

        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        # inner_cv: created before step 8 (tuning.n_splits, tuning.random_state).

        # 1. Honest estimate on the same outer folds;
        #    its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)

        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv,
            scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
            threshold_scorer=threshold_scorer,
        )

        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")

        report += "\n\n" + cv_report(
            final_scores, metrics, selection_metric,
            "Nested cross-validation (the tuning procedure, estimated honestly)",
        )

        # 2. The hyperparameters that are kept:
        #    the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(
            pipeline, X_dev, y_dev, inner_cv,
            scorers[selection_metric],
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
        )

        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")

        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    # ---------------------------------------------------------
    # 10. EVERY METRIC, CONFUSION MATRIX, FAIRNESS
    # ---------------------------------------------------------
    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}"
          f"{', tuned threshold' if threshold_enabled else ''}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")


    # The reports use the class names, not the numbers 0/1/2.
    y_dev_named = pd.Series(class_names[y_dev], index=y_dev.index)
    oof_proba_named = oof_proba.set_axis(class_names, axis=1)

    # Threshold tuning: each row is answered yes/no with the threshold of
    # the fold where it was a validation row (chosen without that row).
    report_threshold = 0.5
    if threshold_enabled:
        report_threshold = oof_thresholds(final_scores, cv, X_dev, y_dev)
        fold_thresholds = "  ".join(f"{t:.3f}" for t in final_scores["threshold"])
        print(f"\nThreshold per fold ({threshold_metric}, chosen on each fold's training rows): {fold_thresholds}")
        comparison = threshold_comparison_report(
            y_dev_named, oof_proba_named, report_threshold, extras_dev,
            sensitive_attr=config["data"]["sensitive_attr"], threshold_metric=threshold_metric,
        )
        print(f"\n{comparison}")
        report += (f"\n\nThreshold per fold ({threshold_metric}, chosen on each fold's training rows): "
                   f"{fold_thresholds}\n\n{comparison}")

    report += "\n\n" + oof_classification_report(y_dev_named, oof_proba_named, threshold=report_threshold)
    fairness_config = config.get("fairness", {})
    report += "\n" + fairness_report(
        y_dev_named,
        oof_proba_named,
        extras_dev,
        sensitive_attr=config["data"]["sensitive_attr"],
        threshold=report_threshold,
        positive_class=fairness_config.get("positive_class"),
        compare_compas=fairness_config.get("compare_compas_score", True),
    )


    # ---------------------------------------------------------
    # 11. REFIT FINAL MODEL ON ALL DEVELOPMENT DATA
    # ---------------------------------------------------------
    # X_test / y_test are still NOT scored here.
    pipeline.fit(X_dev, y_dev)

    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    # The final threshold, chosen once: cross-validation (inner folds)
    # on all development rows. The saved model stays the plain Pipeline;
    # the threshold is saved next to it (main() -> model_threshold.json).
    final_threshold = 0.5
    if threshold_enabled:
        final_threshold = float(
            with_tuned_threshold(pipeline, threshold_scorer, inner_cv).fit(X_dev, y_dev).best_threshold_
        )
        refit += f"\nFinal threshold ({threshold_metric}, CV on all development rows): {final_threshold:.3f}"
        report += refit.splitlines()[-1] + "\n"

    # Which features the final model actually uses.
    all_features = pipeline.named_steps["prep"].get_feature_names_out()
    if "anomaly" in pipeline.named_steps:
        # W11: the anomaly step adds one more column, anomaly_score
        all_features = pipeline.named_steps["anomaly"].get_feature_names_out(all_features)
    if "select" in pipeline.named_steps:
        selector = pipeline.named_steps["select"]
        kept = list(all_features[selector.get_support()])
        votes = ", ".join(f"{name}={v}" for name, v in zip(all_features, selector.votes_))
        features = (f"Features kept: {len(kept)} of {len(all_features)} "
                    f"(min_votes = {selector.min_votes}): {', '.join(kept)}\n"
                    f"Votes (of 3): {votes}")
    else:
        features = (f"Features kept: all {len(all_features)} "
                    f"(feature selection off): {', '.join(all_features)}")
    report += features + "\n"

    # ---------------------------------------------------------
    # 12. SCOREBOARD: ONE ROW PER RUN, ALL RUNS IN ONE FILE
    # ---------------------------------------------------------
    # Only runs on the same data, cleaning and folds are comparable.
    # If any of those change, delete results/runs.csv and start again.
    row = {
        "run": run,
        "data": config["data"]["path"],
        "model": model_type,
        "tuned": tuning_enabled,
        "feature_selection": selection_enabled,
        "encoder": config["preprocessing"]["encoder"],
        "scaler": config["preprocessing"]["scaler"],
        "imputer": imputer,
        "anomaly": anomaly,
        "threshold_metric": threshold_metric if threshold_enabled else "none",
        "threshold": final_threshold,
        "params": str(config["model"].get("params")),
        "tuned_params": str(study.best_params) if tuning_enabled else "",
        "metric": selection_metric,
        "mean": final_scores["validation"].mean(),
        "std": final_scores["validation"].std(ddof=1),
        "untuned": untuned,
        "floor": floor,
        **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)},
        **{f"{name}_mean": final_scores[name].mean() for name in metrics},
    }

    runs = save_scores(
        config.get("output", {}).get("scoreboard", "results/runs.csv"),
        row,
    )

    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)].copy()
    same = same.sort_values("mean", ascending=False)
    # Runs from before W10 have no imputer column: they all used the median.
    same["imputer"] = same["imputer"].fillna("median")
    # Runs from before W11 have no anomaly column: they had no anomaly score.
    if "anomaly" not in same.columns:
        same["anomaly"] = "none"
    same["anomaly"] = same["anomaly"].fillna("none")
    # Runs from before threshold tuning have no threshold columns: they used 0.5.
    for column, old in [("threshold", 0.5), ("threshold_metric", "none")]:
        if column not in same.columns:
            same[column] = old
        same[column] = same[column].fillna(old)

    board = (
        same[["run", "model", "tuned", "feature_selection", "encoder", "scaler", "imputer",
              "anomaly", "threshold", "mean", "std", "untuned", "floor"]]
        .rename(columns={"mean": selection_metric})
        .to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )

    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    # This run against the best other run, on the same folds.
    others = same[same["run"] != run]
    if len(others) > 0:
        best = others.iloc[0]
        folds = [f"fold_{i}" for i in range(1, cv_config["n_splits"] + 1)]
        test = corrected_paired_test(
            final_scores["validation"],
            best[folds].astype(float),
            test_train_ratio=1 / (cv_config["n_splits"] - 1),
        )
        comparison = (
            f"This run vs best other run ({best['model']}"
            f"{', tuned' if best['tuned'] else ''}, imputer {best['imputer']}, anomaly {best['anomaly']}, "
            f"run {best['run']}), "
            f"corrected paired t-test:\n"
            f"  mean diff = {test['mean_diff']:+.4f}   wins = {test['wins']}   "
            f"t = {test['t']:.2f}   p = {test['p_value']:.3f}"
        )
        print(f"\n{comparison}")
        report += f"\n{comparison}\n"

    # ---------------------------------------------------------
    # 13. SAVE RESULTS
    # ---------------------------------------------------------
    path = save_run(
        config.get("output", {}).get("results_dir", "results"),
        run,
        config,
        report,
    )

    # Delete the cache folder and everything in it (it is only
    # useful during this run). ignore_errors: don't crash if Windows
    # still has a file open; the system cleans its temp folder anyway.
    shutil.rmtree(cache_dir, ignore_errors=True)
    # The cache folder is gone; the saved model must not point to it.
    pipeline.set_params(memory=None)

    print(f"\n{refit}\n{features}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")

    return {
        "run": run,               # W13: names the explain_<run> folder
        "model": model_type,
        "tuned": tuning_enabled,
        "mean": final_scores["validation"].mean(),
        "std": final_scores["validation"].std(ddof=1),
        "report": path,
        "pipeline": pipeline,     # fitted on all dev rows; main() saves the best one
        "threshold": final_threshold,                                   # 0.5 when not tuned
        "threshold_metric": threshold_metric if threshold_enabled else None,
    }


if __name__ == "__main__":
    main()
