#!/usr/bin/env python3
"""Leakage-safe, speaker-fold feature selection.

Selection mode reads/creates the same ASR/demo-derived foldN_train.csv and
foldN_val.csv files as question_ensemble_fusion.py. Split CSVs retain the
complete merged utterance rows; fold membership remains speaker-level. Every
ranking method, vote, and imputation statistic is fitted on that fold's
training speakers only.

The script does not train/evaluate a predictive model. Its final outputs are
the cross-fold consensus feature list and a speaker-level selected-feature CSV.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import (
    RFE,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.preprocessing import StandardScaler
from data import load_examples


ID_CANDIDATES = {"subject_id", "speaker_id", "id", "participant_id", "subject"}
FOLD_TRAIN_RE = re.compile(r"^fold(\d+)_train\.csv$")
FOLD_VAL_RE = re.compile(r"^fold(\d+)_val\.csv$")
FOLD_TEST_RE = re.compile(r"^fold(\d+)_test\.csv$")


def _normalise_ids(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.casefold()


def _id_column(columns: Sequence[str], requested: Optional[str]) -> str:
    if requested:
        if requested not in columns:
            raise ValueError(f"ID column {requested!r} is not present")
        return requested
    for column in columns:
        if str(column).casefold() in ID_CANDIDATES:
            return str(column)
    raise ValueError("Could not infer the speaker ID column; pass --id")


def _read_csv_with_id(path: Path, id_column: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={id_column: "string"})


def _load_labeled_data(args):
    input_columns = pd.read_csv(args.input, nrows=0).columns
    id_col = _id_column(input_columns, args.id)
    if id_col == args.target_col:
        raise ValueError("Input ID column and target column must be different")
    features = _read_csv_with_id(args.input, id_col)

    demo_columns = pd.read_csv(args.demo, nrows=0).columns
    demo_id = _id_column(demo_columns, args.demo_id or id_col)
    required_demo = [args.target_col]
    if args.class_col:
        if args.class_col == args.target_col:
            raise ValueError("--class-col and --target-col must be different")
        required_demo.append(args.class_col)
    missing_demo = [column for column in [demo_id, *required_demo]
                    if column not in demo_columns]
    if missing_demo:
        raise ValueError(f"Demo file is missing columns: {missing_demo}")
    demo = _read_csv_with_id(args.demo, demo_id)

    features["_speaker_key"] = _normalise_ids(features[id_col])
    demo["_speaker_key"] = _normalise_ids(demo[demo_id])
    features = features[features["_speaker_key"].notna()
                        & features["_speaker_key"].ne("")].copy()
    demo = demo[demo["_speaker_key"].notna()
                & demo["_speaker_key"].ne("")].copy()

    feature_ids = set(features["_speaker_key"].unique())
    demo_ids = set(demo["_speaker_key"].unique())
    print(
        f"[io] feature/demo speakers: features={len(feature_ids)}, "
        f"demo={len(demo_ids)}, common={len(feature_ids & demo_ids)}, "
        f"feature_only={len(feature_ids - demo_ids)}, "
        f"demo_only={len(demo_ids - feature_ids)}"
    )

    duplicate_features = int(features["_speaker_key"].duplicated().sum())
    duplicate_demo = int(demo["_speaker_key"].duplicated().sum())
    if duplicate_features:
        warnings.warn(
            f"Input has {duplicate_features} duplicate speaker row(s); "
            "keeping the first row per speaker, as in the original selector."
        )
        features = features.drop_duplicates("_speaker_key", keep="first")
    if duplicate_demo:
        warnings.warn(
            f"Demo has {duplicate_demo} duplicate speaker row(s); "
            "keeping the first row per speaker."
        )
        demo = demo.drop_duplicates("_speaker_key", keep="first")

    # Demographics are authoritative for the target and optional class column.
    collisions = [column for column in required_demo if column in features]
    if collisions:
        features = features.drop(columns=collisions)
    labeled = features.merge(
        demo[["_speaker_key", *required_demo]],
        how="inner",
        on="_speaker_key",
        validate="one_to_one",
    )
    before = len(labeled)
    missing_target_ids = set(
        demo.loc[demo[args.target_col].isna(), "_speaker_key"]
    ) & feature_ids
    labeled = labeled.dropna(subset=[args.target_col]).reset_index(drop=True)
    if len(labeled) != before:
        print(
            f"[io] dropped {before - len(labeled)} merged row(s) with missing "
            f"target ({len(missing_target_ids)} speakers)"
        )
    if labeled.empty:
        raise ValueError("No labeled speakers remain after merging input and demo")

    excluded = {id_col, "_speaker_key", args.target_col}
    if args.class_col:
        excluded.add(args.class_col)
    feature_cols = [column for column in labeled.columns
                    if column not in excluded
                    and pd.api.types.is_numeric_dtype(labeled[column])]
    if not feature_cols:
        raise ValueError("No numeric feature columns found")
    non_numeric = [column for column in labeled.columns
                   if column not in excluded and column not in feature_cols]
    if non_numeric:
        print(f"[io] ignoring {len(non_numeric)} non-numeric column(s): "
              f"{non_numeric[:8]}")
    return labeled, id_col, feature_cols


def _discover_fold_dir(
    splits_dir: Path, required: bool = True,
) -> Tuple[Optional[Path], List[Tuple[int, Path, Path]]]:
    """Prefer direct fold files; accept the current legacy cv_non_test layout."""
    candidates = [splits_dir, splits_dir / "cv_non_test"]
    found = []
    for directory in candidates:
        train_paths = {}
        val_paths = {}
        if not directory.exists():
            continue
        nonstandard = [
            path.name for path in directory.glob("fold*_*.csv")
            if not (FOLD_TRAIN_RE.fullmatch(path.name)
                    or FOLD_VAL_RE.fullmatch(path.name)
                    or FOLD_TEST_RE.fullmatch(path.name))
        ]
        if nonstandard:
            raise ValueError(
                f"Unrecognized fold cache file(s) in {directory}: "
                f"{nonstandard[:8]}"
            )
        for path in directory.glob("fold*_train.csv"):
            match = FOLD_TRAIN_RE.fullmatch(path.name)
            if match:
                train_paths[int(match.group(1))] = path
        for path in directory.glob("fold*_val.csv"):
            match = FOLD_VAL_RE.fullmatch(path.name)
            if match:
                val_paths[int(match.group(1))] = path
        if train_paths or val_paths:
            missing_train = sorted(set(val_paths) - set(train_paths))
            missing_val = sorted(set(train_paths) - set(val_paths))
            if missing_train or missing_val:
                raise ValueError(
                    f"Incomplete folds in {directory}; missing train folds "
                    f"{missing_train}, missing validation folds {missing_val}"
                )
            indices = sorted(train_paths)
            if indices != list(range(len(indices))):
                raise ValueError(
                    f"Fold indices in {directory} must be contiguous from 0; "
                    f"found {indices}"
                )
            found.append((directory, [(i, train_paths[i], val_paths[i])
                                      for i in indices]))
    if len(found) > 1:
        raise ValueError(
            f"Both {splits_dir} and {splits_dir / 'cv_non_test'} contain fold "
            "files. Pass the directory containing the intended canonical folds."
        )
    if not found:
        if not required:
            return None, []
        raise FileNotFoundError(
            f"No foldN_train.csv/foldN_val.csv files found in {splits_dir} "
            f"or {splits_dir / 'cv_non_test'}. Run one "
            "question_ensemble_fusion.py experiment first with this "
            "--splits-dir to create the shared folds."
        )
    return found[0]


def _speaker_table(data, id_col, target_col, task):
    table = data[[id_col, target_col]].drop_duplicates(
        id_col, keep="first"
    ).copy()
    table["_speaker_key"] = _normalise_ids(table[id_col])
    table = table.sort_values("_speaker_key", kind="mergesort").reset_index(drop=True)
    table["_split_label"] = table[target_col]
    if task == "classification":
        # question_ensemble_fusion encodes classes from sorted string labels.
        table["_split_label"] = table[target_col].astype(str)
    else:
        table["_split_label"] = pd.to_numeric(
            table[target_col], errors="coerce"
        )
    if table["_split_label"].isna().any():
        raise ValueError("Could not build one valid split label per speaker")
    return table


def _shuffle_split(speakers, task, fraction, seed):
    all_ids = set(speakers["_speaker_key"])
    if fraction <= 0:
        return all_ids, set()
    if fraction >= 1:
        return set(), all_ids
    if task == "classification":
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=fraction, random_state=seed
        )
        train_idx, held_idx = next(splitter.split(
            speakers, speakers["_split_label"]
        ))
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=fraction,
                                random_state=seed)
        train_idx, held_idx = next(splitter.split(speakers))
    train_ids = set(speakers.iloc[train_idx]["_speaker_key"])
    held_ids = set(speakers.iloc[held_idx]["_speaker_key"])
    return train_ids, held_ids


def _write_split_rows(path, qef_data, speaker_keys):
    keys = _normalise_ids(qef_data["speaker_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    qef_data.loc[keys.isin(speaker_keys)].to_csv(path, index=False)


def _load_asr_cohort(args, task):
    rationale_file = None
    if args.use_tract:
        if args.rationale_file is None:
            raise ValueError("--use-tract requires --rationale-file")
        rationale_file = str(args.rationale_file)
    qef_data, metadata = load_examples(
        asr_file=str(args.asr_file),
        demo_file=str(args.demo),
        target_column=args.target_col,
        task=task,
        text_mode="question",
        delimiter=args.delimiter,
        min_text_chars=args.min_text_chars,
        filter_questions=None,
        rationale_file=rationale_file,
        rationale_column=args.rationale_column,
    )
    if "speaker_id" not in qef_data or "label" not in qef_data:
        raise ValueError(
            "ASR/demo merge must produce speaker_id and label columns, "
            "matching question_ensemble_fusion.py."
        )
    return qef_data, metadata


def _create_outer_fold_files(splits_dir, qef_data, speaker_table,
                             task, n_splits, seed):
    if len(speaker_table) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} CV speakers, found {len(speaker_table)}"
        )
    if task == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=seed)
        split_iter = splitter.split(speaker_table, speaker_table["_split_label"])
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(speaker_table)
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        train = speaker_table.iloc[train_idx]
        val = speaker_table.iloc[val_idx]
        _write_split_rows(splits_dir / f"fold{fold_idx}_train.csv", qef_data,
                          set(train["_speaker_key"]))
        _write_split_rows(splits_dir / f"fold{fold_idx}_val.csv", qef_data,
                          set(val["_speaker_key"]))


def _read_split_ids(path, id_column="speaker_id"):
    columns = pd.read_csv(path, nrows=0).columns
    if id_column not in columns:
        raise ValueError(f"{path} must contain {id_column!r}")
    values = pd.read_csv(path, usecols=[id_column],
                         dtype={id_column: "string"})[id_column]
    keys = _normalise_ids(values).dropna()
    return set(keys[keys.ne("")].unique())

def _ids_from_splits(splits_dir, fold_dir, fold_files):
    """Derive CV and test speaker rosters from cached split files."""
    cv_roster = set()
    for _, train_path, val_path in fold_files:
        cv_roster |= _read_split_ids(train_path)
        cv_roster |= _read_split_ids(val_path)

    final_test = set()
    ft_path = splits_dir / "final_test.csv"
    if ft_path.exists():
        final_test = _read_split_ids(ft_path)
    else:
        # Older cache layout: no final_* files, but per-fold test files may exist.
        for fold_idx, _, _ in fold_files:
            fp = fold_dir / f"fold{fold_idx}_test.csv"
            if fp.exists():
                final_test |= _read_split_ids(fp)
    return cv_roster, final_test

def _sync_split_rows(path, qef_data, ids):
    """Refresh cached assignments with the current full ASR/demo rows."""
    _write_split_rows(path, qef_data, ids)


def _validate_fold_assignments(fold_files, qef_speakers, expected_roster=None):
    current = set(qef_speakers["_speaker_key"])
    roster = expected_roster
    validation_seen = Counter()
    assignments = {}
    for fold_idx, train_path, val_path in fold_files:
        train_ids = _read_split_ids(train_path)
        val_ids = _read_split_ids(val_path)
        overlap = train_ids & val_ids
        if overlap:
            raise ValueError(
                f"Speaker leakage in fold {fold_idx}: {sorted(overlap)[:8]}"
            )
        fold_roster = train_ids | val_ids
        if roster is None:
            roster = fold_roster
        elif fold_roster != roster:
            raise ValueError(
                f"Fold {fold_idx} has a different speaker roster from the "
                "other folds or final train/validation roster."
            )
        unknown = fold_roster - current
        if unknown:
            raise ValueError(
                f"Fold {fold_idx} contains speakers absent from the current "
                f"ASR/demo cohort: {sorted(unknown)[:8]}"
            )
        validation_seen.update(val_ids)
        assignments[fold_idx] = (train_ids, val_ids)
    if roster is None:
        return set(), {}
    if set(validation_seen) != roster or any(count != 1
                                             for count in validation_seen.values()):
        raise ValueError(
            "Validation folds must assign each CV speaker exactly once."
        )
    return roster, assignments


def _create_shared_splits(args, qef_data, task, fold_dir=None, fold_files=None):
    """Create or reuse QEF-compatible, full-row split files."""
    splits_dir = args.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)
    fold_dir = fold_dir or splits_dir
    fold_files = fold_files or []
    if fold_files and args.n_cv_folds is not None and len(fold_files) != args.n_cv_folds:
        raise ValueError(
            f"Found {len(fold_files)} cached folds, but "
            f"--n-cv-folds={args.n_cv_folds}."
        )
    final_paths = [splits_dir / f"final_{part}.csv"
                   for part in ("train", "val", "test")]
    final_presence = [path.exists() for path in final_paths]
    if any(final_presence) and not all(final_presence):
        raise ValueError(
            f"Incomplete final split cache in {splits_dir}; refusing to "
            "generate a different assignment."
        )

    speakers = _speaker_table(qef_data, "speaker_id", "label", task)
    current = set(speakers["_speaker_key"])
    if all(final_presence):
        final_sets = [_read_split_ids(path) for path in final_paths]
        if any(final_sets[i] & final_sets[j]
               for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Cached final split files contain speaker leakage")
        cached_union = set().union(*final_sets)
        if cached_union != current:
            raise ValueError(
                "Cached final split roster differs from the current ASR/demo "
                f"cohort: current={len(current)}, cached={len(cached_union)}, "
                f"missing={sorted(current - cached_union)[:8]}, "
                f"extra={sorted(cached_union - current)[:8]}. Refusing to "
                "change the cached assignments."
            )
        for path, ids in zip(final_paths, final_sets):
            _sync_split_rows(path, qef_data, ids)
        cv_roster = final_sets[0] | final_sets[1]
    elif fold_files:
        cv_roster, _ = _validate_fold_assignments(fold_files, speakers)
        if not cv_roster:
            raise ValueError("Existing fold files contain no CV speakers")
        test_roster = current - cv_roster
        _sync_split_rows(final_paths[0], qef_data, cv_roster)
        qef_data.iloc[0:0].to_csv(final_paths[1], index=False)
        _sync_split_rows(final_paths[2], qef_data, test_roster)
        if test_roster:
            print(
                f"[splits] existing folds leave {len(test_roster)} ASR/demo "
                "speaker(s) outside CV; preserving them as final test "
                "(cached assignments take precedence over --test-frac)."
            )
    else:
        if args.test_frac < 0 or args.test_frac >= 1:
            raise ValueError("--test-frac must be in [0, 1)")
        if args.train_frac + args.val_frac <= 0:
            raise ValueError("--train-frac + --val-frac must be > 0")
        if args.test_frac == 0:
            trainval_keys, test_keys = current, set()
        else:
            trainval_keys, test_keys = _shuffle_split(
                speakers, task, args.test_frac, args.seed
            )
        trainval = speakers[speakers["_speaker_key"].isin(trainval_keys)].copy()
        val_fraction = args.val_frac / (args.train_frac + args.val_frac)
        if val_fraction <= 0:
            train_keys, val_keys = trainval_keys, set()
        else:
            train_keys, val_keys = _shuffle_split(
                trainval, task, val_fraction,
                args.seed if args.test_frac == 0 else args.seed + 1,
            )
        for path, ids in zip(final_paths, (train_keys, val_keys, test_keys)):
            _sync_split_rows(path, qef_data, ids)
        cv_roster = train_keys | val_keys

    test_roster = current - cv_roster
    cv_speakers = speakers[speakers["_speaker_key"].isin(cv_roster)].copy()
    if fold_files:
        _, assignments = _validate_fold_assignments(
            fold_files, speakers, expected_roster=cv_roster
        )
        for fold_idx, train_path, val_path in fold_files:
            train_ids, val_ids = assignments[fold_idx]
            _sync_split_rows(train_path, qef_data, train_ids)
            _sync_split_rows(val_path, qef_data, val_ids)
            test_path = fold_dir / f"fold{fold_idx}_test.csv"
            if test_path.exists():
                _sync_split_rows(test_path, qef_data, test_roster)
        n_folds = len(fold_files)
    else:
        n_folds = args.n_cv_folds or 5
        args.n_cv_folds = n_folds
        cv_keys = set(cv_speakers["_speaker_key"])
        cv_data = qef_data.loc[
            _normalise_ids(qef_data["speaker_id"]).isin(cv_keys)
        ]
        _create_outer_fold_files(
            splits_dir, cv_data, cv_speakers, task, n_folds, args.seed
        )
        fold_dir, fold_files = _discover_fold_dir(splits_dir)

    manifest = {
        "format": "speaker_kfold_v1",
        "task": task,
        "target_column": args.target_col,
        "n_cv_folds": n_folds,
        "seed": args.seed,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "n_asr_demo_speakers": int(len(speakers)),
        "n_cv_speakers": int(len(cv_speakers)),
        "created_by": "feature_selection.py",
    }
    manifest_path = splits_dir / "splits_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[splits] ASR/demo cohort={len(speakers)}; CV={len(cv_roster)}; "
        f"final-test={len(test_roster)}; folds={n_folds}; "
        f"files refreshed with full ASR/demo rows in {splits_dir}"
    )
    return fold_dir, fold_files, cv_roster, test_roster


def _load_fold_ids(train_path: Path, val_path: Path,
                   split_id_col: str) -> Tuple[set, set]:
    train_columns = pd.read_csv(train_path, nrows=0).columns
    val_columns = pd.read_csv(val_path, nrows=0).columns
    if split_id_col not in train_columns or split_id_col not in val_columns:
        raise ValueError(
            f"Both {train_path.name} and {val_path.name} must contain "
            f"{split_id_col!r}"
        )
    train_ids = _normalise_ids(
        _read_csv_with_id(train_path, split_id_col)[split_id_col]
    ).dropna()
    val_ids = _normalise_ids(
        _read_csv_with_id(val_path, split_id_col)[split_id_col]
    ).dropna()
    train_set = set(train_ids[train_ids.ne("")].unique())
    val_set = set(val_ids[val_ids.ne("")].unique())
    overlap = train_set & val_set
    if overlap:
        raise ValueError(
            f"Speaker leakage in {train_path.name}/{val_path.name}: "
            f"{sorted(overlap)[:8]}"
        )
    if not train_set or not val_set:
        raise ValueError(
            f"Fold {train_path.name} has an empty train or validation speaker set"
        )
    return train_set, val_set


def cliffs_delta_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 0.0
    ranks = rankdata(np.concatenate([a, b]))
    n_a, n_b = len(a), len(b)
    u = ranks[:n_a].sum() - n_a * (n_a + 1) / 2
    return float(abs(2 * u / (n_a * n_b) - 1))


def approach_variance(X, y, task, top_k, seed):
    return X.var(axis=0)


def approach_spearman(X, y, task, top_k, seed):
    y = np.asarray(y)
    targets = ([y == label for label in np.unique(y)]
               if task == "classification" else [y.astype(float)])
    scores = []
    for column in range(X.shape[1]):
        values = []
        for target in targets:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = spearmanr(X[:, column], target)[0]
            if np.isfinite(value):
                values.append(abs(value))
        scores.append(max(values, default=0.0))
    return np.asarray(scores)


def approach_mutual_info(X, y, task, top_k, seed):
    if task == "classification":
        return mutual_info_classif(X, y, random_state=seed)
    return mutual_info_regression(X, y, random_state=seed)


def approach_anova(X, y, task, top_k, seed):
    scores, _ = (f_classif(X, y) if task == "classification"
                 else f_regression(X, y))
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def approach_cliffs_delta(X, y, task, top_k, seed):
    if task != "classification":
        raise ValueError("Cliff's delta supports classification only")
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"Cliff's delta requires binary labels; found {len(classes)}")
    return np.asarray([
        cliffs_delta_abs(X[y == classes[0], i], X[y == classes[1], i])
        for i in range(X.shape[1])
    ])


def approach_lasso(X, y, task, top_k, seed):
    scaled = StandardScaler().fit_transform(X)
    if task == "classification":
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=0.1, max_iter=5000,
            random_state=seed,
        )
    else:
        model = Lasso(alpha=0.1, max_iter=5000)
    model.fit(scaled, y)
    coefficients = np.asarray(model.coef_)
    return (np.linalg.norm(coefficients, axis=0) if coefficients.ndim > 1
            else np.abs(coefficients))


def approach_rf_importance(X, y, task, top_k, seed):
    model = (RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
             if task == "classification" else
             RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1))
    model.fit(X, y)
    return model.feature_importances_


def approach_gb_importance(X, y, task, top_k, seed):
    model = (GradientBoostingClassifier(n_estimators=100, random_state=seed)
             if task == "classification" else
             GradientBoostingRegressor(n_estimators=100, random_state=seed))
    model.fit(X, y)
    return model.feature_importances_


def approach_rfe(X, y, task, top_k, seed):
    scaled = StandardScaler().fit_transform(X)
    estimator = (LogisticRegression(max_iter=5000, random_state=seed)
                 if task == "classification" else Ridge())
    selector = RFE(estimator=estimator,
                   n_features_to_select=max(1, min(top_k, X.shape[1])))
    selector.fit(scaled, y)
    return (int(selector.ranking_.max()) + 1 - selector.ranking_).astype(float)


def approach_permutation(X, y, task, top_k, seed):
    # This is a feature-ranking heuristic on training data, not a validation score.
    model = (RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
             if task == "classification" else
             RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1))
    model.fit(X, y)
    return permutation_importance(
        model, X, y, n_repeats=10, random_state=seed, n_jobs=-1
    ).importances_mean


APPROACHES: List[Tuple[str, str, Callable]] = [
    ("01_variance", "variance (unsupervised)", approach_variance),
    ("02_spearman", "absolute Spearman correlation", approach_spearman),
    ("03_mutual_info", "mutual information", approach_mutual_info),
    ("04_anova", "ANOVA F-test / f_regression", approach_anova),
    ("05_cliffs_delta", "absolute Cliff's delta (binary only)",
     approach_cliffs_delta),
    ("06_lasso", "L1 logistic / Lasso", approach_lasso),
    ("07_rf_importance", "RandomForest MDI", approach_rf_importance),
    ("08_gb_importance", "GradientBoosting MDI", approach_gb_importance),
    ("09_rfe", "Recursive Feature Elimination", approach_rfe),
    ("10_permutation", "training-set permutation importance",
     approach_permutation),
]


def _run_approach(name, description, function, X, y, task, feature_names,
                  top_k, seed, fold_dir):
    approach_dir = fold_dir / name
    approach_dir.mkdir(parents=True, exist_ok=True)
    try:
        scores = np.asarray(function(X, y, task, top_k, seed), dtype=float)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        (approach_dir / "ERROR.txt").write_text(str(exc), encoding="utf-8")
        print(f"  [skip] {name}: {exc}")
        return None, None, str(exc)
    if scores.ndim != 1 or len(scores) != len(feature_names):
        reason = f"score/feature length mismatch ({len(scores)} vs {len(feature_names)})"
        (approach_dir / "ERROR.txt").write_text(reason, encoding="utf-8")
        print(f"  [skip] {name}: {reason}")
        return None, None, reason

    order = np.argsort(-scores, kind="mergesort")
    k = min(top_k, len(feature_names))
    selected = [feature_names[i] for i in order[:k]]
    score_df = pd.DataFrame({
        "feature": [feature_names[i] for i in order],
        "score": scores[order],
        "rank": np.arange(1, len(feature_names) + 1),
    })
    score_df["selected"] = score_df["feature"].isin(selected)
    score_df.to_csv(approach_dir / "scores.csv", index=False)
    (approach_dir / "selected_features.txt").write_text(
        "\n".join(selected), encoding="utf-8"
    )
    return selected, score_df, None


def _combine_fold_results(per_approach, score_tables, skipped,
                          feature_names, threshold, fold_dir):
    if threshold is None:
        threshold = max(1, len(per_approach) // 2)
    votes = Counter(feature for selected in per_approach.values()
                    for feature in selected)
    selected = sorted(
        [feature for feature in feature_names if votes[feature] >= threshold],
        key=lambda feature: (-votes[feature], feature),
    )
    rows = []
    for feature in feature_names:
        row = {"feature": feature, "n_votes": int(votes[feature])}
        row.update({name: int(feature in per_approach[name])
                    for name in per_approach})
        rows.append(row)
    comparison = pd.DataFrame(rows).sort_values(
        ["n_votes", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    comparison.to_csv(fold_dir / "comparison.csv", index=False)
    (fold_dir / "selected_features.txt").write_text(
        "\n".join(selected), encoding="utf-8"
    )

    score_rows = []
    summary_rows = []
    for name, _, _ in APPROACHES:
        if name in score_tables:
            table = score_tables[name].copy()
            table.insert(0, "approach", name)
            score_rows.append(table)
            summary_rows.append({
                "approach": name,
                "status": "ok",
                "n_selected": len(per_approach[name]),
                "top_feature": score_tables[name].iloc[0]["feature"],
                "top_score": float(score_tables[name].iloc[0]["score"]),
            })
        else:
            summary_rows.append({
                "approach": name, "status": "skipped", "n_selected": 0,
                "top_feature": "", "top_score": np.nan,
                "reason": skipped.get(name, "not run"),
            })
    if score_rows:
        pd.concat(score_rows, ignore_index=True).to_csv(
            fold_dir / "approach_report.csv", index=False
        )
    pd.DataFrame(summary_rows).to_csv(
        fold_dir / "per_approach_summary.csv", index=False
    )
    return selected, comparison, threshold


def _write_final_consensus_outputs(args, data, id_col, qef_ids, stability_df):
    final_top_k = args.final_top_k or args.top_k
    ranking = stability_df.sort_values(
        ["folds_selected", "mean_rank_across_fold_approaches", "feature"],
        ascending=[False, True, True], na_position="last",
    ).reset_index(drop=True)
    ranking.insert(0, "final_rank", np.arange(1, len(ranking) + 1))
    ranking["selected_for_final_dataset"] = ranking["feature"].isin(
        ranking.loc[:final_top_k - 1, "feature"]
    )
    selected_table = ranking[ranking["selected_for_final_dataset"]].copy()
    selected_features = selected_table["feature"].tolist()
    if not selected_features:
        raise ValueError("No final features were selected from fold stability")

    ranking.to_csv(args.output / "final_feature_ranking.csv", index=False)
    selected_table.to_csv(args.output / "selected_features.csv", index=False)

    qef_feature_rows = data[data["_speaker_key"].isin(qef_ids)].copy()
    keep = [id_col, args.target_col]
    if args.class_col:
        keep.append(args.class_col)
    keep.extend(feature for feature in selected_features if feature not in keep)
    selected_data = qef_feature_rows[keep].copy()
    selected_data.to_csv(args.output / "selected_feature_data.csv", index=False)
    return selected_features, len(selected_data)


def run_selection(args):
    data, id_col, feature_names = _load_labeled_data(args)
    task = args.task
    if task == "auto":
        task = ("classification" if data[args.target_col].nunique() <= 10
                else "regression")
        print(f"[io] auto-detected task: {task}")
    if task == "regression":
        data[args.target_col] = pd.to_numeric(data[args.target_col], errors="coerce")
        before = len(data)
        data = data.dropna(subset=[args.target_col]).reset_index(drop=True)
        if len(data) != before:
            print(f"[io] dropped {before - len(data)} row(s) with non-numeric target")
    if data.empty:
        raise ValueError("No usable labeled rows remain")

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    fold_dir, existing_folds = _discover_fold_dir(
        args.splits_dir, required=False
    )
    use_existing_splits = bool(existing_folds)

    qef_metadata: Dict = {}
    if use_existing_splits:
        cv_roster, final_test_roster = _ids_from_splits(
            args.splits_dir, fold_dir, existing_folds
        )
        if not cv_roster:
            raise ValueError(
                f"Existing splits in {fold_dir} contain no CV speakers"
            )
        qef_ids = cv_roster | final_test_roster
        fold_files = existing_folds
        if args.asr_file is not None:
            print(
                f"[splits] using existing folds in {fold_dir}; "
                "ignoring --asr-file and the ASR speaker cohort"
            )
        else:
            print(f"[splits] using existing folds in {fold_dir}")
    else:
        qef_data, qef_metadata = _load_asr_cohort(args, task)
        qef_speakers = _speaker_table(
            qef_data, "speaker_id", "label", task
        )
        qef_ids = set(qef_speakers["_speaker_key"])
        fold_dir, fold_files, cv_roster, final_test_roster = _create_shared_splits(
            args, qef_data, task,
            fold_dir=fold_dir, fold_files=existing_folds,
        )

    data = data.copy()
    data["_speaker_key"] = _normalise_ids(data[id_col])
    feature_ids = set(data["_speaker_key"].dropna().unique())
    feature_only = feature_ids - qef_ids
    qef_without_features = qef_ids - feature_ids
    print(
        f"[cohort] eligible={len(qef_ids)} speakers; "
        f"feature/demo labeled={len(feature_ids)}; "
        f"matched={len(feature_ids & qef_ids)}; "
        f"feature-only/excluded from shared folds={len(feature_only)}; "
        f"eligible speakers without feature rows={len(qef_without_features)}"
    )
    if feature_only:
        statuses = qef_metadata.get("speaker_status", {}) if qef_metadata else {}
        status_by_key = {
            str(speaker).strip().casefold(): status
            for speaker, status in statuses.items()
        }
        reasons = Counter(
            status_by_key.get(speaker, "not_in_asr_demo_cohort")
            for speaker in feature_only
        )
        print(
            "[cohort] feature-only exclusion reasons: "
            f"{dict(reasons)}; examples={sorted(feature_only)[:8]}"
        )
    if qef_without_features:
        print(
            "[warn] these eligible speakers have no feature rows; "
            f"examples={sorted(qef_without_features)[:8]}"
        )

    fold_dir, fold_files = _discover_fold_dir(args.splits_dir)
    print(f"[io] using shared speaker folds from {fold_dir}")
    if args.n_cv_folds is None:
        args.n_cv_folds = len(fold_files)
    if len(fold_files) != args.n_cv_folds:
        raise ValueError(
            f"Found {len(fold_files)} folds in {fold_dir}, but "
            f"--n-cv-folds={args.n_cv_folds}. Use the cached fold count or "
            "a separate --splits-dir."
        )
    available = set(data["_speaker_key"].dropna().unique())
    args.output.mkdir(parents=True, exist_ok=True)

    fold_summaries = []
    selected_by_fold: Dict[int, List[str]] = {}
    ranks_by_fold: Dict[int, Dict[str, Dict[str, int]]] = {}
    cached_fold_ids = {}
    expected_roster = None
    validation_seen = Counter()
    for fold_idx, train_path, val_path in fold_files:
        train_ids, val_ids = _load_fold_ids(
            train_path, val_path, args.split_id_column
        )
        roster = train_ids | val_ids
        if expected_roster is None:
            expected_roster = roster
        elif roster != expected_roster:
            raise ValueError(
                f"Fold {fold_idx} has a different train/validation speaker "
                "roster from the other folds"
            )
        if train_ids != roster - val_ids:
            raise ValueError(f"Fold {fold_idx} train speakers are not the val complement")
        validation_seen.update(val_ids)
        cached_fold_ids[fold_idx] = (train_ids, val_ids)
    if expected_roster is None or set(validation_seen) != expected_roster:
        raise ValueError("Validation folds do not cover a consistent speaker roster")
    repeated_validation = [speaker for speaker, count in validation_seen.items()
                           if count != 1]
    if repeated_validation:
        raise ValueError(
            "Each speaker must appear in validation exactly once across folds; "
            f"violations include {repeated_validation[:8]}"
        )
    final_paths = [args.splits_dir / f"final_{part}.csv"
                   for part in ("train", "val", "test")]
    final_presence = [path.exists() for path in final_paths]
    if any(final_presence) and not all(final_presence):
        raise ValueError(
            f"Incomplete final split cache in {args.splits_dir}; refusing "
            "to use ambiguous split assignments."
        )
    if all(final_presence):
        final_sets = []
        for path in final_paths:
            columns = pd.read_csv(path, nrows=0).columns
            if "speaker_id" not in columns:
                raise ValueError(f"Cached split {path} lacks speaker_id")
            ids = pd.read_csv(path, usecols=["speaker_id"],
                              dtype={"speaker_id": "string"})
            final_sets.append(set(_normalise_ids(ids["speaker_id"]).dropna()))
        if final_sets[0] | final_sets[1] != expected_roster:
            raise ValueError(
                "CV fold roster differs from final_train/final_val in "
                f"{args.splits_dir}; do not mix split caches."
            )
        if final_sets[2] != final_test_roster:
            raise ValueError("final_test.csv differs from the ASR-derived split roster")

    print(
        f"[cohort] shared CV roster={len(expected_roster)} speakers; "
        f"final-test roster={len(final_test_roster)} speakers; "
        f"feature rows available for CV={len(expected_roster & available)}"
    )

    for fold_idx, train_path, val_path in fold_files:
        train_ids, val_ids = cached_fold_ids[fold_idx]
        missing_train = train_ids - available
        missing_val = val_ids - available
        if missing_train:
            print(f"[warn] fold {fold_idx}: {len(missing_train)} train speaker(s) "
                  "are absent after feature/demo merge; "
                  f"examples={sorted(missing_train)[:8]}")
        if missing_val:
            print(f"[warn] fold {fold_idx}: {len(missing_val)} validation speaker(s) "
                  "are absent after feature/demo merge; "
                  f"examples={sorted(missing_val)[:8]}")
        train_rows = data[data["_speaker_key"].isin(train_ids)].copy()
        val_rows = data[data["_speaker_key"].isin(val_ids)].copy()
        if train_rows.empty or val_rows.empty:
            raise ValueError(
                f"Fold {fold_idx} has no matched train or validation rows; "
                "check the speaker ID columns and data merge."
            )

        # All learned preprocessing is fitted on the training speakers only.
        medians = train_rows[feature_names].astype(float).median().fillna(0.0)
        X_train = train_rows[feature_names].astype(float).fillna(medians).fillna(0.0).to_numpy()
        y_train = train_rows[args.target_col].to_numpy()
        if task == "regression":
            y_train = y_train.astype(float)

        fold_out = args.output / f"fold{fold_idx}"
        fold_out.mkdir(parents=True, exist_ok=True)
        successful, score_tables, skipped = {}, {}, {}
        print(f"\n[fold {fold_idx}] train={train_rows['_speaker_key'].nunique()} "
              f"speakers, val={val_rows['_speaker_key'].nunique()} speakers; "
              f"ranking on train only")
        for name, description, function in APPROACHES:
            selected, score_df, reason = _run_approach(
                name, description, function, X_train, y_train, task,
                feature_names, args.top_k, args.seed + fold_idx, fold_out,
            )
            if selected is None:
                skipped[name] = reason or "failed"
            else:
                successful[name] = selected
                score_tables[name] = score_df

        if not successful:
            raise RuntimeError(f"No feature-selection approach succeeded in fold {fold_idx}")
        selected, comparison, threshold = _combine_fold_results(
            successful, score_tables, skipped, feature_names,
            args.vote_threshold, fold_out,
        )
        if not selected:
            print(f"[warn] fold {fold_idx}: no feature reached vote threshold "
                  f"{threshold}; lower --vote-threshold to retain features")

        (fold_out / "train_speakers.txt").write_text(
            "\n".join(sorted(train_ids)), encoding="utf-8"
        )
        (fold_out / "val_speakers.txt").write_text(
            "\n".join(sorted(val_ids)), encoding="utf-8"
        )
        (fold_out / "train_imputation_medians.json").write_text(
            json.dumps({key: float(value) for key, value in medians.items()}, indent=2),
            encoding="utf-8",
        )
        selected_by_fold[fold_idx] = selected
        ranks_by_fold[fold_idx] = {
            approach: dict(zip(table["feature"], table["rank"].astype(int)))
            for approach, table in score_tables.items()
        }
        fold_summaries.append({
            "fold": fold_idx,
            "train_speakers": int(train_rows["_speaker_key"].nunique()),
            "val_speakers": int(val_rows["_speaker_key"].nunique()),
            "missing_train_speakers": len(missing_train),
            "missing_val_speakers": len(missing_val),
            "successful_approaches": len(successful),
            "skipped_approaches": len(skipped),
            "vote_threshold": int(threshold),
            "n_selected_features": len(selected),
            "selected_features": selected,
        })

    # Stability is descriptive only; it is never used to select features for a
    # fold's validation data.
    stability_rows = []
    method_rows = []
    for feature in feature_names:
        chosen = [feature in selected_by_fold[idx] for idx in selected_by_fold]
        ranks = [rank for idx in ranks_by_fold
                 for table in ranks_by_fold[idx].values()
                 if (rank := table.get(feature)) is not None]
        stability_rows.append({
            "feature": feature,
            "folds_evaluated": len(selected_by_fold),
            "folds_selected": int(sum(chosen)),
            "selection_fraction": float(np.mean(chosen)) if chosen else 0.0,
            "mean_rank_across_fold_approaches": float(np.mean(ranks)) if ranks else np.nan,
        })
        for name, _, _ in APPROACHES:
            method_selected = [
                name in ranks_by_fold[idx]
                and ranks_by_fold[idx][name].get(feature, np.inf) <= args.top_k
                for idx in ranks_by_fold
            ]
            method_ranks = [ranks_by_fold[idx][name][feature]
                            for idx in ranks_by_fold
                            if name in ranks_by_fold[idx]
                            and feature in ranks_by_fold[idx][name]]
            if method_ranks:
                method_rows.append({
                    "approach": name,
                    "feature": feature,
                    "folds_ranked": len(method_ranks),
                    "folds_selected": int(sum(method_selected)),
                    "mean_rank": float(np.mean(method_ranks)),
                })
    stability_df = pd.DataFrame(stability_rows).sort_values(
        ["folds_selected", "mean_rank_across_fold_approaches", "feature"],
        ascending=[False, True, True], na_position="last",
    )
    stability_df.to_csv(args.output / "feature_stability.csv", index=False)
    pd.DataFrame(method_rows).to_csv(
        args.output / "approach_stability.csv", index=False
    )
    pd.DataFrame(fold_summaries).to_csv(
        args.output / "fold_summary.csv", index=False
    )
    final_features, final_rows = _write_final_consensus_outputs(
        args, data, id_col, qef_ids, stability_df
    )
    print(
        f"[final] consensus top-{len(final_features)} features from "
        f"{len(selected_by_fold)} folds; selected feature data="
        f"{final_rows} speakers"
    )
    summary = {
        "config": {
            "input": str(args.input),
            "asr_file": str(args.asr_file),
            "demo": str(args.demo),
            "splits_dir": str(fold_dir),
            "asr_demo_eligible_speakers": len(qef_ids),
            "feature_demo_speakers": len(feature_ids),
            "matched_feature_speakers": len(feature_ids & qef_ids),
            "shared_cv_speakers": len(expected_roster),
            "final_test_speakers": len(final_test_roster),
            "id_column": id_col,
            "split_id_column": args.split_id_column,
            "target_column": args.target_col,
            "class_column": args.class_col,
            "task": task,
            "top_k_per_approach": args.top_k,
            "final_top_k": args.final_top_k or args.top_k,
            "vote_threshold": args.vote_threshold,
            "seed": args.seed,
            "fit_scope": "fold_train_speakers_only",
            "validation_used_for_feature_ranking": False,
            "split_source": (
                "existing_splits" if use_existing_splits else "asr_derived"
            ),
            "asr_file_ignored": bool(use_existing_splits and args.asr_file is not None),
        },
        "folds": fold_summaries,
        "outputs": {
            "feature_stability": "feature_stability.csv",
            "approach_stability": "approach_stability.csv",
            "fold_summary": "fold_summary.csv",
            "per_fold": "foldN/comparison.csv and foldN/approach_report.csv",
            "selected_features": "selected_features.csv",
            "selected_feature_data": "selected_feature_data.csv",
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[done] fold-local feature selection written to {args.output}")
    print("[done] no validation labels were used to rank or vote on features")


def run_filter(args):
    if not args.filter_file.is_file():
        raise FileNotFoundError(f"Filter file not found: {args.filter_file}")
    suffix = args.filter_file.suffix.casefold()
    if suffix in {".csv", ".tsv"}:
        features_table = pd.read_csv(
            args.filter_file, sep="\t" if suffix == ".tsv" else ","
        )
        if features_table.empty:
            raise ValueError("Filter file has no feature rows")
        requested_features = features_table.iloc[:, 0].astype(str).tolist()
    else:
        requested_features = [
            line.strip() for line in args.filter_file.read_text(
                encoding="utf-8"
            ).splitlines() if line.strip()
        ]

    columns = pd.read_csv(args.input, nrows=0).columns
    id_col = args.id or next(
        (str(column) for column in columns
         if str(column).casefold() in ID_CANDIDATES), None
    )
    data = _read_csv_with_id(args.input, id_col) if id_col else pd.read_csv(args.input)
    preserve = []
    if id_col:
        preserve.append(id_col)
    if args.demo:
        if not id_col:
            raise ValueError("An ID column is required to merge --demo")
        demo_columns = pd.read_csv(args.demo, nrows=0).columns
        demo_id = _id_column(demo_columns, args.demo_id or id_col)
        demo_keep = [column for column in (args.target_col, args.class_col)
                     if column and column in demo_columns]
        if args.target_col not in demo_columns:
            raise ValueError(
                f"Demo file is missing target column {args.target_col!r}"
            )
        if args.class_col and args.class_col not in demo_columns:
            raise ValueError(
                f"Demo file is missing class column {args.class_col!r}"
            )
        demo = _read_csv_with_id(args.demo, demo_id)
        data["_speaker_key"] = _normalise_ids(data[id_col])
        demo["_speaker_key"] = _normalise_ids(demo[demo_id])
        collisions = [column for column in demo_keep if column in data]
        if collisions:
            data = data.drop(columns=collisions)
        demo = demo.drop_duplicates("_speaker_key", keep="first")
        data = data.merge(
            demo[["_speaker_key", *demo_keep]], on="_speaker_key",
            how="inner", validate="many_to_one",
        ).drop(columns="_speaker_key")
        preserve.extend(demo_keep)

    found = [feature for feature in dict.fromkeys(requested_features)
             if feature in data.columns]
    missing = [feature for feature in dict.fromkeys(requested_features)
               if feature not in data.columns]
    if missing:
        print(f"[warn] {len(missing)} requested feature(s) absent: {missing[:10]}")
    keep = list(dict.fromkeys(preserve + found))
    if not keep:
        raise ValueError("No requested features or ID columns were found")
    output_path = args.output or Path("selected.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data[keep].to_csv(output_path, index=False)
    print(f"[done] filtered {len(data)} rows x {len(keep)} columns -> {output_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Speaker-fold leakage-safe feature ranking and voting",
        epilog=(
            "Pass the same --splits-dir used by question_ensemble_fusion.py. "
            "The selector accepts fold files directly in that directory or "
            "in its legacy cv_non_test/ subdirectory."
        ),
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="CSV with one or more numeric feature columns")
    parser.add_argument("--asr-file", type=Path, default=None,
                        help="ASR transcript used by QEF to define the shared cohort")
    parser.add_argument("--demo", type=Path, default=None,
                        help="CSV with speaker ID and target")
    parser.add_argument("--delimiter", default=";",
                        help="ASR ID/text delimiter (default: ';')")
    parser.add_argument("--min-text-chars", type=int, default=1,
                        help="Match QEF's minimum transcript length")
    parser.add_argument("--use-tract", action="store_true",
                        help="Include reviewed rationales in the ASR cohort load")
    parser.add_argument("--rationale-file", type=Path, default=None)
    parser.add_argument("--rationale-column", default="rationale_final")
    parser.add_argument("--splits-dir", type=Path, default=None,
                        help="Shared question_ensemble_fusion split directory")
    parser.add_argument("--id", default=None,
                        help="Speaker ID column in --input (default: infer)")
    parser.add_argument("--demo-id", default=None,
                        help="Speaker ID column in --demo (default: --id)")
    parser.add_argument("--split-id-column", default="speaker_id",
                        help="Speaker ID column in fold CSVs")
    parser.add_argument("--target-col", default="label")
    parser.add_argument("--class-col", default=None,
                        help="Optional extra label column to preserve in outputs")
    parser.add_argument("--task", choices=["classification", "regression", "auto"],
                        default="auto")
    parser.add_argument("--n-cv-folds", type=int, default=None,
                        help="Fold count (default: infer from cache or use 5 when creating it)")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=10,
                        help="Features selected by each approach within each fold")
    parser.add_argument("--final-top-k", type=int, default=None,
                        help="Consensus features for final CSVs (default: --top-k)")
    parser.add_argument("--vote-threshold", type=int, default=None,
                        help="Minimum number of approach votes per fold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--filter-file", type=Path, default=None,
                        help="Keep only columns listed in this file; skips CV")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output directory (selection) or CSV path (filter mode)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.final_top_k is not None and args.final_top_k < 1:
        parser.error("--final-top-k must be >= 1")
    if args.vote_threshold is not None and args.vote_threshold < 1:
        parser.error("--vote-threshold must be >= 1")
    if args.n_cv_folds is not None and args.n_cv_folds < 2:
        parser.error("--n-cv-folds must be >= 2")
    if not args.input.is_file():
        parser.error(f"--input does not exist: {args.input}")
    if args.filter_file is not None:
        try:
            run_filter(args)
        except Exception as exc:
            parser.error(str(exc))
        return 0
    if args.demo is None:
        parser.error("--demo is required in selection mode")
    if not args.demo.is_file():
        parser.error(f"--demo does not exist: {args.demo}")
    
    splits_exist = False
    for d in (args.splits_dir, args.splits_dir / "cv_non_test"):
        if d.exists() and any(d.glob("fold*_train.csv")):
            splits_exist = True
            break

    if splits_exist:
        if args.asr_file is not None:
            print("[splits] existing folds found; --asr-file will be ignored")
    else:
        if args.asr_file is None:
            parser.error(
                "--asr-file is required when --splits-dir has no existing folds"
            )
        if not args.asr_file.is_file():
            parser.error(f"--asr-file does not exist: {args.asr_file}")

    if args.min_text_chars < 0:
        parser.error("--min-text-chars must be >= 0")
    if args.rationale_file is not None and not args.rationale_file.is_file():
        parser.error(f"--rationale-file does not exist: {args.rationale_file}")
    if args.use_tract and args.rationale_file is None and not splits_exist:
        parser.error("--use-tract requires --rationale-file")
    if args.splits_dir is None:
        parser.error("--splits-dir is required in selection mode")
    if args.split_id_column != "speaker_id":
        parser.error(
            "--split-id-column must be 'speaker_id' to match "
            "question_ensemble_fusion.py split files"
        )
    if args.test_frac < 0 or args.test_frac >= 1:
        parser.error("--test-frac must be in [0, 1)")
    if args.train_frac + args.val_frac <= 0:
        parser.error("--train-frac + --val-frac must be > 0")
    args.output = args.output or Path("fs_out")
    run_selection(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''' 
a=/mnt/parscratch/users/ac1bm/cchat-22-dec-25-asr/cognocchat-cogno-enh/model-cognomnd--mnt-parscratch-users-ac1bm-cchat-22-dec-25-asr-cognocchat-model-cchatcogno-openai-whisper-large-v3-cv-5-t200.0-m5000-bs4-ev0.1-ws1000-wd0.01-lr1e-05-fold-1-cv-5-t200.0-m2000-bs4-ev0.1-ws100-wd0.025-lr2.5e-06-bpe_drp-0.2-ac_drp-0.1/finetuned_filtered_all.csv
dir=/mnt/parscratch/users/ac1bm/MND-expr
cd ~/asr_clinical
python feature_selection.py \
  --input $dir/leslies-feats/automated-aggr-feats/mnd/7-tasks.csv \
  --asr-file $a \
  --demo $dir/MND-scores-spkid.csv \
  --target-col ecas_105 --task classification \
  --id speaker_id \
  --splits-dir $dir/splits_asr4/splits-ecas_105 \
  --train-frac 0.8 --val-frac 0.2 --test-frac 0.0 \
  --n-cv-folds 5 --seed 42 \
  --top-k 300 --output $dir/leslies-feats/automated-feat-feature-selection

python feature_selection.py \
  --input $dir/leslies-feats/automated-aggr-feats/mnd/7-tasks.csv \
  --asr-file $a \
  --demo $dir/MND-scores-spkid.csv \
  --target-col ecas_total --task regression \
  --id speaker_id \
  --splits-dir $dir/splits_asr4/splits-reg-ecas_total \
  --train-frac 0.8 --val-frac 0.2 --test-frac 0.0 \
  --n-cv-folds 5 --seed 42 \
  --top-k 300 --output $dir/leslies-feats/automated-feat-feature-selection-regression

for d in $dir/leslies-feats/automated-feat-feature-selection $dir/leslies-feats/automated-feat-feature-selection-regression;do
    awk 'NR==FNR{i++;if(i>1){split($0,a,",");b[a[2]]};next}{j++;k=split($0,a,",");o=a[1];if(j==1){for(q=2;q<=k;q++) if(a[q] in b){o=o","a[q];d[q]}} else {for(q=2;q<=k;q++) if(q in d) o=o","a[q]} print o}' $d/selected_features.csv $dir/leslies-feats/automated-aggr-feats/mnd/7-tasks.csv | tee $d/final_selected.csv
    for t in 1 2 3 4 5 10 20 30 40 50;do
        awk -v t="$t" '{split($0,a,",");o=a[1];for(j=2;j<=t+1;j++) o=o","a[j];print o}' $d/final_selected.csv > $d/final_selected-top${t}.csv
    done
done


a=/mnt/parscratch/users/ac1bm/cchat-22-dec-25-asr/cognocchat-cogno-enh/model-cognomnd--mnt-parscratch-users-ac1bm-cchat-22-dec-25-asr-cognocchat-model-cchatcogno-openai-whisper-large-v3-cv-5-t200.0-m5000-bs4-ev0.1-ws1000-wd0.01-lr1e-05-fold-1-cv-5-t200.0-m2000-bs4-ev0.1-ws100-wd0.025-lr2.5e-06-bpe_drp-0.2-ac_drp-0.1/finetuned_filtered_all.csv
dir=/mnt/parscratch/users/ac1bm/MND-expr
c=$dir/leslies-feats/automated-aggr-feats/mnd/combined-7tasks.csv
cd ~/asr_clinical

 

for t in 1 2 3 4 6 7 8 9;do
    python feature_selection.py \
      --input $c \
      --asr-file $a \
      --demo $dir/MND-scores-spkid.csv \
      --target-col ecas_105 --task classification \
      --id speaker_id \
      --splits-dir $dir/splits_asr4/splits-ecas_105 \
      --train-frac 0.8 --val-frac 0.2 --test-frac 0.0 \
      --n-cv-folds 5 --seed 42 \
      --top-k $t --output $dir/leslies-feats/automated-feat-feature-selection-t$t

    python feature_selection.py \
      --input $c \
      --asr-file $a \
      --demo $dir/MND-scores-spkid.csv \
      --target-col ecas_total --task regression \
      --id speaker_id \
      --splits-dir $dir/splits_asr4/splits-ecas_105 \
      --train-frac 0.8 --val-frac 0.2 --test-frac 0.0 \
      --n-cv-folds 5 --seed 42 \
      --top-k $t --output $dir/leslies-feats/automated-feat-feature-selection-regression-t$t

    for d in $dir/leslies-feats/automated-feat-feature-selection-t$t $dir/leslies-feats/automated-feat-feature-selection-regression-t$t;do
        awk 'NR==FNR{i++;if(i>1){split($0,a,",");b[a[2]]};next}{j++;k=split($0,a,",");o=a[1];if(j==1){for(q=2;q<=k;q++) if(a[q] in b){o=o","a[q];d[q]}} else {for(q=2;q<=k;q++) if(q in d) o=o","a[q]} print o}' $d/selected_features.csv $c | tee $d/final_selected.csv
    done
done 

''' 
