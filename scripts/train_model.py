"""
Train the exception classifier on past months' resolved exceptions and test it on
an unseen month. Compares three approaches so the model choice is evidence-based:
    1. rules baseline (IF-THEN logic an accountant would write)
    2. logistic regression (simple, very interpretable)
    3. XGBoost (chosen model)

Usage: python scripts/train_model.py            (train Aug-Oct, test Nov)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recon.config import EXCEPTION_TYPES, ReconConfig  # noqa: E402
from recon.model import ExceptionClassifier, rules_baseline  # noqa: E402
from recon.pipeline import FEATURES, ReconPipeline, discover_months  # noqa: E402

RAW, KEY, MODELS = Path("data/raw"), Path("data/answer_key"), Path("models")


def labelled_exceptions(pipe, month, labels):
    exc = pipe.run(month).exceptions
    exc = exc.merge(labels, on="txn_id", how="left")
    exc["month"] = month
    return exc


def main(test_month="2026-11"):
    pipe = ReconPipeline(ReconConfig())  # no classifier: we only need the features
    train_frames = []
    for m in discover_months(RAW):
        log = RAW / m / "resolved_exceptions_log.csv"
        if m != test_month and log.exists():
            train_frames.append(labelled_exceptions(pipe, m, pd.read_csv(log)[["txn_id", "resolution"]]))
    train = pd.concat(train_frames, ignore_index=True)
    n_unlabelled = int(train["resolution"].isna().sum())
    train = train.dropna(subset=["resolution"])

    test = labelled_exceptions(pipe, test_month, pd.read_csv(KEY / f"{test_month}_answer_key.csv"))
    test_false_exc = int(test["resolution"].isna().sum())
    test = test.dropna(subset=["resolution"])

    Xtr, ytr, Xte, yte = train[FEATURES], train["resolution"], test[FEATURES], test["resolution"]
    results = {}

    # 1. rules
    pr = rules_baseline(Xte)
    results["Rules baseline"] = pr

    # 2. logistic regression (needs no missing values)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(Xtr.fillna(-1), ytr)
    results["Logistic regression"] = lr.predict(Xte.fillna(-1))

    # 3. XGBoost
    clf = ExceptionClassifier().fit(Xtr, ytr)
    results["XGBoost"] = clf.predict(Xte)

    # cross-validation on training months for stability
    cv = StratifiedKFold(5, shuffle=True, random_state=1)
    yi = ytr.map({c: i for i, c in enumerate(EXCEPTION_TYPES)})
    import xgboost as xgb
    cv_pred = cross_val_predict(xgb.XGBClassifier(**clf.params, num_class=5), Xtr, yi, cv=cv)
    cv_acc = accuracy_score(yi, cv_pred)

    metrics = {"train_months": sorted(train["month"].unique().tolist()), "test_month": test_month,
               "train_rows": int(len(train)), "test_rows": int(len(test)),
               "train_unlabelled_dropped": n_unlabelled, "test_exceptions_without_label": test_false_exc,
               "xgb_cv_accuracy_train": round(float(cv_acc), 3), "models": {}}
    for name, p in results.items():
        metrics["models"][name] = {"accuracy": round(float(accuracy_score(yte, p)), 3),
                                   "macro_f1": round(float(f1_score(yte, p, average="macro")), 3)}
    rep = classification_report(yte, results["XGBoost"], labels=EXCEPTION_TYPES, output_dict=True, zero_division=0)
    metrics["xgb_per_class"] = {c: {k: round(v, 3) for k, v in rep[c].items()} for c in EXCEPTION_TYPES}
    metrics["xgb_confusion"] = {"labels": EXCEPTION_TYPES,
                                "matrix": confusion_matrix(yte, results["XGBoost"], labels=EXCEPTION_TYPES).tolist()}
    imp = clf.model.feature_importances_
    metrics["xgb_feature_importance"] = {f: round(float(v), 4) for f, v in
                                         sorted(zip(FEATURES, imp), key=lambda t: -t[1])}

    # final model: retrain on everything labelled (train + test) for production use? -> keep
    # train-only so the app's "new month" check stays honest.
    clf.save(MODELS)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "xgb_feature_importance"}, indent=2))
    print(classification_report(yte, results["XGBoost"], zero_division=0))


if __name__ == "__main__":
    main(*sys.argv[1:])
