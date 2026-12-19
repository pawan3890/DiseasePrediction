"""Train SVM, Logistic Regression, Random Forest and XGBoost on a medical dataset,
compare them on a held-out test set and save the best one.

    python train.py                 # all datasets
    python train.py -d diabetes     # one dataset
"""
import argparse
import os

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data import DATASETS, load

SEED = 42
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "SVM": lambda: CalibratedClassifierCV(SVC(), ensemble=False),  # gives SVM probabilities
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                     eval_metric="logloss", random_state=SEED),
}


def train(name):
    X, y = load(name)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\n=== {name}: {len(X)} patients, {X.shape[1]} features, "
          f"{y.mean():.0%} with disease (train {len(X_tr)} / test {len(X_te)}) ===\n")
    print(f"{'Model':<20}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>7}{'ROC-AUC':>9}")

    best = None
    for model_name, make in MODELS.items():
        # Median imputation fills the diabetes "not measured" gaps; scaling helps SVM and LR.
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), make())
        pipe.fit(X_tr, y_tr)
        pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, prob)
        print(f"{model_name:<20}{accuracy_score(y_te, pred):>9.3f}{precision_score(y_te, pred):>10.3f}"
              f"{recall_score(y_te, pred):>8.3f}{f1_score(y_te, pred):>7.3f}{auc:>9.3f}")
        if best is None or auc > best[2]:
            best = (model_name, pipe, auc, pred)

    model_name, pipe, auc, pred = best
    print(f"\nBest by ROC-AUC: {model_name} ({auc:.3f})")
    print(classification_report(y_te, pred, target_names=["no disease", "disease"], digits=3))
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}  (FN = sick patients missed)")

    os.makedirs("models", exist_ok=True)
    path = f"models/{name}.joblib"
    joblib.dump({"model": pipe, "model_name": model_name, "features": list(X.columns),
                 "defaults": X.median().to_dict()}, path)
    print(f"Saved -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dataset", choices=DATASETS + ["all"], default="all")
    args = parser.parse_args()
    for name in DATASETS if args.dataset == "all" else [args.dataset]:
        train(name)
