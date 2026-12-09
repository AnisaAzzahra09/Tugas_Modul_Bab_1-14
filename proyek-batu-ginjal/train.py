"""Melatih model dan menyimpan model_batu_ginjal.pkl + metrik.json.

Jalankan:  python train.py
Alur sama dengan notebook Praktikum_14.ipynb (CRISP-DM fase 3-5).
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from fitur import FITUR, tambah_fitur

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 42

df = pd.read_csv(os.path.join(BASE, "data", "batu_ginjal.csv"))
X, y = df[FITUR], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)


def pipe(clf, scale=True):
    langkah = [("fe", FunctionTransformer(tambah_fitur)),
               ("imp", SimpleImputer(strategy="median"))]
    if scale:
        langkah.append(("sc", StandardScaler()))
    return Pipeline(langkah + [("clf", clf)])


models = {
    "Logistic Regression": (
        pipe(LogisticRegression(max_iter=5000, class_weight="balanced")),
        {"clf__C": [0.1, 1, 10]}),
    "Random Forest": (
        pipe(RandomForestClassifier(random_state=SEED, class_weight="balanced"), scale=False),
        {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 3, 5],
         "clf__min_samples_leaf": [1, 3]}),
    "SVM (RBF)": (
        pipe(SVC(probability=True, class_weight="balanced", random_state=SEED)),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.1, 0.01]}),
}

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_ulang = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
SKOR = {"akurasi": "accuracy", "precision": "precision", "recall": "recall",
        "f1": "f1", "roc_auc": "roc_auc"}

hasil, laporan = {}, {}
for nama, (p, grid) in models.items():
    gs = GridSearchCV(p, grid, cv=cv5, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    hasil[nama] = gs
    yp, pr = gs.predict(X_test), gs.predict_proba(X_test)[:, 1]
    test = {"akurasi": accuracy_score(y_test, yp), "precision": precision_score(y_test, yp),
            "recall": recall_score(y_test, yp), "f1": f1_score(y_test, yp),
            "roc_auc": roc_auc_score(y_test, pr)}
    cvr = cross_validate(gs.best_estimator_, X, y, cv=cv_ulang, scoring=SKOR, n_jobs=-1)
    cv = {k: float(np.mean(cvr[f"test_{k}"])) for k in SKOR}
    laporan[nama] = {"param": str(gs.best_params_), "test": test, "cv": cv}
    print(f"{nama:20s} CV recall={cv['recall']:.3f} F1={cv['f1']:.3f} | "
          f"test recall={test['recall']:.3f} F1={test['f1']:.3f}")

terbaik = max(laporan, key=lambda n: (laporan[n]["cv"]["recall"], laporan[n]["cv"]["f1"]))
print("Model terbaik:", terbaik)

# model akhir dilatih ulang pada SELURUH data (data sedikit, jadi tiap sampel berharga)
final = hasil[terbaik].best_estimator_.fit(X, y)
joblib.dump(final, os.path.join(BASE, "model_batu_ginjal.pkl"))

metrik = {
    "terbaik": terbaik,
    "n_data": int(len(df)), "n_positif": int(y.sum()),
    "rentang_data": {k: [float(df[k].min()), float(df[k].max())] for k in FITUR},
    "median_data": {k: float(df[k].median()) for k in FITUR},
    "model": laporan,
}
with open(os.path.join(BASE, "metrik.json"), "w", encoding="utf-8") as f:
    json.dump(metrik, f, indent=2, ensure_ascii=False)
print("Tersimpan: model_batu_ginjal.pkl, metrik.json")
