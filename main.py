"""
main.py  –  Training script for the Phishing URL Detector
==========================================================
Run once to train the model:
    python main.py

Outputs
-------
  model.pkl    – trained RandomForestClassifier pipeline
  features.pkl – FEATURE_NAMES list (used by app.py)
  metrics.json – accuracy, classification report, confusion matrix
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score,
)

from feature_extractor import extract_features, FEATURE_NAMES

warnings.filterwarnings("ignore")

# ── 1. Dataset ─────────────────────────────────────────────────────────────
#
#  Priority order (first match wins):
#    A) Existing CSV with columns: url, label   (label: 1=phishing, 0=legit)
#    B) Synthetic dataset generated from known phishing patterns
#

DATASET_PATH = "dataset.csv"


def _generate_synthetic_dataset(n_legit: int = 1500, n_phish: int = 1500) -> pd.DataFrame:
    """
    Build a reproducible synthetic dataset by calling the real feature
    extractor on hand-crafted example URLs. Labels are ground-truth.
    """
    rng = np.random.default_rng(42)

    legit_urls = [
        "https://www.google.com/search?q=python",
        "https://github.com/scikit-learn/scikit-learn",
        "https://stackoverflow.com/questions/tagged/python",
        "https://www.wikipedia.org/wiki/Machine_learning",
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://www.amazon.com/dp/B08N5WRWNW",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.reddit.com/r/MachineLearning/",
        "https://twitter.com/AnthropicAI",
        "https://www.bbc.com/news/technology-12345678",
        "https://www.nytimes.com/2024/01/01/technology/ai.html",
        "https://linkedin.com/in/johndoe",
        "https://www.microsoft.com/en-us/microsoft-365",
        "https://support.apple.com/en-us/HT204204",
        "https://developer.mozilla.org/en-US/docs/Web",
        "https://www.cloudflare.com/learning/security/",
        "https://pytorch.org/docs/stable/nn.html",
        "https://huggingface.co/models",
        "https://www.kaggle.com/competitions",
        "https://arxiv.org/abs/2301.07041",
    ]

    phishing_urls = [
        "http://paypa1-secure-login.tk/account/verify",
        "http://192.168.1.1/login.php?redirect=paypal.com",
        "http://amazon-update-account.ml/signin.html",
        "http://secure-banking-alert.gq/update/password",
        "http://bit.ly/3xSecureLoginNow",
        "http://apple-id-verify.cf/appleid/account?confirm=true",
        "http://www.paypal.com.account-login.tk/signin",
        "http://microsoft-support-alert.xyz/fix-pc?id=12345",
        "http://googledrive.file-share.gq/document?id=abc123",
        "http://secure-ebay-login.ml/signin?redirect=ebay.com",
        "http://free-gift-card-winner.work/claim?code=WIN500",
        "http://bank-account-suspended.stream/reactivate",
        "http://update-your-info.download/verify.exe",
        "http://1nstagram-login.tk/account/verify",
        "http://faceb00k-security.ml/checkpoint",
        "http://urgent-account-suspend.xyz/login?ref=paypal",
        "http://your-parcel-tracking.gdn/track?id=GB12345",
        "http://covid19-relief-fund.party/apply?id=user",
        "http://netflix-payment-failed.cf/update/billing",
        "http://amazon.secure-account-update.xyz/login.php",
    ]

    records = []

    # Expand legit
    for i in range(n_legit):
        url = legit_urls[i % len(legit_urls)]
        # Add light noise to vary the URLs
        noise_path = f"/page{rng.integers(1, 9999)}" if rng.random() > 0.5 else ""
        try:
            feats = extract_features(url + noise_path)
            feats["label"] = 0
            records.append(feats)
        except Exception:
            pass

    # Expand phishing
    for i in range(n_phish):
        url = phishing_urls[i % len(phishing_urls)]
        noise_param = f"?sid={rng.integers(1000, 9999)}" if rng.random() > 0.5 else ""
        try:
            feats = extract_features(url + noise_param)
            feats["label"] = 1
            records.append(feats)
        except Exception:
            pass

    return pd.DataFrame(records)


def load_dataset() -> pd.DataFrame:
    if os.path.exists(DATASET_PATH):
        print(f"[INFO] Loading existing dataset from {DATASET_PATH}")
        df = pd.read_csv(DATASET_PATH)
        # If the CSV has a 'url' column, extract features from it
        if "url" in df.columns and "label" in df.columns:
            print("[INFO] Extracting features from URLs in dataset …")
            feature_rows = []
            for _, row in df.iterrows():
                try:
                    feats = extract_features(str(row["url"]))
                    feats["label"] = int(row["label"])
                    feature_rows.append(feats)
                except Exception:
                    pass
            return pd.DataFrame(feature_rows)
        elif all(col in df.columns for col in FEATURE_NAMES):
            return df
        else:
            print("[WARN] Dataset columns don't match — falling back to synthetic.")

    print("[INFO] Generating synthetic dataset …")
    df = _generate_synthetic_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"[INFO] Saved synthetic dataset → {DATASET_PATH}")
    return df


# ── 2. Train ───────────────────────────────────────────────────────────────

def train():
    df = load_dataset()
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Class distribution:\n{df['label'].value_counts().to_string()}")

    X = df[FEATURE_NAMES].fillna(-1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline: scaler + Random Forest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    print("[INFO] Training RandomForest pipeline …")
    pipeline.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred).tolist()

    # Cross-val
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    metrics = {
        "accuracy":       round(acc, 4),
        "roc_auc":        round(auc, 4),
        "cv_mean":        round(cv_scores.mean(), 4),
        "cv_std":         round(cv_scores.std(), 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_names":  FEATURE_NAMES,
        "n_train":        int(len(X_train)),
        "n_test":         int(len(X_test)),
    }

    print(f"\n{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"  CV Acc   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"{'='*50}\n")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

    # ── Save artefacts ────────────────────────────────────────────────────
    with open("model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    with open("features.pkl", "wb") as f:
        pickle.dump(FEATURE_NAMES, f)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("[INFO] Saved → model.pkl, features.pkl, metrics.json")
    return pipeline, metrics


if __name__ == "__main__":
    train()
