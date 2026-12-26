import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI PATH
# Semua path dihitung otomatis dari lokasi file ini,
# jadi script bisa dijalankan dari komputer mana pun.
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# DAFTAR FEATURE
# Numerik = berupa angka
# Kategorik = berupa teks/kategori
# ============================================================

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
    "num_services",
    "avg_charge_per_service",
    "total_charge_per_month",
    "has_partner_dependents",
    "premium_services",
    "has_internet"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group"
]

# ============================================================
# LANGKAH 1: LOAD DATA
# ============================================================

def load_data():
    if not RAW_DATA.exists():
        raise FileNotFoundError(
            "Dataset tidak ditemukan di data/raw. "
            "Jalankan dulu: kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip"
        )

    df = pd.read_csv(RAW_DATA)
    print(f"[LOAD] Data dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df

# ============================================================
# LANGKAH 2: DATA CLEANING
# Memperbaiki masalah kualitas data sebelum dianalisis.
# ============================================================

def clean_data(df):
    df = df.copy()
    df = df.rename(columns={"customerID": "customer_id"})

    # TotalCharges bertipe teks dan ada yang kosong -> ubah ke angka
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Pelanggan tenure 0 wajar TotalCharges-nya 0
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[
        df["tenure"] == 0, "TotalCharges"
    ].fillna(0)

    # Sisa missing diisi median
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Target: Yes = 1 (churn), No = 0 (bertahan)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["Churn"])

    # Seragamkan nilai layanan yang bermakna "tidak punya layanan"
    service_columns = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]
    for col in service_columns:
        df[col] = df[col].replace(
            {"No internet service": "No", "No phone service": "No"}
        )

    df = df.drop_duplicates(subset="customer_id")

    print(f"[CLEAN] Cleaning selesai. Churn rate: {df['Churn'].mean()*100:.2f}%")
    return df

# ============================================================
# LANGKAH 3: FEATURE ENGINEERING
# Membuat feature baru yang lebih bermakna bisnis,
# teknik yang kamu pelajari di data mining.
# ============================================================

def feature_engineering(df):
    df = df.copy()

    service_binary = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]
    df["num_services"] = df[service_binary].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 100],
        labels=["0-6 Months", "7-12 Months", "13-24 Months", "25+ Months"]
    )

    df["avg_charge_per_service"] = df["MonthlyCharges"] / (df["num_services"] + 1)
    df["total_charge_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)

    df["has_partner_dependents"] = (
        (df["Partner"] == "Yes") & (df["Dependents"] == "Yes")
    ).astype(int)

    df["premium_services"] = (
        (df["OnlineSecurity"] == "Yes") &
        (df["DeviceProtection"] == "Yes") &
        (df["TechSupport"] == "Yes")
    ).astype(int)

    df["has_internet"] = (df["InternetService"] != "No").astype(int)

    print("[FEATURE] Feature engineering selesai.")
    return df

# ============================================================
# LANGKAH 4: SEGMENTASI PELANGGAN
# Mengubah skor risiko menjadi segmentasi yang bisa
# langsung dipakai tim bisnis untuk aksi retention.
# ============================================================

def create_segments(df, churn_probabilities):
    median_charge = df["MonthlyCharges"].median()
    segments = []

    for prob, tenure, charge in zip(
        churn_probabilities, df["tenure"], df["MonthlyCharges"]
    ):
        if prob >= 0.50 and tenure <= 6:
            segments.append("High Risk New User")
        elif prob >= 0.50 and charge >= median_charge:
            segments.append("High Value High Risk")
        elif prob >= 0.50:
            segments.append("Price Sensitive High Risk")
        elif prob < 0.20 and tenure >= 24:
            segments.append("Loyal Advocate")
        else:
            segments.append("Stable Customer")

    return segments

# ============================================================
# LANGKAH 5: MODEL PIPELINE
# Preprocessing + model dalam satu pipeline rapi,
# pola standar di dunia kerja agar tidak bocor data (data leakage).
# ============================================================

def build_pipeline():
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# ============================================================
# MAIN: MENJALANKAN SELURUH PIPELINE
# ============================================================

def main():
    print("=" * 55)
    print("CUSTOMER CHURN ANALYTICS PIPELINE")
    print("=" * 55)

    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)

    y = df["Churn"]
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    X["tenure_group"] = X["tenure_group"].astype(str)

    # Bagi data: 75% untuk belajar, 25% untuk ujian
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

    pipeline = build_pipeline()
    print("[MODEL] Training model...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "test_samples": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "churn_rate_test": float(y_test.mean()),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }

    print("\n[METRIC] Evaluasi model pada data test:")
    print(json.dumps(metrics, indent=4))

    # Feature importance: faktor pendorong churn
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_

    feature_importance = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    feature_importance.to_csv(
        PROCESSED_DIR / "feature_importance.csv", index=False
    )

    print("\n[TOP] 10 faktor pendorong churn:")
    print(feature_importance.head(10).to_string(index=False))

    # Prediksi risiko untuk SEMUA pelanggan
    full_prob = pipeline.predict_proba(X)[:, 1]
    full_pred = pipeline.predict(X)

    output = df.copy()
    output["churn_probability"] = full_prob
    output["churn_prediction"] = full_pred
    output["segment"] = create_segments(output, full_prob)
    output["tenure_group"] = output["tenure_group"].astype(str)

    dashboard_columns = [
        "customer_id", "tenure", "MonthlyCharges", "TotalCharges",
        "Contract", "InternetService", "PaymentMethod", "PaperlessBilling",
        "OnlineSecurity", "TechSupport", "num_services", "tenure_group",
        "Churn", "churn_probability", "churn_prediction", "segment"
    ]

    output[dashboard_columns].to_csv(
        PROCESSED_DIR / "customer_risk_scores.csv", index=False
    )

    joblib.dump(pipeline, MODEL_DIR / "churn_pipeline.joblib")

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n[SAVE] Artifact tersimpan:")
    print("- data/processed/customer_risk_scores.csv")
    print("- data/processed/feature_importance.csv")
    print("- models/churn_pipeline.joblib")
    print("- models/metrics.json")
    print("\nPIPELINE SELESAI ✅")

if __name__ == "__main__":
    main()