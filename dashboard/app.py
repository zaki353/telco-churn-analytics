import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# PATH ARTIFACT (hasil dari train_model.py)
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RISK_PATH = BASE_DIR / "data" / "processed" / "customer_risk_scores.csv"
FI_PATH = BASE_DIR / "data" / "processed" / "feature_importance.csv"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

# Guard: kalau artifact belum ada, beri pesan jelas
if not (RISK_PATH.exists() and FI_PATH.exists() and METRICS_PATH.exists()):
    st.error(
        "Artifact belum ditemukan. Jalankan dulu: python src/train_model.py"
    )
    st.stop()

@st.cache_data
def load_data():
    df = pd.read_csv(RISK_PATH)
    fi = pd.read_csv(FI_PATH)
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return df, fi, metrics

df, feature_importance, metrics = load_data()

# ============================================================
# PERSIAPAN DATA
# ============================================================

df["churn_label"] = df["Churn"].map({0: "No", 1: "Yes"})
df["tenure_group"] = df["tenure_group"].astype(str)

feature_importance["feature_clean"] = (
    feature_importance["feature"]
    .str.replace("cat__", "", regex=False)
    .str.replace("num__", "", regex=False)
)

# ============================================================
# SIDEBAR: FILTER INTERAKTIF
# ============================================================

st.sidebar.title("🔎 Filter")

risk_threshold = st.sidebar.slider(
    "Risk Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.50,
    step=0.05
)

selected_segments = st.sidebar.multiselect(
    "Segment",
    options=sorted(df["segment"].unique()),
    default=sorted(df["segment"].unique())
)

selected_contracts = st.sidebar.multiselect(
    "Contract",
    options=sorted(df["Contract"].unique()),
    default=sorted(df["Contract"].unique())
)

selected_internet = st.sidebar.multiselect(
    "Internet Service",
    options=sorted(df["InternetService"].unique()),
    default=sorted(df["InternetService"].unique())
)

selected_payment = st.sidebar.multiselect(
    "Payment Method",
    options=sorted(df["PaymentMethod"].unique()),
    default=sorted(df["PaymentMethod"].unique())
)

min_tenure = int(df["tenure"].min())
max_tenure = int(df["tenure"].max())

tenure_range = st.sidebar.slider(
    "Tenure Months",
    min_value=min_tenure,
    max_value=max_tenure,
    value=(min_tenure, max_tenure)
)

# ============================================================
# APLIKASIKAN FILTER
# ============================================================

filtered = df[
    df["segment"].isin(selected_segments) &
    df["Contract"].isin(selected_contracts) &
    df["InternetService"].isin(selected_internet) &
    df["PaymentMethod"].isin(selected_payment) &
    df["tenure"].between(tenure_range[0], tenure_range[1])
].copy()

if filtered.empty:
    st.warning("Tidak ada data yang cocok dengan filter saat ini.")
    st.stop()

high_risk = filtered[filtered["churn_probability"] >= risk_threshold].copy()

# ============================================================
# HEADER + KPI
# ============================================================

st.title("📊 Customer Churn Analytics Dashboard")
st.caption(
    "Analisis churn pelanggan menggunakan dataset Telco Customer Churn (Kaggle). "
    "Dashboard ini membantu tim bisnis mengidentifikasi pelanggan berisiko "
    "dan memprioritaskan aksi retention."
)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Total Customers", f"{len(filtered):,}")

with col2:
    st.metric("Actual Churn Rate", f"{filtered['Churn'].mean() * 100:.2f}%")

with col3:
    st.metric("High Risk Customers", f"{len(high_risk):,}")

with col4:
    st.metric(
        "Monthly Charges at Risk",
        f"${high_risk['MonthlyCharges'].sum():,.0f}"
    )

with col5:
    st.metric("Model ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

st.divider()

# ============================================================
# TABS
# ============================================================

tab_overview, tab_drivers, tab_segments, tab_risk, tab_reco = st.tabs(
    ["Overview", "Churn Drivers", "Segments", "Risk Explorer", "Recommendations"]
)

# ---------- TAB 1: OVERVIEW ----------
with tab_overview:
    st.subheader("Overview")

    col_a, col_b = st.columns(2)

    with col_a:
        fig = px.histogram(
            filtered,
            x="Contract",
            color="churn_label",
            barmode="group",
            title="Churn by Contract",
            color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"},
            height=380
        )
        st.plotly_chart(fig, width="stretch")

    with col_b:
        fig = px.box(
            filtered,
            x="InternetService",
            y="churn_probability",
            color="churn_label",
            title="Churn Probability by Internet Service",
            height=380
        )
        st.plotly_chart(fig, width="stretch")

    col_c, col_d = st.columns(2)

    with col_c:
        fig = px.histogram(
            filtered,
            x="tenure",
            color="churn_label",
            nbins=36,
            barmode="overlay",
            title="Tenure Distribution",
            height=380
        )
        fig.update_traces(opacity=0.75)
        st.plotly_chart(fig, width="stretch")

    with col_d:
        sample_df = filtered
        if len(filtered) > 5000:
            sample_df = filtered.sample(5000, random_state=42)

        fig = px.scatter(
            sample_df,
            x="MonthlyCharges",
            y="TotalCharges",
            color="segment",
            opacity=0.6,
            title="Monthly Charges vs Total Charges",
            height=380
        )
        st.plotly_chart(fig, width="stretch")

# ---------- TAB 2: DRIVERS ----------
with tab_drivers:
    st.subheader("Top Churn Drivers")

    top_features = feature_importance.head(20)

    fig = px.bar(
        top_features,
        x="importance",
        y="feature_clean",
        orientation="h",
        title="Feature Importance",
        height=650
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        """
        Feature dengan bar paling panjang adalah faktor yang paling
        berpengaruh terhadap prediksi churn. Inilah dasar untuk
        merancang strategi retention.
        """
    )

# ---------- TAB 3: SEGMENTS ----------
with tab_segments:
    st.subheader("Customer Segments")

    segment_summary = filtered.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_churn_probability=("churn_probability", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
        actual_churn_rate=("Churn", "mean")
    ).reset_index()

    segment_summary["actual_churn_rate"] = (
        segment_summary["actual_churn_rate"] * 100
    ).round(2)

    col_a, col_b = st.columns(2)

    with col_a:
        fig = px.bar(
            segment_summary,
            x="segment",
            y="customers",
            color="segment",
            title="Customers by Segment",
            height=380
        )
        st.plotly_chart(fig, width="stretch")

    with col_b:
        fig = px.scatter(
            segment_summary,
            x="avg_monthly_charges",
            y="avg_churn_probability",
            size="customers",
            color="segment",
            hover_name="segment",
            title="Avg Monthly Charges vs Churn Probability",
            height=380
        )
        st.plotly_chart(fig, width="stretch")

    st.dataframe(segment_summary, width="stretch")

# ---------- TAB 4: RISK EXPLORER ----------
with tab_risk:
    st.subheader("High Risk Customer Explorer")

    st.write(f"Pelanggan dengan churn probability >= {risk_threshold:.2f}")

    search_customer = st.text_input("Cari customer_id")

    risk_table = high_risk.sort_values("churn_probability", ascending=False)

    if search_customer:
        risk_table = risk_table[
            risk_table["customer_id"].str.contains(
                search_customer, case=False, na=False
            )
        ]

    if risk_table.empty:
        st.info("Tidak ada pelanggan high risk pada filter ini.")
    else:
        st.dataframe(
            risk_table[
                [
                    "customer_id", "segment", "tenure", "MonthlyCharges",
                    "Contract", "PaymentMethod", "InternetService",
                    "churn_probability", "Churn"
                ]
            ],
            column_config={
                "churn_probability": st.column_config.ProgressColumn(
                    "Risk Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f"
                ),
                "MonthlyCharges": st.column_config.NumberColumn(
                    "Monthly Charges",
                    format="$%.0f"
                )
            },
            width="stretch"
        )

        csv = risk_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download High Risk Customer List",
            data=csv,
            file_name="high_risk_customers.csv",
            mime="text/csv"
        )

# ---------- TAB 5: RECOMMENDATIONS ----------
with tab_reco:
    st.subheader("Business Recommendations")

    if high_risk.empty:
        st.success("Tidak ada pelanggan high risk pada threshold saat ini.")
    else:
        revenue_at_risk = high_risk["MonthlyCharges"].sum()
        potential_saved = revenue_at_risk * 0.20

        st.info(
            f"Total monthly charges pelanggan high risk: "
            f"${revenue_at_risk:,.0f}. "
            f"Jika campaign retention menyelamatkan 20% saja, perusahaan "
            f"mempertahankan sekitar ${potential_saved:,.0f} per bulan."
        )

        segment_priority = high_risk.groupby("segment").agg(
            customers=("customer_id", "count"),
            monthly_revenue_at_risk=("MonthlyCharges", "sum")
        ).sort_values("monthly_revenue_at_risk", ascending=False).reset_index()

        st.dataframe(segment_priority, width="stretch")

        st.markdown(
            """
            ### Retention Playbook

            **High Value High Risk** → hubungi personal, tawarkan diskon loyalitas, prioritas support.

            **High Risk New User** → perbaiki onboarding 30 hari pertama, email edukasi fitur.

            **Price Sensitive High Risk** → tawarkan kontrak tahunan, promo auto-pay.

            **Loyal Advocate** → jadikan target referral program dan reward.

            **Stable Customer** → jaga kualitas layanan, monitor perubahan perilaku.
            """
        )

st.divider()
st.caption(
    "Dataset: Telco Customer Churn (Kaggle) | Portfolio Data Analyst"
)