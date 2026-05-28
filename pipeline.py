"""
========================================================
Banking Customer Loyalty Prediction - Full ML Pipeline
Author  : Senior AI/ML Engineer
Version : 1.0
Purpose : End-to-end ML pipeline for customer loyalty
          classification using real banking dataset.
========================================================
"""

# ── Standard library ──────────────────────────────────
import os, warnings, joblib
warnings.filterwarnings("ignore")

# ── Data manipulation ─────────────────────────────────
import pandas as pd
import numpy as np

# ── Visualisation ─────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Preprocessing ─────────────────────────────────────
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

# ── Models ────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# ── Evaluation ────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ── Hyper-parameter search ────────────────────────────
from sklearn.model_selection import RandomizedSearchCV

# ── Paths ─────────────────────────────────────────────
BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA     = os.path.join(BASE, "data", "Banking.xlsx")
OUT      = os.path.join(BASE, "outputs")
MODELS   = os.path.join(BASE, "models")
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

# ── Plot style ────────────────────────────────────────
PALETTE = ["#1a3c5e", "#2e7dbd", "#4caf7d", "#f4a321", "#e05c3a",
           "#9b59b6", "#16a085", "#e74c3c", "#2980b9", "#f39c12"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 13,
                     "axes.labelsize": 11, "figure.dpi": 130})


# ═══════════════════════════════════════════════════════
# STEP 1 — LOAD & MERGE DATA
# ═══════════════════════════════════════════════════════
def load_data(path: str) -> pd.DataFrame:
    """Load all sheets and merge into one analytical dataframe."""
    print("\n" + "═"*60)
    print("  STEP 1 — LOADING DATASET")
    print("═"*60)

    xl = pd.ExcelFile(path)
    clients  = pd.read_excel(xl, "Clients - Banking")
    gender   = pd.read_excel(xl, "Gender")
    banking  = pd.read_excel(xl, "Banking Relationship")
    advisors = pd.read_excel(xl, "Investment Advisor")

    print(f"  ✔  Clients sheet   : {clients.shape}")
    print(f"  ✔  Gender sheet    : {gender.shape}")
    print(f"  ✔  Banking Rel.    : {banking.shape}")
    print(f"  ✔  Advisors sheet  : {advisors.shape}")

    # Merge lookup tables
    df = (clients
          .merge(gender,   on="GenderId",  how="left")
          .merge(banking,  on="BRId",      how="left")
          .merge(advisors, on="IAId",      how="left"))

    print(f"\n  Merged dataframe   : {df.shape}")
    print(f"  Columns            : {list(df.columns)}")
    return df


# ═══════════════════════════════════════════════════════
# STEP 2 — DATA CLEANING
# ═══════════════════════════════════════════════════════
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Remove duplicates
    - Correct dtypes
    - Treat outliers (IQR capping)
    - Drop leakage / ID columns
    """
    print("\n" + "═"*60)
    print("  STEP 2 — DATA CLEANING")
    print("═"*60)

    orig_rows = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicates removed : {orig_rows - len(df)}")

    # Missing values (none expected but guard anyway)
    df = df.fillna(df.median(numeric_only=True))
    print(f"  Missing values     : {df.isnull().sum().sum()} remaining")

    # Derived column: tenure in years
    df["Joined Bank"] = pd.to_datetime(df["Joined Bank"])
    df["Tenure_Years"] = (
        pd.Timestamp("2024-01-01") - df["Joined Bank"]
    ).dt.days / 365.25

    # IQR-based outlier capping for key financial columns
    financial_cols = [
        "Estimated Income", "Superannuation Savings", "Credit Card Balance",
        "Bank Loans", "Bank Deposits", "Checking Accounts", "Saving Accounts",
        "Foreign Currency Account", "Business Lending"
    ]
    for col in financial_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
        before = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"  Outliers capped [{col}]: {before}")

    # Drop columns not useful for ML (IDs, raw names, raw dates, lookup IDs)
    drop_cols = ["Client ID", "Name", "Banking Contact", "Location ID",
                 "Joined Bank", "GenderId", "BRId", "IAId"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    print(f"\n  Final clean shape  : {df.shape}")
    return df


# ═══════════════════════════════════════════════════════
# STEP 3 — EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════
def run_eda(df: pd.DataFrame):
    """Generate and save all EDA visualisations."""
    print("\n" + "═"*60)
    print("  STEP 3 — EXPLORATORY DATA ANALYSIS")
    print("═"*60)

    # ── 3.1 Loyalty Distribution ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    loyalty_counts = df["Loyalty Classification"].value_counts()
    axes[0].bar(loyalty_counts.index, loyalty_counts.values,
                color=PALETTE[:4], edgecolor="white", linewidth=0.8)
    axes[0].set_title("Customer Loyalty Tier Distribution")
    axes[0].set_xlabel("Loyalty Tier")
    axes[0].set_ylabel("Number of Customers")
    for i, v in enumerate(loyalty_counts.values):
        axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")

    loyalty_pct = loyalty_counts / loyalty_counts.sum() * 100
    axes[1].pie(loyalty_pct.values, labels=loyalty_pct.index,
                autopct="%1.1f%%", colors=PALETTE[:4],
                startangle=140, wedgeprops={"edgecolor": "white"})
    axes[1].set_title("Loyalty Tier Share (%)")
    plt.suptitle("Target Variable: Loyalty Classification", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_loyalty_distribution.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 01_loyalty_distribution.png")

    # ── 3.2 Age Distribution by Loyalty ───────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    for tier, color in zip(["Jade", "Silver", "Gold", "Platinum"], PALETTE[:4]):
        subset = df[df["Loyalty Classification"] == tier]["Age"]
        ax.hist(subset, bins=25, alpha=0.65, label=tier, color=color, edgecolor="white")
    ax.set_title("Age Distribution Across Loyalty Tiers")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_age_distribution.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 02_age_distribution.png")

    # ── 3.3 Income by Loyalty ─────────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    order = ["Jade", "Silver", "Gold", "Platinum"]
    data_to_plot = [df[df["Loyalty Classification"] == t]["Estimated Income"].values for t in order]
    bp = ax.boxplot(data_to_plot, labels=order, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], PALETTE[:4]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Estimated Income Distribution by Loyalty Tier")
    ax.set_xlabel("Loyalty Tier")
    ax.set_ylabel("Estimated Income ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_income_by_loyalty.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 03_income_by_loyalty.png")

    # ── 3.4 Gender Analysis ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    gender_counts = df["Gender"].value_counts()
    axes[0].bar(gender_counts.index, gender_counts.values,
                color=[PALETTE[1], PALETTE[4]], edgecolor="white")
    axes[0].set_title("Gender Distribution")
    axes[0].set_ylabel("Customers")

    gender_loyalty = df.groupby(["Gender", "Loyalty Classification"]).size().unstack(fill_value=0)
    gender_loyalty.plot(kind="bar", ax=axes[1], color=PALETTE[:4], edgecolor="white")
    axes[1].set_title("Loyalty Tier by Gender")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Count")
    axes[1].legend(title="Loyalty Tier", bbox_to_anchor=(1, 1))
    axes[1].tick_params(axis="x", rotation=0)
    plt.suptitle("Gender Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_gender_analysis.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 04_gender_analysis.png")

    # ── 3.5 Banking Relationship ──────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    br_loyalty = df.groupby(["Banking Relationship", "Loyalty Classification"]).size().unstack(fill_value=0)
    br_loyalty.plot(kind="bar", ax=ax, color=PALETTE[:4], edgecolor="white", width=0.7)
    ax.set_title("Loyalty Tier by Banking Relationship Type")
    ax.set_xlabel("Banking Relationship")
    ax.set_ylabel("Number of Customers")
    ax.legend(title="Loyalty", bbox_to_anchor=(1, 1))
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUT}/05_banking_relationship.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 05_banking_relationship.png")

    # ── 3.6 Top Advisors by Platinum Customers ────────
    if "Investment Advisor" in df.columns:
        top_adv = (df[df["Loyalty Classification"] == "Platinum"]
                   .groupby("Investment Advisor").size()
                   .sort_values(ascending=False).head(10))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.barh(top_adv.index[::-1], top_adv.values[::-1], color=PALETTE[3], edgecolor="white")
        ax.set_title("Top 10 Advisors by Platinum Customer Count")
        ax.set_xlabel("Platinum Customers")
        plt.tight_layout()
        plt.savefig(f"{OUT}/06_top_advisors.png", bbox_inches="tight")
        plt.close()
        print("  ✔  Saved: 06_top_advisors.png")

    # ── 3.7 Nationality ───────────────────────────────
    top_nat = df["Nationality"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(top_nat.index, top_nat.values, color=PALETTE, edgecolor="white")
    ax.set_title("Top 10 Nationalities")
    ax.set_xlabel("Nationality")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUT}/07_nationality.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 07_nationality.png")

    # ── 3.8 Occupation ────────────────────────────────
    top_occ = df["Occupation"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.barh(top_occ.index[::-1], top_occ.values[::-1], color=PALETTE[2], edgecolor="white")
    ax.set_title("Top 12 Occupations")
    ax.set_xlabel("Count")
    plt.tight_layout()
    plt.savefig(f"{OUT}/08_occupation.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 08_occupation.png")

    # ── 3.9 Correlation Heatmap ───────────────────────
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, linewidths=0.4,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/09_correlation_heatmap.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 09_correlation_heatmap.png")

    # ── 3.10 Fee Structure ────────────────────────────
    fee_loyalty = df.groupby(["Fee Structure", "Loyalty Classification"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    fee_loyalty.plot(kind="bar", ax=ax, color=PALETTE[:4], edgecolor="white")
    ax.set_title("Loyalty Tier by Fee Structure")
    ax.set_xlabel("Fee Structure")
    ax.set_ylabel("Count")
    ax.legend(title="Loyalty", bbox_to_anchor=(1, 1))
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUT}/10_fee_structure.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 10_fee_structure.png")

    print("\n  ✅  EDA complete — 10 charts saved to /outputs/")


# ═══════════════════════════════════════════════════════
# STEP 4 — FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven features that increase model signal.
    Each feature is grounded in banking business logic.
    """
    print("\n" + "═"*60)
    print("  STEP 4 — FEATURE ENGINEERING")
    print("═"*60)

    # 4.1 Tenure Category
    # Long-tenured customers are typically more loyal and profitable.
    df["Tenure_Category"] = pd.cut(
        df["Tenure_Years"],
        bins=[0, 2, 5, 10, 20, 100],
        labels=["New", "Developing", "Established", "Loyal", "Champion"]
    )
    print("  ✔  Tenure_Category  (loyalty signal for retention modelling)")

    # 4.2 Fee Category numeric
    # Fee tier correlates with engagement level and product usage.
    fee_map = {"Low": 1, "Mid": 2, "High": 3}
    df["Fee_Score"] = df["Fee Structure"].map(fee_map)
    print("  ✔  Fee_Score         (ordinal encoding of fee tier)")

    # 4.3 Customer Engagement Score
    # A composite count of active banking products — breadth of relationship.
    df["Engagement_Score"] = (
        (df["Amount of Credit Cards"] > 0).astype(int) +
        (df["Bank Loans"]             > 0).astype(int) +
        (df["Bank Deposits"]          > 0).astype(int) +
        (df["Checking Accounts"]      > 0).astype(int) +
        (df["Saving Accounts"]        > 0).astype(int) +
        (df["Foreign Currency Account"] > 0).astype(int) +
        (df["Business Lending"]       > 0).astype(int)
    )
    print("  ✔  Engagement_Score  (breadth of product usage)")

    # 4.4 Total Banking Assets
    # Higher total assets → greater wallet share and loyalty potential.
    df["Total_Assets"] = (
        df["Bank Deposits"] +
        df["Checking Accounts"] +
        df["Saving Accounts"] +
        df["Superannuation Savings"] +
        df["Foreign Currency Account"]
    )
    print("  ✔  Total_Assets      (wallet share proxy)")

    # 4.5 Total Liabilities
    df["Total_Liabilities"] = df["Bank Loans"] + df["Credit Card Balance"] + df["Business Lending"]
    print("  ✔  Total_Liabilities (debt burden indicator)")

    # 4.6 Net Worth Proxy
    df["Net_Worth_Proxy"] = df["Total_Assets"] - df["Total_Liabilities"]
    print("  ✔  Net_Worth_Proxy   (financial health signal)")

    # 4.7 Investment Activity Indicator
    # Customers with superannuation & foreign accounts are more invested.
    df["Investment_Active"] = (
        (df["Superannuation Savings"] > df["Superannuation Savings"].median()) &
        (df["Foreign Currency Account"] > 0)
    ).astype(int)
    print("  ✔  Investment_Active (high-value investor flag)")

    # 4.8 Savings Rate
    # Normalises savings against income — captures financial discipline.
    df["Savings_Rate"] = (
        df["Saving Accounts"] / (df["Estimated Income"] + 1)
    ).clip(0, 10)
    print("  ✔  Savings_Rate      (income-normalised saving behaviour)")

    # 4.9 Banking Relationship Score (ordinal)
    br_map = {"Retail": 1, "Institutional": 2, "Private Bank": 3}
    df["BR_Score"] = df["Banking Relationship"].map(br_map).fillna(1)
    print("  ✔  BR_Score          (relationship tier ordinal)")

    # 4.10 Age Group
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 50, 65, 100],
        labels=["Gen-Z", "Millennial", "Gen-X", "Boomer", "Senior"]
    )
    print("  ✔  Age_Group         (generational cohort segmentation)")

    print(f"\n  Final feature count : {df.shape[1]} columns")
    return df


# ═══════════════════════════════════════════════════════
# STEP 5 — PREPROCESSING FOR ML
# ═══════════════════════════════════════════════════════
def preprocess_for_ml(df: pd.DataFrame):
    """
    Encode categoricals, scale numerics, split train/test.
    Returns X_train, X_test, y_train, y_test, feature_names, label_encoder.
    """
    print("\n" + "═"*60)
    print("  STEP 5 — PREPROCESSING FOR ML")
    print("═"*60)

    # Drop text columns with high cardinality (not useful without NLP)
    drop_high_card = ["Nationality", "Occupation", "Banking Contact",
                      "Investment Advisor"]
    df = df.drop(columns=[c for c in drop_high_card if c in df.columns])

    # Encode remaining categoricals
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != "Loyalty Classification"]

    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
        print(f"  Label-encoded: {col}")

    # Target encoding
    target_le = LabelEncoder()
    df["Target"] = target_le.fit_transform(df["Loyalty Classification"])
    print(f"\n  Target classes : {list(target_le.classes_)}")
    print(f"  Target mapping : {dict(zip(target_le.classes_, target_le.transform(target_le.classes_)))}")

    X = df.drop(columns=["Loyalty Classification", "Target"])
    y = df["Target"]
    feature_names = list(X.columns)

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, f"{MODELS}/scaler.pkl")
    joblib.dump(target_le, f"{MODELS}/label_encoder.pkl")
    joblib.dump(le_dict, f"{MODELS}/cat_encoders.pkl")
    joblib.dump(feature_names, f"{MODELS}/feature_names.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train size : {X_train.shape}")
    print(f"  Test  size : {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names, target_le, scaler


# ═══════════════════════════════════════════════════════
# STEP 6 — MODEL TRAINING & COMPARISON
# ═══════════════════════════════════════════════════════
def train_and_compare(X_train, X_test, y_train, y_test, feature_names, target_le):
    """Train 5 classifiers and return comparative metrics + best model."""
    print("\n" + "═"*60)
    print("  STEP 6 — MODEL TRAINING & COMPARISON")
    print("═"*60)

    n_classes = len(target_le.classes_)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, C=0.5),
        "Decision Tree"      : DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        "XGBoost"            : XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                              use_label_encoder=False, eval_metric="mlogloss",
                                              random_state=42, verbosity=0),
        "CatBoost"           : CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05,
                                                   random_state=42, verbose=0),
    }

    results, trained_models = [], {}
    auc_avg = "macro" if n_classes > 2 else "binary"

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_prob  = model.predict_proba(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        auc  = roc_auc_score(y_test, y_prob, multi_class="ovr", average=auc_avg)

        results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                         "Recall": rec, "F1_Score": f1, "ROC_AUC": auc})
        trained_models[name] = model
        print(f"  {name:<22}  Acc={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

    results_df = pd.DataFrame(results).sort_values("F1_Score", ascending=False)
    results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)

    # ── Model comparison chart ────────────────────────
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    x = np.arange(len(metrics))
    width = 0.15
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (name, row) in enumerate(results_df.iterrows()):
        vals = [results_df.loc[row.name, m] for m in metrics]
        ax.bar(x + i*width, vals, width, label=results_df.loc[row.name, "Model"],
               color=PALETTE[i], edgecolor="white")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(f"{OUT}/11_model_comparison.png", bbox_inches="tight")
    plt.close()
    print("\n  ✔  Saved: 11_model_comparison.png")

    # ── Identify best model ───────────────────────────
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\n  🏆  Best model: {best_name}  (F1={results_df.iloc[0]['F1_Score']:.4f})")

    # ── Confusion matrix ──────────────────────────────
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=target_le.classes_)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/12_confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print("  ✔  Saved: 12_confusion_matrix.png")

    print("\n  Classification Report (Best Model):")
    print(classification_report(y_test, y_pred_best,
                                 target_names=target_le.classes_))

    return best_model, best_name, results_df, trained_models


# ═══════════════════════════════════════════════════════
# STEP 7 — HYPERPARAMETER TUNING & FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════
def optimize_model(best_model, best_name, X_train, X_test, y_train, y_test,
                   feature_names, target_le):
    """Tune best model and plot feature importances."""
    print("\n" + "═"*60)
    print("  STEP 7 — MODEL OPTIMISATION")
    print("═"*60)

    # ── 5-fold cross-validation ───────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(best_model, X_train, y_train,
                                 cv=cv, scoring="f1_weighted", n_jobs=-1)
    print(f"  Cross-val F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Hyper-parameter tuning (RandomizedSearch) ─────
    if "Random Forest" in best_name:
        param_grid = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth"    : [6, 8, 10, 12, None],
            "min_samples_split": [2, 5, 10],
            "max_features" : ["sqrt", "log2"],
        }
        search = RandomizedSearchCV(
            best_model, param_grid, n_iter=20, scoring="f1_weighted",
            cv=3, random_state=42, n_jobs=-1, verbose=0
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        print(f"  Best params : {search.best_params_}")
        print(f"  Best CV F1  : {search.best_score_:.4f}")

    elif "XGBoost" in best_name:
        param_grid = {
            "n_estimators" : [100, 200, 300],
            "max_depth"    : [4, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample"    : [0.7, 0.8, 1.0],
        }
        search = RandomizedSearchCV(
            best_model, param_grid, n_iter=15, scoring="f1_weighted",
            cv=3, random_state=42, n_jobs=-1, verbose=0
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        print(f"  Best params : {search.best_params_}")

    # ── Feature Importance ────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        idx = np.argsort(importances)[::-1][:20]
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.barh(
            [feature_names[i] for i in idx[::-1]],
            importances[idx[::-1]],
            color=PALETTE[0], edgecolor="white"
        )
        ax.set_title(f"Top 20 Feature Importances — {best_name}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(f"{OUT}/13_feature_importance.png", bbox_inches="tight")
        plt.close()
        print("  ✔  Saved: 13_feature_importance.png")

        # Print ranked features
        print("\n  Top 10 Features:")
        for rank, i in enumerate(idx[:10], 1):
            print(f"    {rank:2d}. {feature_names[i]:<35} {importances[i]:.4f}")

    # Save optimised model
    joblib.dump(best_model, f"{MODELS}/best_model.pkl")
    print(f"\n  ✔  Model saved to: {MODELS}/best_model.pkl")
    return best_model


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════
def main():
    print("\n" + "█"*60)
    print("  BANKING CUSTOMER LOYALTY PREDICTION — ML PIPELINE")
    print("  Industry-grade | End-to-End | Production Ready")
    print("█"*60)

    df_raw  = load_data(DATA)
    df_clean = clean_data(df_raw.copy())
    run_eda(df_clean.copy())
    df_feat  = engineer_features(df_clean.copy())

    X_train, X_test, y_train, y_test, feat_names, tgt_le, scaler = \
        preprocess_for_ml(df_feat.copy())

    best_model, best_name, results_df, all_models = \
        train_and_compare(X_train, X_test, y_train, y_test, feat_names, tgt_le)

    optimised = optimize_model(
        best_model, best_name,
        X_train, X_test, y_train, y_test,
        feat_names, tgt_le
    )

    print("\n" + "═"*60)
    print("  ✅  PIPELINE COMPLETE")
    print(f"  Outputs saved to  : {OUT}/")
    print(f"  Model saved to    : {MODELS}/best_model.pkl")
    print("═"*60)

    return optimised, results_df


if __name__ == "__main__":
    main()
