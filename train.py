import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/combined_dataset.csv")
MODELS_DIR = Path("models")

TARGET_11_FEATURES = [
    "flex_1", "flex_2", "flex_3", "flex_4", "flex_5",
    "ACCx_body", "ACCy_body", "ACCz_body",
    "GYRx", "GYRy", "GYRz",
]

KEEP_LABELS = {
    "HELLO",
    "GOOD",
    "GOODBYE",
    "FINE",
    "PLEASE",
    "SORRY",
    "THANKYOU",
    "YES",
    "NO",
}


def load_dataset(csv_path: Path):
    df = pd.read_csv(csv_path).dropna(subset=["label"])
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].isin(KEEP_LABELS)].copy()

    if df.empty:
        raise ValueError("No rows left after filtering with KEEP_LABELS.")

    col_lookup = {c.lower(): c for c in df.columns}
    resolved_cols = []
    for target in TARGET_11_FEATURES:
        match = col_lookup.get(target.lower())
        if match is None:
            raise ValueError(f"Missing '{target}'. Available: {list(df.columns)}")
        resolved_cols.append(match)

    X_df = df[resolved_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~X_df.isna().any(axis=1)

    X = X_df.loc[valid_mask].values.astype(float)
    y = df.loc[valid_mask, "label"].values
    groups = (
        df.loc[valid_mask, "source_file"].astype(str).values
        if "source_file" in df.columns
        else np.arange(len(y)).astype(str)
    )
    return X, y, groups, resolved_cols


def split_data(X, y, groups):
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 20:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        print("Split mode: GroupShuffleSplit by source_file (leakage-safe)")
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    print("Split mode: Stratified train_test_split (fallback)")
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def main() -> None:
    X, y, groups, feature_cols = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(X, y, groups)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    print("\n=== Evaluation Report ===")
    print(classification_report(y_test, preds, digits=2, zero_division=0)) #

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    metadata = {
        "features": feature_cols,
        "n_features": len(feature_cols),
        "classes": model.classes_.tolist(),
        "labels_kept": sorted(KEEP_LABELS),
    }
    (MODELS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved model, scaler, and metadata to {MODELS_DIR}/")


if __name__ == "__main__":
    main()