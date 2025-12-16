import argparse
import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


ZERO_AS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def clip_outliers_iqr(df_features: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """Clip outliers using IQR bounds (winsorize) per column."""
    clipped = df_features.copy()
    for c in clipped.columns:
        q1 = clipped[c].quantile(0.25)
        q3 = clipped[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        clipped[c] = clipped[c].clip(lower, upper)
    return clipped


def preprocess_diabetes(input_csv: str, output_csv: str, target: str = "Outcome") -> None:
    # --- Validate paths ---
    if not os.path.exists(input_csv):
        raise FileNotFoundError(
            f"Input file not found: {input_csv}\n"
            "Pastikan path benar dan file CSV ada di repo (mis. namadataset_raw/diabetes.csv)."
        )

    out_dir = os.path.dirname(output_csv) or "."
    os.makedirs(out_dir, exist_ok=True)

    # --- Load ---
    df = pd.read_csv(input_csv)

    # --- Drop duplicates ---
    df = df.drop_duplicates().reset_index(drop=True)

    # --- Treat zeros as missing for medical cols (if columns exist) ---
    use_cols = [c for c in ZERO_AS_MISSING_COLS if c in df.columns]
    if use_cols:
        df[use_cols] = df[use_cols].replace(0, np.nan)

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' tidak ditemukan.\n"
            f"Kolom yang ada: {list(df.columns)}"
        )

    # --- Split feature/target (tanpa train/test) ---
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    # --- Outlier handling ---
    X = clip_outliers_iqr(X, factor=1.5)

    # --- Impute + Scale ---
    pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    X_processed = pipe.fit_transform(X)
    X_processed_df = pd.DataFrame(X_processed, columns=X.columns)

    # --- Save output ---
    df_preprocessed = pd.concat([X_processed_df, y.reset_index(drop=True)], axis=1)
    df_preprocessed.to_csv(output_csv, index=False)

    print("✅ Preprocessing selesai!")
    print("Input :", input_csv)
    print("Output:", output_csv)
    print("Shape :", df_preprocessed.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path CSV mentah (relative path).")
    parser.add_argument("--output", required=True, help="Path output CSV hasil preprocessing.")
    parser.add_argument("--target", default="Outcome", help="Nama kolom target.")
    args = parser.parse_args()

    preprocess_diabetes(args.input, args.output, args.target)


if __name__ == "__main__":
    main()
