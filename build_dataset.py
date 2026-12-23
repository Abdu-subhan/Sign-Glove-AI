from pathlib import Path
import pandas as pd

DATASET_ROOT = Path("data/ASL-Sensor-Dataglove-Dataset")
OUT_PATH = Path("data/combined_dataset.csv")


def main() -> None:
    csv_files = [
        p for p in DATASET_ROOT.rglob("*.csv")
        if p.name != "combined_dataset.csv"
    ]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {DATASET_ROOT}")

    frames = []
    for path in csv_files:
        df = pd.read_csv(path)
        df["label"] = path.stem.strip().upper()
        if "user_id" not in df.columns:
            df["user_id"] = path.parent.name
        df["source_file"] = str(path)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_PATH, index=False)

    print(f"Merged {len(csv_files)} files -> {OUT_PATH} {combined.shape}")
    print("Classes:", sorted(combined["label"].unique().tolist()))


if __name__ == "__main__":
    main()