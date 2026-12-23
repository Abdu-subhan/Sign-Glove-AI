import argparse
from pathlib import Path
import pandas as pd

OUT_PATH = Path("data/combined_dataset.csv")
COLUMNS = [
    "flex_1", "flex_2", "flex_3", "flex_4", "flex_5",
    "ACCx_body", "ACCy_body", "ACCz_body",
    "GYRx", "GYRy", "GYRz",
    "label", "user_id", "source_file",
]


def append_sample(values: list[float], label: str, user_id: str, clip_id: str) -> None:
    if len(values) != 11:
        raise ValueError(f"Expected 11 sensor values, got {len(values)}")

    row = {col: val for col, val in zip(COLUMNS[:11], values)}
    row["label"] = label.strip().upper()
    row["user_id"] = user_id
    row["source_file"] = f"custom/{user_id}/{clip_id}.csv"

    df_row = pd.DataFrame([row], columns=COLUMNS)
    header = not OUT_PATH.exists()
    df_row.to_csv(OUT_PATH, mode="a", index=False, header=header)
    print(f"Appended {row['label']} ({row['source_file']}) -> {OUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Log 11-feature custom glove sample")
    parser.add_argument("--label", required=True, help="e.g. ML_A or HELLO")
    parser.add_argument("--user-id", default="glove_v1")
    parser.add_argument("--clip-id", default="session_01")
    parser.add_argument("--values", nargs=11, type=float, required=True)
    args = parser.parse_args()
    append_sample(args.values, args.label, args.user_id, args.clip_id)


if __name__ == "__main__":
    main()