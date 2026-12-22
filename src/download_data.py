"""Download the AI4I 2020 Predictive Maintenance dataset (UCI id=601).

Usage (from the project root):
    python -m src.download_data
"""

from ucimlrepo import fetch_ucirepo

from src.data import DATA_PATH


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_ucirepo(id=601).data.original
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}")


if __name__ == "__main__":
    main()
