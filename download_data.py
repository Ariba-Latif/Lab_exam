from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

URL = (
    "https://huggingface.co/datasets/shreyaspullehf/"
    "emotion-dataset-20-emotions/resolve/main/"
    "emotion_dataset_v5_clean.csv"
)
DEST = Path(__file__).resolve().parent / "emotion_dataset_v5_clean.csv"

def main():
    if not DEST.exists():
        print("Downloading the 20-emotion dataset...")
        try:
            urlretrieve(URL, DEST)
        except Exception as exc:
            raise SystemExit(
                f"Download failed: {exc}\n"
                "Download the CSV from the URL in README.md and place it "
                "beside this script."
            )
    df = pd.read_csv(DEST)
    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))
    required = {"sentence", "emotion"}
    if not required.issubset(df.columns):
        raise SystemExit(
            "Expected columns 'sentence' and 'emotion'. "
            f"Found: {list(df.columns)}. Check the downloaded CSV."
        )
    print("\nEmotion distribution:")
    print(df["emotion"].value_counts())
    print("\nDataset is ready.")

if __name__ == "__main__":
    main()
