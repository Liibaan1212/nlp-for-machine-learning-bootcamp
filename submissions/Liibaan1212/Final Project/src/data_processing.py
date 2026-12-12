"""Download, load, inspect, and clean the UCI SMS Spam Collection."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import pandas as pd

DATA_DIR = Path("data")
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
RAW_FILE = DATA_DIR / "SMSSpamCollection"


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        return RAW_FILE
    print("Downloading the UCI SMS Spam Collection...")
    try:
        with urlopen(DATA_URL, timeout=45) as response:
            archive_bytes = response.read()
        with ZipFile(io.BytesIO(archive_bytes)) as archive:
            member = next(n for n in archive.namelist()
                          if n.lower().endswith("smsspamcollection"))
            RAW_FILE.write_bytes(archive.read(member))
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Download the ZIP from "
            "https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
            "and place the extracted SMSSpamCollection file in data/."
        ) from exc
    return RAW_FILE


def load_and_clean():
    path = download_dataset()
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"],
                     encoding="utf-8", quoting=3, on_bad_lines="skip")
    print("\n--- Raw data overview ---")
    print(f"Rows: {len(df):,}")
    print(f"Missing text: {df['text'].isna().sum()}")
    print(f"Duplicate texts: {df['text'].duplicated().sum()}")
    print("Raw label counts:")
    print(df["label"].value_counts(dropna=False))

    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].ne("") & df["label"].isin(["ham", "spam"])].copy()
    # Remove duplicate message bodies before splitting to prevent leakage.
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)

    df["char_length"] = df["text"].str.len()
    df["word_length"] = df["text"].str.split().str.len()
    print("\n--- Clean data overview ---")
    print(f"Documents after cleaning/deduplication: {len(df):,}")
    print(f"Duplicate texts remaining: {df['text'].duplicated().sum()}")
    print("Class counts:")
    print(df["label"].value_counts())
    print("\nDocument length (characters):")
    print(df["char_length"].describe().round(2))
    return df


if __name__ == "__main__":
    data = load_and_clean()
    print("\nData is ready. Training script will use this same cleaning pipeline.")
