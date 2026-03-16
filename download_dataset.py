"""
download_dataset.py
Downloads the ISOT Fake News Dataset from Kaggle and prepares it for training.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def download_and_prepare():
    """Download the ISOT dataset via kagglehub and merge into a single CSV."""
    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, "news_dataset.csv")

    if os.path.exists(output_path):
        print(f"[✓] Dataset already exists at {output_path}")
        return output_path

    print("[*] Downloading ISOT Fake News Dataset from Kaggle ...")
    try:
        import kagglehub
        dataset_path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
    except Exception as e:
        print(f"[!] kagglehub download failed: {e}")
        print("\n--- Manual download instructions ---")
        print("1. Go to https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("2. Download and extract the ZIP into the 'data/' folder")
        print("3. You should have data/True.csv and data/Fake.csv")
        print("4. Re-run this script.")

        # Check if user has manually placed the files
        true_path = os.path.join(DATA_DIR, "True.csv")
        fake_path = os.path.join(DATA_DIR, "Fake.csv")
        if os.path.exists(true_path) and os.path.exists(fake_path):
            print("\n[✓] Found manually placed files! Proceeding with merge ...")
            dataset_path = DATA_DIR
        else:
            return None

    # ---- Find and merge the CSV files ----
    true_path = None
    fake_path = None

    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower() == "true.csv":
                true_path = os.path.join(root, f)
            elif f.lower() == "fake.csv":
                fake_path = os.path.join(root, f)

    if not true_path or not fake_path:
        print("[✗] Could not find True.csv and Fake.csv in downloaded data.")
        return None

    print(f"[*] Reading {true_path} ...")
    df_true = pd.read_csv(true_path)
    df_true["label"] = 1  # 1 = Real

    print(f"[*] Reading {fake_path} ...")
    df_fake = pd.read_csv(fake_path)
    df_fake["label"] = 0  # 0 = Fake

    df = pd.concat([df_true, df_fake], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

    # Keep only what we need
    df = df[["title", "text", "label"]]
    df.dropna(subset=["text"], inplace=True)

    df.to_csv(output_path, index=False)
    print(f"[✓] Saved merged dataset to {output_path}")
    print(f"    Total articles: {len(df)}")
    print(f"    Real: {(df['label'] == 1).sum()}  |  Fake: {(df['label'] == 0).sum()}")
    return output_path


if __name__ == "__main__":
    download_and_prepare()
