import pandas as pd
import os
from huggingface_hub import list_repo_files, hf_hub_download


REPO_ID = "vankey/RealText-V2"

METADATA_FILE = "dataset/metadata.csv"

FORGED_FOLDER = "dataset/forged"
GENUINE_FOLDER = "dataset/genuine"

FORGED_COUNT = 50
GENUINE_COUNT = 50


def main():

    print("Reading metadata...")

    df = pd.read_csv(METADATA_FILE)

    print("Total metadata records:", len(df))

    # Dataset labels:
    # black = forged
    # white = genuine

    forged_df = df[df["type"] == "black"].copy()
    genuine_df = df[df["type"] == "white"].copy()

    print("Forged records available:", len(forged_df))
    print("Genuine records available:", len(genuine_df))

    # Select the requested number
    forged_df = forged_df.head(FORGED_COUNT)
    genuine_df = genuine_df.head(GENUINE_COUNT)

    print("\nSelected:")
    print("Forged:", len(forged_df))
    print("Genuine:", len(genuine_df))

    os.makedirs(FORGED_FOLDER, exist_ok=True)
    os.makedirs(GENUINE_FOLDER, exist_ok=True)

    print("\nFinding training images...")

    repo_files = list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )

    training_images = [
        f for f in repo_files
        if f.startswith("train/image/")
        and f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print("Training images found:", len(training_images))

    # Map image filename -> repository path
    image_map = {}

    for path in training_images:
        filename = os.path.basename(path)
        image_map[filename] = path

    print("\nDownloading forged images...")

    for _, row in forged_df.iterrows():

        filename = row["image_file"]

        if filename not in image_map:
            print("WARNING: Image not found:", filename)
            continue

        destination = os.path.join(
            FORGED_FOLDER,
            filename
        )

        if os.path.exists(destination):
            print("Already exists:", filename)
            continue

        print("Downloading:", filename)

        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=image_map[filename]
        )

        with open(downloaded, "rb") as source:
            with open(destination, "wb") as target:
                target.write(source.read())

    print("\nDownloading genuine images...")

    for _, row in genuine_df.iterrows():

        filename = row["image_file"]

        if filename not in image_map:
            print("WARNING: Image not found:", filename)
            continue

        destination = os.path.join(
            GENUINE_FOLDER,
            filename
        )

        if os.path.exists(destination):
            print("Already exists:", filename)
            continue

        print("Downloading:", filename)

        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=image_map[filename]
        )

        with open(downloaded, "rb") as source:
            with open(destination, "wb") as target:
                target.write(source.read())

    print("\n======================================")
    print("DATASET EXPANSION COMPLETED")
    print("======================================")

    print("Forged folder:", FORGED_FOLDER)
    print("Genuine folder:", GENUINE_FOLDER)


if __name__ == "__main__":
    main()