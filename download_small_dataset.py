import csv
import os
import shutil

from huggingface_hub import list_repo_files, hf_hub_download


REPO_ID = "vankey/RealText-V2"
REPO_TYPE = "dataset"

PROJECT_FOLDER = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

METADATA_FILE = os.path.join(
    PROJECT_FOLDER,
    "dataset",
    "metadata.csv"
)

FORGED_FOLDER = os.path.join(
    PROJECT_FOLDER,
    "dataset",
    "forged"
)

GENUINE_FOLDER = os.path.join(
    PROJECT_FOLDER,
    "dataset",
    "genuine"
)


os.makedirs(FORGED_FOLDER, exist_ok=True)
os.makedirs(GENUINE_FOLDER, exist_ok=True)


print("Reading metadata.csv...")

records = []

with open(
    METADATA_FILE,
    "r",
    encoding="utf-8",
    newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        if row["type"] in ["black", "white"]:
            records.append(row)


black_records = [
    row for row in records
    if row["type"] == "black"
][:10]

white_records = [
    row for row in records
    if row["type"] == "white"
][:10]


print("Selected forged images:", len(black_records))
print("Selected genuine images:", len(white_records))


print("\nGetting training image list from Hugging Face...")

repo_files = list_repo_files(
    REPO_ID,
    repo_type=REPO_TYPE
)


training_images = [
    path for path in repo_files
    if path.startswith("train/image/")
]


print("Training images found:", len(training_images))


# Create filename -> repository path mapping
image_map = {}

for path in training_images:
    filename = os.path.basename(path)
    image_map[filename] = path


def download_record(record, destination_folder, label):

    filename = record["image_file"]

    if filename not in image_map:

        print("\nERROR: Image not found:")
        print(filename)

        return False


    repo_path = image_map[filename]

    print("\nDownloading:")
    print("Label:", label)
    print("File:", filename)
    print("Repository:", repo_path)


    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        filename=repo_path
    )


    destination_path = os.path.join(
        destination_folder,
        filename
    )


    shutil.copy2(
        downloaded_path,
        destination_path
    )


    print("Saved to:")
    print(destination_path)

    return True


print("\n==============================")
print("DOWNLOADING FORGED IMAGES")
print("==============================")


for record in black_records:

    download_record(
        record,
        FORGED_FOLDER,
        "FORGED"
    )


print("\n==============================")
print("DOWNLOADING GENUINE IMAGES")
print("==============================")


for record in white_records:

    download_record(
        record,
        GENUINE_FOLDER,
        "GENUINE"
    )


print("\n==============================")
print("DOWNLOAD COMPLETED")
print("==============================")


forged_count = len([
    f for f in os.listdir(FORGED_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

genuine_count = len([
    f for f in os.listdir(GENUINE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])


print("Forged images:", forged_count)
print("Genuine images:", genuine_count)
print("Total images:", forged_count + genuine_count)

print("\nDataset folders:")
print(FORGED_FOLDER)
print(GENUINE_FOLDER)