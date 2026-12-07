import os
import cv2
import csv
import re
import easyocr


# ============================================================
# IMAGE FEATURE EXTRACTION
# ============================================================

def extract_image_features(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean())

    contrast = float(gray.std())

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_density = float(
        edges.mean() / 255
    )

    blue_mean = float(
        image[:, :, 0].mean()
    )

    green_mean = float(
        image[:, :, 1].mean()
    )

    red_mean = float(
        image[:, :, 2].mean()
    )

    return {
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "sharpness": round(sharpness, 4),
        "edge_density": round(edge_density, 4),
        "blue_mean": round(blue_mean, 4),
        "green_mean": round(green_mean, 4),
        "red_mean": round(red_mean, 4)
    }


# ============================================================
# OCR FEATURE EXTRACTION
# ============================================================

def extract_ocr_features(image, reader):

    results = reader.readtext(
        image,
        detail=1,
        paragraph=False
    )

    texts = []
    confidences = []

    for detection in results:

        if len(detection) < 3:
            continue

        text = str(
            detection[1]
        ).strip()

        confidence = float(
            detection[2]
        )

        if text:

            texts.append(text)
            confidences.append(confidence)

    word_count = len(texts)

    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 0
    )

    high_confidence_count = sum(
        1
        for confidence in confidences
        if confidence >= 0.70
    )

    low_confidence_count = sum(
        1
        for confidence in confidences
        if confidence < 0.30
    )

    combined_text = " ".join(texts)

    character_count = len(
        combined_text
    )

    number_matches = re.findall(
        r"\d+",
        combined_text
    )

    number_count = len(
        number_matches
    )

    suspicious_count = 0

    for text in texts:

        if len(text) <= 1:

            suspicious_count += 1
            continue

        alphanumeric = sum(
            character.isalnum()
            for character in text
        )

        ratio = (
            alphanumeric /
            max(len(text), 1)
        )

        if ratio < 0.50:

            suspicious_count += 1
            continue

        letters = sum(
            character.isalpha()
            for character in text
        )

        digits = sum(
            character.isdigit()
            for character in text
        )

        if letters > 0 and digits > 0:

            suspicious_count += 1

    return {
        "ocr_word_count": word_count,

        "ocr_average_confidence": round(
            average_confidence,
            4
        ),

        "ocr_high_confidence_count":
            high_confidence_count,

        "ocr_low_confidence_count":
            low_confidence_count,

        "ocr_character_count":
            character_count,

        "ocr_number_count":
            number_count,

        "ocr_suspicious_count":
            suspicious_count,

        "extracted_text":
            combined_text
    }


# ============================================================
# PROCESS DATASET
# ============================================================

def build_dataset():

    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    genuine_folder = os.path.join(
        project_folder,
        "dataset",
        "genuine"
    )

    forged_folder = os.path.join(
        project_folder,
        "dataset",
        "forged"
    )

    output_folder = os.path.join(
        project_folder,
        "output"
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    output_file = os.path.join(
        output_folder,
        "full_features.csv"
    )

    print()
    print("==========================================")
    print("FAKE DEGREE DATASET BUILDER")
    print("==========================================")
    print()

    print("Genuine folder:")
    print(genuine_folder)
    print()

    print("Forged folder:")
    print(forged_folder)
    print()

    # --------------------------------------------------------
    # CHECK FOLDERS
    # --------------------------------------------------------

    if not os.path.exists(genuine_folder):

        print("ERROR: Genuine folder not found!")
        return

    if not os.path.exists(forged_folder):

        print("ERROR: Forged folder not found!")
        return

    # --------------------------------------------------------
    # START OCR READER ONCE
    # --------------------------------------------------------

    print("Loading EasyOCR...")
    print()

    reader = easyocr.Reader(
        ['en'],
        gpu=False
    )

    print("OCR reader loaded.")
    print()

    # --------------------------------------------------------
    # DATA STORAGE
    # --------------------------------------------------------

    records = []

    # --------------------------------------------------------
    # PROCESS BOTH CLASSES
    # --------------------------------------------------------

    classes = [
        ("genuine", genuine_folder),
        ("forged", forged_folder)
    ]

    for label, folder in classes:

        print()
        print("------------------------------------------")
        print("Processing:", label)
        print("------------------------------------------")

        files = sorted(
            os.listdir(folder)
        )

        image_files = [
            filename
            for filename in files
            if filename.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff"
                )
            )
        ]

        print(
            "Images found:",
            len(image_files)
        )

        for filename in image_files:

            image_path = os.path.join(
                folder,
                filename
            )

            print()
            print("Processing:", filename)

            image = cv2.imread(
                image_path
            )

            if image is None:

                print(
                    "WARNING: Could not read image!"
                )

                continue

            print(
                "Image size:",
                image.shape
            )

            # ------------------------------------------------
            # IMAGE FEATURES
            # ------------------------------------------------

            image_features = extract_image_features(
                image
            )

            # ------------------------------------------------
            # OCR FEATURES
            # ------------------------------------------------

            print("Running OCR...")

            ocr_features = extract_ocr_features(
                image,
                reader
            )

            # ------------------------------------------------
            # COMBINE FEATURES
            # ------------------------------------------------

            record = {

                "filename":
                    filename,

                "label":
                    label
            }

            record.update(
                image_features
            )

            record.update(
                ocr_features
            )

            records.append(
                record
            )

            print(
                "OCR words:",
                ocr_features[
                    "ocr_word_count"
                ]
            )

            print(
                "OCR confidence:",
                ocr_features[
                    "ocr_average_confidence"
                ]
            )

            print(
                "Label:",
                label
            )

            print(
                "Completed:",
                filename
            )

    # --------------------------------------------------------
    # CHECK RECORDS
    # --------------------------------------------------------

    if not records:

        print()
        print("ERROR: No records created!")
        return

    # --------------------------------------------------------
    # CSV COLUMNS
    # --------------------------------------------------------

    fieldnames = [

        "filename",

        "label",

        "brightness",

        "contrast",

        "sharpness",

        "edge_density",

        "blue_mean",

        "green_mean",

        "red_mean",

        "ocr_word_count",

        "ocr_average_confidence",

        "ocr_high_confidence_count",

        "ocr_low_confidence_count",

        "ocr_character_count",

        "ocr_number_count",

        "ocr_suspicious_count",

        "extracted_text"
    ]

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                record
            )

    # --------------------------------------------------------
    # FINAL STATISTICS
    # --------------------------------------------------------

    genuine_count = sum(
        1
        for record in records
        if record["label"] == "genuine"
    )

    forged_count = sum(
        1
        for record in records
        if record["label"] == "forged"
    )

    print()
    print("==========================================")
    print("DATASET BUILD COMPLETED!")
    print("==========================================")
    print()

    print(
        "Total records:",
        len(records)
    )

    print(
        "Genuine records:",
        genuine_count
    )

    print(
        "Forged records:",
        forged_count
    )

    print()

    print("Dataset saved to:")

    print(output_file)

    print()
    print("==========================================")


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    build_dataset()