import os
import csv


def read_csv_file(file_path):

    if not os.path.exists(file_path):
        print("ERROR: File not found!")
        print(file_path)
        return []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        return list(reader)


def combine_features():

    # ==========================================
    # FIND PROJECT FOLDER
    # ==========================================

    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    print("Project folder:")
    print(project_folder)
    print()

    # ==========================================
    # IMAGE FEATURES FILE
    # ==========================================

    image_features_path = os.path.join(
        project_folder,
        "dataset",
        "combined_features.csv"
    )

    # ==========================================
    # OCR FEATURES FILE
    # ==========================================

    ocr_features_path = os.path.join(
        project_folder,
        "output",
        "ocr_features.csv"
    )

    print("Image features file:")
    print(image_features_path)
    print()

    print("OCR features file:")
    print(ocr_features_path)
    print()

    # ==========================================
    # CHECK IMAGE FEATURES FILE
    # ==========================================

    if not os.path.exists(image_features_path):

        print("ERROR: Image features file not found!")
        print(image_features_path)

        return

    # ==========================================
    # CHECK OCR FEATURES FILE
    # ==========================================

    if not os.path.exists(ocr_features_path):

        print("ERROR: OCR features file not found!")
        print(ocr_features_path)

        return

    # ==========================================
    # READ IMAGE FEATURES
    # ==========================================

    print("Reading image features...")

    image_features = read_csv_file(
        image_features_path
    )

    print(
        "Image feature records:",
        len(image_features)
    )

    # ==========================================
    # READ OCR FEATURES
    # ==========================================

    print("Reading OCR features...")

    ocr_features = read_csv_file(
        ocr_features_path
    )

    print(
        "OCR feature records:",
        len(ocr_features)
    )

    # ==========================================
    # CHECK DATA
    # ==========================================

    if not image_features:

        print("ERROR: Image feature file is empty!")

        return

    if not ocr_features:

        print("ERROR: OCR feature file is empty!")

        return

    # ==========================================
    # OCR DATA
    # ==========================================

    ocr_data = ocr_features[0]

    # ==========================================
    # OCR FEATURE NAMES
    # ==========================================

    ocr_feature_names = [

        "ocr_word_count",

        "ocr_average_confidence",

        "ocr_high_confidence_count",

        "ocr_low_confidence_count",

        "ocr_character_count",

        "ocr_number_count",

        "ocr_suspicious_count"
    ]

    # ==========================================
    # CREATE COMBINED DATA
    # ==========================================

    combined_records = []

    for image in image_features:

        record = image.copy()

        filename = image.get(
            "filename",
            ""
        )

        # --------------------------------------
        # Check if OCR belongs to this image
        # --------------------------------------

        if filename.lower() == "doc_sample.png":

            for feature_name in ocr_feature_names:

                record[feature_name] = ocr_data.get(
                    feature_name,
                    "0"
                )

        else:

            for feature_name in ocr_feature_names:

                record[feature_name] = "0"

        combined_records.append(record)

    # ==========================================
    # OUTPUT FOLDER
    # ==========================================

    output_folder = os.path.join(
        project_folder,
        "output"
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    # ==========================================
    # OUTPUT FILE
    # ==========================================

    output_path = os.path.join(
        output_folder,
        "combined_ocr_image_features.csv"
    )

    # ==========================================
    # GET ALL COLUMN NAMES
    # ==========================================

    fieldnames = []

    for record in combined_records:

        for key in record.keys():

            if key not in fieldnames:

                fieldnames.append(key)

    # ==========================================
    # WRITE CSV
    # ==========================================

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for record in combined_records:

            writer.writerow(record)

    # ==========================================
    # SUCCESS MESSAGE
    # ==========================================

    print()
    print("==========================================")
    print("FEATURE COMBINATION COMPLETED!")
    print("==========================================")

    print(
        "Total records:",
        len(combined_records)
    )

    print()

    print("OCR features added:")

    for feature_name in ocr_feature_names:

        print("-", feature_name)

    print()

    print("Output file:")

    print(output_path)

    print()
    print("==========================================")


# ==============================================
# PROGRAM START
# ==============================================

if __name__ == "__main__":

    combine_features()