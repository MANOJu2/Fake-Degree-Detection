import os
import json
import re
import csv


def extract_ocr_features(json_path):

    # Check file
    if not os.path.exists(json_path):
        print("ERROR: OCR results file not found!")
        print(json_path)
        return

    # Read OCR JSON
    with open(json_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    # Check OCR results
    if not results:
        print("ERROR: No OCR text detected!")
        return

    # Extract text and confidence
    texts = []
    confidences = []

    for item in results:

        text = str(item.get("text", "")).strip()
        confidence = float(item.get("confidence", 0))

        if text:
            texts.append(text)
            confidences.append(confidence)

    # Number of detected words
    word_count = len(texts)

    # Average OCR confidence
    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences else 0
    )

    # High-confidence detections
    high_confidence_count = sum(
        1 for confidence in confidences
        if confidence >= 0.70
    )

    # Low-confidence detections
    low_confidence_count = sum(
        1 for confidence in confidences
        if confidence < 0.30
    )

    # Combine OCR text
    combined_text = " ".join(texts)

    # Total characters
    character_count = len(combined_text)

    # Detect numbers
    number_matches = re.findall(
        r"\d+",
        combined_text
    )

    number_count = len(number_matches)

    # Detect suspicious / garbled OCR tokens
    suspicious_count = 0

    for text in texts:

        # Very short tokens
        if len(text) <= 1:
            suspicious_count += 1
            continue

        # Count alphanumeric characters
        alphanumeric = sum(
            character.isalnum()
            for character in text
        )

        if alphanumeric / max(len(text), 1) < 0.50:
            suspicious_count += 1
            continue

        # Mixed letters and digits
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

    # Create feature dictionary
    features = {
        "filename": "doc_sample.png",
        "ocr_word_count": word_count,
        "ocr_average_confidence": round(
            average_confidence,
            4
        ),
        "ocr_high_confidence_count": high_confidence_count,
        "ocr_low_confidence_count": low_confidence_count,
        "ocr_character_count": character_count,
        "ocr_number_count": number_count,
        "ocr_suspicious_count": suspicious_count,
        "extracted_text": combined_text
    }

    # Display features
    print("\n========== OCR FEATURES ==========\n")

    for key, value in features.items():
        print(f"{key}: {value}")

    print("\n==================================")

    # Find project folder
    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    # Create output folder
    output_folder = os.path.join(
        project_folder,
        "output"
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    # CSV output path
    csv_path = os.path.join(
        output_folder,
        "ocr_features.csv"
    )

    # Write CSV using built-in csv module
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=features.keys()
        )

        writer.writeheader()
        writer.writerow(features)

    print("\nOCR features saved to:")
    print(csv_path)


if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    json_path = os.path.join(
        project_folder,
        "output",
        "ocr_results.json"
    )

    extract_ocr_features(json_path)