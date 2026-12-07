
import easyocr
import cv2
import os
import json


def extract_text(image_path):

    print("Image path:", image_path)

    if not os.path.exists(image_path):
        print("ERROR: Image not found!")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("ERROR: Could not read image!")
        return

    print("Image loaded successfully!")
    print("Original size:", image.shape)

    # Resize image
    image = cv2.resize(
        image,
        (1600, 800),
        interpolation=cv2.INTER_CUBIC
    )

    print("Resized size:", image.shape)
    print("Starting OCR...")

    # Create OCR reader
    reader = easyocr.Reader(
        ['en'],
        gpu=False
    )

    # Run OCR
    results = reader.readtext(
        image,
        detail=1,
        paragraph=False
    )

    print("\n========== EXTRACTED TEXT ==========\n")

    extracted_data = []

    for detection in results:

        text = detection[1]
        confidence = float(detection[2])

        print("Text:", text)
        print("Confidence:", round(confidence, 2))
        print("-----------------------------------")

        extracted_data.append({
            "text": text,
            "confidence": confidence
        })

    # Project folder
    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    # Create output folder
    output_folder = os.path.join(
        project_folder,
        "output"
    )

    os.makedirs(output_folder, exist_ok=True)

    # Save OCR results
    output_file = os.path.join(
        output_folder,
        "ocr_results.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            extracted_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n====================================")
    print("OCR completed successfully!")
    print("Total detections:", len(extracted_data))
    print("OCR results saved to:")
    print(output_file)


if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    image_path = os.path.join(
        project_folder,
        "images",
        "doc_sample.png"
    )

    extract_text(image_path)

