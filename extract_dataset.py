import easyocr
import cv2
import os
import csv

# Project folder
project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Dataset folders
genuine_folder = os.path.join(project_folder, "dataset", "genuine")
forged_folder = os.path.join(project_folder, "dataset", "forged")

# Output folder
output_folder = os.path.join(project_folder, "dataset", "extracted_text")
os.makedirs(output_folder, exist_ok=True)

# Create OCR reader only once
print("Loading EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False)

# CSV file
csv_path = os.path.join(project_folder, "dataset", "ocr_metadata.csv")

rows = []

def process_folder(folder_path, label):

    files = os.listdir(folder_path)

    for filename in files:

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):
            continue

        image_path = os.path.join(folder_path, filename)

        print("\nProcessing:", filename)
        print("Label:", label)

        image = cv2.imread(image_path)

        if image is None:
            print("ERROR: Could not read image")
            continue

        # Resize for faster OCR
        image = cv2.resize(image, (1200, 850))

        results = reader.readtext(
            image,
            detail=1,
            paragraph=False
        )

        extracted_text = []
        confidences = []

        for detection in results:

            text = detection[1]
            confidence = detection[2]

            extracted_text.append(text)
            confidences.append(confidence)

        # Average confidence
        if confidences:
            average_confidence = sum(confidences) / len(confidences)
        else:
            average_confidence = 0

        # Save text file
        text_filename = os.path.splitext(filename)[0] + ".txt"
        text_path = os.path.join(output_folder, text_filename)

        with open(text_path, "w", encoding="utf-8") as f:

            for text in extracted_text:
                f.write(text + "\n")

        # Add information to CSV
        rows.append([
            filename,
            label,
            round(average_confidence, 4),
            " ".join(extracted_text)
        ])

        print("Text saved:", text_filename)
        print("Average confidence:",
              round(average_confidence, 2))


# Process genuine documents
process_folder(genuine_folder, "genuine")

# Process forged documents
process_folder(forged_folder, "forged")


# Save CSV
with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "label",
        "average_confidence",
        "extracted_text"
    ])

    writer.writerows(rows)


print("\n================================")
print("BATCH OCR COMPLETED!")
print("================================")

print("Total images processed:", len(rows))
print("OCR text folder:", output_folder)
print("CSV file:", csv_path)