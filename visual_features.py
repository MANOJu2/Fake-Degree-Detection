import cv2
import os
import csv
import numpy as np

project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

genuine_folder = os.path.join(project_folder, "dataset", "genuine")
forged_folder = os.path.join(project_folder, "dataset", "forged")

output_csv = os.path.join(
    project_folder,
    "dataset",
    "visual_features.csv"
)


def extract_features(image_path, label, filename):

    image = cv2.imread(image_path)

    if image is None:
        print("ERROR:", filename)
        return None

    # Resize
    image = cv2.resize(image, (1200, 850))

    # Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Brightness
    brightness = np.mean(gray)

    # Contrast
    contrast = np.std(gray)

    # Sharpness
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Edge detection
    edges = cv2.Canny(gray, 100, 200)

    # Edge density
    edge_density = np.mean(edges > 0)

    # Color information
    blue_mean = np.mean(image[:, :, 0])
    green_mean = np.mean(image[:, :, 1])
    red_mean = np.mean(image[:, :, 2])

    return [
        filename,
        label,
        round(brightness, 2),
        round(contrast, 2),
        round(sharpness, 2),
        round(edge_density, 4),
        round(blue_mean, 2),
        round(green_mean, 2),
        round(red_mean, 2)
    ]


rows = []

# Genuine images
for filename in os.listdir(genuine_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):

        image_path = os.path.join(genuine_folder, filename)

        print("Processing genuine:", filename)

        features = extract_features(
            image_path,
            "genuine",
            filename
        )

        if features:
            rows.append(features)


# Forged images
for filename in os.listdir(forged_folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):

        image_path = os.path.join(forged_folder, filename)

        print("Processing forged:", filename)

        features = extract_features(
            image_path,
            "forged",
            filename
        )

        if features:
            rows.append(features)


# Save CSV
with open(
    output_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "label",
        "brightness",
        "contrast",
        "sharpness",
        "edge_density",
        "blue_mean",
        "green_mean",
        "red_mean"
    ])

    writer.writerows(rows)


print("\n================================")
print("VISUAL FEATURE EXTRACTION DONE")
print("================================")

print("Images processed:", len(rows))
print("Saved:", output_csv)