import os
import cv2
import joblib
import easyocr
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_FOLDER = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_FOLDER,
    "model",
    "forgery_detector.pkl"
)


# ============================================================
# CHECK MODEL
# ============================================================

print("\n==========================================")
print("       FAKE DEGREE DETECTION SYSTEM")
print("==========================================")

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model file not found!")
    print(MODEL_PATH)
    exit()

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ============================================================
# GET IMAGE PATH
# ============================================================

print("\n------------------------------------------")
print("Enter the certificate image path.")
print("Example:")
print("images/doc_sample.png")
print("------------------------------------------")

IMAGE_PATH = input("\nEnter certificate image path: ").strip().strip('"')


# If user enters a relative path, make it relative to project
if not os.path.isabs(IMAGE_PATH):
    IMAGE_PATH = os.path.join(
        PROJECT_FOLDER,
        IMAGE_PATH
    )


print("\nImage path:")
print(IMAGE_PATH)


# ============================================================
# CHECK IMAGE
# ============================================================

if not os.path.exists(IMAGE_PATH):
    print("\nERROR: Image not found!")
    print("Please check the file path.")
    exit()


image = cv2.imread(IMAGE_PATH)

if image is None:
    print("\nERROR: Could not read the image!")
    exit()


print("\nImage loaded successfully!")
print("Image size:", image.shape)


# ============================================================
# IMAGE FEATURES
# ============================================================

print("\nCalculating image features...")


gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)


# Brightness
brightness = float(
    np.mean(gray)
)


# Contrast
contrast = float(
    np.std(gray)
)


# Sharpness
laplacian = cv2.Laplacian(
    gray,
    cv2.CV_64F
)

sharpness = float(
    laplacian.var()
)


# Edge density
edges = cv2.Canny(
    gray,
    100,
    200
)

edge_density = float(
    np.mean(edges > 0)
)


# Color features
blue_mean = float(
    np.mean(image[:, :, 0])
)

green_mean = float(
    np.mean(image[:, :, 1])
)

red_mean = float(
    np.mean(image[:, :, 2])
)


print("Brightness:", round(brightness, 4))
print("Contrast:", round(contrast, 4))
print("Sharpness:", round(sharpness, 4))
print("Edge density:", round(edge_density, 4))


# ============================================================
# OCR
# ============================================================

print("\nRunning OCR...")
print("Please wait...")

reader = easyocr.Reader(
    ['en'],
    gpu=False
)


results = reader.readtext(
    image,
    detail=1,
    paragraph=False
)


# ============================================================
# OCR FEATURES
# ============================================================

ocr_word_count = len(results)


if ocr_word_count > 0:

    confidences = [
        float(result[2])
        for result in results
    ]

    ocr_average_confidence = float(
        np.mean(confidences)
    )

    ocr_high_confidence_count = sum(
        confidence >= 0.8
        for confidence in confidences
    )

    ocr_low_confidence_count = sum(
        confidence < 0.5
        for confidence in confidences
    )

    extracted_text = " ".join(
        result[1]
        for result in results
    )

else:

    ocr_average_confidence = 0.0

    ocr_high_confidence_count = 0

    ocr_low_confidence_count = 0

    extracted_text = ""


# Character count
ocr_character_count = len(
    extracted_text
)


# Number count
ocr_number_count = sum(
    character.isdigit()
    for character in extracted_text
)


# Suspicious words
suspicious_patterns = [
    "fake",
    "forged",
    "invalid",
    "error",
    "copy",
    "edited"
]


ocr_suspicious_count = sum(
    extracted_text.lower().count(pattern)
    for pattern in suspicious_patterns
)


print("\nOCR completed!")

print("OCR words:",
      ocr_word_count)

print(
    "OCR confidence:",
    round(ocr_average_confidence, 4)
)


# ============================================================
# CREATE FEATURE VECTOR
# ============================================================

features = np.array([[
    brightness,
    contrast,
    sharpness,
    edge_density,
    blue_mean,
    green_mean,
    red_mean,
    ocr_word_count,
    ocr_average_confidence,
    ocr_high_confidence_count,
    ocr_low_confidence_count,
    ocr_character_count,
    ocr_number_count,
    ocr_suspicious_count
]])


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning forgery detection...")

prediction = model.predict(
    features
)[0]


# ============================================================
# MODEL CONFIDENCE
# ============================================================

try:

    probabilities = model.predict_proba(
        features
    )[0]

    confidence = float(
        max(probabilities)
    )

except Exception:

    confidence = 0.0


confidence_percentage = confidence * 100


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n")
print("==========================================")
print("       DOCUMENT AUTHENTICITY RESULT")
print("==========================================")


if prediction == "forged":

    print("\nRESULT: FORGED")

    print(
        "Model confidence:",
        round(confidence_percentage, 2),
        "%"
    )

else:

    print("\nRESULT: GENUINE")

    print(
        "Model confidence:",
        round(confidence_percentage, 2),
        "%"
    )


# ============================================================
# RISK LEVEL
# ============================================================

if prediction == "forged":

    if confidence_percentage >= 80:
        risk_level = "HIGH"

    elif confidence_percentage >= 60:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

else:

    if confidence_percentage >= 80:
        risk_level = "LOW"

    elif confidence_percentage >= 60:
        risk_level = "MEDIUM"

    else:
        risk_level = "HIGH"


print(
    "Risk level:",
    risk_level
)


# ============================================================
# OCR INFORMATION
# ============================================================

print("\n------------------------------------------")
print("OCR INFORMATION")
print("------------------------------------------")

print(
    "Words detected:",
    ocr_word_count
)

print(
    "Average OCR confidence:",
    round(
        ocr_average_confidence * 100,
        2
    ),
    "%"
)

print(
    "High-confidence words:",
    ocr_high_confidence_count
)

print(
    "Low-confidence words:",
    ocr_low_confidence_count
)

print(
    "Characters detected:",
    ocr_character_count
)

print(
    "Numbers detected:",
    ocr_number_count
)

print(
    "Suspicious keywords:",
    ocr_suspicious_count
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n==========================================")

if prediction == "forged":

    print(
        "WARNING: The document shows signs",
        "consistent with a forged document."
    )

else:

    print(
        "The document is classified as",
        "genuine by the trained model."
    )

print("==========================================")

print(
    "\nNOTE: This is an AI-based prediction,",
    "not legal proof of authenticity."
)

print()