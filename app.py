import os
import cv2
import joblib
import easyocr
import numpy as np

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "forgery_detector.pkl"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("FAKE DEGREE DETECTION SYSTEM")
print("=" * 60)

print("\nLoading trained model...")

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")

    if hasattr(model, "classes_"):
        print("Model classes:", model.classes_)

except Exception as e:
    print("ERROR loading model:")
    print(e)
    model = None


# ============================================================
# LOAD OCR
# ============================================================

print("\nLoading OCR engine...")

try:
    reader = easyocr.Reader(
        ["en"],
        gpu=False
    )

    print("OCR engine loaded successfully!")

except Exception as e:
    print("ERROR loading OCR:")
    print(e)
    reader = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def allowed_file(filename):
    """
    Check whether uploaded file has an allowed extension.
    """

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def extract_image_features(image):
    """
    Extract the same visual features used during model training.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    brightness = float(
        np.mean(gray)
    )

    contrast = float(
        np.std(gray)
    )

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
        np.mean(edges > 0)
    )

    blue_mean = float(
        np.mean(image[:, :, 0])
    )

    green_mean = float(
        np.mean(image[:, :, 1])
    )

    red_mean = float(
        np.mean(image[:, :, 2])
    )

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "edge_density": edge_density,
        "blue_mean": blue_mean,
        "green_mean": green_mean,
        "red_mean": red_mean
    }


def extract_ocr_features(image):
    """
    Run OCR and calculate OCR-related features.
    """

    if reader is None:

        return {
            "ocr_word_count": 0,
            "ocr_average_confidence": 0,
            "ocr_high_confidence_count": 0,
            "ocr_low_confidence_count": 0,
            "ocr_character_count": 0,
            "ocr_number_count": 0,
            "ocr_suspicious_count": 0,
            "extracted_text": ""
        }

    print("\nRunning OCR...")

    try:

        results = reader.readtext(
            image,
            detail=1
        )

    except Exception as e:

        print("OCR error:")
        print(e)

        return {
            "ocr_word_count": 0,
            "ocr_average_confidence": 0,
            "ocr_high_confidence_count": 0,
            "ocr_low_confidence_count": 0,
            "ocr_character_count": 0,
            "ocr_number_count": 0,
            "ocr_suspicious_count": 0,
            "extracted_text": ""
        }

    words = []
    confidences = []

    high_confidence = 0
    low_confidence = 0

    character_count = 0
    number_count = 0

    suspicious_keywords = [
        "fake",
        "forged",
        "duplicate",
        "edited",
        "invalid",
        "fraud",
        "tampered",
        "sample"
    ]

    suspicious_count = 0

    for detection in results:

        if len(detection) < 3:
            continue

        text = str(
            detection[1]
        ).strip()

        confidence = float(
            detection[2]
        )

        if not text:
            continue

        words.append(text)
        confidences.append(confidence)

        character_count += len(text)

        number_count += sum(
            char.isdigit()
            for char in text
        )

        if confidence >= 0.70:
            high_confidence += 1

        if confidence < 0.50:
            low_confidence += 1

        lower_text = text.lower()

        for keyword in suspicious_keywords:

            if keyword in lower_text:

                suspicious_count += 1
                break

    if confidences:

        average_confidence = float(
            np.mean(confidences)
        )

    else:

        average_confidence = 0.0

    extracted_text = " ".join(words)

    print(
        "Words detected:",
        len(words)
    )

    print(
        "Average OCR confidence:",
        round(
            average_confidence * 100,
            2
        ),
        "%"
    )

    return {
        "ocr_word_count": len(words),

        "ocr_average_confidence":
            average_confidence,

        "ocr_high_confidence_count":
            high_confidence,

        "ocr_low_confidence_count":
            low_confidence,

        "ocr_character_count":
            character_count,

        "ocr_number_count":
            number_count,

        "ocr_suspicious_count":
            suspicious_count,

        "extracted_text":
            extracted_text
    }


def create_feature_vector(
    visual_features,
    ocr_features
):
    """
    Create the exact feature order expected by
    the trained Random Forest model.
    """

    features = [

        visual_features["brightness"],

        visual_features["contrast"],

        visual_features["sharpness"],

        visual_features["edge_density"],

        visual_features["blue_mean"],

        visual_features["green_mean"],

        visual_features["red_mean"],

        ocr_features["ocr_word_count"],

        ocr_features[
            "ocr_average_confidence"
        ],

        ocr_features[
            "ocr_high_confidence_count"
        ],

        ocr_features[
            "ocr_low_confidence_count"
        ],

        ocr_features[
            "ocr_character_count"
        ],

        ocr_features[
            "ocr_number_count"
        ],

        ocr_features[
            "ocr_suspicious_count"
        ]
    ]

    return np.array(
        [features],
        dtype=float
    )


def interpret_prediction(prediction):
    """
    Convert model output to Genuine/Forged.

    The training script used:
        Genuine = 0
        Forged = 1
    """

    if isinstance(
        prediction,
        (int, np.integer)
    ):

        if int(prediction) == 1:
            return "Forged"

        return "Genuine"

    prediction_text = str(
        prediction
    ).strip().lower()

    if prediction_text in [
        "1",
        "forged",
        "fake",
        "fraud"
    ]:

        return "Forged"

    return "Genuine"


def get_model_confidence(features):
    """
    Get probability from Random Forest when available.
    """

    if model is None:
        return 0.0

    try:

        probabilities = model.predict_proba(
            features
        )[0]

        classes = list(
            model.classes_
        )

        prediction = model.predict(
            features
        )[0]

        label = interpret_prediction(
            prediction
        )

        target_index = None

        for i, cls in enumerate(classes):

            if interpret_prediction(cls) == label:

                target_index = i
                break

        if target_index is not None:

            return float(
                probabilities[target_index]
            )

        return float(
            np.max(probabilities)
        )

    except Exception as e:

        print(
            "Could not calculate probability:",
            e
        )

        return 0.0


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # ----------------------------------------------------
        # Check model
        # ----------------------------------------------------

        if model is None:

            return jsonify({
                "success": False,
                "error":
                    "Trained model could not be loaded."
            }), 500


        # ----------------------------------------------------
        # Check uploaded file
        # ----------------------------------------------------

        if "file" not in request.files:

            return jsonify({
                "success": False,
                "error":
                    "No file uploaded."
            }), 400

        file = request.files["file"]

        if file.filename == "":

            return jsonify({
                "success": False,
                "error":
                    "Please select a certificate image."
            }), 400


        # ----------------------------------------------------
        # Validate extension
        # ----------------------------------------------------

        if not allowed_file(
            file.filename
        ):

            return jsonify({
                "success": False,
                "error":
                    "Only PNG, JPG, JPEG and WEBP files are allowed."
            }), 400


        # ----------------------------------------------------
        # Save uploaded image
        # ----------------------------------------------------

        filename = secure_filename(
            file.filename
        )

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        print("\n" + "=" * 60)
        print("NEW DOCUMENT")
        print("=" * 60)

        print(
            "File:",
            filename
        )


        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image = cv2.imread(
            filepath
        )

        if image is None:

            return jsonify({
                "success": False,
                "error":
                    "Could not read the uploaded image."
            }), 400


        print(
            "Image shape:",
            image.shape
        )


        # ----------------------------------------------------
        # Visual features
        # ----------------------------------------------------

        print(
            "\nExtracting visual features..."
        )

        visual_features = (
            extract_image_features(
                image
            )
        )


        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        ocr_features = (
            extract_ocr_features(
                image
            )
        )


        # ----------------------------------------------------
        # Combine features
        # ----------------------------------------------------

        feature_vector = (
            create_feature_vector(
                visual_features,
                ocr_features
            )
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        print(
            "\nRunning forgery detection..."
        )

        prediction = model.predict(
            feature_vector
        )[0]

        result = interpret_prediction(
            prediction
        )


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = (
            get_model_confidence(
                feature_vector
            )
        )

        confidence_percentage = round(
            confidence * 100,
            1
        )


        # ----------------------------------------------------
        # Risk level
        # ----------------------------------------------------

        if result == "Forged":

            if confidence_percentage >= 75:
                risk_level = "HIGH"

            elif confidence_percentage >= 55:
                risk_level = "MEDIUM"

            else:
                risk_level = "LOW"

        else:

            if confidence_percentage >= 75:
                risk_level = "LOW"

            elif confidence_percentage >= 55:
                risk_level = "MEDIUM"

            else:
                risk_level = "HIGH"


        # ----------------------------------------------------
        # Result information
        # ----------------------------------------------------

        response = {

            "success": True,

            "result": result,

            "confidence":
                confidence_percentage,

            "risk_level":
                risk_level,

            "filename":
                filename,

            "words_detected":
                ocr_features[
                    "ocr_word_count"
                ],

            "ocr_confidence":
                round(
                    ocr_features[
                        "ocr_average_confidence"
                    ] * 100,
                    2
                ),

            "high_confidence_words":
                ocr_features[
                    "ocr_high_confidence_count"
                ],

            "low_confidence_words":
                ocr_features[
                    "ocr_low_confidence_count"
                ],

            "characters_detected":
                ocr_features[
                    "ocr_character_count"
                ],

            "numbers_detected":
                ocr_features[
                    "ocr_number_count"
                ],

            "suspicious_keywords":
                ocr_features[
                    "ocr_suspicious_count"
                ],

            "visual_features":
                visual_features,

            "extracted_text":
                ocr_features[
                    "extracted_text"
                ],

            "note":
                "This is an AI-based prediction, "
                "not legal proof of authenticity."
        }


        # ----------------------------------------------------
        # Print result
        # ----------------------------------------------------

        print("\n" + "=" * 60)

        print(
            "RESULT:",
            result.upper()
        )

        print(
            "Model confidence:",
            confidence_percentage,
            "%"
        )

        print(
            "Risk level:",
            risk_level
        )

        print("=" * 60)


        return jsonify(
            response
        )


    except Exception as e:

        print(
            "\nAPPLICATION ERROR:"
        )

        print(
            repr(e)
        )

        return jsonify({
            "success": False,
            "error":
                "An error occurred while processing the document.",
            "details":
                str(e)
        }), 500


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "model_loaded":
            model is not None,
        "ocr_loaded":
            reader is not None
    })


# ============================================================
# IMPORTANT
# ============================================================

# DO NOT use app.run() here when deploying with Gunicorn.
#
# Gunicorn will start the Flask application using:
#
# gunicorn app:app
#
# Therefore there is intentionally NO:
#
# app.run(...)
#
# at the bottom of this file.


if __name__ == "__main__":

    # This is only for LOCAL testing.
    # It will NOT be used by Gunicorn on Render.

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )