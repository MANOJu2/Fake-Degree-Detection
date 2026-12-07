import os
import cv2
import joblib
import easyocr
import numpy as np
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Fake Degree Detection",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #666;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 20px;
        border: 2px solid #ddd;
    }

    .genuine {
        background-color: #eaf7ea;
        border-color: #45a049;
    }

    .forged {
        background-color: #fdeaea;
        border-color: #d32f2f;
    }

    .medium {
        background-color: #fff8e1;
        border-color: #f9a825;
    }

    .high {
        background-color: #fdeaea;
        border-color: #d32f2f;
    }

    .low {
        background-color: #eaf7ea;
        border-color: #45a049;
    }

    .metric-card {
        padding: 15px;
        border-radius: 12px;
        background-color: #f5f5f5;
        text-align: center;
        margin-bottom: 10px;
    }

    .footer {
        text-align: center;
        color: #777;
        margin-top: 40px;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">📜 Fake Degree Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered document forgery detection system'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = os.path.join(
    "model",
    "forgery_detector.pkl"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ============================================================
# LOAD EASY OCR
#
# IMPORTANT:
# EasyOCR is NOT loaded when Streamlit starts.
# It is loaded only when the user clicks Analyze.
#
# This prevents Streamlit Cloud health-check problems.
# ============================================================

@st.cache_resource
def load_ocr():

    reader = easyocr.Reader(
        ["en"],
        gpu=False
    )

    return reader


# ============================================================
# IMAGE FEATURE EXTRACTION
# ============================================================

def extract_image_features(image):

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


# ============================================================
# OCR FEATURE EXTRACTION
# ============================================================

def extract_ocr_features(
    reader,
    image
):

    results = reader.readtext(
        image
    )

    words = []

    confidences = []

    extracted_text = []

    high_confidence_count = 0

    low_confidence_count = 0

    number_count = 0

    suspicious_count = 0

    suspicious_keywords = [
        "fake",
        "forged",
        "fraud",
        "invalid",
        "duplicate",
        "edited",
        "altered"
    ]

    for result in results:

        if len(result) < 3:
            continue

        text = str(
            result[1]
        ).strip()

        confidence = float(
            result[2]
        )

        if not text:
            continue

        words.append(text)

        confidences.append(
            confidence
        )

        extracted_text.append(
            text
        )

        if confidence >= 0.7:

            high_confidence_count += 1

        else:

            low_confidence_count += 1

        if any(
            char.isdigit()
            for char in text
        ):

            number_count += sum(
                char.isdigit()
                for char in text
            )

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

    character_count = sum(
        len(word)
        for word in words
    )

    full_text = " ".join(
        extracted_text
    )

    return {
        "ocr_word_count": len(words),

        "ocr_average_confidence":
            average_confidence,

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
            full_text
    }


# ============================================================
# COMBINE FEATURES
# ============================================================

def create_feature_vector(
    image_features,
    ocr_features
):

    features = [

        image_features[
            "brightness"
        ],

        image_features[
            "contrast"
        ],

        image_features[
            "sharpness"
        ],

        image_features[
            "edge_density"
        ],

        image_features[
            "blue_mean"
        ],

        image_features[
            "green_mean"
        ],

        image_features[
            "red_mean"
        ],

        ocr_features[
            "ocr_word_count"
        ],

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


# ============================================================
# PREDICTION LABEL HANDLING
# ============================================================

def convert_prediction_to_label(
    prediction,
    model
):

    # --------------------------------------------------------
    # String prediction
    # --------------------------------------------------------

    if isinstance(
        prediction,
        str
    ):

        lower_prediction = (
            prediction.lower()
        )

        if "forged" in lower_prediction:
            return "Forged"

        if "fake" in lower_prediction:
            return "Forged"

        if "genuine" in lower_prediction:
            return "Genuine"

        if "authentic" in lower_prediction:
            return "Genuine"

        return prediction


    # --------------------------------------------------------
    # Numeric prediction
    # --------------------------------------------------------

    try:

        numeric_prediction = int(
            prediction
        )

    except Exception:

        return "Unknown"


    # Try to use model.classes_
    # whenever available.

    if hasattr(
        model,
        "classes_"
    ):

        classes = model.classes_

        try:

            index = list(
                classes
            ).index(
                prediction
            )

            actual_class = classes[index]

            class_string = str(
                actual_class
            ).lower()

            if (
                "forged"
                in class_string
                or
                "fake"
                in class_string
            ):

                return "Forged"

            if (
                "genuine"
                in class_string
                or
                "authentic"
                in class_string
            ):

                return "Genuine"

        except Exception:

            pass


    # --------------------------------------------------------
    # Fallback for our trained model:
    #
    # 0 = Genuine
    # 1 = Forged
    # --------------------------------------------------------

    if numeric_prediction == 1:

        return "Forged"

    return "Genuine"


# ============================================================
# RISK LEVEL
# ============================================================

def calculate_risk(
    label,
    confidence
):

    if label == "Forged":

        if confidence >= 75:
            return "HIGH"

        elif confidence >= 55:
            return "MEDIUM"

        else:
            return "LOW"

    else:

        if confidence >= 75:
            return "LOW"

        elif confidence >= 55:
            return "MEDIUM"

        else:
            return "HIGH"


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = load_model()

except Exception as error:

    st.error(
        "Unable to load the trained model."
    )

    st.code(
        str(error)
    )

    st.stop()


# ============================================================
# UPLOAD SECTION
# ============================================================

st.markdown(
    "### 📤 Upload Certificate"
)

uploaded_file = st.file_uploader(
    "Choose a certificate image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp"
    ]
)


# ============================================================
# PROCESS UPLOADED IMAGE
# ============================================================

if uploaded_file is not None:

    image_bytes = (
        uploaded_file.getvalue()
    )

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error(
            "Unable to read this image."
        )

        st.stop()


    # --------------------------------------------------------
    # Display image
    # --------------------------------------------------------

    st.markdown(
        "### 📄 Uploaded Certificate"
    )

    st.image(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        ),
        width="stretch"
    )


    st.write("")


    # --------------------------------------------------------
    # Analyze button
    # --------------------------------------------------------

    analyze_button = st.button(
        "🔍 Analyze Certificate",
        type="primary",
        width="stretch"
    )


    # ========================================================
    # ANALYSIS
    # ========================================================

    if analyze_button:

        # ----------------------------------------------------
        # STEP 1: Image processing
        # ----------------------------------------------------

        with st.spinner(
            "Processing certificate image..."
        ):

            image_features = (
                extract_image_features(
                    image
                )
            )


        # ----------------------------------------------------
        # STEP 2: Load EasyOCR
        #
        # This is where the EasyOCR model downloads
        # the first time.
        # ----------------------------------------------------

        with st.spinner(
            "Loading OCR engine for the first time..."
        ):

            try:

                reader = load_ocr()

            except Exception as error:

                st.error(
                    "EasyOCR could not be loaded."
                )

                st.code(
                    str(error)
                )

                st.stop()


        # ----------------------------------------------------
        # STEP 3: OCR
        # ----------------------------------------------------

        with st.spinner(
            "Reading certificate text..."
        ):

            try:

                ocr_features = (
                    extract_ocr_features(
                        reader,
                        image
                    )
                )

            except Exception as error:

                st.error(
                    "OCR processing failed."
                )

                st.code(
                    str(error)
                )

                st.stop()


        # ----------------------------------------------------
        # STEP 4: Create feature vector
        # ----------------------------------------------------

        feature_vector = (
            create_feature_vector(
                image_features,
                ocr_features
            )
        )


        # ----------------------------------------------------
        # STEP 5: Model prediction
        # ----------------------------------------------------

        with st.spinner(
            "Detecting possible forgery..."
        ):

            try:

                prediction = model.predict(
                    feature_vector
                )[0]

                label = (
                    convert_prediction_to_label(
                        prediction,
                        model
                    )
                )


                # --------------------------------------------
                # Confidence
                # --------------------------------------------

                if hasattr(
                    model,
                    "predict_proba"
                ):

                    probabilities = (
                        model.predict_proba(
                            feature_vector
                        )[0]
                    )

                    confidence = (
                        float(
                            np.max(
                                probabilities
                            )
                        )
                        * 100
                    )

                else:

                    confidence = 50.0


                risk = calculate_risk(
                    label,
                    confidence
                )


            except Exception as error:

                st.error(
                    "Prediction failed."
                )

                st.code(
                    str(error)
                )

                st.stop()


        # ====================================================
        # RESULT
        # ====================================================

        st.markdown(
            "## 🔎 Detection Result"
        )


        if label == "Forged":

            result_class = "forged"

            result_icon = "🚨"

        else:

            result_class = "genuine"

            result_icon = "✅"


        st.markdown(
            f"""
            <div class="result-box {result_class}">

                <h1>
                    {result_icon} {label.upper()}
                </h1>

                <h3>
                    Model Confidence:
                    {confidence:.1f}%
                </h3>

                <p>
                    Risk Level:
                    <strong>{risk}</strong>
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # METRICS
        # ====================================================

        st.markdown(
            "### 📊 Analysis Metrics"
        )


        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(
                "OCR Words",
                ocr_features[
                    "ocr_word_count"
                ]
            )


        with col2:

            st.metric(
                "OCR Confidence",
                f"{ocr_features['ocr_average_confidence'] * 100:.2f}%"
            )


        with col3:

            st.metric(
                "Characters",
                ocr_features[
                    "ocr_character_count"
                ]
            )


        with col4:

            st.metric(
                "Numbers",
                ocr_features[
                    "ocr_number_count"
                ]
            )


        # ====================================================
        # IMAGE FEATURES
        # ====================================================

        st.markdown(
            "### 🖼️ Image Features"
        )


        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(
                "Brightness",
                f"{image_features['brightness']:.2f}"
            )


        with col2:

            st.metric(
                "Contrast",
                f"{image_features['contrast']:.2f}"
            )


        with col3:

            st.metric(
                "Sharpness",
                f"{image_features['sharpness']:.2f}"
            )


        with col4:

            st.metric(
                "Edge Density",
                f"{image_features['edge_density']:.4f}"
            )


        # ====================================================
        # OCR QUALITY
        # ====================================================

        st.markdown(
            "### 🔤 OCR Quality"
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "High Confidence Words",
                ocr_features[
                    "ocr_high_confidence_count"
                ]
            )


        with col2:

            st.metric(
                "Low Confidence Words",
                ocr_features[
                    "ocr_low_confidence_count"
                ]
            )


        with col3:

            st.metric(
                "Suspicious Keywords",
                ocr_features[
                    "ocr_suspicious_count"
                ]
            )


        # ====================================================
        # EXTRACTED TEXT
        # ====================================================

        st.markdown(
            "### 📝 Extracted Certificate Text"
        )


        extracted_text = (
            ocr_features[
                "extracted_text"
            ]
        )


        if extracted_text:

            st.text_area(
                "OCR Output",
                extracted_text,
                height=250
            )

        else:

            st.warning(
                "No readable text was detected."
            )


        # ====================================================
        # MODEL INFORMATION
        # ====================================================

        st.markdown(
            "### 🤖 Model Information"
        )

        st.info(
            "This result is generated by a machine-learning "
            "prototype using visual document features and OCR "
            "features. The prediction should not be treated as "
            "legal proof of certificate authenticity."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">

    Fake Degree Detection • AI Document Analysis Prototype

    <br><br>

    ⚠️ AI predictions are indicative only and should be
    verified through the issuing institution.

    </div>
    """,
    unsafe_allow_html=True
)
