import os
import csv
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_dataset(csv_path):

    if not os.path.exists(csv_path):

        print("ERROR: Dataset file not found!")
        print(csv_path)

        return None, None

    features = []
    labels = []

    with open(
        csv_path,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        feature_columns = [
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
            "ocr_suspicious_count"
        ]

        for row in reader:

            try:

                values = [
                    float(row[column])
                    for column in feature_columns
                ]

                features.append(values)

                if row["label"] == "genuine":
                    labels.append(0)

                elif row["label"] == "forged":
                    labels.append(1)

            except (ValueError, KeyError):

                print(
                    "WARNING: Skipping invalid row."
                )

    return features, labels


def train_model():

    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    dataset_file = os.path.join(
        project_folder,
        "output",
        "full_features.csv"
    )

    model_folder = os.path.join(
        project_folder,
        "model"
    )

    os.makedirs(
        model_folder,
        exist_ok=True
    )

    model_file = os.path.join(
        model_folder,
        "forgery_detector.pkl"
    )

    print()
    print("==========================================")
    print("       FORGERY DETECTION MODEL")
    print("==========================================")
    print()

    features, labels = load_dataset(
        dataset_file
    )

    if features is None:
        return

    print(
        "Total samples:",
        len(features)
    )

    genuine_count = labels.count(0)
    forged_count = labels.count(1)

    print(
        "Genuine samples:",
        genuine_count
    )

    print(
        "Forged samples:",
        forged_count
    )

    print()

    # Prevent training on an unusably small dataset.
    if len(features) < 20:

        print(
            "ERROR: Dataset is too small for training."
        )

        print(
            "Minimum required for this script: 20 samples."
        )

        print(
            "Current samples:",
            len(features)
        )

        return

    if genuine_count < 2 or forged_count < 2:

        print(
            "ERROR: Both classes need at least 2 samples."
        )

        return

    print("Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )

    print()

    print("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    print()
    print("Evaluating model...")

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print(
        "Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print()
    print("Classification Report:")
    print()

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Genuine",
                "Forged"
            ],
            zero_division=0
        )
    )

    with open(
        model_file,
        "wb"
    ) as file:

        pickle.dump(
            model,
            file
        )

    print(
        "Model saved to:"
    )

    print(
        model_file
    )

    print()
    print("==========================================")


if __name__ == "__main__":

    train_model()