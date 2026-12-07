import cv2
import os


def preprocess_certificate(input_path, output_path):
    # Read image
    image = cv2.imread(input_path)

    if image is None:
        print("Error: Could not read the image.")
        return

    # Resize
    image = cv2.resize(image, (1200, 850))

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove noise
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Improve contrast
    enhanced = cv2.equalizeHist(denoised)

    # Save processed image
    cv2.imwrite(output_path, enhanced)

    print("Preprocessing completed.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":

    input_image = "dataset/genuine/sample.jpg"
    output_image = "preprocessing/processed_sample.jpg"

    preprocess_certificate(input_image, output_image)