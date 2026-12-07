import os


def count_images(folder):

    if not os.path.exists(folder):
        return 0

    image_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff"
    )

    count = 0

    for filename in os.listdir(folder):

        if filename.lower().endswith(image_extensions):
            count += 1

    return count


def main():

    project_folder = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    genuine_folder = os.path.join(
        project_folder,
        "dataset",
        "genuine"
    )

    forged_folder = os.path.join(
        project_folder,
        "dataset",
        "forged"
    )

    genuine_count = count_images(
        genuine_folder
    )

    forged_count = count_images(
        forged_folder
    )

    total = (
        genuine_count +
        forged_count
    )

    print()
    print("======================================")
    print("       DATASET SUMMARY")
    print("======================================")
    print()

    print(
        "Genuine images:",
        genuine_count
    )

    print(
        "Forged images:",
        forged_count
    )

    print(
        "Total images:",
        total
    )

    print()

    if total < 10:

        print(
            "STATUS: Dataset is too small for ML training."
        )

        print(
            "Add more labeled images before training."
        )

    elif genuine_count == 0 or forged_count == 0:

        print(
            "STATUS: One class is missing."
        )

    else:

        print(
            "STATUS: Dataset is ready for further preparation."
        )

    print()
    print("======================================")


if __name__ == "__main__":

    main()