import os
import shutil

source_file = r"C:\Users\HP\OneDrive\Desktop\Fake_Degree_Detection\doc_sample.png"
destination_folder = r"C:\Users\HP\OneDrive\Desktop\Fake_Degree_Detection\images"

os.makedirs(destination_folder, exist_ok=True)

if not os.path.isfile(source_file):
    print("ERROR: doc_sample.png was not found.")
    exit()

destination_file = os.path.join(destination_folder, "doc_sample.png")

shutil.copy2(source_file, destination_file)

print("DONE!")
print("Copied to:", destination_file)