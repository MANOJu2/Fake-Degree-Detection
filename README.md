\# Fake Degree Detection



An AI-based prototype for detecting potentially forged or manipulated degree certificates and documents using image analysis, OCR, and machine learning.



\## Features



\- Certificate image upload

\- OCR using EasyOCR

\- Image feature extraction

\- Text analysis

\- Forgery prediction using Random Forest

\- Confidence score

\- Risk level

\- Extracted OCR text

\- Web interface using Flask



\## Technologies



\- Python

\- Flask

\- OpenCV

\- EasyOCR

\- NumPy

\- Pandas

\- Scikit-learn

\- PyTorch

\- Random Forest



\## Project Structure



```text

Fake\_Degree\_Detection/

│

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

│

├── model/

│   └── forgery\_detector.pkl

│

├── preprocessing/

│   ├── build\_dataset.py

│   ├── ocr.py

│   ├── ocr\_features.py

│   └── predict.py

│

├── templates/

│   └── index.html

│

└── static/

&#x20;   ├── style.css

&#x20;   └── script.js

