const fileInput =
    document.getElementById(
        "certificateInput"
    );

const uploadArea =
    document.getElementById(
        "uploadArea"
    );

const previewContainer =
    document.getElementById(
        "previewContainer"
    );

const previewImage =
    document.getElementById(
        "previewImage"
    );

const fileName =
    document.getElementById(
        "fileName"
    );

const analyzeButton =
    document.getElementById(
        "analyzeButton"
    );

const loading =
    document.getElementById(
        "loading"
    );

const resultSection =
    document.getElementById(
        "resultSection"
    );

const ocrSection =
    document.getElementById(
        "ocrSection"
    );



let selectedFile = null;



// ======================================
// FILE SELECTION
// ======================================

fileInput.addEventListener(
    "change",
    function () {

        if (this.files.length === 0) {
            return;
        }

        handleFile(
            this.files[0]
        );

    }
);



// ======================================
// DRAG AND DROP
// ======================================

uploadArea.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        uploadArea.classList.add(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "dragleave",
    function () {

        uploadArea.classList.remove(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        uploadArea.classList.remove(
            "dragover"
        );

        if (
            event.dataTransfer.files.length
            === 0
        ) {
            return;
        }

        handleFile(
            event.dataTransfer.files[0]
        );

    }
);



// ======================================
// HANDLE FILE
// ======================================

function handleFile(file) {

    const allowedTypes = [
        "image/jpeg",
        "image/png"
    ];


    if (
        !allowedTypes.includes(
            file.type
        )
    ) {

        alert(
            "Please upload a JPG, JPEG or PNG image."
        );

        return;

    }


    selectedFile = file;


    fileName.textContent =
        file.name;


    const reader =
        new FileReader();


    reader.onload = function (event) {

        previewImage.src =
            event.target.result;

        previewContainer.classList.remove(
            "hidden"
        );

    };


    reader.readAsDataURL(file);


    analyzeButton.disabled = false;


    resultSection.classList.add(
        "hidden"
    );

    ocrSection.classList.add(
        "hidden"
    );

}



// ======================================
// ANALYZE
// ======================================

analyzeButton.addEventListener(
    "click",
    async function () {

        if (!selectedFile) {

            alert(
                "Please select a certificate first."
            );

            return;

        }


        analyzeButton.disabled = true;

        loading.classList.remove(
            "hidden"
        );

        resultSection.classList.add(
            "hidden"
        );

        ocrSection.classList.add(
            "hidden"
        );


        const formData =
            new FormData();


        formData.append(
            "certificate",
            selectedFile
        );


        try {

            const response =
                await fetch(
                    "/analyze",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            const data =
                await response.json();


            if (!data.success) {

                alert(
                    data.message
                    || "Analysis failed."
                );

                return;

            }


            displayResult(
                data
            );


        } catch (error) {

            console.error(
                error
            );

            alert(
                "Could not connect to the AI server."
            );

        } finally {

            loading.classList.add(
                "hidden"
            );

            analyzeButton.disabled = false;

        }

    }
);



// ======================================
// DISPLAY RESULT
// ======================================

function displayResult(data) {

    const resultText =
        document.getElementById(
            "resultText"
        );

    const resultIcon =
        document.getElementById(
            "resultIcon"
        );

    const confidence =
        document.getElementById(
            "confidence"
        );

    const confidenceBar =
        document.getElementById(
            "confidenceBar"
        );

    const risk =
        document.getElementById(
            "risk"
        );


    resultText.textContent =
        data.result;


    confidence.textContent =
        data.confidence + "%";


    confidenceBar.style.width =
        data.confidence + "%";


    risk.textContent =
        data.risk;


    if (
        data.result === "FORGED"
    ) {

        resultIcon.textContent = "⚠";

        resultIcon.style.background =
            "#fee2e2";

        resultText.style.color =
            "#dc2626";

    } else {

        resultIcon.textContent = "✓";

        resultIcon.style.background =
            "#dcfce7";

        resultText.style.color =
            "#16a34a";

    }


    resultSection.classList.remove(
        "hidden"
    );


    displayOCR(
        data.ocr
    );


    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });

}



// ======================================
// DISPLAY OCR
// ======================================

function displayOCR(ocr) {

    document.getElementById(
        "words"
    ).textContent =
        ocr.words;


    document.getElementById(
        "ocrConfidence"
    ).textContent =
        ocr.confidence + "%";


    document.getElementById(
        "numbers"
    ).textContent =
        ocr.numbers;


    document.getElementById(
        "characters"
    ).textContent =
        ocr.characters;


    document.getElementById(
        "highConfidence"
    ).textContent =
        ocr.high_confidence;


    document.getElementById(
        "lowConfidence"
    ).textContent =
        ocr.low_confidence;


    const textElement =
        document.getElementById(
            "extractedText"
        );


    if (
        ocr.text
        &&
        ocr.text.trim().length > 0
    ) {

        textElement.textContent =
            ocr.text;

    } else {

        textElement.textContent =
            "No text detected.";

    }


    ocrSection.classList.remove(
        "hidden"
    );

}