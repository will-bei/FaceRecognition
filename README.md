### FaceRecognition Project ###

This project was a quick exploration into facial recognition models and vibe coding. All of this was pretty much entirely coded using Google Gemini using some basic guidance and feedback.

The project utilizes The Labeled Faces in the Wild dataset: https://www.kaggle.com/datasets/atulanandjha/lfwpeople?resource=download

A standalone executable is available in the dist folder.

# What I did to build the executable:
Train model using: python.exe .\training\train.py

Build app using: python.exe .\deployement\app.py

Build executable using: pyinstaller --noconfirm --onefile --windowed --add-data "face_model.h5;." --add-data "labels.txt;." --add-data "haarcascade_frontalface_default.xml;." --collect-submodules keras --name "FaceDetector_Pro" .\deployment\app.py