from flask import Flask, render_template, request, send_file
from ultralytics import YOLO
import os
import uuid
import cv2

# =========================
# 🔥 BASE PATH (IMPORTANT)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, '../static/uploads')
RESULT_FOLDER = os.path.join(BASE_DIR, '../static/results')

# Create folders safely
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# =========================
# 🤖 LOAD MODEL
# =========================
model = YOLO(os.path.join(BASE_DIR, '../model/best.pt'))

# =========================
# 🌐 FLASK APP
# =========================
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, '../template'),
    static_folder=os.path.join(BASE_DIR, '../static')
)

# =========================
# 🏠 HOME PAGE
# =========================
@app.route('/')
def home():
    return render_template('index.html')

# =========================
# 🚗 PREDICTION ROUTE
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # unique filename
    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    # save image
    file.save(filepath)

    # 🔥 run model
    results = model.predict(filepath, save=False)

    # draw boxes
    result_img = results[0].plot()

    # save result
    result_path = os.path.join(RESULT_FOLDER, filename)
    cv2.imwrite(result_path, result_img)

    return send_file(result_path, mimetype='image/jpeg')

# =========================
# 🚀 RUN SERVER
# =========================
if __name__ == '__main__':
    app.run(debug=True)