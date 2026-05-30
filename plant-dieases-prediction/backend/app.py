import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)  # allow Streamlit to call Flask

# Load model once when server starts
model = load_model("model.h5")

# Class names in correct order
class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

def preprocess_image(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route("/")
def home():
    return jsonify({"message": "Plant Disease Prediction API is running"})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        img_array = preprocess_image(file)
        prediction = model.predict(img_array)[0]

        predicted_index = int(np.argmax(prediction))
        confidence = float(prediction[predicted_index])

        top3_indices = prediction.argsort()[-3:][::-1]
        top3 = [
            {
                "class_name": class_names[i],
                "confidence": float(prediction[i])
            }
            for i in top3_indices
        ]

        return jsonify({
            "predicted_class": class_names[predicted_index],
            "confidence": confidence,
            "top3": top3
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
