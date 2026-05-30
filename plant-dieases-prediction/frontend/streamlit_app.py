import streamlit as st
import requests
from PIL import Image

st.set_page_config(page_title="Plant Disease Detector", page_icon="", layout="centered")

st.title("Plant Disease Detection")
st.write("Upload a leaf image and the model will predict the disease.")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Predicting..."):
            try:
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
                }

                response = requests.post("http://127.0.0.1:5000/predict", files=files)

                if response.status_code == 200:
                    result = response.json()

                    st.success("Prediction complete")
                    st.subheader("Predicted Class")
                    st.write(result["predicted_class"])

                    st.subheader("Confidence")
                    st.write(f"{result['confidence'] * 100:.2f}%")

                    st.subheader("Top 3 Predictions")
                    for item in result["top3"]:
                        st.write(f"{item['class_name']} — {item['confidence'] * 100:.2f}%")
                else:
                    st.error(f"Error: {response.text}")

            except Exception as e:
                st.error(f"Request failed: {e}")
