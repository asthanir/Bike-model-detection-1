import streamlit as st
import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model, Model

# =========================
# Load Models
# =========================

CNN_PATH = "../Models/bike_cnn_model.h5"
SVM_PATH = "../Models/bike_svm_model.pkl"
ENCODER_PATH = "../Models/label_encoder.pkl"

cnn_model = load_model(CNN_PATH)

feature_model = Model(
    inputs=cnn_model.inputs,
    outputs=cnn_model.layers[-2].output
)

svm = pickle.load(open(SVM_PATH, "rb"))
encoder = pickle.load(open(ENCODER_PATH, "rb"))

# =========================
# Dashboard Settings
# =========================

st.set_page_config(
    page_title="Bike Model Detection",
    layout="wide"
)

# =========================
# Sidebar
# =========================

st.sidebar.title("🚲 Bike Detection")

page = st.sidebar.radio(
    "Menu",
    ["Home", "Detection", "About"]
)

# =========================
# Home Page
# =========================

if page == "Home":

    st.title("🚲 Bike Model Detection System")

    st.write("""
    AI-based Bike Model Detection System using
    CNN Feature Extraction and SVM Classification.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Model", "CNN + SVM")

    with col2:
        st.metric("Input Size", "128x128")

    with col3:
        st.metric("Accuracy", "95%")

    st.subheader("Project Overview")

    st.write("""
    This system automatically identifies bike models
    from uploaded images using Artificial Intelligence.

    Workflow:

    Image Upload → CNN Feature Extraction
    → SVM Classification → Prediction
    """)

# =========================
# Detection Page
# =========================

elif page == "Detection":

    st.title("🚲 Bike Model Detection System")

    st.write(
        "Upload a bike image and detect its model."
    )

    uploaded_file = st.file_uploader(
        "Choose a Bike Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        img = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Uploaded Image",
                width=400
            )

        with col2:

            st.write("### Prediction Results")

            if st.button("Predict Bike Model"):

                image = cv2.resize(
                    img,
                    (128, 128)
                )

                image = image / 255.0

                image = np.expand_dims(
                    image,
                    axis=0
                )

                features = feature_model.predict(
                    image
                )

                prediction = svm.predict(
                    features
                )[0]

                probabilities = svm.predict_proba(
                    features
                )

                confidence = (
                    max(probabilities[0]) * 100
                )

                bike_name = encoder.inverse_transform(
                    [prediction]
                )

                st.success(
                    f"Predicted Bike Model: {bike_name[0]}"
                )

                st.info(
                    f"Confidence: {confidence:.2f}%"
                )

# =========================
# About Page
# =========================

elif page == "About":

    st.title("About Project")

    st.write("""
    Bike Model Detection System

    Technologies Used:
    - Python
    - TensorFlow
    - OpenCV
    - Scikit-Learn
    - Streamlit

    Methodology:
    CNN Feature Extraction +
    SVM Classification
    """)

    st.subheader("Department")
    st.write("Computer Engineering")

    st.subheader("Purpose")
    st.write(
        "Automatic Bike Model Identification using Artificial Intelligence."
    )