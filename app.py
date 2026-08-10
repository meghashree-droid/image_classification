import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="🖼️",
    layout="wide"
)


# ==========================================
# Custom CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #1e1b4b);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 5px;
    background: linear-gradient(
        90deg,
        #38bdf8,
        #818cf8,
        #c084fc
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 18px;
    margin-bottom: 30px;
}

.result-card {
    padding: 25px;
    border-radius: 20px;
    background: rgba(30, 41, 59, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.2);
    text-align: center;
    margin-top: 20px;
}

.prediction {
    font-size: 32px;
    font-weight: bold;
    margin: 10px;
}

.info-card {
    padding: 20px;
    border-radius: 18px;
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.15);
    margin-bottom: 20px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 40px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# Constants
# ==========================================

MODEL_PATH = "model/image_classifier.keras"

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]


# ==========================================
# Load Model
# ==========================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# ==========================================
# Header
# ==========================================

st.markdown(
    '<h1 class="main-title">🖼️ AI Image Classifier</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Upload an image and let the trained CNN identify what it sees 🤖'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:

    st.markdown("## 🤖 AI Image Classifier")

    st.success("Model loaded successfully")

    st.markdown("---")

    st.markdown("### 📋 About")

    st.write(
        """
        This application uses a Convolutional
        Neural Network trained on the CIFAR-10
        dataset to classify images into
        10 different categories.
        """
    )

    st.markdown("---")

    st.markdown("### 🧠 Model Information")

    st.write("**Framework:** TensorFlow / Keras")
    st.write("**Architecture:** CNN")
    st.write("**Classes:** 10")
    st.write("**Input Size:** 32 × 32")
    st.write("**Test Accuracy:** 74.11%")


# ==========================================
# Upload Section
# ==========================================

st.markdown("### 📤 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image."
)


# ==========================================
# Prediction
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    # --------------------------------------
    # Image Preview
    # --------------------------------------

    with col1:

        st.markdown("### 🖼️ Image Preview")

        st.image(
            image,
            use_container_width=True
        )

    # --------------------------------------
    # Prediction
    # --------------------------------------

    with col2:

        st.markdown("### 🔍 Prediction")

        if st.button(
            "🚀 Classify Image",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                # Resize image
                processed_image = image.resize((32, 32))

                # Convert to numpy array
                image_array = np.array(processed_image)

                # Normalize pixel values
                image_array = image_array.astype(
                    "float32"
                ) / 255.0

                # Add batch dimension
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Model prediction
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_index = np.argmax(
                    predictions
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                confidence = predictions[
                    predicted_index
                ] * 100

            # ----------------------------------
            # Result
            # ----------------------------------

            st.markdown(
                f"""
                <div class="result-card">

                <div>🎯 Prediction</div>

                <div class="prediction">
                {predicted_class}
                </div>

                <div>
                Confidence: <b>{confidence:.2f}%</b>
                </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                float(confidence / 100)
            )

            # ----------------------------------
            # Top 3 Predictions
            # ----------------------------------

            st.markdown("### 📊 Top Predictions")

            top_indices = np.argsort(
                predictions
            )[-3:][::-1]

            for index in top_indices:

                class_name = CLASS_NAMES[index]

                probability = (
                    predictions[index] * 100
                )

                st.write(
                    f"**{class_name}** — "
                    f"{probability:.2f}%"
                )

                st.progress(
                    float(predictions[index])
                )


# ==========================================
# Information Section
# ==========================================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        """
        <div class="info-card">

        ### 🧹 Preprocessing

        Uploaded images are converted
        to RGB, resized to 32×32 pixels,
        and normalized before prediction.

        </div>
        """,
        unsafe_allow_html=True
    )


with col2:

    st.markdown(
        """
        <div class="info-card">

        ### 🧠 CNN Model

        A Convolutional Neural Network
        was trained using the CIFAR-10
        dataset.

        </div>
        """,
        unsafe_allow_html=True
    )


with col3:

    st.markdown(
        """
        <div class="info-card">

        ### 📈 Evaluation

        The trained model achieved
        74.11% accuracy on the
        CIFAR-10 test dataset.

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# Footer
# ==========================================

st.markdown(
    """
    <div class="footer">

    AI Image Classification • Week 4 Capstone<br>
    Built with Python, TensorFlow, Keras & Streamlit

    </div>
    """,
    unsafe_allow_html=True
)