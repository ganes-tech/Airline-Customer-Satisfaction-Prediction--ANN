
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Airline Customer Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #17243B, #263B59);
    color: #F1F5F9;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: 800;
    color: #EAF2FF;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #C5D3E5;
    font-size: 16px;
    margin-bottom: 30px;
}

/* Section headings */
.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #A9C8EA;
    margin-top: 15px;
}

/* Input labels */
.stApp label,
.stApp label p,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p {
    color: #F1F5F9 !important;
}

/* Slider labels */
.stSlider label,
.stSlider [data-testid="stMarkdownContainer"] p {
    color: #F1F5F9 !important;
}

/* Slider values */
.stSlider [data-testid="stThumbValue"] {
    color: #FFFFFF !important;
}

/* Slider thumb */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #83B6E8 !important;
}

/* Slider track */
.stSlider [data-baseweb="slider"] div[data-testid="stSliderTrack"] {
    background-color: #83B6E8 !important;
}

/* Form container */
div[data-testid="stForm"] {
    background: rgba(255,255,255,0.05);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.15);
}

/* Input fields */
.stNumberInput input,
.stTextInput input {
    color: #17243B !important;
}

/* Dropdown text */
.stSelectbox div[data-baseweb="select"] {
    color: #17243B !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #397BB5, #559ACD);
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #477FAF;
    color: white !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: #CBD5E1 !important;
}

/* Error and alert message visibility */
[data-testid="stAlert"] p {
    color: #17243B !important;
}

/* Horizontal divider */
hr {
    border-color: rgba(255,255,255,0.25);
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL AND PREPROCESSING
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Airline_Customer_Satisfaction.keras"
PREPROCESSOR_PATH = BASE_DIR / "preprocessing.pkl"
METADATA_PATH = BASE_DIR / "metadata.pkl"

THRESHOLD = 0.5


@st.cache_resource
def load_artifacts():

    model = tf.keras.models.load_model(MODEL_PATH)

    preprocessing = joblib.load(PREPROCESSOR_PATH)

    metadata = joblib.load(METADATA_PATH)

    return model, preprocessing, metadata


try:

    model, preprocessing, metadata = load_artifacts()

except Exception as e:

    st.error(f"Error loading model files: {e}")
    st.stop()


# =====================================================
# FEATURE VALIDATION
# =====================================================

features = metadata["features"]

# Ensure ID is removed
if "id" in features:

    st.error(
        "ID column is present in the saved preprocessing metadata. "
        "Please retrain and save your ANN without the ID column."
    )

    st.stop()


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    '✈️ Airline Customer Satisfaction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Passenger Satisfaction Prediction '
    'using Artificial Neural Networks'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# PASSENGER INFORMATION
# =====================================================

with st.form("passenger_form"):

    st.markdown(
        '<div class="section-title">'
        '👤 Passenger Information'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=30
        )

    with c2:

        customer_type = st.selectbox(
            "Customer Type",
            ["Loyal Customer", "disloyal Customer"]
        )

        travel_type = st.selectbox(
            "Type of Travel",
            ["Business travel", "Personal Travel"]
        )

    with c3:

        travel_class = st.selectbox(
            "Class",
            ["Eco", "Eco Plus", "Business"]
        )

        flight_distance = st.number_input(
            "Flight Distance",
            min_value=1,
            value=1000
        )

    st.divider()


    # =================================================
    # AIRLINE SERVICE RATINGS
    # =================================================

    st.markdown(
        '<div class="section-title">'
        ' Airline Service Ratings'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Rate each airline service from 1 (worst) to 5 (best)."
    )

    rating_columns = [

        "Inflight wifi service",
        "Departure/Arrival time convenient",
        "Ease of Online booking",
        "Gate location",
        "Food and drink",
        "Online boarding",
        "Seat comfort",
        "Inflight entertainment",
        "On-board service",
        "Leg room service",
        "Baggage handling",
        "Checkin service",
        "Inflight service",
        "Cleanliness"

    ]

    ratings = {}

    rating_layout = st.columns(3)

    for i, feature in enumerate(rating_columns):

        with rating_layout[i % 3]:

            ratings[feature] = st.slider(
                feature,
                min_value=1,
                max_value=5,
                value=3,
                key=f"rating_{i}"
            )

    st.divider()


    # =================================================
    # FLIGHT DETAILS
    # =================================================

    st.markdown(
        '<div class="section-title">'
        '🛫 Flight Details'
        '</div>',
        unsafe_allow_html=True
    )

    f1, f2 = st.columns(2)

    with f1:

        departure_delay = st.number_input(
            "Departure Delay (Minutes)",
            min_value=0,
            value=0
        )

    with f2:

        arrival_delay = st.number_input(
            "Arrival Delay (Minutes)",
            min_value=0,
            value=0
        )


    # =================================================
    # PREDICTION BUTTON
    # =================================================

    st.divider()

    predict_button = st.form_submit_button(
        "✨ Predict Customer Satisfaction",
        use_container_width=True
    )


# =====================================================
# ANN PREDICTION
# =====================================================

if predict_button:

    try:

        # Create passenger input dictionary
        input_data = {

            "Gender": gender,

            "Customer Type": customer_type,

            "Age": age,

            "Type of Travel": travel_type,

            "Class": travel_class,

            "Flight Distance": flight_distance,

            "Departure Delay in Minutes": departure_delay,

            "Arrival Delay in Minutes": arrival_delay,

            **ratings

        }


        # Convert dictionary into DataFrame
        input_df = pd.DataFrame([input_data])


        # Arrange columns in training order
        input_df = input_df[features]


        # Apply fitted preprocessing
        transformed_data = preprocessing.transform(input_df)


        # ANN prediction
        prediction = model.predict(
            transformed_data,
            verbose=0
        )[0][0]

        prediction = float(prediction)


        # =================================================
        # PREDICTION RESULT
        # =================================================

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📊 Prediction Results'
            '</div>',
            unsafe_allow_html=True
        )


        if prediction >= THRESHOLD:

            result = "Satisfied"

            confidence = prediction * 100

            st.success(
                "🎉 Passenger is predicted to be SATISFIED!"
            )

        else:

            result = "Neutral or Dissatisfied"

            confidence = (1 - prediction) * 100

            st.warning(
                "Passenger is predicted to be "
                "NEUTRAL OR DISSATISFIED."
            )


        # =================================================
        # DISPLAY METRICS
        # =================================================

        r1, r2 = st.columns(2)

        with r1:

            st.metric(
                "Predicted Satisfaction",
                result
            )

        with r2:

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )


        # =================================================
        # PROBABILITY DISPLAY
        # =================================================

        st.markdown("### Satisfaction Probability")

        st.progress(min(max(prediction, 0.0), 1.0))

        st.write(
            f"**Satisfied:** {prediction * 100:.2f}%"
        )

        st.write(
            f"**Neutral or Dissatisfied:** "
            f"{(1 - prediction) * 100:.2f}%"
        )


    except Exception as e:

        st.error(f"Prediction Error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#CBD5E1;">

Developed using Python | TensorFlow | Scikit-learn | Streamlit

<br>

Airline Customer Satisfaction Prediction - ANN Project

</div>
""", unsafe_allow_html=True)
