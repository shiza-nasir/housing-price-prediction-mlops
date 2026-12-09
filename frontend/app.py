import os
import requests
import streamlit as st


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="PropVal Analytics",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 PropVal Analytics")
st.caption("California Housing Price Prediction")

st.subheader("Property Information")

with st.form("prediction_form"):

    med_inc = st.number_input(
        "Median Income (MedInc)",
        value=8.5,
        step=0.1
    )

    house_age = st.number_input(
        "House Age",
        value=30.0,
        step=1.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        value=5.0,
        step=0.1
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        value=1.0,
        step=0.1
    )

    population = st.number_input(
        "Population",
        value=1000.0,
        step=10.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        value=3.0,
        step=0.1
    )

    latitude = st.number_input(
        "Latitude",
        value=37.8,
        step=0.1
    )

    longitude = st.number_input(
        "Longitude",
        value=-122.4,
        step=0.1
    )

    predict_button = st.form_submit_button(
        "Predict Property Value"
    )


if predict_button:

    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=payload,
            timeout=15
        )

        if response.status_code == 200:

            result = response.json()

            st.success("Prediction successful")

            st.metric(
                "Predicted Median House Value",
                f"${result['prediction'] * 100000:,.2f}"
            )

            st.write(
                "Model Version:",
                result["model_version"]
            )

            st.write(
                "Latency:",
                f"{result['latency_ms']} ms"
            )

        elif response.status_code == 422:

            st.error(
                "Invalid input. Please check the feature values."
            )

            st.json(response.json())

        else:

            st.error(
                f"API returned HTTP {response.status_code}"
            )

            st.json(response.json())

    except requests.RequestException as error:
        st.error(f"Could not connect to FastAPI: {error}")


st.divider()

st.subheader("Model & Batch Statistics")

if st.button("Refresh Statistics"):

    try:
        info = requests.get(
            f"{API_BASE_URL}/model/info",
            timeout=10
        ).json()

        stats = requests.get(
            f"{API_BASE_URL}/stats",
            timeout=10
        ).json()

        st.write("### Active Model")
        st.json(info)

        st.write("### Serving and Batch Statistics")
        st.json(stats)

    except requests.RequestException as error:
        st.error(f"Could not fetch statistics: {error}")


st.divider()

st.subheader("Champion Model Management")

if st.button("Reload Champion Model"):

    try:
        response = requests.post(
            f"{API_BASE_URL}/model/reload",
            timeout=15
        )

        if response.status_code == 200:
            st.success("Champion model reloaded successfully!")
            st.json(response.json())

        else:
            st.error(
                f"Reload failed: HTTP {response.status_code}"
            )
            st.json(response.json())

    except requests.RequestException as error:
        st.error(f"Could not reload model: {error}")