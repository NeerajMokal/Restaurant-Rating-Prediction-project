import streamlit as st
import numpy as np
import joblib

st.set_page_config(layout="wide")

# Cache loading so files aren't reloaded on every rerun
@st.cache_resource
def load_artifacts():
    return joblib.load("scaler.pkl"), joblib.load("mlmodel.pkl")

scaler, model = load_artifacts()

st.title("Restaurant Rating Prediction App")
st.caption("This app helps you to predict a restaurant's review class")
st.divider()

averagecost = st.number_input(
    "Please enter the estimated average cost for two",
    min_value=50, max_value=999999, value=1000, step=200
)

tablebooking = st.selectbox("Restaurant has table booking?", ["Yes", "No"])
onlinedelivery = st.selectbox("Restaurant has online delivery?", ["Yes", "No"])
pricerange = st.selectbox("What is the price range (1 Cheapest, 4 Most Expensive)", [1, 2, 3, 4])

predictbutton = st.button("Predict the review!")

st.divider()

# 1 = Yes, 0 = No
bookingstatus = 1 if tablebooking == "Yes" else 0
deliverystatus = 1 if onlinedelivery == "Yes" else 0

if predictbutton:
    st.snow()

    my_x_values = np.array([[averagecost, bookingstatus, deliverystatus, pricerange]])
    x = scaler.transform(my_x_values)

    prediction = model.predict(x)[0]   # take the single value out of the array

    st.write(f"Predicted rating: {prediction:.2f}")

    if prediction < 2.5:
        st.write("Poor")
    elif prediction < 3.5:
        st.write("Average")
    elif prediction < 4.0:
        st.write("Good")
    elif prediction < 4.5:
        st.write("Very Good")
    else:
        st.write("Excellent")