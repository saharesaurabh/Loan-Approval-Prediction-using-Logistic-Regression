import os
import sys

# ensure project root is on path so `utils` package can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
from utils.utils import preprocess, load_model

# load model using utility (handles locating the file relative to this script)
model = load_model()

st.title("Loan Approval Predictor")
st.write("Provide applicant information in the sidebar and press Predict.")

st.sidebar.header("Applicant Information")

def user_input_features():
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    married = st.sidebar.selectbox("Married", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
    applicant_income = st.sidebar.number_input("Applicant Income", min_value=0)
    coapplicant_income = st.sidebar.number_input("Coapplicant Income", min_value=0)
    loan_amount = st.sidebar.number_input("Loan Amount", min_value=0)
    loan_amount_term = st.sidebar.number_input("Loan Amount Term", min_value=0)
    credit_history = st.sidebar.selectbox("Credit History", [0.0, 1.0])
    property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    data = {
        "Gender": [gender],
        "Married": ["Y" if married == "Yes" else "N"],
        "Dependents": ["3+" if dependents == "3+" else dependents],
        "Education": [education],
        "Self_Employed": [self_employed],
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_amount_term],
        "Credit_History": [credit_history],
        "Property_Area": [property_area],
    }
    return pd.DataFrame(data)

input_df = user_input_features()

st.subheader("Input data")
st.write(input_df)

# preprocessing consistent with training pipeline
input_df["Dependents"] = input_df["Dependents"].replace("3+", "3").astype(float)
input_df["Total_Income"] = input_df["ApplicantIncome"] + input_df["CoapplicantIncome"]
input_df["LoanAmount_log"] = np.log(input_df["LoanAmount"].replace(0,1))

# manual encoding maps (must match the one used during training)
map_gender = {"Male": 1, "Female": 0}
map_married = {"Y": 1, "N": 0}
map_education = {"Graduate": 1, "Not Graduate": 0}
map_self = {"Yes": 1, "No": 0}
map_property = {"Urban": 2, "Semiurban": 1, "Rural": 0}

input_df["Gender"] = input_df["Gender"].map(map_gender)
input_df["Married"] = input_df["Married"].map(map_married)
input_df["Education"] = input_df["Education"].map(map_education)
input_df["Self_Employed"] = input_df["Self_Employed"].map(map_self)
input_df["Property_Area"] = input_df["Property_Area"].map(map_property)

features = [
    "Gender","Married","Dependents","Education","Self_Employed",
    "ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term",
    "Credit_History","Property_Area","Total_Income","LoanAmount_log"
]

def predict(df):
    pred = model.predict(df[features])
    return ["Approved" if r == 1 else "Rejected" for r in pred]

if st.button("Predict"):
    result = predict(input_df)
    st.subheader("Prediction")
    st.write(result[0])
