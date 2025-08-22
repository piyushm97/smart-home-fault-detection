import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

st.title("🏠 Smart Home Fault Detection")

uploaded_file = st.file_uploader("Upload Smart Home Sensor Data (CSV)", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Raw Data", data.head())

    # Train Isolation Forest for anomaly detection
    model = IsolationForest(contamination=0.1, random_state=42)
    data["anomaly"] = model.fit_predict(data.select_dtypes(include=["float64","int64"]))

    st.write("### Results with Anomalies", data.head())

    # Plot anomalies
    fig, ax = plt.subplots()
    ax.scatter(data.index, data.iloc[:,0], c=data["anomaly"].map({1:"blue",-1:"red"}))
    ax.set_title("Anomaly Detection Visualization")
    st.pyplot(fig)
else:
    st.info("Please upload a CSV file to start analysis.")
