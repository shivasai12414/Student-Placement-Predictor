import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("cleaned_data.csv")

features = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
X = data[features]
y = data["placed"]

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X, y)

st.title("Student Placement Predictor")

ssc = st.number_input("SSC Percentage", 0.0, 100.0, 75.0)
hsc = st.number_input("HSC Percentage", 0.0, 100.0, 75.0)
degree = st.number_input("Degree Percentage", 0.0, 100.0, 75.0)
etest = st.number_input("Employability Test Score", 0.0, 100.0, 75.0)
mba = st.number_input("MBA Percentage", 0.0, 100.0, 75.0)

if st.button("Predict"):
    student = pd.DataFrame(
        [[ssc, hsc, degree, etest, mba]],
        columns=features
    )
    result = model.predict(student)[0]

    if result == 1:
        st.write("Predicted: Placed")
    else:
        st.write("Predicted: Not Placed")

st.caption("Learning demo only. Results are estimates.")