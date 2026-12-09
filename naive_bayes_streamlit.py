import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB

st.set_page_config(page_title="Study Result Prediction", page_icon="🎓")
st.title("🎓 Student Result Prediction")
st.write("Predict whether a student will Pass or Fail based on study hours using Naive Bayes.")

# Training data from the notebook
study_hours = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
result = [
    "Fail", "Fail", "Fail", "Fail",
    "Pass", "Pass", "Pass", "Pass", "Pass", "Pass"
]

# Encode the training data
le_hours = LabelEncoder()
le_result = LabelEncoder()

X = le_hours.fit_transform(study_hours).reshape(-1, 1)
y = le_result.fit_transform(result)

# Train the Naive Bayes model
model = CategoricalNB()
model.fit(X, y)

st.subheader("Training Dataset")
training_df = pd.DataFrame({
    "Study Hours": study_hours,
    "Result": result
})
st.dataframe(training_df, use_container_width=True)

st.subheader("Predict a Student's Result")
hours = st.number_input(
    "Enter the number of study hours",
    min_value=1,
    max_value=10,
    value=5,
    step=1
)

if st.button("Predict Result"):
    # Encode the input using the same encoder used for training
    input_value = le_hours.transform([hours]).reshape(-1, 1)
    prediction = model.predict(input_value)
    predicted_result = le_result.inverse_transform(prediction)[0]

    if predicted_result == "Pass":
        st.success(f"Predicted Result: {predicted_result}")
    else:
        st.error(f"Predicted Result: {predicted_result}")

st.caption("Model: Categorical Naive Bayes | Input range: 1–10 study hours")
