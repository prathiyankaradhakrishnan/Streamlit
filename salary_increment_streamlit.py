import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(page_title="Salary Increment Prediction", page_icon="💼", layout="centered")

st.title("💼 Employee Salary Increment Prediction")
st.write(
    "This educational machine learning app predicts whether an employee may "
    "receive a salary increment based on experience and performance score."
)

# Sample dataset provided in the project notebook
df = pd.DataFrame({
    "Experience_Years": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Performance_Score": [35, 40, 45, 50, 60, 70, 75, 80, 90, 95],
    "Promoted": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
})

# Train the Logistic Regression model
X = df[["Experience_Years", "Performance_Score"]]
y = df["Promoted"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Sample Training Dataset")
st.dataframe(df, use_container_width=True)

st.subheader("📈 Model Performance")
st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
fig, ax = plt.subplots()
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Increment", "Increment"]
).plot(ax=ax, colorbar=False)
ax.set_title("Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

st.divider()
st.subheader("🔍 Predict for a New Employee")

experience = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=40,
    value=5,
    step=1
)
performance = st.slider(
    "Performance Score",
    min_value=0,
    max_value=100,
    value=70
)

if st.button("Predict Increment", type="primary"):
    new_employee = pd.DataFrame({
        "Experience_Years": [experience],
        "Performance_Score": [performance]
    })
    prediction = model.predict(new_employee)[0]
    probability = model.predict_proba(new_employee)[0][1]

    if prediction == 1:
        st.success("Prediction: Increment")
    else:
        st.warning("Prediction: No Increment")

    st.write(f"Estimated model probability of increment: **{probability * 100:.2f}%**")

st.caption(
    "Educational demonstration only. This model uses 10 sample records and "
    "must not be used for real employee, salary, or HR decisions."
)
