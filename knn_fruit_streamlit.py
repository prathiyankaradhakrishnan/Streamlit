import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Fruit Classification - KNN", page_icon="🍎", layout="wide")

st.title("🍎 Fruit Classification Using KNN")
st.write(
    "Classify a fruit as Apple or Orange using its weight (grams) and size (cm). "
    "Upload the project CSV dataset to train the model."
)

uploaded_file = st.file_uploader(
    "Upload fruit_classification_100_records.csv",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your fruit CSV file to continue.")
    st.write("Required columns: `Weight_g`, `Size_cm`, and `Fruit`.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

required_columns = ["Weight_g", "Size_cm", "Fruit"]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error("The CSV is missing these required columns: " + ", ".join(missing_columns))
    st.stop()

df = df[required_columns].copy()
df["Weight_g"] = pd.to_numeric(df["Weight_g"], errors="coerce")
df["Size_cm"] = pd.to_numeric(df["Size_cm"], errors="coerce")
df["Fruit"] = df["Fruit"].astype("string").str.strip().str.title()
df = df.dropna(subset=required_columns)
df = df.drop_duplicates().reset_index(drop=True)
df = df[(df["Weight_g"] > 0) & (df["Size_cm"] > 0)]
df = df[df["Fruit"].isin(["Apple", "Orange"])]

if len(df) < 5:
    st.error("Not enough valid records. Please upload a CSV with at least 5 valid Apple/Orange records.")
    st.stop()

if df["Fruit"].nunique() != 2 or df["Fruit"].value_counts().min() < 2:
    st.error("The dataset must contain at least 2 records each for Apple and Orange.")
    st.stop()

st.success(f"Dataset loaded successfully! {len(df)} valid records are ready.")
st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

left, right = st.columns(2)
with left:
    st.metric("Valid records", len(df))
with right:
    st.metric("Fruit categories", df["Fruit"].nunique())

st.subheader("Fruit Distribution")
fig, ax = plt.subplots()
sns.scatterplot(data=df, x="Weight_g", y="Size_cm", hue="Fruit", ax=ax)
ax.set_title("Fruit Distribution by Weight and Size")
ax.set_xlabel("Weight (g)")
ax.set_ylabel("Size (cm)")
st.pyplot(fig)
plt.close(fig)

X = df[["Weight_g", "Size_cm"]]
y = df["Fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Performance")
st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")

report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report).transpose()
st.write("Classification Report")
st.dataframe(report_df.round(3), use_container_width=True)

st.write("Confusion Matrix")
labels = ["Apple", "Orange"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_title("Confusion Matrix - Fruit Classification")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
st.pyplot(fig)
plt.close(fig)

st.subheader("Predict Test Records")
results = pd.DataFrame({
    "Actual Fruit": y_test.reset_index(drop=True),
    "Predicted Fruit": pd.Series(y_pred)
})
st.dataframe(results.head(10), use_container_width=True)

st.divider()
st.subheader("🔍 Predict a New Fruit")
st.write("Enter the weight and size of a fruit to predict its category.")

col1, col2 = st.columns(2)
with col1:
    weight = st.number_input("Weight (grams)", min_value=0.1, max_value=1000.0, value=145.0, step=1.0)
with col2:
    size = st.number_input("Size (cm)", min_value=0.1, max_value=50.0, value=6.7, step=0.1)

if st.button("Predict Fruit", type="primary"):
    new_fruit = pd.DataFrame([[weight, size]], columns=["Weight_g", "Size_cm"])
    new_fruit_scaled = scaler.transform(new_fruit)
    prediction = knn_model.predict(new_fruit_scaled)[0]
    st.success(f"Predicted Fruit: **{prediction}**")
    st.write(f"Input: Weight = {weight:g} g, Size = {size:g} cm")

st.caption(
    "Educational demonstration based on the uploaded dataset. "
    "Predictions depend on the quality and representativeness of the uploaded records."
)
