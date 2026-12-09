import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Advertising Sales Prediction", page_icon="📈", layout="wide")

st.title("📈 Advertising Sales Prediction")
st.write(
    "This app follows the uploaded Linear Regression notebook. "
    "It uses TV advertising expenditure to predict Sales."
)

uploaded_file = st.file_uploader("Upload advertising.csv", type=["csv"])

if uploaded_file is None:
    st.info("Upload your advertising.csv dataset to train the model.")
    st.write("Required columns: `TV`, `Radio`, `Newspaper`, and `Sales`.")
    st.stop()

try:
    advertising = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Unable to read the CSV file: {error}")
    st.stop()

required_columns = ["TV", "Radio", "Newspaper", "Sales"]
missing_columns = [column for column in required_columns if column not in advertising.columns]

if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.stop()

advertising = advertising[required_columns].copy()
for column in required_columns:
    advertising[column] = pd.to_numeric(advertising[column], errors="coerce")
advertising = advertising.dropna().reset_index(drop=True)

if len(advertising) < 5:
    st.error("The dataset must contain at least 5 complete numeric records.")
    st.stop()

st.success(f"Dataset loaded: {len(advertising)} complete records.")

st.subheader("1. Dataset Preview")
st.dataframe(advertising.head(10), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.metric("Number of records", len(advertising))
with col2:
    st.metric("Number of columns", len(advertising.columns))

st.subheader("2. Dataset Summary")
st.dataframe(advertising.describe(), use_container_width=True)

st.subheader("3. Visualising the Data")
st.write("Relationship between advertising expenditure and Sales.")

fig = sns.pairplot(
    advertising,
    x_vars=["TV", "Newspaper", "Radio"],
    y_vars="Sales",
    height=3.5,
    aspect=1,
    kind="scatter"
)
st.pyplot(fig.figure)
plt.close(fig.figure)

st.write("Correlation between variables")
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(advertising.corr(), cmap="YlGnBu", annot=True, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("4. Simple Linear Regression")
st.write("Feature: TV advertising expenditure | Target: Sales")

X = advertising[["TV"]]
y = advertising["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, test_size=0.3, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.write(f"**Intercept:** {model.intercept_:.4f}")
st.write(f"**Coefficient:** {model.coef_[0]:.4f}")
st.write(
    f"**Regression equation:** Sales = {model.intercept_:.4f} "
    f"+ ({model.coef_[0]:.4f} × TV)"
)

st.subheader("5. Model Evaluation")
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

m1, m2, m3 = st.columns(3)
m1.metric("R² Score", f"{r2:.4f}")
m2.metric("Mean Squared Error", f"{mse:.4f}")
m3.metric("Mean Absolute Error", f"{mae:.4f}")

comparison = pd.DataFrame({
    "Actual Sales": y_test.reset_index(drop=True),
    "Predicted Sales": y_pred
})
st.write("Actual vs Predicted values")
st.dataframe(comparison, use_container_width=True)

st.subheader("6. Actual vs Predicted Sales")
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(y_test, y_pred)
ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)
ax.set_xlabel("Actual Sales")
ax.set_ylabel("Predicted Sales")
ax.set_title("Actual vs Predicted Sales")
ax.grid(True)
st.pyplot(fig)
plt.close(fig)

st.divider()
st.subheader("7. Predict Sales for New TV Advertising Spend")
tv_spend = st.number_input(
    "Enter TV advertising expenditure",
    min_value=0.0,
    value=float(advertising["TV"].median()),
    step=1.0
)

if st.button("Predict Sales", type="primary"):
    new_data = pd.DataFrame({"TV": [tv_spend]})
    predicted_sales = model.predict(new_data)[0]
    st.success(f"Predicted Sales: {predicted_sales:.2f}")

st.caption(
    "Educational demonstration based on the uploaded Advertising dataset. "
    "Predictions are estimates from a simple linear regression model using TV expenditure only."
)
