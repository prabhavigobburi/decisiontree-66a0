
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Decision Tree Mushroom Classification", page_icon="🍄", layout="wide")

df = pd.read_csv("data/mushrooms.csv")

st.title("🍄 Mushroom Classification using Decision Tree")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Preprocessing
target_col = df.columns[0]

X = df.drop(target_col, axis=1)
y = df[target_col]

encoders = {}

for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# GridSearchCV
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [5, 7]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

st.subheader("Best Parameters")
st.json(grid.best_params_)

fig = px.histogram(
    df,
    x=df.columns[1],
    color=df.columns[0],
    title="Mushroom Dataset Visualization"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("🌳 Predict Mushroom Type")

input_data = []

for col in df.columns[1:]:

    options = list(encoders[col].classes_)

    selected = st.selectbox(f"Select {col}", options)

    encoded = encoders[col].transform([selected])[0]

    input_data.append(encoded)

if st.button("Predict Mushroom"):

    input_array = np.array(input_data).reshape(1, -1)

    prediction = model.predict(input_array)

    predicted_label = target_encoder.inverse_transform(prediction)[0]

    if predicted_label == 'e':
        st.success("✅ Edible Mushroom")
    else:
        st.error("☠️ Poisonous Mushroom")
