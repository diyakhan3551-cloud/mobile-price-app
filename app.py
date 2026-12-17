import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱", layout="centered")
st.title("📱 Mobile Price Range Predictor")
st.write("Enter the phone's specifications and the model will predict its price range.")

FEATURES = ["ram", "battery_power", "int_memory", "px_height", "px_width",
            "mobile_wt", "n_cores", "pc", "fc", "four_g"]
RANGES = {0: "Low cost", 1: "Medium cost", 2: "High cost", 3: "Very high cost"}


@st.cache_data
def load_data():
    return pd.read_csv("train.csv")


@st.cache_resource
def train_model():
    df = load_data()
    X = df[FEATURES]
    y = df["price_range"]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X, y)
    return model


df = load_data()
model = train_model()


def slider(label, col, default):
    return st.slider(label, int(df[col].min()), int(df[col].max()), default)


col1, col2 = st.columns(2)

with col1:
    ram = slider("RAM (MB)", "ram", 2000)
    battery = slider("Battery Power (mAh)", "battery_power", 1200)
    storage = slider("Internal Memory (GB)", "int_memory", 32)
    px_height = slider("Screen Resolution Height (px)", "px_height", 700)
    px_width = slider("Screen Resolution Width (px)", "px_width", 1200)

with col2:
    weight = slider("Weight (g)", "mobile_wt", 140)
    cores = slider("Number of Cores", "n_cores", 4)
    rear_cam = slider("Rear Camera (MP)", "pc", 10)
    front_cam = slider("Front Camera (MP)", "fc", 5)
    four_g = st.selectbox("4G Support", ["No", "Yes"], index=1)

if st.button("Predict Price Range"):
    data = pd.DataFrame(
        [[ram, battery, storage, px_height, px_width, weight, cores,
          rear_cam, front_cam, 1 if four_g == "Yes" else 0]],
        columns=FEATURES,
    )
    prediction = int(model.predict(data)[0])
    probability = model.predict_proba(data)[0]

    st.success(f"📱 Predicted price range: **{RANGES[prediction]}** "
               f"(category {prediction}, {probability[prediction] * 100:.1f}% confident)")
    st.bar_chart(pd.DataFrame({"Probability": probability},
                              index=[RANGES[i] for i in model.classes_]))

st.caption("This is a practice project. Price ranges are categories 0 (lowest) to 3 (highest).")
