import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Gold Price Predictor", page_icon="??", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "best_gold_price_model.pkl"

@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)

st.title("Gold Price Predictor")
st.caption("Pipeline model (imputer + scaler + regressor)")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

st.subheader("Input Features")
col1, col2 = st.columns(2)

with col1:
    spx = st.number_input("SPX", min_value=0.0, value=2100.0, step=1.0)
    uso = st.number_input("USO", min_value=0.0, value=150.0, step=0.1)

with col2:
    slv = st.number_input("SLV", min_value=0.0, value=16.0, step=0.1)
    eur_usd = st.number_input("EUR_USD", min_value=0.0, value=1.10, step=0.001, format="%.3f")

if st.button("Predict Gold Price", type="primary"):
    input_df = pd.DataFrame([
        {
            "SPX": spx,
            "USO": uso,
            "SLV": slv,
            "EUR_USD": eur_usd,
        }
    ])

    try:
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted Gold Price (GLD): {prediction:.2f}")
        st.dataframe(input_df, use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.markdown("---")
st.write("Run command:")
st.code("streamlit run appp.py")
