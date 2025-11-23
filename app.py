import streamlit as st
import pickle
import joblib
import numpy as np

# -----------------------------
# Title
# -----------------------------
st.title("🎬 IMDb Genre Prediction")
st.write("Enter a movie plot and predict its genre!")

# -----------------------------
# Load model & label encoder
# -----------------------------
with open("best_model.pkl", "rb") as f:
    pipeline = pickle.load(f)

label_encoder = joblib.load("label_encoder.pkl")

# -----------------------------
# User input
# -----------------------------
user_input = st.text_area("Enter Movie Plot:", "")

# -----------------------------
# Predict button
# -----------------------------
if st.button("Predict Genre"):
    if user_input.strip() == "":
        st.warning("Please enter a movie plot!")
    else:
        # Predict
        pred_num = pipeline.predict([user_input])
        pred_genre = label_encoder.inverse_transform(pred_num)

        # Predict probabilities if possible
        if hasattr(pipeline.named_steps['model'], "predict_proba"):
            probs = pipeline.predict_proba([user_input])[0]
            top_idx = np.argsort(probs)[::-1][:3]  # top 3
            top_genres = label_encoder.inverse_transform(top_idx)
            top_probs = probs[top_idx]
        else:
            top_genres = [pred_genre[0]]
            top_probs = [1.0]

        # Show results
        st.success(f"Predicted Genre: {pred_genre[0]}")
        st.subheader("Top 3 Predictions with Probabilities:")
        for g, p in zip(top_genres, top_probs):
            st.write(f"{g}: {p*100:.2f}%")
