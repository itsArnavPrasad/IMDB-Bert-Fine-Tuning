# app.py
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load your fine-tuned model

model_path = "distilbert_sentiment_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

st.title("IMDB Sentiment Classifier")

user_input = st.text_area("Enter a movie review:")

if st.button("Predict Sentiment"):
    if user_input:
        encoding = tokenizer(user_input, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**encoding)
        prediction = torch.argmax(outputs.logits, dim=1).item()
        sentiment = "Positive" if prediction == 1 else "Negative"
        st.write(f"Predicted Sentiment: {sentiment}")
