import streamlit as st
import joblib


st.set_page_config(page_title="spam email detection", layout="centered")
# Load the saved model and vectorizer
model = joblib.load("spam_classifier.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Streamlit UI
st.title("Spam Message Classifier 🚀")
st.write("Enter a message below to check if it's Spam or Ham.")

# Text input from user
user_input = st.text_area("Enter your message here:")

# Prediction function
def predict_spam(text):
    transformed_text = vectorizer.transform([text])  # Convert text using TF-IDF
    prediction = model.predict(transformed_text)[0]  # Predict spam/ham
    return "Spam" if prediction == 1 else "Ham"

# Button for prediction
if st.button("Check Message"):
    if user_input.strip():
        result = predict_spam(user_input)
        st.subheader(f"Result: {result}")
    else:
        st.warning("Please enter a message to check.")
