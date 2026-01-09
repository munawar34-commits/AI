import os
import pickle
import re
import streamlit as st
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# Download stopwords (first run only)
nltk.download('stopwords')

# ===== SAFE FILE LOADING (FIXES model.pkl ERROR) =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))

# ===== TEXT PREPROCESSING =====
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

# ===== GUI =====
st.set_page_config(page_title="Fake News Detection", layout="centered")
st.title("📰 Fake News Identification System")

news_text = st.text_area("Enter News Text", height=180)

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        clean_text = preprocess(news_text)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)

        if prediction[0] == 1:
            st.success("✅ REAL NEWS")
        else:
            st.error("❌ FAKE NEWS")
