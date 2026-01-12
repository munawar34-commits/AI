import os
import pickle

# Get current file directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and vectorizer safely
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Sample data (replace with your dataset)
data = {
    "text": [
        "Government announces new policy",
        "Aliens landed in Pakistan",
        "Stock market shows growth",
        "Drinking bleach cures disease"
    ],
    "label": [1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vec, y)

# Save files
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
