"""Train and save a tiny example fake-news classifier (for demo purposes).

This script builds a TF-IDF + LogisticRegression pipeline and saves it
as `model.joblib` in the current directory.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Small synthetic dataset for demonstration (0 = fake, 1 = real)
DATA = [
    ("The government passed a new law to reduce taxes for small businesses.", 1),
    ("Scientists confirm that the new drug is effective after clinical trials.", 1),
    ("Local man wins lottery after seeing strange dream about numbers.", 0),
    ("Miracle cure for diabetes exposed — doctors shocked!", 0),
    ("New study shows benefits of regular exercise and healthy diet.", 1),
    ("Politician secretly sells organs for profit, sources claim.", 0),
    ("Company releases quarterly report showing steady growth.", 1),
    ("Alien spacecraft spotted above city, eyewitnesses terrified.", 0),
    ("Researchers develop vaccine candidate with promising results.", 1),
    ("You won't believe what this celebrity said about the president!", 0),
    ("Health agency recommends vaccination to reduce infection risk.", 1),
    ("This one simple trick will make you rich overnight!", 0),
]


def main(output_path='model.joblib'):
    texts = [t for t, _ in DATA]
    y = [label for _, label in DATA]

    pipeline = make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2)),
        LogisticRegression(max_iter=2000)
    )

    X_train, X_test, y_train, y_test = train_test_split(texts, y, test_size=0.25, random_state=42)

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print('Example model accuracy:', accuracy_score(y_test, preds))

    joblib.dump(pipeline, output_path)
    print(f'Saved pipeline to {output_path}')


if __name__ == '__main__':
    main()
