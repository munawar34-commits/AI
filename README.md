# Fake News Detection

A small demo project that detects fake vs. real news using a simple text-preprocessing pipeline and a trained classifier. It provides a Streamlit web UI (`app.py`) and includes auxiliary training/demo scripts and model artifacts.

---

## Features
- Simple text preprocessing (lowercasing, non-letter removal, stemming, stopword removal).
- Streamlit-based web interface for quick manual testing.
- Training/demo scripts to generate model artifacts (`model.pkl`, `vectorizer.pkl`, or `model.joblib`).

---

## Prerequisites
- Python 3.8+ (Windows, macOS, Linux)
- Recommended: create and use a virtual environment

---

## Quick Setup (Windows)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

2. Install the main dependencies:

```powershell
pip install streamlit nltk scikit-learn joblib
```

If you want to run the optional Tkinter demo in `New folder`, install its requirements:

```powershell
pip install -r "New folder/requirements.txt"
```

3. NLTK stopwords are downloaded at runtime by the Streamlit app. On first run, the app will call `nltk.download('stopwords')`.

---

## Running the Streamlit App

From the project root run:

```powershell
streamlit run app.py
```

The app loads `model.pkl` and `vectorizer.pkl` from the project root. If those files are not present, generate them with one of the included training/demo scripts.

---

## Generating Model Artifacts

- Use the training examples such as `train_model.py.txt` or `news.py` to train and save `model.pkl` and `vectorizer.pkl` for the Streamlit app.
- For the Tkinter demo in `New folder`, run `New folder/generate_example_model.py` to produce `model.joblib`.

Example (quick):

```powershell
python train_model.py.txt
# or
python "New folder/generate_example_model.py"
```

---

## Important Files
- [app.py](app.py) — Streamlit UI and `preprocess()` implementation.
- [train_model.py.txt](train_model.py.txt) — Example training script that produces `model.pkl` and `vectorizer.pkl`.
- [news.py](news.py) — Alternate training/example script.
- New folder/ — Optional Tkinter demo and helper scripts (`app.py`, `fake.py`, `generate_example_model.py`, `model.joblib`, `requirements.txt`).
- `model.pkl`, `vectorizer.pkl`, `model.joblib` — Trained artifacts used by the apps (not tracked here).

---

## Troubleshooting
- File loading errors: confirm `model.pkl` and `vectorizer.pkl` exist at the project root (same folder as `app.py`).
- NLTK errors: run a Python REPL and execute:

```python
import nltk
nltk.download('stopwords')
```

- If the Streamlit UI shows unexpected predictions, retrain the model with an appropriate labeled dataset and validate performance.

---

## Security & Production Notes
- This repository is a demo. Do not use the provided model in production without thorough validation and appropriate data governance.
- Sanitize inputs and consider model explainability when exposing predictions to users.

---

## License
Code provided as a small educational demo. No explicit license included — obtain permission before reusing in commercial projects.

---

If you'd like, I can commit this `README.md` to your repo and/or run the Streamlit app locally to verify the instructions.
