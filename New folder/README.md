# Fake News Detector (Tkinter GUI)

This small demo shows a Tkinter GUI that loads a trained text-classification pipeline
and predicts whether a news text is real (1) or fake (0).

Quick steps

1. Create a virtual environment (recommended).

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train an example model (generates `model.joblib`):

```bash
python generate_example_model.py
```

4. Run the GUI and load `model.joblib` with the "Load Model" button:

```bash
python app.py
```

Notes

- This demo uses a tiny synthetic dataset — accuracy and behavior are only for demonstration.
- For production use, replace the training data with a labeled dataset and retrain.

Files

- `generate_example_model.py` — trains and saves `model.joblib`.
- `app.py` — Tkinter GUI to load model and predict user-entered text.
- `requirements.txt` — pip dependencies.
