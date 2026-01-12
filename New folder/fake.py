import os
import re
import tkinter as tk
from tkinter import messagebox, filedialog
import joblib


# Utilities
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    words = text.split()
    return " ".join(words)


class FakeNewsApp:
    def __init__(self, master):
        self.master = master
        master.title('Fake News Identification')
        master.geometry('600x450')

        tk.Label(master, text='Fake News Detector', font=('Arial', 18, 'bold')).pack(pady=10)

        tk.Label(master, text='Enter News Content Below:').pack()
        self.text_area = tk.Text(master, height=12, width=70)
        self.text_area.pack(pady=8)

        btn_frame = tk.Frame(master)
        btn_frame.pack(pady=6)

        tk.Button(btn_frame, text='Load Model', command=self.load_model).grid(row=0, column=0, padx=6)
        tk.Button(btn_frame, text='Check News', command=self.identify_news, bg='#007acc', fg='white').grid(row=0, column=1, padx=6)
        tk.Button(btn_frame, text='Clear', command=self.clear_text).grid(row=0, column=2, padx=6)

        self.result_label = tk.Label(master, text='', font=('Arial', 14, 'bold'))
        self.result_label.pack(pady=14)

        self.pipeline = None
        # Try to auto-load a model named model.joblib in the current folder
        default_model = os.path.join(os.path.dirname(__file__), 'model.joblib')
        if os.path.exists(default_model):
            try:
                self.pipeline = joblib.load(default_model)
                messagebox.showinfo('Model Loaded', f'Loaded default model from {default_model}')
            except Exception:
                # ignore auto-load failures; user can load manually
                self.pipeline = None

    def load_model(self):
        path = filedialog.askopenfilename(title='Select model file', filetypes=[('Joblib files', '*.joblib'), ('All files', '*.*')])
        if not path:
            return
        try:
            self.pipeline = joblib.load(path)
            messagebox.showinfo('Model Loaded', f'Loaded model from {path}')
        except Exception as e:
            messagebox.showerror('Load Error', f'Could not load model: {e}')

    def identify_news(self):
        if self.pipeline is None:
            messagebox.showwarning('No model', 'Please load a trained model first (use Load Model).')
            return

        news_text = self.text_area.get('1.0', 'end-1c')
        if not news_text.strip():
            messagebox.showwarning('Input Error', 'Please enter news text.')
            return

        cleaned = clean_text(news_text)
        try:
            pred = self.pipeline.predict([cleaned])[0]
        except Exception as e:
            messagebox.showerror('Prediction Error', f'Predict failed: {e}')
            return

        # Normalize prediction to a human label. Support numeric (0/1), string labels,
        # and fall back to predict_proba when available.
        pred_str = str(pred).strip().lower()
        if pred_str in ('1', '1.0', 'true', 'real'):
            label = 'REAL'
        elif pred_str in ('0', '0.0', 'false', 'fake'):
            label = 'FAKE'
        else:
            # try probability-based decision
            try:
                if hasattr(self.pipeline, 'predict_proba'):
                    proba = self.pipeline.predict_proba([cleaned])[0]
                    if hasattr(self.pipeline, 'classes_'):
                        classes = [str(c).lower() for c in self.pipeline.classes_]
                        # Prefer class that looks like '1' or 'real'
                        real_idx = None
                        for i, c in enumerate(classes):
                            if c in ('1', '1.0', 'true', 'real'):
                                real_idx = i
                                break
                        if real_idx is None:
                            real_idx = 1 if len(proba) > 1 else 0
                    else:
                        real_idx = 1 if len(proba) > 1 else 0
                    prob_real = proba[real_idx]
                    label = 'REAL' if prob_real >= 0.5 else 'FAKE'
                else:
                    # last-resort: treat any non-empty prediction as REAL
                    label = 'REAL' if pred_str else 'FAKE'
            except Exception:
                label = 'REAL' if pred_str else 'FAKE'

        color = 'green' if label == 'REAL' else 'red'
        self.result_label.config(text=f'Prediction: {label}', fg=color)

    def clear_text(self):
        self.text_area.delete('1.0', 'end')
        self.result_label.config(text='')


if __name__ == '__main__':
    root = tk.Tk()
    app = FakeNewsApp(root)
    root.mainloop()