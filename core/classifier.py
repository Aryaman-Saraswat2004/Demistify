import pickle
import os
import numpy as np

# Load once at module level
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # goes from core/ to backend/
MODEL_PATH = os.path.join(BASE_DIR, "intent_classifier.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "intent_encoder.pkl")

clf = None
encoder = None

if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)

    with open(ENCODER_PATH, "rb") as f:
        encoder = pickle.load(f)

def classify_prompt(prompt: str) -> str:
    embedding = encoder.encode([prompt])
    prediction = clf.predict(embedding)
    return prediction[0]
