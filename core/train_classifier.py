import json
import pickle
import os
import sys

# Ensure backend root is in PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.models import get_embedder
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer

def train():
    print("Loading embedding model...")
    embedder = get_embedder()

    dataset_path = os.path.join(os.path.dirname(__file__), "../data/dataset.jsonl")
    
    prompts = []
    labels = []
    
    print("Reading dataset...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            prompts.append(data["prompt"])
            labels.append(data["label"])
            
    print(f"Loaded {len(prompts)} examples.")
    
    print("Generating embeddings (this may take a moment)...")
    X = embedder.encode(prompts, show_progress_bar=True)
    
    print("Training classifier...")
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X, labels)
    
    # Save the models to the root directory as expected by classifier.py
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    classifier_path = os.path.join(base_dir, "intent_classifier.pkl")
    encoder_path = os.path.join(base_dir, "intent_encoder.pkl")
    
    print(f"Saving classifier to {classifier_path}...")
    with open(classifier_path, "wb") as f:
        pickle.dump(clf, f)
        
    print(f"Saving encoder to {encoder_path}...")
    with open(encoder_path, "wb") as f:
        pickle.dump(embedder, f)
        
    print("Training complete! The ML models are successfully generated.")

if __name__ == "__main__":
    train()
