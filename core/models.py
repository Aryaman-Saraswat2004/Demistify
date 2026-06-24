# app/core/models.py
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
from keyphrase_vectorizers import KeyphraseCountVectorizer

_sentence_model = None
_kw_model = None
_vectorizer = None

def get_embedder():
    global _sentence_model
    if _sentence_model is None:
        _sentence_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _sentence_model

def get_kw_model():
    global _kw_model
    if _kw_model is None:
        _kw_model = KeyBERT(model=get_embedder())
    return _kw_model

def get_vectorizer():
    global _vectorizer
    if _vectorizer is None:
        _vectorizer = KeyphraseCountVectorizer()
    return _vectorizer
