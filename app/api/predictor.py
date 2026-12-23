"""Loading the trained model and making predictions."""
import os
import pickle
from pathlib import Path

# AreYouKidding.me/  (app/api/predictor.py -> api -> app -> AreYouKidding.me)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = Path(os.getenv('MODEL_PATH', BASE_DIR / 'model' / 'artifacts' / 'humor_model.pkl'))
THRESHOLD = float(os.getenv('THRESHOLD', '0.5'))


# funkcja I - wczytanie modelu
def load_model(model_path=MODEL_PATH):
    """Load the model from a .pkl file."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f'Model file not found: {model_path}')

    with open(model_path, 'rb') as f:
        return pickle.load(f)


# funkcja II - predykcja dla jednego tekstu
def predict_joke(model, text, threshold=THRESHOLD):
    """Return the prediction for a single text."""
    probabilities = model.predict_proba([text])[0]

    classes = list(model.classes_)
    joke_index = classes.index(1) if 1 in classes else len(classes) - 1

    probability = float(probabilities[joke_index])
    is_joke = probability >= threshold

    return {
        'text': text,
        'is_joke': is_joke,
        'probability': round(probability, 4),
        'label': 'joke' if is_joke else 'not a joke',
    }
