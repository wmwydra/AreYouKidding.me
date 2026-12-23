"""Create a temporary model for testing the API before the real model exists."""
from pathlib import Path
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DUMMY_PATH = BASE_DIR / 'model' / 'artifacts' / 'dummy_model.pkl'


def main():
    """Train a dummy model and save it."""
    texts = [
        'Why did the chicken cross the road? To get to the other side!',
        'I told my wife she was drawing her eyebrows too high. She looked surprised.',
        'What do you call a fake noodle? An impasta.',
        'Why do cows wear bells? Because their horns do not work.',
        'The meeting has been moved to Thursday at 10 am.',
        'Please find the quarterly report attached to this email.',
        'The new bridge will open to traffic next month.',
        'Scientists measured the temperature of the ocean surface.',
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression()),
    ])
    pipeline.fit(texts, labels)

    DUMMY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DUMMY_PATH, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f'Dummy model saved to {DUMMY_PATH}')


if __name__ == '__main__':
    main()
