"""FastAPI application exposing the humor detection model."""
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Response

from .predictor import MODEL_PATH, load_model, predict_joke
from .schemas import HealthStatus, Prediction, TextInput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('api')

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model when the API starts."""
    try:
        ml_models['humor'] = load_model(MODEL_PATH)
        logger.info('Model loaded from %s', MODEL_PATH)
    except Exception as e:
        ml_models['humor'] = None
        logger.error('Could not load model: %s', e)
    yield
    ml_models.clear()


app = FastAPI(
    title='AreYouKidding.me API',
    description='Detects whether a short English text is a joke.',
    version='1.0.0',
    lifespan=lifespan,
)


@app.get('/', tags=['intro'])
async def index():
    """Return a welcome message."""
    return {'message': 'AreYouKidding.me - humor detection API'}


@app.get('/health', tags=['intro'], response_model=HealthStatus)
async def health(response: Response):
    """Check if the API is running and the model is loaded."""
    model_loaded = ml_models.get('humor') is not None

    if not model_loaded:
        response.status_code = 503

    return HealthStatus(status='ok' if model_loaded else 'model not loaded', model_loaded=model_loaded)


@app.post('/predict', tags=['model'], response_model=Prediction, status_code=200)
def predict(data: TextInput):
    """Predict whether the text is a joke."""
    model = ml_models.get('humor')

    if model is None:
        raise HTTPException(status_code=503, detail='Model is not loaded')

    try:
        result = predict_joke(model, data.text)
    except Exception as e:
        logger.exception('Prediction failed: %s', e)
        raise HTTPException(status_code=500, detail='Prediction failed')

    return result


if __name__ == '__main__':
    uvicorn.run('app.api.main:app', host='127.0.0.1', port=8000, reload=True)
