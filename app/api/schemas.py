"""Pydantic schemas for API requests and responses."""
from pydantic import BaseModel, ConfigDict, Field


# dane wejściowe - tekst wpisany przez użytkownika
class TextInput(BaseModel):
    """Text sent by the user."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        min_length=1,
        max_length=1000,
        examples=['I told my wife she was drawing her eyebrows too high. She looked surprised.'],
    )


# odpowiedź model
class Prediction(BaseModel):
    """Prediction returned by the API."""

    text: str
    is_joke: bool
    probability: float = Field(ge=0, le=1, description='Probability that the text is a joke')
    label: str


# odpowiedź endpoint
class HealthStatus(BaseModel):
    """API health status."""

    status: str
    model_loaded: bool
