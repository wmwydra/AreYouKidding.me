from pydantic import BaseModel, ConfigDict, Field


# dane wejściowe - tekst wpisany przez użytkownika
class TextInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        min_length=1,
        max_length=1000,
        examples=['I told my wife she was drawing her eyebrows too high. She looked surprised.'],
    )


# odpowiedź model
class Prediction(BaseModel):
    text: str
    is_joke: bool
    probability: float = Field(ge=0, le=1, description='Prawdopodobieństwo, że tekst jest żartem (haha%)')
    label: str


# odpowiedź endpoint
class HealthStatus(BaseModel):
    status: str
    model_loaded: bool
