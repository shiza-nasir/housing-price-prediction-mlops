from pydantic import BaseModel, ConfigDict, Field
from typing import List


class PropertyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0, le=20)
    HouseAge: float = Field(gt=0, le=100)
    AveRooms: float = Field(gt=0, le=200)
    AveBedrms: float = Field(gt=0, le=50)
    Population: float = Field(gt=0, le=100000)
    AveOccup: float = Field(gt=0, le=2000)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-113)


class BatchPredictionInput(BaseModel):
    records: List[PropertyInput] = Field(min_length=3)


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    latency_ms: float