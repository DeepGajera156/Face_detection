from pydantic import BaseModel
from typing import Optional, List, Dict

class RecognitionResult(BaseModel):
    matched: bool
    folder_id: Optional[str]
    confidence: float
    status: str
    message: str
    similarity_scores: Dict[str, float]

class PersonInfo(BaseModel):
    folder_id: str
    num_images: int
    created_at: Optional[str]
    last_updated: Optional[str]

class DatabaseInfo(BaseModel):
    total_people: int
    total_images: int
    threshold: float
    people: List[PersonInfo]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str]