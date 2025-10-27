from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from pathlib import Path
import uuid

from .face_recognition import FaceRecognitionSystem
from .models import RecognitionResult
from .config import TEMP_PATH, MAX_FILE_SIZE, ALLOWED_EXTENSIONS

# Initialize FastAPI app
app = FastAPI(
    title="Face Recognition API",
    docs_url=None,  # Disable docs in production
    redoc_url=None  # Disable redoc in production
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize face recognition system
face_system = FaceRecognitionSystem()

@app.post("/recognize", response_model=RecognitionResult)
async def recognize_face(file: UploadFile = File(...)):
    """Recognize face in uploaded image"""
    
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid file type")
    
    # Save uploaded file temporarily
    temp_file = TEMP_PATH / f"{uuid.uuid4()}{file_ext}"
    
    try:
        contents = await file.read()
        
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail="File too large")
        
        with open(temp_file, "wb") as f:
            f.write(contents)
        
        # Read and process image
        image_array = cv2.imread(str(temp_file))
        if image_array is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        
        # Search face
        matched_folder, confidence, status, all_scores = face_system.search_face(image_array)
        
        if matched_folder:
            # Update existing person
            face_system.update_person(matched_folder, image_array)
            
            return RecognitionResult(
                matched=True,
                folder_id=matched_folder,
                confidence=float(confidence),
                status="matched",
                message=f"Face matched with folder {matched_folder}",
                similarity_scores=all_scores
            )
        else:
            # Create new person
            new_folder = face_system.add_new_person(image_array)
            
            if new_folder:
                return RecognitionResult(
                    matched=False,
                    folder_id=new_folder,
                    confidence=float(confidence),
                    status="new_person",
                    message=f"New person created with folder {new_folder}",
                    similarity_scores=all_scores
                )
            else:
                raise HTTPException(status_code=500, detail="Failed to process")
    
    finally:
        # Clean up temp file
        if temp_file.exists():
            temp_file.unlink()

# Optional health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}