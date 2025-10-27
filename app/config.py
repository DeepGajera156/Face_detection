import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DATASET_PATH = DATA_DIR / "dataset"
EMBEDDINGS_PATH = DATA_DIR / "embeddings"
MATCHED_PATH = DATA_DIR / "matched_images"
TEMP_PATH = DATA_DIR / "temp"


for path in [DATASET_PATH, EMBEDDINGS_PATH, MATCHED_PATH, TEMP_PATH]:
    path.mkdir(parents=True, exist_ok=True)

MODEL_NAME = 'buffalo_l'
DET_SIZE = (640, 640)
SIMILARITY_THRESHOLD = 0.45  

MAX_FILE_SIZE = 10 * 1024 * 1024  
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}