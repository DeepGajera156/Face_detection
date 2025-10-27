import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
import os
import pickle
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional, Dict, List
import shutil

from .config import (
    DATASET_PATH, EMBEDDINGS_PATH, MATCHED_PATH,
    MODEL_NAME, DET_SIZE, SIMILARITY_THRESHOLD
)

class FaceRecognitionSystem:
    def __init__(self):
        self.dataset_path = DATASET_PATH
        self.embeddings_path = EMBEDDINGS_PATH
        self.matched_path = MATCHED_PATH
        self.database_file = EMBEDDINGS_PATH / 'face_database.pkl'
        self.face_database = {}
        self.similarity_threshold = SIMILARITY_THRESHOLD
        
        # Initialize face analysis model
        self._initialize_model()
        
        # Load or create database
        self.load_or_create_database()
    
    def _initialize_model(self):
        """Initialize InsightFace model with optimized settings"""
        print("Loading face recognition model...")
        self.app = FaceAnalysis(
            name=MODEL_NAME,
            providers=['CPUExecutionProvider']
        )
        self.app.prepare(ctx_id=0, det_size=DET_SIZE)
        print(" Model loaded successfully!")
    
    def load_or_create_database(self):
        """Load existing database or create new one"""
        if self.database_file.exists():
            try:
                with open(self.database_file, 'rb') as f:
                    self.face_database = pickle.load(f)
                print(f" Database loaded: {len(self.face_database)} people")
            except Exception as e:
                print(f"Error loading database: {e}")
                self.face_database = {}
                self.build_database()
        else:
            print("Building new database from dataset...")
            self.build_database()
    
    def build_database(self):
        """Build database from existing images"""
        if not self.dataset_path.exists():
            self.face_database = {}
            self.save_database()
            return
        
        folders = [f for f in self.dataset_path.iterdir() 
                  if f.is_dir() and f.name.isdigit()]
        
        if not folders:
            print("No folders found. Ready for new faces!")
            self.face_database = {}
            self.save_database()
            return
        
        print(f"Building embeddings for {len(folders)} folders...")
        
        for folder in folders:
            folder_id = folder.name
            embeddings = []
            image_paths = []
            
            for img_file in folder.glob('*.jpg'):
                emb = self.extract_embedding(str(img_file))
                if emb is not None:
                    embeddings.append(emb)
                    image_paths.append(str(img_file))
            
            if embeddings:
                self.face_database[folder_id] = {
                    'embeddings': embeddings,
                    'avg_embedding': np.mean(embeddings, axis=0),
                    'image_paths': image_paths,
                    'num_images': len(embeddings),
                    'created_at': datetime.now().isoformat(),
                    'last_updated': datetime.now().isoformat()
                }
                print(f" Folder {folder_id}: {len(embeddings)} embeddings")
        
        self.save_database()
        print(f" Database built with {len(self.face_database)} people")
    
    def extract_embedding(self, image_path: str) -> Optional[np.ndarray]:
        """Extract face embedding with error handling"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            faces = self.app.get(img)
            if len(faces) > 0:
                # Get the largest face
                face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
                return face.embedding
            return None
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def save_database(self):
        """Save database to disk"""
        with open(self.database_file, 'wb') as f:
            pickle.dump(self.face_database, f)
    
    def search_face(self, image_array: np.ndarray) -> Tuple[Optional[str], float, str, Dict]:
        """
        Search for face in database with improved accuracy
        Returns: (matched_folder_id, confidence, status, all_scores)
        """
        try:
            # Detect faces
            faces = self.app.get(image_array)
            
            if len(faces) == 0:
                return None, 0.0, "No face detected", {}
            
            # Get the largest face
            face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            test_embedding = face.embedding
            
            if len(self.face_database) == 0:
                return None, 0.0, "Database empty", {}
            
            # Calculate similarities with improved accuracy
            best_match = None
            best_score = 0.0
            all_scores = {}
            
            for folder_id, data in self.face_database.items():
                # Method 1: Compare with average embedding
                avg_sim = np.dot(test_embedding, data['avg_embedding']) / (
                    np.linalg.norm(test_embedding) * np.linalg.norm(data['avg_embedding'])
                )
                
                # Method 2: Compare with each embedding and take max
                max_sim = 0.0
                for emb in data['embeddings']:
                    sim = np.dot(test_embedding, emb) / (
                        np.linalg.norm(test_embedding) * np.linalg.norm(emb)
                    )
                    max_sim = max(max_sim, sim)
                
                # Weighted combination for better accuracy
                final_score = (avg_sim * 0.6 + max_sim * 0.4)
                all_scores[folder_id] = float(final_score)
                
                if final_score > best_score:
                    best_score = final_score
                    best_match = folder_id
            
            if best_score >= self.similarity_threshold:
                return best_match, best_score, "Match found", all_scores
            else:
                return None, best_score, f"Below threshold ({self.similarity_threshold:.2f})", all_scores
                
        except Exception as e:
            print(f"Error in search_face: {e}")
            return None, 0.0, str(e), {}
    
    def add_new_person(self, image_array: np.ndarray) -> Optional[str]:
        """Add new person to database"""
        # Get next folder ID
        existing = [int(f) for f in self.face_database.keys()]
        next_id = str(max(existing) + 1) if existing else "1"
        
        # Create folder
        folder_path = self.dataset_path / next_id
        folder_path.mkdir(exist_ok=True)
        
        # Save image
        img_name = f"{next_id}.1.jpg"
        img_path = folder_path / img_name
        cv2.imwrite(str(img_path), image_array)
        
        # Extract embedding
        faces = self.app.get(image_array)
        if len(faces) > 0:
            face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            embedding = face.embedding
            
            # Add to database
            self.face_database[next_id] = {
                'embeddings': [embedding],
                'avg_embedding': embedding,
                'image_paths': [str(img_path)],
                'num_images': 1,
                'created_at': datetime.now().isoformat(),
                'last_updated': datetime.now().isoformat()
            }
            
            self.save_database()
            return next_id
        return None
    
    def update_person(self, folder_id: str, image_array: np.ndarray) -> bool:
        """Update existing person with new image"""
        folder_path = self.dataset_path / folder_id
        folder_path.mkdir(exist_ok=True)
        
        # Get next image number
        existing_images = list(folder_path.glob(f"{folder_id}.*.jpg"))
        next_num = len(existing_images) + 1
        
        # Save to dataset
        img_name = f"{folder_id}.{next_num}.jpg"
        img_path = folder_path / img_name
        cv2.imwrite(str(img_path), image_array)
        
        # Save to matched folder
        matched_folder = self.matched_path / folder_id
        matched_folder.mkdir(exist_ok=True)
        matched_path = matched_folder / img_name
        cv2.imwrite(str(matched_path), image_array)
        
        # Extract embedding
        faces = self.app.get(image_array)
        if len(faces) > 0:
            face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            embedding = face.embedding
            
            # Update database
            self.face_database[folder_id]['embeddings'].append(embedding)
            self.face_database[folder_id]['image_paths'].append(str(img_path))
            self.face_database[folder_id]['num_images'] += 1
            self.face_database[folder_id]['avg_embedding'] = np.mean(
                self.face_database[folder_id]['embeddings'], axis=0
            )
            self.face_database[folder_id]['last_updated'] = datetime.now().isoformat()
            
            self.save_database()
            return True
        return False
    
    def get_database_info(self) -> Dict:
        """Get database statistics"""
        people_info = []
        for folder_id, data in self.face_database.items():
            people_info.append({
                'folder_id': folder_id,
                'num_images': data['num_images'],
                'created_at': data.get('created_at', 'Unknown'),
                'last_updated': data.get('last_updated', 'Unknown')
            })
        
        return {
            'total_people': len(self.face_database),
            'total_images': sum(data['num_images'] for data in self.face_database.values()),
            'threshold': self.similarity_threshold,
            'people': sorted(people_info, key=lambda x: int(x['folder_id']))
        }