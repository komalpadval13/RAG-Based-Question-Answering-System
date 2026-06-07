import os
import shutil
from fastapi import UploadFile
from pathlib import Path
import uuid

def save_upload_file(upload_file: UploadFile, destination_folder: str) -> str:
    """
    Saves an uploaded file to a temporary destination folder.
    Returns the file path.
    """
    Path(destination_folder).mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename to avoid collisions
    unique_id = str(uuid.uuid4())[:8]
    safe_filename = f"{unique_id}_{upload_file.filename}"
    file_path = os.path.join(destination_folder, safe_filename)
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
    finally:
        upload_file.file.close()
        
    return file_path

def cleanup_file(file_path: str):
    """
    Deletes a file if it exists.
    """
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}: {e}")
