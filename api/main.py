from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import base64
import logging
import tempfile
import os
import imageio.v3 as iio
import numpy as np
from PIL import Image
import io
import time
from typing import Optional, List

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

class VideoPayload(BaseModel):
    video: Optional[str] = None  # base64 video string
    images: Optional[List[str]] = None  # base64 image strings
    isVideo: bool = True

def extract_frames_with_imageio(video_path, num_frames=5):
    frames = []
    try:
        reader = iio.imiter(video_path, plugin='pyav')
        all_frames = list(reader)
        total_frames = len(all_frames)
        if total_frames == 0:
            return []
        
        # Intelligent frame selection based on num_frames
        if num_frames <= 3:
            # For small num_frames, keep the original behavior
            selected_indices = [
                0,  # First frame
                total_frames // 2,  # Middle frame
                total_frames - 1  # Last frame
            ]
        else:
            # For larger num_frames, distribute frames evenly
            selected_indices = []
            if total_frames <= num_frames:
                # If we have fewer frames than requested, use all frames
                selected_indices = list(range(total_frames))
            else:
                # Otherwise, distribute frames evenly
                step = total_frames / (num_frames - 1)  # -1 to include the last frame
                for i in range(num_frames):
                    idx = min(int(i * step), total_frames - 1)
                    if idx not in selected_indices:  # Avoid duplicates
                        selected_indices.append(idx)
        
        for idx in selected_indices:
            frame = all_frames[idx]
            # Convert numpy array to JPEG base64
            img = Image.fromarray(frame)
            # Resize to reduce processing time
            img.thumbnail((640, 640), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=75)
            frame_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            frames.append(frame_base64)
    except Exception as e:
        logger.error(f"Error extracting frames: {e}")
    return frames

@app.post("/analyze")
async def analyze(payload: VideoPayload):
    start_time = time.time()
    try:
        logger.info("Received video/images for analysis")
        
        # Handle both video and image uploads
        if payload.isVideo:
            # Existing video processing logic
            video_data = base64.b64decode(payload.video.split(',')[1])
            
            # Create a temporary file
            with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as temp_video:
                temp_video.write(video_data)
                temp_video_path = temp_video.name
            
            try:
                # Extract frames
                frames = extract_frames_with_imageio(temp_video_path, num_frames=8)
                logger.info(f"Extracted {len(frames)} frames from video")
                
                if not frames:
                    return {"error": "No frames could be extracted from the video"}
                
                # Analyze frames using MiniCPM-V
                response = requests.post("http://localhost:11434/api/generate", json={
                    "model": "minicpm-v",
                    "prompt": "Provide a single, concise sentence summarizing the key action or mood across these video frames.",
                    "images": frames,
                    "stream": False
                })
            finally:
                os.unlink(temp_video_path)
        else:
            # Handle multiple image uploads
            if not payload.images or len(payload.images) == 0:
                return {"error": "No images provided"}
            
            # Analyze multiple images
            response = requests.post("http://localhost:11434/api/generate", json={
                "model": "minicpm-v",
                "prompt": "Look across these images and provide a single, concise sentence that captures the most significant common theme or action.",
                "images": payload.images,
                "stream": False
            })
        
        if not response.ok:
            logger.error(f"Ollama API error: {response.status_code} - {response.text}")
            return {"error": "Failed to analyze images"}
        
        result = response.json()
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        return {
            "result": result["response"],
            "processing_time": f"{processing_time:.2f} seconds"
        }
    except Exception as e:
        logger.error(f"Error during analysis: {str(e)}")
        return {"error": str(e)}
