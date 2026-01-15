"""
Medical Speech-to-Text (ASR) Module
Converts doctor's speech recordings to text using OpenAI Whisper.
"""

import os
import warnings
from typing import Optional
import numpy as np


try:
    import torch
    from transformers import pipeline
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

warnings.filterwarnings('ignore')


class MedicalASR:
    """
    Speech-to-Text conversion for medical recordings.
    Uses OpenAI's Whisper model (Base English) for robust transcription.
    """
    
    def __init__(self, model_name: str = "openai/whisper-base.en"):
        """
        Initialize the Medical ASR system.
        Defaults to OpenAI Whisper Base (English) for speed and robustness.
        """
        self.model_name = model_name
        self.pipe = None
        self.load_error = None
        
        print(f"[OK] ASR System Initialized")
        print(f"[INFO] Target Model: {self.model_name}")
        
        if not TORCH_AVAILABLE:
            self.load_error = "PyTorch/Transformers not installed. Please install: pip install torch transformers"
            print("[WARNING] " + self.load_error)
            return
        
        self._load_pipeline()
    
    def _load_pipeline(self):
        """Attempts to load the ASR pipeline with strict error handling."""
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            hf_token = os.getenv("HF_TOKEN")
            
            if not hf_token:
                print(f"[WARNING] HF_TOKEN not found. Access to {self.model_name} may fail.")

            print(f"[INFO] Loading ASR pipeline for {self.model_name} on {device}...")
            
            # Initialize pipeline with chunking enabled (handle long audio files)
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                token=hf_token,
                device=device,
                trust_remote_code=True, # Required for custom architectures like lasr_ctc
                chunk_length_s=30,      # Enable chunking for long audio files
            )
            
            print(f"[OK] ASR model fully loaded on {device}")
            
        except Exception as e:
            # Catch GatedRepoError, OSError, etc.
            self.load_error = str(e)
            print(f"[ERROR] Failed to load {self.model_name}:")
            print(f"  Details: {str(e)}")
            
            if "medasr" in self.model_name or "gated" in str(e).lower():
                print("  NOTE: This might be a gated model. Ensure you have:")
                print(f"  1. Accepted the license on Hugging Face for {self.model_name}")
                print("  2. Set a valid HF_TOKEN in your .env file.")
            self.pipe = None

    def transcribe_audio(self, audio_path: str, language: str = "en", progress_callback=None) -> str:
        """
        Convert audio file to text using the loaded pipeline.
        """
        if self.pipe is None:
            return f"[ERROR] Model not loaded. {self.load_error}"

        if not os.path.exists(audio_path):
            return f"[ERROR] Audio file not found: {audio_path}"

        try:
            print(f"Processing audio from {audio_path}...")
            if progress_callback:
                progress_callback(10, "Starting transcription...")

            # DEBUG: Confirm we are using the new code
            print(f"[DEBUG] Attempting to load audio with librosa: {audio_path}")
            
            # Load audio using librosa to avoid ffmpeg dependency in transformers pipeline
            import librosa
            try:
                audio_array, _ = librosa.load(audio_path, sr=16000)
                print(f"[DEBUG] Audio loaded successfully with librosa. Shape: {audio_array.shape}")
            except Exception as e_librosa:
                print(f"[ERROR] Librosa load failed: {e_librosa}")
                raise e_librosa

            # Calculate chunks for progress reporting
            import math
            total_samples = len(audio_array)
            sr = 16000
            chunk_duration_s = 30
            chunk_samples = chunk_duration_s * sr
            total_chunks = math.ceil(total_samples / chunk_samples)
            
            print(f"[DEBUG] Splitting audio into {total_chunks} chunks for progress tracking...")
            
            transcribed_text_parts = []
            
            for i in range(total_chunks):
                start_sample = i * chunk_samples
                end_sample = min((i + 1) * chunk_samples, total_samples)
                
                chunk_audio = audio_array[start_sample:end_sample]
                
                # Check if chunk is too short (less than 0.1s), skip if so to avoid artifacts
                if len(chunk_audio) < 0.1 * sr:
                    continue
                    
                audio_input = {"raw": chunk_audio, "sampling_rate": sr}
                
                # Transcribe chunk
                # We don't need return_timestamps=True for short chunks usually, but keeping it consistent
                result = self.pipe(audio_input)
                chunk_text = result.get("text", "").strip()
                transcribed_text_parts.append(chunk_text)
                
                # Update progress
                if progress_callback:
                    progress_percent = int(((i + 1) / total_chunks) * 100)
                    progress_msg = f"Transcribing part {i+1}/{total_chunks}..."
                    progress_callback(progress_percent, progress_msg)
            
            full_text = " ".join(transcribed_text_parts)
            
            print(f"[OK] Transcription complete: {len(full_text.split())} words")
            return full_text

        except Exception as e:
            print(f"[ERROR] Transcription failed details: {type(e).__name__}: {e}")
            return f"[ERROR] Transcription Failed: {str(e)}"

    def get_medical_confidence(self, transcription: str, medical_keywords: Optional[list] = None) -> dict:
        """
        Assess confidence in medical term recognition.
        """
        if medical_keywords is None:
            medical_keywords = [
                "diabetes", "hypertension", "medication", "patient", 
                "symptom", "diagnosis", "treatment", "examination",
                "fever", "pain", "fatigue", "surgery", "analyzed"
            ]
        
        text_lower = transcription.lower()
        found_keywords = [k for k in medical_keywords if k in text_lower]
        
        medical_coverage = len(found_keywords) / len(medical_keywords) if medical_keywords else 0
        
        return {
            "total_words": len(transcription.split()),
            "medical_keywords_found": found_keywords,
            "medical_coverage_percent": round(medical_coverage * 100, 2),
            "confidence_level": "HIGH" if medical_coverage > 0.3 else "MEDIUM" if medical_coverage > 0.1 else "LOW"
        }

def get_audio_info(audio_path: str) -> dict:
    """Get information about audio file."""
    try:
        import librosa
        audio, sr = librosa.load(audio_path, sr=None)
        duration = librosa.get_duration(y=audio, sr=sr)
        return {
            "file": audio_path,
            "sample_rate": sr,
            "duration_seconds": round(duration, 2),
            "total_samples": len(audio),
            "mono": len(audio.shape) == 1
        }
    except Exception as e:
        return {"error": str(e)}
