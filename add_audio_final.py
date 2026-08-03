#!/usr/bin/env python
"""Quick audio injection for remaining videos"""

import os
import subprocess
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

FFMPEG_PATH = r"C:\Users\prasa\Downloads\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"

# Simple TTS using Windows text-to-speech
def generate_audio_windows(text, output_file):
    """Generate audio using Windows SAPI"""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 120)
        engine.save_to_file(text, output_file)
        engine.runAndWait()
        return True
    except Exception as e:
        print(f"[ERROR] TTS failed: {e}")
        return False

videos = [
    ('lecture_03_deep_learning', 'Deep Learning uses neural networks to learn from data automatically.'),
    ('lecture_04_advanced_nlp', 'Advanced Natural Language Processing uses transformers and pre-trained models.'),
    ('lecture_05_generative_ai', 'Generative AI models can create new content by learning patterns.')
]

videos_dir = Path('./sample_videos')
print("Adding Audio to Videos 3-5...\n")

for video_name, text in videos:
    video_file = videos_dir / f"{video_name}.mp4"
    if not video_file.exists():
        print(f"[SKIP] {video_name}.mp4 not found")
        continue
    
    audio_file = videos_dir / f"{video_name}_audio.wav"
    output_file = videos_dir / f"{video_name}_new.mp4"
    
    print(f"[{video_name}]")
    
    # Generate audio
    print("  Generating audio... ", end='', flush=True)
    if not generate_audio_windows(text, str(audio_file)):
        print("FAILED")
        continue
    print("OK")
    
    if not audio_file.exists():
        print("  [ERROR] Audio file not created")
        continue
    
    # Mux video + audio
    print("  Muxing... ", end='', flush=True)
    cmd = [FFMPEG_PATH, '-i', str(video_file), '-i', str(audio_file),
           '-c:v', 'copy', '-c:a', 'aac', '-shortest', '-y', str(output_file)]
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    
    if result.returncode == 0:
        os.remove(str(video_file))
        os.rename(str(output_file), str(video_file))
        print("OK")
    else:
        print("FAILED")
        print(f"    Error: {result.stderr[:100]}")
    
    # Cleanup
    if audio_file.exists():
        os.remove(str(audio_file))

print("\nDone!")
