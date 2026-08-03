#!/usr/bin/env python
"""
Add audio tracks to videos using pyttsx3 and FFmpeg
"""

import os
import sys
import subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile

FFMPEG_PATH = r"C:\Users\prasa\Downloads\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"

if not os.path.exists(FFMPEG_PATH):
    print("[ERROR] FFmpeg not found!")
    sys.exit(1)

print("=" * 80)
print("Adding Audio Tracks to Videos")
print("=" * 80)

try:
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
except:
    print("[ERROR] pyttsx3 not available - cannot generate audio")
    sys.exit(1)

# Audio content for each video
audio_content = {
    'lecture_01_intro_to_ml': """
    Welcome to Introduction to Machine Learning. Machine learning is a subset of 
    artificial intelligence. There are three main types: supervised, unsupervised, 
    and reinforcement learning. Supervised learning trains on labeled data. 
    Unsupervised learning discovers patterns in unlabeled data. 
    Reinforcement learning works through interaction and rewards.
    Data quality is crucial for success. Feature engineering is the most important step.
    """,
    'lecture_02_nlp_fundamentals': """
    Welcome to Natural Language Processing. NLP combines computer science and linguistics.
    Common tasks include classification, sentiment analysis, named entity recognition,
    and machine translation. Tokenization is the first step. Word embeddings represent
    words as vectors. BERT models achieve great results on many tasks.
    Transformers with attention enable parallel processing.
    """,
    'lecture_03_deep_learning': """
    Welcome to Deep Learning Architectures. Convolutional Neural Networks process images.
    They use convolutions to extract features. Recurrent networks handle sequences.
    LSTMs overcome vanishing gradients. Transformers became the foundation for modern AI.
    Object detection networks can identify and classify objects. Skip connections
    allow very deep networks to train effectively.
    """,
    'lecture_04_advanced_nlp': """
    Welcome to Advanced Natural Language Processing. Contextualized embeddings
    from BERT capture meaning in context. Transformers have multi-head attention
    for parallel processing. Fine-tuning pre-trained models achieves state of art.
    Named entity recognition identifies entities in text. Semantic parsing converts
    language to formal representations. Dialogue systems track conversation state.
    Question answering requires understanding documents and questions.
    """,
    'lecture_05_generative_ai': """
    Welcome to Generative AI and Large Language Models. Generative models learn
    to create data similar to training. Large language models demonstrate remarkable
    capabilities from internet scale training. Autoregressive prediction generates
    one token at a time. Prompt engineering guides models to desired outputs.
    Few-shot learning requires only examples. Chain of thought helps reasoning.
    Instruction tuning aligns models with human intent. RLHF improves alignment.
    Multimodal models combine language and vision.
    """
}

videos_dir = Path('./sample_videos')
video_files = sorted(videos_dir.glob('*.mp4'))

print("\n[STEP 1] Found " + str(len(video_files)) + " videos\n")

for video_path in video_files:
    video_name = video_path.stem
    print("[Processing] " + video_path.name)
    
    try:
        # Get matching audio content
        audio_text = None
        for key in audio_content:
            if key in video_name:
                audio_text = audio_content[key]
                break
        
        if not audio_text:
            print("  [WARN] No audio text found, using placeholder")
            audio_text = "This is a lecture on " + video_name.replace('_', ' ')
        
        # Generate audio
        print("  [1] Generating audio...")
        audio_path = str(videos_dir / (video_name + "_temp_audio.wav"))
        engine.save_to_file(audio_text, audio_path)
        engine.runAndWait()
        
        if not os.path.exists(audio_path):
            print("  [SKIP] Audio generation failed")
            continue
        
        # Mux video and audio with FFmpeg
        print("  [2] Adding audio to video...")
        output_path = str(videos_dir / (video_name + "_with_audio.mp4"))
        
        cmd = [
            FFMPEG_PATH,
            '-i', str(video_path),  # Input video (no audio)
            '-i', audio_path,           # Input audio
            '-c:v', 'copy',             # Copy video codec (no re-encode)
            '-c:a', 'aac',              # AAC audio codec
            '-shortest',                # Use shortest stream
            '-y',                       # Overwrite
            output_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            # Replace original with new version
            os.remove(str(video_path))
            os.rename(output_path, str(video_path))
            print("  [OK] Audio added successfully")
        else:
            print("  [ERROR] FFmpeg failed: " + result.stderr[:100])
        
        # Clean up temp audio
        if os.path.exists(audio_path):
            os.remove(audio_path)
            
    except Exception as e:
        print("  [ERROR] " + str(e))

print("\n" + "=" * 80)
print("[COMPLETE] Audio tracks added to all videos")
print("=" * 80)
