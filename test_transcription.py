#!/usr/bin/env python
"""Quick test of transcription pipeline"""

import sys
print("Starting transcription test...")

try:
    print("[1/3] Loading Whisper model...")
    import whisper
    model = whisper.load_model('base', device='cpu')
    print("✓ Whisper model loaded")
    
    print("[2/3] Finding video file...")
    from pathlib import Path
    videos = list(Path('./sample_videos').glob('*.mp4'))
    if not videos:
        print("✗ No videos found!")
        sys.exit(1)
    
    video_path = videos[0]
    print(f"✓ Found: {video_path.name}")
    
    print("[3/3] Transcribing video...")
    result = model.transcribe(str(video_path), fp16=False, language="en")
    print(f"✓ Transcription complete!")
    print(f"  Transcript length: {len(result['full_text'])} characters")
    print(f"  Number of segments: {len(result['segments'])}")
    
    if result['full_text']:
        preview = result['full_text'][:100] + "..."
        print(f"  Preview: {preview}")
    
    print("\n✓ SUCCESS - Pipeline is working!")
    
except Exception as e:
    print(f"✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
