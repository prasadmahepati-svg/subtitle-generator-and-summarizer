#!/usr/bin/env python
"""
Quick Test - Process first video only
"""

import os
import sys
import json
import whisper
from pathlib import Path
from datetime import datetime

print("=" * 80)
print("QUICK TEST - Processing first video...")
print("=" * 80)

# Setup
output_dir = Path('./processing_output')
output_dir.mkdir(exist_ok=True)
(output_dir / 'subtitles').mkdir(exist_ok=True)
(output_dir / 'summaries').mkdir(exist_ok=True)
(output_dir / 'transcripts').mkdir(exist_ok=True)
(output_dir / 'metadata').mkdir(exist_ok=True)

# Load Whisper
print("\n[1] Loading Whisper model...")
try:
    whisper_model = whisper.load_model("base", device="cpu")
    print("    [OK] Model loaded")
except Exception as e:
    print("    [ERROR] " + str(e))
    sys.exit(1)

# Find first video
videos_dir = Path('./sample_videos')
video_files = sorted(videos_dir.glob('*.mp4'))

if not video_files:
    print("[ERROR] No videos found in ./sample_videos/")
    sys.exit(1)

video_path = video_files[0]
video_name = video_path.stem

print("\n[2] Processing: " + video_path.name)

try:
    # Transcribe
    print("    Transcribing...")
    result = whisper_model.transcribe(str(video_path), language="en", fp16=False)
    
    transcript = result['full_text']
    segments = result['segments']
    
    print("    [OK] Transcription done - " + str(len(transcript)) + " chars")
    
    # Save transcript
    transcript_path = output_dir / 'transcripts' / (video_name + "_transcript.txt")
    with open(transcript_path, 'w', encoding='utf-8') as f:
        f.write(transcript)
    print("    [OK] Transcript saved")
    
    # Generate SRT
    print("    Creating SRT...")
    srt_content = []
    for seg_idx, seg in enumerate(segments, 1):
        start_sec = int(seg['start'])
        end_sec = int(seg['end'])
        start_time = "{:02d}:{:02d}:{:02d},000".format(start_sec//3600, (start_sec%3600)//60, start_sec%60)
        end_time = "{:02d}:{:02d}:{:02d},000".format(end_sec//3600, (end_sec%3600)//60, end_sec%60)
        srt_content.append(str(seg_idx))
        srt_content.append(start_time + " --> " + end_time)
        srt_content.append(seg['text'].strip())
        srt_content.append("")
    
    srt_path = output_dir / 'subtitles' / (video_name + ".srt")
    with open(srt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(srt_content))
    print("    [OK] SRT saved - " + str(len(segments)) + " segments")
    
    # Summary using first sentences (no BART)
    print("    Creating summary...")
    sentences = [s.strip() for s in transcript.split('.') if len(s.split()) > 5]
    summary = " ".join(sentences[:5]) if sentences else "No summary available"
    
    summary_path = output_dir / 'summaries' / (video_name + "_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    print("    [OK] Summary saved")
    
    # Metadata
    metadata = {
        'video_file': str(video_path),
        'processed_at': datetime.now().isoformat(),
        'transcript_length': len(transcript),
        'summary_length': len(summary),
        'subtitle_segments': len(segments),
        'files': {
            'transcript': str(transcript_path),
            'summary': str(summary_path),
            'subtitles': str(srt_path)
        }
    }
    
    metadata_path = output_dir / 'metadata' / (video_name + "_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print("    [OK] Metadata saved")
    
    print("\n[SUCCESS] First video processed!")
    print("\nOutput files:")
    print("  - " + str(transcript_path))
    print("  - " + str(summary_path))
    print("  - " + str(srt_path))
    print("  - " + str(metadata_path))
    
except Exception as e:
    print("[ERROR] " + str(e))
    import traceback
    traceback.print_exc()
    sys.exit(1)
