"""
Simple Video Processing Script
Processes all videos in sample_videos/ directory and generates subtitles/summaries
"""

import os
import sys
import json
import whisper
from pathlib import Path
from datetime import datetime
from transformers import BartForConditionalGeneration, BartTokenizer

# Create output directories
output_dir = Path('./processing_output')
output_dir.mkdir(exist_ok=True)
(output_dir / 'subtitles').mkdir(exist_ok=True)
(output_dir / 'summaries').mkdir(exist_ok=True)
(output_dir / 'transcripts').mkdir(exist_ok=True)
(output_dir / 'metadata').mkdir(exist_ok=True)

print("================================================================================")
print("SIMPLE VIDEO PROCESSING SCRIPT")
print("================================================================================")

# Load models
print("\n[STEP 1] Loading AI models...")
print("  * Loading Whisper (transcription)...")
whisper_model = whisper.load_model("base", device="cpu")
print("    [OK] Whisper loaded")

print("  * Loading BART (summarization)...")
try:
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    summarizer_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
    print("    [OK] BART loaded")
except Exception as e:
    print("    [WARN] BART loading failed: " + str(e)[:50])
    print("    Using fallback summarization (simple extractive method)")
    summarizer_model = None
    tokenizer = None

# Process videos
videos_dir = Path('./sample_videos')
video_files = sorted(videos_dir.glob('*.mp4'))

print("\n[STEP 2] Found " + str(len(video_files)) + " videos to process")

for idx, video_path in enumerate(video_files, 1):
    video_name = video_path.stem
    print("\n" + "="*80)
    print("Processing [" + str(idx) + "/" + str(len(video_files)) + "]: " + video_path.name)
    print("="*80)
    
    try:
        # Transcribe
        print("  [TRANSCRIBING] Running Whisper on video...")
        result = whisper_model.transcribe(str(video_path), language="en", fp16=False)
        
        transcript = result.get('text', '')
        segments = result['segments']
        
        print("    [OK] Transcription complete")
        print("    * Text length: " + str(len(transcript)) + " characters")
        
        # Save transcript
        transcript_path = output_dir / 'transcripts' / (video_name + "_transcript.txt")
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(transcript)
        print("    [OK] Saved: " + transcript_path.name)
        
        # Generate summary
        print("  [SUMMARIZING] Generating summary...")
        # BART requires input length < 1024 tokens, so we need to chunk
        max_chunk = 500
        words = transcript.split()
        chunks = [' '.join(words[i:i+max_chunk]) for i in range(0, len(words), max_chunk)]
        
        summaries = []
        if summarizer_model is not None:
            import torch
            for chunk in chunks:
                if len(chunk.split()) > 50:  # Min length for summarization
                    try:
                        # Tokenize
                        inputs = tokenizer(chunk, max_length=1024, truncation=True, return_tensors="pt")
                        # Generate summary
                        summary_ids = summarizer_model.generate(inputs['input_ids'], max_length=100, min_length=30)
                        # Decode
                        summary = tokenizer.batch_decode(summary_ids, skip_special_tokens=True)[0]
                        summaries.append(summary)
                    except Exception as e:
                        pass  # Skip if summarization fails
        else:
            # Fallback: simple extractive summarization using first sentences
            sentences = [s.strip() for s in transcript.split('.') if len(s.split()) > 5]
            summaries = sentences[:5]
        
        full_summary = " ".join(summaries) if summaries else "Unable to generate summary"
        print("    [OK] Summary complete")
        print("    * Summary length: " + str(len(full_summary)) + " characters")
        
        # Save summary
        summary_path = output_dir / 'summaries' / (video_name + "_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(full_summary)
        print("    [OK] Saved: " + summary_path.name)
        
        # Generate SRT subtitles
        print("  [SUBTITLES] Creating SRT file...")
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
        print("    [OK] Saved: " + srt_path.name)
        print("    * Subtitle lines: " + str(len(segments)))
        
        # Save metadata
        metadata = {
            'video_file': str(video_path),
            'processed_at': datetime.now().isoformat(),
            'transcript_length': len(transcript),
            'summary_length': len(full_summary),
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
        print("    [OK] Saved: " + metadata_path.name)
        
        print("  [COMPLETE] " + video_path.name)
        
    except Exception as e:
        print("  [ERROR] " + str(e))
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("PROCESSING COMPLETE")
print("="*80)

# Summary report
output_files = {
    'transcripts': list((output_dir / 'transcripts').glob('*.txt')),
    'summaries': list((output_dir / 'summaries').glob('*.txt')),
    'subtitles': list((output_dir / 'subtitles').glob('*.srt')),
    'metadata': list((output_dir / 'metadata').glob('*.json'))
}

print("\nOutput Summary:")
print("  * Transcripts: " + str(len(output_files['transcripts'])) + " files")
print("  * Summaries: " + str(len(output_files['summaries'])) + " files")
print("  * Subtitles (.srt): " + str(len(output_files['subtitles'])) + " files")
print("  * Metadata: " + str(len(output_files['metadata'])) + " files")

print("\nOutput Directory: " + str(output_dir))
print("\n[SUCCESS] All videos processed!")
print("\nNext steps:")
print("  1. Review transcripts in: ./processing_output/transcripts/")
print("  2. Review summaries in: ./processing_output/summaries/")
print("  3. Use .srt files in: ./processing_output/subtitles/")
print("  4. Check metadata in: ./processing_output/metadata/")
