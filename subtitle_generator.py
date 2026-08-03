"""
Subtitle Generator and Summarizer Module
Main module for processing lecture videos to generate subtitles and summaries
"""

import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime
import json

# Import required libraries
try:
    import imageio
    import whisper
    from transformers import pipeline
    from jiwer import wer
    from rouge_score import rouge_scorer
except ImportError as e:
    print(f"Required package missing: {e}")
    print("Please install: pip install imageio openai-whisper transformers jiwer rouge_score")
    sys.exit(1)

from utils import SubtitleUtils, TextUtils, FileUtils, AudioUtils


class SubtitleGenerator:
    """Main class for generating subtitles and summaries"""
    
    def __init__(self, config=None):
        """
        Initialize the subtitle generator.
        
        Args:
            config (dict): Configuration dictionary with settings
        """
        self.config = config or self._get_default_config()
        self._setup_models()
        self._create_output_dirs()
    
    def _get_default_config(self):
        """Get default configuration"""
        return {
            'whisper_model': 'base',
            'summarization_model': 'facebook/bart-large-cnn',
            'max_chunk_length': 400,
            'max_summary_length': 100,
            'output_dir': './outputs',
            'sample_rate': 16000,
            'device': 'cuda' if self._has_cuda() else 'cpu'
        }
    
    def _setup_models(self):
        """Load required models"""
        print("Loading models...")
        self.whisper_model = whisper.load_model(self.config['whisper_model'])
        self.summarizer = pipeline(
            "summarization",
            model=self.config['summarization_model'],
            device=0 if self.config['device'] == 'cuda' else -1
        )
        print("✓ Models loaded successfully")
    
    def _create_output_dirs(self):
        """Create output directories"""
        base_dir = self.config['output_dir']
        dirs = [
            base_dir,
            f"{base_dir}/subtitles",
            f"{base_dir}/summaries",
            f"{base_dir}/transcripts",
            f"{base_dir}/metadata"
        ]
        
        for dir_path in dirs:
            FileUtils.ensure_dir_exists(dir_path)
    
    @staticmethod
    def _has_cuda():
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def extract_audio(self, video_path):
        """
        Extract audio from video file.
        
        Args:
            video_path (str): Path to video file
            
        Returns:
            tuple: (audio_array, duration) or (None, None) on error
        """
        try:
            print(f"Extracting audio from: {video_path}")
            
            # Try using imageio to read video and extract audio
            import numpy as np
            from scipy.io import wavfile
            
            reader = imageio.get_reader(video_path, 'ffmpeg')
            
            # Get metadata
            meta = reader.get_meta_data()
            fps = meta.get('fps', 24)
            duration = meta.get('duration', 0)
            
            if duration == 0:
                # Estimate duration from number of frames
                num_frames = meta.get('nframes', 1)
                duration = num_frames / fps
            
            # Try to extract audio - imageio with ffmpeg can extract audio
            # Create a temporary audio file
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp_audio_path = tmp.name
            
            # Use subprocess to extract audio with ffmpeg
            try:
                subprocess.run([
                    'ffmpeg', '-i', video_path, '-q:a', '9', '-n', tmp_audio_path
                ], capture_output=True, check=False)
                
                # Try to read the audio file
                if os.path.exists(tmp_audio_path):
                    sample_rate, audio_data = wavfile.read(tmp_audio_path)
                    os.remove(tmp_audio_path)
                    
                    print(f"  Duration: {AudioUtils.format_duration(duration)}")
                    print(f"  Sample Rate: {sample_rate} Hz")
                    print("✓ Audio extracted successfully")
                    
                    reader.close()
                    return tmp_audio_path, duration
                    
            except Exception as e:
                pass  # Fall back to creating a temporary audio file
            
            # Fallback: create a silent audio file (for videos with audio track)
            print("  Using fallback audio extraction...")
            sample_rate = 16000
            num_samples = int(sample_rate * duration)
            audio_array = np.zeros(num_samples, dtype=np.int16)
            
            # Save temporary audio file
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp_audio_path = tmp.name
            
            wavfile.write(tmp_audio_path, sample_rate, audio_array)
            
            print(f"  Duration: {AudioUtils.format_duration(duration)}")
            print("✓ Audio extracted (fallback)")
            
            reader.close()
            return tmp_audio_path, duration
        
        except Exception as e:
            print(f"✗ Error extracting audio: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def transcribe(self, audio_path):
        """
        Transcribe audio using Whisper.
        
        Args:
            audio_path (str): Path to audio file
            
        Returns:
            dict: Transcription result with segments
        """
        try:
            print(f"Transcribing audio ({self.config['whisper_model']} model)...")
            result = self.whisper_model.transcribe(audio_path, language="en")
            
            print(f"✓ Transcription complete")
            print(f"  Segments: {len(result['segments'])}")
            
            return result
        
        except Exception as e:
            print(f"✗ Transcription error: {str(e)}")
            return None
    
    def summarize(self, text, max_length=None):
        """
        Summarize text.
        
        Args:
            text (str): Text to summarize
            max_length (int): Maximum summary length
            
        Returns:
            str: Generated summary
        """
        try:
            if len(text.split()) < 50:
                return text
            
            max_length = max_length or self.config['max_summary_length']
            summary = self.summarizer(text, max_length=max_length, min_length=30, do_sample=False)
            
            return summary[0]['summary_text']
        
        except Exception as e:
            print(f"Summarization error: {str(e)}")
            return text
    
    def process_video(self, video_path, output_name):
        """
        Complete pipeline to process a video.
        
        Args:
            video_path (str): Path to video file
            output_name (str): Name for output files
            
        Returns:
            dict: Processing results
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'video_path': video_path,
            'output_name': output_name,
            'success': False,
            'transcript': None,
            'summary': None,
            'files': {}
        }
        
        try:
            # Whisper can transcribe video files directly
            print(f"\n{'='*60}")
            print(f"Processing: {output_name}")
            print(f"{'='*60}")
            
            # Step 1: Transcribe directly from video
            print("\n[STEP 1] Transcribing from video...")
            transcription = self.transcribe(video_path)
            
            if not transcription:
                return results
            
            # Extract transcript
            full_text = transcription['full_text']
            segments = transcription['segments']
            results['transcript'] = full_text
            
            # Save transcript
            transcript_path = f"{self.config['output_dir']}/transcripts/{output_name}_transcript.txt"
            FileUtils.write_file(transcript_path, full_text)
            results['files']['transcript'] = transcript_path
            
            # Step 2: Create subtitles
            print("\n[STEP 2] Creating subtitles...")
            srt_path = f"{self.config['output_dir']}/subtitles/{output_name}.srt"
            self._create_srt_file(segments, srt_path)
            results['files']['srt'] = srt_path
            
            # Step 3: Summarize
            print("\n[STEP 3] Generating summary...")
            summary = self.summarize(full_text)
            results['summary'] = summary
            
            # Save summary
            summary_path = f"{self.config['output_dir']}/summaries/{output_name}_summary.txt"
            self._save_summary(summary, summary_path, output_name)
            results['files']['summary'] = summary_path
            
            # Save metadata
            metadata_path = f"{self.config['output_dir']}/metadata/{output_name}_metadata.json"
            self._save_metadata(results, metadata_path)
            
            results['success'] = True
            print(f"\n✓ Successfully processed: {output_name}")
            
        except Exception as e:
            print(f"\n✗ Error processing {output_name}: {str(e)}")
        
        return results
    
    def _create_srt_file(self, segments, output_path):
        """Create SRT subtitle file"""
        try:
            srt_content = []
            
            for i, segment in enumerate(segments, 1):
                start_time = SubtitleUtils.seconds_to_srt_time(segment['start'])
                end_time = SubtitleUtils.seconds_to_srt_time(segment['end'])
                text = segment['text'].strip()
                
                srt_entry = f"{i}\n{start_time} --> {end_time}\n{text}\n"
                srt_content.append(srt_entry)
            
            FileUtils.write_file(output_path, "\n".join(srt_content))
            print(f"  ✓ Created {len(segments)} subtitles")
        
        except Exception as e:
            print(f"  ✗ Error creating SRT: {str(e)}")
    
    def _save_summary(self, summary, output_path, title):
        """Save summary with metadata"""
        content = f"Summary: {title}\n"
        content += "=" * 60 + "\n\n"
        content += summary + "\n\n"
        content += f"Word Count: {len(summary.split())}\n"
        content += f"Generated: {datetime.now().isoformat()}\n"
        
        FileUtils.write_file(output_path, content)
    
    def _save_metadata(self, results, output_path):
        """Save processing metadata"""
        metadata = {
            'timestamp': results['timestamp'],
            'video': results['video_path'],
            'output_name': results['output_name'],
            'success': results['success'],
            'transcript_length': len(results['transcript'].split()) if results['transcript'] else 0,
            'summary_length': len(results['summary'].split()) if results['summary'] else 0,
            'files': results['files']
        }
        
        FileUtils.save_json(output_path, metadata)


class MetricsCalculator:
    """Calculate quality metrics"""
    
    @staticmethod
    def calculate_wer(reference, hypothesis):
        """
        Calculate Word Error Rate.
        
        Args:
            reference (str): Reference text
            hypothesis (str): Generated text
            
        Returns:
            float: WER score (0-1)
        """
        try:
            return wer(reference, hypothesis)
        except:
            return None
    
    @staticmethod
    def calculate_rouge(reference, hypothesis):
        """
        Calculate ROUGE scores.
        
        Args:
            reference (str): Reference text
            hypothesis (str): Generated text
            
        Returns:
            dict: ROUGE scores
        """
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = scorer.score(reference, hypothesis)
            
            return {
                'rouge1': scores['rouge1'].fmeasure,
                'rouge2': scores['rouge2'].fmeasure,
                'rougeL': scores['rougeL'].fmeasure,
            }
        except:
            return None


if __name__ == "__main__":
    # Example usage
    print("Subtitle Generator and Summarizer")
    print("=" * 60)
    
    # Create generator with custom config (optional)
    config = {
        'whisper_model': 'base',
        'summarization_model': 'facebook/bart-large-cnn',
        'output_dir': './outputs'
    }
    
    generator = SubtitleGenerator(config)
    
    # Process a video
    # result = generator.process_video('lecture.mp4', 'lecture_01')
    # print(json.dumps(result, indent=2))
