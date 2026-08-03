"""
Utility Functions for Subtitle Generator and Summarizer
Provides helper functions for audio processing, text manipulation, and file I/O
"""

import os
import json
import re
from pathlib import Path
from datetime import timedelta
import numpy as np


class SubtitleUtils:
    """Utilities for subtitle file handling"""
    
    @staticmethod
    def seconds_to_srt_time(seconds):
        """
        Convert seconds to SRT timestamp format (HH:MM:SS,mmm).
        
        Args:
            seconds (float): Time in seconds
            
        Returns:
            str: SRT formatted timestamp
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    @staticmethod
    def srt_time_to_seconds(timestamp):
        """
        Convert SRT timestamp to seconds.
        
        Args:
            timestamp (str): SRT timestamp format (HH:MM:SS,mmm)
            
        Returns:
            float: Time in seconds
        """
        pattern = r'(\d{2}):(\d{2}):(\d{2}),(\d{3})'
        match = re.match(pattern, timestamp)
        
        if not match:
            raise ValueError(f"Invalid SRT timestamp format: {timestamp}")
        
        hours, minutes, seconds, millis = map(int, match.groups())
        total_seconds = hours * 3600 + minutes * 60 + seconds + millis / 1000
        
        return total_seconds
    
    @staticmethod
    def validate_srt_file(filepath):
        """
        Validate SRT file format.
        
        Args:
            filepath (str): Path to SRT file
            
        Returns:
            tuple: (is_valid, error_message)
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines:
                return False, "Empty file"
            
            i = 0
            subtitle_count = 0
            
            while i < len(lines):
                # Skip empty lines
                if lines[i].strip() == '':
                    i += 1
                    continue
                
                # Check for sequence number
                try:
                    int(lines[i].strip())
                except ValueError:
                    return False, f"Invalid sequence number at line {i+1}"
                
                # Check for timestamp
                i += 1
                if i >= len(lines):
                    return False, "Unexpected end of file"
                
                timestamp_line = lines[i].strip()
                if '-->' not in timestamp_line:
                    return False, f"Invalid timestamp at line {i+1}"
                
                # Verify timestamp format
                parts = timestamp_line.split('-->')
                if len(parts) != 2:
                    return False, f"Invalid timestamp format at line {i+1}"
                
                try:
                    SubtitleUtils.srt_time_to_seconds(parts[0].strip())
                    SubtitleUtils.srt_time_to_seconds(parts[1].strip())
                except ValueError as e:
                    return False, f"Invalid time format: {str(e)}"
                
                # Skip subtitle text
                i += 1
                while i < len(lines) and lines[i].strip() != '':
                    i += 1
                
                subtitle_count += 1
            
            return True, f"Valid SRT file with {subtitle_count} subtitles"
        
        except Exception as e:
            return False, f"Error reading file: {str(e)}"


class TextUtils:
    """Utilities for text processing"""
    
    @staticmethod
    def clean_text(text):
        """
        Clean text for processing.
        
        Args:
            text (str): Text to clean
            
        Returns:
            str: Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.!?,;:\'\"-]', '', text)
        return text.strip()
    
    @staticmethod
    def split_into_sentences(text):
        """
        Split text into sentences.
        
        Args:
            text (str): Text to split
            
        Returns:
            list: List of sentences
        """
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def get_word_count(text):
        """
        Get word count of text.
        
        Args:
            text (str): Text to count
            
        Returns:
            int: Number of words
        """
        return len(text.split())
    
    @staticmethod
    def truncate_text(text, max_length):
        """
        Truncate text to maximum length.
        
        Args:
            text (str): Text to truncate
            max_length (int): Maximum length in characters
            
        Returns:
            str: Truncated text
        """
        if len(text) <= max_length:
            return text
        
        truncated = text[:max_length].rsplit(' ', 1)[0]
        return truncated + '...'
    
    @staticmethod
    def wrap_text(text, max_width):
        """
        Wrap text to specified width.
        
        Args:
            text (str): Text to wrap
            max_width (int): Maximum line width
            
        Returns:
            str: Wrapped text
        """
        words = text.split()
        lines = []
        current_line = []
        
        for word in words:
            if sum(len(w) for w in current_line) + len(current_line) + len(word) <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        
        if current_line:
            lines.append(' '.join(current_line))
        
        return '\n'.join(lines)


class FileUtils:
    """Utilities for file operations"""
    
    @staticmethod
    def ensure_dir_exists(dirpath):
        """
        Ensure directory exists, create if not.
        
        Args:
            dirpath (str): Directory path
        """
        Path(dirpath).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def read_file(filepath, encoding='utf-8'):
        """
        Read file content.
        
        Args:
            filepath (str): Path to file
            encoding (str): File encoding
            
        Returns:
            str: File content
        """
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                return f.read()
        except Exception as e:
            raise IOError(f"Error reading file {filepath}: {str(e)}")
    
    @staticmethod
    def write_file(filepath, content, encoding='utf-8', append=False):
        """
        Write content to file.
        
        Args:
            filepath (str): Path to file
            content (str): Content to write
            encoding (str): File encoding
            append (bool): Append to file if True
        """
        try:
            mode = 'a' if append else 'w'
            with open(filepath, mode, encoding=encoding) as f:
                f.write(content)
        except Exception as e:
            raise IOError(f"Error writing file {filepath}: {str(e)}")
    
    @staticmethod
    def load_json(filepath):
        """
        Load JSON file.
        
        Args:
            filepath (str): Path to JSON file
            
        Returns:
            dict: Parsed JSON content
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            raise ValueError(f"Error loading JSON file {filepath}: {str(e)}")
    
    @staticmethod
    def save_json(filepath, data, indent=2):
        """
        Save data to JSON file.
        
        Args:
            filepath (str): Path to save JSON
            data (dict): Data to save
            indent (int): JSON indentation
        """
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=indent, ensure_ascii=False)
        except Exception as e:
            raise ValueError(f"Error saving JSON file {filepath}: {str(e)}")
    
    @staticmethod
    def get_file_size(filepath):
        """
        Get file size in bytes and human-readable format.
        
        Args:
            filepath (str): Path to file
            
        Returns:
            tuple: (bytes, human_readable)
        """
        try:
            size_bytes = os.path.getsize(filepath)
            
            for unit in ['B', 'KB', 'MB', 'GB']:
                if size_bytes < 1024:
                    return size_bytes, f"{size_bytes:.2f} {unit}"
                size_bytes /= 1024
            
            return size_bytes * 1024, f"{size_bytes:.2f} TB"
        except Exception as e:
            raise ValueError(f"Error getting file size: {str(e)}")


class AudioUtils:
    """Utilities for audio processing"""
    
    @staticmethod
    def get_audio_duration(audio_array, sample_rate):
        """
        Calculate audio duration.
        
        Args:
            audio_array: Audio data as numpy array
            sample_rate (int): Sample rate in Hz
            
        Returns:
            float: Duration in seconds
        """
        return len(audio_array) / sample_rate
    
    @staticmethod
    def format_duration(seconds):
        """
        Format duration to readable format.
        
        Args:
            seconds (float): Duration in seconds
            
        Returns:
            str: Formatted duration string
        """
        td = timedelta(seconds=seconds)
        return str(td).split('.')[0]  # Remove microseconds


class JSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for special types"""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


# Convenience imports
__all__ = [
    'SubtitleUtils',
    'TextUtils',
    'FileUtils',
    'AudioUtils',
    'JSONEncoder'
]
