"""
Utility functions for samplers.
"""
import os
import re


def extract_xla_memory_info(slurm_error_file, debug=False, max_attempts=3, delay=0.5):
    """
    Extract XLA memory information from SLURM error file.
    
    Parameters
    ----------
    slurm_error_file : str
        Path to SLURM error file
    debug : bool, optional
        If True, print the error file contents for debugging
    max_attempts : int, optional
        Maximum number of attempts to read and parse the file (default: 3)
    delay : float, optional
        Delay in seconds between attempts (default: 0.5)
        
    Returns
    -------
    tuple or None
        (min_required_bytes, attempted_bytes) if found, None otherwise
    """
    import time
    
    if not slurm_error_file or not os.path.exists(slurm_error_file):
        return None
    
    # Try multiple times in case file is still being written
    for attempt in range(max_attempts):
        try:
            with open(slurm_error_file, 'r') as f:
                stderr_content = f.read()
        except Exception as e:
            if debug:
                print(f"Error reading file (attempt {attempt + 1}/{max_attempts}): {e}")
            if attempt < max_attempts - 1:
                time.sleep(delay)
                continue
            return None
        
        if debug and attempt == 0:
            print(f"\n{'='*70}")
            print(f"DEBUG: Contents of {slurm_error_file}")
            print(f"{'='*70}")
            print(f"File size: {len(stderr_content)} bytes")
            print(f"Last 2000 characters:")
            print(stderr_content[-2000:])
            print(f"{'='*70}\n")
        
        # Extract XLA memory warning: "Can't reduce memory use below X bytes...only reduced to Y bytes"
        # Pattern handles both "by rematerialization; only" and "...only" variations
        # Use findall to get all matches, then take the last one (most recent)
        xla_pattern = r"Can't reduce memory use below .+?\((\d+) bytes\).+?only reduced to .+?\((\d+) bytes\)"
        matches = re.findall(xla_pattern, stderr_content, re.DOTALL)
        
        if matches:
            # Take the last match (most recent OOM warning)
            last_match = matches[-1]
            min_required_bytes = int(last_match[0])
            attempted_bytes = int(last_match[1])
            if debug:
                print(f"DEBUG: Successfully extracted memory info on attempt {attempt + 1}")
                print(f"DEBUG: Found {len(matches)} XLA warning(s), using most recent")
            return (min_required_bytes, attempted_bytes)
        
        # If no match found, wait and retry (file might still be flushing)
        if attempt < max_attempts - 1:
            if debug:
                print(f"DEBUG: No match found on attempt {attempt + 1}, retrying after {delay}s...")
            time.sleep(delay)
    
    return None


def calculate_reduced_batch_size(min_required_bytes, attempted_bytes, current_batch_size, safety_margin=1.10):
    """
    Calculate reduced batch size based on memory ratio.
    
    Parameters
    ----------
    min_required_bytes : int
        Minimum required memory in bytes
    attempted_bytes : int
        Attempted allocation in bytes
    current_batch_size : int
        Current batch size
    safety_margin : float, optional
        Safety margin multiplier (default: 1.10 for 10% margin)
        
    Returns
    -------
    int
        New reduced batch size (minimum 1)
    """
    memory_ratio = attempted_bytes / min_required_bytes
    reduction_factor = memory_ratio * safety_margin
    new_batch_size = max(1, int(current_batch_size / reduction_factor))
    return new_batch_size


def print_oom_retry_info(retry_count, max_retries, min_required_bytes, attempted_bytes, 
                         old_batch_size, new_batch_size, context=""):
    """
    Print formatted OOM retry information.
    
    Parameters
    ----------
    retry_count : int
        Current retry count
    max_retries : int
        Maximum number of retries
    min_required_bytes : int
        Minimum required memory in bytes
    attempted_bytes : int
        Attempted allocation in bytes
    old_batch_size : int
        Original batch size
    new_batch_size : int
        New reduced batch size
    context : str, optional
        Context string to add to error message (e.g., "IN LOG-LIKELIHOOD COMPUTATION")
    """
    memory_ratio = attempted_bytes / min_required_bytes
    
    context_str = f" {context}" if context else ""
    
    print(f"\n{'='*70}")
    print(f"OOM ERROR DETECTED{context_str} - Retry {retry_count + 1}/{max_retries}")
    print(f"{'='*70}")
    print(f"Minimum required memory: {min_required_bytes:.2e} bytes")
    print(f"Attempted allocation: {attempted_bytes:.2e} bytes")
    print(f"Memory ratio: {memory_ratio:.2f}x")
    print(f"Reducing batch size: {old_batch_size} -> {new_batch_size}")
    print(f"{'='*70}\n")


def print_oom_failure_info(retry_count, max_retries, slurm_error_file, context=""):
    """
    Print formatted OOM failure information when memory info cannot be extracted.
    
    Parameters
    ----------
    retry_count : int
        Current retry count
    max_retries : int
        Maximum number of retries
    slurm_error_file : str or None
        Path to SLURM error file
    context : str, optional
        Context string to add to error message (e.g., "(LOG-LIKELIHOOD)")
    """
    context_str = f" {context}" if context else ""
    
    if retry_count >= max_retries:
        print(f"\n{'='*70}")
        print(f"MAX RETRIES EXCEEDED{context_str} ({max_retries})")
        print(f"{'='*70}\n")
    else:
        print(f"\n{'='*70}")
        print(f"COULD NOT EXTRACT XLA MEMORY INFO{context_str}")
        print(f"{'='*70}")
        if slurm_error_file:
            print(f"SLURM error file: {slurm_error_file}")
            print(f"File exists: {os.path.exists(slurm_error_file)}")
        print(f"{'='*70}\n")
