"""
Utility functions for samplers.
"""
import os
import re
import jax
import jax.numpy as jnp


def get_slurm_error_file(output_dir, event_name, sampler_name):
    """
    Get SLURM error file path if running in a SLURM job.
    
    Parameters
    ----------
    output_dir : str
        Output directory where error files are stored
    event_name : str
        Name of the event being processed
    sampler_name : str
        Name of the sampler (e.g., 'flowmc', 'blackjax_smc')
        
    Returns
    -------
    str or None
        Path to SLURM error file if SLURM_JOB_ID is set, None otherwise
    """
    array_job_id = os.environ.get('SLURM_ARRAY_JOB_ID', None)
    array_task_id = os.environ.get('SLURM_ARRAY_TASK_ID', None)
    if array_job_id and array_task_id:
        # template.sh uses --error={LOG_DIR}/%A_%a.err
        # LOG_DIR is one level above the per-event output_dir (sibling "slurm_logs")
        log_dir = os.path.join(os.path.dirname(output_dir), "slurm_logs")
        return os.path.join(log_dir, f"{array_job_id}_{array_task_id}.err")
    return None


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
        
        # Pattern 1: XLA rematerialisation warning (classic OOM during execution)
        # "Can't reduce memory use below X bytes...only reduced to Y bytes"
        xla_rematl_pattern = r"Can't reduce memory use below .+?\((\d+) bytes\).+?only reduced to .+?\((\d+) bytes\)"
        rematl_matches = re.findall(xla_rematl_pattern, stderr_content, re.DOTALL)
        if rematl_matches:
            last_match = rematl_matches[-1]
            min_required_bytes = int(last_match[0])
            attempted_bytes = int(last_match[1])
            if debug:
                print(f"DEBUG: Found rematerialisation OOM pattern ({len(rematl_matches)} match(es))")
            return (min_required_bytes, attempted_bytes)

        # Pattern 2: XLA HLO schedule warning (OOM during JIT compilation / autotuning)
        # "The byte size of input/output arguments (X) exceeds the base limit (Y)."
        # attempted_bytes = total I/O buffer required; min_required_bytes = GPU base limit.
        hlo_pattern = r"byte size of input/output arguments \((\d+)\) exceeds the base limit \((\d+)\)"
        hlo_matches = re.findall(hlo_pattern, stderr_content)
        if hlo_matches:
            # All occurrences report the same limit; take the last (most recent compilation)
            last_match = hlo_matches[-1]
            attempted_bytes = int(last_match[0])
            min_required_bytes = int(last_match[1])
            if debug:
                print(f"DEBUG: Found HLO schedule OOM pattern ({len(hlo_matches)} match(es))")
                print(f"DEBUG: Total I/O buffer: {attempted_bytes:.2e} bytes, base limit: {min_required_bytes:.2e} bytes")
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


def evaluate_likelihood_batched(
    samples,
    likelihood,
    initial_batch_size,
    slurm_error_file=None,
    max_retries=5,
    context="",
):
    """
    Evaluate likelihood for samples in batches with OOM protection.
    
    This is a general-purpose utility for batch likelihood evaluation that can be
    used by any sampler. It automatically handles memory errors by reducing batch
    size and retrying.
    
    Parameters
    ----------
    samples : dict
        Dictionary of sample arrays (already transformed for likelihood evaluation)
    likelihood : object
        Likelihood object with evaluate method
    initial_batch_size : int
        Initial batch size for evaluation
    slurm_error_file : str, optional
        Path to SLURM error file for extracting memory info (default: None)
    max_retries : int, optional
        Maximum number of OOM retry attempts (default: 5)
    context : str, optional
        Context string for error messages (e.g., "IN INITIALIZATION")
        
    Returns
    -------
    jax.Array
        Array of log-likelihood values for all samples
        
    Raises
    ------
    RuntimeError
        If likelihood evaluation fails after max_retries
    """
    n_samples = len(next(iter(samples.values())))
    batch_size = initial_batch_size
    logL = None  # Initialize to avoid unbound variable error
    
    for retry_count in range(max_retries + 1):
        try:
            # Batch evaluation
            n_batches = (n_samples + batch_size - 1) // batch_size
            logL_batches = []
            
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)
                batch_samples = {key: samples[key][start_idx:end_idx] for key in samples.keys()}
                
                batch_logL = jax.vmap(likelihood.evaluate)(batch_samples, {})
                logL_batches.append(batch_logL)
            
            logL = jnp.concatenate(logL_batches)
            print(f"Likelihood evaluation successful (batch size: {batch_size})")
            break
                
        except (jax.errors.JaxRuntimeError, ValueError) as e:
            error_msg = str(e)
            
            # Check if this is an OOM error
            if "RESOURCE_EXHAUSTED" in error_msg or "Out of memory" in error_msg:
                # Extract XLA memory info from SLURM error file
                memory_info = extract_xla_memory_info(slurm_error_file, debug=True)
                
                if memory_info and retry_count < max_retries:
                    min_required_bytes, attempted_bytes = memory_info
                    old_batch_size = batch_size
                    batch_size = calculate_reduced_batch_size(
                        min_required_bytes, attempted_bytes, batch_size
                    )
                    
                    print_oom_retry_info(
                        retry_count, max_retries, min_required_bytes, attempted_bytes,
                        old_batch_size, batch_size, context=context
                    )
                    continue
                else:
                    # Could not extract memory info or max retries exceeded
                    print_oom_failure_info(retry_count, max_retries, slurm_error_file, context=f"({context})" if context else "")
                    raise
            else:
                # Not an OOM error, re-raise immediately
                raise
    
    # Ensure we got results
    if logL is None:
        raise RuntimeError("Likelihood evaluation failed")
    
    return logL
