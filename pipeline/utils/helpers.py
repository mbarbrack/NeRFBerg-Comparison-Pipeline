"""
================================================================================
Helper Functions
================================================================================

Common utility functions shared across pipeline scripts.
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional, List, Tuple


def run_command(command: str, description: str, exit_on_error: bool = True) -> Tuple[int, str, str]:
    """
    Execute a shell command with logging and error handling.
    
    Args:
        command: Shell command string to execute
        description: Human-readable description of what this command does
        exit_on_error: If True, exit program on non-zero return code
        
    Returns:
        Tuple of (return_code, stdout, stderr)
    """
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Running: {command}\n")

    result = subprocess.run(
        command, 
        shell=True, 
        capture_output=False,  # Let output stream to terminal
        text=True
    )

    if result.returncode != 0:
        print(f"\n❌ ERROR: {description} failed with return code {result.returncode}")
        if exit_on_error:
            sys.exit(1)
    else:
        print(f"\n✅ {description} completed successfully!")
    
    return result.returncode, "", ""


def check_nerfstudio() -> bool:
    from pathlib import Path
    ns_train = Path("/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/.conda/envs/nerfstudio/bin/ns-train")
    if not ns_train.exists():
        print("❌ ERROR: nerfstudio not found.")
        print("   Make sure you have activated the nerfstudio conda environment:")
        print("   conda activate nerfstudio")
        return False
    print("✅ Nerfstudio found")
    return True



def check_colmap() -> bool:
    """
    Check if COLMAP is available in the current environment.
    
    Returns:        True if COLMAP is available
    """
    result = subprocess.run("colmap -h", shell=True, capture_output=True)
    if result.returncode != 0:
        print("⚠️  WARNING: COLMAP not found in PATH.")
        print("   Install via: conda install -c conda-forge colmap")
        return False
    print("✅ COLMAP found")
    return True


def check_environment(require_colmap: bool = True) -> bool:
    """
    Verify that required tools are available.
    
    Args:
        require_colmap: Whether COLMAP is required (not needed for export/compare)
        
    Returns:
        True if all required tools are available
    """
    print("\n" + "="*60)
    print("CHECKING ENVIRONMENT")
    print("="*60)
    
    if not check_nerfstudio():
        return False
    
    if require_colmap:
        check_colmap()  # Warning only, don't fail
    
    return True


def detect_input_type(input_path: str) -> str:
    """
    Determine if input is a video file or directory of images.
    
    Args:
        input_path: Path to input data
        
    Returns:
        'video' if input is a video file
        'images' if input is a directory
        
    Raises:
        SystemExit: If path doesn't exist or is unsupported format
    """
    path = Path(input_path)

    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}

    if path.is_file() and path.suffix.lower() in video_extensions:
        return 'video'
    elif path.is_dir():
        return 'images'
    elif path.is_file():
        print(f"❌ ERROR: Unsupported file type: {path.suffix}")
        sys.exit(1)
    else:
        print(f"❌ ERROR: Input path does not exist: {input_path}")
        sys.exit(1)


def find_config_file(data_dir: str) -> Optional[Path]:
    """
    Find the most recent config.yml in the outputs directory.
    
    Args:
        data_dir: Base project directory containing 'outputs' folder
        
    Returns:
        Path to the most recently modified config.yml, or None if not found
    """
    outputs_dir = Path(data_dir) / "outputs"
    
    if not outputs_dir.exists():
        print(f"❌ ERROR: No outputs directory found at {outputs_dir}")
        return None
    
    # Find all config.yml files recursively
    configs = list(outputs_dir.rglob("config.yml"))
    
    if not configs:
        print(f"❌ ERROR: No config.yml found in {outputs_dir}")
        return None
    
    # Sort by modification time, get most recent
    latest = max(configs, key=lambda p: p.stat().st_mtime)
    print(f"✅ Found config: {latest}")
    return latest


def find_exported_files(export_dir: str, extensions: List[str] = None) -> List[Path]:
    """
    Find exported files in a directory.
    
    Args:
        export_dir: Directory to search
        extensions: List of extensions to look for (default: ['.ply', '.obj'])
        
    Returns:
        List of matching file paths
    """
    if extensions is None:
        extensions = ['.ply', '.obj', '.stl']
    
    export_path = Path(export_dir)
    if not export_path.exists():
        return []
    
    files = []
    for ext in extensions:
        files.extend(export_path.glob(f"*{ext}"))
    
    return sorted(files)


def print_banner(title: str) -> None:
    """Print a formatted banner."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}\n")


def print_success(message: str) -> None:
    """Print a success message."""
    print(f"✅ {message}")


def print_error(message: str) -> None:
    """Print an error message."""
    print(f"❌ {message}")


def print_warning(message: str) -> None:
    """Print a warning message."""
    print(f"⚠️  {message}")
