#!/usr/bin/env python3
"""
STAGE 2: NeRF Training

Train a NeRF model on processed data.

AVAILABLE MODELS:
    nerfacto        : Default, good balance of speed/quality (RECOMMENDED)
    nerfacto-big    : Larger model, better quality, slower
    nerfacto-huge   : Largest model, best quality, slowest
    splatfacto      : Gaussian splatting (very fast rendering)
    splatfacto-big  : Larger gaussian splatting
    instant-ngp     : Very fast training
    tensorf         : Tensor factorization approach
    vanilla-nerf    : Original NeRF (slow, for comparison only)

USAGE:
    # Basic training with nerfacto (default)
    python 02_train.py --data /path/to/processed_data
    
    # Use a different model
    python 02_train.py --data /path/to/processed_data --model splatfacto
    
    # Custom training iterations
    python 02_train.py --data /path/to/processed_data \
        --train-args "--max-num-iterations 50000"

OUTPUT:
    Creates outputs/ directory inside data_dir containing:
        - <model>/<timestamp>/     : Training run directory
            - config.yml           : Model configuration (needed for export)
            - nerfstudio_models/   : Saved checkpoints
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.helpers import (
    run_command,
    check_environment,
    print_banner,
    print_success,
    print_error,
)


# Available model types
MODELS = [
    "nerfacto",
    "nerfacto-big", 
    "nerfacto-huge",
    "splatfacto",
    "splatfacto-big",
    "instant-ngp",
    "instant-ngp-bounded",
    "tensorf",
    "vanilla-nerf",
]


def train_model(data_dir: str, model_type: str = "nerfacto", extra_args: str = "") -> bool:
    """
    Train a NeRF model on the processed data.
    
    Args:
        data_dir: Directory containing processed data (from stage 1)
        model_type: Which NeRF architecture to train
        extra_args: Additional arguments to pass to ns-train
        
    Returns:
        True if successful, False otherwise
    """
    # Build command
    output_dir = str(Path(data_dir) / "outputs")
    command = f'ns-train {model_type} --output-dir "{output_dir}" --experiment-name "" --data "{data_dir}"'
    
    if extra_args:
        command += f" {extra_args}"

    # Run training
    returncode, _, _ = run_command(command, f"Training {model_type} model")
    
    return returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: Train a NeRF model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train with default nerfacto
    python 02_train.py --data /projects/my_scene
    
    # Train with gaussian splatting (faster rendering)
    python 02_train.py --data /projects/my_scene --model splatfacto
    
    # Train with more iterations
    python 02_train.py --data /projects/my_scene \\
        --train-args "--max-num-iterations 50000"
    
    # Train nerfacto-big for higher quality
    python 02_train.py --data /projects/my_scene --model nerfacto-big

Model Recommendations:
    - General use:     nerfacto (default)
    - Higher quality:  nerfacto-big or nerfacto-huge
    - Fast rendering:  splatfacto
    - Fast training:   instant-ngp
        """
    )
    
    parser.add_argument("--data", "-d", type=str, required=True,
                        help="Path to processed data directory (from stage 1)")
    parser.add_argument("--model", "-m", type=str, default="nerfacto",
                        choices=MODELS,
                        help="Model type to train (default: nerfacto)")
    parser.add_argument("--train-args", type=str, default="",
                        help="Extra arguments for ns-train")
    
    args = parser.parse_args()
    
    # Validate data directory exists
    data_dir = Path(args.data)
    if not data_dir.exists():
        print_error(f"Data directory does not exist: {data_dir}")
        sys.exit(1)
    
    # Check for transforms.json (indicates processing was done)
    transforms_file = data_dir / "transforms.json"
    if not transforms_file.exists():
        print_error(f"No transforms.json found in {data_dir}")
        print("Make sure you ran 01_process.py first")
        sys.exit(1)
    
    # Print banner
    print_banner("STAGE 2: NERF TRAINING")
    
    # Check environment
    if not check_environment(require_colmap=False):
        sys.exit(1)
    
    # Print configuration
    print(f"Data directory: {data_dir}")
    print(f"Model type:     {args.model}")
    if args.train_args:
        print(f"Extra args:     {args.train_args}")
    
    # Run training
    success = train_model(str(data_dir), args.model, args.train_args)
    
    if success:
        print_banner("STAGE 2 COMPLETE")
        print_success(f"Model trained successfully!")
        print(f"Outputs saved to: {data_dir / 'outputs'}")
        print(f"\nNext step:")
        print(f"  python 03_export.py --data {data_dir}")
        print(f"\nTo view in browser:")
        print(f"  ns-viewer --load-config {data_dir}/outputs/<model>/<timestamp>/config.yml")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
