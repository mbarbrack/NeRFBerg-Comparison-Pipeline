#!/usr/bin/env python3
"""
STAGE 1: COLMAP Processing

Runs COLMAP to extract camera poses from images or video.

This script uses nerfstudio's ns-process-data command which:
    - Extracts frames from video (if video input)
    - Runs COLMAP feature extraction
    - Runs COLMAP feature matching
    - Runs COLMAP sparse reconstruction
    - Converts output to nerfstudio format

USAGE:
    # Process images
    python 01_process.py --input /path/to/images --output /path/to/output --name my_scene

    # Process video
    python 01_process.py --input /path/to/video.mp4 --output /path/to/output --name my_scene

    # With extra COLMAP arguments
    python 01_process.py --input /path/to/images --name my_scene \
        --process-args "--num-frames-target 300"

OUTPUT:
    Creates a directory structure at <output>/<name>/ containing:
        - images/           : Input images (or extracted video frames)
        - transforms.json   : Camera poses in nerfstudio format
        - colmap/          : Raw COLMAP output (sparse reconstruction)

NOTE ON MASKS:
    ns-process-data does not support per-frame masks. To use Liam's
    preprocessed masks, stage 01 would need to call COLMAP directly
    (planned future refactor before full dataset runs).
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.helpers import (
    run_command,
    check_environment,
    detect_input_type,
    print_banner,
    print_success,
)


def process_data(input_path: str, output_dir: str, input_type: str, extra_args: str = "") -> bool:
    """
    Run ns-process-data to extract camera poses with COLMAP.

    Args:
        input_path: Path to input images folder or video file
        output_dir: Directory to save processed data
        input_type: Either 'video' or 'images'
        extra_args: Additional arguments to pass to ns-process-data

    Returns:
        True if successful, False otherwise
    """
    command = f'ns-process-data {input_type} --data "{input_path}" --output-dir "{output_dir}"'

    if extra_args:
        command += f" {extra_args}"

    returncode, _, _ = run_command(command, f"Processing {input_type} with COLMAP")

    return returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Process images/video with COLMAP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process a folder of images
    python 01_process.py --input /data/my_images --name my_scene

    # Process a video file
    python 01_process.py --input /data/video.mp4 --name my_scene

    # Limit number of frames extracted from video
    python 01_process.py --input /data/video.mp4 --name my_scene \\
        --process-args "--num-frames-target 300"

    # Custom output directory
    python 01_process.py --input /data/images --name my_scene \\
        --output /custom/output/path
        """
    )

    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Path to input images folder or video file")
    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output directory")
    parser.add_argument("--name", "-n", type=str,
                        help="Project name (default: timestamp)")
    parser.add_argument("--process-args", type=str, default="",
                        help="Extra arguments for ns-process-data")

    args = parser.parse_args()

    if not args.name:
        args.name = datetime.now().strftime("%Y%m%d_%H%M%S")

    data_dir = Path(args.output) / args.name

    print_banner("STAGE 1: COLMAP PROCESSING")

    if not check_environment(require_colmap=True):
        sys.exit(1)

    input_type = detect_input_type(args.input)

    print(f"Project name:  {args.name}")
    print(f"Input:         {args.input}")
    print(f"Input type:    {input_type}")
    print(f"Output:        {data_dir}")
    if args.process_args:
        print(f"Extra args:    {args.process_args}")

    data_dir.mkdir(parents=True, exist_ok=True)

    success = process_data(args.input, str(data_dir), input_type, args.process_args)

    if success:
        print_banner("STAGE 1 COMPLETE")
        print_success(f"Processed data saved to: {data_dir}")
        print(f"\nNext step:")
        print(f"  python 02_train.py --data {data_dir}")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()