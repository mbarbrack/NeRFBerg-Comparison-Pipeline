"""
================================================================================
Configuration Management
================================================================================

Centralized configuration for the NeRF pipeline.
Supports loading from YAML, JSON, or command line arguments.

Usage:
    from utils.config import PipelineConfig
    
    # Load from file
    config = PipelineConfig.from_yaml("configs/my_project.yaml")
    
    # Or create directly
    config = PipelineConfig(
        project_name="iceberg_001",
        input_path="/data/images",
        output_dir="/projects"
    )
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class PipelineConfig:
    """
    Configuration for the entire NeRF pipeline.
    
    Attributes:
        project_name: Name for this project (used for directory naming)
        input_path: Path to input images folder or video file
        output_dir: Base directory for all outputs
        
        # Processing options
        input_type: 'images' or 'video' (auto-detected if not specified)
        process_args: Extra arguments for ns-process-data
        
        # Training options
        model_type: NeRF model architecture
        train_args: Extra arguments for ns-train
        
        # Export options
        export_types: List of export formats
        export_args: Extra arguments for ns-export
        num_points: Number of points for pointcloud export
        mesh_resolution: Resolution for mesh exports
        
        # Comparison options (COLMAP dense vs NeRF)
        colmap_dense_path: Path to COLMAP dense reconstruction (auto-detected if None)
        nerf_export_path: Path to NeRF export file (auto-detected if None)
        compare_threshold: Distance threshold for agreement scoring
        compare_align: Whether to apply ICP alignment before comparison
    """
    
    # Project identification
    project_name: str = "unnamed_project"
    input_path: Optional[str] = None
    output_dir: str = "/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/projects"
    
    # Processing options
    input_type: Optional[str] = None  # 'images' or 'video', auto-detected if None
    process_args: str = ""
    
    # Training options
    model_type: str = "nerfacto"
    train_args: str = ""
    max_iterations: Optional[int] = None
    
    # Export options
    export_types: List[str] = field(default_factory=lambda: ["pointcloud"])
    export_args: str = ""
    num_points: int = 100000
    mesh_resolution: int = 256
    
    # Comparison options (COLMAP dense vs NeRF)
    colmap_dense_path: Optional[str] = None  # Auto-detected if None
    nerf_export_path: Optional[str] = None   # Auto-detected if None
    compare_threshold: float = 0.05          # Distance threshold for agreement
    compare_align: bool = False              # Apply ICP alignment
    
    # Legacy support (deprecated, kept for backwards compatibility)
    reference_path: Optional[str] = None  # Deprecated: use colmap_dense_path
    
    # Computed paths (set by post_init)
    data_dir: str = field(init=False)
    exports_dir: str = field(init=False)
    metrics_path: str = field(init=False)
    
    def __post_init__(self):
        """Compute derived paths after initialization."""
        self.data_dir = str(Path(self.output_dir) / self.project_name)
        self.exports_dir = str(Path(self.data_dir) / "exports")
        self.metrics_path = str(Path(self.exports_dir) / "comparison_metrics.json")
        
        # Handle legacy reference_path -> colmap_dense_path migration
        if self.reference_path and not self.colmap_dense_path:
            self.colmap_dense_path = self.reference_path
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """Load configuration from YAML file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML required: pip install pyyaml")
        
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_path: str) -> "PipelineConfig":
        """Load configuration from JSON file."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        return cls(**data)
    
    def to_yaml(self, yaml_path: str) -> None:
        """Save configuration to YAML file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML required: pip install pyyaml")
        
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
    
    def to_json(self, json_path: str) -> None:
        """Save configuration to JSON file."""
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    def validate(self) -> List[str]:
        """
        Validate configuration and return list of errors.
        
        Returns:
            List of error messages (empty if valid)
        """
        errors = []
        
        # Check input path exists (if specified)
        if self.input_path and not Path(self.input_path).exists():
            errors.append(f"Input path does not exist: {self.input_path}")
        
        # Check COLMAP dense path exists (if specified)
        if self.colmap_dense_path and not Path(self.colmap_dense_path).exists():
            errors.append(f"COLMAP dense path does not exist: {self.colmap_dense_path}")
        
        # Check NeRF export path exists (if specified)
        if self.nerf_export_path and not Path(self.nerf_export_path).exists():
            errors.append(f"NeRF export path does not exist: {self.nerf_export_path}")
        
        # Validate model type
        valid_models = [
            "nerfacto", "nerfacto-big", "nerfacto-huge",
            "splatfacto", "splatfacto-big",
            "instant-ngp", "instant-ngp-bounded",
            "tensorf", "vanilla-nerf"
        ]
        if self.model_type not in valid_models:
            errors.append(f"Invalid model type: {self.model_type}. Must be one of {valid_models}")
        
        # Validate export types
        valid_exports = ["pointcloud", "tsdf", "poisson", "marching-cubes", "gaussian-splat"]
        for et in self.export_types:
            if et not in valid_exports:
                errors.append(f"Invalid export type: {et}. Must be one of {valid_exports}")
        
        return errors
    
    def print_summary(self) -> None:
        """Print a formatted summary of the configuration."""
        print(f"""
{'='*60}
PIPELINE CONFIGURATION
{'='*60}
Project:        {self.project_name}
Input:          {self.input_path or 'Not specified'}
Output Dir:     {self.output_dir}
Data Dir:       {self.data_dir}

Model:          {self.model_type}
Export Types:   {', '.join(self.export_types)}
Num Points:     {self.num_points:,}

Comparison:
  COLMAP Dense: {self.colmap_dense_path or 'Auto-detect'}
  NeRF Export:  {self.nerf_export_path or 'Auto-detect'}
  Threshold:    {self.compare_threshold}
  ICP Align:    {self.compare_align}
{'='*60}
""")


# Default paths for Unity HPC
UNITY_DEFAULTS = {
    "output_dir": "/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/nerfstudio_projects",
    "model_type": "nerfacto",
    "num_points": 100000,
}


def get_unity_config(project_name: str, input_path: str, **kwargs) -> PipelineConfig:
    """
    Create a configuration with Unity HPC defaults.
    
    Args:
        project_name: Name for this project
        input_path: Path to input data
        **kwargs: Override any default settings
        
    Returns:
        PipelineConfig with Unity defaults
    """
    settings = {**UNITY_DEFAULTS, **kwargs}
    return PipelineConfig(
        project_name=project_name,
        input_path=input_path,
        **settings
    )
