#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Session Manager for Microplastic FTIR Classification
=====================================================

This module provides session management functionality including:
    - Interactive rerun prompts
    - Checkpoint saving and loading
    - Progress tracking across stages
    - Disconnection recovery
    - State persistence

The session manager ensures that long-running experiments can be:
    - Resumed after disconnection
    - Restarted from scratch when needed
    - Tracked for progress monitoring

Key Features:
    - Automatic checkpoint saving after each stage
    - Progress tracking with JSON metadata
    - Clear separation between 'rerun' and 'resume' modes
    - Graceful error handling and recovery
    - Compatible with Kaggle, Colab, and local environments

Usage:
------
    >>> from microplastic_ftir.config import Config
    >>> from microplastic_ftir.session_manager import SessionManager
    >>> 
    >>> config = Config()
    >>> session = SessionManager(config, rerun='ask')  # Will prompt user
    >>> 
    >>> # Check if a stage is completed
    >>> if not session.is_completed('data_loading'):
    ...     data = load_data()
    ...     session.save_checkpoint('data_loading', data)
    ...     session.mark_completed('data_loading')
    >>> else:
    ...     data = session.load_checkpoint('data_loading')

Author: Your Name
Date: 2024
"""

import os
import sys
import json
import shutil
import hashlib
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import traceback

# Conditional imports for serialization
try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from rich.console import Console
    from rich.prompt import Prompt, Confirm
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class StageStatus(Enum):
    """Status of a pipeline stage."""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class CheckpointType(Enum):
    """Type of checkpoint data."""
    PICKLE = "pickle"
    JOBLIB = "joblib"
    TORCH = "torch"
    JSON = "json"
    NUMPY = "numpy"


# Define all pipeline stages in order
PIPELINE_STAGES = [
    # Stage name, description, estimated time (minutes)
    ("data_loading", "Loading raw datasets", 5),
    ("data_harmonization", "Harmonizing spectra", 10),
    ("data_splitting", "Creating train/val/test splits", 2),
    ("preprocessing_ablation", "Preprocessing ablation study", 60),
    ("preprocessing_application", "Applying best preprocessing", 5),
    ("hyperparameter_tuning_traditional", "Tuning traditional ML models", 120),
    ("hyperparameter_tuning_deep_learning", "Tuning deep learning models", 180),
    ("model_training_traditional", "Training traditional ML models", 30),
    ("model_training_deep_learning", "Training deep learning models", 60),
    ("evaluation_standard", "Standard evaluation", 10),
    ("evaluation_lodo", "Leave-One-Dataset-Out evaluation", 60),
    ("evaluation_domain_shift", "Domain shift evaluation", 20),
    ("interpretation_shap", "SHAP analysis", 30),
    ("interpretation_attention", "Attention visualization", 10),
    ("interpretation_chemical", "Chemical mapping", 10),
    ("domain_adaptation", "Few-shot fine-tuning", 45),
    ("failure_analysis", "Failure mode analysis", 15),
    ("report_generation", "Generating final reports", 10),
]


# =============================================================================
# PROGRESS TRACKING
# =============================================================================

@dataclass
class StageInfo:
    """Information about a pipeline stage."""
    name: str
    description: str
    status: str = StageStatus.NOT_STARTED.value
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    error_message: Optional[str] = None
    checkpoint_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StageInfo':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class SessionProgress:
    """
    Tracks overall session progress.
    
    This is saved to a JSON file and used to track which stages
    have been completed across sessions.
    """
    session_id: str
    created_at: str
    last_updated: str
    environment: str
    config_hash: str
    rerun_mode: bool
    stages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    global_metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'session_id': self.session_id,
            'created_at': self.created_at,
            'last_updated': self.last_updated,
            'environment': self.environment,
            'config_hash': self.config_hash,
            'rerun_mode': self.rerun_mode,
            'stages': self.stages,
            'global_metadata': self.global_metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SessionProgress':
        """Create from dictionary."""
        return cls(**data)
    
    def save(self, filepath: Path):
        """Save progress to JSON file."""
        self.last_updated = datetime.now().isoformat()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, filepath: Path) -> 'SessionProgress':
        """Load progress from JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


# =============================================================================
# SESSION MANAGER
# =============================================================================

class SessionManager:
    """
    Manages experiment sessions with checkpoint and recovery support.
    
    The SessionManager handles:
        - Interactive prompts for rerun decisions
        - Checkpoint saving and loading
        - Progress tracking
        - State recovery after disconnection
        - Cleanup of old checkpoints
    
    Parameters
    ----------
    config : Config
        Configuration object with paths and settings.
    rerun : str
        Rerun mode: 'y' (yes), 'n' (no/resume), or 'ask' (prompt user).
    session_id : str, optional
        Custom session ID. If None, generated from timestamp.
    auto_save : bool
        Automatically save progress after each checkpoint.
    
    Attributes
    ----------
    config : Config
        Configuration object.
    rerun_mode : bool
        True if running fresh, False if resuming.
    session_id : str
        Unique session identifier.
    progress : SessionProgress
        Progress tracking object.
    checkpoints_dir : Path
        Directory for checkpoint files.
    
    Examples
    --------
    >>> from microplastic_ftir.config import Config
    >>> from microplastic_ftir.session_manager import SessionManager
    >>> 
    >>> config = Config()
    >>> session = SessionManager(config, rerun='ask')
    >>> 
    >>> # Use in a stage
    >>> with session.stage('data_loading') as stage:
    ...     if not stage.is_completed:
    ...         data = expensive_operation()
    ...         stage.save(data)
    ...     else:
    ...         data = stage.load()
    """
    
    def __init__(
        self,
        config: 'Config',
        rerun: str = 'ask',
        session_id: Optional[str] = None,
        auto_save: bool = True
    ):
        self.config = config
        self.auto_save = auto_save
        
        # Setup directories
        self.checkpoints_dir = config.CHECKPOINTS_DIR
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        
        # Progress file path
        self.progress_file = self.checkpoints_dir / 'progress.json'
        
        # Console for rich output
        self.console = Console() if HAS_RICH else None
        
        # Determine rerun mode
        self.rerun_mode = self._determine_rerun_mode(rerun)
        
        # Generate or load session ID
        if session_id is not None:
            self.session_id = session_id
        elif self.rerun_mode:
            self.session_id = self._generate_session_id()
        else:
            self.session_id = self._get_existing_session_id()
        
        # Initialize or load progress
        self._initialize_progress()
        
        # Print session info
        self._print_session_info()
    
    # =========================================================================
    # INITIALIZATION
    # =========================================================================
    
    def _determine_rerun_mode(self, rerun: str) -> bool:
        """
        Determine whether to rerun or resume.
        
        Parameters
        ----------
        rerun : str
            'y', 'n', or 'ask'
        
        Returns
        -------
        bool
            True if rerunning from scratch, False if resuming.
        """
        rerun = rerun.lower().strip()

        if rerun == 'ask' and not sys.stdin.isatty():
            # Default to 'y' (Fresh Start) for committed runs to ensure reproducibility
            print("Non-interactive mode detected. Defaulting to rerun='y'.")
            return True
        
        if rerun == 'y' or rerun == 'yes':
            return True
        elif rerun == 'n' or rerun == 'no':
            return False
        elif rerun == 'ask':
            return self._prompt_rerun()
        else:
            raise ValueError(
                f"Invalid rerun value: '{rerun}'. "
                f"Must be 'y', 'n', or 'ask'."
            )
    
    def _prompt_rerun(self) -> bool:
        """
        Interactively prompt user for rerun decision.
        
        Returns
        -------
        bool
            True if user wants to rerun, False to resume.
        """
        # Check if previous progress exists
        has_previous = self.progress_file.exists()
        
        if HAS_RICH and self.console:
            self._prompt_rerun_rich(has_previous)
        else:
            return self._prompt_rerun_simple(has_previous)
        
        return self._prompt_rerun_rich(has_previous)
    
    def _prompt_rerun_rich(self, has_previous: bool) -> bool:
        """Rich console prompt for rerun decision."""
        self.console.print()
        self.console.print(Panel(
            "[bold cyan]MICROPLASTIC FTIR CLASSIFICATION[/bold cyan]\n"
            "[dim]Session Management[/dim]",
            title="🔬 Welcome",
            border_style="blue"
        ))
        
        if has_previous:
            # Load and display previous progress
            try:
                prev_progress = SessionProgress.load(self.progress_file)
                completed = sum(
                    1 for s in prev_progress.stages.values()
                    if s.get('status') == StageStatus.COMPLETED.value
                )
                total = len(PIPELINE_STAGES)
                
                self.console.print()
                self.console.print(Panel(
                    f"[yellow]Previous session found![/yellow]\n\n"
                    f"Session ID: [cyan]{prev_progress.session_id}[/cyan]\n"
                    f"Started: [dim]{prev_progress.created_at}[/dim]\n"
                    f"Last updated: [dim]{prev_progress.last_updated}[/dim]\n"
                    f"Progress: [green]{completed}[/green]/[blue]{total}[/blue] stages completed",
                    title="📂 Previous Session",
                    border_style="yellow"
                ))
                
                # Show stage status
                self._display_stage_status(prev_progress)
                
            except Exception as e:
                self.console.print(f"[red]Error loading previous session: {e}[/red]")
                has_previous = False
        
        self.console.print()
        
        if has_previous:
            self.console.print("[bold]What would you like to do?[/bold]")
            self.console.print("  [cyan]y[/cyan] - Start fresh (delete all checkpoints)")
            self.console.print("  [cyan]n[/cyan] - Resume from last checkpoint")
            self.console.print()
            
            choice = Prompt.ask(
                "Rerun all experiments?",
                choices=["y", "n"],
                default="n"
            )
        else:
            self.console.print("[dim]No previous session found. Starting fresh.[/dim]")
            choice = "y"
        
        rerun = choice.lower() == 'y'
        
        if rerun:
            self.console.print()
            if has_previous:
                confirm = Confirm.ask(
                    "[yellow]⚠️  This will delete ALL previous checkpoints. Continue?[/yellow]",
                    default=False
                )
                if not confirm:
                    self.console.print("[green]Resuming previous session instead.[/green]")
                    return False
            
            self.console.print("[red]🗑️  Clearing previous checkpoints...[/red]")
            self._clear_checkpoints()
            self.console.print("[green]✓ Ready to start fresh![/green]")
        else:
            self.console.print("[green]📂 Resuming from previous checkpoint...[/green]")
        
        self.console.print()
        return rerun
    
    def _prompt_rerun_simple(self, has_previous: bool) -> bool:
        """Simple text prompt for rerun decision (fallback)."""
        print("\n" + "=" * 60)
        print("MICROPLASTIC FTIR CLASSIFICATION - Session Management")
        print("=" * 60)
        
        if has_previous:
            print("\n⚠️  Previous session found!")
            print("\nOptions:")
            print("  y - Start fresh (delete all checkpoints)")
            print("  n - Resume from last checkpoint")
            
            while True:
                choice = input("\nRerun all experiments? (y/n) [n]: ").strip().lower()
                if choice == '':
                    choice = 'n'
                if choice in ['y', 'n']:
                    break
                print("Invalid choice. Please enter 'y' or 'n'.")
        else:
            print("\nNo previous session found. Starting fresh.")
            choice = 'y'
        
        rerun = choice == 'y'
        
        if rerun and has_previous:
            confirm = input("This will delete ALL checkpoints. Continue? (y/n) [n]: ").strip().lower()
            if confirm != 'y':
                print("Resuming previous session instead.")
                return False
            
            print("Clearing previous checkpoints...")
            self._clear_checkpoints()
            print("Ready to start fresh!")
        elif not rerun:
            print("Resuming from previous checkpoint...")
        
        print()
        return rerun
    
    def _display_stage_status(self, progress: SessionProgress):
        """Display stage status table."""
        if not HAS_RICH:
            return
        
        table = Table(title="Stage Status", show_header=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Stage", style="cyan", width=35)
        table.add_column("Status", width=12)
        table.add_column("Duration", width=12)
        
        for i, (stage_name, description, _) in enumerate(PIPELINE_STAGES, 1):
            stage_info = progress.stages.get(stage_name, {})
            status = stage_info.get('status', StageStatus.NOT_STARTED.value)
            duration = stage_info.get('duration_seconds')
            
            # Status styling
            if status == StageStatus.COMPLETED.value:
                status_str = "[green]✓ Done[/green]"
            elif status == StageStatus.IN_PROGRESS.value:
                status_str = "[yellow]⏳ Running[/yellow]"
            elif status == StageStatus.FAILED.value:
                status_str = "[red]✗ Failed[/red]"
            elif status == StageStatus.SKIPPED.value:
                status_str = "[dim]○ Skipped[/dim]"
            else:
                status_str = "[dim]○ Pending[/dim]"
            
            # Duration formatting
            if duration:
                if duration < 60:
                    duration_str = f"{duration:.1f}s"
                elif duration < 3600:
                    duration_str = f"{duration/60:.1f}m"
                else:
                    duration_str = f"{duration/3600:.1f}h"
            else:
                duration_str = "-"
            
            table.add_row(str(i), description, status_str, duration_str)
        
        self.console.print(table)
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"session_{timestamp}"
    
    def _get_existing_session_id(self) -> str:
        """Get session ID from existing progress file."""
        if self.progress_file.exists():
            try:
                progress = SessionProgress.load(self.progress_file)
                return progress.session_id
            except Exception:
                pass
        return self._generate_session_id()
    
    def _compute_config_hash(self) -> str:
        """Compute hash of configuration for change detection."""
        config_str = json.dumps(self.config.to_dict(), sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()[:12]
    
    def _initialize_progress(self):
        """Initialize or load progress tracking."""
        config_hash = self._compute_config_hash()
        
        if self.rerun_mode or not self.progress_file.exists():
            # Create new progress
            self.progress = SessionProgress(
                session_id=self.session_id,
                created_at=datetime.now().isoformat(),
                last_updated=datetime.now().isoformat(),
                environment=self.config.environment,
                config_hash=config_hash,
                rerun_mode=self.rerun_mode,
                stages={},
                global_metadata={}
            )
            
            # Initialize all stages
            for stage_name, description, _ in PIPELINE_STAGES:
                self.progress.stages[stage_name] = StageInfo(
                    name=stage_name,
                    description=description
                ).to_dict()
            
            # Save initial progress
            self.progress.save(self.progress_file)
            
        else:
            # Load existing progress
            self.progress = SessionProgress.load(self.progress_file)
            
            # Check for configuration changes
            if self.progress.config_hash != config_hash:
                self._handle_config_change(config_hash)
    
    def _handle_config_change(self, new_hash: str):
        """Handle configuration changes between sessions."""
        if HAS_RICH and self.console:
            self.console.print(Panel(
                "[yellow]⚠️  Configuration has changed since last session![/yellow]\n\n"
                "Some checkpoints may be invalid. Consider rerunning.",
                title="Configuration Change Detected",
                border_style="yellow"
            ))
        else:
            print("\n⚠️  WARNING: Configuration has changed since last session!")
            print("Some checkpoints may be invalid. Consider rerunning.\n")
        
        # Update hash but keep progress
        self.progress.config_hash = new_hash
        self.progress.global_metadata['config_changed'] = True
        self.progress.global_metadata['config_changed_at'] = datetime.now().isoformat()
        self.progress.save(self.progress_file)
    
    def _clear_checkpoints(self):
        """Clear all checkpoint files and progress."""
        if self.checkpoints_dir.exists():
            for item in self.checkpoints_dir.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
    
    def _print_session_info(self):
        """Print session information."""
        if HAS_RICH and self.console:
            mode = "[red]Fresh Start[/red]" if self.rerun_mode else "[green]Resume[/green]"
            self.console.print(Panel(
                f"Session ID: [cyan]{self.session_id}[/cyan]\n"
                f"Mode: {mode}\n"
                f"Environment: [blue]{self.config.environment}[/blue]\n"
                f"Checkpoints: [dim]{self.checkpoints_dir}[/dim]",
                title="📋 Session Info",
                border_style="blue"
            ))
        else:
            mode = "Fresh Start" if self.rerun_mode else "Resume"
            print(f"\nSession ID: {self.session_id}")
            print(f"Mode: {mode}")
            print(f"Environment: {self.config.environment}")
            print(f"Checkpoints: {self.checkpoints_dir}\n")
    
    # =========================================================================
    # CHECKPOINT MANAGEMENT
    # =========================================================================
    
    def _get_checkpoint_path(
        self,
        name: str,
        checkpoint_type: CheckpointType = CheckpointType.JOBLIB
    ) -> Path:
        """Get the full path for a checkpoint file."""
        extensions = {
            CheckpointType.PICKLE: '.pkl',
            CheckpointType.JOBLIB: '.joblib',
            CheckpointType.TORCH: '.pt',
            CheckpointType.JSON: '.json',
            CheckpointType.NUMPY: '.npy',
        }
        ext = extensions.get(checkpoint_type, '.pkl')
        return self.checkpoints_dir / f"{name}{ext}"
    
    def save_checkpoint(
        self,
        name: str,
        data: Any,
        checkpoint_type: Optional[CheckpointType] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Save a checkpoint.
        
        Parameters
        ----------
        name : str
            Name of the checkpoint.
        data : Any
            Data to save.
        checkpoint_type : CheckpointType, optional
            Type of serialization. Auto-detected if None.
        metadata : dict, optional
            Additional metadata to store.
        
        Returns
        -------
        Path
            Path to the saved checkpoint file.
        """
        # Auto-detect checkpoint type
        if checkpoint_type is None:
            checkpoint_type = self._detect_checkpoint_type(data)
        
        filepath = self._get_checkpoint_path(name, checkpoint_type)
        
        # Create parent directory if needed
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save based on type
        if checkpoint_type == CheckpointType.JOBLIB and HAS_JOBLIB:
            joblib.dump(data, filepath)
        elif checkpoint_type == CheckpointType.TORCH and HAS_TORCH:
            torch.save(data, filepath)
        elif checkpoint_type == CheckpointType.JSON:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, default=str)
        elif checkpoint_type == CheckpointType.NUMPY:
            import numpy as np
            np.save(filepath, data)
        else:
            # Fallback to pickle
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
        
        # Update metadata
        if metadata:
            meta_path = filepath.with_suffix('.meta.json')
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'name': name,
                    'type': checkpoint_type.value,
                    'saved_at': datetime.now().isoformat(),
                    'size_bytes': filepath.stat().st_size,
                    **metadata
                }, f, indent=2)
        
        return filepath
    
    def load_checkpoint(
        self,
        name: str,
        checkpoint_type: Optional[CheckpointType] = None,
        default: Any = None
    ) -> Any:
        """
        Load a checkpoint.
        
        Parameters
        ----------
        name : str
            Name of the checkpoint.
        checkpoint_type : CheckpointType, optional
            Type of serialization. Auto-detected if None.
        default : Any, optional
            Default value if checkpoint doesn't exist.
        
        Returns
        -------
        Any
            Loaded data or default value.
        """
        # Try to find the checkpoint file
        filepath = None
        
        if checkpoint_type is not None:
            filepath = self._get_checkpoint_path(name, checkpoint_type)
            if not filepath.exists():
                filepath = None
        else:
            # Try all types
            for ct in CheckpointType:
                candidate = self._get_checkpoint_path(name, ct)
                if candidate.exists():
                    filepath = candidate
                    checkpoint_type = ct
                    break
        
        if filepath is None or not filepath.exists():
            if default is not None:
                return default
            raise FileNotFoundError(f"Checkpoint not found: {name}")
        
        # Load based on type
        if checkpoint_type == CheckpointType.JOBLIB and HAS_JOBLIB:
            return joblib.load(filepath)
        elif checkpoint_type == CheckpointType.TORCH and HAS_TORCH:
            return torch.load(filepath, map_location='cpu')
        elif checkpoint_type == CheckpointType.JSON:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif checkpoint_type == CheckpointType.NUMPY:
            import numpy as np
            return np.load(filepath, allow_pickle=True)
        else:
            # Fallback to pickle
            with open(filepath, 'rb') as f:
                return pickle.load(f)
    
    def checkpoint_exists(self, name: str) -> bool:
        """
        Check if a checkpoint exists.
        
        Parameters
        ----------
        name : str
            Name of the checkpoint.
        
        Returns
        -------
        bool
            True if checkpoint exists.
        """
        for ct in CheckpointType:
            if self._get_checkpoint_path(name, ct).exists():
                return True
        return False
    
    def delete_checkpoint(self, name: str) -> bool:
        """
        Delete a checkpoint.
        
        Parameters
        ----------
        name : str
            Name of the checkpoint.
        
        Returns
        -------
        bool
            True if checkpoint was deleted.
        """
        deleted = False
        for ct in CheckpointType:
            filepath = self._get_checkpoint_path(name, ct)
            if filepath.exists():
                filepath.unlink()
                deleted = True
            
            # Also delete metadata file
            meta_path = filepath.with_suffix('.meta.json')
            if meta_path.exists():
                meta_path.unlink()
        
        return deleted
    
    def _detect_checkpoint_type(self, data: Any) -> CheckpointType:
        """Auto-detect the best checkpoint type for data."""
        # Check for PyTorch tensors/models
        if HAS_TORCH:
            if isinstance(data, (torch.Tensor, torch.nn.Module)):
                return CheckpointType.TORCH
            if isinstance(data, dict) and any(
                isinstance(v, (torch.Tensor, torch.nn.Module)) 
                for v in data.values()
            ):
                return CheckpointType.TORCH
        
        # Check for numpy arrays
        try:
            import numpy as np
            if isinstance(data, np.ndarray):
                return CheckpointType.NUMPY
        except ImportError:
            pass
        
        # Check for JSON-serializable
        if isinstance(data, (dict, list, str, int, float, bool, type(None))):
            try:
                json.dumps(data, default=str)
                return CheckpointType.JSON
            except (TypeError, ValueError):
                pass
        
        # Default to joblib (handles most Python objects well)
        if HAS_JOBLIB:
            return CheckpointType.JOBLIB
        
        return CheckpointType.PICKLE
    
    # =========================================================================
    # STAGE MANAGEMENT
    # =========================================================================
    
    def is_completed(self, stage_name: str) -> bool:
        """
        Check if a stage is completed.
        
        Parameters
        ----------
        stage_name : str
            Name of the stage.
        
        Returns
        -------
        bool
            True if stage is completed.
        """
        if stage_name not in self.progress.stages:
            return False
        
        return self.progress.stages[stage_name].get('status') == StageStatus.COMPLETED.value
    
    def mark_started(self, stage_name: str):
        """Mark a stage as started."""
        if stage_name not in self.progress.stages:
            self.progress.stages[stage_name] = StageInfo(
                name=stage_name,
                description=stage_name
            ).to_dict()
        
        self.progress.stages[stage_name]['status'] = StageStatus.IN_PROGRESS.value
        self.progress.stages[stage_name]['started_at'] = datetime.now().isoformat()
        
        if self.auto_save:
            self.progress.save(self.progress_file)
    
    def mark_completed(
        self,
        stage_name: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Mark a stage as completed."""
        stage = self.progress.stages.get(stage_name, {})
        
        stage['status'] = StageStatus.COMPLETED.value
        stage['completed_at'] = datetime.now().isoformat()
        
        # Calculate duration
        if stage.get('started_at'):
            start = datetime.fromisoformat(stage['started_at'])
            end = datetime.fromisoformat(stage['completed_at'])
            stage['duration_seconds'] = (end - start).total_seconds()
        
        if metadata:
            stage['metadata'] = {**stage.get('metadata', {}), **metadata}
        
        self.progress.stages[stage_name] = stage
        
        if self.auto_save:
            self.progress.save(self.progress_file)
    
    def mark_failed(
        self,
        stage_name: str,
        error: Optional[Exception] = None
    ):
        """Mark a stage as failed."""
        stage = self.progress.stages.get(stage_name, {})
        
        stage['status'] = StageStatus.FAILED.value
        stage['completed_at'] = datetime.now().isoformat()
        
        if error:
            stage['error_message'] = str(error)
            stage['error_traceback'] = traceback.format_exc()
        
        # Calculate duration
        if stage.get('started_at'):
            start = datetime.fromisoformat(stage['started_at'])
            end = datetime.fromisoformat(stage['completed_at'])
            stage['duration_seconds'] = (end - start).total_seconds()
        
        self.progress.stages[stage_name] = stage
        
        if self.auto_save:
            self.progress.save(self.progress_file)
    
    def mark_skipped(self, stage_name: str, reason: str = ""):
        """Mark a stage as skipped."""
        stage = self.progress.stages.get(stage_name, {})
        
        stage['status'] = StageStatus.SKIPPED.value
        stage['completed_at'] = datetime.now().isoformat()
        stage['metadata'] = {**stage.get('metadata', {}), 'skip_reason': reason}
        
        self.progress.stages[stage_name] = stage
        
        if self.auto_save:
            self.progress.save(self.progress_file)
    
    def get_stage_status(self, stage_name: str) -> StageStatus:
        """Get the status of a stage."""
        if stage_name not in self.progress.stages:
            return StageStatus.NOT_STARTED
        
        status_str = self.progress.stages[stage_name].get('status', 'not_started')
        return StageStatus(status_str)
    
    def get_next_stage(self) -> Optional[str]:
        """Get the next stage to run."""
        for stage_name, _, _ in PIPELINE_STAGES:
            status = self.get_stage_status(stage_name)
            if status in [StageStatus.NOT_STARTED, StageStatus.FAILED]:
                return stage_name
        return None
    
    def get_completed_stages(self) -> List[str]:
        """Get list of completed stages."""
        return [
            stage_name for stage_name, _, _ in PIPELINE_STAGES
            if self.is_completed(stage_name)
        ]
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get a summary of overall progress."""
        total = len(PIPELINE_STAGES)
        completed = len(self.get_completed_stages())
        
        total_time = sum(
            s.get('duration_seconds', 0) or 0
            for s in self.progress.stages.values()
        )
        
        return {
            'total_stages': total,
            'completed_stages': completed,
            'progress_percent': (completed / total) * 100 if total > 0 else 0,
            'total_time_seconds': total_time,
            'next_stage': self.get_next_stage(),
        }
    
    # =========================================================================
    # CONTEXT MANAGER FOR STAGES
    # =========================================================================
    
    def stage(self, stage_name: str) -> 'StageContext':
        """
        Create a context manager for a stage.
        
        This provides a clean way to handle stage execution with
        automatic status tracking and error handling.
        
        Parameters
        ----------
        stage_name : str
            Name of the stage.
        
        Returns
        -------
        StageContext
            Context manager for the stage.
        
        Examples
        --------
        >>> with session.stage('data_loading') as stage:
        ...     if not stage.is_completed:
        ...         data = load_data()
        ...         stage.save('data', data)
        ...     else:
        ...         data = stage.load('data')
        """
        return StageContext(self, stage_name)
    
    # =========================================================================
    # DISPLAY AND REPORTING
    # =========================================================================
    
    def print_progress(self):
        """Print current progress."""
        if HAS_RICH and self.console:
            self._display_stage_status(self.progress)
        else:
            summary = self.get_progress_summary()
            print(f"\nProgress: {summary['completed_stages']}/{summary['total_stages']} stages")
            print(f"({summary['progress_percent']:.1f}%)")
            
            if summary['next_stage']:
                print(f"Next stage: {summary['next_stage']}")
    
    def get_elapsed_time(self) -> float:
        """Get total elapsed time in seconds."""
        return sum(
            s.get('duration_seconds', 0) or 0
            for s in self.progress.stages.values()
        )
    
    def estimate_remaining_time(self) -> float:
        """Estimate remaining time based on stage estimates."""
        remaining = 0
        for stage_name, _, est_minutes in PIPELINE_STAGES:
            status = self.get_stage_status(stage_name)
            if status not in [StageStatus.COMPLETED, StageStatus.SKIPPED]:
                remaining += est_minutes * 60  # Convert to seconds
        return remaining


# =============================================================================
# STAGE CONTEXT MANAGER
# =============================================================================

class StageContext:
    """
    Context manager for pipeline stages.
    
    Provides automatic status tracking, checkpointing, and error handling.
    
    Parameters
    ----------
    session : SessionManager
        Parent session manager.
    stage_name : str
        Name of the stage.
    
    Attributes
    ----------
    is_completed : bool
        Whether the stage is already completed.
    """
    
    def __init__(self, session: SessionManager, stage_name: str):
        self.session = session
        self.stage_name = stage_name
        self._entered = False
        self._checkpoints = {}
    
    @property
    def is_completed(self) -> bool:
        """Check if stage is completed."""
        return self.session.is_completed(self.stage_name)
    
    def __enter__(self) -> 'StageContext':
        self._entered = True
        
        if not self.is_completed:
            self.session.mark_started(self.stage_name)
            
            # Print stage start
            if HAS_RICH and self.session.console:
                self.session.console.print(f"\n[bold blue]▶ Starting:[/bold blue] {self.stage_name}")
            else:
                print(f"\n▶ Starting: {self.stage_name}")
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            # Stage failed
            self.session.mark_failed(self.stage_name, exc_val)
            
            if HAS_RICH and self.session.console:
                self.session.console.print(f"[bold red]✗ Failed:[/bold red] {self.stage_name}")
                self.session.console.print(f"[red]Error: {exc_val}[/red]")
            else:
                print(f"✗ Failed: {self.stage_name}")
                print(f"Error: {exc_val}")
            
            # Don't suppress the exception
            return False
        
        elif not self.is_completed:
            # Stage completed successfully (if not already marked)
            # Note: User should call complete() explicitly for proper metadata
            pass
        
        return False
    
    def save(self, name: str, data: Any, **kwargs) -> Path:
        """
        Save a checkpoint for this stage.
        
        Parameters
        ----------
        name : str
            Checkpoint name (will be prefixed with stage name).
        data : Any
            Data to save.
        **kwargs
            Additional arguments for save_checkpoint.
        
        Returns
        -------
        Path
            Path to saved checkpoint.
        """
        full_name = f"{self.stage_name}__{name}"
        path = self.session.save_checkpoint(full_name, data, **kwargs)
        self._checkpoints[name] = full_name
        return path
    
    def load(self, name: str, **kwargs) -> Any:
        """
        Load a checkpoint for this stage.
        
        Parameters
        ----------
        name : str
            Checkpoint name.
        **kwargs
            Additional arguments for load_checkpoint.
        
        Returns
        -------
        Any
            Loaded data.
        """
        full_name = f"{self.stage_name}__{name}"
        return self.session.load_checkpoint(full_name, **kwargs)
    
    def exists(self, name: str) -> bool:
        """Check if a checkpoint exists."""
        full_name = f"{self.stage_name}__{name}"
        return self.session.checkpoint_exists(full_name)
    
    def complete(self, metadata: Optional[Dict[str, Any]] = None):
        """
        Mark the stage as completed.
        
        Parameters
        ----------
        metadata : dict, optional
            Additional metadata to store.
        """
        self.session.mark_completed(self.stage_name, metadata)
        
        if HAS_RICH and self.session.console:
            duration = self.session.progress.stages[self.stage_name].get('duration_seconds', 0)
            if duration:
                if duration < 60:
                    time_str = f"{duration:.1f}s"
                elif duration < 3600:
                    time_str = f"{duration/60:.1f}m"
                else:
                    time_str = f"{duration/3600:.1f}h"
                self.session.console.print(
                    f"[bold green]✓ Completed:[/bold green] {self.stage_name} ({time_str})"
                )
            else:
                self.session.console.print(
                    f"[bold green]✓ Completed:[/bold green] {self.stage_name}"
                )
        else:
            print(f"✓ Completed: {self.stage_name}")
    
    def skip(self, reason: str = ""):
        """
        Skip this stage.
        
        Parameters
        ----------
        reason : str
            Reason for skipping.
        """
        self.session.mark_skipped(self.stage_name, reason)
        
        if HAS_RICH and self.session.console:
            self.session.console.print(
                f"[dim]○ Skipped:[/dim] {self.stage_name}"
                + (f" [dim]({reason})[/dim]" if reason else "")
            )
        else:
            print(f"○ Skipped: {self.stage_name}" + (f" ({reason})" if reason else ""))


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_session(
    config: 'Config' = None,
    rerun: str = 'ask',
    **kwargs
) -> SessionManager:
    """
    Create a session manager with default configuration.
    
    Parameters
    ----------
    config : Config, optional
        Configuration object. Created if not provided.
    rerun : str
        Rerun mode: 'y', 'n', or 'ask'.
    **kwargs
        Additional arguments for SessionManager.
    
    Returns
    -------
    SessionManager
        Initialized session manager.
    """
    if config is None:
        from microplastic_ftir.config import Config
        config = Config()
    
    return SessionManager(config, rerun=rerun, **kwargs)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    # Test session manager
    print("Testing Session Manager...")
    print("=" * 60)
    
    # Create mock config for testing
    from microplastic_ftir.config import Config
    
    config = Config()
    
    # Test session creation
    session = SessionManager(config, rerun='ask')
    
    # Test stage context manager
    with session.stage('data_loading') as stage:
        if not stage.is_completed:
            print("  Simulating data loading...")
            test_data = {'spectra': [1, 2, 3], 'labels': ['A', 'B', 'C']}
            stage.save('test_data', test_data)
            stage.complete({'n_samples': 3})
        else:
            test_data = stage.load('test_data')
            print(f"  Loaded existing data: {test_data}")
    
    # Print progress
    session.print_progress()
    
    # Print summary
    summary = session.get_progress_summary()
    print(f"\nSummary: {summary}")