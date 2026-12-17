"""
NVIDIA NeMo speaker diarization processor.
"""

import os
import gc
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import torch

from dialog_deid.core.processor import BaseProcessor, ProcessorRegistry
from dialog_deid.core.types import Transcript, Segment
from dialog_deid.core.config import DiarizationConfig

try:
    from nemo.collections.asr.models import ClusteringDiarizer
    from nemo.collections.asr.models.msdd_models import NeuralDiarizer
    NEMO_AVAILABLE = True
except ImportError:
    ClusteringDiarizer = None
    NeuralDiarizer = None
    NEMO_AVAILABLE = False


@dataclass
class SpeakerTurn:
    """A speaker turn from diarization."""
    start: float
    end: float
    speaker: str


def parse_rttm(rttm_path: Path) -> List[SpeakerTurn]:
    """
    Parse RTTM file to extract speaker turns.
    
    RTTM format: SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
    """
    turns = []
    with open(rttm_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                start = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                turns.append(SpeakerTurn(
                    start=start,
                    end=start + duration,
                    speaker=speaker,
                ))
    return turns


@ProcessorRegistry.register("nemo")
class NeMoDiarizer(BaseProcessor[Transcript]):
    """
    NVIDIA NeMo-based speaker diarization processor.
    
    Supports both clustering and neural diarization modes.
    """
    
    def __init__(
        self,
        config: Optional[DiarizationConfig] = None,
        device: Optional[str] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        use_neural: bool = False,
        model_path: Optional[str] = None,
    ):
        """
        Initialize NeMo diarizer.
        
        Args:
            config: Diarization configuration.
            device: Device to use ("cuda" or "cpu").
            min_speakers: Minimum number of speakers.
            max_speakers: Maximum number of speakers.
            use_neural: Whether to use neural diarizer (MSDD) instead of clustering.
            model_path: Path to pretrained model (optional).
        """
        if not NEMO_AVAILABLE:
            raise ImportError(
                "NVIDIA NeMo is required. "
                "Install with: pip install nemo_toolkit[asr]"
            )
        
        self.config = config or DiarizationConfig()
        
        self.device = device or self.config.device
        self.min_speakers = min_speakers or self.config.min_speakers or 2
        self.max_speakers = max_speakers or self.config.max_speakers or 8
        self.use_neural = use_neural
        self.model_path = model_path
        
        # Output directory for NeMo artifacts
        self._output_dir = None
        self._model = None
    
    def _get_clustering_config(self, audio_path: Path, output_dir: Path) -> Dict[str, Any]:
        """Generate NeMo clustering diarizer config."""
        return {
            "diarizer": {
                "manifest_filepath": str(output_dir / "input_manifest.json"),
                "out_dir": str(output_dir),
                "oracle_vad": False,
                "clustering": {
                    "parameters": {
                        "oracle_num_speakers": False,
                        "max_num_speakers": self.max_speakers,
                        "enhanced_count_thres": 80,
                        "max_rp_threshold": 0.25,
                        "sparse_search_volume": 30,
                    }
                },
                "vad": {
                    "model_path": "vad_multilingual_marblenet",
                    "parameters": {
                        "onset": 0.8,
                        "offset": 0.6,
                        "pad_onset": 0.05,
                        "pad_offset": -0.1,
                        "min_duration_on": 0.2,
                        "min_duration_off": 0.2,
                    }
                },
                "speaker_embeddings": {
                    "model_path": "titanet_large",
                    "parameters": {
                        "window_length_in_sec": 1.5,
                        "shift_length_in_sec": 0.75,
                        "multiscale_weights": [1, 1, 1, 1, 1],
                        "save_embeddings": False,
                    }
                },
            }
        }
    
    def _get_neural_config(self, audio_path: Path, output_dir: Path) -> Dict[str, Any]:
        """Generate NeMo neural diarizer (MSDD) config."""
        base_config = self._get_clustering_config(audio_path, output_dir)
        
        # Add MSDD-specific config
        base_config["diarizer"]["msdd_model"] = {
            "model_path": self.model_path or "diar_msdd_telephonic",
            "parameters": {
                "sigmoid_threshold": [0.7, 0.6],
                "seq_eval_mode": True,
                "split_infer": True,
                "diar_window_length": 50,
                "overlap_infer_spk_limit": 5,
            }
        }
        
        return base_config
    
    def _create_manifest(self, audio_path: Path, output_dir: Path) -> Path:
        """Create NeMo manifest file for input audio."""
        import json
        
        manifest_path = output_dir / "input_manifest.json"
        
        # Get audio duration
        import librosa
        duration = librosa.get_duration(path=str(audio_path))
        
        manifest_entry = {
            "audio_filepath": str(audio_path.absolute()),
            "offset": 0,
            "duration": duration,
            "label": "infer",
            "text": "-",
            "num_speakers": self.max_speakers,
            "rttm_filepath": None,
            "uem_filepath": None,
        }
        
        with open(manifest_path, 'w') as f:
            f.write(json.dumps(manifest_entry) + "\n")
        
        return manifest_path
    
    def diarize(self, audio_path: Path, output_dir: Optional[Path] = None) -> List[SpeakerTurn]:
        """
        Run diarization on an audio file.
        
        Args:
            audio_path: Path to the audio file.
            output_dir: Directory for NeMo outputs (default: temp dir).
        
        Returns:
            List of speaker turns with timing.
        """
        import tempfile
        from omegaconf import OmegaConf
        
        audio_path = Path(audio_path)
        
        # Use temp dir if not specified
        if output_dir is None:
            output_dir = Path(tempfile.mkdtemp(prefix="nemo_diar_"))
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        self._output_dir = output_dir
        
        # Create manifest
        self._create_manifest(audio_path, output_dir)
        
        # Get config
        if self.use_neural:
            config_dict = self._get_neural_config(audio_path, output_dir)
            model_class = NeuralDiarizer
        else:
            config_dict = self._get_clustering_config(audio_path, output_dir)
            model_class = ClusteringDiarizer
        
        config = OmegaConf.create(config_dict)
        
        # Run diarization
        print(f"Running NeMo {'neural' if self.use_neural else 'clustering'} diarization...")
        model = model_class(cfg=config)
        model.diarize()
        
        # Parse RTTM output
        rttm_path = output_dir / "pred_rttms" / f"{audio_path.stem}.rttm"
        
        if not rttm_path.exists():
            # Try alternative path
            rttm_files = list((output_dir / "pred_rttms").glob("*.rttm"))
            if rttm_files:
                rttm_path = rttm_files[0]
            else:
                print("WARNING: No RTTM output found")
                return []
        
        turns = parse_rttm(rttm_path)
        
        return turns
    
    def assign_speakers(
        self,
        transcript: Transcript,
        speaker_turns: List[SpeakerTurn],
    ) -> Transcript:
        """
        Assign speaker IDs to transcript segments based on diarization.
        
        Args:
            transcript: Transcript with segments.
            speaker_turns: Speaker turns from diarization.
        
        Returns:
            Transcript with speaker IDs assigned.
        """
        new_segments = []
        
        for segment in transcript.segments:
            seg_mid = (segment.start + segment.end) / 2
            
            # Find overlapping speaker turn
            best_speaker = "UNKNOWN"
            best_overlap = 0
            
            for turn in speaker_turns:
                # Calculate overlap
                overlap_start = max(segment.start, turn.start)
                overlap_end = min(segment.end, turn.end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = turn.speaker
            
            # If no overlap found, use nearest speaker
            if best_overlap == 0:
                min_dist = float('inf')
                for turn in speaker_turns:
                    turn_mid = (turn.start + turn.end) / 2
                    dist = abs(seg_mid - turn_mid)
                    if dist < min_dist:
                        min_dist = dist
                        best_speaker = turn.speaker
            
            new_segment = segment.model_copy(update={"speaker": best_speaker})
            new_segments.append(new_segment)
        
        return Transcript(
            segments=new_segments,
            language=transcript.language,
            duration=transcript.duration,
            model=transcript.model,
            audio_path=transcript.audio_path,
            session_id=transcript.session_id,
        )
    
    def process(
        self,
        input_path: Path,
        transcript: Optional[Transcript] = None,
        transcript_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        **kwargs,
    ) -> Transcript:
        """
        Process audio file: diarize and assign speakers to transcript.
        
        Args:
            input_path: Path to audio file.
            transcript: Existing transcript to add speakers to.
            transcript_path: Path to transcript JSON file (alternative to transcript).
            output_dir: Directory for NeMo outputs.
        
        Returns:
            Transcript with speaker IDs.
        """
        input_path = Path(input_path)
        
        # Load transcript if path provided
        if transcript is None and transcript_path:
            transcript = Transcript.from_json_file(transcript_path)
        
        if transcript is None:
            raise ValueError("Either transcript or transcript_path must be provided")
        
        # Run diarization
        speaker_turns = self.diarize(input_path, output_dir)
        
        # Assign speakers
        result = self.assign_speakers(transcript, speaker_turns)
        
        # Cleanup
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return result
    
    def unload(self):
        """Unload model to free memory."""
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
