"""Compatibility import for the model-specific attention adapter."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from models.medklip_cross_attention import CrossAttn
