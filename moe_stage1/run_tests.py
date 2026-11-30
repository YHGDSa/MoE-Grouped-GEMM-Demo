"""Reuse existing pytest without installing it in the selected CUDA environment."""
from pathlib import Path
import sys
import torch  # Resolve torch from this interpreter before borrowing pure-Python pytest.
sys.path.append(str(Path(__file__).resolve().parents[1]/'.venv/Lib/site-packages'))
import pytest
raise SystemExit(pytest.main(sys.argv[1:] or [str(Path(__file__).parent),'-q','--tb=short']))
