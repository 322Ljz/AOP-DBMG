"""Paths and run mode. No extra command-line arguments are needed."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TRAIN_MODE = 'full'  # or 'cv'
DATASET = 'combined_rebuilt'
CHECKPOINT = ROOT / 'model/combined.pth'
INPUT_CSV = ROOT / 'data/predict_input.csv'
