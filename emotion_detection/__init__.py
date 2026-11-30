from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

from emotion_detection.config import PROJ_ROOT, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, INTERIM_DATA_DIR, EXTERNAL_DATA_DIR, REPSORTS_DIR, FIGURES_DIR

# Project root
PROJ_ROOT = Path(__file__).resolve().parents[1]

logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")
