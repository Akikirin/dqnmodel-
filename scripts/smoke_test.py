import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_DATA_PATH
from src.data import load_metaverse_csv

s, o, c, i, m = load_metaverse_csv(DEFAULT_DATA_PATH)
print("OK", m)
