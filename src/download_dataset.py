import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. Copy .env.example to .env and add your key."
    )

rf = Roboflow(api_key=api_key)
project = rf.workspace("sar-in-floods").project("human-detection-in-floods")
version = project.version(2)
version.download(
    "yolov8",
    location=str(PROJECT_ROOT / "data" / "datasets" / "human-detection-in-floods"),
)
