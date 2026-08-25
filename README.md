# Relief Radar

Relief Radar prioritizes disaster-response locations by combining human detection, safe-zone segmentation, urgency scoring, and a Streamlit dispatch dashboard.

## What is included

- YOLO-based person detection and flood/land analysis utilities
- Urgency scoring and safe-zone logic
- A Streamlit dashboard for viewing prioritized response locations
- Dataset download helper and training notebook

Generated datasets, detections, videos, virtual environments, and downloaded model weights are intentionally excluded from Git. They are large, reproducible, or machine-specific.

## Prerequisites

- Python 3.10 or newer
- A virtual environment
- Model weights placed locally in `models/` (for example, `models/land_segmentation.pt`)
- A Roboflow API key only when downloading the human-detection dataset

## Setup

```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

To download the human-detection dataset, create a local `.env` file from the example and add your own key:

```powershell
Copy-Item .env.example .env
python src\\download_dataset.py
```

Never commit `.env` or API keys.

## Run

Run detection first to produce the local detections file:

```powershell
python src\\detection.py
```

Then, in another activated terminal, launch the dashboard:

```powershell
streamlit run dashboard\\app.py
```

## Repository layout

```text
src/          Detection, segmentation, scoring, and dataset utilities
dashboard/    Streamlit dispatch dashboard
notebooks/    Model-training notebook
data/         Local datasets and generated results (ignored)
models/       Local model weights (ignored)
```

## Notes

This repository does not include a license yet. Add one before treating the code as open source.
