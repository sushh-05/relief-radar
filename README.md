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

## Trained segmentation model

`models/land_segmentation.pt` is the DeepLabV3-ResNet50 land-segmentation model trained in [Google Colab](https://colab.research.google.com/drive/1LWBMd82nbUmHZDcvURVzxKjOMJ-zYkf9?authuser=2#scrollTo=DmWo6a1h67BP). It was trained for 15 epochs on Kaggle's `faizalkarim/flood-area-segmentation` dataset, using binary masks where land is class `1` and flood water is class `0`.

The model is stored with Git LFS because its size exceeds GitHub's standard per-file limit. Clone the repository normally with Git LFS installed to retrieve it:

```powershell
git clone https://github.com/sushh-05/relief-radar.git
```

The Colab workflow uses a personal `kaggle.json`. Keep that credential in the Colab runtime only; do not upload it to this repository.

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
