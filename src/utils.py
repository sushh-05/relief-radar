# shared helper functions (coordinate simulation, logging)
import json
from datetime import datetime

def log_detection(zone_id, lat, lon, urgency, filepath='data/detections/detections.json'):
    entry = {
        "zone_id": zone_id,
        "lat": lat,
        "lon": lon,
        "urgency": urgency,
        "timestamp": str(datetime.now())
    }
    try:
        with open(filepath, 'r') as f:
            log = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        log = []
    log.append(entry)
    with open(filepath, 'w') as f:
        json.dump(log, f, indent=2)