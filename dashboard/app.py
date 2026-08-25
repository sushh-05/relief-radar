import streamlit as st
from streamlit_folium import folium_static
import folium
import pandas as pd
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTIONS_PATH = os.path.join(BASE_DIR, '..', 'data', 'detections', 'detections.json')

st.title("Relief Radar — Live Dispatch Dashboard")

if not os.path.exists(DETECTIONS_PATH):
    st.error(f"No detections file found at {DETECTIONS_PATH}. Run detection.py first to generate it.")
else:
    with open(DETECTIONS_PATH, 'r') as f:
        detections = json.load(f)

    data = pd.DataFrame(detections)

    if data.empty:
        st.warning("Detections file exists but is empty. Check that detection.py logged results.")
    else:
        m = folium.Map(location=[data['lat'].mean(), data['lon'].mean()], zoom_start=12)
        color_map = {'HIGH': 'red', 'MEDIUM': 'orange', 'LOW': 'green'}

        for _, row in data.iterrows():
            folium.Marker(
                [row['lat'], row['lon']],
                popup=f"{row['zone_id']} — Urgency: {row['urgency']}",
                icon=folium.Icon(color=color_map.get(row['urgency'], 'gray'))
            ).add_to(m)

        folium_static(m)

        st.subheader("Prioritized Dispatch List")
        priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        data['priority'] = data['urgency'].map(priority_order)
        st.dataframe(data.sort_values('priority')[['zone_id', 'urgency', 'lat', 'lon', 'timestamp']])