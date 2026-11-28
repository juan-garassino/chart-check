"""Streamlit front end: `uv run streamlit run app.py` (the API must run: `make api`)."""
from __future__ import annotations

import base64
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8001")
st.set_page_config(page_title="Chart Check", layout="wide")
st.title("Chart Check")
st.caption("Upload a chart screenshot. It flags design choices that can mislead. It does not check whether the numbers are true.")
up = st.file_uploader("Chart image", type=["png", "jpg", "jpeg", "webp"])
if up:
    r = requests.post(f"{API}/check", files={"file": (up.name, up.getvalue())}, timeout=60)
    if not r.ok:
        st.error(r.text)
    else:
        v = r.json()
        c1, c2, c3 = st.columns([1, 1, 1])
        c1.image(up, caption="your chart")
        c2.image(base64.b64decode(v["heatmap_png_base64"]), caption="where the model looked")
        with c3:
            st.metric("possibly misleading", "yes" if v["misleading"] else "no", f"{v['misleading_probability']:.0%}")
            for i in v["issues"]:
                st.progress(min(1.0, i["probability"]), text=f"{'⚠️ ' if i['flagged'] else ''}{i['label']}: {i['probability']:.0%}")
                if i["flagged"]:
                    st.caption(i["explanation"])
        st.caption(v["note"])
