"""Kalp hastaligi risk analizi paneli (tahmin ve en yakin komsular).

Calistirma (proje kokunden):
    .venv/bin/streamlit run panel/app.py

Egitim amaclidir, doktor yerine gecmez.
"""
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
for yol in (str(KOK), str(Path(__file__).resolve().parent)):
    if yol not in sys.path:
        sys.path.insert(0, yol)

import streamlit as st  # noqa: E402

import tema  # noqa: E402
from sayfalar import tahmin  # noqa: E402

st.set_page_config(page_title="Kalp hastalığı risk analizi", layout="wide",
                   initial_sidebar_state="collapsed")

st.session_state.setdefault("tema", "acik")


def _tema_degistir():
    st.session_state["tema"] = "koyu" if st.session_state["tema"] == "acik" else "acik"


st.markdown(tema.css(st.session_state["tema"]), unsafe_allow_html=True)
st.html("<div class='uyari'>Eğitim amaçlıdır, doktor yerine geçmez.</div>")

with st.container(key="tema_kutu"):
    st.button("Tema", key="tema_dugme", on_click=_tema_degistir, help="Açık ve koyu tema arasında geçiş")

tahmin.goster()
