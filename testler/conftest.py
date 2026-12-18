"""Proje kokunu import yoluna ekler."""
import sys
from pathlib import Path

# Testler proje kokunden 'kaynak' paketini bulabilsin diye kok klasor arama yoluna eklenir.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
