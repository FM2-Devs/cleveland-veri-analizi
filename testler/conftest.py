"""Proje kokunu import yoluna ekler."""
# conftest.py: pytest bu dosyayi testlerden once kendiliginden yukler. Ortak ayarlar ve fixture'lar buraya konur.
# sys: Python'un modul arama yolu (sys.path) buradan degistirilir.
import sys
# Path: dosya yollarini metin yerine nesne olarak ele alir.
from pathlib import Path

# Testler proje kokunden 'kaynak' paketini bulabilsin diye kok klasor arama yoluna eklenir.
# __file__ bu dosyanin yoludur, resolve() mutlak yola cevirir, ilk parent testler klasorudur, ikinci parent proje kokudur.
# insert(0, ...): kok klasor listenin basina konur, boylece 'from kaynak import ...' her testte calisir.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
