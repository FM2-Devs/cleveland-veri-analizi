"""Cleveland kalp hastaligi verisini indirir ve dogrular.

Kullanim: python kaynak/veri_indir.py

Dosyalar veri/ham/ altina yazilir; varsa indirme atlanir (idempotent).
Birincil kaynak UCI zip dosyasidir; basarisiz olursa ucimlrepo (kuruluysa)
yedek olarak denenir. Yalnizca standart kutuphane gerekir.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
HAM_KLASOR = KOK / "veri" / "ham"
VERI_DOSYASI = HAM_KLASOR / "processed.cleveland.data"
ACIKLAMA_DOSYASI = HAM_KLASOR / "heart-disease.names"

UCI_ZIP = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_DOGRUDAN = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"

SUTUNLAR = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]


def _indir(url):
    istek = urllib.request.Request(url, headers={"User-Agent": "veri-indirici"})
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        return yanit.read()


def _zipten():
    zip_bayt = _indir(UCI_ZIP)
    with zipfile.ZipFile(io.BytesIO(zip_bayt)) as z:
        adlar = {Path(a).name: a for a in z.namelist()}
        return (z.read(adlar["processed.cleveland.data"]),
                z.read(adlar["heart-disease.names"]))


def _dogrudan():
    return (_indir(UCI_DOGRUDAN + "processed.cleveland.data"),
            _indir(UCI_DOGRUDAN + "heart-disease.names"))


def _ucimlrepo():
    """Yedek: ucimlrepo ile ayni veriyi uretir (ham '?' isaretiyle yazar)."""
    from ucimlrepo import fetch_ucirepo  # noqa: WPS433
    d = fetch_ucirepo(id=45)
    df = d.data.features.copy()
    df["num"] = d.data.targets["num"]
    df = df[SUTUNLAR]
    metin = df.to_csv(header=False, index=False, na_rep="?")
    aciklama = (d.metadata.get("additional_info", {}) or {}).get("summary", "") or ""
    return metin.encode(), aciklama.encode()


def dogrula(yol=VERI_DOSYASI):
    """303 satir, 14 sutun, '?' eksik isareti; sayilari dondurur."""
    satirlar = [s for s in yol.read_text().splitlines() if s.strip()]
    if len(satirlar) != 303:
        raise ValueError(f"Beklenen 303 satir, bulunan {len(satirlar)}")
    alanlar = [s.split(",") for s in satirlar]
    if any(len(a) != 14 for a in alanlar):
        raise ValueError("Her satirda 14 sutun olmali")
    ca_eksik = sum(a[11].strip() == "?" for a in alanlar)
    thal_eksik = sum(a[12].strip() == "?" for a in alanlar)
    hedef = [int(float(a[13])) for a in alanlar]
    sonuc = {
        "satir": len(satirlar),
        "sutun": 14,
        "ca_eksik": ca_eksik,
        "thal_eksik": thal_eksik,
        "hedef_0": sum(h == 0 for h in hedef),
        "hedef_1_4": sum(h > 0 for h in hedef),
    }
    return sonuc


def main():
    if VERI_DOSYASI.exists() and ACIKLAMA_DOSYASI.exists():
        print("Ham veri zaten var, indirme atlandi.")
    else:
        HAM_KLASOR.mkdir(parents=True, exist_ok=True)
        veri = aciklama = None
        for ad, fonksiyon in (("UCI zip", _zipten),
                              ("UCI dogrudan", _dogrudan),
                              ("ucimlrepo", _ucimlrepo)):
            try:
                veri, aciklama = fonksiyon()
                print(f"Kaynak: {ad}")
                break
            except Exception as hata:  # noqa: BLE001
                print(f"{ad} basarisiz: {hata}", file=sys.stderr)
        if veri is None:
            sys.exit("Veri hicbir kaynaktan indirilemedi.")
        VERI_DOSYASI.write_bytes(veri)
        ACIKLAMA_DOSYASI.write_bytes(aciklama)
        print("Ham veri yazildi.")
    print("Dogrulama:", dogrula())


if __name__ == "__main__":
    main()
