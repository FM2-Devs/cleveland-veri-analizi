"""Cleveland kalp hastaligi verisini indirir ve dogrular.

Kullanim: python kaynak/veri_indir.py

Dosyalar veri/ham/ altina yazilir; varsa indirme atlanir (idempotent).
Birincil kaynak UCI zip dosyasidir; basarisiz olursa UCI'nin dogrudan
klasoru denenir. Icerik once bellekte dogrulanir, sonra diske yazilir.
Yalnizca standart kutuphane gerekir.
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


def dogrula_metin(metin):
    """303 satir, 14 sutun, '?' eksik isareti; sayilari dondurur."""
    satirlar = [s for s in metin.splitlines() if s.strip()]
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


def dogrula(yol=VERI_DOSYASI):
    """Diskteki veri dosyasini dogrular (bkz. dogrula_metin)."""
    return dogrula_metin(yol.read_text())


def kaydet(veri, aciklama, klasor=HAM_KLASOR):
    """Veri baytlarini once bellekte dogrular; gecerliyse diske yazar.

    Bozuk ya da eksik icerikte ValueError verir ve diske hicbir sey yazmaz.
    """
    if not aciklama or not aciklama.strip():
        raise ValueError("Aciklama dosyasi (heart-disease.names) bos")
    sonuc = dogrula_metin(veri.decode("utf-8", errors="strict"))
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    (klasor / VERI_DOSYASI.name).write_bytes(veri)
    (klasor / ACIKLAMA_DOSYASI.name).write_bytes(aciklama)
    return sonuc


def main():
    if VERI_DOSYASI.exists() and ACIKLAMA_DOSYASI.exists():
        print("Ham veri zaten var, indirme atlandi.")
        print("Dogrulama:", dogrula())
        return
    sonuc = None
    for ad, fonksiyon in (("UCI zip", _zipten), ("UCI dogrudan", _dogrudan)):
        try:
            veri, aciklama = fonksiyon()
            sonuc = kaydet(veri, aciklama)
            print(f"Kaynak: {ad}")
            break
        except Exception as hata:  # noqa: BLE001
            print(f"{ad} basarisiz: {hata}", file=sys.stderr)
    if sonuc is None:
        sys.exit("Veri UCI zip ve dogrudan klasorden alinamadi ya da dogrulanamadi; "
                 "ag baglantisini kontrol edip yeniden deneyin.")
    print("Ham veri yazildi.")
    print("Dogrulama:", sonuc)


if __name__ == "__main__":
    main()
