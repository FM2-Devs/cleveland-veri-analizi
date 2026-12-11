"""PDF rapor okuma (yalnizca bu panelin kendi rapor sablonu).

Streamlit'ten bagimsiz saf fonksiyonlar. Okunan PDF diske yazilmaz, bellekte
islenir. Serbest bicimli PDF'ten tahmin yapilmaz: sablon isareti yoksa reddedilir.

Egitim amaclidir, doktor yerine gecmez.
"""
import io
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
logging.getLogger("pypdf").setLevel(logging.CRITICAL)
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402

from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402

SABLON_ISARETI = "Rapor şablonu: KALP-PANEL-SABLON-1"
BILINMIYOR = "Bilinmiyor"
BILINMEYEBILEN = ("ca", "thal")

# Raporda gorunen etiket ve birim (tek yer: etiket esleme tablosu)
ETIKET = {
    "age": ("Yaş", "yıl"),
    "sex": ("Cinsiyet", ""),
    "cp": ("Göğüs ağrısı türü", ""),
    "trestbps": ("Dinlenme kan basıncı", "mm Hg"),
    "chol": ("Serum kolesterol", "mg/dl"),
    "fbs": ("Açlık kan şekeri 120 mg/dl üzeri mi", ""),
    "restecg": ("Dinlenme EKG sonucu", ""),
    "thalach": ("Egzersizde en yüksek kalp hızı", "atım/dk"),
    "exang": ("Egzersizle göğüs ağrısı", ""),
    "oldpeak": ("Egzersizle ST çökmesi", "mm"),
    "slope": ("ST segmenti eğimi", ""),
    "ca": ("Boyanan ana damar sayısı", "adet"),
    "thal": ("Talyum testi", ""),
}

# Kategorik alanlarin raporda yazan degerleri
DEGER = {
    "sex": {0: "Kadın", 1: "Erkek"},
    "cp": {1: "Tipik angina", 2: "Atipik angina", 3: "Anjinal olmayan ağrı", 4: "Belirtisiz"},
    "fbs": {0: "Hayır", 1: "Evet"},
    "restecg": {0: "Normal", 1: "ST-T dalga anomalisi", 2: "Sol karıncık büyümesi"},
    "exang": {0: "Yok", 1: "Var"},
    "slope": {1: "Yukarı eğimli", 2: "Düz", 3: "Aşağı eğimli"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Sabit kusur", 7: "Geri dönüşlü kusur"},
}
TAM_SAYI = ("age", "trestbps", "chol", "thalach")

# Fizyolojik olarak mumkun sayida sinirlar (bunlarin disi gercek olamaz)
FIZYOLOJIK = {
    "age": (1, 120), "trestbps": (40, 300), "chol": (50, 1000),
    "thalach": (30, 260), "oldpeak": (-5.0, 12.0),
}


def veri_araligi():
    """Egitim verisindeki gercek min ve maks (sayisal alanlar)."""
    X, _ = yukle_veri()
    return {c: (float(X[c].min()), float(X[c].max())) for c in SAYISAL}


@dataclass
class Sonuc:
    degerler: dict = field(default_factory=dict)   # ozellik -> sayi, BILINMIYOR ya da None
    hatalar: list = field(default_factory=list)    # (alan adi, mesaj)
    genel_hata: str = ""

    @property
    def tamam(self):
        return not self.genel_hata and not self.hatalar and all(v is not None for v in self.degerler.values())


def _sayi_al(metin, birim=""):
    """Hucre yalnizca '<sayi>' ya da '<sayi> <birim>' ise sayiyi dondurur, aksi halde None.

    Yalnizca ASCII rakam, istege bagli isaret, nokta ya da virgul ondalik. Ek metin,
    bilimsel gosterim, bolme isareti, birden cok sayi ve baska yazi sistemlerinin
    rakamlari reddedilir.
    """
    ek = rf"(?:\s+{re.escape(birim)})?" if birim else ""
    m = re.fullmatch(rf"([-+]?[0-9]+(?:[.,][0-9]+)?){ek}", metin.strip(), flags=re.IGNORECASE)
    return float(m.group(1).replace(",", ".")) if m else None


def _metin_cikar(bayt):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        okuyucu = PdfReader(io.BytesIO(bayt))
        if okuyucu.is_encrypted:
            return None, "PDF şifreli, okunamadı."
        if len(okuyucu.pages) == 0:
            return None, "PDF boş, hiç sayfası yok."
        parcalar = [(s.extract_text() or "") for s in okuyucu.pages]
    except (PyPdfError, ValueError, OSError, KeyError, TypeError, AttributeError, IndexError):
        return None, "PDF dosyası açılamadı: bozuk olabilir ya da PDF değil."
    metin = "\n".join(parcalar)
    if not metin.strip():
        return None, "PDF içinde okunabilir metin yok (taranmış görüntü olabilir). Yalnızca bu panelin rapor şablonu okunur."
    return metin, ""


def _satirlar(metin):
    return [re.sub(r"\s+", " ", s).strip() for s in metin.splitlines() if s.strip()]


def _alan_oku(c, satirlar, aralik):
    """Tek alani okur: (deger, hata_mesaji). Deger: sayi, BILINMIYOR ya da None."""
    etiket = ETIKET[c][0]
    bulunan = [s for s in satirlar if s.startswith(etiket + " ") or s == etiket]
    if not bulunan:
        return None, "Raporda bu alan bulunamadı."
    if len(bulunan) > 1:
        return None, "Raporda bu alan birden çok kez geçiyor."
    sag = bulunan[0][len(etiket):].strip()
    if not sag:
        return None, "Alan var ama değer yazılmamış."
    birim = ETIKET[c][1]

    def _tam(ad):
        """Hucre degeri ad'in tamami olmali (istege bagli birim sutunuyla)."""
        izinli = {ad.lower()} | ({f"{ad} {birim}".lower()} if birim else set())
        return sag.lower() in izinli

    if _tam(BILINMIYOR):
        if c in BILINMEYEBILEN:
            return BILINMIYOR, ""
        return None, "Değer 'Bilinmiyor' yazıyor ama bu alan zorunludur."
    if c in DEGER:
        for kod, ad in DEGER[c].items():
            if _tam(ad):
                return float(kod), ""
        secenek = ", ".join(DEGER[c].values())
        return None, f"Değer tanınmadı: '{sag[:30]}'. Geçerli seçenekler: {secenek}."
    x = _sayi_al(sag, birim)
    if x is None:
        return None, f"Değer sayı değil: '{sag[:30]}'. Yalnızca sayı ya da sayı ve birim ({birim}) yazılmalıdır."
    if c in TAM_SAYI and abs(x - round(x)) > 1e-9:
        return None, f"Değer tam sayı olmalı, bulunan {str(x).replace('.', ',')}."
    lo, hi = FIZYOLOJIK[c]
    if not lo <= x <= hi:
        return None, (f"Değer {str(x).rstrip('0').rstrip('.').replace('.', ',')} {birim} fizyolojik olarak mümkün değil "
                      f"(beklenen {lo} ile {hi} arası).")
    vlo, vhi = aralik[c]
    if not vlo <= x <= vhi:
        return None, (f"Değer {str(x).rstrip('0').rstrip('.').replace('.', ',')} {birim} bu panelin eğitim verisi aralığının dışında "
                      f"({str(vlo).rstrip('0').rstrip('.').replace('.', ',')} ile "
                      f"{str(vhi).rstrip('0').rstrip('.').replace('.', ',')} arası). Güvenilir tahmin yapılamaz.")
    return (int(round(x)) if c in TAM_SAYI else float(x)), ""


def oku(bayt):
    """PDF baytlarindan 13 ozelligi okur ve dogrular. Sonuc nesnesi dondurur."""
    s = Sonuc(degerler={c: None for c in OZELLIKLER})
    if not bayt:
        s.genel_hata = "Dosya boş."
        return s
    metin, hata = _metin_cikar(bayt)
    if hata:
        s.genel_hata = hata
        return s
    satirlar = _satirlar(metin)
    if not any(SABLON_ISARETI in sat for sat in satirlar):
        s.genel_hata = "Bu panelin rapor şablonu değil. Yalnızca bu panelin kendi örnek raporları okunur."
        return s
    aralik = veri_araligi()
    for c in OZELLIKLER:
        d, h = _alan_oku(c, satirlar, aralik)
        s.degerler[c] = d
        if h:
            s.hatalar.append((ETIKET[c][0], h))
    return s


def kopya_mi(degerler):
    """Degerler Cleveland'in herhangi bir satirinin 13 degerinin tamami ile ayniysa True."""
    X, _ = yukle_veri()
    v = np.array([np.nan if degerler[c] == BILINMIYOR else float(degerler[c]) for c in OZELLIKLER])
    A = X[OZELLIKLER].to_numpy(float)
    ayni = (np.isclose(A, v) | (np.isnan(A) & np.isnan(v))).all(axis=1)
    return bool(ayni.any())
