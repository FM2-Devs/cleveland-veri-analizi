"""PDF rapor okuma (yalnizca bu panelin kendi rapor sablonu).

Streamlit'ten bagimsiz saf fonksiyonlar. Okunan PDF diske yazilmaz, bellekte islenir. Serbest bicimli PDF'ten tahmin yapilmaz: sablon isareti yoksa reddedilir.

Egitim amaclidir, doktor yerine gecmez.
"""
# io: PDF baytlarini bellekte dosya gibi okumak icin. logging: kutuphane uyarilarini kisitlamak.
# re: duzenli ifade (regex) ile hucre bicimi denetimi. sys: arama yolu. dataclasses: sonuc kutusu.
# pathlib: yol islemleri.
import io
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Proje kokunu bu dosyanin konumundan bulur.
KOK = Path(__file__).resolve().parent.parent
# pypdf kutuphanesinin ayrintili uyarilari kapatilir (bozuk PDF'lerde gurultu yapmasin).
logging.getLogger("pypdf").setLevel(logging.CRITICAL)
# kaynak paketi bulunabilsin diye proje koku arama yoluna eklenir.
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

# numpy: kopya kontrolunde karsilastirma. kaynak.veri: ozellik listeleri ve egitim verisi.
import numpy as np  # noqa: E402

from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402

# Rapor sablonunun isaret satiri: bu satir yoksa PDF reddedilir (serbest bicimli PDF'ten tahmin yapilmaz).
SABLON_ISARETI = "Rapor şablonu: KALP-PANEL-SABLON-1"
# Eksik degeri gosteren metin (yalnizca ca ve thal icin gecerli).
BILINMIYOR = "Bilinmiyor"
# Veride eksik deger olabilen iki ozellik.
BILINMEYEBILEN = ("ca", "thal")

# Raporda gorunen etiket ve birim (tek yer: etiket esleme tablosu).
# Okuma bu etiketlerle satirlari bulur, ornek rapor uretimi de ayni tabloyu kullanir.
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

# Kategorik alanlarin raporda yazan degerleri. Anahtar kod, deger raporda yazan metin.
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
# Tam sayi olmasi gereken alanlar (yas, kan basinci, kolesterol, kalp hizi).
TAM_SAYI = ("age", "trestbps", "chol", "thalach")

# Fizyolojik olarak mumkun deger sinirlari (bunlarin disi gercek olamaz, yazim hatasi sayilir).
# Fizyolojik olarak mumkun sayida sinirlar (bunlarin disi gercek olamaz)
FIZYOLOJIK = {
    "age": (1, 120), "trestbps": (40, 300), "chol": (50, 1000),
    "thalach": (30, 260), "oldpeak": (-5.0, 12.0),
}


# Egitim verisindeki gercek en kucuk ve en buyuk deger. Bu araligin disindaki girdide model gercekten bilmedigi bolgeden tahmin yapacagi icin deger reddedilir.
def veri_araligi():
    """Egitim verisindeki gercek min ve maks (sayisal alanlar)."""
    X, _ = yukle_veri()
    return {c: (float(X[c].min()), float(X[c].max())) for c in SAYISAL}


# Okuma sonucunu tasiyan basit kutu (dataclass).
@dataclass
class Sonuc:
    # degerler: ozellik -> okunan deger. hatalar: (alan adi, mesaj) listesi. genel_hata: dosyanin tamamini ilgilendiren hata.
    degerler: dict = field(default_factory=dict)   # ozellik -> sayi, BILINMIYOR ya da None
    hatalar: list = field(default_factory=list)    # (alan adi, mesaj)
    genel_hata: str = ""

    # tamam: hata yok ve tum alanlar dolu mu.
    @property
    def tamam(self):
        return not self.genel_hata and not self.hatalar and all(v is not None for v in self.degerler.values())


# Bir hucreyi sayiya cevirir, bicim uygun degilse None doner.
def _sayi_al(metin, birim=""):
    """Hucre yalnizca '<sayi>' ya da '<sayi> <birim>' ise sayiyi dondurur, aksi halde None.

    Yalnizca ASCII rakam, istege bagli isaret, nokta ya da virgul ondalik. Ek metin, bilimsel gosterim, bolme isareti, birden cok sayi ve baska yazi sistemlerinin rakamlari reddedilir.
    """
    # Birim varsa sayidan sonra bosluk ve birim yazilabilir (ornegin 120 mm Hg).
    ek = rf"(?:\s+{re.escape(birim)})?" if birim else ""
    # fullmatch: tum metin desene uymali. Ondalik ayraci nokta ya da virgul olabilir, sonra noktaya cevrilir.
    m = re.fullmatch(rf"([-+]?[0-9]+(?:[.,][0-9]+)?){ek}", metin.strip(), flags=re.IGNORECASE)
    return float(m.group(1).replace(",", ".")) if m else None


# PDF'ten ham metni cikarir. Cikti: (metin, hata mesaji). Basarida hata bos, hatada metin None.
def _metin_cikar(bayt):
    # pypdf yalnizca gerektiginde ice aktarilir.
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        # PDF baytlari bellekte acilir, diske yazilmaz.
        okuyucu = PdfReader(io.BytesIO(bayt))
        # Sifreli ve bos PDF anlasilir hata mesajiyla reddedilir.
        if okuyucu.is_encrypted:
            return None, "PDF şifreli, okunamadı."
        if len(okuyucu.pages) == 0:
            return None, "PDF boş, hiç sayfası yok."
        # Her sayfanin metni cikarilir. Metni olmayan sayfa bos dize olur.
        parcalar = [(s.extract_text() or "") for s in okuyucu.pages]
    # Bozuk dosyada kutuphanenin atabilecegi hata turleri yakalanir, panel cokmez.
    except (PyPdfError, ValueError, OSError, KeyError, TypeError, AttributeError, IndexError):
        return None, "PDF dosyası açılamadı: bozuk olabilir ya da PDF değil."
    # Sayfalar satir sonlariyla birlestirilir.
    metin = "\n".join(parcalar)
    # Hic metin yoksa (taranmis goruntu olabilir) okunamaz, cunku goruntuden okuma yapilmaz.
    if not metin.strip():
        return None, "PDF içinde okunabilir metin yok (taranmış görüntü olabilir). Yalnızca bu panelin rapor şablonu okunur."
    return metin, ""


# Metni satirlara boler, ardisik bosluklari teke indirir, bos satirlari atar.
def _satirlar(metin):
    return [re.sub(r"\s+", " ", s).strip() for s in metin.splitlines() if s.strip()]


# Tek bir ozelligi satirlardan okur ve dogrular. Cikti: (deger, hata mesaji).
def _alan_oku(c, satirlar, aralik):
    """Tek alani okur: (deger, hata_mesaji). Deger: sayi, BILINMIYOR ya da None."""
    # Raporda bu alanin etiketiyle baslayan satir aranir.
    etiket = ETIKET[c][0]
    bulunan = [s for s in satirlar if s.startswith(etiket + " ") or s == etiket]
    # Etiket hic yoksa ya da birden cok kez geciyorsa belirsizlik oldugu icin deger okunmaz.
    if not bulunan:
        return None, "Raporda bu alan bulunamadı."
    if len(bulunan) > 1:
        return None, "Raporda bu alan birden çok kez geçiyor."
    # Etiketten sonraki kisim hucre degeridir.
    sag = bulunan[0][len(etiket):].strip()
    if not sag:
        return None, "Alan var ama değer yazılmamış."
    birim = ETIKET[c][1]

    # Hucre degeri verilen adin tamami olmali (birimle birlikte de olabilir). Kismi eslesme kabul edilmez.
    def _tam(ad):
        """Hucre degeri ad'in tamami olmali (istege bagli birim sutunuyla)."""
        izinli = {ad.lower()} | ({f"{ad} {birim}".lower()} if birim else set())
        return sag.lower() in izinli

    # 'Bilinmiyor' yalnizca ca ve thal icin gecerlidir, digerlerinde zorunlu alan eksik sayilir.
    if _tam(BILINMIYOR):
        if c in BILINMEYEBILEN:
            return BILINMIYOR, ""
        return None, "Değer 'Bilinmiyor' yazıyor ama bu alan zorunludur."
    # Kategorik alanlarda yazi, kodlardan birinin etiketiyle birebir eslesmelidir.
    if c in DEGER:
        for kod, ad in DEGER[c].items():
            if _tam(ad):
                return float(kod), ""
        secenek = ", ".join(DEGER[c].values())
        return None, f"Değer tanınmadı: '{sag[:30]}'. Geçerli seçenekler: {secenek}."
    # Sayisal alanlarda hucre yalnizca sayi (ve birim) olmali.
    x = _sayi_al(sag, birim)
    if x is None:
        return None, f"Değer sayı değil: '{sag[:30]}'. Yalnızca sayı ya da sayı ve birim ({birim}) yazılmalıdır."
    # Tam sayi olmasi gereken alanlarda ondalik deger reddedilir.
    if c in TAM_SAYI and abs(x - round(x)) > 1e-9:
        return None, f"Değer tam sayı olmalı, bulunan {str(x).replace('.', ',')}."
    # Once fizyolojik sinir kontrolu (yazim hatasi yakalamak icin).
    lo, hi = FIZYOLOJIK[c]
    if not lo <= x <= hi:
        return None, (f"Değer {str(x).rstrip('0').rstrip('.').replace('.', ',')} {birim} fizyolojik olarak mümkün değil "
                      f"(beklenen {lo} ile {hi} arası).")
    # Sonra egitim verisinin gercek araligi: modelin bilmedigi bolgede tahmin yapilmaz.
    vlo, vhi = aralik[c]
    if not vlo <= x <= vhi:
        return None, (f"Değer {str(x).rstrip('0').rstrip('.').replace('.', ',')} {birim} bu panelin eğitim verisi aralığının dışında "
                      f"({str(vlo).rstrip('0').rstrip('.').replace('.', ',')} ile "
                      f"{str(vhi).rstrip('0').rstrip('.').replace('.', ',')} arası). Güvenilir tahmin yapılamaz.")
    # Gecerli deger tam sayi alanlarda int, digerlerinde float olarak dondurulur.
    return (int(round(x)) if c in TAM_SAYI else float(x)), ""


# Disaridan cagrilan ana islev: PDF baytlarini okuyup 13 ozelligin hepsini dogrular.
def oku(bayt):
    """PDF baytlarindan 13 ozelligi okur ve dogrular. Sonuc nesnesi dondurur."""
    # Baslangicta tum alanlar None. Okunduklari yerde dolar.
    s = Sonuc(degerler={c: None for c in OZELLIKLER})
    # Bos dosya reddedilir.
    if not bayt:
        s.genel_hata = "Dosya boş."
        return s
    # Ham metin cikarilir. Hata varsa tek bir genel hata olarak biter.
    metin, hata = _metin_cikar(bayt)
    if hata:
        s.genel_hata = hata
        return s
    # Satirlar hazirlanir ve sablon isareti aranir. Isaret yoksa dosya bu panelin raporu degildir.
    satirlar = _satirlar(metin)
    if not any(SABLON_ISARETI in sat for sat in satirlar):
        s.genel_hata = "Bu panelin rapor şablonu değil. Yalnızca bu panelin kendi örnek raporları okunur."
        return s
    # Veri araligi bir kez hesaplanip tum alanlara verilir.
    aralik = veri_araligi()
    # Her alan bagimsiz okunur: bir alan hataliysa digerleri yine okunur, hata listesine eklenir.
    for c in OZELLIKLER:
        d, h = _alan_oku(c, satirlar, aralik)
        s.degerler[c] = d
        if h:
            s.hatalar.append((ETIKET[c][0], h))
    return s


# Girilen 13 degerin egitim verisindeki bir hastayla birebir ayni olup olmadigini soyler.
def kopya_mi(degerler):
    """Degerler Cleveland'in herhangi bir satirinin 13 degerinin tamami ile ayniysa True."""
    X, _ = yukle_veri()
    # Karsilastirma vektoru: 'Bilinmiyor' nan olur.
    v = np.array([np.nan if degerler[c] == BILINMIYOR else float(degerler[c]) for c in OZELLIKLER])
    # Egitim verisi sayisal matris olarak alinir.
    A = X[OZELLIKLER].to_numpy(float)
    # isclose: ondalik sayilar icin kucuk fark toleransi. Iki taraf da nan ise eslesme sayilir.
    # all(axis=1): bir satirin 13 degeri birden esli olmali.
    ayni = (np.isclose(A, v) | (np.isnan(A) & np.isnan(v))).all(axis=1)
    # Herhangi bir satir tamamen esliyorsa True.
    return bool(ayni.any())
