"""panel.pdf_oku ve panel.ornek_rapor_uret testleri: okuma, dogrulama, sentetik raporlar.

Panel modulleri proje kokunden degil panel/ klasorunden ice aktarilir
(panel kendi icinde ayni sekilde calisir).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

PANEL = Path(__file__).resolve().parent.parent / "panel"
sys.path.insert(0, str(PANEL))

import ornek_rapor_uret as uret  # noqa: E402
import pdf_oku as po  # noqa: E402
from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402

RAPORLAR = PANEL / "ornek_raporlar"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
TESHIS_ISARETLERI = ("hastalık var", "hastalık yok", "tanı", "teşhis", "etiket", "hastalıklı", "sağlıklı")


def _yazi_tipi_var():
    return any(Path(a).exists() and Path(b).exists() for a, b in uret.YAZI_ADAYLARI)


yazi_tipi_gerekli = pytest.mark.skipif(
    not _yazi_tipi_var(), reason="DejaVu Sans yazi tipi sistemde yok, PDF uretimi yapilamaz")


@pytest.fixture(scope="module")
def xy():
    return yukle_veri()


def _oku(no):
    return po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())


def _metin(yol_ya_da_bayt):
    from pypdf import PdfReader
    kaynak = io.BytesIO(yol_ya_da_bayt) if isinstance(yol_ya_da_bayt, bytes) else str(yol_ya_da_bayt)
    return [s.extract_text() for s in PdfReader(kaynak).pages]


@pytest.fixture
def pdf_uret(tmp_path, monkeypatch):
    """Verilen hasta degerleriyle sablona uygun bir PDF uretir (bayt dondurur)."""
    uret._yazi_tipi()
    monkeypatch.setattr(uret, "CIKTI", tmp_path)

    def uret_(hasta, no=7):
        return uret.uret(no, hasta).read_bytes()
    return uret_


def _temel_hasta():
    return dict(uret.HASTALAR[1])


# ---- 6 ornek rapor ---------------------------------------------------------
def _beklenen(c, x):
    return po.BILINMIYOR if x == po.BILINMIYOR else float(x)


@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_rapor_okunur_ve_degerler_betikle_ayni(no):
    sn = _oku(no)
    assert sn.tamam and not sn.hatalar and not sn.genel_hata
    for c in OZELLIKLER:
        assert sn.degerler[c] == _beklenen(c, uret.HASTALAR[no][c]), (no, c)
    assert len(sn.degerler) == 13


def test_rapor_04_ca_thal_bilinmiyor():
    sn = _oku(4)
    assert sn.degerler["ca"] == po.BILINMIYOR and sn.degerler["thal"] == po.BILINMIYOR


def test_rapor_06_beklenen_hatalari_verir():
    sn = _oku(6)
    assert not sn.tamam and not sn.genel_hata
    hatali = dict(sn.hatalar)
    assert "fizyolojik" in hatali[po.ETIKET["trestbps"][0]]
    assert "fizyolojik" in hatali[po.ETIKET["chol"][0]]
    assert "bulunamadı" in hatali[po.ETIKET["oldpeak"][0]]
    assert len(sn.hatalar) == 3
    # hatali alanlar bos birakilir, saglam alanlar okunur
    assert sn.degerler["trestbps"] is None and sn.degerler["chol"] is None and sn.degerler["oldpeak"] is None
    assert sn.degerler["age"] == 52


# ---- uretim belirleyici ----------------------------------------------------
@yazi_tipi_gerekli
def test_uretim_belirleyici(tmp_path, monkeypatch):
    """Betik ikinci kez calisinca depodaki PDF ile bayt bayt ayni dosyalar cikar."""
    uret._yazi_tipi()
    monkeypatch.setattr(uret, "CIKTI", tmp_path)
    for no, h in uret.HASTALAR.items():
        yeni = uret.uret(no, h).read_bytes()
        assert yeni == (RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes(), f"rapor_{no:02d} degisti"
        assert uret.uret(no, h).read_bytes() == yeni


# ---- sentetik hastalar -----------------------------------------------------
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_sentetik_hasta_cleveland_kopyasi_degil(no):
    h = uret.HASTALAR[no]
    assert not po.kopya_mi(h)


def test_kopya_mi_gercek_satiri_yakalar(xy):
    X, _ = xy
    satir = {c: (po.BILINMIYOR if np.isnan(X.iloc[0][c]) else float(X.iloc[0][c])) for c in OZELLIKLER}
    assert po.kopya_mi(satir)
    satir["age"] = satir["age"] + 1
    assert not po.kopya_mi(satir)


@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_sentetik_degerler_veri_araliginda(no, xy):
    X, _ = xy
    h = uret.HASTALAR[no]
    for c in OZELLIKLER:
        if h[c] == po.BILINMIYOR:
            assert c in po.BILINMEYEBILEN
        elif c in po.DEGER:
            assert int(h[c]) in po.DEGER[c]
            assert X[c].min() <= h[c] <= X[c].max() or c in ("sex", "fbs", "exang")
        else:
            assert X[c].min() <= h[c] <= X[c].max(), (no, c)


def test_rapor_06_aralik_disi():
    h = uret.HASTALAR[6]
    lo, hi = po.FIZYOLOJIK["trestbps"]
    assert not lo <= h["trestbps"] <= hi
    lo, hi = po.FIZYOLOJIK["chol"]
    assert not lo <= h["chol"] <= hi
    assert h["oldpeak"] is None


# ---- dogrulama araliklari veriden turer ------------------------------------
def test_veri_araligi_verinin_gercek_min_maks(xy):
    X, _ = xy
    a = po.veri_araligi()
    assert set(a) == set(SAYISAL)
    for c in SAYISAL:
        assert a[c] == (float(X[c].min()), float(X[c].max()))


@yazi_tipi_gerekli
@pytest.mark.parametrize("c", ["age", "trestbps", "chol", "thalach", "oldpeak"])
def test_veri_araligi_siniri_kabul_ustu_ret(c, pdf_uret):
    lo, hi = po.veri_araligi()[c]
    adim = 0.1 if c == "oldpeak" else 1
    # sinirdaki degerler kabul edilir
    for sinir in (lo, hi):
        h = _temel_hasta()
        h[c] = sinir if c == "oldpeak" else int(sinir)
        sn = po.oku(pdf_uret(h))
        assert sn.tamam, (c, sinir, sn.hatalar)
    # veri araligi disi: fizyolojik sinirin icindeyse veri araligi mesaji verir
    ust = round(hi + adim, 1)
    h = _temel_hasta()
    h[c] = ust if c == "oldpeak" else int(ust)
    sn = po.oku(pdf_uret(h))
    assert not sn.tamam
    (ad, mesaj), = sn.hatalar
    assert ad == po.ETIKET[c][0]
    assert "eğitim verisi aralığının dışında" in mesaj or "fizyolojik" in mesaj
    if po.FIZYOLOJIK[c][0] <= ust <= po.FIZYOLOJIK[c][1]:
        assert "eğitim verisi aralığının dışında" in mesaj
        assert str(int(hi) if c != "oldpeak" else hi).replace(".", ",") in mesaj
    alt = round(lo - adim, 1)
    if po.FIZYOLOJIK[c][0] <= alt:
        h = _temel_hasta()
        h[c] = alt if c == "oldpeak" else int(alt)
        sn = po.oku(pdf_uret(h))
        assert not sn.tamam and len(sn.hatalar) == 1


@yazi_tipi_gerekli
def test_fizyolojik_disi_deger_reddedilir(pdf_uret):
    h = _temel_hasta()
    h["age"] = 200
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert ad == "Yaş" and "fizyolojik" in mesaj


@yazi_tipi_gerekli
def test_eksik_alan_reddedilir(pdf_uret):
    h = _temel_hasta()
    h["thalach"] = None
    sn = po.oku(pdf_uret(h))
    assert not sn.tamam
    assert sn.hatalar == [(po.ETIKET["thalach"][0], "Raporda bu alan bulunamadı.")]
    assert sn.degerler["thalach"] is None


@yazi_tipi_gerekli
def test_tur_hatasi_reddedilir(pdf_uret):
    h = _temel_hasta()
    h["chol"] = "iki yüz"          # sayi degil
    h["sex"] = "Belirsiz"          # tanimsiz kategori
    h["age"] = 44.5                # tam sayi olmali
    sn = po.oku(pdf_uret(h))
    hatali = dict(sn.hatalar)
    assert "sayı değil" in hatali[po.ETIKET["chol"][0]]
    assert "tanınmadı" in hatali[po.ETIKET["sex"][0]]
    assert "tam sayı" in hatali[po.ETIKET["age"][0]]
    assert len(sn.hatalar) == 3


@yazi_tipi_gerekli
def test_bilinmiyor_yalniz_ca_ve_thal_icin(pdf_uret):
    h = _temel_hasta()
    h["ca"] = po.BILINMIYOR
    h["thal"] = po.BILINMIYOR
    assert po.oku(pdf_uret(h)).tamam
    h2 = _temel_hasta()
    h2["age"] = po.BILINMIYOR
    sn = po.oku(pdf_uret(h2))
    assert not sn.tamam and "zorunludur" in dict(sn.hatalar)["Yaş"]


# ---- sablon disi ve bozuk PDF ----------------------------------------------
def _canvas_pdf(yaz=None, sifre=None):
    from reportlab.pdfgen import canvas
    tampon = io.BytesIO()
    kw = {"invariant": 1}
    if sifre:
        from reportlab.lib.pdfencrypt import StandardEncryption
        kw["encrypt"] = StandardEncryption(sifre, canPrint=0)
    c = canvas.Canvas(tampon, **kw)
    if yaz:
        c.drawString(72, 700, yaz)
    else:
        c.rect(72, 600, 100, 50)
    c.showPage()
    c.save()
    return tampon.getvalue()


def test_sablon_disi_pdf_reddedilir():
    sn = po.oku(_canvas_pdf("Yas 44 Kolesterol 205 serbest bicimli belge"))
    assert sn.genel_hata and "şablonu değil" in sn.genel_hata
    assert not sn.tamam


def test_bos_dosya_reddedilir():
    sn = po.oku(b"")
    assert sn.genel_hata == "Dosya boş." and not sn.tamam


@pytest.mark.parametrize("bayt", [b"merhaba bu bir pdf degil", b"%PDF-1.4\nbozuk icerik\n%%EOF", b"\x00\x01\x02" * 50])
def test_bozuk_dosya_reddedilir(bayt):
    sn = po.oku(bayt)
    assert sn.genel_hata and not sn.tamam
    assert "açılamadı" in sn.genel_hata or "boş" in sn.genel_hata


def test_metinsiz_pdf_reddedilir():
    sn = po.oku(_canvas_pdf(None))
    assert "metin yok" in sn.genel_hata and not sn.tamam


def test_sifreli_pdf_reddedilir():
    sn = po.oku(_canvas_pdf("gizli", sifre="parola"))
    assert "şifreli" in sn.genel_hata and not sn.tamam


def test_okuma_diske_yazmaz(tmp_path, monkeypatch):
    """oku() bellekte calisir: cwd bos bir klasorken hicbir dosya olusmaz."""
    monkeypatch.chdir(tmp_path)
    po.oku((RAPORLAR / "rapor_01.pdf").read_bytes())
    po.oku(b"bozuk")
    assert list(tmp_path.iterdir()) == []


# ---- rapor icerigi ---------------------------------------------------------
@pytest.mark.parametrize("no", range(1, 7))
def test_rapor_teshis_icermez_ve_bant_var(no):
    sayfalar = _metin(RAPORLAR / f"rapor_{no:02d}.pdf")
    assert sayfalar
    for s in sayfalar:
        assert "SENTETİK ÖRNEK" in s
        assert "Eğitim amaçlıdır, doktor yerine geçmez" in s
    tum = "\n".join(sayfalar).lower()
    for yasak in TESHIS_ISARETLERI:
        assert yasak not in tum, (no, yasak)
    assert "Örnek Hastane, kurgusal".lower() in tum
    assert f"örnek hasta no {no:02d}" in tum


@pytest.mark.parametrize("no", range(1, 7))
def test_rapor_yasak_karakter_yok(no):
    tum = "\n".join(_metin(RAPORLAR / f"rapor_{no:02d}.pdf"))
    assert not [ch for ch in YASAK_KARAKTER if ch in tum]


def test_anahtar_dosyasi_ifadesi_ve_panel_okumaz():
    anahtar = (RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8")
    assert "gerçek tanı değil, tasarım hedefidir" in anahtar
    for yol in list(PANEL.glob("*.py")) + list((PANEL / "sayfalar").glob("*.py")):
        if yol.name == "ornek_rapor_uret.py":
            continue
        assert "ANAHTAR" not in yol.read_text(encoding="utf-8"), yol.name


def test_alti_rapor_dosyasi_var():
    assert sorted(p.name for p in RAPORLAR.glob("*.pdf")) == [f"rapor_0{i}.pdf" for i in range(1, 7)]


# ---- kategorik alanlar tam eslesme ------------------------------------------
@yazi_tipi_gerekli
@pytest.mark.parametrize("c,yazi", [("ca", "10"), ("ca", "2,5"), ("ca", "-1"), ("ca", "1x"),
                                    ("exang", "Varsayım"), ("thal", "Normal kusur"),
                                    ("restecg", "Normal değil"), ("sex", "Erkekler"), ("fbs", "Evet belki")])
def test_kategorik_kismi_eslesme_reddedilir(c, yazi, pdf_uret):
    h = _temel_hasta()
    h[c] = yazi
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert ad == po.ETIKET[c][0]
    assert "tanınmadı" in mesaj and "Geçerli seçenekler" in mesaj
    assert sn.degerler[c] is None


@yazi_tipi_gerekli
def test_tum_gecerli_kategorik_secenekler_okunur(pdf_uret):
    for c, secenekler in po.DEGER.items():
        for kod in secenekler:
            h = _temel_hasta()
            h[c] = kod
            sn = po.oku(pdf_uret(h))
            assert sn.tamam, (c, kod, sn.hatalar)
            assert sn.degerler[c] == float(kod), (c, kod)


# ---- sayisal alanlar tam eslesme (betik birimi her satira ekler: '<deger> <birim>') ----
@yazi_tipi_gerekli
@pytest.mark.parametrize("yazi", ["120/80", "205abc", "172 172", "44.5.1", "1e3", "٣٥", "1 2", "12 mm Hg x",
                                  "abc", "--5", "5,", ",5", "1,2,3", "12 atım/dk"])
def test_sayisal_kismi_eslesme_reddedilir(yazi, pdf_uret):
    h = _temel_hasta()
    h["trestbps"] = yazi
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert ad == po.ETIKET["trestbps"][0]
    assert "sayı değil" in mesaj and "mm Hg" in mesaj
    assert sn.degerler["trestbps"] is None


@yazi_tipi_gerekli
@pytest.mark.parametrize("yazi,beklenen", [("130", 130), ("+130", 130),
                                           ("130,0", 130), ("130.0", 130), ("  130  ", 130)])
def test_sayisal_gecerli_bicimler(yazi, beklenen, pdf_uret):
    h = _temel_hasta()
    h["trestbps"] = yazi
    sn = po.oku(pdf_uret(h))
    assert sn.tamam and sn.degerler["trestbps"] == beklenen


@yazi_tipi_gerekli
def test_sayisal_ondalik_ve_isaretler(pdf_uret):
    h = _temel_hasta()
    h["oldpeak"] = "1,5"            # raporda birim sutunu "mm" zaten yanina yazilir
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 1.5
    h["oldpeak"] = "+0.2"
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 0.2
    h["oldpeak"] = "-0,1"          # biçim geçerli, veri aralığı dışı olduğu için başka mesajla reddedilir
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert "sayı değil" not in mesaj
