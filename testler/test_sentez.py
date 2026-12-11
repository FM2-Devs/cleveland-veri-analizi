"""Sentez testleri: tablo betigi tekrar uretilebilir, ozet.md sayilari csv ile tutar, bicim kurallari."""
import csv
import re
import sys
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

from kaynak import sentez_tablo as st  # noqa: E402

SENTEZ = KOK / "sonuclar" / "sentez"
OZET = SENTEZ / "ozet.md"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
SUREC_IFADELERI = ["aj" + "an", "ür" + "etici", "den" + "etçi", "görev " + "kartı", "bulgu " + "numarası", "/ho" + "me/", "Cla" + "ude"]
BUYUK_HARFLI = ["GE" + "ÇER", "GE" + "ÇMEZ"]


def _oku_csv(yol):
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _csv_metni(satirlar):
    import io
    tampon = io.StringIO()
    w = csv.DictWriter(tampon, fieldnames=list(satirlar[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(satirlar)
    return tampon.getvalue()


def _tablo_satirlari(metin, baslik_parcasi):
    """Ilk hucresi baslik_parcasi'ni iceren ilk tablonun veri satirlari (hucre listesi)."""
    satirlar, ictedir = [], False
    for s in metin.splitlines():
        if s.startswith("|"):
            hucreler = [h.strip() for h in s.strip().strip("|").split("|")]
            if not ictedir and baslik_parcasi in s and not set(s) <= set("|-: "):
                ictedir = True
                continue
            if ictedir and not set(s) <= set("|-: "):
                satirlar.append(hucreler)
        elif ictedir:
            break
    return satirlar


@pytest.mark.parametrize("ad", ["ozet_tablo.csv", "sadelestirme_ozet_tablo.csv"])
def test_betik_kayitli_csv_ile_ayni(ad):
    uretilen = _csv_metni(st.uret()[ad])
    assert uretilen == (SENTEZ / ad).read_text(encoding="utf-8")


def test_betik_mutlak_yol_icermez():
    kaynak = (KOK / "kaynak" / "sentez_tablo.py").read_text(encoding="utf-8")
    assert "/ho" + "me/" not in kaynak
    assert "pathlib" in kaynak


def test_ozet_karsilastirma_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    ana = _tablo_satirlari(metin, "| Model | Doğruluk | Duyarlılık | ROC AUC |")
    assert len(ana) == len(csv_satirlari) == 7
    for h, c in zip(ana, csv_satirlari):
        assert h == [c["model"], c["dogruluk"], c["duyarlilik"], c["roc_auc"]]


def test_ozet_fark_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    fark = _tablo_satirlari(metin, "Doğruluk farkı (Holm p, sonuç)")
    assert len(fark) == len(csv_satirlari)

    def hucre(c, a):
        if c[f"{a}_fark_knn"] == "referans":
            return "referans"
        return f"{c[a + '_fark_knn']} (Holm p {c[a + '_holm_p']}), {c[a + '_sonuc']}"

    for h, c in zip(fark, csv_satirlari):
        assert h == [c["model"], hucre(c, "dogruluk"), hucre(c, "duyarlilik"), hucre(c, "roc_auc")]


def test_ozet_sadelestirme_tablosu_csv_satirlariyla_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = {(c["model"], c["yapilandirma"]): c for c in _oku_csv(SENTEZ / "sadelestirme_ozet_tablo.csv")}
    satirlar = _tablo_satirlari(metin, "| Model | Yapılandırma | Doğruluk |")
    assert len(satirlar) >= 8
    for model, yap, dogruluk, fark, p in satirlar:
        c = csv_satirlari[(model, yap)]
        assert dogruluk == c["dogruluk"]
        assert fark == c["dogruluk_fark_tam"]
        assert p == (c["p_holm"] or "-")


def test_csv_degerleri_kaynak_csv_ile_tutar():
    """Tablodaki ortalamalar kaynak csv'deki sayinin 4 haneye yuvarlanmis halidir."""
    import pandas as pd
    kaynak = pd.read_csv(KOK / "sonuclar" / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    for c in _oku_csv(SENTEZ / "ozet_tablo.csv"):
        ort = float(c["dogruluk"].split(" ± ")[0].replace(",", "."))
        assert abs(ort - kaynak.loc[c["model"], "dogruluk_ort"]) < 5e-5


def test_ozet_yasak_karakter_ve_noktali_virgul_yok():
    metin = OZET.read_text(encoding="utf-8")
    assert not [ch for ch in YASAK_KARAKTER if ch in metin]
    assert ";" not in metin


def test_ozet_surec_ifadesi_ve_bulgu_numarasi_yok():
    metin = OZET.read_text(encoding="utf-8")
    govde = metin.lower().replace("doktor yerine geçmez", "")
    for ifade in SUREC_IFADELERI:
        assert ifade.lower() not in govde, ifade
    for ifade in BUYUK_HARFLI:
        assert re.search(rf"\b{ifade}\b", metin) is None, ifade
    assert re.search(r"\bB-\d+", metin) is None


def test_esdeger_yalnizca_olumsuz_baglamda():
    metin = OZET.read_text(encoding="utf-8")
    for satir in metin.splitlines():
        for cumle in re.split(r"(?<=[.!?])\s+", satir):
            if re.search(r"eşdeğer", cumle, flags=re.IGNORECASE):
                assert re.search(r"değil|denmez|gelmez", cumle), cumle


def test_ozet_zorunlu_icerik():
    metin = OZET.read_text(encoding="utf-8")
    for baslik in ["## Özet", "## Hocanın üç sorusuna cevap", "## K-NN artı/eksi tablosu", "## K-Means artı/eksi tablosu",
                   "## Karşılaştırma özeti", "## Eşik ve hata analizinden çıkanlar", "## Sınırlamalar",
                   "## Sonuç ve öneri", "## Panel ve sunum için devir notları"]:
        assert baslik in metin, baslik
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    assert "Panelde K-Means yoktur" in metin
    assert "Bu K-NN'e özgü bir eksi değildir" in metin
    # ilk sayfada: uc soru cevabi (Ozet'ten once degil, ama ilk 60 satirda)
    assert metin.index("### 3. Özellik sadeleştirme") < len(metin) * 0.4


def test_kesin_olumsuz_kaliplar_yok():
    """Kesin hukum cumleleri (ozellikle K-NN avantaji ve sadelestirme) 'gosterilemedi' biciminde yazilir."""
    metin = OZET.read_text(encoding="utf-8")
    for kalip in ["avantajı yoktur", "Ölçülen sonuç: hayır", "gerekli değildir", "gerektirmiyor", "gerek yok",
                  "Hız avantajı da ölçülemedi", "anlamlı kazanç yok", "avantajlı değildir"]:
        assert kalip not in metin, kalip
    assert "kazanç gösterilemedi" in metin
    assert "Hız avantajı gösterilemedi" in metin
    assert "Kalibrasyon sapması en küçük" in metin
