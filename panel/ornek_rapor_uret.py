"""Sentetik ornek rapor betigi (6 PDF).

Calistirma (proje kokunden):
    .venv/bin/python panel/ornek_rapor_uret.py

Hastalar elle sabitlenmis degerlerdir (rastgelelik yok), PDF ciktisi deterministiktir (sabit tarih ve kimlik). Hicbiri Cleveland satirlarinin kopyasi degildir (assert).
Bunlar gercek hasta degildir. Egitim amaclidir, doktor yerine gecmez.
"""
# sys ve Path: arama yolunu ayarlamak ve dosya yollari icin.
import sys
from pathlib import Path

# Panel klasoru: pdf_oku ve cikti klasoru buradan bulunur. Proje koku ve panel klasoru arama yoluna eklenir, boylece 'kaynak' paketi ve pdf_oku import edilebilir.
PANEL = Path(__file__).resolve().parent
sys.path.insert(0, str(PANEL.parent))
sys.path.insert(0, str(PANEL))

# reportlab: PDF uretimi. colors/pagesizes/styles/units: renk, sayfa boyutu, paragraf stili ve mm birimi.
# pdfmetrics ve TTFont: Turkce karakterleri gosterebilen yazi tipi kaydi. platypus: sayfa ogeleri (paragraf, bosluk, tablo).
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

# pdf_oku: rapor etiketleri ve sablon isareti ortak kullanilir, boylece uretilen rapor okunabilir olur.
# OZELLIKLER: 13 ozellik adi.
import pdf_oku as po  # noqa: E402
from kaynak.veri import OZELLIKLER  # noqa: E402

# Cikti klasoru ve Turkce karakterleri iceren yazi tipi dosyasi adaylari (isletim sistemine gore yol degisir).
CIKTI = PANEL / "ornek_raporlar"
YAZI_ADAYLARI = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
]
# Bilinmiyor metni: ca ve thal icin kullanilir.
B = po.BILINMIYOR

# Her rapor: (no, deger sozlugu, rapordan cikarilacak alanlar). Degerler elle sabitlenmistir, sentetiktir ve rastgelelik yoktur, boylece PDF ciktisi her calistirmada ayni olur.
HASTALAR = {
    1: dict(age=44, sex=0, cp=2, trestbps=118, chol=205, fbs=0, restecg=0, thalach=172, exang=0, oldpeak=0.2, slope=1, ca=0, thal=3),
    2: dict(age=63, sex=1, cp=4, trestbps=145, chol=267, fbs=0, restecg=2, thalach=118, exang=1, oldpeak=2.4, slope=2, ca=2, thal=7),
    3: dict(age=57, sex=1, cp=3, trestbps=136, chol=252, fbs=0, restecg=1, thalach=138, exang=1, oldpeak=1.2, slope=2, ca=1, thal=3),
    4: dict(age=61, sex=1, cp=4, trestbps=140, chol=244, fbs=0, restecg=2, thalach=128, exang=1, oldpeak=2.0, slope=2, ca=B, thal=B),
    5: dict(age=59, sex=1, cp=3, trestbps=150, chol=212, fbs=0, restecg=2, thalach=157, exang=0, oldpeak=1.6, slope=1, ca=3, thal=3),
    # 06 bozuk: kan basinci ve kolesterol aralik disi, ST cokmesi satiri hic yok
    6: dict(age=52, sex=0, cp=3, trestbps=420, chol=1450, fbs=0, restecg=0, thalach=150, exang=0, oldpeak=None, slope=1, ca=0, thal=3),
}


# Turkce karakterli PDF icin ilk bulunan yazi tipi cifti (normal, kalin) kaydedilir. Hic yoksa durulur.
def _yazi_tipi():
    for normal, kalin in YAZI_ADAYLARI:
        if Path(normal).exists() and Path(kalin).exists():
            pdfmetrics.registerFont(TTFont("Rapor", normal))
            pdfmetrics.registerFont(TTFont("Rapor-Kalin", kalin))
            return
    raise SystemExit("DejaVu Sans yazı tipi bulunamadı, Türkçe karakterli PDF üretilemedi.")


# Her sayfaya basilan ust uyari seridi ve alt bilgi: sentetik oldugu ve sablon isareti. Sablon isareti okuyucunun raporu tanimasi icin gereklidir.
def _sayfa(kanvas, belge):
    g, y = A4
    kanvas.saveState()
    kanvas.setFillColor(colors.HexColor("#fdecd8"))
    kanvas.setStrokeColor(colors.HexColor("#d9731a"))
    kanvas.rect(15 * mm, y - 24 * mm, g - 30 * mm, 10 * mm, fill=1, stroke=1)
    kanvas.setFillColor(colors.HexColor("#8a3d00"))
    kanvas.setFont("Rapor-Kalin", 10)
    kanvas.drawCentredString(g / 2, y - 20.5 * mm, "SENTETİK ÖRNEK, gerçek hasta değil, eğitim amaçlı")
    kanvas.setFont("Rapor", 8)
    kanvas.setFillColor(colors.HexColor("#555555"))
    kanvas.drawCentredString(g / 2, 12 * mm, "SENTETİK ÖRNEK, gerçek hasta değil, eğitim amaçlı. Eğitim amaçlıdır, doktor yerine geçmez.")
    kanvas.drawCentredString(g / 2, 8 * mm, po.SABLON_ISARETI)
    kanvas.restoreState()


# Bir degeri rapor hucresine yazilacak metne cevirir (kategorik: etiket, sayisal: virgullu sayi).
def _deger_yazisi(c, x):
    if isinstance(x, str):
        return x  # Bilinmiyor ya da bozuk rapor icin dogrudan yazi
    if c in po.DEGER:
        return po.DEGER[c][int(x)]
    return str(x).replace(".", ",")


# Tek bir rapor PDF'i uretir ve dosya yolunu dondurur.
def uret(no, hasta):
    # Paragraf stilleri (govde, baslik, alt baslik).
    stil = ParagraphStyle("t", fontName="Rapor", fontSize=10)
    baslik = ParagraphStyle("b", fontName="Rapor-Kalin", fontSize=16, spaceAfter=4)
    alt = ParagraphStyle("a", fontName="Rapor", fontSize=10, textColor=colors.HexColor("#444444"), spaceAfter=2)
    yol = CIKTI / f"rapor_{no:02d}.pdf"
    # invariant=1: PDF'e degisken bilgi (uretim zamani, rastgele kimlik) yazilmaz, dosya her seferinde ayni cikar.
    belge = SimpleDocTemplate(str(yol), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                              topMargin=32 * mm, bottomMargin=20 * mm, invariant=1,
                              title=f"Örnek rapor {no:02d} (sentetik)", author="Örnek Hastane, kurgusal")
    # Tablo satirlari: basliktan sonra her ozellik icin etiket, deger, birim. Degeri None olan alan hic yazilmaz.
    satirlar = [["Parametre", "Değer", "Birim"]]
    for c in OZELLIKLER:
        if hasta[c] is None:
            continue  # bozuk raporda bu alan hic yazilmaz
        satirlar.append([po.ETIKET[c][0], _deger_yazisi(c, hasta[c]), po.ETIKET[c][1]])
    # Tablo ve cizgi, dolgu gibi stil ayarlari.
    tablo = Table(satirlar, colWidths=[85 * mm, 60 * mm, 35 * mm], repeatRows=1)
    tablo.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Rapor"), ("FONTNAME", (0, 0), (-1, 0), "Rapor-Kalin"),
        ("FONTSIZE", (0, 0), (-1, -1), 10), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    # Sayfa ogeleri: baslik, alt baslik, hasta no, tablo ve sentetik oldugunu belirten not.
    parcalar = [Paragraph("Örnek Hastane, kurgusal", baslik),
                Paragraph("Kardiyoloji ölçüm raporu (sentetik)", alt),
                Paragraph(f"Örnek hasta No {no:02d}", alt), Spacer(1, 8 * mm), tablo, Spacer(1, 8 * mm),
                Paragraph("Bu belge eğitim panelini denemek için üretilmiş kurgusal bir örnektir. "
                          "Gerçek bir kişiye ya da kuruma ait değildir.", stil)]
    # Her sayfaya ayni uyari ve alt bilgi cizilir.
    belge.build(parcalar, onFirstPage=_sayfa, onLaterPages=_sayfa)
    return yol


# Tum ornek raporlari uretir. Cleveland'daki gercek bir hastanin kopyasi olmadigi dogrulanir (assert).
def main():
    _yazi_tipi()
    CIKTI.mkdir(exist_ok=True)
    # Bozuk rapor (6 numarali) bilerek aralik disi deger icerdigi icin kopya kontrolunden muaftir.
    for no, h in HASTALAR.items():
        tam = {c: (h[c] if h[c] is not None else 0) for c in OZELLIKLER}
        if no != 6:
            assert not po.kopya_mi(tam), f"rapor {no:02d} Cleveland satırının kopyası"
        print(uret(no, h).name)


# Dosya dogrudan calistirildiginda raporlar uretilir.
if __name__ == "__main__":
    main()
