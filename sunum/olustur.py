"""Sunum sitesini uretir: sunum/index.html (tek dosya, internetsiz acilir).

Kullanim (proje kokunden):  .venv/bin/python sunum/olustur.py

Proje kodu (kaynak, testler, panel, requirements.txt) okunup sayfaya gomulur, sozdizimi renklendirmesi tokenize ile burada yapilir.
Sayilar sonuclar/ altindaki CSV dosyalarindan okunur, elle sayi yazilmaz. Kod ya da sonuc degisince betik yeniden calistirilir.
"""
# ast: panel/tema.py'deki renk paletini streamlit'i ice aktarmadan okumak icin. csv, json, re: veri okuma ve gomme.
# html: kaçislama. keyword, tokenize, io: Python kodunu renklendirmek icin. pathlib: yollar.
import ast
import csv
import html
import io
import json
import keyword
import re
import sys
import tokenize
from pathlib import Path

SUNUM = Path(__file__).resolve().parent
KOK = SUNUM.parent
sys.path.insert(0, str(KOK))

# Dosya adlarinin baglandigi GitHub taban adresi (tek yerde durur).
GITHUB_TABAN = "https://github.com/FM2-Devs/cleveland-veri-analizi/blob/main/"
# Cevrimici panelin adresi (Streamlit Community Cloud).
PANEL_ADRESI = "https://cleveland-data-analysis.streamlit.app/"

# Sayfada gorunmemesi gereken karakterler: kodlanmis (sayisal varlik) olarak yazilir, ekranda ayni gorunur. Betikte kacis kodu olarak tutulur.
YASAK = set("\u00b7\u2014\u2013\u2022\u2026\u2192\u2190\u2191\u2193\u2713\u2714\u2605\u00b1")


def guvenli(metin, tirnak=False):
    """HTML kaçisi yapar, yasak ve genis (ornegin emoji) karakterleri sayisal varlige cevirir."""
    s = html.escape(metin, quote=tirnak)
    return "".join(f"&#{ord(c)};" if (c in YASAK or ord(c) >= 0x2000) else c for c in s)


def tr(x, ond=1):
    """Ondalik virgullu sayi metni."""
    return f"{x:.{ond}f}".replace(".", ",")


def yuzde(x, ond=1):
    """0,8156 gibi orani %81,6 olarak yazar."""
    return "%" + tr(x * 100, ond)


def csv_oku(yol):
    with open(KOK / yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------
# Gomulecek dosyalar ve renklendirme
# --------------------------------------------------------------------------
def dosya_listesi():
    """Gomulecek dosyalar: kaynak/*.py, testler/*.py ve requirements.txt (git ls-files ile depodakiler)."""
    import subprocess
    adlar = subprocess.run(["git", "ls-files"], cwd=KOK, capture_output=True, text=True, check=True).stdout.splitlines()
    yollar = [KOK / p for p in sorted(adlar)
              if ((p.startswith(("kaynak/", "testler/")) and p.endswith(".py")) or p == "requirements.txt") and (KOK / p).exists()]
    return [p for p in yollar if p.read_text(encoding="utf-8").strip()]


def renklendir(metin, py=True):
    """Dosyayi satir satir HTML'e cevirir. Doner: satir basina bir HTML metni listesi."""
    satirlar = metin.split("\n")
    sinif = [[""] * len(s) for s in satirlar]

    def boya(bas, son, k):
        (r1, c1), (r2, c2) = bas, son
        for r in range(r1, r2 + 1):
            if r - 1 >= len(sinif):
                break
            a = c1 if r == r1 else 0
            b = c2 if r == r2 else len(satirlar[r - 1])
            for c in range(a, min(b, len(sinif[r - 1]))):
                sinif[r - 1][c] = k

    if py:
        try:
            tokenler = list(tokenize.generate_tokens(io.StringIO(metin).readline))
        except (tokenize.TokenError, IndentationError):
            tokenler = []
        onceki = None
        for i, t in enumerate(tokenler):
            if t.type == tokenize.COMMENT:
                boya(t.start, t.end, "c")
            elif t.type in (tokenize.STRING, getattr(tokenize, "FSTRING_START", -1),
                            getattr(tokenize, "FSTRING_MIDDLE", -1), getattr(tokenize, "FSTRING_END", -1)):
                boya(t.start, t.end, "s")
            elif t.type == tokenize.NUMBER:
                boya(t.start, t.end, "n")
            elif t.type == tokenize.NAME:
                if keyword.iskeyword(t.string):
                    boya(t.start, t.end, "k")
                elif onceki is not None and onceki.string in ("def", "class"):
                    boya(t.start, t.end, "f")
                elif i + 1 < len(tokenler) and tokenler[i + 1].string == "(" and tokenler[i + 1].start == t.end:
                    boya(t.start, t.end, "a")
            if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                onceki = t
    cikti = []
    for s, kl in zip(satirlar, sinif):
        # Satir basi bosluklari her zaman sinifsiz kalir (cok satirli dizelerde de), girinti kesmek guvenli olsun.
        for c in range(len(s) - len(s.lstrip(" "))):
            kl[c] = ""
        parca, i = [], 0
        while i < len(s):
            j = i
            while j < len(s) and kl[j] == kl[i]:
                j += 1
            kes = guvenli(s[i:j])
            parca.append(f'<span class="{kl[i]}">{kes}</span>' if kl[i] else kes)
            i = j
        cikti.append("".join(parca))
    return cikti


DOSYALAR = {}   # goreli yol -> metin satirlari
RENKLI = {}     # goreli yol -> html satirlari
for _p in dosya_listesi():
    _g = _p.relative_to(KOK).as_posix()
    _m = _p.read_text(encoding="utf-8").rstrip("\n")
    DOSYALAR[_g] = _m.split("\n")
    RENKLI[_g] = renklendir(_m, py=_g.endswith(".py"))


# --------------------------------------------------------------------------
# Satir bulma yardimcilari (kod degisince numaralar kendiliginden guncellenir)
# --------------------------------------------------------------------------
def bul(dosya, metin, baslangic=0, tam=False):
    """metni iceren (tam=True ise satirin tamami metin olan) ilk satirin numarasi (1 tabanli)."""
    for i in range(baslangic, len(DOSYALAR[dosya])):
        s = DOSYALAR[dosya][i]
        if (s.strip() == metin) if tam else (metin in s):
            return i + 1
    raise ValueError(f"{dosya} icinde bulunamadi: {metin}")


def yorum_satiri(s):
    return s.strip().startswith("#")


def docstring_satirlari(dosya):
    """Dosyadaki docstring satirlarinin (1 tabanli) kumesi."""
    agac = ast.parse("\n".join(DOSYALAR[dosya]))
    kume = set()
    for d in ast.walk(agac):
        if isinstance(d, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and d.body:
            ilk = d.body[0]
            if isinstance(ilk, ast.Expr) and isinstance(ilk.value, ast.Constant) and isinstance(ilk.value.value, str):
                kume.update(range(ilk.lineno, ilk.end_lineno + 1))
    return kume


_GIZLI = {}


def gizli_satirlar(dosya):
    """Yalnizca tam dosya penceresinde gorunen satirlar (1 tabanli): tek basina yorum satirlari ve docstring satirlari."""
    if dosya in _GIZLI:
        return _GIZLI[dosya]
    satir = DOSYALAR[dosya]
    if dosya.endswith(".py"):
        kume = set(docstring_satirlari(dosya))
        for t in tokenize.generate_tokens(io.StringIO("\n".join(satir) + "\n").readline):
            if t.type == tokenize.COMMENT and not satir[t.start[0] - 1][:t.start[1]].strip():
                kume.add(t.start[0])
    else:
        kume = {i + 1 for i, x in enumerate(satir) if yorum_satiri(x)}
    _GIZLI[dosya] = kume
    return kume


def yukari_yorum(dosya, a):
    """a'nin hemen ustundeki yorum ve dekorator satirlarini kapsayacak sekilde baslangic satirini yukari ceker."""
    while a > 1 and (yorum_satiri(DOSYALAR[dosya][a - 2]) or DOSYALAR[dosya][a - 2].lstrip().startswith("@")):
        a -= 1
    return a


def aralik(dosya, bas, bitis, ara=None, bitis_tam=False):
    """bas metninin ilk gectigi satirdan (ara'dan sonra aranir) bitis metnine kadar (a, b) satir araligi."""
    basla = bul(dosya, ara) if ara else 1
    a = bul(dosya, bas, basla - 1)
    b = bul(dosya, bitis, a - 1, tam=bitis_tam)
    return yukari_yorum(dosya, a), b


def fonksiyon_araligi(dosya, ad):
    """def ad satirindan gövde sonuna kadar (a, b)."""
    d = bul(dosya, f"def {ad}(")
    b = d
    for i in range(d, len(DOSYALAR[dosya])):
        s = DOSYALAR[dosya][i]
        if s and not s[0].isspace() and not s.startswith(")"):
            break
        if s.strip():
            b = i + 1
    return yukari_yorum(dosya, d), b


def bag(dosya, a=None, b=None, etiket=None, ara=None):
    """Tiklaninca goruntuleyiciyi acan dosya baglantisi."""
    if ara is not None:
        a = bul(dosya, ara)
    ad = etiket or (f"{dosya}:{a}" + (f"-{b}" if b and b != a else "") if a else dosya)
    ozn = "".join(f' data-{k}="{v}"' for k, v in (("a", a), ("b", b or a)) if v)
    return f'<a class="kb" href="#" data-d="{dosya}"{ozn}>{guvenli(ad)}</a>'


def gh_url(dosya, a=None, b=None):
    """Dosyanin GitHub sayfasi; satir araligi biliniyorsa #L<a>-L<b> eklenir."""
    son = ""
    if a:
        son = f"#L{a}" + (f"-L{b}" if b and b != a else "")
    return GITHUB_TABAN + dosya + son


def gh_dugme(dosya, a=None, b=None, etiket="GitHub'da aç"):
    """Dosyayi GitHub'da yeni sekmede acan dugme."""
    return f'<a class="dugme gh-dugme" href="{gh_url(dosya, a, b)}" target="_blank" rel="noopener">{guvenli(etiket)}</a>'


def gh_ad(dosya, a=None, b=None):
    """Dosya adini GitHub'a baglanan kod metni olarak yazar."""
    return f'<a class="gh-ad" href="{gh_url(dosya, a, b)}" target="_blank" rel="noopener"><code>{dosya}</code></a>'


# --------------------------------------------------------------------------
# Kod parcasi (aciklamali): kodda yorum satirlari gizli, aciklama sagdaki sutunda elle yazilmis kisa metindir
# --------------------------------------------------------------------------
IZ_BASLIK = {
    "veri": "Veri yükleme: ham dosya tabloya dönüşüyor",
    "onisleme": "Ön işleme: bir hasta hattan geçiyor",
    "ic_ice": "İç içe doğrulama: bir dış katman çalışıyor",
    "knn": "K-NN tahmini: bir hasta kodun içinden geçiyor",
    "kmeans": "K-Means ataması: bir hasta kümeye giriyor",
    "taban": "Çoğunluk tabanı: herkese aynı tahmin",
    "lr": "Lojistik regresyon: katkılar toplanıyor",
    "svm": "SVM: hasta sınırın hangi yanında",
    "rf": "Random Forest: ağaçlar oy veriyor",
}
IZLER = {}   # iz adi -> iz adimlari (gercek kod calistirilarak uretilir)
IZ = {}      # iz adi -> {"ara", "baslik", "html"} listesi (izleri_hesapla doldurur)
OK_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="%s"/></svg>'


def parca(dosya, araliklar, aciklamalar, iz=None):
    """Gercek dosyadan KESINTISIZ satir araliklarini gosterir (yorumlar soluk).

    araliklar: (a, b) ya da (a, b) listesi. aciklamalar: (kod satirinda aranan metin, aciklama) listesi.
    iz: istege bagli, IZ sozlugundeki iz adi ("Calistir" adimlari).
    Aranan metin kod (yorum olmayan) satirlarinda bulunamazsa betik hata verip durur.
    """
    if isinstance(araliklar, tuple):
        araliklar = [araliklar]
    satir = DOSYALAR[dosya]
    gizli = gizli_satirlar(dosya)
    gosterilen = []
    for k, (a, b) in enumerate(araliklar):
        for n in range(a, b + 1):
            if n in gizli:
                continue
            if not satir[n - 1].strip() and gosterilen and not satir[gosterilen[-1][0] - 1].strip():
                continue   # ardisik bos satirlar teke iner
            gosterilen.append((n, k))
    while not satir[gosterilen[0][0] - 1].strip():
        gosterilen.pop(0)
    while not satir[gosterilen[-1][0] - 1].strip():
        gosterilen.pop()
    kodlu = [j for j, (n, _) in enumerate(gosterilen) if satir[n - 1].strip()]
    girinti = min(len(satir[n - 1]) - len(satir[n - 1].lstrip(" ")) for n, _ in gosterilen if satir[n - 1].strip())

    def sira_bul(aranan, son):
        for j in kodlu:
            if j >= son and aranan in satir[gosterilen[j][0] - 1]:
                return j
        raise ValueError(f"{dosya} parcasinda satir bulunamadi: {aranan}")
    eslesme, son = {}, 0
    for i, (aranan, _) in enumerate(aciklamalar):
        j = sira_bul(aranan, son)
        eslesme[j] = i
        son = j + 1
    iz_adimlari = []
    if iz:
        son = 0
        for adim in IZ[iz]:
            j = sira_bul(adim["ara"], son)
            son = j
            iz_adimlari.append({"n": gosterilen[j][0], "b": adim["baslik"], "h": adim["html"]})
    satirlar, onceki = [], None
    for j, (n, k) in enumerate(gosterilen):
        atla = sum(1 for m in range(onceki[0] + 1, n) if m not in gizli and satir[m - 1].strip()) if onceki is not None and k != onceki[1] else 0
        if atla:
            satirlar.append(f'<div class="sat ayrac"><span class="im"></span><span class="no"></span>'
                            f'<code>{bag(dosya, onceki[0] + 1, n - 1, etiket=f"{atla} satır atlandı, tamamı için tıkla")}</code></div>')
        onceki = (n, k)
        i = eslesme.get(j)
        im = f"<b>{i + 1}</b>" if i is not None else ""
        nit = f' data-i="{i}"' if i is not None else ""
        ham = satir[n - 1]
        sinif = "sat" + (" ac" if i is not None else "")
        govde = ham[girinti:]
        bos = len(govde) - len(govde.lstrip(" "))
        # Cok derin hizalama girintileri (devam satirlari) ekranda 8 bosluga indirilir, gorunum dar kalmasin.
        gbos = bos if bos <= 20 else 8
        asili = gbos + 4
        icerik = (" " * gbos + RENKLI[dosya][n - 1][girinti + bos:]) if ham.strip() else ""
        satirlar.append(f'<div class="{sinif}"{nit} data-n="{n}"><span class="im">{im}</span><span class="no">{n}</span>'
                        f'<code style="padding-left:{asili}ch;text-indent:-{asili}ch">{icerik}</code></div>')
    maddeler = "".join(f'<li data-i="{i}"><b>{i + 1}</b><span>{re.sub(r"K-(NN|Means)", r'<span class="nb">K-\1</span>', guvenli(m))}</span></li>' for i, (_, m) in enumerate(aciklamalar))
    etiket = bag(dosya, gosterilen[0][0], gosterilen[-1][0])
    parca.son = (gosterilen[0][0], gosterilen[-1][0])
    iz_dugme, iz_ozn = "", ""
    if iz_adimlari:
        kod_satirlari = []
        for n, _ in gosterilen:
            ham = satir[n - 1]
            bos = len(ham) - len(ham.lstrip(" "))
            gbos = (bos - girinti) if (bos - girinti) <= 20 else 8
            icerik = (" " * max(gbos, 0) + RENKLI[dosya][n - 1][bos:]) if ham.strip() else ""
            kod_satirlari.append([n, icerik, 0])
        IZLER.setdefault(iz, {"ad": IZ_BASLIK[iz], "yer": f"{dosya}:{gosterilen[0][0]}-{gosterilen[-1][0]}", "kod": kod_satirlari, "adimlar": iz_adimlari})
        iz_ozn = f' data-iz="{iz}"'
        iz_dugme = '<button class="dugme iz-dugme">Çalıştır</button>'
    return (f'<figure class="parca"{iz_ozn}><figcaption>{etiket}'
            f'<span class="ipucu">Satırın ya da maddenin üzerine gelin</span><div class="araclar">'
            f'<button class="dugme adim-dugme">Adım adım</button>{iz_dugme}{gh_dugme(dosya, gosterilen[0][0], gosterilen[-1][0])}'
            f'</div></figcaption><div class="parca-govde"><div class="kod">{"".join(satirlar)}</div>'
            f'<div class="acik-sutun"><div class="ust"><h4>Ne yapıyor</h4><ol>{maddeler}</ol></div></div></div></figure>')


def ac_dugme(etiket_ac, etiket_kapat, ek="", sinif="ac-dugme dugme"):
    """Asagi acilan kutuyu acip kapatan dugme. etiket_ac/kapat: metin."""
    return (f'<button class="{sinif}" aria-expanded="false" data-a="{guvenli(etiket_ac, True)}" data-k="{guvenli(etiket_kapat, True)}">'
            f'<span class="ok-i"></span><span class="et">{etiket_ac}</span>{ek}</button>')


def kod_ac(dosya, ad, kanit, figur):
    """Ana bolumlerde kod parcasi: varsayilan kapali, tek satirlik dugme, asagi acilir."""
    ek = f'<code>{dosya}</code><span class="kd-ad">{ad}</span>'
    return (f'<div class="ac kod-ac gir"><div class="kod-ust">{ac_dugme("Kodu göster", "Kodu gizle", ek, "ac-dugme kod-dugme")}</div>'
            f'<p class="kod-kanit">{kanit}</p><div class="ac-kutu"><div class="ac-ic">{figur}</div></div></div>')


def akordeon(dugme_ac, dugme_kapat, icerik, acik=False):
    """Genel asagi acilan kart (yedek bolumler, sozluk tablosu)."""
    return (f'<div class="ac akord gir{" acik tam" if acik else ""}"><div class="kod-ust">{ac_dugme(dugme_ac, dugme_kapat, "", "ac-dugme kod-dugme")}</div>'
            f'<div class="ac-kutu"><div class="ac-ic">{icerik}</div></div></div>')


def altbaslik(ad):
    return f'<h3 class="gir"><span class="nokta"></span>{ad}</h3>'



# --------------------------------------------------------------------------
# Genel parcalar: bolum, yer tutucu, tablo, artı/eksi, grafik karti
# --------------------------------------------------------------------------
def bolum(kimlik, etiket, iddia, icerik, no=None):
    kutu_no = f"<i>{no}</i>" if no else ""
    return (f'<section class="bolum" id="{kimlik}"><div class="kapsayici">'
            f'<div class="etiket gir">{kutu_no}{etiket}</div><h2 class="iddia gir">{iddia}</h2>{icerik}</div></section>')


def tablo(basliklar, satirlar, vurgu=(), sag=()):
    """Basit tablo. sag: sagda hizalanacak sutun numaralari. vurgu: vurgulanan satir numaralari."""
    th = "".join(f'<th class="{"s" if i in sag else ""}">{h}</th>' for i, h in enumerate(basliklar))
    tr_ = ""
    for j, sat in enumerate(satirlar):
        td = "".join(f'<td class="{"s" if i in sag else ""}">{h}</td>' for i, h in enumerate(sat))
        tr_ += f'<tr class="{"vurgu" if j in vurgu else ""}">{td}</tr>'
    return f'<table class="tablo"><thead><tr>{th}</tr></thead><tbody>{tr_}</tbody></table>'


def madde(m, e):
    """Madde metni ile etiketi: son kelime etiketle birlikte sarilir, etiket tek basina satira dusmez."""
    i = m.rfind(" ")
    if i > 0 and "<" not in m[i:]:
        return f'{m[:i]} <span class="son">{m[i + 1:]}<em>{e}</em></span>'
    return f'<span class="son">{m}<em>{e}</em></span>'


def artieksi(artilar, eksiler, ad_arti="Artılar", ad_eksi="Eksiler"):
    """Iki sutunlu kisa artı/eksi kartlari. Her oge (metin, etiket) cifti."""
    def liste(ogeler):
        return "".join(f'<li><i></i><span>{madde(m, e)}</span></li>' for m, e in ogeler)
    return ('<div class="iki gir">'
            f'<div class="kart artieksi"><h4>{ad_arti}</h4><ul>{liste(artilar)}</ul></div>'
            f'<div class="kart artieksi eksi"><h4>{ad_eksi}</h4><ul>{liste(eksiler)}</ul></div></div>')


def pm(metin):
    """'0,8215 <arti-eksi> 0,0353' ya da '0.8215 <arti-eksi> 0.0353' metnini (ort, std) sayilarina cevirir."""
    a, b = re.split(r"\s*\u00b1\s*", metin.strip())
    return float(a.replace(",", ".")), float(b.replace(",", "."))


def puan(x):
    """Fark oranini yuzde puan olarak yazar: +1,2 puan."""
    v = round(x * 100, 1)
    return ("0,0" if v == 0 else f"{v:+.1f}".replace(".", ",")) + " puan"


def kaynak_satiri(*dosyalar, ek=""):
    # Yalnizca dosya adi verilenler, ilk dosyanin klasorunde sayilir.
    klasor = dosyalar[0].rsplit("/", 1)[0] + "/" if "/" in dosyalar[0] else ""
    metin = ", ".join(gh_ad(d if "/" in d else klasor + d) for d in dosyalar)
    return f'<p class="kaynak gir">Kaynak: {metin}. {ek}</p>'


GRAFIKLER = {}


def grafik_karti(kimlik, olcutler, ust_metin="Çubuk ortalama, çizgi bir standart sapma aralığı", kucuk=False, dar=False):
    """Yatay cubuk grafigi. olcutler: ad, maks, bicim, taban, cumle, satirlar (ad, sinif, ort, std)."""
    GRAFIKLER[kimlik] = olcutler
    seg = ""
    if len(olcutler) > 1:
        seg = '<div class="seg" role="tablist">' + "".join(
            f'<button role="tab" data-s="{i}" aria-selected="{"true" if i == 0 else "false"}">{o["ad"]}</button>'
            for i, o in enumerate(olcutler)) + "</div>"
    return (f'<div class="kart gir grafik{" kucuk" if kucuk else ""}{" dar" if dar else ""}" id="{kimlik}" data-id="{kimlik}">'
            f'<div class="grafik-ust">{seg}<span class="uyari-metin">{ust_metin}</span></div>'
            '<div class="g-alan"><div class="g-kutu"><div class="g-govde"></div><div class="g-ust"><div class="g-taban"><span></span></div></div></div>'
            '<div class="g-eksen"><div></div><div class="cetvel"></div></div></div>'
            '<p class="sonuc-cumle"></p></div>')


# --------------------------------------------------------------------------
# Veriler (sonuclar/ ve kaynak/ altindan)
# --------------------------------------------------------------------------
def sabit(dosya, ad):
    m = re.search(rf"^{ad}\s*=\s*(\d+)", "\n".join(DOSYALAR[dosya]), re.M)
    return int(m.group(1))


CV_KAT = sabit("kaynak/degerlendirme.py", "CV_KAT")
CV_TEKRAR = sabit("kaynak/degerlendirme.py", "CV_TEKRAR")
IC_KAT = sabit("kaynak/degerlendirme.py", "IC_KAT")
TOHUM = sabit("kaynak/degerlendirme.py", "TOHUM")

import numpy as np  # noqa: E402
from kaynak.veri import yukle_veri  # noqa: E402
_X, _y = yukle_veri()
N_HASTA, N_OZELLIK = len(_X), _X.shape[1]
N_VAR = int(_y.sum())
N_YOK = N_HASTA - N_VAR

TABLO = {s["model"]: s for s in csv_oku("sonuclar/karsilastirma/karsilastirma_tablo.csv")}
HEDEF = {s["model"]: s for s in csv_oku("sonuclar/karsilastirma/hedef_tablo.csv")}
TESTLER = csv_oku("sonuclar/karsilastirma/eslestirilmis_test_tablo.csv")
OLCEKLEME = csv_oku("sonuclar/knn/olcekleme_tablo.csv")
SADE_OZET = csv_oku("sonuclar/sentez/sadelestirme_ozet_tablo.csv")
K_SECIMI = csv_oku("sonuclar/kmeans/k_secimi_tablo.csv")
DIS_OLCUT = csv_oku("sonuclar/kmeans/dis_olcut_tablo.csv")[0]
ESIK = csv_oku("sonuclar/hata_analizi/esik_ozet_tablo.csv")
ORTUSME = csv_oku("sonuclar/hata_analizi/hata_ortusme_tablo.csv")
YORUMLANAB = {s["model"]: s for s in csv_oku("sonuclar/karsilastirma/yorumlanabilirlik_olcum.csv")}
GRAFIK_MODELLER = [("Çoğunluk tabanı", "taban"), ("Lojistik regresyon", ""), ("K-NN", "knn"),
                   ("K-Means (K eğitimde)", "kmeans"), ("Random Forest", ""), ("SVM", "")]
OLCUTLER = [("dogruluk", "Doğruluk"), ("dengeli_dogruluk", "Dengeli doğruluk"), ("duyarlilik", "Duyarlılık")]
RAKIPLER = ["Lojistik regresyon", "Random Forest", "SVM"]
HEDEF_DUYARLILIK = 0.80


def p_metni(p):
    return "<0,001" if p < 0.001 else tr(p, 3)


def holm(model, olcut, referans="K-NN"):
    for s in TESTLER:
        if s["referans"] == referans and s["model"] == model and s["metrik"] == olcut:
            return float(s["p_holm"])
    raise KeyError((model, olcut))


def karsilastirma_grafigi():
    olcutler = []
    for anahtar, ad in OLCUTLER:
        satirlar = [{"ad": m, "sinif": sinif, "ort": float(TABLO[m][anahtar + "_ort"]), "std": float(TABLO[m][anahtar + "_std"])}
                    for m, sinif in GRAFIK_MODELLER]
        denetimli = ["K-NN"] + RAKIPLER
        sirali = sorted(denetimli, key=lambda m: -float(TABLO[m][anahtar + "_ort"]))
        sira = sirali.index("K-NN") + 1
        knn = float(TABLO["K-NN"][anahtar + "_ort"])
        en_kucuk = min(holm(m, anahtar) for m in RAKIPLER)
        taban_p = holm("Çoğunluk tabanı", anahtar)
        c = (f"<b>{ad}:</b> K-NN {yuzde(knn)} ile dört denetimli model içinde {sira}. sırada. "
             f"Üç rakiple arasındaki fark düzeltmeli testte anlamlı çıkmadı (en küçük p {p_metni(en_kucuk)}). "
             f"Yani <b>fark gösterilemedi</b>, bu eşdeğer oldukları anlamına gelmez. ")
        if taban_p < 0.05:
            c += f"Çoğunluk tabanından ise açıkça iyidir (p {p_metni(taban_p)})."
        if anahtar == "duyarlilik" and not any(HEDEF[m]["duyarlilik_hedef"] == "True" for m in HEDEF):
            c += " Hiçbir model %80 duyarlılık hedefine ulaşamadı."
        taban_d = float(TABLO["Çoğunluk tabanı"][anahtar + "_ort"])
        olcutler.append({"ad": ad, "anahtar": anahtar, "maks": 1, "bicim": "pct", "satirlar": satirlar, "cumle": c,
                         "taban": {"deger": taban_d, "ad": f"çoğunluk tabanı {yuzde(taban_d)}"}})
    return olcutler


# --------------------------------------------------------------------------
# K egrisi (K-NN, K = 1..40) ve PCA dagilimi: proje kodu ile hesaplanir, sabit tohum
# --------------------------------------------------------------------------
def k_egrisi_verisi():
    """K=1..40, SECILEN_PARAMETRELER ayarlariyla (K disinda), 5x10 capraz dogrulama dogrulugu. Sonuc sunum/onbellek_k_egrisi.json'da saklanir."""
    import hashlib
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.knn import knn_hatti, SECILEN_PARAMETRELER as SEC
    anahtar = hashlib.sha256(("secilen:" + "".join("\n".join(DOSYALAR[d]) for d in ("kaynak/knn.py", "kaynak/veri.py", "kaynak/degerlendirme.py"))).encode()).hexdigest()
    onbellek = SUNUM / "onbellek_k_egrisi.json"
    if onbellek.exists():
        eski = json.loads(onbellek.read_text(encoding="utf-8"))
        if eski.get("anahtar") == anahtar:
            return eski["egri"]
    egri = []
    for k in range(1, 41):
        _, o = capraz_dogrula(knn_hatti(**{**SEC, "k": k}), _X, _y)
        egri.append({"k": k, "dogruluk": float(o.loc["dogruluk", "ortalama"]), "std": float(o.loc["dogruluk", "std"])})
    onbellek.write_text(json.dumps({"anahtar": anahtar, "egri": egri}), encoding="utf-8")
    return egri


def k_egrisi_svg():
    egri = k_egrisi_verisi()
    taban = float(TABLO["Çoğunluk tabanı"]["dogruluk_ort"])
    g, y0, y1 = 640, 0.5, 0.9
    sol, sag, ust, alt = 62, 16, 26, 56
    yuk = 330

    def X(k):
        return sol + (k - 1) / 39 * (g - sol - sag)

    def Y(v):
        return ust + (y1 - v) / (y1 - y0) * (yuk - ust - alt)
    p = []
    for v in (0.5, 0.6, 0.7, 0.8, 0.9):
        p.append(f'<line class="izgara-c" x1="{sol}" x2="{g - sag}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text x="{sol - 10}" y="{Y(v) + 6:.1f}" text-anchor="end">%{round(v * 100)}</text>')
    for k in (1, 5, 10, 15, 20, 25, 30, 35, 40):
        p.append(f'<text x="{X(k):.1f}" y="{yuk - alt + 26}" text-anchor="middle">{k}</text>')
    p.append(f'<text x="{(sol + g - sag) / 2}" y="{yuk - 8}" text-anchor="middle">K (komşu sayısı)</text>')
    p.append(f'<line class="taban-c" x1="{sol}" x2="{g - sag}" y1="{Y(taban):.1f}" y2="{Y(taban):.1f}"/>'
             f'<text x="{g - sag - 4}" y="{Y(taban) - 8:.1f}" text-anchor="end" style="fill:var(--t-sinif1)">çoğunluk tabanı {yuzde(taban)}</text>')
    yol = " ".join(("M" if i == 0 else "L") + f"{X(e['k']):.1f} {Y(e['dogruluk']):.1f}" for i, e in enumerate(egri))
    p.append(f'<path class="yol" pathLength="1" d="{yol}"/>')
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    ks = KNN_SEC["k"]
    for e in egri:
        sinif = " sec" if e["k"] == ks else (" vurgu" if e["k"] == 1 else "")
        r = 8 if e["k"] == ks else (6 if e["k"] == 1 else 3)
        p.append(f'<circle class="nokta-c{sinif}" cx="{X(e["k"]):.1f}" cy="{Y(e["dogruluk"]):.1f}" r="{r}"/>')
    k1, kse = egri[0], egri[ks - 1]
    p.append(f'<text class="kalin" x="{X(1) + 12:.1f}" y="{Y(k1["dogruluk"]) + 30:.1f}">K=1: {yuzde(k1["dogruluk"])}</text>')
    p.append(f'<text class="kalin sec-y" x="{X(ks):.1f}" y="{Y(kse["dogruluk"]) + 38:.1f}" text-anchor="middle">K={ks} (seçilen): {yuzde(kse["dogruluk"])}</text>')
    aralik_ = [e["dogruluk"] for e in egri[4:]]
    ad_metrik = {"manhattan": "manhattan", "euclidean": "öklid"}.get(KNN_SEC["metrik"], KNN_SEC["metrik"])
    ad_oy = {"uniform": "eşit oy", "distance": "uzaklığa göre oy"}.get(KNN_SEC["agirlik"], KNN_SEC["agirlik"])
    ozet = (f"Seçilen ayarlarla ({ad_metrik}, {ad_oy}, {KNN_SEC['kodlama']}) K=1'de doğruluk {yuzde(k1['dogruluk'])}'ya düşer, "
            f"K=5 ile 40 arasında {yuzde(min(aralik_))} ile {yuzde(max(aralik_))} arasında düz kalır.")
    svg = f'<svg viewBox="0 0 {g} {yuk}" role="img" aria-label="K değerine göre K-NN doğruluğu">{"".join(p)}</svg>'
    return svg, ozet


def pca_verisi():
    """K-Means (K=2, 5 surekli ozellik) kumeleri ve PCA ile 2 boyuta indirilmis noktalar."""
    from sklearn.decomposition import PCA
    from kaynak.kmeans import kmeans_hatti
    model = kmeans_hatti(k=2).fit(_X)
    kume = model.named_steps["kmeans"].labels_
    Z = model.named_steps["on"].transform(_X)
    pca = PCA(n_components=2, random_state=TOHUM)
    P = pca.fit_transform(Z)
    yv = _y.values
    oranlar = [float(yv[kume == c].mean()) for c in (0, 1)]
    # Kumeler hastalik oranina gore siralanir: kume 1 yuksek orani olandir.
    sira = {0: 0, 1: 1} if oranlar[0] < oranlar[1] else {0: 1, 1: 0}
    return P, np.array([sira[int(c)] for c in kume]), yv, sorted(oranlar), pca.explained_variance_ratio_, np.bincount(kume)


def pca_karti():
    P, kume, yv, oranlar, varyans, adet = pca_verisi()
    g, h, kenar = 640, 280, 34
    x0, x1, y0, y1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()

    def X(v):
        return kenar + 30 + (v - x0) / (x1 - x0) * (g - 2 * kenar - 40)

    def Y(v):
        return h - kenar - 10 - (v - y0) / (y1 - y0) * (h - 2 * kenar - 20)
    daire = "".join(f'<circle class="n k{int(k)} e{int(e)}" cx="{X(a):.1f}" cy="{Y(b):.1f}" r="5"/>' for (a, b), k, e in zip(P, kume, yv))
    eksen = (f'<g class="eksen"><text x="{g / 2}" y="{h - 6}" text-anchor="middle">1. bileşen ({yuzde(varyans[0], 0)} varyans)</text>'
             f'<text transform="translate(18 {h / 2}) rotate(-90)" text-anchor="middle">2. bileşen ({yuzde(varyans[1], 0)} varyans)</text></g>')
    svg = f'<svg data-mod="kume" viewBox="0 0 {g} {h}" role="img" aria-label="Hastaların iki boyutlu dağılımı">{eksen}{daire}</svg>'

    def rozet(renk, metin):
        return f'<span style="display:inline-flex;align-items:center;gap:8px;margin-right:24px"><i style="width:14px;height:14px;border-radius:999px;background:{renk};display:inline-block"></i>{metin}</span>'
    n_yok_kume, n_var_kume = int(adet.min()), int(adet.max())
    kume_not = (f'<p class="pca-not" data-mod="kume">{rozet("var(--t-vurgu)", f"Küme 1: hastalık oranı {yuzde(oranlar[1])}")}'
                f'{rozet("#8e8e93", f"Küme 2: hastalık oranı {yuzde(oranlar[0])}")}</p>')
    etiket_not = (f'<p class="pca-not" data-mod="etiket" hidden>{rozet("var(--t-sinif0)", "Hastalık yok")}{rozet("var(--t-sinif1)", "Hastalık var")}'
                  'Renkler iki grupta da karışık, yani kümeler hastalığı temiz ayırmıyor.</p>')
    return (f'<div class="kart gir pca-kart"><div class="grafik-ust"><div class="seg" role="tablist">'
            '<button role="tab" data-mod="kume" aria-selected="true">Kümeye göre</button>'
            '<button role="tab" data-mod="etiket" aria-selected="false">Gerçek etikete göre</button></div>'
            f'<span class="uyari-metin">{N_HASTA} hasta, 5 sürekli özellik, 2 boyuta indirilmiş</span></div>{svg}{kume_not}{etiket_not}</div>'), oranlar


# --------------------------------------------------------------------------
# "Calistir" izleri: gercek proje kodu calistirilir (ilk dis katman, tohum 42), degerler sayfaya gomulur
# --------------------------------------------------------------------------
def _rozet(etiket):
    return ('<span class="rz r1">Hastalık var</span>' if int(etiket) == 1 else '<span class="rz r0">Hastalık yok</span>')


def _say(v, ond=2):
    if v != v:
        return '<span class="eksik">eksik</span>'
    return tr(float(v), 0) if float(v).is_integer() else tr(float(v), ond)


def _iz_tablo(basliklar, satirlar, vurgu=()):
    th = "".join(f"<th>{h}</th>" for h in basliklar)
    govde = "".join(f'<tr class="{"vurgu" if j in vurgu else ""}">' + "".join(f"<td>{h}</td>" for h in sat) + "</tr>" for j, sat in enumerate(satirlar))
    return f'<table class="tablo kucuk"><thead><tr>{th}</tr></thead><tbody>{govde}</tbody></table>'


def knn_izgarasi():
    """defterler/02_knn.ipynb icindeki IZGARA tanimini okur, proje islevleriyle kurar. Doner: (izgara, {ad: degerler})."""
    from kaynak.veri import onisleme_hatti
    nb = json.loads((KOK / "defterler" / "02_knn.ipynb").read_text(encoding="utf-8"))
    for hucre in nb["cells"]:
        kaynak = "".join(hucre["source"])
        if hucre["cell_type"] == "code" and "IZGARA = {" in kaynak:
            agac = ast.parse(kaynak)
            for d in agac.body:
                if isinstance(d, ast.Assign) and d.targets[0].id == "IZGARA":
                    izgara = eval(compile(ast.Expression(d.value), "izgara", "eval"),
                                  {"range": range, "list": list, "onisleme_hatti": onisleme_hatti})
                    ozet = {k.split("__")[-1]: ([("onehot" if "OneHot" in str(x.transformers[2][1]) else "ordinal") for x in v] if k == "on" else v)
                            for k, v in izgara.items()}
                    return izgara, ozet
    raise ValueError("02_knn.ipynb icinde IZGARA bulunamadi")


class _TekKatman:
    """Yalnizca ilk dis katmani veren bolucu (ic_ice_capraz_dogrula'nin bekledigi arayuz)."""
    def __init__(self, egitim, test):
        self.bolme, self.cvargs = (egitim, test), {"n_splits": CV_KAT}

    def split(self, X, y=None):
        return iter([self.bolme])


def izleri_hesapla():
    from sklearn.model_selection import StratifiedKFold
    from kaynak.degerlendirme import capraz_dogrulama_katmanlari, ic_ice_capraz_dogrula, IC_KAT
    from kaynak.knn import knn_hatti, SECILEN_PARAMETRELER as KNN_SEC
    from kaynak.kmeans import kmeans_hatti
    from kaynak.modeller import en_iyi_model, SECILEN_PARAMETRELER as MOD_SEC
    from kaynak.veri import yukle_ham, yukle_veri, onisleme_hatti, ozellik_adlari, SAYISAL, ORDINAL, KATEGORIK, OZELLIKLER, SUTUNLAR

    df = yukle_ham()
    X, y = yukle_veri()
    egitim, test = next(iter(capraz_dogrulama_katmanlari().split(X, y)))
    hasta = int(next(i for i in test if X.iloc[i].isna().any()))
    h = X.iloc[[hasta]]
    ye = y.iloc[egitim].values
    Xe = X.iloc[egitim]
    iz = {}

    # 1) Veri yukleme
    ilk3 = _iz_tablo(["Sütun", "1. satır", "2. satır", "3. satır"], [[c] + [_say(df.iloc[i][c], 1) for i in range(3)] for c in SUTUNLAR])
    num_say = df["num"].value_counts().sort_index()
    y10 = " ".join(str(int(v)) for v in y.iloc[:10])
    n10 = " ".join(str(int(v)) for v in df["num"].iloc[:10])
    eksik = {c: int(n) for c, n in X.isna().sum().items() if n}
    iz["veri"] = [
        {"ara": "df = pd.read_csv(", "baslik": "Ham dosya okunur, '?' işaretleri NaN olur.",
         "html": f'<p class="iz-ozet">yukle_ham() tablosu: <b>{df.shape[0]} satır x {df.shape[1]} sütun</b>. İlk üç satır (sütun sütun yazıldı):</p><div class="kaydir">{ilk3}</div>'},
        {"ara": 'df["num"] = df["num"].astype(int)', "baslik": "Hedef sütunu tam sayı olur (0 ile 4).",
         "html": '<p class="iz-ozet">num değerlerine göre hasta sayısı:</p>' + _iz_tablo(["num", "hasta"], [[str(int(k)), str(int(v))] for k, v in num_say.items()])},
        {"ara": "df = yukle_ham()", "baslik": "yukle_veri önce ham tabloyu alır.",
         "html": f'<p class="iz-ozet">df boyutu: <b>{df.shape[0]} x {df.shape[1]}</b>. Eksik hücreler hâlâ NaN, hiçbir doldurma yapılmadı.</p>'},
        {"ara": "X = df[OZELLIKLER]", "baslik": "Yalnızca 13 özellik sütunu alınır.",
         "html": f'<p class="iz-ozet">X boyutu: <b>{X.shape[0]} x {X.shape[1]}</b></p><p class="iz-ozet"><code>{", ".join(OZELLIKLER)}</code></p>'
                 f'<p class="iz-ozet">Eksik değerler: {", ".join(f"{c} {n} hücre" for c, n in eksik.items())}</p>'},
        {"ara": 'y = (df["num"] > 0)', "baslik": "Hedef ikiye çevrilir.",
         "html": f'<p class="iz-ozet">İlk 10 hastada <code>num</code>: <b>{n10}</b></p><p class="iz-ozet">İkiye çevrilmiş <code>y</code>: <b>{y10}</b></p>'
                 f'<p class="iz-ozet">Sayım: Hastalık yok <b>{int((y == 0).sum())}</b>, Hastalık var <b>{int((y == 1).sum())}</b></p>'},
        {"ara": "return X, y", "baslik": "Çıktı: X ham ve eksikli, y ikili.",
         "html": f'<p class="iz-ozet">X: {X.shape[0]} x {X.shape[1]} (eksikli, ölçeklenmemiş). y: {len(y)} değer, yalnızca 0 ve 1.</p>'},
    ]

    # 2) On isleme: ilk dis katmanin egitim bolumunde ogrenilir, test bolumunden bir hastaya uygulanir
    on = onisleme_hatti("onehot").fit(X.iloc[egitim])
    sayisal = on.named_transformers_["sayisal"]
    ordinal = on.named_transformers_["ordinal"]
    kat = on.named_transformers_["kategorik"]
    ad = ozellik_adlari(on)
    vek = on.transform(h)[0]
    baslik = (f'<p class="iz-ozet">Öğrenme yalnızca <b>{len(egitim)}</b> eğitim satırından yapıldı. '
              f'Hasta test bölümünden (tablodaki {hasta + 1}. satır), öğrenmeye katılmadı.</p>')
    def doldurulmus(ham, ogrenilen):
        return ogrenilen if ham != ham else ham
    sat_say = []
    for c, med in zip(SAYISAL, sayisal.named_steps["doldur"].statistics_):
        sat_say.append([c, _say(h.iloc[0][c]), _say(med) + " (medyan)", _say(doldurulmus(h.iloc[0][c], med))])
    ca_dol = ordinal.named_steps["doldur"].statistics_[0]
    ca_ol = ordinal.transform(h[ORDINAL])[0][0]
    sat_say.append(["ca", _say(h.iloc[0]["ca"]), _say(ca_dol) + " (en sık)", _say(doldurulmus(h.iloc[0]["ca"], ca_dol))])
    sc = sayisal.named_steps["olcek"]
    sc2 = ordinal.named_steps["olcek"]
    olcek_satir = [[c, _say(m), _say(s), _say(v)] for c, m, s, v in zip(SAYISAL, sc.mean_, sc.scale_, sayisal.transform(h[SAYISAL])[0])]
    olcek_satir.append(["ca", _say(sc2.mean_[0]), _say(sc2.scale_[0]), _say(ca_ol)])
    kat_dol = kat.named_steps["doldur"].statistics_
    kat_satir = [[c, _say(h.iloc[0][c]), _say(m) + " (en sık)", _say(m if h.iloc[0][c] != h.iloc[0][c] else h.iloc[0][c])] for c, m in zip(KATEGORIK, kat_dol)]
    kod = kat.named_steps["kodla"]
    oh = kod.get_feature_names_out(KATEGORIK)
    sutun_kodu = {c: [n for n in oh if n.startswith(c + "_")] for c in KATEGORIK}
    deger = dict(zip(ad, vek))
    chip = ""
    for c in KATEGORIK:
        chip += f'<div class="oh-sat"><code>{c}</code>' + "".join(
            f'<span class="oh {"bir" if deger[n] == 1 else ""}" title="{n}">{n.split("_")[-1].replace(".0", "")}<i>{int(deger[n])}</i></span>' for n in sutun_kodu[c]) + "</div>"
    son = "".join(f'<span class="vk"><code>{a}</code> {_say(v)}</span>' for a, v in zip(ad, vek))
    iz["onisleme"] = [
        {"ara": "SimpleImputer(", "baslik": "Doldurma: değerler yalnızca eğitimden öğrenilir.",
         "html": baslik + _iz_tablo(["Sütun", "Hastanın ham değeri", "Eğitimden öğrenilen", "Doldurulmuş değer"], sat_say,
                                    vurgu=[i for i, r in enumerate(sat_say) if "eksik" in r[1]])},
        {"ara": "StandardScaler(", "baslik": "Ölçekleme: ortalama ve std eğitimden gelir.",
         "html": baslik + _iz_tablo(["Sütun", "Eğitim ortalaması", "Eğitim std", "Hastanın ölçekli değeri"], olcek_satir)},
        {"ara": "kategorik = Pipeline(", "baslik": "Kategorik sütunlarda en sık değerle doldurma.",
         "html": baslik + _iz_tablo(["Sütun", "Hastanın ham değeri", "Eğitimden öğrenilen", "Doldurulmuş değer"], kat_satir, vurgu=[i for i, r in enumerate(kat_satir) if "eksik" in r[1]])},
        {"ara": '"kodla", kodlayici', "baslik": "One-hot: kategori başına 0 ya da 1 sütunu.",
         "html": f'<p class="iz-ozet">Sütun sayısı <b>{len(OZELLIKLER)}</b> iken <b>{len(ad)}</b> oldu. Hastanın kodları (koyu olan 1):</p><div class="oh-kutu">{chip}</div>'},
        {"ara": "return ColumnTransformer(", "baslik": "Çıktı: hastanın tek satırlık sayısal vektörü.",
         "html": f'<p class="iz-ozet">Hasta artık <b>{len(vek)}</b> sütunluk bir vektör. Test bölümüne yalnızca dönüştürme uygulandı.</p><div class="vk-kutu">{son}</div>'},
    ]

    # 3) Ic ice CV, tek dis katman: gercek ic_ice_capraz_dogrula cagrisi
    izgara, ozet = knn_izgarasi()
    n_komb = 1
    for v in izgara.values():
        n_komb *= len(v)
    tablo_, _, secilen = ic_ice_capraz_dogrula(knn_hatti(), izgara, X, y, katmanlar=_TekKatman(egitim, test), skorlama="dengeli_dogruluk")
    ic = StratifiedKFold(n_splits=IC_KAT, shuffle=True, random_state=TOHUM)
    ic_boy = [len(t) for _, t in ic.split(X.iloc[egitim], ye)]
    p = secilen[0]["parametreler"]
    en_iyi = {"K": p["knn__n_neighbors"], "ağırlık": p["knn__weights"], "metrik": p["knn__metric"],
              "kodlama": "onehot" if "OneHot" in str(p["on"].transformers[2][1]) else "ordinal"}
    dogru = int(round(float(tablo_.loc[0, "dogruluk"]) * len(test)))
    iz["ic_ice"] = [
        {"ara": "for i, (egitim, test) in enumerate", "baslik": "Dış döngü: 1. katman.",
         "html": f'<div class="izgara iz-say u3"><div><b>{len(egitim)}</b><span>eğitim satırı</span></div><div><b>{len(test)}</b><span>test satırı</span></div><div><b>{len(egitim) + len(test)}</b><span>toplam hasta</span></div></div>'},
        {"ara": "ic = StratifiedKFold", "baslik": "İç bölücü eğitim bölümünü 5 parçaya böler.",
         "html": f'<p class="iz-ozet">{len(egitim)} eğitim satırı {IC_KAT} iç parçaya bölündü: <b>{" + ".join(str(b) for b in ic_boy)}</b> satır. Test satırları bu bölmede yok.</p>'},
        {"ara": "arama = GridSearchCV(", "baslik": "Her kombinasyon her iç katta denenir.",
         "html": f'<div class="izgara iz-say u3"><div><b>{n_komb}</b><span>denenen kombinasyon</span></div><div><b>{IC_KAT}</b><span>iç kat</span></div><div><b>{n_komb * IC_KAT}</b><span>iç model eğitimi</span></div></div>'
                 f'<p class="iz-ozet">K: {ozet["n_neighbors"][0]} ile {ozet["n_neighbors"][-1]}, ağırlık: {", ".join(ozet["weights"])}, metrik: {", ".join(ozet["metric"])}, kodlama: {", ".join(ozet["on"])}</p>'},
        {"ara": "arama.fit(", "baslik": "Seçim yalnızca dış eğitim bölümünde yapılır.",
         "html": _iz_tablo(["En iyi ayar", "Değer"], [[k, str(v)] for k, v in en_iyi.items()] + [["iç skor (dengeli doğruluk)", yuzde(secilen[0]["ic_skor"])]])},
        {"ara": "yt = arama.predict(", "baslik": "Dış test bölümü yalnızca şimdi kullanılır.",
         "html": f'<div class="izgara iz-say u3"><div><b>{yuzde(float(tablo_.loc[0, "dogruluk"]))}</b><span>dış test doğruluğu</span></div><div><b>{dogru} / {len(test)}</b><span>doğru tahmin</span></div><div><b>{yuzde(secilen[0]["ic_skor"])}</b><span>iç skor (karşılaştırma için)</span></div></div>'},
    ]

    # 4) K-NN tahmini (nihai ayarlarla, ayni egitim bolumu)
    m = knn_hatti(**KNN_SEC).fit(X.iloc[egitim], ye)
    z = m[:-1].transform(h)
    knn = m.named_steps["knn"]
    uz, ix = knn.kneighbors(z)
    etk = ye[ix[0]]
    var = int(etk.sum())
    tahmin = int(m.predict(h)[0])
    gercek = int(y.iloc[hasta])
    komsu = _iz_tablo(["Sıra", "Uzaklık", "Etiket"], [[str(i + 1), tr(float(d), 3), _rozet(e)] for i, (d, e) in enumerate(zip(uz[0], etk))])
    iz["knn"] = [
        {"ara": "on = onisleme_hatti", "baslik": "Hasta ön işlemeden geçer.",
         "html": f'<p class="iz-ozet">Hasta {len(OZELLIKLER)} değerden <b>{z.shape[1]}</b> sütunluk, eğitimden öğrenilen ölçekle ölçeklenmiş vektöre çevrildi. İlk beş değer: <code>{" ".join(tr(float(v), 2) for v in z[0][:5])}</code></p>'},
        {"ara": "KNeighborsClassifier(", "baslik": "Eğitim kayıtları saklanır, en yakın komşular bulunur.",
         "html": f'<p class="iz-ozet">Saklanan kayıt: <b>{knn._fit_X.shape[0]} x {knn._fit_X.shape[1]}</b>. K={knn.n_neighbors}, metrik {knn.metric}, oy {knn.weights}. En yakın {knn.n_neighbors} komşu:</p><div class="kaydir">{komsu}</div>'},
        {"ara": "n_neighbors=k", "baslik": "Komşular oy kullanır.",
         "html": f'<div class="izgara iz-say u3"><div><b>{var}</b><span>Hastalık var oyu</span></div><div><b>{len(etk) - var}</b><span>Hastalık yok oyu</span></div><div><b>{len(etk)}</b><span>toplam komşu</span></div></div>'},
        {"ara": "return Pipeline", "baslik": "Çoğunluk oyu tahmin olur.",
         "html": f'<p class="iz-ozet">Tahmin: {_rozet(tahmin)} ({var if tahmin else len(etk) - var} / {len(etk)} oy)</p><p class="iz-ozet">Gerçek etiket: {_rozet(gercek)} ({"doğru" if tahmin == gercek else "yanlış"} tahmin)</p>'},
    ]

    # 5) K-Means atama
    km = kmeans_hatti(k=2).fit(X.iloc[egitim])
    zk = km["on"].transform(h)
    kk = km["kmeans"]
    etiket_k = kk.labels_
    oran = [float(ye[etiket_k == c].mean()) for c in (0, 1)]
    n_k = [int((etiket_k == c).sum()) for c in (0, 1)]
    ad_k = {c: ("Küme 1" if oran[c] == max(oran) else "Küme 2") for c in (0, 1)}
    uzak = kk.transform(zk)[0]
    atanan = int(km.predict(h)[0])
    iz["kmeans"] = [
        {"ara": "_on_adimlar(", "baslik": "Yalnızca 5 sürekli sütun, ölçeklenmiş.",
         "html": _iz_tablo(SAYISAL, [[tr(float(v), 2) for v in zk[0]]]) + '<p class="iz-ozet">İkili ve kategorik sütunlar K-Means\'e girmez.</p>'},
        {"ara": "adimlar.append", "baslik": "Hasta en yakın merkeze atanır.",
         "html": _iz_tablo(["Küme", "Merkez uzaklığı", "Eğitim hasta sayısı"], [[ad_k[c], tr(float(uzak[c]), 3), str(n_k[c])] for c in (0, 1)], vurgu=[atanan])
                 + f'<p class="iz-ozet">Atanan: <b>{ad_k[atanan]}</b> (daha yakın merkez)</p>'},
        {"ara": "return Pipeline", "baslik": "Kümenin hastalık oranı, kümeleme bittikten sonra ölçülür.",
         "html": _iz_tablo(["Küme", "Eğitimde hastalık oranı"], [[ad_k[c], yuzde(oran[c])] for c in (0, 1)], vurgu=[atanan])
                 + f'<p class="iz-ozet">K-Means etiketi hiç görmedi. Hastanın gerçek etiketi: {_rozet(gercek)}</p>'},
    ]
    # 6) Ayni hasta, ayni ilk dis katman: 6 modelin tahmini (gercek kurucu: en_iyi_model, SECILEN_PARAMETRELER ile)
    adlar6 = [("Çoğunluk tabanı", "taban"), ("Lojistik regresyon", "lr"), ("K-NN", "knn"), ("K-Means", "kmeans"), ("Random Forest", "rf"), ("SVM", "svm")]
    modeller = {k: en_iyi_model(k).fit(Xe, ye) for _, k in adlar6}
    tahmin6 = {k: int(modeller[k].predict(h)[0]) for _, k in adlar6}

    def ozet_tablo():
        satir = [[ad, _rozet(tahmin6[k]), "doğru" if tahmin6[k] == gercek else "yanlış"] for ad, k in adlar6]
        return ('<p class="iz-ozet iz-ayrac"><b>Aynı hasta için 6 modelin tahmini</b> (gerçek etiket: ' + _rozet(gercek) + ')</p>'
                + _iz_tablo(["Model", "Tahmin", "Sonuç"], satir))
    ozet6 = ozet_tablo()

    def yoklugu(v):
        return f'{_rozet(int(v))}'

    # taban
    tb = modeller["taban"]
    sayi_e = np.bincount(ye, minlength=2)
    tah_t = tb.predict(X.iloc[test])
    tek, say_t = np.unique(tah_t, return_counts=True)
    dogru_t = float((tah_t == y.iloc[test].values).mean())
    iz["taban"] = [
        {"ara": "onisleme_hatti(kodlama)", "baslik": "Ortak ön işleme yine ilk adımdır.",
         "html": f'<p class="iz-ozet">Hasta ölçeklenmiş ve kodlanmış {tb["on"].transform(h).shape[1]} sütunluk vektöre çevrilir, ama model bunu kullanmaz.</p>'},
        {"ara": "DummyClassifier(strategy", "baslik": "Eğitimde yalnızca sınıf sayıları sayılır.",
         "html": _iz_tablo(["Eğitim sınıfı", "Hasta sayısı"], [["Hastalık yok", str(int(sayi_e[0]))], ["Hastalık var", str(int(sayi_e[1]))]], vurgu=[int(np.argmax(sayi_e))])
                 + f'<p class="iz-ozet">Çoğunluk sınıfı: {_rozet(int(np.argmax(sayi_e)))} Bu sınıf her zaman tahmin edilecek.</p>'},
        {"ara": "DummyClassifier(strategy", "baslik": "Her hastaya aynı tahmin.",
         "html": f'<p class="iz-ozet">Test bölümündeki {len(test)} hastanın hepsine verilen tahmin: ' + ", ".join(f'{_rozet(int(t))} ({int(n)} hasta)' for t, n in zip(tek, say_t))
                 + f'. Doğru oranı <b>{yuzde(dogru_t)}</b>, yani bu katmandaki çoğunluk oranı.</p>' + ozet6},
    ]

    # lojistik regresyon
    lr = modeller["lr"]
    zl = np.asarray(lr["on"].transform(h))[0]
    adl = ozellik_adlari(lr["on"])
    katsayi = lr["model"].coef_[0]
    katki = katsayi * zl
    karar_l = float(katki.sum() + lr["model"].intercept_[0])
    if abs(karar_l - float(lr.decision_function(h)[0])) > 1e-8:
        raise RuntimeError("lojistik regresyon karar degeri elle hesapla tutmuyor")
    olas_l = float(lr.predict_proba(h)[0, 1])
    sira = np.argsort(-np.abs(katki))[:5]
    katki_tablo = _iz_tablo(["Özellik", "Katsayı", "Ölçekli değer", "Katkı"], [[f"<code>{adl[i]}</code>", tr(float(katsayi[i]), 3), tr(float(zl[i]), 2), tr(float(katki[i]), 3)] for i in sira])
    iz["lr"] = [
        {"ara": "onisleme_hatti(kodlama)", "baslik": "Hasta ön işlemeden geçer.",
         "html": f'<p class="iz-ozet">Hasta <b>{len(zl)}</b> sütunluk ölçekli vektöre çevrilir. Doğrusal modelde ölçek, katsayıların karşılaştırılabilir olması için gerekir.</p>'},
        {"ara": "LogisticRegression(", "baslik": "Eğitimde her sütuna bir katsayı öğrenilir.",
         "html": f'<p class="iz-ozet"><b>{len(katsayi)}</b> katsayı ve 1 sabit terim öğrenildi (yalnızca {len(egitim)} eğitim satırından). Ceza şiddeti alpha={MOD_SEC["lr"]["alpha"]}, l1_ratio={tr(MOD_SEC["lr"]["l1_ratio"], 1)}.</p>'},
        {"ara": "random_state=TOHUM", "baslik": "Karar: katkıların toplamı.",
         "html": f'<p class="iz-ozet">En büyük 5 katkı (katsayı x ölçekli değer):</p>{katki_tablo}'
                 f'<p class="iz-ozet">Tüm katkıların toplamı ve sabit terim: karar değeri <b>{tr(karar_l, 3)}</b>. Olasılık (sigmoid) <b>{yuzde(olas_l)}</b>, tahmin {_rozet(tahmin6["lr"])}</p>' + ozet6},
    ]

    # SVM
    sv = modeller["svm"]
    zs = sv["on"].transform(h)
    karar_s = float(sv["model"].decision_function(zs)[0])
    if (karar_s > 0) != bool(tahmin6["svm"]):
        raise RuntimeError("svm karar isareti tahminle tutmuyor")
    nsv = sv["model"].n_support_
    iz["svm"] = [
        {"ara": "onisleme_hatti(kodlama)", "baslik": "Hasta ön işlemeden geçer.",
         "html": f'<p class="iz-ozet">Hasta <b>{np.asarray(zs).shape[1]}</b> sütunluk ölçekli vektöre çevrilir. SVM uzaklığa dayandığı için ölçek önemlidir.</p>'},
        {"ara": "SVC(C=c", "baslik": "Eğitimde sınırı belirleyen destek hastalar seçilir.",
         "html": f'<p class="iz-ozet">Ayarlar: C={_say(MOD_SEC["svm"]["c"])}, çekirdek {MOD_SEC["svm"]["kernel"]}, gamma={_say(MOD_SEC["svm"]["gamma"], 3)}.</p>'
                 + _iz_tablo(["Destek hasta", "Sayı"], [["Hastalık yok sınıfından", str(int(nsv[0]))], ["Hastalık var sınıfından", str(int(nsv[1]))], ["Eğitim satırı toplamı", str(len(egitim))]])},
        {"ara": "class_weight=None, random_state", "baslik": "Karar değerinin işareti sınıfı verir.",
         "html": f'<div class="izgara iz-say u3"><div><b>{tr(karar_s, 3)}</b><span>karar değeri</span></div><div><b>{"pozitif" if karar_s > 0 else "negatif"}</b><span>işaret</span></div><div><b>{_rozet(tahmin6["svm"])}</b><span>tahmin</span></div></div>'
                 '<p class="iz-ozet">Pozitif değer Hastalık var tarafı, negatif değer Hastalık yok tarafıdır. Sıfıra yakınsa hasta sınıra yakındır, tahmin belirsizdir.</p>' + ozet6},
    ]

    # Random Forest
    rf = modeller["rf"]
    zr = np.asarray(rf["on"].transform(h)).astype(np.float32)
    agaclar = rf["model"].estimators_
    oylar = np.array([int(a.predict(zr)[0]) for a in agaclar])
    olas_r = float(rf.predict_proba(h)[0, 1])
    iz["rf"] = [
        {"ara": "onisleme_hatti(kodlama)", "baslik": "Hasta ön işlemeden geçer.",
         "html": f'<p class="iz-ozet">Hasta <b>{zr.shape[1]}</b> sütunluk vektöre çevrilir. Ağaçlar için ölçek şart değildir, hat yine de aynıdır.</p>'},
        {"ara": "RandomForestClassifier(", "baslik": "Eğitimde çok sayıda ağaç kurulur.",
         "html": f'<p class="iz-ozet"><b>{len(agaclar)}</b> ağaç, her biri eğitim satırlarından yerine koymalı çekilen farklı bir örnekle kuruldu. En büyük derinlik sınırı {MOD_SEC["rf"]["max_depth"]}, yaprakta en az {MOD_SEC["rf"]["min_samples_leaf"]} örnek.</p>'},
        {"ara": "max_features=max_features", "baslik": "Ağaçlar oy verir.",
         "html": f'<div class="izgara iz-say u3"><div><b>{int(oylar.sum())}</b><span>ağaç Hastalık var dedi</span></div><div><b>{len(oylar) - int(oylar.sum())}</b><span>ağaç Hastalık yok dedi</span></div><div><b>{yuzde(olas_r)}</b><span>olasılık (ağaç olasılıklarının ortalaması)</span></div></div>'
                 f'<p class="iz-ozet">Tahmin: {_rozet(tahmin6["rf"])}</p>' + ozet6},
    ]
    iz["knn"][-1]["html"] += ozet6
    iz["kmeans"][-1]["html"] += ozet6
    iz["_meta"] = {"hasta": hasta + 1, "tahmin6": tahmin6, "gercek": gercek, "knn": (KNN_SEC["k"], var), "tahmin": tahmin}
    return iz


# --------------------------------------------------------------------------
# Akis semasi (elle SVG)
# --------------------------------------------------------------------------
def kutu(x, y, w, h, satirlar, sinif="", gecikme=0.0, kalin_ilk=True):
    metin = []
    n = len(satirlar)
    ilk = y + h / 2 - (n - 1) * 12 + 6
    for i, s in enumerate(satirlar):
        k = "kalin" if (i == 0 and kalin_ilk) else ("ince" if i > 0 else "")
        metin.append(f'<text class="{k}" x="{x + w / 2}" y="{ilk + i * 25}">{guvenli(s)}</text>')
    return (f'<g class="ak" style="--d:{gecikme}s"><rect class="kutu {sinif}" x="{x}" y="{y}" width="{w}" height="{h}" rx="16"/>'
            + "".join(metin) + "</g>")


def ok(yol, gecikme, sinif=""):
    m = "url(#uc-mavi)" if "mavi" in sinif else "url(#uc)"
    return f'<path class="ok ak {sinif}" pathLength="1" d="{yol}" marker-end="{m}" style="--d:{gecikme}s"/>'


def sema():
    p = []
    p.append('<defs><marker id="uc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M1 1L9 5L1 9z"/></marker>'
             '<marker class="m-mavi" id="uc-mavi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M1 1L9 5L1 9z"/></marker></defs>')
    p.append(kutu(0, 135, 130, 90, ["Ham veri", f"{N_HASTA} hasta", f"{N_OZELLIK} özellik"], "", 0.0))
    p.append(kutu(165, 135, 150, 90, ["Dış bölme", f"{CV_KAT} kat x {CV_TEKRAR} tekrar"], "", 0.2))
    p.append(kutu(365, 55, 120, 80, ["Eğitim", "bölümü"], "mavi", 0.4))
    p.append(kutu(365, 255, 120, 80, ["Test", "bölümü"], "turuncu", 0.4))
    p.append(ok("M130 180H161", 0.1))
    p.append(ok("M315 180H340V95H361", 0.3))
    p.append(ok("M315 180H340V295H361", 0.3))
    p.append('<g class="ak" style="--d:0.6s"><rect class="kap" x="505" y="20" width="420" height="150" rx="20"/>'
             '<text class="mavi" x="715" y="50">Yalnızca eğitimde öğrenir</text>'
             '<text class="ince" x="715" y="156">medyan, ortalama, kategoriler</text></g>')
    p.append(kutu(521, 68, 116, 60, ["Doldurma"], "mavi", 0.7, kalin_ilk=False))
    p.append(kutu(657, 68, 116, 60, ["Ölçekleme"], "mavi", 0.8, kalin_ilk=False))
    p.append(kutu(793, 68, 116, 60, ["One-hot"], "mavi", 0.9, kalin_ilk=False))
    p.append(ok("M485 95H501", 0.5, "mavi"))
    p.append(kutu(950, 55, 220, 80, ["İç CV ile K seçimi", "sonra model eğitilir"], "mavi", 1.0))
    p.append(ok("M925 95H946", 0.95, "mavi"))
    p.append(kutu(505, 255, 420, 80, ["Aynı dönüşümü uygula", "öğrenme yok, yalnızca dönüştür"], "turuncu", 1.1))
    p.append(ok("M485 295H501", 1.0))
    p.append(ok("M715 170V251", 1.2, "kes mavi"))
    p.append('<text class="ince ak" style="--d:1.3s;text-anchor:start" x="729" y="220">öğrenilen değerler</text>')
    p.append(kutu(950, 255, 220, 80, ["Tahmin ve ölçüt", "doğruluk, duyarlılık"], "turuncu", 1.3))
    p.append(ok("M925 295H946", 1.25))
    p.append(ok("M1060 135V251", 1.3, "mavi"))
    p.append('<text class="ince ak" style="--d:1.4s;text-anchor:end" x="1048" y="200">eğitilmiş model</text>')
    return ('<svg class="sema" viewBox="0 0 1170 360" role="img" aria-label="Eğitim ve test bölümlerinin akışı">' + "".join(p) + "</svg>")




# --------------------------------------------------------------------------
# Bolumler
# --------------------------------------------------------------------------
def bolum1():
    sayilar = (f'<div class="izgara u4 gir">'
               f'<div class="sayi-kart"><div class="b" data-say="{N_HASTA}">0</div><div class="a">hasta (Cleveland)</div></div>'
               f'<div class="sayi-kart"><div class="b" data-say="{N_OZELLIK}">0</div><div class="a">özellik</div></div>'
               f'<div class="sayi-kart"><div class="b" data-say="{CV_KAT * CV_TEKRAR}">0</div><div class="a">dış katman ({CV_KAT} x {CV_TEKRAR})</div></div>'
               f'<div class="sayi-kart"><div class="b" data-say="{len(GRAFIK_MODELLER)}">0</div><div class="a">karşılaştırılan model</div></div>'
               "</div>")
    kah = (f'<div class="kahraman"><h1 class="gir">K-NN ve K-Means ile kalp hastalığı risk analizi</h1>'
           f'<p class="alt gir">İki basit yöntemi, aynı veride diğer modellerle dürüstçe karşılaştırdık.</p>{sayilar}'
           '<p class="uyari-metin gir" style="margin-top:24px">Eğitim amaçlıdır, doktor yerine geçmez.</p></div>')
    sorular = (
        '<div class="izgara u3 gir">'
        '<a class="kart soru-kart" href="#s4"><b>Neden K-NN ve K-Means?</b><br>Ne işe yaradıklarını ve sınırlarını gösteriyoruz.<span>Bölüm 4 ve 5</span></a>'
        '<a class="kart soru-kart" href="#s6"><b>Diğerlerine göre avantajlı mı?</b><br>Dört modelle aynı koşullarda karşılaştırıyoruz.<span>Bölüm 6</span></a>'
        '<a class="kart soru-kart" href="#s7"><b>Sadeleştirme işe yarıyor mu?</b><br>Özellik azaltmayı çapraz doğrulamanın içinde deniyoruz.<span>Bölüm 7</span></a></div>')
    govde = kah + '<h2 class="iddia gir" style="margin-top:72px">Üç soruya veriyle cevap verdik.</h2>' + sorular
    return (f'<section class="bolum" id="s1"><div class="kapsayici"><div class="etiket gir"><i>1</i>Giriş</div>{govde}</div></section>')


def veri_sozlugu():
    """panel/veriler.py icindeki BILGI ve DEGER_ETIKET sozlukleri (streamlit ice aktarilmadan okunur)."""
    agac = ast.parse((KOK / "panel" / "veriler.py").read_text(encoding="utf-8"))
    bulunan = {}
    for d in agac.body:
        if isinstance(d, ast.Assign) and isinstance(d.targets[0], ast.Name) and d.targets[0].id in ("BILGI", "DEGER_ETIKET"):
            bulunan[d.targets[0].id] = ast.literal_eval(d.value)
    return bulunan["BILGI"], bulunan["DEGER_ETIKET"]


# --------------------------------------------------------------------------
# Kod parcalari: her biri hem ana bolumde (kapali) hem Kaynak kisminda ayni islevle uretilir
# --------------------------------------------------------------------------
def kp_veri():
    a = bul("kaynak/veri.py", "def yukle_ham(")
    b = bul("kaynak/veri.py", "return X, y")
    return parca("kaynak/veri.py", (a, b), [
        ("df = pd.read_csv(", "Ham dosya okunur. Başlık yoktur, sütun adları kodda verilir, '?' işareti eksik değer olur."),
        ('df["num"] = df["num"]', "Hedef sütunu 0 ile 4 arası tam sayıya çevrilir."),
        ("df = yukle_ham()", "İkili hedefi üreten işlev önce ham tabloyu alır."),
        ("X = df[OZELLIKLER]", "Yalnızca 13 özellik sütunu alınır."),
        ('y = (df["num"] > 0)', "Hedef ikiye çevrilir: 0 Hastalık yok, 1 ile 4 arası Hastalık var."),
    ], iz="veri")


def kp_onisleme():
    a1, b1 = aralik("kaynak/veri.py", "adimlar = [(", "return Pipeline(adimlar)", ara="def _sayisal_adim")
    a2, b2 = aralik("kaynak/veri.py", "kategorik = Pipeline(", "verbose_feature_names_out=False)", ara="def onisleme_hatti")
    return parca("kaynak/veri.py", [(a1, b1), (a2, b2)], [
        ("SimpleImputer(", "Eksik değerleri doldurur. Doldurma değeri yalnızca eğitim verisinden öğrenilir."),
        ("if olcekle:", "Ölçekleme isteğe bağlıdır. Mesafe yöntemlerinde büyük birimli sütunlar baskın olmasın diye açılır."),
        ("StandardScaler(", "Ortalama ve standart sapma yalnızca eğitimden öğrenilir, test bölümüne aynen uygulanır."),
        ("return Pipeline(adimlar)", "Adımlar tek bir Pipeline olur. Çapraz doğrulamada her katmanda baştan öğrenir."),
        ("kategorik = Pipeline(", "Kategorik sütunlarda önce en sık değerle doldurulur, sonra kodlanır. Eksik değer ayrı bir kategori sayılmaz."),
        ('"kodla", kodlayici', "One-hot: her kategori ayrı bir 0 ya da 1 sütunu olur. Kategoriler eğitimden öğrenilir."),
        ("return ColumnTransformer(", "Her sütun grubu kendi hattından geçer, çıktı sütunları birleşir."),
        ('("sayisal", _sayisal_adim("median"', "Sayısal sütunlar medyanla doldurulur, aykırı değerden az etkilenir."),
        ('("kategorik", kategorik', "Kategorik sütunlar yukarıdaki hattan geçer."),
    ], iz="onisleme")


def kp_katman():
    a, b = fonksiyon_araligi("kaynak/degerlendirme.py", "capraz_dogrulama_katmanlari")
    return parca("kaynak/degerlendirme.py", (a, b), [
        ("return RepeatedStratifiedKFold(", f"{CV_KAT} katlı çapraz doğrulama {CV_TEKRAR} kez tekrarlanır, yani {CV_KAT * CV_TEKRAR} dış katman çıkar."),
        ("random_state=tohum", "Tohum sabit, bölmeler her seferinde aynı çıkar. Tüm modeller aynı hastalarla ölçülür, karşılaştırma adil olur."),
    ])


def kp_icice():
    a, b = aralik("kaynak/degerlendirme.py", "for i, (egitim, test) in enumerate", "yt = arama.predict(X.iloc[test])", ara="def ic_ice_capraz_dogrula")
    return parca("kaynak/degerlendirme.py", (a, b), [
        ("for i, (egitim, test) in enumerate", "Dış döngü: her katmanda ayrı bir eğitim ve test bölümü gelir."),
        ("ic = StratifiedKFold", "İç bölücü, dış eğitim bölümünü 5 parçaya böler. Tohum sabittir."),
        ("arama = GridSearchCV(", "Izgaradaki her ayarı iç katlarda dener, en iyisiyle modeli yeniden eğitir."),
        ("arama.fit(", "Arama yalnızca dış eğitim bölümünü görür."),
        ("yt = arama.predict(", "Dış test bölümü yalnızca burada, seçim bittikten sonra kullanılır."),
    ], iz="ic_ice")


def kp_knn_sec():
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    a, b = aralik("kaynak/knn.py", "SECILEN_PARAMETRELER = {", "}", bitis_tam=True)
    return parca("kaynak/knn.py", (a, b), [
        ("SECILEN_PARAMETRELER = {", "Nihai ayarlar tek yerde durur. Tüm veride seçildiği için başarı kestirimi sayılmaz."),
        ('"k": ', f"Oy veren komşu sayısı: K={KNN_SEC['k']}. Tek sayı, iki sınıflı oyda eşitlik olmasın diye."),
        ('"agirlik"', "Tekdüze oy: bütün komşuların oyu eşit. Veri iki seçeneği ayırt etmedi."),
        ('"metrik"', "Manhattan uzaklığı: sütun farklarının mutlak değerleri toplanır."),
        ('"kodlama"', "Kategorik sütunlar one-hot kodlanır, her kategori ayrı bir 0 ya da 1 sütunu olur."),
    ])


def kp_knn():
    r1 = aralik("kaynak/knn.py", "on = onisleme_hatti(kodlama", 'adimlar = [("on", on)]', ara="def knn_hatti")
    r2 = aralik("kaynak/knn.py", 'adimlar.append(("knn", KNeighborsClassifier(', "return Pipeline(adimlar)", ara="def knn_hatti")
    return parca("kaynak/knn.py", [r1, r2], [
        ("on = onisleme_hatti", "Ortak ön işleme: doldurma, ölçekleme, kodlama. K-NN mesafeye dayandığı için ölçekleme şarttır."),
        ('adimlar = [("on"', "Hat bir adım listesiyle kurulur, ilk adım ön işlemedir."),
        ("KNeighborsClassifier(", "En yakın K komşunun oyuyla karar verir. Eğitimde öğrenme yok, yalnızca kayıtlar saklanır."),
        ("return Pipeline", "Hepsi tek Pipeline. Her katmanda baştan kurulur, sızıntı olmaz."),
    ], iz="knn")


def kp_kmeans():
    a, b = aralik("kaynak/kmeans.py", "adimlar = _on_adimlar(sadelestirme, ozellikler)", "return Pipeline(adimlar)", ara="def kmeans_hatti")
    return parca("kaynak/kmeans.py", (a, b), [
        ("_on_adimlar(", "Ön işleme: yalnızca 5 sürekli sütun alınır, medyanla doldurulur ve ölçeklenir."),
        ("adimlar.append", "Son adım K-Means. fit etiket almaz, yani kümeleme etiketsizdir."),
        ("return Pipeline", "Hepsi tek Pipeline, çapraz doğrulamada her katmanda baştan öğrenir."),
    ], iz="kmeans")


def kp_izgara():
    a = yukari_yorum("kaynak/modeller.py", bul("kaynak/modeller.py", "IZGARALAR = {"))
    b = bul("kaynak/modeller.py", "}", bul("kaynak/modeller.py", "IZGARALAR = {"), tam=True)
    return parca("kaynak/modeller.py", (a, b), [
        ("IZGARALAR = {", "Her modelin ayar ızgarası burada. Anahtarlar Pipeline adımlarıyla uyumludur."),
        ('"taban"', "Çoğunluk tabanının tek ayarı kodlamadır."),
        ('"lr"', "Lojistik regresyon: ceza şiddeti, L1 ya da L2 ve kodlama denenir."),
        ('"svm"', "SVM'de gamma yalnızca rbf çekirdeğinde anlamlıdır, bu yüzden iki alt ızgara var."),
        ('{"model__kernel": ["linear"]', "Doğrusal çekirdek: gamma yok."),
        ('"rf"', "Random Forest: ağaç derinliği, yaprak boyutu ve özellik sayısı denenir."),
    ])


def kp_taban():
    a, b = fonksiyon_araligi("kaynak/modeller.py", "taban_hatti")
    return parca("kaynak/modeller.py", (a, b), [
        ("onisleme_hatti(kodlama)", "Önce ortak ön işleme gelir. Her modelde aynı iki adım vardır: ön işleme ve model."),
        ("DummyClassifier(strategy", "Eğitimdeki çoğunluk sınıfını her hastaya söyler, hiçbir şey öğrenmez. Diğer modellerin geçmesi gereken en alt çıtadır."),
    ], iz="taban")


def kp_lr():
    a, b = fonksiyon_araligi("kaynak/modeller.py", "lr_hatti")
    return parca("kaynak/modeller.py", (a, b), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. Ölçekleme, doğrusal modelin katsayılarının karşılaştırılabilir olması için gerekir."),
        ("LogisticRegression(", "Her sütun için bir katsayı öğrenir. Karar, katsayı ile hastanın değerlerinin çarpımlarının toplamıdır."),
        ("alpha=alpha", "alpha ceza şiddetidir, büyükse katsayılar daha çok küçülür. l1_ratio 0 ise L2 cezası kullanılır."),
        ("random_state=TOHUM", "Tohum sabit, sonuç her çalıştırmada aynı çıkar."),
    ], iz="lr")


def kp_svm():
    a, b = fonksiyon_araligi("kaynak/modeller.py", "svm_hatti")
    return parca("kaynak/modeller.py", (a, b), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. SVM uzaklığa dayandığı için ölçekleme önemlidir."),
        ("SVC(C=c", "Sınıfları en geniş boşlukla ayıran sınırı arar. C hata cezasıdır, gamma rbf çekirdeğinin genişliğidir."),
        ("class_weight=None, random_state", "Sınıf ağırlığı yok, tohum açık yazılı. Skor olarak karar değeri kullanılır."),
    ], iz="svm")


def kp_rf():
    from kaynak.modeller import RF_AGAC_SAYISI
    a, b = fonksiyon_araligi("kaynak/modeller.py", "rf_hatti")
    return parca("kaynak/modeller.py", (a, b), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. Ağaçlar için ölçek şart değildir ama hat hepsinde aynıdır."),
        ("RandomForestClassifier(", "Çok sayıda karar ağacı kurar, her biri verinin farklı bir örnekleminden öğrenir."),
        ("n_estimators=n_estimators", f"Ağaç sayısı sabit ({RF_AGAC_SAYISI}), bölme ölçütü gini."),
        ("max_depth=max_depth", "Derinlik ve yaprak boyutu ağaçları sınırlar, ezberlemeyi azaltır."),
        ("max_features=max_features", "Her bölmede bakılan özellik sayısı. Tohum sabittir."),
    ], iz="rf")


def kp_esik():
    a, b = aralik("kaynak/degerlendirme.py", 'if kural == "k1":', "return float(esikler[uygun[-1]]", ara="def esik_sec")
    return parca("kaynak/degerlendirme.py", (a, b), [
        ('if kural == "k1"', "K1 kuralı: hedef duyarlılığa ulaşan eşikler aranır. Eşik yalnızca eğitim bölümünde seçilir."),
        ("uygun = ", "Duyarlılığı hedefe eşit ya da büyük olan aday eşikler."),
        ("return float", "Bunların en yükseği seçilir. Hiçbiri sağlamazsa en düşük eşik, yani en yüksek duyarlılık."),
    ])


def kp_kmeans_sec():
    a, b = aralik("kaynak/kmeans.py", "SECILEN_PARAMETRELER = {", "}", bitis_tam=True)
    return parca("kaynak/kmeans.py", (a, b), [
        ("SECILEN_PARAMETRELER", "K-Means'in nihai ayarları. Her değerin neden seçildiği ve hangi deneyle sınandığı kodda yazılı."),
        ('"k": 2', "K=2: silhouette 2 ile 10 arasında en yüksek bu değerde."),
        ('"sadelestirme": None', "PCA yalnızca sadeleştirme kontrolünde denenir, ana yapılandırmada yok."),
        ('"n_init": 20', "Farklı başlangıçla kaç kez çalıştırılacağı. 1, 10, 20 ve 50 denendi, sonuç değişmedi."),
        ('"ozellikler": "surekli"', "Yalnızca 5 sürekli sütun, çünkü ortalama ikili sütunlarda anlamlı değildir."),
    ])


def kp_sade():
    r1 = aralik("kaynak/knn.py", "if sadelestirme is not None:", "tur = sadelestirme[0]", ara="def knn_hatti")
    r2 = aralik("kaynak/knn.py", 'adimlar.append(("sec", SelectKBest', 'adimlar.append(("sec", SelectKBest', ara="def knn_hatti")
    r3 = aralik("kaynak/knn.py", 'elif tur == "pca":', "random_state=TOHUM)))", ara="def knn_hatti")
    return parca("kaynak/knn.py", [r1, r2, r3], [
        ("if sadelestirme is not None", "Sadeleştirme isteğe bağlıdır ve ön işleme ile K-NN arasına girer."),
        ("tur = sadelestirme[0]", "İki tür var: özellik seçimi ya da PCA."),
        ("SelectKBest(", "Skoru en yüksek k sütunu tutar. Skorlar yalnızca eğitim bölümünden hesaplanır."),
        ('elif tur == "pca"', "PCA, sütunları az sayıda bileşene indirir."),
        ("PCA(n_components", "Bileşenler yalnızca eğitim bölümünde öğrenilir, tohum sabittir."),
    ])


def kp_y3():
    a, b = aralik("kaynak/knn.py", 'adimlar.append(("knn", KNeighborsClassifier(', 'algorithm="auto", leaf_size=30)))', ara="def knn_hatti")
    return parca("kaynak/knn.py", (a, b), [
        ('("knn", KNeighborsClassifier(', "K-NN sınıflandırıcı."),
        ("n_neighbors=k", "Sonucu etkileyen her ayar açıkça yazılır."),
        ('algorithm="auto"', "Arama yöntemi ve yaprak boyutu da açık yazıldı, sürüm değişse de sonuç değişmesin."),
    ])


def kod_bolumde(dosya, ad, kanit, kurucu):
    return kod_ac(dosya, ad, kanit, kurucu())


# --------------------------------------------------------------------------
# Bolumler
# --------------------------------------------------------------------------
def bolum_veri():
    from kaynak.veri import yukle_ham, SAYISAL, ORDINAL, KATEGORIK, OZELLIKLER
    df = yukle_ham()
    BILGI, ETIKET = veri_sozlugu()
    tur = {**{c: "Sayısal" for c in SAYISAL}, **{c: "Sıralı" for c in ORDINAL}, **{c: "Kategorik" for c in KATEGORIK}}
    satirlar = []
    for c in OZELLIKLER:
        ad, aciklama, _ = BILGI[c]
        col = df[c].dropna()
        if c in SAYISAL or c in ORDINAL:
            deger = f"{_say(col.min(), 1)} ile {_say(col.max(), 1)}"
        else:
            deger = ", ".join(f"{int(v)} {ETIKET[c][int(v)]}" for v in sorted(col.unique()))
        e = int(df[c].isna().sum())
        satirlar.append([f"<code>{c}</code>", f"<b>{ad}</b><br><span class='soluk'>{aciklama}</span>", tur[c], deger,
                         f"<b class='eksik-sayi'>{e}</b>" if e else '<span class="soluk">0</span>'])
    satirlar.append(["<code>num</code>", "<b>Hastalık derecesi</b><br><span class='soluk'>Hedef, angiyografiye göre</span>", "Hedef",
                     "0 Hastalık yok, 1 ile 4 Hastalık var (ikiye çevrilir)", '<span class="soluk">0</span>'])
    sozluk = f'<div class="kart tablo-kart">{tablo(["Ad", "Anlamı", "Tür", "Değerler", "Eksik"], satirlar, sag=(4,))}</div>'
    # Tam veri tablosu: sutun basligina tiklayinca siralama, ustte filtre (betik.js)
    basliklar = '<th data-c="0" data-t="s">#</th>' + "".join(f'<th data-c="{i + 1}" data-t="s">{c}</th>' for i, c in enumerate(OZELLIKLER)) \
        + f'<th data-c="{len(OZELLIKLER) + 1}" data-t="s">num</th><th data-c="{len(OZELLIKLER) + 2}" data-t="s">hedef</th>'
    govde = []
    for i in range(len(df)):
        sat = df.iloc[i]
        hucre = f'<td data-v="{i + 1}" class="no-h">{i + 1}</td>'
        for c in OZELLIKLER:
            v = sat[c]
            if v != v:
                hucre += '<td data-v="" class="eksik-h"><span class="eksik">eksik</span></td>'
            else:
                et = f' title="{guvenli(ETIKET[c][int(v)], True)}"' if c in KATEGORIK and int(v) in ETIKET.get(c, {}) else ""
                hucre += f'<td data-v="{v}"{et}>{_say(v, 1)}</td>'
        num = int(sat["num"])
        ikili = int(num > 0)
        hucre += f'<td data-v="{num}"><span class="rz n{num}">{num}</span></td>'
        hucre += f'<td data-v="{ikili}"><span class="rz r{ikili}">{"Var" if ikili else "Yok"}</span></td>'
        govde.append(f'<tr data-h="{ikili}">{hucre}</tr>')
    tum = (f'<div class="kart veri-kart gir"><div class="grafik-ust"><div class="seg" role="tablist" id="veri-filtre">'
           '<button role="tab" data-f="" aria-selected="true">Tümü</button><button role="tab" data-f="0" aria-selected="false">Hastalık yok</button>'
           '<button role="tab" data-f="1" aria-selected="false">Hastalık var</button></div>'
           f'<span class="uyari-metin" id="veri-say" data-toplam="{len(df)}">{len(df)} / {len(df)} satır</span></div>'
           f'<div class="veri-kutu"><table class="veri-tablo" id="veri-tablo"><thead><tr>{basliklar}</tr></thead><tbody>{"".join(govde)}</tbody></table></div>'
           '<p class="uyari-metin" style="margin:12px 0 0">Sütun başlığına tıklayınca sıralanır. Veri hiç işlenmemiştir.</p></div>')
    eksikli = df[OZELLIKLER].isna().any(axis=1)
    eksik_say = int(eksikli.sum())
    eksik_sut = {c: int(df[c].isna().sum()) for c in OZELLIKLER if df[c].isna().any()}
    pay_yok = N_YOK / N_HASTA * 100
    ozet = ('<div class="izgara u2 gir">'
            f'<div class="sayi-kart sade"><div class="b" data-say="{eksik_say}">0</div><div class="a">satırda eksik değer var ({", ".join(f"<code>{c}</code> {n}" for c, n in eksik_sut.items())}). Eksikler burada doldurulmaz, doldurma <a href="#s3">eğitim bölümünde öğrenilir</a>.</div></div>'
            f'<div class="kart"><p class="tablo-baslik">Hedefin dağılımı</p><div class="dagilim"><div class="yok" style="width:{pay_yok:.2f}%">{N_YOK}</div><div class="var" style="width:{100 - pay_yok:.2f}%">{N_VAR}</div></div>'
            f'<p class="uyari-metin" style="margin:0">Hastalık yok %{tr(pay_yok)}, Hastalık var %{tr(100 - pay_yok)}. Çoğunluk sınıfı çıtadır.</p></div></div>')
    return bolum("s2", "Veri seti", f"Veri tek bir tablo: {N_HASTA} hasta, {N_OZELLIK} özellik ve bir hedef.",
                 ozet + '<div class="bosluk"></div>' + tum + '<div class="bosluk"></div>'
                 + akordeon("Sütun sözlüğünü göster", "Sütun sözlüğünü gizle", sozluk)
                 + kod_bolumde("kaynak/veri.py", "yukle_veri", "Ham tablo olduğu gibi okunur, hedef tek satırla ikiye çevrilir.", kp_veri),
                 no=2)


def bolum2():
    govde = (
        f'<div class="kart gir">{sema()}</div>'
        f'<p class="alt gir" style="margin:24px 0 0">Doldurma, ölçekleme ve kodlama her katmanda yalnızca eğitim bölümünden öğrenilir. K seçimi iç döngüde yapılır ({IC_KAT} kat), tohum {TOHUM} sabit olduğu için sonuç her seferinde aynı çıkar.</p>'
        + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/degerlendirme.py", "ic_ice_capraz_dogrula", "K ve ayar seçimi yalnızca dış eğitim bölümünde yapılır, test bölümü en sonda yalnızca ölçer.", kp_icice))
    return bolum("s3", "Akış ve sızıntı yok", "Test verisi, hiçbir aşamada öğrenmeye karışmıyor.", govde, no=3)


def bolum3():
    knn, taban = float(TABLO["K-NN"]["dogruluk_ort"]), float(TABLO["Çoğunluk tabanı"]["dogruluk_ort"])
    duy = float(TABLO["K-NN"]["duyarlilik_ort"])
    olc = {(s["kodlama"], s["olcekleme"], s["K"]): s for s in OLCEKLEME}
    ols, olsuz = olc[("onehot", "StandardScaler", "5")], olc[("onehot", "yok", "5")]
    egri_svg, egri_ozet = k_egrisi_svg()
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    izgara, izozet = knn_izgarasi()
    n_komb = 1
    for v in izgara.values():
        n_komb *= len(v)
    arti = [("Eğitim aşaması yok ve dağılım varsayımı yapmaz.", "niteliksel"),
            ("Her tahmin, gerçek benzer hastalarla gösterilebilir.", "niteliksel"),
            (f"Çoğunluk tabanından anlamlı iyi: {yuzde(knn)} karşısında {yuzde(taban)}.", "ölçülen")]
    eksi = [(f"Ölçeklemeye çok duyarlı: ölçeksiz {yuzde(pm(olsuz['dogruluk'])[0])}, ölçekli {yuzde(pm(ols['dogruluk'])[0])}.", "ölçülen"),
            ("Doğrulukta en iyi değil, ama fark gösterilemedi.", "ölçülen"),
            (f"Duyarlılık hedefi (%80) tutmadı: {yuzde(duy)}.", "ölçülen")]
    alt = (f'<p class="alt gir">Her dış katmanda {n_komb} ayar iç çapraz doğrulamayla denendi (K {izozet["n_neighbors"][0]} ile {izozet["n_neighbors"][-1]}, oy ağırlığı, uzaklık, kodlama). '
           f'Aynı arama tüm veride K={KNN_SEC["k"]} seçti. Başka değerleri denediğimiz kontroller <a href="#y2">Yedek 2</a> içinde.</p>')
    olcekleme_grafigi = grafik_karti("g_olcek", [
        {"ad": "Doğruluk", "maks": 1, "adet": 2, "bicim": "pct", "taban": None,
         "cumle": f"Ölçeksiz {yuzde(pm(olsuz['dogruluk'])[0])}, ölçekli {yuzde(pm(ols['dogruluk'])[0])}. K-NN uzaklığa dayanır, bu yüzden ölçekleme her katmanda eğitimden öğrenilir.",
         "satirlar": [{"ad": "Ölçeksiz", "sinif": "", "ort": pm(olsuz["dogruluk"])[0], "std": pm(olsuz["dogruluk"])[1]},
                      {"ad": "Ölçekli", "sinif": "knn", "ort": pm(ols["dogruluk"])[0], "std": pm(ols["dogruluk"])[1]}]}],
        ust_metin="Ölçekleme deneyi varsayılan K=5 ile, ayarsız yapıldı", kucuk=True, dar=True)
    k_karti = (f'<div class="kart gir egri"><p class="tablo-baslik">K değerine göre doğruluk</p>{egri_svg}'
               f'<p class="sonuc-cumle" style="margin-top:8px">{egri_ozet} '
               f'Bu eğri iyimserdir, çünkü ayarlar tüm veriye bakılarak seçildi. Gerçek başarı kestirimi iç içe doğrulamayla bulunan {yuzde(knn)}\'dır (<a href="#s6">Kıyas</a>).</p></div>')
    govde = (alt + artieksi(arti, eksi)
             + '<div class="bosluk"></div>'
             + kod_bolumde("kaynak/knn.py", "knn_hatti", "Karar, en yakın K hastanın oyuyla verilir. Sınıflandırıcı ağırlık öğrenmez, yalnızca ön işleme değerleri eğitimden öğrenilir.", kp_knn)
             + '<div class="iki-oran gir">' + k_karti + olcekleme_grafigi + "</div>")
    return bolum("s4", "Neden ve nasıl K-NN", "K-NN, kararı gerçek benzer hastalarla gösterebilen sade bir yöntemdir.", govde, no=4)


def bolum4():
    km = TABLO["K-Means (K eğitimde)"]
    km_sabit = TABLO["K-Means (K sabit)"]
    knn_d = float(TABLO["K-NN"]["dogruluk_ort"])
    sil = {int(s["k"]): float(s["silhouette"]) for s in K_SECIMI}
    db = {int(s["k"]): float(s["davies_bouldin"]) for s in K_SECIMI}
    boot = {int(s["k"]): float(s["bootstrap_ari_ort_30tekrar"]) for s in K_SECIMI}
    en_sil, en_db = max(sil, key=sil.get), min(db, key=db.get)
    from kaynak.kmeans import SECILEN_PARAMETRELER as KM_SEC
    if en_sil != KM_SEC["k"]:
        raise ValueError("kmeans.py K degeri silhouette en iyi K ile ayni degil, metin guncellenmeli")
    ari = float(DIS_OLCUT["ari"])
    perm_p = float(DIS_OLCUT["perm_p"])
    pca_html, oranlar = pca_karti()
    arti = [("Etiketsiz çalışır, hastaların kendiliğinden gruplanıp gruplanmadığını sorar.", "niteliksel"),
            (f"Tesadüften anlamlı yapı bulur: ARI {tr(ari, 4)}, permütasyon p {tr(perm_p, 4)}.", "ölçülen"),
            (f"İki küme hastalık oranı bakımından ayrışır: {yuzde(oranlar[1])} ve {yuzde(oranlar[0])}.", "ölçülen")]
    eksi = [(f"Sınıflandırıcı değil: doğruluk {yuzde(float(km['dogruluk_ort']))} (K eğitimde) ya da {yuzde(float(km_sabit['dogruluk_ort']))} (K=2 sabit), K-NN'den ({yuzde(knn_d)}) anlamlı düşük.", "ölçülen"),
            (f"Küme yapısı belirgin değil: silhouette {tr(sil[en_sil], 4)}, 0,25'in altında.", "ölçülen"),
            (f"K baştan gerekir ve ölçütler uyuşmuyor: silhouette K={en_sil}, Davies-Bouldin K={en_db} diyor.", "ölçülen")]
    k_grafigi = grafik_karti("g_kmeans_k", [
        {"ad": "Silhouette (yüksek iyi)", "maks": 0.3, "adet": 3, "bicim": "sayi", "taban": None,
         "cumle": f"Silhouette en yüksek K={en_sil} için ({tr(sil[en_sil], 4)}). Yine de 0,25'in altında, yani küme yapısı belirgin değil.",
         "satirlar": [{"ad": f"K={k}", "sinif": "kmeans" if k == en_sil else "", "ort": sil[k], "std": None} for k in sorted(sil)]},
        {"ad": "Davies-Bouldin (düşük iyi)", "maks": 2.0, "bicim": "sayi", "taban": None,
         "cumle": f"Davies-Bouldin en düşük K={en_db} için. İç ölçütler aynı K'yi göstermiyor, bu yüzden K=2 seçimi kesin değildir.",
         "satirlar": [{"ad": f"K={k}", "sinif": "kmeans" if k == en_db else "", "ort": db[k], "std": None} for k in sorted(db)]},
        {"ad": "Kararlılık (bootstrap ARI)", "maks": 1.0, "bicim": "sayi", "taban": None,
         "cumle": f"Yeniden örneklemede kümeler K=2 iken en kararlı ({tr(boot[2], 4)}), K büyüdükçe kararlılık düşer.",
         "satirlar": [{"ad": f"K={k}", "sinif": "kmeans" if k == 2 else "", "ort": boot[k], "std": None} for k in sorted(boot)]},
    ], ust_metin="K=2 ile 10 arası, 5 sürekli özellik, tüm veri", kucuk=True)
    sayilar = ('<div class="sutun">'
               f'<div class="sayi-kart sade"><div class="b" data-say="{ari}" data-ond="4">0</div><div class="a">ARI: kümelerin etikete benzerliği (1 tam örtüşme, 0 tesadüf)</div></div>'
               f'<div class="sayi-kart sade"><div class="b" data-say="{perm_p}" data-ond="4">0</div><div class="a">permütasyon p: tesadüfle açıklanması çok zor</div></div>'
               '<div class="kart sonuc-kart"><p class="sonuc-cumle"><b>Kümeler hastalıkla yalnızca kısmen örtüşüyor.</b> Bu bir bulgudur, eksiklik değildir. K-Means burada keşif aracıdır.</p></div></div>')
    alt = (f'<p class="alt gir">K={KM_SEC["k"]}, etiket kullanılmadan iç ölçüt silhouette ile seçildi (2 ile 10 arasında en yüksek). '
           f'Seçim {bag("kaynak/kmeans.py", ara=chr(34) + "k" + chr(34) + ": " + str(KM_SEC["k"]), etiket="kaynak/kmeans.py")} ({gh_dugme("kaynak/kmeans.py", bul("kaynak/kmeans.py", chr(34) + "k" + chr(34) + ": " + str(KM_SEC["k"])), etiket="GitHub")}) dosyasındaki sabitte yazılı.</p>')
    govde = (alt + artieksi(arti, eksi) + '<div class="bosluk"></div>'
             + kod_bolumde("kaynak/kmeans.py", "kmeans_hatti", "Hat yalnızca X ile kurulur, hastalık etiketi kümelemeye hiç girmez.", kp_kmeans)
             + '<div class="iki-oran gir">' + pca_html + sayilar + "</div>"
             + akordeon("K seçimi grafiklerini göster", "K seçimi grafiklerini gizle", k_grafigi))
    return bolum("s5", "Neden ve nasıl K-Means", "K-Means hastaları etiketsiz gruplar, gruplar hastalık etiketiyle yalnızca kısmen örtüşür.", govde, no=5)


def bolum5():
    taban = TABLO["Çoğunluk tabanı"]
    govde = (
        '<p class="alt gir">Aynı veri, aynı bölmeler, her modelde ayar yalnızca iç döngüde.</p>'
        + grafik_karti("g5", karsilastirma_grafigi())
        + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/modeller.py", "IZGARALAR", "Her modelin ayarı yalnızca iç döngüde ve aynı iki kodlama seçeneğiyle seçilir. Izgara boyutları eşit değildir.", kp_izgara)
        + f'<p class="kaynak gir">Kaynak: {gh_ad("sonuclar/karsilastirma/karsilastirma_tablo.csv")}. {N_HASTA} hasta, {CV_KAT * CV_TEKRAR} dış katman, tohum {TOHUM}. '
          f'K-Means doğruluğu etiketsiz kümelerden hesaplanır: K eğitimde seçilince {yuzde(float(TABLO["K-Means (K eğitimde)"]["dogruluk_ort"]))}, K=2 sabit alınınca {yuzde(float(TABLO["K-Means (K sabit)"]["dogruluk_ort"]))}.</p>'
    )
    return bolum("s6", "Avantajlı mı", "K-NN, diğer modellerden daha iyi çıkmadı ama çoğunluk tabanından açıkça iyi.", govde, no=6)


def bolum6():
    knn_satir = [s for s in SADE_OZET if s["model"].startswith("K-NN")]
    km_satir = [s for s in SADE_OZET if s["model"].startswith("K-Means")]

    def satirlar(liste, referans_adi, goster=None):
        cikti = []
        for s in liste:
            if goster is not None and s["yapilandirma"] not in goster:
                continue
            o, sd = pm(s["dogruluk"])
            cikti.append({"ad": s["yapilandirma"], "sinif": "knn" if s["yapilandirma"] == referans_adi else "", "ort": o, "std": sd})
        return cikti

    def fark(s):
        return float(s["dogruluk_fark_tam"].replace(",", ".")) if s["dogruluk_fark_tam"] != "referans" else None
    knn_ref = knn_satir[0]
    fk = [(fark(s), s) for s in knn_satir if fark(s) is not None]
    en_iyi = max(fk, key=lambda t: t[0])
    en_kotu = min(fk, key=lambda t: t[0])
    km_ref = km_satir[0]
    km_fk = [(fark(s), s) for s in km_satir if fark(s) is not None]
    km_25 = [t for t in km_fk if "25" in t[1]["yapilandirma"]][0]
    km_pca = [t for t in km_fk if "PCA" in t[1]["yapilandirma"]]
    cumle_knn = (f"<b>Kazanç gösterilemedi.</b> En iyi fark {puan(en_iyi[0])} ({en_iyi[1]['yapilandirma']}, Holm p {en_iyi[1]['p_holm']}), anlamlı değil. "
                 f"En kötüsü {puan(en_kotu[0])} ({en_kotu[1]['yapilandirma']}, Holm p {en_kotu[1]['p_holm']}). Referans: tüm sütunlar.")
    cumle_km = (f"PCA ile fark {puan(km_pca[0][0])} ve {puan(km_pca[1][0])} (Holm p {km_pca[0][1]['p_holm']}), yani kazanç gösterilemedi. "
                f"Tüm 25 sütunla doğruluk {puan(km_25[0])} arttı (Holm p {km_25[1]['p_holm']}), ancak öklid mesafesi ikili sütunlar için uygun olmadığından ana yapılandırma seçilmedi.")
    graf = grafik_karti("g_sade", [
        {"ad": "K-NN", "maks": 1, "bicim": "pct", "taban": {"deger": pm(knn_ref["dogruluk"])[0], "ad": "tüm sütunlar"},
         "cumle": cumle_knn, "satirlar": satirlar(knn_satir, knn_ref["yapilandirma"])},
        {"ad": "K-Means", "maks": 1, "bicim": "pct", "taban": {"deger": pm(km_ref["dogruluk"])[0], "ad": "ana yapılandırma"},
         "cumle": cumle_km, "satirlar": satirlar(km_satir, km_ref["yapilandirma"])}],
        ust_metin="Doğruluk, çizgi bir standart sapma aralığı", kucuk=True)
    govde = (
        f'<p class="alt gir">Cleveland yalnızca {N_OZELLIK} özellikli (kodlanınca 25 sütun), yani düşük boyutlu. Biz yine de denedik ve sonucu olduğu gibi gösteriyoruz.</p>'
        + graf + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/knn.py", "knn_hatti, sadeleştirme dalı", "Özellik seçimi ve PCA hattın içinde, her katmanda yalnızca eğitimden öğrenir.", kp_sade)
        + kaynak_satiri("sonuclar/sentez/sadelestirme_ozet_tablo.csv", ek=f"K-NN satırları ayarsız tabana (K=5, one-hot) göredir, grafikte dosyadaki {len(SADE_OZET)} satırın hepsi var. Holm düzeltmesi 14 karşılaştırma içindir."))
    return bolum("s7", "Sadeleştirme", "Özellik azaltmak bu veride sonucu iyileştirmedi, kazanç gösterilemedi.", govde, no=7)


def bolum7():
    komut = ".venv/bin/streamlit run panel/app.py"
    govde = (
        '<div class="kart gir panel-kart"><div class="panel-sol"><h4>Panel ne yapıyor</h4>'
        '<p>Hasta bilgileri elle girilir, dört yöntem (K-NN, lojistik regresyon, Random Forest, SVM) tahmini ve nedenini gösterir. K-NN seçiliyken en yakın hastalar tabloda görünür, PDF rapordan okuma da var.</p>'
        '<p class="uyari-metin" style="margin:0">Panelde gösterilen tahmin başarı kestirimi değildir. Modeller yalnızca tahmin göstermek için tüm veride eğitilir.</p></div>'
        '<div class="panel-sag komut-kart"><h4>Çevrimiçi aç</h4>'
        f'<p style="margin-top:12px"><a class="dugme birincil" href="{PANEL_ADRESI}" target="_blank" rel="noopener">Paneli çevrimiçi aç</a></p>'
        '<p class="alt">Ücretsiz sunucu uykudaysa ilk açılış bir dakika kadar sürebilir.</p>'
        '<h4 style="margin-top:20px">Yerelde başlat (internetsiz sunum)</h4>'
        f'<div class="kopya-satir"><code class="komut" id="komut-panel">{komut}</code><button class="dugme" data-kopyala="komut-panel">Kopyala</button></div>'
        '<p style="margin-top:20px"><a class="dugme" href="http://localhost:8501" target="_blank" rel="noopener">http://localhost:8501 adresini aç</a></p></div></div>')
    return bolum("s8", "Panel demosu", "Aynı modelleri bir panelde, en yakın komşularıyla birlikte gösterdik.", govde, no=8)


def bolum8():
    def talepler(satirlar_, adlar):
        sozluk = {}
        for sat in satirlar_:
            hucre = [h.strip() for h in sat.strip().strip("|").split("|")]
            if len(hucre) >= 2:
                sozluk[hucre[0]] = hucre[1]
        cikti = []
        for ad in adlar:
            if ad not in sozluk:
                raise ValueError(f"sentez ozetinde bulunamadi: {ad}")
            e = sozluk[ad]
            cikti.append((guvenli(ad), guvenli(e[:1].lower() + e[1:])))
        return cikti
    metin = (KOK / "sonuclar" / "sentez" / "ozet.md").read_text(encoding="utf-8")
    knn_blok = metin.split("## K-NN artı/eksi tablosu")[1].split("## K-Means artı/eksi tablosu")[0].splitlines()
    km_blok = metin.split("## K-Means artı/eksi tablosu")[1].split("## Karşılaştırma özeti")[0].splitlines()
    knn_arti = talepler(knn_blok, ["Çoğunluk tabanından anlamlı olarak iyi", "Denetimli rakiplerle rekabetçi", "Tahmin gerçek komşularla açıklanır"])
    knn_eksi = talepler(knn_blok, ["Doğrulukta en iyi değil", "Duyarlılık hedefi tutmuyor", "Ölçeklemeye çok duyarlı"])
    km_arti = talepler(km_blok, ["Etiketsiz olarak tesadüften anlamlı yapı bulur", "Merkezler okunabilir"])
    km_eksi = talepler(km_blok, ["Sınıflandırmada K-NN'den anlamlı olarak düşük", "Küme yapısı belirgin değil", "K baştan gerekir"])

    def kart(ad, arti, eksi):
        return (f'<div class="kart"><h4>{ad}</h4><div class="artieksi grup-arti"><ul>'
                + "".join(f'<li><i></i><span>{madde(m, e)}</span></li>' for m, e in arti) + '</ul></div><div class="artieksi eksi"><ul>'
                + "".join(f'<li><i></i><span>{madde(m, e)}</span></li>' for m, e in eksi) + "</ul></div></div>")
    govde = (
        '<p class="sonuc-cumle gir" style="margin-top:0"><b>K-NN makul, rekabetçi ve açıklaması kolay bir temel modeldir, ama avantajı ölçülemedi. K-Means sınıflandırıcı değil, keşif aracıdır.</b></p>'
        f'<div class="iki gir" style="margin-top:32px">{kart("K-NN", knn_arti, knn_eksi)}{kart("K-Means", km_arti, km_eksi)}</div>'
        f'<p class="uyari-metin gir" style="margin-top:24px">Sınır: tek veri seti ({N_HASTA} hasta), test gücü düşük, dış doğrulama yapılmadı. "Fark gösterilemedi" eşdeğer demek değildir.</p>'
        + kaynak_satiri("sonuclar/sentez/ozet.md"))
    return bolum("s9", "Sonuç", "Artıları ve eksileri açıkça söylüyoruz: avantaj doğrulukta değil, açıklanabilirliktedir.", govde, no=9)


# --------------------------------------------------------------------------
# Yedek bolumler: baslik ve iddia gorunur, icerik kapali akordeon
# --------------------------------------------------------------------------
def yedek_bolum(kimlik, etiket, iddia, icerik):
    return (f'<section class="bolum yedek" id="{kimlik}"><div class="kapsayici">'
            f'<div class="etiket gir">{etiket}</div><h2 class="iddia gir">{iddia}</h2>'
            + akordeon("Ayrıntıyı göster", "Ayrıntıyı gizle", icerik) + '</div></section>')


def yedek_y1():
    isim = {"varsayilan": "Varsayılan eşik", "k1": "Eğitimde seçilen eşik (K1)", "k2": "Youden eşiği (K2)"}
    olcutler = []
    for kural, ad in isim.items():
        sat = [s for s in ESIK if s["kural"] == kural]
        satirlar_ = [{"ad": s["model"], "sinif": "knn" if s["model"] == "K-NN" else "", "ort": float(s["duyarlilik_ort"]), "std": float(s["duyarlilik_std"])} for s in sat]
        en_iyi = max(satirlar_, key=lambda r: r["ort"])
        tutan = [r["ad"] for r in satirlar_ if r["ort"] >= HEDEF_DUYARLILIK]
        cumle = (f"<b>{ad}:</b> en yüksek duyarlılık {en_iyi['ad']} ile {yuzde(en_iyi['ort'])}. "
                 + ("Hiçbir model %80 hedefini tutturamadı. " if not tutan else f"Hedefi tutturan: {', '.join(tutan)}. ")
                 + "Farklar düzeltmeli testte anlamlı değil, fark gösterilemedi.")
        olcutler.append({"ad": ad, "maks": 1, "bicim": "pct", "satirlar": satirlar_, "cumle": cumle,
                         "taban": {"deger": HEDEF_DUYARLILIK, "ad": "hedef %80"}})
    j = [float(s["jaccard"]) for s in ORTUSME]
    icerik = (
        '<p class="alt gir">Eşiği değiştirmek duyarlılığı biraz artırır, ama bedeli özgüllüktür ve hedef yine tutmaz.</p>'
        + grafik_karti("g_y1", olcutler)
        + f'<div class="izgara u2 gir" style="margin-top:24px"><div class="sayi-kart"><div class="b">%{round(min(j) * 100)} ile %{round(max(j) * 100)}</div><div class="a">dört modelin yanlış yaptığı hastaların örtüşmesi (Jaccard), hatalar ortaktır</div></div>'
        '<div class="sayi-kart"><div class="b">0,5</div><div class="a">panelin kullandığı varsayılan eşik, çünkü eşik ayarı hedefi kurtarmadı</div></div></div>'
        + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/degerlendirme.py", "esik_sec", "Eşik yalnızca eğitim bölümünün skorlarından seçilir.", kp_esik)
        + kaynak_satiri("sonuclar/hata_analizi/esik_ozet_tablo.csv", "sonuclar/hata_analizi/hata_ortusme_tablo.csv"))
    return yedek_bolum("y1", "Y1 Eşik ve hata analizi", "Karar eşiğini değiştirmek duyarlılığı artırır ama hedef yine tutmaz.", icerik)


def yedek_y2():
    tohum = csv_oku("sonuclar/kontrol/tohum_tablo.csv")
    sec = [("K-NN", "K-NN"), ("LR", "LR"), ("SVM", "SVM"), ("RF", "RF"), ("K-Means (K=2)", "K-Means K=2")]
    tohumlar = ["0", "1", "2", "42"]
    t_satir = []
    for m, gorunen in sec:
        v = {s["tohum"]: float(s["dogruluk_ort"]) for s in tohum if s["model"] == m and s["tohum"] in tohumlar}
        t_satir.append([gorunen] + [yuzde(v[t]) for t in tohumlar] + [puan(max(v.values()) - min(v.values())).replace("+", "")])
    genis = [s for s in csv_oku("sonuclar/kontrol/izgara_genis_ozet.csv") if s["metrik"] == "dogruluk"]
    g_satir = [[{"knn": "K-NN", "lr": "LR", "svm": "SVM"}[s["model"]], yuzde(float(s["ana_ort"])), yuzde(float(s["genis_ort"])), puan(float(s["fark"])), tr(float(s["p_ham"]), 3)] for s in genis]
    if any(float(s["p_ham"]) < 0.05 for s in genis):
        raise ValueError("genisletilmis izgarada anlamli fark var, sayfa metni guncellenmeli")
    rf = csv_oku("sonuclar/kontrol/rf_agac_tablo.csv")
    rf_satir = [[s["n_estimators"], yuzde(float(s["dogruluk_ort"])), puan(float(s["dogruluk_fark_300"])) if s["n_estimators"] != "300" else "referans"] for s in rf]
    ni = csv_oku("sonuclar/kontrol/kmeans_ninit_tablo.csv")
    ni_satir = [[s["n_init"], yuzde(float(s["cv_dogruluk_ort"])), tr(float(s["silhouette_tum_veri"]), 4)] for s in ni]
    icerik = (
        '<p class="alt gir">"Başka değerler denediniz mi" sorusuna cevap: genişletilmiş ızgara, dört tohum, ağaç sayısı ve başlangıç sayısı. Ana sonuç değişmedi.</p>'
        '<div class="iki gir"><div class="kart tablo-kart"><p class="tablo-baslik">Tohum (doğruluk)</p>'
        + tablo(["Model", "0", "1", "2", "42", "Aralık"], t_satir, sag=(1, 2, 3, 4, 5)) + '</div>'
        '<div class="kart tablo-kart"><p class="tablo-baslik">Genişletilmiş ızgara (doğruluk)</p>'
        + tablo(["Model", "Ana", "Geniş", "Fark", "p"], g_satir, sag=(1, 2, 3, 4)) + '</div></div>'
        '<div class="iki gir" style="margin-top:24px"><div class="kart tablo-kart"><p class="tablo-baslik">Random Forest ağaç sayısı</p>'
        + tablo(["Ağaç", "Doğruluk", "300'e göre"], rf_satir, sag=(1, 2)) + '</div>'
        '<div class="kart tablo-kart"><p class="tablo-baslik">K-Means başlangıç sayısı</p>'
        + tablo(["Başlangıç", "Doğruluk", "Silhouette"], ni_satir, sag=(1, 2)) + '</div></div>'
        '<p class="sonuc-cumle gir"><b>Ana sonuç değişmedi.</b> Genişletilmiş ızgarada hiçbir modelde anlamlı fark çıkmadı.</p>'
        + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/kmeans.py", "SECILEN_PARAMETRELER", "Her ayarın gerekçesi ve onu sınayan kontrol deneyi kodda yazılı.", kp_kmeans_sec)
        + kaynak_satiri("sonuclar/kontrol/tohum_tablo.csv", "izgara_genis_ozet.csv", "rf_agac_tablo.csv", "kmeans_ninit_tablo.csv"))
    return yedek_bolum("y2", "Y2 Her değeri denediniz mi", "Kontrol deneyleri seçimlerimizin sonucu değiştirmediğini gösteriyor.", icerik)


def yedek_y3():
    req = DOSYALAR["requirements.txt"]
    ana = [s for s in req if s.split("==")[0] in ("numpy", "pandas", "scipy", "scikit-learn", "streamlit", "pytest")]
    adimlar = ('<ol class="adimlar gir"><li><span>Sürümleri kur: <code>.venv/bin/pip install -r requirements.txt</code></span></li>'
               '<li><span>Testleri çalıştır: <code>.venv/bin/python -m pytest testler -q</code></span></li>'
               '<li><span>Defterleri yeniden çalıştır ve sonuç dosyalarını karşılaştır.</span></li></ol>')
    icerik = (
        f'<p class="alt gir">Sürümler tek tek sabitlendi ({bag("requirements.txt", 1, len(req), etiket="requirements.txt")}, {gh_ad("requirements.txt", 1, len(req))}), sonucu etkileyen her varsayılan kodda açık yazıldı ve bir test bunu denetliyor (<a href="#testler">Testler</a>).</p>'
        '<div class="izgara u2 gir"><div class="kart tablo-kart"><p class="tablo-baslik">Bazı sabit sürümler</p>'
        + tablo(["Paket", "Sürüm"], [[s.split("==")[0], s.split("==")[1]] for s in ana]) + '</div>'
        '<div class="kart"><p class="tablo-baslik">Sürüm değişirse ne yapılır</p>' + adimlar + "</div></div>"
        + '<div class="bosluk"></div>'
        + kod_bolumde("kaynak/knn.py", "knn_hatti, açık varsayılanlar", "Sonucu etkileyen her ayar açık yazılı, kütüphane varsayılanına güvenilmez.", kp_y3)
        + kaynak_satiri("requirements.txt"))
    return yedek_bolum("y3", "Y3 Sürüm artarsa bozulur mu", "Sürümler sabitlendi ve varsayılanlar testle açık yazıldı.", icerik)


# --------------------------------------------------------------------------
# Kaynak ve Testler (en altta, yalnizca anlatilacak parcalar)
# --------------------------------------------------------------------------
GOREVLER = {
    "kaynak/veri.py": "Veriyi okur ve sızıntısız ön işleme hattını kurar.",
    "kaynak/degerlendirme.py": "Çapraz doğrulama ve iç içe seçim.",
    "kaynak/knn.py": "K-NN hattı ve seçilen ayarlar.",
    "kaynak/kmeans.py": "K-Means hattı, etiket görmeyen kümeleme.",
    "kaynak/modeller.py": "Karşılaştırılan diğer modeller ve ayar ızgaraları.",
}

KAYNAK_OGELERI = [
    ("kaynak/veri.py", "yukle_veri", "Ham veriyi okur, hedefi iki sınıfa çevirir.", kp_veri, "veri"),
    ("kaynak/veri.py", "onisleme_hatti", "Doldurma, ölçekleme ve kodlamayı tek hatta toplar.", kp_onisleme, "onisleme"),
    ("kaynak/degerlendirme.py", "capraz_dogrulama_katmanlari", "Tüm modeller için aynı 50 dış bölmeyi üretir.", kp_katman, None),
    ("kaynak/degerlendirme.py", "ic_ice_capraz_dogrula", "Ayarı iç döngüde seçer, dış test bölümünü yalnızca ölçmek için kullanır.", kp_icice, "ic_ice"),
    ("kaynak/knn.py", "SECILEN_PARAMETRELER", "K-NN'in nihai ayarları, tek sözlükte.", kp_knn_sec, None),
    ("kaynak/knn.py", "knn_hatti", "Ön işlemeyi ve en yakın komşu oyunu tek hatta kurar.", kp_knn, "knn"),
    ("kaynak/kmeans.py", "kmeans_hatti", "Etiket görmeden hastaları kümelere ayırır.", kp_kmeans, "kmeans"),
    ("kaynak/modeller.py", "IZGARALAR", "Her modelin iç döngüde denenen ayarları.", kp_izgara, None),
    ("kaynak/modeller.py", "taban_hatti", "Her hastaya çoğunluk sınıfını söyleyen alt çıta.", kp_taban, "taban"),
    ("kaynak/modeller.py", "lr_hatti", "Lojistik regresyon: katsayıların toplamıyla karar verir.", kp_lr, "lr"),
    ("kaynak/modeller.py", "svm_hatti", "SVM: sınıfları en geniş boşlukla ayıran sınırı arar.", kp_svm, "svm"),
    ("kaynak/modeller.py", "rf_hatti", "Random Forest: çok sayıda ağacın oyuyla karar verir.", kp_rf, "rf"),
]


def bolum_kod():
    gruplar, onceki = "", None
    for dosya, ad, gorev, kurucu, iz in KAYNAK_OGELERI:
        if dosya != onceki:
            gruplar += (f'<div class="dosya-bas gir"><b>{bag(dosya, etiket=dosya)}</b><span>{GOREVLER[dosya]}</span>{gh_dugme(dosya)}</div>')
            onceki = dosya
        figur = kurucu()
        a, b = parca.son
        calistir = '<button class="dugme calistir">Çalıştır</button>' if iz else ""
        gruplar += (f'<div class="ac oge gir"><div class="oge-ust"><div class="oge-ad"><code>{ad}</code><span>{gorev}</span></div>'
                    f'<div class="oge-dugmeler">{ac_dugme("Kodu göster", "Kodu gizle")}{calistir}{bag(dosya, a, b, etiket="Pencerede aç").replace(chr(34) + "kb" + chr(34), chr(34) + "kb dugme-kb" + chr(34))}{gh_dugme(dosya, a, b)}</div></div>'
                    f'<div class="ac-kutu"><div class="ac-ic">{figur}</div></div></div>')
    return bolum("kod", "Kaynak", "Hocaya anlatılacak kod parçaları, dosya dosya.", gruplar)


# Testler: (dosya, test adi, tek cumle aciklama). Adlar kodda aranir, bulunamazsa betik durur.
TESTLER_SEC = [
    ("testler/test_knn.py", "test_test_bolumunu_ve_etiketini_bozmak_ogrenileni_degistirmez",
     "Yalnızca test satırları bozulunca öğrenilenler aynı kalıyor, eğitim satırları bozulunca değişiyor. Yani sızıntı olsaydı test yakalardı."),
    ("testler/test_kmeans.py", "test_fit_yalnizca_egitim_satirlarini_gorur_gozcu",
     "Hattın başına bir gözcü konur ve öğrenme sırasında yalnızca eğitim satırlarını gördüğü doğrulanır. Kasıtlı sızıntılı hatta ise test satırlarını yakalar."),
    ("testler/test_degerlendirme.py", "test_ic_ice_secim_dis_test_bolumune_bakmaz",
     "Dış test etiketleri tersine çevrilse de seçilen ayar ve iç skor değişmiyor. Yani K, test verisine bakılmadan seçiliyor."),
    ("testler/test_degerlendirme.py", "test_ayni_katmanlar_modeller_arasi",
     "İki farklı model aynı dış test bölümlerinde ölçülüyor. Yani karşılaştırma aynı hastalar üzerinde, adil yapılıyor."),
    ("testler/test_kmeans.py", "test_kumeleme_etikete_bagimsiz",
     "Etiketler karıştırılsa da küme merkezleri birebir aynı kalıyor. Yani K-Means hastalık etiketini hiç görmüyor."),
    ("testler/test_degerlendirme.py", "test_metrikler_elle",
     "Doğruluk, duyarlılık, özgüllük ve F1 küçük bir örnekte elle hesaplanıp kütüphaneyle karşılaştırılıyor. Raporlanan ölçütler doğru formüle dayanıyor."),
    ("testler/test_knn.py", "test_tohum_sabit_ayni_sonuc",
     "Aynı tohumla çapraz doğrulama iki kez çalışınca sonuç tablosu birebir aynı çıkıyor. Yani sonuçlar tekrar üretilebiliyor."),
    ("testler/test_modeller.py", "test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit",
     "Sonucu etkileyen kütüphane ayarları kodda açık yazılı ve beklenen değerde. Yani kütüphane sürümü değişse de sonuç değişmesin diye."),
]


def bolum_testler():
    n = test_sayisi()
    satirlar = ""
    for dosya, ad, aciklama in TESTLER_SEC:
        a, b = fonksiyon_araligi(dosya, ad)
        satirlar += (f'<div class="ac oge gir"><div class="oge-ust"><div class="oge-ad"><code>{ad}</code><span>{aciklama}</span></div>'
                     f'<div class="oge-dugmeler">{ac_dugme("Kodu göster", "Kodu gizle").replace("<button ", f"<button data-lazy=" + chr(34) + f"{dosya}|{a}|{b}" + chr(34) + " ", 1)}'
                     f'{bag(dosya, a, b, etiket="Pencerede aç").replace(chr(34) + "kb" + chr(34), chr(34) + "kb dugme-kb" + chr(34))}{gh_dugme(dosya, a, b)}</div></div>'
                     '<div class="ac-kutu"><div class="ac-ic"><div class="t-kod"></div></div></div></div>')
    govde = (
        f'<div class="izgara u2 gir"><div class="sayi-kart"><div class="b" data-say="{n}">0</div><div class="a">test, parametreli koşular dahil, hepsi tek komutla çalışır</div></div>'
        '<div class="kart"><p class="tablo-baslik">Çalıştırma</p><code class="komut">.venv/bin/python -m pytest testler -q</code>'
        '<p class="uyari-metin" style="margin:12px 0 0">Aşağıda anlatmaya değer sekiz test var.</p></div></div>'
        + '<div class="bosluk"></div>' + satirlar)
    return bolum("testler", "Testler", "Testler sızıntıyı, hesapları ve sonuçların tekrar üretilebilirliğini sınıyor.", govde)


def test_sayisi():
    import subprocess
    cikti = subprocess.run([sys.executable, "-m", "pytest", "testler", "--collect-only", "-q"], cwd=KOK, capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", cikti.stdout + cikti.stderr)
    if not m:
        raise RuntimeError("pytest test sayisi okunamadi")
    return int(m.group(1))


def sayfa():
    global IZ
    IZ = izleri_hesapla()
    yedekler = [("y1", "Y1", "Eşik ve hata analizi"), ("y2", "Y2", "Her değeri denediniz mi"), ("y3", "Y3", "Sürüm artarsa bozulur mu")]
    ana = [("s1", "1", "Giriş"), ("s2", "2", "Veri"), ("s3", "3", "Akış"), ("s4", "4", "K-NN"), ("s5", "5", "K-Means"), ("s6", "6", "Kıyas"),
           ("s7", "7", "Sadeleştirme"), ("s8", "8", "Panel"), ("s9", "9", "Sonuç")]
    ek = [("kod", "Kaynak"), ("testler", "Testler")]
    menu = "".join(f'<a href="#{k}" data-b="{k}" title="{ad}"><b>{n}</b><span class="ad">{ad}</span></a>' for k, n, ad in ana)
    menu += "".join(f'<a class="ek" href="#{k}" data-b="{k}">{ad}</a>' for k, ad in ek)
    yedek_menu = "".join(f'<a href="#{k}" data-b="{k}"><b>{n}</b>{ad}</a>' for k, n, ad in yedekler)
    govdeler = [bolum1(), bolum_veri(), bolum2(), bolum3(), bolum4(), bolum5(), bolum6(), bolum7(), bolum8()]
    yedek_govde = (
        '<section class="bolum yedek-ayrac" id="yedek-baslik" style="border-bottom:none;padding-bottom:0"><div class="kapsayici">'
        '<div class="etiket gir">Yedek</div><h2 class="iddia gir" style="margin-bottom:0">Soru gelirse açılacak bölümler.</h2></div></section>')
    yedek_govde += yedek_y1() + yedek_y2() + yedek_y3() + bolum_kod() + bolum_testler()
    # Tema: panel/tema.py icindeki PALETLER sozlugu ve YAZI_TIPI okunur.
    agac = ast.parse((KOK / "panel" / "tema.py").read_text(encoding="utf-8"))
    PAL, YAZI = None, None
    for d in agac.body:
        if isinstance(d, ast.Assign) and isinstance(d.targets[0], ast.Name):
            if d.targets[0].id == "PALETLER":
                PAL = ast.literal_eval(d.value)
            elif d.targets[0].id == "YAZI_TIPI":
                YAZI = ast.literal_eval(d.value)

    def degisken(tema):
        sat = ";".join(f"--t-{k}:{v}" for k, v in PAL[tema].items())
        if tema == "acik":
            ek = ("--t-vurgu-hafif:rgba(0,113,227,0.08);--t-vurgu-hafif2:rgba(0,113,227,0.18);--t-kod-zemin:#fbfbfd;--t-kod-no:#a1a1a6;"
                  "--t-kod-k:#ad3da4;--t-kod-s:#c4361f;--t-kod-n:#1c4fd6;--t-kod-c:#6e7781;--t-kod-f:#1b7f8c;--t-kod-a:#0f68a0;"
                  "--t-balon:#1d1d1f;--t-balon-yazi:#f5f5f7;--diger:#a8b0bf")
        else:
            ek = ("--t-vurgu-hafif:rgba(41,151,255,0.14);--t-vurgu-hafif2:rgba(41,151,255,0.28);--t-kod-zemin:#0f0f11;--t-kod-no:#636366;"
                  "--t-kod-k:#ff7ab2;--t-kod-s:#ff8170;--t-kod-n:#d9c97c;--t-kod-c:#8a96a3;--t-kod-f:#67d4c0;--t-kod-a:#6bdfff;"
                  "--t-balon:#f5f5f7;--t-balon-yazi:#1d1d1f;--diger:#5b6578")
        return f'html[data-tema="{tema}"]{{{sat};{ek};color-scheme:{"dark" if tema == "koyu" else "light"}}}'

    def simge(tema):
        renk = PAL[tema]["yazi"].replace("#", "%23")
        if tema == "acik":
            yol = f"<path d='M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z' fill='none' stroke='{renk}' stroke-width='1.8' stroke-linejoin='round'/>"
        else:
            isin = "".join(f"<line x1='12' y1='2.5' x2='12' y2='5' transform='rotate({a} 12 12)'/>" for a in range(0, 360, 45))
            yol = (f"<circle cx='12' cy='12' r='4' fill='none' stroke='{renk}' stroke-width='1.8'/>"
                   f"<g stroke='{renk}' stroke-width='1.8' stroke-linecap='round'>{isin}</g>")
        return f"url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>{yol}</svg>\")"

    kok_css = (f':root{{--yazi-tipi:{YAZI};--simge-acik:{simge("acik")};--simge-koyu:{simge("koyu")}}}\n'
               + degisken("acik") + "\n" + degisken("koyu") + "\n")
    css = kok_css + (SUNUM / "varliklar" / "stil.css").read_text(encoding="utf-8")
    js = (SUNUM / "varliklar" / "betik.js").read_text(encoding="utf-8")
    dosya_json = json.dumps(RENKLI, ensure_ascii=False).replace("</", "<\\/")
    yorum_json = json.dumps({d: sorted(gizli_satirlar(d)) for d in DOSYALAR}).replace("</", "<\\/")
    grafik_json = json.dumps(GRAFIKLER, ensure_ascii=False).replace("</", "<\\/")
    iz_json = json.dumps(IZLER, ensure_ascii=False).replace("</", "<\\/")
    ilk_tema = ('<script>(function(){var t=null;try{t=localStorage.getItem("sunum-tema")}catch(e){}'
                'if(t!=="acik"&&t!=="koyu"){t=window.matchMedia("(prefers-color-scheme: dark)").matches?"koyu":"acik"}'
                'document.documentElement.setAttribute("data-tema",t)})()</script>')
    return f"""<!DOCTYPE html>
<html lang="tr" data-tema="acik">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>K-NN ve K-Means ile kalp hastalığı risk analizi</title>
{ilk_tema}
<style>
{css}
</style>
</head>
<body data-gh="{GITHUB_TABAN}">
<nav class="nav" aria-label="Bölümler"><div class="ic">
<a class="marka" href="#s1">K-NN ve K-Means</a>
<div class="menu">{menu}
<div class="yedek" id="yedek"><button class="yedek-dugme" aria-haspopup="true">Yedek</button><div class="yedek-liste">{yedek_menu}</div></div></div>
<button class="tema-dugme" id="tema-dugme" aria-label="Temayı değiştir"></button></div>
<div class="ilerleme" id="ilerleme"></div></nav>
<main>
{"".join(govdeler)}
{yedek_govde}
</main>
<div class="uyari">Eğitim amaçlıdır, doktor yerine geçmez.</div>
<div class="perde" id="perde"></div>
<aside class="gor" id="gor" role="dialog" aria-label="Kod görüntüleyici"><header><div class="dosya-adi"></div>
<a class="dugme" id="gh-link" href="#" target="_blank" rel="noopener">GitHub'da aç</a><button class="dugme" id="gor-kapat">Kapat (Esc)</button></header><div class="govde"></div></aside>
<div class="perde" id="iz-perde"></div>
<aside class="gor izpen" id="izpen" role="dialog" aria-label="Çalıştırma izi"><header><div class="dosya-adi"></div>
<a class="dugme" id="iz-gh" href="#" target="_blank" rel="noopener">GitHub'da aç</a><button class="dugme" id="iz-kapat">Kapat (Esc)</button></header>
<div class="iz-icerik"><div class="iz-sol"><div class="iz-kod" id="iz-kod"></div></div><div class="iz-sag"><p class="iz-baslik" id="iz-baslik"></p><div class="iz-deger" id="iz-deger"></div></div></div>
<footer class="iz-alt"><button class="dugme kare" id="iz-onceki" aria-label="Önceki adım">{OK_SVG % "M15 5l-7 7 7 7"}</button><span class="iz-sayac" id="iz-sayac">1 / 1</span><button class="dugme kare" id="iz-sonraki" aria-label="Sonraki adım">{OK_SVG % "M9 5l7 7-7 7"}</button></footer></aside>
<script type="application/json" id="dosya-verisi">{dosya_json}</script>
<script type="application/json" id="yorum-verisi">{yorum_json}</script>
<script type="application/json" id="grafik-verisi">{grafik_json}</script>
<script type="application/json" id="iz-verisi">{iz_json}</script>
<script>
{js}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    cikti = sayfa()
    (SUNUM / "index.html").write_text(cikti, encoding="utf-8")
    print(f"sunum/index.html yazildi ({len(cikti) // 1024} KB)")
