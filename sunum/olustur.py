"""Sunum sitesini uretir: sunum/index.html (tek dosya, internetsiz acilir).

Kullanim (proje kokunden):  .venv/bin/python sunum/olustur.py

Proje kodu (kaynak, panel, requirements.txt) ve defterler okunup sayfaya gomulur, sozdizimi renklendirmesi tokenize ile burada yapilir.
Sayilar sonuclar/ altindaki CSV dosyalarindan okunur, elle sayi yazilmaz. Kod ya da sonuc degisince betik yeniden calistirilir.
"""
# ast: panel/tema.py'deki renk paletini streamlit'i ice aktarmadan okumak icin. csv, json, re: veri okuma ve gomme.
# html: kaçislama. keyword, tokenize, io: Python kodunu renklendirmek icin. pathlib: yollar.
import ast
import collections
import csv
import html
import io
import json
import os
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
    """Gomulecek dosyalar: kaynak/*.py, requirements.txt ve panelin tahmin kodu (git ls-files ile depodakiler)."""
    import subprocess
    adlar = subprocess.run(["git", "ls-files"], cwd=KOK, capture_output=True, text=True, check=True).stdout.splitlines()
    yollar = [KOK / p for p in sorted(adlar)
              if ((p.startswith("kaynak/") and p.endswith(".py")) or p in ("requirements.txt", "panel/app.py", "panel/veriler.py")) and (KOK / p).exists()]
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
        if dosya == "requirements.txt":
            # Test araci sunumda gosterilmez (dosya degismez, satir yalnizca parcada gizlenir).
            kume |= {i + 1 for i, x in enumerate(satir) if x.startswith("pytest")}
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


_AGAC = {}


def agac(dosya):
    """Dosyanin ast agaci (bir kez cozulur)."""
    if dosya not in _AGAC:
        _AGAC[dosya] = ast.parse("\n".join(DOSYALAR[dosya]))
    return _AGAC[dosya]


def ast_dugum(dosya, ad):
    """'islev' ya da 'Sinif.metod' adli tanimi (FunctionDef ya da ClassDef) dondurur."""
    govde, dugum = agac(dosya).body, None
    for p in ad.split("."):
        for d in govde:
            if isinstance(d, (ast.FunctionDef, ast.ClassDef)) and d.name == p:
                dugum, govde = d, d.body
                break
        else:
            raise ValueError(f"{dosya} icinde tanim bulunamadi: {ad}")
    return dugum


def fonksiyon_araligi(dosya, ad):
    """Tanimin ilk satirindan (dekorator dahil) son satirina kadar (a, b). Metod icin 'Sinif.metod' verilir."""
    d = ast_dugum(dosya, ad)
    return min([d.lineno] + [x.lineno for x in d.decorator_list]), d.end_lineno


def ifade_bul(dosya, n):
    """n. satiri iceren en kucuk ifadeyi (ast.stmt) dondurur. Doner: (dugum, a, b).

    Cok satirli ifadenin tamami tek aralik olur (lineno..end_lineno). Bilesik ifadede (for, if, def) yalnizca baslik satirlari alinir.
    Sozluk atamasinda n bir girdinin icindeyse yalnizca o girdi (anahtar..deger) alinir.
    """
    en = None
    for d in ast.walk(agac(dosya)):
        if isinstance(d, ast.stmt) and d.lineno <= n <= d.end_lineno and (en is None or d.end_lineno - d.lineno <= en.end_lineno - en.lineno):
            en = d
    if en is None:
        return None, n, n
    if isinstance(en, (ast.For, ast.While, ast.If, ast.With, ast.FunctionDef, ast.ClassDef, ast.Try)):
        b = en.body[0].lineno - 1
        while b > en.lineno and (not DOSYALAR[dosya][b - 1].strip() or yorum_satiri(DOSYALAR[dosya][b - 1])):
            b -= 1
        return en, en.lineno, b
    if isinstance(en, ast.Assign) and isinstance(en.value, ast.Dict) and en.end_lineno - en.lineno >= 4:
        for k, v in zip(en.value.keys, en.value.values):
            if k.lineno <= n <= v.end_lineno:
                return en, k.lineno, v.end_lineno
        return en, en.lineno, en.lineno
    return en, en.lineno, en.end_lineno


# Kaynak dosyalardaki buyuk harfli sabitlerin tanimlari: ad -> (dosya, ilk satir, son satir). Degerler import ile okunur.
KAYNAK_DOSYALARI = ["kaynak/veri.py", "kaynak/degerlendirme.py", "kaynak/knn.py", "kaynak/kmeans.py", "kaynak/modeller.py"]


def sabit_tanimlari():
    cikti = {}
    for dosya in KAYNAK_DOSYALARI:
        for d in agac(dosya).body:
            if isinstance(d, ast.Assign) and len(d.targets) == 1 and isinstance(d.targets[0], ast.Name) and d.targets[0].id.upper() == d.targets[0].id:
                cikti.setdefault(d.targets[0].id, (dosya, d.lineno, d.end_lineno))
    return cikti


class Ham(str):
    """Tirnaksiz yazilacak aciklayici deger metni (nesne olan gercek cagri degerleri icin)."""


def deger_metni(v):
    """Degeri sayfada kisa ve okunur yazar (mutlak yol yazilmaz, uzun listeler kisaltilir)."""
    from pathlib import PurePath
    if isinstance(v, PurePath):
        try:
            return str(v.relative_to(KOK))
        except ValueError:
            return v.name
    if isinstance(v, str):
        return '"' + v.replace(str(KOK) + "/", "") + '"'
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return tr(v, 4).rstrip("0").rstrip(",") if v != int(v) else str(int(v))
    if isinstance(v, dict):
        m = "{" + ", ".join(f"{deger_metni(k)}: {deger_metni(x)}" for k, x in v.items()) + "}"
    elif isinstance(v, tuple):
        m = "(" + ", ".join(deger_metni(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    elif isinstance(v, (list, range)):
        ogeler = [deger_metni(x) for x in v]
        m = "[" + ", ".join(ogeler[:6]) + (f", ... ({len(ogeler)} öğe)" if len(ogeler) > 6 else "") + "]"
    else:
        m = str(v)
    return m if len(m) <= 110 else m[:107] + "..."


# Anlami baglama gore degisen adlar: aciklama izin baglamina (knn, sade, kmeans) gore secilir.
BAGLAMA_BAGLI = {"k", "sadelestirme"}
NEDEN_BAGLAM = {
    ("knn", "k"): "Oy veren komşu sayısı. Tek sayı, iki sınıflı oyda eşitlik olmasın diye.",
    ("knn", "sadelestirme"): "Özellik seçimi ya da PCA. Ana yapılandırmada kullanılmaz (None).",
    ("sade", "k"): "Oy veren komşu sayısı. Tek sayı, iki sınıflı oyda eşitlik olmasın diye.",
    ("sade", "sadelestirme"): "Sadeleştirme türü ve sayısı. Bu izde önce özellik seçimi (8 sütun), sonra PCA (5 bileşen) gösterilir, ana yapılandırmada ikisi de kapalıdır (None).",
    ("kmeans", "k"): "Küme sayısı: kaç gruba ayrılacağı. Bu izde 2, çünkü silhouette 2 ile 10 arasında en yüksek bu değerde.",
    ("kmeans", "sadelestirme"): "K-Means için yalnızca PCA desteklenir. Ana yapılandırmada kullanılmaz (None).",
}


# Degerlerin neden oyle oldugu: koddaki gerekce yorumlarinin kisa ozeti (ad -> cumle).
NEDEN = {
    "TOHUM": "Bölmeleri ve rastgele modelleri sabitler, sonuçlar her çalıştırmada aynı çıksın diye. 42 keyfi bir sayıdır, 0, 1 ve 2 ile de kontrol edildi.",
    "CV_KAT": "Veri 5 parçaya bölünür, 4 parça eğitim, 1 parça test olur. Küçük veride eğitim kısmı çok küçülmez.",
    "CV_TEKRAR": "Bölme işlemi 10 kez farklı karıştırmayla tekrarlanır, tek bölmenin şansa bağlı oynaklığı azalır. 5 x 10 = 50 dış katman.",
    "IC_KAT": "Dış eğitim kısmı kendi içinde 5 parçaya bölünür, K bu iç parçalarla seçilir.",
    "SECILEN_PARAMETRELER": "Paneldeki son modelin ayarları, tüm veride seçildi. Başarı kestirimi değildir.",
    "tohum": "Projedeki ortak tohum (TOHUM), iç bölmeler her seferinde aynı çıksın diye.",
    "skorlama": "İç döngüde ayar dengeli doğruluğa göre seçilir, sınıflar dengesiz olsa da yanıltmasın diye.",
    "katmanlar": "Verilmezse 5 x 10 dış katman kullanılır.",
    "parametre_izgarasi": "Denenecek ayarların listesi. K-NN için K 1 ile 20, ağırlık, uzaklık ve kodlama.",
    "OZELLIKLER": "Hedef hariç 13 özellik sütunu.",
    "SAYISAL": "5 sürekli ölçüm (yaş, kan basıncı, kolesterol, en yüksek kalp hızı, ST çökmesi).",
    "KATEGORIK": "Sıralaması olmayan kategorik sütunlar, one-hot ile kodlanır.",
    "ORDINAL": "Sıralı tam sayı sütunu (ca), tek sayıya çevrilir.",
    "agirlik": "uniform: bütün komşuların oyu eşit. distance: yakın komşunun oyu daha ağır.",
    "metrik": "Uzaklık ölçüsü. manhattan: sütun farklarının mutlak değerleri toplanır. euclidean: kareler toplamının karekökü.",
    "kodlama": "onehot: her kategori ayrı 0 ya da 1 sütunu. ordinal: kategori tek sayıya çevrilir.",
    "olcekle": "Ölçekleme açık: büyük birimli sütunlar (kolesterol gibi) mesafede baskın olmasın.",
    "olceklemesiz": "Yalnızca ölçeğin etkisini göstermek için kapatılır, varsayılan kapalı değildir.",
    "n_init": "K-Means farklı başlangıçla bu kadar çalıştırılır, en düşük hatalı sonuç alınır. 1, 10, 20 ve 50 denendi, sonuç değişmedi.",
    "k_araligi": "K eğitimde seçilecekse denenen küme sayıları.",
    "ozellikler": "surekli: yalnızca 5 sürekli sütun. K-Means ortalama kullanır, ikili sütunlarda anlamlı değildir.",
    "alpha": "Ceza şiddeti: büyükse katsayılar daha çok küçülür.",
    "l1_ratio": "0 ise saf L2 cezası, 1 ise saf L1.",
    "c": "Hata cezası: büyükse sınır eğitim hastalarına daha sıkı uyar.",
    "gamma": "rbf çekirdeğinin genişliği.",
    "kernel": "Çekirdek türü: rbf, sınırın düz bir çizgi olmak zorunda olmadığı anlamına gelir.",
    "n_estimators": "Ağaç sayısı, tüm karşılaştırmada aynı.",
    "RF_AGAC_SAYISI": "Ağaç sayısı sabit tutuldu, 100 ve 500 ile de kontrol edildi.",
    "max_depth": "Ağaç derinliği sınırı, ezberlemeyi azaltır.",
    "min_samples_leaf": "Yaprakta en az bu kadar hasta olur.",
    "max_features": "Her bölmede bakılan özellik sayısı.",
    "strateji": "Sayısal sütunlarda medyan (uç değerlerden az etkilenir), ordinal sütunda en sık değer.",
    "olcek": "Ölçekleme, ortalama ve standart sapmayı yalnızca eğitimden öğrenir.",
    "HEDEF_DUYARLILIK": "Duyarlılık hedefi %80.",
    "VERI_DOSYASI": "Ham Cleveland dosyası, depoda saklanır.",
    "SUTUNLAR": "Dosyada başlık satırı yoktur, 14 sütun adı kodda verilir.",
}


def adlar_ve_degerler(dosya, dugum, a, b, cagri=None):
    """Ifadede gecen adlari ve (varsa) kodun kendisinden okunan degerleri dondurur: [(ad, deger_metni, tanim(dosya, a, b))]."""
    if dugum is None:
        return []
    if isinstance(dugum, ast.FunctionDef):
        adlar = [x.arg for x in dugum.args.args + dugum.args.kwonlyargs]
    else:
        if isinstance(dugum, ast.For):
            kokler = [dugum.target, dugum.iter]
        elif isinstance(dugum, (ast.If, ast.While)):
            kokler = [dugum.test]
        elif isinstance(dugum, ast.With):
            kokler = list(dugum.items)
        elif isinstance(dugum, ast.Assign) and isinstance(dugum.value, ast.Dict) and dugum.end_lineno - dugum.lineno >= 4:
            kokler = [x for k, x in zip(dugum.value.keys, dugum.value.values) if a <= k.lineno <= b]
        else:
            kokler = [dugum]
        adlar = []
        for k in kokler:
            for d in ast.walk(k):
                if isinstance(d, ast.Name) and (isinstance(d.ctx, ast.Load) or d.id in sabit_tanimlari()) and d.id not in adlar:
                    adlar.append(d.id)
    # Kapsayan islev (ilk bulunan en icteki): parametre varsayilanlari buradan okunur
    kapsayan = None
    for d in ast.walk(agac(dosya)):
        if isinstance(d, ast.FunctionDef) and d.lineno <= a and b <= d.end_lineno and (kapsayan is None or d.end_lineno - d.lineno <= kapsayan.end_lineno - kapsayan.lineno):
            kapsayan = d
    parametreler = {}
    if kapsayan is not None:
        arg = kapsayan.args
        liste = arg.args + arg.kwonlyargs
        varsayilan = [None] * (len(arg.args) - len(arg.defaults)) + list(arg.defaults) + list(arg.kw_defaults)
        for x, v in zip(liste, varsayilan):
            parametreler[x.arg] = (x.lineno, v)
    sabitler = sabit_tanimlari()
    cikti = []
    for ad in adlar:
        if ad in parametreler:
            satir, v = parametreler[ad]
            deger = None
            kapsayan_ad = kapsayan.name
            if cagri and ad in (cagri.get(kapsayan_ad) or {}):
                # Izin gercek calistirma degeri (imza varsayilani degil)
                gv = (cagri[kapsayan_ad])[ad]
                deger = str(gv) if isinstance(gv, Ham) else deger_metni(gv)
            elif v is not None:
                try:
                    deger = deger_metni(ast.literal_eval(v))
                except ValueError:
                    if isinstance(v, ast.Name) and v.id in sabitler:
                        deger = deger_metni(sabit_degeri(v.id)) + f" ({v.id})"
                    else:
                        try:
                            deger = deger_metni(eval(compile(ast.Expression(v), "v", "eval"), {"range": range}))
                        except Exception:
                            deger = None
            varsayilan_mi = deger is not None and not (cagri and ad in (cagri.get(kapsayan_ad) or {}))
            cikti.append((ad, deger, (dosya, satir, satir), "varsayilan" if varsayilan_mi else True, kapsayan_ad))
        elif ad in sabitler:
            sd, sa, sb = sabitler[ad]
            sv = sabit_degeri(ad)
            cikti.append((ad, yuzde(sv, 0) if ad == "HEDEF_DUYARLILIK" else deger_metni(sv), (sd, sa, sb), False, None))
    return cikti


def param_satiri(dosya, a, b, ad):
    """Adin, adimi kapsayan islevin parametresi olarak tanimlandigi satir (yoksa None)."""
    kapsayan = None
    for d in ast.walk(agac(dosya)):
        if isinstance(d, ast.FunctionDef) and d.lineno <= a and b <= d.end_lineno and (kapsayan is None or d.end_lineno - d.lineno <= kapsayan.end_lineno - kapsayan.lineno):
            kapsayan = d
    if kapsayan is None:
        return None
    for x in kapsayan.args.args + kapsayan.args.kwonlyargs:
        if x.arg == ad:
            return x.lineno
    return None


VARSAYILAN_KULLANILAN = []   # imza varsayilani gosterilen (gercek cagri degeri verilmemis) adlar, denetim icin


def sabit_degeri(ad):
    import importlib
    d = sabit_tanimlari()[ad][0]
    return getattr(importlib.import_module(d[:-3].replace("/", ".")), ad)


def adim_kur(dosya, n, baslik, acik, cikan, ek=None, baglam=(), cagri=None, tanim_yeri=None):
    """Bir adimi kurar: kaynak koddaki gercek ifadenin satir araligi (AST), aciklama, cikan deger ve deger kutusu.

    ek: calisma zamaninda okunan degerler, ad -> deger ya da (deger, neden) ya da (deger, neden, (dosya, satir)).
    """
    dugum, a, b = ifade_bul(dosya, n)
    ek = dict(ek or {})
    degerler = []

    def coz(e, ad):
        e = e if isinstance(e, tuple) else (e,)
        return e[0], (e[1] if len(e) > 1 else nedeni_bul(ad)), (e[2] if len(e) > 2 else None)
    def nedeni_bul(ad):
        # Baglama gore degisen adlarin (k, sadelestirme) aciklamasi varsayilana dusmez, eksikse derleme hata verir.
        for bg in baglam:
            if (bg, ad) in NEDEN_BAGLAM:
                return NEDEN_BAGLAM[(bg, ad)]
        if ad in BAGLAMA_BAGLI:
            raise ValueError(f"{dosya}:{a}-{b} adiminda '{ad}' icin bu izin baglamina ozgu aciklama yok (ek ya da NEDEN_BAGLAM gerekli)")
        return NEDEN.get(ad, "")
    for ad, deger, (td, ta, tb), param, fn_ad in adlar_ve_degerler(dosya, dugum, a, b, cagri):
        neden = None
        if param == "varsayilan" and ad not in ek:
            VARSAYILAN_KULLANILAN.append((dosya, fn_ad, ad, deger))
        if ad in ek:
            deger, neden, yer = coz(ek.pop(ad), ad)
            if yer:
                td, ta, tb = yer[0], yer[1], yer[1]
        elif deger is None:
            continue
        if neden is None or neden == "":
            neden = nedeni_bul(ad)
        degerler.append({"ad": ad, "d": deger, "yd": td, "ya": ta, "yb": tb, "n": neden})
    # Ifadede gecmeyen ama adimda anlatilan degerler: tanim yeri sabit, verilen yer ya da adimin kendi satiri
    sabitler = sabit_tanimlari()
    for ad, e in ek.items():
        deger, neden, yer = coz(e, ad)
        ps = param_satiri(dosya, a, b, ad)
        td, ta, tb = (yer[0], yer[1], yer[1]) if yer else (sabitler[ad] if ad in sabitler else ((dosya, ps, ps) if ps else (dosya, a, a)))
        degerler.append({"ad": ad, "d": deger, "yd": td, "ya": ta, "yb": tb, "n": neden})
    return {"a": a, "b": b, "t": baslik, "o": acik or "", "c": cikan or "", "d": degerler}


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
    "kmeans": "K-Means: kümeleme, K seçimi ve küme etiketi",
    "taban": "Çoğunluk tabanı: herkese aynı tahmin",
    "lr": "Lojistik regresyon: katkılar toplanıyor",
    "svm": "SVM: hasta sınırın hangi yanında",
    "rf": "Random Forest: ağaçlar oy veriyor",
    "sade": "Sadeleştirme: özellik seçimi ve PCA hattın içinde",
    "esik": "Eşik: eğitimde seçilir, teste uygulanır",
}
BAGLAM_DOSYA = {"kaynak/knn.py": "knn", "kaynak/kmeans.py": "kmeans"}
IZ_CAGRI = {}   # iz adi -> {islev adi: {parametre: gercek calistirma degeri}} (izleri_hesapla doldurur)
IZLER = {}   # iz adi -> iz adimlari (gercek kod calistirilarak uretilir)
IZ = {}      # iz adi -> {"ara", "baslik", "html"} listesi (izleri_hesapla doldurur)
OK_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="%s"/></svg>'


def parca(dosya, araliklar, aciklamalar, iz=None, baslik=None, adim=True):
    """Gercek dosyadan satir araliklarini gosterir (docstring ve tek basina yorum satirlari gizli, def satiri gorunur).

    araliklar: (a, b) ya da (a, b) listesi. aciklamalar: (kod satirinda aranan metin, aciklama) listesi.
    iz: istege bagli, IZ sozlugundeki iz adi (gercek calistirilmis "Adim adim" adimlari). Yoksa adimlar aciklamalardan kurulur.
    adim=False ise parcada "Adim adim calistir" dugmesi olmaz (hesap izi gerekmeyen parcalar).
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
    # Adim adim pencere verisi: her adim kaynak koddaki gercek ifadeye (AST satir araligi) baglanir.
    ad_iz = iz or f"{dosya}:{gosterilen[0][0]}-{gosterilen[-1][0]}"
    if adim and ad_iz not in IZLER:
        kaynak_adimlar = IZ[iz] if iz else [{"ara": ar, "baslik": "", "html": "", "acik": m} for ar, m in aciklamalar]
        adimlar, son = [], 0
        for ad in kaynak_adimlar:
            j = sira_bul(ad["ara"], son)
            son = j
            if iz == "sade":
                baglam = ("sade", "knn")
            elif iz:
                baglam = (iz, BAGLAM_DOSYA.get(dosya, ""))
            else:
                baglam = (BAGLAM_DOSYA.get(dosya, ""),)
            cagri = dict(IZ_CAGRI.get(iz, {})) if iz else {}
            for fn_, kw_ in (ad.get("cagri") or {}).items():
                cagri[fn_] = {**cagri.get(fn_, {}), **kw_}
            yeni = adim_kur(dosya, gosterilen[j][0], ad["baslik"], ad.get("acik", ""), ad["html"], ad.get("ek"), baglam, cagri)
            # Aciklamalardan kurulan adimlarda ayni ifadeye dusen maddeler tek adimda birlesir.
            if not iz and adimlar and (adimlar[-1]["a"], adimlar[-1]["b"]) == (yeni["a"], yeni["b"]):
                adimlar[-1]["o"] += " " + yeni["o"]
                continue
            adimlar.append(yeni)
        # Iki adim ayni kaynak araligina baglanamaz: bir ifade, bir adim.
        araliklar_ = [(x["a"], x["b"]) for x in adimlar]
        if len(set(araliklar_)) != len(araliklar_):
            raise ValueError(f"{ad_iz} izinde iki adim ayni satir araligina bagli: {araliklar_}")
        kod_satirlari, onceki = [], None
        for n, k in gosterilen:
            if onceki is not None and k != onceki[1]:
                atla = sum(1 for m in range(onceki[0] + 1, n) if m not in gizli and satir[m - 1].strip())
                if atla:
                    kod_satirlari.append([0, f"{atla} satır atlandı", 0])
            onceki = (n, k)
            ham = satir[n - 1]
            bos = len(ham) - len(ham.lstrip(" "))
            gbos = (bos - girinti) if (bos - girinti) <= 20 else 8
            kod_satirlari.append([n, (" " * max(gbos, 0) + RENKLI[dosya][n - 1][bos:]) if ham.strip() else "", 0])
        IZLER[ad_iz] = {"ad": baslik or IZ_BASLIK.get(iz, dosya), "yer": dosya + ":" + ", ".join(f"{ns[0]}-{ns[-1]}" for ns in [[n for n, kk in gosterilen if kk == k_] for k_ in sorted({k for _, k in gosterilen})]), "dosya": dosya, "kod": kod_satirlari, "adimlar": adimlar}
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
    # Etiket her gosterilen araligi ayri baglanti olarak yazar (kesintili parcalarda tek genis aralik yanlis olurdu).
    parcalar_ = []
    for k_ in sorted({k for _, k in gosterilen}):
        ns = [n for n, kk in gosterilen if kk == k_]
        parcalar_.append(bag(dosya, ns[0], ns[-1]))
    etiket = ", ".join(parcalar_)
    parca.son = (gosterilen[0][0], gosterilen[-1][0])
    parca.iz = ad_iz if adim else None
    adim_dugmesi = f'<button class="dugme adim-dugme" data-iz="{ad_iz}">Adım adım çalıştır</button>' if adim else ""
    return (f'<figure class="parca" data-iz="{ad_iz if adim else ""}"><figcaption>{etiket}'
            f'<span class="ipucu">Satırın ya da maddenin üzerine gelin</span><div class="araclar">'
            f'{adim_dugmesi}{gh_dugme(dosya, gosterilen[0][0], gosterilen[-1][0])}'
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


# Sayinin okunusuna gore Turkce ek: (on/arka unlu, unlu ile biter mi, sert sessizle mi biter)
_BIRLER = {"0": ("a", False, False), "1": ("e", False, False), "2": ("e", True, False), "3": ("e", False, True), "4": ("e", False, True),
           "5": ("e", False, True), "6": ("a", True, False), "7": ("e", True, False), "8": ("e", False, False), "9": ("a", False, False)}
_ONLAR = {"1": ("a", False, False), "2": ("e", True, False), "3": ("a", False, False), "4": ("a", False, True), "5": ("e", True, False),
          "6": ("a", False, True), "7": ("e", False, True), "8": ("e", False, False), "9": ("a", False, False)}


def ek(metin, tur):
    """Sayiyla biten metne okunusa gore ek getirir. tur: 'den' (cikma: dan/den/tan/ten), 'e' (yonelme: a/e/ya/ye)."""
    sayi = re.search(r"(\d+)(?:,(\d+))?\D*$", metin)
    if not sayi:
        raise ValueError(f"ek icin sayi bulunamadi: {metin}")
    tam, ond = sayi.group(1), sayi.group(2)
    if ond:
        son = ond[-1]
        ozellik = _BIRLER[son]
    elif tam[-1] != "0" or len(tam) == 1:
        ozellik = _BIRLER[tam[-1]]
    elif len(tam) >= 2 and tam[-2] != "0":
        ozellik = _ONLAR[tam[-2]]
    else:
        ozellik = ("e", False, False)   # yuz, bin gibi buyuk sayilar: on unlu, sessizle biter
    unlu, unluyle_biter, sert = ozellik
    if tur == "den":
        ekim = ("t" if sert else "d") + unlu + "n"
    elif tur == "e":
        ekim = ("y" if unluyle_biter else "") + unlu
    else:
        raise ValueError(tur)
    return f"{metin}'{ekim}"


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
FARK_TABLOSU = csv_oku("sonuclar/karsilastirma/eslestirilmis_test_tablo.csv")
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


def holm_p(model, olcut, referans="K-NN"):
    """FARK_TABLOSU'ndan (eslestirilmis karsilastirma) Holm duzeltmeli p degerini okur."""
    for s in FARK_TABLOSU:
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
        en_kucuk = min(holm_p(m, anahtar) for m in RAKIPLER)
        taban_p = holm_p("Çoğunluk tabanı", anahtar)
        c = (f"<b>{ad}:</b> K-NN {yuzde(knn)}, 4 denetimli model içinde {sira}. sırada. "
             f"Rakiplerle fark gösterilemedi (p {p_metni(en_kucuk)}), ")
        if taban_p < 0.05:
            c += f"tabandan açıkça iyi (p {p_metni(taban_p)})."
        if anahtar == "duyarlilik" and not any(HEDEF[m]["duyarlilik_hedef"] == "True" for m in HEDEF):
            c += " Hiçbir model %80 hedefine ulaşamadı."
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
    p.append(f'<text class="kalin" x="{X(1) + 12:.1f}" y="{Y(k1["dogruluk"]) + 30:.1f}">K=1 (tüm veri): {yuzde(k1["dogruluk"])}</text>')
    p.append(f'<text class="kalin sec-y" x="{X(ks):.1f}" y="{Y(kse["dogruluk"]) + 38:.1f}" text-anchor="middle">K={ks} (tüm veriyle seçilen, iyimser): {yuzde(kse["dogruluk"])}</text>')
    aralik_ = [e["dogruluk"] for e in egri[4:]]
    ad_metrik = {"manhattan": "manhattan", "euclidean": "öklid"}.get(KNN_SEC["metrik"], KNN_SEC["metrik"])
    ad_oy = {"uniform": "eşit oy", "distance": "uzaklığa göre oy"}.get(KNN_SEC["agirlik"], KNN_SEC["agirlik"])
    ozet = (f"Seçilen ayarlarla ({ad_metrik}, {ad_oy}, {KNN_SEC['kodlama']}) K=1'de doğruluk {ek(yuzde(k1['dogruluk']), 'e')} düşer, "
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
         "acik": "Ham veri dosyasını tabloya çevirir. Dosyada başlık satırı olmadığı için sütun adlarını kod verir, '?' işareti eksik değer (NaN) sayılır.",
         "html": f'<p class="iz-ozet">yukle_ham() tablosu: <b>{df.shape[0]} satır x {df.shape[1]} sütun</b>. İlk üç satır (sütun sütun yazıldı):</p><div class="kaydir">{ilk3}</div>'},
        {"ara": 'df["num"] = df["num"].astype(int)', "baslik": "Hedef sütunu tam sayı olur (0 ile 4).",
         "acik": "Hedef sütun (num) okunurken ondalıklı sayı olmuştu, burada 0 ile 4 arası tam sayıya geri çevrilir.",
         "html": '<p class="iz-ozet">num değerlerine göre hasta sayısı:</p>' + _iz_tablo(["num", "hasta"], [[str(int(k)), str(int(v))] for k, v in num_say.items()])},
        {"ara": "df = yukle_ham()", "baslik": "yukle_veri önce ham tabloyu alır.",
         "acik": "Hedefi ikiye çeviren işlev önce ham tabloyu yukarıdaki işlevden alır. Henüz hiçbir doldurma ya da ölçekleme yapılmaz.",
         "html": f'<p class="iz-ozet">df boyutu: <b>{df.shape[0]} x {df.shape[1]}</b>. Eksik hücreler hâlâ NaN, hiçbir doldurma yapılmadı.</p>'},
        {"ara": "X = df[OZELLIKLER]", "baslik": "Yalnızca 13 özellik sütunu alınır.",
         "acik": "Tablodan yalnızca 13 özellik sütunu ayrılır, hedef sütun (num) X'e girmez.",
         "html": f'<p class="iz-ozet">X boyutu: <b>{X.shape[0]} x {X.shape[1]}</b></p><p class="iz-ozet"><code>{", ".join(OZELLIKLER)}</code></p>'
                 f'<p class="iz-ozet">Eksik değerler: {", ".join(f"{c} {n} hücre" for c, n in eksik.items())}</p>'},
        {"ara": 'y = (df["num"] > 0)', "baslik": "Hedef ikiye çevrilir.",
         "acik": "num sıfırdan büyükse 1 (Hastalık var), sıfırsa 0 (Hastalık yok) yazılır. Bütün modeller bu ikili hedefi öğrenir.",
         "html": f'<p class="iz-ozet">İlk 10 hastada <code>num</code>: <b>{n10}</b></p><p class="iz-ozet">İkiye çevrilmiş <code>y</code>: <b>{y10}</b></p>'
                 f'<p class="iz-ozet">Sayım: Hastalık yok <b>{int((y == 0).sum())}</b>, Hastalık var <b>{int((y == 1).sum())}</b></p>'},
        {"ara": "return X, y", "baslik": "Çıktı: X ham ve eksikli, y ikili.",
         "acik": "İşlev iki şey döndürür: ham ve eksikli X, ikili y.",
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
         "acik": "Eksik (NaN) hücreleri doldurur. Sayısal sütunlarda eğitim kısmının medyanı, sıralı sütunda en sık değer kullanılır. Bu değer yalnızca eğitim satırlarından öğrenilir.",
         "ek": {"strateji": '"median" (sayısal), "most_frequent" (ca)'},
         "html": baslik + _iz_tablo(["Sütun", "Hastanın ham değeri", "Eğitimden öğrenilen", "Doldurulmuş değer"], sat_say,
                                    vurgu=[i for i, r in enumerate(sat_say) if "eksik" in r[1]])},
        {"ara": "StandardScaler(", "baslik": "Ölçekleme: ortalama ve std eğitimden gelir.",
         "acik": "Her sütundan eğitim ortalamasını çıkarıp eğitim standart sapmasına böler. Böylece kolesterol gibi büyük birimli sütunlar uzaklıkta baskın olmaz.",
         "ek": {"olcekle": "True"},
         "html": baslik + _iz_tablo(["Sütun", "Eğitim ortalaması", "Eğitim std", "Hastanın ölçekli değeri"], olcek_satir)},
        {"ara": "kodlayici = OneHotEncoder(", "baslik": "One-hot: kategori başına 0 ya da 1 sütunu.",
         "acik": "Kategorik sütundaki her değer için ayrı bir 0 ya da 1 sütunu açar. Kategoriler eğitimden öğrenilir, eğitimde görülmeyen değer hata vermez, sıfırlanır.",
         "ek": {"kodlama": '"onehot"'},
         "html": f'<p class="iz-ozet">Sütun sayısı <b>{len(OZELLIKLER)}</b> iken <b>{len(ad)}</b> oldu. Hastanın kodları (koyu olan 1):</p><div class="oh-kutu">{chip}</div>'},
        {"ara": "kategorik = Pipeline(", "baslik": "Kategorik sütunlarda en sık değerle doldurma.",
         "acik": "Kategorik sütunlarda eksik değer önce en sık değerle doldurulur, sonra kodlanır. Böylece eksik değer ayrı bir kategori sayılmaz.",
         "html": baslik + _iz_tablo(["Sütun", "Hastanın ham değeri", "Eğitimden öğrenilen", "Doldurulmuş değer"], kat_satir, vurgu=[i for i, r in enumerate(kat_satir) if "eksik" in r[1]])},
        {"ara": "return ColumnTransformer(", "baslik": "Çıktı: hastanın tek satırlık sayısal vektörü.",
         "acik": "Üç sütun grubu kendi hattından geçer, çıktılar yan yana birleşir. Hat bir kez eğitimde öğrenilir, test hastasına yalnızca uygulanır.",
         "html": f'<p class="iz-ozet">Hasta artık <b>{len(vek)}</b> sütunluk bir vektör. Test bölümüne yalnızca dönüştürme uygulandı.</p><div class="vk-kutu">{son}</div>'},
    ]

    # 3) Ic ice CV, tek dis katman: gercek ic_ice_capraz_dogrula cagrisi
    from kaynak.degerlendirme import _SKORLAMA_ESLEME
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
    izg_ozet = (f'K: {ozet["n_neighbors"][0]} ile {ozet["n_neighbors"][-1]}, ağırlık: {", ".join(ozet["weights"])}, '
                f'metrik: {", ".join(ozet["metric"])}, kodlama: {", ".join(ozet["on"])}')
    sk_satir = bul("kaynak/degerlendirme.py", "skorlama_sk = _SKORLAMA_ESLEME")
    IZ_CAGRI["ic_ice"] = {"ic_ice_capraz_dogrula": dict(katmanlar=Ham("yalnızca ilk dış katman"), n_is=1, skorlama="dengeli_dogruluk"),
                          "capraz_dogrulama_katmanlari": dict(kat=CV_KAT, tekrar=CV_TEKRAR, tohum=TOHUM)}
    iz["ic_ice"] = [
        {"ara": "for i, (egitim, test) in enumerate", "baslik": "Dış döngü: 1. katman.",
         "acik": "Dış döngü her katman için eğitim ve test satır numaralarını verir. Burada 50 katmandan ilki gösteriliyor, sonraki 49 aynı şekilde işler.",
         "ek": {"katmanlar": (f"{CV_KAT} kat x {CV_TEKRAR} tekrar = {CV_KAT * CV_TEKRAR} katman", "Verilmezse capraz_dogrulama_katmanlari() kullanılır.")},
         "html": f'<div class="izgara iz-say u3"><div><b>{len(egitim)}</b><span>eğitim satırı</span></div><div><b>{len(test)}</b><span>test satırı</span></div><div><b>{len(egitim) + len(test)}</b><span>toplam hasta</span></div></div>'},
        {"ara": "ic = StratifiedKFold", "baslik": "İç bölücü eğitim bölümünü 5 parçaya böler.",
         "acik": "Yalnızca eğitim satırlarını 5 iç parçaya bölecek bir bölücü kurar. Test satırları bu bölmede hiç yer almaz.",
         "html": f'<p class="iz-ozet">{len(egitim)} eğitim satırı {IC_KAT} iç parçaya bölündü: <b>{" + ".join(str(b) for b in ic_boy)}</b> satır. Test satırları bu bölmede yok.</p>'},
        {"ara": "arama = GridSearchCV(", "baslik": "Her kombinasyon her iç katta denenir.",
         "acik": "Izgaradaki her ayar kombinasyonunu iç katlarda dener ve dengeli doğruluğa göre en iyisini seçer. Bu arama K değerini de seçer.",
         "ek": {"parametre_izgarasi": (f"{n_komb} kombinasyon, {izg_ozet}", "02_knn defterinde IZGARA olarak tanımlı (hücre 12)."),
                "skorlama_sk": (deger_metni(_SKORLAMA_ESLEME["dengeli_dogruluk"]), "Dengeli doğruluğun scikit-learn adı.", ("kaynak/degerlendirme.py", sk_satir))},
         "html": f'<div class="izgara iz-say u3"><div><b>{n_komb}</b><span>denenen kombinasyon</span></div><div><b>{IC_KAT}</b><span>iç kat</span></div><div><b>{n_komb * IC_KAT}</b><span>iç model eğitimi</span></div></div>'
                 f'<p class="iz-ozet">{izg_ozet}</p>'},
        {"ara": "arama.fit(", "baslik": "Seçim yalnızca dış eğitim bölümünde yapılır.",
         "acik": "Aramayı yalnızca dış eğitim satırlarında çalıştırır. Dış test satırları bu satırda yoktur, bu yüzden seçilen K test kısmına bakılarak seçilmiş olamaz.",
         "html": _iz_tablo(["En iyi ayar", "Değer"], [[k, str(v)] for k, v in en_iyi.items()] + [["iç skor (dengeli doğruluk)", yuzde(secilen[0]["ic_skor"])]])},
        {"ara": "yt = arama.predict(", "baslik": "Dış test bölümü yalnızca şimdi kullanılır.",
         "acik": "Seçim bittikten sonra, bu katmanın daha önce hiç görülmemiş test hastaları ilk kez tahmin edilir.",
         "html": f'<div class="izgara iz-say u3"><div><b>{yuzde(float(tablo_.loc[0, "dogruluk"]))}</b><span>bu tek dış katmanda doğruluk (50 katmanın ortalaması değil)</span></div><div><b>{dogru} / {len(test)}</b><span>doğru tahmin</span></div><div><b>{yuzde(secilen[0]["ic_skor"])}</b><span>iç skor (karşılaştırma için)</span></div></div>'},
        {"ara": "secilen.append({", "baslik": "Seçilen ayar kaydedilir.",
         "acik": "Bu katmanda seçilen ayarı ve iç skoru listeye ekler. 50 katmanın kaydı sonuclar/knn/secilen_parametreler.csv dosyasındadır, K dağılımı oradan çizilir.",
         "html": _iz_tablo(["Kayıt", "Değer"], [["tekrar, kat", f'{secilen[0]["tekrar"]}, {secilen[0]["kat"]}'], ["seçilen K", str(en_iyi["K"])], ["iç skor", yuzde(secilen[0]["ic_skor"])]])},
    ]

    # 4) K-NN tahmini: ayni dis katmanda, bu katmanin ic dongusunun sectigi ayarla
    pk, pa, pmet, pkod = en_iyi["K"], en_iyi["ağırlık"], en_iyi["metrik"], en_iyi["kodlama"]
    m = knn_hatti(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod).fit(X.iloc[egitim], ye)
    z = m[:-1].transform(h)
    knn = m.named_steps["knn"]
    uz, ix = knn.kneighbors(z)
    etk = ye[ix[0]]
    var = int(etk.sum())
    tahmin = int(m.predict(h)[0])
    gercek = int(y.iloc[hasta])
    komsu = _iz_tablo(["Sıra", "Uzaklık", "Etiket"], [[str(i + 1), tr(float(d), 3), _rozet(e)] for i, (d, e) in enumerate(zip(uz[0], etk))])
    sec_neden = f"Bu katmanın eğitim kısmında iç doğrulama seçti. Paneldeki son model (K={KNN_SEC['k']}) tüm veriyle seçildi, bu değil."
    knn_ek = {"k": (str(pk), sec_neden), "agirlik": (deger_metni(pa), NEDEN["agirlik"]), "metrik": (deger_metni(pmet), NEDEN["metrik"]), "kodlama": (deger_metni(pkod), NEDEN["kodlama"])}
    ham_tablo = _iz_tablo(["Ölçüm", "Hastanın ham değeri", "Ölçekli değer"], [[c, _say(h.iloc[0][c]), tr(float(z[0][i]), 2)] for i, c in enumerate(SAYISAL)])
    IZ_CAGRI["knn"] = {"knn_hatti": dict(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod, sadelestirme=None, olceklemesiz=False)}
    iz["knn"] = [
        {"ara": "on = onisleme_hatti", "baslik": "Hasta ön işlemeden geçer, ölçeklenir.",
         "acik": "Ortak ön işleme hattını kurar. K-NN uzaklığa dayandığı için ölçekleme açıktır, böylece kolesterol gibi büyük birimli bir sütun uzaklığı tek başına belirlemez. Hat eğitim satırlarında öğrenilir, hastaya yalnızca uygulanır.",
         "ek": {"kodlama": (deger_metni(pkod), NEDEN["kodlama"])},
         "html": f'<p class="iz-ozet">Hasta {len(OZELLIKLER)} değerden <b>{z.shape[1]}</b> sütunluk vektöre çevrildi. İlk beş (sürekli) ölçümün ham ve ölçekli hali:</p><div class="kaydir">{ham_tablo}</div>'},
        {"ara": 'adimlar.append(("knn", KNeighborsClassifier(', "baslik": "Uzaklıklar ölçülür, en yakın komşular bulunur.",
         "acik": "K-NN sınıflandırıcısını kurar. Eğitimde öğrenme yoktur: model yalnızca eğitim hastalarını saklar. Tahmin sırasında yeni hastanın her eğitim hastasına uzaklığı ölçülür ve en yakın K hasta seçilir.",
         "ek": knn_ek,
         "html": f'<p class="iz-ozet">Saklanan kayıt: <b>{knn._fit_X.shape[0]} x {knn._fit_X.shape[1]}</b>. K={knn.n_neighbors}, uzaklık {knn.metric}, oy {knn.weights}. En yakın {knn.n_neighbors} komşu:</p><div class="kaydir">{komsu}</div>'},
        {"ara": "return Pipeline", "baslik": "Komşular oy verir, çoğunluk karar olur.",
         "acik": f"Ön işleme ve K-NN tek bir hat olur. Tahmin sırasında hasta önce hattan geçer, sonra bulunan {pk} komşunun etiketleri sayılır. Ağırlık \"{pa}\" olduğu için " + ("her komşunun oyu eşittir." if pa == "uniform" else "yakın komşunun oyu daha ağırdır.") + " Oyların çoğunluğu karardır. Komşuları bulma ve oy sayma işi scikit-learn'ün predict işlevinde yapılır, bu satır yalnızca hattı kurar.",
         "ek": {"k": (str(pk), sec_neden)},
         "html": f'<div class="izgara iz-say u3"><div><b>{var}</b><span>Hastalık var oyu</span></div><div><b>{len(etk) - var}</b><span>Hastalık yok oyu</span></div><div><b>{len(etk)}</b><span>toplam komşu</span></div></div>'
                 f'<p class="iz-ozet">Tahmin: {_rozet(tahmin)} ({var if tahmin else len(etk) - var} / {len(etk)} oy)</p><p class="iz-ozet">Gerçek etiket: {_rozet(gercek)} ({"doğru" if tahmin == gercek else "yanlış"} tahmin)</p>'},
    ]
    # Ana ekran icin tek hasta ornegi: hasta ve en yakin 5 komsunun ham degerleri (gercek kayitlar)
    gor_sut = ["age", "sex", "cp", "chol", "thalach"]

    def kayit(satir):
        return {c: (None if satir[c] != satir[c] else float(satir[c])) for c in gor_sut}
    iz["_knn_gorsel"] = {"hasta_no": hasta + 1, "metrik": pmet, "agirlik": pa, "hasta": kayit(h.iloc[0]), "gercek": gercek, "tahmin": tahmin, "k": pk, "var": var,
                         "komsu": [{"uzaklik": float(uz[0][i]), "etiket": int(etk[i]), **kayit(Xe.iloc[int(ix[0][i])])} for i in range(min(5, len(etk)))],
                         "eksik": [c for c in OZELLIKLER if h.iloc[0][c] != h.iloc[0][c]]}

    # 5) K-Means: ayni egitim bolumu, ayni hasta
    from sklearn.metrics import silhouette_score
    from kaynak.kmeans import _kmeans, kume_tahmin_siniflandirici, SECILEN_PARAMETRELER as KM_SEC
    km = kmeans_hatti(k=2).fit(X.iloc[egitim])
    zk = km["on"].transform(h)
    kk = km["kmeans"]
    etiket_k = kk.labels_
    oran = [float(ye[etiket_k == c].mean()) for c in (0, 1)]
    n_k = [int((etiket_k == c).sum()) for c in (0, 1)]
    ad_k = {c: ("Küme 1" if oran[c] == max(oran) else "Küme 2") for c in (0, 1)}
    uzak = kk.transform(zk)[0]
    atanan = int(km.predict(h)[0])
    kt = kume_tahmin_siniflandirici(k=None).fit(Xe, ye)
    kume = kt.named_steps["kume"]
    Ze = kt.named_steps["on"].transform(Xe)
    sil_k = {k_: float(silhouette_score(Ze, _kmeans(k_, kume.n_init, TOHUM).fit(Ze).labels_)) for k_ in kume.k_araligi}
    k_sec = int(kume.k_secilen_)
    # Kumeler hastalik oranina gore adlandirilir: Kume 1 en yuksek oranli olandir (sayfanin geri kalaniyla ayni).
    ad_c = {int(c): f"Küme {r + 1}" for r, c in enumerate(np.argsort(-kume.kume_orani_, kind="stable"))}
    kume_hasta = int(kt.predict(h)[0])
    kume_no = int(kume.kmeans_.predict(np.asarray(kt.named_steps["on"].transform(h), float))[0])
    kp = kmeans_hatti(k=2).named_steps["kmeans"].get_params()
    IZ_CAGRI["kmeans"] = {"kmeans_hatti": dict(k=2, sadelestirme=None, n_init=20, ozellikler="surekli"),
                          "_kmeans": dict(k=2, n_init=20, random_state=TOHUM),
                          "_on_adimlar": dict(sadelestirme=None, ozellikler="surekli"),
                          "_on_hat": dict(ozellikler="surekli")}
    iz["kmeans"] = [
        {"ara": "return KMeans(", "baslik": "K-Means nesnesi kurulur.",
         "acik": "Verilen küme sayısı, başlangıç sayısı ve tohumla bir K-Means nesnesi kurar. Diğer ayarlar (başlangıç yöntemi, en çok yineleme) açık yazılıdır.",
         "ek": {"n_init": ("20", NEDEN["n_init"]), "random_state": ("42 (TOHUM)", NEDEN["TOHUM"])},
         "html": _iz_tablo(["Ayar", "Değer"], [[a_, str(kp[a_])] for a_ in ("n_clusters", "init", "n_init", "max_iter", "tol", "algorithm", "random_state")])},
        {"ara": "adimlar = _on_adimlar(", "baslik": "Yalnızca 5 sürekli sütun, ölçeklenmiş.",
         "acik": "Ön işleme adımlarını kurar. K-Means ortalama ve uzaklıkla çalıştığı için yalnızca 5 sürekli sütun alınır, ikili ve kategorik sütunlar girmez.",
         "html": _iz_tablo(SAYISAL, [[tr(float(v), 2) for v in zk[0]]]) + '<p class="iz-ozet">Hastanın 5 sürekli değeri, eğitimden öğrenilen ölçekle ölçeklenmiş. İkili ve kategorik sütunlar K-Means\'e girmez.</p>'},
        {"ara": 'adimlar.append(("kmeans"', "baslik": "Hasta en yakın merkeze atanır.",
         "acik": "Son adım olarak K-Means eklenir. fit yalnızca X alır, hastalık etiketi kümelemeye hiç girmez. Yeni hasta en yakın merkezin kümesine atanır. Merkeze atama işi scikit-learn'ün predict işlevinde yapılır, bu satır yalnızca K-Means'i hatta ekler.",
         "html": _iz_tablo(["Küme", "Merkez uzaklığı", "Eğitim hasta sayısı"], [[ad_k[c], tr(float(uzak[c]), 3), str(n_k[c])] for c in (0, 1)], vurgu=[atanan])
                 + f'<p class="iz-ozet">Atanan: <b>{ad_k[atanan]}</b> (daha yakın merkez)</p>'},
        {"ara": "s = silhouette_score(X, self._kumele(X, k).labels_)", "baslik": "K, eğitim bölümünde silhouette ile seçilir.",
         "acik": "Denenen her K için kümeleme kurar ve silhouette ölçer, en yükseği seçilir. Etiket kullanılmaz, test satırları görülmez.",
         "ek": {"k_araligi": ("range(2, 11), yani K 2 ile 10", NEDEN["k_araligi"], ("kaynak/kmeans.py", bul("kaynak/kmeans.py", "k_araligi=range(2, 11)")))},
         "html": _iz_tablo(["K", "Silhouette"], [[str(k_), tr(v, 4)] for k_, v in sil_k.items()], vurgu=[list(sil_k).index(k_sec)])
                 + f'<p class="iz-ozet">Bu eğitim bölümünde seçilen K = <b>{k_sec}</b>. Aynı seçim 50 dış katmanda yapıldı, dağılım Bölüm 5\'te.</p>'},
        {"ara": "oran[j] = y[uye].mean()", "baslik": "Kümenin hastalık oranı, kümeleme bittikten sonra ölçülür.",
         "acik": "Kümeleme bittikten sonra her kümedeki eğitim hastalarının etiketlerinin ortalamasını alır. Etiket 0 ya da 1 olduğu için ortalama hastalık oranıdır.",
         "html": _iz_tablo(["Küme", "Eğitim hasta sayısı", "Eğitimde hastalık oranı"], [[ad_c[c], str(int(kume.kume_n_[c])), yuzde(float(kume.kume_orani_[c]))] for c in range(k_sec)], vurgu=[kume_no])
                 + '<p class="iz-ozet">K-Means etiketi hiç görmedi, etiketler yalnızca bu oranı hesaplamak için kullanıldı.</p>'},
        {"ara": "self.kume_etiketi_ = np.where(", "baslik": "Kümeye etiket verilir.",
         "acik": "Oranı 0,5'ten büyük kümeye Hastalık var, küçük kümeye Hastalık yok etiketi verir. Tam 0,5 ise eğitimin çoğunluk sınıfı kullanılır.",
         "html": _iz_tablo(["Küme", "Eğitimde hastalık oranı", "Verilen etiket"], [[ad_c[c], yuzde(float(kume.kume_orani_[c])), _rozet(int(kume.kume_etiketi_[c]))] for c in range(k_sec)], vurgu=[kume_no])},
        {"ara": "return self.kume_etiketi_[", "baslik": "Hastanın tahmini, kümesinin etiketidir.",
         "acik": "Yeni hasta en yakın merkezli kümeye atanır ve o kümenin etiketini tahmin olarak alır.",
         "html": f'<p class="iz-ozet">Hasta <b>{ad_c[kume_no]}</b> içine düştü, tahmin {_rozet(kume_hasta)}.</p><p class="iz-ozet">Gerçek etiket: {_rozet(gercek)} ({"doğru" if kume_hasta == gercek else "yanlış"} tahmin)</p>'},
    ]

    # 6) Ayni hasta, ayni ilk dis katman: 6 modelin tahmini (gercek kurucu: en_iyi_model, SECILEN_PARAMETRELER ile)
    adlar6 = [("Çoğunluk tabanı", "taban"), ("Lojistik regresyon", "lr"), ("K-NN", "knn"), ("K-Means", "kmeans"), ("Random Forest", "rf"), ("SVM", "svm")]
    modeller = {k: en_iyi_model(k).fit(Xe, ye) for _, k in adlar6}
    tahmin6 = {k: int(modeller[k].predict(h)[0]) for _, k in adlar6}
    # K-NN ve K-Means bu katmanin egitim kisminda secilen ayarla, diger modeller kaynak/modeller.py ayarlariyla tahmin eder.
    tahmin6["knn"], tahmin6["kmeans"] = tahmin, kume_hasta

    def ozet_tablo():
        satir = [[ad, _rozet(tahmin6[k]), "doğru" if tahmin6[k] == gercek else "yanlış"] for ad, k in adlar6]
        return ('<p class="iz-ozet iz-ayrac"><b>Aynı hasta için 6 modelin tahmini</b> (gerçek etiket: ' + _rozet(gercek) + ')</p>'
                + _iz_tablo(["Model", "Tahmin", "Sonuç"], satir)
                + '<p class="iz-ozet">K-NN ve K-Means bu katmanın eğitim kısmında seçilen ayarla, diğerleri kaynak/modeller.py ayarlarıyla tahmin etti.</p>')
    ozet6 = ozet_tablo()

    # Her modelin izi iki adimdir: (1) hat kurucudaki Pipeline ifadesi (on isleme + model, ogrenilen ve karar), (2) en_iyi_model icinde ayarlarin SECILEN_PARAMETRELER'den gelisi.
    def model_ek(ad):
        """Modelin SECILEN_PARAMETRELER girdilerini deger kutusu icin (deger, neden, tanim yeri) olarak verir."""
        satir = bul("kaynak/modeller.py", f'"{ad}": ' + "{")
        return {a_: (deger_metni(v_), NEDEN.get(a_, ""), ("kaynak/modeller.py", satir)) for a_, v_ in MOD_SEC[ad].items()}

    def ayar_adimi(ad, ad_tr):
        satir = bul("kaynak/modeller.py", f'"{ad}": ' + "{")
        return {"ara": "return _HATLAR[ad]", "baslik": "Ayarlar SECILEN_PARAMETRELER'den gelir.",
                "acik": f"Model adına karşılık gelen hat kurucu çağrılır ve {ad_tr} ayarları sözlükten olduğu gibi verilir. Bu ayarlar tüm veride tekrarlı çapraz doğrulamayla seçildi, başarı kestirimi değildir. Karşılaştırmada ayar her katmanda yalnızca eğitim kısmında seçilir.",
                "ek": {"ad": (f'"{ad}"', "Model adı."), "_HATLAR": ('{"taban": taban_hatti, "lr": lr_hatti, "svm": svm_hatti, "rf": rf_hatti}', "Model adından hat kurucu işleve giden eşleme."),
                       "SECILEN_PARAMETRELER": (deger_metni(MOD_SEC[ad]), "Paneldeki son modelin ayarları, tüm veride seçildi. Başarı kestirimi değildir.", ("kaynak/modeller.py", satir))},
                "html": _iz_tablo(["Ayar", "Değer"], [[a_, deger_metni(v_)] for a_, v_ in MOD_SEC[ad].items()])
                        + f'<p class="iz-ozet">Bu izde model, ilk dış katmanın {len(egitim)} eğitim satırında bu ayarlarla eğitildi.</p>'}

    # taban
    tb = modeller["taban"]
    sayi_e = np.bincount(ye, minlength=2)
    tah_t = tb.predict(X.iloc[test])
    tek, say_t = np.unique(tah_t, return_counts=True)
    dogru_t = float((tah_t == y.iloc[test].values).mean())
    for ad_m in ("taban", "lr", "svm", "rf"):
        IZ_CAGRI[ad_m] = {f"{ad_m}_hatti": dict(MOD_SEC[ad_m])}
    iz["taban"] = [
        {"ara": "return Pipeline", "baslik": "Hat: ön işleme, sonra çoğunluk sınıfı.",
         "acik": "Ön işleme ve DummyClassifier tek hat olur. Eğitimde yalnızca sınıf sayıları sayılır, hiçbir özellik kullanılmaz. Her hastaya eğitimin çoğunluk sınıfı söylenir.",
         "ek": model_ek("taban"),
         "html": f'<p class="iz-ozet">Hasta {tb["on"].transform(h).shape[1]} sütunluk vektöre çevrilir, ama model bu vektörü kullanmaz.</p>'
                 + _iz_tablo(["Eğitim sınıfı", "Hasta sayısı"], [["Hastalık yok", str(int(sayi_e[0]))], ["Hastalık var", str(int(sayi_e[1]))]], vurgu=[int(np.argmax(sayi_e))])
                 + f'<p class="iz-ozet">Çoğunluk sınıfı: {_rozet(int(np.argmax(sayi_e)))} Test bölümündeki {len(test)} hastanın hepsine verilen tahmin: ' + ", ".join(f'{_rozet(int(t))} ({int(n)} hasta)' for t, n in zip(tek, say_t))
                 + f'. Doğru oranı <b>{yuzde(dogru_t)}</b>, yani bu katmandaki çoğunluk oranı.</p>' + ozet6},
        ayar_adimi("taban", "taban modelin (tek ayarı kodlama)"),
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
        {"ara": "return Pipeline", "baslik": "Hat: ön işleme, sonra katsayılar ve katkıların toplamı.",
         "acik": "Ön işleme ve LogisticRegression tek hat olur. Eğitimde her sütuna bir katsayı öğrenilir. Karar, katsayı ile hastanın ölçekli değerinin çarpımlarının toplamıdır, sigmoid bunu olasılığa çevirir.",
         "ek": model_ek("lr"),
         "html": f'<p class="iz-ozet">Hasta <b>{len(zl)}</b> sütunluk ölçekli vektöre çevrildi. <b>{len(katsayi)}</b> katsayı ve 1 sabit terim yalnızca {len(egitim)} eğitim satırından öğrenildi.</p>'
                 f'<p class="iz-ozet">En büyük 5 katkı (katsayı x ölçekli değer):</p>{katki_tablo}'
                 f'<p class="iz-ozet">Tüm katkıların toplamı ve sabit terim: karar değeri <b>{tr(karar_l, 3)}</b>. Olasılık (sigmoid) <b>{yuzde(olas_l)}</b>, tahmin {_rozet(tahmin6["lr"])}</p>' + ozet6},
        ayar_adimi("lr", "lojistik regresyonun"),
    ]

    # SVM
    sv = modeller["svm"]
    zs = sv["on"].transform(h)
    karar_s = float(sv["model"].decision_function(zs)[0])
    if (karar_s > 0) != bool(tahmin6["svm"]):
        raise RuntimeError("svm karar isareti tahminle tutmuyor")
    nsv = sv["model"].n_support_
    iz["svm"] = [
        {"ara": "return Pipeline", "baslik": "Hat: ön işleme, destek hastalar, sınırın hangi yanı.",
         "acik": "Ön işleme ve SVC tek hat olur. Eğitimde sınırı belirleyen destek hastalar seçilir. Hastanın karar değerinin işareti sınıfı verir: pozitif Hastalık var tarafı, negatif Hastalık yok tarafı.",
         "ek": model_ek("svm"),
         "html": f'<p class="iz-ozet">Hasta <b>{np.asarray(zs).shape[1]}</b> sütunluk ölçekli vektöre çevrildi. SVM uzaklığa dayandığı için ölçek önemlidir.</p>'
                 + _iz_tablo(["Destek hasta", "Sayı"], [["Hastalık yok sınıfından", str(int(nsv[0]))], ["Hastalık var sınıfından", str(int(nsv[1]))], ["Eğitim satırı toplamı", str(len(egitim))]])
                 + f'<div class="izgara iz-say u3"><div><b>{tr(karar_s, 3)}</b><span>karar değeri</span></div><div><b>{"pozitif" if karar_s > 0 else "negatif"}</b><span>işaret</span></div><div><b>{_rozet(tahmin6["svm"])}</b><span>tahmin</span></div></div>'
                 '<p class="iz-ozet">Sıfıra yakın değer, hastanın sınıra yakın olduğunu ve tahminin belirsiz olduğunu gösterir.</p>' + ozet6},
        ayar_adimi("svm", "SVM'nin"),
    ]

    # Random Forest
    rf = modeller["rf"]
    zr = np.asarray(rf["on"].transform(h)).astype(np.float32)
    agaclar = rf["model"].estimators_
    oylar = np.array([int(a.predict(zr)[0]) for a in agaclar])
    olas_r = float(rf.predict_proba(h)[0, 1])
    iz["rf"] = [
        {"ara": "return Pipeline", "baslik": "Hat: ön işleme, çok sayıda ağaç, oy sayımı.",
         "acik": "Ön işleme ve RandomForestClassifier tek hat olur. Eğitimde çok sayıda karar ağacı, her biri eğitim satırlarından yerine koymalı çekilen farklı bir örnekle kurulur. Tahminde her ağaç oy verir, çoğunluk karardır.",
         "ek": model_ek("rf"),
         "html": f'<p class="iz-ozet">Hasta <b>{zr.shape[1]}</b> sütunluk vektöre çevrildi. Ağaçlar için ölçek şart değildir, hat yine de aynıdır.</p>'
                 f'<p class="iz-ozet"><b>{len(agaclar)}</b> ağaç kuruldu. En büyük derinlik sınırı {MOD_SEC["rf"]["max_depth"]}, yaprakta en az {MOD_SEC["rf"]["min_samples_leaf"]} örnek.</p>'
                 f'<div class="izgara iz-say u3"><div><b>{int(oylar.sum())}</b><span>ağaç Hastalık var dedi</span></div><div><b>{len(oylar) - int(oylar.sum())}</b><span>ağaç Hastalık yok dedi</span></div><div><b>{yuzde(olas_r)}</b><span>olasılık (ağaç olasılıklarının ortalaması)</span></div></div>'
                 f'<p class="iz-ozet">Tahmin: {_rozet(tahmin6["rf"])}</p>' + ozet6},
        ayar_adimi("rf", "Random Forest'ın"),
    ]

    # Sadelestirme: ayni egitim bolumu, K-NN hattinin icinde ozellik secimi ve PCA
    from kaynak.veri import ozellik_adlari as _oz_ad
    k_sec_n = 8
    ms = knn_hatti(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod, sadelestirme=("secim", k_sec_n)).fit(X.iloc[egitim], ye)
    secici = ms.named_steps["sec"]
    sut_adlari = _oz_ad(ms.named_steps["on"])
    f_skor = np.nan_to_num(secici.scores_)
    sira_f = np.argsort(-f_skor)
    tutulan = [sut_adlari[i] for i in range(len(sut_adlari)) if secici.get_support()[i]]
    f_tablo = _iz_tablo(["Sıra", "Sütun", "F skoru", "Durum"], [[str(r + 1), f"<code>{sut_adlari[i]}</code>", tr(float(f_skor[i]), 1), "tutuldu" if secici.get_support()[i] else "atıldı"] for r, i in enumerate(sira_f[:12])],
                        vurgu=[r for r, i in enumerate(sira_f[:12]) if secici.get_support()[i]])
    mp = knn_hatti(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod, sadelestirme=("pca", 5)).fit(X.iloc[egitim], ye)
    vr = mp.named_steps["pca"].explained_variance_ratio_
    pca_tablo = _iz_tablo(["Bileşen", "Açıkladığı değişim"], [[str(i + 1), yuzde(float(v_))] for i, v_ in enumerate(vr)])
    IZ_CAGRI["sade"] = {"knn_hatti": dict(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod, sadelestirme=("secim", k_sec_n), olceklemesiz=False)}
    iz["sade"] = [
        {"ara": "tur = sadelestirme[0]", "baslik": "Sadeleştirme türü seçilir.",
         "acik": "Sadeleştirme isteğe bağlıdır. Parametre bir ikili (tür, sayı) olarak gelir, ilk öğe türü verir: özellik seçimi (\"secim\") ya da PCA (\"pca\").",
         "ek": {"sadelestirme": (f'("secim", {k_sec_n})', "Bu izde özellik seçimi, 8 sütun. Ana yapılandırmada sadeleştirme yoktur (None).")},
         "html": f'<p class="iz-ozet">sadelestirme = <code>("secim", {k_sec_n})</code>, yani tür: <b>secim</b>, tutulacak sütun sayısı: <b>{k_sec_n}</b>.</p>'},
        {"ara": "skor = sadelestirme[2]", "baslik": "Seçim skoru belirlenir.",
         "acik": "Üçüncü öğe verilmediği için varsayılan skor kullanılır: f_classif. Bu skor, bir sütunun iki sınıfı ne kadar ayırdığını ölçer (sınıflar arası fark bölü sınıf içi değişim).",
         "html": '<p class="iz-ozet">Üçüncü öğe verilmedi, skor: <b>f_classif</b>.</p>'},
        {"ara": 'adimlar.append(("sec", SelectKBest(', "baslik": "Skoru en yüksek sütunlar tutulur.",
         "acik": "SelectKBest, ön işlemeden çıkan 25 sütunun her birine skor verir ve en yüksek k tanesini tutar. Skorlar yalnızca eğitim bölümünden hesaplanır, bu yüzden test bölümüne bilgi sızmaz.",
         "ek": {"islev": ("f_classif", "Skor işlevi: sınıflar arası farkın sınıf içi değişime oranı.")},
         "html": f'<p class="iz-ozet">{len(sut_adlari)} sütundan en yüksek skorlu <b>{k_sec_n}</b> sütun tutuldu. İlk 12 sütun:</p><div class="kaydir">{f_tablo}</div><p class="iz-ozet">Tutulan sütunlar: <code>{", ".join(tutulan)}</code></p>'},
        {"ara": 'adimlar.append(("pca", PCA(', "baslik": "PCA yolu: sütunlar az sayıda bileşene indirilir.",
         "acik": "Başka bir çalıştırmada tür \"pca\" olsaydı bu satır çalışırdı: sütunlar birbirinden bağımsız bileşenlere çevrilir ve ilk n_bilesen kadarı tutulur. Bileşenler yalnızca eğitim bölümünde öğrenilir.",
         "cagri": {"knn_hatti": dict(sadelestirme=("pca", 5))},
         "ek": {"sadelestirme": ('("pca", 5)', "Bu adımda 5 bileşen.")},
         "html": f'<p class="iz-ozet">Aynı eğitim bölümünde 5 bileşen:</p>{pca_tablo}<p class="iz-ozet">Toplam açıklanan değişim <b>{yuzde(float(vr.sum()))}</b>. Sonuçlarda bu sadeleştirmelerin doğruluğu artırmadığı gösterilir.</p>'},
    ]

    # Esik: ayni egitim bolumu, gercek katman_isle cagrisi (K-NN hatti, bu katmanin ayarlariyla)
    from kaynak.degerlendirme import katman_isle
    esik_sonuc = katman_isle(knn_hatti(k=pk, agirlik=pa, metrik=pmet, kodlama=pkod), X, y.values, egitim, test, kurallar=["k1", "k2"])
    oof = esik_sonuc["oof_skor"]
    yt_gercek = esik_sonuc["y_gercek"]

    def duy_(tahmin_):
        return float(((tahmin_ == 1) & (yt_gercek == 1)).sum() / (yt_gercek == 1).sum())
    esik_k1, esik_k2 = esik_sonuc["esikler"]["k1"], esik_sonuc["esikler"]["k2"]
    IZ_CAGRI["esik"] = {"katman_isle": dict(kurallar=["k1", "k2"])}
    iz["esik"] = [
        {"ara": "ic = StratifiedKFold", "baslik": "Eğitim bölümü 5 iç parçaya bölünür.",
         "acik": "Eşik yalnızca eğitim bölümünden seçileceği için önce eğitim satırları iç parçalara ayrılır. Test satırları bu bölmede yoktur.",
         "ek": {"IC_KAT": (str(IC_KAT), "Eşik bu iç parçaların skorlarından seçilir.")},
         "html": f'<p class="iz-ozet">{len(egitim)} eğitim satırı {IC_KAT} iç parçaya bölündü: <b>{" + ".join(str(b_) for b_ in ic_boy)}</b> satır. Test satırları ({len(test)}) bu bölmede yok.</p>'},
        {"ara": "m = clone(model).fit(Xe.iloc[a]", "baslik": "Her iç turda model iç eğitim kısmında eğitilir.",
         "acik": "Her iç turda model, o turun iç eğitim parçalarında yeniden eğitilir. Dışarıda bırakılan iç parçayı hiç görmez.",
         "html": f'<p class="iz-ozet">{IC_KAT} iç turun her biri için ayrı bir model eğitildi. Her model eğitim satırlarının yaklaşık beşte dördünü gördü.</p>'},
        {"ara": "oof[b] = _skor_al(m, Xe.iloc[b])", "baslik": "Her eğitim hastasının skoru, onu görmemiş bir modelden gelir.",
         "acik": "Dışarıda kalan iç parçanın hastaları modele skorlatılır ve oof dizisine yazılır (out-of-fold: parça dışı). Böylece eşik, modelin görmediği hastaların skorlarına dayanır, ezberlenmiş skora değil.",
         "html": f'<p class="iz-ozet">{len(oof)} eğitim hastasının skoru hesaplandı (Hastalık var olasılığı). Farklı skor değeri sayısı: <b>{esik_sonuc["ic_farkli_skor_sayisi"]}</b> (K-NN skorları 1/K katlarıdır). İlk 6 hasta: <code>{" ".join(tr(float(v_), 2) for v_ in oof[:6])}</code></p>'},
        {"ara": "esikler = {k: esik_sec(oof, ye, k) for k in kurallar}", "baslik": "Eşik yalnızca iç skorlardan ve eğitim etiketlerinden seçilir.",
         "acik": "Her kural için esik_sec çağrılır. K1: hedef duyarlılığı (%80) sağlayan en yüksek eşik. K2: duyarlılık ile özgüllüğün toplamını en çok yapan eşik (Youden). Test etiketleri bu satırda yoktur.",
         "ek": {"kurallar": ('["k1", "k2"]', "Bu izde iki kural gösterilir (kodda beş kural vardır)."), "HEDEF_DUYARLILIK": (yuzde(0.8, 0), "Duyarlılık hedefi %80.")},
         "html": _iz_tablo(["Kural", "Seçilen eşik", "Eğitimde (iç skorla) duyarlılık", "Eğitimde özgüllük"], [[k_, tr(float(esik_sonuc["esikler"][k_]), 3), yuzde(float(esik_sonuc["ic_oof_duyarlilik"][k_])), yuzde(float(esik_sonuc["ic_oof_ozgulluk"][k_]))] for k_ in ("k1", "k2")])
                 + '<p class="iz-ozet">Varsayılan eşik 0,5 idi. Buradaki duyarlılık ve özgüllük, eğitim hastalarının iç skorlarından hesaplandı, test sonucu değildir.</p>'},
        {"ara": "son = clone(model).fit(Xe, ye)", "baslik": "Son model eğitim bölümünün tamamında eğitilir.",
         "acik": "Eşik seçildikten sonra model dış eğitim bölümünün tamamıyla bir kez daha eğitilir. Dış test bölümü hâlâ görülmedi.",
         "html": f'<p class="iz-ozet">Son model {len(egitim)} eğitim satırıyla eğitildi.</p>'},
        {"ara": "skor = _skor_al(son, Xt)", "baslik": "Dış test bölümü ilk kez burada skorlanır.",
         "acik": "Test hastaları ilk kez modele verilir ve skorları hesaplanır. Seçilen eşikler bu skorlara bakılarak seçilmedi.",
         "html": f'<p class="iz-ozet">{len(test)} test hastasının skoru hesaplandı. İlk 6: <code>{" ".join(tr(float(v_), 2) for v_ in esik_sonuc["skor"][:6])}</code></p>'},
        {"ara": '"tahminler": {k: (skor >= e)', "baslik": "Seçilen eşik test skorlarına uygulanır.",
         "acik": "Her test hastası için skor eşikten büyük ya da eşitse tahmin Hastalık var olur. Eşik eğitimde seçildi, burada yalnızca uygulanır.",
         "html": _iz_tablo(["Eşik", "Değer", "Test duyarlılığı (bu katman)"], [["Varsayılan", "0,500", yuzde(duy_(esik_sonuc["tahmin_varsayilan"]))], ["K1 (eğitimde seçildi)", tr(float(esik_k1), 3), yuzde(duy_(esik_sonuc["tahminler"]["k1"]))], ["K2 (eğitimde seçildi)", tr(float(esik_k2), 3), yuzde(duy_(esik_sonuc["tahminler"]["k2"]))]])
                 + '<p class="iz-ozet">Tek katmanın sonucu şansa bağlı oynayabilir. 50 katmanın ortalaması Yedek 1 grafiğindedir.</p>'},
    ]
    iz["knn"][-1]["html"] += ozet6
    iz["kmeans"][-1]["html"] += ozet6
    iz["_meta"] = {"hasta": hasta + 1, "tahmin6": tahmin6, "gercek": gercek, "knn": (pk, var), "tahmin": tahmin}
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
# --------------------------------------------------------------------------
# Yeni duzen: bir bolum = bir ekran. Ortak bilesenler (pencereler, dugmeler, konusma notu)
# --------------------------------------------------------------------------
def pen_dugme(kimlik, etiket, sinif="dugme"):
    """Ortada pencere acan dugme. Icerik ayni sayfada gizli bir kutudur (pen_kutu), acilinca pencereye tasinir."""
    return f'<button class="{sinif}" data-pen="{kimlik}">{etiket}</button>'


def pen_kutu(kimlik, baslik, icerik, genis=False):
    return f'<div class="pen-ic{" genis" if genis else ""}" id="{kimlik}" data-baslik="{guvenli(baslik, True)}" hidden>{icerik}</div>'


def iz_dugme(ad, etiket="Adım adım çalıştır"):
    return f'<button class="dugme" data-iz="{ad}">{etiket}</button>'


def kod_pencere(kimlik, ogeler, baslik="Kod"):
    """ogeler: (bu kod neyi kanitliyor cumlesi, parca figuru) listesi."""
    govde = "".join(f'<p class="kod-kanit">{k}</p>{f}' for k, f in ogeler)
    return pen_kutu(kimlik, baslik, govde, genis=True)


def ana_bolum(kimlik, no, etiket, iddia, gorsel, maddeler=(), dugmeler="", konusma="", ekler="", sinif="", grup=None):
    """Sabit kalip: etiket, tek cumle, tek gorsel, en fazla 3 madde, altta dugmeler. Pencere icerikleri (ekler) gizli kalir."""
    mad = "".join(f"<li>{m}</li>" for m in maddeler)
    mad = f'<ul class="maddeler">{mad}</ul>' if mad else ""
    dugme = f'<div class="dugmeler">{dugmeler}</div>' if dugmeler else ""
    notu = f'<div class="konusma-veri" hidden>{konusma}</div>' if konusma else ""
    ga = f' data-grup="{grup}"' if grup else ""
    return (f'<section class="bolum ana {sinif}" id="{kimlik}" data-ad="{etiket}"{ga}><div class="kapsayici">'
            f'<div class="etiket"><i>{no}</i>{etiket}</div><h2 class="iddia">{iddia}</h2>'
            f'<div class="gorsel">{gorsel}</div>{mad}{dugme}{ekler}{notu}</div></section>')


def konusma_notu(cumleler, sorular):
    """Konusma notu: 3-4 kisa cumle + olasi sorular. Varsayilan gizli, N tusuyla acilir."""
    c = "".join(f"<p>{x}</p>" for x in cumleler)
    q = "".join(f'<div class="soru"><b>Soru:</b> {s}<br><b>Cevap:</b> {a}</div>' for s, a in sorular)
    return f'<h4>Ne diyeceğim</h4>{c}<h4>Olası sorular</h4>{q}'


# --------------------------------------------------------------------------
# Defter penceresi: defterler/*.ipynb hucreleri (kod + cikti) ve sonuclar/ tablolari, derleme aninda gomulur
# --------------------------------------------------------------------------
_DEFTER = {}


def defter_oku(ad):
    if ad not in _DEFTER:
        _DEFTER[ad] = json.loads((KOK / "defterler" / f"{ad}.ipynb").read_text(encoding="utf-8"))
    return _DEFTER[ad]


DEFTER_YAZI = {"\u00b1": "+/-", "\u2192": "->", "\u2190": "<-", "\u2014": "-", "\u2013": "-", "\u2026": "...", "\u00b7": ".", "\u2022": "-"}


def defter_yazisi(m):
    """Defter metninde sitede yasak olan isaretleri duz karsiliklariyla yazar (gerisi oldugu gibi kalir)."""
    for a, b in DEFTER_YAZI.items():
        m = m.replace(a, b)
    return m


def defter_hucre(ad, idx):
    """Defter hucresi: baslik (defter adi, hucre no, GitHub baglantisi), renkli kod, ciktilar (metin, tablo, goruntu)."""
    h = defter_oku(ad)["cells"][idx]
    kaynak = defter_yazisi("".join(h["source"]))
    renkli = renklendir(kaynak)
    kod = "".join(f'<div class="vs"><span class="no">{i + 1}</span><code style="padding-left:4ch;text-indent:-4ch">{x}</code></div>' for i, x in enumerate(renkli))
    cikti = ""
    for o in h.get("outputs", []):
        if o["output_type"] == "stream":
            cikti += f'<pre class="cikti">{guvenli(defter_yazisi("".join(o["text"])))}</pre>'
        elif "data" in o:
            if "image/png" in o["data"]:
                cikti += f'<img class="cikti-img" alt="Defter çıktısı: şekil" src="data:image/png;base64,{o["data"]["image/png"].strip()}">'
            elif "text/plain" in o["data"]:
                cikti += f'<pre class="cikti">{guvenli(defter_yazisi("".join(o["data"]["text/plain"])))}</pre>'
    if "/home/" in kaynak + cikti:
        raise ValueError(f"{ad} hucre {idx}: mutlak yol var")
    url = GITHUB_TABAN + f"defterler/{ad}.ipynb"
    return (f'<div class="hucre"><div class="hucre-ust"><b>{ad}.ipynb, hücre {idx}</b><small>Çalıştırma [{h.get("execution_count")}]</small>'
            f'<a class="dugme" href="{url}" target="_blank" rel="noopener">GitHub\'da aç</a></div>'
            f'<div class="hucre-kod">{kod}</div><div class="hucre-cikti">{cikti}</div></div>')


def defter_satirlari(ad, idx, a, b):
    """Defter hucresinin yalnizca a..b satirlari (hucre icindeki gercek numaralarla), tek parca kod olarak."""
    h = defter_oku(ad)["cells"][idx]
    kaynak = defter_yazisi("".join(h["source"]))
    renkli = renklendir(kaynak)
    kod = "".join(f'<div class="vs"><span class="no">{i + 1}</span><code style="padding-left:4ch;text-indent:-4ch">{renkli[i]}</code></div>' for i in range(a - 1, b))
    url = GITHUB_TABAN + f"defterler/{ad}.ipynb"
    return (f'<div class="hucre"><div class="hucre-ust"><b>{ad}.ipynb, hücre {idx}, satır {a}-{b}</b><small>Çalıştırma [{h.get("execution_count")}]</small>'
            f'<a class="dugme" href="{url}" target="_blank" rel="noopener">GitHub\'da aç</a></div><div class="hucre-kod">{kod}</div></div>')


YUZDE_SUTUN = {"dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1", "dengeli_dogruluk", "roc_auc", "ic_skor"}
ORAN_ONEKLER = ("dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1", "dengeli_dogruluk", "roc_auc", "tahmin_dogruluk", "cv_dogruluk", "ana_ort", "genis_ort", "saflik")


def csv_blok(yol, aciklama, sutunlar=None, acik=False):
    """sonuclar/ altindaki CSV'yi tablo olarak gosterir (oran sutunlari yuzde), acilir kapanir."""
    satirlar = csv_oku(yol)
    sutunlar = sutunlar or list(satirlar[0].keys())

    def bicim(s, v):
        try:
            if s.startswith("p_") or s in ("p", "perm_p") or s.endswith("_p"):
                return p_metni(float(v))
            if s.endswith("fark"):
                return puan(float(v))
            oran = s in YUZDE_SUTUN or (s.startswith(ORAN_ONEKLER) and not any(x in s for x in ("fark", "_p", "sure")))
            return yuzde(float(v)) if oran else (tr(float(v), 4) if "." in v else v)
        except ValueError:
            return v
    govde = [[bicim(s, r[s]) for s in sutunlar] for r in satirlar]
    return (f'<details class="csv-blok"{" open" if acik else ""}><summary>{gh_ad(yol)} <span>({len(satirlar)} satır) {aciklama}</span></summary>'
            f'<div class="csv-kutu">{tablo(sutunlar, govde)}</div></details>')


def defter_pencere(kimlik, baslik, hucreler, csvler, giris):
    """hucreler: (defter adi, hucre no) listesi. csvler: csv_blok metinleri."""
    govde = f'<p class="defter-giris">{giris} Kod ve çıktılar defterden olduğu gibi gömülmüştür (ondalık nokta, ham değer, yalnızca artı eksi işareti +/- yazıldı).</p>'
    govde += "".join(defter_hucre(a, i) for a, i in hucreler)
    if csvler:
        govde += '<h4 class="csv-baslik">Sonuç dosyaları</h4>' + "".join(csvler)
    return pen_kutu(kimlik, baslik, govde, genis=True)


def defter_dugme(kimlik):
    return pen_dugme(kimlik, "Nerede denediniz?")


# --------------------------------------------------------------------------
# K secimi grafikleri (sonuclar/ dosyalarindan)
# --------------------------------------------------------------------------
def sayac_svg(satirlar, anahtar, aralik_, etiket_alt, son_k=None, son_metin="", yuk=250):
    """'Hangi K kac kez secildi' sutun grafigi. satirlar: CSV satirlari, anahtar: K sutunu, aralik_: gosterilecek K degerleri."""
    sayac = collections.Counter(int(s[anahtar]) for s in satirlar)
    g, sol, sag, ust, alt = 620, 44, 10, 34, 50
    ks = list(aralik_)
    yuk_max = max(sayac.values()) + 1
    genis = (g - sol - sag) / len(ks)

    def Y(v):
        return ust + (1 - v / yuk_max) * (yuk - ust - alt)
    p = []
    for v in range(0, yuk_max + 1, 2):
        p.append(f'<line class="kd-izg" x1="{sol}" x2="{g - sag}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text class="kd-et" x="{sol - 8}" y="{Y(v) + 5:.1f}" text-anchor="end">{v}</text>')
    for j, k in enumerate(ks):
        x = sol + j * genis + genis / 2
        n = sayac.get(k, 0)
        if n:
            p.append(f'<rect class="kd-bar" x="{x - genis * 0.36:.1f}" y="{Y(n):.1f}" width="{genis * 0.72:.1f}" height="{Y(0) - Y(n):.1f}" rx="4"/>'
                     f'<text class="kd-say" x="{x:.1f}" y="{Y(n) - 6:.1f}" text-anchor="middle">{n}</text>')
        p.append(f'<text class="kd-et{" kd-son" if k == son_k else ""}" x="{x:.1f}" y="{yuk - alt + 22}" text-anchor="middle">{k}</text>')
        if k == son_k:
            p.append(f'<rect class="kd-son-kutu" x="{x - genis * 0.36:.1f}" y="{Y(0) - 18:.1f}" width="{genis * 0.72:.1f}" height="18" rx="4"/>')
    p.append(f'<text class="kd-et" x="{(sol + g - sag) / 2}" y="{yuk - 8}" text-anchor="middle">{etiket_alt}</text>')
    if son_k and son_metin:
        p.append(f'<text class="kd-not" x="{g - sag}" y="{ust - 14}" text-anchor="end">{guvenli(son_metin)}</text>')
    return f'<svg class="kd" viewBox="0 0 {g} {yuk}" role="img" aria-label="{guvenli(etiket_alt, True)}">{"".join(p)}</svg>', sayac


def ort_std(satirlar, sutun):
    v = np.array([float(s[sutun]) for s in satirlar])
    return float(v.mean()), float(v.std(ddof=1))


# --------------------------------------------------------------------------
# Kod parcalari: her parca iddiasini gosteren tam islev(ler)dir, def satiri dahil; docstring ve tek basina yorumlar gizli
# --------------------------------------------------------------------------
def blok_araligi(dosya, ara):
    """ara metnini iceren satirda baslayan ifadenin (bilesik ifade dahil) tam araligi: (ilk satir, son satir)."""
    n = bul(dosya, ara)
    for d in ast.walk(agac(dosya)):
        if isinstance(d, ast.stmt) and d.lineno == n:
            return n, d.end_lineno
    raise ValueError(f"{dosya}: ifade bulunamadi: {ara}")


def kp_veri():
    s1 = bul("kaynak/veri.py", "SUTUNLAR = [")
    s2 = bul("kaynak/veri.py", "OZELLIKLER = SAYISAL")
    a = bul("kaynak/veri.py", "def yukle_ham(")
    b = bul("kaynak/veri.py", "return X, y")
    return parca("kaynak/veri.py", [(s1, s2), (a, b)], [
        ("SUTUNLAR = [", "Dosyada başlık satırı yoktur, 14 sütunun adı kodda verilir (13 özellik ve hedef num)."),
        ("SAYISAL = ", "5 sürekli ölçüm: yaş, dinlenme kan basıncı, kolesterol, en yüksek kalp hızı, ST çökmesi."),
        ("ORDINAL = ", "Sıralı tam sayı sütunu (ca): işaretlenen damar sayısı."),
        ("KATEGORIK = ", "Sıralaması olmayan kategorik sütunlar. Modelde one-hot ile kodlanır."),
        ("OZELLIKLER = SAYISAL", "Hedef hariç 13 özellik sütunu, bu sırayla."),
        ("def yukle_ham(", "Ham dosyayı okuyan işlev."),
        ("df = pd.read_csv(", "Ham dosya okunur. Başlık yoktur, sütun adları kodda verilir, '?' işareti eksik değer olur."),
        ('df["num"] = df["num"]', "Hedef sütunu 0 ile 4 arası tam sayıya çevrilir."),
        ("def yukle_veri(", "Modellerin kullandığı (X, y) çiftini veren işlev."),
        ("df = yukle_ham()", "İkili hedefi üreten işlev önce ham tabloyu alır."),
        ("X = df[OZELLIKLER]", "Yalnızca 13 özellik sütunu alınır."),
        ('y = (df["num"] > 0)', "Hedef ikiye çevrilir: 0 Hastalık yok, 1 ile 4 arası Hastalık var."),
        ("return X, y", "Doldurma, ölçekleme ya da kodlama yapılmaz. Bunlar yalnızca eğitim bölümünde, hat içinde öğrenilir."),
    ], iz="veri")


def kp_onisleme():
    a1, _ = fonksiyon_araligi("kaynak/veri.py", "_sayisal_adim")
    _, b1 = fonksiyon_araligi("kaynak/veri.py", "onisleme_hatti")
    return parca("kaynak/veri.py", (a1, b1), [
        ("def _sayisal_adim(", "Sayısal sütunlar için doldurma ve ölçekleme hattını kuran yardımcı işlev."),
        ("SimpleImputer(", "Eksik değerleri doldurur. Doldurma değeri yalnızca eğitim verisinden öğrenilir."),
        ("if olcekle:", "Ölçekleme isteğe bağlıdır. Mesafe yöntemlerinde büyük birimli sütunlar baskın olmasın diye açılır."),
        ("StandardScaler(", "Ortalama ve standart sapma yalnızca eğitimden öğrenilir, test bölümüne aynen uygulanır."),
        ("return Pipeline(adimlar)", "Adımlar tek bir Pipeline olur. Çapraz doğrulamada her katmanda baştan öğrenir."),
        ("def onisleme_hatti(", "Tüm modellerin ortak ön işleme hattı. Kodlama türü ve ölçekleme dışarıdan verilir."),
        ('if kodlama == "onehot":', "Kodlayıcı seçimi: one-hot ya da ordinal. İkisi de izgarada denenir."),
        ("OneHotEncoder(", "One-hot: her kategori ayrı bir 0 ya da 1 sütunu olur. Kategoriler eğitimden öğrenilir, görülmeyen kategori sıfırlanır."),
        ('elif kodlama == "ordinal":', "Ordinal: her kategori tek bir tam sayıya çevrilir, sütun sayısı artmaz ama yapay bir sıra dayatır."),
        ("kategorik = Pipeline(", "Kategorik sütunlarda önce en sık değerle doldurulur, sonra kodlanır. Eksik değer ayrı bir kategori sayılmaz."),
        ('"kodla", kodlayici', "Doldurmadan sonra seçilen kodlayıcı uygulanır."),
        ("return ColumnTransformer(", "Her sütun grubu kendi hattından geçer, çıktı sütunları birleşir."),
        ('("sayisal", _sayisal_adim("median"', "Sayısal sütunlar medyanla doldurulur, aykırı değerden az etkilenir."),
        ('("kategorik", kategorik', "Kategorik sütunlar yukarıdaki hattan geçer."),
    ], iz="onisleme")


def kp_katman():
    s1 = bul("kaynak/degerlendirme.py", "TOHUM = 42")
    s2 = bul("kaynak/degerlendirme.py", "IC_KAT = 5")
    a, b = fonksiyon_araligi("kaynak/degerlendirme.py", "capraz_dogrulama_katmanlari")
    return parca("kaynak/degerlendirme.py", [(s1, s2), (a, b)], [
        ("TOHUM = ", "Projedeki tek tohum. Bölmeler ve rastgele modeller bununla sabitlenir."),
        ("CV_KAT = ", f"Dış döngüde {CV_KAT} kat: veri {CV_KAT} parçaya bölünür, 4 parça eğitim, 1 parça test."),
        ("CV_TEKRAR = ", f"Bölme {CV_TEKRAR} kez farklı karıştırmayla tekrarlanır, yani {CV_KAT * CV_TEKRAR} dış katman çıkar."),
        ("IC_KAT = ", f"Eğitim kısmının kendi içindeki {IC_KAT} kat. K bu iç katlarla seçilir."),
        ("def capraz_dogrulama_katmanlari(", "Bütün modeller için aynı dış katmanları üreten işlev."),
        ("return RepeatedStratifiedKFold(", f"{CV_KAT} katlı çapraz doğrulama {CV_TEKRAR} kez tekrarlanır, sınıf oranı her katmanda korunur."),
        ("random_state=tohum", "Tohum sabit, bölmeler her seferinde aynı çıkar. Tüm modeller aynı hastalarla ölçülür, karşılaştırma adil olur."),
    ], baslik="Katmanlar: aynı 50 dış bölme")


def kp_icice():
    a, b = fonksiyon_araligi("kaynak/degerlendirme.py", "ic_ice_capraz_dogrula")
    return parca("kaynak/degerlendirme.py", (a, b), [
        ("def ic_ice_capraz_dogrula(", "Dış döngü ölçer, iç döngü ayar seçer. İzgara, ayarlanacak model ve katmanlar dışarıdan verilir."),
        ("skorlama_sk = ", "İç döngüde ayar dengeli doğruluğa göre seçilir."),
        ("for i, (egitim, test) in enumerate", "Dış döngü: her katmanda ayrı bir eğitim ve test bölümü gelir."),
        ("ic = StratifiedKFold", "İç bölücü, dış eğitim bölümünü 5 parçaya böler. Tohum sabittir."),
        ("arama = GridSearchCV(", "Izgaradaki her ayarı iç katlarda dener, en iyisiyle modeli yeniden eğitir. K de burada seçilir."),
        ("arama.fit(", "Arama yalnızca dış eğitim bölümünü görür."),
        ("yt = arama.predict(", "Dış test bölümü yalnızca burada, seçim bittikten sonra kullanılır."),
        ("secilen.append({", "Her katmanda seçilen ayar ve iç skor kaydedilir. K dağılımı bu kayıttan çizilir."),
    ], iz="ic_ice")


def kp_knn_sec():
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    a, b = aralik("kaynak/knn.py", "SECILEN_PARAMETRELER = {", "}", bitis_tam=True)
    return parca("kaynak/knn.py", (a, b), [
        ("SECILEN_PARAMETRELER = {", "Paneldeki son modelin ayarları. Tüm veride seçildiği için başarı kestirimi sayılmaz."),
        ('"k": ', f"K={KNN_SEC['k']}, yalnızca bu son model için. Başarı kestirimindeki K her katmanda eğitimde seçilir. Tek sayı, iki sınıflı oyda eşitlik olmasın diye."),
        ('"agirlik"', "Tekdüze oy: bütün komşuların oyu eşit. Veri iki seçeneği ayırt etmedi."),
        ('"metrik"', "Manhattan uzaklığı: sütun farklarının mutlak değerleri toplanır."),
        ('"kodlama"', "Kategorik sütunlar one-hot kodlanır, her kategori ayrı bir 0 ya da 1 sütunu olur."),
    ], baslik="Paneldeki son modelin ayarları")


def kp_knn():
    a, b = fonksiyon_araligi("kaynak/knn.py", "knn_hatti")
    b1 = bul("kaynak/knn.py", 'adimlar = [("on", on)]')
    a2 = bul("kaynak/knn.py", 'adimlar.append(("knn", KNeighborsClassifier(')
    a3, b3 = fonksiyon_araligi("kaynak/knn.py", "en_iyi_knn_modeli")
    return parca("kaynak/knn.py", [(a, b1), (a2, b), (a3, b3)], [
        ("def knn_hatti(", "Hat kurucu. Ayarlar dışarıdan verilir: iç içe doğrulamada her katman kendi K değerini bu işleve verir."),
        ("on = onisleme_hatti", "Ortak ön işleme: doldurma, ölçekleme, kodlama. K-NN mesafeye dayandığı için ölçekleme şarttır."),
        ('adimlar = [("on"', "Hat bir adım listesiyle kurulur, ilk adım ön işlemedir."),
        ('adimlar.append(("knn", KNeighborsClassifier(', "En yakın K komşunun oyuyla karar verir. Eğitimde öğrenme yok, yalnızca kayıtlar saklanır."),
        ("n_neighbors=k", "K, oy ağırlığı ve uzaklık ölçüsü: bu üçü ve kodlama iç içe doğrulamada seçilen ayarlardır."),
        ("return Pipeline", "Hepsi tek Pipeline. Her katmanda baştan kurulur, sızıntı olmaz."),
        ("def en_iyi_knn_modeli(", "Paneldeki son modeli kuran işlev."),
        ("return knn_hatti(**SECILEN_PARAMETRELER)", "Son model sabit ayarlarla kurulur. Bu ayarlar tüm veriyle seçildi, başarı kestirimi değil."),
    ], iz="knn")


def kp_kmeans():
    a, _ = fonksiyon_araligi("kaynak/kmeans.py", "_kmeans")
    _, b = fonksiyon_araligi("kaynak/kmeans.py", "kmeans_hatti")
    c1, c2 = fonksiyon_araligi("kaynak/kmeans.py", "KumeEtiketSiniflandirici")
    d1, d2 = fonksiyon_araligi("kaynak/kmeans.py", "kume_tahmin_siniflandirici")
    return parca("kaynak/kmeans.py", [(a, b), (c1, c2), (d1, d2)], [
        ("def _kmeans(", "K-Means nesnesini tek yerde kuran işlev. Bütün kullanımlar aynı varsayılanları paylaşır."),
        ("return KMeans(", "Başlangıç yöntemi, en çok yineleme ve tohum açık yazılı: sürüm değişse de sonuç değişmesin."),
        ("def _on_hat(", "Özellik kümesine göre ön işleme hattı. 'surekli' yalnızca 5 sürekli sütunu alır."),
        ("def _on_adimlar(", "Ön işleme ve isteğe bağlı PCA adımlarını liste olarak kurar."),
        ("def kmeans_hatti(", "Etiketsiz kümeleme hattı: ön işleme ve K-Means. fit yalnızca X alır."),
        ("adimlar = _on_adimlar(sadelestirme, ozellikler)", "Ön işleme: yalnızca 5 sürekli sütun alınır, medyanla doldurulur ve ölçeklenir."),
        ('adimlar.append(("kmeans"', "Son adım K-Means. fit etiket almaz, yani kümeleme etiketsizdir."),
        ("return Pipeline(adimlar)", "Hepsi tek Pipeline, çapraz doğrulamada her katmanda baştan öğrenir."),
        ("class KumeEtiketSiniflandirici", "Kümeleri tahmine çeviren sınıf: kümele, her kümeye eğitim çoğunluk etiketini ver."),
        ("def __init__", "Parametreler yalnızca saklanır. k=None ise K eğitim bölümünde seçilir, denenen değerler k_araligi'nda."),
        ("def fit(self, X, y):", "Öğrenme yalnızca eğitim satırlarında yapılır. y kümelemeye girmez."),
        ("s = silhouette_score(X, self._kumele(X, k).labels_)", "K eğitim bölümünde silhouette ile seçilir. Etiket kullanılmaz, test satırları görülmez."),
        ("self.kmeans_ = self._kumele(X, self.k_secilen_)", "Seçilen K ile son kümeleme eğitim satırlarında kurulur."),
        ("oran[j] = y[uye].mean()", "Kümeleme bittikten sonra her kümenin hastalık oranı hesaplanır. Etiket yalnızca burada kullanılır."),
        ("self.kume_etiketi_ = np.where(", "Oranı 0,5'ten büyük küme Hastalık var, küçük küme Hastalık yok olur. Eşitlikte eğitim çoğunluğu."),
        ("def predict(self, X):", "Yeni hasta en yakın merkezli kümeye atanır."),
        ("return self.kume_etiketi_[", "Tahmin, atandığı kümenin etiketidir."),
        ("def predict_proba(", "Olasılık yerine kümenin eğitimdeki hastalık oranı döner, kalibre edilmiş bir olasılık değildir."),
        ("def kume_tahmin_siniflandirici(", "Çapraz doğrulamada kullanılan kurucu: ön işleme ve KumeEtiketSiniflandirici tek hatta. k=None verilirse K eğitimde seçilir."),
    ], iz="kmeans")


def kp_kmeans_on():
    a, b = fonksiyon_araligi("kaynak/veri.py", "kmeans_icin_hat")
    return parca("kaynak/veri.py", (a, b), [
        ("def kmeans_icin_hat(", "K-Means için ayrı ön işleme hattı: yalnızca 5 sürekli sütun."),
        ("return ColumnTransformer(", "Medyanla doldurma ve ölçekleme yalnızca sürekli sütunlara uygulanır, diğer sütunlar atılır (remainder drop). Ortalama ikili ve kategorik sütunlarda anlamsızdır."),
    ], adim=False)


def kp_izgara():
    a, _ = fonksiyon_araligi("kaynak/modeller.py", "_on_izgarasi")
    b = sabit_tanimlari()["IZGARALAR"][2]
    return parca("kaynak/modeller.py", (a, b), [
        ("def _on_izgarasi(", "Kodlama de bir ayar: ızgarada iki ön işleme hattı (one-hot, ordinal) denenir."),
        ("IZGARALAR = {", "Diğer modellerin ayar ızgaraları burada. K-NN'in ızgarası (K 1 ile 20) defterde tanımlıdır."),
        ('"taban"', "Çoğunluk tabanının tek ayarı kodlamadır."),
        ('"lr"', "Lojistik regresyon: ceza şiddeti, L1 ya da L2 ve kodlama denenir."),
        ('"svm"', "SVM'de gamma yalnızca rbf çekirdeğinde anlamlıdır, bu yüzden iki alt ızgara var."),
        ('{"model__kernel": ["linear"]', "Doğrusal çekirdek: gamma yok."),
        ('"rf"', "Random Forest: ağaç derinliği, yaprak boyutu ve özellik sayısı denenir."),
    ], baslik="Diğer modellerin ayar ızgaraları")


def _model_araliklari(hat):
    """Model hat kurucusu ve en_iyi_model'in ayarlari SECILEN_PARAMETRELER'den kurdugu satirlar: [(hat), (def en_iyi_model), (kuyruk)]."""
    a, b = fonksiyon_araligi("kaynak/modeller.py", hat)
    d = bul("kaynak/modeller.py", "def en_iyi_model(")
    k1 = bul("kaynak/modeller.py", "if ad not in _HATLAR:")
    k2 = bul("kaynak/modeller.py", "return _HATLAR[ad]")
    return [(a, b), (d, d), (k1, k2)]


EN_IYI_ACIKLAMA = [
    ("def en_iyi_model(", "Paneldeki ve karşılaştırmadaki modeli kuran işlev: ad ile hat kurucuyu seçer."),
    ("return _HATLAR[ad](**SECILEN_PARAMETRELER[ad])", "Hat kurucu, SECILEN_PARAMETRELER'deki ayarlarla çağrılır. Bu ayarlar tüm veride seçildi, başarı kestirimi değildir."),
]


def kp_taban():
    return parca("kaynak/modeller.py", _model_araliklari("taban_hatti"), [
        ("onisleme_hatti(kodlama)", "Önce ortak ön işleme gelir. Her modelde aynı iki adım vardır: ön işleme ve model."),
        ("DummyClassifier(strategy", "Eğitimdeki çoğunluk sınıfını her hastaya söyler, hiçbir şey öğrenmez. Diğer modellerin geçmesi gereken en alt çıtadır."),
    ] + EN_IYI_ACIKLAMA, iz="taban")


def kp_lr():
    return parca("kaynak/modeller.py", _model_araliklari("lr_hatti"), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. Ölçekleme, doğrusal modelin katsayılarının karşılaştırılabilir olması için gerekir."),
        ("LogisticRegression(", "Her sütun için bir katsayı öğrenir. Karar, katsayı ile hastanın değerlerinin çarpımlarının toplamıdır."),
        ("alpha=alpha", "alpha ceza şiddetidir, büyükse katsayılar daha çok küçülür. l1_ratio 0 ise L2 cezası kullanılır."),
        ("random_state=TOHUM", "Tohum sabit, sonuç her çalıştırmada aynı çıkar."),
    ] + EN_IYI_ACIKLAMA, iz="lr")


def kp_svm():
    return parca("kaynak/modeller.py", _model_araliklari("svm_hatti"), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. SVM uzaklığa dayandığı için ölçekleme önemlidir."),
        ("SVC(C=c", "Sınıfları en geniş boşlukla ayıran sınırı arar. C hata cezasıdır, gamma rbf çekirdeğinin genişliğidir."),
        ("class_weight=None, random_state", "Sınıf ağırlığı yok, tohum açık yazılı. Skor olarak karar değeri kullanılır."),
    ] + EN_IYI_ACIKLAMA, iz="svm")


def kp_rf():
    from kaynak.modeller import RF_AGAC_SAYISI
    return parca("kaynak/modeller.py", _model_araliklari("rf_hatti"), [
        ("onisleme_hatti(kodlama)", "Aynı ön işleme. Ağaçlar için ölçek şart değildir ama hat hepsinde aynıdır."),
        ("RandomForestClassifier(", "Çok sayıda karar ağacı kurar, her biri verinin farklı bir örnekleminden öğrenir."),
        ("n_estimators=n_estimators", f"Ağaç sayısı sabit ({RF_AGAC_SAYISI}), bölme ölçütü gini."),
        ("max_depth=max_depth", "Derinlik ve yaprak boyutu ağaçları sınırlar, ezberlemeyi azaltır."),
        ("max_features=max_features", "Her bölmede bakılan özellik sayısı. Tohum sabittir."),
    ] + EN_IYI_ACIKLAMA, iz="rf")


def kp_t_testi():
    a, b = fonksiyon_araligi("kaynak/degerlendirme.py", "eslestirilmis_t_testi")
    return parca("kaynak/degerlendirme.py", (a, b), [
        ("def eslestirilmis_t_testi(", "İki modelin aynı 50 dış katmandaki ölçümlerini karşılaştıran istatistik testi. Sitedeki p değerleri buradan gelir."),
        ("d = np.asarray(metrik_a", "Her katmanda iki modelin farkı alınır."),
        ("ort, var = ", "Farkların ortalaması ve değişkenliği."),
        ("t = ort / np.sqrt(", "Nadeau-Bengio düzeltmesi: katmanlar aynı hastaları paylaştığı için farkın değişkenliği büyütülür, sahte anlamlılık azalır."),
        ("p = 2 * stats.t.sf(", "p: bu kadar büyük bir farkın şansla oluşma olasılığı. 0,05'in altı anlamlı sayılır."),
    ], adim=False, baslik="Eşleştirilmiş istatistik testi")


def kp_esik():
    a1, b1 = fonksiyon_araligi("kaynak/degerlendirme.py", "esik_sec")
    a2, b2 = fonksiyon_araligi("kaynak/degerlendirme.py", "katman_isle")
    return parca("kaynak/degerlendirme.py", [(a1, b1), (a2, b2)], [
        ("def esik_sec(", "Eşiği yalnızca verilen skor ve etiketlerden seçen işlev."),
        ('if kural == "k1"', "K1 kuralı: hedef duyarlılığa ulaşan eşikler aranır."),
        ("uygun = ", "Duyarlılığı hedefe eşit ya da büyük olan aday eşikler."),
        ("return float(esikler[uygun[-1]]", "Bunların en yükseği seçilir. Hiçbiri sağlamazsa en düşük eşik, yani en yüksek duyarlılık."),
        ("def katman_isle(", "Tek dış katman: eşik iç skorlardan seçilir, dış teste uygulanır."),
        ("for a, b in ic.split(Xe, ye):", "Eğitim bölümü iç katlara ayrılır."),
        ("oof[b] = _skor_al(m, Xe.iloc[b])", "Her eğitim hastasının skoru, onu görmeyen bir iç modelden gelir (out-of-fold). Eşik buna dayanır."),
        ("esikler = {k: esik_sec(oof, ye, k) for k in kurallar}", "Eşik yalnızca iç skorlardan ve eğitim etiketlerinden seçilir."),
        ("son = clone(model).fit(Xe, ye)", "Son model dış eğitim bölümünün tamamında eğitilir."),
        ("skor = _skor_al(son, Xt)", "Dış test bölümü yalnızca burada skorlanır, eşik seçimine hiç girmez."),
        ('"tahminler": {k: (skor >= e)', "Seçilen eşik test skorlarına uygulanır."),
    ], iz="esik")


def kp_kmeans_sec():
    a, b = aralik("kaynak/kmeans.py", "SECILEN_PARAMETRELER = {", "}", bitis_tam=True)
    return parca("kaynak/kmeans.py", (a, b), [
        ("SECILEN_PARAMETRELER", "K-Means'in nihai ayarları. Her değerin neden seçildiği ve hangi deneyle sınandığı kodda yazılı."),
        ('"k": 2', "K=2: silhouette 2 ile 10 arasında en yüksek bu değerde."),
        ('"sadelestirme": None', "PCA yalnızca sadeleştirme kontrolünde denenir, ana yapılandırmada yok."),
        ('"n_init": 20', "Farklı başlangıçla kaç kez çalıştırılacağı. 1, 10, 20 ve 50 denendi, sonuç değişmedi."),
        ('"ozellikler": "surekli"', "Yalnızca 5 sürekli sütun, çünkü ortalama ikili sütunlarda anlamlı değildir."),
    ], baslik="K-Means ayarları")


def kp_sade():
    a, b = blok_araligi("kaynak/knn.py", "if sadelestirme is not None:")
    return parca("kaynak/knn.py", (a, b), [
        ("if sadelestirme is not None", "Sadeleştirme isteğe bağlıdır ve ön işleme ile K-NN arasına girer."),
        ("tur = sadelestirme[0]", "İki tür var: özellik seçimi ya da PCA."),
        ('if tur == "secim":', "Özellik seçimi dalı."),
        ('skor = sadelestirme[2]', "Seçim skoru: varsayılan f_classif, isteğe bağlı mutual_info."),
        ("islev = f_classif", "f_classif: sınıflar arası fark ile sınıf içi değişim oranı, doğrusal ayrımı ölçer."),
        ("islev = partial(mutual_info_classif", "mutual_info: doğrusal olmayan ilişkiyi de yakalar, rastgelelik içerdiği için tohum sabitlenir."),
        ("SelectKBest(", "Skoru en yüksek k sütunu tutar. Skorlar yalnızca eğitim bölümünden hesaplanır."),
        ('elif tur == "pca"', "PCA, sütunları az sayıda bileşene indirir."),
        ("PCA(n_components", "Bileşenler yalnızca eğitim bölümünde öğrenilir, tohum sabittir."),
    ], iz="sade")


def kp_sade_kmeans():
    a, b = fonksiyon_araligi("kaynak/kmeans.py", "_on_adimlar")
    return parca("kaynak/kmeans.py", (a, b), [
        ("def _on_adimlar(", "K-Means için ön işleme ve isteğe bağlı PCA adımlarını kurar."),
        ('if sadelestirme[0] != "pca":', "K-Means için yalnızca PCA sadeleştirmesi desteklenir."),
        ("PCA(n_components", "Bileşenler yalnızca eğitim bölümünde öğrenilir, tohum sabittir."),
    ], adim=False, baslik="K-Means'te PCA")


def kp_panel():
    a = bul("panel/app.py", "knn = v.model_getir(")
    b = bul("panel/app.py", 'deger = float(v.model_getir("lr")')
    return parca("panel/app.py", (a, b), [
        ('knn = v.model_getir("knn")', "Panelde kullanılan K-NN modeli, tüm veriyle eğitilmiş tek kopyadır."),
        ("zq = knn[:-1].transform(Xq)", "Girilen hasta, eğitimdeki doldurma, ölçekleme ve kodlamadan geçer."),
        ("mesafe, idx = ", "En yakın K eğitim hastasının uzaklıkları ve satır numaraları. Panelin gösterdiği komşular buradan gelir."),
        ("N = len(idx)", "N: komşu sayısı."),
        ("M = int(y.iloc[idx].sum())", "M: komşulardan Hastalık var olanların sayısı. Sonuç kartı N içinden M oyu gösterir."),
        ('if ad == "K-NN":', "K-NN seçiliyse ek bir skor gerekmez, karar komşuların oyudur."),
        ('deger = float(v.model_getir("svm")', "SVM seçiliyse sonuç, sınırın hangi yanında olduğunu gösteren karar değeridir."),
        ("deger = v.rf_oylari(Xq)", "Random Forest seçiliyse sonuç, ağaçların oy sayısıdır."),
        ('deger = float(v.model_getir("lr")', "Lojistik regresyon seçiliyse sonuç, Hastalık var olasılığıdır."),
    ], adim=False, baslik="Panelin en yakın komşu hesabı")


def kp_panel_model():
    a, b = fonksiyon_araligi("panel/veriler.py", "model_getir")
    return parca("panel/veriler.py", (a, b), [
        ("def model_getir(", "Panelin modeli tüm veriyle bir kez eğitilir ve paylaşılır."),
        ("return en_iyi_model(ad).fit(X, y)", "Modeller yalnızca tahmin göstermek için tüm veride eğitilir. Başarı ölçümü burada yapılmaz, çapraz doğrulamayla ayrı yapıldı."),
    ], adim=False, baslik="Panelin modeli")


def kp_requirements():
    n = len(DOSYALAR["requirements.txt"])
    return parca("requirements.txt", (1, n), [
        ("numpy==", "Sürümler tek tek sabitlendi (==), aralık verilmedi."),
        ("scikit-learn==", "Sonucu en çok etkileyen kütüphane: bölmeler, modeller ve metrikler buradan gelir."),
        ("streamlit==", "Panelin sürümü de sabit."),
    ], adim=False, baslik="Sabitlenen sürümler")


def kp_y3_kmeans():
    a, b = fonksiyon_araligi("kaynak/kmeans.py", "_kmeans")
    return parca("kaynak/kmeans.py", (a, b), [
        ("def _kmeans(", "Tek yerde kurulur, bütün kullanımlar aynı varsayılanları paylaşır."),
        ("return KMeans(", "Sonucu etkileyen her ayar açık yazılı: başlangıç yöntemi, en çok yineleme, durma ölçütü, algoritma, tohum."),
    ], adim=False, baslik="K-Means ayarları açık")


def kp_y3_modeller():
    a, _ = fonksiyon_araligi("kaynak/modeller.py", "lr_hatti")
    _, b = fonksiyon_araligi("kaynak/modeller.py", "rf_hatti")
    return parca("kaynak/modeller.py", (a, b), [
        ("def lr_hatti(", "Lojistik regresyon hattı."),
        ("max_iter=5000", "Çözücü, yineleme ve durma ölçütü açık yazılı."),
        ("def svm_hatti(", "SVM hattı."),
        ("class_weight=None, random_state", "Sınıf ağırlığı ve tohum açık yazılı, kütüphane varsayılanına güvenilmez."),
        ("def rf_hatti(", "Random Forest hattı."),
        ("n_jobs=1", "Ağaç sayısı, bölme ölçütü, tohum ve iş parçacığı sayısı açık yazılı."),
    ], adim=False, baslik="Model ayarları açık")


def kod_bolumde(dosya, ad, kanit, kurucu):
    return kod_ac(dosya, ad, kanit, kurucu())


# --------------------------------------------------------------------------
# Bolumler
# --------------------------------------------------------------------------
def veri_sozlugu():
    """panel/veriler.py icindeki BILGI ve DEGER_ETIKET sozlukleri (streamlit ice aktarilmadan okunur)."""
    agac_ = ast.parse((KOK / "panel" / "veriler.py").read_text(encoding="utf-8"))
    bulunan = {}
    for d in agac_.body:
        if isinstance(d, ast.Assign) and isinstance(d.targets[0], ast.Name) and d.targets[0].id in ("BILGI", "DEGER_ETIKET"):
            bulunan[d.targets[0].id] = ast.literal_eval(d.value)
    return bulunan["BILGI"], bulunan["DEGER_ETIKET"]


def kapsul(deger, aciklama):
    return f'<div class="kapsul"><b>{deger}</b><span>{aciklama}</span></div>'


def bolum1():
    def soru(b, a, yer, h):
        return f'<a class="kart soru-kart" href="#{h}"><b>{b}</b><br>{a}<span>{yer}</span></a>'
    gorsel = ('<div class="izgara u3">'
              + soru("Neden K-NN ve K-Means?", "Yöntemlerin işlevi ve sınırları.", "Bölüm 4 ve 5", "s4")
              + soru("Diğerlerine göre avantajlı mı?", "Üç rakip model ve bir tabanla aynı koşullarda karşılaştırma.", "Bölüm 6", "s6")
              + soru("Sadeleştirme işe yarıyor mu?", "Özellik azaltma, çapraz doğrulamanın içinde denenir.", "Bölüm 7", "s7")
              + f'</div><p class="sayi-satir">{N_HASTA} hasta, {N_OZELLIK} özellik, {len(GRAFIK_MODELLER)} model, {CV_KAT * CV_TEKRAR} dış katman. Eğitim amaçlıdır, doktor yerine geçmez.</p>')
    iddia = (f'<span class="proje-ad">K-NN ve K-Means ile kalp hastalığı risk analizi</span>'
             f'{N_OZELLIK} klinik ölçümden kalp hastalığı varlığının iki basit yöntemle (K-NN, K-Means) tahmini ve üç araştırma sorusunun veriyle cevabı.')
    konusma = konusma_notu([
        f"Merhaba. Cleveland kalp hastalığı verisinde {N_HASTA} hastanın {N_OZELLIK} ölçümünden hastalık var mı yok mu sorusunu iki basit yöntemle, K-NN ve K-Means ile inceledik.",
        "Çalışmanın üç sorusu: neden bu iki yöntem, diğerlerine göre avantajlı mı ve özellik azaltmak işe yarar mı. Her biri veriyle cevaplanıyor.",
        "Her sonucu ölçerken test hastalarının öğrenmeye hiç karışmadığına dikkat ettik, bunu Bölüm 3'te göstereceğim.",
        "Sunum boyunca sol ve sağ ok tuşuyla bölüm değiştiriyorum, kod ve defterleri düğmelerle açıyorum.",
    ], [("Neden bu veri seti?", f"Cleveland, kalp hastalığı için en çok kullanılan açık veri setlerinden biri. {N_HASTA} hastayla küçük olduğu için iki basit yöntemi dürüstçe sınamak kolay."),
        ("Bu bir tanı aracı mı?", "Hayır. Eğitim amaçlıdır, doktor yerine geçmez. Panelde de aynı uyarı var.")])
    return ana_bolum("s1", 1, "Giriş", iddia, gorsel, konusma=konusma, sinif="orta")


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
    tum = (f'<div class="kart veri-kart"><div class="grafik-ust"><div class="seg" role="tablist" id="veri-filtre">'
           '<button role="tab" data-f="" aria-selected="true">Tümü</button><button role="tab" data-f="0" aria-selected="false">Hastalık yok</button>'
           '<button role="tab" data-f="1" aria-selected="false">Hastalık var</button></div>'
           f'<span class="uyari-metin" id="veri-say" data-toplam="{len(df)}">{len(df)} / {len(df)} satır</span></div>'
           f'<div class="veri-kutu"><table class="veri-tablo" id="veri-tablo"><thead><tr>{basliklar}</tr></thead><tbody>{"".join(govde)}</tbody></table></div>'
           '<p class="uyari-metin" style="margin:12px 0 0">Sütun başlığına tıklayınca sıralanır. Veri hiç işlenmemiştir.</p></div>')
    eksikli = df[OZELLIKLER].isna().any(axis=1)
    eksik_say = int(eksikli.sum())
    eksik_sut = {c: int(df[c].isna().sum()) for c in OZELLIKLER if df[c].isna().any()}
    pay_yok = N_YOK / N_HASTA * 100
    gorsel = ('<div class="iki-oran sade-oran">'
              f'<div class="kart"><p class="tablo-baslik">Hedefin dağılımı</p><div class="dagilim"><div class="yok" style="width:{pay_yok:.2f}%">{N_YOK}</div><div class="var" style="width:{100 - pay_yok:.2f}%">{N_VAR}</div></div>'
              f'<p class="uyari-metin" style="margin:0">Hastalık yok %{tr(pay_yok)}, Hastalık var %{tr(100 - pay_yok)}. Çoğunluk sınıfı çıtadır.</p></div>'
              '<div class="izgara u2 dort">'
              + kapsul(str(N_HASTA), "hasta (Cleveland)") + kapsul(str(N_OZELLIK), "özellik") + kapsul(str(eksik_say), "satırda eksik değer") + kapsul("2", "sınıf: var, yok")
              + '</div></div>')
    maddeler = [f"{N_OZELLIK} ölçümün {len(SAYISAL)} tanesi sürekli sayı (yaş, kolesterol, kalp hızı gibi), {len(ORDINAL) + len(KATEGORIK)} tanesi sıralı ya da kategorik.",
                f"Hedef ikiye çevrildi: 0 Hastalık yok ({N_YOK}), 1 ile 4 arası Hastalık var ({N_VAR}).",
                f"Eksik değerler ({', '.join(f'{c} {n}' for c, n in eksik_sut.items())} hücre) burada doldurulmaz, doldurma yalnızca eğitim kısmında öğrenilir."]
    fig = kp_veri()
    iz1 = parca.iz
    ekler = kod_pencere("k-veri", [("Sütun adları ve özellik grupları kodda tanımlıdır. Ham tablo olduğu gibi okunur, hedef tek satırla ikiye çevrilir. Doldurma ya da ölçekleme yoktur.", fig)], "Veriyi okuyan kod") \
        + pen_kutu("a-veri", "Veri tablosu ve sütun sözlüğü", tum + '<div class="bosluk"></div>' + sozluk, genis=True)
    ekler += defter_pencere("d-veri", "Nerede denediniz? Veri keşfi defteri", [("01_veri_kesfi", 3), ("01_veri_kesfi", 6), ("01_veri_kesfi", 9)], [],
                            "Hücre 3 ham tablonun boyutunu ve sütun tiplerini, hücre 6 eksik değerleri (6 kayıt), hücre 9 hedefin dağılımını gösterir. Bu defterde hiçbir dönüşüm uygulanmaz.")
    dugme = pen_dugme("k-veri", "Kodu göster") + iz_dugme(iz1) + defter_dugme("d-veri") + pen_dugme("a-veri", "Ayrıntı")
    konusma = konusma_notu([
        f"Veri tek bir tablo: {N_HASTA} hasta, {N_OZELLIK} ölçüm ve bir hedef.",
        f"Hedefi ikiye çevirdik: hastalık yok {N_YOK} kişi, hastalık var {N_VAR} kişi. Yani hep 'yok' diyen bir model bile yaklaşık {yuzde(N_YOK / N_HASTA, 0)} doğru çıkar, bu bizim alt çıtamız.",
        f"{eksik_say} satırda eksik değer var. Bunları şimdi doldurmuyoruz, doldurma değerini yalnızca eğitim kısmından öğreneceğiz.",
    ], [("Eksik değerleri neden baştan doldurmadınız?", "Baştan doldurursak test hastalarının bilgisi doldurma değerine karışır, bu sızıntıdır. Her katmanda yalnızca eğitim satırlarından öğrenilir.")])
    return ana_bolum("s2", 2, "Veri", f"{N_HASTA} hasta, {N_OZELLIK} ölçüm, tek hedef: hastalık var mı yok mu.", gorsel, maddeler, dugme, konusma, ekler)


def izgara_parcasi():
    """02_knn defterinin 12. hucresindeki yalnizca IZGARA tanimi (satir numaralari hucre icindeki gercek numaralardir)."""
    kaynak = "".join(defter_oku("02_knn")["cells"][12]["source"])
    for d in ast.parse(kaynak).body:
        if isinstance(d, ast.Assign) and isinstance(d.targets[0], ast.Name) and d.targets[0].id == "IZGARA":
            return defter_satirlari("02_knn", 12, d.lineno, d.end_lineno)
    raise ValueError("02_knn hucre 12 icinde IZGARA bulunamadi")


def p_anlami(p):
    """p degerini sade bir cumleyle soyler: tesadufle bu kadar orusme (ya da fark) olma olasiligi."""
    if p < 0.001:
        return "binde birden az"
    if p < 0.01:
        return f"binde {tr(p * 1000, 0)} civarı"
    return f"yaklaşık yüzde {tr(p * 100, 0)}"


def pen_baglanti(kimlik, etiket):
    return f'<a class="bag-bolum" href="#{kimlik}">{etiket}</a>'


# --------------------------------------------------------------------------
# Ana bolumler (bir bolum = bir ekran = bir fikir)
# --------------------------------------------------------------------------
def bolum_olcum():
    figk = kp_katman()
    fo = kp_onisleme()
    iz_on = parca.iz
    fi = kp_icice()
    iz_ic = parca.iz
    ekler = kod_pencere("k-olcum", [("Aynı 50 dış bölme bütün modellere verilir, sabit tohumla.", figk),
                                    ("Doldurma, ölçekleme ve kodlama tek bir hatta toplanır. Hat çapraz doğrulamada her katmanda baştan, yalnızca eğitim bölümünde öğrenir.", fo),
                                    ("Ayar (K dahil) yalnızca dış eğitim kısmında seçilir, dış test kısmı en sonda yalnızca ölçer.", fi)], "Katmanlar, ön işleme ve iç içe doğrulama")
    ayr = (f'<p class="alt">Doldurma, ölçekleme ve kodlama her katmanda yalnızca eğitim bölümünden öğrenilir. K seçimi iç döngüde yapılır ({IC_KAT} kat), '
           f'tohum {TOHUM} sabit olduğu için sonuç her seferinde aynı çıkar. Dış döngü {CV_KAT} kat x {CV_TEKRAR} tekrar ile {CV_KAT * CV_TEKRAR} katman verir, '
           'her model aynı katmanlarla ölçülür. Seçilen ayarlar katmandan katmana değişebilir, bu bir hata değil, seçimin test verisine bakmadığının işaretidir.</p>'
           f'<p class="alt">Bu doğrulamanın K-NN için çalıştırılmış hali (kod ve çıktısı) Bölüm 4b "Nerede denediniz?" düğmesindedir: {pen_baglanti("s4b", "Bölüm 4b, K nasıl seçildi")}.</p>')
    ekler += pen_kutu("a-olcum", "Dürüst ölçümün ayrıntısı", ayr)
    dugme = pen_dugme("k-olcum", "Kodu göster") + iz_dugme(iz_ic, "Adım adım: iç içe doğrulama") + iz_dugme(iz_on, "Adım adım: ön işleme") + pen_dugme("a-olcum", "Ayrıntı")
    maddeler = ["Doldurma, ölçekleme, kodlama ve K seçimi her katmanda yalnızca eğitim kısmında öğrenilir.",
                f"{CV_KAT} kat x {CV_TEKRAR} tekrar = {CV_KAT * CV_TEKRAR} dış katman. Tohum {TOHUM} sabit, sonuç her seferinde aynı çıkar."]
    konusma = konusma_notu([
        "Bu bölümde şunu söylüyorum: test hastaları hiçbir aşamada öğrenmeye karışmadı.",
        f"Veriyi {CV_KAT} parçaya bölüyoruz, 4 parça eğitim, 1 parça test. Bunu {CV_TEKRAR} kez farklı karıştırarak tekrarlıyoruz, böylece {CV_KAT * CV_TEKRAR} dış katman oluyor.",
        "Doldurma, ölçekleme, kodlama ve K seçimi yalnızca eğitim parçasında öğrenilir, test parçasına yalnızca uygulanır.",
    ], [("K'yi nasıl seçtiniz, test verisine bakmadan mı?", "Evet. Eğitim parçasını kendi içinde 5 parçaya bölüp K'yi orada seçtik, test parçası en sonda yalnızca ölçtü."),
        ("Bunu nereden doğrularım?", "İki adım adım düğmesi var: biri iç içe doğrulamanın tek katmanını, diğeri ön işlemeyi gerçek kodla çalıştırıp gösteriyor.")])
    return ana_bolum("s3", 3, "Dürüst ölçüm", "Test hastaları hiçbir aşamada öğrenmeye karışmadı.", f'<div class="kart">{sema()}</div>', maddeler, dugme, konusma, ekler)


def knn_ornek_gorsel():
    """4a: tek hasta ornegi, en yakin 5 komsu (gercek kayitlar) ve oy sonucu. Veriler izleri_hesapla'dan gelir."""
    m = IZ["_knn_gorsel"]
    _, ETIKET = veri_sozlugu()

    def goster(c, v):
        if v is None:
            return '<span class="eksik">eksik</span>'
        if c in ("sex", "cp"):
            return ETIKET[c][int(v)]
        return _say(v, 0)
    basliklar = ["", "Yaş", "Cinsiyet", "Göğüs ağrısı", "Kolesterol", "En yüksek kalp hızı", "Uzaklık", "Hastalık"]
    satirlar = [["<b>Yeni hasta</b>"] + [goster(c, m["hasta"][c]) for c in ("age", "sex", "cp", "chol", "thalach")] + ["-", '<span class="soluk">bilinmiyor</span>']]
    for i, k_ in enumerate(m["komsu"]):
        satirlar.append([f"Komşu {i + 1}"] + [goster(c, k_[c]) for c in ("age", "sex", "cp", "chol", "thalach")] + [tr(k_["uzaklik"], 2), _rozet(k_["etiket"])])
    kk, var = m["k"], m["var"]
    yok = kk - var
    pay = var / kk * 100
    karar = "Hastalık var" if m["tahmin"] else "Hastalık yok"
    gercek = "Hastalık var" if m["gercek"] else "Hastalık yok"
    dogru = "doğru" if m["tahmin"] == m["gercek"] else "yanlış"
    parcalar = []
    if var:
        parcalar.append(f'<div class="var" style="width:{pay:.2f}%">{var} Hastalık var</div>')
    if yok:
        parcalar.append(f'<div class="yok" style="width:{100 - pay:.2f}%">{yok} Hastalık yok</div>')
    return ('<div class="kart knn-ornek">'
            + _iz_tablo(basliklar, satirlar, vurgu=[0])
            + f'<p class="uyari-metin" style="margin:8px 0 4px">İlk 5 komşu gösteriliyor, oylamaya K = {kk} komşunun hepsi katılır. Değerler ham birimlerde, uzaklık ölçeklenmiş değerlerle hesaplanır.</p>'
            + f'<div class="dagilim oy">{"".join(parcalar)}</div>'
            + f'<p class="sonuc-cumle" style="margin:0">{kk} komşunun {var} tanesi Hastalık var, {yok} tanesi Hastalık yok dedi: çoğunluk oyu <b>{karar}</b>. Gerçek etiket: {gercek}, tahmin <b>{dogru}</b>.</p></div>')


def bolum_knn():
    """4a: K-NN nasil karar verir (tek hasta, komsular, oy)."""
    m = IZ["_knn_gorsel"]
    fk = kp_knn()
    iz_knn = parca.iz
    fs = kp_knn_sec()
    ekler = kod_pencere("k-knn", [("K-NN hattı: ön işleme ve en yakın K komşunun oyu. Ayarlar dışarıdan verilir, her katman kendi K değerini bu işleve verir.", fk),
                                  ("K, oy ağırlığı, uzaklık ölçüsü ve kodlama bu ızgarada denenir (defterden, hücre 12). Seçim iç içe doğrulamayla yapılır, anlatımı Bölüm 4b'de.", izgara_parcasi()),
                                  ("Paneldeki son modelin ayarları tüm veriyle seçildi, bu yüzden başarı kestirimi sayılmaz.", fs)], "K-NN kodu")
    dugme = pen_dugme("k-knn", "Kodu göster") + iz_dugme(iz_knn)
    maddeler = ["Eğitim aşaması yok: model yalnızca eğitim hastalarını saklar.",
                "Uzaklık ölçeklenmiş değerlerle ölçülür, kolesterol gibi büyük birimli bir ölçüm tek başına baskın olmasın diye.",
                f"Karar, en yakın K hastanın çoğunluk oyudur. K'nin kaç olacağı sonraki ekranda."]
    konusma = konusma_notu([
        "Bu ekranda tek bir hastayı K-NN'in gözünden izliyoruz. Önce hastanın değerleri, eğitimde öğrenilen aynı ölçekle ölçekleniyor.",
        f"Sonra eğitimdeki her hastaya uzaklığı ölçülüyor ve en yakın {m['k']} hasta seçiliyor. Tabloda ilk 5'ini görüyorsunuz, hepsi gerçek hasta kaydı.",
        f"Bu {m['k']} komşudan {m['var']} tanesi Hastalık var, {m['k'] - m['var']} tanesi Hastalık yok dedi. Çoğunluk oyu tahmin: {'Hastalık var' if m['tahmin'] else 'Hastalık yok'}. Gerçek etiket {'Hastalık var' if m['gercek'] else 'Hastalık yok'}, yani tahmin {'doğru' if m['tahmin'] == m['gercek'] else 'yanlış'}.",
        "Adım adım düğmesi aynı hastayı gerçek kodun içinden geçiriyor, her adımda hangi satırın ne ürettiğini ve kullandığı değerleri gösteriyor.",
    ], [("Neden bir formül yok da komşular oy veriyor?", "K-NN eğitimde formül öğrenmez, hastaları saklar. Karar anında en benzer hastalara bakar. Bu yüzden her tahmini gerçek hastalarla gösterebiliriz."),
        ("Uzaklığı nasıl ölçüyorsunuz?", f"Ön işlemeden çıkan sütunlarda, bu katmanın iç doğrulamasının seçtiği uzaklıkla ({m['metrik']}). Ölçekleme olmasaydı kolesterol gibi büyük birimli sütun uzaklığı tek başına belirlerdi.")])
    return ana_bolum("s4", 4, "K-NN: nasıl karar verir", "Yeni hastaya en çok benzeyen hastalara bakıp karar veriyor.", knn_ornek_gorsel(), maddeler, dugme, konusma, ekler)


def bolum_knn_k():
    """4b: K nasil secildi (ic ice dogrulama dagilimi)."""
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    SEC_K = csv_oku("sonuclar/knn/secilen_parametreler.csv")
    IC_ICE = csv_oku("sonuclar/knn/ic_ice_tablo.csv")
    dog, dstd = ort_std(IC_ICE, "dogruluk")
    knn, taban = float(TABLO["K-NN"]["dogruluk_ort"]), float(TABLO["Çoğunluk tabanı"]["dogruluk_ort"])
    if abs(dog - knn) > 1e-9:
        raise ValueError("ic_ice_tablo.csv ortalamasi karsilastirma tablosuyla tutmuyor")
    duy = float(TABLO["K-NN"]["duyarlilik_ort"])
    ks = [int(s["k"]) for s in SEC_K]
    farkli, medyan = len(set(ks)), float(np.median(ks))
    izgara, izozet = knn_izgarasi()
    n_komb = 1
    for v in izgara.values():
        n_komb *= len(v)
    kmin, kmax = izozet["n_neighbors"][0], izozet["n_neighbors"][-1]
    svg, sayac = sayac_svg(SEC_K, "k", range(kmin, kmax + 1), f"Seçilen K ({len(SEC_K)} dış katmanın her birinde)", son_k=KNN_SEC["k"],
                           son_metin=f"K={KNN_SEC['k']}: paneldeki son model, hiçbir katmanda seçilmedi")
    med_s = tr(medyan, 0) if medyan == int(medyan) else tr(medyan)
    gorsel = ('<div class="iki-oran"><div class="kart"><p class="tablo-baslik">Hangi K kaç kez seçildi</p>' + svg + '</div>'
              '<div class="sutun2">'
              f'<div class="sayi-kart sade"><div class="b">{yuzde(dog)}</div><div class="a">dış test doğruluğu, {len(IC_ICE)} katman ortalaması (std {yuzde(dstd)})</div></div>'
              f'<div class="sayi-kart sade"><div class="b">{farkli} farklı K</div><div class="a">seçildi: {min(ks)} ile {max(ks)} arası, medyan {med_s}. Tek bir K yok.</div></div>'
              '</div></div>')
    maddeler = [f"Her katmanda {n_komb} ayar iç doğrulamayla denendi (K {kmin} ile {kmax}, oy ağırlığı, uzaklık, kodlama), seçim yalnızca eğitim kısmında.",
                f"Seçilen K katmandan katmana değişti, bu seçimin test verisine bakmadığının işaretidir.",
                f"K={KNN_SEC['k']} yalnızca paneldeki son modelin ayarıdır, tüm veriyle seçildi, başarı kestirimi sayılmaz."]
    ekler = defter_pencere("d-knn", "Nerede denediniz? K-NN defteri",
                           [("02_knn", 12), ("02_knn", 13), ("02_knn", 3)],
                           [csv_blok("sonuclar/knn/secilen_parametreler.csv", "her dış katmanda iç döngünün seçtiği ayar", acik=True),
                            csv_blok("sonuclar/knn/ic_ice_tablo.csv", "her dış katmanın test kısmındaki sonuçlar", ["tekrar", "kat", "dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1", "dengeli_dogruluk", "roc_auc"])],
                           f"K=1 ile 20 arası her değer, iki oy ağırlığı, iki uzaklık ve iki kodlama ({n_komb} kombinasyon) her dış katmanın eğitim kısmında iç doğrulamayla denendi. Hücre 12 ızgarayı ve iç içe doğrulamayı, hücre 13 seçilen K'nin dağılımını gösterir. Hücre 3, K=1 ile 40 için tüm veriyle çizilen eğridir: yalnızca açıklama içindir ve iyimserdir, çünkü ayar tüm veriye bakılarak seçilir.")
    olc = {(s["kodlama"], s["olcekleme"], s["K"]): s for s in OLCEKLEME}
    ols, olsuz = olc[("onehot", "StandardScaler", "5")], olc[("onehot", "yok", "5")]
    arti = [("Eğitim aşaması yok ve dağılım varsayımı yapmaz.", "niteliksel"),
            ("Her tahmin, gerçek benzer hastalarla gösterilebilir.", "niteliksel"),
            (f"Çoğunluk tabanından anlamlı iyi: {yuzde(knn)} karşısında {yuzde(taban)}.", "ölçülen")]
    eksi = [(f"Ölçekleme kaldırılınca doğruluk {puan(abs(pm(ols['dogruluk'])[0] - pm(olsuz['dogruluk'])[0])).replace('+', '')} düşüyor (ölçekleme deneyi, K=5 sabit: {ek(yuzde(pm(ols['dogruluk'])[0]), 'den')} {ek(yuzde(pm(olsuz['dogruluk'])[0]), 'e')}).", "ölçülen"),
            ("Doğrulukta en iyi değil, ama fark gösterilemedi.", "ölçülen"),
            (f"Duyarlılık hedefi (%80) tutmadı: {yuzde(duy)}.", "ölçülen")]
    olcekleme_grafigi = grafik_karti("g_olcek", [
        {"ad": "Doğruluk", "maks": 1, "adet": 2, "bicim": "pct", "taban": None,
         "cumle": f"Ölçekleme deneyi, K=5 sabit, ayar aranmadan: ölçeksiz {yuzde(pm(olsuz['dogruluk'])[0])}, ölçekli {yuzde(pm(ols['dogruluk'])[0])}. Ana sonuç ({yuzde(dog)}) ayrı bir deneydir, orada K iç döngüde seçildi. K-NN uzaklığa dayanır, bu yüzden ölçekleme her katmanda eğitimden öğrenilir.",
         "satirlar": [{"ad": "Ölçeksiz", "sinif": "", "ort": pm(olsuz["dogruluk"])[0], "std": pm(olsuz["dogruluk"])[1]},
                      {"ad": "Ölçekli", "sinif": "knn", "ort": pm(ols["dogruluk"])[0], "std": pm(ols["dogruluk"])[1]}]}],
        ust_metin="Ayrı deney: K=5 sabit, ayar aranmadı (ana sonuç %s değil)" % yuzde(dog), kucuk=True, dar=True)
    ekler += pen_kutu("a-knn", "K-NN: artılar, eksiler ve ölçekleme", artieksi(arti, eksi) + '<div class="bosluk"></div>' + olcekleme_grafigi
                      + f'<p class="uyari-metin">Tüm veriyle çizilen K eğrisi iyimserdir, yalnızca açıklama içindir: <a href="#y2">Yedek 2</a>.</p>', genis=True)
    dugme = defter_dugme("d-knn") + pen_dugme("a-knn", "Ayrıntı")
    konusma = konusma_notu([
        "Asıl soru K kaç olsun. Biz tek bir K seçmedik: her dış katmanda K'yi yalnızca o katmanın eğitim kısmında iç doğrulamayla seçtik, sonra o katmanın hiç görmediği test kısmında ölçtük.",
        f"{len(SEC_K)} katmanda K {min(ks)} ile {max(ks)} arasında değişti, medyanı {med_s}. Test doğruluğu {yuzde(dog)} çıktı, standart sapma {yuzde(dstd)}.",
        f"K={KNN_SEC['k']} yalnızca paneldeki son modelin ayarı. Onu tüm veriyle seçtik, bu yüzden başarı kestirimi saymıyoruz.",
    ], [("Bütün K değerlerini denediniz mi, nerede, sonuç ne?", f"Evet. Her katmanda K {kmin} ile {kmax} arası, toplam {n_komb} ayar kombinasyonu denendi, kodu ve çıktısı 'Nerede denediniz?' düğmesinde. K 1 ile 40 genişletilmiş ızgara kontrol deneyinde (ayrı deney, Yedek 2) doğruluk {yuzde(float(next(s for s in csv_oku('sonuclar/kontrol/izgara_genis_ozet.csv') if s['model'] == 'knn' and s['metrik'] == 'dogruluk')['genis_ort']))} çıktı, fark anlamlı değil."),
        (f"K={KNN_SEC['k']} nereden çıktı?", f"Panelde tek bir model göstermek gerekiyordu. Tüm veride tekrarlı çapraz doğrulamada en iyi tek K {KNN_SEC['k']} çıktı. Bu seçim iyimser, o yüzden başarıyı iç içe doğrulamadan veriyoruz.")])
    return ana_bolum("s4b", 4, "K-NN: K nasıl seçildi", "K yalnızca eğitim kısmında seçildi, test kısmında ölçüldü: tek bir K yok.", gorsel, maddeler, dugme, konusma, ekler, grup="s4")


def bolum_kmeans():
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
    ari_anlam = "zayıf bir örtüşme" if ari < 0.3 else ("orta bir örtüşme" if ari < 0.6 else "güçlü bir örtüşme")
    p_cumle = f"p {tr(perm_p, 4)}: tesadüfle bu kadar örtüşme olasılığı {p_anlami(perm_p)}"
    pca_html, oranlar = pca_karti()
    k_dag = csv_oku("sonuclar/kmeans/k_egitimde_dagilim.csv")
    toplam = sum(int(s["katman_sayisi"]) for s in k_dag)
    cubuklar = "".join(f'<div class="km-sat"><span>K={s["secilen_k"]}</span><div class="km-iz"><div class="km-bar" style="width:{int(s["katman_sayisi"]) / toplam * 100:.1f}%"></div></div><b>{s["katman_sayisi"]} / {toplam}</b></div>' for s in k_dag)
    sag = ('<div class="sutun2">'
           f'<div class="kart"><p class="tablo-baslik">K eğitimde seçildi</p>{cubuklar}<p class="uyari-metin" style="margin:8px 0 0">{toplam} dış katmanın her birinde silhouette ile, yalnızca eğitim kısmında.</p></div>'
           f'<div class="sayi-kart sade"><div class="b">ARI {tr(ari, 4)}</div><div class="a">kümelerin gerçek etikete benzerliği: 0 tesadüf, 1 tam örtüşme, yani {ari_anlam}. {p_cumle}.</div></div>'
           '</div>')
    gorsel = f'<div class="iki-oran km-oran">{pca_html}{sag}</div>'
    maddeler = [f"K-Means etiketi hiç görmeden {N_HASTA} hastayı {KM_SEC['k']} kümeye ayırır (5 sürekli ölçüm).",
                f"Kümelerin hastalık oranı {yuzde(oranlar[1])} ve {yuzde(oranlar[0])}: ayrışıyorlar ama temiz ayrılmıyorlar.",
                f"Sınıflandırıcı olarak doğruluk {yuzde(float(km['dogruluk_ort']))}, K-NN'in {yuzde(knn_d)} değerinden anlamlı düşük. K-Means burada keşif aracıdır."]
    fk = kp_kmeans()
    iz_km = parca.iz
    fko = kp_kmeans_on()
    fks = kp_kmeans_sec()
    ekler = kod_pencere("k-kmeans", [("Hat yalnızca X ile kurulur, hastalık etiketi kümelemeye hiç girmez. K eğitimde seçilir, etiket yalnızca kümenin hastalık oranını hesaplamak için kullanılır.", fk),
                                     ("K-Means'in ön işlemesi: yalnızca 5 sürekli sütun, medyanla doldurulur ve ölçeklenir.", fko),
                                     ("K-Means ayarları ve her birinin gerekçesi kodda yazılı.", fks)], "K-Means kodu")
    ekler += defter_pencere("d-kmeans", "Nerede denediniz? K-Means defteri",
                            [("03_kmeans", 3), ("03_kmeans", 14)],
                            [csv_blok("sonuclar/kmeans/k_secimi_tablo.csv", "K=2 ile 10 için iç ölçütler (tüm veri)"),
                             csv_blok("sonuclar/kmeans/k_egitimde_dagilim.csv", "K eğitimde seçilince katman başına seçilen K", acik=True)],
                            "Hücre 3, K=2 ile 10 arasını iç ölçütlerle dener. Hücre 14, K'yi 50 dış katmanın her birinde eğitim kısmında seçtirip sınıflandırıcı olarak ölçer.")
    arti = [("Etiketsiz çalışır, hastaların kendiliğinden gruplanıp gruplanmadığını sorar.", "niteliksel"),
            (f"Tesadüften anlamlı yapı bulur: ARI {tr(ari, 4)} (0 tesadüf, 1 tam örtüşme), permütasyon p {tr(perm_p, 4)} (tesadüf olasılığı {p_anlami(perm_p)}).", "ölçülen"),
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
    ekler += pen_kutu("a-kmeans", "K-Means: artılar, eksiler ve K seçimi", artieksi(arti, eksi) + '<div class="bosluk"></div>' + k_grafigi, genis=True)
    dugme = pen_dugme("k-kmeans", "Kodu göster") + iz_dugme(iz_km) + defter_dugme("d-kmeans") + pen_dugme("a-kmeans", "Ayrıntı")
    konusma = konusma_notu([
        "K-Means etiketi hiç görmeden hastaları iki gruba ayırır. Sonra grupların gerçek hastalık oranına bakıyoruz.",
        f"Küme 1'de hastalık oranı {yuzde(oranlar[1])}, küme 2'de {yuzde(oranlar[0])}. Gruplar ayrışıyor ama temiz değil. ARI {tr(ari, 4)}: 0 tesadüf, 1 tam örtüşme demek, yani zayıf bir örtüşme. Permütasyon p {tr(perm_p, 4)}: tesadüfle bu kadar örtüşme olasılığı {p_anlami(perm_p)}, yani bu ayrışma tesadüf değil.",
        f"K'yi de eğitim kısmında seçtik: {toplam} katmanın {', '.join(s['katman_sayisi'] + ' tanesinde K=' + s['secilen_k'] for s in k_dag)} çıktı.",
        f"Sınıflandırıcı olarak kullanınca doğruluk {yuzde(float(km['dogruluk_ort']))}, K-NN'in {yuzde(knn_d)} değerinin anlamlı altında. Bu bir eksiklik değil bulgu: K-Means keşif aracı.",
    ], [("Neden K=2?", f"Etiket kullanmadan iç ölçüt silhouette K=2 ile 10 arasında en yüksek K={en_sil} için. Ama Davies-Bouldin K={en_db} diyor, yani seçim kesin değil, bunu açıkça söylüyoruz."),
        ("Neden yalnızca 5 sütun?", "K-Means ortalama ve uzaklıkla çalışır, ikili ve kategorik sütunlarda ortalama anlamsızdır. 25 sütunla da denedik, doğruluk arttı ama öklid uzaklığı ikili sütunlar için uygun olmadığından ana yapılandırma seçmedik.")])
    return ana_bolum("s5", 5, "K-Means", "K-Means hastaları etiketsiz gruplara ayırdı, gruplar hastalıkla yalnızca kısmen örtüşüyor.", gorsel, maddeler, dugme, konusma, ekler)


def bolum_kiyas():
    taban = TABLO["Çoğunluk tabanı"]
    fts, fl, fsv, frf, fiz = kp_taban(), kp_lr(), kp_svm(), kp_rf(), kp_izgara()
    ftt = kp_t_testi()
    ekler = kod_pencere("k-kiyas", [("Çoğunluk tabanı: hiçbir şey öğrenmez, alt çıtadır.", fts),
                                    ("Lojistik regresyon: her sütuna bir katsayı öğrenir.", fl),
                                    ("SVM: sınıfları en geniş boşlukla ayıran sınırı arar.", fsv),
                                    ("Random Forest: çok sayıda ağacın oyuyla karar verir.", frf),
                                    ("Her modelin ayarı yalnızca iç döngüde ve aynı iki kodlama seçeneğiyle seçilir. Izgara boyutları eşit değildir.", fiz),
                                    ("Modeller arasındaki farkın anlamlı olup olmadığı bu istatistik testiyle ölçülür.", ftt)], "Model hatları, ızgaralar ve istatistik testi")
    secim = ('<p class="defter-giris">Hangi modelin adım adım izini görmek istiyorsunuz? Dördü de aynı hastayı, aynı eğitim bölümüyle gösterir.</p>'
             '<div class="dugmeler">' + iz_dugme("taban", "Çoğunluk tabanı") + iz_dugme("lr", "Lojistik regresyon") + iz_dugme("svm", "SVM") + iz_dugme("rf", "Random Forest") + '</div>')
    ekler += pen_kutu("m-kiyas", "Adım adım: model seçin", secim)
    ekler += defter_pencere("d-kiyas", "Nerede denediniz? Model karşılaştırma defteri",
                            [("04_model_karsilastirma", 3), ("04_model_karsilastirma", 9), ("04_model_karsilastirma", 12)],
                            [csv_blok("sonuclar/karsilastirma/karsilastirma_tablo.csv", "tüm ölçütler", ["model", "dogruluk_ort", "dogruluk_std", "duyarlilik_ort", "duyarlilik_std", "dengeli_dogruluk_ort"], acik=True),
                             csv_blok("sonuclar/karsilastirma/eslestirilmis_test_tablo.csv", "her modelin K-NN'den farkı ve düzeltmeli p değeri", ["model", "metrik", "ortalama_fark", "p_holm", "sonuc"])],
                            "Hücre 3 lojistik regresyon, SVM, Random Forest ve çoğunluk tabanını iç içe doğrulamayla ölçer. Hücre 9 bütün modellerin birleşik tablosunu kurar. Hücre 12 her modelin K-NN'den farkını istatistik testiyle ve düzeltmeyle sınar.")
    ekler += pen_kutu("a-kiyas", "Kıyasın ayrıntısı",
                      f'<p class="kaynak">Kaynak: {gh_ad("sonuclar/karsilastirma/karsilastirma_tablo.csv")}. {N_HASTA} hasta, {CV_KAT * CV_TEKRAR} dış katman, tohum {TOHUM}. '
                      f'K-Means doğruluğu etiketsiz kümelerden hesaplanır: K eğitimde seçilince {yuzde(float(TABLO["K-Means (K eğitimde)"]["dogruluk_ort"]))}, K=2 sabit alınınca {yuzde(float(TABLO["K-Means (K sabit)"]["dogruluk_ort"]))}.</p>'
                      '<p class="alt">p değeri, görülen farkın şansla oluşma olasılığıdır. 0,05 altı "anlamlı fark", üstü "fark gösterilemedi" demektir, "eşdeğer" demek değildir.</p>'
                      + csv_blok("sonuclar/karsilastirma/karsilastirma_tablo.csv", "tüm ölçütler", ["model", "dogruluk_ort", "dogruluk_std", "duyarlilik_ort", "duyarlilik_std", "dengeli_dogruluk_ort"], acik=True), genis=True)
    dugme = pen_dugme("k-kiyas", "Kodu göster") + pen_dugme("m-kiyas", "Adım adım çalıştır") + defter_dugme("d-kiyas") + pen_dugme("a-kiyas", "Ayrıntı")
    knn_d = float(TABLO["K-NN"]["dogruluk_ort"])
    en_kucuk_p = min(holm_p(m, "dogruluk") for m in RAKIPLER)
    maddeler = [f"Aynı veri, aynı {CV_KAT * CV_TEKRAR} dış bölme: her modelin ayarı yalnızca iç döngüde, eğitim kısmında seçildi.",
                "p değeri, görülen farkın şansla oluşma olasılığıdır. 0,05'in üstü \"fark gösterilemedi\" demektir, \"eşdeğer\" demek değildir.",
                "K-NN çoğunluk tabanından açıkça iyi, ama hiçbir model %80 duyarlılık hedefine ulaşamadı."]
    konusma = konusma_notu([
        "Aynı veri, aynı bölmeler, her modelde ayar yalnızca iç döngüde: altı modeli tek grafikte karşılaştırıyoruz.",
        f"K-NN doğrulukta {yuzde(knn_d)} ile çoğunluk tabanının ({yuzde(float(taban['dogruluk_ort']))}) açıkça üstünde.",
        "Lojistik regresyon, Random Forest ve SVM ile arasındaki fark düzeltmeli karşılaştırmada anlamlı çıkmadı. p değeri farkın şansla oluşma olasılığıdır, büyükse fark gösterilemedi demektir. Bu eşdeğer oldukları anlamına gelmez.",
        "Duyarlılık sekmesinde hiçbir model %80 hedefine ulaşamadı, bunu da saklamıyoruz.",
    ], [("K-NN neden avantajlı değil?", "Doğrulukta avantajı yok. Avantajı her tahminin gerçek benzer hastalarla açıklanabilmesi."),
        ("Adım adım düğmesinde ne görüyorum?", "Seçtiğiniz modelin kodunu, aynı hasta için eğitimde öğrendiklerini ve kararını.")])
    return ana_bolum("s6", 6, "Kıyas", "K-NN diğerlerinden iyi çıkmadı ama çoğunluk tahmininden açıkça iyi.",
                     grafik_karti("g5", karsilastirma_grafigi(), kucuk=True), maddeler, dugme, konusma, ekler)


def bolum_sade():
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
    knn_ref, km_ref = knn_satir[0], km_satir[0]
    fk = [(fark(s), s) for s in knn_satir if fark(s) is not None]
    en_iyi, en_kotu = max(fk, key=lambda t: t[0]), min(fk, key=lambda t: t[0])
    km_fk = [(fark(s), s) for s in km_satir if fark(s) is not None]
    km_25 = [t for t in km_fk if "25" in t[1]["yapilandirma"]][0]
    km_pca = [t for t in km_fk if "PCA" in t[1]["yapilandirma"]]
    # Ana grafikte gosterilen K-NN satirlari kurala gore secilir: tam sutun + en iyi + en kotu + her ailenin (SelectKBest, PCA) ortanca satiri.
    def ortanca(aile):
        sirali = sorted([t for t in fk if t[1]["yapilandirma"].startswith(aile) and t[1] is not en_iyi[1] and t[1] is not en_kotu[1]], key=lambda t: t[0])
        return sirali[len(sirali) // 2][1]
    temsil = [ortanca("SelectKBest"), ortanca("PCA")]
    ana_set = {knn_ref["yapilandirma"], en_iyi[1]["yapilandirma"], en_kotu[1]["yapilandirma"]} | {t["yapilandirma"] for t in temsil}
    ana_goster = [s["yapilandirma"] for s in knn_satir if s["yapilandirma"] in ana_set]
    cumle_knn = (f"<b>Kazanç gösterilemedi.</b> Ayrı deney (K=5 sabit, ayarsız), ana sonuç {yuzde(float(TABLO['K-NN']['dogruluk_ort']))} değil. En iyi fark {puan(en_iyi[0])} ({en_iyi[1]['yapilandirma']}, Holm p {en_iyi[1]['p_holm']}), en kötüsü {puan(en_kotu[0])} ({en_kotu[1]['yapilandirma']}, Holm p {en_kotu[1]['p_holm']}). "
                 f"Gösterilen: tam, en iyi, en kötü ve her yöntemin ortanca satırı. {len(knn_satir)} denemenin tamamı Ayrıntı'da.")
    cumle_km = (f"PCA ile fark {puan(km_pca[0][0])} ve {puan(km_pca[1][0])} (Holm p {km_pca[0][1]['p_holm']}), yani kazanç gösterilemedi. "
                f"Tüm 25 sütunla doğruluk {puan(km_25[0])} arttı (Holm p {km_25[1]['p_holm']}), ancak öklid mesafesi ikili sütunlar için uygun olmadığından ana yapılandırma seçilmedi.")

    def graf(kimlik, knn_goster):
        return grafik_karti(kimlik, [
            {"ad": "K-NN", "maks": 1, "bicim": "pct", "taban": {"deger": pm(knn_ref["dogruluk"])[0], "ad": "tüm sütunlar, K=5 sabit"},
             "cumle": cumle_knn, "satirlar": satirlar(knn_satir, knn_ref["yapilandirma"], knn_goster)},
            {"ad": "K-Means", "maks": 1, "bicim": "pct", "taban": {"deger": pm(km_ref["dogruluk"])[0], "ad": "ana yapılandırma"},
             "cumle": cumle_km, "satirlar": satirlar(km_satir, km_ref["yapilandirma"])}],
            ust_metin="Sadeleştirme deneyi: doğruluk, çizgi bir standart sapma aralığı", kucuk=True)
    fs = kp_sade()
    iz_s = parca.iz
    fsk = kp_sade_kmeans()
    ekler = kod_pencere("k-sade", [("K-NN hattının içinde özellik seçimi ve PCA: her katmanda yalnızca eğitimden öğrenir.", fs),
                                   ("K-Means hattında yalnızca PCA sadeleştirmesi desteklenir.", fsk)], "Sadeleştirme kodu")
    ekler += defter_pencere("d-sade", "Nerede denediniz? Sadeleştirme kontrolü",
                            [("02_knn", 20), ("02_knn", 21), ("03_kmeans", 18)],
                            [csv_blok("sonuclar/knn/sadelestirme_tablo.csv", "K-NN: tam sütun, özellik seçimi ve PCA. K=5 sabit ayarsız satırlar sadeleştirme deneyidir. secilen: k=17 satırları paneldeki son modelin tüm veriyle seçilmiş ayarıdır, iyimserdir ve ana sonuç değildir", ["taban", "yontem", "dogruluk", "dogruluk_std", "duyarlilik", "dogruluk_p_holm"]),
                             csv_blok("sonuclar/kmeans/sadelestirme_tablo.csv", "K-Means: 5 sürekli sütun, 25 sütun ve PCA", ["yapilandirma", "sutun_sayisi", "ari", "tahmin_dogruluk", "p_Holm"])],
                            "02_knn hücre 20 tam sütunlu K-NN'i özellik seçimi ve PCA ile karşılaştırır, hücre 21 aynı karşılaştırmayı seçilmiş ayarla tekrarlar. 03_kmeans hücre 18 K-Means için 5 sürekli sütun, 25 sütun ve PCA'yı dener.")
    ekler += pen_kutu("a-sade", "Sadeleştirmenin tamamı", graf("g_sade_tam", None) + kaynak_satiri("sonuclar/sentez/sadelestirme_ozet_tablo.csv",
                      ek=f"K-NN satırları ayarsız tabana (K=5, one-hot) göredir, grafikte dosyadaki {len(SADE_OZET)} satırın hepsi var. Holm düzeltmesi 14 karşılaştırma içindir."), genis=True)
    dugme = pen_dugme("k-sade", "Kodu göster") + iz_dugme(iz_s) + defter_dugme("d-sade") + pen_dugme("a-sade", "Ayrıntı")
    maddeler = [f"Cleveland yalnızca {N_OZELLIK} özellikli (kodlanınca 25 sütun), yani düşük boyutlu. Yine de özellik seçimi ve PCA ile denendi.",
                f"K-NN'de en iyi fark {puan(en_iyi[0])} ve anlamlı değil: özellik seçimi ve PCA doğruluğu artırmadı.",
                f"K-Means'te 25 sütun doğruluğu {puan(km_25[0])} artırdı, ama öklid uzaklığı ikili sütunlara uygun değil, ana yapılandırmaya alınmadı."]
    konusma = konusma_notu([
        "Boyut laneti açısından Cleveland zaten düşük boyutlu, yine de özellik seçimi ve PCA denendi.",
        f"K-NN'de en iyi fark {puan(en_iyi[0])} ve anlamlı değil. Kazanç gösterilemedi, sütun azaltmak sonucu iyileştirmedi.",
        f"K-Means'te PCA ile de fark yok. Tüm 25 sütunla doğruluk {puan(km_25[0])} arttı, ama öklid uzaklığı ikili sütunlar için uygun olmadığından bunu ana yapılandırma yapmadık.",
    ], [("Neden sadeleştirmediniz?", "Kazanç gösterilemedi, sütun azaltmak sonucu iyileştirmedi, sade kalmak daha savunulabilir."),
        ("Özellik seçimi test verisine bakmıyor mu?", "Hayır. Seçim hattın içinde ve her katmanda yalnızca eğitim bölümünden yapılır. Adım adım düğmesi bunu gerçek kodla gösteriyor.")])
    return ana_bolum("s7", 7, "Sadeleştirme", "Özellik azaltmak bu veride sonucu iyileştirmedi.", graf("g_sade", ana_goster), maddeler, dugme, konusma, ekler)


def bolum_panel():
    from kaynak.knn import SECILEN_PARAMETRELER as KNN_SEC
    komut = ".venv/bin/streamlit run panel/app.py"
    gorsel = ('<div class="kart panel-kart"><div class="panel-sol"><h4>Panel ne yapıyor</h4>'
              '<p>Hasta bilgileri elle girilir, dört yöntem (K-NN, lojistik regresyon, Random Forest, SVM) tahmini ve nedenini gösterir. K-NN seçiliyken en yakın hastalar tabloda görünür.</p>'
              '<p class="uyari-metin" style="margin:0">Panelde gösterilen tahmin başarı kestirimi değildir. Modeller yalnızca tahmin göstermek için tüm veride eğitilir.</p></div>'
              '<div class="panel-sag komut-kart"><h4>Çevrimiçi aç</h4>'
              f'<p style="margin-top:12px"><a class="dugme birincil" href="{PANEL_ADRESI}" target="_blank" rel="noopener">Paneli çevrimiçi aç</a></p>'
              '<p class="alt">Ücretsiz sunucu uykudaysa ilk açılış bir dakika kadar sürebilir.</p>'
              '<h4 style="margin-top:12px">Yerelde başlat (internetsiz sunum)</h4>'
              f'<div class="kopya-satir"><code class="komut" id="komut-panel">{komut}</code><button class="dugme" data-kopyala="komut-panel">Kopyala</button></div>'
              '<p style="margin:12px 0 0"><a class="dugme" href="http://localhost:8501" target="_blank" rel="noopener">http://localhost:8501 adresini aç</a></p></div></div>')
    fp, fm = kp_panel(), kp_panel_model()
    ekler = kod_pencere("k-panel", [("Panel, girilen hastayı eğitimdeki aynı ön işlemeden geçirir ve en yakın K hastayı bulur. Sonuç kartındaki N içinden M oyu ve komşu tablosu buradan gelir.", fp),
                                    ("Panelin modeli tüm veriyle bir kez eğitilir. Bu yalnızca tahmin göstermek içindir, başarı ölçümü değildir.", fm)], "Panelin tahmin ve komşu kodu")
    dugme = pen_dugme("k-panel", "Kodu göster")
    maddeler = ["Aynı K-NN modeli, değerleri girilen bir hasta için en yakın hastalarıyla birlikte canlı gösterilir.",
                f"Panelde tek model gerekir: K={KNN_SEC['k']}, tüm veriyle seçildi. Başarı kestirimi iç içe doğrulamadan gelir."]
    konusma = konusma_notu([
        "Şimdiye kadar anlattığım modeli bir panelde canlı gösteriyorum.",
        "Hasta değerlerini giriyorum, panel dört yöntemin tahminini ve nedenini veriyor. K-NN seçiliyken en yakın hastalar tabloda çıkıyor.",
        "Panelin modeli tüm veriyle eğitildi. Bu yalnızca tahmin göstermek için, başarı ölçümü değil. Başarıyı Bölüm 4 ve 6'daki iç içe doğrulamadan okuyoruz.",
        "Eğitim amaçlıdır, doktor yerine geçmez. Panelde de aynı uyarı var.",
    ], [(f"Panelde K neden {KNN_SEC['k']}?", f"Panelde tek model göstermek gerekiyordu. Tüm veride tekrarlı çapraz doğrulamada en iyi tek K {KNN_SEC['k']} çıktı. Bu seçim iyimser, o yüzden başarıyı panelden değil iç içe doğrulamadan veriyoruz."),
        ("Panel açılmazsa?", "Çevrimiçi sürüm uykudaysa ilk açılış bir dakika sürebilir. İnternetsiz sunumda yerelde başlatma komutu var.")])
    return ana_bolum("s8", 8, "Panel", "Aynı model panelde, en yakın komşularıyla birlikte canlı gösterilir.", gorsel, maddeler, dugme, konusma, ekler, sinif="orta")


def bolum_sonuc():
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
    cevap = ('<div class="izgara u3 cevaplar">'
             '<div class="kart"><b>Neden K-NN ve K-Means?</b><br>K-NN kararı gerçek benzer hastalarla gösterir, K-Means etiketsiz keşif aracıdır.</div>'
             '<div class="kart"><b>Avantajlı mı?</b><br>Doğrulukta değil. K-NN taban modelden iyi, rakiplerden farkı gösterilemedi.</div>'
             '<div class="kart"><b>Sadeleştirme?</b><br>Kazanç gösterilemedi. Cleveland zaten düşük boyutlu.</div></div>')
    gorsel = (cevap + f'<div class="iki sonuc-iki">{kart("K-NN", knn_arti, knn_eksi)}{kart("K-Means", km_arti, km_eksi)}</div>'
              + f'<p class="uyari-metin" style="margin:12px 0 0">Sınır: tek veri seti ({N_HASTA} hasta), test gücü düşük, dış doğrulama yapılmadı. "Fark gösterilemedi" eşdeğer demek değildir.</p>')
    konusma = konusma_notu([
        "Üç araştırma sorusunun cevabı şu. Neden K-NN ve K-Means: K-NN kararı gerçek benzer hastalarla gösteriyor, K-Means etiketsiz keşif aracı.",
        "Avantajlı mı: doğrulukta değil. K-NN çoğunluk tabanından açıkça iyi, ama lojistik regresyon, Random Forest ve SVM'den farkı gösterilemedi. Avantajı açıklanabilirlik.",
        "Sadeleştirme: kazanç gösterilemedi. Cleveland zaten düşük boyutlu, sade kalmak daha savunulabilir.",
        f"Sınırımız da açık: tek veri seti, {N_HASTA} hasta ve dış doğrulama yok. 'Fark gösterilemedi' eşdeğer demek değildir. Eğitim amaçlıdır, doktor yerine geçmez.",
    ], [("Bu sonuç başka veride de geçerli mi?", "Bilmiyoruz. Yalnızca Cleveland'da ölçtük, dış doğrulama yapmadık. Bunu sınır olarak yazıyoruz."),
        ("K-NN'i neden önerirsiniz?", "Doğruluk için değil, her tahminin gerçek benzer hastalarla açıklanabilmesi için. Doğruluk gerekiyorsa rakipler en az onun kadar iyi.")])
    return ana_bolum("s9", 9, "Sonuç", "Avantaj doğrulukta değil, açıklanabilirlikte.", gorsel, (), "", konusma, "", sinif="orta")


# --------------------------------------------------------------------------
# Yedek bolumler: kaydirirken gorunmez, yalnizca ustteki Yedek listesinden acilir
# --------------------------------------------------------------------------
def yedek_bolum(kimlik, etiket, iddia, icerik, geri, dugmeler="", ekler=""):
    dugme = f'<div class="dugmeler">{dugmeler}</div>' if dugmeler else ""
    return (f'<section class="bolum yedek" id="{kimlik}" data-geri="{geri}" hidden><div class="kapsayici">'
            f'<div class="yedek-ust"><div class="etiket">{etiket}</div><button class="dugme yedek-kapat" data-geri="{geri}">Kapat</button></div>'
            f'<h2 class="iddia">{iddia}</h2>{icerik}{dugme}{ekler}</div></section>')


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
                 + "Farklar düzeltmeli karşılaştırmada anlamlı değil, fark gösterilemedi.")
        olcutler.append({"ad": ad, "maks": 1, "bicim": "pct", "satirlar": satirlar_, "cumle": cumle,
                         "taban": {"deger": HEDEF_DUYARLILIK, "ad": "hedef %80"}})
    j = [float(s["jaccard"]) for s in ORTUSME]
    icerik = (
        '<p class="alt">Eşiği değiştirmek duyarlılığı biraz artırır, ama bedeli özgüllüktür ve hedef yine tutmaz.</p>'
        + grafik_karti("g_y1", olcutler, kucuk=True)
        + f'<div class="izgara u2" style="margin-top:24px"><div class="sayi-kart"><div class="b">%{round(min(j) * 100)} ile %{round(max(j) * 100)}</div><div class="a">dört modelin yanlış yaptığı hastaların örtüşmesi (Jaccard), hatalar ortaktır</div></div>'
        '<div class="sayi-kart"><div class="b">0,5</div><div class="a">panelin kullandığı varsayılan eşik, çünkü eşik ayarı hedefi kurtarmadı</div></div></div>'
        + kaynak_satiri("sonuclar/hata_analizi/esik_ozet_tablo.csv", "sonuclar/hata_analizi/hata_ortusme_tablo.csv"))
    fe = kp_esik()
    iz_e = parca.iz
    ekler = kod_pencere("k-y1", [("Eşik yalnızca eğitim bölümünün iç skorlarından seçilir, dış test kısmı seçime girmez.", fe)], "Eşik seçimi")
    ekler += defter_pencere("d-y1", "Nerede denediniz? Eşik ve hata analizi defteri",
                            [("05_hata_analizi", 3), ("05_hata_analizi", 6)],
                            [csv_blok("sonuclar/hata_analizi/esik_ozet_tablo.csv", "her model ve eşik kuralı için ölçütler (eşik değiştiği için doğruluk ana sonuçtan farklıdır)", ["model", "kural", "duyarlilik_ort", "ozgulluk_ort", "dogruluk_ort", "esik_ort", "hedefe_ulasan_katman"], acik=True)],
                            "Hücre 3 her modelde 50 dış katmanın her birinde eşiği iç içe seçer. Hücre 6 varsayılan, K1 ve K2 eşiklerinin dış test sonuçlarını karşılaştırır.")
    dugme = pen_dugme("k-y1", "Kodu göster") + iz_dugme(iz_e) + defter_dugme("d-y1")
    return yedek_bolum("y1", "Y1 Eşik ve hata analizi", "Karar eşiğini değiştirmek duyarlılığı artırır ama hedef yine tutmaz.", icerik, "s6", dugme, ekler)


def k_egrisi_karti():
    egri_svg, egri_ozet = k_egrisi_svg()
    return (f'<div class="kart egri"><p class="tablo-baslik">K değerine göre doğruluk (tüm veri, yalnızca açıklama)</p>{egri_svg}'
            f'<p class="sonuc-cumle" style="margin-top:8px">{egri_ozet} '
            'Bu eğri iyimserdir, çünkü ayarlar tüm veriye bakılarak seçildi. Gerçek başarı kestirimi Bölüm 4b\'deki iç içe doğrulamadır.</p></div>')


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
    pencereler = [
        ("d-y2-izgara", "Genişletilmiş ızgara", "Nerede denediniz? Genişletilmiş ızgara", [("06_kontrol_deneyleri", i) for i in (6, 7, 8, 9, 10)],
         [csv_blok("sonuclar/kontrol/izgara_genis_ozet.csv", "ana ızgara ile genişletilmiş ızgara", ["model", "metrik", "ana_ort", "genis_ort", "fark", "p_ham"], acik=True),
          csv_blok("sonuclar/kontrol/izgara_genis_secilen_knn.csv", "genişletilmiş ızgarada K-NN için her katmanda seçilen ayar")],
         "Hücre 6 ile 10 genişletilmiş ızgarayı kurar, çalıştırır ve ana sonuçla karşılaştırır: K-NN için K 1 ile 40, lojistik regresyon için alpha 0,0003 ile 1000, SVM için C ve gamma aralıkları."),
        ("d-y2-rf", "Random Forest ağaç sayısı", "Nerede denediniz? Random Forest ağaç sayısı", [("06_kontrol_deneyleri", 12), ("06_kontrol_deneyleri", 13)],
         [csv_blok("sonuclar/kontrol/rf_agac_tablo.csv", "100, 300 ve 500 ağaç", acik=True)], "Ağaç sayısı 100, 300 ve 500 ile iç içe doğrulamada denendi."),
        ("d-y2-tohum", "Tohum", "Nerede denediniz? Tohum kontrolü", [("06_kontrol_deneyleri", i) for i in (15, 16, 17)],
         [csv_blok("sonuclar/kontrol/tohum_tablo.csv", "tohum 0, 1, 2 ve 42", ["tohum", "model", "dogruluk_ort", "dogruluk_std", "duyarlilik_ort", "dengeli_dogruluk_ort"], acik=True)],
         "Bütün modeller dört tohumla (0, 1, 2 ve 42) yeniden ölçüldü. Hücre 17 her tohumda K-NN'e karşı fark testini yapar."),
        ("d-y2-ninit", "K-Means başlangıç sayısı", "Nerede denediniz? K-Means başlangıç sayısı", [("06_kontrol_deneyleri", 19)],
         [csv_blok("sonuclar/kontrol/kmeans_ninit_tablo.csv", "n_init 1, 10, 20 ve 50", acik=True)], "K-Means başlangıç sayısı (n_init) 1, 10, 20 ve 50 ile denendi."),
        ("d-y2-beraberlik", "Çift K beraberliği", "Nerede denediniz? K-NN oy beraberliği", [("06_kontrol_deneyleri", 21)],
         [csv_blok("sonuclar/kontrol/knn_beraberlik_tablo.csv", "çift K ile oy eşitliği", acik=True)], "Çift K değerlerinde oyların eşit çıkma oranı ölçüldü. Ana yapılandırmanın K değeri tek olduğu için beraberlik yoktur."),
        ("d-y2-egri", "K eğrisi (tüm veri)", "Nerede denediniz? K eğrisi, tüm veri", [("02_knn", 3)],
         [], "K=1 ile 40 için tüm veriyle çizilen eğri. Yalnızca açıklama içindir ve iyimserdir, çünkü ayar tüm veriye bakılarak seçilir. Başarı kestirimi Bölüm 4b'deki iç içe doğrulamadır."),
    ]
    ekler = "".join(defter_pencere(k, b, h, c, g) for k, _, b, h, c, g in pencereler)
    dugme = "".join(pen_dugme(k, e) for k, e, *_ in pencereler)
    icerik = (
        '<p class="alt">"Başka değerler denediniz mi" sorusuna cevap: genişletilmiş ızgara, dört tohum, ağaç sayısı ve başlangıç sayısı. Ana sonuç değişmedi. Her kontrolün kodu ve çıktısı aşağıdaki düğmelerde.</p>'
        '<div class="iki"><div class="kart tablo-kart"><p class="tablo-baslik">Tohum (doğruluk)</p>'
        + tablo(["Model", "0", "1", "2", "42", "Aralık"], t_satir, sag=(1, 2, 3, 4, 5)) + '</div>'
        '<div class="kart tablo-kart"><p class="tablo-baslik">Genişletilmiş ızgara (doğruluk)</p>'
        + tablo(["Model", "Ana", "Geniş", "Fark", "p"], g_satir, sag=(1, 2, 3, 4)) + '</div></div>'
        '<div class="iki" style="margin-top:24px"><div class="kart tablo-kart"><p class="tablo-baslik">Random Forest ağaç sayısı</p>'
        + tablo(["Ağaç", "Doğruluk", "300'e göre"], rf_satir, sag=(1, 2)) + '</div>'
        '<div class="kart tablo-kart"><p class="tablo-baslik">K-Means başlangıç sayısı</p>'
        + tablo(["Başlangıç", "Doğruluk", "Silhouette"], ni_satir, sag=(1, 2)) + '</div></div>'
        '<p class="sonuc-cumle"><b>Ana sonuç değişmedi.</b> Genişletilmiş ızgarada hiçbir modelde anlamlı fark çıkmadı.</p>'
        + '<div class="bosluk"></div>' + k_egrisi_karti() + '<div class="bosluk"></div>'
        + kaynak_satiri("sonuclar/kontrol/tohum_tablo.csv", "izgara_genis_ozet.csv", "rf_agac_tablo.csv", "kmeans_ninit_tablo.csv"))
    return yedek_bolum("y2", "Y2 Her değeri denediniz mi", "Kontrol deneyleri seçimlerimizin sonucu değiştirmediğini gösteriyor.", icerik, "s5", dugme, ekler)


def yedek_y3():
    req = DOSYALAR["requirements.txt"]
    ana = [s for s in req if s.split("==")[0] in ("numpy", "pandas", "scipy", "scikit-learn", "streamlit")]
    adimlar = ('<ol class="adimlar"><li><span>Sürümleri kur: <code>.venv/bin/pip install -r requirements.txt</code></span></li>'
               '<li><span>Defterleri yeniden çalıştır ve sonuç dosyalarını karşılaştır.</span></li></ol>')
    icerik = (
        f'<p class="alt">Sürümler tek tek sabitlendi ({bag("requirements.txt", 1, len(req), etiket="requirements.txt")}) ve sonucu etkileyen her varsayılan kodda açık yazıldı, kütüphane varsayılanına güvenilmez.</p>'
        '<div class="izgara u2"><div class="kart tablo-kart"><p class="tablo-baslik">Bazı sabit sürümler</p>'
        + tablo(["Paket", "Sürüm"], [[s.split("==")[0], s.split("==")[1]] for s in ana]) + '</div>'
        '<div class="kart"><p class="tablo-baslik">Sürüm değişirse ne yapılır</p>' + adimlar + "</div></div>"
        + kaynak_satiri("requirements.txt"))
    ekler = kod_pencere("k-y3", [("Sürümler tek tek sabitlendi (==), aralık verilmedi.", kp_requirements()),
                                 ("K-Means'in sonucu etkileyen her ayarı açık yazılı.", kp_y3_kmeans()),
                                 ("Diğer modellerde de sınıf ağırlığı, çözücü, tohum ve ağaç sayısı açık yazılı.", kp_y3_modeller())], "Sabitlenen sürümler ve açık ayarlar")
    return yedek_bolum("y3", "Y3 Sürüm artarsa bozulur mu", "Sürümler sabitlendi ve sonucu etkileyen ayarlar kodda açık yazıldı.", icerik, "s9", pen_dugme("k-y3", "Kodu göster"), ekler)


# --------------------------------------------------------------------------
# Kaynak kod (en altta, secilmis parcalar)
# --------------------------------------------------------------------------
GOREVLER = {
    "kaynak/veri.py": "Veriyi okur ve sızıntısız ön işleme hattını kurar.",
    "kaynak/degerlendirme.py": "Çapraz doğrulama, iç içe seçim ve eşik.",
    "kaynak/knn.py": "K-NN hattı, sadeleştirme ve paneldeki son modelin ayarları.",
    "kaynak/kmeans.py": "K-Means hattı, K seçimi ve küme etiketi.",
    "kaynak/modeller.py": "Karşılaştırılan diğer modeller ve ayar ızgaraları.",
}

KAYNAK_OGELERI = [
    ("kaynak/veri.py", "yukle_veri", "Ham veriyi okur, hedefi iki sınıfa çevirir.", kp_veri),
    ("kaynak/veri.py", "onisleme_hatti", "Doldurma, ölçekleme ve kodlamayı tek hatta toplar.", kp_onisleme),
    ("kaynak/degerlendirme.py", "capraz_dogrulama_katmanlari", "Tüm modeller için aynı 50 dış bölmeyi üretir.", kp_katman),
    ("kaynak/degerlendirme.py", "ic_ice_capraz_dogrula", "Ayarı (K dahil) iç döngüde seçer, dış test bölümünü yalnızca ölçmek için kullanır.", kp_icice),
    ("kaynak/degerlendirme.py", "esik_sec, katman_isle", "Karar eşiğini yalnızca eğitim bölümünden seçer.", kp_esik),
    ("kaynak/knn.py", "knn_hatti", "Ön işlemeyi ve en yakın komşu oyunu tek hatta kurar.", kp_knn),
    ("kaynak/knn.py", "sadeleştirme dalı", "Özellik seçimi ve PCA, hattın içinde.", kp_sade),
    ("kaynak/knn.py", "SECILEN_PARAMETRELER", "Paneldeki son modelin ayarları, tüm veride seçildi.", kp_knn_sec),
    ("kaynak/kmeans.py", "kmeans_hatti, KumeEtiketSiniflandirici", "Etiket görmeden kümeler, K'yi eğitimde seçer, kümeye etiket verir.", kp_kmeans),
    ("kaynak/kmeans.py", "SECILEN_PARAMETRELER", "K-Means ayarları ve gerekçeleri.", kp_kmeans_sec),
    ("kaynak/modeller.py", "IZGARALAR", "Her modelin iç döngüde denenen ayarları.", kp_izgara),
    ("kaynak/modeller.py", "taban_hatti", "Her hastaya çoğunluk sınıfını söyleyen alt çıta.", kp_taban),
    ("kaynak/modeller.py", "lr_hatti", "Lojistik regresyon: katsayıların toplamıyla karar verir.", kp_lr),
    ("kaynak/modeller.py", "svm_hatti", "SVM: sınıfları en geniş boşlukla ayıran sınırı arar.", kp_svm),
    ("kaynak/modeller.py", "rf_hatti", "Random Forest: çok sayıda ağacın oyuyla karar verir.", kp_rf),
]


def bolum_kod():
    gruplar, onceki = "", None
    for dosya, ad, gorev, kurucu in KAYNAK_OGELERI:
        if dosya != onceki:
            gruplar += (f'<div class="dosya-bas"><b>{bag(dosya, etiket=dosya)}</b><span>{GOREVLER[dosya]}</span>{gh_dugme(dosya)}</div>')
            onceki = dosya
        figur = kurucu()
        a, b = parca.son
        gruplar += (f'<div class="ac oge"><div class="oge-ust"><div class="oge-ad"><code>{ad}</code><span>{gorev}</span></div>'
                    f'<div class="oge-dugmeler">{ac_dugme("Kodu göster", "Kodu gizle")}{iz_dugme(parca.iz)}{bag(dosya, a, b, etiket="Pencerede aç").replace(chr(34) + "kb" + chr(34), chr(34) + "kb dugme-kb" + chr(34))}{gh_dugme(dosya, a, b)}</div></div>'
                    f'<div class="ac-kutu"><div class="ac-ic">{figur}</div></div></div>')
    return (f'<section class="bolum yedek kodlu" id="kod" data-ad="Kaynak kod" hidden><div class="kapsayici">'
            f'<div class="yedek-ust"><div class="etiket">Kaynak kod</div><button class="dugme yedek-kapat" id="kod-kapat">Kapat</button></div>'
            f'<h2 class="iddia">Projenin temel kod parçaları, dosyalara göre.</h2>{gruplar}</div></section>')


def sayfa():
    global IZ
    IZ = izleri_hesapla()
    ana = [("s1", "1", "Giriş"), ("s2", "2", "Veri"), ("s3", "3", "Ölçüm"), ("s4", "4", "K-NN"), ("s5", "5", "K-Means"), ("s6", "6", "Kıyas"),
           ("s7", "7", "Sadeleştirme"), ("s8", "8", "Panel"), ("s9", "9", "Sonuç")]
    yedekler = [("y1", "Y1", "Eşik ve hata analizi"), ("y2", "Y2", "Her değeri denediniz mi"), ("y3", "Y3", "Sürüm artarsa bozulur mu")]
    menu = "".join(f'<a href="#{k}" data-b="{k}" title="{ad}"><b>{n}</b><span class="ad">{ad}</span></a>' for k, n, ad in ana)
    menu += '<a class="ek" href="#kod" data-kod="1">Kaynak</a>'
    yedek_menu = "".join(f'<a href="#{k}" data-yedek="{k}"><b>{n}</b>{ad}</a>' for k, n, ad in yedekler)
    nokta_listesi = ana[:4] + [("s4b", "4", "K-NN, K seçimi")] + ana[4:]
    noktalar = "".join(f'<a href="#{k}" data-b="{k}" data-ad="{n} {ad}" aria-label="{ad}"><i></i></a>' for k, n, ad in nokta_listesi)
    govdeler = [bolum1(), bolum_veri(), bolum_olcum(), bolum_knn(), bolum_knn_k(), bolum_kmeans(), yedek_y2(), bolum_kiyas(), yedek_y1(), bolum_sade(), bolum_panel(), bolum_sonuc(), yedek_y3(), bolum_kod()]
    # Tema: panel/tema.py icindeki PALETLER sozlugu ve YAZI_TIPI okunur.
    agac_ = ast.parse((KOK / "panel" / "tema.py").read_text(encoding="utf-8"))
    PAL, YAZI = None, None
    for d in agac_.body:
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
    if os.environ.get("IZ_DUMP"):
        Path(os.environ["IZ_DUMP"]).write_text(iz_json, encoding="utf-8")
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
<div class="menu">{menu}
<div class="yedek" id="yedek"><button class="yedek-dugme" aria-haspopup="true">Yedek</button><div class="yedek-liste">{yedek_menu}</div></div></div>
<button class="tema-dugme" id="tema-dugme" aria-label="Temayı değiştir"></button></div>
<div class="ilerleme" id="ilerleme"></div></nav>
<nav class="noktalar" id="noktalar" aria-label="İlerleme">{noktalar}</nav>
<main>
{"".join(govdeler)}
</main>
<div class="uyari"><span>Eğitim amaçlıdır, doktor yerine geçmez.</span><span class="kisayol">Sol ve sağ ok tuşu: bölüm. N: konuşma notu. T: tema.</span></div>
<aside class="not-panel" id="not-panel" aria-label="Konuşma notu" hidden><div class="not-ust"><b>Konuşma notu</b><button class="dugme" id="not-kapat">Kapat (N)</button></div><div class="not-govde"></div></aside>
<div class="perde" id="pen-perde"></div>
<aside class="gor pen" id="pen" role="dialog" aria-label="Pencere"><header><div class="dosya-adi"></div><button class="dugme" id="pen-kapat">Kapat (Esc)</button></header><div class="govde pen-govde"></div></aside>
<div class="perde" id="perde"></div>
<aside class="gor" id="gor" role="dialog" aria-label="Kod görüntüleyici"><header><div class="dosya-adi"></div>
<label class="anahtar" title="Yorum satırlarını göster ya da gizle"><input type="checkbox" id="yorum-anahtar"><span class="ray"><span class="dugme-yuvarlak"></span></span><span class="et">Yorumları göster</span></label>
<a class="dugme" id="gh-link" href="#" target="_blank" rel="noopener">GitHub'da aç</a><button class="dugme" id="gor-kapat">Kapat (Esc)</button></header><div class="govde"></div></aside>
<div class="perde" id="iz-perde"></div>
<aside class="gor izpen" id="izpen" role="dialog" aria-label="Adım adım kod"><header><div class="dosya-adi"></div>
<a class="dugme" id="iz-gh" href="#" target="_blank" rel="noopener">GitHub'da aç</a><button class="dugme" id="iz-kapat">Kapat (Esc)</button></header>
<div class="iz-icerik"><div class="iz-sol"><div class="iz-kod" id="iz-kod"></div></div><div class="iz-sag" id="iz-sag"></div></div>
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
    if os.environ.get("VARSAYILAN_RAPOR"):
        for x in sorted(set(VARSAYILAN_KULLANILAN)):
            print("VARSAYILAN", x)
