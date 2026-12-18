"""Panel testleri: tek sayfa (app.py), guvenilirlik kutusu, sizinti, yasak karakter, AppTest, PDF rapor okuma (pdf_oku.py) ve ornek rapor uretme betigi.

Panel modulleri panel/ klasorunden ice aktarilir. Rastgele tohum sabittir (model kurulumu kaynak.modeller icinde, TOHUM ile).
"""
import ast
import io
# ast: panel kodunu ayristirip cagri ve dizeleri denetlemek icin. io: bellekte PDF baytlari. re: duzenli ifade.
# sys: panel modullerini ice aktarma yolu. AppTest: Streamlit sayfasini tarayicisiz calistirip sinar.
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

# Proje kokunu ve panel klasorunu bulur, panel modullerini import edilebilir yapar.
KOK = Path(__file__).resolve().parent.parent
PANEL = KOK / "panel"
sys.path.insert(0, str(PANEL))

import app  # noqa: E402
import ornek_rapor_uret as uret  # noqa: E402
import pdf_oku as po  # noqa: E402
import tema  # noqa: E402
import veriler as v  # noqa: E402
from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402
# Panel modulleri (app, tema, veriler, pdf_oku, ornek_rapor_uret) dogrudan ice aktarilir.

# Sabitler: sayfa dosyasi, ornek rapor klasoru, panelde ve raporlarda yasak karakterler, sayfadaki model adlari, panel kodu dosyalari.
APP = str(PANEL / "app.py")
RAPORLAR = PANEL / "ornek_raporlar"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
MODELLER = ["K-NN", "Lojistik regresyon", "Random Forest", "SVM"]
PANEL_KODLARI = sorted(PANEL.glob("*.py"))
# Hasta girdisi ve PDF'i isleyen kodlar: rapor ureten betik ayri tutulur, o hasta verisi islemez.
# Hasta girdisi ve PDF'in islendigi panel kodu (rapor ureten betik ayri, hasta verisi islemez)
HASTA_KODLARI = [p for p in PANEL_KODLARI if p.name != "ornek_rapor_uret.py"]


# Yardimci: AppTest ile paneli calistirir (zaman asimi genis, ilk model kurulumu yavas olabilir).
def _at():
    return AppTest.from_file(APP, default_timeout=240)


# Veri yuklemesi modul basina bir kez yapilir.
@pytest.fixture(scope="module")
def xy():
    return yukle_veri()


# ---- guvenilirlik: yalnizca CV tablosu -------------------------------------
# Guvenilirlik kutusundaki sayilar yalnizca kayitli capraz dogrulama tablosundan gelir ve bicim dogrudur (ortalama, standart sapma, katman, tekrar, yuzde ve virgul).
@pytest.mark.parametrize("ad", MODELLER)
def test_guvenilirlik_tablodan_gelir(ad):
    tablo = pd.read_csv(KOK / "sonuclar" / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    ort, sd = float(tablo.loc[ad, "dogruluk_ort"]), float(tablo.loc[ad, "dogruluk_std"])
    g = v.guvenilirlik(ad)
    assert g["ort"] == ort and g["std"] == sd
    assert g["n_katman"] == int(tablo.loc[ad, "n_katman"]) and g["tekrar"] == int(tablo.loc[ad, "tekrar"])
    # aralik = ortalama +- 1 sd, yuzde, virgullu ondalik (bagimsiz bicimleme)
    sayi = f"%{ort * 100:.1f}".replace(".", ",")
    alt, ust = f"%{(ort - sd) * 100:.0f}", f"%{(ort + sd) * 100:.0f}"
    assert g["sayi"] == sayi
    assert g["aralik"] == f"{sayi} (genelde {alt} ile {ust} arası)"
    assert "." not in g["aralik"]


# Aralik metni ornekte ve uc durumlarda (sd sifir, ust sinir 1'i, alt sinir 0'i asmaz) dogru bicimlenir.
def test_aralik_bicimi_ornek():
    assert tema.aralik(0.838, 0.045) == "%83,8 (genelde %79 ile %88 arası)"
    assert tema.aralik(0.5, 0.0) == "%50,0 (her testte aynı)"
    assert tema.aralik(0.98, 0.05) == "%98,0 (genelde %93 ile %100 arası)"   # ust sinir 1'i asmaz
    assert tema.aralik(0.03, 0.05) == "%3,0 (genelde %0 ile %8 arası)"       # alt sinir 0'in altina inmez


# Panel kodunda skor hesaplayan cagri yoktur: basari sayilari egitim verisinden hesaplanmaz, yalnizca CSV'den okunur.
def test_guvenilirlik_egitim_skoru_kullanmaz():
    """Panel kodunda skor hesaplayan cagri yok, basari sayilari yalnizca CSV'den."""
    yasak = {"score", "accuracy_score", "cross_val_score", "cross_validate", "cross_val_predict", "recall_score",
             "roc_auc_score", "f1_score", "precision_score", "balanced_accuracy_score"}
    for yol in PANEL_KODLARI:
        agac = ast.parse(yol.read_text(encoding="utf-8"))
        for d in ast.walk(agac):
            if isinstance(d, ast.Call):
                ad = d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", "")
                assert ad not in yasak, f"{yol.name}: {ad}"
    kaynak = (PANEL / "veriler.py").read_text(encoding="utf-8")
    assert "karsilastirma_tablo.csv" in kaynak


# ---- panel modelleri ve on isleme ------------------------------------------
# Panel modeli on isleme hattiyla birlikte kurulur (ilk adim 'on', doldurma medyan) ve tahmin yapabilir.
@pytest.mark.parametrize("ad", ["knn", "lr", "rf", "svm"])
def test_panel_modeli_tum_veride_fit_ve_onisleme_hattinda(ad, xy):
    X, _ = xy
    m = v.model_getir(ad)
    assert m.steps[0][0] == "on"                      # kaynak.veri on isleme ColumnTransformer ilk adim
    assert m.named_steps["on"].transformers_[0][1].named_steps["doldur"].strategy == "median"
    assert m.predict(X.iloc[:3]).shape == (3,)


# Bilinmiyor secilen ca ve thal eksik deger (nan) olur, tum modeller tahmin yapar, LR etkileri 13 ozelligin hepsini kapsar.
def test_bilinmiyor_ca_thal_destegi(xy):
    X, _ = xy
    g = {c: float(X[c].median()) for c in OZELLIKLER}
    g["ca"] = app.BILINMIYOR
    g["thal"] = app.BILINMIYOR
    satir = app._satir(g)
    assert satir.shape == (1, 13) and satir[["ca", "thal"]].isna().all(axis=None)
    for ad in ["knn", "lr", "rf", "svm"]:
        assert v.model_getir(ad).predict(satir).shape == (1,)
    # bilinmeyen deger egitimdeki medyan/mod ile doldurulur, satir tutarli kalir
    etki, _, _ = v.lr_etkileri(satir)
    assert set(etki) == set(OZELLIKLER)


# LR aciklamasi tutarlidir: ozellik etkilerinin toplami ile taban, modelin karar degerine esittir.
def test_lr_etkileri_toplami_karar_degerine_esit(xy):
    X, _ = xy
    q = X.iloc[[10]]
    etki, taban, karar = v.lr_etkileri(q)
    assert sum(etki.values()) + taban == pytest.approx(karar, abs=1e-9)


# Ornek rapor 05 icin model ciktilari, rapor anahtarindaki beklenen yonlerle uyumludur (K-NN ve RF hastalik yok, LR ve SVM hastalik var yonunde).
def test_model_cikti_sozlesmesi_ornek_raporlar():
    """Sentetik raporlarin model ciktilari ANAHTAR.md'deki ayristirma iddiasini destekler (rapor 05)."""
    hasta = pd.DataFrame([{c: (np.nan if x == po.BILINMIYOR else float(x)) for c, x in
                           po.oku((RAPORLAR / "rapor_05.pdf").read_bytes()).degerler.items()}], columns=OZELLIKLER)
    knn = v.model_getir("knn")
    _, idx = knn.named_steps["knn"].kneighbors(knn[:-1].transform(hasta))
    _, y = yukle_veri()
    oran = y.iloc[idx[0]].mean()
    lr = v.model_getir("lr").predict_proba(hasta)[0, 1]
    svm = v.model_getir("svm").decision_function(hasta)[0]
    rf = v.model_getir("rf").predict_proba(hasta)[0, 1]
    assert oran < 0.5 and rf < 0.5       # K-NN ve RF hastalik yok yonunde
    assert lr > 0.5 and svm > 0          # LR ve SVM hastalik var yonunde


# ---- sonuc karti: mutlak risk degil ----------------------------------------
# Yardimci duzenek: tema.cerceve cagrilarini yakalayip kart HTML'ini listeye toplar (iframe cizilmeden).
@pytest.fixture
def kart_yakala(monkeypatch):
    kutu = []
    monkeypatch.setattr(tema, "cerceve", lambda govde, *a, **k: kutu.append(govde))
    return kutu


# Sonuc kartlari mutlak risk iddiasi tasimaz: belirsizlik ve 'risk yuzdesi degildir' uyarilari bulunur.
def test_sonuc_kartlari_mutlak_risk_demez(kart_yakala):
    app._sonuc_karti("K-NN", 9, 17, None)
    app._sonuc_karti("K-NN", 17, 17, None)
    app._sonuc_karti("Lojistik regresyon", 0, 17, 0.62)
    app._sonuc_karti("Random Forest", 0, 17, (300, 500, 0))
    app._sonuc_karti("SVM", 0, 17, 0.4)
    knn_belirsiz, knn_net, lr, rf, svm = kart_yakala
    assert "Belirsiz" in knn_belirsiz and "Belirsiz" not in knn_net
    assert "mutlak risk değildir" in knn_net and "mutlak risk değildir" in lr
    assert "risk yüzdesi değildir" in rf and "risk yüzdesi değildir" in svm
    assert "Modelin hastalık var skoru" in lr


# ---- AppTest: tek sayfa, dort model ----------------------------------------
# Yardimci: sayfadaki tum gorunen metin, HTML govdesi, dugme ve secim etiketlerini tek metinde toplar.
def _metinler(at):
    """Sayfadaki tum gorunen metin ve html govdeleri."""
    parcalar = [e.value for e in at.get("html")] + [e.value for e in at.markdown]
    parcalar += [e.label for e in at.button] + [str(e.label) for e in at.selectbox]
    parcalar += [str(getattr(e, "value", "")) for e in at.get("iframe")]
    return "\n".join(str(p) for p in parcalar)


# Tahmin sayfasi hatasiz acilir ve dort model de calisir, her modelin guvenilirlik sayisi sayfada gorunur.
def test_tahmin_sayfasi_acilir_ve_dort_model_calisir():
    at = _at().run()
    assert not at.exception
    assert at.radio(key="model_sec").value == "K-NN"
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad
        assert at.radio(key="model_sec").value == ad
        metin = _metinler(at)
        assert v.guvenilirlik(ad)["sayi"] in metin
        assert v.guvenilirlik(ad)["aralik_ek"] in metin
    assert len(at.sidebar) == 0 or not any(len(c.children) for c in at.sidebar)


# Yalnizca tahmin sayfasi vardir: K-Means, veri kesfi gibi baska sayfalar ve yan menu yoktur, tibbi uyari gorunur.
def test_yalniz_tahmin_sayfasi():
    assert [p.name for p in PANEL_KODLARI] == ["app.py", "ornek_rapor_uret.py", "pdf_oku.py", "tema.py", "veriler.py"]
    assert not (PANEL / "sayfalar").exists()
    at = _at().run()
    metin = _metinler(at)
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    for yasak in ("K-Means", "Küme", "Veri keşfi", "Model karşılaştırması", "Eşik ve hatalar"):
        assert yasak not in metin, yasak
    assert len(at.sidebar) == 0 or not any(len(c.children) for c in at.sidebar)


# Tema dugmesi acik ve koyu tema arasinda gecis yapar.
def test_tema_dugmesi_degistirir():
    at = _at().run()
    assert at.session_state["tema"] == "acik"
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "koyu" and not at.exception
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "acik"


# Formdan ca ve thal 'Bilinmiyor' secilince tum modeller hatasiz calisir.
def test_ca_thal_bilinmiyor_formdan():
    at = _at().run()
    at.selectbox(key="f_ca").set_value(app.BILINMIYOR)
    at.selectbox(key="f_thal").set_value(app.BILINMIYOR).run()
    assert not at.exception
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Bos alan varsa tahmin yapilmaz ve eksik alan uyarisi gosterilir.
def test_bos_alan_tahmini_engeller():
    at = _at().run()
    at.session_state["f_chol"] = None
    at.run()
    assert not at.exception
    assert len(at.radio) == 0                      # model secici yok, tahmin yapilmadi
    assert "Doldurulmadan tahmin yapılmaz" in _metinler(at)


# ---- PDF akisi (AppTest file_uploader ile) ---------------------------------
# Yardimci: ornek rapor dosyasini PDF yukleme kutusuna yukler.
def _yukle(at, ad):
    yol = RAPORLAR / ad
    at.get("file_uploader")[0].set_value((ad, yol.read_bytes(), "application/pdf")).run()


# PDF akisi: onaylanmadan tahmin yok, onaydan sonra var, onaydan sonra deger degisirse yeniden onay gerekir.
def test_pdf_akisi_onaysiz_tahmin_yok_onayla_tahmin_var():
    at = _at().run()
    _yukle(at, "rapor_01.pdf")
    assert not at.exception
    assert at.session_state["pdf_aktif"] is True
    assert at.session_state["f_age"] == 44 and at.session_state["f_cp"] == 2
    assert len(at.radio) == 0                     # onay yok, tahmin yok
    assert "Onay bekleniyor" in _metinler(at)
    at.button(key="pdf_onay_dugme").click().run()
    assert not at.exception
    assert at.radio(key="model_sec").value == "K-NN"
    # onaydan sonra deger degisirse yeniden onay gerekir
    at.number_input(key="f_age").set_value(50).run()
    assert len(at.radio) == 0


# Ca ve thal 'Bilinmiyor' yazan rapor 04 forma dogru yazilir ve dort modelle tahmin yapilir.
def test_pdf_akisi_bilinmiyor_rapor_04():
    at = _at().run()
    _yukle(at, "rapor_04.pdf")
    assert at.session_state["f_ca"] == app.BILINMIYOR and at.session_state["f_thal"] == app.BILINMIYOR
    at.button(key="pdf_onay_dugme").click().run()
    assert not at.exception
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Rapor 05 yuklenir, onaylanir ve dort modelle tahmin yapilir.
def test_pdf_akisi_rapor_05_dort_model():
    at = _at().run()
    _yukle(at, "rapor_05.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Rapor 06 (bozuk) reddedilen alanlari listeler, tahmin yapilmaz ve onay dugmesi kapali kalir.
def test_pdf_akisi_rapor_06_hata_listesi_tahmin_yok():
    at = _at().run()
    _yukle(at, "rapor_06.pdf")
    assert not at.exception
    metin = _metinler(at)
    assert "3 alan reddedildi" in metin
    for ad in ("Dinlenme kan basıncı", "Serum kolesterol", "Egzersizle ST çökmesi"):
        assert ad in metin
    assert len(at.radio) == 0
    assert at.button(key="pdf_onay_dugme").disabled is True


# Sablon disi dosya reddedilir, tahmin yapilmaz.
def test_pdf_akisi_sablon_disi_dosya():
    at = _at().run()
    at.get("file_uploader")[0].set_value(("x.pdf", b"bu bir pdf degil", "application/pdf")).run()
    assert not at.exception
    metin = _metinler(at)
    assert "okunamadı" in metin and "Tahmin yapılmadı" in metin
    assert len(at.radio) == 0


# ---- sizinti ve disk yazma yok ---------------------------------------------
# Panel kodunda disk yazma veya gecici dosya olusturma cagrisi arayan testlerin yasak cagri listesi.
YAZMA_CAGRILARI = {"write", "write_text", "write_bytes", "to_csv", "to_pickle", "to_json", "to_excel", "savefig",
                   "save", "dump", "mkdir", "touch", "unlink", "rename", "copyfile", "copytree", "rmtree",
                   "NamedTemporaryFile", "mkstemp", "mkdtemp", "TemporaryDirectory", "TemporaryFile", "writelines"}


# Panel kodunda dosya yazma, gecici dosya ya da yazma modunda open cagrisi yoktur (hasta girdisi diske gitmez).
@pytest.mark.parametrize("yol", HASTA_KODLARI, ids=lambda p: p.name)
def test_panel_kodu_diske_yazmaz(yol):
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    for d in ast.walk(agac):
        if not isinstance(d, ast.Call):
            continue
        ad = d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", "")
        assert ad not in YAZMA_CAGRILARI, f"{yol.name}:{d.lineno} {ad}"
        if ad == "open":
            mod = d.args[1].value if len(d.args) > 1 and isinstance(d.args[1], ast.Constant) else "r"
            for k in d.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mod = k.value.value
            assert not set(str(mod)) & set("wax+"), f"{yol.name}:{d.lineno} open modu {mod}"


# PDF yukle, onayla, tahmin et akisi sirasinda panel klasorundeki hicbir dosya degismez.
def test_pdf_akisi_diske_yazmaz(tmp_path, monkeypatch):
    """AppTest ile rapor yuklenir, onaylanir, tahmin edilir. Proje agaci degismez."""
    def anlik():
        return {str(p.relative_to(KOK)): p.stat().st_mtime_ns for p in PANEL.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}
    once = anlik()
    at = _at().run()
    _yukle(at, "rapor_02.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    assert not at.exception
    assert anlik() == once


# ---- yasak karakter, noktali virgul, surec ifadeleri -----------------------
# Yardimci: metinde yasak karakter varsa listeler.
def _ascii_disi_yasak(metin):
    return [ch for ch in YASAK_KARAKTER if ch in metin]


# Panel kodunda ve ayar dosyasinda yasak karakter yoktur (yorumlar ve dizeler dahil).
@pytest.mark.parametrize("yol", PANEL_KODLARI + [PANEL / ".streamlit" / "config.toml"], ids=lambda p: p.name)
def test_panel_kaynagi_yasak_karakter_yok(yol):
    assert not _ascii_disi_yasak(yol.read_text(encoding="utf-8"))


# Ornek rapor anahtar dosyasinda yasak karakter yoktur.
def test_ornek_rapor_ve_anahtar_yasak_karakter_yok():
    assert not _ascii_disi_yasak((RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8"))


# Yardimci: Python kaynagindaki kullaniciya gorunen dize sabitlerini (CSS ve JS atlanarak, HTML etiketleri atilmis) verir.
def _kullanici_metinleri(yol):
    """Python kaynagindaki dize sabitlerinden HTML etiketleri atilmis kullanici metinleri.

    CSS ve JS bloklari (suslu parantez, betik anahtar sozcukleri ya da bosluksuz bitisik CSS bildirimleri iceren) kod sayilir ve atlanir: bunlarda noktali virgul sozdizimidir. Geri kalan her dize kullaniciya gorunen Turkce metin sayilir. Turkce metinde noktali virgulden sonra bosluk bulunur, bu yuzden CSS ile karismaz.
    """
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    belge_dizeleri = set()
    for d in ast.walk(agac):
        if isinstance(d, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            ic = ast.get_docstring(d, clean=False)
            if ic:
                belge_dizeleri.add(ic)
    ic_dugumler = {id(k) for d in ast.walk(agac) if isinstance(d, ast.JoinedStr) for k in ast.walk(d) if k is not d}
    for d in ast.walk(agac):
        if id(d) in ic_dugumler:
            continue
        if isinstance(d, ast.JoinedStr):
            # f-dize: ifade yerlerine bir isaret konur, boylece etiketler parcalara bolunmeden temizlenir
            s = "".join(p.value if isinstance(p, ast.Constant) else "X" for p in d.values)
        elif isinstance(d, ast.Constant) and isinstance(d.value, str) and d.value not in belge_dizeleri:
            s = d.value
        else:
            continue
        if "{" in s or "}" in s or "function" in s or "var " in s or "style>" in s or "url(" in s or s == ";":
            continue
        s = re.sub(r"<[^>]*>", " ", s)
        if re.search(r"[a-z-]+:[^;\s]+;[a-z-]+:", s):   # bitisik CSS bildirimleri (bosluksuz), yazi degil
            continue
        yield s


# Kullaniciya gorunen metinlerde noktali virgul yoktur.
@pytest.mark.parametrize("yol", HASTA_KODLARI, ids=lambda p: p.name)
def test_kullanici_metinlerinde_noktali_virgul_yok(yol):
    for s in _kullanici_metinleri(yol):
        assert ";" not in s, (yol.name, s[:60])


# Ekrana basilan sayfada (stil ve etiketler haric) noktali virgul ve yasak karakter yoktur.
def test_gorunen_sayfada_noktali_virgul_ve_yasak_karakter_yok():
    at = _at().run()
    _yukle(at, "rapor_01.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    metin = _metinler(at)
    govde = re.sub(r"<style.*?</style>", " ", metin, flags=re.S)
    govde = re.sub(r"<[^>]*>", " ", govde)
    assert ";" not in govde
    assert not _ascii_disi_yasak(metin)


# PDF okuma mesajlarinda ve genel hatalarda noktali virgul yoktur.
def test_pdf_sonuc_mesajlarinda_noktali_virgul_yok():
    for no in range(1, 7):
        sn = po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())
        for ad, m in sn.hatalar:
            assert ";" not in m and ";" not in ad
    for bayt in (b"", b"bozuk", b"%PDF-1.4 x"):
        assert ";" not in po.oku(bayt).genel_hata


# Panel kodunda, ornek raporlarda ve ayar dosyasinda yasak ifadeler ve mutlak yol yoktur.
def test_surec_ifadesi_ve_mutlak_yol_yok():
    desen = re.compile("|".join(["clau" + "de", "anthro" + "pic", "denet" + "ci", "uret" + "ici", r"\baj" + "an", "/ho" + "me/",
                                 "proto" + "tip", "ken" + "dim"]), re.I)
    dosyalar = PANEL_KODLARI + [RAPORLAR / "ANAHTAR.md", PANEL / ".streamlit" / "config.toml"]
    for yol in dosyalar:
        bulunan = desen.findall(yol.read_text(encoding="utf-8"))
        assert not bulunan, (yol.name, bulunan)
    for no in range(1, 7):
        tum = "\n".join(s.extract_text() for s in __import__("pypdf").PdfReader(str(RAPORLAR / f"rapor_{no:02d}.pdf")).pages)
        assert not desen.findall(tum)


# ---- RF karti etiketi rf.predict ile ayni ----------------------------------
# Yardimci: RF kartindaki sinif etiketini (1 hastalik var, 0 hastalik yok) okur.
def _rf_etiketi(kutu):
    """Kartta gorunen sinif etiketi: 1 (Hastalik var) ya da 0 (Hastalik yok)."""
    html = kutu[-1]
    assert ("pill p1" in html) != ("pill p0" in html)
    return 1 if "pill p1" in html else 0


# RF kartindaki etiket, rapor 03 icin modelin predict ciktisiyla ayni sinifi gosterir.
def test_rf_karti_etiketi_predict_ile_ayni_rapor_03(kart_yakala):
    sn = po.oku((RAPORLAR / "rapor_03.pdf").read_bytes())
    Xq = app._satir(sn.degerler)
    app._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
    assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0])


# RF kartindaki etiket, veriden rastgele (sabit tohumlu) secilen 40 hasta icin predict ciktisiyla ayni sinifi gosterir.
def test_rf_karti_etiketi_predict_ile_ayni_veri_ornegi(kart_yakala, xy):
    X, _ = xy
    rng = np.random.RandomState(0)
    for i in rng.choice(len(X), 40, replace=False):
        Xq = X.iloc[[i]]
        app._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
        assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0]), i


# Oy cogunlugu ile model sinifi celisirse karttaki aciklama notu gorunur, celismezse gorunmez.
def test_rf_karti_celiski_notu(kart_yakala):
    app._sonuc_karti("Random Forest", 0, 17, (240, 500, 1))   # oy cogunlugu yok, sinif var
    assert "farklı yönde" in kart_yakala[-1] and "pill p1" in kart_yakala[-1]
    app._sonuc_karti("Random Forest", 0, 17, (400, 500, 1))
    assert "farklı yönde" not in kart_yakala[-1]


# ---- PDF rapor okuma ve ornek raporlar -------------------------------------
# Ornek raporlarda bulunmamasi gereken teshis benzeri ifadeler.
TESHIS_ISARETLERI = ("hastalık var", "hastalık yok", "tanı", "teşhis", "etiket", "hastalıklı", "sağlıklı")


# Yardimci: sistemde DejaVu Sans yazi tipi var mi (PDF uretimi icin gerekli).
def _yazi_tipi_var():
    return any(Path(a).exists() and Path(b).exists() for a, b in uret.YAZI_ADAYLARI)


yazi_tipi_gerekli = pytest.mark.skipif(
    # Yazi tipi yoksa PDF uretimi gerektiren testler atlanir.
    not _yazi_tipi_var(), reason="DejaVu Sans yazi tipi sistemde yok, PDF uretimi yapilamaz")


# Yardimci: numarali ornek raporu okur.
def _oku(no):
    return po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())


# Yardimci: PDF dosyasi ya da baytlarindan sayfa metinlerini cikarir.
def _metin(yol_ya_da_bayt):
    from pypdf import PdfReader
    kaynak = io.BytesIO(yol_ya_da_bayt) if isinstance(yol_ya_da_bayt, bytes) else str(yol_ya_da_bayt)
    return [s.extract_text() for s in PdfReader(kaynak).pages]


# Duzenek: verilen hasta degerleriyle sablona uygun gecici bir PDF uretir ve baytlarini dondurur.
@pytest.fixture
def pdf_uret(tmp_path, monkeypatch):
    """Verilen hasta degerleriyle sablona uygun bir PDF uretir (bayt dondurur)."""
    uret._yazi_tipi()
    monkeypatch.setattr(uret, "CIKTI", tmp_path)

    def uret_(hasta, no=7):
        return uret.uret(no, hasta).read_bytes()
    return uret_


# Yardimci: ilk ornek hastanin degerlerinin kopyasi (testler tek alani degistirir).
def _temel_hasta():
    return dict(uret.HASTALAR[1])


# ---- 6 ornek rapor ---------------------------------------------------------
# Yardimci: rapordan beklenen degeri (kategorik kod ya da Bilinmiyor) hesaplar.
def _beklenen(c, x):
    return po.BILINMIYOR if x == po.BILINMIYOR else float(x)


# Ornek raporlar 1-5 hatasiz okunur ve degerler rapor betigindeki hasta degerleriyle ayni.
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_rapor_okunur_ve_degerler_betikle_ayni(no):
    sn = _oku(no)
    assert sn.tamam and not sn.hatalar and not sn.genel_hata
    for c in OZELLIKLER:
        assert sn.degerler[c] == _beklenen(c, uret.HASTALAR[no][c]), (no, c)
    assert len(sn.degerler) == 13


# Rapor 04'te ca ve thal 'Bilinmiyor' olarak okunur.
def test_rapor_04_ca_thal_bilinmiyor():
    sn = _oku(4)
    assert sn.degerler["ca"] == po.BILINMIYOR and sn.degerler["thal"] == po.BILINMIYOR


# Rapor 06'da tam uc alan reddedilir (iki fizyolojik disi, bir eksik), saglam alanlar yine okunur.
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
# Rapor uretimi belirleyicidir: betik yeniden calisinca depodaki PDF'lerle bayt bayt ayni dosyalar cikar.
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
# Sentetik ornek hastalar Cleveland'daki gercek hasta satirlarinin kopyasi degildir.
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_sentetik_hasta_cleveland_kopyasi_degil(no):
    h = uret.HASTALAR[no]
    assert not po.kopya_mi(h)


# Kopya kontrolu gercek bir veri satirini yakalar, tek deger degisince yakalamaz.
def test_kopya_mi_gercek_satiri_yakalar(xy):
    X, _ = xy
    satir = {c: (po.BILINMIYOR if np.isnan(X.iloc[0][c]) else float(X.iloc[0][c])) for c in OZELLIKLER}
    assert po.kopya_mi(satir)
    satir["age"] = satir["age"] + 1
    assert not po.kopya_mi(satir)


# Sentetik degerler egitim verisinin aralik ve kategori kumesinin icindedir.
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


# Rapor 06'nin degerleri bilerek fizyolojik sinirlarin disindadir, bir alan hic yoktur.
def test_rapor_06_aralik_disi():
    h = uret.HASTALAR[6]
    lo, hi = po.FIZYOLOJIK["trestbps"]
    assert not lo <= h["trestbps"] <= hi
    lo, hi = po.FIZYOLOJIK["chol"]
    assert not lo <= h["chol"] <= hi
    assert h["oldpeak"] is None


# ---- dogrulama araliklari veriden turer ------------------------------------
# Veri araligi, egitim verisinin gercek en kucuk ve en buyuk degeridir.
def test_veri_araligi_verinin_gercek_min_maks(xy):
    X, _ = xy
    a = po.veri_araligi()
    assert set(a) == set(SAYISAL)
    for c in SAYISAL:
        assert a[c] == (float(X[c].min()), float(X[c].max()))


# Veri araliginin siniri kabul edilir, bir adim otesi reddedilir (mesajda veri araligi gecer).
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


# Fizyolojik sinirin disindaki deger reddedilir.
@yazi_tipi_gerekli
def test_fizyolojik_disi_deger_reddedilir(pdf_uret):
    h = _temel_hasta()
    h["age"] = 200
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert ad == "Yaş" and "fizyolojik" in mesaj


# Raporda hic olmayan alan reddedilir ve deger bos kalir.
@yazi_tipi_gerekli
def test_eksik_alan_reddedilir(pdf_uret):
    h = _temel_hasta()
    h["thalach"] = None
    sn = po.oku(pdf_uret(h))
    assert not sn.tamam
    assert sn.hatalar == [(po.ETIKET["thalach"][0], "Raporda bu alan bulunamadı.")]
    assert sn.degerler["thalach"] is None


# Sayi olmayan, tanimsiz kategorili ve ondalikli tam sayi alanlari ayri ayri reddedilir.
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


# 'Bilinmiyor' yalnizca ca ve thal icin gecerlidir, diger alanlarda zorunlu alan hatasi verir.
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
# Yardimci: sablon isareti olmayan basit (istege bagli sifreli ya da metinsiz) bir PDF uretir.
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


# Serbest bicimli (sablon isaretsiz) PDF reddedilir.
def test_sablon_disi_pdf_reddedilir():
    sn = po.oku(_canvas_pdf("Yas 44 Kolesterol 205 serbest bicimli belge"))
    assert sn.genel_hata and "şablonu değil" in sn.genel_hata
    assert not sn.tamam


# Bos dosya reddedilir.
def test_bos_dosya_reddedilir():
    sn = po.oku(b"")
    assert sn.genel_hata == "Dosya boş." and not sn.tamam


# Bozuk ve PDF olmayan baytlar acik bir hata ile reddedilir, panel cokmez.
@pytest.mark.parametrize("bayt", [b"merhaba bu bir pdf degil", b"%PDF-1.4\nbozuk icerik\n%%EOF", b"\x00\x01\x02" * 50])
def test_bozuk_dosya_reddedilir(bayt):
    sn = po.oku(bayt)
    assert sn.genel_hata and not sn.tamam
    assert "açılamadı" in sn.genel_hata or "boş" in sn.genel_hata


# Metni olmayan PDF (taranmis goruntu gibi) reddedilir.
def test_metinsiz_pdf_reddedilir():
    sn = po.oku(_canvas_pdf(None))
    assert "metin yok" in sn.genel_hata and not sn.tamam


# Sifreli PDF reddedilir.
def test_sifreli_pdf_reddedilir():
    sn = po.oku(_canvas_pdf("gizli", sifre="parola"))
    assert "şifreli" in sn.genel_hata and not sn.tamam


# PDF okuma bellekte calisir, hicbir dosya olusturmaz.
def test_okuma_diske_yazmaz(tmp_path, monkeypatch):
    """oku() bellekte calisir: cwd bos bir klasorken hicbir dosya olusmaz."""
    monkeypatch.chdir(tmp_path)
    po.oku((RAPORLAR / "rapor_01.pdf").read_bytes())
    po.oku(b"bozuk")
    assert list(tmp_path.iterdir()) == []


# ---- rapor icerigi ---------------------------------------------------------
@pytest.mark.parametrize("no", range(1, 7))
# Ornek raporlar sentetik oldugunu belirten bant ve tibbi uyariyi tasir, teshis benzeri ifade icermez.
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


# Ornek raporlarda yasak karakter yoktur.
@pytest.mark.parametrize("no", range(1, 7))
def test_rapor_yasak_karakter_yok(no):
    tum = "\n".join(_metin(RAPORLAR / f"rapor_{no:02d}.pdf"))
    assert not [ch for ch in YASAK_KARAKTER if ch in tum]


# Anahtar dosyasi 'gercek tani degil' ifadesini tasir ve panel kodu bu dosyayi okumaz.
def test_anahtar_dosyasi_ifadesi_ve_panel_okumaz():
    anahtar = (RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8")
    assert "gerçek tanı değil, tasarım hedefidir" in anahtar
    for yol in PANEL_KODLARI:
        if yol.name == "ornek_rapor_uret.py":
            continue
        assert "ANAHTAR" not in yol.read_text(encoding="utf-8"), yol.name


# Rapor klasorunde tam alti ornek PDF vardir.
def test_alti_rapor_dosyasi_var():
    assert sorted(p.name for p in RAPORLAR.glob("*.pdf")) == [f"rapor_0{i}.pdf" for i in range(1, 7)]


# ---- kategorik alanlar tam eslesme ------------------------------------------
# Kategorik alanlarda kismi eslesme ya da yakin yazimlar kabul edilmez, mesaj gecerli secenekleri listeler.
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
# Her kategorik alanin tum gecerli secenekleri dogru okunur.
def test_tum_gecerli_kategorik_secenekler_okunur(pdf_uret):
    for c, secenekler in po.DEGER.items():
        for kod in secenekler:
            h = _temel_hasta()
            h[c] = kod
            sn = po.oku(pdf_uret(h))
            assert sn.tamam, (c, kod, sn.hatalar)
            assert sn.degerler[c] == float(kod), (c, kod)


# ---- sayisal alanlar tam eslesme (betik birimi her satira ekler: '<deger> <birim>') ----
# Sayisal alanlarda kismi eslesme, bilimsel gosterim, birden cok sayi, baska yazi sistemi rakamlari reddedilir.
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


# Gecerli sayi bicimleri (isaretli, virgullu, noktali, bosluklu) dogru okunur.
@yazi_tipi_gerekli
@pytest.mark.parametrize("yazi,beklenen", [("130", 130), ("+130", 130),
                                           ("130,0", 130), ("130.0", 130), ("  130  ", 130)])
def test_sayisal_gecerli_bicimler(yazi, beklenen, pdf_uret):
    h = _temel_hasta()
    h["trestbps"] = yazi
    sn = po.oku(pdf_uret(h))
    assert sn.tamam and sn.degerler["trestbps"] == beklenen


# Ondalik ve isaretli sayilar dogru okunur, aralik disi negatif deger sayi hatasiyla degil aralik mesajiyla reddedilir.
@yazi_tipi_gerekli
def test_sayisal_ondalik_ve_isaretler(pdf_uret):
    h = _temel_hasta()
    h["oldpeak"] = "1,5"            # raporda birim sutunu "mm" zaten yanina yazilir
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 1.5
    h["oldpeak"] = "+0.2"
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 0.2
    # bicim gecerli, veri araligi disi oldugu icin baska mesajla reddedilir
    h["oldpeak"] = "-0,1"
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    assert "sayı değil" not in mesaj
