"""Panel testleri: yalniz tahmin sayfasi, guvenilirlik kutusu, sizinti, yasak karakter, AppTest.

Panel modulleri panel/ klasorunden ice aktarilir. Rastgele tohum sabittir
(model kurulumu kaynak.modeller icinde, TOHUM ile).
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

KOK = Path(__file__).resolve().parent.parent
PANEL = KOK / "panel"
sys.path.insert(0, str(PANEL))

import bilesenler as b  # noqa: E402
import pdf_oku as po  # noqa: E402
import veriler as v  # noqa: E402
from sayfalar import tahmin  # noqa: E402
from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402

APP = str(PANEL / "app.py")
RAPORLAR = PANEL / "ornek_raporlar"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
MODELLER = ["K-NN", "Lojistik regresyon", "Random Forest", "SVM"]
PANEL_KODLARI = sorted(list(PANEL.glob("*.py")) + list((PANEL / "sayfalar").glob("*.py")))
# Hasta girdisi ve PDF'in islendigi panel kodu (rapor ureten betik ayri, hasta verisi islemez)
HASTA_KODLARI = [p for p in PANEL_KODLARI if p.name != "ornek_rapor_uret.py"]


def _at():
    return AppTest.from_file(APP, default_timeout=240)


@pytest.fixture(scope="module")
def xy():
    return yukle_veri()


# ---- guvenilirlik: yalnizca CV tablosu -------------------------------------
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


def test_aralik_bicimi_ornek():
    assert b.aralik(0.838, 0.045) == "%83,8 (genelde %79 ile %88 arası)"
    assert b.aralik(0.5, 0.0) == "%50,0 (her testte aynı)"
    assert b.aralik(0.98, 0.05) == "%98,0 (genelde %93 ile %100 arası)"   # ust sinir 1'i asmaz
    assert b.aralik(0.03, 0.05) == "%3,0 (genelde %0 ile %8 arası)"       # alt sinir 0'in altina inmez


def test_guvenilirlik_egitim_skoru_kullanmaz():
    """Panel kodunda skor hesaplayan cagri yok; basari sayilari yalnizca CSV'den."""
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
@pytest.mark.parametrize("ad", ["knn", "lr", "rf", "svm"])
def test_panel_modeli_tum_veride_fit_ve_onisleme_hattinda(ad, xy):
    X, _ = xy
    m = v.model_getir(ad)
    assert m.steps[0][0] == "on"                      # kaynak.onisleme ColumnTransformer ilk adim
    assert m.named_steps["on"].transformers_[0][1].named_steps["doldur"].strategy == "median"
    assert m.predict(X.iloc[:3]).shape == (3,)


def test_bilinmiyor_ca_thal_destegi(xy):
    X, _ = xy
    g = {c: float(X[c].median()) for c in OZELLIKLER}
    g["ca"] = tahmin.BILINMIYOR
    g["thal"] = tahmin.BILINMIYOR
    satir = tahmin._satir(g)
    assert satir.shape == (1, 13) and satir[["ca", "thal"]].isna().all(axis=None)
    for ad in ["knn", "lr", "rf", "svm"]:
        assert v.model_getir(ad).predict(satir).shape == (1,)
    # bilinmeyen deger egitimdeki medyan/mod ile doldurulur, satir tutarli kalir
    etki, _, _ = v.lr_etkileri(satir)
    assert set(etki) == set(OZELLIKLER)


def test_lr_etkileri_toplami_karar_degerine_esit(xy):
    X, _ = xy
    q = X.iloc[[10]]
    etki, taban, karar = v.lr_etkileri(q)
    assert sum(etki.values()) + taban == pytest.approx(karar, abs=1e-9)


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
@pytest.fixture
def kart_yakala(monkeypatch):
    kutu = []
    monkeypatch.setattr(b, "cerceve", lambda govde, *a, **k: kutu.append(govde))
    return kutu


def test_sonuc_kartlari_mutlak_risk_demez(kart_yakala):
    tahmin._sonuc_karti("K-NN", 9, 17, None)
    tahmin._sonuc_karti("K-NN", 17, 17, None)
    tahmin._sonuc_karti("Lojistik regresyon", 0, 17, 0.62)
    tahmin._sonuc_karti("Random Forest", 0, 17, (300, 500, 0))
    tahmin._sonuc_karti("SVM", 0, 17, 0.4)
    knn_belirsiz, knn_net, lr, rf, svm = kart_yakala
    assert "Belirsiz" in knn_belirsiz and "Belirsiz" not in knn_net
    assert "mutlak risk değildir" in knn_net and "mutlak risk değildir" in lr
    assert "risk yüzdesi değildir" in rf and "risk yüzdesi değildir" in svm
    assert "Modelin hastalık var skoru" in lr


# ---- AppTest: tek sayfa, dort model ----------------------------------------
def _metinler(at):
    """Sayfadaki tum gorunen metin ve html govdeleri."""
    parcalar = [e.value for e in at.get("html")] + [e.value for e in at.markdown]
    parcalar += [e.label for e in at.button] + [str(e.label) for e in at.selectbox]
    parcalar += [str(getattr(e, "value", "")) for e in at.get("iframe")]
    return "\n".join(str(p) for p in parcalar)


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


def test_yalniz_tahmin_sayfasi():
    assert sorted(p.name for p in (PANEL / "sayfalar").glob("*.py")) == ["__init__.py", "tahmin.py"]
    at = _at().run()
    metin = _metinler(at)
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    for yasak in ("K-Means", "Küme", "Veri keşfi", "Model karşılaştırması", "Eşik ve hatalar"):
        assert yasak not in metin, yasak
    assert len(at.sidebar) == 0 or not any(len(c.children) for c in at.sidebar)


def test_tema_dugmesi_degistirir():
    at = _at().run()
    assert at.session_state["tema"] == "acik"
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "koyu" and not at.exception
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "acik"


def test_ca_thal_bilinmiyor_formdan():
    at = _at().run()
    at.selectbox(key="f_ca").set_value(tahmin.BILINMIYOR)
    at.selectbox(key="f_thal").set_value(tahmin.BILINMIYOR).run()
    assert not at.exception
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


def test_bos_alan_tahmini_engeller():
    at = _at().run()
    at.session_state["f_chol"] = None
    at.run()
    assert not at.exception
    assert len(at.radio) == 0                      # model secici yok, tahmin yapilmadi
    assert "Doldurulmadan tahmin yapılmaz" in _metinler(at)


# ---- PDF akisi (AppTest file_uploader ile) ---------------------------------
def _yukle(at, ad):
    yol = RAPORLAR / ad
    at.get("file_uploader")[0].set_value((ad, yol.read_bytes(), "application/pdf")).run()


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


def test_pdf_akisi_bilinmiyor_rapor_04():
    at = _at().run()
    _yukle(at, "rapor_04.pdf")
    assert at.session_state["f_ca"] == tahmin.BILINMIYOR and at.session_state["f_thal"] == tahmin.BILINMIYOR
    at.button(key="pdf_onay_dugme").click().run()
    assert not at.exception
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


def test_pdf_akisi_rapor_05_dort_model():
    at = _at().run()
    _yukle(at, "rapor_05.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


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


def test_pdf_akisi_sablon_disi_dosya():
    at = _at().run()
    at.get("file_uploader")[0].set_value(("x.pdf", b"bu bir pdf degil", "application/pdf")).run()
    assert not at.exception
    metin = _metinler(at)
    assert "okunamadı" in metin and "Tahmin yapılmadı" in metin
    assert len(at.radio) == 0


# ---- sizinti ve disk yazma yok ---------------------------------------------
YAZMA_CAGRILARI = {"write", "write_text", "write_bytes", "to_csv", "to_pickle", "to_json", "to_excel", "savefig",
                   "save", "dump", "mkdir", "touch", "unlink", "rename", "copyfile", "copytree", "rmtree",
                   "NamedTemporaryFile", "mkstemp", "mkdtemp", "TemporaryDirectory", "TemporaryFile", "writelines"}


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
def _ascii_disi_yasak(metin):
    return [ch for ch in YASAK_KARAKTER if ch in metin]


@pytest.mark.parametrize("yol", PANEL_KODLARI + [PANEL / ".streamlit" / "config.toml"], ids=lambda p: p.name)
def test_panel_kaynagi_yasak_karakter_yok(yol):
    assert not _ascii_disi_yasak(yol.read_text(encoding="utf-8"))


def test_ornek_rapor_ve_anahtar_yasak_karakter_yok():
    assert not _ascii_disi_yasak((RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8"))


def _kullanici_metinleri(yol):
    """Python kaynagindaki dize sabitlerinden HTML etiketleri atilmis kullanici metinleri.

    CSS ve JS bloklari (suslu parantez, betik anahtar sozcukleri ya da bosluksuz bitisik CSS
    bildirimleri iceren) kod sayilir ve atlanir: bunlarda noktali virgul sozdizimidir. Geri
    kalan her dize kullaniciya gorunen Turkce metin sayilir. Turkce metinde noktali virgulden
    sonra bosluk bulunur, bu yuzden CSS ile karismaz.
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
        if "{" in s or "}" in s or "function" in s or "var " in s or "style>" in s:
            continue
        s = re.sub(r"<[^>]*>", " ", s)
        if re.search(r"[a-z-]+:[^;\s]+;[a-z-]+:", s):   # bitisik CSS bildirimleri (bosluksuz), yazi degil
            continue
        yield s


@pytest.mark.parametrize("yol", [p for p in HASTA_KODLARI if p.name != "tema.py"], ids=lambda p: p.name)
def test_kullanici_metinlerinde_noktali_virgul_yok(yol):
    for s in _kullanici_metinleri(yol):
        assert ";" not in s, (yol.name, s[:60])


def test_gorunen_sayfada_noktali_virgul_ve_yasak_karakter_yok():
    at = _at().run()
    _yukle(at, "rapor_01.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    metin = _metinler(at)
    govde = re.sub(r"<style.*?</style>", " ", metin, flags=re.S)
    govde = re.sub(r"<[^>]*>", " ", govde)
    assert ";" not in govde
    assert not _ascii_disi_yasak(metin)


def test_pdf_sonuc_mesajlarinda_noktali_virgul_yok():
    for no in range(1, 7):
        sn = po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())
        for ad, m in sn.hatalar:
            assert ";" not in m and ";" not in ad
    for bayt in (b"", b"bozuk", b"%PDF-1.4 x"):
        assert ";" not in po.oku(bayt).genel_hata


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
def _rf_etiketi(kutu):
    """Kartta gorunen sinif etiketi: 1 (Hastalik var) ya da 0 (Hastalik yok)."""
    html = kutu[-1]
    assert ("pill p1" in html) != ("pill p0" in html)
    return 1 if "pill p1" in html else 0


def test_rf_karti_etiketi_predict_ile_ayni_rapor_03(kart_yakala):
    sn = po.oku((RAPORLAR / "rapor_03.pdf").read_bytes())
    Xq = tahmin._satir(sn.degerler)
    tahmin._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
    assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0])


def test_rf_karti_etiketi_predict_ile_ayni_veri_ornegi(kart_yakala, xy):
    X, _ = xy
    rng = np.random.RandomState(0)
    for i in rng.choice(len(X), 40, replace=False):
        Xq = X.iloc[[i]]
        tahmin._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
        assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0]), i


def test_rf_karti_celiski_notu(kart_yakala):
    tahmin._sonuc_karti("Random Forest", 0, 17, (240, 500, 1))   # oy cogunlugu yok, sinif var
    assert "farklı yönde" in kart_yakala[-1] and "pill p1" in kart_yakala[-1]
    tahmin._sonuc_karti("Random Forest", 0, 17, (400, 500, 1))
    assert "farklı yönde" not in kart_yakala[-1]
