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

# numpy: sayisal diziler. pandas: tablo okuma. pytest: test calistirici (fixture, parametrize, skipif ve monkeypatch buradan gelir).
import numpy as np
import pandas as pd
import pytest
# AppTest: Streamlit sayfasini tarayici acmadan, kod icinden calistirip sinamayi saglar.
from streamlit.testing.v1 import AppTest

# Proje kokunu ve panel klasorunu bulur, panel modullerini import edilebilir yapar.
KOK = Path(__file__).resolve().parent.parent
PANEL = KOK / "panel"
sys.path.insert(0, str(PANEL))

# Bu import satirlari sys.path'e panel klasoru eklendikten sonra yapilmak zorundadir, bu yuzden dosyanin basinda degildir. noqa E402 bunu stil denetimine bildirir.
import app  # noqa: E402
import ornek_rapor_uret as uret  # noqa: E402
import pdf_oku as po  # noqa: E402
import tema  # noqa: E402
import veriler as v  # noqa: E402
from kaynak.veri import OZELLIKLER, SAYISAL, yukle_veri  # noqa: E402
# Panel modulleri (app, tema, veriler, pdf_oku, ornek_rapor_uret) dogrudan ice aktarilir.

# Sabitler: sayfa dosyasi, ornek rapor klasoru, panelde ve raporlarda yasak karakterler, sayfadaki model adlari, panel kodu dosyalari.
# APP: panel sayfasinin dosya yolu (AppTest bunu calistirir).
APP = str(PANEL / "app.py")
# RAPORLAR: sentetik ornek PDF raporlarinin klasoru.
RAPORLAR = PANEL / "ornek_raporlar"
# YASAK_KARAKTER: panelde ve raporlarda bulunmamasi gereken isaret karakterleri.
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
# MODELLER: panelde secilebilen dort modelin ekrandaki adlari.
MODELLER = ["K-NN", "Lojistik regresyon", "Random Forest", "SVM"]
# PANEL_KODLARI: panel klasorundeki tum Python dosyalari. glob dosyalari bulur, sorted ada gore siralar.
PANEL_KODLARI = sorted(PANEL.glob("*.py"))
# Hasta girdisi ve PDF'i isleyen kodlar: rapor ureten betik ayri tutulur, o hasta verisi islemez.
# Hasta girdisi ve PDF'in islendigi panel kodu (rapor ureten betik ayri, hasta verisi islemez)
# HASTA_KODLARI: yukaridaki listeden ornek rapor ureten betik cikarilmis hali.
HASTA_KODLARI = [p for p in PANEL_KODLARI if p.name != "ornek_rapor_uret.py"]


# Yardimci: AppTest ile paneli calistirir (zaman asimi genis, ilk model kurulumu yavas olabilir).
def _at():
    # AppTest.from_file: sayfa dosyasindan test nesnesi kurar. default_timeout: bir calistirma icin saniye cinsinden en uzun bekleme.
    return AppTest.from_file(APP, default_timeout=240)


# Veri yuklemesi modul basina bir kez yapilir.
@pytest.fixture(scope="module")
def xy():
    # Fixture: testin parametre olarak adini yazdigi hazirlik fonksiyonu, pytest sonucu otomatik verir. scope=module: dosya basina bir kez calisir.
    # X: ozellik tablosu, y: 0/1 hedef.
    return yukle_veri()


# ---- guvenilirlik: yalnizca CV tablosu -------------------------------------
# Guvenilirlik kutusundaki sayilar yalnizca kayitli capraz dogrulama tablosundan gelir ve bicim dogrudur (ortalama, standart sapma, katman, tekrar, yuzde ve virgul).
# parametrize: ayni test dort model adi icin ayri ayri calisir.
@pytest.mark.parametrize("ad", MODELLER)
def test_guvenilirlik_tablodan_gelir(ad):
    # tablo: kayitli capraz dogrulama sonuc tablosu, satirlar model adiyla secilir.
    tablo = pd.read_csv(KOK / "sonuclar" / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    # ort ve sd: tablodaki ortalama dogruluk ve standart sapma.
    ort, sd = float(tablo.loc[ad, "dogruluk_ort"]), float(tablo.loc[ad, "dogruluk_std"])
    # g: panelin guvenilirlik fonksiyonunun dondurdugu sozluk.
    g = v.guvenilirlik(ad)
    # Panelin gosterdigi ortalama ve sapma tablodakiyle birebir ayni olmali. Farkliysa panel sayiyi baska kaynaktan almis demektir.
    assert g["ort"] == ort and g["std"] == sd
    # Katman ve tekrar sayilari da tablodan gelmeli.
    assert g["n_katman"] == int(tablo.loc[ad, "n_katman"]) and g["tekrar"] == int(tablo.loc[ad, "tekrar"])
    # aralik = ortalama +- 1 sd, yuzde, virgullu ondalik (bagimsiz bicimleme)
    # sayi: ortalama dogrulugun yuzde olarak tek ondalikla yazilmis hali, ondalik ayraci virgul (ornegin 0,838 icin %83,8).
    sayi = f"%{ort * 100:.1f}".replace(".", ",")
    # alt ve ust: ortalamadan bir standart sapma cikarilip eklenmis degerler, yuzde olarak tam sayiya yuvarlanmis.
    alt, ust = f"%{(ort - sd) * 100:.0f}", f"%{(ort + sd) * 100:.0f}"
    # Panelin sayi metni bagimsiz hesaplananla ayni olmali.
    assert g["sayi"] == sayi
    # Aralik metni sayi ile alt ve ust sinirlardan olusan sabit kalipta olmali.
    assert g["aralik"] == f"{sayi} (genelde {alt} ile {ust} arası)"
    # Aralik metninde ondalik nokta kalmamali, ayrac hep virgul olmali.
    assert "." not in g["aralik"]


# Aralik metni ornekte ve uc durumlarda (sd sifir, ust sinir 1'i, alt sinir 0'i asmaz) dogru bicimlenir.
def test_aralik_bicimi_ornek():
    # Elle hesap: ortalama 0,838 ve sapma 0,045 icin alt sinir 0,793 (yuzde 79) ve ust sinir 0,883 (yuzde 88) olur.
    assert tema.aralik(0.838, 0.045) == "%83,8 (genelde %79 ile %88 arası)"
    # Sapma sifir ise aralik yazilmaz, her testte ayni denir.
    assert tema.aralik(0.5, 0.0) == "%50,0 (her testte aynı)"
    # Ust sinir 0,98 + 0,05 = 1,03 olurdu, 1'e kirpilir ve %100 yazilir.
    assert tema.aralik(0.98, 0.05) == "%98,0 (genelde %93 ile %100 arası)"   # ust sinir 1'i asmaz
    # Alt sinir 0,03 - 0,05 = -0,02 olurdu, 0'a kirpilir ve %0 yazilir.
    assert tema.aralik(0.03, 0.05) == "%3,0 (genelde %0 ile %8 arası)"       # alt sinir 0'in altina inmez


# Panel kodunda skor hesaplayan cagri yoktur: basari sayilari egitim verisinden hesaplanmaz, yalnizca CSV'den okunur.
def test_guvenilirlik_egitim_skoru_kullanmaz():
    """Panel kodunda skor hesaplayan cagri yok, basari sayilari yalnizca CSV'den."""
    # yasak: skor hesaplayan fonksiyon adlari. Panel bunlari cagirirsa basari sayisi egitim verisinden uretilmis olabilir.
    yasak = {"score", "accuracy_score", "cross_val_score", "cross_validate", "cross_val_predict", "recall_score",
             "roc_auc_score", "f1_score", "precision_score", "balanced_accuracy_score"}
    # Her panel dosyasi gezilir.
    for yol in PANEL_KODLARI:
        # ast.parse: dosyayi calistirmadan sozdizim agacina cevirir.
        agac = ast.parse(yol.read_text(encoding="utf-8"))
        # ast.walk: agactaki tum dugumleri gezer. Yalniz fonksiyon cagrilari (ast.Call) incelenir.
        for d in ast.walk(agac):
            if isinstance(d, ast.Call):
                # ad: cagrilan fonksiyonun adi. nesne.yontem() icin attr alaninda, duz fonksiyon icin id alanindadir.
                ad = d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", "")
                # Cagri yasak listesinde ise test dosya adini ve cagriyi yazarak basarisiz olur.
                assert ad not in yasak, f"{yol.name}: {ad}"
    # veriler.py kaynak metni okunur.
    kaynak = (PANEL / "veriler.py").read_text(encoding="utf-8")
    # Dosya adi kaynakta gecmiyorsa panel sayilari baska yerden aliyor olabilir.
    assert "karsilastirma_tablo.csv" in kaynak


# ---- panel modelleri ve on isleme ------------------------------------------
# Panel modeli on isleme hattiyla birlikte kurulur (ilk adim 'on', doldurma medyan) ve tahmin yapabilir.
# parametrize: ayni test dort model adi icin ayri ayri calisir.
@pytest.mark.parametrize("ad", ["knn", "lr", "rf", "svm"])
def test_panel_modeli_tum_veride_fit_ve_onisleme_hattinda(ad, xy):
    X, _ = xy
    # m: panelin tum veride egitilmis modeli.
    m = v.model_getir(ad)
    # Ilk adim on isleme olmali. Sizintisiz hat bu adimla baslar.
    assert m.steps[0][0] == "on"                      # kaynak.veri on isleme ColumnTransformer ilk adim
    # On isleme hattinin sayisal alt hattinda doldurma stratejisi medyan olmali. Eksikler egitim medyaniyla doldurulur.
    assert m.named_steps["on"].transformers_[0][1].named_steps["doldur"].strategy == "median"
    # Ilk 3 satir icin tahmin uretebilmeli, yani cikti (3,) sekilli olmali.
    assert m.predict(X.iloc[:3]).shape == (3,)


# Bilinmiyor secilen ca ve thal eksik deger (nan) olur, tum modeller tahmin yapar, LR etkileri 13 ozelligin hepsini kapsar.
def test_bilinmiyor_ca_thal_destegi(xy):
    X, _ = xy
    # g: panel formunun degerleri. Her ozellik icin egitim medyani kullanilir.
    g = {c: float(X[c].median()) for c in OZELLIKLER}
    # ca ve thal icin Bilinmiyor secenegi secilir.
    g["ca"] = app.BILINMIYOR
    g["thal"] = app.BILINMIYOR
    # satir: panelin ic fonksiyonuyla kurulan tek satirlik tablo. Bilinmiyor secenekleri eksik deger (NaN) olur.
    satir = app._satir(g)
    # Tablo (1, 13) sekilli olmali ve ca ile thal hucreleri eksik olmali. all(axis=None) tum hucreleri birlikte kontrol eder.
    assert satir.shape == (1, 13) and satir[["ca", "thal"]].isna().all(axis=None)
    # Dort modelin hepsi eksik degerli satir icin tek tahmin uretebilmeli. Doldurma hatta oldugu icin hata vermemeli.
    for ad in ["knn", "lr", "rf", "svm"]:
        assert v.model_getir(ad).predict(satir).shape == (1,)
    # bilinmeyen deger egitimdeki medyan/mod ile doldurulur, satir tutarli kalir
    # etki: ozellik adi ve etki sozlugu. Fonksiyon uc deger dondurur, burada yalniz etki kullanilir.
    etki, _, _ = v.lr_etkileri(satir)
    # 13 ozelligin hepsi icin etki bulunmali. Eksik ozellik varsa aciklama tam degildir.
    assert set(etki) == set(OZELLIKLER)


# LR aciklamasi tutarlidir: ozellik etkilerinin toplami ile taban, modelin karar degerine esittir.
def test_lr_etkileri_toplami_karar_degerine_esit(xy):
    X, _ = xy
    # q: ornek tek hasta (10. satir).
    q = X.iloc[[10]]
    # etki: ozellik etkileri, taban: ortalama hasta icin karar degeri, karar: modelin kendi karar degeri.
    etki, taban, karar = v.lr_etkileri(q)
    # Etkilerin toplami ile taban, modelin karar degerine esit olmali. Boylece ozellik etkileri karar degerini tam aciklar. approx: ondalik yuvarlama farkina 1e-9'a kadar izin verir.
    assert sum(etki.values()) + taban == pytest.approx(karar, abs=1e-9)


# Ornek rapor 05 icin model ciktilari, rapor anahtarindaki beklenen yonlerle uyumludur (K-NN ve RF hastalik yok, LR ve SVM hastalik var yonunde).
def test_model_cikti_sozlesmesi_ornek_raporlar():
    """Sentetik raporlarin model ciktilari ANAHTAR.md'deki ayristirma iddiasini destekler (rapor 05)."""
    # hasta: rapor 05 PDF'inden okunan degerlerle kurulan tek satirlik tablo. Bilinmiyor yazan alanlar eksik deger (NaN) olur.
    hasta = pd.DataFrame([{c: (np.nan if x == po.BILINMIYOR else float(x)) for c, x in
                           po.oku((RAPORLAR / "rapor_05.pdf").read_bytes()).degerler.items()}], columns=OZELLIKLER)
    # knn: panelin K-NN modeli.
    knn = v.model_getir("knn")
    # Komsulari bulmak icin hasta once on isleme adimlarindan gecirilir (knn[:-1]). kneighbors en yakin komsularin mesafe ve indekslerini verir, mesafe atilir.
    _, idx = knn.named_steps["knn"].kneighbors(knn[:-1].transform(hasta))
    # y: egitim etiketleri. Komsularin etiketleri buradan alinir.
    _, y = yukle_veri()
    # oran: komsular arasinda Hastalik var olanlarin orani.
    oran = y.iloc[idx[0]].mean()
    # lr: lojistik regresyonun Hastalik var olasiligi. svm: karar degeri (SVM olasilik vermez). rf: Random Forest'in Hastalik var olasiligi.
    lr = v.model_getir("lr").predict_proba(hasta)[0, 1]
    svm = v.model_getir("svm").decision_function(hasta)[0]
    rf = v.model_getir("rf").predict_proba(hasta)[0, 1]
    # K-NN orani ve RF olasiligi 0,5'in altinda olmali (Hastalik yok yonu).
    assert oran < 0.5 and rf < 0.5       # K-NN ve RF hastalik yok yonunde
    # LR olasiligi 0,5'in ustunde, SVM karar degeri pozitif olmali (Hastalik var yonu). Bu ayrisma ornek raporun anahtar dosyasindaki iddiadir.
    assert lr > 0.5 and svm > 0          # LR ve SVM hastalik var yonunde


# ---- sonuc karti: mutlak risk degil ----------------------------------------
# Yardimci duzenek: tema.cerceve cagrilarini yakalayip kart HTML'ini listeye toplar (iframe cizilmeden).
# fixture: testin parametre olarak adini yazdigi hazirlik fonksiyonu. monkeypatch: pytest'in yerlesik duzenegi, test bitince yaptigi degisiklikleri geri alir.
@pytest.fixture
def kart_yakala(monkeypatch):
    # kutu: yakalanan kart govdelerinin listesi.
    kutu = []
    # monkeypatch.setattr: tema.cerceve yerine govdeyi kutuya ekleyen bir lambda konur. Boylece kart HTML'i ekrana cizilmeden okunabilir.
    monkeypatch.setattr(tema, "cerceve", lambda govde, *a, **k: kutu.append(govde))
    # Test bu listeyi parametre olarak alir ve icindeki kartlari inceler.
    return kutu


# Sonuc kartlari mutlak risk iddiasi tasimaz: belirsizlik ve 'risk yuzdesi degildir' uyarilari bulunur.
def test_sonuc_kartlari_mutlak_risk_demez(kart_yakala):
    # _sonuc_karti(model adi, hasta komsu sayisi, toplam komsu sayisi, yonteme ozgu deger) her cagrida bir kart HTML'i uretir ve kutuya ekler.
    # K-NN 17 komsunun 9'unda hastalik var: oran 0,53, net cogunluk yok, kart Belirsiz denmeli.
    app._sonuc_karti("K-NN", 9, 17, None)
    # K-NN 17 komsunun 17'sinde hastalik var: net cogunluk.
    app._sonuc_karti("K-NN", 17, 17, None)
    # LR icin deger olasiliktir (0,62).
    app._sonuc_karti("Lojistik regresyon", 0, 17, 0.62)
    # RF icin deger (hasta diyen agac sayisi, toplam agac sayisi, modelin tahmin sinifi) uclusudur.
    app._sonuc_karti("Random Forest", 0, 17, (300, 500, 0))
    # SVM icin deger karar fonksiyonu degeridir (0,4).
    app._sonuc_karti("SVM", 0, 17, 0.4)
    # Kutudaki bes kart cagri sirasiyla ayristirilir.
    knn_belirsiz, knn_net, lr, rf, svm = kart_yakala
    # Belirsiz uyarisi yalniz 9/17 kartinda olmali, net kartta olmamali.
    assert "Belirsiz" in knn_belirsiz and "Belirsiz" not in knn_net
    # K-NN net karti ve LR karti 'mutlak risk degildir' uyarisini tasimali.
    assert "mutlak risk değildir" in knn_net and "mutlak risk değildir" in lr
    # RF ve SVM kartlari 'risk yuzdesi degildir' uyarisini tasimali.
    assert "risk yüzdesi değildir" in rf and "risk yüzdesi değildir" in svm
    # LR karti skoru 'Modelin hastalik var skoru' ifadesiyle gostermeli.
    assert "Modelin hastalık var skoru" in lr


# ---- AppTest: tek sayfa, dort model ----------------------------------------
# Yardimci: sayfadaki tum gorunen metin, HTML govdesi, dugme ve secim etiketlerini tek metinde toplar.
def _metinler(at):
    """Sayfadaki tum gorunen metin ve html govdeleri."""
    # Sayfadaki html ve markdown ogelerinin metni.
    parcalar = [e.value for e in at.get("html")] + [e.value for e in at.markdown]
    # Dugme ve secim kutusu etiketleri.
    parcalar += [e.label for e in at.button] + [str(e.label) for e in at.selectbox]
    # iframe icindeki kart govdeleri. getattr: oge value tasimiyorsa bos metin alinir.
    parcalar += [str(getattr(e, "value", "")) for e in at.get("iframe")]
    # Hepsi tek metinde birlestirilir. Testler bu metinde arama yapar.
    return "\n".join(str(p) for p in parcalar)


# Tahmin sayfasi hatasiz acilir ve dort model de calisir, her modelin guvenilirlik sayisi sayfada gorunur.
def test_tahmin_sayfasi_acilir_ve_dort_model_calisir():
    # AppTest nesnesi kurulur ve run() ile sayfa kodu bir kez calistirilir.
    at = _at().run()
    # at.exception: sayfa calisirken yakalanmamis hata varsa dolu olur. Bos olmali.
    assert not at.exception
    # Ilk acilista secili model K-NN olmali.
    assert at.radio(key="model_sec").value == "K-NN"
    # Dort modelin her biri secilip sayfa yeniden calistirilir.
    for ad in MODELLER:
        # set_value ile radyo dugmesinde model secilir, run() ile sayfa yeniden calisir.
        at.radio(key="model_sec").set_value(ad).run()
        # Her modelde hata olmamali. Mesajdaki model adi hatanin hangi modelde oldugunu gosterir.
        assert not at.exception, ad
        # Secim gercekten degismis olmali.
        assert at.radio(key="model_sec").value == ad
        # Sayfadaki tum gorunen metin toplanir.
        metin = _metinler(at)
        # Modelin guvenilirlik sayisi ve aralik eki ekranda gorunmeli.
        assert v.guvenilirlik(ad)["sayi"] in metin
        assert v.guvenilirlik(ad)["aralik_ek"] in metin
    # Yan menu bos olmali. Panel tek sayfadir.
    assert len(at.sidebar) == 0 or not any(len(c.children) for c in at.sidebar)


# Yalnizca tahmin sayfasi vardir: K-Means, veri kesfi gibi baska sayfalar ve yan menu yoktur, tibbi uyari gorunur.
def test_yalniz_tahmin_sayfasi():
    # Panel klasorunde tam bu bes dosya olmali. Baska sayfa ya da betik eklenirse test bunu fark eder.
    assert [p.name for p in PANEL_KODLARI] == ["app.py", "ornek_rapor_uret.py", "pdf_oku.py", "tema.py", "veriler.py"]
    # Cok sayfali yapiyi gosteren sayfalar klasoru olmamali.
    assert not (PANEL / "sayfalar").exists()
    # Sayfa calistirilir ve gorunen metin toplanir.
    at = _at().run()
    metin = _metinler(at)
    # Tibbi uyari ekranda gorunmeli.
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    # Kapsam disi sayfa ve bolum adlari ekranda gecmemeli.
    for yasak in ("K-Means", "Küme", "Veri keşfi", "Model karşılaştırması", "Eşik ve hatalar"):
        # Adlardan biri metinde gecerse mesajda hangisi oldugu gorunur.
        assert yasak not in metin, yasak
    # Yan menu bos olmali.
    assert len(at.sidebar) == 0 or not any(len(c.children) for c in at.sidebar)


# Tema dugmesi acik ve koyu tema arasinda gecis yapar.
def test_tema_dugmesi_degistirir():
    at = _at().run()
    # Ilk durumda tema acik olmali.
    assert at.session_state["tema"] == "acik"
    # Dugmeye tiklayinca tema koyu olmali ve sayfa hata vermemeli.
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "koyu" and not at.exception
    # Tekrar tiklayinca tema acik duruma donmeli.
    at.button(key="tema_dugme").click().run()
    assert at.session_state["tema"] == "acik"


# Formdan ca ve thal 'Bilinmiyor' secilince tum modeller hatasiz calisir.
def test_ca_thal_bilinmiyor_formdan():
    at = _at().run()
    # ca ve thal secim kutularinda Bilinmiyor secilir.
    at.selectbox(key="f_ca").set_value(app.BILINMIYOR)
    at.selectbox(key="f_thal").set_value(app.BILINMIYOR).run()
    # Sayfa hata vermemeli.
    assert not at.exception
    # Her modelle sayfa yeniden calistirilip hata olmadigi gorulur.
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Bos alan varsa tahmin yapilmaz ve eksik alan uyarisi gosterilir.
def test_bos_alan_tahmini_engeller():
    at = _at().run()
    # Kolesterol alani bosaltilir. Kullanicinin alani silmesine denktir.
    at.session_state["f_chol"] = None
    # Sayfa yeniden calistirilir.
    at.run()
    # Bos alan hataya yol acmamali.
    assert not at.exception
    # Model secici yok, yani tahmin yapilmamis olmali.
    assert len(at.radio) == 0                      # model secici yok, tahmin yapilmadi
    # Kullaniciya eksik alan uyarisi gosterilmeli.
    assert "Doldurulmadan tahmin yapılmaz" in _metinler(at)


# ---- PDF akisi (AppTest file_uploader ile) ---------------------------------
# Yardimci: ornek rapor dosyasini PDF yukleme kutusuna yukler.
def _yukle(at, ad):
    # yol: yuklenecek ornek rapor dosyasi.
    yol = RAPORLAR / ad
    # file_uploader'a (dosya adi, baytlar, tur) uclusu verilir ve sayfa yeniden calisir. Tarayicida dosya secmeye denktir.
    at.get("file_uploader")[0].set_value((ad, yol.read_bytes(), "application/pdf")).run()


# PDF akisi: onaylanmadan tahmin yok, onaydan sonra var, onaydan sonra deger degisirse yeniden onay gerekir.
def test_pdf_akisi_onaysiz_tahmin_yok_onayla_tahmin_var():
    at = _at().run()
    # Rapor 01 yuklenir.
    _yukle(at, "rapor_01.pdf")
    # Yukleme hataya yol acmamali.
    assert not at.exception
    # PDF akisi baslamis olmali.
    assert at.session_state["pdf_aktif"] is True
    # Form alanlari PDF'ten okunan degerlerle dolmus olmali. Rapor 01 icin yas 44 ve gogus agrisi turu 2.
    assert at.session_state["f_age"] == 44 and at.session_state["f_cp"] == 2
    # Onay verilmedi, bu yuzden model secici ve tahmin cizilmemis olmali.
    assert len(at.radio) == 0                     # onay yok, tahmin yok
    # Ekranda onay bekleniyor yazisi olmali.
    assert "Onay bekleniyor" in _metinler(at)
    # Onay dugmesine tiklanir.
    at.button(key="pdf_onay_dugme").click().run()
    # Onay hataya yol acmamali.
    assert not at.exception
    # Onaydan sonra model secici gorunur ve K-NN secili gelir.
    assert at.radio(key="model_sec").value == "K-NN"
    # onaydan sonra deger degisirse yeniden onay gerekir
    # Yas alani elle degistirilir. Deger onaylanmis PDF'ten farkli oldugu icin onay gecersiz olur.
    at.number_input(key="f_age").set_value(50).run()
    # Onay dusmeli, bu yuzden model secici yok olmali.
    assert len(at.radio) == 0


# Ca ve thal 'Bilinmiyor' yazan rapor 04 forma dogru yazilir ve dort modelle tahmin yapilir.
def test_pdf_akisi_bilinmiyor_rapor_04():
    at = _at().run()
    # Rapor 04 yuklenir.
    _yukle(at, "rapor_04.pdf")
    # Rapor 04'te ca ve thal Bilinmiyor yazar, form alanlarina da Bilinmiyor secenegi yazilmali.
    assert at.session_state["f_ca"] == app.BILINMIYOR and at.session_state["f_thal"] == app.BILINMIYOR
    # Onaylanir.
    at.button(key="pdf_onay_dugme").click().run()
    # Onay hataya yol acmamali.
    assert not at.exception
    # Dort modelle de tahmin yapilir ve hata olmadigi gorulur.
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Rapor 05 yuklenir, onaylanir ve dort modelle tahmin yapilir.
def test_pdf_akisi_rapor_05_dort_model():
    at = _at().run()
    # Rapor 05 yuklenir ve onaylanir.
    _yukle(at, "rapor_05.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    # Dort modelle de tahmin yapilir ve hata olmadigi gorulur.
    for ad in MODELLER:
        at.radio(key="model_sec").set_value(ad).run()
        assert not at.exception, ad


# Rapor 06 (bozuk) reddedilen alanlari listeler, tahmin yapilmaz ve onay dugmesi kapali kalir.
def test_pdf_akisi_rapor_06_hata_listesi_tahmin_yok():
    at = _at().run()
    # Rapor 06 (bozuk) yuklenir.
    _yukle(at, "rapor_06.pdf")
    # Bozuk rapor sayfayi cokertmemeli.
    assert not at.exception
    # Sayfadaki tum gorunen metin toplanir.
    metin = _metinler(at)
    # Ekranda uc alanin reddedildigi yazmali.
    assert "3 alan reddedildi" in metin
    # Reddedilen alanlarin Turkce adlari listede gorunmeli.
    for ad in ("Dinlenme kan basıncı", "Serum kolesterol", "Egzersizle ST çökmesi"):
        assert ad in metin
    # Tahmin yapilmamali.
    assert len(at.radio) == 0
    # Onay dugmesi kapali (disabled) olmali.
    assert at.button(key="pdf_onay_dugme").disabled is True


# Sablon disi dosya reddedilir, tahmin yapilmaz.
def test_pdf_akisi_sablon_disi_dosya():
    # Sayfa acilir.
    at = _at().run()
    # Dosya turu pdf diye bildirilir ama icerik PDF degildir.
    at.get("file_uploader")[0].set_value(("x.pdf", b"bu bir pdf degil", "application/pdf")).run()
    # Sayfa cokmemeli.
    assert not at.exception
    metin = _metinler(at)
    # Ekranda okunamadi ve tahmin yapilmadi ifadeleri bulunmali.
    assert "okunamadı" in metin and "Tahmin yapılmadı" in metin
    # Tahmin yapilmamali.
    assert len(at.radio) == 0


# ---- sizinti ve disk yazma yok ---------------------------------------------
# Panel kodunda disk yazma veya gecici dosya olusturma cagrisi arayan testlerin yasak cagri listesi.
YAZMA_CAGRILARI = {"write", "write_text", "write_bytes", "to_csv", "to_pickle", "to_json", "to_excel", "savefig",
                   "save", "dump", "mkdir", "touch", "unlink", "rename", "copyfile", "copytree", "rmtree",
                   "NamedTemporaryFile", "mkstemp", "mkdtemp", "TemporaryDirectory", "TemporaryFile", "writelines"}


# Panel kodunda dosya yazma, gecici dosya ya da yazma modunda open cagrisi yoktur (hasta girdisi diske gitmez).
# parametrize: hasta girdisini isleyen her kod dosyasi icin ayri calisir. ids: test adinda dosya adi gorunur.
@pytest.mark.parametrize("yol", HASTA_KODLARI, ids=lambda p: p.name)
def test_panel_kodu_diske_yazmaz(yol):
    # Dosya sozdizim agacina cevrilir.
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    # Yalniz fonksiyon cagrilari incelenir, diger dugumler atlanir.
    for d in ast.walk(agac):
        if not isinstance(d, ast.Call):
            continue
        # ad: cagrilan fonksiyonun adi.
        ad = d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", "")
        # Yazma cagrisi bulunursa dosya adi, satir numarasi ve cagri mesajda gorunur.
        assert ad not in YAZMA_CAGRILARI, f"{yol.name}:{d.lineno} {ad}"
        # open ayrica kontrol edilir cunku okuma modunda serbesttir, yazma modunda yasaktir.
        if ad == "open":
            # mod: open'a verilen ikinci arguman. Verilmediyse varsayilan okuma modudur (r).
            mod = d.args[1].value if len(d.args) > 1 and isinstance(d.args[1], ast.Constant) else "r"
            # Mod anahtar sozcukle verilmisse (mode=...) o deger alinir.
            for k in d.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mod = k.value.value
            # Mod w, a, x ya da + iceriyorsa dosyaya yazilir, test basarisiz olur.
            assert not set(str(mod)) & set("wax+"), f"{yol.name}:{d.lineno} open modu {mod}"


# PDF yukle, onayla, tahmin et akisi sirasinda panel klasorundeki hicbir dosya degismez.
def test_pdf_akisi_diske_yazmaz(tmp_path, monkeypatch):
    """AppTest ile rapor yuklenir, onaylanir, tahmin edilir. Proje agaci degismez."""
    # anlik: panel klasorundeki her dosyanin son degisme zamanini (nanosaniye) verir.
    def anlik():
        # __pycache__ atlanir, cunku Python bunu kendiliginden gunceller.
        return {str(p.relative_to(KOK)): p.stat().st_mtime_ns for p in PANEL.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}
    # once: akistan onceki durum.
    once = anlik()
    # Rapor yuklenir, onaylanir ve tahmin edilir.
    at = _at().run()
    _yukle(at, "rapor_02.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    # Akis hata vermemeli.
    assert not at.exception
    # Akistan sonra dosya listesi ve degisme zamanlari ayni olmali. Degisirse panel diske yazmis demektir.
    assert anlik() == once


# ---- yasak karakter, noktali virgul, surec ifadeleri -----------------------
# Yardimci: metinde yasak karakter varsa listeler.
def _ascii_disi_yasak(metin):
    # Yasak karakter listesinden metinde gecenler dondurulur.
    return [ch for ch in YASAK_KARAKTER if ch in metin]


# Panel kodunda ve ayar dosyasinda yasak karakter yoktur (yorumlar ve dizeler dahil).
@pytest.mark.parametrize("yol", PANEL_KODLARI + [PANEL / ".streamlit" / "config.toml"], ids=lambda p: p.name)
def test_panel_kaynagi_yasak_karakter_yok(yol):
    # Dosyanin tum metni (yorumlar ve dizeler dahil) okunur ve yasak karakter bulunmamali.
    assert not _ascii_disi_yasak(yol.read_text(encoding="utf-8"))


# Ornek rapor anahtar dosyasinda yasak karakter yoktur.
def test_ornek_rapor_ve_anahtar_yasak_karakter_yok():
    # Anahtar dosyasinda yasak karakter bulunmamali.
    assert not _ascii_disi_yasak((RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8"))


# Yardimci: Python kaynagindaki kullaniciya gorunen dize sabitlerini (CSS ve JS atlanarak, HTML etiketleri atilmis) verir.
def _kullanici_metinleri(yol):
    """Python kaynagindaki dize sabitlerinden HTML etiketleri atilmis kullanici metinleri.

    CSS ve JS bloklari (suslu parantez, betik anahtar sozcukleri ya da bosluksuz bitisik CSS bildirimleri iceren) kod sayilir ve atlanir: bunlarda noktali virgul sozdizimidir. Geri kalan her dize kullaniciya gorunen Turkce metin sayilir. Turkce metinde noktali virgulden sonra bosluk bulunur, bu yuzden CSS ile karismaz.
    """
    # agac: dosyanin sozdizim agaci.
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    # belge_dizeleri: modul, fonksiyon ve sinif docstring'leri. Bunlar kullaniciya gosterilmez, atlanir.
    belge_dizeleri = set()
    for d in ast.walk(agac):
        # Docstring tasiyabilen dugumler: modul, fonksiyon, sinif.
        if isinstance(d, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            # get_docstring: dugumun docstring'ini verir. clean=False: girintiler oldugu gibi kalir.
            ic = ast.get_docstring(d, clean=False)
            if ic:
                belge_dizeleri.add(ic)
    # ic_dugumler: f-dizelerin icindeki dugumlerin kimlikleri. f-dize butun olarak ele alinir, parcalari ayri dize sayilmaz.
    ic_dugumler = {id(k) for d in ast.walk(agac) if isinstance(d, ast.JoinedStr) for k in ast.walk(d) if k is not d}
    # Tum dugumler gezilir.
    for d in ast.walk(agac):
        # f-dize icindeki parca dugumleri atlanir.
        if id(d) in ic_dugumler:
            continue
        if isinstance(d, ast.JoinedStr):
            # f-dize: ifade yerlerine bir isaret konur, boylece etiketler parcalara bolunmeden temizlenir
            s = "".join(p.value if isinstance(p, ast.Constant) else "X" for p in d.values)
        # Duz dize sabiti (docstring degilse) kullanici metni adayidir.
        elif isinstance(d, ast.Constant) and isinstance(d.value, str) and d.value not in belge_dizeleri:
            s = d.value
        # Baska turdeki dugumler atlanir.
        else:
            continue
        # CSS, JS ve stil bloklari kod sayilir ve atlanir. Bunlarda noktali virgul sozdizimidir.
        if "{" in s or "}" in s or "function" in s or "var " in s or "style>" in s or "url(" in s or s == ";":
            continue
        # HTML etiketleri bosluga cevrilerek atilir, geriye gorunen metin kalir.
        s = re.sub(r"<[^>]*>", " ", s)
        if re.search(r"[a-z-]+:[^;\s]+;[a-z-]+:", s):   # bitisik CSS bildirimleri (bosluksuz), yazi degil
            continue
        # yield: metin dondurulur ve fonksiyon bir uretec olur, cagiran for dongusuyle teker teker alir.
        yield s


# Kullaniciya gorunen metinlerde noktali virgul yoktur.
# parametrize: hasta girdisini isleyen her kod dosyasi icin ayri calisir.
@pytest.mark.parametrize("yol", HASTA_KODLARI, ids=lambda p: p.name)
def test_kullanici_metinlerinde_noktali_virgul_yok(yol):
    # Her kullanici metni teker teker alinir.
    for s in _kullanici_metinleri(yol):
        # Noktali virgul bulunursa dosya adi ve metnin ilk 60 karakteri hata mesajinda gorunur.
        assert ";" not in s, (yol.name, s[:60])


# Ekrana basilan sayfada (stil ve etiketler haric) noktali virgul ve yasak karakter yoktur.
def test_gorunen_sayfada_noktali_virgul_ve_yasak_karakter_yok():
    at = _at().run()
    # Rapor 01 yuklenir ve onaylanir, boylece sonuc kartlari da sayfada olur.
    _yukle(at, "rapor_01.pdf")
    at.button(key="pdf_onay_dugme").click().run()
    # metin: sayfadaki tum gorunen metin.
    metin = _metinler(at)
    # Stil bloklari cikarilir, CSS icindeki noktali virgul normaldir. re.S: nokta yeni satirlari da kapsar.
    govde = re.sub(r"<style.*?</style>", " ", metin, flags=re.S)
    # Kalan HTML etiketleri de cikarilir, yalniz gorunen metin kalir.
    govde = re.sub(r"<[^>]*>", " ", govde)
    # Gorunen metinde noktali virgul olmamali.
    assert ";" not in govde
    # Yasak karakter tum metinde (etiketler dahil) olmamali.
    assert not _ascii_disi_yasak(metin)


# PDF okuma mesajlarinda ve genel hatalarda noktali virgul yoktur.
def test_pdf_sonuc_mesajlarinda_noktali_virgul_yok():
    # Alti ornek rapor okunur.
    for no in range(1, 7):
        sn = po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())
        # hatalar: (alan adi, mesaj) ciftleri. Hicbirinde noktali virgul olmamali.
        for ad, m in sn.hatalar:
            assert ";" not in m and ";" not in ad
    # Bos, bozuk ve kisa sahte PDF icin de genel hata metninde noktali virgul olmamali.
    for bayt in (b"", b"bozuk", b"%PDF-1.4 x"):
        assert ";" not in po.oku(bayt).genel_hata


# Panel kodunda, ornek raporlarda ve ayar dosyasinda yasak ifadeler ve mutlak yol yoktur.
def test_surec_ifadesi_ve_mutlak_yol_yok():
    # desen: yasak ifadeler tek duzenli ifadede birlestirilir. Parcalar toplanarak yazilmistir ki bu dosyanin kendisi yasak ifadeleri duz metin olarak icermesin. re.I: buyuk kucuk harf fark etmez.
    desen = re.compile("|".join(["clau" + "de", "anthro" + "pic", "denet" + "ci", "uret" + "ici", r"\baj" + "an", "/ho" + "me/",
                                 "proto" + "tip", "ken" + "dim"]), re.I)
    # Taranan dosyalar: panel kodlari, rapor anahtari ve ayar dosyasi.
    dosyalar = PANEL_KODLARI + [RAPORLAR / "ANAHTAR.md", PANEL / ".streamlit" / "config.toml"]
    for yol in dosyalar:
        # findall: eslesen tum ifadeleri liste yapar. Liste bos olmali.
        bulunan = desen.findall(yol.read_text(encoding="utf-8"))
        # Bulunursa dosya adi ve bulunan ifadeler mesajda gorunur.
        assert not bulunan, (yol.name, bulunan)
    # Alti PDF raporun sayfa metinleri de ayni desenle taranir.
    for no in range(1, 7):
        # pypdf ile her sayfanin metni cikarilip birlestirilir.
        tum = "\n".join(s.extract_text() for s in __import__("pypdf").PdfReader(str(RAPORLAR / f"rapor_{no:02d}.pdf")).pages)
        # PDF metninde yasak ifade olmamali.
        assert not desen.findall(tum)


# ---- RF karti etiketi rf.predict ile ayni ----------------------------------
# Yardimci: RF kartindaki sinif etiketini (1 hastalik var, 0 hastalik yok) okur.
def _rf_etiketi(kutu):
    """Kartta gorunen sinif etiketi: 1 (Hastalik var) ya da 0 (Hastalik yok)."""
    # Son yakalanan kartin HTML'i.
    html = kutu[-1]
    # Kartta tam olarak bir etiket rozeti olmali: Hastalik var icin pill p1 ya da Hastalik yok icin pill p0. != iki kosuldan yalniz birinin dogru olmasi demektir.
    assert ("pill p1" in html) != ("pill p0" in html)
    # pill p1 varsa 1, degilse 0 dondurulur.
    return 1 if "pill p1" in html else 0


# RF kartindaki etiket, rapor 03 icin modelin predict ciktisiyla ayni sinifi gosterir.
def test_rf_karti_etiketi_predict_ile_ayni_rapor_03(kart_yakala):
    # sn: rapor 03'un okunmus hali.
    sn = po.oku((RAPORLAR / "rapor_03.pdf").read_bytes())
    # Xq: raporun degerleriyle kurulan tek satirlik tablo.
    Xq = app._satir(sn.degerler)
    # RF karti, panelin ayni hasta icin urettigi oy bilgisiyle cizilir.
    app._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
    # Karttaki etiket modelin predict ciktisiyla ayni olmali. Farkliysa kart ile modelin gercek karari celisir.
    assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0])


# RF kartindaki etiket, veriden rastgele (sabit tohumlu) secilen 40 hasta icin predict ciktisiyla ayni sinifi gosterir.
def test_rf_karti_etiketi_predict_ile_ayni_veri_ornegi(kart_yakala, xy):
    X, _ = xy
    # rng: sabit tohumlu uretec.
    rng = np.random.RandomState(0)
    # 40 satir yerine koymadan (replace=False) secilir, ayni hasta iki kez gelmez.
    for i in rng.choice(len(X), 40, replace=False):
        # Xq: secilen hastanin tek satirlik tablosu. Cift koseli parantez tablonun DataFrame olarak kalmasini saglar.
        Xq = X.iloc[[i]]
        # Kart o hasta icin cizilir.
        app._sonuc_karti("Random Forest", 0, 17, v.rf_oylari(Xq))
        # Etiket modelin predict ciktisiyla ayni olmali. Mesajdaki i hastanin satir numarasidir.
        assert _rf_etiketi(kart_yakala) == int(v.model_getir("rf").predict(Xq)[0]), i


# Oy cogunlugu ile model sinifi celisirse karttaki aciklama notu gorunur, celismezse gorunmez.
def test_rf_karti_celiski_notu(kart_yakala):
    # Oy cogunlugu yok (240 oy, 500 agacin yarisindan az) ama model sinifi 1 (Hastalik var): celiski vardir.
    app._sonuc_karti("Random Forest", 0, 17, (240, 500, 1))   # oy cogunlugu yok, sinif var
    # Not farkli yonde ifadesini ve pill p1 rozetini icermeli.
    assert "farklı yönde" in kart_yakala[-1] and "pill p1" in kart_yakala[-1]
    # 400 oy cogunluktur ve model sinifi 1 ile ayni yondedir, celiski yoktur.
    app._sonuc_karti("Random Forest", 0, 17, (400, 500, 1))
    # Bu durumda aciklama notu gorunmemeli.
    assert "farklı yönde" not in kart_yakala[-1]


# ---- PDF rapor okuma ve ornek raporlar -------------------------------------
# Ornek raporlarda bulunmamasi gereken teshis benzeri ifadeler.
TESHIS_ISARETLERI = ("hastalık var", "hastalık yok", "tanı", "teşhis", "etiket", "hastalıklı", "sağlıklı")


# Yardimci: sistemde DejaVu Sans yazi tipi var mi (PDF uretimi icin gerekli).
def _yazi_tipi_var():
    # YAZI_ADAYLARI: (normal, kalin) yazi tipi dosya yolu ciftleri. Ciftlerden biri sistemde varsa PDF uretilebilir.
    return any(Path(a).exists() and Path(b).exists() for a, b in uret.YAZI_ADAYLARI)


# skipif: kosul dogruysa test atlanir. Burada yazi tipi yoksa PDF uretimi gerektiren testler basarisiz sayilmaz, atlanir.
yazi_tipi_gerekli = pytest.mark.skipif(
    # Yazi tipi yoksa PDF uretimi gerektiren testler atlanir.
    not _yazi_tipi_var(), reason="DejaVu Sans yazi tipi sistemde yok, PDF uretimi yapilamaz")


# Yardimci: numarali ornek raporu okur.
def _oku(no):
    # Numarali rapor dosyasi bayt olarak okunup PDF okuyucuya verilir. 02d: numara iki haneli yazilir (rapor_01).
    return po.oku((RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes())


# Yardimci: PDF dosyasi ya da baytlarindan sayfa metinlerini cikarir.
def _metin(yol_ya_da_bayt):
    # pypdf yalniz bu yardimcida gerektigi icin burada ice aktarilir.
    from pypdf import PdfReader
    # Bayt verildiyse bellekte dosya gibi acilir (io.BytesIO), yol verildiyse metne cevrilir.
    kaynak = io.BytesIO(yol_ya_da_bayt) if isinstance(yol_ya_da_bayt, bytes) else str(yol_ya_da_bayt)
    # Her sayfanin metni cikarilip liste yapilir.
    return [s.extract_text() for s in PdfReader(kaynak).pages]


# Duzenek: verilen hasta degerleriyle sablona uygun gecici bir PDF uretir ve baytlarini dondurur.
@pytest.fixture
def pdf_uret(tmp_path, monkeypatch):
    """Verilen hasta degerleriyle sablona uygun bir PDF uretir (bayt dondurur)."""
    # tmp_path: pytest'in her test icin actigi gecici klasor. monkeypatch: test bitince degisiklikleri geri alan duzenek.
    # Yazi tipi kaydedilir.
    uret._yazi_tipi()
    # Rapor betiginin cikti klasoru gecici klasore yonlendirilir, boylece depodaki PDF'ler degismez.
    monkeypatch.setattr(uret, "CIKTI", tmp_path)

    # Ic fonksiyon: verilen hasta degerleriyle PDF uretir ve baytlarini dondurur.
    def uret_(hasta, no=7):
        return uret.uret(no, hasta).read_bytes()
    # Fixture bu fonksiyonu dondurur, testler onu cagirir.
    return uret_


# Yardimci: ilk ornek hastanin degerlerinin kopyasi (testler tek alani degistirir).
def _temel_hasta():
    # dict(...): kopya dondurulur, boylece testin yaptigi degisiklik ortak veriyi bozmaz.
    return dict(uret.HASTALAR[1])


# ---- 6 ornek rapor ---------------------------------------------------------
# Yardimci: rapordan beklenen degeri (kategorik kod ya da Bilinmiyor) hesaplar.
def _beklenen(c, x):
    # Bilinmiyor ise ayni metin, degilse sayi dondurulur.
    return po.BILINMIYOR if x == po.BILINMIYOR else float(x)


# Ornek raporlar 1-5 hatasiz okunur ve degerler rapor betigindeki hasta degerleriyle ayni.
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_rapor_okunur_ve_degerler_betikle_ayni(no):
    # Rapor okunur.
    sn = _oku(no)
    # Okuma tam olmali: hata yok ve genel hata yok.
    assert sn.tamam and not sn.hatalar and not sn.genel_hata
    # Her ozellik icin okunan deger rapor betigindeki hasta degerine esit olmali.
    for c in OZELLIKLER:
        # Mesajdaki (no, c) cifti hangi raporda hangi alanda fark oldugunu gosterir.
        assert sn.degerler[c] == _beklenen(c, uret.HASTALAR[no][c]), (no, c)
    # 13 ozelligin hepsi okunmus olmali.
    assert len(sn.degerler) == 13


# Rapor 04'te ca ve thal 'Bilinmiyor' olarak okunur.
def test_rapor_04_ca_thal_bilinmiyor():
    # Rapor 04 okunur.
    sn = _oku(4)
    # ca ve thal Bilinmiyor olarak okunmali.
    assert sn.degerler["ca"] == po.BILINMIYOR and sn.degerler["thal"] == po.BILINMIYOR


# Rapor 06'da tam uc alan reddedilir (iki fizyolojik disi, bir eksik), saglam alanlar yine okunur.
def test_rapor_06_beklenen_hatalari_verir():
    # Rapor 06 bilerek bozuktur: tam uc alan hatalidir.
    sn = _oku(6)
    # Okuma tam degil ama dosya genel olarak okunabildi, genel hata yok.
    assert not sn.tamam and not sn.genel_hata
    # hatali: alan adi ve hata mesaji sozlugu.
    hatali = dict(sn.hatalar)
    # Kan basinci ve kolesterol fizyolojik disi, oldpeak ise bulunamadi mesajiyla reddedilmeli.
    assert "fizyolojik" in hatali[po.ETIKET["trestbps"][0]]
    assert "fizyolojik" in hatali[po.ETIKET["chol"][0]]
    assert "bulunamadı" in hatali[po.ETIKET["oldpeak"][0]]
    # Hata sayisi tam uc olmali. Baska alan hatali okunmamali.
    assert len(sn.hatalar) == 3
    # hatali alanlar bos birakilir, saglam alanlar okunur
    # Hatali alanlarin degeri None olur.
    assert sn.degerler["trestbps"] is None and sn.degerler["chol"] is None and sn.degerler["oldpeak"] is None
    # Saglam alan (yas) okunur.
    assert sn.degerler["age"] == 52


# ---- uretim belirleyici ----------------------------------------------------
# Rapor uretimi belirleyicidir: betik yeniden calisinca depodaki PDF'lerle bayt bayt ayni dosyalar cikar.
@yazi_tipi_gerekli
def test_uretim_belirleyici(tmp_path, monkeypatch):
    """Betik ikinci kez calisinca depodaki PDF ile bayt bayt ayni dosyalar cikar."""
    # Yazi tipi kaydedilir.
    uret._yazi_tipi()
    # Cikti klasoru gecici klasore yonlendirilir (monkeypatch), depodaki PDF'ler ezilmez.
    monkeypatch.setattr(uret, "CIKTI", tmp_path)
    # Her ornek hasta icin PDF yeniden uretilir.
    for no, h in uret.HASTALAR.items():
        # yeni: uretilen PDF'in baytlari.
        yeni = uret.uret(no, h).read_bytes()
        # Uretilen baytlar depodaki dosyayla ayni olmali. Farkliysa betik belirleyici degil ya da depodaki PDF eskimistir.
        assert yeni == (RAPORLAR / f"rapor_{no:02d}.pdf").read_bytes(), f"rapor_{no:02d} degisti"
        # Ayni hastayla ikinci uretim de ayni baytlari vermeli.
        assert uret.uret(no, h).read_bytes() == yeni


# ---- sentetik hastalar -----------------------------------------------------
# Sentetik ornek hastalar Cleveland'daki gercek hasta satirlarinin kopyasi degildir.
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_sentetik_hasta_cleveland_kopyasi_degil(no):
    # h: sentetik hastanin degerleri.
    h = uret.HASTALAR[no]
    # kopya_mi: degerler Cleveland'daki herhangi bir satirla birebir ayniysa True doner. Sentetik hasta icin False olmali.
    assert not po.kopya_mi(h)


# Kopya kontrolu gercek bir veri satirini yakalar, tek deger degisince yakalamaz.
def test_kopya_mi_gercek_satiri_yakalar(xy):
    X, _ = xy
    # satir: verideki ilk hastanin degerleri. Eksik olanlar Bilinmiyor yazilir.
    satir = {c: (po.BILINMIYOR if np.isnan(X.iloc[0][c]) else float(X.iloc[0][c])) for c in OZELLIKLER}
    # Gercek satir kopya olarak yakalanmali.
    assert po.kopya_mi(satir)
    # Tek bir deger (yas) bir artirilir.
    satir["age"] = satir["age"] + 1
    # Artik birebir ayni olmadigi icin yakalanmamali.
    assert not po.kopya_mi(satir)


# Sentetik degerler egitim verisinin aralik ve kategori kumesinin icindedir.
@pytest.mark.parametrize("no", [1, 2, 3, 4, 5])
def test_sentetik_degerler_veri_araliginda(no, xy):
    X, _ = xy
    # h: sentetik hastanin degerleri.
    h = uret.HASTALAR[no]
    # Her ozellik icin deger kontrol edilir.
    for c in OZELLIKLER:
        # Bilinmiyor yazan alan yalniz ca ya da thal olabilir.
        if h[c] == po.BILINMIYOR:
            assert c in po.BILINMEYEBILEN
        # Kategorik kodlu alanda deger izinli kodlardan biri olmali.
        elif c in po.DEGER:
            assert int(h[c]) in po.DEGER[c]
            # Deger veri araliginda olmali. sex, fbs ve exang ikili alanlar oldugu icin bu araliktan muaf tutulur.
            assert X[c].min() <= h[c] <= X[c].max() or c in ("sex", "fbs", "exang")
        else:
            # Surekli alanlarda deger verideki en kucuk ve en buyuk deger arasinda olmali.
            assert X[c].min() <= h[c] <= X[c].max(), (no, c)


# Rapor 06'nin degerleri bilerek fizyolojik sinirlarin disindadir, bir alan hic yoktur.
def test_rapor_06_aralik_disi():
    h = uret.HASTALAR[6]
    # lo ve hi: kan basinci icin fizyolojik alt ve ust sinir.
    lo, hi = po.FIZYOLOJIK["trestbps"]
    # Rapor 06'nin kan basinci degeri bu araligin disinda olmali.
    assert not lo <= h["trestbps"] <= hi
    # Kolesterol icin ayni kontrol.
    lo, hi = po.FIZYOLOJIK["chol"]
    assert not lo <= h["chol"] <= hi
    # oldpeak alani rapor 06'da hic yoktur (None).
    assert h["oldpeak"] is None


# ---- dogrulama araliklari veriden turer ------------------------------------
# Veri araligi, egitim verisinin gercek en kucuk ve en buyuk degeridir.
def test_veri_araligi_verinin_gercek_min_maks(xy):
    # X: egitim verisinin ozellik tablosu.
    X, _ = xy
    # a: panelin okuyucusunun kullandigi sayisal alan araliklari.
    a = po.veri_araligi()
    # Anahtarlar tam olarak sayisal alanlar olmali.
    assert set(a) == set(SAYISAL)
    # Her aralik verideki gercek en kucuk ve en buyuk degere esit olmali.
    for c in SAYISAL:
        assert a[c] == (float(X[c].min()), float(X[c].max()))


# Veri araliginin siniri kabul edilir, bir adim otesi reddedilir (mesajda veri araligi gecer).
# yazi_tipi_gerekli: yazi tipi yoksa test atlanir. parametrize: bes sayisal alan icin ayri calisir. pdf_uret: yukarida tanimli fixture, bu testte PDF uretir.
@yazi_tipi_gerekli
@pytest.mark.parametrize("c", ["age", "trestbps", "chol", "thalach", "oldpeak"])
def test_veri_araligi_siniri_kabul_ustu_ret(c, pdf_uret):
    # lo ve hi: verideki en kucuk ve en buyuk deger.
    lo, hi = po.veri_araligi()[c]
    # adim: sinirin bir adim otesi icin artis (oldpeak ondalikli, digerleri tam sayi).
    adim = 0.1 if c == "oldpeak" else 1
    # sinirdaki degerler kabul edilir
    # Alt ve ust sinirdaki degerler denenir.
    for sinir in (lo, hi):
        # Temel hasta alinir ve yalniz bu alan degistirilir.
        h = _temel_hasta()
        # oldpeak ondalik kalir, diger alanlar tam sayiya cevrilir.
        h[c] = sinir if c == "oldpeak" else int(sinir)
        # pdf_uret ile PDF uretilir ve okunur.
        sn = po.oku(pdf_uret(h))
        # Sinirdaki deger kabul edilmeli. Hata varsa mesajda alan, deger ve hatalar gorunur.
        assert sn.tamam, (c, sinir, sn.hatalar)
    # veri araligi disi: fizyolojik sinirin icindeyse veri araligi mesaji verir
    # ust: ust sinirin bir adim otesi. round: kayan nokta artigini temizler.
    ust = round(hi + adim, 1)
    # Ust sinirin otesindeki degerle rapor uretilir ve okunur.
    h = _temel_hasta()
    h[c] = ust if c == "oldpeak" else int(ust)
    sn = po.oku(pdf_uret(h))
    # Reddedilmeli.
    assert not sn.tamam
    # Tam tek hata olmali. Bu yazim tek elemanli listeyi acar, birden fazla ya da hic hata varsa hata verir.
    (ad, mesaj), = sn.hatalar
    # Hata dogru alan icin olmali.
    assert ad == po.ETIKET[c][0]
    # Mesaj veri araligi ya da fizyolojik sinir ifadesini icermeli.
    assert "eğitim verisi aralığının dışında" in mesaj or "fizyolojik" in mesaj
    # Deger fizyolojik sinirin icindeyse mesaj veri araligi mesaji olmali ve veri araligi ust sinirini yazmali.
    if po.FIZYOLOJIK[c][0] <= ust <= po.FIZYOLOJIK[c][1]:
        assert "eğitim verisi aralığının dışında" in mesaj
        assert str(int(hi) if c != "oldpeak" else hi).replace(".", ",") in mesaj
    # alt: alt sinirin bir adim altindaki deger.
    alt = round(lo - adim, 1)
    # Alt deger fizyolojik alt sinirin altina dusmuyorsa denenir.
    if po.FIZYOLOJIK[c][0] <= alt:
        h = _temel_hasta()
        h[c] = alt if c == "oldpeak" else int(alt)
        sn = po.oku(pdf_uret(h))
        # Alt sinirin bir adim altindaki deger reddedilmeli ve tek hata olmali.
        assert not sn.tamam and len(sn.hatalar) == 1


# Fizyolojik sinirin disindaki deger reddedilir.
@yazi_tipi_gerekli
def test_fizyolojik_disi_deger_reddedilir(pdf_uret):
    # Yas 200 yapilir. Bu deger fizyolojik olarak imkansizdir.
    h = _temel_hasta()
    h["age"] = 200
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h))
    # Tek hata olmali.
    (ad, mesaj), = sn.hatalar
    # Hata Yas alani icin olmali ve mesaj fizyolojik sinirdan soz etmeli.
    assert ad == "Yaş" and "fizyolojik" in mesaj


# Raporda hic olmayan alan reddedilir ve deger bos kalir.
@yazi_tipi_gerekli
def test_eksik_alan_reddedilir(pdf_uret):
    # thalach raporda hic yazilmaz (None).
    h = _temel_hasta()
    h["thalach"] = None
    sn = po.oku(pdf_uret(h))
    # Okuma tam olmamali.
    assert not sn.tamam
    # Hata listesi tam olarak bu tek hatayi icermeli.
    assert sn.hatalar == [(po.ETIKET["thalach"][0], "Raporda bu alan bulunamadı.")]
    # Eksik alanin degeri None olmali.
    assert sn.degerler["thalach"] is None


# Sayi olmayan, tanimsiz kategorili ve ondalikli tam sayi alanlari ayri ayri reddedilir.
@yazi_tipi_gerekli
def test_tur_hatasi_reddedilir(pdf_uret):
    # Uc alanda uc farkli tur hatasi uretilir.
    h = _temel_hasta()
    h["chol"] = "iki yüz"          # sayi degil
    h["sex"] = "Belirsiz"          # tanimsiz kategori
    h["age"] = 44.5                # tam sayi olmali
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h))
    # hatali: alan adi ve hata mesaji sozlugu.
    hatali = dict(sn.hatalar)
    # Her alan kendi hata mesajini almali: sayi degil, tanimsiz kategori, tam sayi olmali.
    assert "sayı değil" in hatali[po.ETIKET["chol"][0]]
    assert "tanınmadı" in hatali[po.ETIKET["sex"][0]]
    assert "tam sayı" in hatali[po.ETIKET["age"][0]]
    # Tam uc hata olmali.
    assert len(sn.hatalar) == 3


# 'Bilinmiyor' yalnizca ca ve thal icin gecerlidir, diger alanlarda zorunlu alan hatasi verir.
@yazi_tipi_gerekli
def test_bilinmiyor_yalniz_ca_ve_thal_icin(pdf_uret):
    # ca ve thal Bilinmiyor yazilir.
    h = _temel_hasta()
    h["ca"] = po.BILINMIYOR
    h["thal"] = po.BILINMIYOR
    # Bu iki alanda Bilinmiyor kabul edilmeli, okuma tam olmali.
    assert po.oku(pdf_uret(h)).tamam
    # Yas gibi baska bir alan Bilinmiyor yazilirsa.
    h2 = _temel_hasta()
    h2["age"] = po.BILINMIYOR
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h2))
    # Okuma tam olmamali ve mesajda zorunlu ifadesi gecmeli.
    assert not sn.tamam and "zorunludur" in dict(sn.hatalar)["Yaş"]


# ---- sablon disi ve bozuk PDF ----------------------------------------------
# Yardimci: sablon isareti olmayan basit (istege bagli sifreli ya da metinsiz) bir PDF uretir.
def _canvas_pdf(yaz=None, sifre=None):
    # reportlab: PDF uretim kutuphanesi. Burada rapor sablonu olmayan basit PDF'ler yapmak icin kullanilir.
    from reportlab.pdfgen import canvas
    # tampon: PDF baytlari diskte degil bellekte toplanir.
    tampon = io.BytesIO()
    # invariant=1: PDF'e uretim zamani yazilmaz, sonuc her seferinde ayni olur.
    kw = {"invariant": 1}
    # Sifre verildiyse PDF sifrelenir.
    if sifre:
        from reportlab.lib.pdfencrypt import StandardEncryption
        kw["encrypt"] = StandardEncryption(sifre, canPrint=0)
    # Canvas: tek sayfalik PDF yuzeyi.
    c = canvas.Canvas(tampon, **kw)
    # Metin verildiyse sayfaya yazilir. Verilmediyse metin olmayan bir dikdortgen cizilir, taranmis goruntu gibi.
    if yaz:
        c.drawString(72, 700, yaz)
    else:
        c.rect(72, 600, 100, 50)
    # Sayfa kapatilir ve PDF tampona kaydedilir.
    c.showPage()
    c.save()
    # Tamponun baytlari dondurulur.
    return tampon.getvalue()


# Serbest bicimli (sablon isaretsiz) PDF reddedilir.
def test_sablon_disi_pdf_reddedilir():
    # Sablon isareti olmayan serbest bicimli PDF okunur.
    sn = po.oku(_canvas_pdf("Yas 44 Kolesterol 205 serbest bicimli belge"))
    # Genel hata sablon olmadigini soylemeli.
    assert sn.genel_hata and "şablonu değil" in sn.genel_hata
    # Okuma tam olmamali.
    assert not sn.tamam


# Bos dosya reddedilir.
def test_bos_dosya_reddedilir():
    sn = po.oku(b"")
    # Bos baytlar icin sabit hata metni donmeli.
    assert sn.genel_hata == "Dosya boş." and not sn.tamam


# Bozuk ve PDF olmayan baytlar acik bir hata ile reddedilir, panel cokmez.
# parametrize: uc farkli bozuk girdi ayri ayri denenir (duz metin, bozuk PDF govdesi, rastgele baytlar).
@pytest.mark.parametrize("bayt", [b"merhaba bu bir pdf degil", b"%PDF-1.4\nbozuk icerik\n%%EOF", b"\x00\x01\x02" * 50])
def test_bozuk_dosya_reddedilir(bayt):
    # Okuma cokmeden bir sonuc dondurmeli.
    sn = po.oku(bayt)
    # Genel hata dolu olmali ve okuma tam olmamali.
    assert sn.genel_hata and not sn.tamam
    # Mesaj dosyanin acilamadigini ya da bos oldugunu belirtmeli.
    assert "açılamadı" in sn.genel_hata or "boş" in sn.genel_hata


# Metni olmayan PDF (taranmis goruntu gibi) reddedilir.
def test_metinsiz_pdf_reddedilir():
    # Metinsiz PDF (yalniz dikdortgen) okunur.
    sn = po.oku(_canvas_pdf(None))
    # Genel hata metin olmadigini soylemeli.
    assert "metin yok" in sn.genel_hata and not sn.tamam


# Sifreli PDF reddedilir.
def test_sifreli_pdf_reddedilir():
    # Parola ile sifrelenmis PDF okunur.
    sn = po.oku(_canvas_pdf("gizli", sifre="parola"))
    # Genel hata sifreli oldugunu soylemeli.
    assert "şifreli" in sn.genel_hata and not sn.tamam


# PDF okuma bellekte calisir, hicbir dosya olusturmaz.
def test_okuma_diske_yazmaz(tmp_path, monkeypatch):
    """oku() bellekte calisir: cwd bos bir klasorken hicbir dosya olusmaz."""
    # monkeypatch.chdir: calisma klasoru bos gecici klasore alinir.
    monkeypatch.chdir(tmp_path)
    # Gecerli bir rapor ve bozuk bir girdi okunur.
    po.oku((RAPORLAR / "rapor_01.pdf").read_bytes())
    po.oku(b"bozuk")
    # Klasor hala bos olmali, yani okuma hicbir dosya olusturmamali.
    assert list(tmp_path.iterdir()) == []


# ---- rapor icerigi ---------------------------------------------------------
# parametrize: alti ornek rapor icin ayri ayri calisir.
@pytest.mark.parametrize("no", range(1, 7))
# Ornek raporlar sentetik oldugunu belirten bant ve tibbi uyariyi tasir, teshis benzeri ifade icermez.
def test_rapor_teshis_icermez_ve_bant_var(no):
    # sayfalar: raporun her sayfasinin metni.
    sayfalar = _metin(RAPORLAR / f"rapor_{no:02d}.pdf")
    # En az bir sayfa metin olmali.
    assert sayfalar
    for s in sayfalar:
        # Her sayfada sentetik oldugunu belirten bant olmali.
        assert "SENTETİK ÖRNEK" in s
        # Her sayfada tibbi uyari olmali.
        assert "Eğitim amaçlıdır, doktor yerine geçmez" in s
    # tum: butun sayfalarin kucuk harfli birlesik metni.
    tum = "\n".join(sayfalar).lower()
    # Teshis benzeri ifadelerden hicbiri raporda gecmemeli.
    for yasak in TESHIS_ISARETLERI:
        assert yasak not in tum, (no, yasak)
    # Kurgusal hastane adi raporda yazmali.
    assert "Örnek Hastane, kurgusal".lower() in tum
    # Hasta numarasi raporda yazmali. Metin kucuk harfe cevrildigi icin aranan ifade de kucuk harfle yazilir.
    assert f"örnek hasta no {no:02d}" in tum


# Ornek raporlarda yasak karakter yoktur.
@pytest.mark.parametrize("no", range(1, 7))
def test_rapor_yasak_karakter_yok(no):
    # tum: raporun tum sayfa metni.
    tum = "\n".join(_metin(RAPORLAR / f"rapor_{no:02d}.pdf"))
    # Yasak karakter listesindeki hicbir karakter metinde olmamali.
    assert not [ch for ch in YASAK_KARAKTER if ch in tum]


# Anahtar dosyasi 'gercek tani degil' ifadesini tasir ve panel kodu bu dosyayi okumaz.
def test_anahtar_dosyasi_ifadesi_ve_panel_okumaz():
    # anahtar: raporlarin tasarim hedefini anlatan dosya.
    anahtar = (RAPORLAR / "ANAHTAR.md").read_text(encoding="utf-8")
    # Dosya, anahtarin gercek tani olmadigini belirten ifadeyi tasimali.
    assert "gerçek tanı değil, tasarım hedefidir" in anahtar
    # Panel kodu (rapor ureten betik haric) anahtar dosyasina hic basvurmamali, yani anahtar panelin disinda kalmali.
    for yol in PANEL_KODLARI:
        if yol.name == "ornek_rapor_uret.py":
            continue
        assert "ANAHTAR" not in yol.read_text(encoding="utf-8"), yol.name


# Rapor klasorunde tam alti ornek PDF vardir.
def test_alti_rapor_dosyasi_var():
    # PDF dosyalari ada gore siralanir. rapor_01 ile rapor_06 arasi tam alti dosya olmali.
    assert sorted(p.name for p in RAPORLAR.glob("*.pdf")) == [f"rapor_0{i}.pdf" for i in range(1, 7)]


# ---- kategorik alanlar tam eslesme ------------------------------------------
# Kategorik alanlarda kismi eslesme ya da yakin yazimlar kabul edilmez, mesaj gecerli secenekleri listeler.
# parametrize: her (alan, gecersiz yazi) cifti ayri denenir, ornegin ca icin 10 ya da 2,5. Hepsi reddedilmeli.
@yazi_tipi_gerekli
@pytest.mark.parametrize("c,yazi", [("ca", "10"), ("ca", "2,5"), ("ca", "-1"), ("ca", "1x"),
                                    ("exang", "Varsayım"), ("thal", "Normal kusur"),
                                    ("restecg", "Normal değil"), ("sex", "Erkekler"), ("fbs", "Evet belki")])
def test_kategorik_kismi_eslesme_reddedilir(c, yazi, pdf_uret):
    # Temel hasta alinir ve denenen alan gecersiz yaziyla degistirilir.
    h = _temel_hasta()
    h[c] = yazi
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h))
    # Tam bir hata olmali.
    (ad, mesaj), = sn.hatalar
    # Hata dogru alan icin olmali.
    assert ad == po.ETIKET[c][0]
    # Mesaj tanimadi ve gecerli secenekleri listeleme ifadesini icermeli.
    assert "tanınmadı" in mesaj and "Geçerli seçenekler" in mesaj
    # Alanin degeri None kalmali.
    assert sn.degerler[c] is None


@yazi_tipi_gerekli
# Her kategorik alanin tum gecerli secenekleri dogru okunur.
def test_tum_gecerli_kategorik_secenekler_okunur(pdf_uret):
    # Her kategorik alan ve onun her gecerli kodu icin ayri PDF uretilir.
    for c, secenekler in po.DEGER.items():
        for kod in secenekler:
            # Temel hasta alinir ve alan gecerli kodla degistirilir.
            h = _temel_hasta()
            h[c] = kod
            # PDF uretilir ve okunur.
            sn = po.oku(pdf_uret(h))
            # Okuma tam olmali.
            assert sn.tamam, (c, kod, sn.hatalar)
            # Okunan deger kodun sayi hali olmali.
            assert sn.degerler[c] == float(kod), (c, kod)


# ---- sayisal alanlar tam eslesme (betik birimi her satira ekler: '<deger> <birim>') ----
# Sayisal alanlarda kismi eslesme, bilimsel gosterim, birden cok sayi, baska yazi sistemi rakamlari reddedilir.
# parametrize: bozuk yazilar (kismi eslesme, bilimsel gosterim, birden cok sayi, baska yazi sistemi rakamlari) ayri ayri denenir. Hepsi reddedilmeli.
@yazi_tipi_gerekli
@pytest.mark.parametrize("yazi", ["120/80", "205abc", "172 172", "44.5.1", "1e3", "٣٥", "1 2", "12 mm Hg x",
                                  "abc", "--5", "5,", ",5", "1,2,3", "12 atım/dk"])
def test_sayisal_kismi_eslesme_reddedilir(yazi, pdf_uret):
    h = _temel_hasta()
    # Kan basinci alani bozuk yaziyla degistirilir.
    h["trestbps"] = yazi
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h))
    # Tam bir hata olmali.
    (ad, mesaj), = sn.hatalar
    # Hata kan basinci alani icin olmali.
    assert ad == po.ETIKET["trestbps"][0]
    # Mesaj sayi degil ifadesini ve birimi (mm Hg) icermeli.
    assert "sayı değil" in mesaj and "mm Hg" in mesaj
    # Alanin degeri None kalmali.
    assert sn.degerler["trestbps"] is None


# Gecerli sayi bicimleri (isaretli, virgullu, noktali, bosluklu) dogru okunur.
# parametrize: (yazi, beklenen sayi) ciftleri. Hepsi ayni sayiya cevrilmeli.
@yazi_tipi_gerekli
@pytest.mark.parametrize("yazi,beklenen", [("130", 130), ("+130", 130),
                                           ("130,0", 130), ("130.0", 130), ("  130  ", 130)])
def test_sayisal_gecerli_bicimler(yazi, beklenen, pdf_uret):
    h = _temel_hasta()
    # Kan basinci alani verilen yaziyla degistirilir.
    h["trestbps"] = yazi
    # PDF uretilir ve okunur.
    sn = po.oku(pdf_uret(h))
    # Okuma tam olmali ve okunan deger beklenen sayi olmali.
    assert sn.tamam and sn.degerler["trestbps"] == beklenen


# Ondalik ve isaretli sayilar dogru okunur, aralik disi negatif deger sayi hatasiyla degil aralik mesajiyla reddedilir.
@yazi_tipi_gerekli
def test_sayisal_ondalik_ve_isaretler(pdf_uret):
    h = _temel_hasta()
    h["oldpeak"] = "1,5"            # raporda birim sutunu "mm" zaten yanina yazilir
    # Virgullu ondalik yazi 1,5 olarak okunmali.
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 1.5
    # Arti isaretli ondalik yazi 0,2 olarak okunmali.
    h["oldpeak"] = "+0.2"
    assert po.oku(pdf_uret(h)).degerler["oldpeak"] == 0.2
    # bicim gecerli, veri araligi disi oldugu icin baska mesajla reddedilir
    h["oldpeak"] = "-0,1"
    sn = po.oku(pdf_uret(h))
    (ad, mesaj), = sn.hatalar
    # Mesaj sayi hatasi olmamali, aralik hatasi olmali.
    assert "sayı değil" not in mesaj
