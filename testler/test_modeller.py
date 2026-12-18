"""kaynak.modeller testleri: kurulum, skor, izgara uyumu, sizinti, tohum, eslesme."""
# numpy: sayisal diziler. pandas: tablo islemleri. pytest: test calistirici (fixture, parametrize, raises, approx buradan gelir).
import numpy as np
import pandas as pd
import pytest

# BaseEstimator ve TransformerMixin: scikit-learn uyumlu kendi adimimizi yazmak icin taban siniflar. clone: ayni ayarlarla, egitilmemis yeni bir kopya uretir.
from sklearn.base import BaseEstimator, TransformerMixin, clone

# RepeatedStratifiedKFold: sinif oranini koruyarak tekrarli kat bolmesi. cross_validate: verilen bolmelerle egit ve sina. Pipeline: adimlari zincirleyen sklearn nesnesi.
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

# Sinanan proje kodu: veri yukleme, capraz dogrulama, ic ice CV gunlugu okuma ve model kurucu islevler.
from kaynak import veri
from kaynak.degerlendirme import (TOHUM, capraz_dogrula,
                                  secilen_parametreleri_oku)
from kaynak.modeller import (IZGARALAR, KODLAMALAR, SECILEN_PARAMETRELER,
                             en_iyi_model, izgara_boyutu, lr_hatti,
                             model_kur, rf_hatti, svm_hatti, taban_hatti)

# Karsilastirilan model hatlari: cogunluk tabani, lojistik regresyon, SVM ve Random Forest.
HATLAR = {"taban": taban_hatti, "lr": lr_hatti, "svm": svm_hatti,
          "rf": rf_hatti}


# Veri yuklemesi modul basina bir kez yapilir (testleri hizlandirir).
# Fixture: testin parametre olarak adini yazdigi hazirlik fonksiyonu, pytest sonucu otomatik verir. scope="module": dosya basina bir kez calisir.
@pytest.fixture(scope="module")
def xy():
    # X: ozellik tablosu, y: 0/1 hedef.
    return veri.yukle_veri()


# Hizli testler icin kucuk capraz dogrulama: 3 kat, 1 tekrar, sabit tohum.
def _kucuk_cv():
    # Her cagrida yeni bir bolme nesnesi dondurulur, boylece iki calistirma ayni tohumla sifirdan baslar.
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=TOHUM)


# Her model hatti her kodlama ile kurulur (on isleme + model), kucuk CV'de gecerli skorlar uretir ve eksik deger birakmaz.
# parametrize: ayni test fonksiyonu listedeki her deger icin ayri calisir. Iki parametrize ust uste konunca tum kombinasyonlar denenir (4 model x 2 kodlama = 8 test).
@pytest.mark.parametrize("kodlama", KODLAMALAR)
@pytest.mark.parametrize("ad", list(HATLAR))
def test_hat_kurulur_ve_kucuk_cv_calisir(xy, ad, kodlama):
    X, y = xy
    # Sinanan hat: HATLAR sozlugunden ada gore kurucu alinir ve kodlama verilir.
    model = HATLAR[ad](kodlama=kodlama)
    # Donen nesne Pipeline olmali, adimlari sirayla "on" (on isleme) ve "model" olmali. Ad degisirse izgara anahtarlari ("model__...") bozulur.
    assert isinstance(model, Pipeline)
    assert [a for a, _ in model.steps] == ["on", "model"]
    tablo, ozet = capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    # 3 kat istendi, tabloda 3 satir olmali.
    assert len(tablo) == 3
    # Dogruluk ve ROC AUC birer oran oldugu icin her kat 0 ile 1 arasinda olmali, disina cikarsa metrik hesabi bozuk demektir.
    assert tablo.dogruluk.between(0, 1).all()
    assert tablo.roc_auc.between(0, 1).all()
    # eksik deger kalmaz
    # model[:-1]: son adim (model) haric adimlar, yani yalniz on isleme. Donusturulmus tabloda NaN kalirsa doldurma calismamis demektir.
    Z = clone(model)[:-1].fit(X, y).transform(X)
    assert not np.isnan(Z).any()
    # Cogunluk tabani her ornege ayni sinifi ve sabit olasilik verir. Bu yuzden AUC tam 0,5 ve duyarlilik 0 olmali (hic Hastalik var tahmini yok). Farkliysa taban hatti ogreniyor demektir.
    if ad == "taban":
        assert np.allclose(tablo.roc_auc, 0.5)
        assert (tablo.duyarlilik == 0).all()


# Skor turleri dogru: LR, RF ve taban olasilik verir, SVM vermez ama karar degeri verir ve ROC AUC sansin ustundedir.
def test_skor_turleri(xy):
    X, y = xy
    # hasattr: nesnede o yontem var mi diye bakar. Uc model predict_proba sunmali, capraz dogrulama AUC'yi bu olasiliktan hesaplar.
    assert hasattr(lr_hatti().fit(X, y), "predict_proba")
    assert hasattr(rf_hatti(max_depth=3).fit(X, y), "predict_proba")
    assert hasattr(taban_hatti().fit(X, y), "predict_proba")
    # SVM bilerek olasilik uretmez (probability kapali). Olasilik olsaydi bu hat degisikligi gozden kacmis olurdu.
    svm = svm_hatti().fit(X, y)
    assert not hasattr(svm, "predict_proba")
    # Yerine decision_function verir: her satir icin tek bir karar degeri. AUC icin siralama yeterlidir.
    skor = svm.decision_function(X)
    assert skor.shape == (len(X),)
    # Karar degeriyle hesaplanan AUC her katta 0,5'in ustunde olmali. Degilse SVM skoru sansin altinda siralama yapiyor demektir.
    tablo, _ = capraz_dogrula(svm_hatti(), X, y, katmanlar=_kucuk_cv())
    assert (tablo.roc_auc > 0.5).all()


# Izgaradaki her anahtar hat adimlariyla uyumludur, her deger kabul edilir ve ilk degerlerle hat egitilebilir.
@pytest.mark.parametrize("ad", ["taban", "lr", "svm", "rf"])
def test_izgara_anahtarlari_hat_adimlariyla_uyumlu(xy, ad):
    X, y = xy
    hat = HATLAR[ad]()
    # gecerli: hattin kabul ettigi tum parametre adlari (ornegin "model__alpha").
    gecerli = set(hat.get_params())
    izgara = IZGARALAR[ad]
    # SVM izgarasi liste (iki alt izgara), digerleri tek sozluk. Hepsi ayni donguyle gezilsin diye liste haline getirilir.
    parcalar = izgara if isinstance(izgara, list) else [izgara]
    for parca in parcalar:
        for anahtar, degerler in parca.items():
            # Izgara anahtari hatta gercekten var olmali. Yazim hatasi varsa GridSearchCV bu anahtari bulamaz.
            assert anahtar in gecerli, anahtar
            # Anahtar ya "on" (on isleme adiminin kendisi, yani kodlama secimi) ya da "model__" ile baslamali. Baska adim adlari izgarada beklenmez.
            assert anahtar == "on" or anahtar.startswith("model__")
            for d in degerler:                      # her deger kabul edilir
                # set_params gecersiz bir deger icin hata verirdi. Hata yoksa deger kabul edilmistir.
                clone(hat).set_params(**{anahtar: d})
        # ilk: her anahtarin ilk degeriyle kurulan hat. Gercekten egitilip tahmin yapabiliyorsa izgara degerleri birlikte tutarlidir.
        ilk = {a: d[0] for a, d in parca.items()}
        clone(hat).set_params(**ilk).fit(X, y).predict(X)


# Izgara boyutlari beklenen carpimdir ve her izgara iki kodlama secenegi icerir.
def test_izgara_boyutlari_ve_kodlama_secenegi():
    # Beklenen sayilar elle carpilarak yazildi. Her satirdaki son carpan "on" icin iki kodlama secenegidir.
    # taban: yalniz 2 kodlama.
    assert izgara_boyutu("taban") == 2
    # lr: 9 alpha x 2 l1_ratio x 2 kodlama.
    assert izgara_boyutu("lr") == 9 * 2 * 2
    # svm: rbf alt izgarasi 6 C x 4 gamma, linear alt izgarasi 6 C (gamma yok), sonra x 2 kodlama.
    assert izgara_boyutu("svm") == (6 * 4 + 6) * 2
    # rf: 4 max_depth x 4 min_samples_leaf x 2 max_features x 2 kodlama.
    assert izgara_boyutu("rf") == 4 * 4 * 2 * 2
    # Her izgara (alt izgaralar dahil) "on" icin tam iki secenek icermeli, yani iki kodlama da karsilastirilmali.
    for ad, izgara in IZGARALAR.items():
        for parca in (izgara if isinstance(izgara, list) else [izgara]):
            assert len(parca["on"]) == 2


# Secilen (nihai) parametreler izgaranin icindedir, yani yalnizca denenmis degerler seciliyor.
def test_secilen_parametreler_izgara_icinde():
    # esle: her modelde SECILEN_PARAMETRELER anahtarinin izgaradaki karsilik anahtari (ornegin "c" ile "model__C").
    esle = {"lr": {"alpha": "model__alpha", "l1_ratio": "model__l1_ratio"},
            "svm": {"c": "model__C", "kernel": "model__kernel",
                    "gamma": "model__gamma"},
            "rf": {"max_depth": "model__max_depth",
                   "min_samples_leaf": "model__min_samples_leaf",
                   "max_features": "model__max_features"}}
    for ad, harita in esle.items():
        izgara = IZGARALAR[ad]
        parcalar = izgara if isinstance(izgara, list) else [izgara]
        secilen = SECILEN_PARAMETRELER[ad]
        # Secilen kodlama, izgaradaki iki kodlamadan biri olmali.
        assert secilen["kodlama"] in KODLAMALAR
        # uygun: secilen degerlerin hepsini iceren alt izgaralar. SVM'de linear alt izgarasinda gamma yoktur, o yuzden `if a in p` ile yalniz alt izgarada bulunan anahtarlar kontrol edilir.
        # Ikinci kosul: alt izgaranin tum anahtarlari esle tablosunda ya da "on" olmali, yani linear alt izgarasi gamma'li bir secimi yanlislikla kabul etmesin.
        uygun = [p for p in parcalar
                 if all(secilen[k] in p[a] for k, a in harita.items()
                        if a in p)
                 and all(a in harita.values() or a == "on" for a in p)]
        # En az bir alt izgara secilen degerleri iceriyorsa secilen yapilandirma gercekten denenmis demektir. Bos liste, izgarada olmayan bir deger secilmis demektir.
        assert uygun, ad


# Nihai modeller fit edilmemis gelir, secilen parametreleri ve sabit tohumu tasir, hepsi egitilip tahmin edebilir, bilinmeyen ad hata verir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli(xy):
    X, y = xy
    for ad in ["taban", "lr", "svm", "rf"]:
        m = en_iyi_model(ad)
        assert isinstance(m, Pipeline)
        # classes_ yalnizca fit sonrasi olusur. Varsa model disaridan egitilmis gelmis demektir.
        assert not hasattr(m["model"], "classes_")
        # Dort modelin de secilen kodlamasi one-hot olmali. Kodlayici sinifinin adina bakilir.
        assert m.get_params()["on__kategorik__kodla"].__class__.__name__ \
            == "OneHotEncoder"
    # p: secilen parametre sozlugu. Asagida her modelin nesnesindeki ayar bu sozlukle ayni olmali, farkliysa nihai model secilen ayarlarla kurulmamistir.
    p = SECILEN_PARAMETRELER
    assert en_iyi_model("lr")["model"].alpha == p["lr"]["alpha"]
    assert en_iyi_model("lr")["model"].l1_ratio == p["lr"]["l1_ratio"]
    assert en_iyi_model("svm")["model"].C == p["svm"]["c"]
    assert en_iyi_model("svm")["model"].gamma == p["svm"]["gamma"]
    assert en_iyi_model("svm")["model"].kernel == p["svm"]["kernel"]
    assert en_iyi_model("rf")["model"].max_depth == p["rf"]["max_depth"]
    assert en_iyi_model("rf")["model"].min_samples_leaf \
        == p["rf"]["min_samples_leaf"]
    # Random Forest'in tohumu projenin ortak tohumu olmali, aksi halde sonuc her calistirmada degisir.
    assert en_iyi_model("rf")["model"].random_state == TOHUM
    # knn ve kmeans: yeniden kullanilir, fit edilmemis
    # K-NN hattinin son adimi "knn", K-Means hattinin son adimi "kume" olmali ve ikisi de egitilmemis gelmeli.
    knn = en_iyi_model("knn")
    assert knn.steps[-1][0] == "knn" and not hasattr(knn["knn"], "classes_")
    km = en_iyi_model("kmeans")
    assert km.steps[-1][0] == "kume" and not hasattr(km["kume"], "kmeans_")
    # Alti modelin hepsi tum veride egitilip her satir icin bir tahmin uretebilmeli.
    for ad in ["lr", "svm", "rf", "knn", "kmeans", "taban"]:
        assert en_iyi_model(ad).fit(X, y).predict(X).shape == (len(X),)
    # Taninmayan model adi sessizce kabul edilmemeli, ValueError vermeli.
    with pytest.raises(ValueError):
        en_iyi_model("yok")


# Ayni tohumla iki capraz dogrulama calistirmasi birebir ayni tabloyu verir (tekrar uretilebilirlik).
@pytest.mark.parametrize("ad", list(HATLAR))
def test_tohum_sabit_ayni_sonuc(xy, ad):
    X, y = xy
    # Her calistirmada hat ve bolme sifirdan kurulur. Tohumlar sabit oldugu icin sonuc tablolari ayni olmali.
    a, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    b, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    # Tablolar hucre hucre ayni degilse sonuc tekrar uretilemiyor demektir.
    assert a.equals(b)


# Yardimci adim: kendinden sonraki adima giren egitim verisini kaydeder.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisini kaydeden saydam adim."""

    def __init__(self):
        # Henuz fit edilmedi, kayit bos.
        self.fit_verisi = None

    def fit(self, X, y=None):
        # Fit'e gelen veriyi kopyalayip saklar. Pipeline'da bu adimin onune konan bir gozcu, sonraki adimin gorecegi egitim verisini yakalar.
        self.fit_verisi = np.array(X, copy=True)
        return self

    def transform(self, X):
        # Saydam: veriyi degistirmeden gecirir, hattin sonucunu etkilemez.
        return X


# Yardimci: capraz dogrulamanin ilk katmaninin egitim ve test indekslerini verir.
def _bolme(X, y):
    # 5 katli, sabit tohumlu bolme. Her cagrida ayni bolme gelir.
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=TOHUM)
    # split ureteci ilk (egitim, test) indeks ciftini verir.
    return next(iter(kat.split(X, y)))


# Yardimci: yalniz verilen satirlarin ozelligini ve etiketini bozar.
def _bozulmus_kopya(X, y, ind, tohum=0):
    """Yalniz `ind` satirlarinin ozelliklerini ve etiketlerini bozar."""
    # Sabit tohumlu uretec: bozma islemi her calistirmada ayni olur.
    rs = np.random.RandomState(tohum)
    # Orijinal veri degismesin diye kopyalar uzerinde calisilir.
    X2, y2 = X.copy(), y.copy()
    # Dort surekli sutunun yalniz secilen satirlari -1000 ile 1000 arasinda rastgele sayilarla degistirilir. Boylece bozulma belirgin olur.
    for ad in ["age", "trestbps", "chol", "thalach"]:
        X2.iloc[ind, X2.columns.get_loc(ad)] = rs.uniform(-1000, 1000,
                                                          size=len(ind))
    # Ayni satirlarin etiketi ters cevrilir (0 olan 1, 1 olan 0 olur).
    y2.iloc[ind] = 1 - y2.iloc[ind].values
    return X2, y2


# Yardimci: gercek hat yolunda (Pipeline + CV bolmesi) ogrenilen on isleme ve model degerlerini bir listede toplar.
def _ogrenilen(ad, X, y, tr, te):
    """Uretim yolunda (Pipeline + CV bolmesi) fit edilen on isleme ve model ogrenmelerini tek bir dizi listesi olarak dondurur."""
    # Hat tek bir (egitim, test) bolmesiyle egitilir. return_estimator=True: fit edilmis hat geri verilir ki icindeki ogrenilenlere bakilabilsin.
    r = cross_validate(HATLAR[ad](), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    m = r["estimator"][0]
    on = m["on"]
    # On isleme alt adimlari: sayisal sutunlarin olcekleyicisi ve doldurucusu, kategorik sutunlarin kodlayicisi.
    olcek = on.named_transformers_["sayisal"].named_steps["olcek"]
    doldur = on.named_transformers_["sayisal"].named_steps["doldur"]
    kodla = on.named_transformers_["kategorik"].named_steps["kodla"]
    # parcalar: on islemenin egitimden ogrendikleri. olcek.mean_ ve scale_: sutun ortalamasi ve standart sapmasi. doldur.statistics_: doldurma degerleri (medyan). Kodlayicinin kategorileri tek bir sayisal diziye birlestirilir.
    parcalar = [olcek.mean_, olcek.scale_, doldur.statistics_,
                np.concatenate([np.asarray(c, float)
                                for c in kodla.categories_])]
    model = m["model"]
    # Modelin egitimden ogrendikleri: LR icin katsayilar ve kesim, SVM icin destek vektorleri, RF icin ozellik onemleri, taban icin sinif oncul olasiliklari.
    if ad == "lr":
        parcalar += [model.coef_, model.intercept_]
    elif ad == "svm":
        parcalar += [model.support_, model.dual_coef_]
    elif ad == "rf":
        parcalar += [model.feature_importances_]
    else:
        parcalar += [model.class_prior_]
    return parcalar, m


# On isleme ve model yalnizca egitim bolumunden ogrenir: test satirlari bozulunca ogrenilenler degismez, egitim satirlari bozulunca degisir (sizinti yok).
@pytest.mark.parametrize("ad", list(HATLAR))
def test_on_isleme_ve_model_yalniz_egitim_bolumunda_ogrenir(xy, ad):
    """Test satirlari bozulursa ogrenilenler ayni kalir, egitim satirlari bozulursa degisir, on isleme girdisi yalniz egitim satirlaridir."""
    X, y = xy
    # tr: egitim satir indeksleri, te: test satir indeksleri.
    tr, te = _bolme(X, y)
    # 1) on isleme egitim istatistigini kullanir (tum veriyi degil)
    _, m = _ogrenilen(ad, X, y, tr, te)
    olcek = m["on"].named_transformers_["sayisal"].named_steps["olcek"]
    # Elle hesap: ilk sayisal sutun yas. Eksikler egitim medyaniyla doldurulur, sonra egitim ortalamasi alinir. Olceklemenin ogrendigi ortalama buna esit olmali. approx: kayan nokta yuvarlama farkina izin verir.
    egitim_med = X.iloc[tr]["age"].median()
    assert olcek.mean_[0] == pytest.approx(
        X.iloc[tr]["age"].fillna(egitim_med).mean())
    # Karsi kontrol: ayni on isleme tum veriyle fit edilirse ortalama farkli cikmali. Ayni cikarsa ustteki esitlik egitimi tum veriden ayirt edemez.
    tum = clone(m["on"]).fit(X, y).named_transformers_["sayisal"] \
        .named_steps["olcek"]
    assert not np.isclose(olcek.mean_[0], tum.mean_[0])
    # 2) model adimina giren veri, yalniz egitim satirlarindan ogrenilen on islemeyle donusturulmus egitim satirlaridir
    # Gozcu on isleme ile model arasina konur, boylece modelin gordugu egitim verisi yakalanir.
    adimlar = [("on", HATLAR[ad]()["on"]), ("gozcu", _Gozcu()),
               ("model", HATLAR[ad]()["model"])]
    r = cross_validate(Pipeline(adimlar), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    kayit = r["estimator"][0]["gozcu"].fit_verisi
    # Modele giren satir sayisi egitim satir sayisina esit olmali. Fazlaysa test satirlari da egitime girmis demektir.
    assert kayit.shape[0] == len(tr)
    # beklenen: on isleme yalniz egitim satirlariyla fit edilip egitim satirlarina uygulanir. Gozcunun gordugu veri bununla ayni olmali.
    beklenen = clone(HATLAR[ad]()["on"]).fit(X.iloc[tr], y.iloc[tr]) \
        .transform(X.iloc[tr])
    assert np.allclose(kayit, beklenen)
    # 3) test satirlarini/etiketlerini bozmak ogrenileni degistirmez
    X2, y2 = _bozulmus_kopya(X, y, te)
    # Bozmanin gercekten bir sey degistirdigini dogrular. Degismemisse asagidaki esitlik anlamsiz olurdu.
    assert not X2.iloc[te].equals(X.iloc[te])
    a, _ = _ogrenilen(ad, X, y, tr, te)
    b, _ = _ogrenilen(ad, X2, y2, tr, te)
    # Test satirlari bozuldu ama ogrenilenlerin hepsi birebir ayni olmali. Degisirse hat test satirlarindan ogrenmis, yani sizinti var demektir.
    for p, q in zip(a, b):
        assert np.array_equal(p, q)
    # 4) duyarlilik kontrolu: egitim satirlari bozulursa ogrenilen degisir
    # Karsi kontrol: bu sefer egitim satirlari bozulur. Ogrenilenlerden en az biri degismeli. Hicbiri degismezse test bos yere gecer, sizintiyi yakalayamaz.
    X3, y3 = _bozulmus_kopya(X, y, tr)
    c, _ = _ogrenilen(ad, X3, y3, tr, te)
    assert any(not np.array_equal(p, q) for p, q in zip(a, c))


# ---- model_kur: ic ice CV gunlugunden --------------------------------------
# Ic ice CV parametre gunlugu okunur ve her satirdan model kurulabilir, bilinen satirlar ve bos max_depth dogru okunur.
def test_parametre_gunlugu_okunur_ve_model_kurulur():
    for ad in ["lr", "svm", "rf", "knn"]:
        # g: {(tekrar, kat): parametreler} sozlugu. Ic ice CV'nin her dis katmaninda secilen ayarlar kayitlidir.
        g = secilen_parametreleri_oku(ad)
        # 10 tekrar x 5 kat = 50 dis katman olmali ve anahtarlar tam (tekrar, kat) ciftleri olmali. Eksik katman olursa sonraki analizler yanlis eslesir.
        assert len(g) == 50
        assert set(g) == {(t, k) for t in range(10) for k in range(5)}
        # Her katmanin parametreleriyle model kurulabilmeli ve hattin ilk adimi on isleme olmali.
        for p in g.values():
            m = model_kur(ad, p)
            assert [a for a, _ in m.steps][0] == "on"
    # bilinen satirlar
    # Gunlugun ilk satiri elle kontrol edilir: SVM icin dogrusal cekirdek, bu cekirdekte gamma yok oldugu icin bos hucre None olarak okunur.
    assert secilen_parametreleri_oku("svm")[(0, 0)]["kernel"] == "linear"
    assert secilen_parametreleri_oku("svm")[(0, 0)]["gamma"] is None
    # K-NN icin ilk satirdaki K ve metrik, kurulan modele dogru aktarilmali.
    m = model_kur("knn", secilen_parametreleri_oku("knn")[(0, 0)])
    assert m["knn"].n_neighbors == 5 and m["knn"].metric == "manhattan"
    # sinirsiz max_depth bos hucredir (None), sayisal olan tamsayi okunur
    # Random Forest'ta max_depth ya None (sinirsiz) ya da tam sayi olmali. Metin ("2" gibi) kalirsa model kurulurken hata verir.
    rf = secilen_parametreleri_oku("rf")
    assert all(p["max_depth"] is None or isinstance(p["max_depth"], int)
               for p in rf.values())
    # Ilk satirda max_depth 2 okunur.
    assert rf[(0, 0)]["max_depth"] == 2
    # max_depth None verilince model_kur bunu atlamamali, sinirsiz derinlik olarak aktarmali.
    assert model_kur("rf", {**rf[(0, 0)], "max_depth": None})["model"].max_depth is None


# ---- acik varsayilanlar (scikit-learn 1.10.0 degerleriyle ayni, sabit) -------
# Yardimci: bir nesnenin parametrelerinin beklenen deger ve turde olup olmadigini denetler.
def _kontrol(nesne, beklenen):
    # get_params: nesnenin tum ayarlarini sozluk olarak verir.
    p = nesne.get_params()
    # Her beklenen ayar hem deger hem tur olarak ayni olmali (ornegin 1 ile 1.0 ya da True ile 1 ayirt edilir). Hata mesajinda nesne adi ve ayar adi gorunur.
    for ad, deger in beklenen.items():
        assert p[ad] == deger and type(p[ad]) is type(deger), (type(nesne).__name__, ad, p[ad])


# Yardimci: ColumnTransformer'in alt hatlarini ad ile sozluge cevirir.
def _kolonlar(hat):
    """ColumnTransformer'in (fit edilmemis) alt hatlari: {ad: transformer}."""
    # transformers: (ad, donusturucu, sutunlar) uclulerinin listesi. Yalniz ad ve donusturucu alinir.
    return {ad: t for ad, t, _ in hat.transformers}


# Sonucu etkileyen kutuphane varsayilanlari kodda acik yazilidir ve beklenen degerdedir: kutuphane surumu degisse bile sonuc ayni kalsin diye.
def test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit():
    # Ice aktarmalar yalnizca bu testte gerektigi icin burada yapilir.
    from kaynak.kmeans import _kmeans, kmeans_hatti, kume_tahmin_siniflandirici
    from kaynak.knn import knn_hatti
    from kaynak.veri import kmeans_icin_hat, onisleme_hatti
    # K-NN: komsu arama algoritmasi ve yaprak boyutu acik yazilmis olmali. PCA: cozucu ve beyazlatma acik olmali.
    _kontrol(knn_hatti()["knn"], {"algorithm": "auto", "leaf_size": 30})
    _kontrol(knn_hatti(sadelestirme=("pca", 3))["pca"], {"svd_solver": "auto", "whiten": False})
    # km: K-Means'in sonucu etkileyen ortak ayarlari. Hat n_init=20 ile kurulur, _kmeans yardimcisi da ayni ayarlari tasimali.
    km = {"init": "k-means++", "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}
    _kontrol(kmeans_hatti()["kmeans"], {**km, "n_init": 20})
    _kontrol(_kmeans(2, 20, 42), km)
    _kontrol(kmeans_hatti(sadelestirme=("pca", 2))["pca"], {"svd_solver": "auto", "whiten": False})
    # Kume etiket siniflandiricisinin ic K-Means'i de k-means++ baslangicini kullanmali. Kucuk rastgele bir tabloyla kurulup ayarina bakilir.
    assert kume_tahmin_siniflandirici()["kume"]._kumele(np.random.RandomState(0).randn(8, 2), 2).get_params()["init"] == "k-means++"
    # LR, SVM ve RF'in sonucu etkileyen ayarlari: durma toleransi, sinif agirligi, cozucu, agac sayisi vb. acik yazilmis olmali.
    _kontrol(lr_hatti()["model"], {"tol": 1e-4, "class_weight": None, "solver": "saga",
                                   "max_iter": 5000})
    _kontrol(svm_hatti()["model"], {"tol": 1e-3, "class_weight": None})
    _kontrol(rf_hatti()["model"], {"criterion": "gini", "bootstrap": True, "class_weight": None,
                                   "n_estimators": 300})
    # Her iki kodlama icin on isleme alt hatlari gezilir: sayisal sutunlar medyanla, ordinal (ca) sutunu en sik degerle doldurulur ve ikisi de olceklenir.
    for kodlama in KODLAMALAR:
        kol = _kolonlar(onisleme_hatti(kodlama))
        for ad, strateji in (("sayisal", "median"), ("ordinal", "most_frequent")):
            doldur, olcek = kol[ad]["doldur"], kol[ad]["olcek"]
            _kontrol(doldur, {"strategy": strateji})
            # Eksik deger isareti NaN olmali. NaN kendisine esit olmadigi icin == yerine np.isnan ile sinanir.
            assert np.isnan(doldur.missing_values)
            _kontrol(olcek, {"with_mean": True, "with_std": True})
    # Kodlayicilar: one-hot hicbir duzeyi atmaz, bilinmeyen duzeyi yok sayar ve duz dizi verir. Ordinal bilinmeyen duzeye -1 verir.
    _kontrol(_kolonlar(onisleme_hatti("onehot"))["kategorik"]["kodla"],
             {"categories": "auto", "drop": None, "handle_unknown": "ignore", "sparse_output": False})
    _kontrol(_kolonlar(onisleme_hatti("ordinal"))["kategorik"]["kodla"],
             {"categories": "auto", "handle_unknown": "use_encoded_value", "unknown_value": -1})
    # K-Means icin ozel on isleme hattinin sayisal alt hatti de medyan doldurma ve standart olcekleme kullanmali.
    sayisal = _kolonlar(kmeans_icin_hat())["sayisal"]
    _kontrol(sayisal["doldur"], {"strategy": "median"})
    _kontrol(sayisal["olcek"], {"with_mean": True, "with_std": True})
    # olcek istenmezse StandardScaler yoktur, doldurma vardir
    # olcekle=False ile kurulan hatta yalniz "doldur" adimi kalmali.
    olceksiz = _kolonlar(onisleme_hatti(olcekle=False))["sayisal"]
    assert [a for a, _ in olceksiz.steps] == ["doldur"]
