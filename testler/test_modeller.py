"""kaynak.modeller testleri: kurulum, skor, izgara uyumu, sizinti, tohum, eslesme."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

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
@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


# Hizli testler icin kucuk capraz dogrulama: 3 kat, 1 tekrar, sabit tohum.
def _kucuk_cv():
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=TOHUM)


# Her model hatti her kodlama ile kurulur (on isleme + model), kucuk CV'de gecerli skorlar uretir ve eksik deger birakmaz.
@pytest.mark.parametrize("kodlama", KODLAMALAR)
@pytest.mark.parametrize("ad", list(HATLAR))
def test_hat_kurulur_ve_kucuk_cv_calisir(xy, ad, kodlama):
    X, y = xy
    model = HATLAR[ad](kodlama=kodlama)
    assert isinstance(model, Pipeline)
    assert [a for a, _ in model.steps] == ["on", "model"]
    tablo, ozet = capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    assert len(tablo) == 3
    assert tablo.dogruluk.between(0, 1).all()
    assert tablo.roc_auc.between(0, 1).all()
    # eksik deger kalmaz
    Z = clone(model)[:-1].fit(X, y).transform(X)
    assert not np.isnan(Z).any()
    if ad == "taban":
        assert np.allclose(tablo.roc_auc, 0.5)
        assert (tablo.duyarlilik == 0).all()


# Skor turleri dogru: LR, RF ve taban olasilik verir, SVM vermez ama karar degeri verir ve ROC AUC sansin ustundedir.
def test_skor_turleri(xy):
    X, y = xy
    assert hasattr(lr_hatti().fit(X, y), "predict_proba")
    assert hasattr(rf_hatti(max_depth=3).fit(X, y), "predict_proba")
    assert hasattr(taban_hatti().fit(X, y), "predict_proba")
    svm = svm_hatti().fit(X, y)
    assert not hasattr(svm, "predict_proba")
    skor = svm.decision_function(X)
    assert skor.shape == (len(X),)
    tablo, _ = capraz_dogrula(svm_hatti(), X, y, katmanlar=_kucuk_cv())
    assert (tablo.roc_auc > 0.5).all()


# Izgaradaki her anahtar hat adimlariyla uyumludur, her deger kabul edilir ve ilk degerlerle hat egitilebilir.
@pytest.mark.parametrize("ad", ["taban", "lr", "svm", "rf"])
def test_izgara_anahtarlari_hat_adimlariyla_uyumlu(xy, ad):
    X, y = xy
    hat = HATLAR[ad]()
    gecerli = set(hat.get_params())
    izgara = IZGARALAR[ad]
    parcalar = izgara if isinstance(izgara, list) else [izgara]
    for parca in parcalar:
        for anahtar, degerler in parca.items():
            assert anahtar in gecerli, anahtar
            assert anahtar == "on" or anahtar.startswith("model__")
            for d in degerler:                      # her deger kabul edilir
                clone(hat).set_params(**{anahtar: d})
        ilk = {a: d[0] for a, d in parca.items()}
        clone(hat).set_params(**ilk).fit(X, y).predict(X)


# Izgara boyutlari beklenen carpimdir ve her izgara iki kodlama secenegi icerir.
def test_izgara_boyutlari_ve_kodlama_secenegi():
    assert izgara_boyutu("taban") == 2
    assert izgara_boyutu("lr") == 9 * 2 * 2
    assert izgara_boyutu("svm") == (6 * 4 + 6) * 2
    assert izgara_boyutu("rf") == 4 * 4 * 2 * 2
    for ad, izgara in IZGARALAR.items():
        for parca in (izgara if isinstance(izgara, list) else [izgara]):
            assert len(parca["on"]) == 2


# Secilen (nihai) parametreler izgaranin icindedir, yani yalnizca denenmis degerler seciliyor.
def test_secilen_parametreler_izgara_icinde():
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
        assert secilen["kodlama"] in KODLAMALAR
        uygun = [p for p in parcalar
                 if all(secilen[k] in p[a] for k, a in harita.items()
                        if a in p)
                 and all(a in harita.values() or a == "on" for a in p)]
        assert uygun, ad


# Nihai modeller fit edilmemis gelir, secilen parametreleri ve sabit tohumu tasir, hepsi egitilip tahmin edebilir, bilinmeyen ad hata verir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli(xy):
    X, y = xy
    for ad in ["taban", "lr", "svm", "rf"]:
        m = en_iyi_model(ad)
        assert isinstance(m, Pipeline)
        assert not hasattr(m["model"], "classes_")
        assert m.get_params()["on__kategorik__kodla"].__class__.__name__ \
            == "OneHotEncoder"
    p = SECILEN_PARAMETRELER
    assert en_iyi_model("lr")["model"].alpha == p["lr"]["alpha"]
    assert en_iyi_model("lr")["model"].l1_ratio == p["lr"]["l1_ratio"]
    assert en_iyi_model("svm")["model"].C == p["svm"]["c"]
    assert en_iyi_model("svm")["model"].gamma == p["svm"]["gamma"]
    assert en_iyi_model("svm")["model"].kernel == p["svm"]["kernel"]
    assert en_iyi_model("rf")["model"].max_depth == p["rf"]["max_depth"]
    assert en_iyi_model("rf")["model"].min_samples_leaf \
        == p["rf"]["min_samples_leaf"]
    assert en_iyi_model("rf")["model"].random_state == TOHUM
    # knn ve kmeans: yeniden kullanilir, fit edilmemis
    knn = en_iyi_model("knn")
    assert knn.steps[-1][0] == "knn" and not hasattr(knn["knn"], "classes_")
    km = en_iyi_model("kmeans")
    assert km.steps[-1][0] == "kume" and not hasattr(km["kume"], "kmeans_")
    for ad in ["lr", "svm", "rf", "knn", "kmeans", "taban"]:
        assert en_iyi_model(ad).fit(X, y).predict(X).shape == (len(X),)
    with pytest.raises(ValueError):
        en_iyi_model("yok")


# Ayni tohumla iki capraz dogrulama calistirmasi birebir ayni tabloyu verir (tekrar uretilebilirlik).
@pytest.mark.parametrize("ad", list(HATLAR))
def test_tohum_sabit_ayni_sonuc(xy, ad):
    X, y = xy
    a, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    b, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    assert a.equals(b)


# Yardimci adim: kendinden sonraki adima giren egitim verisini kaydeder.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisini kaydeden saydam adim."""

    def __init__(self):
        self.fit_verisi = None

    def fit(self, X, y=None):
        self.fit_verisi = np.array(X, copy=True)
        return self

    def transform(self, X):
        return X


# Yardimci: capraz dogrulamanin ilk katmaninin egitim ve test indekslerini verir.
def _bolme(X, y):
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=TOHUM)
    return next(iter(kat.split(X, y)))


# Yardimci: yalniz verilen satirlarin ozelligini ve etiketini bozar.
def _bozulmus_kopya(X, y, ind, tohum=0):
    """Yalniz `ind` satirlarinin ozelliklerini ve etiketlerini bozar."""
    rs = np.random.RandomState(tohum)
    X2, y2 = X.copy(), y.copy()
    for ad in ["age", "trestbps", "chol", "thalach"]:
        X2.iloc[ind, X2.columns.get_loc(ad)] = rs.uniform(-1000, 1000,
                                                          size=len(ind))
    y2.iloc[ind] = 1 - y2.iloc[ind].values
    return X2, y2


# Yardimci: gercek hat yolunda (Pipeline + CV bolmesi) ogrenilen on isleme ve model degerlerini bir listede toplar.
def _ogrenilen(ad, X, y, tr, te):
    """Uretim yolunda (Pipeline + CV bolmesi) fit edilen on isleme ve model ogrenmelerini tek bir dizi listesi olarak dondurur."""
    r = cross_validate(HATLAR[ad](), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    m = r["estimator"][0]
    on = m["on"]
    olcek = on.named_transformers_["sayisal"].named_steps["olcek"]
    doldur = on.named_transformers_["sayisal"].named_steps["doldur"]
    kodla = on.named_transformers_["kategorik"].named_steps["kodla"]
    parcalar = [olcek.mean_, olcek.scale_, doldur.statistics_,
                np.concatenate([np.asarray(c, float)
                                for c in kodla.categories_])]
    model = m["model"]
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
    tr, te = _bolme(X, y)
    # 1) on isleme egitim istatistigini kullanir (tum veriyi degil)
    _, m = _ogrenilen(ad, X, y, tr, te)
    olcek = m["on"].named_transformers_["sayisal"].named_steps["olcek"]
    egitim_med = X.iloc[tr]["age"].median()
    assert olcek.mean_[0] == pytest.approx(
        X.iloc[tr]["age"].fillna(egitim_med).mean())
    tum = clone(m["on"]).fit(X, y).named_transformers_["sayisal"] \
        .named_steps["olcek"]
    assert not np.isclose(olcek.mean_[0], tum.mean_[0])
    # 2) model adimina giren veri, yalniz egitim satirlarindan ogrenilen on islemeyle donusturulmus egitim satirlaridir
    adimlar = [("on", HATLAR[ad]()["on"]), ("gozcu", _Gozcu()),
               ("model", HATLAR[ad]()["model"])]
    r = cross_validate(Pipeline(adimlar), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    kayit = r["estimator"][0]["gozcu"].fit_verisi
    assert kayit.shape[0] == len(tr)
    beklenen = clone(HATLAR[ad]()["on"]).fit(X.iloc[tr], y.iloc[tr]) \
        .transform(X.iloc[tr])
    assert np.allclose(kayit, beklenen)
    # 3) test satirlarini/etiketlerini bozmak ogrenileni degistirmez
    X2, y2 = _bozulmus_kopya(X, y, te)
    assert not X2.iloc[te].equals(X.iloc[te])
    a, _ = _ogrenilen(ad, X, y, tr, te)
    b, _ = _ogrenilen(ad, X2, y2, tr, te)
    for p, q in zip(a, b):
        assert np.array_equal(p, q)
    # 4) duyarlilik kontrolu: egitim satirlari bozulursa ogrenilen degisir
    X3, y3 = _bozulmus_kopya(X, y, tr)
    c, _ = _ogrenilen(ad, X3, y3, tr, te)
    assert any(not np.array_equal(p, q) for p, q in zip(a, c))


# ---- model_kur: ic ice CV gunlugunden --------------------------------------
# Ic ice CV parametre gunlugu okunur ve her satirdan model kurulabilir, bilinen satirlar ve bos max_depth dogru okunur.
def test_parametre_gunlugu_okunur_ve_model_kurulur():
    for ad in ["lr", "svm", "rf", "knn"]:
        g = secilen_parametreleri_oku(ad)
        assert len(g) == 50
        assert set(g) == {(t, k) for t in range(10) for k in range(5)}
        for p in g.values():
            m = model_kur(ad, p)
            assert [a for a, _ in m.steps][0] == "on"
    # bilinen satirlar
    assert secilen_parametreleri_oku("svm")[(0, 0)]["kernel"] == "linear"
    assert secilen_parametreleri_oku("svm")[(0, 0)]["gamma"] is None
    m = model_kur("knn", secilen_parametreleri_oku("knn")[(0, 0)])
    assert m["knn"].n_neighbors == 5 and m["knn"].metric == "manhattan"
    # sinirsiz max_depth bos hucredir (None), sayisal olan tamsayi okunur
    rf = secilen_parametreleri_oku("rf")
    assert all(p["max_depth"] is None or isinstance(p["max_depth"], int)
               for p in rf.values())
    assert rf[(0, 0)]["max_depth"] == 2
    assert model_kur("rf", {**rf[(0, 0)], "max_depth": None})["model"].max_depth is None


# ---- acik varsayilanlar (scikit-learn 1.10.0 degerleriyle ayni, sabit) -------
# Yardimci: bir nesnenin parametrelerinin beklenen deger ve turde olup olmadigini denetler.
def _kontrol(nesne, beklenen):
    p = nesne.get_params()
    for ad, deger in beklenen.items():
        assert p[ad] == deger and type(p[ad]) is type(deger), (type(nesne).__name__, ad, p[ad])


# Yardimci: ColumnTransformer'in alt hatlarini ad ile sozluge cevirir.
def _kolonlar(hat):
    """ColumnTransformer'in (fit edilmemis) alt hatlari: {ad: transformer}."""
    return {ad: t for ad, t, _ in hat.transformers}


# Sonucu etkileyen kutuphane varsayilanlari kodda acik yazilidir ve beklenen degerdedir: kutuphane surumu degisse bile sonuc ayni kalsin diye.
def test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit():
    from kaynak.kmeans import _kmeans, kmeans_hatti, kume_tahmin_siniflandirici
    from kaynak.knn import knn_hatti
    from kaynak.veri import kmeans_icin_hat, onisleme_hatti
    _kontrol(knn_hatti()["knn"], {"algorithm": "auto", "leaf_size": 30})
    _kontrol(knn_hatti(sadelestirme=("pca", 3))["pca"], {"svd_solver": "auto", "whiten": False})
    km = {"init": "k-means++", "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}
    _kontrol(kmeans_hatti()["kmeans"], {**km, "n_init": 20})
    _kontrol(_kmeans(2, 20, 42), km)
    _kontrol(kmeans_hatti(sadelestirme=("pca", 2))["pca"], {"svd_solver": "auto", "whiten": False})
    assert kume_tahmin_siniflandirici()["kume"]._kumele(np.random.RandomState(0).randn(8, 2), 2).get_params()["init"] == "k-means++"
    _kontrol(lr_hatti()["model"], {"tol": 1e-4, "class_weight": None, "solver": "saga",
                                   "max_iter": 5000})
    _kontrol(svm_hatti()["model"], {"tol": 1e-3, "class_weight": None})
    _kontrol(rf_hatti()["model"], {"criterion": "gini", "bootstrap": True, "class_weight": None,
                                   "n_estimators": 300})
    for kodlama in KODLAMALAR:
        kol = _kolonlar(onisleme_hatti(kodlama))
        for ad, strateji in (("sayisal", "median"), ("ordinal", "most_frequent")):
            doldur, olcek = kol[ad]["doldur"], kol[ad]["olcek"]
            _kontrol(doldur, {"strategy": strateji})
            assert np.isnan(doldur.missing_values)
            _kontrol(olcek, {"with_mean": True, "with_std": True})
    _kontrol(_kolonlar(onisleme_hatti("onehot"))["kategorik"]["kodla"],
             {"categories": "auto", "drop": None, "handle_unknown": "ignore", "sparse_output": False})
    _kontrol(_kolonlar(onisleme_hatti("ordinal"))["kategorik"]["kodla"],
             {"categories": "auto", "handle_unknown": "use_encoded_value", "unknown_value": -1})
    sayisal = _kolonlar(kmeans_icin_hat())["sayisal"]
    _kontrol(sayisal["doldur"], {"strategy": "median"})
    _kontrol(sayisal["olcek"], {"with_mean": True, "with_std": True})
    # olcek istenmezse StandardScaler yoktur, doldurma vardir
    olceksiz = _kolonlar(onisleme_hatti(olcekle=False))["sayisal"]
    assert [a for a, _ in olceksiz.steps] == ["doldur"]
