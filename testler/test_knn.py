"""kaynak.knn testleri: kurulum, sizinti, olceklemesiz hat, nihai model, tohum."""
import itertools

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from kaynak import veri
from kaynak.degerlendirme import capraz_dogrula
from kaynak.knn import SECILEN_PARAMETRELER, en_iyi_knn_modeli, knn_hatti
from kaynak.veri import ozellik_adlari

# Denenen sadelestirme secenekleri: yok, ozellik secimi (iki olcutle) ve PCA.
SADE = [None, ("secim", 8), ("secim", 8, "mutual_info"), ("pca", 5)]


# Veri yuklemesi modul basina bir kez yapilir (testleri hizlandirir).
@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


# Her sadelestirme, olcekleme ve kodlama kombinasyonu icin hat dogru adimlarla kurulur, calisir ve eksik deger birakmaz.
@pytest.mark.parametrize("sade,olceksiz,kodlama",
                         list(itertools.product(SADE, [False, True],
                                                ["onehot", "ordinal"])))
def test_her_kombinasyon_kurulur_ve_calisir(xy, sade, olceksiz, kodlama):
    X, y = xy
    model = knn_hatti(k=7, sadelestirme=sade, olceklemesiz=olceksiz,
                      kodlama=kodlama)
    assert isinstance(model, Pipeline)
    ad = [a for a, _ in model.steps]
    beklenen = ["on"] + ([] if sade is None else
                         ["sec" if sade[0] == "secim" else "pca"]) + ["knn"]
    assert ad == beklenen
    kat = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=42)
    tablo, ozet = capraz_dogrula(model, X, y, katmanlar=kat)
    assert len(tablo) == 3
    assert tablo.dogruluk.between(0, 1).all()
    # eksik deger kalmaz
    Z = model[:-1].fit(X, y).transform(X)
    assert not np.isnan(Z).any()


# Gecersiz sadelestirme ya da kodlama secenegi acik bir hata verir.
def test_gecersiz_secenekler():
    with pytest.raises(ValueError):
        knn_hatti(sadelestirme=("baska", 3))
    with pytest.raises(ValueError):
        knn_hatti(sadelestirme=("secim", 3, "yok"))
    with pytest.raises(ValueError):
        knn_hatti(kodlama="x", olceklemesiz=True)


# Yardimci adim: kendinden sonraki adima giren egitim verisini kaydeder, sizinti testlerinde kullanilir.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisini kaydeden saydam adim."""

    def __init__(self):
        self.fit_verisi = None

    def fit(self, X, y=None):
        self.fit_verisi = np.array(X, copy=True)
        return self

    def transform(self, X):
        return X


# Yardimci: yalniz test satirlarinin ozelligini ve etiketini bozar, egitim satirlari ayni kalir.
def _bozulmus_kopya(X, y, test_ind, tohum=0):
    """Yalniz test satirlarinin ozelliklerini ve etiketlerini bozar."""
    rs = np.random.RandomState(tohum)
    X2, y2 = X.copy(), y.copy()
    for ad in ["age", "trestbps", "chol", "thalach"]:
        X2.iloc[test_ind, X2.columns.get_loc(ad)] = rs.uniform(
            -1000, 1000, size=len(test_ind))
    y2.iloc[test_ind] = 1 - y2.iloc[test_ind].values
    return X2, y2


# Yardimci: capraz dogrulamanin ilk katmaninin egitim ve test indekslerini verir.
def _bolme(X, y):
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=42)
    return next(iter(kat.split(X, y)))


# Ozellik secimi ve PCA, capraz dogrulamada yalnizca egitim bolumunde ogrenilir, test satirlari bu adima girmez (sizinti yok).
@pytest.mark.parametrize("sade", [("secim", 8), ("secim", 8, "mutual_info"),
                                  ("pca", 5)])
def test_sec_ve_pca_fit_verisi_yalniz_egitim_bolumudur(xy, sade):
    """CV benzeri bolmede secim/PCA adimina giren fit verisi yalniz egitimdir."""
    X, y = xy
    tr, te = _bolme(X, y)
    model = knn_hatti(sadelestirme=sade)
    ad = "sec" if sade[0] == "secim" else "pca"
    # gozcuyu secim/PCA adiminin onune koy (ayni veriyi gorur)
    adimlar = list(model.steps)
    i = [a for a, _ in adimlar].index(ad)
    adimlar.insert(i, ("gozcu", _Gozcu()))
    boru = Pipeline(adimlar)
    res = cross_validate(boru, X, y, cv=[(tr, te)], return_estimator=True,
                         scoring="accuracy")
    kayit = res["estimator"][0]["gozcu"].fit_verisi
    assert kayit.shape[0] == len(tr)
    # kayit, yalniz egitim satirlarindan elde edilen on islemeyle ozdestir
    on = clone(model["on"]).fit(X.iloc[tr], y.iloc[tr])
    assert np.allclose(kayit, on.transform(X.iloc[tr]))
    # test satirlarini iceren (tum veri) bir fit farkli olurdu
    tum = clone(model["on"]).fit(X, y).transform(X)
    assert not np.allclose(kayit.mean(axis=0), tum.mean(axis=0))


# Yalniz test satirlari ve etiketleri bozulursa secim ve PCA ayni kalir, egitim satirlari bozulursa degisir (olcut sizintiyi yakalayabilir).
@pytest.mark.parametrize("sade", [("secim", 8), ("secim", 8, "mutual_info"),
                                  ("pca", 5)])
def test_test_bolumunu_ve_etiketini_bozmak_ogrenileni_degistirmez(xy, sade):
    """CV icinde yalniz test satirlari/etiketleri bozulursa secim/PCA ayni kalir."""
    X, y = xy
    tr, te = _bolme(X, y)
    ad = "sec" if sade[0] == "secim" else "pca"

    def ogrenilen(Xa, ya):
        r = cross_validate(knn_hatti(sadelestirme=sade), Xa, ya,
                           cv=[(tr, te)], return_estimator=True,
                           scoring="accuracy")
        adim = r["estimator"][0][ad]
        if ad == "sec":
            return adim.get_support(), adim.scores_
        return adim.components_, adim.mean_

    X2, y2 = _bozulmus_kopya(X, y, te)
    assert not X2.iloc[te].equals(X.iloc[te])
    assert not np.array_equal(y2.iloc[te].values, y.iloc[te].values)
    a1, a2 = ogrenilen(X, y)
    b1, b2 = ogrenilen(X2, y2)
    assert np.array_equal(a1, b1)
    assert np.array_equal(a2, b2)
    # duyarlilik kontrolu: egitim satirlari bozulursa ogrenilen degisir
    X3, y3 = _bozulmus_kopya(X, y, tr)
    c1, c2 = ogrenilen(X3, y3)
    assert not (np.array_equal(a1, c1) and np.allclose(a2, c2))


# Ozellik secimi skorlari egitim etiketlerinden gelir, test etiketlerinin cevrilmesi onu etkilemez.
def test_secim_egitim_etiketlerine_dayanir_test_etiketi_kullanilmaz(xy):
    X, y = xy
    tr, te = _bolme(X, y)

    def skorlar(ya):
        r = cross_validate(knn_hatti(sadelestirme=("secim", 8)), X, ya,
                           cv=[(tr, te)], return_estimator=True,
                           scoring="accuracy")
        return r["estimator"][0]["sec"].scores_

    temel = skorlar(y)
    # yalniz test etiketleri cevrilirse skorlar ayni
    y_te = y.copy()
    y_te.iloc[te] = 1 - y_te.iloc[te].values
    assert np.array_equal(temel, skorlar(y_te))
    # egitim etiketleri karistirilirsa skorlar degisir
    y_tr = y.copy()
    y_tr.iloc[tr] = np.random.RandomState(0).permutation(y_tr.iloc[tr].values)
    assert not np.allclose(temel, skorlar(y_tr))


# PCA yalnizca egitim bolumunde ogrenilir, tahmin sirasinda bilesenler degismez ve tum veriyle ogrenilenden farklidir.
def test_pca_yalniz_egitimde_fit_edilir(xy):
    X, y = xy
    Xe, ye = X.iloc[:200], y.iloc[:200]
    Xt = X.iloc[200:]
    m = knn_hatti(sadelestirme=("pca", 5)).fit(Xe, ye)
    bilesen = m["pca"].components_.copy()
    ort = m["pca"].mean_.copy()
    m.predict(Xt)
    m.predict(Xt.iloc[::-1] * 1.0)
    assert np.array_equal(bilesen, m["pca"].components_)
    assert np.array_equal(ort, m["pca"].mean_)
    # PCA ortalamasi egitim bolumunun donusturulmus ortalamasidir (olcek ortalama 0)
    Ze = m["on"].transform(Xe)
    assert np.allclose(ort, Ze.mean(axis=0))
    # tum veride fit edilirse farkli olur (test bolumu fit'e girmiyor)
    tam = knn_hatti(sadelestirme=("pca", 5)).fit(X, y)
    assert (tam["pca"].components_.shape != bilesen.shape
            or not np.allclose(tam["pca"].components_, bilesen))


# Olceklemesiz hat olcekleme yapmaz (ham olcek korunur) ama doldurmayi egitim istatistikleriyle yine yapar.
def test_olceklemesiz_olcekleme_yapmaz_doldurma_yapar(xy):
    X, y = xy
    m = knn_hatti(olceklemesiz=True).fit(X, y)
    Z = m["on"].transform(X)
    ad = ozellik_adlari(m)
    assert not np.isnan(Z).any()
    s = Z.std(axis=0)
    assert s[ad.index("chol")] > 10          # ham olcek korunur
    assert s[ad.index("age")] > 5
    assert not np.isclose(s[ad.index("chol")], 1.0, atol=0.5)
    olcekli = knn_hatti().fit(X, y)["on"].transform(X)
    assert np.allclose(olcekli[:, :6].std(axis=0), 1.0)
    # doldurma: egitim medyani / en sik deger
    assert X["ca"].isna().any()
    i = X.index[X["ca"].isna()][0]
    assert Z[i, ad.index("ca")] == X["ca"].mode().iloc[0]
    j = X.index[X["thal"].isna()][0]
    thal_sutunlari = [k for k, a in enumerate(ad) if a.startswith("thal_")]
    assert Z[j, thal_sutunlari].sum() == 1.0   # en sik duzeyin one-hot'u


# Nihai model fit edilmemis gelir, secilen parametreleri tasir ve sectigi kodlamayla tutarlidir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli(xy):
    X, y = xy
    m = en_iyi_knn_modeli()
    assert isinstance(m, Pipeline)
    assert not hasattr(m["knn"], "classes_")
    assert set(SECILEN_PARAMETRELER) == {"k", "agirlik", "metrik", "kodlama"}
    knn = m["knn"]
    assert knn.n_neighbors == SECILEN_PARAMETRELER["k"]
    assert knn.weights == SECILEN_PARAMETRELER["agirlik"]
    assert knn.metric == SECILEN_PARAMETRELER["metrik"]
    # kodlama: modelin on isleme adimi, ayni kodlamayla kurulan hatla ozdes
    beklenen = knn_hatti(**SECILEN_PARAMETRELER)
    assert m.get_params()["on__kategorik__kodla"].__class__ is \
        beklenen.get_params()["on__kategorik__kodla"].__class__
    kod = SECILEN_PARAMETRELER["kodlama"]
    karsit = "ordinal" if kod == "onehot" else "onehot"
    diger = knn_hatti(kodlama=karsit)
    Zm = clone(m["on"]).fit(X, y).transform(X)
    assert Zm.shape == clone(beklenen["on"]).fit(X, y).transform(X).shape
    assert Zm.shape != clone(diger["on"]).fit(X, y).transform(X).shape
    assert m.fit(X, y).predict(X).shape == (len(X),)


# Ayni tohumla capraz dogrulama iki calistirmada birebir ayni sonucu verir (tekrar uretilebilirlik).
def test_tohum_sabit_ayni_sonuc(xy):
    X, y = xy
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    for sade in [None, ("secim", 8, "mutual_info"), ("pca", 5)]:
        a, _ = capraz_dogrula(knn_hatti(sadelestirme=sade), X, y, katmanlar=kat)
        b, _ = capraz_dogrula(clone(knn_hatti(sadelestirme=sade)), X, y,
                              katmanlar=RepeatedStratifiedKFold(
                                  n_splits=5, n_repeats=2, random_state=42))
        assert a.equals(b)
