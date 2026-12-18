"""kaynak.kmeans testleri: kurulum, sizinti, tohum, kenar durumlar."""
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from kaynak import veri
from kaynak.degerlendirme import capraz_dogrula
from kaynak.kmeans import (SECILEN_PARAMETRELER, KumeEtiketSiniflandirici,
                           bootstrap_kararliligi, dis_olcutler,
                           en_iyi_kmeans_modeli, ic_olcut_tablosu,
                           kmeans_hatti, kume_tahmin_siniflandirici,
                           tohum_kararliligi)

# Denenen sadelestirme secenekleri: yok ya da 2 ve 3 bilesenli PCA.
SADE = [None, ("pca", 2), ("pca", 3)]
# Ozellik kumesi: yalnizca surekli ozellikler ya da tumu (kategorikler one-hot ile).
OZ = ["surekli", "tumu"]


# Veri yuklemesi modul basina bir kez yapilir (testleri hizlandirir).
@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


# Her sadelestirme ve ozellik kumesi kombinasyonunda hat dogru adimlarla kurulur, uc kume uretir ve capraz dogrulamada gecerli skorlar verir.
@pytest.mark.parametrize("sade,oz", list(itertools.product(SADE, OZ)))
def test_her_kombinasyon_kurulur_ve_calisir(xy, sade, oz):
    X, y = xy
    kume = kmeans_hatti(k=3, sadelestirme=sade, ozellikler=oz)
    ad = [a for a, _ in kume.steps]
    assert ad == ["on"] + ([] if sade is None else ["pca"]) + ["kmeans"]
    atama = kume.fit(X).predict(X)
    assert set(np.unique(atama)) == {0, 1, 2}
    assert not np.isnan(kume[:-1].transform(X)).any()
    tahmin = kume_tahmin_siniflandirici(k=3, sadelestirme=sade, ozellikler=oz)
    kat = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=42)
    tablo, _ = capraz_dogrula(tahmin, X, y, katmanlar=kat)
    assert len(tablo) == 3
    assert tablo.dogruluk.between(0, 1).all()
    assert tablo.roc_auc.between(0, 1).all()


# Gecersiz ozellik kumesi ya da K-Means icin desteklenmeyen sadelestirme acik bir hata verir.
def test_gecersiz_secenekler():
    with pytest.raises(ValueError):
        kmeans_hatti(ozellikler="x").fit(veri.yukle_veri()[0])
    with pytest.raises(ValueError):
        kmeans_hatti(sadelestirme=("secim", 3))


# ---- Sizinti: kumeleme etiketi kullanmaz --------------------------------
# Kumeleme etiket kullanmaz: etiketler karistirilsa bile merkezler ve atamalar ayni kalir, yalnizca kume-etiket eslesmesi degisir.
def test_kumeleme_etikete_bagimsiz(xy):
    X, y = xy
    rng = np.random.RandomState(0)
    y_karisik = rng.permutation(y.values)
    a = kume_tahmin_siniflandirici(k=3).fit(X, y)
    b = kume_tahmin_siniflandirici(k=3).fit(X, y_karisik)
    np.testing.assert_array_equal(a["kume"].kmeans_.cluster_centers_,
                                  b["kume"].kmeans_.cluster_centers_)
    # eslesme ise etikete bagli olmali (test duyarli: etiket degisince oran degisir)
    assert not np.allclose(a["kume"].kume_orani_, b["kume"].kume_orani_)
    p = kmeans_hatti(k=3).fit(X, y)
    q = kmeans_hatti(k=3).fit(X, y_karisik)
    np.testing.assert_array_equal(p.predict(X), q.predict(X))


# Yardimci mutant: merkezleri egitim ve test verisiyle birlikte ogrenir (kasitli sizinti), olcutun duyarliligini gostermek icin.
class _SizintiliSiniflandirici(BaseEstimator):
    """Kasitli sizinti (mutasyon): merkezleri egitim+test ile ogrenir."""

    def __init__(self, test_X=None):
        self.test_X = test_X

    def fit(self, X, y):
        tum = np.vstack([X, self.test_X])
        self.model_ = KumeEtiketSiniflandirici(k=3).fit(
            tum, np.concatenate([y, np.zeros(len(self.test_X), int)]))
        return self

    def predict(self, X):
        return self.model_.predict(X)


# Yardimci: yalnizca egitim satirlarindan bagimsiz ogrenilen referans donusum, uretim hattiyla karsilastirmak icin.
def _referans_donusum(Xe, sade, oz):
    """Bagimsiz referans: yalnizca egitim satirlarindan ogrenilen donusum."""
    from sklearn.decomposition import PCA
    from kaynak.veri import kmeans_icin_hat, onisleme_hatti
    on = (kmeans_icin_hat() if oz == "surekli" else onisleme_hatti("onehot")).fit(Xe)
    pca = None
    if sade is not None:
        pca = PCA(n_components=sade[1], random_state=42).fit(on.transform(Xe))
    return lambda Xq: (pca.transform(on.transform(Xq)) if pca is not None
                       else on.transform(Xq))


# Uretim hattindaki doldurma, olcekleme, PCA, merkezler ve kume-etiket eslesmesi yalnizca egitim satirlarindan ogrenilir (sizinti yok).
@pytest.mark.parametrize("sade,oz", list(itertools.product(SADE, OZ)))
def test_uretim_hatti_yalnizca_egitimden_ogrenir(xy, sade, oz):
    """Uretim hattinin ogrendigi doldurma/olcekleme/PCA/merkez/esleme, yalnizca egitim satirlarindan bagimsiz hesaplananla ayni olmali. Hat egitim disindaki satirlarla (ornegin tum veriyle) kurulmus olsaydi donusum ve merkezler farkli cikar ve bu test duser."""
    from sklearn.cluster import KMeans
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    Xe, ye = X.iloc[egitim], y.iloc[egitim]
    m = kume_tahmin_siniflandirici(k=3, sadelestirme=sade, ozellikler=oz).fit(Xe, ye)
    donusum = _referans_donusum(Xe, sade, oz)
    # (1) Test satirlarinin donusumu egitimden ogrenilmis parametrelerle yapilir
    np.testing.assert_allclose(m[:-1].transform(X.iloc[test]),
                               donusum(X.iloc[test]), atol=1e-9)
    # (2) Merkezler ve esleme, egitim donusumunden bagimsiz hesaplananla ayni
    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(donusum(Xe))
    np.testing.assert_allclose(m["kume"].kmeans_.cluster_centers_,
                               km.cluster_centers_, atol=1e-9)
    oran = np.array([ye.values[km.labels_ == j].mean() for j in range(3)])
    np.testing.assert_allclose(m["kume"].kume_orani_, oran)


# Egitim satirlari bozulunca ogrenilenler degisir, test satirlari ve etiketleri bozulunca degismez.
def test_egitim_satirlari_bozulunca_ogrenilen_degisir_test_bozulunca_degismez(xy):
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)

    def ogren(Xb, yb):
        m = kume_tahmin_siniflandirici(k=3).fit(Xb.iloc[egitim], yb.iloc[egitim])
        return (m[:-1].transform(X.iloc[:5]).copy(),
                m["kume"].kmeans_.cluster_centers_.copy(),
                m["kume"].kume_orani_.copy())

    temel = ogren(X, y)
    Xt, yt = X.copy(), y.copy()
    Xt.iloc[test, :] = Xt.iloc[test, :] * 1000
    yt.iloc[test] = 1 - yt.iloc[test]
    for a, b in zip(temel, ogren(Xt, yt)):
        np.testing.assert_array_equal(a, b)
    Xe, ye = X.copy(), y.copy()
    Xe.iloc[egitim[:100], :] = Xe.iloc[egitim[:100], :] * 3
    ye.iloc[egitim] = 1 - ye.iloc[egitim]
    donusum, merkez, oran = ogren(Xe, ye)
    assert not np.allclose(donusum, temel[0])
    assert not np.allclose(merkez, temel[1])
    assert not np.allclose(oran, temel[2])


# Yalnizca testin kendi duyarliligini gosterir: test verisiyle kurulan sizintili surum merkezleri degistirir, yani olcut sizintiyi gorebilir.
def test_olcut_duyarliligi_kendi_sizintili_mutantimiz(xy):
    """Yalnizca testin kendi duyarliligini gosterir (uretim kodunu sinamaz): test icinde yazilmis sizintili bir surum merkezleri degistirir."""
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    Z = clone(kmeans_hatti(k=3).named_steps["on"]).fit(X.iloc[egitim])
    Ze, Zt = Z.transform(X.iloc[egitim]), Z.transform(X.iloc[test])
    temiz = KumeEtiketSiniflandirici(k=3).fit(Ze, y.iloc[egitim])
    sizinti = _SizintiliSiniflandirici(test_X=Zt).fit(Ze, y.iloc[egitim].values)
    fark = np.abs(temiz.kmeans_.cluster_centers_
                  - sizinti.model_.kmeans_.cluster_centers_).max()
    assert fark > 1e-3


# Yardimci adim: kendinden sonraki adima giren egitim satirlarinin indekslerini kaydeder.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisinin indekslerini kaydeder."""

    def __init__(self):
        self.indeks = None

    def fit(self, X, y=None):
        self.indeks = set(X.index)
        return self

    def transform(self, X):
        return X


# Yardimci mutant: fit sirasinda tum veriyi ilk adima verir (kasitli sizinti).
class _SizintiliHat(Pipeline):
    """Mutasyon: fit'te ilk adima tum veriyi verir."""
    tum_X = None

    def fit(self, X, y=None, **kw):
        return super().fit(type(self).tum_X, None if y is None else
                           np.concatenate([y, np.zeros(len(type(self).tum_X)
                                                       - len(y), int)]))


# Hatta fit yalnizca egitim satirlarini gorur, test satirlari hic girmez. Sizintili surumde gozcu bunu yakalar.
def test_fit_yalnizca_egitim_satirlarini_gorur_gozcu(xy):
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    hat = Pipeline([("gozcu", _Gozcu()),
                    *kume_tahmin_siniflandirici(k=3).steps])
    hat.fit(X.iloc[egitim], y.iloc[egitim])
    gorulen = hat.named_steps["gozcu"].indeks
    assert gorulen == set(X.index[egitim])
    assert gorulen.isdisjoint(set(X.index[test]))
    # test-ici sizintili hat (yalnizca gozcunun duyarliligini gosterir)
    _SizintiliHat.tum_X = X
    sizinti = _SizintiliHat([("gozcu", _Gozcu()),
                             *kume_tahmin_siniflandirici(k=3).steps])
    sizinti.fit(X.iloc[egitim], y.iloc[egitim].values)
    assert not sizinti.named_steps["gozcu"].indeks.isdisjoint(
        set(X.index[test]))


# ---- Tohum, secilen model, kenar durumlar ----------------------------------
# Ayni tohumla K-Means ve ic olcut tablosu iki calistirmada birebir ayni sonucu verir.
def test_tohum_sabit(xy):
    X, _ = xy
    a = kmeans_hatti(k=4, ozellikler="tumu").fit(X).predict(X)
    b = kmeans_hatti(k=4, ozellikler="tumu").fit(X).predict(X)
    np.testing.assert_array_equal(a, b)
    ic1 = ic_olcut_tablosu(np.random.RandomState(1).randn(60, 3), range(2, 4))
    ic2 = ic_olcut_tablosu(np.random.RandomState(1).randn(60, 3), range(2, 4))
    pd.testing.assert_frame_equal(ic1, ic2)


# Nihai K-Means modeli fit edilmemis gelir, secilen K ve n_init degerlerini ve sabit tohumu tasir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli():
    m = en_iyi_kmeans_modeli()
    assert not hasattr(m.named_steps["kmeans"], "cluster_centers_")
    assert m.named_steps["kmeans"].n_clusters == SECILEN_PARAMETRELER["k"]
    assert m.named_steps["kmeans"].n_init == SECILEN_PARAMETRELER["n_init"]
    assert m.named_steps["kmeans"].random_state == 42
    assert ("pca" in m.named_steps) == (SECILEN_PARAMETRELER["sadelestirme"]
                                        is not None)


# Kume tabanli siniflandiricinin olasiliklari 0 ile 1 arasindadir, satir toplami 1'dir ve sinif tahmini olasilikla tutarlidir.
def test_predict_proba_aralik_ve_tutarlilik(xy):
    X, y = xy
    m = kume_tahmin_siniflandirici(k=4).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2)
    assert ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_array_equal(m.predict(X), (p[:, 1] > 0.5).astype(int))


# Egitim etiketleri tek sinifsa model cokmez, hep o sinifi tahmin eder.
def test_tek_sinifli_egitim_cokmez(xy):
    X, _ = xy
    m = kume_tahmin_siniflandirici(k=3).fit(X, np.ones(len(X), int))
    assert (m.predict(X) == 1).all()
    assert (m.predict_proba(X)[:, 1] == 1).all()


# Ayni noktalardan olusan (bos ya da birlesen kume olusturan) veride model cokmez, olasiliklar gecerli kalir.
def test_bos_kume_ve_esitlik_cokmez():
    # Ayni noktalar: KMeans bos/birlesik kume uyarisi verebilir, cokmemeli.
    Z = np.zeros((6, 2))
    y = np.array([0, 1, 0, 1, 0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = KumeEtiketSiniflandirici(k=3, n_init=2).fit(Z, y)
    p = m.predict_proba(Z)
    assert ((p >= 0) & (p <= 1)).all()
    assert set(m.predict(Z)) <= {0, 1}


# K verilmediginde en uygun K yalnizca egitim satirlarindan secilir.
def test_ic_secilen_k_egitimden(xy):
    X, y = xy
    m = kume_tahmin_siniflandirici(k=None).fit(X.iloc[:150], y.iloc[:150])
    assert m["kume"].k_secilen_ in range(2, 11)


# Yardimci olcut ve kararlilik fonksiyonlari: ic olcut tablosu, dis olcutler (ARI, saflik), tohum ve bootstrap kararliligi beklenen bicimde calisir.
def test_yardimcilar(xy):
    X, y = xy
    Z = kmeans_hatti(k=2).fit(X)[:-1].transform(X)
    tablo = ic_olcut_tablosu(Z, range(2, 5))
    assert list(tablo.k) == [2, 3, 4]
    assert tablo.inertia.is_monotonic_decreasing
    mukemmel = dis_olcutler(y, y.values)
    assert mukemmel["ari"] == pytest.approx(1) and mukemmel["saflik"] == 1
    rastgele = dis_olcutler(y, np.random.RandomState(0).randint(0, 2, len(y)))
    assert abs(rastgele["ari"]) < 0.1
    ine, ikili, _ = tohum_kararliligi(kmeans_hatti(k=2), X, range(5))
    assert len(ine) == 5 and len(ikili) == 10
    ref = kmeans_hatti(k=2).fit(X).predict(X)
    b = bootstrap_kararliligi(kmeans_hatti(k=2), X, ref, n_tekrar=5)
    assert len(b) == 5 and (b <= 1).all()
