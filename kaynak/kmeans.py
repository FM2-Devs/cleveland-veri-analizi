"""K-Means kumeleme hatti (Cleveland, etiketsiz) ve kume -> etiket siniflandirici.

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.kmeans import (kmeans_hatti, kume_tahmin_siniflandirici,
                               en_iyi_kmeans_modeli)
    X, y = yukle_veri()
    kume = kmeans_hatti(k=3).fit(X)            # etiket verilmez
    etiketler = kume.predict(X)
    tablo, ozet = capraz_dogrula(kume_tahmin_siniflandirici(k=2), X, y)

Ilkeler:
    - Kumelemeye etiket (y) hicbir zaman girmez. Etiket yalnizca dis
      dogrulamada (ARI, NMI, homojenlik, tamlik, saflik) ve kume -> etiket
      eslemesinde kullanilir.
    - K yalnizca ic olcutlerle (inertia, silhouette, Davies-Bouldin,
      Calinski-Harabasz, kararlilik) secilir; etiketle ortusmeye bakilmaz.
    - Doldurma, olcekleme ve (varsa) PCA yalnizca Pipeline icinde, egitim
      bolumunde ogrenilir. Kume -> etiket esleme de yalnizca egitim
      bolumunden ogrenilir.
    - Egitim amaclidir, doktor yerine gecmez.

Pipeline adimlari (kumeleme): "on", istege bagli "pca", "kmeans".
Tahmin hatti: "on", istege bagli "pca", "kume" (KumeEtiketSiniflandirici).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             completeness_score, davies_bouldin_score,
                             homogeneity_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.utils import resample

from kaynak.degerlendirme import TOHUM
from kaynak.veri import kmeans_icin_hat, onisleme_hatti

# K, tum veride yalnizca ic olcutlerle (silhouette) secildi; etiket
# kullanilmadi. Ayrintili gerekce: sonuclar/kmeans/ozet.md.
SECILEN_PARAMETRELER = {
    "k": 2,
    "sadelestirme": None,
    "n_init": 20,
    "ozellikler": "surekli",
}


def _kmeans(k, n_init, random_state):
    """KMeans; sonucu etkileyen varsayilanlar (scikit-learn 1.10) acik yazilir."""
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=300,
                  tol=1e-4, algorithm="lloyd", random_state=random_state)


def _on_hat(ozellikler):
    if ozellikler == "surekli":
        return kmeans_icin_hat()
    if ozellikler == "tumu":
        return onisleme_hatti("onehot")
    raise ValueError("ozellikler 'surekli' veya 'tumu' olmali")


def _on_adimlar(sadelestirme, ozellikler):
    adimlar = [("on", _on_hat(ozellikler))]
    if sadelestirme is not None:
        if sadelestirme[0] != "pca":
            raise ValueError("sadelestirme None veya ('pca', n) olmali")
        adimlar.append(("pca", PCA(n_components=sadelestirme[1],
                                   svd_solver="auto", whiten=False,
                                   random_state=TOHUM)))
    return adimlar


def kmeans_hatti(k=2, sadelestirme=None, n_init=20, ozellikler="surekli"):
    """Fit edilmemis K-Means Pipeline'i dondurur (etiketsiz kumeleme).

    k: kume sayisi. sadelestirme: None ya da ("pca", n_bilesen) (Pipeline
    icinde). n_init: baslangic sayisi (acik). ozellikler: "surekli" (5 surekli
    sutun) ya da "tumu" (one-hot, 25 sutun; K-Means'in kategoriklerle
    uygunsuzlugunu gostermek icin). random_state sabit (TOHUM).
    """
    adimlar = _on_adimlar(sadelestirme, ozellikler)
    adimlar.append(("kmeans", _kmeans(k, n_init, TOHUM)))
    return Pipeline(adimlar)


class KumeEtiketSiniflandirici(BaseEstimator, ClassifierMixin):
    """Egitimde kumele, her kumeye egitim cogunluk etiketini ata.

    fit(X, y): KMeans yalnizca X ile kurulur (y kumelemeye girmez); sonra her
    kumenin egitim Hastalik orani hesaplanir. k=None ise K, egitim bolumunde
    silhouette ile k_araligi icinden secilir (etiketsiz).
    predict: en yakin merkezin kumesinin cogunluk etiketi (oran > 0,5 -> 1;
    esitlikte egitim cogunlugu). predict_proba: kumenin egitim Hastalik orani
    (bos kume icin genel egitim orani).
    """

    def __init__(self, k=2, n_init=20, k_araligi=range(2, 11),
                 random_state=TOHUM):
        self.k = k
        self.n_init = n_init
        self.k_araligi = k_araligi
        self.random_state = random_state

    def _kumele(self, X, k):
        return _kmeans(k, self.n_init, self.random_state).fit(X)

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        if self.k is None:
            en, en_k = -np.inf, None
            for k in self.k_araligi:
                if k >= len(X):
                    continue
                s = silhouette_score(X, self._kumele(X, k).labels_)
                if s > en:
                    en, en_k = s, k
            self.k_secilen_ = en_k
        else:
            self.k_secilen_ = self.k
        self.kmeans_ = self._kumele(X, self.k_secilen_)
        self.classes_ = np.array([0, 1])
        self.genel_oran_ = float(y.mean())
        etiket = self.kmeans_.labels_
        oran = np.full(self.k_secilen_, self.genel_oran_)
        self.kume_n_ = np.zeros(self.k_secilen_, int)
        for j in range(self.k_secilen_):
            uye = etiket == j
            self.kume_n_[j] = int(uye.sum())
            if uye.any():
                oran[j] = y[uye].mean()
        self.kume_orani_ = oran
        genel = int(self.genel_oran_ > 0.5)
        self.kume_etiketi_ = np.where(oran > 0.5, 1,
                                      np.where(oran < 0.5, 0, genel))
        return self

    def predict(self, X):
        return self.kume_etiketi_[self.kmeans_.predict(np.asarray(X, float))]

    def predict_proba(self, X):
        p = self.kume_orani_[self.kmeans_.predict(np.asarray(X, float))]
        return np.column_stack([1 - p, p])


def kume_tahmin_siniflandirici(k=2, sadelestirme=None, n_init=20,
                               ozellikler="surekli"):
    """Fit edilmemis Pipeline: on isleme (+PCA) + KumeEtiketSiniflandirici.

    capraz_dogrula ile kullanilir; doldurma, olcekleme, PCA, kumeleme ve
    kume -> etiket esleme yalnizca egitim bolumunde ogrenilir. k=None ise K
    egitim bolumunde silhouette ile secilir.
    """
    adimlar = _on_adimlar(sadelestirme, ozellikler)
    adimlar.append(("kume", KumeEtiketSiniflandirici(
        k=k, n_init=n_init, random_state=TOHUM)))
    return Pipeline(adimlar)


def en_iyi_kmeans_modeli():
    """SECILEN_PARAMETRELER ile fit edilmemis K-Means Pipeline'i dondurur."""
    return kmeans_hatti(**SECILEN_PARAMETRELER)


def ic_olcut_tablosu(Z, k_araligi=range(2, 11), n_init=20):
    """K basina ic olcutler (etiket kullanmaz). Z: donusturulmus matris.

    Sutunlar: k, inertia (dirsek), silhouette (yuksek iyi), davies_bouldin
    (dusuk iyi), calinski_harabasz (yuksek iyi).
    """
    satirlar = []
    for k in k_araligi:
        km = _kmeans(k, n_init, TOHUM).fit(Z)
        satirlar.append({
            "k": k, "inertia": km.inertia_,
            "silhouette": silhouette_score(Z, km.labels_),
            "davies_bouldin": davies_bouldin_score(Z, km.labels_),
            "calinski_harabasz": calinski_harabasz_score(Z, km.labels_)})
    return pd.DataFrame(satirlar)


def dis_olcutler(y, kume):
    """Kume atamasinin gercek etiketle ortusmesi (DIS dogrulama).

    Doner: ari, nmi, homojenlik, tamlik, saflik. Saflik: her kumenin
    cogunluk etiketine uyan nokta orani.
    """
    y = np.asarray(y).astype(int)
    kume = np.asarray(kume)
    dogru = sum(np.bincount(y[kume == j], minlength=2).max()
                for j in np.unique(kume))
    return {"ari": adjusted_rand_score(y, kume),
            "nmi": normalized_mutual_info_score(y, kume),
            "homojenlik": homogeneity_score(y, kume),
            "tamlik": completeness_score(y, kume),
            "saflik": dogru / len(y)}


def tohum_kararliligi(model, X, tohumlar):
    """Farkli tohumlarla yeniden kumeleme: inertia ve ikili ARI.

    model: kmeans_hatti(...) (fit edilmemis). Her tohumda tek baslangicli
    (n_init=1) KMeans kullanilir ki tohum etkisi gorulsun. Doner:
    (inertia_dizisi, ikili_ari_dizisi, atamalar).
    """
    atamalar, inertia = [], []
    for t in tohumlar:
        m = clone(model).set_params(kmeans__random_state=t, kmeans__n_init=1)
        m.fit(X)
        atamalar.append(m.predict(X))
        inertia.append(m.named_steps["kmeans"].inertia_)
    ikili = [adjusted_rand_score(atamalar[i], atamalar[j])
             for i in range(len(atamalar)) for j in range(i + 1, len(atamalar))]
    return np.array(inertia), np.array(ikili), atamalar


def bootstrap_kararliligi(model, X, referans, n_tekrar=100, tohum=TOHUM):
    """Bootstrap kararliligi: yeniden orneklemeyle kurulan kumelemenin tum
    noktalara atamasi ile referans atama arasindaki ARI dizisi.

    referans: tum veride kurulan modelin atamalari. Etiket kullanilmaz.
    """
    rng = np.random.RandomState(tohum)
    ari = []
    for _ in range(n_tekrar):
        idx = resample(np.arange(len(X)), random_state=rng)
        m = clone(model).fit(X.iloc[idx])
        ari.append(adjusted_rand_score(referans, m.predict(X)))
    return np.array(ari)
