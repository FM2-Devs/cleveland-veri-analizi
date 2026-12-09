"""K-NN siniflandirma hatti (Cleveland, Hastalik var/yok).

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.knn import knn_hatti, en_iyi_knn_modeli
    X, y = yukle_veri()
    tablo, ozet = capraz_dogrula(knn_hatti(k=7, agirlik="distance"), X, y)
    model = en_iyi_knn_modeli().fit(X, y)   # fit edilmemis Pipeline doner

Ilkeler:
    - Doldurma, olcekleme, kodlama ve (varsa) ozellik secimi / PCA yalnizca
      Pipeline icinde, egitim bolumunde ogrenilir; sizinti olmaz.
    - Pozitif sinif 1 = "Hastalik var".
    - Egitim amaclidir, doktor yerine gecmez.

Pipeline adimlari: "on" (on isleme), istege bagli "sec" (SelectKBest) ya da
"pca" (PCA), "knn" (KNeighborsClassifier).

SECILEN_PARAMETRELER: K, agirlik, metrik ve kodlama izgarasinda tum veri uzerinde
tekrarli 5x10 CV (dengeli dogruluk) ile secilen nihai yapilandirma. Basari
kestirimi bundan degil, ic ice CV sonucundan (sonuclar/knn/ozet.md) okunur.
"""
from functools import partial

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import (SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from kaynak.degerlendirme import TOHUM
from kaynak.onisleme import onisleme_hatti
from kaynak.veri import KATEGORIK, ORDINAL, SAYISAL

# Nihai yapilandirma: tum veride tekrarli 5x10 CV ile dengeli dogruluga gore
# secilen (ic ice CV sonucu performans kestirimi degildir; bkz. ozet.md).
SECILEN_PARAMETRELER = {
    "k": 17,
    "agirlik": "uniform",
    "metrik": "manhattan",
    "kodlama": "onehot",
}


def _olceklemesiz_hat(kodlama):
    """Doldurma var, StandardScaler yok (olcek etkisini gostermek icin)."""
    if kodlama == "onehot":
        kodlayici = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif kodlama == "ordinal":
        kodlayici = OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)
    else:
        raise ValueError("kodlama 'onehot' veya 'ordinal' olmali")
    sayisal = SimpleImputer(strategy="median")
    ordinal = SimpleImputer(strategy="most_frequent")
    kategorik = Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                          ("kodla", kodlayici)])
    return ColumnTransformer(
        [("sayisal", sayisal, SAYISAL),
         ("ordinal", ordinal, ORDINAL),
         ("kategorik", kategorik, KATEGORIK)],
        verbose_feature_names_out=False)


def knn_hatti(k=5, agirlik="uniform", metrik="euclidean", kodlama="onehot",
              sadelestirme=None, olceklemesiz=False):
    """Fit edilmemis K-NN Pipeline'i dondurur.

    k: komsu sayisi. agirlik: "uniform" ya da "distance". metrik: ornegin
    "euclidean", "manhattan". kodlama: "onehot" ya da "ordinal".
    sadelestirme: None; ("secim", k_ozellik) ya da
    ("secim", k_ozellik, "f_classif" | "mutual_info") -> SelectKBest;
    ("pca", n_bilesen) -> PCA. Her ikisi de Pipeline icinde, yalnizca egitim
    bolumunde fit edilir.
    olceklemesiz: True ise olcekleme yapilmaz (doldurma ve kodlama vardir).
    """
    on = _olceklemesiz_hat(kodlama) if olceklemesiz else onisleme_hatti(kodlama)
    adimlar = [("on", on)]
    if sadelestirme is not None:
        tur = sadelestirme[0]
        if tur == "secim":
            skor = sadelestirme[2] if len(sadelestirme) > 2 else "f_classif"
            if skor == "f_classif":
                islev = f_classif
            elif skor == "mutual_info":
                islev = partial(mutual_info_classif, random_state=TOHUM)
            else:
                raise ValueError("skor 'f_classif' veya 'mutual_info' olmali")
            adimlar.append(("sec", SelectKBest(islev, k=sadelestirme[1])))
        elif tur == "pca":
            adimlar.append(("pca", PCA(n_components=sadelestirme[1],
                                       random_state=TOHUM)))
        else:
            raise ValueError("sadelestirme None, ('secim', k) veya "
                             "('pca', n) olmali")
    adimlar.append(("knn", KNeighborsClassifier(
        n_neighbors=k, weights=agirlik, metric=metrik)))
    return Pipeline(adimlar)


def en_iyi_knn_modeli():
    """SECILEN_PARAMETRELER ile fit edilmemis K-NN Pipeline'i dondurur."""
    return knn_hatti(**SECILEN_PARAMETRELER)
