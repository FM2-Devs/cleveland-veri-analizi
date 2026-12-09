"""Veri sizintisi olmadan on isleme hatlari.

Kullanim:
    from sklearn.pipeline import Pipeline
    from sklearn.neighbors import KNeighborsClassifier
    from kaynak.onisleme import onisleme_hatti
    model = Pipeline([("on", onisleme_hatti("onehot")),
                      ("knn", KNeighborsClassifier())])
    # model.fit(X_egitim, y_egitim) -> tum ogrenme yalnizca egitim katmaninda

Kararlar:
    Eksik deger:
      - SAYISAL (age, trestbps, chol, thalach, oldpeak): medyan.
      - ORDINAL (ca): en sik deger (sirali tamsayi; medyan kesirli deger
        uretebilir).
      - KATEGORIK: en sik deger.
    Olcekleme: SAYISAL ve ca icin StandardScaler (ortalama 0, std 1).
    Kodlama (yalnizca KATEGORIK):
      - "onehot": OneHotEncoder(handle_unknown="ignore"), drop yok (mesafe
        tabanli yontemlerde tum duzeyler esit agirlikta kalir). Cikti 25 sutun.
      - "ordinal": OrdinalEncoder (bilinmeyen -> -1); sutun basina bir sayi,
        yapay bir sira dayatir. Cikti 13 sutun.
    Hatlar yalnizca Pipeline icinde, egitim katmaninda fit edilmek uzere
    uretilir; dis fit eden/tum veriye uygulayan yardimci bilerek yoktur.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from kaynak.veri import KATEGORIK, ORDINAL, SAYISAL


def onisleme_hatti(kodlama="onehot"):
    """Yeni (fit edilmemis) ColumnTransformer dondurur.

    kodlama: "onehot" veya "ordinal" (kategorik sutunlar icin).
    Sutun sirasi: SAYISAL, ORDINAL (ca), KATEGORIK.
    """
    if kodlama == "onehot":
        kodlayici = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif kodlama == "ordinal":
        kodlayici = OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)
    else:
        raise ValueError("kodlama 'onehot' veya 'ordinal' olmali")
    sayisal = Pipeline([("doldur", SimpleImputer(strategy="median")),
                        ("olcek", StandardScaler())])
    ordinal = Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                        ("olcek", StandardScaler())])
    kategorik = Pipeline([("doldur", SimpleImputer(strategy="most_frequent")),
                          ("kodla", kodlayici)])
    return ColumnTransformer(
        [("sayisal", sayisal, SAYISAL),
         ("ordinal", ordinal, ORDINAL),
         ("kategorik", kategorik, KATEGORIK)],
        verbose_feature_names_out=False)


def kmeans_icin_hat():
    """Yalnizca surekli sayisal sutunlar icin medyan doldurma + olcekleme.

    Diger sutunlar atilir (remainder="drop"). Pipeline icinde kullanilir.
    """
    sayisal = Pipeline([("doldur", SimpleImputer(strategy="median")),
                        ("olcek", StandardScaler())])
    return ColumnTransformer([("sayisal", sayisal, SAYISAL)],
                             remainder="drop", verbose_feature_names_out=False)


def ozellik_adlari(hat):
    """Fit edilmis hattin (ColumnTransformer ya da icinde bulunduran Pipeline)
    donusturulmus sutun adlarini liste olarak dondurur.

    Pipeline verilirse ilk adim (on isleme) kullanilir.
    """
    if isinstance(hat, Pipeline):
        hat = hat.steps[0][1]
    return [str(a) for a in np.asarray(hat.get_feature_names_out())]
