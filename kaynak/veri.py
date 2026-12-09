"""Cleveland kalp hastaligi verisini yukler.

Kullanim:
    from kaynak.veri import yukle_veri, yukle_ham
    X, y = yukle_veri()      # X: 303x13 ozellik (NaN'lar korunur), y: 0/1

Sutun gruplari ve kararlar:
    SAYISAL   : age, trestbps, chol, thalach, oldpeak (surekli)
    ORDINAL   : ca (0-3, sirali; sayisal gibi ele alinir, eksik 4)
    KATEGORIK : sex, cp, fbs, restecg, exang, slope, thal (thal'de eksik 2)
    HEDEF     : num -> hedef; 0 -> 0 (Hastalik yok), 1-4 -> 1 (Hastalik var).
                Pozitif sinif 1 = "Hastalik var".

Bu modulde hicbir donusum (doldurma, olcekleme, kodlama) yapilmaz; eksik
degerler NaN olarak kalir. Donusumler yalnizca egitim katmaninda ogrenilmek
uzere kaynak/onisleme.py icindeki hat ile Pipeline icinde yapilir.

Egitim amaclidir, doktor yerine gecmez.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent.parent
VERI_DOSYASI = KOK / "veri" / "ham" / "processed.cleveland.data"

SUTUNLAR = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

SAYISAL = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINAL = ["ca"]
KATEGORIK = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
OZELLIKLER = SAYISAL + ORDINAL + KATEGORIK
HEDEF_ADI = "hedef"


def yukle_ham():
    """Ham tabloyu dondurur: '?' -> NaN, tum sutunlar float, adlar SUTUNLAR.

    Orijinal 5 sinifli `num` sutunu korunur (0-4).
    """
    df = pd.read_csv(VERI_DOSYASI, header=None, names=SUTUNLAR,
                     na_values="?", dtype=np.float64)
    df["num"] = df["num"].astype(int)
    return df


def yukle_veri():
    """(X, y) dondurur.

    X: yalnizca 13 ozellik (OZELLIKLER sirasinda), ham degerler, eksikler NaN.
    y: ikili hedef (int 0/1, ad "hedef"); 1 = Hastalik var (pozitif sinif).
    Hicbir doldurma/olcekleme/kodlama yapilmaz.
    """
    df = yukle_ham()
    X = df[OZELLIKLER].copy()
    y = (df["num"] > 0).astype(int).rename(HEDEF_ADI)
    return X, y
