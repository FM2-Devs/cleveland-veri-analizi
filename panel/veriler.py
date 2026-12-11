"""Veri, model ve hesaplar (onbellekli). Hasta girdileri diske yazilmaz."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

import bilesenler as b
from kaynak.degerlendirme import TOHUM
from kaynak.modeller import en_iyi_model
from kaynak.veri import KATEGORIK, OZELLIKLER, SAYISAL, yukle_veri

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "sonuclar"

# (Turkce ad, aciklama, tur)
BILGI = {
    "age": ("Yaş", "Hastanın yaşı (yıl)", "Sayısal"),
    "sex": ("Cinsiyet", "0 kadın, 1 erkek", "Kategorik"),
    "cp": ("Göğüs ağrısı türü", "1 tipik angina, 2 atipik angina, 3 anjinal olmayan ağrı, 4 belirtisiz", "Kategorik"),
    "trestbps": ("Dinlenme kan basıncı", "Hastaneye kabulde, mm Hg", "Sayısal"),
    "chol": ("Serum kolesterol", "mg/dl", "Sayısal"),
    "fbs": ("Açlık kan şekeri", "120 mg/dl üzeri ise 1, değilse 0", "Kategorik"),
    "restecg": ("Dinlenme EKG sonucu", "0 normal, 1 ST-T dalga anomalisi, 2 sol karıncık büyümesi", "Kategorik"),
    "thalach": ("En yüksek kalp hızı", "Egzersiz testinde ulaşılan, atım/dk", "Sayısal"),
    "exang": ("Egzersizle göğüs ağrısı", "1 var, 0 yok", "Kategorik"),
    "oldpeak": ("Egzersizle ST çökmesi", "Dinlenmeye göre ST segmenti düşüşü", "Sayısal"),
    "slope": ("ST segmenti eğimi", "1 yukarı, 2 düz, 3 aşağı eğimli", "Kategorik"),
    "ca": ("Boyanan ana damar sayısı", "Floroskopide görülen, 0 ile 3 arası", "Sıralı"),
    "thal": ("Talyum testi", "3 normal, 6 sabit kusur, 7 geri dönüşlü kusur", "Kategorik"),
}

DEGER_ETIKET = {
    "sex": {0: "Kadın", 1: "Erkek"},
    "cp": {1: "Tipik angina", 2: "Atipik angina", 3: "Anjinal olmayan ağrı", 4: "Belirtisiz"},
    "fbs": {0: "Hayır", 1: "Evet (120 mg/dl üzeri)"},
    "restecg": {0: "Normal", 1: "ST-T dalga anomalisi", 2: "Sol karıncık büyümesi"},
    "exang": {0: "Yok", 1: "Var"},
    "slope": {1: "Yukarı eğimli", 2: "Düz", 3: "Aşağı eğimli"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Sabit kusur", 7: "Geri dönüşlü kusur"},
}


@st.cache_data
def veri():
    X, y = yukle_veri()
    return X, y


@st.cache_data
def istatistikler():
    X, _ = veri()
    return {
        "medyan": X[SAYISAL].median().to_dict(),
        "mod": {c: float(X[c].mode()[0]) for c in KATEGORIK + ["ca"]},
        "min": X.min().to_dict(), "maks": X.max().to_dict(),
    }


@st.cache_resource
def model_getir(ad):
    """Tum veride bir kez fit edilmis model. Yalnizca tahmin gosterimi icindir,
    basari kestirimi degildir."""
    X, y = veri()
    return en_iyi_model(ad).fit(X, y)


@st.cache_resource
def knn_harita():
    """K-NN on islemesinin ciktisinda 2 boyutlu PCA (yalnizca gorsel)."""
    X, y = veri()
    knn = model_getir("knn")
    Z = knn[:-1].transform(X)
    pca = PCA(n_components=2, random_state=TOHUM).fit(Z)
    return {"Z": Z, "pca": pca, "P": pca.transform(Z),
            "varyans": pca.explained_variance_ratio_.tolist()}


def csv(yol):
    return pd.read_csv(SONUC / yol)


@st.cache_resource
def _lr_ortalama():
    """Egitim verisinin on islenmis (donusmus) ortalamasi (yalnizca aciklama icin)."""
    X, _ = veri()
    lr = model_getir("lr")
    return lr[:-1].transform(X).mean(axis=0)


def _orijinal_ad(ad):
    for c in OZELLIKLER:
        if ad == c or ad.startswith(c + "_"):
            return c
    return ad


def lr_etkileri(Xq):
    """Lojistik regresyon: ortalama hastaya gore ozellik basina etki.

    etki = katsayi * (hastanin donusmus degeri - egitim ortalamasi); one-hot
    sutunlari orijinal ozellik adina gore toplanir. Dogruluk:
    sum(etki) + taban = karar degeri (log-oran).
    """
    from kaynak.onisleme import ozellik_adlari
    lr = model_getir("lr")
    m = lr.named_steps["model"]
    zq = lr[:-1].transform(Xq)[0]
    zm = _lr_ortalama()
    katki = m.coef_[0] * (zq - zm)
    etki = {}
    for ad, k in zip(ozellik_adlari(lr), katki):
        c = _orijinal_ad(ad)
        etki[c] = etki.get(c, 0.0) + float(k)
    taban = float(m.coef_[0] @ zm + m.intercept_[0])
    return etki, taban, float(lr.decision_function(Xq)[0])


def rf_oylari(Xq):
    """Random Forest: (hasta diyen agac sayisi, toplam agac sayisi, rf.predict sinifi)."""
    rf = model_getir("rf")
    z = rf[:-1].transform(Xq)
    agaclar = rf.named_steps["model"].estimators_
    oy = sum(int(a.predict(z)[0] == 1) for a in agaclar)
    return oy, len(agaclar), int(rf.predict(Xq)[0])


@st.cache_data
def rf_onemleri():
    """Genel ozellik onemi (tum model icin), orijinal ozellik adina toplanmis."""
    from kaynak.onisleme import ozellik_adlari
    rf = model_getir("rf")
    onem = {}
    for ad, k in zip(ozellik_adlari(rf), rf.named_steps["model"].feature_importances_):
        c = _orijinal_ad(ad)
        onem[c] = onem.get(c, 0.0) + float(k)
    return dict(sorted(onem.items(), key=lambda t: -t[1]))


@st.cache_data
def svm_olcegi():
    """Egitim hastalarinda karar mesafesinin en buyuk mutlak degeri (yalnizca olcek icin)."""
    X, _ = veri()
    return float(np.abs(model_getir("svm").decision_function(X)).max())


def guvenilirlik(model_adi):
    """Secilen modelin ic ice CV basarisi (yalnizca karsilastirma tablosundan).

    Aralik metni ortalama +- 1 standart sapmadir: '%83,8 (genelde %79 ile %88 arasi)'.
    Egitim verisi uzerinde hesaplanan hicbir skor kullanilmaz.
    """
    d = csv("karsilastirma/karsilastirma_tablo.csv").set_index("model").loc[model_adi]
    ort, std = float(d["dogruluk_ort"]), float(d["dogruluk_std"])
    return {"ort": ort, "std": std, "n_katman": int(d["n_katman"]), "tekrar": int(d["tekrar"]),
            "sayi": b.yuzde(ort), "aralik_ek": b.aralik_ek(ort, std), "aralik": b.aralik(ort, std)}
