"""Karsilastirma modelleri: lojistik regresyon, SVM, Random Forest, cogunluk tabani.

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.modeller import lr_hatti, svm_hatti, rf_hatti, taban_hatti
    from kaynak.modeller import en_iyi_model, IZGARALAR
    X, y = yukle_veri()
    tablo, ozet = capraz_dogrula(lr_hatti(alpha=0.3), X, y)
    model = en_iyi_model("rf").fit(X, y)    # fit edilmemis Pipeline doner
    # "knn" ve "kmeans" adlari kaynak.knn / kaynak.kmeans modellerini dondurur.

Ilkeler:
    - Tum hatlar Pipeline([("on", onisleme_hatti(kodlama)), ("model", ...)]);
      doldurma, olcekleme ve kodlama yalnizca egitim bolumunde ogrenilir.
    - Ayni on isleme hepsinde kullanilir (RF olcekleme gerektirmez; StandardScaler
      agaclarin bolmelerini degistirmez, tutarlilik icin korunur).
    - Pozitif sinif 1 = "Hastalik var".
    - Skor: LR ve RF `predict_proba`; SVM olasilik uretmez
      (`probability` kullanilmaz; scikit-learn 1.9'dan beri kullanimdan
      kalkmistir) ve `decision_function` kullanilir; AUC icin siralama yeterlidir. Cogunluk tabani sabit
      olasilik verir, bu yuzden AUC tam 0,5 olur.
    - Izgaralar anahtar olarak Pipeline adim adlarini kullanir ("model__...",
      "on"); tum modellerde ayni kodlama secenegi (one-hot / ordinal) vardir.
    - Egitim amaclidir, doktor yerine gecmez.

SECILEN_PARAMETRELER: her model icin, tum veride tekrarli 5x10 CV (dengeli
dogruluk) ile ayni izgaradan secilen nihai yapilandirma (kaynak.knn ile ayni
yontem; kasitlidir). Bu secim yalnizca
dagitim (panel) icindir; basari kestirimi degildir ve iyimserdir. Tarafsiz
basari ic ice CV sonucundan okunur (sonuclar/karsilastirma/ozet.md).
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from kaynak.degerlendirme import TOHUM
from kaynak.onisleme import onisleme_hatti

KODLAMALAR = ["onehot", "ordinal"]
RF_AGAC_SAYISI = 300

# Nihai yapilandirmalar (tum veride tekrarli 5x10 CV, dengeli dogruluk; iyimser).
SECILEN_PARAMETRELER = {
    "lr": {"alpha": 10, "l1_ratio": 0.0, "kodlama": "onehot"},
    "svm": {"c": 1, "kernel": "rbf", "gamma": 0.01, "kodlama": "onehot"},
    "rf": {"max_depth": 3, "min_samples_leaf": 5, "max_features": "sqrt",
           "kodlama": "onehot"},
    "taban": {"kodlama": "onehot"},
}


def taban_hatti(kodlama="onehot"):
    """Cogunluk sinifi tabani: DummyClassifier(most_frequent) + on isleme.

    Her ornege egitimin cogunluk sinifini verir; olasilik sabittir (AUC = 0,5).
    """
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", DummyClassifier(strategy="most_frequent"))])


def lr_hatti(alpha=1.0, l1_ratio=0.0, kodlama="onehot"):
    """Lojistik regresyon (fit edilmemis Pipeline).

    alpha: duzenlilestirme siddeti (scikit-learn 1.10 ile C = 1/alpha).
    l1_ratio: 0 -> L2, 1 -> L1 (seyrek katsayilar). Cozucu: saga.
    """
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", LogisticRegression(
                         alpha=alpha, l1_ratio=l1_ratio, solver="saga",
                         max_iter=5000, random_state=TOHUM))])


def svm_hatti(c=1.0, kernel="rbf", gamma="scale", kodlama="onehot"):
    """SVM (fit edilmemis Pipeline); skor `decision_function` (olasilik yok)."""
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", SVC(C=c, kernel=kernel, gamma=gamma,
                                   random_state=TOHUM))])


def rf_hatti(max_depth=None, min_samples_leaf=1, max_features="sqrt",
             kodlama="onehot", n_estimators=RF_AGAC_SAYISI):
    """Random Forest (fit edilmemis Pipeline); sabit agac sayisi, tohum sabit."""
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", RandomForestClassifier(
                         n_estimators=n_estimators, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=TOHUM,
                         n_jobs=1))])


_HATLAR = {"taban": taban_hatti, "lr": lr_hatti, "svm": svm_hatti,
           "rf": rf_hatti}


def _on_izgarasi():
    return [onisleme_hatti(k) for k in KODLAMALAR]


# Izgaralar: ayar emegi benzer buyuklukte (LR 36, SVM 60, RF 64 yapilandirma;
# K-NN izgarasi 160). Hepsinde kodlama secenegi vardir. Her biri 5 katli ic CV'de
# taranir. Anahtar adlari Pipeline adimlariyla uyumludur.
IZGARALAR = {
    "taban": {"on": _on_izgarasi()},
    "lr": {"model__alpha": [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
           "model__l1_ratio": [0.0, 1.0],
           "on": _on_izgarasi()},
    "svm": [{"model__kernel": ["rbf"],
             "model__C": [0.1, 0.3, 1, 3, 10, 30],
             "model__gamma": [0.003, 0.01, 0.03, 0.1],
             "on": _on_izgarasi()},
            {"model__kernel": ["linear"],
             "model__C": [0.1, 0.3, 1, 3, 10, 30],
             "on": _on_izgarasi()}],
    "rf": {"model__max_depth": [2, 3, 5, None],
           "model__min_samples_leaf": [1, 3, 5, 8],
           "model__max_features": ["sqrt", 0.5],
           "on": _on_izgarasi()},
}


def izgara_boyutu(ad):
    """Izgaradaki yapilandirma sayisi."""
    izgara = IZGARALAR[ad]
    parcalar = izgara if isinstance(izgara, list) else [izgara]
    toplam = 0
    for p in parcalar:
        n = 1
        for deger in p.values():
            n *= len(deger)
        toplam += n
    return toplam


def en_iyi_model(ad):
    """SECILEN_PARAMETRELER ile fit edilmemis Pipeline dondurur.

    ad: "taban", "lr", "svm", "rf", "knn" ya da "kmeans". "knn" ->
    kaynak.knn.en_iyi_knn_modeli(); "kmeans" -> kume -> etiket siniflandirici
    (kaynak.kmeans.kume_tahmin_siniflandirici, K secilen K-Means K'si).
    """
    if ad == "knn":
        from kaynak.knn import en_iyi_knn_modeli
        return en_iyi_knn_modeli()
    if ad == "kmeans":
        from kaynak.kmeans import (SECILEN_PARAMETRELER as KM,
                                   kume_tahmin_siniflandirici)
        return kume_tahmin_siniflandirici(k=KM["k"], n_init=KM["n_init"],
                                          ozellikler=KM["ozellikler"])
    if ad not in _HATLAR:
        raise ValueError("ad taban, lr, svm, rf, knn veya kmeans olmali")
    return _HATLAR[ad](**SECILEN_PARAMETRELER[ad])


def dis_katman_eslesmesi_dogrula(tablolar, katman_sayisi=50):
    """Tablolarin ayni dis katmanlara ait oldugunu dogrular (assert benzeri).

    tablolar: {ad: DataFrame}. Her tabloda `tekrar, kat` sutunlari tum
    tablolarda birebir ayni sirada olmali; test boyutu (tn+fp+fn+tp) ve gercek
    pozitif sayisi (fn+tp) her katmanda ayni olmali (ayni katmanlama). Uyumsuzlukta
    ValueError verir. Doner: ortalama test boyutu (Nadeau-Bengio icin; egitim
    boyutu = toplam kayit - test boyutu).
    """
    adlar = list(tablolar)
    ilk = tablolar[adlar[0]]
    for ad in adlar:
        t = tablolar[ad]
        if len(t) != katman_sayisi:
            raise ValueError(f"{ad}: {len(t)} satir, {katman_sayisi} bekleniyordu")
        if not (np.array_equal(t["tekrar"].values, ilk["tekrar"].values)
                and np.array_equal(t["kat"].values, ilk["kat"].values)):
            raise ValueError(f"{ad}: tekrar/kat sutunlari {adlar[0]} ile eslesmiyor")
        n_test = (t[["tn", "fp", "fn", "tp"]].sum(axis=1)).values
        n_ref = (ilk[["tn", "fp", "fn", "tp"]].sum(axis=1)).values
        if not np.array_equal(n_test, n_ref):
            raise ValueError(f"{ad}: test boyutlari {adlar[0]} ile eslesmiyor")
        poz = (t["fn"] + t["tp"]).values
        poz_ref = (ilk["fn"] + ilk["tp"]).values
        if not np.array_equal(poz, poz_ref):
            raise ValueError(f"{ad}: gercek pozitif sayilari eslesmiyor")
    n_test_ort = float(np.mean((ilk[["tn", "fp", "fn", "tp"]].sum(axis=1)).values))
    return n_test_ort
