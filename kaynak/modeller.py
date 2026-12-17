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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from kaynak.degerlendirme import TOHUM
from kaynak.kmeans import (SECILEN_PARAMETRELER as KMEANS_SECILEN,
                           kume_tahmin_siniflandirici)
from kaynak.knn import en_iyi_knn_modeli, knn_hatti
from kaynak.veri import onisleme_hatti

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
                         max_iter=5000, tol=1e-4, class_weight=None,
                         random_state=TOHUM))])


def svm_hatti(c=1.0, kernel="rbf", gamma="scale", kodlama="onehot"):
    """SVM (fit edilmemis Pipeline); skor `decision_function` (olasilik yok)."""
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", SVC(C=c, kernel=kernel, gamma=gamma, tol=1e-3,
                                   class_weight=None, random_state=TOHUM))])


def rf_hatti(max_depth=None, min_samples_leaf=1, max_features="sqrt",
             kodlama="onehot", n_estimators=RF_AGAC_SAYISI):
    """Random Forest (fit edilmemis Pipeline); sabit agac sayisi, tohum sabit."""
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", RandomForestClassifier(
                         n_estimators=n_estimators, criterion="gini",
                         bootstrap=True, class_weight=None, max_depth=max_depth,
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
        return en_iyi_knn_modeli()
    if ad == "kmeans":
        return kume_tahmin_siniflandirici(
            k=KMEANS_SECILEN["k"], n_init=KMEANS_SECILEN["n_init"],
            ozellikler=KMEANS_SECILEN["ozellikler"])
    if ad not in _HATLAR:
        raise ValueError("ad taban, lr, svm, rf, knn veya kmeans olmali")
    return _HATLAR[ad](**SECILEN_PARAMETRELER[ad])


def model_kur(ad, parametreler):
    """Ic ice CV gunlugunden okunan parametrelerle fit edilmemis Pipeline kurar.

    ad: "lr", "svm", "rf" ya da "knn". parametreler: gunluk satirindan
    {parametre: deger}; bos hucre (None) atlanir (sinirsiz max_depth haric).
    """
    p = {k: v for k, v in parametreler.items() if v is not None
         or k == "max_depth"}
    if ad == "lr":
        return lr_hatti(alpha=float(p["alpha"]), l1_ratio=float(p["l1_ratio"]),
                        kodlama=p["kodlama"])
    if ad == "svm":
        arg = {"c": float(p["C"]), "kernel": p["kernel"], "kodlama": p["kodlama"]}
        if p.get("gamma") is not None:
            arg["gamma"] = float(p["gamma"])
        return svm_hatti(**arg)
    if ad == "rf":
        mf = p["max_features"]
        mf = mf if mf == "sqrt" else float(mf)
        md = p.get("max_depth")
        return rf_hatti(max_depth=None if md is None else int(md),
                        min_samples_leaf=int(p["min_samples_leaf"]),
                        max_features=mf, kodlama=p["kodlama"])
    if ad == "knn":
        return knn_hatti(k=int(p["k"]), agirlik=p["agirlik"],
                         metrik=p["metrik"], kodlama=p["kodlama"])
    raise ValueError("ad lr, svm, rf veya knn olmali")
