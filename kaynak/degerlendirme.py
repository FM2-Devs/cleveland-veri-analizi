"""Tum modeller icin ortak degerlendirme altyapisi.

Kullanim:
    from sklearn.pipeline import Pipeline
    from sklearn.neighbors import KNeighborsClassifier
    from kaynak.veri import yukle_veri
    from kaynak.onisleme import onisleme_hatti
    from kaynak.degerlendirme import capraz_dogrula
    X, y = yukle_veri()
    model = Pipeline([("on", onisleme_hatti()), ("knn", KNeighborsClassifier())])
    tablo, ozet = capraz_dogrula(model, X, y)

Ilkeler:
    - Tum modeller ayni katmanlari kullanir: RepeatedStratifiedKFold(5 kat x
      10 tekrar, tohum 42). Ayni tohum -> ayni bolmeler.
    - Her katmanda model clone edilir ve yalnizca egitim bolumunde fit edilir;
      on isleme Pipeline icinde oldugundan sizinti olmaz.
    - Pozitif sinif 1 = "Hastalik var". duyarlilik = TP/(TP+FN),
      ozgulluk = TN/(TN+FP). Karisiklik matrisi [[TN, FP], [FN, TP]].
    - Ozetteki std, katmanlar arasi ornek std'sidir (ddof=1).
    - Uyari: tekrarli katmanlarda egitim kumeleri ortusur, siradan eslestirilmis
      t-testi bagimsizlik varsayimini bozar ve sahte anlamlilik uretir.
      Karsilastirma icin Nadeau-Bengio duzeltmeli test kullanilir.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)

TOHUM = 42
CV_KAT = 5
CV_TEKRAR = 10
IC_KAT = 5

METRIK_ADLARI = ["dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1",
                 "dengeli_dogruluk", "roc_auc"]

_SKORLAMA_ESLEME = {"dengeli_dogruluk": "balanced_accuracy",
                    "dogruluk": "accuracy", "f1": "f1",
                    "duyarlilik": "recall", "kesinlik": "precision",
                    "roc_auc": "roc_auc"}


def capraz_dogrulama_katmanlari(tohum=TOHUM, tekrar=CV_TEKRAR, kat=CV_KAT):
    """RepeatedStratifiedKFold(kat, tekrar, tohum) dondurur (varsayilan 5x10, 42)."""
    return RepeatedStratifiedKFold(n_splits=kat, n_repeats=tekrar,
                                   random_state=tohum)


def _bolge(a, b):
    """a / b; payda sifirsa 0.0 (tanimsiz oranlar icin guvenli bolme)."""
    return a / b if b > 0 else 0.0


def metrikler(y_gercek, y_tahmin, y_skor=None):
    """Ikili siniflandirma metriklerini sozluk olarak dondurur (pozitif = 1).

    Anahtarlar: dogruluk, duyarlilik (recall), ozgulluk (specificity),
    kesinlik (precision), f1, dengeli_dogruluk, karisiklik ([[TN, FP],
    [FN, TP]] 2x2 dizi) ve y_skor verilmisse roc_auc (tek sinif varsa NaN).
    Payda sifir olan oranlar 0 alinir.
    """
    yg = np.asarray(y_gercek).astype(int)
    yt = np.asarray(y_tahmin).astype(int)
    tn = int(np.sum((yg == 0) & (yt == 0)))
    fp = int(np.sum((yg == 0) & (yt == 1)))
    fn = int(np.sum((yg == 1) & (yt == 0)))
    tp = int(np.sum((yg == 1) & (yt == 1)))
    duyarlilik = _bolge(tp, tp + fn)
    ozgulluk = _bolge(tn, tn + fp)
    kesinlik = _bolge(tp, tp + fp)
    f1 = _bolge(2 * kesinlik * duyarlilik, kesinlik + duyarlilik)
    sonuc = {"dogruluk": (tp + tn) / len(yg),
             "duyarlilik": duyarlilik,
             "ozgulluk": ozgulluk,
             "kesinlik": kesinlik,
             "f1": f1,
             "dengeli_dogruluk": (duyarlilik + ozgulluk) / 2}
    if y_skor is not None:
        sonuc["roc_auc"] = (roc_auc_score(yg, np.asarray(y_skor))
                            if len(np.unique(yg)) == 2 else float("nan"))
    sonuc["karisiklik"] = np.array([[tn, fp], [fn, tp]])
    return sonuc


def _skor_al(model, X):
    """Pozitif sinif icin skor: predict_proba[:, 1], yoksa decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def _satir(tekrar, kat, m):
    """Tek katman metriklerini (karisiklik matrisi acilarak) tablo satirina cevirir."""
    k = m.pop("karisiklik")
    satir = {"tekrar": tekrar, "kat": kat, **m,
             "tn": int(k[0, 0]), "fp": int(k[0, 1]),
             "fn": int(k[1, 0]), "tp": int(k[1, 1])}
    return satir


def _ozet(tablo):
    """Katman tablosundan metrik basina ortalama ve std (ddof=1) dondurur."""
    sutunlar = [s for s in METRIK_ADLARI if s in tablo.columns]
    return pd.DataFrame({"ortalama": tablo[sutunlar].mean(),
                         "std": tablo[sutunlar].std(ddof=1)})


def capraz_dogrula(model, X, y, katmanlar=None, tahminleri_sakla=False):
    """Tekrarli katmanli capraz dogrulama.

    model: sklearn Pipeline (on isleme + siniflandirici). Her katmanda clone
    edilir, yalnizca egitim bolumunde fit edilir.
    katmanlar: None ise capraz_dogrulama_katmanlari() (5x10, tohum 42).
    Verilirse yalnizca `Repeated*` boluculer (RepeatedStratifiedKFold gibi,
    `cvargs["n_splits"]` olan) desteklenir; duz StratifiedKFold AttributeError verir.
    Doner: (tablo, ozet). tablo: katman basina bir satir (tekrar, kat,
    metrikler, tn/fp/fn/tp). ozet: metrik basina ortalama ve std.
    tahminleri_sakla=True ise ucuncu eleman da doner: katman basina sozluk
    listesi (tekrar, kat, test_indeks, y_gercek, y_tahmin, y_skor).
    """
    if katmanlar is None:
        katmanlar = capraz_dogrulama_katmanlari()
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    satirlar, saklanan = [], []
    for i, (egitim, test) in enumerate(katmanlar.split(X, y)):
        m = clone(model).fit(X.iloc[egitim], y[egitim])
        yt = m.predict(X.iloc[test])
        skor = _skor_al(m, X.iloc[test])
        tekrar, kat = divmod(i, katmanlar.cvargs["n_splits"])
        satirlar.append(_satir(tekrar, kat, metrikler(y[test], yt, skor)))
        if tahminleri_sakla:
            saklanan.append({"tekrar": tekrar, "kat": kat,
                             "test_indeks": test, "y_gercek": y[test],
                             "y_tahmin": yt, "y_skor": skor})
    tablo = pd.DataFrame(satirlar)
    if tahminleri_sakla:
        return tablo, _ozet(tablo), saklanan
    return tablo, _ozet(tablo)


def ic_ice_capraz_dogrula(model, parametre_izgarasi, X, y, katmanlar=None,
                          skorlama="dengeli_dogruluk", tohum=TOHUM,
                          ic_kat=IC_KAT, n_is=1):
    """Ic ice capraz dogrulama (dis: degerlendirme, ic: GridSearchCV).

    Dis dongu `katmanlar` (varsayilan 5x10; verilirse yalnizca `Repeated*`
    boluculer, duz StratifiedKFold desteklenmez); her dis egitim bolumunde
    GridSearchCV (StratifiedKFold(ic_kat, shuffle, tohum), refit) ile
    hiperparametre secilir, secilen model dis test bolumunde olculur. Dis test
    bolumu secimde hic kullanilmaz.
    parametre_izgarasi: Pipeline adim adli anahtarlar (ornek "knn__n_neighbors").
    skorlama: "dengeli_dogruluk" (varsayilan) ya da sklearn skorlama adi.
    Doner: (tablo, ozet, secilen); secilen her dis katman icin
    {"tekrar", "kat", "parametreler", "ic_skor"} sozlugu listesidir.
    """
    if katmanlar is None:
        katmanlar = capraz_dogrulama_katmanlari()
    skorlama_sk = _SKORLAMA_ESLEME.get(skorlama, skorlama)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    satirlar, secilen = [], []
    for i, (egitim, test) in enumerate(katmanlar.split(X, y)):
        ic = StratifiedKFold(n_splits=ic_kat, shuffle=True, random_state=tohum)
        arama = GridSearchCV(clone(model), parametre_izgarasi,
                             scoring=skorlama_sk, cv=ic, refit=True,
                             n_jobs=n_is)
        arama.fit(X.iloc[egitim], y[egitim])
        yt = arama.predict(X.iloc[test])
        skor = _skor_al(arama.best_estimator_, X.iloc[test])
        tekrar, kat = divmod(i, katmanlar.cvargs["n_splits"])
        satirlar.append(_satir(tekrar, kat, metrikler(y[test], yt, skor)))
        secilen.append({"tekrar": tekrar, "kat": kat,
                        "parametreler": dict(arama.best_params_),
                        "ic_skor": float(arama.best_score_)})
    tablo = pd.DataFrame(satirlar)
    return tablo, _ozet(tablo), secilen


def eslestirilmis_t_testi(metrik_a, metrik_b, n_egitim, n_test):
    """Nadeau-Bengio duzeltmeli tekrarli ornekleme t-testi (cift yonlu).

    d_i = a_i - b_i; t = ort(d) / sqrt((1/k + n_test/n_egitim) * var(d, ddof=1));
    k = katman sayisi, serbestlik derecesi k-1. Dizi ayni katmanlar icin
    sirali ve esit uzunlukta olmalidir. Doner: (t, p). Farklarin varyansi
    sifirsa: ort(d)=0 ise (0, 1), degilse (+-inf, 0).
    """
    d = np.asarray(metrik_a, float) - np.asarray(metrik_b, float)
    k = len(d)
    if k < 2:
        raise ValueError("en az iki katman gerekli")
    ort, var = d.mean(), d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if ort == 0 else (float(np.sign(ort) * np.inf), 0.0)
    t = ort / np.sqrt((1.0 / k + n_test / n_egitim) * var)
    p = 2 * stats.t.sf(abs(t), k - 1)
    return float(t), float(p)
