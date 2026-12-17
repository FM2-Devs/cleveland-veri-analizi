"""Tum modeller icin ortak degerlendirme, istatistiksel test, esik/hata analizi ve sentez tablolari.

Kullanim:
    from sklearn.pipeline import Pipeline
    from sklearn.neighbors import KNeighborsClassifier
    from kaynak.veri import yukle_veri, onisleme_hatti
    from kaynak.degerlendirme import capraz_dogrula
    X, y = yukle_veri()
    model = Pipeline([("on", onisleme_hatti()), ("knn", KNeighborsClassifier())])
    tablo, ozet = capraz_dogrula(model, X, y)

Bolumler: (1) capraz dogrulama ve metrikler, (2) istatistiksel test
(Nadeau-Bengio, Holm icin dis katman eslesmesi), (3) esik ve hata analizi,
(4) sentez tablolari (sonuclar/sentez/; komut: python -m kaynak.degerlendirme).

(1) Ilkeler:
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

(3) Esik kurallari (sonuc gorulmeden once yazilidir; sonradan kural secilmez):
    K1  Hedef duyarlilik: ic (out-of-fold) duyarlilik >= 0,80 saglayan en yuksek
        esik. Hicbiri saglamazsa en dusuk esik.
    K2  Youden J: duyarlilik + ozgulluk - 1 en buyuk (esitlikte en yuksek esik).
    C1, C2, C5  Varsayimsal maliyet: FN agirligi 1, 2, 5 ve FP agirligi 1 olan
        toplam maliyeti (agirlik*FN + FP) en kucuk yapan esik (esitlikte en
        yuksek esik). Agirliklar varsayimsaldir, gercek klinik maliyet degildir.
    Adaylar: egitim skorlarinin gozlenen farkli degerleri; pozitif tahmin
    `skor >= esik`. Esikler yalnizca verilen egitim skorlarindan ve
    etiketlerinden ogrenilir.

(3) Sizintisizlik:
    - Her dis katmanda esik, dis EGITIM bolumunden uretilen ic out-of-fold
      skorlardan secilir (StratifiedKFold(IC_KAT, shuffle, TOHUM)); sonra model
      tum dis egitim bolumunde fit edilir ve secilen esik dis TEST bolumune
      uygulanir. Dis test bolumunun ozellikleri ve etiketleri esik secimine ve
      modelin fit edilmesine hic girmez.
    - Hiperparametreler, ic ice CV gunlugunden (dis katman basina) okunur
      (sonuclar/karsilastirma/secilen_parametreler_*.csv ve
      sonuclar/knn/secilen_parametreler.csv). Tum veride secilmis nihai
      yapilandirma (SECILEN_PARAMETRELER) bu modulde basari kestirimi icin
      kullanilmaz.

(4) Sentez tablolari mevcut sonuc CSV'lerinden elle sayi yazmadan uretilir;
    yeni istatistik hesaplanmaz, yalnizca bicimlendirme (4 hane, ondalik
    ayirici virgul). Cikti: sonuclar/sentez/ozet_tablo.csv (model karsilastirma
    ozeti) ve sadelestirme_ozet_tablo.csv (K-NN ve K-Means sadelestirme kontrolu).

Egitim amaclidir, doktor yerine gecmez.
"""
import csv

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)

from kaynak.veri import KOK, OZELLIKLER


# --------------------------------------------------------------------------
# (1) Capraz dogrulama ve metrikler
# --------------------------------------------------------------------------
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
                          skorlama="dengeli_dogruluk", tohum=TOHUM, n_is=1):
    """Ic ice capraz dogrulama (dis: degerlendirme, ic: GridSearchCV).

    Dis dongu `katmanlar` (varsayilan 5x10; verilirse yalnizca `Repeated*`
    boluculer, duz StratifiedKFold desteklenmez); her dis egitim bolumunde
    GridSearchCV (StratifiedKFold(IC_KAT, shuffle, tohum), refit) ile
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
        ic = StratifiedKFold(n_splits=IC_KAT, shuffle=True, random_state=tohum)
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


# --------------------------------------------------------------------------
# (2) Istatistiksel test: Nadeau-Bengio, dis katman eslesmesi
# --------------------------------------------------------------------------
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



# --------------------------------------------------------------------------
# (3) Esik ve hata analizi
# --------------------------------------------------------------------------
MODELLER = ["lr", "svm", "rf", "knn"]
HEDEF_DUYARLILIK = 0.80
MALIYET_AGIRLIKLARI = {"c1": 1.0, "c2": 2.0, "c5": 5.0}
KURALLAR = ["k1", "k2", "c1", "c2", "c5"]
VARSAYILAN_ESIK = {"lr": 0.5, "rf": 0.5, "knn": 0.5, "svm": 0.0}
_GUNLUK_YOLU = {
    "lr": ("sonuclar", "karsilastirma", "secilen_parametreler_lr.csv"),
    "svm": ("sonuclar", "karsilastirma", "secilen_parametreler_svm.csv"),
    "rf": ("sonuclar", "karsilastirma", "secilen_parametreler_rf.csv"),
    "knn": ("sonuclar", "knn", "secilen_parametreler.csv"),
}


# Esik secici
def esik_egrisi(skor, y):
    """Aday esiklerde duyarlilik ve ozgulluk.

    Doner: (esikler, duyarlilik, ozgulluk, fn, fp); esikler artan sirada,
    gozlenen farkli skor degerleridir; tahmin `skor >= esik`.
    """
    skor = np.asarray(skor, float)
    y = np.asarray(y).astype(int)
    if skor.shape != y.shape or skor.ndim != 1 or len(y) == 0:
        raise ValueError("skor ve y ayni uzunlukta, bos olmayan 1 boyutlu dizi olmali")
    if not np.all(np.isfinite(skor)):
        raise ValueError("skorlar sonlu olmali")
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        raise ValueError("esik secimi icin iki sinif da gerekli")
    esikler = np.unique(skor)
    poz = np.sort(skor[y == 1])
    neg = np.sort(skor[y == 0])
    tp = len(poz) - np.searchsorted(poz, esikler, side="left")
    fp = len(neg) - np.searchsorted(neg, esikler, side="left")
    return esikler, tp / p, 1.0 - fp / n, p - tp, fp


def esik_sec(skor, y, kural, hedef=HEDEF_DUYARLILIK):
    """Egitim skorlarindan esik secer (yalnizca verilen skor ve etiketi kullanir).

    kural: "k1" (hedef duyarlilik), "k2" (Youden J) ya da "c<agirlik>"
    (MALIYET_AGIRLIKLARI anahtarlari: "c1", "c2", "c5"). Ayrintilar modul
    docstring'indedir. Tahmin `skor >= esik` olarak yapilir.
    """
    esikler, duy, ozg, fn, fp = esik_egrisi(skor, y)
    if kural == "k1":
        uygun = np.where(duy >= hedef)[0]
        return float(esikler[uygun[-1]] if len(uygun) else esikler[0])
    if kural == "k2":
        j = duy + ozg - 1.0
        return float(esikler[np.where(j == j.max())[0][-1]])
    if kural in MALIYET_AGIRLIKLARI:
        maliyet = MALIYET_AGIRLIKLARI[kural] * fn + fp
        return float(esikler[np.where(maliyet == maliyet.min())[0][-1]])
    raise ValueError(f"bilinmeyen kural: {kural}")


# Parametre gunlugu
def _deger(s):
    s = s.strip()
    if s == "":
        return None
    for tur in (int, float):
        try:
            return tur(s)
        except ValueError:
            pass
    return s


def secilen_parametreleri_oku(ad):
    """Dis katman basina secilmis hiperparametreleri okur.

    Doner: {(tekrar, kat): {parametre: deger}}; bos hucre (ornegin sinirsiz
    max_depth, dogrusal cekirdekte gamma) None olur.
    """
    yol = KOK.joinpath(*_GUNLUK_YOLU[ad])
    g = pd.read_csv(yol, dtype=str, keep_default_na=False)
    sonuc = {}
    for _, satir in g.iterrows():
        d = {s: _deger(satir[s]) for s in g.columns
             if s not in ("tekrar", "kat", "ic_skor")}
        sonuc[(int(satir["tekrar"]), int(satir["kat"]))] = d
    return sonuc


# Katman ici ic ice esik secimi
def katman_isle(model, X, y, egitim, test, kurallar=None, komsu_bilgisi=False):
    """Tek dis katman: ic out-of-fold skordan esik sec, dis teste uygula.

    model: fit edilmemis Pipeline (katmanin secilmis hiperparametreleriyle).
    X: DataFrame (satir sirasi pozisyonel), y: dizi, egitim/test: pozisyon
    indeksleri. Esikler yalnizca y[egitim] ve X.iloc[egitim] ile ogrenilir;
    y[test] ve X.iloc[test] yalnizca sonuc olarak dondurulen tahminler ve
    gercek etiket icindir.
    komsu_bilgisi: True ise (K-NN) test hastalarinin komsulari (genel indeks,
    etiket, mesafe) da doner.
    Doner: sozluk (esikler, ic_oof_duyarlilik/ozgulluk, skor, tahmin_varsayilan,
    tahminler{kural}, y_gercek, test_indeks, ...).

    Esik karsilastirmasi: `tahmin_varsayilan` modelin kendi `predict` karari
    (K-NN'de oy esitliginde sinif 0, yani fiilen skor > 0,5); K1/K2 gibi
    secilen esiklerle tahminler `skor >= esik` ile uretilir. Skor tam esikte
    ise iki yol ayrisabilir (ornegin K1 esigi tam 0,5 olursa). Etkisi
    onemsizdir, davranis bilerek korunmustur.
    """
    kurallar = KURALLAR if kurallar is None else kurallar
    egitim = np.asarray(egitim)
    test = np.asarray(test)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    Xe, ye = X.iloc[egitim], y[egitim]
    ic = StratifiedKFold(n_splits=IC_KAT, shuffle=True, random_state=TOHUM)
    oof = np.empty(len(egitim))
    for a, b in ic.split(Xe, ye):
        m = clone(model).fit(Xe.iloc[a], ye[a])
        oof[b] = _skor_al(m, Xe.iloc[b])
    esikler = {k: esik_sec(oof, ye, k) for k in kurallar}
    son = clone(model).fit(Xe, ye)
    Xt = X.iloc[test]
    skor = _skor_al(son, Xt)
    sonuc = {"test_indeks": test, "y_gercek": y[test], "skor": skor,
             "tahmin_varsayilan": son.predict(Xt).astype(int),
             "esikler": esikler,
             "tahminler": {k: (skor >= e).astype(int) for k, e in esikler.items()},
             "oof_skor": oof, "egitim_pozitif_orani": float(ye.mean())}
    for k, e in esikler.items():
        pred = (oof >= e).astype(int)
        mt = metrikler(ye, pred)
        sonuc.setdefault("ic_oof_duyarlilik", {})[k] = mt["duyarlilik"]
        sonuc.setdefault("ic_oof_ozgulluk", {})[k] = mt["ozgulluk"]
    sonuc["ic_farkli_skor_sayisi"] = int(len(np.unique(oof)))
    if komsu_bilgisi:
        Z = son[:-1].transform(Xt)
        mesafe, idx = son[-1].kneighbors(Z)
        sonuc["komsu_indeks"] = egitim[idx]
        sonuc["komsu_etiket"] = ye[idx]
        sonuc["komsu_mesafe"] = mesafe
    return sonuc


def dis_katman_esik_tahmini(ad, X, y, kurallar=None, katmanlar=None,
                            parametreler=None, n_is=1, komsu_bilgisi=None):
    """5x10 dis katmanin her birinde ic ice esik secimi ve dis test tahmini.

    ad: "lr", "svm", "rf" ya da "knn". parametreler: None ise gunlukten
    (secilen_parametreleri_oku). Doner: katman_isle sozluklerinin listesi
    ("tekrar", "kat" alanlari eklenir), katman sirasi capraz_dogrulama_katmanlari
    ile ayni (tekrar-kat). n_is: katmanlar uzerinde paralel is sayisi.
    """
    from kaynak.modeller import model_kur   # modeller -> degerlendirme yonu korunur
    katmanlar = capraz_dogrulama_katmanlari() if katmanlar is None else katmanlar
    parametreler = (secilen_parametreleri_oku(ad) if parametreler is None
                    else parametreler)
    komsu_bilgisi = (ad == "knn") if komsu_bilgisi is None else komsu_bilgisi
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    n_kat = katmanlar.cvargs["n_splits"]
    bolmeler = list(katmanlar.split(X, y))

    def is_(i, egitim, test):
        tekrar, kat = divmod(i, n_kat)
        m = model_kur(ad, parametreler[(tekrar, kat)])
        s = katman_isle(m, X, y, egitim, test, kurallar=kurallar,
                        komsu_bilgisi=komsu_bilgisi)
        s["tekrar"], s["kat"] = tekrar, kat
        return s

    return Parallel(n_jobs=n_is)(delayed(is_)(i, e, t)
                                 for i, (e, t) in enumerate(bolmeler))


# Hata tablolari
def _metrik_satiri(s, tahmin, esik=None):
    mt = metrikler(s["y_gercek"], tahmin, s["skor"])
    k = mt.pop("karisiklik")
    satir = {"tekrar": s["tekrar"], "kat": s["kat"], **mt}
    if esik is not None:
        satir["esik"] = esik
    satir.update({"tn": int(k[0, 0]), "fp": int(k[0, 1]),
                  "fn": int(k[1, 0]), "tp": int(k[1, 1])})
    return satir


def esik_tablosu(sonuclar, kural):
    """Bir kural icin 50 satirlik dis katman tablosu.

    Sutunlar: tekrar, kat, dogruluk, duyarlilik, ozgulluk, kesinlik, f1,
    dengeli_dogruluk, roc_auc, esik, tn, fp, fn, tp, ic_oof_duyarlilik,
    ic_oof_ozgulluk. kural "varsayilan" ise esik sutunu yoktur ve model
    kendi 0,5 (SVM icin 0) esigiyle tahmin eder.
    """
    satirlar = []
    for s in sonuclar:
        if kural == "varsayilan":
            satirlar.append(_metrik_satiri(s, s["tahmin_varsayilan"]))
        else:
            r = _metrik_satiri(s, s["tahminler"][kural], s["esikler"][kural])
            # sutun sirasi: ... esik, tn, fp, fn, tp, ic_oof_*
            r["ic_oof_duyarlilik"] = s["ic_oof_duyarlilik"][kural]
            r["ic_oof_ozgulluk"] = s["ic_oof_ozgulluk"][kural]
            satirlar.append(r)
    return pd.DataFrame(satirlar)


def uzun_tahmin_tablosu(sonuclar, model_adi):
    """Katman sonuclarini (hasta x tekrar) uzun tabloya cevirir.

    Sutunlar: model, tekrar, kat, indeks, y, skor, tahmin_varsayilan ve her
    kural icin `tahmin_<kural>`. Her hasta her tekrarda tam bir kez test
    bolumune duser.
    """
    parcalar = []
    for s in sonuclar:
        d = pd.DataFrame({"model": model_adi, "tekrar": s["tekrar"],
                          "kat": s["kat"], "indeks": s["test_indeks"],
                          "y": s["y_gercek"], "skor": s["skor"],
                          "tahmin_varsayilan": s["tahmin_varsayilan"]})
        for k, t in s["tahminler"].items():
            d[f"tahmin_{k}"] = t
        parcalar.append(d)
    return pd.concat(parcalar, ignore_index=True)


def hasta_hata_tablosu(uzun, X, y, modeller=None, tekrar_sayisi=10):
    """Hasta basina modellerin hata orani tablosu (varsayilan ve K1 esigi).

    uzun: model basina uzun_tahmin_tablosu ciktilarinin birlestirilmis hali.
    Hata orani = yanlis siniflanma sayisi / tekrar sayisi (her hasta her
    tekrarda bir kez test bolumunde). Sutunlar: indeks, y, OZELLIKLER,
    hata_<model> (varsayilan esik), k1_hata_<model> (K1 esigi). Hasta basina
    tekrar sayisi tum modellerde `tekrar_sayisi` degilse hata verir.
    """
    modeller = list(uzun["model"].unique()) if modeller is None else modeller
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    tablo = pd.DataFrame({"indeks": np.arange(len(X)), "y": y})
    tablo = pd.concat([tablo, X[OZELLIKLER]], axis=1)
    for m in modeller:
        u = uzun[uzun["model"] == m]
        sayim = u.groupby("indeks").size().reindex(range(len(X)))
        if not (sayim == tekrar_sayisi).all():
            raise ValueError(f"{m}: her hasta {tekrar_sayisi} kez test bolumune dusmeli")
        yanlis = (u["tahmin_varsayilan"].values != u["y"].values).astype(float)
        tablo[f"hata_{m}"] = (pd.Series(yanlis, index=u["indeks"].values)
                              .groupby(level=0).sum() / tekrar_sayisi).reindex(
                                  range(len(X))).values
        if "tahmin_k1" in u.columns:
            yanlis = (u["tahmin_k1"].values != u["y"].values).astype(float)
            tablo[f"k1_hata_{m}"] = (pd.Series(yanlis, index=u["indeks"].values)
                                     .groupby(level=0).sum() / tekrar_sayisi
                                     ).reindex(range(len(X))).values
    return tablo


def hata_ortusmesi(hata, modeller, esik=0.5):
    """Modeller arasi hata ortusmesi (cift cift).

    Bir hasta, o modelin hata orani >= esik ise «cogunlukla yanlis»
    sayilir (hata_<model> sutunlari). Sutunlar: model_a, model_b, n_a, n_b,
    ortak, jaccard, ortak_pay_kucuk (ortak / kucuk kume), kappa (iki ikili
    hata gostergesi arasinda Cohen kappa), spearman (hata oranlari arasinda).
    """
    satirlar = []
    for i, a in enumerate(modeller):
        for b in modeller[i + 1:]:
            ha, hb = hata[f"hata_{a}"].values, hata[f"hata_{b}"].values
            ea, eb = ha >= esik, hb >= esik
            ortak = int(np.sum(ea & eb))
            birlesim = int(np.sum(ea | eb))
            kucuk = min(int(ea.sum()), int(eb.sum()))
            rho = spearmanr(ha, hb)[0]
            satirlar.append({
                "model_a": a, "model_b": b, "n_a": int(ea.sum()),
                "n_b": int(eb.sum()), "ortak": ortak,
                "jaccard": ortak / birlesim if birlesim else float("nan"),
                "ortak_pay_kucuk": ortak / kucuk if kucuk else float("nan"),
                "kappa": float(cohen_kappa_score(ea, eb)),
                "spearman": float(rho)})
    return pd.DataFrame(satirlar)



# --------------------------------------------------------------------------
# (4) Sentez tablolari
# --------------------------------------------------------------------------
SONUC = KOK / "sonuclar"
CIKTI = SONUC / "sentez"

SENTEZ_MODELLERI = ["Çoğunluk tabanı", "Lojistik regresyon", "K-NN", "K-Means (K sabit)",
                    "K-Means (K eğitimde)", "Random Forest", "SVM"]
OLCUTLER = [("dogruluk", "dogruluk"), ("duyarlilik", "duyarlilik"), ("roc_auc", "roc_auc")]


def virgul(x, hane=4, isaret=False):
    """Sayiyi sabit haneli, ondalik ayirici virgul olan metne cevirir."""
    bicim = f"{{:{'+' if isaret else ''}.{hane}f}}"
    return bicim.format(x).replace(".", ",")


def ort_std(ort, std):
    return f"{virgul(ort)} ± {virgul(std)}"


def p_metni(p):
    return "<0,001" if p < 0.001 else virgul(p, 3)


def sonuc_metni(s):
    return "anlamlı" if str(s).startswith("anlamlı") else "fark gösterilemedi"


def karsilastirma_tablosu():
    t = pd.read_csv(SONUC / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    e = pd.read_csv(SONUC / "karsilastirma" / "eslestirilmis_test_tablo.csv")
    e = e[e["referans"] == "K-NN"].set_index(["model", "metrik"])
    satirlar = []
    for m in SENTEZ_MODELLERI:
        r = {"model": m}
        for ad, anahtar in OLCUTLER:
            r[ad] = ort_std(t.loc[m, f"{anahtar}_ort"], t.loc[m, f"{anahtar}_std"])
        for ad, anahtar in OLCUTLER:
            if m == "K-NN":
                r[f"{ad}_fark_knn"], r[f"{ad}_holm_p"], r[f"{ad}_sonuc"] = "referans", "", ""
            else:
                x = e.loc[(m, anahtar)]
                r[f"{ad}_fark_knn"] = virgul(x["ortalama_fark"], isaret=True)
                r[f"{ad}_holm_p"] = p_metni(x["p_holm"])
                r[f"{ad}_sonuc"] = sonuc_metni(x["sonuc"])
        satirlar.append(r)
    return satirlar


def sadelestirme_tablosu():
    satirlar = []
    k = pd.read_csv(SONUC / "knn" / "sadelestirme_tablo.csv")
    k = k[k["taban"].str.startswith("k=5")]
    for _, x in k.iterrows():
        tam = x["yontem"].startswith("tam")
        satirlar.append({
            "model": "K-NN (k=5, one-hot, ayarsız)", "yapilandirma": x["yontem"],
            "dogruluk": ort_std(x["dogruluk"], x["dogruluk_std"]),
            "duyarlilik": ort_std(x["duyarlilik"], x["duyarlilik_std"]),
            "dogruluk_fark_tam": "referans" if tam else virgul(x["dogruluk_fark"], isaret=True),
            "p_holm": "" if tam else p_metni(x["dogruluk_p_holm"]),
        })
    m = pd.read_csv(SONUC / "kmeans" / "sadelestirme_tablo.csv")
    for _, x in m.iterrows():
        ana = pd.isna(x["dogruluk_fark_ana"])
        satirlar.append({
            "model": "K-Means (K=2)", "yapilandirma": x["yapilandirma"],
            "dogruluk": ort_std(x["tahmin_dogruluk"], x["tahmin_dogruluk_std"]),
            "duyarlilik": "",
            "dogruluk_fark_tam": "referans" if ana else virgul(x["dogruluk_fark_ana"], isaret=True),
            "p_holm": "" if ana else p_metni(x["p_Holm"]),
        })
    return satirlar


def sentez_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(satirlar)


def sentez_uret():
    return {"ozet_tablo.csv": karsilastirma_tablosu(),
            "sadelestirme_ozet_tablo.csv": sadelestirme_tablosu()}


def sentez_tablolarini_yaz():
    """Sentez tablolarini sonuclar/sentez/ altina yazar."""
    CIKTI.mkdir(parents=True, exist_ok=True)
    for ad, satirlar in sentez_uret().items():
        sentez_yaz(CIKTI / ad, satirlar)
        print("yazildi:", (CIKTI / ad).relative_to(KOK))


if __name__ == "__main__":
    sentez_tablolarini_yaz()
