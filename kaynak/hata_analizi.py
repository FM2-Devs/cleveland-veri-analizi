"""Esik analizi ve hata analizi yardimcilari (LR, SVM, RF, K-NN).

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.hata_analizi import (esik_sec, dis_katman_esik_tahmini,
                                     esik_tablosu, uzun_tahmin_tablosu,
                                     hasta_hata_tablosu, hata_ortusmesi)
    X, y = yukle_veri()
    # ornek: kucuk skor dizisinden K1 (hedef duyarlilik) ve K2 (Youden J) esigi
    esik_sec([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], [0, 0, 1, 0, 0, 1, 1, 1], "k1")
    # dis-katman-basi parametrelerle ic ice esik secimi (5x10 dis katman):
    sonuclar = dis_katman_esik_tahmini("lr", X, y, n_is=4)
    tablo = esik_tablosu(sonuclar, "k1")      # 50 satir: tekrar, kat, metrikler, esik

Esik kurallari (sonuc gorulmeden once yazilidir; sonradan kural secilmez):
    K1  Hedef duyarlilik: ic (out-of-fold) duyarlilik >= 0,80 saglayan en yuksek
        esik. Hicbiri saglamazsa en dusuk esik.
    K2  Youden J: duyarlilik + ozgulluk - 1 en buyuk (esitlikte en yuksek esik).
    C1, C2, C5  Varsayimsal maliyet: FN agirligi 1, 2, 5 ve FP agirligi 1 olan
        toplam maliyeti (agirlik*FN + FP) en kucuk yapan esik (esitlikte en
        yuksek esik). Agirliklar varsayimsaldir, gercek klinik maliyet degildir.
    Adaylar: egitim skorlarinin gozlenen farkli degerleri; pozitif tahmin
    `skor >= esik`. Esikler yalnizca verilen egitim skorlarindan ve
    etiketlerinden ogrenilir.

Sizintisizlik:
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
    - Tohum 42, ayni 5x10 dis katmanlar (kaynak.degerlendirme).

Egitim amaclidir, doktor yerine gecmez.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

from kaynak.degerlendirme import (IC_KAT, TOHUM, capraz_dogrulama_katmanlari,
                                  metrikler)
from kaynak.knn import knn_hatti
from kaynak.modeller import lr_hatti, rf_hatti, svm_hatti
from kaynak.veri import KOK, OZELLIKLER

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


# --------------------------------------------------------------------------
# Esik secici
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Parametre gunlugu ve model kurulumu
# --------------------------------------------------------------------------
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


def secilen_parametreleri_oku(ad, kok=None):
    """Dis katman basina secilmis hiperparametreleri okur.

    Doner: {(tekrar, kat): {parametre: deger}}; bos hucre (ornegin sinirsiz
    max_depth, dogrusal cekirdekte gamma) None olur.
    """
    kok = KOK if kok is None else kok
    yol = kok.joinpath(*_GUNLUK_YOLU[ad])
    g = pd.read_csv(yol, dtype=str, keep_default_na=False)
    sonuc = {}
    for _, satir in g.iterrows():
        d = {s: _deger(satir[s]) for s in g.columns
             if s not in ("tekrar", "kat", "ic_skor")}
        sonuc[(int(satir["tekrar"]), int(satir["kat"]))] = d
    return sonuc


def model_kur(ad, parametreler):
    """Gunlukten okunan parametrelerle fit edilmemis Pipeline kurar."""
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


def _skor(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# --------------------------------------------------------------------------
# Katman ici ic ice esik secimi
# --------------------------------------------------------------------------
def katman_isle(model, X, y, egitim, test, kurallar=None, ic_kat=IC_KAT,
                tohum=TOHUM, komsu_bilgisi=False, modeli_dondur=False):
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
    ic = StratifiedKFold(n_splits=ic_kat, shuffle=True, random_state=tohum)
    oof = np.empty(len(egitim))
    for a, b in ic.split(Xe, ye):
        m = clone(model).fit(Xe.iloc[a], ye[a])
        oof[b] = _skor(m, Xe.iloc[b])
    esikler = {k: esik_sec(oof, ye, k) for k in kurallar}
    son = clone(model).fit(Xe, ye)
    Xt = X.iloc[test]
    skor = _skor(son, Xt)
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
    if modeli_dondur:
        sonuc["model"] = son
    return sonuc


def dis_katman_esik_tahmini(ad, X, y, kurallar=None, katmanlar=None,
                            parametreler=None, n_is=1, komsu_bilgisi=None):
    """5x10 dis katmanin her birinde ic ice esik secimi ve dis test tahmini.

    ad: "lr", "svm", "rf" ya da "knn". parametreler: None ise gunlukten
    (secilen_parametreleri_oku). Doner: katman_isle sozluklerinin listesi
    ("tekrar", "kat" alanlari eklenir), katman sirasi capraz_dogrulama_katmanlari
    ile ayni (tekrar-kat). n_is: katmanlar uzerinde paralel is sayisi.
    """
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


# --------------------------------------------------------------------------
# Tablolar
# --------------------------------------------------------------------------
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


def hata_ortusmesi(hata, modeller, esik=0.5, onek="hata_"):
    """Modeller arasi hata ortusmesi (cift cift).

    Bir hasta, o modelin hata orani >= esik ise «cogunlukla yanlis»
    sayilir (hata_<model> sutunlari). Sutunlar: model_a, model_b, n_a, n_b,
    ortak, jaccard, ortak_pay_kucuk (ortak / kucuk kume), kappa (iki ikili
    hata gostergesi arasinda Cohen kappa), spearman (hata oranlari arasinda).
    """
    satirlar = []
    for i, a in enumerate(modeller):
        for b in modeller[i + 1:]:
            ha, hb = hata[f"{onek}{a}"].values, hata[f"{onek}{b}"].values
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
