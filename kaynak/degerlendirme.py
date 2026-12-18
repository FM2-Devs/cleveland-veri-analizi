"""Tum modeller icin ortak degerlendirme, istatistiksel test, esik/hata analizi ve sentez tablolari.

Kullanim:
    from sklearn.pipeline import Pipeline
    from sklearn.neighbors import KNeighborsClassifier
    from kaynak.veri import yukle_veri, onisleme_hatti
    from kaynak.degerlendirme import capraz_dogrula
    X, y = yukle_veri()
    model = Pipeline([("on", onisleme_hatti()), ("knn", KNeighborsClassifier())])
    tablo, ozet = capraz_dogrula(model, X, y)

Bolumler: (1) capraz dogrulama ve metrikler, (2) istatistiksel test (Nadeau-Bengio, Holm icin dis katman eslesmesi), (3) esik ve hata analizi, (4) sentez tablolari (sonuclar/sentez/, komut: python -m kaynak.degerlendirme).

(1) Ilkeler:
    - Tum modeller ayni katmanlari kullanir: RepeatedStratifiedKFold(5 kat x 10 tekrar, tohum 42). Ayni tohum -> ayni bolmeler.
    - Her katmanda model clone edilir ve yalnizca egitim bolumunde fit edilir.
      On isleme Pipeline icinde oldugundan sizinti olmaz.
    - Pozitif sinif 1 = "Hastalik var". duyarlilik = TP/(TP+FN), ozgulluk = TN/(TN+FP). Karisiklik matrisi [[TN, FP], [FN, TP]].
    - Ozetteki std, katmanlar arasi ornek std'sidir (ddof=1).
    - Uyari: tekrarli katmanlarda egitim kumeleri ortusur, siradan eslestirilmis t-testi bagimsizlik varsayimini bozar ve sahte anlamlilik uretir.
      Karsilastirma icin Nadeau-Bengio duzeltmeli test kullanilir.

(3) Esik kurallari (sonuc gorulmeden once yazilidir, sonradan kural secilmez):
    K1  Hedef duyarlilik: ic (out-of-fold) duyarlilik >= 0,80 saglayan en yuksek esik. Hicbiri saglamazsa en dusuk esik.
    K2  Youden J: duyarlilik + ozgulluk - 1 en buyuk (esitlikte en yuksek esik).
    C1, C2, C5  Varsayimsal maliyet: FN agirligi 1, 2, 5 ve FP agirligi 1 olan toplam maliyeti (agirlik*FN + FP) en kucuk yapan esik (esitlikte en yuksek esik). Agirliklar varsayimsaldir, gercek klinik maliyet degildir.
    Adaylar: egitim skorlarinin gozlenen farkli degerleri. Pozitif tahmin `skor >= esik`. Esikler yalnizca verilen egitim skorlarindan ve etiketlerinden ogrenilir.

(3) Sizintisizlik:
    - Her dis katmanda esik, dis EGITIM bolumunden uretilen ic out-of-fold skorlardan secilir (StratifiedKFold(IC_KAT, shuffle, TOHUM)). Sonra model tum dis egitim bolumunde fit edilir ve secilen esik dis TEST bolumune uygulanir. Dis test bolumunun ozellikleri ve etiketleri esik secimine ve modelin fit edilmesine hic girmez.
    - Hiperparametreler, ic ice CV gunlugunden (dis katman basina) okunur (sonuclar/karsilastirma/secilen_parametreler_*.csv ve sonuclar/knn/secilen_parametreler.csv). Tum veride secilmis nihai yapilandirma (SECILEN_PARAMETRELER) bu modulde basari kestirimi icin kullanilmaz.

(4) Sentez tablolari mevcut sonuc CSV'lerinden elle sayi yazmadan uretilir.
    Yeni istatistik hesaplanmaz, yalnizca bicimlendirme (4 hane, ondalik ayirici virgul). Cikti: sonuclar/sentez/ozet_tablo.csv (model karsilastirma ozeti) ve sadelestirme_ozet_tablo.csv (K-NN ve K-Means sadelestirme kontrolu).

Egitim amaclidir, doktor yerine gecmez.
"""
# csv: sentez tablolarini dosyaya yazmak icin.
import csv

# numpy: dizi islemleri. pandas: tablo (DataFrame).
import numpy as np
import pandas as pd
# joblib: katmanlari paralel calistirmak icin (Parallel, delayed).
from joblib import Parallel, delayed
# scipy.stats: t dagilimi (p degeri icin). spearmanr: sira korelasyonu.
from scipy import stats
from scipy.stats import spearmanr
# clone: ayni ayarlarla yeni, egitilmemis model kopyasi. Her katmanda temiz model icin kullanilir.
from sklearn.base import clone
# Metrikler: cohen_kappa_score (iki isaretleyicinin uyumu, sansa gore duzeltilmis), roc_auc_score (ROC egrisi altindaki alan).
from sklearn.metrics import cohen_kappa_score, roc_auc_score
# Boluculer: RepeatedStratifiedKFold (siniflari orantili koruyan, tekrarli katli bolme), StratifiedKFold (tek tur katli bolme), GridSearchCV (izgara aramasi ve ic CV).
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)

# KOK: proje koku. OZELLIKLER: ozellik sutun adlari (veri.py).
from kaynak.veri import KOK, OZELLIKLER


# --------------------------------------------------------------------------
# (1) Capraz dogrulama ve metrikler
# --------------------------------------------------------------------------
# TOHUM: bolmeleri ve rastgele modelleri sabitler, sonuclar her calistirmada ayni cikar. 42 keyfi bir sabittir, tohum 0, 1 ve 2 ile ayrica kontrol edildi (kanit: defterler/06_kontrol_deneyleri.ipynb, sonuclar/kontrol/ozet.md ve tohum_tablo.csv).
TOHUM = 42
# CV_KAT: dis dongude kat sayisi. Veri 5 parcaya bolunur, 4 parca egitim, 1 parca test. Kucuk veride egitim bolumu cok kuculmez, test bolumleri yeterince buyuk kalir.
CV_KAT = 5
# CV_TEKRAR: tum bolme isleminin farkli karistirmalarla tekrar sayisi. Tek bolmenin sansa bagli oynakligini azaltir. 5 kat x 10 tekrar = 50 dis katman.
CV_TEKRAR = 10
# IC_KAT: ic ice CV ve esik secimindeki ic kat sayisi (dis egitim bolumu kendi icinde 5 parcaya bolunur).
IC_KAT = 5

# Raporlanan metriklerin adlari ve sirasi.
METRIK_ADLARI = ["dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1",
                 "dengeli_dogruluk", "roc_auc"]

# Bu projedeki Turkce metrik adi ve scikit-learn skorlama adi eslemesi (GridSearchCV scoring parametresi icin).
_SKORLAMA_ESLEME = {"dengeli_dogruluk": "balanced_accuracy",
                    "dogruluk": "accuracy", "f1": "f1",
                    "duyarlilik": "recall", "kesinlik": "precision",
                    "roc_auc": "roc_auc"}


def capraz_dogrulama_katmanlari(tohum=TOHUM, tekrar=CV_TEKRAR, kat=CV_KAT):
    """RepeatedStratifiedKFold(kat, tekrar, tohum) dondurur (varsayilan 5x10, 42)."""
    # Bolmeler tohumdan uretilir. Ayni tohum ayni bolmeleri verir, boylece tum modeller ayni katmanlarla karsilastirilir.
    return RepeatedStratifiedKFold(n_splits=kat, n_repeats=tekrar,
                                   random_state=tohum)


def _bolge(a, b):
    """a / b degerini dondurur, payda sifirsa 0.0 (tanimsiz oranlar icin guvenli bolme)."""
    # Payda sifirsa bolme hatasi yerine 0.0 doner (ornegin hic pozitif tahmin yoksa kesinlik tanimsizdir).
    return a / b if b > 0 else 0.0


def metrikler(y_gercek, y_tahmin, y_skor=None):
    """Ikili siniflandirma metriklerini sozluk olarak dondurur (pozitif = 1).

    Anahtarlar: dogruluk, duyarlilik (recall), ozgulluk (specificity), kesinlik (precision), f1, dengeli_dogruluk, karisiklik ([[TN, FP], [FN, TP]] 2x2 dizi) ve y_skor verilmisse roc_auc (tek sinif varsa NaN).
    Payda sifir olan oranlar 0 alinir.
    """
    # Girdiler 0/1 tam sayi dizisine cevrilir.
    yg = np.asarray(y_gercek).astype(int)
    yt = np.asarray(y_tahmin).astype(int)
    # Karisiklik matrisi hucreleri: TN gercek 0 tahmin 0, FP gercek 0 tahmin 1, FN gercek 1 tahmin 0, TP gercek 1 tahmin 1.
    tn = int(np.sum((yg == 0) & (yt == 0)))
    fp = int(np.sum((yg == 0) & (yt == 1)))
    fn = int(np.sum((yg == 1) & (yt == 0)))
    tp = int(np.sum((yg == 1) & (yt == 1)))
    # duyarlilik (recall): hastalarin kacinin yakalandigi, TP/(TP+FN). ozgulluk: sagliklilarin kacinin dogru bilindigi, TN/(TN+FP). kesinlik: pozitif tahminlerin kacinin dogru oldugu, TP/(TP+FP). f1: kesinlik ve duyarliligin harmonik ortalamasi.
    duyarlilik = _bolge(tp, tp + fn)
    ozgulluk = _bolge(tn, tn + fp)
    kesinlik = _bolge(tp, tp + fp)
    f1 = _bolge(2 * kesinlik * duyarlilik, kesinlik + duyarlilik)
    # dogruluk: dogru tahmin orani. dengeli_dogruluk: duyarlilik ve ozgullugun ortalamasi, siniflar dengesizse dogrulugun yaniltmasini azaltir.
    # Sonuc sozlugu: her metrik tek satirda.
    sonuc = {"dogruluk": (tp + tn) / len(yg),
             "duyarlilik": duyarlilik,
             "ozgulluk": ozgulluk,
             "kesinlik": kesinlik,
             "f1": f1,
             "dengeli_dogruluk": (duyarlilik + ozgulluk) / 2}
    # ROC AUC skor gerektirir. Test bolumunde tek sinif varsa tanimsizdir, NaN verilir.
    if y_skor is not None:
        sonuc["roc_auc"] = (roc_auc_score(yg, np.asarray(y_skor))
                            if len(np.unique(yg)) == 2 else float("nan"))
    # Karisiklik matrisi: satir gercek, sutun tahmin, [[TN, FP], [FN, TP]].
    sonuc["karisiklik"] = np.array([[tn, fp], [fn, tp]])
    return sonuc


def _skor_al(model, X):
    """Pozitif sinif icin skor: predict_proba[:, 1], yoksa decision_function."""
    # hasattr ile modelin yetenegine bakilir. LR, RF, K-NN ve kume siniflandirici predict_proba verir. SVM olasilik vermez, decision_function kullanilir (AUC icin siralama yeterlidir).
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    # Skor uretemeyen model icin None doner, ROC AUC hesaplanmaz.
    return None


def _satir(tekrar, kat, m):
    """Tek katman metriklerini (karisiklik matrisi acilarak) tablo satirina cevirir."""
    # pop: karisiklik matrisini sozlukten cikarir, yerine dort ayri sayi sutunu eklenir (tablo duz kalsin).
    k = m.pop("karisiklik")
    # Katman kimligi, metrikler ve karisiklik hucreleri tek satirda toplanir.
    satir = {"tekrar": tekrar, "kat": kat, **m,
             "tn": int(k[0, 0]), "fp": int(k[0, 1]),
             "fn": int(k[1, 0]), "tp": int(k[1, 1])}
    return satir


def _ozet(tablo):
    """Katman tablosundan metrik basina ortalama ve std (ddof=1) dondurur."""
    # Tabloda bulunan metrik sutunlari (roc_auc yoksa atlanir).
    sutunlar = [s for s in METRIK_ADLARI if s in tablo.columns]
    # mean: katmanlar uzerinden ortalama. std ddof=1: ornek standart sapmasi (n - 1 ile bolunur), katmanlar arasi yayilimi gosterir.
    return pd.DataFrame({"ortalama": tablo[sutunlar].mean(),
                         "std": tablo[sutunlar].std(ddof=1)})


def capraz_dogrula(model, X, y, katmanlar=None, tahminleri_sakla=False):
    """Tekrarli katmanli capraz dogrulama.

    model: sklearn Pipeline (on isleme + siniflandirici). Her katmanda clone edilir, yalnizca egitim bolumunde fit edilir.
    katmanlar: None ise capraz_dogrulama_katmanlari() (5x10, tohum 42).
    Verilirse yalnizca `Repeated*` boluculer (RepeatedStratifiedKFold gibi, `cvargs["n_splits"]` olan) desteklenir, duz StratifiedKFold AttributeError verir.
    Doner: (tablo, ozet). tablo: katman basina bir satir (tekrar, kat, metrikler, tn/fp/fn/tp). ozet: metrik basina ortalama ve std.
    tahminleri_sakla=True ise ucuncu eleman da doner: katman basina sozluk listesi (tekrar, kat, test_indeks, y_gercek, y_tahmin, y_skor).
    """
    # Varsayilan: tum modeller icin ayni 5x10 bolmeler.
    if katmanlar is None:
        katmanlar = capraz_dogrulama_katmanlari()
    # reset_index(drop=True): satir etiketleri 0..n-1 olur, iloc ile pozisyonel secim bolme indeksleriyle ayni yeri gosterir.
    X = pd.DataFrame(X).reset_index(drop=True)
    # y dizi olarak alinir (pozisyonel indeksleme icin).
    y = np.asarray(y)
    # satirlar: katman metrik satirlari. saklanan: yalnizca tahminleri_sakla icin.
    satirlar, saklanan = [], []
    # split(X, y): her katman icin (egitim indeksleri, test indeksleri) uretir. y, siniflarin her katmanda orantili kalmasi icin verilir.
    for i, (egitim, test) in enumerate(katmanlar.split(X, y)):
        # clone: her katmanda temiz model. fit yalnizca egitim satirlarinda yapilir. On isleme Pipeline icinde oldugundan doldurma, olcekleme ve kodlama da yalnizca burada ogrenilir (sizinti yok).
        m = clone(model).fit(X.iloc[egitim], y[egitim])
        # Test satirlari uzerinde tahmin ve skor.
        yt = m.predict(X.iloc[test])
        skor = _skor_al(m, X.iloc[test])
        # i. katmanin (tekrar, kat) kimligi: divmod(i, kat sayisi). RepeatedStratifiedKFold bolmeleri tekrar sirasiyla uretir. cvargs: bolucunun kurucu argumanlari.
        tekrar, kat = divmod(i, katmanlar.cvargs["n_splits"])
        # Metrikler hesaplanir ve tek satira cevrilir.
        satirlar.append(_satir(tekrar, kat, metrikler(y[test], yt, skor)))
        # Istenirse ham tahminler de saklanir (hata analizi icin).
        if tahminleri_sakla:
            saklanan.append({"tekrar": tekrar, "kat": kat,
                             "test_indeks": test, "y_gercek": y[test],
                             "y_tahmin": yt, "y_skor": skor})
    # tablo: katman basina bir satir.
    tablo = pd.DataFrame(satirlar)
    if tahminleri_sakla:
        return tablo, _ozet(tablo), saklanan
    return tablo, _ozet(tablo)


def ic_ice_capraz_dogrula(model, parametre_izgarasi, X, y, katmanlar=None,
                          skorlama="dengeli_dogruluk", tohum=TOHUM, n_is=1):
    """Ic ice capraz dogrulama (dis: degerlendirme, ic: GridSearchCV).

    Dis dongu `katmanlar` (varsayilan 5x10, verilirse yalnizca `Repeated*` boluculer, duz StratifiedKFold desteklenmez). Her dis egitim bolumunde GridSearchCV (StratifiedKFold(IC_KAT, shuffle, tohum), refit) ile hiperparametre secilir, secilen model dis test bolumunde olculur. Dis test bolumu secimde hic kullanilmaz.
    parametre_izgarasi: Pipeline adim adli anahtarlar (ornek "knn__n_neighbors").
    skorlama: "dengeli_dogruluk" (varsayilan) ya da sklearn skorlama adi.
    Doner: (tablo, ozet, secilen). Secilen her dis katman icin {"tekrar", "kat", "parametreler", "ic_skor"} sozlugu listesidir.
    """
    if katmanlar is None:
        katmanlar = capraz_dogrulama_katmanlari()
    # Turkce metrik adi scikit-learn adina cevrilir, esleme yoksa ad oldugu gibi birakilir (scikit-learn adi dogrudan verilebilir).
    skorlama_sk = _SKORLAMA_ESLEME.get(skorlama, skorlama)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    satirlar, secilen = [], []
    for i, (egitim, test) in enumerate(katmanlar.split(X, y)):
        # Ic bolucu: dis egitim bolumunu IC_KAT parcaya boler. shuffle=True: karistirir, random_state ile tekrar uretilebilir.
        ic = StratifiedKFold(n_splits=IC_KAT, shuffle=True, random_state=tohum)
        # GridSearchCV: izgaradaki her kombinasyonu ic CV ile skorlama olcutuyle dener. refit=True: en iyi kombinasyonla modeli dis egitim bolumunun tamaminda yeniden egitir. n_jobs: ic aramanin paralel is sayisi.
        arama = GridSearchCV(clone(model), parametre_izgarasi,
                             scoring=skorlama_sk, cv=ic, refit=True,
                             n_jobs=n_is)
        # Arama yalnizca dis egitim bolumunu gorur. Dis test bolumu secimde kullanilmaz.
        arama.fit(X.iloc[egitim], y[egitim])
        # Dis test: arama nesnesi refit sonrasi en iyi modelle tahmin eder.
        yt = arama.predict(X.iloc[test])
        skor = _skor_al(arama.best_estimator_, X.iloc[test])
        tekrar, kat = divmod(i, katmanlar.cvargs["n_splits"])
        satirlar.append(_satir(tekrar, kat, metrikler(y[test], yt, skor)))
        # Her dis katmanda secilen parametreler ve ic CV skoru kaydedilir (secim dagilimini incelemek icin). ic_skor: ic CV'de en iyi kombinasyonun ortalama skoru.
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

    d_i = a_i - b_i, t = ort(d) / sqrt((1/k + n_test/n_egitim) * var(d, ddof=1)).
    k = katman sayisi, serbestlik derecesi k-1. Dizi ayni katmanlar icin sirali ve esit uzunlukta olmalidir. Doner: (t, p). Farklarin varyansi sifirsa: ort(d)=0 ise (0, 1), degilse (+-inf, 0).
    """
    # d: iki modelin ayni katmanlardaki metrik farklari.
    d = np.asarray(metrik_a, float) - np.asarray(metrik_b, float)
    # k: katman sayisi.
    k = len(d)
    # Varyans icin en az iki katman gerekir.
    if k < 2:
        raise ValueError("en az iki katman gerekli")
    # ort: farklarin ortalamasi. var: ornek varyansi (ddof=1).
    ort, var = d.mean(), d.var(ddof=1)
    # Varyans sifirsa t tanimsizdir (tum farklar ayni). Fark ortalamasi 0 ise fark yok sayilir (t=0, p=1), degilse sonsuz t ve p=0 verilir.
    if var == 0:
        return (0.0, 1.0) if ort == 0 else (float(np.sign(ort) * np.inf), 0.0)
    # Nadeau-Bengio duzeltmesi: tekrarli CV'de egitim kumeleri ortusur, katman farklari bagimsiz degildir, siradan t-testi varyansi kucuk hesaplar (1/k). (1/k + n_test/n_egitim) carpani varyansi buyutur, sahte anlamlilik azalir.
    t = ort / np.sqrt((1.0 / k + n_test / n_egitim) * var)
    # p: cift yonlu, t dagiliminin iki kuyruk olasiligi (sf = 1 - cdf), serbestlik derecesi k - 1.
    p = 2 * stats.t.sf(abs(t), k - 1)
    return float(t), float(p)


def dis_katman_eslesmesi_dogrula(tablolar, katman_sayisi=50):
    """Tablolarin ayni dis katmanlara ait oldugunu dogrular (assert benzeri).

    tablolar: {ad: DataFrame}. Her tabloda `tekrar, kat` sutunlari tum tablolarda birebir ayni sirada olmali. Test boyutu (tn+fp+fn+tp) ve gercek pozitif sayisi (fn+tp) her katmanda ayni olmali (ayni katmanlama). Uyumsuzlukta ValueError verir. Doner: ortalama test boyutu (Nadeau-Bengio icin, egitim boyutu = toplam kayit - test boyutu).
    """
    # Karsilastirilan tablolarin ilki referans kabul edilir.
    adlar = list(tablolar)
    ilk = tablolar[adlar[0]]
    for ad in adlar:
        t = tablolar[ad]
        # Her tabloda beklenen katman sayisi (50) olmali.
        if len(t) != katman_sayisi:
            raise ValueError(f"{ad}: {len(t)} satir, {katman_sayisi} bekleniyordu")
        # tekrar ve kat sutunlari birebir ayni olmali: i. satir her tabloda ayni dis katmandir.
        if not (np.array_equal(t["tekrar"].values, ilk["tekrar"].values)
                and np.array_equal(t["kat"].values, ilk["kat"].values)):
            raise ValueError(f"{ad}: tekrar/kat sutunlari {adlar[0]} ile eslesmiyor")
        # Test boyutu = tn + fp + fn + tp.
        n_test = (t[["tn", "fp", "fn", "tp"]].sum(axis=1)).values
        n_ref = (ilk[["tn", "fp", "fn", "tp"]].sum(axis=1)).values
        if not np.array_equal(n_test, n_ref):
            raise ValueError(f"{ad}: test boyutlari {adlar[0]} ile eslesmiyor")
        # Gercek pozitif sayisi = fn + tp. Katmanlama ayni oldugu icin esit olmali.
        poz = (t["fn"] + t["tp"]).values
        poz_ref = (ilk["fn"] + ilk["tp"]).values
        if not np.array_equal(poz, poz_ref):
            raise ValueError(f"{ad}: gercek pozitif sayilari eslesmiyor")
    # Nadeau-Bengio icin ortalama test boyutu.
    n_test_ort = float(np.mean((ilk[["tn", "fp", "fn", "tp"]].sum(axis=1)).values))
    return n_test_ort


# --------------------------------------------------------------------------
# (3) Esik ve hata analizi
# --------------------------------------------------------------------------
# MODELLER: esik ve hata analizinde kullanilan modeller (esik secimi skor gerektirir).
MODELLER = ["lr", "svm", "rf", "knn"]
# HEDEF_DUYARLILIK: K1 kuralinin ulasmak istedigi en dusuk ic duyarlilik.
HEDEF_DUYARLILIK = 0.80
# MALIYET_AGIRLIKLARI: kacirilan hastanin (FN) yanlis alarma (FP) gore kac kat pahali sayildigi.
# Varsayimsaldir, gercek klinik maliyet degildir.
MALIYET_AGIRLIKLARI = {"c1": 1.0, "c2": 2.0, "c5": 5.0}
# KURALLAR: katman_isle'de varsayilan olarak hesaplanan esik kurallari.
KURALLAR = ["k1", "k2", "c1", "c2", "c5"]
# VARSAYILAN_ESIK: modellerin kendi karar esigi (olasilik icin 0,5, SVM decision_function icin 0).
VARSAYILAN_ESIK = {"lr": 0.5, "rf": 0.5, "knn": 0.5, "svm": 0.0}
# _GUNLUK_YOLU: her modelin ic ice CV gunlugu dosyasi (proje kokune gore yol parcalari).
_GUNLUK_YOLU = {
    "lr": ("sonuclar", "karsilastirma", "secilen_parametreler_lr.csv"),
    "svm": ("sonuclar", "karsilastirma", "secilen_parametreler_svm.csv"),
    "rf": ("sonuclar", "karsilastirma", "secilen_parametreler_rf.csv"),
    "knn": ("sonuclar", "knn", "secilen_parametreler.csv"),
}


# Esik secici
def esik_egrisi(skor, y):
    """Aday esiklerde duyarlilik ve ozgulluk.

    Doner: (esikler, duyarlilik, ozgulluk, fn, fp). Esikler artan sirada, gozlenen farkli skor degerleridir. Tahmin `skor >= esik`.
    """
    skor = np.asarray(skor, float)
    y = np.asarray(y).astype(int)
    # Girdi dogrulama: ayni uzunlukta, bos olmayan, 1 boyutlu dizi.
    if skor.shape != y.shape or skor.ndim != 1 or len(y) == 0:
        raise ValueError("skor ve y ayni uzunlukta, bos olmayan 1 boyutlu dizi olmali")
    # NaN ya da sonsuz skor esik adayi olamaz.
    if not np.all(np.isfinite(skor)):
        raise ValueError("skorlar sonlu olmali")
    # p: pozitif sayisi. n: negatif sayisi.
    p = int(y.sum())
    n = len(y) - p
    # Tek sinif varsa duyarlilik ya da ozgulluk tanimsiz olur.
    if p == 0 or n == 0:
        raise ValueError("esik secimi icin iki sinif da gerekli")
    # Aday esikler: gozlenen farkli skorlar (np.unique artan sirada dondurur).
    esikler = np.unique(skor)
    # Pozitif ve negatif orneklerin sirali skorlari.
    poz = np.sort(skor[y == 1])
    neg = np.sort(skor[y == 0])
    # searchsorted(side='left'): esikten kucuk skor sayisi. Toplamdan cikarinca skor >= esik olan sayi (tp ve fp) bulunur. Tum esikler tek seferde, dongusuz hesaplanir.
    tp = len(poz) - np.searchsorted(poz, esikler, side="left")
    fp = len(neg) - np.searchsorted(neg, esikler, side="left")
    # tp/p duyarlilik, 1 - fp/n ozgulluk, p - tp ise fn.
    return esikler, tp / p, 1.0 - fp / n, p - tp, fp


def esik_sec(skor, y, kural, hedef=HEDEF_DUYARLILIK):
    """Egitim skorlarindan esik secer (yalnizca verilen skor ve etiketi kullanir).

    kural: "k1" (hedef duyarlilik), "k2" (Youden J) ya da "c<agirlik>" (MALIYET_AGIRLIKLARI anahtarlari: "c1", "c2", "c5"). Ayrintilar modul docstring'indedir. Tahmin `skor >= esik` olarak yapilir.
    """
    # Tum aday esikler icin duyarlilik ve ozgulluk egrisi.
    esikler, duy, ozg, fn, fp = esik_egrisi(skor, y)
    # K1: duyarlilik >= hedef olan esikler. Esik artarken duyarlilik azalir, son uygun indeks en yuksek esiktir. Hicbiri saglamazsa en dusuk esik (en yuksek duyarlilik).
    if kural == "k1":
        uygun = np.where(duy >= hedef)[0]
        return float(esikler[uygun[-1]] if len(uygun) else esikler[0])
    # K2: Youden J = duyarlilik + ozgulluk - 1. En buyuk J, esitlikte en yuksek esik (son indeks).
    if kural == "k2":
        j = duy + ozg - 1.0
        return float(esikler[np.where(j == j.max())[0][-1]])
    # C1, C2, C5: maliyet = FN agirligi * FN + FP. En kucuk maliyet, esitlikte en yuksek esik.
    if kural in MALIYET_AGIRLIKLARI:
        maliyet = MALIYET_AGIRLIKLARI[kural] * fn + fp
        return float(esikler[np.where(maliyet == maliyet.min())[0][-1]])
    # Bilinmeyen kural hata verir.
    raise ValueError(f"bilinmeyen kural: {kural}")


# Parametre gunlugu
def _deger(s):
    # Gunluk hucresi metindir. Bos hucre None olur. Sonra int, sonra float denenir, olmazsa metin kalir (ornegin 'rbf'). '5' int, '0.5' float olur.
    # Bas ve son bosluklar atilir.
    s = s.strip()
    if s == "":
        return None
    # Sirayla int, float denenir. Cevrilemezse ValueError yakalanir ve siradaki tur denenir.
    for tur in (int, float):
        try:
            return tur(s)
        except ValueError:
            pass
    # Hicbiri olmadiysa metin oldugu gibi doner.
    return s


def secilen_parametreleri_oku(ad):
    """Dis katman basina secilmis hiperparametreleri okur.

    Doner: {(tekrar, kat): {parametre: deger}}. Bos hucre (ornegin sinirsiz max_depth, dogrusal cekirdekte gamma) None olur.
    """
    # joinpath(*parcalar): proje kokunden dosya yolu.
    yol = KOK.joinpath(*_GUNLUK_YOLU[ad])
    # dtype=str ve keep_default_na=False: hucreler metin kalir, bos hucre '' olur (pandas bunu NaN yapmaz, 'None' ya da 'NA' gibi metinler de bozulmaz).
    g = pd.read_csv(yol, dtype=str, keep_default_na=False)
    sonuc = {}
    # Her satir bir dis katmandir. tekrar, kat ve ic_skor disindaki sutunlar hiperparametredir.
    for _, satir in g.iterrows():
        d = {s: _deger(satir[s]) for s in g.columns
             if s not in ("tekrar", "kat", "ic_skor")}
        # Anahtar (tekrar, kat) olarak saklanir.
        sonuc[(int(satir["tekrar"]), int(satir["kat"]))] = d
    return sonuc


# Katman ici ic ice esik secimi
def katman_isle(model, X, y, egitim, test, kurallar=None, komsu_bilgisi=False):
    """Tek dis katman: ic out-of-fold skordan esik sec, dis teste uygula.

    model: fit edilmemis Pipeline (katmanin secilmis hiperparametreleriyle).
    X: DataFrame (satir sirasi pozisyonel), y: dizi, egitim/test: pozisyon indeksleri. Esikler yalnizca y[egitim] ve X.iloc[egitim] ile ogrenilir.
    y[test] ve X.iloc[test] yalnizca sonuc olarak dondurulen tahminler ve gercek etiket icindir.
    komsu_bilgisi: True ise (K-NN) test hastalarinin komsulari (genel indeks, etiket, mesafe) da doner.
    Doner: sozluk (esikler, ic_oof_duyarlilik/ozgulluk, skor, tahmin_varsayilan, tahminler{kural}, y_gercek, test_indeks, ...).

    Esik karsilastirmasi: `tahmin_varsayilan` modelin kendi `predict` karari (K-NN'de oy esitliginde sinif 0, yani fiilen skor > 0,5). K1/K2 gibi secilen esiklerle tahminler `skor >= esik` ile uretilir. Skor tam esikte ise iki yol ayrisabilir (ornegin K1 esigi tam 0,5 olursa). Etkisi onemsizdir, davranis bilerek korunmustur.
    """
    # Kural listesi verilmediyse tum kurallar.
    kurallar = KURALLAR if kurallar is None else kurallar
    # Pozisyonel indeksleme icin dizi ve DataFrame donusumleri.
    egitim = np.asarray(egitim)
    test = np.asarray(test)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    # Xe, ye: yalnizca dis egitim bolumu.
    Xe, ye = X.iloc[egitim], y[egitim]
    # Ic bolucu: dis egitim bolumunu IC_KAT parcaya boler (karistirmali, tohumlu).
    ic = StratifiedKFold(n_splits=IC_KAT, shuffle=True, random_state=TOHUM)
    # oof (out-of-fold): her egitim ornegi icin, o ornek disarida tutulan bir modelden gelen skor.
    oof = np.empty(len(egitim))
    # Her ic katta model ic egitim kisminda fit edilir, ic test kisminin skoru oof'a yazilir. Esik, modelin gormedigi skorlara dayanir, egitim skoruna dayansa asiri iyimser olurdu.
    for a, b in ic.split(Xe, ye):
        m = clone(model).fit(Xe.iloc[a], ye[a])
        oof[b] = _skor_al(m, Xe.iloc[b])
    # Her kural icin esik yalnizca oof skorlar ve egitim etiketlerinden secilir.
    esikler = {k: esik_sec(oof, ye, k) for k in kurallar}
    # Son model dis egitim bolumunun tamaminda fit edilir.
    son = clone(model).fit(Xe, ye)
    # Dis test bolumu yalnizca burada skorlanir, esik secimine hic girmez.
    Xt = X.iloc[test]
    skor = _skor_al(son, Xt)
    # Sonuc sozlugu: test indeksleri, gercek etiket, skor, modelin kendi predict karari, secilen esikler.
    sonuc = {"test_indeks": test, "y_gercek": y[test], "skor": skor,
             "tahmin_varsayilan": son.predict(Xt).astype(int),
             "esikler": esikler,
             # Secilen esikle tahmin: skor >= esik.
             "tahminler": {k: (skor >= e).astype(int) for k, e in esikler.items()},
             "oof_skor": oof, "egitim_pozitif_orani": float(ye.mean())}
    # Her kural icin ic out-of-fold duyarlilik ve ozgulluk (secimin kalitesini gosterir, dis test sonucu degildir).
    for k, e in esikler.items():
        pred = (oof >= e).astype(int)
        mt = metrikler(ye, pred)
        sonuc.setdefault("ic_oof_duyarlilik", {})[k] = mt["duyarlilik"]
        sonuc.setdefault("ic_oof_ozgulluk", {})[k] = mt["ozgulluk"]
    # ic_farkli_skor_sayisi: oof skorlarinda kac farkli deger var (K-NN gibi kesikli skorlarda esik adayi azdir).
    sonuc["ic_farkli_skor_sayisi"] = int(len(np.unique(oof)))
    # K-NN icin test hastalarinin komsulari da dondurulur.
    if komsu_bilgisi:
        # son[:-1]: Pipeline'in son adim haric kismi (yalnizca on isleme). Test verisi egitimde ogrenilmis donusumle cevrilir.
        Z = son[:-1].transform(Xt)
        # kneighbors: her test hastasi icin en yakin komsularin mesafesi ve egitim bolumundeki konumu.
        mesafe, idx = son[-1].kneighbors(Z)
        # egitim[idx]: bolum ici konumlar genel hasta indeksine cevrilir.
        sonuc["komsu_indeks"] = egitim[idx]
        # ye[idx]: komsularin etiketleri.
        sonuc["komsu_etiket"] = ye[idx]
        sonuc["komsu_mesafe"] = mesafe
    return sonuc


def dis_katman_esik_tahmini(ad, X, y, kurallar=None, katmanlar=None,
                            parametreler=None, n_is=1, komsu_bilgisi=None):
    """5x10 dis katmanin her birinde ic ice esik secimi ve dis test tahmini.

    ad: "lr", "svm", "rf" ya da "knn". parametreler: None ise gunlukten (secilen_parametreleri_oku). Doner: katman_isle sozluklerinin listesi ("tekrar", "kat" alanlari eklenir), katman sirasi capraz_dogrulama_katmanlari ile ayni (tekrar-kat). n_is: katmanlar uzerinde paralel is sayisi.
    """
    # Islev icinde ice aktarim: modeller.py degerlendirme.py'yi ice aktarir, tersi ust duzeyde yapilsa dongusel import olurdu.
    from kaynak.modeller import model_kur   # modeller -> degerlendirme yonu korunur
    # Katman ve parametre varsayilanlari.
    katmanlar = capraz_dogrulama_katmanlari() if katmanlar is None else katmanlar
    # parametreler: dis katman basina secilmis hiperparametreler (ic ice CV gunlugunden).
    parametreler = (secilen_parametreleri_oku(ad) if parametreler is None
                    else parametreler)
    # K-NN icin komsu bilgisi varsayilan olarak acik.
    komsu_bilgisi = (ad == "knn") if komsu_bilgisi is None else komsu_bilgisi
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    # n_kat: dis dongudeki kat sayisi.
    n_kat = katmanlar.cvargs["n_splits"]
    # Bolmeler onceden listelenir, tum islemler ayni bolmeleri kullanir.
    bolmeler = list(katmanlar.split(X, y))

    # is_: tek katman isi. i katman sirasi. Alt cizgi, Python'daki 'is' anahtar sozcugunden ayirir.
    def is_(i, egitim, test):
        # Sira numarasindan (tekrar, kat) kimligi bulunur.
        tekrar, kat = divmod(i, n_kat)
        # O katmanin ic ice CV'de secilmis parametreleriyle model kurulur.
        m = model_kur(ad, parametreler[(tekrar, kat)])
        # katman_isle: ic out-of-fold esik secimi ve dis test tahmini.
        s = katman_isle(m, X, y, egitim, test, kurallar=kurallar,
                        komsu_bilgisi=komsu_bilgisi)
        # Katman kimligi sonuca eklenir.
        s["tekrar"], s["kat"] = tekrar, kat
        return s

    # Parallel(n_jobs=n_is): katmanlari paralel calistirir. Sonuclar girdi sirasinda doner.
    return Parallel(n_jobs=n_is)(delayed(is_)(i, e, t)
                                 for i, (e, t) in enumerate(bolmeler))


# Hata tablolari
def _metrik_satiri(s, tahmin, esik=None):
    # Tahmin ve skordan metrikler hesaplanir.
    mt = metrikler(s["y_gercek"], tahmin, s["skor"])
    # Karisiklik matrisi acilir.
    k = mt.pop("karisiklik")
    # Katman kimligi ve metrikler.
    satir = {"tekrar": s["tekrar"], "kat": s["kat"], **mt}
    # Esik sutunu yalnizca esikli kurallar icin eklenir.
    if esik is not None:
        satir["esik"] = esik
    # tn, fp, fn, tp ayri sutunlar olarak eklenir.
    satir.update({"tn": int(k[0, 0]), "fp": int(k[0, 1]),
                  "fn": int(k[1, 0]), "tp": int(k[1, 1])})
    return satir


def esik_tablosu(sonuclar, kural):
    """Bir kural icin 50 satirlik dis katman tablosu.

    Sutunlar: tekrar, kat, dogruluk, duyarlilik, ozgulluk, kesinlik, f1, dengeli_dogruluk, roc_auc, esik, tn, fp, fn, tp, ic_oof_duyarlilik, ic_oof_ozgulluk. kural "varsayilan" ise esik sutunu yoktur ve model kendi 0,5 (SVM icin 0) esigiyle tahmin eder.
    """
    satirlar = []
    for s in sonuclar:
        # varsayilan: modelin kendi predict karari.
        if kural == "varsayilan":
            satirlar.append(_metrik_satiri(s, s["tahmin_varsayilan"]))
        else:
            # Esikli kurallar: tahmin skor >= esik, secilen esik de tabloya yazilir.
            r = _metrik_satiri(s, s["tahminler"][kural], s["esikler"][kural])
            # sutun sirasi: ... esik, tn, fp, fn, tp, ic_oof_*
            r["ic_oof_duyarlilik"] = s["ic_oof_duyarlilik"][kural]
            r["ic_oof_ozgulluk"] = s["ic_oof_ozgulluk"][kural]
            satirlar.append(r)
    return pd.DataFrame(satirlar)


def uzun_tahmin_tablosu(sonuclar, model_adi):
    """Katman sonuclarini (hasta x tekrar) uzun tabloya cevirir.

    Sutunlar: model, tekrar, kat, indeks, y, skor, tahmin_varsayilan ve her kural icin `tahmin_<kural>`. Her hasta her tekrarda tam bir kez test bolumune duser.
    """
    # parcalar: katman basina bir tablo.
    parcalar = []
    for s in sonuclar:
        # Katmandaki her test hastasi bir satir: model, katman, hasta indeksi, gercek etiket, skor, tahmin.
        d = pd.DataFrame({"model": model_adi, "tekrar": s["tekrar"],
                          "kat": s["kat"], "indeks": s["test_indeks"],
                          "y": s["y_gercek"], "skor": s["skor"],
                          "tahmin_varsayilan": s["tahmin_varsayilan"]})
        # Her kural icin tahmin_<kural> sutunu eklenir.
        for k, t in s["tahminler"].items():
            d[f"tahmin_{k}"] = t
        parcalar.append(d)
    # Tum katmanlar alt alta birlestirilir, indeks sifirlanir.
    return pd.concat(parcalar, ignore_index=True)


def hasta_hata_tablosu(uzun, X, y, modeller=None, tekrar_sayisi=10):
    """Hasta basina modellerin hata orani tablosu (varsayilan ve K1 esigi).

    uzun: model basina uzun_tahmin_tablosu ciktilarinin birlestirilmis hali.
    Hata orani = yanlis siniflanma sayisi / tekrar sayisi (her hasta her tekrarda bir kez test bolumunde). Sutunlar: indeks, y, OZELLIKLER, hata_<model> (varsayilan esik), k1_hata_<model> (K1 esigi). Hasta basina tekrar sayisi tum modellerde `tekrar_sayisi` degilse hata verir.
    """
    # modeller verilmediyse uzun tabloda gecen tum modeller.
    modeller = list(uzun["model"].unique()) if modeller is None else modeller
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y).astype(int)
    # Hasta tablosu: indeks ve gercek etiket.
    tablo = pd.DataFrame({"indeks": np.arange(len(X)), "y": y})
    # Ozellik sutunlari eklenir (hata analizinde hasta ozelliklerine bakmak icin).
    tablo = pd.concat([tablo, X[OZELLIKLER]], axis=1)
    for m in modeller:
        # Bu modele ait satirlar.
        u = uzun[uzun["model"] == m]
        # Her hastanin kac kez test bolumune dustugu (indekse gore grup boyutu).
        sayim = u.groupby("indeks").size().reindex(range(len(X)))
        # Her hasta her tekrarda tam bir kez test bolumune duser, sayilar tekrar sayisina esit olmali.
        if not (sayim == tekrar_sayisi).all():
            raise ValueError(f"{m}: her hasta {tekrar_sayisi} kez test bolumune dusmeli")
        # yanlis: tahmin gercek etiketten farkli mi (1.0 ya da 0.0).
        yanlis = (u["tahmin_varsayilan"].values != u["y"].values).astype(float)
        # Hasta basina yanlis sayisi / tekrar sayisi = hata orani (0 ile 1 arasi).
        tablo[f"hata_{m}"] = (pd.Series(yanlis, index=u["indeks"].values)
                              .groupby(level=0).sum() / tekrar_sayisi).reindex(
                                  range(len(X))).values
        # K1 esiginin tahmini varsa onun icin de hata orani hesaplanir.
        if "tahmin_k1" in u.columns:
            yanlis = (u["tahmin_k1"].values != u["y"].values).astype(float)
            tablo[f"k1_hata_{m}"] = (pd.Series(yanlis, index=u["indeks"].values)
                                     .groupby(level=0).sum() / tekrar_sayisi
                                     ).reindex(range(len(X))).values
    return tablo


def hata_ortusmesi(hata, modeller, esik=0.5):
    """Modeller arasi hata ortusmesi (cift cift).

    Bir hasta, o modelin hata orani >= esik ise "cogunlukla yanlis" sayilir (hata_<model> sutunlari). Sutunlar: model_a, model_b, n_a, n_b, ortak, jaccard, ortak_pay_kucuk (ortak / kucuk kume), kappa (iki ikili hata gostergesi arasinda Cohen kappa), spearman (hata oranlari arasinda).
    """
    # satirlar: model cifti basina bir satir.
    satirlar = []
    # Modeller cift cift gezilir, her cift bir kez (b, a'dan sonrakiler).
    for i, a in enumerate(modeller):
        for b in modeller[i + 1:]:
            # ha, hb: iki modelin hata oranlari.
            ha, hb = hata[f"hata_{a}"].values, hata[f"hata_{b}"].values
            # ea, eb: 'cogunlukla yanlis' (oran >= esik) ikili gostergeleri.
            ea, eb = ha >= esik, hb >= esik
            # ortak: ikisinin de cogunlukla yanlis yaptigi hasta sayisi.
            ortak = int(np.sum(ea & eb))
            # birlesim: en az birinin cogunlukla yanlis yaptigi hasta sayisi.
            birlesim = int(np.sum(ea | eb))
            # kucuk: iki kumeden kucugunun boyutu.
            kucuk = min(int(ea.sum()), int(eb.sum()))
            # Spearman: iki modelin hata oranlari arasindaki sira korelasyonu ([0] korelasyon katsayisi, [1] p degeri).
            rho = spearmanr(ha, hb)[0]
            satirlar.append({
                "model_a": a, "model_b": b, "n_a": int(ea.sum()),
                # jaccard = ortak / birlesim. Birlesim bos ise NaN.
                "n_b": int(eb.sum()), "ortak": ortak,
                "jaccard": ortak / birlesim if birlesim else float("nan"),
                # ortak_pay_kucuk = ortak / kucuk. Kucuk bos ise NaN.
                "ortak_pay_kucuk": ortak / kucuk if kucuk else float("nan"),
                # Cohen kappa: iki ikili gostergenin sansa gore duzeltilmis uyumu.
                "kappa": float(cohen_kappa_score(ea, eb)),
                "spearman": float(rho)})
    return pd.DataFrame(satirlar)


# --------------------------------------------------------------------------
# (4) Sentez tablolari
# --------------------------------------------------------------------------
# SONUC sonuc klasorunu, CIKTI sentez tablolarinin yazilacagi yeri gosterir.
SONUC = KOK / "sonuclar"
CIKTI = SONUC / "sentez"

# SENTEZ_MODELLERI: ozet tabloda gorunecek model adlari. Karsilastirma CSV'lerindeki adlarla ayni olmalidir (Turkce karakterli).
SENTEZ_MODELLERI = ["Çoğunluk tabanı", "Lojistik regresyon", "K-NN", "K-Means (K sabit)",
                    "K-Means (K eğitimde)", "Random Forest", "SVM"]
# OLCUTLER: (tablodaki sutun adi, CSV'deki sutun on eki).
OLCUTLER = [("dogruluk", "dogruluk"), ("duyarlilik", "duyarlilik"), ("roc_auc", "roc_auc")]


# Sayiyi sabit haneli metne cevirir. isaret=True ise pozitif sayilarda + isareti de yazilir (fark sutunlari icin).
def virgul(x, hane=4, isaret=False):
    """Sayiyi sabit haneli, ondalik ayirici virgul olan metne cevirir."""
    # Bicim sablonu olusturulur (ornegin isaretli 4 hane icin {:+.4f}).
    bicim = f"{{:{'+' if isaret else ''}.{hane}f}}"
    # Noktayi virgule cevirir (Turkce ondalik yazimi).
    return bicim.format(x).replace(".", ",")


# 'ortalama arti eksi std' bicimli metin uretir.
def ort_std(ort, std):
    return f"{virgul(ort)} ± {virgul(std)}"


# p degeri metni: cok kucukse '<0,001', degilse 3 hane.
def p_metni(p):
    return "<0,001" if p < 0.001 else virgul(p, 3)


# Karsilastirma sonucunu iki sinifa indirger: 'anlamli' (Holm duzeltmesinden sonra) ya da 'fark gosterilemedi'.
def sonuc_metni(s):
    return "anlamlı" if str(s).startswith("anlamlı") else "fark gösterilemedi"


# Model karsilastirma ozet tablosu: her model icin ortalama ve std, K-NN'e gore fark, Holm duzeltmeli p ve sonuc. Veriler sonuclar/karsilastirma altindaki CSV'lerden okunur.
def karsilastirma_tablosu():
    # t: model basina ortalama ve std. set_index('model'): satira model adiyla erisim.
    t = pd.read_csv(SONUC / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    # e: Nadeau-Bengio duzeltmeli eslestirilmis test sonuclari.
    e = pd.read_csv(SONUC / "karsilastirma" / "eslestirilmis_test_tablo.csv")
    # Yalnizca referansi K-NN olan satirlar alinir, (model, metrik) ile aranir.
    e = e[e["referans"] == "K-NN"].set_index(["model", "metrik"])
    satirlar = []
    for m in SENTEZ_MODELLERI:
        # Her model icin bir satir sozlugu.
        r = {"model": m}
        # Uc olcut: ortalama ve std.
        for ad, anahtar in OLCUTLER:
            r[ad] = ort_std(t.loc[m, f"{anahtar}_ort"], t.loc[m, f"{anahtar}_std"])
        # Uc olcut icin K-NN'e gore fark, Holm duzeltmeli p ve sonuc.
        for ad, anahtar in OLCUTLER:
            # K-NN referanstir, kendisiyle karsilastirilmaz.
            if m == "K-NN":
                r[f"{ad}_fark_knn"], r[f"{ad}_holm_p"], r[f"{ad}_sonuc"] = "referans", "", ""
            else:
                x = e.loc[(m, anahtar)]
                # Fark CSV'deki ortalama_fark degerinden, isaretli yazilir.
                r[f"{ad}_fark_knn"] = virgul(x["ortalama_fark"], isaret=True)
                # p_holm: Holm yontemiyle duzeltilmis p. Holm, birden cok karsilastirma yapilinca sahte anlamlilik olasiligini kontrol eden basamakli bir duzeltmedir.
                r[f"{ad}_holm_p"] = p_metni(x["p_holm"])
                r[f"{ad}_sonuc"] = sonuc_metni(x["sonuc"])
        satirlar.append(r)
    return satirlar


# K-NN ve K-Means sadelestirme kontrolu ozet tablosu. Veriler sonuclar/knn ve sonuclar/kmeans altindaki CSV'lerden okunur.
def sadelestirme_tablosu():
    satirlar = []
    # K-NN sadelestirme tablosu.
    k = pd.read_csv(SONUC / "knn" / "sadelestirme_tablo.csv")
    # Yalnizca k=5 tabanli satirlar (ayarsiz K-NN uzerinde sadelestirme etkisi).
    k = k[k["taban"].str.startswith("k=5")]
    for _, x in k.iterrows():
        # 'tam' ile baslayan yontem: sadelestirmesiz referans.
        tam = x["yontem"].startswith("tam")
        satirlar.append({
            "model": "K-NN (k=5, one-hot, ayarsız)", "yapilandirma": x["yontem"],
            "dogruluk": ort_std(x["dogruluk"], x["dogruluk_std"]),
            "duyarlilik": ort_std(x["duyarlilik"], x["duyarlilik_std"]),
            # Referans satirinda fark ve p bos birakilir.
            "dogruluk_fark_tam": "referans" if tam else virgul(x["dogruluk_fark"], isaret=True),
            "p_holm": "" if tam else p_metni(x["dogruluk_p_holm"]),
        })
    # K-Means sadelestirme tablosu.
    m = pd.read_csv(SONUC / "kmeans" / "sadelestirme_tablo.csv")
    for _, x in m.iterrows():
        # dogruluk_fark_ana bos (NaN) ise o satir ana yapilandirmadir, referans.
        ana = pd.isna(x["dogruluk_fark_ana"])
        satirlar.append({
            "model": "K-Means (K=2)", "yapilandirma": x["yapilandirma"],
            "dogruluk": ort_std(x["tahmin_dogruluk"], x["tahmin_dogruluk_std"]),
            "duyarlilik": "",
            "dogruluk_fark_tam": "referans" if ana else virgul(x["dogruluk_fark_ana"], isaret=True),
            "p_holm": "" if ana else p_metni(x["p_Holm"]),
        })
    return satirlar


# Sozluk listesini CSV'ye yazar. newline='' ve lineterminator: her isletim sisteminde ayni satir sonu. utf-8: Turkce karakterler korunur. Sutun adlari ilk sozlugun anahtarlaridir.
def sentez_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(satirlar)


# Dosya adi ve satir listesi eslemesi.
def sentez_uret():
    return {"ozet_tablo.csv": karsilastirma_tablosu(),
            "sadelestirme_ozet_tablo.csv": sadelestirme_tablosu()}


def sentez_tablolarini_yaz():
    """Sentez tablolarini sonuclar/sentez/ altina yazar."""
    # Klasor yoksa olusturulur.
    CIKTI.mkdir(parents=True, exist_ok=True)
    # Her tablo CSV'ye yazilir.
    for ad, satirlar in sentez_uret().items():
        sentez_yaz(CIKTI / ad, satirlar)
        # Yazilan dosyanin proje kokune gore yolu ekrana basilir.
        print("yazildi:", (CIKTI / ad).relative_to(KOK))


# Dosya dogrudan calistirilirsa (python -m kaynak.degerlendirme) sentez tablolari uretilir.
if __name__ == "__main__":
    sentez_tablolarini_yaz()
