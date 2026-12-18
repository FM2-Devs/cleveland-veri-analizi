"""kaynak.degerlendirme testleri: CV ve metrikler, istatistiksel test, esik/hata analizi, sentez tablolari."""
import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from kaynak import degerlendirme as dg
from kaynak import veri
from kaynak.knn import knn_hatti
from kaynak.modeller import lr_hatti, taban_hatti
from kaynak.veri import onisleme_hatti, yukle_veri

KOK = Path(__file__).resolve().parent.parent


# Yardimci: olcekli on isleme ile K-NN modeli (K=5).
# ---- CV ve metrikler, istatistiksel test -------------------------------

def knn_model():
    return Pipeline([("on", onisleme_hatti()),
                     ("knn", KNeighborsClassifier(n_neighbors=5))])


# Degerlendirme sabitleri (tohum, kat sayisi, tekrar, ic kat) beklenen degerlerdedir.
def test_sabitler():
    assert (dg.TOHUM, dg.CV_KAT, dg.CV_TEKRAR, dg.IC_KAT) == (42, 5, 10, 5)


# Metrikler elle hesaplanmis karisiklik matrisinden dogru cikar ve sklearn ile ayni sonucu verir.
def test_metrikler_elle():
    # TN=3, FP=1, FN=2, TP=4
    yg = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    yt = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    m = dg.metrikler(yg, yt)
    assert np.array_equal(m["karisiklik"], [[3, 1], [2, 4]])
    assert m["dogruluk"] == pytest.approx(7 / 10)
    assert m["duyarlilik"] == pytest.approx(4 / 6)   # TP/(TP+FN)
    assert m["ozgulluk"] == pytest.approx(3 / 4)     # TN/(TN+FP)
    assert m["kesinlik"] == pytest.approx(4 / 5)     # TP/(TP+FP)
    assert m["f1"] == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))
    assert m["dengeli_dogruluk"] == pytest.approx((4 / 6 + 3 / 4) / 2)
    assert "roc_auc" not in m
    # sklearn ile capraz kontrol
    assert m["f1"] == pytest.approx(f1_score(yg, yt))
    assert m["kesinlik"] == pytest.approx(precision_score(yg, yt))
    assert m["duyarlilik"] == pytest.approx(recall_score(yg, yt))
    assert m["dogruluk"] == pytest.approx(accuracy_score(yg, yt))
    assert m["dengeli_dogruluk"] == pytest.approx(balanced_accuracy_score(yg, yt))


# Pozitif sinif 'hastalik var' (1) olarak alinir: duyarlilik ve ozgulluk uc durumlarda dogru yonde cikar.
def test_pozitif_sinif_hastalik_var():
    # tum tahminler 1: duyarlilik 1, ozgulluk 0
    m = dg.metrikler([0, 0, 1, 1, 1], [1, 1, 1, 1, 1])
    assert m["duyarlilik"] == 1.0 and m["ozgulluk"] == 0.0
    assert np.array_equal(m["karisiklik"], [[0, 2], [0, 3]])
    # tum tahminler 0: duyarlilik 0, ozgulluk 1, kesinlik payda 0 -> 0
    m = dg.metrikler([0, 0, 1, 1, 1], [0, 0, 0, 0, 0])
    assert m["duyarlilik"] == 0.0 and m["ozgulluk"] == 1.0
    assert m["kesinlik"] == 0.0 and m["f1"] == 0.0


# ROC AUC elle sayilan dogru sirali cift oranina esittir.
def test_roc_auc_elle():
    # pozitif-negatif ciftlerinden 3/4 dogru sirali -> AUC 0.75
    m = dg.metrikler([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8])
    assert m["roc_auc"] == pytest.approx(0.75)


# Ayni tohum ayni capraz dogrulama bolmesini verir, farkli tohum farkli verir, her test bolumu siniflari orantili tasir.
def test_katmanlar_ayni_tohum_ayni_bolme():
    X, y = yukle_veri()
    a = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari().split(X, y)]
    b = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari().split(X, y)]
    assert len(a) == 50
    assert a == b
    c = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari(tohum=7).split(X, y)]
    assert a != c
    assert isinstance(dg.capraz_dogrulama_katmanlari(), RepeatedStratifiedKFold)
    # her test bolumu katmanli: pozitif orani ~ 139/303
    for _, t in dg.capraz_dogrulama_katmanlari().split(X, y):
        assert abs(y.iloc[t].mean() - 139 / 303) < 0.03


# Capraz dogrulama tekrarlanabilir. Metrikler saklanan tahminlerden bagimsiz yeniden hesaplanan degerlerle ayni, ozet tablo ortalama ve ornek standart sapmadir, her hasta her tekrarda tam bir kez test bolumune duser.
def test_capraz_dogrula_tekrarlanabilir_ve_dogru():
    X, y = yukle_veri()
    t1, o1, s1 = dg.capraz_dogrula(knn_model(), X, y, tahminleri_sakla=True)
    t2, o2 = dg.capraz_dogrula(knn_model(), X, y)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(o1, o2)
    assert len(t1) == 50
    assert set(["dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1",
                "dengeli_dogruluk", "roc_auc"]) <= set(o1.index)
    # saklanan tahminlerden metrikler bagimsiz yeniden hesaplanir
    for satir, s in zip(t1.itertuples(), s1):
        assert accuracy_score(s["y_gercek"], s["y_tahmin"]) == pytest.approx(satir.dogruluk)
        assert recall_score(s["y_gercek"], s["y_tahmin"]) == pytest.approx(satir.duyarlilik)
        assert satir.tn + satir.fp + satir.fn + satir.tp == len(s["y_gercek"])
    # ozet = tablo ortalamasi / ornek std
    assert o1.loc["dogruluk", "ortalama"] == pytest.approx(t1["dogruluk"].mean())
    assert o1.loc["dogruluk", "std"] == pytest.approx(t1["dogruluk"].std(ddof=1))
    # her gozlem her tekrarda tam bir kez test bolumunde
    for tekrar in range(10):
        idx = np.concatenate([s["test_indeks"] for s in s1 if s["tekrar"] == tekrar])
        assert sorted(idx) == list(range(303))


# Farkli modeller ayni dis test katmanlarini kullanir, boylece karsilastirma adildir (eslesmis).
def test_ayni_katmanlar_modeller_arasi():
    X, y = yukle_veri()
    _, _, sa = dg.capraz_dogrula(knn_model(), X, y, tahminleri_sakla=True)
    kukla = Pipeline([("on", onisleme_hatti()), ("d", DummyClassifier())])
    _, _, sb = dg.capraz_dogrula(kukla, X, y, tahminleri_sakla=True)
    for a, b in zip(sa, sb):
        assert np.array_equal(a["test_indeks"], b["test_indeks"])


# Cogunluk sinifi tabani, hep ayni sinifi tahmin eder: duyarlilik sifir, ozgulluk bir.
def test_cogunluk_tabani():
    X, y = yukle_veri()
    model = Pipeline([("on", onisleme_hatti()),
                      ("d", DummyClassifier(strategy="most_frequent"))])
    _, ozet = dg.capraz_dogrula(model, X, y)
    assert ozet.loc["dogruluk", "ortalama"] == pytest.approx(164 / 303, abs=0.01)
    assert ozet.loc["duyarlilik", "ortalama"] == 0.0
    assert ozet.loc["ozgulluk", "ortalama"] == 1.0


# Yardimci model: fit ve predict'te gordugu satir indekslerini kaydeder.
class _Gozcu(BaseEstimator, ClassifierMixin):
    """fit ve predict'te gordugu satir indekslerini kaydeder."""
    kayit = []

    def fit(self, X, y):
        _Gozcu.kayit.append(["fit", set(X.index)])
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        _Gozcu.kayit.append(["predict", set(X.index)])
        return np.zeros(len(X), dtype=int)


# Her katmanda model yalnizca egitim satirlariyla egitilir, test satirlari egitimle kesismez ve ikisi birlikte tum veriyi kapsar.
def test_egitim_test_ayrik_fit_yalnizca_egitimde():
    X, y = yukle_veri()
    _Gozcu.kayit = []
    dg.capraz_dogrula(_Gozcu(), X, y)
    kayit = _Gozcu.kayit
    assert len(kayit) == 100
    for (a1, egitim), (a2, test) in zip(kayit[0::2], kayit[1::2]):
        assert a1 == "fit" and a2 == "predict"
        assert egitim.isdisjoint(test)
        assert len(egitim | test) == 303


# Duzeltilmis eslestirilmis t testi (Nadeau-Bengio) elle hesaplanan degerle ayni cikar, siradan t testinden daha muhafazakardir ve isaret simetriktir.
def test_t_testi_elle():
    a = np.array([0.80, 0.82, 0.78, 0.85, 0.81, 0.79])
    b = np.array([0.78, 0.80, 0.79, 0.80, 0.77, 0.78])
    d = a - b
    k = len(d)
    n_e, n_t = 242, 61
    t_el = d.mean() / np.sqrt((1 / k + n_t / n_e) * d.var(ddof=1))
    p_el = 2 * stats.t.sf(abs(t_el), k - 1)
    t, p = dg.eslestirilmis_t_testi(a, b, n_e, n_t)
    assert t == pytest.approx(t_el)
    assert p == pytest.approx(p_el)
    # elle: d = [.02,.02,-.01,.05,.04,.01], ort=0.0216667, var=0.00045667, (1/6 + 61/242)*var = 0.00019122, t = 0.0216667/0.013829 = 1.5668, p = 0.1779
    assert t == pytest.approx(1.5668, abs=1e-3)
    assert p == pytest.approx(0.1779, abs=1e-3)
    # duzeltme siradan t-testinden daha muhafazakar
    t_basit, p_basit = stats.ttest_rel(a, b)
    assert abs(t) < abs(t_basit) and p > p_basit
    # isaret ve simetri
    t2, p2 = dg.eslestirilmis_t_testi(b, a, n_e, n_t)
    assert t2 == pytest.approx(-t) and p2 == pytest.approx(p)


# T testinin ozel durumlari: fark sifirsa p=1, tek katmanda hata verir.
def test_t_testi_ozel_durumlar():
    assert dg.eslestirilmis_t_testi([1, 2, 3], [1, 2, 3], 10, 5) == (0.0, 1.0)
    with pytest.raises(ValueError):
        dg.eslestirilmis_t_testi([1], [2], 10, 5)


# Ic ice capraz dogrulama: secilen parametre izgara icindendir, tekrar ayni sonucu verir.
def test_ic_ice_capraz_dogrula():
    X, y = yukle_veri()
    katman = dg.capraz_dogrulama_katmanlari(tekrar=1)
    izgara = {"knn__n_neighbors": [1, 5, 15]}
    t, o, sec = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    assert len(t) == 5 and len(sec) == 5
    for s in sec:
        assert s["parametreler"]["knn__n_neighbors"] in (1, 5, 15)
    t2, _, sec2 = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    pd.testing.assert_frame_equal(t, t2)
    assert [s["parametreler"] for s in sec] == [s["parametreler"] for s in sec2]


# Ic ice secim dis test bolumune bakmaz: dis test etiketleri bozulsa da secilen parametre ve ic skor degismez.
def test_ic_ice_secim_dis_test_bolumune_bakmaz():
    """Dis test etiketlerini bozmak secilen parametreyi degistirmemeli."""
    X, y = yukle_veri()
    katman = dg.capraz_dogrulama_katmanlari(tekrar=1)
    izgara = {"knn__n_neighbors": [1, 5, 15, 31]}
    _, _, sec = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    bolmeler = list(katman.split(X, y))

    class Sabit:  # etiketler degisse de ayni bolmeleri verir
        cvargs = katman.cvargs

        def split(self, X, y=None):
            return iter(bolmeler)

    y_bozuk = y.copy()
    y_bozuk.iloc[bolmeler[0][1]] = 1 - y_bozuk.iloc[bolmeler[0][1]]
    # ilk katmanin dis test etiketleri degisti, secim ayni olmali
    _, _, sec_b = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y_bozuk, katmanlar=Sabit())
    assert sec[0]["parametreler"] == sec_b[0]["parametreler"]
    assert sec[0]["ic_skor"] == sec_b[0]["ic_skor"]


# ---- Dis katman eslesmesi ----------------------------------------------

# Hizli testler icin kucuk capraz dogrulama (3 kat, 1 tekrar, sabit tohum).
def _kucuk_cv():
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=dg.TOHUM)


# Yardimci: modelin kucuk capraz dogrulama sonuc tablosunu verir.
def _tablo(model, X, y):
    t, _ = dg.capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    return t


# Dis katman eslesmesi dogrulayicisi: satir sayisi, sira, kat etiketi, test boyutu ve gercek pozitif sayisi uyumsuzlugunu yakalar.
def test_dis_katman_eslesmesi_dogrulayici(xy):
    X, y = xy
    a = _tablo(lr_hatti(), X, y)
    b = _tablo(taban_hatti(), X, y)
    n = dg.dis_katman_eslesmesi_dogrula({"a": a, "b": b}, katman_sayisi=3)
    assert n == pytest.approx(len(X) / 3, abs=1.0)
    # satir sayisi uyumsuz
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": b.iloc[:2]},
                                     katman_sayisi=3)
    # tekrar/kat sirasi uyumsuz
    karisik = b.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": karisik}, katman_sayisi=3)
    # kat etiketi uyumsuz
    kat = b.copy()
    kat.loc[0, "kat"] = 2
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": kat}, katman_sayisi=3)
    # test boyutu uyumsuz
    boyut = b.copy()
    boyut.loc[1, "tn"] += 1
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": boyut}, katman_sayisi=3)
    # gercek pozitif sayisi uyumsuz (boyut ayni)
    poz = b.copy()
    poz.loc[1, "tn"] += 1
    poz.loc[1, "tp"] -= 1
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": poz}, katman_sayisi=3)


# Daha once kaydedilmis K-NN ve K-Means tablolari ayni dis katmanlari kullanir (dosyalar yoksa atlanir).
def test_hazir_knn_kmeans_tablolari_ayni_dis_katmanlarda():
    kok = veri.KOK / "sonuclar"
    adlar = {"knn": kok / "knn" / "ic_ice_tablo.csv",
             "kmeans": kok / "kmeans" / "ic_ice_tablo.csv",
             "kmeans_egitim": kok / "kmeans" / "ic_ice_tablo_k_egitimde.csv"}
    if not all(p.exists() for p in adlar.values()):
        pytest.skip("hazir sonuc tablolari yok")
    tablolar = {k: pd.read_csv(p) for k, p in adlar.items()}
    n = dg.dis_katman_eslesmesi_dogrula(tablolar)
    assert 60 < n < 61
    # katman uretecinden bagimsiz dogrulama
    X, y = veri.yukle_veri()
    boyutlar = [len(te) for _, te in
                dg.capraz_dogrulama_katmanlari().split(X, y)]
    for t in tablolar.values():
        assert list(t[["tn", "fp", "fn", "tp"]].sum(axis=1)) == boyutlar


# ---- Esik ve hata analizi ----------------------------------------------

# Elle hesaplanmis esik testleri icin kucuk skor ve etiket listeleri.
SKOR = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
ETIKET = [0, 0, 1, 0, 0, 1, 1, 1]


# Veri yuklemesi modul basina bir kez yapilir.
@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


# K-NN dis katman esik tahmini bir kez hesaplanir ve ilgili testlerde paylasilir.
@pytest.fixture(scope="module")
def knn_sonuc(xy):
    X, y = xy
    return dg.dis_katman_esik_tahmini("knn", X, y, n_is=4)


# ---- esik secici: elle hesaplanmis ----------------------------------------
# Esik egrisi (duyarlilik, ozgulluk, FN, FP) elle hesaplanmis degerlerle ayni cikar.
def test_esik_egrisi_elle():
    esik, duy, ozg, fn, fp = dg.esik_egrisi(SKOR, ETIKET)
    assert list(esik) == SKOR
    # P=4 (0,3 0,7 0,8 0,9), N=4 (0,1 0,2 0,4 0,6)
    assert np.allclose(duy, [1, 1, 1, .75, .75, .75, .5, .25])
    assert np.allclose(ozg, [0, .25, .5, .5, .75, 1, 1, 1])
    assert list(fn) == [0, 0, 0, 1, 1, 1, 2, 3]
    assert list(fp) == [4, 3, 2, 2, 1, 0, 0, 0]


# Esik secim kurallari k1 (duyarlilik hedefi) ve k2 (Youden J) elle hesaplanan esigi verir.
def test_k1_k2_elle():
    assert dg.esik_sec(SKOR, ETIKET, "k1") == 0.3          # sens >= 0,80 -> yalniz 1,0
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=0.75) == 0.7
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=0.5) == 0.8
    assert dg.esik_sec(SKOR, ETIKET, "k2") == 0.7          # J = 0,75 en buyuk
    assert dg.HEDEF_DUYARLILIK == 0.80


# Maliyet tabanli esik kurallari (c1, c2, c5) elle hesaplanan esigi verir, esitlikte en yuksek esik secilir.
def test_maliyet_kurallari_elle():
    # c1: 0,7 -> maliyet 1 (en az), c2: 0,7 ve 0,3 esit (2), en yuksek esik: 0,7, c5: 0,3 -> 2, 0,7 -> 5
    assert dg.esik_sec(SKOR, ETIKET, "c1") == 0.7
    assert dg.esik_sec(SKOR, ETIKET, "c2") == 0.7
    assert dg.esik_sec(SKOR, ETIKET, "c5") == 0.3


# Duyarlilik hedefi hic saglanamiyorsa en dusuk esik secilir.
def test_hedef_hic_saglanmiyorsa_en_dusuk_esik():
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=1.01) == 0.1


# Veride tek sinif varsa esik secimi acik bir hata verir.
def test_tek_sinif_hata_verir():
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2, 0.3], [0, 0, 0], "k1")
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2, 0.3], [1, 1, 1], "k2")


# Uzunluk uyumsuzlugu, eksik deger (nan) ve bilinmeyen kural adi hata verir.
def test_gecersiz_girdiler():
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2], [0, 1, 1], "k1")
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, np.nan], [0, 1], "k1")
    with pytest.raises(ValueError):
        dg.esik_sec(SKOR, ETIKET, "k9")


# Tum skorlar esitse tek aday esik vardir ve her kural onu secer.
def test_tum_skorlar_esit():
    # tek aday esik: herkes pozitif tahmin edilir
    for kural in dg.KURALLAR:
        assert dg.esik_sec([0.4] * 6, [0, 1, 0, 1, 1, 0], kural) == 0.4


# K-NN gibi kaba (1/K katli) skorlarda esik sayisi azdir ve duyarlilik hedefin ustunde kalabilir.
def test_knn_kaba_skorlar():
    # K=5 benzeri 1/K katlari: yalnizca 6 olasi deger
    skor = [0.0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 1.0, 1.0, 0.6]
    y = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1]
    esik, duy, ozg, fn, fp = dg.esik_egrisi(skor, y)
    assert len(esik) == 6
    # pozitifler (7): 0,4 0,6 0,6 0,8 0,8 1,0 1,0 , esik 0,6 -> tp 6 = 0,857
    assert dg.esik_sec(skor, y, "k1") == 0.6
    assert duy[list(esik).index(0.6)] == pytest.approx(6 / 7)
    # kaba skorda duyarlilik hedefin cok ustunde kalabilir (0,857 > 0,80)
    assert dg.esik_sec(skor, y, "k1") == dg.esik_sec(skor, y, "k1", hedef=0.857)


# Esik secimi, skorun artan donusumunden etkilenmez (yalnizca siralama onemlidir).
def test_kural_siralama_degismezligi():
    # esik secimi skorun artan donusumuyle ayni tahminleri verir
    skor = np.array(SKOR)
    for kural in ["k1", "k2", "c2"]:
        e1 = dg.esik_sec(skor, ETIKET, kural)
        e2 = dg.esik_sec(3 * skor + 5, ETIKET, kural)
        assert np.array_equal(skor >= e1, (3 * skor + 5) >= e2)


# ---- dis katman eslesmesi ve varsayilanin yeniden uretilmesi ---------------
# Dis katman esik tablolari ayni katmanlarda, varsayilan esik hazir tabloyu birebir yeniden uretir.
def test_dis_katman_eslesmesi_knn(knn_sonuc):
    ref = pd.read_csv(veri.KOK / "sonuclar" / "knn" / "ic_ice_tablo.csv")
    k1 = dg.esik_tablosu(knn_sonuc, "k1")
    k2 = dg.esik_tablosu(knn_sonuc, "k2")
    vs = dg.esik_tablosu(knn_sonuc, "varsayilan")
    assert list(k1.columns[:2]) == ["tekrar", "kat"] and len(k1) == 50
    n_test = dg.dis_katman_eslesmesi_dogrula({"ref": ref, "k1": k1, "k2": k2, "vs": vs})
    assert n_test == pytest.approx(303 / 5, abs=0.5)
    # ayni parametrelerle varsayilan tahmin, hazir tabloyu birebir yeniden uretir
    assert (vs[["tn", "fp", "fn", "tp"]].values
            == ref[["tn", "fp", "fn", "tp"]].values).all()
    # test indeksleri capraz dogrulama katmanlariyla ayni
    X, y = veri.yukle_veri()
    for s, (_, test) in zip(knn_sonuc, dg.capraz_dogrulama_katmanlari().split(X, y)):
        assert np.array_equal(s["test_indeks"], test)


# Her hasta her tekrarda tam bir kez test bolumune duser, hata orani tekrar sayisinin katlaridir.
def test_her_hasta_on_kez_test_bolumune_duser(knn_sonuc, xy):
    X, y = xy
    uzun = dg.uzun_tahmin_tablosu(knn_sonuc, "knn")
    assert (uzun.groupby("indeks").size() == 10).all()
    assert uzun.groupby("indeks")["y"].nunique().max() == 1
    hata = dg.hasta_hata_tablosu(uzun, X, y)
    assert len(hata) == 303
    assert np.allclose(hata["hata_knn"] * 10, np.round(hata["hata_knn"] * 10))
    assert hata["hata_knn"].between(0, 1).all()


# Ayni tohum ve ayni katman icin tekrarlanan cagri birebir ayni esik ve skorlari verir.
def test_tohum_sabit_ayni_cagri_ayni_sonuc(xy):
    X, y = xy
    kat = dg.capraz_dogrulama_katmanlari()
    e, t = next(iter(kat.split(X, y)))
    m = knn_hatti(k=7, metrik="manhattan")
    a = dg.katman_isle(m, X, y, e, t)
    b = dg.katman_isle(m, X, y, e, t)
    assert a["esikler"] == b["esikler"]
    assert np.array_equal(a["oof_skor"], b["oof_skor"])
    assert np.array_equal(a["skor"], b["skor"])
    assert dg.TOHUM == 42 and dg.IC_KAT == 5


# ---- sizinti testleri (kendini dogrulamayan degil: mutasyonla sinandi) ------
# Yardimci: verilen satirlarin ozellik ve etiketlerini bozar (sizinti testleri icin).
def _bozulmus(X, y, indeks, seed=0):
    """Verilen satirlarin ozelliklerini ve etiketlerini bozar."""
    rng = np.random.RandomState(seed)
    Xb, yb = X.copy(), np.asarray(y).copy()
    Xb.iloc[indeks, :] = X.iloc[rng.permutation(len(X))[:len(indeks)]].values
    yb[indeks] = 1 - yb[indeks]
    Xb.iloc[indeks, Xb.columns.get_loc("age")] = 999.0
    return Xb, yb


# Dis test satirlari bozulunca esik ve model degismez (test verisi ogrenmeyi etkilemez), ama dis test skorlari degisir (test anlamli).
@pytest.mark.parametrize("ad, model", [
    ("lr", lr_hatti(alpha=1.0)),
    ("knn", knn_hatti(k=9, metrik="manhattan")),
])
def test_dis_test_bozulunca_esik_ve_model_degismez(xy, ad, model, monkeypatch):
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(dg.capraz_dogrulama_katmanlari().split(X, y)))
    # Pipeline.fit sarilir: katman_isle imzasi degismeden nihai (dis egitimde fit edilen) model yakalanir.
    kayit = []
    asil_fit = Pipeline.fit

    def kayitli_fit(self, X_, y_=None, **kw):
        sonuc = asil_fit(self, X_, y_, **kw)
        kayit.append(self)
        return sonuc
    monkeypatch.setattr(Pipeline, "fit", kayitli_fit)
    ref = dg.katman_isle(model, X, y, e, t)
    ref_model = [m for m in kayit if "on" in m.named_steps][-1]
    kayit.clear()
    Xb, yb = _bozulmus(X, y, t)
    bozuk = dg.katman_isle(model, Xb, yb, e, t)
    bozuk_model = [m for m in kayit if "on" in m.named_steps][-1]
    assert bozuk["esikler"] == ref["esikler"]
    assert np.array_equal(bozuk["oof_skor"], ref["oof_skor"])
    # Nihai modelin dis egitim satirlarindaki skorlari (ve LR katsayilari) degismez: model dis testten ogrenmez.
    assert np.array_equal(ref_model.predict_proba(X.iloc[e]), bozuk_model.predict_proba(X.iloc[e]))
    if ad == "lr":
        assert np.array_equal(ref_model.named_steps["model"].coef_, bozuk_model.named_steps["model"].coef_)
    # bozuk test satirlari tahmini degistirir (test bos degil)
    assert not np.array_equal(bozuk["skor"], ref["skor"])


# Duyarlilik kontrolu: egitim satirlari bozulunca esik ve model degisir, yani sizinti testi gercekten isler.
@pytest.mark.parametrize("model", [lr_hatti(alpha=1.0),
                                   knn_hatti(k=9, metrik="manhattan")])
def test_egitim_bozulunca_esik_ve_model_degisir(xy, model):
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(dg.capraz_dogrulama_katmanlari().split(X, y)))
    ref = dg.katman_isle(model, X, y, e, t)
    Xb, yb = _bozulmus(X, y, e[:60])
    bozuk = dg.katman_isle(model, Xb, yb, e, t)
    assert not np.array_equal(bozuk["oof_skor"], ref["oof_skor"])
    assert bozuk["esikler"] != ref["esikler"]
    assert not np.array_equal(bozuk["skor"], ref["skor"])


# Dis test etiketi esik seciminde kullanilmaz, yalnizca gercek etiket olarak raporlanir.
def test_dis_test_etiketi_yalnizca_gercek_etiket_olarak_doner(xy):
    # y_gercek dis test etiketidir, esik seciminde kullanilmaz, yalnizca raporlanir
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(dg.capraz_dogrulama_katmanlari().split(X, y)))
    m = knn_hatti(k=9, metrik="manhattan")
    ref = dg.katman_isle(m, X, y, e, t)
    yb = y.copy()
    yb[t] = 1 - yb[t]
    bozuk = dg.katman_isle(m, X, yb, e, t)
    assert np.array_equal(bozuk["y_gercek"], 1 - ref["y_gercek"])
    assert bozuk["esikler"] == ref["esikler"]
    assert np.array_equal(bozuk["skor"], ref["skor"])


# ---- hasta hata tablosu ve ortusme: elle ----------------------------------
# Yardimci: elle kurulmus kucuk uzun biciminde tahmin tablosu (2 model, 4 hasta, 2 tekrar).
def _kucuk_uzun():
    # 4 hasta, 2 tekrar, iki model, y = [1, 1, 0, 0]
    satir = []
    # model a: hasta0 iki kez yanlis, hasta1 bir kez, hasta2 dogru, hasta3 iki kez yanlis
    tah_a = {0: [0, 0], 1: [0, 1], 2: [0, 0], 3: [1, 1]}
    tah_b = {0: [0, 0], 1: [1, 1], 2: [1, 0], 3: [0, 0]}
    yy = {0: 1, 1: 1, 2: 0, 3: 0}
    for m, tah in (("a", tah_a), ("b", tah_b)):
        for i in range(4):
            for r in range(2):
                satir.append({"model": m, "tekrar": r, "kat": 0, "indeks": i,
                              "y": yy[i], "skor": 0.0,
                              "tahmin_varsayilan": tah[i][r],
                              "tahmin_k1": 1})
    return pd.DataFrame(satir)


# Hasta bazli hata orani ve iki modelin hata ortusmesi (Jaccard) elle hesaplanan degerlerle ayni cikar.
def test_hasta_hata_tablosu_ve_ortusme_elle():
    X = pd.DataFrame(np.zeros((4, 13)), columns=veri.OZELLIKLER)
    y = np.array([1, 1, 0, 0])
    h = dg.hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=2)
    assert list(h["hata_a"]) == [1.0, 0.5, 0.0, 1.0]
    assert list(h["hata_b"]) == [1.0, 0.0, 0.5, 0.0]
    assert list(h["k1_hata_a"]) == [0.0, 0.0, 1.0, 1.0]
    o = dg.hata_ortusmesi(h, ["a", "b"], esik=0.5).iloc[0]
    # a: {0,1,3}, b: {0,2}, ortak {0}, birlesim {0,1,2,3}
    assert (o.n_a, o.n_b, o.ortak) == (3, 2, 1)
    assert o.jaccard == pytest.approx(1 / 4)
    assert o.ortak_pay_kucuk == pytest.approx(1 / 2)
    with pytest.raises(ValueError):
        dg.hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=3)


# ---- Sentez tablolari ve ozet.md ---------------------------------------

# Sentez dosyalari (ozet tablolari ve ozet.md) ve denetlenen yasak ifade listeleri.
SENTEZ = KOK / "sonuclar" / "sentez"
OZET = SENTEZ / "ozet.md"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
SUREC_IFADELERI = ["aj" + "an", "ür" + "etici", "den" + "etçi", "görev " + "kartı", "bulgu " + "numarası", "/ho" + "me/", "Cla" + "ude"]
BUYUK_HARFLI = ["GE" + "ÇER", "GE" + "ÇMEZ"]


# Yardimci: CSV dosyasini satir sozlukleri olarak okur.
def _oku_csv(yol):
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Yardimci: satir sozluklerini CSV metnine cevirir.
def _csv_metni(satirlar):
    tampon = io.StringIO()
    w = csv.DictWriter(tampon, fieldnames=list(satirlar[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(satirlar)
    return tampon.getvalue()


# Yardimci: ilk hucresi verilen parcayi iceren Markdown tablosunun veri satirlarini cikarir.
def _tablo_satirlari(metin, baslik_parcasi):
    """Ilk hucresi baslik_parcasi'ni iceren ilk tablonun veri satirlari (hucre listesi)."""
    satirlar, ictedir = [], False
    for s in metin.splitlines():
        if s.startswith("|"):
            hucreler = [h.strip() for h in s.strip().strip("|").split("|")]
            if not ictedir and baslik_parcasi in s and not set(s) <= set("|-: "):
                ictedir = True
                continue
            if ictedir and not set(s) <= set("|-: "):
                satirlar.append(hucreler)
        elif ictedir:
            break
    return satirlar


# Sentez betigi kayitli CSV dosyalariyla birebir ayni ciktiyi uretir (tekrar uretilebilirlik).
@pytest.mark.parametrize("ad", ["ozet_tablo.csv", "sadelestirme_ozet_tablo.csv"])
def test_betik_kayitli_csv_ile_ayni(ad):
    uretilen = _csv_metni(dg.sentez_uret()[ad])
    assert uretilen == (SENTEZ / ad).read_text(encoding="utf-8")


# Kaynak kodlarinda mutlak yol bulunmaz.
def test_kaynak_mutlak_yol_icermez():
    for yol in (KOK / "kaynak").glob("*.py"):
        assert "/ho" + "me/" not in yol.read_text(encoding="utf-8"), yol.name


# Ozet metnindeki karsilastirma tablosu CSV satirlariyla ayni.
def test_ozet_karsilastirma_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    ana = _tablo_satirlari(metin, "| Model | Doğruluk | Duyarlılık | ROC AUC |")
    assert len(ana) == len(csv_satirlari) == 7
    for h, c in zip(ana, csv_satirlari):
        assert h == [c["model"], c["dogruluk"], c["duyarlilik"], c["roc_auc"]]


# Ozet metnindeki fark tablosu (Holm duzeltmeli p) CSV satirlariyla ayni.
def test_ozet_fark_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    fark = _tablo_satirlari(metin, "Doğruluk farkı (Holm p, sonuç)")
    assert len(fark) == len(csv_satirlari)

    def hucre(c, a):
        if c[f"{a}_fark_knn"] == "referans":
            return "referans"
        return f"{c[a + '_fark_knn']} (Holm p {c[a + '_holm_p']}), {c[a + '_sonuc']}"

    for h, c in zip(fark, csv_satirlari):
        assert h == [c["model"], hucre(c, "dogruluk"), hucre(c, "duyarlilik"), hucre(c, "roc_auc")]


# Ozet metnindeki sadelestirme tablosu CSV satirlariyla ayni.
def test_ozet_sadelestirme_tablosu_csv_satirlariyla_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = {(c["model"], c["yapilandirma"]): c for c in _oku_csv(SENTEZ / "sadelestirme_ozet_tablo.csv")}
    satirlar = _tablo_satirlari(metin, "| Model | Yapılandırma | Doğruluk |")
    assert len(satirlar) >= 8
    for model, yap, dogruluk, fark, p in satirlar:
        c = csv_satirlari[(model, yap)]
        assert dogruluk == c["dogruluk"]
        assert fark == c["dogruluk_fark_tam"]
        assert p == (c["p_holm"] or "-")


# Ozet tablosundaki ortalamalar kaynak karsilastirma CSV'sindeki degerlerin yuvarlanmis halidir.
def test_csv_degerleri_kaynak_csv_ile_tutar():
    """Tablodaki ortalamalar kaynak csv'deki sayinin 4 haneye yuvarlanmis halidir."""
    import pandas as pd
    kaynak = pd.read_csv(KOK / "sonuclar" / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    for c in _oku_csv(SENTEZ / "ozet_tablo.csv"):
        ort = float(c["dogruluk"].split(" ± ")[0].replace(",", "."))
        assert abs(ort - kaynak.loc[c["model"], "dogruluk_ort"]) < 5e-5


# Ozet metninde yasak karakter ve noktali virgul yoktur.
def test_ozet_yasak_karakter_ve_noktali_virgul_yok():
    metin = OZET.read_text(encoding="utf-8")
    assert not [ch for ch in YASAK_KARAKTER if ch in metin]
    assert ";" not in metin


# Ozet metni yalnizca sonuclari anlatir, ic calisma notlari ve numaralari icermez.
def test_ozet_surec_ifadesi_ve_bulgu_numarasi_yok():
    metin = OZET.read_text(encoding="utf-8")
    govde = metin.lower().replace("doktor yerine geçmez", "")
    for ifade in SUREC_IFADELERI:
        assert ifade.lower() not in govde, ifade
    for ifade in BUYUK_HARFLI:
        assert re.search(rf"\b{ifade}\b", metin) is None, ifade
    assert re.search(r"\bB-\d+", metin) is None


# 'Esdeger' sozcugu yalnizca olumsuz baglamda kullanilir (esdegerlik iddia edilmez).
def test_esdeger_yalnizca_olumsuz_baglamda():
    metin = OZET.read_text(encoding="utf-8")
    for satir in metin.splitlines():
        for cumle in re.split(r"(?<=[.!?])\s+", satir):
            if re.search(r"eşdeğer", cumle, flags=re.IGNORECASE):
                assert re.search(r"değil|denmez|gelmez", cumle), cumle


# Ozet metni zorunlu basliklari, tibbi uyariyi ve temel ifadeleri icerir.
def test_ozet_zorunlu_icerik():
    metin = OZET.read_text(encoding="utf-8")
    for baslik in ["## Özet", "## Hocanın üç sorusuna cevap", "## K-NN artı/eksi tablosu", "## K-Means artı/eksi tablosu",
                   "## Karşılaştırma özeti", "## Eşik ve hata analizinden çıkanlar", "## Sınırlamalar",
                   "## Sonuç ve öneri", "## Panel ve sunum için devir notları"]:
        assert baslik in metin, baslik
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    assert "Panelde K-Means yoktur" in metin
    assert "Bu K-NN'e özgü bir eksi değildir" in metin
    # ilk sayfada: uc soru cevabi (Ozet'ten once degil, ama ilk 60 satirda)
    assert metin.index("### 3. Özellik sadeleştirme") < len(metin) * 0.4


# Kesin hukum bildiren kaliplar kullanilmaz, sonuclar 'gosterilemedi' biciminde yazilir (kanit yoklugu kesin yokluk degildir).
def test_kesin_olumsuz_kaliplar_yok():
    """Kesin hukum cumleleri (ozellikle K-NN avantaji ve sadelestirme) 'gosterilemedi' biciminde yazilir."""
    metin = OZET.read_text(encoding="utf-8")
    for kalip in ["avantajı yoktur", "Ölçülen sonuç: hayır", "gerekli değildir", "gerektirmiyor", "gerek yok",
                  "Hız avantajı da ölçülemedi", "anlamlı kazanç yok", "avantajlı değildir"]:
        assert kalip not in metin, kalip
    assert "kazanç gösterilemedi" in metin
    assert "Hız avantajı gösterilemedi" in metin
    assert "Kalibrasyon sapması en küçük" in metin
