"""kaynak.hata_analizi testleri: esik secici, sizinti, katman eslesmesi, tohum."""
import numpy as np
import pandas as pd
import pytest

from kaynak import veri
from kaynak.degerlendirme import (IC_KAT, TOHUM, capraz_dogrulama_katmanlari)
from kaynak.hata_analizi import (HEDEF_DUYARLILIK, KURALLAR, VARSAYILAN_ESIK,
                                 dis_katman_esik_tahmini, esik_egrisi,
                                 esik_sec, esik_tablosu, hasta_hata_tablosu,
                                 hata_ortusmesi, katman_isle, model_kur,
                                 secilen_parametreleri_oku,
                                 uzun_tahmin_tablosu)
from kaynak.knn import knn_hatti
from kaynak.modeller import dis_katman_eslesmesi_dogrula, lr_hatti

SKOR = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
ETIKET = [0, 0, 1, 0, 0, 1, 1, 1]


@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


@pytest.fixture(scope="module")
def knn_sonuc(xy):
    X, y = xy
    return dis_katman_esik_tahmini("knn", X, y, n_is=4)


# ---- esik secici: elle hesaplanmis ----------------------------------------
def test_esik_egrisi_elle():
    esik, duy, ozg, fn, fp = esik_egrisi(SKOR, ETIKET)
    assert list(esik) == SKOR
    # P=4 (0,3 0,7 0,8 0,9), N=4 (0,1 0,2 0,4 0,6)
    assert np.allclose(duy, [1, 1, 1, .75, .75, .75, .5, .25])
    assert np.allclose(ozg, [0, .25, .5, .5, .75, 1, 1, 1])
    assert list(fn) == [0, 0, 0, 1, 1, 1, 2, 3]
    assert list(fp) == [4, 3, 2, 2, 1, 0, 0, 0]


def test_k1_k2_elle():
    assert esik_sec(SKOR, ETIKET, "k1") == 0.3          # sens >= 0,80 -> yalniz 1,0
    assert esik_sec(SKOR, ETIKET, "k1", hedef=0.75) == 0.7
    assert esik_sec(SKOR, ETIKET, "k1", hedef=0.5) == 0.8
    assert esik_sec(SKOR, ETIKET, "k2") == 0.7          # J = 0,75 en buyuk
    assert HEDEF_DUYARLILIK == 0.80


def test_maliyet_kurallari_elle():
    # c1: 0,7 -> maliyet 1 (en az); c2: 0,7 ve 0,3 esit (2), en yuksek esik: 0,7;
    # c5: 0,3 -> 2, 0,7 -> 5
    assert esik_sec(SKOR, ETIKET, "c1") == 0.7
    assert esik_sec(SKOR, ETIKET, "c2") == 0.7
    assert esik_sec(SKOR, ETIKET, "c5") == 0.3


def test_hedef_hic_saglanmiyorsa_en_dusuk_esik():
    assert esik_sec(SKOR, ETIKET, "k1", hedef=1.01) == 0.1


def test_tek_sinif_hata_verir():
    with pytest.raises(ValueError):
        esik_sec([0.1, 0.2, 0.3], [0, 0, 0], "k1")
    with pytest.raises(ValueError):
        esik_sec([0.1, 0.2, 0.3], [1, 1, 1], "k2")


def test_gecersiz_girdiler():
    with pytest.raises(ValueError):
        esik_sec([0.1, 0.2], [0, 1, 1], "k1")
    with pytest.raises(ValueError):
        esik_sec([0.1, np.nan], [0, 1], "k1")
    with pytest.raises(ValueError):
        esik_sec(SKOR, ETIKET, "k9")


def test_tum_skorlar_esit():
    # tek aday esik: herkes pozitif tahmin edilir
    for kural in KURALLAR:
        assert esik_sec([0.4] * 6, [0, 1, 0, 1, 1, 0], kural) == 0.4


def test_knn_kaba_skorlar():
    # K=5 benzeri 1/K katlari: yalnizca 6 olasi deger
    skor = [0.0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 1.0, 1.0, 0.6]
    y = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1]
    esik, duy, ozg, fn, fp = esik_egrisi(skor, y)
    assert len(esik) == 6
    # pozitifler (7): 0,4 0,6 0,6 0,8 0,8 1,0 1,0 ; esik 0,6 -> tp 6 = 0,857
    assert esik_sec(skor, y, "k1") == 0.6
    assert duy[list(esik).index(0.6)] == pytest.approx(6 / 7)
    # kaba skorda duyarlilik hedefin cok ustunde kalabilir (0,857 > 0,80)
    assert esik_sec(skor, y, "k1") == esik_sec(skor, y, "k1", hedef=0.857)


def test_kural_siralama_degismezligi():
    # esik secimi skorun artan donusumuyle ayni tahminleri verir
    skor = np.array(SKOR)
    for kural in ["k1", "k2", "c2"]:
        e1 = esik_sec(skor, ETIKET, kural)
        e2 = esik_sec(3 * skor + 5, ETIKET, kural)
        assert np.array_equal(skor >= e1, (3 * skor + 5) >= e2)


# ---- parametre gunlugu ----------------------------------------------------
def test_parametre_gunlugu_okunur_ve_model_kurulur():
    for ad in ["lr", "svm", "rf", "knn"]:
        g = secilen_parametreleri_oku(ad)
        assert len(g) == 50
        assert set(g) == {(t, k) for t in range(10) for k in range(5)}
        for p in g.values():
            m = model_kur(ad, p)
            assert [a for a, _ in m.steps][0] == "on"
    # bilinen satirlar
    assert secilen_parametreleri_oku("svm")[(0, 0)]["kernel"] == "linear"
    assert secilen_parametreleri_oku("svm")[(0, 0)]["gamma"] is None
    m = model_kur("knn", secilen_parametreleri_oku("knn")[(0, 0)])
    assert m["knn"].n_neighbors == 5 and m["knn"].metric == "manhattan"
    # sinirsiz max_depth bos hucredir (None); sayisal olan tamsayi okunur
    rf = secilen_parametreleri_oku("rf")
    assert all(p["max_depth"] is None or isinstance(p["max_depth"], int)
               for p in rf.values())
    assert rf[(0, 0)]["max_depth"] == 2
    assert model_kur("rf", {**rf[(0, 0)], "max_depth": None})["model"].max_depth is None


# ---- dis katman eslesmesi ve varsayilanin yeniden uretilmesi ---------------
def test_dis_katman_eslesmesi_knn(knn_sonuc):
    ref = pd.read_csv(veri.KOK / "sonuclar" / "knn" / "ic_ice_tablo.csv")
    k1 = esik_tablosu(knn_sonuc, "k1")
    k2 = esik_tablosu(knn_sonuc, "k2")
    vs = esik_tablosu(knn_sonuc, "varsayilan")
    assert list(k1.columns[:2]) == ["tekrar", "kat"] and len(k1) == 50
    n_test = dis_katman_eslesmesi_dogrula({"ref": ref, "k1": k1, "k2": k2, "vs": vs})
    assert n_test == pytest.approx(303 / 5, abs=0.5)
    # ayni parametrelerle varsayilan tahmin, hazir tabloyu birebir yeniden uretir
    assert (vs[["tn", "fp", "fn", "tp"]].values
            == ref[["tn", "fp", "fn", "tp"]].values).all()
    # test indeksleri capraz dogrulama katmanlariyla ayni
    X, y = veri.yukle_veri()
    for s, (_, test) in zip(knn_sonuc, capraz_dogrulama_katmanlari().split(X, y)):
        assert np.array_equal(s["test_indeks"], test)


def test_her_hasta_on_kez_test_bolumune_duser(knn_sonuc, xy):
    X, y = xy
    uzun = uzun_tahmin_tablosu(knn_sonuc, "knn")
    assert (uzun.groupby("indeks").size() == 10).all()
    assert uzun.groupby("indeks")["y"].nunique().max() == 1
    hata = hasta_hata_tablosu(uzun, X, y)
    assert len(hata) == 303
    assert np.allclose(hata["hata_knn"] * 10, np.round(hata["hata_knn"] * 10))
    assert hata["hata_knn"].between(0, 1).all()


def test_tohum_sabit_ayni_cagri_ayni_sonuc(xy):
    X, y = xy
    kat = capraz_dogrulama_katmanlari()
    e, t = next(iter(kat.split(X, y)))
    m = knn_hatti(k=7, metrik="manhattan")
    a = katman_isle(m, X, y, e, t)
    b = katman_isle(m, X, y, e, t)
    assert a["esikler"] == b["esikler"]
    assert np.array_equal(a["oof_skor"], b["oof_skor"])
    assert np.array_equal(a["skor"], b["skor"])
    assert TOHUM == 42 and IC_KAT == 5


# ---- sizinti testleri (kendini dogrulamayan degil: mutasyonla sinandi) ------
def _bozulmus(X, y, indeks, seed=0):
    """Verilen satirlarin ozelliklerini ve etiketlerini bozar."""
    rng = np.random.RandomState(seed)
    Xb, yb = X.copy(), np.asarray(y).copy()
    Xb.iloc[indeks, :] = X.iloc[rng.permutation(len(X))[:len(indeks)]].values
    yb[indeks] = 1 - yb[indeks]
    Xb.iloc[indeks, Xb.columns.get_loc("age")] = 999.0
    return Xb, yb


@pytest.mark.parametrize("ad, model", [
    ("lr", lr_hatti(alpha=1.0)),
    ("knn", knn_hatti(k=9, metrik="manhattan")),
])
def test_dis_test_bozulunca_esik_ve_model_degismez(xy, ad, model):
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(capraz_dogrulama_katmanlari().split(X, y)))
    ref = katman_isle(model, X, y, e, t, modeli_dondur=True)
    Xb, yb = _bozulmus(X, y, t)
    bozuk = katman_isle(model, Xb, yb, e, t, modeli_dondur=True)
    assert bozuk["esikler"] == ref["esikler"]
    assert np.array_equal(bozuk["oof_skor"], ref["oof_skor"])
    probe = X.iloc[e[:40]]
    assert np.array_equal(bozuk["model"].predict_proba(probe),
                          ref["model"].predict_proba(probe))
    if ad == "lr":
        assert np.array_equal(bozuk["model"]["model"].coef_,
                              ref["model"]["model"].coef_)
    # bozuk test satirlari tahmini degistirir (test bos degil)
    assert not np.array_equal(bozuk["skor"], ref["skor"])


@pytest.mark.parametrize("model", [lr_hatti(alpha=1.0),
                                   knn_hatti(k=9, metrik="manhattan")])
def test_egitim_bozulunca_esik_ve_model_degisir(xy, model):
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(capraz_dogrulama_katmanlari().split(X, y)))
    ref = katman_isle(model, X, y, e, t, modeli_dondur=True)
    Xb, yb = _bozulmus(X, y, e[:60])
    bozuk = katman_isle(model, Xb, yb, e, t, modeli_dondur=True)
    assert not np.array_equal(bozuk["oof_skor"], ref["oof_skor"])
    assert bozuk["esikler"] != ref["esikler"]
    probe = X.iloc[t]
    assert not np.array_equal(bozuk["model"].predict_proba(probe),
                              ref["model"].predict_proba(probe))


def test_dis_test_etiketi_yalnizca_gercek_etiket_olarak_doner(xy):
    # y_gercek dis test etiketidir, esik seciminde kullanilmaz; yalnizca raporlanir
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(capraz_dogrulama_katmanlari().split(X, y)))
    m = knn_hatti(k=9, metrik="manhattan")
    ref = katman_isle(m, X, y, e, t)
    yb = y.copy()
    yb[t] = 1 - yb[t]
    bozuk = katman_isle(m, X, yb, e, t)
    assert np.array_equal(bozuk["y_gercek"], 1 - ref["y_gercek"])
    assert bozuk["esikler"] == ref["esikler"]
    assert np.array_equal(bozuk["skor"], ref["skor"])


# ---- hasta hata tablosu ve ortusme: elle ----------------------------------
def _kucuk_uzun():
    # 4 hasta, 2 tekrar, iki model; y = [1, 1, 0, 0]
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


def test_hasta_hata_tablosu_ve_ortusme_elle():
    X = pd.DataFrame(np.zeros((4, 13)), columns=veri.OZELLIKLER)
    y = np.array([1, 1, 0, 0])
    h = hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=2)
    assert list(h["hata_a"]) == [1.0, 0.5, 0.0, 1.0]
    assert list(h["hata_b"]) == [1.0, 0.0, 0.5, 0.0]
    assert list(h["k1_hata_a"]) == [0.0, 0.0, 1.0, 1.0]
    o = hata_ortusmesi(h, ["a", "b"], esik=0.5).iloc[0]
    # a: {0,1,3}, b: {0,2}; ortak {0}; birlesim {0,1,2,3}
    assert (o.n_a, o.n_b, o.ortak) == (3, 2, 1)
    assert o.jaccard == pytest.approx(1 / 4)
    assert o.ortak_pay_kucuk == pytest.approx(1 / 2)
    with pytest.raises(ValueError):
        hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=3)
