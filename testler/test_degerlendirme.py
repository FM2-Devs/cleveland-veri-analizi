"""kaynak.degerlendirme testleri: metrik dogrulugu, tekrarlanabilirlik, sizinti."""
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
from kaynak.onisleme import onisleme_hatti
from kaynak.veri import yukle_veri


def knn_model():
    return Pipeline([("on", onisleme_hatti()),
                     ("knn", KNeighborsClassifier(n_neighbors=5))])


def test_sabitler():
    assert (dg.TOHUM, dg.CV_KAT, dg.CV_TEKRAR, dg.IC_KAT) == (42, 5, 10, 5)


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


def test_pozitif_sinif_hastalik_var():
    # tum tahminler 1: duyarlilik 1, ozgulluk 0
    m = dg.metrikler([0, 0, 1, 1, 1], [1, 1, 1, 1, 1])
    assert m["duyarlilik"] == 1.0 and m["ozgulluk"] == 0.0
    assert np.array_equal(m["karisiklik"], [[0, 2], [0, 3]])
    # tum tahminler 0: duyarlilik 0, ozgulluk 1, kesinlik payda 0 -> 0
    m = dg.metrikler([0, 0, 1, 1, 1], [0, 0, 0, 0, 0])
    assert m["duyarlilik"] == 0.0 and m["ozgulluk"] == 1.0
    assert m["kesinlik"] == 0.0 and m["f1"] == 0.0


def test_roc_auc_elle():
    # pozitif-negatif ciftlerinden 3/4 dogru sirali -> AUC 0.75
    m = dg.metrikler([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8])
    assert m["roc_auc"] == pytest.approx(0.75)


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


def test_ayni_katmanlar_modeller_arasi():
    X, y = yukle_veri()
    _, _, sa = dg.capraz_dogrula(knn_model(), X, y, tahminleri_sakla=True)
    kukla = Pipeline([("on", onisleme_hatti()), ("d", DummyClassifier())])
    _, _, sb = dg.capraz_dogrula(kukla, X, y, tahminleri_sakla=True)
    for a, b in zip(sa, sb):
        assert np.array_equal(a["test_indeks"], b["test_indeks"])


def test_cogunluk_tabani():
    X, y = yukle_veri()
    model = Pipeline([("on", onisleme_hatti()),
                      ("d", DummyClassifier(strategy="most_frequent"))])
    _, ozet = dg.capraz_dogrula(model, X, y)
    assert ozet.loc["dogruluk", "ortalama"] == pytest.approx(164 / 303, abs=0.01)
    assert ozet.loc["duyarlilik", "ortalama"] == 0.0
    assert ozet.loc["ozgulluk", "ortalama"] == 1.0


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


def test_pipeline_icinde_onisleme_egitimden_ogrenir():
    """Ilk katmanda Pipeline'in ogrendigi ortalama, yalnizca egitim satirlarindan gelir."""
    from sklearn.base import clone
    X, y = yukle_veri()
    katman = dg.capraz_dogrulama_katmanlari()
    egitim, test = next(iter(katman.split(X, y)))
    m = clone(knn_model()).fit(X.iloc[egitim], y.iloc[egitim])
    ort = m["on"].named_transformers_["sayisal"]["olcek"].mean_
    med = X.iloc[egitim][["age", "trestbps", "chol", "thalach", "oldpeak"]].median()
    dolu = X.iloc[egitim][med.index].fillna(med)
    assert np.allclose(ort, dolu.mean().values)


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
    # elle: d = [.02,.02,-.01,.05,.04,.01]; ort=0.0216667; var=0.00045667;
    # (1/6 + 61/242)*var = 0.00019122; t = 0.0216667/0.013829 = 1.5668; p = 0.1779
    assert t == pytest.approx(1.5668, abs=1e-3)
    assert p == pytest.approx(0.1779, abs=1e-3)
    # duzeltme siradan t-testinden daha muhafazakar
    t_basit, p_basit = stats.ttest_rel(a, b)
    assert abs(t) < abs(t_basit) and p > p_basit
    # isaret ve simetri
    t2, p2 = dg.eslestirilmis_t_testi(b, a, n_e, n_t)
    assert t2 == pytest.approx(-t) and p2 == pytest.approx(p)


def test_t_testi_ozel_durumlar():
    assert dg.eslestirilmis_t_testi([1, 2, 3], [1, 2, 3], 10, 5) == (0.0, 1.0)
    with pytest.raises(ValueError):
        dg.eslestirilmis_t_testi([1], [2], 10, 5)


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
    # ilk katmanin dis test etiketleri degisti; secim ayni olmali
    _, _, sec_b = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y_bozuk, katmanlar=Sabit())
    assert sec[0]["parametreler"] == sec_b[0]["parametreler"]
    assert sec[0]["ic_skor"] == sec_b[0]["ic_skor"]
