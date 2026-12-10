"""kaynak.modeller testleri: kurulum, skor, izgara uyumu, sizinti, tohum, eslesme."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from kaynak import veri
from kaynak.degerlendirme import (TOHUM, capraz_dogrula,
                                  capraz_dogrulama_katmanlari)
from kaynak.modeller import (IZGARALAR, KODLAMALAR, SECILEN_PARAMETRELER,
                             dis_katman_eslesmesi_dogrula, en_iyi_model,
                             izgara_boyutu, lr_hatti, rf_hatti, svm_hatti,
                             taban_hatti)

HATLAR = {"taban": taban_hatti, "lr": lr_hatti, "svm": svm_hatti,
          "rf": rf_hatti}


@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


def _kucuk_cv():
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=TOHUM)


@pytest.mark.parametrize("kodlama", KODLAMALAR)
@pytest.mark.parametrize("ad", list(HATLAR))
def test_hat_kurulur_ve_kucuk_cv_calisir(xy, ad, kodlama):
    X, y = xy
    model = HATLAR[ad](kodlama=kodlama)
    assert isinstance(model, Pipeline)
    assert [a for a, _ in model.steps] == ["on", "model"]
    tablo, ozet = capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    assert len(tablo) == 3
    assert tablo.dogruluk.between(0, 1).all()
    assert tablo.roc_auc.between(0, 1).all()
    # eksik deger kalmaz
    Z = clone(model)[:-1].fit(X, y).transform(X)
    assert not np.isnan(Z).any()
    if ad == "taban":
        assert np.allclose(tablo.roc_auc, 0.5)
        assert (tablo.duyarlilik == 0).all()


def test_skor_turleri(xy):
    X, y = xy
    assert hasattr(lr_hatti().fit(X, y), "predict_proba")
    assert hasattr(rf_hatti(max_depth=3).fit(X, y), "predict_proba")
    assert hasattr(taban_hatti().fit(X, y), "predict_proba")
    svm = svm_hatti().fit(X, y)
    assert not hasattr(svm, "predict_proba")
    skor = svm.decision_function(X)
    assert skor.shape == (len(X),)
    tablo, _ = capraz_dogrula(svm_hatti(), X, y, katmanlar=_kucuk_cv())
    assert (tablo.roc_auc > 0.5).all()


@pytest.mark.parametrize("ad", ["taban", "lr", "svm", "rf"])
def test_izgara_anahtarlari_hat_adimlariyla_uyumlu(xy, ad):
    X, y = xy
    hat = HATLAR[ad]()
    gecerli = set(hat.get_params())
    izgara = IZGARALAR[ad]
    parcalar = izgara if isinstance(izgara, list) else [izgara]
    for parca in parcalar:
        for anahtar, degerler in parca.items():
            assert anahtar in gecerli, anahtar
            assert anahtar == "on" or anahtar.startswith("model__")
            for d in degerler:                      # her deger kabul edilir
                clone(hat).set_params(**{anahtar: d})
        ilk = {a: d[0] for a, d in parca.items()}
        clone(hat).set_params(**ilk).fit(X, y).predict(X)


def test_izgara_boyutlari_ve_kodlama_secenegi():
    assert izgara_boyutu("taban") == 2
    assert izgara_boyutu("lr") == 9 * 2 * 2
    assert izgara_boyutu("svm") == (6 * 4 + 6) * 2
    assert izgara_boyutu("rf") == 4 * 4 * 2 * 2
    for ad, izgara in IZGARALAR.items():
        for parca in (izgara if isinstance(izgara, list) else [izgara]):
            assert len(parca["on"]) == 2


def test_secilen_parametreler_izgara_icinde():
    esle = {"lr": {"alpha": "model__alpha", "l1_ratio": "model__l1_ratio"},
            "svm": {"c": "model__C", "kernel": "model__kernel",
                    "gamma": "model__gamma"},
            "rf": {"max_depth": "model__max_depth",
                   "min_samples_leaf": "model__min_samples_leaf",
                   "max_features": "model__max_features"}}
    for ad, harita in esle.items():
        izgara = IZGARALAR[ad]
        parcalar = izgara if isinstance(izgara, list) else [izgara]
        secilen = SECILEN_PARAMETRELER[ad]
        assert secilen["kodlama"] in KODLAMALAR
        uygun = [p for p in parcalar
                 if all(secilen[k] in p[a] for k, a in harita.items()
                        if a in p)
                 and all(a in harita.values() or a == "on" for a in p)]
        assert uygun, ad


def test_en_iyi_model_fit_edilmemis_ve_tutarli(xy):
    X, y = xy
    for ad in ["taban", "lr", "svm", "rf"]:
        m = en_iyi_model(ad)
        assert isinstance(m, Pipeline)
        assert not hasattr(m["model"], "classes_")
        assert m.get_params()["on__kategorik__kodla"].__class__.__name__ \
            == "OneHotEncoder"
    p = SECILEN_PARAMETRELER
    assert en_iyi_model("lr")["model"].alpha == p["lr"]["alpha"]
    assert en_iyi_model("lr")["model"].l1_ratio == p["lr"]["l1_ratio"]
    assert en_iyi_model("svm")["model"].C == p["svm"]["c"]
    assert en_iyi_model("svm")["model"].gamma == p["svm"]["gamma"]
    assert en_iyi_model("svm")["model"].kernel == p["svm"]["kernel"]
    assert en_iyi_model("rf")["model"].max_depth == p["rf"]["max_depth"]
    assert en_iyi_model("rf")["model"].min_samples_leaf \
        == p["rf"]["min_samples_leaf"]
    assert en_iyi_model("rf")["model"].random_state == TOHUM
    # knn ve kmeans: yeniden kullanilir, fit edilmemis
    knn = en_iyi_model("knn")
    assert knn.steps[-1][0] == "knn" and not hasattr(knn["knn"], "classes_")
    km = en_iyi_model("kmeans")
    assert km.steps[-1][0] == "kume" and not hasattr(km["kume"], "kmeans_")
    for ad in ["lr", "svm", "rf", "knn", "kmeans", "taban"]:
        assert en_iyi_model(ad).fit(X, y).predict(X).shape == (len(X),)
    with pytest.raises(ValueError):
        en_iyi_model("yok")


@pytest.mark.parametrize("ad", list(HATLAR))
def test_tohum_sabit_ayni_sonuc(xy, ad):
    X, y = xy
    a, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    b, _ = capraz_dogrula(HATLAR[ad](), X, y, katmanlar=_kucuk_cv())
    assert a.equals(b)


class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisini kaydeden saydam adim."""

    def __init__(self):
        self.fit_verisi = None

    def fit(self, X, y=None):
        self.fit_verisi = np.array(X, copy=True)
        return self

    def transform(self, X):
        return X


def _bolme(X, y):
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=TOHUM)
    return next(iter(kat.split(X, y)))


def _bozulmus_kopya(X, y, ind, tohum=0):
    """Yalniz `ind` satirlarinin ozelliklerini ve etiketlerini bozar."""
    rs = np.random.RandomState(tohum)
    X2, y2 = X.copy(), y.copy()
    for ad in ["age", "trestbps", "chol", "thalach"]:
        X2.iloc[ind, X2.columns.get_loc(ad)] = rs.uniform(-1000, 1000,
                                                          size=len(ind))
    y2.iloc[ind] = 1 - y2.iloc[ind].values
    return X2, y2


def _ogrenilen(ad, X, y, tr, te):
    """Uretim yolunda (Pipeline + CV bolmesi) fit edilen on isleme ve model
    ogrenmelerini tek bir dizi listesi olarak dondurur."""
    r = cross_validate(HATLAR[ad](), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    m = r["estimator"][0]
    on = m["on"]
    olcek = on.named_transformers_["sayisal"].named_steps["olcek"]
    doldur = on.named_transformers_["sayisal"].named_steps["doldur"]
    kodla = on.named_transformers_["kategorik"].named_steps["kodla"]
    parcalar = [olcek.mean_, olcek.scale_, doldur.statistics_,
                np.concatenate([np.asarray(c, float)
                                for c in kodla.categories_])]
    model = m["model"]
    if ad == "lr":
        parcalar += [model.coef_, model.intercept_]
    elif ad == "svm":
        parcalar += [model.support_, model.dual_coef_]
    elif ad == "rf":
        parcalar += [model.feature_importances_]
    else:
        parcalar += [model.class_prior_]
    return parcalar, m


@pytest.mark.parametrize("ad", list(HATLAR))
def test_on_isleme_ve_model_yalniz_egitim_bolumunda_ogrenir(xy, ad):
    """Test satirlari bozulursa ogrenilenler ayni kalir; egitim satirlari
    bozulursa degisir; on isleme girdisi yalniz egitim satirlaridir."""
    X, y = xy
    tr, te = _bolme(X, y)
    # 1) on isleme egitim istatistigini kullanir (tum veriyi degil)
    _, m = _ogrenilen(ad, X, y, tr, te)
    olcek = m["on"].named_transformers_["sayisal"].named_steps["olcek"]
    egitim_med = X.iloc[tr]["age"].median()
    assert olcek.mean_[0] == pytest.approx(
        X.iloc[tr]["age"].fillna(egitim_med).mean())
    tum = clone(m["on"]).fit(X, y).named_transformers_["sayisal"] \
        .named_steps["olcek"]
    assert not np.isclose(olcek.mean_[0], tum.mean_[0])
    # 2) model adimina giren veri, yalniz egitim satirlarindan ogrenilen
    # on islemeyle donusturulmus egitim satirlaridir
    adimlar = [("on", HATLAR[ad]()["on"]), ("gozcu", _Gozcu()),
               ("model", HATLAR[ad]()["model"])]
    r = cross_validate(Pipeline(adimlar), X, y, cv=[(tr, te)],
                       return_estimator=True, scoring="accuracy")
    kayit = r["estimator"][0]["gozcu"].fit_verisi
    assert kayit.shape[0] == len(tr)
    beklenen = clone(HATLAR[ad]()["on"]).fit(X.iloc[tr], y.iloc[tr]) \
        .transform(X.iloc[tr])
    assert np.allclose(kayit, beklenen)
    # 3) test satirlarini/etiketlerini bozmak ogrenileni degistirmez
    X2, y2 = _bozulmus_kopya(X, y, te)
    assert not X2.iloc[te].equals(X.iloc[te])
    a, _ = _ogrenilen(ad, X, y, tr, te)
    b, _ = _ogrenilen(ad, X2, y2, tr, te)
    for p, q in zip(a, b):
        assert np.array_equal(p, q)
    # 4) duyarlilik kontrolu: egitim satirlari bozulursa ogrenilen degisir
    X3, y3 = _bozulmus_kopya(X, y, tr)
    c, _ = _ogrenilen(ad, X3, y3, tr, te)
    assert any(not np.array_equal(p, q) for p, q in zip(a, c))


def _tablo(model, X, y):
    t, _ = capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    return t


def test_dis_katman_eslesmesi_dogrulayici(xy):
    X, y = xy
    a = _tablo(lr_hatti(), X, y)
    b = _tablo(taban_hatti(), X, y)
    n = dis_katman_eslesmesi_dogrula({"a": a, "b": b}, katman_sayisi=3)
    assert n == pytest.approx(len(X) / 3, abs=1.0)
    # satir sayisi uyumsuz
    with pytest.raises(ValueError):
        dis_katman_eslesmesi_dogrula({"a": a, "b": b.iloc[:2]},
                                     katman_sayisi=3)
    # tekrar/kat sirasi uyumsuz
    karisik = b.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        dis_katman_eslesmesi_dogrula({"a": a, "b": karisik}, katman_sayisi=3)
    # kat etiketi uyumsuz
    kat = b.copy()
    kat.loc[0, "kat"] = 2
    with pytest.raises(ValueError):
        dis_katman_eslesmesi_dogrula({"a": a, "b": kat}, katman_sayisi=3)
    # test boyutu uyumsuz
    boyut = b.copy()
    boyut.loc[1, "tn"] += 1
    with pytest.raises(ValueError):
        dis_katman_eslesmesi_dogrula({"a": a, "b": boyut}, katman_sayisi=3)
    # gercek pozitif sayisi uyumsuz (boyut ayni)
    poz = b.copy()
    poz.loc[1, "tn"] += 1
    poz.loc[1, "tp"] -= 1
    with pytest.raises(ValueError):
        dis_katman_eslesmesi_dogrula({"a": a, "b": poz}, katman_sayisi=3)


def test_hazir_knn_kmeans_tablolari_ayni_dis_katmanlarda():
    kok = veri.KOK / "sonuclar"
    adlar = {"knn": kok / "knn" / "ic_ice_tablo.csv",
             "kmeans": kok / "kmeans" / "ic_ice_tablo.csv",
             "kmeans_egitim": kok / "kmeans" / "ic_ice_tablo_k_egitimde.csv"}
    if not all(p.exists() for p in adlar.values()):
        pytest.skip("hazir sonuc tablolari yok")
    tablolar = {k: pd.read_csv(p) for k, p in adlar.items()}
    n = dis_katman_eslesmesi_dogrula(tablolar)
    assert 60 < n < 61
    # katman uretecinden bagimsiz dogrulama
    X, y = veri.yukle_veri()
    boyutlar = [len(te) for _, te in
                capraz_dogrulama_katmanlari().split(X, y)]
    for t in tablolar.values():
        assert list(t[["tn", "fp", "fn", "tp"]].sum(axis=1)) == boyutlar
