"""kaynak.onisleme testleri: sizinti, boyut, eksik deger."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from kaynak import veri
from kaynak.onisleme import kmeans_icin_hat, onisleme_hatti, ozellik_adlari


@pytest.fixture(scope="module")
def bolme():
    X, y = veri.yukle_veri()
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)


def test_egitim_istatistikleri_kullanilir(bolme):
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    Zt = hat.transform(Xt)
    ad = ozellik_adlari(hat)
    # elle: egitim medyani ile doldur, egitim ort/std ile olcekle
    for s in veri.SAYISAL:
        med = Xe[s].median()
        egitim_dolu = Xe[s].fillna(med)
        beklenen = (Xt[s].fillna(med) - egitim_dolu.mean()) / egitim_dolu.std(ddof=0)
        assert np.allclose(Zt[:, ad.index(s)], beklenen), s
    # ca: egitimdeki en sik deger, egitim ort/std
    mod = Xe["ca"].mode().iloc[0]
    e = Xe["ca"].fillna(mod)
    beklenen = (Xt["ca"].fillna(mod) - e.mean()) / e.std(ddof=0)
    assert np.allclose(Zt[:, ad.index("ca")], beklenen)


def test_test_verisi_ogrenmeyi_etkilemez(bolme):
    Xe, Xt, _, _ = bolme
    hat1 = onisleme_hatti().fit(Xe)
    Z_egitim_1 = hat1.transform(Xe)
    # test bolumunu uc degerlerle degistir: egitimden ogrenilenler ayni kalmali
    Xt_bozuk = Xt.copy()
    Xt_bozuk[veri.SAYISAL] = Xt_bozuk[veri.SAYISAL] * 1000 + 777
    hat2 = onisleme_hatti().fit(Xe)
    _ = hat2.transform(Xt_bozuk)  # transform ogrenmemeli
    sayisal1 = hat1.named_transformers_["sayisal"]
    sayisal2 = hat2.named_transformers_["sayisal"]
    assert np.array_equal(sayisal1["doldur"].statistics_,
                          sayisal2["doldur"].statistics_)
    assert np.array_equal(sayisal1["olcek"].mean_, sayisal2["olcek"].mean_)
    assert np.array_equal(sayisal1["olcek"].scale_, sayisal2["olcek"].scale_)
    assert np.array_equal(Z_egitim_1, hat2.transform(Xe))
    # ogrenilenler egitimden: tum veriyle fit edilene esit DEGIL
    tum = pd.concat([Xe, Xt])
    hat_tum = onisleme_hatti().fit(tum)
    assert not np.allclose(hat_tum.named_transformers_["sayisal"]["olcek"].mean_,
                           sayisal1["olcek"].mean_)


def test_satir_bagimsizligi(bolme):
    """Bir satirin donusumu, ayni toplu icindeki diger satirlara bagli degil."""
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    toplu = hat.transform(Xt)
    tek = np.vstack([hat.transform(Xt.iloc[[i]]) for i in range(len(Xt))])
    assert np.allclose(toplu, tek)


def test_egitimde_olmayan_kategori_hata_vermez(bolme):
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti("onehot").fit(Xe)
    Xg = Xt.copy()
    Xg["cp"] = 99.0
    Z = hat.transform(Xg)
    assert np.isfinite(Z).all()


def test_boyutlar_ve_eksiksizlik(bolme):
    Xe, Xt, _, _ = bolme
    X, _ = veri.yukle_veri()
    assert X.isna().sum().sum() == 6
    oh = onisleme_hatti("onehot").fit(X)
    Z = oh.transform(X)
    assert Z.shape == (303, 25)  # 5 sayisal + ca + (2+4+2+3+2+3+3)
    assert not np.isnan(Z).any()
    assert len(ozellik_adlari(oh)) == 25
    od = onisleme_hatti("ordinal").fit(X)
    Z2 = od.transform(X)
    assert Z2.shape == (303, 13)
    assert not np.isnan(Z2).any()
    assert ozellik_adlari(od) == veri.SAYISAL + veri.ORDINAL + veri.KATEGORIK
    # eksiksiz egitim bolumunde de test eksikleri doldurulur
    assert not np.isnan(onisleme_hatti().fit(Xe).transform(Xt)).any()


def test_gecersiz_kodlama():
    with pytest.raises(ValueError):
        onisleme_hatti("bilinmeyen")


def test_sayisal_olceklenmis_egitimde_ort_sifir_std_bir(bolme):
    Xe, _, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    Z = hat.transform(Xe)[:, :6]
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-9)


def test_kmeans_hatti(bolme):
    Xe, Xt, _, _ = bolme
    hat = kmeans_icin_hat().fit(Xe)
    Z = hat.transform(Xt)
    assert Z.shape == (len(Xt), 5)
    assert not np.isnan(Z).any()
    assert ozellik_adlari(hat) == veri.SAYISAL
    med = Xe["chol"].median()
    e = Xe["chol"].fillna(med)
    assert np.allclose(Z[:, 2], (Xt["chol"].fillna(med) - e.mean()) / e.std(ddof=0))
