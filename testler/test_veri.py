"""kaynak.veri testleri: yukleme, indirme dogrulamasi (ag gerekmez), sizintisiz on isleme."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from kaynak import veri
from kaynak.veri import kmeans_icin_hat, onisleme_hatti, ozellik_adlari


# ---- Yukleme -----------------------------------------------------
# Veri 13 ozellik ve hedef sutunuyla yuklenir, hedef sutunu ozelliklere karismaz.
def test_boyutlar():
    X, y = veri.yukle_veri()
    assert X.shape == (303, 13)
    assert len(y) == 303
    assert list(X.columns) == veri.OZELLIKLER
    assert "num" not in X.columns


# Hedef ikili (0 saglikli, 1 hastalik) olur ve ham 0-4 etiketten satir satir dogru turetilir.
def test_hedef_dagilimi_ve_ikili():
    X, y = veri.yukle_veri()
    assert set(y.unique()) == {0, 1}
    assert int((y == 0).sum()) == 164
    assert int((y == 1).sum()) == 139
    ham = veri.yukle_ham()
    # 0 -> 0, 1-4 -> 1 eslemesi satir satir dogru
    assert (y.values == (ham["num"].values > 0).astype(int)).all()
    assert sorted(ham["num"].unique()) == [0, 1, 2, 3, 4]
    assert pd.api.types.is_integer_dtype(y)


# Eksik degerler yuklemede doldurulmaz, ham tabloyla ayni kalir (doldurma sonradan, egitim bolumunde yapilir).
def test_eksik_degerler_korunur():
    X, _ = veri.yukle_veri()
    eksik = X.isna().sum()
    assert eksik["ca"] == 4
    assert eksik["thal"] == 2
    assert eksik.sum() == 6  # baska eksik yok
    # doldurma yapilmamis: ham tabloyla birebir ayni
    ham = veri.yukle_ham()
    pd.testing.assert_frame_equal(X, ham[veri.OZELLIKLER])


# Ham tablonun sutun adlari, sayisi ve turleri beklenen sozlesmeye uyar.
def test_tipler_ve_sutun_adlari():
    ham = veri.yukle_ham()
    assert list(ham.columns) == veri.SUTUNLAR
    assert ham.shape == (303, 14)
    for s in veri.OZELLIKLER:
        assert pd.api.types.is_float_dtype(ham[s]), s
    assert pd.api.types.is_integer_dtype(ham["num"])


# Sayisal, sirali ve kategorik sutun gruplari birbiriyle cakismaz ve 13 ozelligin hepsini kapsar.
def test_sutun_gruplari():
    assert veri.SAYISAL == ["age", "trestbps", "chol", "thalach", "oldpeak"]
    assert veri.ORDINAL == ["ca"]
    assert veri.KATEGORIK == ["sex", "cp", "fbs", "restecg", "exang",
                              "slope", "thal"]
    tum = veri.SAYISAL + veri.ORDINAL + veri.KATEGORIK
    assert len(tum) == len(set(tum)) == 13


# Yukleme olcekleme yapmaz, ham birimler korunur (olcekleme yalnizca egitim bolumunden ogrenilir).
def test_ham_degerler_olceklenmemis():
    X, _ = veri.yukle_veri()
    assert X["chol"].max() > 400 and X["age"].between(20, 90).all()
    assert np.isclose(X.loc[0, "age"], 63.0)


# ---- Indirme dogrulamasi (bozuk icerik diske yazilmaz) -----------
# Gecerli veri dosyasinin ham baytlari: indirme dogrulama testlerinin ortak girdisi.
def _gecerli():
    return veri.VERI_DOSYASI.read_bytes()


# Gecerli icerik gecici klasore yazilir, satir sayisi dogru raporlanir.
def test_gecerli_icerik_yazilir(tmp_path):
    sonuc = veri.kaydet(_gecerli(), b"aciklama", klasor=tmp_path)
    assert sonuc["satir"] == 303
    assert (tmp_path / veri.VERI_DOSYASI.name).exists()
    assert (tmp_path / veri.ACIKLAMA_DOSYASI.name).exists()


# Eksik satirli (kesik) indirme hata verir ve diske hicbir sey yazilmaz.
def test_eksik_satir_diske_yazilmaz(tmp_path):
    kesik = b"\n".join(_gecerli().splitlines()[:100])
    with pytest.raises(ValueError):
        veri.kaydet(kesik, b"aciklama", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []


# Sutun sayisi bozuk satir hata verir ve diske hicbir sey yazilmaz.
def test_bozuk_sutun_diske_yazilmaz(tmp_path):
    satirlar = _gecerli().decode().splitlines()
    satirlar[5] = "1,2,3"
    with pytest.raises(ValueError):
        veri.kaydet("\n".join(satirlar).encode(), b"aciklama", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []


# Bos aciklama dosyasi reddedilir ve diske hicbir sey yazilmaz.
def test_bos_aciklama_diske_yazilmaz(tmp_path):
    with pytest.raises(ValueError):
        veri.kaydet(_gecerli(), b"  ", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []


# ---- On isleme ---------------------------------------------------
# Egitim ve test bolmesi: tabakali (siniflar oranini korur) ve sabit tohumlu, testlerde ortak kullanilir.
@pytest.fixture(scope="module")
def bolme():
    X, y = veri.yukle_veri()
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)


# On isleme, doldurma ve olcekleme degerlerini yalnizca egitim bolumunden ogrenir, test verisi bu degerlerle donusturulur.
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


# Test bolumu uc degerlere cevrilse bile ogrenilen istatistikler degismez: test verisi ogrenmeyi etkilemez (sizinti yok).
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


# Bir satirin donusumu ayni toplu icindeki diger satirlara bagli degildir (donusum satir basinadir).
def test_satir_bagimsizligi(bolme):
    """Bir satirin donusumu, ayni toplu icindeki diger satirlara bagli degil."""
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    toplu = hat.transform(Xt)
    tek = np.vstack([hat.transform(Xt.iloc[[i]]) for i in range(len(Xt))])
    assert np.allclose(toplu, tek)


# Egitimde hic gorulmemis bir kategori degeri hata vermez ve sonlu bir sonuc uretir.
def test_egitimde_olmayan_kategori_hata_vermez(bolme):
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti("onehot").fit(Xe)
    Xg = Xt.copy()
    Xg["cp"] = 99.0
    Z = hat.transform(Xg)
    assert np.isfinite(Z).all()


# Donusum sonrasi boyutlar beklenen sayidadir (one-hot ve ordinal kodlama) ve eksik deger kalmaz.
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


# Tanimsiz kodlama adi acik bir hata ile reddedilir.
def test_gecersiz_kodlama():
    with pytest.raises(ValueError):
        onisleme_hatti("bilinmeyen")


# Olceklenmis sayisal sutunlar egitimde ortalamasi sifir, standart sapmasi bir olacak sekilde standartlanir.
def test_sayisal_olceklenmis_egitimde_ort_sifir_std_bir(bolme):
    Xe, _, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    Z = hat.transform(Xe)[:, :6]
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-9)


# K-Means icin ozel on isleme hatti yalnizca sayisal sutunlari kullanir ve egitim istatistikleriyle olcekler.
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
