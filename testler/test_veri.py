"""kaynak.veri testleri: yukleme, indirme dogrulamasi (ag gerekmez), sizintisiz on isleme."""
# numpy: sayisal dizi islemleri. allclose, isclose, array_equal gibi karsilastirmalar buradan gelir.
import numpy as np
# pandas: tablo (DataFrame) islemleri ve tablo karsilastirma yardimcilari.
import pandas as pd
# pytest: test cercevesi. Burada pytest.raises (beklenen hatayi sinar) ve pytest.fixture kullanilir.
import pytest
# train_test_split: veriyi egitim ve test olarak ikiye boler.
from sklearn.model_selection import train_test_split

# veri: sinanan modul. kmeans_icin_hat, onisleme_hatti, ozellik_adlari: sinanan hat ureten fonksiyonlar.
from kaynak import veri
from kaynak.veri import kmeans_icin_hat, onisleme_hatti, ozellik_adlari


# ---- Yukleme -----------------------------------------------------
# Veri 13 ozellik ve hedef sutunuyla yuklenir, hedef sutunu ozelliklere karismaz.
def test_boyutlar():
    # X ozellik tablosu, y hedef serisidir.
    X, y = veri.yukle_veri()
    # 303 hasta ve 13 ozellik beklenir. Bozulursa dosya eksik ya da fazla sutunla yuklenmis demektir.
    assert X.shape == (303, 13)
    # Hedefte de her hasta icin bir etiket olmali, uzunluklar tutmazsa X ile y eslesmez.
    assert len(y) == 303
    # Sutun adlari ve sirasi OZELLIKLER listesiyle ayni olmali. Sira bozulursa sonraki adimlar yanlis sutunu isler.
    assert list(X.columns) == veri.OZELLIKLER
    # Hedef sutunu ozelliklerde bulunmamali, bulunursa model cevabi gorerek ogrenir (sizinti).
    assert "num" not in X.columns


# Hedef ikili (0 saglikli, 1 hastalik) olur ve ham 0-4 etiketten satir satir dogru turetilir.
def test_hedef_dagilimi_ve_ikili():
    X, y = veri.yukle_veri()
    # Hedefte yalnizca 0 ve 1 olmali, baska deger ikili donusumun eksik kaldigini gosterir.
    assert set(y.unique()) == {0, 1}
    # Sinif sayilari Cleveland verisindeki bilinen dagilimdir: 164 saglikli, 139 hastalik.
    assert int((y == 0).sum()) == 164
    assert int((y == 1).sum()) == 139
    # Ham tablo, 0-4 arasi orijinal etiketi (num) icerir.
    ham = veri.yukle_ham()
    # 0 -> 0, 1-4 -> 1 eslemesi satir satir dogru
    # (ham["num"] > 0) mantiksal dizidir, astype(int) onu 0 ve 1'e cevirir. Her satirda y ile ayni olmali.
    assert (y.values == (ham["num"].values > 0).astype(int)).all()
    # Ham etiket 0, 1, 2, 3, 4 degerlerinin hepsini icermeli, yani donusum gercek bir 5 sinifli etiketten yapilmis olur.
    assert sorted(ham["num"].unique()) == [0, 1, 2, 3, 4]
    # Hedef tam sayi turunde olmali, kayan noktali olursa siniflandirici etiketi surekli deger sanabilir.
    assert pd.api.types.is_integer_dtype(y)


# Eksik degerler yuklemede doldurulmaz, ham tabloyla ayni kalir (doldurma sonradan, egitim bolumunde yapilir).
def test_eksik_degerler_korunur():
    X, _ = veri.yukle_veri()
    # Sutun basina eksik (NaN) sayisi.
    eksik = X.isna().sum()
    # Bilinen eksikler: ca sutununda 4, thal sutununda 2 hasta.
    assert eksik["ca"] == 4
    assert eksik["thal"] == 2
    # Toplam 6 olmali, yani baska hicbir sutunda eksik yok. Fazlaysa yukleme yanlis okuyor demektir.
    assert eksik.sum() == 6  # baska eksik yok
    # doldurma yapilmamis: ham tabloyla birebir ayni
    ham = veri.yukle_ham()
    # assert_frame_equal iki tablo farkliysa hata firlatir. Eksikler yukleme sirasinda doldurulsaydi bu satir basarisiz olurdu.
    pd.testing.assert_frame_equal(X, ham[veri.OZELLIKLER])


# Ham tablonun sutun adlari, sayisi ve turleri beklenen sozlesmeye uyar.
def test_tipler_ve_sutun_adlari():
    ham = veri.yukle_ham()
    # Ham tablonun sutun adlari ve sirasi SUTUNLAR listesiyle ayni olmali.
    assert list(ham.columns) == veri.SUTUNLAR
    # 303 satir, 14 sutun: 13 ozellik ve num etiketi.
    assert ham.shape == (303, 14)
    # Her ozellik kayan noktali olmali, cunku eksik deger (NaN) tam sayi sutunda tutulamaz.
    # Mesaj olarak s verilir, assert bozulursa hangi sutunun bozuldugu gorunur.
    for s in veri.OZELLIKLER:
        assert pd.api.types.is_float_dtype(ham[s]), s
    # Etiket sutunu tam sayi olmali.
    assert pd.api.types.is_integer_dtype(ham["num"])


# Sayisal, sirali ve kategorik sutun gruplari birbiriyle cakismaz ve 13 ozelligin hepsini kapsar.
def test_sutun_gruplari():
    # Gruplarin icerigi sabittir. Biri degisirse on isleme hattinin hangi sutuna hangi islemi uyguladigi de degisir.
    assert veri.SAYISAL == ["age", "trestbps", "chol", "thalach", "oldpeak"]
    assert veri.ORDINAL == ["ca"]
    assert veri.KATEGORIK == ["sex", "cp", "fbs", "restecg", "exang",
                              "slope", "thal"]
    # Uc grup birlestirilir.
    tum = veri.SAYISAL + veri.ORDINAL + veri.KATEGORIK
    # len(tum) birlesik uzunluk, len(set(tum)) tekrarsiz uzunluk. Ikisi de 13 ise ortak sutun yok ve eksik sutun yok.
    assert len(tum) == len(set(tum)) == 13


# Yukleme olcekleme yapmaz, ham birimler korunur (olcekleme yalnizca egitim bolumunden ogrenilir).
def test_ham_degerler_olceklenmemis():
    X, _ = veri.yukle_veri()
    # Kolesterol 400'un ustune cikabilir, yas 20 ile 90 arasindadir. Olceklenmis veride bunlar sifir civarinda olurdu.
    assert X["chol"].max() > 400 and X["age"].between(20, 90).all()
    # Ilk hastanin yasi dosyada 63'tur. isclose kayan noktali kucuk farklari tolere eder.
    assert np.isclose(X.loc[0, "age"], 63.0)


# ---- Indirme dogrulamasi (bozuk icerik diske yazilmaz) -----------
# Gecerli veri dosyasinin ham baytlari: indirme dogrulama testlerinin ortak girdisi.
def _gecerli():
    # Diskteki gercek veri dosyasi bayt olarak okunur. Bozuk durumlar bundan turetilir.
    return veri.VERI_DOSYASI.read_bytes()


# Gecerli icerik gecici klasore yazilir, satir sayisi dogru raporlanir.
# tmp_path: pytest'in her test icin actigi bos gecici klasordur, test bitince atilir. Gercek veri klasorune dokunulmaz.
def test_gecerli_icerik_yazilir(tmp_path):
    # kaydet icerigi once dogrular, sonra klasor icine yazar. Aciklama dosyasi icin sahte ama bos olmayan icerik yeter.
    sonuc = veri.kaydet(_gecerli(), b"aciklama", klasor=tmp_path)
    # Rapor edilen satir sayisi 303 olmali.
    assert sonuc["satir"] == 303
    # Hem veri hem aciklama dosyasi gecici klasorde olusmus olmali.
    assert (tmp_path / veri.VERI_DOSYASI.name).exists()
    assert (tmp_path / veri.ACIKLAMA_DOSYASI.name).exists()


# Eksik satirli (kesik) indirme hata verir ve diske hicbir sey yazilmaz.
def test_eksik_satir_diske_yazilmaz(tmp_path):
    # Ilk 100 satir tutulur, gerisi atilir. Boylece yarida kesilmis bir indirme taklit edilir.
    kesik = b"\n".join(_gecerli().splitlines()[:100])
    # pytest.raises: blok icinde ValueError firlatilmazsa test basarisiz olur. Hata beklenen davranistir.
    with pytest.raises(ValueError):
        veri.kaydet(kesik, b"aciklama", klasor=tmp_path)
    # Klasor bos kalmali. Dosya yazilmissa bozuk veri diskte kalmis demektir.
    assert list(tmp_path.iterdir()) == []


# Sutun sayisi bozuk satir hata verir ve diske hicbir sey yazilmaz.
def test_bozuk_sutun_diske_yazilmaz(tmp_path):
    # Metne cevrilip satirlara ayrilir.
    satirlar = _gecerli().decode().splitlines()
    # Altinci satir 3 sutunluk bozuk bir satirla degistirilir (14 sutun olmasi gerekir).
    satirlar[5] = "1,2,3"
    # Bozuk icerik tekrar bayta cevrilip kaydedilmeye calisilir, ValueError beklenir.
    with pytest.raises(ValueError):
        veri.kaydet("\n".join(satirlar).encode(), b"aciklama", klasor=tmp_path)
    # Hata sonrasi klasor bos olmali.
    assert list(tmp_path.iterdir()) == []


# Bos aciklama dosyasi reddedilir ve diske hicbir sey yazilmaz.
def test_bos_aciklama_diske_yazilmaz(tmp_path):
    # Veri gecerli ama aciklama yalnizca bosluktan olusuyor. Bu da gecersiz sayilmali.
    with pytest.raises(ValueError):
        veri.kaydet(_gecerli(), b"  ", klasor=tmp_path)
    # Veri dosyasi da yazilmamis olmali, yani islem ya tamamen yapilir ya hic yapilmaz.
    assert list(tmp_path.iterdir()) == []


# ---- On isleme ---------------------------------------------------
# Egitim ve test bolmesi: tabakali (siniflar oranini korur) ve sabit tohumlu, testlerde ortak kullanilir.
# fixture: testlere hazir girdi saglayan fonksiyondur. Test, parametre adi olarak 'bolme' yazinca pytest sonucu verir.
# scope="module": bolme bu dosyada yalnizca bir kez hesaplanir, tum testler ayni sonucu paylasir.
@pytest.fixture(scope="module")
def bolme():
    X, y = veri.yukle_veri()
    # test_size=0.3: verinin %30'u teste ayrilir. stratify=y: iki bolumde de sinif orani korunur.
    # random_state=42: bolme her calistirmada ayni olur, test tekrar uretilebilir.
    # Donen sira: egitim X, test X, egitim y, test y.
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)


# On isleme, doldurma ve olcekleme degerlerini yalnizca egitim bolumunden ogrenir, test verisi bu degerlerle donusturulur.
def test_egitim_istatistikleri_kullanilir(bolme):
    # Yalnizca X'ler gerekir, etiketler bu testte kullanilmaz.
    Xe, Xt, _, _ = bolme
    # Hat yalnizca egitim bolumune fit edilir (ogrenme burada olur), sonra test bolumu donusturulur.
    hat = onisleme_hatti().fit(Xe)
    Zt = hat.transform(Xt)
    # Donusum ciktisindaki sutun adlari. Sutunu ada gore bulmak icin kullanilir.
    ad = ozellik_adlari(hat)
    # elle: egitim medyani ile doldur, egitim ort/std ile olcekle
    # Her sayisal sutun icin beklenen sonuc elle hesaplanir ve hattin ciktisiyla karsilastirilir.
    for s in veri.SAYISAL:
        # Eksikleri doldurmak icin egitimin medyani kullanilir.
        med = Xe[s].median()
        # Egitim sutunu doldurulduktan sonra ortalama ve std bu doldurulmus sutundan alinir.
        egitim_dolu = Xe[s].fillna(med)
        # Test degerleri egitim medyaniyla doldurulur, egitim ortalamasi cikarilip egitim std'sine bolunur (z puani).
        # ddof=0: nufus std'si, StandardScaler'in kullandigi tanimla ayni olsun diye secilir.
        beklenen = (Xt[s].fillna(med) - egitim_dolu.mean()) / egitim_dolu.std(ddof=0)
        # Hat ciktisinin ilgili sutunu elle hesapla ayni olmali. Hat test verisinden istatistik ogrenseydi fark cikardi.
        assert np.allclose(Zt[:, ad.index(s)], beklenen), s
    # ca: egitimdeki en sik deger, egitim ort/std
    # ca sutununda eksikler medyanla degil en sik degerle (mod) doldurulur.
    mod = Xe["ca"].mode().iloc[0]
    e = Xe["ca"].fillna(mod)
    # Ayni z puani hesabi ca icin tekrarlanir.
    beklenen = (Xt["ca"].fillna(mod) - e.mean()) / e.std(ddof=0)
    assert np.allclose(Zt[:, ad.index("ca")], beklenen)


# Test bolumu uc degerlere cevrilse bile ogrenilen istatistikler degismez: test verisi ogrenmeyi etkilemez (sizinti yok).
def test_test_verisi_ogrenmeyi_etkilemez(bolme):
    Xe, Xt, _, _ = bolme
    # Birinci hat: yalnizca egitimle fit edilir ve egitim verisinin donusumu kaydedilir.
    hat1 = onisleme_hatti().fit(Xe)
    Z_egitim_1 = hat1.transform(Xe)
    # test bolumunu uc degerlerle degistir: egitimden ogrenilenler ayni kalmali
    # Sayisal sutunlar 1000 ile carpilip 777 eklenir. Bu degerler tum istatistikleri ciddi sekilde bozardi.
    Xt_bozuk = Xt.copy()
    Xt_bozuk[veri.SAYISAL] = Xt_bozuk[veri.SAYISAL] * 1000 + 777
    # Ikinci hat: ayni egitimle fit edilir, sonra bozuk test verisini donusturur.
    hat2 = onisleme_hatti().fit(Xe)
    _ = hat2.transform(Xt_bozuk)  # transform ogrenmemeli
    # Hat icindeki sayisal alt hatlar alinir: doldurucu ("doldur") ve olceklendirici ("olcek").
    sayisal1 = hat1.named_transformers_["sayisal"]
    sayisal2 = hat2.named_transformers_["sayisal"]
    # Doldurma degerleri (egitim medyanlari) iki hatta birebir ayni olmali. Degisirse transform sirasinda ogrenme olmus demektir.
    assert np.array_equal(sayisal1["doldur"].statistics_,
                          sayisal2["doldur"].statistics_)
    # Olcekleyicinin ortalamasi ve olcegi (std) de birebir ayni olmali, ayni gerekce.
    assert np.array_equal(sayisal1["olcek"].mean_, sayisal2["olcek"].mean_)
    assert np.array_equal(sayisal1["olcek"].scale_, sayisal2["olcek"].scale_)
    # Egitim verisinin donusumu de bozuk testten once ve sonra ayni cikmali.
    assert np.array_equal(Z_egitim_1, hat2.transform(Xe))
    # ogrenilenler egitimden: tum veriyle fit edilene esit DEGIL
    # Karsi kontrol: egitim ve test birlikte fit edilseydi ortalama degisirdi. Bu satir testin bos yere gecmedigini gosterir.
    tum = pd.concat([Xe, Xt])
    hat_tum = onisleme_hatti().fit(tum)
    assert not np.allclose(hat_tum.named_transformers_["sayisal"]["olcek"].mean_,
                           sayisal1["olcek"].mean_)


# Bir satirin donusumu ayni toplu icindeki diger satirlara bagli degildir (donusum satir basinadir).
def test_satir_bagimsizligi(bolme):
    """Bir satirin donusumu, ayni toplu icindeki diger satirlara bagli degil."""
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    # Tum test satirlari tek seferde donusturulur.
    toplu = hat.transform(Xt)
    # Ayni satirlar teker teker donusturulup alt alta dizilir. Iki sonuc ayni olmali.
    # Xt.iloc[[i]]: i. satiri tek satirlik tablo olarak verir.
    tek = np.vstack([hat.transform(Xt.iloc[[i]]) for i in range(len(Xt))])
    # Fark cikarsa donusum toplu icindeki diger satirlardan (ornegin toplu ortalamadan) etkileniyor demektir.
    assert np.allclose(toplu, tek)


# Egitimde hic gorulmemis bir kategori degeri hata vermez ve sonlu bir sonuc uretir.
def test_egitimde_olmayan_kategori_hata_vermez(bolme):
    Xe, Xt, _, _ = bolme
    hat = onisleme_hatti("onehot").fit(Xe)
    # Gogus agrisi (cp) sutunu egitimde olmayan 99 degeriyle degistirilir.
    Xg = Xt.copy()
    Xg["cp"] = 99.0
    Z = hat.transform(Xg)
    # Cikti sonlu olmali (NaN ya da sonsuz yok). Bilinmeyen kategori sifir vektorune doner, hata ya da NaN uretmez.
    assert np.isfinite(Z).all()


# Donusum sonrasi boyutlar beklenen sayidadir (one-hot ve ordinal kodlama) ve eksik deger kalmaz.
def test_boyutlar_ve_eksiksizlik(bolme):
    Xe, Xt, _, _ = bolme
    X, _ = veri.yukle_veri()
    # Yuklenen veride toplam 6 eksik var (ca icin 4, thal icin 2). Asagidaki "eksik kalmaz" iddiasi bunun uzerine kurulur.
    assert X.isna().sum().sum() == 6
    # One-hot kodlamali hat tum veriye fit edilir ve ciktisinin boyutu kontrol edilir.
    oh = onisleme_hatti("onehot").fit(X)
    Z = oh.transform(X)
    # 303 satir, 25 sutun: 5 sayisal ve ca icin 6, kategoriklerin (2+4+2+3+2+3+3) = 19 one-hot sutunu icin 19.
    assert Z.shape == (303, 25)  # 5 sayisal + ca + (2+4+2+3+2+3+3)
    # Dolduruldugu icin hicbir hucre NaN olmamali.
    assert not np.isnan(Z).any()
    # Ozellik adi listesi de 25 elemanli olmali, yani sutun adlari ciktiyla uyumlu.
    assert len(ozellik_adlari(oh)) == 25
    # Ordinal kodlamada kategorik sutunlar tek sutun kalir, bu yuzden 13 sutun beklenir.
    od = onisleme_hatti("ordinal").fit(X)
    Z2 = od.transform(X)
    assert Z2.shape == (303, 13)
    assert not np.isnan(Z2).any()
    # Sutun sirasi: sayisal, sirali (ca), kategorik. Siralama degisirse sonraki adimlar yanlis sutunu secer.
    assert ozellik_adlari(od) == veri.SAYISAL + veri.ORDINAL + veri.KATEGORIK
    # eksiksiz egitim bolumunde de test eksikleri doldurulur
    # Egitim bolumuyle fit edilen hat test bolumunu donusturunce de NaN kalmamali.
    assert not np.isnan(onisleme_hatti().fit(Xe).transform(Xt)).any()


# Tanimsiz kodlama adi acik bir hata ile reddedilir.
def test_gecersiz_kodlama():
    # "bilinmeyen" izin verilen kodlamalardan degil, hat uretilirken ValueError beklenir. Sessizce varsayilana dusmemeli.
    with pytest.raises(ValueError):
        onisleme_hatti("bilinmeyen")


# Olceklenmis sayisal sutunlar egitimde ortalamasi sifir, standart sapmasi bir olacak sekilde standartlanir.
def test_sayisal_olceklenmis_egitimde_ort_sifir_std_bir(bolme):
    Xe, _, _, _ = bolme
    hat = onisleme_hatti().fit(Xe)
    # Ilk 6 sutun: 5 sayisal ve ca. Bunlar olceklenir, sonraki sutunlar one-hot oldugu icin olceklenmez.
    Z = hat.transform(Xe)[:, :6]
    # Sutun ortalamalari 0, std'leri 1 olmali. atol=1e-9: kayan noktali hesap icin kabul edilen en buyuk mutlak fark.
    # Egitim verisi uzerinde bu esitlik tanim geregidir, bozulursa olcekleme calismiyor ya da yanlis sutuna uygulaniyor demektir.
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-9)


# K-Means icin ozel on isleme hatti yalnizca sayisal sutunlari kullanir ve egitim istatistikleriyle olcekler.
def test_kmeans_hatti(bolme):
    Xe, Xt, _, _ = bolme
    hat = kmeans_icin_hat().fit(Xe)
    Z = hat.transform(Xt)
    # Cikti satir sayisi test boyutu kadar, sutun sayisi 5 olmali (yalnizca 5 sayisal sutun).
    assert Z.shape == (len(Xt), 5)
    # Eksik deger kalmamali.
    assert not np.isnan(Z).any()
    # Cikti sutunlari tam olarak SAYISAL listesi olmali, kategorik sutun sizmamali.
    assert ozellik_adlari(hat) == veri.SAYISAL
    # Kolesterol sutunu icin elle hesap: egitim medyaniyla doldur, egitim ortalamasi ve std'siyle olcekle.
    med = Xe["chol"].median()
    e = Xe["chol"].fillna(med)
    # Z[:, 2]: chol, SAYISAL listesinde ucuncu siradadir (age, trestbps, chol).
    # Hat ciktisi elle hesapla ayniysa istatistikler egitimden gelmistir.
    assert np.allclose(Z[:, 2], (Xt["chol"].fillna(med) - e.mean()) / e.std(ddof=0))
