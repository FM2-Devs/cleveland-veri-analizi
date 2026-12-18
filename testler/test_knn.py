"""kaynak.knn testleri: kurulum, sizinti, olceklemesiz hat, nihai model, tohum."""
# itertools.product: birden cok listenin tum kombinasyonlarini uretir (parametrize icin kullanilir).
import itertools

# numpy: sayisal diziler. pytest: test calistirici (fixture, parametrize, raises buradan gelir).
import numpy as np
import pytest

# BaseEstimator ve TransformerMixin: scikit-learn uyumlu kendi adimimizi yazmak icin taban siniflar. clone: ayni ayarlarla, egitilmemis yeni bir kopya uretir.
from sklearn.base import BaseEstimator, TransformerMixin, clone

# RepeatedStratifiedKFold: sinif oranini koruyarak tekrarli kat bolmesi. cross_validate: verilen bolmelerle egit ve sina.
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

# Pipeline: adimlari zincirleyen sklearn nesnesi.
from sklearn.pipeline import Pipeline

# Sinanan proje kodu: veri yukleme, capraz dogrulama, K-NN hatti ve nihai model.
from kaynak import veri
from kaynak.degerlendirme import capraz_dogrula
from kaynak.knn import SECILEN_PARAMETRELER, en_iyi_knn_modeli, knn_hatti
from kaynak.veri import ozellik_adlari

# Denenen sadelestirme secenekleri: yok, ozellik secimi (iki olcutle) ve PCA.
SADE = [None, ("secim", 8), ("secim", 8, "mutual_info"), ("pca", 5)]


# Veri yuklemesi modul basina bir kez yapilir (testleri hizlandirir).
# Fixture: testin parametre olarak adini yazdigi hazirlik fonksiyonu, pytest sonucu otomatik verir. scope="module": dosya basina bir kez calisir.
@pytest.fixture(scope="module")
def xy():
    # X: ozellik tablosu, y: 0/1 hedef.
    return veri.yukle_veri()


# Her sadelestirme, olcekleme ve kodlama kombinasyonu icin hat dogru adimlarla kurulur, calisir ve eksik deger birakmaz.
# parametrize: ayni test fonksiyonu listedeki her kombinasyon icin ayri bir test olarak calisir. product: 4 sadelestirme x 2 olcekleme x 2 kodlama = 16 kombinasyon.
@pytest.mark.parametrize("sade,olceksiz,kodlama",
                         list(itertools.product(SADE, [False, True],
                                                ["onehot", "ordinal"])))
def test_her_kombinasyon_kurulur_ve_calisir(xy, sade, olceksiz, kodlama):
    X, y = xy
    # Sinanan hat: K=7 ile, parametrize'dan gelen secenekler verilir.
    model = knn_hatti(k=7, sadelestirme=sade, olceklemesiz=olceksiz,
                      kodlama=kodlama)
    # Donen nesne Pipeline olmali, baska bir tur ise hat kurulumu bozulmus demektir.
    assert isinstance(model, Pipeline)
    # ad: hattaki adim adlari sirasiyla.
    ad = [a for a, _ in model.steps]
    # beklenen: her zaman "on" ile baslar "knn" ile biter, sadelestirme varsa araya "sec" (ozellik secimi) ya da "pca" girer.
    beklenen = ["on"] + ([] if sade is None else
                         ["sec" if sade[0] == "secim" else "pca"]) + ["knn"]
    # Adim sirasi beklenenle ayni degilse sadelestirme yanlis yere eklenmis ya da hic eklenmemis demektir.
    assert ad == beklenen
    # Hizli olsun diye 3 katli tek tekrarli bolme kullanilir.
    kat = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=42)
    tablo, ozet = capraz_dogrula(model, X, y, katmanlar=kat)
    # 3 kat istendi, tabloda 3 satir olmali. Farkliysa capraz dogrulama eksik ya da fazla kat calistirmis demektir.
    assert len(tablo) == 3
    # Dogruluk bir oran oldugu icin her kat 0 ile 1 arasinda olmali, disina cikarsa metrik hesabi bozuk demektir.
    assert tablo.dogruluk.between(0, 1).all()
    # eksik deger kalmaz
    # model[:-1]: son adim (knn) haric tum adimlar, yani yalnizca on isleme ve sadelestirme. Tum veride fit edilip donusturulur.
    Z = model[:-1].fit(X, y).transform(X)
    # Donusturulmus tabloda NaN kalirsa doldurma adimi calismamis ve K-NN eksik degerle hata verecek demektir.
    assert not np.isnan(Z).any()


# Gecersiz sadelestirme ya da kodlama secenegi acik bir hata verir.
def test_gecersiz_secenekler():
    # pytest.raises: blok icinde belirtilen hata firlatilmazsa test basarisiz olur.
    # Taninmayan sadelestirme turu ("baska") ValueError vermeli, sessizce yok sayilirsa yanlis hat kurulur.
    with pytest.raises(ValueError):
        knn_hatti(sadelestirme=("baska", 3))
    # Taninmayan ozellik secimi olcutu ("yok") de ValueError vermeli.
    with pytest.raises(ValueError):
        knn_hatti(sadelestirme=("secim", 3, "yok"))
    # Taninmayan kodlama adi ("x") ValueError vermeli.
    with pytest.raises(ValueError):
        knn_hatti(kodlama="x", olceklemesiz=True)


# Yardimci adim: kendinden sonraki adima giren egitim verisini kaydeder, sizinti testlerinde kullanilir.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisini kaydeden saydam adim."""

    def __init__(self):
        # Henuz fit edilmedi, kayit bos.
        self.fit_verisi = None

    def fit(self, X, y=None):
        # Fit'e gelen veriyi kopyalayip saklar. Pipeline'da bu adimin onune konan bir gozcu, sonraki adimin gorecegi egitim verisini yakalar.
        self.fit_verisi = np.array(X, copy=True)
        return self

    def transform(self, X):
        # Saydam: veriyi degistirmeden gecirir, hattin sonucunu etkilemez.
        return X


# Yardimci: yalniz test satirlarinin ozelligini ve etiketini bozar, egitim satirlari ayni kalir.
def _bozulmus_kopya(X, y, test_ind, tohum=0):
    """Yalniz test satirlarinin ozelliklerini ve etiketlerini bozar."""
    # Sabit tohumlu uretec: bozma islemi her calistirmada ayni olur.
    rs = np.random.RandomState(tohum)
    # Orijinal veri degismesin diye kopyalar uzerinde calisilir.
    X2, y2 = X.copy(), y.copy()
    # Dort surekli sutunun yalniz secilen satirlari -1000 ile 1000 arasinda rastgele sayilarla degistirilir. Boylece bozulma belirgin olur.
    for ad in ["age", "trestbps", "chol", "thalach"]:
        X2.iloc[test_ind, X2.columns.get_loc(ad)] = rs.uniform(
            -1000, 1000, size=len(test_ind))
    # Ayni satirlarin etiketi ters cevrilir (0 olan 1, 1 olan 0 olur).
    y2.iloc[test_ind] = 1 - y2.iloc[test_ind].values
    return X2, y2


# Yardimci: capraz dogrulamanin ilk katmaninin egitim ve test indekslerini verir.
def _bolme(X, y):
    # 5 katli, sabit tohumlu bolme. Her cagrida ayni bolme gelir.
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=42)
    # split ureteci ilk (egitim, test) indeks ciftini verir.
    return next(iter(kat.split(X, y)))


# Ozellik secimi ve PCA, capraz dogrulamada yalnizca egitim bolumunde ogrenilir, test satirlari bu adima girmez (sizinti yok).
# parametrize: uc sadelestirme turu icin ayri ayri calisir.
@pytest.mark.parametrize("sade", [("secim", 8), ("secim", 8, "mutual_info"),
                                  ("pca", 5)])
def test_sec_ve_pca_fit_verisi_yalniz_egitim_bolumudur(xy, sade):
    """CV benzeri bolmede secim/PCA adimina giren fit verisi yalniz egitimdir."""
    X, y = xy
    # tr: egitim satir indeksleri, te: test satir indeksleri.
    tr, te = _bolme(X, y)
    model = knn_hatti(sadelestirme=sade)
    # Sinanacak adimin hattaki adi.
    ad = "sec" if sade[0] == "secim" else "pca"
    # gozcuyu secim/PCA adiminin onune koy (ayni veriyi gorur)
    # Hattin adimlari listeye alinir, gozcu sinanacak adimin hemen onune eklenir ve yeni bir Pipeline kurulur.
    adimlar = list(model.steps)
    i = [a for a, _ in adimlar].index(ad)
    adimlar.insert(i, ("gozcu", _Gozcu()))
    boru = Pipeline(adimlar)
    # cv=[(tr, te)]: capraz dogrulama yerine yalnizca bu tek bolme calistirilir. return_estimator=True: fit edilmis hat da geri verilir ki gozcuye bakilabilsin.
    res = cross_validate(boru, X, y, cv=[(tr, te)], return_estimator=True,
                         scoring="accuracy")
    # Gozcunun kaydettigi, secim/PCA adimina giren veri.
    kayit = res["estimator"][0]["gozcu"].fit_verisi
    # Kayit satir sayisi egitim satir sayisina esit olmali. Fazlaysa test satirlari da fit'e girmis, yani sizinti var demektir.
    assert kayit.shape[0] == len(tr)
    # kayit, yalniz egitim satirlarindan elde edilen on islemeyle ozdestir
    # Bagimsiz kontrol: on isleme adimi yalniz egitim satirlariyla fit edilip egitim satirlarina uygulanir.
    on = clone(model["on"]).fit(X.iloc[tr], y.iloc[tr])
    # Gozcunun gordugu veri bu bagimsiz hesapla ayni olmali. Farkliysa on isleme baska veriyle ogrenilmis demektir.
    assert np.allclose(kayit, on.transform(X.iloc[tr]))
    # test satirlarini iceren (tum veri) bir fit farkli olurdu
    # Karsi kontrol: on isleme tum veriyle fit edilirse sutun ortalamalari degisir. Bu, ustteki esitligin bos yere gecmedigini, sizintiyi yakalayabildigini gosterir.
    tum = clone(model["on"]).fit(X, y).transform(X)
    assert not np.allclose(kayit.mean(axis=0), tum.mean(axis=0))


# Yalniz test satirlari ve etiketleri bozulursa secim ve PCA ayni kalir, egitim satirlari bozulursa degisir (olcut sizintiyi yakalayabilir).
@pytest.mark.parametrize("sade", [("secim", 8), ("secim", 8, "mutual_info"),
                                  ("pca", 5)])
def test_test_bolumunu_ve_etiketini_bozmak_ogrenileni_degistirmez(xy, sade):
    """CV icinde yalniz test satirlari/etiketleri bozulursa secim/PCA ayni kalir."""
    X, y = xy
    tr, te = _bolme(X, y)
    ad = "sec" if sade[0] == "secim" else "pca"

    # Ic yardimci: verilen veriyle tek bolmede hatti egitir, sadelestirme adiminin ogrendiklerini dondurur.
    def ogrenilen(Xa, ya):
        r = cross_validate(knn_hatti(sadelestirme=sade), Xa, ya,
                           cv=[(tr, te)], return_estimator=True,
                           scoring="accuracy")
        adim = r["estimator"][0][ad]
        # Ozellik secimi icin hangi sutunlarin secildigi ve sutun skorlari, PCA icin bilesenler ve ortalama karsilastirilir.
        if ad == "sec":
            return adim.get_support(), adim.scores_
        return adim.components_, adim.mean_

    # Yalniz test satirlari bozulmus kopya.
    X2, y2 = _bozulmus_kopya(X, y, te)
    # Bozmanin gercekten bir sey degistirdigini dogrular. Degismemisse asagidaki esitlik anlamsiz olurdu.
    assert not X2.iloc[te].equals(X.iloc[te])
    assert not np.array_equal(y2.iloc[te].values, y.iloc[te].values)
    a1, a2 = ogrenilen(X, y)
    b1, b2 = ogrenilen(X2, y2)
    # Test satirlari bozuldu ama ogrenilenler birebir ayni olmali. Degisirse sadelestirme test verisini gormus, yani sizinti var demektir.
    assert np.array_equal(a1, b1)
    assert np.array_equal(a2, b2)
    # duyarlilik kontrolu: egitim satirlari bozulursa ogrenilen degisir
    # Karsi kontrol: bu sefer egitim satirlari bozulur. Ogrenilen degismezse test hicbir seyi yakalayamaz, yani bos yere gecer.
    X3, y3 = _bozulmus_kopya(X, y, tr)
    c1, c2 = ogrenilen(X3, y3)
    assert not (np.array_equal(a1, c1) and np.allclose(a2, c2))


# Ozellik secimi skorlari egitim etiketlerinden gelir, test etiketlerinin cevrilmesi onu etkilemez.
def test_secim_egitim_etiketlerine_dayanir_test_etiketi_kullanilmaz(xy):
    X, y = xy
    tr, te = _bolme(X, y)

    # Ic yardimci: verilen etiketlerle tek bolmede hatti egitir, ozellik secimi skorlarini dondurur.
    def skorlar(ya):
        r = cross_validate(knn_hatti(sadelestirme=("secim", 8)), X, ya,
                           cv=[(tr, te)], return_estimator=True,
                           scoring="accuracy")
        return r["estimator"][0]["sec"].scores_

    # Referans: gercek etiketlerle elde edilen skorlar.
    temel = skorlar(y)
    # yalniz test etiketleri cevrilirse skorlar ayni
    y_te = y.copy()
    y_te.iloc[te] = 1 - y_te.iloc[te].values
    # Test etiketleri cevrildi ama skorlar ayni olmali. Degisirse secim test etiketine bakmis demektir.
    assert np.array_equal(temel, skorlar(y_te))
    # egitim etiketleri karistirilirsa skorlar degisir
    y_tr = y.copy()
    y_tr.iloc[tr] = np.random.RandomState(0).permutation(y_tr.iloc[tr].values)
    # Karsi kontrol: egitim etiketleri karistirilinca skorlar degismeli. Degismezse skorlar etiketten bagimsiz demektir ve ustteki esitlik bir sey kanitlamaz.
    assert not np.allclose(temel, skorlar(y_tr))


# PCA yalnizca egitim bolumunde ogrenilir, tahmin sirasinda bilesenler degismez ve tum veriyle ogrenilenden farklidir.
def test_pca_yalniz_egitimde_fit_edilir(xy):
    X, y = xy
    # Ilk 200 satir egitim, kalan satirlar test olarak ayrilir.
    Xe, ye = X.iloc[:200], y.iloc[:200]
    Xt = X.iloc[200:]
    m = knn_hatti(sadelestirme=("pca", 5)).fit(Xe, ye)
    # Egitimden sonraki PCA bilesenleri ve ortalamasi kopyalanip saklanir, sonra karsilastirilacak.
    bilesen = m["pca"].components_.copy()
    ort = m["pca"].mean_.copy()
    # Test satirlari ve ters siralanmis hali ile tahmin yapilir. Tahmin PCA'yi yeniden ogrenmemeli.
    m.predict(Xt)
    m.predict(Xt.iloc[::-1] * 1.0)
    # Tahminden sonra bilesenler ve ortalama birebir ayni olmali. Degisirse PCA tahmin sirasinda test verisiyle yeniden fit edilmis demektir.
    assert np.array_equal(bilesen, m["pca"].components_)
    assert np.array_equal(ort, m["pca"].mean_)
    # PCA ortalamasi egitim bolumunun donusturulmus ortalamasidir (olcek ortalama 0)
    # Ze: egitim satirlarinin on isleme sonrasi hali. PCA ortalamasi bunun sutun ortalamasina esit olmali, yani PCA yalniz egitimi gormus.
    Ze = m["on"].transform(Xe)
    assert np.allclose(ort, Ze.mean(axis=0))
    # tum veride fit edilirse farkli olur (test bolumu fit'e girmiyor)
    # Karsi kontrol: ayni hat tum veriyle fit edilince bilesenler farkli cikmali. Ayniysa ustteki karsilastirma ayirt edici degildir.
    tam = knn_hatti(sadelestirme=("pca", 5)).fit(X, y)
    assert (tam["pca"].components_.shape != bilesen.shape
            or not np.allclose(tam["pca"].components_, bilesen))


# Olceklemesiz hat olcekleme yapmaz (ham olcek korunur) ama doldurmayi egitim istatistikleriyle yine yapar.
def test_olceklemesiz_olcekleme_yapmaz_doldurma_yapar(xy):
    X, y = xy
    m = knn_hatti(olceklemesiz=True).fit(X, y)
    # Z: olceklemesiz on isleme ciktisi. ad: cikti sutun adlari.
    Z = m["on"].transform(X)
    ad = ozellik_adlari(m)
    # Doldurma yapildigi icin hic NaN kalmamali.
    assert not np.isnan(Z).any()
    # s: sutun standart sapmalari. Olcekleme olsaydi hepsi 1 olurdu.
    s = Z.std(axis=0)
    # Kolesterol ve yas sutunlarinin sapmasi buyuk, yani ham olcek korunmus. Sapma 1 civarinda olsaydi olcekleme yapilmis demektir.
    assert s[ad.index("chol")] > 10          # ham olcek korunur
    assert s[ad.index("age")] > 5
    assert not np.isclose(s[ad.index("chol")], 1.0, atol=0.5)
    # Karsi kontrol: olcekli hatta ilk 6 sutunun (5 sayisal sutun ve ca) sapmasi 1 olmali. Boylece olceklemesiz hattin farki gercekten olcekleme kapatmaktan geliyor.
    olcekli = knn_hatti().fit(X, y)["on"].transform(X)
    assert np.allclose(olcekli[:, :6].std(axis=0), 1.0)
    # doldurma: egitim medyani / en sik deger
    # Veride ca sutununda eksik deger olmali, yoksa asagidaki doldurma sinamasi bos kalir.
    assert X["ca"].isna().any()
    # i: ca degeri eksik olan ilk satirin etiketi. Doldurulan deger ca sutunundaki en sik deger (mode) olmali.
    i = X.index[X["ca"].isna()][0]
    assert Z[i, ad.index("ca")] == X["ca"].mode().iloc[0]
    # j: thal degeri eksik olan ilk satir. Kategorik doldurma en sik duzeyi verir, one-hot'ta bu duzeyin sutunu 1 olur ve digerleri 0 kalir, toplam 1 eder.
    j = X.index[X["thal"].isna()][0]
    thal_sutunlari = [k for k, a in enumerate(ad) if a.startswith("thal_")]
    assert Z[j, thal_sutunlari].sum() == 1.0   # en sik duzeyin one-hot'u


# Nihai model fit edilmemis gelir, secilen parametreleri tasir ve sectigi kodlamayla tutarlidir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli(xy):
    X, y = xy
    m = en_iyi_knn_modeli()
    assert isinstance(m, Pipeline)
    # classes_ yalnizca fit sonrasi olusur. Varsa model disaridan egitilmis gelmis demektir.
    assert not hasattr(m["knn"], "classes_")
    # Parametre sozlugunun anahtarlari tam bu dortlu olmali, eksik ya da fazla anahtar hatti kurarken hataya yol acar.
    assert set(SECILEN_PARAMETRELER) == {"k", "agirlik", "metrik", "kodlama"}
    knn = m["knn"]
    # Modeldeki K-NN ayarlari sozlukteki degerlerle ayni olmali. Farkliysa nihai model secilen ayarlarla kurulmamis demektir.
    assert knn.n_neighbors == SECILEN_PARAMETRELER["k"]
    assert knn.weights == SECILEN_PARAMETRELER["agirlik"]
    assert knn.metric == SECILEN_PARAMETRELER["metrik"]
    # kodlama: modelin on isleme adimi, ayni kodlamayla kurulan hatla ozdes
    # beklenen: ayni sozlukle elle kurulan hat. Modelin kodlama adimi bununla ayni siniftan olmali.
    beklenen = knn_hatti(**SECILEN_PARAMETRELER)
    assert m.get_params()["on__kategorik__kodla"].__class__ is \
        beklenen.get_params()["on__kategorik__kodla"].__class__
    # karsit: secilmeyen kodlama. Cikti sekli (sutun sayisi) one-hot ve ordinal icin farklidir, bu yuzden sekil kodlamanin ayirt edicisi olarak kullanilir.
    kod = SECILEN_PARAMETRELER["kodlama"]
    karsit = "ordinal" if kod == "onehot" else "onehot"
    diger = knn_hatti(kodlama=karsit)
    Zm = clone(m["on"]).fit(X, y).transform(X)
    # Modelin ciktisi beklenen hatla ayni sekilde, secilmeyen kodlamayla farkli sekilde olmali.
    assert Zm.shape == clone(beklenen["on"]).fit(X, y).transform(X).shape
    assert Zm.shape != clone(diger["on"]).fit(X, y).transform(X).shape
    # Model egitilip her satir icin bir tahmin uretebilmeli.
    assert m.fit(X, y).predict(X).shape == (len(X),)


# Ayni tohumla capraz dogrulama iki calistirmada birebir ayni sonucu verir (tekrar uretilebilirlik).
def test_tohum_sabit_ayni_sonuc(xy):
    X, y = xy
    # 5 kat x 2 tekrar, sabit tohum.
    kat = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    # mutual_info rastgelelik icerdigi icin tohum sorunu en cok orada gorulur. Uc sadelestirme secenegi sinanir.
    for sade in [None, ("secim", 8, "mutual_info"), ("pca", 5)]:
        a, _ = capraz_dogrula(knn_hatti(sadelestirme=sade), X, y, katmanlar=kat)
        # Ikinci calistirma: hat clone ile yeniden kurulur ve bolme nesnesi sifirdan, ayni tohumla uretilir.
        b, _ = capraz_dogrula(clone(knn_hatti(sadelestirme=sade)), X, y,
                              katmanlar=RepeatedStratifiedKFold(
                                  n_splits=5, n_repeats=2, random_state=42))
        # Iki sonuc tablosu hucre hucre ayni olmali. Farkliysa sonuclar tekrar uretilemiyor demektir.
        assert a.equals(b)
