"""kaynak.kmeans testleri: kurulum, sizinti, tohum, kenar durumlar."""
# itertools.product: birden cok listenin tum kombinasyonlarini uretir (parametrize icin kullanilir). warnings: uyari filtreleme (kenar durum testinde kullanilir).
import itertools
import warnings

# numpy: sayisal diziler. pandas: tablo karsilastirma. pytest: test calistirici (fixture, parametrize, raises, approx buradan gelir).
import numpy as np
import pandas as pd
import pytest

# BaseEstimator ve TransformerMixin: scikit-learn uyumlu kendi sinifimizi yazmak icin taban siniflar. clone: ayni ayarlarla, egitilmemis yeni bir kopya uretir.
from sklearn.base import BaseEstimator, TransformerMixin, clone

# ConvergenceWarning: K-Means ayni noktalarda birlesen kume bulunca verdigi uyari turu.
from sklearn.exceptions import ConvergenceWarning

# RepeatedStratifiedKFold: sinif oranini koruyarak tekrarli kat bolmesi. Pipeline: adimlari zincirleyen sklearn nesnesi.
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

# Sinanan proje kodu: veri yukleme, capraz dogrulama ve K-Means ile ilgili sinif ve fonksiyonlar.
from kaynak import veri
from kaynak.degerlendirme import capraz_dogrula
from kaynak.kmeans import (SECILEN_PARAMETRELER, KumeEtiketSiniflandirici,
                           bootstrap_kararliligi, dis_olcutler,
                           en_iyi_kmeans_modeli, ic_olcut_tablosu,
                           kmeans_hatti, kume_tahmin_siniflandirici,
                           tohum_kararliligi)

# Denenen sadelestirme secenekleri: yok ya da 2 ve 3 bilesenli PCA.
SADE = [None, ("pca", 2), ("pca", 3)]
# Ozellik kumesi: yalnizca surekli ozellikler ya da tumu (kategorikler one-hot ile).
OZ = ["surekli", "tumu"]


# Veri yuklemesi modul basina bir kez yapilir (testleri hizlandirir).
# Fixture: testin parametre olarak adini yazdigi hazirlik fonksiyonu, pytest sonucu otomatik verir. scope="module": dosya basina bir kez calisir.
@pytest.fixture(scope="module")
def xy():
    # X: ozellik tablosu, y: 0/1 hedef.
    return veri.yukle_veri()


# Her sadelestirme ve ozellik kumesi kombinasyonunda hat dogru adimlarla kurulur, uc kume uretir ve capraz dogrulamada gecerli skorlar verir.
# parametrize: ayni test fonksiyonu listedeki her kombinasyon icin ayri bir test olarak calisir. product: 3 sadelestirme x 2 ozellik kumesi = 6 kombinasyon.
@pytest.mark.parametrize("sade,oz", list(itertools.product(SADE, OZ)))
def test_her_kombinasyon_kurulur_ve_calisir(xy, sade, oz):
    X, y = xy
    # Sinanan hat: 3 kume ile, parametrize'dan gelen secenekler verilir.
    kume = kmeans_hatti(k=3, sadelestirme=sade, ozellikler=oz)
    # ad: hattaki adim adlari. Her zaman "on" ile baslar "kmeans" ile biter, sadelestirme varsa araya "pca" girer.
    ad = [a for a, _ in kume.steps]
    # Sira beklenenden farkliysa sadelestirme yanlis yere eklenmis ya da hic eklenmemis demektir.
    assert ad == ["on"] + ([] if sade is None else ["pca"]) + ["kmeans"]
    # Hat tum veride fit edilir ve her satira bir kume numarasi atanir (K-Means etiket almadigi icin yalniz X verilir).
    atama = kume.fit(X).predict(X)
    # 3 kume istendi, atamada tam 0, 1 ve 2 gorulmeli. Eksikse bos kume olusmus ya da K yanlis uygulanmis demektir.
    assert set(np.unique(atama)) == {0, 1, 2}
    # kume[:-1]: son adim (kmeans) haric adimlar. Donusturulmus tabloda NaN kalirsa doldurma calismamis demektir.
    assert not np.isnan(kume[:-1].transform(X)).any()
    # Kume tabanli siniflandirici: kumeleri egitim etiketleriyle Hastalik var/yok tahminine cevirir. Capraz dogrulamada skorlanabilmesi icin gerekir.
    tahmin = kume_tahmin_siniflandirici(k=3, sadelestirme=sade, ozellikler=oz)
    # Hizli olsun diye 3 katli tek tekrarli bolme kullanilir.
    kat = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=42)
    tablo, _ = capraz_dogrula(tahmin, X, y, katmanlar=kat)
    # 3 kat istendi, tabloda 3 satir olmali.
    assert len(tablo) == 3
    # Dogruluk ve ROC AUC birer oran oldugu icin her kat 0 ile 1 arasinda olmali, disina cikarsa metrik hesabi bozuk demektir.
    assert tablo.dogruluk.between(0, 1).all()
    assert tablo.roc_auc.between(0, 1).all()


# Gecersiz ozellik kumesi ya da K-Means icin desteklenmeyen sadelestirme acik bir hata verir.
def test_gecersiz_secenekler():
    # pytest.raises: blok icinde belirtilen hata firlatilmazsa test basarisiz olur.
    # Taninmayan ozellik kumesi adi ("x") fit sirasinda ValueError vermeli.
    with pytest.raises(ValueError):
        kmeans_hatti(ozellikler="x").fit(veri.yukle_veri()[0])
    # K-Means icin ozellik secimi desteklenmez (etiket gerektirir), hat kurulurken ValueError vermeli.
    with pytest.raises(ValueError):
        kmeans_hatti(sadelestirme=("secim", 3))


# ---- Sizinti: kumeleme etiketi kullanmaz --------------------------------
# Kumeleme etiket kullanmaz: etiketler karistirilsa bile merkezler ve atamalar ayni kalir, yalnizca kume-etiket eslesmesi degisir.
def test_kumeleme_etikete_bagimsiz(xy):
    X, y = xy
    # y_karisik: ayni etiketlerin sabit tohumla karistirilmis hali. Etiketle ozellikler arasindaki bag kopar.
    rng = np.random.RandomState(0)
    y_karisik = rng.permutation(y.values)
    a = kume_tahmin_siniflandirici(k=3).fit(X, y)
    b = kume_tahmin_siniflandirici(k=3).fit(X, y_karisik)
    # Merkezler iki etiket dizisiyle de birebir ayni olmali. Farkliysa kumeleme etiketten etkileniyor, yani etiket sizintisi var demektir.
    np.testing.assert_array_equal(a["kume"].kmeans_.cluster_centers_,
                                  b["kume"].kmeans_.cluster_centers_)
    # eslesme ise etikete bagli olmali (test duyarli: etiket degisince oran degisir)
    # Karsi kontrol: kume basina Hastalik orani etiketten hesaplandigi icin degismeli. Degismezse ustteki esitlik bos yere gecmis olurdu.
    assert not np.allclose(a["kume"].kume_orani_, b["kume"].kume_orani_)
    # Yalniz kumeleme hatti (siniflandirici olmadan) icin de ayni: kume atamalari etiketten bagimsiz olmali.
    p = kmeans_hatti(k=3).fit(X, y)
    q = kmeans_hatti(k=3).fit(X, y_karisik)
    np.testing.assert_array_equal(p.predict(X), q.predict(X))


# Yardimci mutant: merkezleri egitim ve test verisiyle birlikte ogrenir (kasitli sizinti), olcutun duyarliligini gostermek icin.
class _SizintiliSiniflandirici(BaseEstimator):
    """Kasitli sizinti (mutasyon): merkezleri egitim+test ile ogrenir."""

    def __init__(self, test_X=None):
        # Sizdirilacak test verisi disaridan verilir.
        self.test_X = test_X

    def fit(self, X, y):
        # Egitim ve test satirlari alt alta birlestirilir. Test satirlarinin etiketi bilinmedigi icin 0 verilir, yalniz merkezlerin kaymasi onemlidir.
        tum = np.vstack([X, self.test_X])
        self.model_ = KumeEtiketSiniflandirici(k=3).fit(
            tum, np.concatenate([y, np.zeros(len(self.test_X), int)]))
        return self

    def predict(self, X):
        # Tahmin icin sizintili modelin tahmini kullanilir.
        return self.model_.predict(X)


# Yardimci: yalnizca egitim satirlarindan bagimsiz ogrenilen referans donusum, uretim hattiyla karsilastirmak icin.
def _referans_donusum(Xe, sade, oz):
    """Bagimsiz referans: yalnizca egitim satirlarindan ogrenilen donusum."""
    # Ice aktarmalar yalnizca bu fonksiyonda gerektigi icin burada yapilir.
    from sklearn.decomposition import PCA
    from kaynak.veri import kmeans_icin_hat, onisleme_hatti
    # on: on isleme hatti, yalniz egitim satirlariyla fit edilir. Surekli kume icin yalniz surekli sutunlar, tumu icin one-hot kodlu tum sutunlar kullanilir.
    on = (kmeans_icin_hat() if oz == "surekli" else onisleme_hatti("onehot")).fit(Xe)
    # PCA istenmediyse None kalir.
    pca = None
    # PCA istenirse yine yalniz egitim satirlarinin on islenmis haliyle fit edilir.
    if sade is not None:
        pca = PCA(n_components=sade[1], random_state=42).fit(on.transform(Xe))
    # Dondurulen fonksiyon: herhangi bir tabloyu egitimden ogrenilmis donusumlerle cevirir.
    return lambda Xq: (pca.transform(on.transform(Xq)) if pca is not None
                       else on.transform(Xq))


# Uretim hattindaki doldurma, olcekleme, PCA, merkezler ve kume-etiket eslesmesi yalnizca egitim satirlarindan ogrenilir (sizinti yok).
@pytest.mark.parametrize("sade,oz", list(itertools.product(SADE, OZ)))
def test_uretim_hatti_yalnizca_egitimden_ogrenir(xy, sade, oz):
    """Uretim hattinin ogrendigi doldurma/olcekleme/PCA/merkez/esleme, yalnizca egitim satirlarindan bagimsiz hesaplananla ayni olmali. Hat egitim disindaki satirlarla (ornegin tum veriyle) kurulmus olsaydi donusum ve merkezler farkli cikar ve bu test duser."""
    # KMeans bu testte bagimsiz referans merkezleri icin dogrudan kullanilir.
    from sklearn.cluster import KMeans
    X, y = xy
    # Ilk 200 satir egitim, son 103 satir test olarak ayrilir (toplam 303 hasta).
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    Xe, ye = X.iloc[egitim], y.iloc[egitim]
    # Uretim hatti yalniz egitim satirlariyla fit edilir.
    m = kume_tahmin_siniflandirici(k=3, sadelestirme=sade, ozellikler=oz).fit(Xe, ye)
    # Bagimsiz referans donusumu: ayni egitim satirlarindan ayri bir kodla ogrenilir.
    donusum = _referans_donusum(Xe, sade, oz)
    # (1) Test satirlarinin donusumu egitimden ogrenilmis parametrelerle yapilir
    # Uretim hattinin donusumu (son adim haric) test satirlarinda referansla ayni sayilari vermeli. Farkliysa uretim hatti doldurma, olcek ya da PCA'yi baska veriyle ogrenmis demektir.
    np.testing.assert_allclose(m[:-1].transform(X.iloc[test]),
                               donusum(X.iloc[test]), atol=1e-9)
    # (2) Merkezler ve esleme, egitim donusumunden bagimsiz hesaplananla ayni
    # km: referans K-Means. Ayni ayarlar (K=3, n_init=20, tohum 42) ve yalniz egitim donusumu ile kurulur.
    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(donusum(Xe))
    # Uretim hattinin merkezleri referans merkezlerle ayni olmali.
    np.testing.assert_allclose(m["kume"].kmeans_.cluster_centers_,
                               km.cluster_centers_, atol=1e-9)
    # oran: referans kumelerin her birindeki egitim Hastalik orani (etiket ortalamasi, etiketler 0/1 oldugu icin). Uretim hattinin kume_orani_ degeriyle ayni olmali.
    oran = np.array([ye.values[km.labels_ == j].mean() for j in range(3)])
    np.testing.assert_allclose(m["kume"].kume_orani_, oran)


# Egitim satirlari bozulunca ogrenilenler degisir, test satirlari ve etiketleri bozulunca degismez.
def test_egitim_satirlari_bozulunca_ogrenilen_degisir_test_bozulunca_degismez(xy):
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)

    # Ic yardimci: verilen tabloyla yalniz egitim satirlarini kullanarak hatti egitir, ogrenilenleri dondurur.
    def ogren(Xb, yb):
        m = kume_tahmin_siniflandirici(k=3).fit(Xb.iloc[egitim], yb.iloc[egitim])
        # Ogrenilenler: (1) ilk 5 satirin donusumu (olcek ve doldurma etkisi), (2) merkezler, (3) kume Hastalik oranlari. Sonradan degismesin diye kopyalanir.
        return (m[:-1].transform(X.iloc[:5]).copy(),
                m["kume"].kmeans_.cluster_centers_.copy(),
                m["kume"].kume_orani_.copy())

    # Referans: bozulmamis veriyle ogrenilenler.
    temel = ogren(X, y)
    # Xt, yt: yalniz test satirlari 1000 kat buyutulmus ve etiketleri ters cevrilmis kopya.
    Xt, yt = X.copy(), y.copy()
    Xt.iloc[test, :] = Xt.iloc[test, :] * 1000
    yt.iloc[test] = 1 - yt.iloc[test]
    # Test satirlari bozuldu ama uc ogrenilen de birebir ayni olmali. Degisirse hat test satirlarindan ogrenmis, yani sizinti var demektir.
    for a, b in zip(temel, ogren(Xt, yt)):
        np.testing.assert_array_equal(a, b)
    # Xe, ye: bu sefer egitim satirlari bozulur (ilk 100 egitim satiri 3 kat buyutulur, egitim etiketlerinin hepsi ters cevrilir).
    Xe, ye = X.copy(), y.copy()
    Xe.iloc[egitim[:100], :] = Xe.iloc[egitim[:100], :] * 3
    ye.iloc[egitim] = 1 - ye.iloc[egitim]
    donusum, merkez, oran = ogren(Xe, ye)
    # Karsi kontrol: egitim bozulunca uc ogrenilen de degismeli. Degismezse ustteki esitlikler bos yere gecmis olurdu.
    assert not np.allclose(donusum, temel[0])
    assert not np.allclose(merkez, temel[1])
    assert not np.allclose(oran, temel[2])


# Yalnizca testin kendi duyarliligini gosterir: test verisiyle kurulan sizintili surum merkezleri degistirir, yani olcut sizintiyi gorebilir.
def test_olcut_duyarliligi_kendi_sizintili_mutantimiz(xy):
    """Yalnizca testin kendi duyarliligini gosterir (uretim kodunu sinamaz): test icinde yazilmis sizintili bir surum merkezleri degistirir."""
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    # Z: on isleme adimi yalniz egitim satirlariyla fit edilir. Ze ve Zt: egitim ve test satirlarinin donusmus hali.
    Z = clone(kmeans_hatti(k=3).named_steps["on"]).fit(X.iloc[egitim])
    Ze, Zt = Z.transform(X.iloc[egitim]), Z.transform(X.iloc[test])
    # temiz: yalniz egitim ile kurulan siniflandirici. sizinti: ayni egitim verisine test satirlari da eklenerek kurulan mutant.
    temiz = KumeEtiketSiniflandirici(k=3).fit(Ze, y.iloc[egitim])
    sizinti = _SizintiliSiniflandirici(test_X=Zt).fit(Ze, y.iloc[egitim].values)
    # fark: iki modelin merkezleri arasindaki en buyuk mutlak fark.
    fark = np.abs(temiz.kmeans_.cluster_centers_
                  - sizinti.model_.kmeans_.cluster_centers_).max()
    # Test verisi merkezleri belirgin sekilde kaydirmali. Kaymazsa merkez karsilastirmasi sizintiyi goremez ve diger testlerin esitlikleri bir sey kanitlamaz.
    assert fark > 1e-3


# Yardimci adim: kendinden sonraki adima giren egitim satirlarinin indekslerini kaydeder.
class _Gozcu(BaseEstimator, TransformerMixin):
    """Kendinden sonraki adima giren fit verisinin indekslerini kaydeder."""

    def __init__(self):
        # Henuz fit edilmedi, kayit bos.
        self.indeks = None

    def fit(self, X, y=None):
        # Fit'e gelen tablonun satir indekslerini saklar. Hangi hastalarin egitime girdigini gosterir.
        self.indeks = set(X.index)
        return self

    def transform(self, X):
        # Saydam: veriyi degistirmeden gecirir, hattin sonucunu etkilemez.
        return X


# Yardimci mutant: fit sirasinda tum veriyi ilk adima verir (kasitli sizinti).
class _SizintiliHat(Pipeline):
    """Mutasyon: fit'te ilk adima tum veriyi verir."""
    # Sizdirilacak tum veri sinif ozelligi olarak testte atanir.
    tum_X = None

    def fit(self, X, y=None, **kw):
        # Gelen egitim tablosu yok sayilir, yerine tum veri verilir. Etiket dizisi, eksik kalan satirlar icin 0 ile tum veri uzunluguna tamamlanir.
        return super().fit(type(self).tum_X, None if y is None else
                           np.concatenate([y, np.zeros(len(type(self).tum_X)
                                                       - len(y), int)]))


# Hatta fit yalnizca egitim satirlarini gorur, test satirlari hic girmez. Sizintili surumde gozcu bunu yakalar.
def test_fit_yalnizca_egitim_satirlarini_gorur_gozcu(xy):
    X, y = xy
    egitim, test = np.arange(0, 200), np.arange(200, 303)
    # Gozcu, siniflandirici hattinin en basina konur ve ilk adimin gordugu satirlari kaydeder.
    hat = Pipeline([("gozcu", _Gozcu()),
                    *kume_tahmin_siniflandirici(k=3).steps])
    hat.fit(X.iloc[egitim], y.iloc[egitim])
    gorulen = hat.named_steps["gozcu"].indeks
    # Gozcunun gordugu satirlar tam olarak egitim satirlari olmali. Fazlaysa ya da farkliysa hat disaridan baska satir gormus demektir.
    assert gorulen == set(X.index[egitim])
    # Test satirlariyla hic kesisim olmamali. Kesisim varsa test satirlari egitime sizmistir.
    assert gorulen.isdisjoint(set(X.index[test]))
    # test-ici sizintili hat (yalnizca gozcunun duyarliligini gosterir)
    # Karsi kontrol: kasitli sizintili hatta gozcu test satirlarini gormeli. Gormezse gozcu sizintiyi yakalayamaz ve ustteki kontroller bos yere gecmis olurdu.
    _SizintiliHat.tum_X = X
    sizinti = _SizintiliHat([("gozcu", _Gozcu()),
                             *kume_tahmin_siniflandirici(k=3).steps])
    sizinti.fit(X.iloc[egitim], y.iloc[egitim].values)
    assert not sizinti.named_steps["gozcu"].indeks.isdisjoint(
        set(X.index[test]))


# ---- Tohum, secilen model, kenar durumlar ----------------------------------
# Ayni tohumla K-Means ve ic olcut tablosu iki calistirmada birebir ayni sonucu verir.
def test_tohum_sabit(xy):
    X, _ = xy
    # Ayni ayarlarla iki kez kurulup atama yapilir. Hatlar rastgele tohumu sabit tuttugu icin atamalar birebir ayni olmali.
    a = kmeans_hatti(k=4, ozellikler="tumu").fit(X).predict(X)
    b = kmeans_hatti(k=4, ozellikler="tumu").fit(X).predict(X)
    np.testing.assert_array_equal(a, b)
    # Ic olcut tablosu da (inertia, silhouette vb.) ayni rastgele veriyle iki kez hesaplanir ve tablolar ayni olmali. Farkliysa tablo tekrar uretilemiyor demektir.
    ic1 = ic_olcut_tablosu(np.random.RandomState(1).randn(60, 3), range(2, 4))
    ic2 = ic_olcut_tablosu(np.random.RandomState(1).randn(60, 3), range(2, 4))
    pd.testing.assert_frame_equal(ic1, ic2)


# Nihai K-Means modeli fit edilmemis gelir, secilen K ve n_init degerlerini ve sabit tohumu tasir.
def test_en_iyi_model_fit_edilmemis_ve_tutarli():
    m = en_iyi_kmeans_modeli()
    # cluster_centers_ yalnizca fit sonrasi olusur. Varsa model disaridan egitilmis gelmis demektir.
    assert not hasattr(m.named_steps["kmeans"], "cluster_centers_")
    # Modeldeki K ve n_init degerleri secilen parametrelerle ayni olmali, tohum projenin ortak tohumu olan 42 olmali.
    assert m.named_steps["kmeans"].n_clusters == SECILEN_PARAMETRELER["k"]
    assert m.named_steps["kmeans"].n_init == SECILEN_PARAMETRELER["n_init"]
    assert m.named_steps["kmeans"].random_state == 42
    # PCA adimi yalniz secilen sadelestirme None degilse hatta bulunmali.
    assert ("pca" in m.named_steps) == (SECILEN_PARAMETRELER["sadelestirme"]
                                        is not None)


# Kume tabanli siniflandiricinin olasiliklari 0 ile 1 arasindadir, satir toplami 1'dir ve sinif tahmini olasilikla tutarlidir.
def test_predict_proba_aralik_ve_tutarlilik(xy):
    X, y = xy
    m = kume_tahmin_siniflandirici(k=4).fit(X, y)
    # p: her satir icin iki sutunlu olasilik tablosu (sutun 0: Hastalik yok, sutun 1: Hastalik var).
    p = m.predict_proba(X)
    # Sekil (satir sayisi, 2) olmali.
    assert p.shape == (len(X), 2)
    # Her olasilik 0 ile 1 arasinda olmali.
    assert ((p >= 0) & (p <= 1)).all()
    # Her satirin iki olasiligi toplami 1 olmali.
    np.testing.assert_allclose(p.sum(axis=1), 1)
    # Sinif tahmini, Hastalik var olasiligi 0,5'ten buyukse 1 olmali. Tutarsizsa predict ile predict_proba baska seyler soyluyor demektir.
    np.testing.assert_array_equal(m.predict(X), (p[:, 1] > 0.5).astype(int))


# Egitim etiketleri tek sinifsa model cokmez, hep o sinifi tahmin eder.
def test_tek_sinifli_egitim_cokmez(xy):
    X, _ = xy
    # Tum etiketler 1: egitimde hic Hastalik yok sinifi yok.
    m = kume_tahmin_siniflandirici(k=3).fit(X, np.ones(len(X), int))
    # Her tahmin 1 olmali, olasilik da kesin 1 olmali.
    assert (m.predict(X) == 1).all()
    assert (m.predict_proba(X)[:, 1] == 1).all()


# Ayni noktalardan olusan (bos ya da birlesen kume olusturan) veride model cokmez, olasiliklar gecerli kalir.
def test_bos_kume_ve_esitlik_cokmez():
    # Ayni noktalar: KMeans bos/birlesik kume uyarisi verebilir, cokmemeli.
    # Z: 6 satirin hepsi sifir noktasi, yani hepsi ayni nokta. 3 kume istendiginde kumeler bos ya da birlesik kalir.
    Z = np.zeros((6, 2))
    y = np.array([0, 1, 0, 1, 0, 1])
    # catch_warnings: blok icindeki uyarilari yerel olarak filtreler. Beklenen ConvergenceWarning yok sayilir, baska uyarilar etkilenmez.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = KumeEtiketSiniflandirici(k=3, n_init=2).fit(Z, y)
    p = m.predict_proba(Z)
    # Bos kume olsa bile olasiliklar gecerli aralikta olmali ve tahminler yalniz 0 ya da 1 olmali.
    assert ((p >= 0) & (p <= 1)).all()
    assert set(m.predict(Z)) <= {0, 1}


# K verilmediginde en uygun K yalnizca egitim satirlarindan secilir.
def test_ic_secilen_k_egitimden(xy):
    X, y = xy
    # k=None: K, egitim bolumunde silhouette ile secilir. Burada yalniz ilk 150 satir egitim olarak verilir.
    m = kume_tahmin_siniflandirici(k=None).fit(X.iloc[:150], y.iloc[:150])
    # Secilen K, denenen aralik olan 2 ile 10 arasinda olmali.
    assert m["kume"].k_secilen_ in range(2, 11)


# Yardimci olcut ve kararlilik fonksiyonlari: ic olcut tablosu, dis olcutler (ARI, saflik), tohum ve bootstrap kararliligi beklenen bicimde calisir.
def test_yardimcilar(xy):
    X, y = xy
    # Z: K=2 hattinin on isleme sonrasi tablosu. Ic olcut tablosu K=2, 3, 4 icin hesaplanir.
    Z = kmeans_hatti(k=2).fit(X)[:-1].transform(X)
    tablo = ic_olcut_tablosu(Z, range(2, 5))
    # Tablodaki K sutunu denenen degerleri sirasiyla icermeli.
    assert list(tablo.k) == [2, 3, 4]
    # K arttikca inertia (kume ici kareler toplami) azalmali. Artarsa K-Means hesabi hatali demektir.
    assert tablo.inertia.is_monotonic_decreasing
    # Mukemmel eslesme: etiketler kendisiyle karsilastirilinca ARI 1 ve saflik 1 olmali. approx: kayan nokta yuvarlama farkina izin verir.
    mukemmel = dis_olcutler(y, y.values)
    assert mukemmel["ari"] == pytest.approx(1) and mukemmel["saflik"] == 1
    # Rastgele 0/1 atamada ARI sifira yakin olmali (sansa bagli uyum duzeltilir). 0,1'den buyukse olcut sans uyumunu ayiklamiyor demektir.
    rastgele = dis_olcutler(y, np.random.RandomState(0).randint(0, 2, len(y)))
    assert abs(rastgele["ari"]) < 0.1
    # Tohum kararliligi 5 tohum icin calisir: 5 inertia degeri ve 5 tohumun ikili kombinasyonlari (5 x 4 / 2 = 10) donmeli.
    ine, ikili, _ = tohum_kararliligi(kmeans_hatti(k=2), X, range(5))
    assert len(ine) == 5 and len(ikili) == 10
    # ref: tum veriyle elde edilen referans atama. Bootstrap her tekrarda ornekleme yapip bu atamayla karsilastirir.
    ref = kmeans_hatti(k=2).fit(X).predict(X)
    b = bootstrap_kararliligi(kmeans_hatti(k=2), X, ref, n_tekrar=5)
    # 5 tekrar icin 5 deger donmeli ve benzerlik olcusu 1'i asmamali.
    assert len(b) == 5 and (b <= 1).all()
