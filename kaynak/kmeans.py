"""K-Means kumeleme hatti (Cleveland, etiketsiz) ve kume -> etiket siniflandirici.

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.kmeans import (kmeans_hatti, kume_tahmin_siniflandirici,
                               en_iyi_kmeans_modeli)
    X, y = yukle_veri()
    kume = kmeans_hatti(k=3).fit(X)            # etiket verilmez
    etiketler = kume.predict(X)
    tablo, ozet = capraz_dogrula(kume_tahmin_siniflandirici(k=2), X, y)

Ilkeler:
    - Kumelemeye etiket (y) hicbir zaman girmez. Etiket yalnizca dis dogrulamada (ARI, NMI, homojenlik, tamlik, saflik) ve kume -> etiket eslemesinde kullanilir.
    - K yalnizca ic olcutlerle (inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, kararlilik) secilir, etiketle ortusmeye bakilmaz.
    - Doldurma, olcekleme ve (varsa) PCA yalnizca Pipeline icinde, egitim bolumunde ogrenilir. Kume -> etiket esleme de yalnizca egitim bolumunden ogrenilir.
    - Egitim amaclidir, doktor yerine gecmez.

Pipeline adimlari (kumeleme): "on", istege bagli "pca", "kmeans".
Tahmin hatti: "on", istege bagli "pca", "kume" (KumeEtiketSiniflandirici).
"""
# numpy: dizi islemleri. pandas: ic olcut tablosu (DataFrame).
import numpy as np
import pandas as pd
# sklearn.base: BaseEstimator (get_params ve clone icin taban sinif) ve ClassifierMixin (siniflandirici sozlesmesi, score gibi), clone (ayni ayarlarla temiz model kopyasi).
from sklearn.base import BaseEstimator, ClassifierMixin, clone
# KMeans: kumeleme. PCA: sadelestirme kontrolu icin boyut azaltma.
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
# Olcutler: silhouette, Davies-Bouldin ve Calinski-Harabasz ic olcutlerdir (etiket gerektirmez).
# ARI, NMI, homogeneity ve completeness gercek etiketle karsilastiran dis olcutlerdir.
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             completeness_score, davies_bouldin_score,
                             homogeneity_score, normalized_mutual_info_score,
                             silhouette_score)
# Pipeline: on isleme ve model zinciri. resample: yerine koyarak ornekleme (bootstrap).
from sklearn.pipeline import Pipeline
from sklearn.utils import resample

# TOHUM: ortak rastgelelik tohumu. kmeans_icin_hat: yalnizca surekli sutunlarin hatti.
# onisleme_hatti: tum ozelliklerin hatti.
from kaynak.degerlendirme import TOHUM
from kaynak.veri import kmeans_icin_hat, onisleme_hatti

# K, tum veride yalnizca ic olcutlerle (silhouette) secildi, etiket kullanilmadi (hesap: defterler/03_kmeans.ipynb, sonuc: sonuclar/kmeans/ozet.md ve k_secimi_tablo.csv). Defterdeki assert K'nin bu sozlukle ayni oldugunu sinar.
SECILEN_PARAMETRELER = {
    # k: kume sayisi. K=2: silhouette 2-10 araliginda en yuksek (0,2374) K (hesap: defterler/03_kmeans.ipynb, sonuc: sonuclar/kmeans/k_secimi_tablo.csv ve ozet.md).
    "k": 2,
    # sadelestirme: None, yani PCA kullanilmaz. PCA yalnizca sadelestirme kontrolunde karsilastirma icin denenir.
    "sadelestirme": None,
    # n_init: K-Means'in farkli baslangic noktalariyla kac kez calistirilip en dusuk inertia'li sonucun alinacagi. Sabit birakildi, 1, 10, 20 ve 50 degerleri kontrol deneyinde denendi (kanit: defterler/06_kontrol_deneyleri.ipynb, sonuclar/kontrol/ozet.md ve kmeans_ninit_tablo.csv).
    "n_init": 20,
    # ozellikler: 'surekli' yalnizca 5 surekli sutunu kullanir. K-Means ortalama ve uzaklik kullandigi icin ikili ve kategorik sutunlara uygun degildir. 25 sutunluk karsilastirma sonucu sonuclar/kmeans/ozet.md ve sadelestirme_tablo.csv icindedir (hesap: defterler/03_kmeans.ipynb).
    "ozellikler": "surekli",
}


# K-Means nesnesi tek yerde kurulur, boylece tum kullanimlar ayni varsayilanlari paylasir.
def _kmeans(k, n_init, random_state):
    """KMeans nesnesi kurar, sonucu etkileyen varsayilanlar (scikit-learn 1.10) acik yazilir."""
    # n_clusters: kume sayisi. init='k-means++': baslangic merkezleri birbirinden uzak secilir, daha kararli sonuc verir. n_init: farkli baslangic sayisi. max_iter=300: en fazla yineleme.
    # tol=1e-4: gorece durma olcutu, merkez degisimi tol ile verinin ortalama varyansinin carpimindan kucuk kalinca durur (veri olcegine gore ayarlanir). algorithm='lloyd': klasik yinelemeli yontem. random_state: tekrar uretilebilirlik.
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=300,
                  tol=1e-4, algorithm="lloyd", random_state=random_state)


# Ozellik kumesine gore on isleme hatti: 'surekli' yalnizca 5 surekli sutun, 'tumu' tum ozellikler (one-hot dahil).
def _on_hat(ozellikler):
    # Yalnizca surekli sutunlar: medyan doldurma ve olcekleme (veri.kmeans_icin_hat).
    if ozellikler == "surekli":
        return kmeans_icin_hat()
    # Tum ozellikler: one-hot kodlamali standart on isleme (K-Means'in kategoriklerle uygunsuzlugunu gostermek icin).
    if ozellikler == "tumu":
        return onisleme_hatti("onehot")
    # Taninmayan secenek hata verir.
    raise ValueError("ozellikler 'surekli' veya 'tumu' olmali")


# On isleme ve istege bagli PCA adimlarini liste olarak kurar. Hem kumeleme hem tahmin hattinda ortak kullanilir.
def _on_adimlar(sadelestirme, ozellikler):
    adimlar = [("on", _on_hat(ozellikler))]
    if sadelestirme is not None:
        # K-Means icin yalnizca PCA sadelestirmesi desteklenir.
        if sadelestirme[0] != "pca":
            raise ValueError("sadelestirme None veya ('pca', n) olmali")
        # PCA: Pipeline icinde, egitim bolumunde ogrenilir. n_components: tutulan bilesen sayisi.
        # whiten=False: bilesenler birim varyansa olceklenmez, mesafe yapisi bozulmaz. random_state: tekrar uretilebilirlik.
        adimlar.append(("pca", PCA(n_components=sadelestirme[1],
                                   svd_solver="auto", whiten=False,
                                   random_state=TOHUM)))
    return adimlar


def kmeans_hatti(k=2, sadelestirme=None, n_init=20, ozellikler="surekli"):
    """Fit edilmemis K-Means Pipeline'i dondurur (etiketsiz kumeleme).

    k: kume sayisi. sadelestirme: None ya da ("pca", n_bilesen) (Pipeline icinde). n_init: baslangic sayisi (acik). ozellikler: "surekli" (5 surekli sutun) ya da "tumu" (one-hot, 25 sutun, K-Means'in kategoriklerle uygunsuzlugunu gostermek icin). random_state sabit (TOHUM).
    """
    # adimlar: on isleme ve istege bagli PCA.
    adimlar = _on_adimlar(sadelestirme, ozellikler)
    # Son adim K-Means. fit(X) etiket almaz, kumeleme etiketsizdir.
    adimlar.append(("kmeans", _kmeans(k, n_init, TOHUM)))
    return Pipeline(adimlar)


class KumeEtiketSiniflandirici(BaseEstimator, ClassifierMixin):
    """Egitimde kumele, her kumeye egitim cogunluk etiketini ata.

    fit(X, y): KMeans yalnizca X ile kurulur (y kumelemeye girmez), sonra her kumenin egitim Hastalik orani hesaplanir. k=None ise K, egitim bolumunde silhouette ile k_araligi icinden secilir (etiketsiz).
    predict: en yakin merkezin kumesinin cogunluk etiketi (oran > 0,5 ise 1, esitlikte egitim cogunlugu). predict_proba: kumenin egitim Hastalik orani (bos kume icin genel egitim orani).
    """

    # __init__ yalnizca parametreleri saklar, hesap yapmaz. scikit-learn kurali: clone ve get_params bu sayede calisir. k=None ise K egitim bolumunde silhouette ile secilir. k_araligi: K=None iken denenen degerler.
    def __init__(self, k=2, n_init=20, k_araligi=range(2, 11),
                 random_state=TOHUM):
        # Parametreler oldugu gibi saklanir, hicbir hesap yapilmaz.
        self.k = k
        self.n_init = n_init
        self.k_araligi = k_araligi
        self.random_state = random_state

    # Verilen k icin K-Means kurar ve X'e fit eder.
    def _kumele(self, X, k):
        return _kmeans(k, self.n_init, self.random_state).fit(X)

    def fit(self, X, y):
        # Pipeline'dan DataFrame ya da dizi gelebilir, float dizisine cevrilir.
        X = np.asarray(X, float)
        # y: 0/1 tam sayi. Yalnizca kume -> etiket eslemesinde kullanilir, kumelemeye girmez.
        y = np.asarray(y).astype(int)
        # K sabit degilse egitim bolumunde silhouette ile secilir. Etiket kullanilmaz, test bolumu gorulmez.
        if self.k is None:
            # en: simdiye kadarki en yuksek silhouette (baslangicta eksi sonsuz). en_k: o K.
            en, en_k = -np.inf, None
            for k in self.k_araligi:
                # Silhouette en az 2, en cok ornek sayisinin bir eksigi kadar kume ister, k >= ornek sayisi atlanir.
                if k >= len(X):
                    continue
                # Silhouette: her noktanin kendi kumesine yakinligi ile en yakin baska kumeye uzakligi karsilastirilir. -1 ile 1 arasidir, yuksek iyidir.
                s = silhouette_score(X, self._kumele(X, k).labels_)
                # Kesin buyuk karsilastirmasi: esitlikte ilk (kucuk) K kalir.
                if s > en:
                    en, en_k = s, k
            # Sonundaki alt cizgi: scikit-learn'de fit ile ogrenilen ozellik adlandirma kurali.
            self.k_secilen_ = en_k
        else:
            self.k_secilen_ = self.k
        # Secilen K ile son kumeleme. labels_: egitim noktalarinin kume numaralari.
        self.kmeans_ = self._kumele(X, self.k_secilen_)
        # classes_: siniflandirici sozlesmesi icin sinif listesi, predict_proba sutun sirasi ile ayni.
        self.classes_ = np.array([0, 1])
        # genel_oran_: egitimdeki Hastalik orani, bos kume ve esitlik durumlarinda yedek deger.
        self.genel_oran_ = float(y.mean())
        etiket = self.kmeans_.labels_
        # oran: kume basina Hastalik orani, once genel oranla doldurulur. Uyesi olmayan kume bu degerde kalir.
        oran = np.full(self.k_secilen_, self.genel_oran_)
        # kume_n_: kume basina egitim ornek sayisi.
        self.kume_n_ = np.zeros(self.k_secilen_, int)
        # Her kume icin uyeler secilir ve etiketlerin ortalamasi alinir. Etiket 0/1 oldugundan ortalama Hastalik oranidir.
        for j in range(self.k_secilen_):
            uye = etiket == j
            self.kume_n_[j] = int(uye.sum())
            if uye.any():
                oran[j] = y[uye].mean()
        # kume_orani_ saklanir, predict_proba bunu kullanir.
        self.kume_orani_ = oran
        # Oran tam 0,5 ise egitimin genel cogunlugu belirler.
        genel = int(self.genel_oran_ > 0.5)
        # Kume etiketi: oran > 0,5 ise 1 (Hastalik var), oran < 0,5 ise 0, esitse genel cogunluk.
        # Etiketler yalnizca egitim bolumunden ogrenilir.
        self.kume_etiketi_ = np.where(oran > 0.5, 1,
                                      np.where(oran < 0.5, 0, genel))
        return self

    def predict(self, X):
        # Her ornek en yakin merkezli kumeye atanir (kmeans_.predict), o kumenin etiketi verilir.
        return self.kume_etiketi_[self.kmeans_.predict(np.asarray(X, float))]

    def predict_proba(self, X):
        # p: ornegin kumesinin egitim Hastalik orani. Iki sutun: sinif 0 ve sinif 1 olasiligi.
        # Degerler kume basina sabittir, kalibre edilmis bir olasilik degil kume oranidir.
        p = self.kume_orani_[self.kmeans_.predict(np.asarray(X, float))]
        return np.column_stack([1 - p, p])


def kume_tahmin_siniflandirici(k=2, sadelestirme=None, n_init=20,
                               ozellikler="surekli"):
    """Fit edilmemis Pipeline: on isleme (+PCA) + KumeEtiketSiniflandirici.

    capraz_dogrula ile kullanilir. Doldurma, olcekleme, PCA, kumeleme ve kume -> etiket esleme yalnizca egitim bolumunde ogrenilir. k=None ise K egitim bolumunde silhouette ile secilir.
    """
    # On isleme (+PCA) adimlari.
    adimlar = _on_adimlar(sadelestirme, ozellikler)
    # Son adim: kumeleme ve kume -> etiket esleme. Esleme yalnizca egitim bolumunden ogrenilir.
    adimlar.append(("kume", KumeEtiketSiniflandirici(
        k=k, n_init=n_init, random_state=TOHUM)))
    return Pipeline(adimlar)


def en_iyi_kmeans_modeli():
    """SECILEN_PARAMETRELER ile fit edilmemis K-Means Pipeline'i dondurur."""
    return kmeans_hatti(**SECILEN_PARAMETRELER)


def ic_olcut_tablosu(Z, k_araligi=range(2, 11), n_init=20):
    """K basina ic olcutler (etiket kullanmaz). Z: donusturulmus matris.

    Sutunlar: k, inertia (dirsek), silhouette (yuksek iyi), davies_bouldin (dusuk iyi), calinski_harabasz (yuksek iyi).
    """
    # Her K icin ayri K-Means kurulur ve olcutler hesaplanir.
    satirlar = []
    for k in k_araligi:
        # Her K ayni tohumla kurulur, farklar yalnizca K'dan gelir.
        km = _kmeans(k, n_init, TOHUM).fit(Z)
        # inertia: noktalarin kume merkezine uzakliklarinin kareleri toplami (dirsek yontemi icin).
        # K arttikca hep azalir. silhouette yuksek iyi. davies_bouldin dusuk iyi (kume ici dagilimin kumeler arasi uzakliga orani). calinski_harabasz yuksek iyi (kumeler arasi ve kume ici varyans orani).
        satirlar.append({
            "k": k, "inertia": km.inertia_,
            "silhouette": silhouette_score(Z, km.labels_),
            "davies_bouldin": davies_bouldin_score(Z, km.labels_),
            "calinski_harabasz": calinski_harabasz_score(Z, km.labels_)})
    # Satir listesi DataFrame olur, K basina bir satir.
    return pd.DataFrame(satirlar)


def dis_olcutler(y, kume):
    """Kume atamasinin gercek etiketle ortusmesi (DIS dogrulama).

    Doner: ari, nmi, homojenlik, tamlik, saflik. Saflik: her kumenin cogunluk etiketine uyan nokta orani.
    """
    # Etiket ve kume numaralari dizi olarak alinir.
    y = np.asarray(y).astype(int)
    kume = np.asarray(kume)
    # Saflik: her kumede en cok gecen etiketin sayisi (bincount, minlength=2 ile iki sinif) tum kumelerde toplanir. Toplam ornek sayisina bolunur.
    dogru = sum(np.bincount(y[kume == j], minlength=2).max()
                for j in np.unique(kume))
    # ARI: sansa gore duzeltilmis benzerlik (0 rastgele, 1 tam eslesme). NMI: ortak bilginin 0-1 arasi normalize hali. Homojenlik: her kume tek sinif mi. Tamlik: her sinif tek kumede mi.
    return {"ari": adjusted_rand_score(y, kume),
            "nmi": normalized_mutual_info_score(y, kume),
            "homojenlik": homogeneity_score(y, kume),
            "tamlik": completeness_score(y, kume),
            "saflik": dogru / len(y)}


def tohum_kararliligi(model, X, tohumlar):
    """Farkli tohumlarla yeniden kumeleme: inertia ve ikili ARI.

    model: kmeans_hatti(...) (fit edilmemis). Her tohumda tek baslangicli (n_init=1) KMeans kullanilir ki tohum etkisi gorulsun. Doner: (inertia_dizisi, ikili_ari_dizisi, atamalar).
    """
    # atamalar: her tohumun kume atamalari. inertia: her tohumun inertia degeri.
    atamalar, inertia = [], []
    for t in tohumlar:
        # clone: temiz model kopyasi. set_params: Pipeline'daki K-Means'in tohumu degistirilir.
        # n_init=1: tek baslangic, aksi halde en iyi baslangic secilir ve tohum farki kaybolurdu.
        m = clone(model).set_params(kmeans__random_state=t, kmeans__n_init=1)
        m.fit(X)
        # predict(X): egitim noktalarinin kume atamasi.
        atamalar.append(m.predict(X))
        inertia.append(m.named_steps["kmeans"].inertia_)
    # Tohum ciftleri arasi ARI. ARI kume numaralarinin yer degistirmesinden etkilenmez, atamalarin benzerligini olcer.
    ikili = [adjusted_rand_score(atamalar[i], atamalar[j])
             for i in range(len(atamalar)) for j in range(i + 1, len(atamalar))]
    return np.array(inertia), np.array(ikili), atamalar


def bootstrap_kararliligi(model, X, referans, n_tekrar=100, tohum=TOHUM):
    """Bootstrap kararliligi: yeniden orneklemeyle kurulan kumelemenin tum noktalara atamasi ile referans atama arasindaki ARI dizisi.

    referans: tum veride kurulan modelin atamalari. Etiket kullanilmaz.
    """
    # Tohumlu rastgele sayi ureteci (RandomState). Ayni tohum ayni orneklemleri verir.
    rng = np.random.RandomState(tohum)
    ari = []
    for _ in range(n_tekrar):
        # resample: indeksleri yerine koyarak ornekler (bootstrap). Bir nokta birden cok kez gelebilir, bazilari hic gelmez. random_state=rng verilince her turda rng ilerler, her tur farkli ornekleme olur.
        idx = resample(np.arange(len(X)), random_state=rng)
        # Yeni orneklemle temiz model kurulup fit edilir.
        m = clone(model).fit(X.iloc[idx])
        # Tum noktalar (yalnizca orneklenenler degil) yeni modelle atanir ve referans atamayla ARI hesaplanir.
        ari.append(adjusted_rand_score(referans, m.predict(X)))
    return np.array(ari)
