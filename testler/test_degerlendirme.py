"""kaynak.degerlendirme testleri: CV ve metrikler, istatistiksel test, esik/hata analizi, sentez tablolari."""
# csv: CSV dosyalarini satir sozlukleri olarak okumak ve yazmak icin. io: bellekte metin tamponu (StringIO) icin. re: duzenli ifade aramasi icin.
import csv
import io
import re
# Path: dosya yollarini nesne olarak ele alir.
from pathlib import Path

# numpy ve pandas: dizi ve tablo islemleri. pytest: test cercevesi.
import numpy as np
import pandas as pd
import pytest
# stats: elle hesabi dogrulamak icin t dagilimi ve siradan t testi.
from scipy import stats
# BaseEstimator ve ClassifierMixin: sahte (gozcu) bir siniflandirici yazmak icin temel siniflar.
from sklearn.base import BaseEstimator, ClassifierMixin
# DummyClassifier: ozelliklere bakmadan sabit kurala gore tahmin eden taban model.
from sklearn.dummy import DummyClassifier
# Metrik fonksiyonlari: kendi metrik kodumuzu sklearn'in hazir sonuclariyla karsilastirmak icin.
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
# RepeatedStratifiedKFold: sinif oranini koruyarak tekrarli kat bolme.
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# dg: sinanan degerlendirme modulu. veri, knn_hatti, lr_hatti, taban_hatti, onisleme_hatti, yukle_veri: test girdilerini kuran yardimcilar.
from kaynak import degerlendirme as dg
from kaynak import veri
from kaynak.knn import knn_hatti
from kaynak.modeller import lr_hatti, taban_hatti
from kaynak.veri import onisleme_hatti, yukle_veri

# Proje kok klasoru: bu dosya testler klasorundedir, iki ust klasor proje kokudur.
KOK = Path(__file__).resolve().parent.parent


# ---- CV ve metrikler, istatistiksel test -------------------------------

# Yardimci: olcekli on isleme ile K-NN modeli (K=5).
def knn_model():
    # Pipeline: adimlari zincirler. Doldurma ve olcekleme yalnizca egitim katmaninda ogrenilir, bu yuzden hattin icinde durur.
    return Pipeline([("on", onisleme_hatti()),
                     ("knn", KNeighborsClassifier(n_neighbors=5))])


# Degerlendirme sabitleri (tohum, kat sayisi, tekrar, ic kat) beklenen degerlerdedir.
def test_sabitler():
    # Tohum 42, 5 katli CV, 10 tekrar, ic CV 5 kat. Biri sessizce degisirse tum sonuclar baska bolmelerle uretilir.
    assert (dg.TOHUM, dg.CV_KAT, dg.CV_TEKRAR, dg.IC_KAT) == (42, 5, 10, 5)


# Metrikler elle hesaplanmis karisiklik matrisinden dogru cikar ve sklearn ile ayni sonucu verir.
def test_metrikler_elle():
    # TN=3, FP=1, FN=2, TP=4
    # yg gercek etiketler (4 saglikli, 6 hasta), yt tahminlerdir. Sayim: gercek 0 ve tahmin 0 uc kez (TN), gercek 0 ve tahmin 1 bir kez (FP), gercek 1 ve tahmin 0 iki kez (FN), gercek 1 ve tahmin 1 dort kez (TP).
    yg = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    yt = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    m = dg.metrikler(yg, yt)
    # Karisiklik matrisi satirlari gercek sinif, sutunlari tahmin siniftir: [[TN, FP], [FN, TP]].
    assert np.array_equal(m["karisiklik"], [[3, 1], [2, 4]])
    # Dogruluk: dogru sayisi / toplam = (3+4)/10. approx: kayan noktali kucuk farklari tolere eder.
    assert m["dogruluk"] == pytest.approx(7 / 10)
    # Duyarlilik: gercek hastalarin kacini yakaladik, 4 / (4+2).
    assert m["duyarlilik"] == pytest.approx(4 / 6)   # TP/(TP+FN)
    # Ozgulluk: gercek saglikli olanlarin kacini dogru bildik, 3 / (3+1).
    assert m["ozgulluk"] == pytest.approx(3 / 4)     # TN/(TN+FP)
    # Kesinlik: hasta dedigimizin kacinin gercekten hasta oldugu, 4 / (4+1).
    assert m["kesinlik"] == pytest.approx(4 / 5)     # TP/(TP+FP)
    # F1: kesinlik (0,8) ile duyarlilik (4/6) harmonik ortalamasi, 2*k*d/(k+d).
    assert m["f1"] == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))
    # Dengeli dogruluk: duyarlilik ve ozgulluk ortalamasi. Sinif sayilari esit olmadiginda dogruluktan daha adil bir olcudur.
    assert m["dengeli_dogruluk"] == pytest.approx((4 / 6 + 3 / 4) / 2)
    # Skor verilmedigi icin ROC AUC hesaplanamaz ve sozlukte yer almamali.
    assert "roc_auc" not in m
    # sklearn ile capraz kontrol
    # Ayni sayilari sklearn'in hazir fonksiyonlari da vermeli. Elle yazilan formul ile kutuphane uyusmazsa hata bizim kodumuzdadir.
    assert m["f1"] == pytest.approx(f1_score(yg, yt))
    assert m["kesinlik"] == pytest.approx(precision_score(yg, yt))
    assert m["duyarlilik"] == pytest.approx(recall_score(yg, yt))
    assert m["dogruluk"] == pytest.approx(accuracy_score(yg, yt))
    assert m["dengeli_dogruluk"] == pytest.approx(balanced_accuracy_score(yg, yt))


# Pozitif sinif 'hastalik var' (1) olarak alinir: duyarlilik ve ozgulluk uc durumlarda dogru yonde cikar.
def test_pozitif_sinif_hastalik_var():
    # tum tahminler 1: duyarlilik 1, ozgulluk 0
    # Herkese hasta dendi: tum gercek hastalar yakalanir (duyarlilik 1), hicbir saglikli taninmaz (ozgulluk 0).
    m = dg.metrikler([0, 0, 1, 1, 1], [1, 1, 1, 1, 1])
    assert m["duyarlilik"] == 1.0 and m["ozgulluk"] == 0.0
    # Matris: 2 saglikli hepsi FP, 3 hasta hepsi TP.
    assert np.array_equal(m["karisiklik"], [[0, 2], [0, 3]])
    # tum tahminler 0: duyarlilik 0, ozgulluk 1, kesinlik payda 0 -> 0
    # Herkese saglikli dendi: duyarlilik 0, ozgulluk 1. Hic pozitif tahmin yok, kesinligin paydasi sifirdir ve sonuc 0 kabul edilir (hata vermez).
    m = dg.metrikler([0, 0, 1, 1, 1], [0, 0, 0, 0, 0])
    assert m["duyarlilik"] == 0.0 and m["ozgulluk"] == 1.0
    assert m["kesinlik"] == 0.0 and m["f1"] == 0.0


# ROC AUC elle sayilan dogru sirali cift oranina esittir.
def test_roc_auc_elle():
    # pozitif-negatif ciftlerinden 3/4 dogru sirali -> AUC 0.75
    # Negatiflerin skoru 0,1 ve 0,4, pozitiflerin skoru 0,35 ve 0,8. 4 pozitif-negatif cifti var: 0,35>0,1 dogru, 0,35>0,4 yanlis, 0,8>0,1 dogru, 0,8>0,4 dogru. Dogru sirali cift 3/4.
    m = dg.metrikler([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8])
    assert m["roc_auc"] == pytest.approx(0.75)


# Ayni tohum ayni capraz dogrulama bolmesini verir, farkli tohum farkli verir, her test bolumu siniflari orantili tasir.
def test_katmanlar_ayni_tohum_ayni_bolme():
    X, y = yukle_veri()
    # Iki ayri cagri ayni (egitim, test) indekslerini uretmeli. tolist(): karsilastirmayi kolaylastirmak icin listeye cevirir.
    a = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari().split(X, y)]
    b = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari().split(X, y)]
    # 5 kat x 10 tekrar = 50 bolme.
    assert len(a) == 50
    # Ayni tohum, birebir ayni bolmeler. Degisirse sonuclar tekrar uretilemez.
    assert a == b
    # Farkli tohum farkli bolmeler uretmeli, aksi halde tohum parametresi bir ise yaramaz.
    c = [(e.tolist(), t.tolist()) for e, t in dg.capraz_dogrulama_katmanlari(tohum=7).split(X, y)]
    assert a != c
    # Donen nesne sinif oranini koruyan tekrarli bolucudur.
    assert isinstance(dg.capraz_dogrulama_katmanlari(), RepeatedStratifiedKFold)
    # her test bolumu katmanli: pozitif orani ~ 139/303
    # Her test bolumunde hasta orani genel oran (139/303) civarinda kalmali. Fark 0,03'ten buyukse bolme sinif oranini korumuyor demektir.
    for _, t in dg.capraz_dogrulama_katmanlari().split(X, y):
        assert abs(y.iloc[t].mean() - 139 / 303) < 0.03


# Capraz dogrulama tekrarlanabilir. Metrikler saklanan tahminlerden bagimsiz yeniden hesaplanan degerlerle ayni, ozet tablo ortalama ve ornek standart sapmadir, her hasta her tekrarda tam bir kez test bolumune duser.
def test_capraz_dogrula_tekrarlanabilir_ve_dogru():
    X, y = yukle_veri()
    # Ayni model iki kez calistirilir. t1, o1, s1: tablo, ozet ve saklanan tahminler (tahminleri_sakla=True ile). t2, o2: yalnizca tablo ve ozet.
    t1, o1, s1 = dg.capraz_dogrula(knn_model(), X, y, tahminleri_sakla=True)
    t2, o2 = dg.capraz_dogrula(knn_model(), X, y)
    # Iki calistirma birebir ayni tablo ve ozeti vermeli. assert_frame_equal fark varsa hata firlatir, bu tekrar uretilebilirligi sinar.
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(o1, o2)
    # Tabloda her dis katman icin bir satir olmali (50).
    assert len(t1) == 50
    # Ozette beklenen metrik adlarinin hepsi bulunmali. <= kume icerme demektir: soldaki kume sagdakinin icinde.
    assert set(["dogruluk", "duyarlilik", "ozgulluk", "kesinlik", "f1",
                "dengeli_dogruluk", "roc_auc"]) <= set(o1.index)
    # saklanan tahminlerden metrikler bagimsiz yeniden hesaplanir
    # Tablo satiri ile saklanan tahmin ayni katmana aittir (zip ile eslestirilir). Metrikler sklearn ile yeniden hesaplanip tabloyla karsilastirilir.
    for satir, s in zip(t1.itertuples(), s1):
        assert accuracy_score(s["y_gercek"], s["y_tahmin"]) == pytest.approx(satir.dogruluk)
        assert recall_score(s["y_gercek"], s["y_tahmin"]) == pytest.approx(satir.duyarlilik)
        # Karisiklik matrisi hucreleri toplami test bolumunun boyutuna esit olmali, yani hicbir hasta atlanmaz ya da iki kez sayilmaz.
        assert satir.tn + satir.fp + satir.fn + satir.tp == len(s["y_gercek"])
    # ozet = tablo ortalamasi / ornek std
    # Ozetteki ortalama tablonun ortalamasi, std ise ornek standart sapmasi (ddof=1, n-1 ile bolen) olmali.
    assert o1.loc["dogruluk", "ortalama"] == pytest.approx(t1["dogruluk"].mean())
    assert o1.loc["dogruluk", "std"] == pytest.approx(t1["dogruluk"].std(ddof=1))
    # her gozlem her tekrarda tam bir kez test bolumunde
    # Her tekrarin 5 katinin test indeksleri birlestirilir. Sirali liste 0'dan 302'ye kadar tam olmali: eksik ya da tekrar eden hasta yok.
    for tekrar in range(10):
        idx = np.concatenate([s["test_indeks"] for s in s1 if s["tekrar"] == tekrar])
        assert sorted(idx) == list(range(303))


# Farkli modeller ayni dis test katmanlarini kullanir, boylece karsilastirma adildir (eslesmis).
def test_ayni_katmanlar_modeller_arasi():
    X, y = yukle_veri()
    # Iki farkli model ayni veriyle calistirilir ve test indeksleri saklanir.
    _, _, sa = dg.capraz_dogrula(knn_model(), X, y, tahminleri_sakla=True)
    kukla = Pipeline([("on", onisleme_hatti()), ("d", DummyClassifier())])
    _, _, sb = dg.capraz_dogrula(kukla, X, y, tahminleri_sakla=True)
    # Katman katman test indeksleri birebir ayni olmali. Farkliysa modeller farkli hastalarda olculmus olur ve karsilastirma adil olmaz.
    for a, b in zip(sa, sb):
        assert np.array_equal(a["test_indeks"], b["test_indeks"])


# Cogunluk sinifi tabani, hep ayni sinifi tahmin eder: duyarlilik sifir, ozgulluk bir.
def test_cogunluk_tabani():
    X, y = yukle_veri()
    # most_frequent: modelin tek yaptigi egitimde en cok gorulen sinifi (saglikli, 0) her hastaya tahmin etmektir.
    model = Pipeline([("on", onisleme_hatti()),
                      ("d", DummyClassifier(strategy="most_frequent"))])
    _, ozet = dg.capraz_dogrula(model, X, y)
    # Dogruluk saglikli orani 164/303 civarinda olmali (abs=0,01 toleransla). Bu sayi, ozelliklere bakan her modelin gecmesi gereken alt siniri gosterir.
    assert ozet.loc["dogruluk", "ortalama"] == pytest.approx(164 / 303, abs=0.01)
    # Hic hasta tahmin edilmedigi icin duyarlilik tam 0, hic saglikliya hasta denmedigi icin ozgulluk tam 1.
    assert ozet.loc["duyarlilik", "ortalama"] == 0.0
    assert ozet.loc["ozgulluk", "ortalama"] == 1.0


# Yardimci model: fit ve predict'te gordugu satir indekslerini kaydeder.
# Sinif ici kayit listesi tum ornekler arasinda ortaktir, testler her calismadan once bosaltir.
# BaseEstimator ve ClassifierMixin: sklearn'in clone ve fit/predict beklentilerine uyan bir siniflandirici olmasini saglar.
class _Gozcu(BaseEstimator, ClassifierMixin):
    """fit ve predict'te gordugu satir indekslerini kaydeder."""
    kayit = []

    def fit(self, X, y):
        # Egitimde hangi satir indekslerinin goruldugu kaydedilir.
        _Gozcu.kayit.append(["fit", set(X.index)])
        # classes_: sklearn siniflandiricilarinin beklenen alani, etiketlerin benzersiz degerleridir.
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        # Tahminde hangi satir indekslerinin goruldugu kaydedilir.
        _Gozcu.kayit.append(["predict", set(X.index)])
        # Tahmin onemli degil, her satire 0 verilir. Gozcu yalnizca hangi satirlarin hangi asamada kullanildigini izler.
        return np.zeros(len(X), dtype=int)


# Her katmanda model yalnizca egitim satirlariyla egitilir, test satirlari egitimle kesismez ve ikisi birlikte tum veriyi kapsar.
def test_egitim_test_ayrik_fit_yalnizca_egitimde():
    X, y = yukle_veri()
    # Onceki testlerden kalan kayit temizlenir.
    _Gozcu.kayit = []
    dg.capraz_dogrula(_Gozcu(), X, y)
    kayit = _Gozcu.kayit
    # 50 katmanda her biri icin bir fit ve bir predict kaydi: 100 kayit.
    assert len(kayit) == 100
    # kayit[0::2] cift siradakiler (fit), kayit[1::2] tek siradakiler (predict). Her katmanda once fit, sonra predict gelmeli.
    for (a1, egitim), (a2, test) in zip(kayit[0::2], kayit[1::2]):
        assert a1 == "fit" and a2 == "predict"
        # Egitim ve test satirlari ortak eleman icermemeli. Ortak varsa model test satirini egitimde gormus olur (sizinti).
        assert egitim.isdisjoint(test)
        # Ikisinin birlesimi tum 303 hastayi kapsamali, yani hicbir hasta disarida kalmaz.
        assert len(egitim | test) == 303


# Duzeltilmis eslestirilmis t testi (Nadeau-Bengio) elle hesaplanan degerle ayni cikar, siradan t testinden daha muhafazakardir ve isaret simetriktir.
def test_t_testi_elle():
    # a ve b: iki modelin ayni 6 katmandaki metrik degerleri.
    a = np.array([0.80, 0.82, 0.78, 0.85, 0.81, 0.79])
    b = np.array([0.78, 0.80, 0.79, 0.80, 0.77, 0.78])
    # d: katman basina fark. k: katman sayisi.
    d = a - b
    k = len(d)
    # n_e, n_t: egitim ve test boyutlari. Duzeltme terimi n_t/n_e buradan gelir.
    n_e, n_t = 242, 61
    # Formul: t = ort(d) / karekok((1/k + n_t/n_e) * varyans(d)). Varyans ornek varyansidir (ddof=1).
    t_el = d.mean() / np.sqrt((1 / k + n_t / n_e) * d.var(ddof=1))
    # p degeri: cift yonlu, serbestlik derecesi k-1. sf: t'nin ustundeki kuyruk olasiligi, 2 ile carpmak iki kuyrugu verir.
    p_el = 2 * stats.t.sf(abs(t_el), k - 1)
    t, p = dg.eslestirilmis_t_testi(a, b, n_e, n_t)
    # Kendi fonksiyonumuz formulun dogrudan uygulanmasiyla ayni sonucu vermeli.
    assert t == pytest.approx(t_el)
    assert p == pytest.approx(p_el)
    # elle: d = [.02,.02,-.01,.05,.04,.01], ort=0.0216667, var=0.00045667, (1/6 + 61/242)*var = 0.00019122, t = 0.0216667/0.013829 = 1.5668, p = 0.1779
    # Kagit uzerinde adim adim hesaplanan sayilar da tutmali. Formulun kodda yanlis yazilmasini yakalar (iki yontem birbirinden bagimsiz).
    assert t == pytest.approx(1.5668, abs=1e-3)
    assert p == pytest.approx(0.1779, abs=1e-3)
    # duzeltme siradan t-testinden daha muhafazakar
    # Siradan eslestirilmis t testi daha buyuk |t| ve daha kucuk p verir. Duzeltme varyansi buyuttugu icin bizimki daha temkinli olmali.
    t_basit, p_basit = stats.ttest_rel(a, b)
    assert abs(t) < abs(t_basit) and p > p_basit
    # isaret ve simetri
    # a ile b yer degistirince t'nin isareti tersine doner, p degismez.
    t2, p2 = dg.eslestirilmis_t_testi(b, a, n_e, n_t)
    assert t2 == pytest.approx(-t) and p2 == pytest.approx(p)


# T testinin ozel durumlari: fark sifirsa p=1, tek katmanda hata verir.
def test_t_testi_ozel_durumlar():
    # Iki dizi ayniysa tum farklar 0, varyans 0 olur. Fonksiyon bolme hatasi vermek yerine t=0 ve p=1 dondurur.
    assert dg.eslestirilmis_t_testi([1, 2, 3], [1, 2, 3], 10, 5) == (0.0, 1.0)
    # Tek katmanda varyans hesaplanamaz, ValueError beklenir.
    with pytest.raises(ValueError):
        dg.eslestirilmis_t_testi([1], [2], 10, 5)


# Ic ice capraz dogrulama: secilen parametre izgara icindendir, tekrar ayni sonucu verir.
def test_ic_ice_capraz_dogrula():
    X, y = yukle_veri()
    # tekrar=1: 5 dis katmanli kucuk bir CV, test hizli calissin diye.
    katman = dg.capraz_dogrulama_katmanlari(tekrar=1)
    # Izgara: Pipeline'daki "knn" adiminin n_neighbors parametresi icin denenecek degerler.
    izgara = {"knn__n_neighbors": [1, 5, 15]}
    # t: tablo, o: ozet, sec: her dis katmanda secilen parametreler.
    t, o, sec = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    # 5 dis katman icin 5 tablo satiri ve 5 secim olmali.
    assert len(t) == 5 and len(sec) == 5
    # Secilen K degeri izgaradaki degerlerden biri olmali. Disindaysa arama izgarayi asmis demektir.
    for s in sec:
        assert s["parametreler"]["knn__n_neighbors"] in (1, 5, 15)
    # Ayni cagri tekrarlaninca tablo ve secimler birebir ayni olmali (tekrar uretilebilirlik).
    t2, _, sec2 = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    pd.testing.assert_frame_equal(t, t2)
    assert [s["parametreler"] for s in sec] == [s["parametreler"] for s in sec2]


# Ic ice secim dis test bolumune bakmaz: dis test etiketleri bozulsa da secilen parametre ve ic skor degismez.
def test_ic_ice_secim_dis_test_bolumune_bakmaz():
    """Dis test etiketlerini bozmak secilen parametreyi degistirmemeli."""
    X, y = yukle_veri()
    katman = dg.capraz_dogrulama_katmanlari(tekrar=1)
    izgara = {"knn__n_neighbors": [1, 5, 15, 31]}
    # Referans calistirma: gercek etiketlerle secilen parametreler.
    _, _, sec = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y, katmanlar=katman)
    # Bolmeler bir kez uretilip listelenir, boylece bozuk etiketle de ayni bolmeler kullanilir.
    bolmeler = list(katman.split(X, y))

    # Sabit: split cagrildiginda hazir bolmeleri veren sahte bolucu. Gercek bolucu etiketlere bakarak farkli bolme uretebilirdi.
    # cvargs: capraz_dogrula'nin kat sayisini okudugu alan, gercek bolucuden kopyalanir.
    class Sabit:  # etiketler degisse de ayni bolmeleri verir
        cvargs = katman.cvargs

        def split(self, X, y=None):
            return iter(bolmeler)

    # Ilk dis katmanin TEST etiketleri tersine cevrilir (0 -> 1, 1 -> 0). bolmeler[0][1] ilk katmanin test indeksleridir.
    y_bozuk = y.copy()
    y_bozuk.iloc[bolmeler[0][1]] = 1 - y_bozuk.iloc[bolmeler[0][1]]
    # ilk katmanin dis test etiketleri degisti, secim ayni olmali
    _, _, sec_b = dg.ic_ice_capraz_dogrula(knn_model(), izgara, X, y_bozuk, katmanlar=Sabit())
    # Secim yalnizca dis egitim bolumune bakar. Test etiketleri degisince secilen parametre ve ic skor ayni kalmali, degisirse test etiketi secime sizmistir.
    assert sec[0]["parametreler"] == sec_b[0]["parametreler"]
    assert sec[0]["ic_skor"] == sec_b[0]["ic_skor"]


# ---- Dis katman eslesmesi ----------------------------------------------

# Hizli testler icin kucuk capraz dogrulama (3 kat, 1 tekrar, sabit tohum).
def _kucuk_cv():
    return RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=dg.TOHUM)


# Yardimci: modelin kucuk capraz dogrulama sonuc tablosunu verir.
def _tablo(model, X, y):
    # Ozet gerekmedigi icin yalnizca tablo (katman basina satir) alinir.
    t, _ = dg.capraz_dogrula(model, X, y, katmanlar=_kucuk_cv())
    return t


# Dis katman eslesmesi dogrulayicisi: satir sayisi, sira, kat etiketi, test boyutu ve gercek pozitif sayisi uyumsuzlugunu yakalar.
# xy: asagida tanimli fixture. Veri bir kez yuklenir ve burada parametre olarak gelir.
def test_dis_katman_eslesmesi_dogrulayici(xy):
    X, y = xy
    # Iki farkli model, ayni kucuk CV ile calistirilir. Katmanlar ayni oldugu icin dogrulayici gecmeli.
    a = _tablo(lr_hatti(), X, y)
    b = _tablo(taban_hatti(), X, y)
    # katman_sayisi=3: bu kucuk CV'de 3 satir beklenir (varsayilan 50 degil). Donen sayi ortalama test boyutudur.
    n = dg.dis_katman_eslesmesi_dogrula({"a": a, "b": b}, katman_sayisi=3)
    # 303 hasta 3 kata bolunur, yani test boyutu yaklasik 101. abs=1,0 toleransla.
    assert n == pytest.approx(len(X) / 3, abs=1.0)
    # satir sayisi uyumsuz
    # Asagidaki her blokta tek bir bozukluk eklenir ve dogrulayicinin ValueError verip vermedigine bakilir. Bos yere gecmedigini, dogrulayicinin gercekten hata yakaladigini gosterir.
    # b'nin ilk 2 satiri alinir, 3 olmasi gerekirken 2 satir kalir.
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": b.iloc[:2]},
                                     katman_sayisi=3)
    # tekrar/kat sirasi uyumsuz
    # Satirlar ters cevrilir, boylece (tekrar, kat) sirasi a ile uyusmaz.
    karisik = b.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": karisik}, katman_sayisi=3)
    # kat etiketi uyumsuz
    # Ilk satirin kat etiketi 2 yapilir, a'da bu satir kat 0'dir.
    kat = b.copy()
    kat.loc[0, "kat"] = 2
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": kat}, katman_sayisi=3)
    # test boyutu uyumsuz
    # Bir hucre arttirilir (tn + 1), test boyutu (tn+fp+fn+tp) bir buyur.
    boyut = b.copy()
    boyut.loc[1, "tn"] += 1
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": boyut}, katman_sayisi=3)
    # gercek pozitif sayisi uyumsuz (boyut ayni)
    # tn bir artar, tp bir azalir: test boyutu ayni kalir ama gercek pozitif sayisi (fn+tp) bir azalir.
    poz = b.copy()
    poz.loc[1, "tn"] += 1
    poz.loc[1, "tp"] -= 1
    with pytest.raises(ValueError):
        dg.dis_katman_eslesmesi_dogrula({"a": a, "b": poz}, katman_sayisi=3)


# Daha once kaydedilmis K-NN ve K-Means tablolari ayni dis katmanlari kullanir (dosyalar yoksa atlanir).
def test_hazir_knn_kmeans_tablolari_ayni_dis_katmanlarda():
    kok = veri.KOK / "sonuclar"
    # Kontrol edilecek hazir sonuc dosyalari: ad -> dosya yolu.
    adlar = {"knn": kok / "knn" / "ic_ice_tablo.csv",
             "kmeans": kok / "kmeans" / "ic_ice_tablo.csv",
             "kmeans_egitim": kok / "kmeans" / "ic_ice_tablo_k_egitimde.csv"}
    # Dosyalardan biri yoksa test basarisiz olmaz, atlanir (skip). Temiz bir klonda sonuclar henuz uretilmemis olabilir.
    if not all(p.exists() for p in adlar.values()):
        pytest.skip("hazir sonuc tablolari yok")
    tablolar = {k: pd.read_csv(p) for k, p in adlar.items()}
    # Ucu de ayni 50 dis katman uzerinde olmali, donen sayi ortalama test boyutudur.
    n = dg.dis_katman_eslesmesi_dogrula(tablolar)
    # 303 hasta 5 kata bolunur, test boyutu 60 ya da 61 olur, ortalamasi 60 ile 61 arasindadir.
    assert 60 < n < 61
    # katman uretecinden bagimsiz dogrulama
    # Test boyutlari bu sefer dogrudan katman uretecinden hesaplanir ve tablolarin satir toplamlariyla karsilastirilir.
    X, y = veri.yukle_veri()
    boyutlar = [len(te) for _, te in
                dg.capraz_dogrulama_katmanlari().split(X, y)]
    # Her tablonun katman basina tn+fp+fn+tp toplami, gercek test boyutuyla ayni olmali.
    for t in tablolar.values():
        assert list(t[["tn", "fp", "fn", "tp"]].sum(axis=1)) == boyutlar


# ---- Esik ve hata analizi ----------------------------------------------

# Elle hesaplanmis esik testleri icin kucuk skor ve etiket listeleri.
# SKOR: modelin hastalik olasiligi skorlari (artan sirada). ETIKET: gercek sinif (1 hasta). Pozitif 4, negatif 4 ornek var.
SKOR = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
ETIKET = [0, 0, 1, 0, 0, 1, 1, 1]


# Veri yuklemesi modul basina bir kez yapilir.
# fixture: testlere hazir girdi saglayan fonksiyon. scope="module": bu dosyada bir kez calisir ve tum testler paylasir.
@pytest.fixture(scope="module")
def xy():
    return veri.yukle_veri()


# K-NN dis katman esik tahmini bir kez hesaplanir ve ilgili testlerde paylasilir.
# Bu fixture baska bir fixture'i (xy) parametre olarak alir, pytest sirayla ikisini de hazirlar.
@pytest.fixture(scope="module")
def knn_sonuc(xy):
    X, y = xy
    # n_is=4: katmanlar 4 is parcaciginda paralel calistirilir, sonuc ayni kalir.
    return dg.dis_katman_esik_tahmini("knn", X, y, n_is=4)


# ---- esik secici: elle hesaplanmis ----------------------------------------
# Esik egrisi (duyarlilik, ozgulluk, FN, FP) elle hesaplanmis degerlerle ayni cikar.
def test_esik_egrisi_elle():
    esik, duy, ozg, fn, fp = dg.esik_egrisi(SKOR, ETIKET)
    # Aday esikler gozlenen farkli skorlardir, burada hepsi farkli, yani SKOR listesinin kendisi.
    assert list(esik) == SKOR
    # P=4 (0,3 0,7 0,8 0,9), N=4 (0,1 0,2 0,4 0,6)
    # Tahmin kurali: skor >= esik ise hasta. Esik 0,1 iken herkes hasta sayilir, 4 pozitifin 4'u yakalanir (duyarlilik 1). Esik arttikca pozitifler teker teker kacar: 0,4 esiginde 0,3 kacar (3/4), 0,8 esiginde 0,7 de kacar (2/4), 0,9 esiginde yalniz 0,9 kalir (1/4).
    assert np.allclose(duy, [1, 1, 1, .75, .75, .75, .5, .25])
    # Ozgulluk: negatiflerin kacinin saglikli sayildigi (skor < esik). Esik 0,1 iken hicbiri (0), esik 0,3 iken 0,1 ve 0,2 (2/4), esik 0,7 iken dortunun hepsi (1).
    assert np.allclose(ozg, [0, .25, .5, .5, .75, 1, 1, 1])
    # FN: kacirilan pozitif sayisi, FP: yanlis alarm veren negatif sayisi. Yukaridaki oranlarin sayi hali (4 pozitif, 4 negatif).
    assert list(fn) == [0, 0, 0, 1, 1, 1, 2, 3]
    assert list(fp) == [4, 3, 2, 2, 1, 0, 0, 0]


# Esik secim kurallari k1 (duyarlilik hedefi) ve k2 (Youden J) elle hesaplanan esigi verir.
def test_k1_k2_elle():
    # k1: duyarlilik hedefi saglayan en yuksek esik. Varsayilan hedef 0,80, ve duyarlilik >= 0,80 yalnizca 1,0 oldugu yerde (esik 0,1 0,2 0,3), en yuksegi 0,3.
    assert dg.esik_sec(SKOR, ETIKET, "k1") == 0.3          # sens >= 0,80 -> yalniz 1,0
    # Hedef 0,75 ise duyarlilik 0,75 olan en yuksek esik 0,7 secilir.
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=0.75) == 0.7
    # Hedef 0,5 ise duyarlilik 0,5 olan en yuksek esik 0,8 secilir.
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=0.5) == 0.8
    # k2: Youden J = duyarlilik + ozgulluk - 1. Esik 0,7'de 0,75 + 1 - 1 = 0,75, bu en buyuk deger.
    assert dg.esik_sec(SKOR, ETIKET, "k2") == 0.7          # J = 0,75 en buyuk
    # Varsayilan duyarlilik hedefi 0,80 olarak sabitlenmistir.
    assert dg.HEDEF_DUYARLILIK == 0.80


# Maliyet tabanli esik kurallari (c1, c2, c5) elle hesaplanan esigi verir, esitlikte en yuksek esik secilir.
def test_maliyet_kurallari_elle():
    # c1: 0,7 -> maliyet 1 (en az), c2: 0,7 ve 0,3 esit (2), en yuksek esik: 0,7, c5: 0,3 -> 2, 0,7 -> 5
    # Maliyet = agirlik * FN + FP. c1: kacirilan hasta ile yanlis alarm esit agirlikta. Esik 0,7'de FN=1 ve FP=0, maliyet 1, en az.
    assert dg.esik_sec(SKOR, ETIKET, "c1") == 0.7
    # c2: kacirilan hasta 2 kat pahali. Esik 0,3'te 2*0+2 = 2 ve esik 0,7'de 2*1+0 = 2 esit, esitlikte yuksek esik secildigi icin 0,7.
    assert dg.esik_sec(SKOR, ETIKET, "c2") == 0.7
    # c5: kacirilan hasta 5 kat pahali. Esik 0,3'te maliyet 2, esik 0,7'de 5, bu yuzden dusuk esik 0,3 secilir.
    assert dg.esik_sec(SKOR, ETIKET, "c5") == 0.3


# Duyarlilik hedefi hic saglanamiyorsa en dusuk esik secilir.
def test_hedef_hic_saglanmiyorsa_en_dusuk_esik():
    # Duyarlilik en fazla 1,0 olabilir, hedef 1,01 hic saglanamaz. Kural bu durumda en yuksek duyarlilik veren en dusuk esige (0,1) duser.
    assert dg.esik_sec(SKOR, ETIKET, "k1", hedef=1.01) == 0.1


# Veride tek sinif varsa esik secimi acik bir hata verir.
def test_tek_sinif_hata_verir():
    # Hic pozitif yoksa duyarlilik, hic negatif yoksa ozgulluk tanimsizdir. Sessizce yanlis sonuc yerine ValueError beklenir.
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2, 0.3], [0, 0, 0], "k1")
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2, 0.3], [1, 1, 1], "k2")


# Uzunluk uyumsuzlugu, eksik deger (nan) ve bilinmeyen kural adi hata verir.
def test_gecersiz_girdiler():
    # Skor listesi 2, etiket listesi 3 elemanli: uzunluklar uyusmuyor.
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, 0.2], [0, 1, 1], "k1")
    # Skorlardan biri nan: esik adayi olamaz.
    with pytest.raises(ValueError):
        dg.esik_sec([0.1, np.nan], [0, 1], "k1")
    # "k9" tanimli bir kural degil.
    with pytest.raises(ValueError):
        dg.esik_sec(SKOR, ETIKET, "k9")


# Tum skorlar esitse tek aday esik vardir ve her kural onu secer.
def test_tum_skorlar_esit():
    # tek aday esik: herkes pozitif tahmin edilir
    # Tum skorlar 0,4 ise tek aday esik 0,4'tur. KURALLAR listesindeki bes kuralin hepsi bu tek adayi secmek zorundadir.
    for kural in dg.KURALLAR:
        assert dg.esik_sec([0.4] * 6, [0, 1, 0, 1, 1, 0], kural) == 0.4


# K-NN gibi kaba (1/K katli) skorlarda esik sayisi azdir ve duyarlilik hedefin ustunde kalabilir.
def test_knn_kaba_skorlar():
    # K=5 benzeri 1/K katlari: yalnizca 6 olasi deger
    # Skorlar 0,0 ile 1,0 arasinda 0,2 adimlariyla sinirli, tekrarlar cok. y listesinde 7 pozitif var.
    skor = [0.0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6, 0.8, 0.8, 1.0, 1.0, 0.6]
    y = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1]
    esik, duy, ozg, fn, fp = dg.esik_egrisi(skor, y)
    # Farkli skor degeri 6 tane (0,0 0,2 0,4 0,6 0,8 1,0), dolayisiyla yalniz 6 aday esik var.
    assert len(esik) == 6
    # pozitifler (7): 0,4 0,6 0,6 0,8 0,8 1,0 1,0 , esik 0,6 -> tp 6 = 0,857
    # Esik 0,6'da 0,4 skorlu pozitif kaybedilir, 6 pozitif kalir: duyarlilik 6/7 = 0,857. Bu hedef 0,80'in ustunde kalan en yuksek esik (bir ustu 0,8'de duyarlilik 4/7 = 0,571'e duser).
    assert dg.esik_sec(skor, y, "k1") == 0.6
    assert duy[list(esik).index(0.6)] == pytest.approx(6 / 7)
    # kaba skorda duyarlilik hedefin cok ustunde kalabilir (0,857 > 0,80)
    # Hedef 0,857 yapilsa da ayni esik secilmeli: 0,80 ile 0,857 arasinda baska aday olmadigi icin hedef degisse de sonuc ayni kalir.
    assert dg.esik_sec(skor, y, "k1") == dg.esik_sec(skor, y, "k1", hedef=0.857)


# Esik secimi, skorun artan donusumunden etkilenmez (yalnizca siralama onemlidir).
def test_kural_siralama_degismezligi():
    # esik secimi skorun artan donusumuyle ayni tahminleri verir
    skor = np.array(SKOR)
    # Birka kural icin ayni deneme yapilir: k1, k2 ve c2.
    for kural in ["k1", "k2", "c2"]:
        # e1: orijinal skorla secilen esik. e2: skor 3 ile carpilip 5 eklenerek (artan donusum) secilen esik.
        e1 = dg.esik_sec(skor, ETIKET, kural)
        e2 = dg.esik_sec(3 * skor + 5, ETIKET, kural)
        # Esik degeri degisir ama her hastaya verilen tahmin (skor >= esik) ayni kalmali. Degisirse kural skorun degerine bagli demektir, yalnizca siralamasina degil.
        assert np.array_equal(skor >= e1, (3 * skor + 5) >= e2)


# ---- dis katman eslesmesi ve varsayilanin yeniden uretilmesi ---------------
# Dis katman esik tablolari ayni katmanlarda, varsayilan esik hazir tabloyu birebir yeniden uretir.
def test_dis_katman_eslesmesi_knn(knn_sonuc):
    # ref: daha once kaydedilmis K-NN ic ice CV tablosu.
    ref = pd.read_csv(veri.KOK / "sonuclar" / "knn" / "ic_ice_tablo.csv")
    # Ayni dis katman sonuclarindan uc farkli esik kuralinin tablosu cikarilir: k1, k2 ve varsayilan (modelin kendi karari).
    k1 = dg.esik_tablosu(knn_sonuc, "k1")
    k2 = dg.esik_tablosu(knn_sonuc, "k2")
    vs = dg.esik_tablosu(knn_sonuc, "varsayilan")
    # Tablonun ilk iki sutunu tekrar ve kat olmali, 50 dis katman icin 50 satir.
    assert list(k1.columns[:2]) == ["tekrar", "kat"] and len(k1) == 50
    # Dort tablo da ayni dis katmanlarda olmali, donen deger ortalama test boyutudur.
    n_test = dg.dis_katman_eslesmesi_dogrula({"ref": ref, "k1": k1, "k2": k2, "vs": vs})
    # 303 / 5 = 60,6, abs=0,5 toleransla.
    assert n_test == pytest.approx(303 / 5, abs=0.5)
    # ayni parametrelerle varsayilan tahmin, hazir tabloyu birebir yeniden uretir
    # Varsayilan tahminin karisiklik matrisi hucreleri hazir tabloyla satir satir ayni olmali. Farkliysa yeni kod eski sonuclari tekrar uretemiyor demektir.
    assert (vs[["tn", "fp", "fn", "tp"]].values
            == ref[["tn", "fp", "fn", "tp"]].values).all()
    # test indeksleri capraz dogrulama katmanlariyla ayni
    # Her dis katmanin test indeksleri, katman uretecinin verdigi test indeksleriyle ayni sirada ve ayni olmali.
    X, y = veri.yukle_veri()
    for s, (_, test) in zip(knn_sonuc, dg.capraz_dogrulama_katmanlari().split(X, y)):
        assert np.array_equal(s["test_indeks"], test)


# Her hasta her tekrarda tam bir kez test bolumune duser, hata orani tekrar sayisinin katlaridir.
def test_her_hasta_on_kez_test_bolumune_duser(knn_sonuc, xy):
    X, y = xy
    # Uzun tablo: her (tekrar, kat, hasta) icin bir satir.
    uzun = dg.uzun_tahmin_tablosu(knn_sonuc, "knn")
    # Her hasta 10 tekrarin her birinde bir kez teste duser, yani tabloda tam 10 kez gorunur.
    assert (uzun.groupby("indeks").size() == 10).all()
    # Bir hastanin gercek etiketi tum satirlarinda ayni olmali (tek bir benzersiz deger).
    assert uzun.groupby("indeks")["y"].nunique().max() == 1
    hata = dg.hasta_hata_tablosu(uzun, X, y)
    # Hasta basina bir satir: 303.
    assert len(hata) == 303
    # Hata orani = yanlis tahmin sayisi / 10. Bu yuzden 10 ile carpinca tam sayi cikmali.
    assert np.allclose(hata["hata_knn"] * 10, np.round(hata["hata_knn"] * 10))
    # Oran 0 ile 1 arasinda olmali.
    assert hata["hata_knn"].between(0, 1).all()


# Ayni tohum ve ayni katman icin tekrarlanan cagri birebir ayni esik ve skorlari verir.
def test_tohum_sabit_ayni_cagri_ayni_sonuc(xy):
    X, y = xy
    kat = dg.capraz_dogrulama_katmanlari()
    # next(iter(...)): bolmelerin ilkini alir. e egitim, t test indeksleridir.
    e, t = next(iter(kat.split(X, y)))
    m = knn_hatti(k=7, metrik="manhattan")
    # Ayni katman iki kez islenir.
    a = dg.katman_isle(m, X, y, e, t)
    b = dg.katman_isle(m, X, y, e, t)
    # Secilen esikler, ic (out-of-fold) skorlar ve dis test skorlari iki cagrida birebir ayni olmali. Rastgelelik tohumla sabitlenmediyse sonuclar farklilasirdi.
    assert a["esikler"] == b["esikler"]
    assert np.array_equal(a["oof_skor"], b["oof_skor"])
    assert np.array_equal(a["skor"], b["skor"])
    # Tohum ve ic kat sayisi da sabit kalmali.
    assert dg.TOHUM == 42 and dg.IC_KAT == 5


# ---- sizinti testleri (kendini dogrulamayan degil: mutasyonla sinandi) ------
# Yardimci: verilen satirlarin ozellik ve etiketlerini bozar (sizinti testleri icin).
def _bozulmus(X, y, indeks, seed=0):
    """Verilen satirlarin ozelliklerini ve etiketlerini bozar."""
    # Sabit tohumlu rastgele sayi ureteci: bozma her calistirmada ayni olur.
    rng = np.random.RandomState(seed)
    # Orijinali bozmamak icin kopya alinir.
    Xb, yb = X.copy(), np.asarray(y).copy()
    # Secilen satirlarin tum ozellikleri, rastgele secilmis baska hastalarin ozellikleriyle degistirilir.
    Xb.iloc[indeks, :] = X.iloc[rng.permutation(len(X))[:len(indeks)]].values
    # Etiketler tersine cevrilir (0 -> 1, 1 -> 0).
    yb[indeks] = 1 - yb[indeks]
    # Yas gercek disi 999 yapilir: olceklemeyi ve mesafeyi belirgin sekilde bozar, boylece bozulma etkisi gozle gorulur olur.
    Xb.iloc[indeks, Xb.columns.get_loc("age")] = 999.0
    return Xb, yb


# Dis test satirlari bozulunca esik ve model degismez (test verisi ogrenmeyi etkilemez), ama dis test skorlari degisir (test anlamli).
# parametrize: ayni test fonksiyonu listedeki her (ad, model) cifti icin ayri ayri calisir. Burada hem lojistik regresyon hem K-NN denenir.
@pytest.mark.parametrize("ad, model", [
    ("lr", lr_hatti(alpha=1.0)),
    ("knn", knn_hatti(k=9, metrik="manhattan")),
])
# monkeypatch: pytest'in geciciligi garanti eden yardimcisi. Test bitince yapilan degisiklikler otomatik geri alinir.
def test_dis_test_bozulunca_esik_ve_model_degismez(xy, ad, model, monkeypatch):
    X, y = xy
    y = np.asarray(y)
    # Ilk dis katmanin egitim (e) ve test (t) indeksleri.
    e, t = next(iter(dg.capraz_dogrulama_katmanlari().split(X, y)))
    # Pipeline.fit sarilir: katman_isle imzasi degismeden nihai (dis egitimde fit edilen) model yakalanir.
    # kayit: fit edilen Pipeline nesnelerinin listesi. asil_fit: orijinal fit fonksiyonu.
    kayit = []
    asil_fit = Pipeline.fit

    # Orijinal fit'i cagirir, sonra fit edilen nesneyi kayit listesine ekler. Bozunca ve bozmadan kullanilan modelin icine bakabilmek icin gerekir.
    def kayitli_fit(self, X_, y_=None, **kw):
        sonuc = asil_fit(self, X_, y_, **kw)
        kayit.append(self)
        return sonuc
    # Pipeline.fit gecici olarak kayitli_fit ile degistirilir (test bitince eski haline doner).
    monkeypatch.setattr(Pipeline, "fit", kayitli_fit)
    # Referans calistirma: bozulmamis veriyle.
    ref = dg.katman_isle(model, X, y, e, t)
    # Kayitlar arasinda "on" adimi olan Pipeline'lar secilir ve sonuncusu alinir. katman_isle en son tum dis egitimde fit ettigi nihai modeli kurar.
    ref_model = [m for m in kayit if "on" in m.named_steps][-1]
    # Kayit temizlenir ki bozuk calistirmanin modeli ayri alinabilsin.
    kayit.clear()
    # Dis test satirlarinin (t) ozellikleri ve etiketleri bozulur. Egitim satirlari (e) aynen kalir.
    Xb, yb = _bozulmus(X, y, t)
    bozuk = dg.katman_isle(model, Xb, yb, e, t)
    bozuk_model = [m for m in kayit if "on" in m.named_steps][-1]
    # Esikler yalnizca egitimden secilir, dis test bozulunca degismemeli. Degisirse test verisi esik secimine sizmis demektir.
    assert bozuk["esikler"] == ref["esikler"]
    # Ic (out-of-fold) skorlar da yalnizca egitimden hesaplanir, ayni kalmali.
    assert np.array_equal(bozuk["oof_skor"], ref["oof_skor"])
    # Nihai modelin dis egitim satirlarindaki skorlari (ve LR katsayilari) degismez: model dis testten ogrenmez.
    assert np.array_equal(ref_model.predict_proba(X.iloc[e]), bozuk_model.predict_proba(X.iloc[e]))
    # Lojistik regresyonda ek olarak katsayilar karsilastirilir. Model adimi "model" adini tasir.
    if ad == "lr":
        assert np.array_equal(ref_model.named_steps["model"].coef_, bozuk_model.named_steps["model"].coef_)
    # bozuk test satirlari tahmini degistirir (test bos degil)
    # Karsi kontrol: bozulan test satirlarinin skorlari degismeli. Degismeseydi yukaridaki esitlikler bozulmadan da gecerdi ve test hicbir seyi sinamazdi.
    assert not np.array_equal(bozuk["skor"], ref["skor"])


# Duyarlilik kontrolu: egitim satirlari bozulunca esik ve model degisir, yani sizinti testi gercekten isler.
# Iki model icin ayni test calisir: lojistik regresyon ve K-NN.
@pytest.mark.parametrize("model", [lr_hatti(alpha=1.0),
                                   knn_hatti(k=9, metrik="manhattan")])
def test_egitim_bozulunca_esik_ve_model_degisir(xy, model):
    X, y = xy
    y = np.asarray(y)
    e, t = next(iter(dg.capraz_dogrulama_katmanlari().split(X, y)))
    # Referans: bozulmamis veri.
    ref = dg.katman_isle(model, X, y, e, t)
    # Bu sefer egitim satirlarinin ilk 60'i bozulur, test satirlari aynen kalir.
    Xb, yb = _bozulmus(X, y, e[:60])
    bozuk = dg.katman_isle(model, Xb, yb, e, t)
    # Egitim bozulunca ic skorlar, esikler ve dis test skorlari degismeli. Degismeseydi onceki testin "degismez" sonucu anlamsiz olurdu, yani testin sizintiyi yakalayabildigini gosterir.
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
    # Yalnizca dis test etiketleri tersine cevrilir, ozellikler ve egitim etiketleri ayni kalir.
    yb = y.copy()
    yb[t] = 1 - yb[t]
    bozuk = dg.katman_isle(m, X, yb, e, t)
    # Raporlanan gercek etiket, cevrilmis etiketin aynisi olmali (tam tersi).
    assert np.array_equal(bozuk["y_gercek"], 1 - ref["y_gercek"])
    # Ama esikler ve dis test skorlari degismemeli: test etiketi ne esige ne de modele girmez.
    assert bozuk["esikler"] == ref["esikler"]
    assert np.array_equal(bozuk["skor"], ref["skor"])


# ---- hasta hata tablosu ve ortusme: elle ----------------------------------
# Yardimci: elle kurulmus kucuk uzun biciminde tahmin tablosu (2 model, 4 hasta, 2 tekrar).
def _kucuk_uzun():
    # 4 hasta, 2 tekrar, iki model, y = [1, 1, 0, 0]
    satir = []
    # model a: hasta0 iki kez yanlis, hasta1 bir kez, hasta2 dogru, hasta3 iki kez yanlis
    # tah_a ve tah_b: hasta numarasi -> iki tekrardaki tahminler. yy: gercek etiketler.
    tah_a = {0: [0, 0], 1: [0, 1], 2: [0, 0], 3: [1, 1]}
    tah_b = {0: [0, 0], 1: [1, 1], 2: [1, 0], 3: [0, 0]}
    yy = {0: 1, 1: 1, 2: 0, 3: 0}
    # Her model, hasta ve tekrar icin bir satir uretilir: 2 x 4 x 2 = 16 satir.
    # skor ve tahmin_k1 bu testte kullanilmaz, tablo sutun beklentisini karsilamak icin sabit konur.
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
    # Hata tablosu hastalarin ozelliklerini de bekler, burada degerleri onemsiz sifirlardan olusan kukla bir tablo yeterli.
    X = pd.DataFrame(np.zeros((4, 13)), columns=veri.OZELLIKLER)
    y = np.array([1, 1, 0, 0])
    h = dg.hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=2)
    # Hata orani = yanlis tahmin edilen tekrar sayisi / 2. Model a: hasta0 iki kez yanlis (1,0), hasta1 bir kez (0,5), hasta2 hic (0), hasta3 iki kez (1,0).
    assert list(h["hata_a"]) == [1.0, 0.5, 0.0, 1.0]
    # Model b: hasta0 iki kez yanlis, hasta1 hic, hasta2 bir kez, hasta3 hic.
    assert list(h["hata_b"]) == [1.0, 0.0, 0.5, 0.0]
    # k1 sutunu: a icin tahmin_k1 hep 1. Gercek etiketi 0 olan hasta2 ve hasta3 her tekrarda yanlis, 1 olan hasta0 ve hasta1 dogru.
    assert list(h["k1_hata_a"]) == [0.0, 0.0, 1.0, 1.0]
    # Hata esigi 0,5: hata orani >= 0,5 olan hasta o modelin "hata yaptigi hasta" sayilir.
    o = dg.hata_ortusmesi(h, ["a", "b"], esik=0.5).iloc[0]
    # a: {0,1,3}, b: {0,2}, ortak {0}, birlesim {0,1,2,3}
    # a'nin hata kumesi 3, b'nin 2 hasta, ikisinde de yanlis olan yalnizca hasta0.
    assert (o.n_a, o.n_b, o.ortak) == (3, 2, 1)
    # Jaccard = ortak / birlesim = 1/4.
    assert o.jaccard == pytest.approx(1 / 4)
    # Ortak hata, kucuk hata kumesinin kacini kapsiyor: 1 / min(3, 2) = 1/2.
    assert o.ortak_pay_kucuk == pytest.approx(1 / 2)
    # Tablodaki gercek tekrar sayisi 2 iken 3 verilirse tutarsizlik hata vermeli.
    with pytest.raises(ValueError):
        dg.hasta_hata_tablosu(_kucuk_uzun(), X, y, tekrar_sayisi=3)


# ---- Sentez tablolari ve ozet.md ---------------------------------------

# Sentez dosyalari (ozet tablolari ve ozet.md) ve denetlenen yasak ifade listeleri.
# SENTEZ: sentez klasoru, OZET: metin dosyasi. YASAK_KARAKTER: ozet metninde bulunmamasi gereken karakterler.
# SUREC_IFADELERI ve BUYUK_HARFLI: metinde gecmemesi gereken ifadeler. Sozcukler parcali yazilir, boylece bu dosyanin kendisi tarama sirasinda ihlal sayilmaz.
SENTEZ = KOK / "sonuclar" / "sentez"
OZET = SENTEZ / "ozet.md"
YASAK_KARAKTER = "·—–•…→←↑↓✓✔★"
SUREC_IFADELERI = ["aj" + "an", "ür" + "etici", "den" + "etçi", "görev " + "kartı", "bulgu " + "numarası", "/ho" + "me/", "Cla" + "ude"]
BUYUK_HARFLI = ["GE" + "ÇER", "GE" + "ÇMEZ"]


# Yardimci: CSV dosyasini satir sozlukleri olarak okur.
def _oku_csv(yol):
    # newline="": csv modulunun satir sonlarini kendisinin yonetmesi icin onerilen ayar.
    with open(yol, newline="", encoding="utf-8") as f:
        # DictReader: ilk satiri sutun adi sayar, her satiri {sutun: deger} sozlugune cevirir.
        return list(csv.DictReader(f))


# Yardimci: satir sozluklerini CSV metnine cevirir.
def _csv_metni(satirlar):
    # StringIO: dosya gibi davranan bellek ici metin tamponu. Diske yazmadan CSV metni uretmek icin.
    tampon = io.StringIO()
    # fieldnames: ilk satirin anahtarlari sutun sirasini belirler. lineterminator="\n": satir sonu sabit, dosya ile ayni.
    w = csv.DictWriter(tampon, fieldnames=list(satirlar[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(satirlar)
    return tampon.getvalue()


# Yardimci: ilk hucresi verilen parcayi iceren Markdown tablosunun veri satirlarini cikarir.
def _tablo_satirlari(metin, baslik_parcasi):
    """Ilk hucresi baslik_parcasi'ni iceren ilk tablonun veri satirlari (hucre listesi)."""
    # satirlar: bulunan veri satirlari. ictedir: aranan tablonun icinde miyiz.
    satirlar, ictedir = [], False
    for s in metin.splitlines():
        # Markdown tablo satirlari "|" ile baslar.
        if s.startswith("|"):
            # Satir "|" isaretlerinden bolunur, her hucrenin bosluklari kirpilir.
            hucreler = [h.strip() for h in s.strip().strip("|").split("|")]
            # Baslik satiri bulununca icine girilir ve baslik atlanir (continue). set(s) <= set("|-: ") ayrac satirini (|---|:--|) tanir, ayrac satiri baslik sayilmaz.
            if not ictedir and baslik_parcasi in s and not set(s) <= set("|-: "):
                ictedir = True
                continue
            # Tablonun icindeysek ayrac olmayan her satir veri satiridir.
            if ictedir and not set(s) <= set("|-: "):
                satirlar.append(hucreler)
        # Tablo bittiginde (| ile baslamayan satir) arama durur.
        elif ictedir:
            break
    return satirlar


# Sentez betigi kayitli CSV dosyalariyla birebir ayni ciktiyi uretir (tekrar uretilebilirlik).
# parametrize: test iki dosya adi icin ayri ayri calisir.
@pytest.mark.parametrize("ad", ["ozet_tablo.csv", "sadelestirme_ozet_tablo.csv"])
def test_betik_kayitli_csv_ile_ayni(ad):
    # sentez_uret: dosya yazmadan tablolari bellekte uretir. Sonuc CSV metnine cevrilir ve diskteki dosyayla karsilastirilir.
    uretilen = _csv_metni(dg.sentez_uret()[ad])
    # Farkliysa kayitli dosya eskimistir ya da betik farkli sonuc uretmektedir.
    assert uretilen == (SENTEZ / ad).read_text(encoding="utf-8")


# Kaynak kodlarinda mutlak yol bulunmaz.
def test_kaynak_mutlak_yol_icermez():
    # kaynak klasorundeki her .py dosyasi taranir.
    for yol in (KOK / "kaynak").glob("*.py"):
        # Aranan ifade parcali yazilmistir ("/ho" + "me/"), boylece bu test dosyasi kendi taramasina takilmaz. Hata mesajinda dosya adi gorunur.
        assert "/ho" + "me/" not in yol.read_text(encoding="utf-8"), yol.name


# Ozet metnindeki karsilastirma tablosu CSV satirlariyla ayni.
def test_ozet_karsilastirma_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    # Metindeki ana karsilastirma tablosunun veri satirlari.
    ana = _tablo_satirlari(metin, "| Model | Doğruluk | Duyarlılık | ROC AUC |")
    # Hem metindeki tabloda hem CSV'de 7 model satiri olmali.
    assert len(ana) == len(csv_satirlari) == 7
    # Her satirin hucreleri CSV'deki ilgili sutunlarla ayni olmali. Farkliysa metin ile CSV birbirinden kopmus demektir.
    for h, c in zip(ana, csv_satirlari):
        assert h == [c["model"], c["dogruluk"], c["duyarlilik"], c["roc_auc"]]


# Ozet metnindeki fark tablosu (Holm duzeltmeli p) CSV satirlariyla ayni.
def test_ozet_fark_tablosu_csv_ile_tutar():
    metin = OZET.read_text(encoding="utf-8")
    csv_satirlari = _oku_csv(SENTEZ / "ozet_tablo.csv")
    # Fark tablosunun satirlari: her model icin K-NN'e gore dogruluk, duyarlilik ve ROC AUC farki.
    fark = _tablo_satirlari(metin, "Doğruluk farkı (Holm p, sonuç)")
    assert len(fark) == len(csv_satirlari)

    # Yardimci: bir metrik (a) icin metindeki hucre bicimini CSV satirindan uretir. K-NN'in kendisi "referans" yazilir.
    def hucre(c, a):
        if c[f"{a}_fark_knn"] == "referans":
            return "referans"
        # Bicim: "fark (Holm p deger), sonuc".
        return f"{c[a + '_fark_knn']} (Holm p {c[a + '_holm_p']}), {c[a + '_sonuc']}"

    # Her satir icin model adi ve uc metrigin hucre metni CSV'den uretilip metindeki satirla karsilastirilir.
    for h, c in zip(fark, csv_satirlari):
        assert h == [c["model"], hucre(c, "dogruluk"), hucre(c, "duyarlilik"), hucre(c, "roc_auc")]


# Ozet metnindeki sadelestirme tablosu CSV satirlariyla ayni.
def test_ozet_sadelestirme_tablosu_csv_satirlariyla_tutar():
    metin = OZET.read_text(encoding="utf-8")
    # CSV satirlari (model, yapilandirma) cifti ile aranabilir bir sozluge cevrilir.
    csv_satirlari = {(c["model"], c["yapilandirma"]): c for c in _oku_csv(SENTEZ / "sadelestirme_ozet_tablo.csv")}
    satirlar = _tablo_satirlari(metin, "| Model | Yapılandırma | Doğruluk |")
    # Tabloda en az 8 satir olmali, bos ya da yarim tablo bu satirda yakalanir.
    assert len(satirlar) >= 8
    # Her metin satirinin hucreleri CSV'deki ilgili satirla ayni olmali. Bos p degeri metinde "-" yazilir.
    for model, yap, dogruluk, fark, p in satirlar:
        c = csv_satirlari[(model, yap)]
        assert dogruluk == c["dogruluk"]
        assert fark == c["dogruluk_fark_tam"]
        assert p == (c["p_holm"] or "-")


# Ozet tablosundaki ortalamalar kaynak karsilastirma CSV'sindeki degerlerin yuvarlanmis halidir.
def test_csv_degerleri_kaynak_csv_ile_tutar():
    """Tablodaki ortalamalar kaynak csv'deki sayinin 4 haneye yuvarlanmis halidir."""
    import pandas as pd
    # Karsilastirma sonuc tablosu model adina gore indekslenir.
    kaynak = pd.read_csv(KOK / "sonuclar" / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    for c in _oku_csv(SENTEZ / "ozet_tablo.csv"):
        # Ozet hucresi "ortalama, arti-eksi isaretli std" bicimindedir. Ortalama kismi alinir, Turkce ondalik virgul noktaya cevrilip sayiya donusturulur.
        ort = float(c["dogruluk"].split(" ± ")[0].replace(",", "."))
        # 4 haneye yuvarlamanin en buyuk hatasi 5e-5'tir. Fark bundan buyukse ozet tablosu kaynak sayiyla uyusmuyor demektir.
        assert abs(ort - kaynak.loc[c["model"], "dogruluk_ort"]) < 5e-5


# Ozet metninde yasak karakter ve noktali virgul yoktur.
def test_ozet_yasak_karakter_ve_noktali_virgul_yok():
    metin = OZET.read_text(encoding="utf-8")
    # Metinde bulunan yasak karakterlerin listesi bos olmali.
    assert not [ch for ch in YASAK_KARAKTER if ch in metin]
    # Noktali virgul de kullanilmaz.
    assert ";" not in metin


# Ozet metni yalnizca sonuclari anlatir, ic calisma notlari ve numaralari icermez.
def test_ozet_surec_ifadesi_ve_bulgu_numarasi_yok():
    metin = OZET.read_text(encoding="utf-8")
    # Tibbi uyari cumlesindeki "doktor yerine gecmez" uyari ifadesi cikarilir (yasak ifadelerle karismasin). Kalan metin kucuk harfe cevrilir ki buyuk kucuk harf farki aramayi atlatmasin.
    govde = metin.lower().replace("doktor yerine geçmez", "")
    # Surec ifadelerinden hicbiri metinde gecmemeli. Hata mesaji hangi ifadenin bulundugunu gosterir.
    for ifade in SUREC_IFADELERI:
        assert ifade.lower() not in govde, ifade
    # Buyuk harfli karar sozcukleri tam sozcuk olarak aranir (\b: sozcuk siniri). Bulunmamali.
    for ifade in BUYUK_HARFLI:
        assert re.search(rf"\b{ifade}\b", metin) is None, ifade
    # Harf, tire ve sayidan olusan ic numaralandirma da bulunmamali (desen asagidaki dize sabitinde).
    assert re.search(r"\bB-\d+", metin) is None


# 'Esdeger' sozcugu yalnizca olumsuz baglamda kullanilir (esdegerlik iddia edilmez).
def test_esdeger_yalnizca_olumsuz_baglamda():
    metin = OZET.read_text(encoding="utf-8")
    # Metin once satirlara, her satir da cumlelere bolunur (nokta, unlem ya da soru isaretinden sonraki bosluk cumle sonudur).
    for satir in metin.splitlines():
        for cumle in re.split(r"(?<=[.!?])\s+", satir):
            # "esdeger" sozcugu gecen her cumlede olumsuzluk kalibi (degil, denmez, gelmez) bulunmali. IGNORECASE: buyuk kucuk harf farki onemsiz.
            if re.search(r"eşdeğer", cumle, flags=re.IGNORECASE):
                assert re.search(r"değil|denmez|gelmez", cumle), cumle


# Ozet metni zorunlu basliklari, tibbi uyariyi ve temel ifadeleri icerir.
def test_ozet_zorunlu_icerik():
    metin = OZET.read_text(encoding="utf-8")
    # Zorunlu basliklarin her biri metinde bulunmali. Eksik baslik varsa mesajda hangisi oldugu gorunur.
    for baslik in ["## Özet", "## Hocanın üç sorusuna cevap", "## K-NN artı/eksi tablosu", "## K-Means artı/eksi tablosu",
                   "## Karşılaştırma özeti", "## Eşik ve hata analizinden çıkanlar", "## Sınırlamalar",
                   "## Sonuç ve öneri", "## Panel ve sunum için devir notları"]:
        assert baslik in metin, baslik
    # Tibbi uyari cumlesi birebir bulunmali.
    assert "Eğitim amaçlıdır, doktor yerine geçmez." in metin
    # Metnin icerigine dair iki sabit cumle: panelde K-Means bulunmadigi ve bir eksinin K-NN'e ozgu olmadigi acikca yazilmali.
    assert "Panelde K-Means yoktur" in metin
    assert "Bu K-NN'e özgü bir eksi değildir" in metin
    # ilk sayfada: uc soru cevabi (Ozet'ten once degil, ama ilk 60 satirda)
    # Ucuncu sorunun basligi metnin ilk %40'inda olmali, yani cevaplar metnin basinda yer almali.
    assert metin.index("### 3. Özellik sadeleştirme") < len(metin) * 0.4


# Kesin hukum bildiren kaliplar kullanilmaz, sonuclar 'gosterilemedi' biciminde yazilir (kanit yoklugu kesin yokluk degildir).
def test_kesin_olumsuz_kaliplar_yok():
    """Kesin hukum cumleleri (ozellikle K-NN avantaji ve sadelestirme) 'gosterilemedi' biciminde yazilir."""
    metin = OZET.read_text(encoding="utf-8")
    # Bu kesin hukum kaliplarindan hicbiri metinde bulunmamali.
    for kalip in ["avantajı yoktur", "Ölçülen sonuç: hayır", "gerekli değildir", "gerektirmiyor", "gerek yok",
                  "Hız avantajı da ölçülemedi", "anlamlı kazanç yok", "avantajlı değildir"]:
        assert kalip not in metin, kalip
    # Bunlarin yerine temkinli ifadeler bulunmali: kazancin, hiz avantajinin gosterilememis olmasi ve kalibrasyon sapmasi cumlesi.
    assert "kazanç gösterilemedi" in metin
    assert "Hız avantajı gösterilemedi" in metin
    assert "Kalibrasyon sapması en küçük" in metin
