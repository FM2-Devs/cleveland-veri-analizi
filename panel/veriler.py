"""Veri, model ve hesaplar (onbellekli). Hasta girdileri diske yazilmaz."""
# Path: dosya yollari icin. numpy: sayisal dizi islemleri. pandas: CSV okuma. streamlit: onbellek (cache).
# sklearn PCA: boyut indirgeme (yalnizca harita icin). tema: yuzde bicimleme yardimcilari.
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

import tema
# TOHUM: PCA gibi rastgelelik iceren adimlarda sonucun her calistirmada ayni cikmasi icin sabit tohum.
# en_iyi_model: secilmis parametrelerle hazirlanmis model hatti (pipeline) uretir.
# OZELLIKLER, SAYISAL, KATEGORIK: kaynak.veri'deki ozellik grup listeleri.
from kaynak.degerlendirme import TOHUM
from kaynak.modeller import en_iyi_model
from kaynak.veri import KATEGORIK, OZELLIKLER, SAYISAL, yukle_veri

# Proje kokunu bu dosyanin konumundan bulur, sonuc klasoru ondan turetilir.
KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "sonuclar"

# Her ozellik icin (Turkce ad, aciklama, tur). Panelde etiket ve ipucu olarak kullanilir.
# (Turkce ad, aciklama, tur)
BILGI = {
    "age": ("Yaş", "Hastanın yaşı (yıl)", "Sayısal"),
    "sex": ("Cinsiyet", "0 kadın, 1 erkek", "Kategorik"),
    "cp": ("Göğüs ağrısı türü", "1 tipik angina, 2 atipik angina, 3 anjinal olmayan ağrı, 4 belirtisiz", "Kategorik"),
    "trestbps": ("Dinlenme kan basıncı", "Hastaneye kabulde, mm Hg", "Sayısal"),
    "chol": ("Serum kolesterol", "mg/dl", "Sayısal"),
    "fbs": ("Açlık kan şekeri", "120 mg/dl üzeri ise 1, değilse 0", "Kategorik"),
    "restecg": ("Dinlenme EKG sonucu", "0 normal, 1 ST-T dalga anomalisi, 2 sol karıncık büyümesi", "Kategorik"),
    "thalach": ("En yüksek kalp hızı", "Egzersiz testinde ulaşılan, atım/dk", "Sayısal"),
    "exang": ("Egzersizle göğüs ağrısı", "1 var, 0 yok", "Kategorik"),
    "oldpeak": ("Egzersizle ST çökmesi", "Dinlenmeye göre ST segmenti düşüşü", "Sayısal"),
    "slope": ("ST segmenti eğimi", "1 yukarı, 2 düz, 3 aşağı eğimli", "Kategorik"),
    "ca": ("Boyanan ana damar sayısı", "Floroskopide görülen, 0 ile 3 arası", "Sıralı"),
    "thal": ("Talyum testi", "3 normal, 6 sabit kusur, 7 geri dönüşlü kusur", "Kategorik"),
}

# Kategorik ozelliklerin kodlarini okunur Turkce etikete cevirir (formda ve komsu tablosunda gosterim).
DEGER_ETIKET = {
    "sex": {0: "Kadın", 1: "Erkek"},
    "cp": {1: "Tipik angina", 2: "Atipik angina", 3: "Anjinal olmayan ağrı", 4: "Belirtisiz"},
    "fbs": {0: "Hayır", 1: "Evet (120 mg/dl üzeri)"},
    "restecg": {0: "Normal", 1: "ST-T dalga anomalisi", 2: "Sol karıncık büyümesi"},
    "exang": {0: "Yok", 1: "Var"},
    "slope": {1: "Yukarı eğimli", 2: "Düz", 3: "Aşağı eğimli"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Sabit kusur", 7: "Geri dönüşlü kusur"},
}


# st.cache_data: sonuc bir kez hesaplanip bellekte tutulur, her etkilesimde veri yeniden yuklenmez.
@st.cache_data
def veri():
    X, y = yukle_veri()
    return X, y


# Form alanlarinin baslangic degerleri ve sinirlari icin veri istatistikleri.
@st.cache_data
def istatistikler():
    X, _ = veri()
    return {
        # Sayisal ozelliklerin medyani: aykiri degerlerden ortalamaya gore daha az etkilenir.
        "medyan": X[SAYISAL].median().to_dict(),
        # Kategorik ve sirali (ca) ozelliklerin en sik degeri (mod).
        "mod": {c: float(X[c].mode()[0]) for c in KATEGORIK + ["ca"]},
        # En kucuk ve en buyuk deger: form kutularinin sinirlari.
        "min": X.min().to_dict(), "maks": X.max().to_dict(),
    }


# st.cache_resource: model gibi buyuk nesneler bir kez uretilir ve oturumlar arasi paylasilir.
@st.cache_resource
def model_getir(ad):
    """Tum veride bir kez fit edilmis model. Yalnizca tahmin gosterimi icindir, basari kestirimi degildir."""
    # Hasta tahmini icin model tum veriyle bir kez egitilir. Bu, kullaniciya tahmin ve komsulari gostermek icindir. Basari olcumu burada yapilmaz, o is capraz dogrulamayla ayri yapildi.
    X, y = veri()
    return en_iyi_model(ad).fit(X, y)


# K-NN'in olceklenmis ve kodlanmis uzayini iki boyuta indirip harita noktalarini hazirlar.
@st.cache_resource
def knn_harita():
    """K-NN on islemesinin ciktisinda 2 boyutlu PCA (yalnizca gorsel)."""
    # Haritanin uzayi, K-NN'in gercekte mesafe olctugu uzayla ayni olsun diye ayni on isleme kullanilir.
    X, y = veri()
    knn = model_getir("knn")
    # knn[:-1]: hattin son adimi (siniflandirici) disindaki tum adimlar: doldurma, olcekleme, kodlama.
    Z = knn[:-1].transform(X)
    # PCA: verideki degisimin en cok oldugu iki dogrultuyu bulur. Bu sadece gorsel ozetleme icindir, K-NN tahmini 13 ozellikten olusan, on isleme (one-hot) sonrasi 25 sutunlu uzayda yapilir. svd_solver='auto': boyuta gore uygun cozucu secilir. whiten=False: bilesenler birim varyansa olceklenmez.
    pca = PCA(n_components=2, svd_solver="auto", whiten=False, random_state=TOHUM).fit(Z)
    # P: iki eksendeki koordinatlar, varyans: her eksenin aciklayabildigi degisim orani.
    return {"Z": Z, "pca": pca, "P": pca.transform(Z),
            "varyans": pca.explained_variance_ratio_.tolist()}


# Sonuc klasorunden bir CSV dosyasini okur.
def csv(yol):
    return pd.read_csv(SONUC / yol)


# Lojistik regresyon aciklamasinda 'ortalama hasta' referans noktasi olarak kullanilir.
@st.cache_resource
def _lr_ortalama():
    """Egitim verisinin on islenmis (donusmus) ortalamasi (yalnizca aciklama icin)."""
    # Egitim verisinin on islenmis ortalamasi, yalnizca aciklama referansi olarak kullanilir.
    X, _ = veri()
    lr = model_getir("lr")
    return lr[:-1].transform(X).mean(axis=0)


# On islemeden cikan sutun adlarini (ornegin cp_3) orijinal ozellik adina (cp) geri esler.
def _orijinal_ad(ad):
    # Tam esit ya da 'ozellik_' ile basliyorsa o ozelligin bir parcasidir (one-hot sutunu).
    for c in OZELLIKLER:
        if ad == c or ad.startswith(c + "_"):
            return c
    return ad


# Lojistik regresyon icin ozellik basina etki hesaplar (ortalama hastaya gore).
def lr_etkileri(Xq):
    """Lojistik regresyon: ortalama hastaya gore ozellik basina etki.

    etki = katsayi * (hastanin donusmus degeri - egitim ortalamasi), one-hot sutunlari orijinal ozellik adina gore toplanir. Dogruluk: sum(etki) + taban = karar degeri (log-oran).
    """
    # Ice aktarma burada yapilir, yalnizca bu islevde gerektigi icin.
    from kaynak.veri import ozellik_adlari
    lr = model_getir("lr")
    # m: hattin son adimi olan lojistik regresyon modeli (katsayilari buradadir).
    m = lr.named_steps["model"]
    # zq: hastanin on islenmis (doldurulmus, olceklenmis, kodlanmis) hali.
    zq = lr[:-1].transform(Xq)[0]
    # zm: egitim hastalarinin on islenmis ortalamasi.
    zm = _lr_ortalama()
    # Her sutunun karar degerine katkisi: katsayi x (hasta degeri - ortalama).
    katki = m.coef_[0] * (zq - zm)
    # Katki sozlugu, one-hot sutunlari orijinal ozellik adinda toplar.
    etki = {}
    for ad, k in zip(ozellik_adlari(lr), katki):
        c = _orijinal_ad(ad)
        etki[c] = etki.get(c, 0.0) + float(k)
    # taban: ortalama hastanin karar degeri (log-oran). Katkilarin toplami ile taban toplanirsa hastanin karar degeri cikar.
    taban = float(m.coef_[0] @ zm + m.intercept_[0])
    # Cikti: ozellik katkilari, taban ve modelin kendi hesapladigi karar degeri (kontrol icin).
    return etki, taban, float(lr.decision_function(Xq)[0])


# Random Forest: her agacin hasta diyip demedigini sayar.
def rf_oylari(Xq):
    """Random Forest: (hasta diyen agac sayisi, toplam agac sayisi, rf.predict sinifi)."""
    rf = model_getir("rf")
    # Agaclar on islenmis veriyle calisir, bu yuzden hasta once on islemeden gecirilir.
    z = rf[:-1].transform(Xq)
    # estimators_: ormandaki tek tek karar agaclari.
    agaclar = rf.named_steps["model"].estimators_
    # Her agacin sinif tahmini 1 (hastalik var) ise bir oy sayilir.
    oy = sum(int(a.predict(z)[0] == 1) for a in agaclar)
    # Cikti: hasta diyen agac sayisi, toplam agac sayisi ve modelin kendi tahmin sinifi.
    return oy, len(agaclar), int(rf.predict(Xq)[0])


# Genel ozellik onemi, hasta bazli degil tum model icin gecerlidir.
@st.cache_data
def rf_onemleri():
    """Genel ozellik onemi (tum model icin), orijinal ozellik adina toplanmis."""
    from kaynak.veri import ozellik_adlari
    rf = model_getir("rf")
    onem = {}
    # feature_importances_: her sutunun agaclardaki ortalama bolme katkisi. One-hot sutunlari orijinal ozellik adinda toplanir.
    for ad, k in zip(ozellik_adlari(rf), rf.named_steps["model"].feature_importances_):
        c = _orijinal_ad(ad)
        onem[c] = onem.get(c, 0.0) + float(k)
    # Onem puanlari buyukten kucuge siralanir.
    return dict(sorted(onem.items(), key=lambda t: -t[1]))


# SVM karar degerini cubukta gostermek icin olcek bulunur.
@st.cache_data
def svm_olcegi():
    """Egitim hastalarinda karar mesafesinin en buyuk mutlak degeri (yalnizca olcek icin)."""
    X, _ = veri()
    # Egitim hastalarindaki karar degerlerinin en buyuk mutlak degeri: cubugun uc noktasi.
    return float(np.abs(model_getir("svm").decision_function(X)).max())


# Secilen modelin basarisini dis capraz dogrulama sonuc tablosundan okur. Egitim verisinde hesaplanan skor kullanilmaz, cunku model o veriyi zaten gormustur ve skor iyimser olur.
def guvenilirlik(model_adi):
    """Secilen modelin ic ice CV basarisi (yalnizca karsilastirma tablosundan).

    Aralik metni ortalama +- 1 standart sapmadir: '%83,8 (genelde %79 ile %88 arasi)'.
    Egitim verisi uzerinde hesaplanan hicbir skor kullanilmaz.
    """
    # Model adina gore tablo satiri: ortalama dogruluk, standart sapma, katman ve tekrar sayisi.
    d = csv("karsilastirma/karsilastirma_tablo.csv").set_index("model").loc[model_adi]
    # std: farkli test bolumlerinde dogrulugun ne kadar dalgalandigini gosterir.
    ort, std = float(d["dogruluk_ort"]), float(d["dogruluk_std"])
    # Cikti: gosterim icin hazir metinler (yuzde ve aralik) ve ham sayilar.
    return {"ort": ort, "std": std, "n_katman": int(d["n_katman"]), "tekrar": int(d["tekrar"]),
            "sayi": tema.yuzde(ort), "aralik_ek": tema.aralik_ek(ort, std), "aralik": tema.aralik(ort, std)}
