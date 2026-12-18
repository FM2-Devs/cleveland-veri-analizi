"""K-NN siniflandirma hatti (Cleveland, Hastalik var/yok).

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.knn import knn_hatti, en_iyi_knn_modeli
    X, y = yukle_veri()
    tablo, ozet = capraz_dogrula(knn_hatti(k=7, agirlik="distance"), X, y)
    model = en_iyi_knn_modeli().fit(X, y)   # fit edilmemis Pipeline doner

Ilkeler:
    - Doldurma, olcekleme, kodlama ve (varsa) ozellik secimi / PCA yalnizca Pipeline icinde, egitim bolumunde ogrenilir, sizinti olmaz.
    - Pozitif sinif 1 = "Hastalik var".
    - Egitim amaclidir, doktor yerine gecmez.

Pipeline adimlari: "on" (on isleme), istege bagli "sec" (SelectKBest) ya da "pca" (PCA), "knn" (KNeighborsClassifier).

SECILEN_PARAMETRELER: K, agirlik, metrik ve kodlama izgarasinda tum veri uzerinde tekrarli 5x10 CV (dengeli dogruluk) ile secilen nihai yapilandirma. Basari kestirimi bundan degil, ic ice CV sonucundan (sonuclar/knn/ozet.md) okunur.
"""
# functools.partial: bir fonksiyonun bazi argumanlarini onceden sabitler (asagida mutual_info_classif icin tohum).
from functools import partial

# scikit-learn: PCA (bilesen sayisini azaltir), SelectKBest ile f_classif ve mutual_info_classif (en iyi k ozelligi secer), KNeighborsClassifier (K-NN), Pipeline (adimlari zincirler).
from sklearn.decomposition import PCA
from sklearn.feature_selection import (SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# TOHUM: projenin ortak rastgelelik tohumu. onisleme_hatti: sizintisiz on isleme (doldurma, olcekleme, kodlama).
from kaynak.degerlendirme import TOHUM
from kaynak.veri import onisleme_hatti

# Nihai yapilandirma: tum veride tekrarli 5x10 CV ile dengeli dogruluga gore secildi (hesap: defterler/02_knn.ipynb nihai yapilandirma hucresi, sonuc: sonuclar/knn/ozet.md). Defterdeki assert bu sozlugun arama sonucuyla ayni oldugunu sinar.
# Bu secim performans kestirimi degildir (iyimserdir), tarafsiz kestirim ic ice CV sonucundan okunur (bkz. ozet.md).
SECILEN_PARAMETRELER = {
    # k: oy veren komsu sayisi. K=17: 5x10 CV dengeli dogrulukta en iyi tek K, ilk 8 yapilandirma 0,8286-0,8322 arasinda oldugundan fark kucuktur (hesap: defterler/02_knn.ipynb, sonuc: sonuclar/knn/ozet.md). Tek sayi: iki sinifli oyda esitlik olmaz.
    "k": 17,
    # agirlik: 'uniform' tum komsulara esit oy verir, 'distance' yakin komsunun oyunu daha agir sayar. Ayni arama 'uniform' dondurdu (hesap: defterler/02_knn.ipynb, sonuc: sonuclar/knn/ozet.md). Ic ice CV'de iki secenek 25'er katmanda secildi, yani veri ikisini ayirt etmedi (sonuc: sonuclar/knn/secilen_parametreler.csv).
    "agirlik": "uniform",
    # metrik: uzaklik olcusu. 'manhattan' sutun farklarinin mutlak degerlerini toplar, 'euclidean' kareleri toplayip karekok alir. Ayni arama 'manhattan' dondurdu (hesap: defterler/02_knn.ipynb, sonuc: sonuclar/knn/ozet.md).
    "metrik": "manhattan",
    # kodlama: kategorik sutunlar one-hot kodlanir, izgarada ordinal ile karsilastirildi, arama one-hot dondurdu (hesap: defterler/02_knn.ipynb, sonuc: sonuclar/knn/ozet.md).
    "kodlama": "onehot",
}


def knn_hatti(k=5, agirlik="uniform", metrik="euclidean", kodlama="onehot",
              sadelestirme=None, olceklemesiz=False):
    """Fit edilmemis K-NN Pipeline'i dondurur.

    k: komsu sayisi. agirlik: "uniform" ya da "distance". metrik: ornegin "euclidean", "manhattan". kodlama: "onehot" ya da "ordinal".
    sadelestirme: None, ("secim", k_ozellik) ya da ("secim", k_ozellik, "f_classif" | "mutual_info") icin SelectKBest, ("pca", n_bilesen) icin PCA.
    Her ikisi de Pipeline icinde yalnizca egitim bolumunde fit edilir.
    olceklemesiz: True ise olcekleme yapilmaz (doldurma ve kodlama vardir).
    """
    # Ortak on isleme hatti. olceklemesiz=True ise StandardScaler kapatilir (olcek etkisini gostermek icin).
    on = onisleme_hatti(kodlama, olcekle=not olceklemesiz)
    # adimlar: (ad, nesne) ciftleri. Sira: on isleme, istege bagli sadelestirme, K-NN.
    adimlar = [("on", on)]
    # Sadelestirme (ozellik secimi ya da PCA) istenirse on isleme ile K-NN arasina eklenir. Pipeline icinde oldugu icin yalnizca egitim bolumunde ogrenilir, sizinti olmaz.
    if sadelestirme is not None:
        # tur: 'secim' ya da 'pca'.
        tur = sadelestirme[0]
        if tur == "secim":
            # Skor islevi verilmediyse f_classif kullanilir (ANOVA F: siniflar arasi fark / sinif ici degisim orani).
            skor = sadelestirme[2] if len(sadelestirme) > 2 else "f_classif"
            if skor == "f_classif":
                # f_classif: hizlidir, dogrusal ayirimi olcer.
                islev = f_classif
            elif skor == "mutual_info":
                # mutual_info_classif: dogrusal olmayan iliskiyi de yakalar. Komsuluga dayali kestirim kullanir ve rastgelelik icerir, bu yuzden partial ile random_state=TOHUM sabitlenir.
                islev = partial(mutual_info_classif, random_state=TOHUM)
            else:
                raise ValueError("skor 'f_classif' veya 'mutual_info' olmali")
            # SelectKBest: skoru en yuksek k sutunu tutar, digerlerini atar. Skorlar yalnizca egitim bolumunden hesaplanir.
            adimlar.append(("sec", SelectKBest(islev, k=sadelestirme[1])))
        elif tur == "pca":
            # PCA: sutunlari birbiriyle ilintisiz (dik) bilesenlere cevirir, ilk n_bilesen bilesen tutulur. svd_solver='auto': boyuta gore uygun cozucu secilir. whiten=False: bilesenler birim varyansa olceklenmez, mesafe yapisi bozulmaz. random_state: rastgele cozucu secilirse sonuc tekrar uretilebilir olsun.
            adimlar.append(("pca", PCA(n_components=sadelestirme[1],
                                       svd_solver="auto", whiten=False,
                                       random_state=TOHUM)))
        # Taninmayan sadelestirme turu hata verir.
        else:
            raise ValueError("sadelestirme None, ('secim', k) veya "
                             "('pca', n) olmali")
    # K-NN siniflandirici: n_neighbors en yakin komsunun oyu, weights oy agirligi, metric uzaklik.
    # algorithm='auto': veri boyutuna gore uygun arama yontemini secer, yalnizca hizi etkiler, esit uzaklikta komsular varsa hangisinin alinacagi arama yontemine baglanabilir. leaf_size=30: agac tabanli aramada yaprak boyutu, yalnizca hizi etkiler.
    # K-NN'de ogrenme yoktur, fit yalnizca egitim verisini saklar.
    adimlar.append(("knn", KNeighborsClassifier(
        n_neighbors=k, weights=agirlik, metric=metrik,
        algorithm="auto", leaf_size=30)))
    # Pipeline: fit ve predict cagrilarinda adimlar sirayla uygulanir.
    return Pipeline(adimlar)


def en_iyi_knn_modeli():
    """SECILEN_PARAMETRELER ile fit edilmemis K-NN Pipeline'i dondurur."""
    # ** ile sozlukteki anahtarlar knn_hatti'ya isimli arguman olarak gecer.
    return knn_hatti(**SECILEN_PARAMETRELER)
