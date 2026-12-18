"""Karsilastirma modelleri: lojistik regresyon, SVM, Random Forest, cogunluk tabani.

Kullanim:
    from kaynak.veri import yukle_veri
    from kaynak.degerlendirme import capraz_dogrula
    from kaynak.modeller import lr_hatti, svm_hatti, rf_hatti, taban_hatti
    from kaynak.modeller import en_iyi_model, IZGARALAR
    X, y = yukle_veri()
    tablo, ozet = capraz_dogrula(lr_hatti(alpha=0.3), X, y)
    model = en_iyi_model("rf").fit(X, y)    # fit edilmemis Pipeline doner
    # "knn" ve "kmeans" adlari kaynak.knn / kaynak.kmeans modellerini dondurur.

Ilkeler:
    - Tum hatlar Pipeline([("on", onisleme_hatti(kodlama)), ("model", ...)]).
      Doldurma, olcekleme ve kodlama yalnizca egitim bolumunde ogrenilir.
    - Ayni on isleme hepsinde kullanilir (RF olcekleme gerektirmez, StandardScaler agaclarin bolmelerini degistirmez, tutarlilik icin korunur).
    - Pozitif sinif 1 = "Hastalik var".
    - Skor: LR ve RF `predict_proba` verir. SVM olasilik uretmez (`probability` kullanilmaz, scikit-learn 1.9'dan beri kullanimdan kalkmistir), bu yuzden `decision_function` kullanilir. AUC icin siralama yeterlidir. Cogunluk tabani sabit olasilik verir, bu yuzden AUC tam 0,5 olur.
    - Izgaralar anahtar olarak Pipeline adim adlarini kullanir ("model__...", "on"). Tum modellerde ayni kodlama secenegi (one-hot / ordinal) vardir.
    - Egitim amaclidir, doktor yerine gecmez.

SECILEN_PARAMETRELER: her model icin, tum veride tekrarli 5x10 CV (dengeli dogruluk) ile ayni izgaradan secilen nihai yapilandirma (kaynak.knn ile ayni yontem, kasitlidir). Bu secim yalnizca dagitim (panel) icindir, basari kestirimi degildir ve iyimserdir. Tarafsiz basari ic ice CV sonucundan okunur (sonuclar/karsilastirma/ozet.md).
"""
# Siniflandiricilar: DummyClassifier (cogunluk tabani), RandomForestClassifier, LogisticRegression, SVC (SVM). Pipeline: on isleme ve model zinciri.
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# TOHUM: ortak rastgelelik tohumu. K-NN ve K-Means modullerinden nihai ayarlar ve kurucu islevler alinir. degerlendirme.py bu modulu yalnizca bir islev icinde ice aktarir, boylece dongusel import olmaz.
from kaynak.degerlendirme import TOHUM
from kaynak.kmeans import (SECILEN_PARAMETRELER as KMEANS_SECILEN,
                           kume_tahmin_siniflandirici)
from kaynak.knn import en_iyi_knn_modeli, knn_hatti
# onisleme_hatti: tum hatlarin ortak on isleme adimi.
from kaynak.veri import onisleme_hatti

# KODLAMALAR: izgarada karsilastirilan iki kategorik kodlama.
KODLAMALAR = ["onehot", "ordinal"]
# RF_AGAC_SAYISI: sabit tutulur, ayar parametresi degildir. Farkli agac sayilari (100, 300, 500) kontrol deneyinde denendi, fark gosterilemedi, sure ise agac sayisiyla artar (kanit: defterler/06_kontrol_deneyleri.ipynb, sonuclar/kontrol/ozet.md ve rf_agac_tablo.csv).
RF_AGAC_SAYISI = 300

# Nihai yapilandirmalar: tum veride tekrarli 5x10 CV, dengeli dogruluk. Iyimserdir, basari kestirimi degildir (hesap: defterler/04_model_karsilastirma.ipynb nihai yapilandirma hucresi, sonuc: sonuclar/karsilastirma/ozet.md). Defterdeki kontrol bu sozlugun arama sonucuyla eslestigini yazdirir, izgara icinde olmasini testler/test_modeller.py test_secilen_parametreler_izgara_icinde sinar.
SECILEN_PARAMETRELER = {
    # lr: alpha duzenlilestirme siddeti (buyuk deger katsayilari daha cok kucultur). l1_ratio 0 ise saf L2 duzenlilestirme. kodlama: one-hot. alpha=10: tekrarli CV dengeli dogruluk 0,8481 ile en iyi (hesap: defterler/04_model_karsilastirma.ipynb).
    "lr": {"alpha": 10, "l1_ratio": 0.0, "kodlama": "onehot"},
    # svm: c hata cezasi (buyuk deger marji daraltir). kernel 'rbf': dogrusal olmayan cekirdek.
    # gamma: rbf cekirdeginin genisligi (buyuk deger daha yerel karar siniri). c=1, gamma=0.01, rbf: tekrarli CV dengeli dogruluk 0,8459 ile en iyi (hesap: defterler/04_model_karsilastirma.ipynb).
    "svm": {"c": 1, "kernel": "rbf", "gamma": 0.01, "kodlama": "onehot"},
    # rf: max_depth agac derinligi siniri (asiri uymayi azaltir). min_samples_leaf: yaprakta en az ornek sayisi. max_features: her bolmede bakilan ozellik sayisi ('sqrt' ozellik sayisinin karekoku). Secilen derinlik 3, yaprak 5, sqrt: tekrarli CV dengeli dogruluk 0,8354 (hesap: defterler/04_model_karsilastirma.ipynb).
    "rf": {"max_depth": 3, "min_samples_leaf": 5, "max_features": "sqrt",
           "kodlama": "onehot"},
    # taban: ayar yoktur, yalnizca on isleme kodlamasi secilir.
    "taban": {"kodlama": "onehot"},
}


def taban_hatti(kodlama="onehot"):
    """Cogunluk sinifi tabani: DummyClassifier(most_frequent) + on isleme.

    Her ornege egitimin cogunluk sinifini verir, olasilik sabittir (AUC = 0,5).
    """
    # Tum hatlar iki adimlidir: 'on' (on isleme) ve 'model'. Adlar IZGARALAR anahtarlariyla uyumludur.
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     # most_frequent: egitimde en cok gorulen sinifi her zaman tahmin eder. Ogrenme yoktur, diger modellerin gecmesi gereken alt sinirdir.
                     ("model", DummyClassifier(strategy="most_frequent"))])


def lr_hatti(alpha=1.0, l1_ratio=0.0, kodlama="onehot"):
    """Lojistik regresyon (fit edilmemis Pipeline).

    alpha: duzenlilestirme siddeti (scikit-learn 1.10 ile C = 1/alpha).
    l1_ratio: 0 -> L2, 1 -> L1 (seyrek katsayilar). Cozucu: saga.
    """
    # Ayni on isleme (olcekleme dahil): duzenlilestirme ve saga cozucusu olcekli ozelliklerle daha saglikli calisir.
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     # alpha: duzenlilestirme siddeti. l1_ratio: 0 saf L2, 1 saf L1 (bazi katsayilari tam sifirlar). solver='saga': hem L1 hem L2 destekler.
                     # max_iter=5000: yakinsama icin yeterince yuksek. tol: durma olcutu.
                     # class_weight=None: siniflara ozel agirlik yok. random_state: saga rastgele sira kullanir, tohum sabit.
                     ("model", LogisticRegression(
                         alpha=alpha, l1_ratio=l1_ratio, solver="saga",
                         max_iter=5000, tol=1e-4, class_weight=None,
                         random_state=TOHUM))])


def svm_hatti(c=1.0, kernel="rbf", gamma="scale", kodlama="onehot"):
    """SVM (fit edilmemis Pipeline), skor `decision_function` (olasilik yok)."""
    # On isleme ve model. Skor olarak decision_function kullanilir, olasilik uretilmez.
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     # Parametre C hata cezasidir. kernel: 'rbf' ya da 'linear'. gamma: rbf genisligi ('scale' otomatik deger). tol: durma toleransi.
                     # class_weight=None: sinif agirligi yok.
                     # random_state: yalnizca olasilik acikken etkilidir, burada olasilik kapali, tohum acik yazildi.
                     ("model", SVC(C=c, kernel=kernel, gamma=gamma, tol=1e-3,
                                   class_weight=None, random_state=TOHUM))])


def rf_hatti(max_depth=None, min_samples_leaf=1, max_features="sqrt",
             kodlama="onehot", n_estimators=RF_AGAC_SAYISI):
    """Random Forest (fit edilmemis Pipeline), sabit agac sayisi, tohum sabit."""
    # On isleme ve model.
    return Pipeline([("on", onisleme_hatti(kodlama)),
                     ("model", RandomForestClassifier(
                         # n_estimators: agac sayisi. criterion='gini': bolme olcutu (gini kirliligi). bootstrap=True: her agac yerine koymali orneklemle egitilir.
                         # class_weight=None: sinif agirligi yok. max_depth, min_samples_leaf, max_features: agac karmasikligini sinirlar. random_state: tekrar uretilebilirlik. n_jobs=1: tek is parcacigi, paralellik gerekirse disaridan yapilir.
                         n_estimators=n_estimators, criterion="gini",
                         bootstrap=True, class_weight=None, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=TOHUM,
                         n_jobs=1))])


# Ad ve hat kurucu islev eslemesi (en_iyi_model icin).
_HATLAR = {"taban": taban_hatti, "lr": lr_hatti, "svm": svm_hatti,
           "rf": rf_hatti}


# Izgarada 'on' adimi iki farkli on isleme hatti ile degistirilir (one-hot ve ordinal). GridSearchCV bir adimi baska bir nesneyle degistirebilir, boylece kodlama da ayar parametresi olur.
def _on_izgarasi():
    return [onisleme_hatti(k) for k in KODLAMALAR]


# Izgaralar: ayar emegi benzer buyuklukte (LR 36, SVM 60, RF 64 yapilandirma, K-NN izgarasi 160). Hepsinde kodlama secenegi vardir. Her biri 5 katli ic CV'de taranir. Anahtar adlari Pipeline adimlariyla uyumludur (adim__parametre).
# IZGARALAR: her modelin taranan parametre degerleri. Anahtar bicimi adim__parametre.
IZGARALAR = {
    # taban: yalnizca kodlama secimi.
    "taban": {"on": _on_izgarasi()},
    # lr: alpha logaritmik aralikli (alpha kat kat degistiginde etkisi anlamli), l1_ratio yalnizca saf L2 ve saf L1, kodlama iki secenek.
    "lr": {"model__alpha": [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
           "model__l1_ratio": [0.0, 1.0],
           "on": _on_izgarasi()},
    # svm: iki ayri alt izgara, cunku gamma yalnizca rbf cekirdeginde anlamlidir. Liste halindeki izgaralar GridSearchCV'de alt izgara birlesimi olarak taranir.
    "svm": [{"model__kernel": ["rbf"],
             "model__C": [0.1, 0.3, 1, 3, 10, 30],
             "model__gamma": [0.003, 0.01, 0.03, 0.1],
             "on": _on_izgarasi()},
            # linear alt izgara: gamma yok.
            {"model__kernel": ["linear"],
             "model__C": [0.1, 0.3, 1, 3, 10, 30],
             "on": _on_izgarasi()}],
    # rf: max_depth icin None, derinlik siniri olmamasi demektir.
    "rf": {"model__max_depth": [2, 3, 5, None],
           "model__min_samples_leaf": [1, 3, 5, 8],
           "model__max_features": ["sqrt", 0.5],
           "on": _on_izgarasi()},
}


def izgara_boyutu(ad):
    """Izgaradaki yapilandirma sayisi."""
    # Liste ise alt izgaralar, sozluk ise tek izgara.
    izgara = IZGARALAR[ad]
    parcalar = izgara if isinstance(izgara, list) else [izgara]
    # Her parcanin yapilandirma sayisi, parametre deger sayilarinin carpimidir. Parcalar toplanir.
    # toplam: butun parcalarin yapilandirma sayisi.
    toplam = 0
    for p in parcalar:
        # n: bu parcadaki yapilandirma sayisi, her parametrenin deger sayisiyla carpilir.
        n = 1
        for deger in p.values():
            n *= len(deger)
        toplam += n
    return toplam


def en_iyi_model(ad):
    """SECILEN_PARAMETRELER ile fit edilmemis Pipeline dondurur.

    ad: "taban", "lr", "svm", "rf", "knn" ya da "kmeans". "knn" -> kaynak.knn.en_iyi_knn_modeli(). "kmeans" -> kume -> etiket siniflandirici (kaynak.kmeans.kume_tahmin_siniflandirici, K secilen K-Means K'si).
    """
    # K-NN ve K-Means icin ilgili modullerin kurucu islevleri kullanilir.
    if ad == "knn":
        return en_iyi_knn_modeli()
    # K-Means: K, n_init ve ozellik kumesi kmeans.SECILEN_PARAMETRELER'den alinir.
    if ad == "kmeans":
        return kume_tahmin_siniflandirici(
            k=KMEANS_SECILEN["k"], n_init=KMEANS_SECILEN["n_init"],
            ozellikler=KMEANS_SECILEN["ozellikler"])
    # Taninmayan ad hata verir.
    if ad not in _HATLAR:
        raise ValueError("ad taban, lr, svm, rf, knn veya kmeans olmali")
    # ** ile SECILEN_PARAMETRELER sozlugu hat kurucusuna isimli arguman olarak gecer.
    return _HATLAR[ad](**SECILEN_PARAMETRELER[ad])


def model_kur(ad, parametreler):
    """Ic ice CV gunlugunden okunan parametrelerle fit edilmemis Pipeline kurar.

    ad: "lr", "svm", "rf" ya da "knn". parametreler: gunluk satirindan {parametre: deger}. Bos hucre (None) atlanir (sinirsiz max_depth haric).
    """
    # Gunluk hucresi bos ise (None) atlanir, kurucunun varsayilani kalir. max_depth haric: orada None 'sinirsiz' anlamina gelir.
    p = {k: v for k, v in parametreler.items() if v is not None
         or k == "max_depth"}
    # Gunluk degerleri sayiya ya da metne cevrilip ilgili hat kurulur.
    if ad == "lr":
        # alpha ve l1_ratio sayiya cevrilir.
        return lr_hatti(alpha=float(p["alpha"]), l1_ratio=float(p["l1_ratio"]),
                        kodlama=p["kodlama"])
    if ad == "svm":
        # SVM: C gunlukte buyuk harfle yazilir. gamma dogrusal cekirdekte bos (None) olur.
        arg = {"c": float(p["C"]), "kernel": p["kernel"], "kodlama": p["kodlama"]}
        if p.get("gamma") is not None:
            arg["gamma"] = float(p["gamma"])
        return svm_hatti(**arg)
    if ad == "rf":
        # RF max_features: 'sqrt' metin kalir, oran (ornegin 0.5) sayiya cevrilir.
        mf = p["max_features"]
        mf = mf if mf == "sqrt" else float(mf)
        # max_depth bos ise sinirsiz derinlik (None).
        md = p.get("max_depth")
        return rf_hatti(max_depth=None if md is None else int(md),
                        min_samples_leaf=int(p["min_samples_leaf"]),
                        max_features=mf, kodlama=p["kodlama"])
    # K-NN: k, agirlik, metrik ve kodlama gunlukten alinir.
    if ad == "knn":
        return knn_hatti(k=int(p["k"]), agirlik=p["agirlik"],
                         metrik=p["metrik"], kodlama=p["kodlama"])
    # Taninmayan ad hata verir.
    raise ValueError("ad lr, svm, rf veya knn olmali")
