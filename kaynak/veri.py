"""Cleveland kalp hastaligi verisi: indirme, yukleme ve sizintisiz on isleme.

Kullanim:
    from kaynak.veri import yukle_veri, onisleme_hatti
    X, y = yukle_veri()      # X: 13 ozellik (NaN'lar korunur), y: 0/1
    model = Pipeline([("on", onisleme_hatti("onehot")),
                      ("knn", KNeighborsClassifier())])
    # model.fit(X_egitim, y_egitim): tum ogrenme yalnizca egitim katmaninda olur

Ham veriyi indirmek ve dogrulamak icin (proje kokunden):
    python -m kaynak.veri

Bolumler: (1) indirme ve dogrulama, (2) yukleme ve ikili hedef, (3) sizintisiz on isleme hatlari.

Sutun gruplari ve kararlar:
    SAYISAL   : age, trestbps, chol, thalach, oldpeak (surekli)
    ORDINAL   : ca (0-3, sirali, sayisal gibi ele alinir, eksik 4)
    KATEGORIK : sex, cp, fbs, restecg, exang, slope, thal (thal'de eksik 2)
    HEDEF     : num -> hedef. 0 -> 0 (Hastalik yok), 1-4 -> 1 (Hastalik var).
                Pozitif sinif 1 = "Hastalik var".

Yukleme asamasinda hicbir donusum (doldurma, olcekleme, kodlama) yapilmaz, eksik degerler NaN olarak kalir. Donusumler yalnizca egitim katmaninda ogrenilmek uzere on isleme hatti ile Pipeline icinde yapilir.

On isleme kararlari:
    Eksik deger:
      - SAYISAL (age, trestbps, chol, thalach, oldpeak): medyan.
      - ORDINAL (ca): en sik deger (sirali tamsayi, medyan kesirli deger uretebilir).
      - KATEGORIK: en sik deger.
    Olcekleme: SAYISAL ve ca icin StandardScaler (ortalama 0, std 1).
    Kodlama (yalnizca KATEGORIK):
      - "onehot": OneHotEncoder(handle_unknown="ignore"), drop yok (mesafe tabanli yontemlerde tum duzeyler esit agirlikta kalir). Cikti 25 sutun.
      - "ordinal": OrdinalEncoder (bilinmeyen -> -1), sutun basina bir sayi, yapay bir sira dayatir. Cikti 13 sutun.
    Hatlar yalnizca Pipeline icinde, egitim katmaninda fit edilmek uzere uretilir. Dista fit eden ya da tum veriye uygulayan yardimci bilerek yoktur.
    Sonucu etkileyebilecek kutuphane varsayilanlari kodda acik yazilir.

Egitim amaclidir, doktor yerine gecmez.
"""
# Standart kutuphane: io (bellekte bayt akisi), sys (hata cikisi ve stderr), urllib.request (dosya indirme), zipfile (zip acma), pathlib.Path (isletim sisteminden bagimsiz dosya yolu).
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

# Ucuncu parti paketler: numpy (sayisal diziler ve NaN), pandas (tablo). scikit-learn:
# ColumnTransformer (sutun gruplarina ayri islem uygular), SimpleImputer (eksik deger doldurma), Pipeline (adimlari zincirler), OneHotEncoder ve OrdinalEncoder (kategori kodlama), StandardScaler (olcekleme).
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Proje koku: bu dosya kaynak/ icindedir, iki ust klasor proje kokudur. resolve() yolu mutlak hale getirir, program nereden calistirilirsa calistirilsin ayni yer bulunur.
KOK = Path(__file__).resolve().parent.parent
# Ham veri dosyalarinin yerleri. Dosya adlari UCI'daki orijinal adlardir.
HAM_KLASOR = KOK / "veri" / "ham"
VERI_DOSYASI = HAM_KLASOR / "processed.cleveland.data"
ACIKLAMA_DOSYASI = HAM_KLASOR / "heart-disease.names"

# UCI dosyasinda baslik satiri yoktur, sutun adlari bu sirayla verilir (13 ozellik ve hedef num).
SUTUNLAR = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# Sutun gruplari. SAYISAL: surekli olculer. ORDINAL: ca, 0-3 arasi sirali sayi. KATEGORIK: degerleri birbirinden ustun olmayan siniflar. OZELLIKLER: 13 ozellik sutunu, SAYISAL, ORDINAL, KATEGORIK sirasinda (on isleme hattinin sutun sirasiyla ayni). HEDEF_ADI: ikili hedefin sutun adi.
SAYISAL = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINAL = ["ca"]
KATEGORIK = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
OZELLIKLER = SAYISAL + ORDINAL + KATEGORIK
HEDEF_ADI = "hedef"


# --------------------------------------------------------------------------
# (1) Indirme ve dogrulama
# --------------------------------------------------------------------------
# Dosyalar veri/ham/ altina yazilir, varsa indirme atlanir (idempotent).
# Birincil kaynak UCI zip dosyasidir, basarisiz olursa UCI'nin dogrudan klasoru denenir. Icerik once bellekte dogrulanir, sonra diske yazilir.
# Indirme adresleri: once zip, olmazsa dogrudan klasor.
UCI_ZIP = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_DOGRUDAN = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"


# Verilen adresten dosyanin ham baytlarini indirir.
def _indir(url):
    # User-Agent basligi: bazi sunucular basliksiz istekleri reddeder. Kisisel bilgi icermeyen genel bir ad verilir.
    istek = urllib.request.Request(url, headers={"User-Agent": "veri-indirici"})
    # timeout=60: sunucu 60 saniye icinde yanit vermezse hata verilir, program sonsuza kadar beklemez. with: is bitince baglanti kapanir.
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        # read(): yanitin tum baytlarini dondurur.
        return yanit.read()


# Zip dosyasini diske yazmadan bellege indirir ve icinden veri ile aciklama dosyalarini cikarir.
def _zipten():
    zip_bayt = _indir(UCI_ZIP)
    # io.BytesIO: baytlari dosya gibi okunabilir yapar, ZipFile bunu dogrudan acar.
    with zipfile.ZipFile(io.BytesIO(zip_bayt)) as z:
        # Zip icindeki klasor yapisi degisebilir. Bu yuzden yalnizca dosya adina gore {ad: tam yol} sozlugu kurulur.
        adlar = {Path(a).name: a for a in z.namelist()}
        # Iki dosya bayt olarak doner: veri ve aciklama.
        return (z.read(adlar["processed.cleveland.data"]),
                z.read(adlar["heart-disease.names"]))


# Zip basarisiz olursa yedek yol: iki dosya UCI klasorunden tek tek indirilir. Donus yine (veri, aciklama) bayt cifti.
def _dogrudan():
    return (_indir(UCI_DOGRUDAN + "processed.cleveland.data"),
            _indir(UCI_DOGRUDAN + "heart-disease.names"))


def dogrula_metin(metin):
    """Veri metnini bellekte dogrular, ozet sayilari sozluk olarak dondurur.

    Beklenen: 303 satir, satir basina 14 sutun, eksik isareti '?'.
    Uyumsuzlukta ValueError verir.
    """
    # Bos satirlar atilir (dosya sonundaki yeni satir gibi).
    satirlar = [s for s in metin.splitlines() if s.strip()]
    # Beklenen kayit sayisi tutmuyorsa dosya bozuk ya da yanlistir, devam edilmez.
    if len(satirlar) != 303:
        raise ValueError(f"Beklenen 303 satir, bulunan {len(satirlar)}")
    # Her satir virgulden bolunerek alanlara ayrilir.
    alanlar = [s.split(",") for s in satirlar]
    # Her satirda 14 alan olmali: 13 ozellik ve num.
    if any(len(a) != 14 for a in alanlar):
        raise ValueError("Her satirda 14 sutun olmali")
    # float() '2' ve '2.0' gibi yazimlarin ikisini de okur, sonra int'e cevrilir.
    hedef = [int(float(a[13])) for a in alanlar]
    # Ozet sozlugu: satir ve sutun sayisi, ca ve thal sutunlarindaki eksik ('?') sayisi, hedef dagilimi (0 = hastalik yok, 1-4 = hastalik var).
    return {
        "satir": len(satirlar),
        "sutun": 14,
        # Alan 11 ca, alan 12 thal sutunudur (0'dan baslayan sira). strip: bosluklari yok sayar.
        "ca_eksik": sum(a[11].strip() == "?" for a in alanlar),
        "thal_eksik": sum(a[12].strip() == "?" for a in alanlar),
        "hedef_0": sum(h == 0 for h in hedef),
        "hedef_1_4": sum(h > 0 for h in hedef),
    }


def dogrula(yol=VERI_DOSYASI):
    """Diskteki veri dosyasini dogrular (bkz. dogrula_metin)."""
    return dogrula_metin(yol.read_text())


def kaydet(veri, aciklama, klasor=HAM_KLASOR):
    """Veri baytlarini once bellekte dogrular, gecerliyse diske yazar.

    Bozuk ya da eksik icerikte ValueError verir ve diske hicbir sey yazmaz.
    """
    # Aciklama dosyasi bos ise hicbir sey yazilmaz, yarim veri seti kalmasin.
    if not aciklama or not aciklama.strip():
        raise ValueError("Aciklama dosyasi (heart-disease.names) bos")
    # Once bellekte dogrulanir. decode(errors='strict'): bayt gecerli UTF-8 degilse hata verir, bozuk indirme fark edilir. Hata cikarsa asagidaki yazma satirlarina hic gelinmez.
    sonuc = dogrula_metin(veri.decode("utf-8", errors="strict"))
    # Klasor yoksa olusturulur (parents: ust klasorleri de, exist_ok: varsa hata verme).
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    # Dosyalar ham bayt olarak yazilir, icerik degistirilmez.
    (klasor / VERI_DOSYASI.name).write_bytes(veri)
    (klasor / ACIKLAMA_DOSYASI.name).write_bytes(aciklama)
    return sonuc


def indir():
    """Ham veri yoksa UCI'dan indirir ve dogrular, varsa yalnizca dogrular."""
    # Iki dosya da zaten varsa indirme atlanir (idempotent: kac kez calistirilirsa ayni sonuc).
    if VERI_DOSYASI.exists() and ACIKLAMA_DOSYASI.exists():
        print("Ham veri zaten var, indirme atlandi.")
        print("Dogrulama:", dogrula())
        return
    # sonuc None kalirsa hicbir kaynak basarili olmamis demektir.
    sonuc = None
    # Kaynaklar sirayla denenir, ilki basarili olursa digerine gecilmez.
    for ad, fonksiyon in (("UCI zip", _zipten), ("UCI dogrudan", _dogrudan)):
        # Ag hatasi, bozuk zip ve dogrulama hatasi ayni sekilde yakalanip sonraki kaynaga gecilir.
        try:
            veri, aciklama = fonksiyon()
            sonuc = kaydet(veri, aciklama)
            print(f"Kaynak: {ad}")
            break
        # Genis except bilerek: her turlu hata sonraki kaynaga gecmek icin yeterli sebeptir. Mesaj stderr'e yazilir.
        except Exception as hata:  # noqa: BLE001
            print(f"{ad} basarisiz: {hata}", file=sys.stderr)
    # Iki kaynak da basarisizsa aciklayici mesajla durulur (sys.exit metni stderr'e yazar, cikis kodu 1 olur).
    if sonuc is None:
        sys.exit("Veri UCI zip ve dogrudan klasorden alinamadi ya da dogrulanamadi; "
                 "ag baglantisini kontrol edip yeniden deneyin.")
    print("Ham veri yazildi.")
    print("Dogrulama:", sonuc)


# --------------------------------------------------------------------------
# (2) Yukleme ve ikili hedef
# --------------------------------------------------------------------------
def yukle_ham():
    """Ham tabloyu dondurur: '?' -> NaN, tum sutunlar float, adlar SUTUNLAR.

    Orijinal 5 sinifli `num` sutunu korunur (0-4).
    """
    # header=None: dosyada baslik satiri yok. names: sutun adlari. na_values='?': eksik isareti NaN olur. dtype=float64: '?' yuzunden sutunlar metin olarak okunmasin.
    df = pd.read_csv(VERI_DOSYASI, header=None, names=SUTUNLAR,
                     na_values="?", dtype=np.float64)
    # num, 0-4 arasi sinif etiketidir, tam sayiya geri cevrilir.
    df["num"] = df["num"].astype(int)
    return df


def yukle_veri():
    """(X, y) dondurur.

    X: yalnizca 13 ozellik (OZELLIKLER sirasinda), ham degerler, eksikler NaN.
    y: ikili hedef (int 0/1, ad "hedef"), 1 = Hastalik var (pozitif sinif).
    Hicbir doldurma, olcekleme ya da kodlama yapilmaz.
    """
    df = yukle_ham()
    # Yalnizca 13 ozellik sutunu, OZELLIKLER sirasinda. copy(): asil tablo degismesin.
    X = df[OZELLIKLER].copy()
    # num > 0 ise 1 (hastalik var), num = 0 ise 0. astype(int): True/False degerleri 0/1 tam sayisi olur. rename: seri adi 'hedef' olur.
    y = (df["num"] > 0).astype(int).rename(HEDEF_ADI)
    return X, y


# --------------------------------------------------------------------------
# (3) Sizintisiz on isleme hatlari
# --------------------------------------------------------------------------
def _sayisal_adim(strateji, olcekle):
    """Doldurma (+ istege bagli standart olcekleme) Pipeline'i."""
    # SimpleImputer: NaN degerleri verilen stratejiyle doldurur ('median' ya da 'most_frequent').
    # Doldurma degeri fit sirasinda yalnizca egitim verisinden ogrenilir. missing_values=np.nan: eksik isareti NaN.
    adimlar = [("doldur", SimpleImputer(missing_values=np.nan,
                                        strategy=strateji))]
    # olcekle=True ise doldurmadan sonra olcekleme adimi eklenir.
    if olcekle:
        # StandardScaler: (x - ortalama) / standart sapma. Mesafe tabanli yontemlerde buyuk birimli sutunlar (chol gibi) baskin olmasin diye. Ortalama ve std yalnizca egitimden ogrenilir.
        # with_mean ve with_std varsayilandir, acik yazildi.
        adimlar.append(("olcek", StandardScaler(with_mean=True, with_std=True)))
    # Pipeline: adimlar sirayla fit edilir ve uygulanir.
    return Pipeline(adimlar)


def onisleme_hatti(kodlama="onehot", olcekle=True):
    """Yeni (fit edilmemis) ColumnTransformer dondurur.

    kodlama: "onehot" veya "ordinal" (kategorik sutunlar icin).
    olcekle: False ise StandardScaler yoktur (doldurma ve kodlama vardir), olcek etkisini gostermek icin kullanilir.
    Sutun sirasi: SAYISAL, ORDINAL (ca), KATEGORIK.
    """
    # Kodlayici secimi. Kategorilerin neler oldugu egitim verisinden ogrenilir.
    if kodlama == "onehot":
        # OneHotEncoder: her kategori duzeyi icin 0/1 sutunu uretir. categories='auto': duzeyler egitim verisinden bulunur. drop=None: hicbir duzey atilmaz, mesafe yontemlerinde tum duzeyler esit agirlikta kalir. handle_unknown='ignore': egitimde gorulmeyen duzey hata vermez, o satirin ilgili sutunlari 0 olur. sparse_output=False: seyrek matris yerine duz dizi dondurur.
        kodlayici = OneHotEncoder(categories="auto", drop=None,
                                  handle_unknown="ignore", sparse_output=False)
    # OrdinalEncoder: her duzeyi tek bir tam sayiya cevirir, sutun sayisi artmaz. Duzeyler arasinda yapay bir sira ve uzaklik dayatir, bu yuzden one-hot ile karsilastirilir. Egitimde gorulmeyen duzey -1 olur.
    elif kodlama == "ordinal":
        kodlayici = OrdinalEncoder(categories="auto",
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1)
    # Taninmayan kodlama adi sessizce kabul edilmesin.
    else:
        raise ValueError("kodlama 'onehot' veya 'ordinal' olmali")
    # Kategorik sutun hatti: once eksikler en sik degerle doldurulur, sonra kodlanir. Sira onemli: boylece NaN ayri bir kategori sayilmaz.
    kategorik = Pipeline([("doldur", SimpleImputer(missing_values=np.nan,
                                                   strategy="most_frequent")),
                          ("kodla", kodlayici)])
    # ColumnTransformer: her sutun grubuna ayri hat uygular. sayisal: medyan doldurma (aykiri degerlerden ortalamaya gore daha az etkilenir) ve olcekleme. ordinal (ca): sirali tam sayi oldugu icin en sik deger (medyan kesirli deger uretebilir) ve olcekleme. kategorik: yukaridaki hat. Cikti sutun sirasi: SAYISAL, ORDINAL, KATEGORIK.
    return ColumnTransformer(
        [("sayisal", _sayisal_adim("median", olcekle), SAYISAL),
         ("ordinal", _sayisal_adim("most_frequent", olcekle), ORDINAL),
         ("kategorik", kategorik, KATEGORIK)],
        # verbose_feature_names_out=False: cikti sutun adlarina 'sayisal__' gibi on ek eklenmez.
        verbose_feature_names_out=False)


def kmeans_icin_hat():
    """Yalnizca surekli sayisal sutunlar icin medyan doldurma + olcekleme.

    Diger sutunlar atilir (remainder="drop"). Pipeline icinde kullanilir.
    """
    # K-Means ortalama ve oklid uzakligi kullanir, ikili ya da kategorik sutunlarin ortalamasi anlamli degildir. Bu yuzden yalnizca 5 surekli sutun alinir. remainder='drop': geri kalan sutunlar cikarilir.
    return ColumnTransformer([("sayisal", _sayisal_adim("median", True), SAYISAL)],
                             remainder="drop", verbose_feature_names_out=False)


def ozellik_adlari(hat):
    """Fit edilmis hattin (ColumnTransformer ya da icinde bulunduran Pipeline) donusturulmus sutun adlarini liste olarak dondurur.

    Pipeline verilirse ilk adim (on isleme) kullanilir.
    """
    # Pipeline verilirse on isleme adimi alinir. steps, (ad, nesne) ciftleri listesidir, [0][1] ilk adimin nesnesidir.
    if isinstance(hat, Pipeline):
        hat = hat.steps[0][1]
    # get_feature_names_out: donusumden sonraki sutun adlari. str() ile duz metne cevrilir.
    return [str(a) for a in np.asarray(hat.get_feature_names_out())]


# Dosya dogrudan calistirilirsa (python -m kaynak.veri) yalnizca indirme ve dogrulama yapilir. Baska dosya import ederse bu blok calismaz.
if __name__ == "__main__":
    indir()
