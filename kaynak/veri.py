"""Cleveland kalp hastaligi verisi: indirme, yukleme ve sizintisiz on isleme.

Kullanim:
    from kaynak.veri import yukle_veri, onisleme_hatti
    X, y = yukle_veri()      # X: 303x13 ozellik (NaN'lar korunur), y: 0/1
    model = Pipeline([("on", onisleme_hatti("onehot")),
                      ("knn", KNeighborsClassifier())])
    # model.fit(X_egitim, y_egitim) -> tum ogrenme yalnizca egitim katmaninda

Ham veriyi indirmek ve dogrulamak icin (proje kokunden):
    python -m kaynak.veri

Bolumler: (1) indirme ve dogrulama, (2) yukleme ve ikili hedef,
(3) sizintisiz on isleme hatlari.

Sutun gruplari ve kararlar:
    SAYISAL   : age, trestbps, chol, thalach, oldpeak (surekli)
    ORDINAL   : ca (0-3, sirali; sayisal gibi ele alinir, eksik 4)
    KATEGORIK : sex, cp, fbs, restecg, exang, slope, thal (thal'de eksik 2)
    HEDEF     : num -> hedef; 0 -> 0 (Hastalik yok), 1-4 -> 1 (Hastalik var).
                Pozitif sinif 1 = "Hastalik var".

Yukleme asamasinda hicbir donusum (doldurma, olcekleme, kodlama) yapilmaz; eksik
degerler NaN olarak kalir. Donusumler yalnizca egitim katmaninda ogrenilmek
uzere on isleme hatti ile Pipeline icinde yapilir.

On isleme kararlari:
    Eksik deger:
      - SAYISAL (age, trestbps, chol, thalach, oldpeak): medyan.
      - ORDINAL (ca): en sik deger (sirali tamsayi; medyan kesirli deger
        uretebilir).
      - KATEGORIK: en sik deger.
    Olcekleme: SAYISAL ve ca icin StandardScaler (ortalama 0, std 1).
    Kodlama (yalnizca KATEGORIK):
      - "onehot": OneHotEncoder(handle_unknown="ignore"), drop yok (mesafe
        tabanli yontemlerde tum duzeyler esit agirlikta kalir). Cikti 25 sutun.
      - "ordinal": OrdinalEncoder (bilinmeyen -> -1); sutun basina bir sayi,
        yapay bir sira dayatir. Cikti 13 sutun.
    Hatlar yalnizca Pipeline icinde, egitim katmaninda fit edilmek uzere
    uretilir; dis fit eden/tum veriye uygulayan yardimci bilerek yoktur.
    Sonucu etkileyebilecek kutuphane varsayilanlari kodda acik yazilir.

Egitim amaclidir, doktor yerine gecmez.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

KOK = Path(__file__).resolve().parent.parent
HAM_KLASOR = KOK / "veri" / "ham"
VERI_DOSYASI = HAM_KLASOR / "processed.cleveland.data"
ACIKLAMA_DOSYASI = HAM_KLASOR / "heart-disease.names"

SUTUNLAR = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

SAYISAL = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINAL = ["ca"]
KATEGORIK = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
OZELLIKLER = SAYISAL + ORDINAL + KATEGORIK
HEDEF_ADI = "hedef"


# --------------------------------------------------------------------------
# (1) Indirme ve dogrulama
# --------------------------------------------------------------------------
# Dosyalar veri/ham/ altina yazilir; varsa indirme atlanir (idempotent).
# Birincil kaynak UCI zip dosyasidir; basarisiz olursa UCI'nin dogrudan
# klasoru denenir. Icerik once bellekte dogrulanir, sonra diske yazilir.
UCI_ZIP = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_DOGRUDAN = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"


def _indir(url):
    istek = urllib.request.Request(url, headers={"User-Agent": "veri-indirici"})
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        return yanit.read()


def _zipten():
    zip_bayt = _indir(UCI_ZIP)
    with zipfile.ZipFile(io.BytesIO(zip_bayt)) as z:
        adlar = {Path(a).name: a for a in z.namelist()}
        return (z.read(adlar["processed.cleveland.data"]),
                z.read(adlar["heart-disease.names"]))


def _dogrudan():
    return (_indir(UCI_DOGRUDAN + "processed.cleveland.data"),
            _indir(UCI_DOGRUDAN + "heart-disease.names"))


def dogrula_metin(metin):
    """303 satir, 14 sutun, '?' eksik isareti; sayilari dondurur."""
    satirlar = [s for s in metin.splitlines() if s.strip()]
    if len(satirlar) != 303:
        raise ValueError(f"Beklenen 303 satir, bulunan {len(satirlar)}")
    alanlar = [s.split(",") for s in satirlar]
    if any(len(a) != 14 for a in alanlar):
        raise ValueError("Her satirda 14 sutun olmali")
    hedef = [int(float(a[13])) for a in alanlar]
    return {
        "satir": len(satirlar),
        "sutun": 14,
        "ca_eksik": sum(a[11].strip() == "?" for a in alanlar),
        "thal_eksik": sum(a[12].strip() == "?" for a in alanlar),
        "hedef_0": sum(h == 0 for h in hedef),
        "hedef_1_4": sum(h > 0 for h in hedef),
    }


def dogrula(yol=VERI_DOSYASI):
    """Diskteki veri dosyasini dogrular (bkz. dogrula_metin)."""
    return dogrula_metin(yol.read_text())


def kaydet(veri, aciklama, klasor=HAM_KLASOR):
    """Veri baytlarini once bellekte dogrular; gecerliyse diske yazar.

    Bozuk ya da eksik icerikte ValueError verir ve diske hicbir sey yazmaz.
    """
    if not aciklama or not aciklama.strip():
        raise ValueError("Aciklama dosyasi (heart-disease.names) bos")
    sonuc = dogrula_metin(veri.decode("utf-8", errors="strict"))
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    (klasor / VERI_DOSYASI.name).write_bytes(veri)
    (klasor / ACIKLAMA_DOSYASI.name).write_bytes(aciklama)
    return sonuc


def indir():
    """Ham veri yoksa UCI'dan indirir ve dogrular; varsa yalnizca dogrular."""
    if VERI_DOSYASI.exists() and ACIKLAMA_DOSYASI.exists():
        print("Ham veri zaten var, indirme atlandi.")
        print("Dogrulama:", dogrula())
        return
    sonuc = None
    for ad, fonksiyon in (("UCI zip", _zipten), ("UCI dogrudan", _dogrudan)):
        try:
            veri, aciklama = fonksiyon()
            sonuc = kaydet(veri, aciklama)
            print(f"Kaynak: {ad}")
            break
        except Exception as hata:  # noqa: BLE001
            print(f"{ad} basarisiz: {hata}", file=sys.stderr)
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
    df = pd.read_csv(VERI_DOSYASI, header=None, names=SUTUNLAR,
                     na_values="?", dtype=np.float64)
    df["num"] = df["num"].astype(int)
    return df


def yukle_veri():
    """(X, y) dondurur.

    X: yalnizca 13 ozellik (OZELLIKLER sirasinda), ham degerler, eksikler NaN.
    y: ikili hedef (int 0/1, ad "hedef"); 1 = Hastalik var (pozitif sinif).
    Hicbir doldurma/olcekleme/kodlama yapilmaz.
    """
    df = yukle_ham()
    X = df[OZELLIKLER].copy()
    y = (df["num"] > 0).astype(int).rename(HEDEF_ADI)
    return X, y


# --------------------------------------------------------------------------
# (3) Sizintisiz on isleme hatlari
# --------------------------------------------------------------------------
def _sayisal_adim(strateji, olcekle):
    """Doldurma (+ istege bagli standart olcekleme) Pipeline'i."""
    adimlar = [("doldur", SimpleImputer(missing_values=np.nan,
                                        strategy=strateji))]
    if olcekle:
        adimlar.append(("olcek", StandardScaler(with_mean=True, with_std=True)))
    return Pipeline(adimlar)


def onisleme_hatti(kodlama="onehot", olcekle=True):
    """Yeni (fit edilmemis) ColumnTransformer dondurur.

    kodlama: "onehot" veya "ordinal" (kategorik sutunlar icin).
    olcekle: False ise StandardScaler yoktur (doldurma ve kodlama vardir;
    olcek etkisini gostermek icin).
    Sutun sirasi: SAYISAL, ORDINAL (ca), KATEGORIK.
    """
    if kodlama == "onehot":
        kodlayici = OneHotEncoder(categories="auto", drop=None,
                                  handle_unknown="ignore", sparse_output=False)
    elif kodlama == "ordinal":
        kodlayici = OrdinalEncoder(categories="auto",
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1)
    else:
        raise ValueError("kodlama 'onehot' veya 'ordinal' olmali")
    kategorik = Pipeline([("doldur", SimpleImputer(missing_values=np.nan,
                                                   strategy="most_frequent")),
                          ("kodla", kodlayici)])
    return ColumnTransformer(
        [("sayisal", _sayisal_adim("median", olcekle), SAYISAL),
         ("ordinal", _sayisal_adim("most_frequent", olcekle), ORDINAL),
         ("kategorik", kategorik, KATEGORIK)],
        verbose_feature_names_out=False)


def kmeans_icin_hat():
    """Yalnizca surekli sayisal sutunlar icin medyan doldurma + olcekleme.

    Diger sutunlar atilir (remainder="drop"). Pipeline icinde kullanilir.
    """
    return ColumnTransformer([("sayisal", _sayisal_adim("median", True), SAYISAL)],
                             remainder="drop", verbose_feature_names_out=False)


def ozellik_adlari(hat):
    """Fit edilmis hattin (ColumnTransformer ya da icinde bulunduran Pipeline)
    donusturulmus sutun adlarini liste olarak dondurur.

    Pipeline verilirse ilk adim (on isleme) kullanilir.
    """
    if isinstance(hat, Pipeline):
        hat = hat.steps[0][1]
    return [str(a) for a in np.asarray(hat.get_feature_names_out())]


if __name__ == "__main__":
    indir()
