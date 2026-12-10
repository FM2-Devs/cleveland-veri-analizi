# K-NN ve K-Means ile Kalp Hastalığı Risk Analizi

UCI Heart Disease veri setinin Cleveland alt kümesi (303 kayıt, 13 özellik ve hedef) üzerinde iki yöntem uygulanır: K-NN ile sınıflandırma (hastalık yok / var) ve K-Means ile kümeleme. Sonuçlar bir Streamlit panelinde sunulur.

> **Eğitim amaçlıdır, doktor yerine geçmez.**

## Kurulum

Python 3.12 gereklidir.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Veriyi indirme

```bash
python kaynak/veri_indir.py
```

Ham veri `veri/ham/` altına indirilir ve doğrulanır (303 satır, 14 sütun). Dosyalar varsa indirme atlanır.

## Testler

```bash
python -m pytest testler
```

## Klasör yapısı

```
veri/ham/        Ham Cleveland verisi ve açıklama dosyası
veri/islenmis/   İşlenmiş veri
defterler/       Jupyter defterleri
kaynak/          Python modülleri (veri_indir.py, knn.py, kmeans.py, modeller.py, hata_analizi.py vb.)
panel/           Streamlit paneli
sonuclar/        Tablolar ve şekiller
testler/         pytest testleri
```

## Veri atfı

UCI Machine Learning Repository, Heart Disease veri seti. Yaratıcılar: Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano. Lisans: CC BY 4.0. https://archive.ics.uci.edu/dataset/45/heart+disease
