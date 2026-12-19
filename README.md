# K-NN ve K-Means ile Kalp Hastalığı Risk Analizi

UCI Heart Disease veri setinin Cleveland alt kümesi (303 kayıt, 13 özellik ve hedef) üzerinde iki yöntem uygulanır: K-NN ile sınıflandırma (hastalık yok / var) ve K-Means ile kümeleme. Sonuçlar bir Streamlit panelinde sunulur.

> **Eğitim amaçlıdır, doktor yerine geçmez.**

## Çevrimiçi

- Sunum sitesi (GitHub Pages): https://fm2-devs.github.io/cleveland-veri-analizi/ Sitedeki dosya adları ve kod pencereleri bu depodaki ilgili dosyaya bağlanır.
- Panel (Streamlit Community Cloud): https://cleveland-data-analysis.streamlit.app/ Ücretsiz sunucu uykudaysa ilk açılış bir dakika kadar sürebilir.
- Panel Streamlit Community Cloud'da yayınlanır: giriş dosyası `panel/app.py`, Python 3.12 (Advanced settings bölümünden seçilir). Bulut, `panel/requirements.txt` dosyasındaki sabit sürümleri kurar; tema ayarı kökteki `.streamlit/config.toml` dosyasından okunur.

## Kurulum

Python 3.12 gereklidir. `requirements.txt` içindeki sürümler `==` ile sabittir; sonuçlar bu sürümlerle üretildi (sonucu etkileyebilecek dolaylı bağımlılıklar `joblib` ve `threadpoolctl` dahil).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Veriyi indirme

```bash
python -m kaynak.veri
```

Ham veri `veri/ham/` altına indirilir ve doğrulanır (303 satır, 14 sütun). Dosyalar varsa indirme atlanır.

## Sentez tablolarını üretme

```bash
python -m kaynak.degerlendirme
```

`sonuclar/sentez/` altındaki özet tabloları (`ozet_tablo.csv`, `sadelestirme_ozet_tablo.csv`) mevcut sonuç CSV dosyalarından yeniden üretir; yeni istatistik hesaplamaz.

## Testler

```bash
python -m pytest testler
```

## Paneli çalıştırma

```bash
streamlit run panel/app.py
```

Panel tek sayfadır: hasta bilgileri elle girilir ya da PDF raporu ile yüklenir, dört yöntem (K-NN, lojistik regresyon, Random Forest, SVM) sonucu ve nedenini gösterir. K-NN seçiliyken en yakın hastalar tablo ve haritada görünür. "Bu modele ne kadar güvenilir?" kutusundaki sayılar yalnızca `sonuclar/karsilastirma/karsilastirma_tablo.csv` içindeki iç içe çapraz doğrulama sonuçlarından gelir (ortalama ve bir standart sapma aralığı). Paneldeki modeller yalnızca tahmin göstermek için tüm veride eğitilir, başarı ölçümü değildir. Girilen değerler ve yüklenen PDF diske yazılmaz. Tarayıcıda yalnızca animasyon için model çıktı sayıları (hasta girdisi değil) oturum belleğinde tutulur ve sekme kapanınca silinir.

### Örnek raporlar

PDF yüklemesi yalnızca bu projenin kendi rapor şablonunu okur. Denemek için kurgusal altı örnek rapor `panel/ornek_raporlar/` içindedir (sentetik, gerçek hasta değil, Cleveland satırlarının kopyası değil). Yeniden üretmek için:

```bash
python panel/ornek_rapor_uret.py
```

Betik Türkçe karakterler için sistemde DejaVu Sans yazı tipi arar, bulamazsa açık hata verir (yazı tipi depoya konmaz). Üretim belirleyicidir, aynı dosyalar çıkar. Panelde "PDF raporu yükle" düğmesine basıp bir rapor seçilir, okunan değerler forma yazılır, kontrol edilip "Değerleri onayla ve tahmin et" denir. `rapor_06.pdf` bilerek bozuktur ve hata mesajlarını göstermek içindir.

`panel/ornek_raporlar/ANAHTAR.md`, her örnek raporun tasarım hedefini (ör. hastalık yok gibi görünen profil, modellerin ayrıştığı profil) ve beklenen model çıktılarını listeler. Bunlar gerçek tanı değil, tasarım hedefidir. Panel bu dosyayı okumaz.

## Klasör yapısı

```
veri/ham/        Ham Cleveland verisi ve açıklama dosyası
veri/islenmis/   İşlenmiş veri
defterler/       Jupyter defterleri
kaynak/          Python modülleri
  veri.py          indirme ve doğrulama, yükleme, sızıntısız ön işleme hatları
  knn.py           K-NN hattı
  kmeans.py        K-Means hattı ve küme -> etiket sınıflandırıcı
  modeller.py      lojistik regresyon, SVM, Random Forest, çoğunluk tabanı, ızgaralar
  degerlendirme.py çapraz doğrulama, metrikler, istatistiksel test, eşik ve hata analizi, sentez tabloları
panel/           Streamlit paneli
  app.py           giriş noktası, tema/uyarı bandı ve tahmin ile en yakın komşular sayfası
  tema.py          açık ve koyu tema, ortak CSS, animasyonlu HTML/SVG grafik bileşenleri
  veriler.py       veri, modeller ve CV tablosu okuma (önbellekli)
  pdf_oku.py       PDF rapor okuma ve doğrulama (yalnızca kendi şablonumuz)
  ornek_rapor_uret.py  sentetik örnek raporları üretir
  ornek_raporlar/  altı örnek rapor PDF'i ve ANAHTAR.md
  requirements.txt panelin çalışması için gereken sabit sürümler (bulut kurulumu)
sunum/           Sunum sitesi: `python sunum/olustur.py` ile `index.html` üretilir
.github/workflows/pages.yml  siteyi GitHub Pages'te yayınlar
.streamlit/      Streamlit tema ve sunucu ayarı (kökten çalıştırmada okunur)
sonuclar/        Tablolar ve şekiller (sentez/: artı/eksi sentez notu ve özet tablolar, `python -m kaynak.degerlendirme` ile üretilir)
testler/         pytest testleri
```

## Veri atfı

UCI Machine Learning Repository, Heart Disease veri seti. Yaratıcılar: Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano. Lisans: CC BY 4.0. https://archive.ics.uci.edu/dataset/45/heart+disease
