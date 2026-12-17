# Model karşılaştırması özeti (Cleveland, Hastalık var = 1)

> Eğitim amaçlıdır, doktor yerine geçmez.

Aynı veri, aynı ön işleme ilkesi (yalnızca eğitim katmanında öğrenilir), aynı 5x10 dış katmanlar (50 katman, tohum 42), her modelde hiperparametre seçimi yalnızca iç döngüde (5 kat, ölçüt dengeli doğruluk). Değerler ortalama ± std (50 dış katman). Ondalık ayırıcı virgüldür.

## Ana karşılaştırma tablosu (iç içe CV)

| Model | Doğruluk | Duyarlılık | Özgüllük | Kesinlik | F1 | Dengeli doğruluk | ROC AUC |
|---|---|---|---|---|---|---|---|
| Çoğunluk tabanı | 0,5413 ± 0,0053 | 0,0000 ± 0,0000 | 1,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,5000 ± 0,0000 | 0,5000 ± 0,0000 |
| Lojistik regresyon | 0,8379 ± 0,0452 | 0,7777 ± 0,0620 | 0,8891 ± 0,0594 | 0,8598 ± 0,0671 | 0,8147 ± 0,0512 | 0,8334 ± 0,0452 | 0,9074 ± 0,0331 |
| K-NN | 0,8156 ± 0,0437 | 0,7476 ± 0,0676 | 0,8733 ± 0,0572 | 0,8372 ± 0,0663 | 0,7875 ± 0,0520 | 0,8105 ± 0,0442 | 0,8901 ± 0,0373 |
| K-Means (K sabit) | 0,7061 ± 0,0596 | 0,6587 ± 0,0878 | 0,7462 ± 0,0711 | 0,6897 ± 0,0705 | 0,6715 ± 0,0708 | 0,7025 ± 0,0603 | 0,7025 ± 0,0603 |
| K-Means (K eğitimde) | 0,7044 ± 0,0591 | 0,6543 ± 0,0904 | 0,7469 ± 0,0723 | 0,6891 ± 0,0704 | 0,6685 ± 0,0713 | 0,7006 ± 0,0599 | 0,7032 ± 0,0612 |
| Random Forest | 0,8294 ± 0,0450 | 0,7633 ± 0,0674 | 0,8854 ± 0,0578 | 0,8532 ± 0,0639 | 0,8036 ± 0,0521 | 0,8243 ± 0,0453 | 0,9074 ± 0,0333 |
| SVM | 0,8383 ± 0,0475 | 0,7669 ± 0,0686 | 0,8989 ± 0,0631 | 0,8699 ± 0,0721 | 0,8128 ± 0,0550 | 0,8329 ± 0,0478 | 0,9034 ± 0,0351 |

K-NN ve K-Means satırları önceki paketlerin hazır dış katman tablolarından alındı; `tekrar, kat` sırası, test boyutu ve gerçek pozitif sayısı tüm tablolarda birebir eşleşir (doğrulandı; n_test ortalama 60,6, n_eğitim 242,4). K-Means (K sabit): K=2 tüm veride etiketsiz iç ölçütle seçildi (hafif iyimserlik: seçim tüm veriyi görmüştür); K-Means (K eğitimde) daha sıkı sürümdür. Çoğunluk tabanı sabit olasılık verdiğinden AUC tam 0,5'tir. Izgaralar: Lojistik regresyon 36, K-NN 160, SVM 60, Random Forest 64 yapılandırma (ayar emeği aynı büyüklük sırasında, bire bir eşit değil; K-NN'in ızgarası ucuz bir model için daha geniştir).

Nihai yapılandırmalar (`SECILEN_PARAMETRELER`) tüm veride tekrarlı CV ile seçildi; aynı katmanlarda aşağıdaki sayıları verir. **İyimserdir, başarı kestirimi değildir** (yalnızca panel için model belirler). Seçim yöntemi K-NN paketiyle aynıdır (aynı ızgarada, tüm veride tekrarlı 5x10 CV, dengeli doğruluk) ve kasıtlıdır; defter seçimi yeniden yapıp sabitlerle eşitliğini assert eder:

| Model (nihai yapılandırma, iyimser) | Doğruluk | Duyarlılık | ROC AUC |
|---|---|---|---|
| Lojistik regresyon | 0,8528 ± 0,0466 | 0,7899 ± 0,0758 | 0,9142 ± 0,0321 |
| K-NN | 0,8370 ± 0,0466 | 0,7734 ± 0,0662 | 0,9071 ± 0,0347 |
| K-Means (K sabit) | 0,7061 ± 0,0596 | 0,6587 ± 0,0878 | 0,7025 ± 0,0603 |
| Random Forest | 0,8397 ± 0,0489 | 0,7835 ± 0,0682 | 0,9079 ± 0,0345 |
| SVM | 0,8522 ± 0,0444 | 0,7698 ± 0,0654 | 0,9109 ± 0,0328 |

## Eşleştirilmiş testler (Nadeau-Bengio, Holm)

Fark = model - referans. Holm: metrik başına ve referans başına bir aile (6 karşılaştırma). `min_fark`: ham p < 0,05 için gereken en küçük mutlak fark; gözlenen fark bunun altındaysa test o büyüklükte farkı gösterebilecek güçte değildir, bu yüzden anlamlı olmayan sonuçlar «eşdeğer» değil «fark gösterilemedi» diye okunur.

### Referans: K-NN

| Model | Ölçüt | Fark | t | p (ham) | p (Holm) | min_fark | Sonuç |
|---|---|---|---|---|---|---|---|
| Çoğunluk tabanı | Doğruluk | -0,2743 | -11,93 | <0,001 | <0,001 | 0,0462 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | Doğruluk | +0,0223 | 1,12 | 0,269 | 0,774 | 0,0402 | fark gösterilemedi |
| K-Means (K sabit) | Doğruluk | -0,1095 | -3,25 | 0,002 | 0,008 | 0,0677 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | Doğruluk | -0,1111 | -3,42 | 0,001 | 0,006 | 0,0653 | anlamlı (Holm p<0,05) |
| Random Forest | Doğruluk | +0,0138 | 0,87 | 0,389 | 0,774 | 0,0319 | fark gösterilemedi |
| SVM | Doğruluk | +0,0227 | 1,14 | 0,258 | 0,774 | 0,0399 | fark gösterilemedi |
| Çoğunluk tabanı | Dengeli doğruluk | -0,3105 | -13,53 | <0,001 | <0,001 | 0,0461 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | Dengeli doğruluk | +0,0230 | 1,17 | 0,250 | 0,749 | 0,0396 | fark gösterilemedi |
| K-Means (K sabit) | Dengeli doğruluk | -0,1080 | -3,15 | 0,003 | 0,011 | 0,0689 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | Dengeli doğruluk | -0,1099 | -3,34 | 0,002 | 0,008 | 0,0661 | anlamlı (Holm p<0,05) |
| Random Forest | Dengeli doğruluk | +0,0139 | 0,88 | 0,381 | 0,749 | 0,0316 | fark gösterilemedi |
| SVM | Dengeli doğruluk | +0,0224 | 1,13 | 0,264 | 0,749 | 0,0399 | fark gösterilemedi |
| Çoğunluk tabanı | Duyarlılık | -0,7476 | -21,29 | <0,001 | <0,001 | 0,0706 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | Duyarlılık | +0,0301 | 1,12 | 0,267 | 0,801 | 0,0538 | fark gösterilemedi |
| K-Means (K sabit) | Duyarlılık | -0,0889 | -1,77 | 0,084 | 0,334 | 0,1012 | fark gösterilemedi |
| K-Means (K eğitimde) | Duyarlılık | -0,0934 | -1,92 | 0,061 | 0,305 | 0,0979 | fark gösterilemedi |
| Random Forest | Duyarlılık | +0,0156 | 0,64 | 0,524 | 1,000 | 0,0489 | fark gösterilemedi |
| SVM | Duyarlılık | +0,0193 | 0,65 | 0,517 | 1,000 | 0,0594 | fark gösterilemedi |
| Çoğunluk tabanı | ROC AUC | -0,3901 | -20,14 | <0,001 | <0,001 | 0,0389 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | ROC AUC | +0,0172 | 1,09 | 0,283 | 0,748 | 0,0319 | fark gösterilemedi |
| K-Means (K sabit) | ROC AUC | -0,1876 | -5,48 | <0,001 | <0,001 | 0,0688 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | ROC AUC | -0,1869 | -5,37 | <0,001 | <0,001 | 0,0699 | anlamlı (Holm p<0,05) |
| Random Forest | ROC AUC | +0,0173 | 1,17 | 0,249 | 0,748 | 0,0298 | fark gösterilemedi |
| SVM | ROC AUC | +0,0133 | 0,92 | 0,363 | 0,748 | 0,0291 | fark gösterilemedi |

### Referans: çoğunluk tabanı

| Model | Ölçüt | Fark | t | p (ham) | p (Holm) | min_fark | Sonuç |
|---|---|---|---|---|---|---|---|
| Lojistik regresyon | Doğruluk | +0,2967 | 12,52 | <0,001 | <0,001 | 0,0476 | anlamlı (Holm p<0,05) |
| K-NN | Doğruluk | +0,2743 | 11,93 | <0,001 | <0,001 | 0,0462 | anlamlı (Holm p<0,05) |
| K-Means (K sabit) | Doğruluk | +0,1648 | 5,39 | <0,001 | <0,001 | 0,0615 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | Doğruluk | +0,1632 | 5,36 | <0,001 | <0,001 | 0,0612 | anlamlı (Holm p<0,05) |
| Random Forest | Doğruluk | +0,2881 | 12,28 | <0,001 | <0,001 | 0,0472 | anlamlı (Holm p<0,05) |
| SVM | Doğruluk | +0,2971 | 11,78 | <0,001 | <0,001 | 0,0507 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | Dengeli doğruluk | +0,3334 | 14,19 | <0,001 | <0,001 | 0,0472 | anlamlı (Holm p<0,05) |
| K-NN | Dengeli doğruluk | +0,3105 | 13,53 | <0,001 | <0,001 | 0,0461 | anlamlı (Holm p<0,05) |
| K-Means (K sabit) | Dengeli doğruluk | +0,2025 | 6,46 | <0,001 | <0,001 | 0,0630 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | Dengeli doğruluk | +0,2006 | 6,45 | <0,001 | <0,001 | 0,0625 | anlamlı (Holm p<0,05) |
| Random Forest | Dengeli doğruluk | +0,3243 | 13,77 | <0,001 | <0,001 | 0,0473 | anlamlı (Holm p<0,05) |
| SVM | Dengeli doğruluk | +0,3329 | 13,40 | <0,001 | <0,001 | 0,0499 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | Duyarlılık | +0,7777 | 24,14 | <0,001 | <0,001 | 0,0648 | anlamlı (Holm p<0,05) |
| K-NN | Duyarlılık | +0,7476 | 21,29 | <0,001 | <0,001 | 0,0706 | anlamlı (Holm p<0,05) |
| K-Means (K sabit) | Duyarlılık | +0,6587 | 14,44 | <0,001 | <0,001 | 0,0917 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | Duyarlılık | +0,6543 | 13,93 | <0,001 | <0,001 | 0,0944 | anlamlı (Holm p<0,05) |
| Random Forest | Duyarlılık | +0,7633 | 21,80 | <0,001 | <0,001 | 0,0704 | anlamlı (Holm p<0,05) |
| SVM | Duyarlılık | +0,7669 | 21,51 | <0,001 | <0,001 | 0,0716 | anlamlı (Holm p<0,05) |
| Lojistik regresyon | ROC AUC | +0,4074 | 23,70 | <0,001 | <0,001 | 0,0345 | anlamlı (Holm p<0,05) |
| K-NN | ROC AUC | +0,3901 | 20,14 | <0,001 | <0,001 | 0,0389 | anlamlı (Holm p<0,05) |
| K-Means (K sabit) | ROC AUC | +0,2025 | 6,46 | <0,001 | <0,001 | 0,0630 | anlamlı (Holm p<0,05) |
| K-Means (K eğitimde) | ROC AUC | +0,2032 | 6,39 | <0,001 | <0,001 | 0,0639 | anlamlı (Holm p<0,05) |
| Random Forest | ROC AUC | +0,4074 | 23,53 | <0,001 | <0,001 | 0,0348 | anlamlı (Holm p<0,05) |
| SVM | ROC AUC | +0,4034 | 22,12 | <0,001 | <0,001 | 0,0366 | anlamlı (Holm p<0,05) |

## Hedef: doğruluk >= 0,80 ve duyarlılık >= 0,80

| Model | Doğruluk | Duyarlılık | Doğruluk hedefi | Duyarlılık hedefi | İkisi birden | Katman (doğr >= 0,80) | Katman (duy >= 0,80) | Katman (ikisi) |
|---|---|---|---|---|---|---|---|---|
| Çoğunluk tabanı | 0,5413 | 0,0000 | hayır | hayır | hayır | 0/50 | 0/50 | 0/50 |
| Lojistik regresyon | 0,8379 | 0,7777 | evet | hayır | hayır | 41/50 | 17/50 | 17/50 |
| K-NN | 0,8156 | 0,7476 | evet | hayır | hayır | 37/50 | 8/50 | 8/50 |
| K-Means (K sabit) | 0,7061 | 0,6587 | hayır | hayır | hayır | 2/50 | 1/50 | 0/50 |
| K-Means (K eğitimde) | 0,7044 | 0,6543 | hayır | hayır | hayır | 2/50 | 1/50 | 0/50 |
| Random Forest | 0,8294 | 0,7633 | evet | hayır | hayır | 39/50 | 17/50 | 17/50 |
| SVM | 0,8383 | 0,7669 | evet | hayır | hayır | 39/50 | 15/50 | 14/50 |

Doğruluk >= 0,80 tutturan modeller: Lojistik regresyon, K-NN, Random Forest, SVM. Duyarlılık >= 0,80 tutturan modeller: yok. İkisini birden tutturan: yok. Hedefi tutturmak için test verisine bakılmadı, hiperparametreler bu amaçla ayarlanmadı.

## Küçük örneklem (ayarsız varsayılan yapılandırmalar, aynı alt örnek tüm modellerde)

| Model | %30 doğruluk | %50 doğruluk | %75 doğruluk | %100 doğruluk (ayarsız) | %30 AUC | %100 AUC |
|---|---|---|---|---|---|---|
| Çoğunluk tabanı | 0,5413 ± 0,0053 | 0,5413 ± 0,0053 | 0,5413 ± 0,0053 | 0,5413 ± 0,0053 | 0,5000 | 0,5000 |
| Lojistik regresyon | 0,8268 ± 0,0385 | 0,8310 ± 0,0357 | 0,8290 ± 0,0394 | 0,8376 ± 0,0402 | 0,9010 | 0,9103 |
| K-NN | 0,8139 ± 0,0427 | 0,8172 ± 0,0417 | 0,8254 ± 0,0399 | 0,8215 ± 0,0353 | 0,8640 | 0,8779 |
| K-Means (K sabit) | 0,7048 ± 0,0565 | 0,7051 ± 0,0607 | 0,7067 ± 0,0569 | 0,7061 ± 0,0596 | 0,7013 | 0,7025 |
| Random Forest | 0,8159 ± 0,0443 | 0,8175 ± 0,0439 | 0,8202 ± 0,0478 | 0,8195 ± 0,0521 | 0,8953 | 0,9040 |
| SVM | 0,8172 ± 0,0435 | 0,8264 ± 0,0415 | 0,8268 ± 0,0392 | 0,8343 ± 0,0396 | 0,8905 | 0,8990 |

Her hücre 50 dış katmanın ortalama ± std'sidir (ayarsız yapılandırma: seçim iyimserliği yok). K-NN karşısındaki Nadeau-Bengio / Holm testleri: `ogrenme_boyutu_test_tablo.csv`.

Eğitim bölümünün %30'unda (ortalama 72 satır) doğruluk: Lojistik regresyon 0,8268, SVM 0,8172, Random Forest 0,8159, K-NN 0,8139. %100'den %30'a doğruluk kaybı: Random Forest 0,0036, K-NN 0,0076, Lojistik regresyon 0,0108, SVM 0,0171 (K-NN kaybı 2. sırada, 1 = en az kayıp; dört modelde de kayıp en çok 0,0171: bu aralıkta eğriler düze yakındır, karşılaştırma zayıf ayırt edicidir). K-NN %30'da 4. sırada (en yüksek: Lojistik regresyon; hiçbir fark Holm sonrası anlamlı değil): K-NN'in küçük veri avantajı gösterilemedi.

Ayarın (iç içe CV) ayarsız varsayılana göre doğruluk kazancı: Lojistik regresyon +0,0003 (Holm p=1,000), SVM +0,0040 (Holm p=1,000), Random Forest +0,0099 (Holm p=1,000), K-NN -0,0059 (Holm p=1,000).

## Süre (ms, ilk dış katman, nihai yapılandırmalar; fit 15, tahmin 30 tekrar medyanı)

| Model | Fit (ms) | Tahmin (ms, 61 satır) |
|---|---|---|
| Çoğunluk tabanı | 16,0 | 6,19 |
| Lojistik regresyon | 20,3 | 6,31 |
| K-NN | 16,2 | 7,00 |
| K-Means (K sabit) | 14,7 | 2,55 |
| Random Forest | 292,0 | 20,52 |
| SVM | 18,0 | 6,87 |

Fit süresi sırası (kısadan uzuna, LR/K-NN/RF/SVM): K-NN, SVM, Lojistik regresyon, Random Forest; tahmin süresi sırası: Lojistik regresyon, SVM, K-NN, Random Forest. Çoğunluk tabanı yalnızca ön işlemeyi ölçer (fit 16,0 ms, tahmin 6,19 ms); K-NN'in bunun üstündeki fit süresi +0,3 ms, tahmin süresi +0,81 ms, yani süre farkları büyük ölçüde ön işlemedir ve K-NN'in «eğitimsizliği» bu ölçekte süreyle ölçülebilir bir avantaj değildir. RF fit süresi tabanın 18 katıdır. Süreler makineye ve çalıştırmaya göre değişir; milisaniye düzeyinde olduğundan bu veri boyutunda pratikte önemsizdir.

## Yorumlanabilirlik

Ölçülen: modelin sakladığı değer sayısı: LR 26, K-NN 6292 (eğitim kayıtlarının kendisi), K-Means 10, RF 4322 düğüm, SVM 3771. K-NN'in sakladığı değer sayısı LR'ninkinin yaklaşık 242 katıdır; K-NN modeli parametre sayısı bakımından kompakt değildir (K-NN'in yorumlanabilirliği modelin boyutundan değil, tek tek komşu kayıtlarına bakmaktan gelir). Niteliksel (sayıyla kanıtlanmadı): K-NN tahmini gerçek benzer hastalarla gösterilir; örnek hastada K=17 komşudan 17 tanesi Hastalık var, en yakın mesafe 2,067, en uzak 7,467, P=1,000 (gerçek 1, tahmin 1). LR aynı hasta için küresel bir açıklama verir (en büyük katkılar: ca +0,91, oldpeak +0,55, cp_4.0 +0,54); LR'de 25 katsayıdan 21 tanesi 50 eğitim bölümünün en az %90'ında aynı işaretlidir. Permütasyon önemi ilk üç özellik: Lojistik regresyon: ca, thal, cp; SVM: ca, thal, cp; Random Forest: thal, cp, ca; K-NN: thal, cp, ca; dört modelde de ilk üç özellik kümesi aynıdır (ca, cp, thal), yani yorumlanabilirlik açısından özellik sıralaması modelden bağımsız tutarlıdır. (One-hot sütunlar çiftler halinde zıt işaretli katsayı alır, örneğin sex_0 / sex_1; katsayılar bu yüzden fazlalıklı okunur.) 

Yorumlanabilirlik iddiasının ölçülebilir kısmı yalnızca model boyutudur (`yorumlanabilirlik_olcum.csv`); vaka bazlı açıklamanın anlaşılırlığı niteliksel bir değerlendirmedir ve bu çalışmada sayıyla kanıtlanmamıştır.

| Model | Saklanan değer sayısı | Tanım |
|---|---|---|
| Çoğunluk tabanı | 1 | tek sınıf etiketi |
| Lojistik regresyon | 26 | sıfırdan farklı katsayı + kesişim |
| K-NN | 6292 | saklanan eğitim kayıtları (satır x sütun) + etiketler |
| K-Means (K sabit) | 10 | küme merkezi değerleri (K x sütun) |
| Random Forest | 4322 | toplam ağaç düğümü (300 ağaç) |
| SVM | 3771 | destek vektörleri x (sütun + çift katsayı) + kesişim |

Ayar dağılımı (50 dış katman). Bu ölçüt ızgara boyutuna bağlıdır ve modeller arasında karşılaştırılamaz; yön iddiası yapılmaz. Model: farklı seçilen yapılandırma / ızgara boyutu (oran), en sık seçilen yapılandırmanın payı: K-NN: 35 / 160 (0,22), 5/50; Lojistik regresyon: 15 / 36 (0,42), 8/50; SVM: 23 / 60 (0,38), 9/50; Random Forest: 30 / 64 (0,47), 5/50.

## Hocanın sorusu: K-NN ve K-Means diğer algoritmalara göre avantajlı mı?

1. **Doğruluk.** Denetimli modellerin iç içe CV doğruluk sırası: SVM 0,8383 > Lojistik regresyon 0,8379 > Random Forest 0,8294 > K-NN 0,8156 (çoğunluk tabanı 0,5413). K-NN 4. sırada.
2. En yüksek doğruluğa sahip SVM; SVM - K-NN doğruluk farkı +0,0227 (ham p=0,258, Holm p=0,774; fark gösterilemedi).
3. K-NN karşısında üç denetimli rakip x 4 ölçüt (doğruluk, dengeli doğruluk, duyarlılık, AUC) = 12 karşılaştırmada Holm sonrası anlamlı fark sayısı 0 (rakip lehine 0, K-NN lehine 0); kalan 12 karşılaştırmada fark gösterilemedi. Fark gösterilememesi eşdeğerlik kanıtı değildir (50 katmanda yöntem büyük varyans taşır; `min_fark` sütununa bakın).
4. Ayrıntı: Lojistik regresyon - K-NN doğruluk farkı +0,0223 (ham p=0,269, Holm p=0,774; fark gösterilemedi); Random Forest - K-NN doğruluk farkı +0,0138 (ham p=0,389, Holm p=0,774; fark gösterilemedi); SVM - K-NN doğruluk farkı +0,0227 (ham p=0,258, Holm p=0,774; fark gösterilemedi).
5. **K-NN doğrulukta en iyi model değildir;** avantajı doğruluk olarak sunmak veriyle desteklenmez.
6. Doğruluk >= 0,80 tutturan modeller: Lojistik regresyon, K-NN, Random Forest, SVM. Duyarlılık >= 0,80 tutturan modeller: yok. İkisini birden tutturan: yok.
7. **K-Means.** K-Means (K sabit) küme -> etiket sınıflandırıcısı olarak doğruluk 0,7061 ± 0,0596, duyarlılık 0,6587 ± 0,0878, ROC AUC 0,7025 ± 0,0603; K-Means (K sabit) - K-NN doğruluk farkı -0,1095 (ham p=0,002, Holm p=0,008; anlamlı (Holm p<0,05)); K-Means (K sabit) - taban doğruluk farkı +0,1648 (Holm p<0,001; anlamlı (Holm p<0,05)); K-Means (K sabit) - K-NN duyarlılık farkı -0,0889 (ham p=0,084, Holm p=0,334; fark gösterilemedi). K-Means tabandan anlamlı derecede iyi ama K-NN'in anlamlı olarak gerisindedir. K-Means etiketsiz bir yöntemdir; küme yapısının hastalık etiketiyle yalnızca kısmen örtüşmesi bir bulgudur, eksiklik değildir. AUC, kümelerin hastalık oranından geldiği için en fazla K farklı skor üretir (K=2: en fazla iki).
8. **Neden K-NN / K-Means.** K-NN: parametrik varsayım yok ve tahmin gerçek komşu kayıtlarla açıklanabilir (niteliksel; sayıyla kanıtlanmadı). Ölçülen: eğitim aşaması yok, ancak ön işleme dışında fit süresi farkı +0,3 ms olduğundan bu süreyle ayırt edilemez; model 6292 değer saklar (LR: 26), yani boyut olarak kompakt değildir; ayar dağılımı için yukarıdaki (karşılaştırılamaz) ölçüte bakın. K-Means: merkezler 10 değerle okunabilir (5 sürekli özelliğin özgün birimlerinde yorumlanır), ancak sınıflandırma doğruluğu K-NN'den düşüktür (yukarıdaki fark).
9. **Küçük örneklem.** Eğitim bölümünün %30'unda (ortalama 72 satır) doğruluk: Lojistik regresyon 0,8268, SVM 0,8172, Random Forest 0,8159, K-NN 0,8139. %100'den %30'a doğruluk kaybı: Random Forest 0,0036, K-NN 0,0076, Lojistik regresyon 0,0108, SVM 0,0171 (K-NN kaybı 2. sırada, 1 = en az kayıp; dört modelde de kayıp en çok 0,0171: bu aralıkta eğriler düze yakındır, karşılaştırma zayıf ayırt edicidir). K-NN %30'da 4. sırada (en yüksek: Lojistik regresyon; hiçbir fark Holm sonrası anlamlı değil): K-NN'in küçük veri avantajı gösterilemedi.
10. **Sonuç.** K-NN doğruluk, duyarlılık ve AUC bakımından denetimli rakiplerine genel bir üstünlük göstermedi (sayısal sıralamada geridir, fark gösterilemedi); LR, K-NN'den sayısal olarak daha doğru (fark +0,0223; gösterilemedi), 26 değerle tanımlanır (K-NN 6292); K-NN'in savunulabilir avantajı niteliksel ve sezgiseldir: tahmin, gerçek benzer hastalara bakılarak açıklanır; bu çalışma bu avantajı sayıyla kanıtlamadı ve ölçülen ölçütlerde (doğruluk, duyarlılık, AUC, model boyutu) K-NN'in LR / SVM'ye üstünlüğü gösterilemedi; K-Means sınıflandırma için uygun bir model değildir (K-NN'den anlamlı olarak kötü), keşifsel kümeleme aracı olarak değer taşır.

## Model artıları / eksileri (bu çalışmadaki bulgulara göre)

### K-NN

**Artılar**
1. Tabandan anlamlı olarak iyi ve rekabetçi: doğruluk 0,8156 ± 0,0437, duyarlılık 0,7476 ± 0,0676, ROC AUC 0,8901 ± 0,0373; K-NN - taban doğruluk farkı +0,2743 (Holm p<0,001; anlamlı (Holm p<0,05)).
2. Tahmin gerçek komşu kayıtlarla gösterilebilir (örnek hastada K=17 komşudan 17 tanesi Hastalık var; niteliksel avantaj, sayıyla kanıtlanmadı).
3. Eğitim aşaması yok, ancak ön işleme dışında fit süresi farkı +0,3 ms (16,2 ms toplam); bu ölçekte süreyle ölçülebilir bir avantaj değildir.

**Eksiler**
1. K-NN doğrulukta en iyi model değil: SVM - K-NN doğruluk farkı +0,0227 (ham p=0,258, Holm p=0,774; fark gösterilemedi).
2. Duyarlılık 0,7476 ± 0,0676: hedef (0,80) tutmuyor.
3. Ölçeklemeye çok duyarlı (K-NN paketi ölçümü: K=5 one-hot doğruluk ölçekli 0,8215, ölçeksiz 0,6404).
4. Ayar: 50 dış katmanda 35 / 160 farklı yapılandırma seçildi (en sık seçilen 5/50; ızgara boyutuna bağlı, modeller arası karşılaştırılamaz); ayarın (iç içe CV) ayarsız varsayılana doğruluk kazancı -0,0059 (Holm p=1,000; kazanç gösterilemedi).
5. Model tüm eğitim kayıtlarını saklar (6292 değer; LR: 26); tahmin maliyetinin eğitim boyutuyla büyümesi yapısaldır, bu çalışmada ölçülmedi.

### K-Means

**Artılar**
1. Tabandan anlamlı olarak iyi: K-Means (K sabit) - taban doğruluk farkı +0,1648 (Holm p<0,001; anlamlı (Holm p<0,05)); etiketsiz bir yapıdan, yalnızca 10 merkez değeriyle.
2. Merkezler okunabilir ve model çok küçüktür (10 değer); fit 14,7 ms, tahmin 2,55 ms (milisaniye düzeyinde; hız avantaj olarak iddia edilmez).

**Eksiler**
1. Sınıflandırma olarak zayıf: doğruluk 0,7061 ± 0,0596, duyarlılık 0,6587 ± 0,0878, ROC AUC 0,7025 ± 0,0603; K-Means (K sabit) - K-NN doğruluk farkı -0,1095 (ham p=0,002, Holm p=0,008; anlamlı (Holm p<0,05)).
2. AUC 0,7025 ± 0,0603: skor yalnızca küme hastalık oranıdır, çözünürlük çok düşüktür (iki skor düzeyinde AUC dengeli doğruluğa eşittir).
3. K baştan gerekir (K=2 tüm veride etiketsiz iç ölçütle seçildi; eğitim bölümünde seçilen sürüm: doğruluk 0,7044 ± 0,0591).

### Lojistik regresyon

**Artılar**
1. Ortalamalar: doğruluk 0,8379 ± 0,0452, duyarlılık 0,7777 ± 0,0620, ROC AUC 0,9074 ± 0,0331; Lojistik regresyon - K-NN doğruluk farkı +0,0223 (ham p=0,269, Holm p=0,774; fark gösterilemedi).
2. Denetimli modeller (LR, K-NN, RF, SVM) arasında ortalaması en yüksek ölçütler: Duyarlılık, F1, Dengeli doğruluk (yalnızca ortalamadır; farkların büyük kısmı anlamlı değildir, bkz. testler).
3. Kompakt ve küresel yorumlanabilir: 26 değer; 25 katsayıdan 21 tanesi 50 eğitim bölümünün en az %90'ında aynı işaretlidir.
4. Ayar: 50 dış katmanda 15 / 36 farklı yapılandırma seçildi (en sık seçilen 8/50; ızgara boyutuna bağlı, modeller arası karşılaştırılamaz).

**Eksiler**
1. Doğrusal sınır varsayar (yapısal). Bu veride doğrusal olmayan modellerin ortalama doğruluğu LR'den: SVM +0,0004, RF -0,0086 (bu farklar ayrıca sınanmadı; bu varsayımın bu veride bir bedeli olduğu gösterilemedi).
2. Ayarın (iç içe CV) ayarsız varsayılana doğruluk kazancı +0,0003 (Holm p=1,000; kazanç gösterilemedi).
3. Duyarlılık 0,7777 ± 0,0620: hedef (0,80) tutmuyor.

### SVM

**Artılar**
1. Ortalamalar: doğruluk 0,8383 ± 0,0475, duyarlılık 0,7669 ± 0,0686, ROC AUC 0,9034 ± 0,0351; SVM - K-NN doğruluk farkı +0,0227 (ham p=0,258, Holm p=0,774; fark gösterilemedi).
2. Denetimli modeller (LR, K-NN, RF, SVM) arasında ortalaması en yüksek ölçütler: Doğruluk, Özgüllük, Kesinlik (yalnızca ortalamadır; farkların büyük kısmı anlamlı değildir, bkz. testler).

**Eksiler**
1. Çekirdekli model olduğundan yorumlanabilirliği düşüktür (niteliksel); olasılık üretmez, AUC `decision_function` skorundan hesaplandı.
2. Ayarın (iç içe CV) ayarsız varsayılana doğruluk kazancı +0,0040 (Holm p=1,000; kazanç gösterilemedi); 50 dış katmanda 23 / 60 farklı yapılandırma seçildi.
3. Duyarlılık 0,7669 ± 0,0686: hedef (0,80) tutmuyor.

### Random Forest

**Artılar**
1. Ortalamalar: doğruluk 0,8294 ± 0,0450, duyarlılık 0,7633 ± 0,0674, ROC AUC 0,9074 ± 0,0333; Random Forest - K-NN doğruluk farkı +0,0138 (ham p=0,389, Holm p=0,774; fark gösterilemedi).
2. Denetimli modeller (LR, K-NN, RF, SVM) arasında ortalaması en yüksek ölçütler: ROC AUC (yalnızca ortalamadır; farkların büyük kısmı anlamlı değildir, bkz. testler).
3. Permütasyon önemiyle özellik sıralaması verir (ilk üç: thal, cp, ca).

**Eksiler**
1. Fit süresi 292,0 ms (en uzun; tabanın 18 katı), tahmin 20,52 ms; 4322 düğüm saklar.
2. Ayarın (iç içe CV) ayarsız varsayılana doğruluk kazancı +0,0099 (Holm p=1,000; kazanç gösterilemedi); 50 dış katmanda 30 / 64 farklı yapılandırma seçildi.
3. Duyarlılık 0,7633 ± 0,0674: hedef (0,80) tutmuyor.

### Çoğunluk tabanı

**Artılar**
1. Referans: doğruluk 0,5413 ± 0,0053 (Hastalık yok sınıfı oranı), AUC 0,5000 ± 0,0000.

**Eksiler**
1. Duyarlılık 0,0000 ± 0,0000: hiç hasta bulmaz; doğruluk tek başına yanıltıcıdır.

## G paketine devir notu

- Aynı dış katmanlar: `ic_ice_<model>.csv` (lr, svm, rf, taban) ve K-NN / K-Means tabloları `tekrar, kat` sırasıyla birebir eşleşir; hata analizi aynı katmanlardan yapılabilir.
- Dış tahminler saklı değildir; `capraz_dogrula(en_iyi_model(ad), X, y, tahminleri_sakla=True)` ile üretilir (nihai yapılandırma, iyimser; tarafsız sayı olarak raporlanmamalı).
- Eşik analizi: LR ve RF olasılık, SVM karar fonksiyonu skoru (olasılık değil) üretir; K-NN olasılıkları 1/K'nın katları, K-Means en fazla iki farklı skor verir. Eşik iç döngüde seçilmelidir.
- Karşılaştırmada eşleştirilmiş test: `eslestirilmis_t_testi(a, b, 242,4, 60,6)`.

## H paketine devir notu (panel)

- `kaynak.modeller.en_iyi_model(ad)` (ad: taban, lr, svm, rf, knn, kmeans) fit edilmemiş Pipeline döndürür; panel kendi veride fit eder. SVM `predict_proba` vermez, karar skoru verir.
- Panelde başarı olarak `karsilastirma_tablo.csv` (iç içe CV) gösterilmeli; `SECILEN_PARAMETRELER` skorları iyimserdir.
- `lr_katsayilar_tablo.csv`, `ozellik_onemi_tablo.csv`, `knn_ornek_komsular.csv` yorumlanabilirlik bölümü için hazırdır.
- Panelde ve çıktılarda uyarı: eğitim amaçlıdır, doktor yerine geçmez.

> Eğitim amaçlıdır, doktor yerine geçmez.
