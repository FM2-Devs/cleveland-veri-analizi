# Kontrol deneyleri özeti

**Eğitim amaçlıdır, doktor yerine geçmez.**

Ana sonuçlar değiştirilmedi. Tüm deneylerde dış katmanlar ana deneyle aynı (5 kat x 10 tekrar, tohum 42; tohum deneyi hariç), iç seçim yalnızca eğitim bölümünde (5 katlı iç CV, dengeli doğruluk), tüm sayılar `sonuclar/kontrol/` altındaki CSV dosyalarından üretilmiştir. Ortalama eğitim büyüklüğü ≈ 242,4, test büyüklüğü ≈ 60,6 (Nadeau-Bengio düzeltmesi). "Fark gösterilemedi" ifadesi "eşdeğer" anlamına gelmez; yalnızca bu veriyle fark kanıtlanamadığını söyler.

## 1. Genişletilmiş ızgara

**Ne yapıldı:** Her ızgara eski ızgaranın üst kümesi (kodla doğrulandı). K-NN 160 -> 320 yapılandırma; LR 36 -> 56 yapılandırma; SVM 60 -> 140 yapılandırma. LR alpha 0,0003..1000, SVM C 0,01..300 ve gamma 0,0003..0,1, K-NN K 1..40. **Neden:** "Daha büyük/küçük değerleri denediniz mi" sorusuna cevap; ana ızgara kenarında seçim birikip birikmediğini görmek.

Ana ve genişletilmiş iç içe CV sonucu (ortalama ± std, 50 dış katman; p: Nadeau-Bengio, ham):

| model | metrik | ana | genişletilmiş | fark | p (NB) |
|---|---|---|---|---|---|
| K-NN | doğruluk | 0,8156 ± 0,0437 | 0,8212 ± 0,0429 | +0,0056 | 0,607 |
| K-NN | dengeli doğruluk | 0,8105 ± 0,0442 | 0,8162 ± 0,0436 | +0,0058 | 0,595 |
| LR | doğruluk | 0,8379 ± 0,0452 | 0,8379 ± 0,0450 | 0,0000 | 0,998 |
| LR | dengeli doğruluk | 0,8334 ± 0,0452 | 0,8333 ± 0,0449 | -0,0001 | 0,970 |
| SVM | doğruluk | 0,8383 ± 0,0475 | 0,8413 ± 0,0458 | +0,0030 | 0,692 |
| SVM | dengeli doğruluk | 0,8329 ± 0,0478 | 0,8358 ± 0,0461 | +0,0029 | 0,694 |

Diğer metriklerdeki farklar (genişletilmiş - ana): K-NN duyarlılık +0,0085; K-NN özgüllük +0,0030; K-NN kesinlik +0,0039; K-NN F1 +0,0069; K-NN AUC +0,0065; LR duyarlılık -0,0007; LR özgüllük +0,0006; LR kesinlik +0,0008; LR F1 -0,0001; LR AUC -0,0007; SVM duyarlılık +0,0015; SVM özgüllük +0,0043; SVM kesinlik +0,0056; SVM F1 +0,0031; SVM AUC +0,0018.

Seçilen değerler (50 dış katmandan kaçında): yeni eklenen değer seçilen katman sayısı, yeni ızgaranın kenarına (ayrıntı aşağıda) dayanılan katman sayısı ve karşılaştırma için ana ızgaranın kendi kenarına dayanılan katman sayısı:

| model | katman | yeni değer seçilen | yeni ızgara kenarında | ana ızgara kenarında (ana seçimler) |
|---|---|---|---|---|
| K-NN | 50 | 27 | 3 | 4 |
| LR | 50 | 4 | 1 | 13 |
| SVM | 50 | 19 | 10 | 25 |

En sık seçilen değerler (parantezde katman sayısı): K-NN K: en sık 5 (4), 7 (4), 23 (4), 27 (4), 31 (4); yeni kenar değerleri (1/40) toplam 3 katmanda; LR alpha: en sık 3 (16), 10 (13), 30 (9); yeni kenar değerleri (0,0003/1000) toplam 1 katmanda; SVM C: en sık 1 (11), 3 (10), 10 (8); yeni kenar değerleri (0,01/300) toplam 5 katmanda; SVM gamma: en sık 0,01 (14), 0,001 (10), 0,003 (7); yeni kenar değerleri (0,0003/0,1) toplam 5 katmanda. Tam dağılım: `izgara_genis_dagilim.csv`.

K-NN'e karşı karşılaştırma (doğruluk, Nadeau-Bengio, Holm: her ailede 3 karşılaştırma; fark = model - K-NN). Not: ana makaledeki Holm ailesi 6 karşılaştırmalıdır (taban ve K-Means dahil), bu yüzden p_holm değerleri birebir aynı olmak zorunda değildir; son sütun ana makale etiketidir.

| aile | model | fark | p_holm | sonuc | ana_makale_etiketi |
|---|---|---|---|---|---|
| 1 ana K-NN karşı ana LR, SVM, RF | LR | +0,0223 | 0,774 | fark gösterilemedi | fark gösterilemedi |
| 1 ana K-NN karşı ana LR, SVM, RF | SVM | +0,0227 | 0,774 | fark gösterilemedi | fark gösterilemedi |
| 1 ana K-NN karşı ana LR, SVM, RF | RF | +0,0138 | 0,774 | fark gösterilemedi | fark gösterilemedi |
| 2 ana K-NN karşı genişletilmiş LR, SVM ve ana RF | LR | +0,0223 | 0,556 | fark gösterilemedi | fark gösterilemedi |
| 2 ana K-NN karşı genişletilmiş LR, SVM ve ana RF | SVM | +0,0257 | 0,556 | fark gösterilemedi | fark gösterilemedi |
| 2 ana K-NN karşı genişletilmiş LR, SVM ve ana RF | RF | +0,0138 | 0,556 | fark gösterilemedi | fark gösterilemedi |
| 3 genişletilmiş K-NN karşı genişletilmiş LR, SVM ve ana RF | LR | +0,0168 | 0,876 | fark gösterilemedi | fark gösterilemedi |
| 3 genişletilmiş K-NN karşı genişletilmiş LR, SVM ve ana RF | SVM | +0,0201 | 0,876 | fark gösterilemedi | fark gösterilemedi |
| 3 genişletilmiş K-NN karşı genişletilmiş LR, SVM ve ana RF | RF | +0,0082 | 0,876 | fark gösterilemedi | fark gösterilemedi |

**Sonuç: ana sonuç değişmedi.** Hiçbir modelde genişletilmiş ızgara ile ana ızgara arasında fark gösterilemedi (doğruluk ve dengeli doğruluk için Nadeau-Bengio p<0,05 olan çift yok; bu iki metrik arasında en büyük mutlak fark: K-NN dengeli doğruluk +0,0058, diğer metriklerdeki farklar yukarıda); K-NN'e karşı LR, SVM ve RF için "fark gösterilemedi" etiketi tüm ailelerde korundu.

## 2. Tohum kontrolü

**Ne yapıldı:** Tohum 0, 1, 2 ve ana tohum 42 için hem dış katmanlar hem iç CV o tohumla yeniden kuruldu (K-NN ana ızgara 160, LR, SVM, RF ana ızgaralar; K-Means K=2 sabit, içindeki KMeans `random_state` 42 kaldı, yalnızca katmanlar değişti). Tohum 42 satırı ana sonuçlarla 4 hane içinde birebir aynı çıktı (assert). **Neden:** "Tohum 42 neden, başka tohumda değişir mi" sorusu.

Doğruluk (ortalama ± std, 50 dış katman):

| model | tohum 0 | tohum 1 | tohum 2 | tohum 42 | aralık (en büyük - en küçük) |
|---|---|---|---|---|---|
| K-NN | 0,8152 ± 0,0472 | 0,8146 ± 0,0508 | 0,8123 ± 0,0501 | 0,8156 ± 0,0437 | 0,0033 |
| LR | 0,8400 ± 0,0398 | 0,8387 ± 0,0401 | 0,8376 ± 0,0438 | 0,8379 ± 0,0452 | 0,0024 |
| SVM | 0,8351 ± 0,0459 | 0,8364 ± 0,0405 | 0,8333 ± 0,0443 | 0,8383 ± 0,0475 | 0,0050 |
| RF | 0,8324 ± 0,0422 | 0,8337 ± 0,0427 | 0,8330 ± 0,0448 | 0,8294 ± 0,0450 | 0,0043 |
| K-Means (K=2) | 0,7070 ± 0,0471 | 0,7080 ± 0,0577 | 0,7083 ± 0,0561 | 0,7061 ± 0,0596 | 0,0022 |

Duyarlılık (ortalama ± std, 50 dış katman):

| model | tohum 0 | tohum 1 | tohum 2 | tohum 42 | aralık (en büyük - en küçük) |
|---|---|---|---|---|---|
| K-NN | 0,7463 ± 0,0708 | 0,7390 ± 0,0800 | 0,7467 ± 0,0664 | 0,7476 ± 0,0676 | 0,0087 |
| LR | 0,7765 ± 0,0680 | 0,7755 ± 0,0660 | 0,7740 ± 0,0672 | 0,7777 ± 0,0620 | 0,0037 |
| SVM | 0,7657 ± 0,0764 | 0,7698 ± 0,0638 | 0,7596 ± 0,0657 | 0,7669 ± 0,0686 | 0,0102 |
| RF | 0,7627 ± 0,0699 | 0,7641 ± 0,0643 | 0,7653 ± 0,0643 | 0,7633 ± 0,0674 | 0,0026 |
| K-Means (K=2) | 0,6584 ± 0,0759 | 0,6619 ± 0,0891 | 0,6622 ± 0,0876 | 0,6587 ± 0,0878 | 0,0038 |

Dengeli doğruluk (ortalama ± std, 50 dış katman):

| model | tohum 0 | tohum 1 | tohum 2 | tohum 42 | aralık (en büyük - en küçük) |
|---|---|---|---|---|---|
| K-NN | 0,8101 ± 0,0468 | 0,8089 ± 0,0515 | 0,8072 ± 0,0501 | 0,8105 ± 0,0442 | 0,0033 |
| LR | 0,8353 ± 0,0406 | 0,8339 ± 0,0410 | 0,8327 ± 0,0444 | 0,8334 ± 0,0452 | 0,0025 |
| SVM | 0,8299 ± 0,0469 | 0,8314 ± 0,0410 | 0,8277 ± 0,0445 | 0,8329 ± 0,0478 | 0,0052 |
| RF | 0,8271 ± 0,0425 | 0,8285 ± 0,0431 | 0,8278 ± 0,0454 | 0,8243 ± 0,0453 | 0,0041 |
| K-Means (K=2) | 0,7033 ± 0,0479 | 0,7045 ± 0,0587 | 0,7049 ± 0,0567 | 0,7025 ± 0,0603 | 0,0024 |

ROC AUC (ortalama ± std, 50 dış katman):

| model | tohum 0 | tohum 1 | tohum 2 | tohum 42 | aralık (en büyük - en küçük) |
|---|---|---|---|---|---|
| K-NN | 0,8899 ± 0,0403 | 0,8908 ± 0,0546 | 0,8907 ± 0,0444 | 0,8901 ± 0,0373 | 0,0009 |
| LR | 0,9078 ± 0,0341 | 0,9066 ± 0,0352 | 0,9082 ± 0,0354 | 0,9074 ± 0,0331 | 0,0015 |
| SVM | 0,9061 ± 0,0351 | 0,9043 ± 0,0370 | 0,9025 ± 0,0359 | 0,9034 ± 0,0351 | 0,0036 |
| RF | 0,9049 ± 0,0342 | 0,9095 ± 0,0337 | 0,9034 ± 0,0339 | 0,9074 ± 0,0333 | 0,0061 |
| K-Means (K=2) | 0,7033 ± 0,0479 | 0,7045 ± 0,0587 | 0,7049 ± 0,0567 | 0,7025 ± 0,0603 | 0,0024 |

Her tohumda doğruluğa göre sıralama (1 = en yüksek ortalama):

| model | tohum 0 | tohum 1 | tohum 2 | tohum 42 |
|---|---|---|---|---|
| K-NN | 4 | 4 | 4 | 4 |
| LR | 1 | 1 | 1 | 2 |
| SVM | 2 | 2 | 2 | 1 |
| RF | 3 | 3 | 3 | 3 |
| K-Means (K=2) | 5 | 5 | 5 | 5 |

K-NN'e karşı doğrulukta Nadeau-Bengio + Holm etiketi (her tohumda 4 karşılaştırma: LR, SVM, RF, K-Means):

| K-NN'e karşı | tohum 0 | tohum 1 | tohum 2 | tohum 42 |
|---|---|---|---|---|
| LR | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi |
| SVM | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi |
| RF | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi | fark gösterilemedi |
| K-Means (K=2) | anlamlı (Holm p<0,05) | anlamlı (Holm p<0,05) | anlamlı (Holm p<0,05) | anlamlı (Holm p<0,05) |

Not: K-Means (K=2) skoru yalnızca iki değer aldığı için AUC dengeli doğruluğa eşittir.

En büyük tohumlar arası doğruluk aralığı: SVM 0,0050; en küçük: K-Means (K=2) 0,0022. Doğruluk sıralaması tohum 0, 1, 2 için aynı; tohum 42'de yalnızca LR ve SVM yer değiştirdi (ortalama doğruluk farkı 0,0004).

**Sonuç: ana sonuç değişmedi.** K-NN'e karşı Nadeau-Bengio + Holm etiketi (doğruluk ve dengeli doğruluk) dört tohumun hiçbirinde hiçbir model için değişmedi; tohum 42 seçimi sonucu belirlemiyor.

## 3. Sabitler

### 3.1 RF ağaç sayısı

**Ne yapıldı:** `n_estimators` 100, 300, 500 için RF iç içe CV (ana ızgara 64, ana katmanlar). 300 satırı ana `ic_ice_rf.csv` ile birebir aynı (assert). **Neden:** "300 ağaç neden" sorusu.

| ağaç | doğruluk | dengeli doğruluk | AUC | doğruluk farkı (300'e göre) | p | süre (sn) |
|---|---|---|---|---|---|---|
| 100 | 0,8280 ± 0,0437 | 0,8228 ± 0,0442 | 0,9062 ± 0,0345 | -0,0013 | 0,898 | 235 |
| 300 | 0,8294 ± 0,0450 | 0,8243 ± 0,0453 | 0,9074 ± 0,0333 | 0,0000 | - | 600 |
| 500 | 0,8317 ± 0,0437 | 0,8264 ± 0,0447 | 0,9067 ± 0,0364 | +0,0023 | 0,798 | 965 |

**Sonuç: ana sonuç değişmedi.** 100 ve 500 ağaç, 300 ağaçtan doğrulukta ve dengeli doğrulukta farklı olduğu gösterilemedi (en büyük mutlak doğruluk farkı 0,0023; en küçük p 0,798).

### 3.2 K-Means `n_init`

**Ne yapıldı:** K=2 ve seçilen 5 sürekli özellikle `n_init` 1, 10, 20, 50: (i) tüm veride inertia ve silhouette; (ii) `n_init` sabit iken 20 farklı `random_state` (0..19) ile inertia dağılımı ve çözümler arası ikili ARI (190 çift); (iii) `kume_tahmin_siniflandirici` ile 5x10 CV doğruluğu. `n_init=20` satırı ana K-Means ile birebir aynı (assert). **Neden:** "n_init=20 neden" sorusu.

| n_init | inertia (tüm veri) | silhouette | inertia en küçük / medyan / en büyük (20 tohum) | farklı inertia sayısı | ARI en küçük / medyan | CV doğruluk | fark (20'ye göre) | p |
|---|---|---|---|---|---|---|---|---|
| 1 | 1142,3023 | 0,2404 | 1142,0470 / 1142,3626 / 1143,1400 | 10 | 0,7641 / 0,8843 | 0,7041 ± 0,0570 | -0,0020 | 0,822 |
| 10 | 1142,0675 | 0,2374 | 1142,0470 / 1142,2003 / 1142,2248 | 5 | 0,8595 / 0,9477 | 0,7058 ± 0,0592 | -0,0003 | 0,877 |
| 20 | 1142,0675 | 0,2374 | 1142,0470 / 1142,0572 / 1142,2020 | 4 | 0,8719 / 0,9737 | 0,7061 ± 0,0596 | 0,0000 | - |
| 50 | 1142,0675 | 0,2374 | 1142,0470 / 1142,0470 / 1142,1987 | 3 | 0,8968 / 1,0000 | 0,7061 ± 0,0596 | 0,0000 | 1,000 |

**Sonuç: ana sonuç değişmedi.** `n_init=1` ile 20 tohumda 10 farklı inertia değeri çıktı (en küçük ARI 0,7641); `n_init=20` ile 4 farklı değer (en küçük ARI 0,8719). CV doğruluğunda `n_init` değerleri arasındaki en büyük mutlak fark 0,0020, 20'ye karşı en küçük p 0,822.

### 3.3 K-NN çift K beraberliği

**Ne yapıldı:** Ana nihai yapılandırma (K=17, uniform, manhattan, one-hot) ve K = 2, 4, 6, 8, 10, 16, 20 (uniform, manhattan, one-hot) için 5x10 dış katmanlarda test tahminlerinde P(hastalık var) = 0,5 olan (oy eşitliği) satırların oranı ve bu satırlarda verilen sınıf. **Neden:** Çift K'de eşitlik nasıl çözülüyor sorusu.

| yapılandırma | K | test tahmini | eşitlik sayısı | eşitlik oranı | verilen sınıf 0 / 1 | eşitlik satırlarında gerçek sınıf 1 |
|---|---|---|---|---|---|---|
| ana nihai | 17 | 3030 | 0 | 0,0000 | 0 / 0 | 0 |
| K=2 | 2 | 3030 | 785 | 0,2591 | 785 / 0 | 415 |
| K=4 | 4 | 3030 | 376 | 0,1241 | 376 / 0 | 197 |
| K=6 | 6 | 3030 | 289 | 0,0954 | 289 / 0 | 163 |
| K=8 | 8 | 3030 | 231 | 0,0762 | 231 / 0 | 118 |
| K=10 | 10 | 3030 | 180 | 0,0594 | 180 / 0 | 84 |
| K=16 | 16 | 3030 | 96 | 0,0317 | 96 / 0 | 51 |
| K=20 | 20 | 3030 | 97 | 0,0320 | 97 / 0 | 54 |

Oy eşitliğinde scikit-learn her seferinde sınıf 0'ı (Hastalık yok, en küçük etiket) verdi; yani eşitlik 'hasta yok' yönünde çözülüyor (gözlenen davranış, tüm eşitlik satırlarında). Cleveland'dan bir örnek (K=2, veri satırı 6): iki komşunun etiketleri 1 ve 0, P(hastalık var) = 0,5, verilen tahmin 0.

**Sonuç:** ana nihai yapılandırmada (K=17, tek) eşitlik 0 satırda (oran 0,0000); çift K'lerde oran 0,0317 ile 0,2591 arasında. Ana sonuç tek K kullandığı için eşitlikten etkilenmez. Çift K'de eşitlikler tek yönde çözüldüğü için sistematik bir yanlılık oluşabilir.

## 4. Süreler ve notlar

Toplam defter süresi: 84,4 dakika (`sure.csv`). Paralellik: `N_IS=14`. Defter çalıştırılırken çıkan uyarılar çıktı hücrelerinde aynen görünür; filtrelenmedi.

