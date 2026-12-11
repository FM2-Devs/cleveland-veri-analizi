# Artı / eksi sentezi: K-NN ve K-Means (Cleveland, Hastalık var = 1)

> Eğitim amaçlıdır, doktor yerine geçmez.

Bu not yeni deney içermez. Önceki çalışmaların sonuçlarını (K-NN, K-Means, model karşılaştırması, eşik ve hata analizi) tek yerde toplar. Her sayının kaynağı parantez içindedir. Kaynaklar `sonuclar/knn`, `sonuclar/kmeans`, `sonuclar/karsilastirma`, `sonuclar/hata_analizi` klasörlerindedir. Sayılar kaynaktaki hassasiyetle verilir, ondalık ayırıcı virgüldür. Değerler 5x10 iç içe çapraz doğrulamanın (50 dış katman, tohum 42) ortalama ± standart sapmasıdır. Veri: Cleveland, 303 hasta, 13 özellik. Hedef: Hastalık yok (0) ya da Hastalık var (1).

## Özet

Ne soruyoruz: Sonuç tek bakışta ne söylüyor?

1. K-NN doğrulukta en iyi model değildir. Sıra: SVM 0,8383 ± 0,0475, lojistik regresyon 0,8379 ± 0,0452, Random Forest 0,8294 ± 0,0450, K-NN 0,8156 ± 0,0437 (`karsilastirma/ozet.md`). K-NN karşısındaki hiçbir fark Holm sonrası anlamlı değildir, doğrulukta en küçük Holm p değeri 0,774'tür. Dört ölçüt (doğruluk, dengeli doğruluk, duyarlılık, ROC AUC) birlikte alındığında en küçük Holm p değeri 0,748'dir (ölçüt başına 0,774 / 0,749 / 0,801 / 0,748). Yani fark gösterilemedi.
2. K-NN çoğunluk tabanından anlamlı olarak iyidir: doğruluk farkı +0,2743, Holm p <0,001 (`karsilastirma/ozet.md`).
3. Hiçbir model 0,80 duyarlılık hedefini tutturmadı. K-NN 0,7476 ± 0,0676, lojistik regresyon 0,7777 ± 0,0620, SVM 0,7669 ± 0,0686, Random Forest 0,7633 ± 0,0674. Eşik eğitim bölümünde seçilince de hedef tutmadı, en yakın Random Forest 0,7956 ± 0,0852 (`hata_analizi/ozet.md`). Bu K-NN'e özgü bir eksi değildir.
4. K-Means sınıflandırıcı değil keşifsel bir araçtır. Küme-etiket tahmininde doğruluk 0,7061 ± 0,0596'dır. Taban 0,5413'ten anlamlı olarak iyi, K-NN'den anlamlı olarak düşüktür (Holm p 0,008). K=2 kümenin hastalık oranları 0,6894 ve 0,2807'dir, etiketle örtüşme ARI 0,1674'tür (`kmeans/ozet.md`). Bu bir bulgudur, eksiklik değildir.
5. Özellik sadeleştirmeden kazanç gösterilemedi. K-NN'de en iyi doğruluk farkı +0,0119 (Holm p 1,000), K-Means'te PCA farkı -0,0043 (Holm p 1,000). Cleveland 13 özellikle düşük boyutludur (`knn/ozet.md`, `kmeans/ozet.md`).
6. Dört model aynı hastalarda yanılır. Dördünde de çoğunlukla yanlış sınıflanan 39 hasta vardır. Çiftlerin Jaccard benzerliği 0,71-0,80 aralığındadır (`hata_analizi/ozet.md`).
7. Denetimli rakiplere göre ölçülmüş bir K-NN avantajı gösterilemedi. Savunulabilir avantajı niteliksel olup sayıyla kanıtlanmamıştır: tahmin, gerçek benzer hastalarla gösterilebilir. K-NN 6292 değer saklar, lojistik regresyon 26 (`karsilastirma/ozet.md`).
8. Sonuçlar tek veri setinde (n=303) ve testin gücü düşükken elde edildi. Fark gösterilememesi eşdeğerlik anlamına gelmez.

## Hocanın üç sorusuna cevap

Ne soruyoruz: Neden K-NN ve K-Means seçildi, diğer algoritmalara göre avantajlı mı, özellik sadeleştirme kazanç getiriyor mu?

### 1. Neden K-NN ve K-Means?

K-NN seçildi çünkü parametrik bir varsayım yapmaz ve tahmini gerçek komşu hastalarla gösterebilir. Bu ikisi niteliksel gerekçedir, sayıyla kanıtlanmamıştır. Ölçülen kısım şudur: K-NN tabandan anlamlı olarak iyi ve rekabetçidir (doğruluk 0,8156 ± 0,0437, ROC AUC 0,8901 ± 0,0373, `karsilastirma/ozet.md`).

K-Means seçildi çünkü etiketsiz bir yöntemdir ve hastaların kendiliğinden gruplanıp gruplanmadığını sorar. Merkezler 10 değerle özgün birimlerde okunabilir (`karsilastirma/ozet.md`). K-Means'i tahmin için kullanmak ikincil bir deneydir. Küme yapısının hastalık etiketiyle yalnızca kısmen örtüşmesi (ARI 0,1674, permütasyon p 0,0005) bir bulgudur (`kmeans/ozet.md`).

### 2. Diğer algoritmalara göre avantajlı mı?

**Ölçülen sonuç: denetimli rakiplere göre ölçülmüş bir avantaj gösterilemedi.** K-NN doğrulukta dördüncü sıradadır (0,8156, en yüksek SVM 0,8383). Üç denetimli rakip ve dört ölçüt (doğruluk, dengeli doğruluk, duyarlılık, ROC AUC) için 12 karşılaştırmada Holm sonrası anlamlı fark yoktur. Rakip lehine de K-NN lehine de sıfır anlamlı fark vardır (`karsilastirma/ozet.md`). Duyarlılıkta K-NN 0,7476 ile dört denetimli modelin en düşüğüdür, fark gösterilemedi (Holm p 0,801-1,000). ROC AUC'de K-NN 0,8901, diğerleri 0,9034-0,9074'tür, fark gösterilemedi (Holm p 0,748).

Küçük örneklemde de K-NN'in avantajı gösterilemedi. Eğitim bölümünün %30'unda (ortalama 72 satır) doğruluk: lojistik regresyon 0,8268, SVM 0,8172, Random Forest 0,8159, K-NN 0,8139. Hiçbir fark Holm sonrası anlamlı değildir (`karsilastirma/ozet.md`).

Hız avantajı gösterilemedi. İlk dış katmanda K-NN fit süresi 16,3 ms, tahmin süresi 7,00 ms, çoğunluk tabanı 16,2 ms ve 6,17 ms'dir. Süre farkı büyük ölçüde ön işlemedir (`karsilastirma/ozet.md`). K-Means'in fit süresi iki ayrı ölçümde de K-NN'den uzundur, ama fark ölçümler arasında çok değişir (K-Means 20,2 ms ve K-NN 16,3 ms, `karsilastirma/ozet.md`. Ayrı ölçümde K-Means 38,5 ms ve K-NN 13,6 ms, `kmeans/ozet.md`). K-Means tahmini iki ölçümde de daha kısadır (2,57 ms ve 2,09 ms). Hepsi milisaniye düzeyindedir, hız avantaj olarak iddia edilmez.

**Niteliksel avantajlar (sayıyla kanıtlanmadı):** K-NN tahmini gerçek benzer hastalarla gösterilebilir. Örnek hastada K=17 komşunun 17'si Hastalık var (`karsilastirma/ozet.md`). Hata durumunda komşu tablosu nedeni gösterir. Bu ölçülen bir betimlemedir: yanlış sınıflanan gözlemlerde karşı sınıftan komşu payı ortalama 0,72, doğru sınıflananlarda 0,14 (`hata_analizi/ozet.md`). Bilginin varlığı ölçüldü, anlaşılırlığı ölçülmedi. Ancak bu bilgi tahmin anında hatayı önlemeye yetmez, aşağıya bakın. K-Means için niteliksel avantaj, merkezlerin okunabilirliğidir. Ölçülen tek kısım model boyutudur ve K-NN lehine çıkmadı (6292 değer, lojistik regresyon 26). Bu bir yorumlanabilirlik ölçüsü değildir.

### 3. Özellik sadeleştirme ve boyut laneti

Ne yaptık: K-NN için 25 sütunlu tam sürüm, SelectKBest (f_classif k=5, 8, 10, 15, 20 ve mutual_info k=8, 15) ve PCA (n=3, 5, 8, 10, 15, 20, 25) ile karşılaştırıldı. Hepsi çapraz doğrulamanın içinde, yalnızca eğitim bölümünde öğrenilerek yapıldı. K-Means için 5 sürekli özellik, PCA (n=2, 3) ve 25 sütunlu sürüm karşılaştırıldı (`knn/ozet.md`, `kmeans/ozet.md`).

Sonuç: **kazanç gösterilemedi.** K-NN'de en iyi fark +0,0119 (SelectKBest f_classif k=20, Holm p 1,000). K-Means'te PCA farkı -0,0043 ve -0,0016 (Holm p 1,000). Olası sebep: Cleveland yalnızca 13 özelliktir (25 sütun), yani düşük boyutludur ve boyut laneti belirgin değildir. Bu açıklama sonuçlarla tutarlıdır ama ayrıca sınanmadı. Anlamlı olmayan farklar sadeleştirmenin işe yaradığı anlamına gelmez, "kazanç gösterilemedi" demektir (K-NN'de 14 karşılaştırma, test gücü sınırlı).

İki ayrıntı: K-NN'de PCA n=3 doğruluğu 0,7602'ye düştü (fark -0,0613, ham p 0,007, Holm p 0,100). Çok az bileşen bilgi kaybettirebilir. K-Means'te tersi görüldü: kategorik sütunlar eklenince (25 sütun) etiketle örtüşme arttı (ARI 0,3014, doğruluk farkı +0,0735, Holm p 0,039). Bu sürüm ikili sütunlarda öklid mesafesi kullandığı için ilkesel olarak uygun değildir ve ana yapılandırma olarak seçilmedi. Yani bu veride özellik azaltmak değil, kategorik özellikleri tutmak daha fazla etiket bilgisi taşıdı.

Sadeleştirme kontrolü özeti (`sonuclar/sentez/sadelestirme_ozet_tablo.csv`, kaynak `knn/sadelestirme_tablo.csv` ve `kmeans/sadelestirme_tablo.csv`). K-NN satırları ayarsız tabana (k=5, one-hot) göredir, tabloda seçili satırlar vardır, tamamı csv'dedir.

| Model | Yapılandırma | Doğruluk | Fark (referansa göre) | Holm p |
|---|---|---|---|---|
| K-NN (k=5, one-hot, ayarsız) | tam (25 sütun) | 0,8215 ± 0,0353 | referans | - |
| K-NN (k=5, one-hot, ayarsız) | SelectKBest f_classif k=5 | 0,7977 ± 0,0563 | -0,0237 | 1,000 |
| K-NN (k=5, one-hot, ayarsız) | SelectKBest f_classif k=8 | 0,8119 ± 0,0444 | -0,0096 | 1,000 |
| K-NN (k=5, one-hot, ayarsız) | SelectKBest f_classif k=20 | 0,8334 ± 0,0392 | +0,0119 | 1,000 |
| K-NN (k=5, one-hot, ayarsız) | PCA n=3 | 0,7602 ± 0,0421 | -0,0613 | 0,100 |
| K-NN (k=5, one-hot, ayarsız) | PCA n=5 | 0,8056 ± 0,0337 | -0,0158 | 1,000 |
| K-NN (k=5, one-hot, ayarsız) | PCA n=10 | 0,8198 ± 0,0372 | -0,0017 | 1,000 |
| K-Means (K=2) | 5 sürekli (ana) | 0,7061 ± 0,0596 | referans | - |
| K-Means (K=2) | tüm 25 sütun (one-hot) | 0,7796 ± 0,0448 | +0,0735 | 0,039 |
| K-Means (K=2) | PCA n=2 (5 sürekli) | 0,7018 ± 0,0599 | -0,0043 | 1,000 |
| K-Means (K=2) | PCA n=3 (5 sürekli) | 0,7045 ± 0,0591 | -0,0016 | 1,000 |

## K-NN artı/eksi tablosu

Ne soruyoruz: K-NN'in hangi artıları ve eksileri veriyle desteklenir?

| İddia | Ölçülen / niteliksel | Kanıt (kaynak) | Sınır / not |
|---|---|---|---|
| Çoğunluk tabanından anlamlı olarak iyi | Ölçülen | Doğruluk 0,8156 ± 0,0437, taban 0,5413, fark +0,2743, Holm p <0,001 (`karsilastirma/ozet.md`) | Bu düşük bir çıtadır |
| Denetimli rakiplerle rekabetçi | Ölçülen | Rakiplere göre doğruluk farkları +0,0138 ile +0,0227, Holm p 0,774 (`karsilastirma/ozet.md`) | Fark gösterilemedi, eşdeğerlik denmez. Gözlenen farklar en küçük görülebilir farkın (0,0319-0,0402) altındadır |
| Tahmin gerçek komşularla açıklanır | Niteliksel | Örnek hastada K=17 komşunun 17'si Hastalık var (`karsilastirma/ozet.md`) | Sayıyla kanıtlanmadı. Örnek sayısı az |
| Hata nedenini komşular gösterir | Ölçülen (betimleyici) | Yanlışlarda karşı sınıf payı ortalama 0,72, doğrularda 0,14 (`hata_analizi/ozet.md`) | Karşı sınıf payı gerçek etikete bağlıdır, tahmin anında uyarı olarak kullanılamaz |
| Küçük veride avantajlı | Gösterilemedi | %30 eğitimde K-NN 0,8139, en yüksek lojistik regresyon 0,8268, fark anlamlı değil (`karsilastirma/ozet.md`) | Ne avantaj ne dezavantaj gösterilebildi |
| Sadeleştirmeden kazanç gösterilemedi | Ölçülen | En iyi fark +0,0119, Holm p 1,000 (`knn/ozet.md`) | Kazanç gösterilemedi, düşük boyutlu veri |
| K'ya göre düz doğruluk eğrisi | Ölçülen | K=5-40 arasında doğruluk 0,8185-0,8298 (`knn/ozet.md`) | K=1'de doğruluk 0,7475 |
| Eğitim aşaması yok | Ölçülen, avantaj sayılmaz | Ön işleme dışı fit süresi farkı +0,2 ms (`karsilastirma/ozet.md`) | Süreyle ayırt edilemez |
| Doğrulukta en iyi değil | Ölçülen (eksi) | Dördüncü sıra, SVM farkı +0,0227, Holm p 0,774 (`karsilastirma/ozet.md`) | Fark gösterilemedi |
| Duyarlılık hedefi tutmuyor | Ölçülen (tüm modeller için eksi) | K-NN 0,7476 ± 0,0676, 50 katmanın 8'inde hedef sağlandı. LR 17/50, RF 17/50, SVM 15/50 (`karsilastirma/ozet.md`) | Hiçbir model tutturmadı |
| Ölçeklemeye çok duyarlı | Ölçülen | Ölçeksiz doğruluk 0,6404, ölçekli 0,8215 (`knn/ozet.md`) | Ön işleme hattı bunu yönetir |
| Hiperparametre seçimi kararsız | Ölçülen | 50 dış katmanda 35 farklı yapılandırma. Ayarın kazancı -0,0059, Holm p 1,000 (`karsilastirma/ozet.md`) | Izgara boyutuna bağlı, modeller arası karşılaştırılamaz |
| Model tüm eğitim kayıtlarını saklar | Ölçülen (boyut) | 6292 değer, lojistik regresyon 26 (`karsilastirma/ozet.md`) | Tahmin maliyetinin veriyle büyümesi yapısaldır, bu çalışmada ölçülmedi |
| Kalibrasyon sapması en küçük | Ölçüldü, fark test edilmedi | En az 100 gözlemli aralıklarda en büyük sapma: K-NN 0,066, lojistik regresyon 0,131, Random Forest 0,189 (`hata_analizi/ozet.md`) | Sapmalar arasındaki fark sınanmadı. Sapma 0,05'i aştığı için olasılık yaklaşık skordur |
| Güven hatayı kısmen ayırt eder | Ölçülen | Güven ile hata ayrımı AUC 0,750. Yanlışların 183'ü (559 içinde) güven >= 0,8 iken oluşur (`hata_analizi/ozet.md`) | Yüksek güvenli hatalar vardır |
| Eşik ayarı duyarlılığı hedefe getirmedi | Ölçülen | K1 eşiğiyle duyarlılık 0,7792 ± 0,0836 (`hata_analizi/ozet.md`) | Diğer modeller de tutturamadı, Holm sonrası anlamlı fark yok |

## K-Means artı/eksi tablosu

Ne soruyoruz: K-Means neye yarar, neye yaramaz? K-Means etiketsiz bir keşif aracıdır. Hastalığı sınıflandırmak için eğitilmedi. Etiketle yalnızca kısmen örtüşmesi bu çalışmada bir bulgudur.

| İddia | Ölçülen / niteliksel | Kanıt (kaynak) | Sınır / not |
|---|---|---|---|
| Etiketsiz olarak tesadüften anlamlı yapı bulur | Ölçülen | ARI 0,1674, permütasyon tabanı -0,0001, p 0,0005 (`kmeans/ozet.md`) | ARI 1'den çok uzak |
| Tahminde tabandan anlamlı olarak iyi | Ölçülen | Doğruluk 0,7061 ± 0,0596, taban 0,5413, fark +0,1648, Holm p <0,001 (`karsilastirma/ozet.md`) | Yalnızca 2 küme, en fazla iki farklı skor |
| Sınıflandırmada K-NN'den anlamlı olarak düşük | Ölçülen (bulgu) | Doğruluk farkı -0,1095, Holm p 0,008. ROC AUC 0,7025, fark -0,1876, Holm p <0,001 (`karsilastirma/ozet.md`) | Duyarlılıkta fark gösterilemedi (-0,0889, Holm p 0,334) |
| Merkezler okunabilir | Niteliksel | 10 değer, 5 sürekli özellik özgün birimlerde (`karsilastirma/ozet.md`) | Okunabilirlik sayıyla ölçülmedi |
| Küme yapısı belirgin değil | Ölçülen | Silhouette 0,2374 (0,25 altı), noktaların 0,059'u yanlış kümeye yakın (`kmeans/ozet.md`) | K=2 en iyi iç ölçüt, ama ölçütler uyuşmuyor |
| K baştan gerekir | Ölçülen | Silhouette ve Calinski-Harabasz K=2, Davies-Bouldin K=10, dirsek K=3 (`kmeans/ozet.md`) | K eğitim bölümünde seçilince doğruluk 0,7044 ± 0,0591 |
| K=2 kararlı, K>=3 kararsız | Ölçülen | Bootstrap ARI K=2 0,8432 ± 0,0793, K=3 0,6519, K=4 0,6039 (`kmeans/ozet.md`) | K=2 için bile en düşük örnek 0,4829 |
| Girdi seçimine duyarlı | Ölçülen | 25 sütunla ARI 0,3014, doğruluk 0,7796, silhouette 0,1753 (`kmeans/ozet.md`, `kmeans/sadelestirme_tablo.csv`) | Öklid mesafesi ikili sütunlar için uygun değil. K-Modes denenmedi |
| Hız | Ölçülen, avantaj sayılmaz | Tahmin 2,57 ms ve 2,09 ms (iki ölçüm), fit iki ölçümde de K-NN'den uzun ama fark çok değişken (`karsilastirma/ozet.md`, `kmeans/ozet.md`) | Milisaniye düzeyi, önemsiz |
| Aykırı değere duyarlı | Bu veride gözlenmedi | En uç 10 satır çıkarılınca ARI 0,946 (`kmeans/ozet.md`) | Genel bilgidir, burada doğrulanmadı |
| Duyarlılık hedefi | Ölçülen | 0,6587 ± 0,0878, 50 katmanın 1'inde hedef sağlandı (`karsilastirma/ozet.md`) | K-Means için doğruluk hedefi yoktur, hiçbir model duyarlılık hedefini tutturmadı |

## Karşılaştırma özeti

Ne soruyoruz: Altı yöntem aynı katmanlarda nasıl sıralanıyor ve farklar anlamlı mı? Tablo `sonuclar/sentez/ozet_tablo.csv` dosyasından üretilmiştir (`kaynak/sentez_tablo.py`), kaynağı `karsilastirma/karsilastirma_tablo.csv` ve `karsilastirma/eslestirilmis_test_tablo.csv`'dir.

| Model | Doğruluk | Duyarlılık | ROC AUC |
|---|---|---|---|
| Çoğunluk tabanı | 0,5413 ± 0,0053 | 0,0000 ± 0,0000 | 0,5000 ± 0,0000 |
| Lojistik regresyon | 0,8379 ± 0,0452 | 0,7777 ± 0,0620 | 0,9074 ± 0,0331 |
| K-NN | 0,8156 ± 0,0437 | 0,7476 ± 0,0676 | 0,8901 ± 0,0373 |
| K-Means (K sabit) | 0,7061 ± 0,0596 | 0,6587 ± 0,0878 | 0,7025 ± 0,0603 |
| K-Means (K eğitimde) | 0,7044 ± 0,0591 | 0,6543 ± 0,0904 | 0,7032 ± 0,0612 |
| Random Forest | 0,8294 ± 0,0450 | 0,7633 ± 0,0674 | 0,9074 ± 0,0333 |
| SVM | 0,8383 ± 0,0475 | 0,7669 ± 0,0686 | 0,9034 ± 0,0351 |

K-NN karşısındaki fark = model - K-NN. Test Nadeau-Bengio düzeltmeli eşleştirilmiş testtir, Holm düzeltmesi metrik başına 6 karşılaştırma içindir.

| Model | Doğruluk farkı (Holm p, sonuç) | Duyarlılık farkı (Holm p, sonuç) | ROC AUC farkı (Holm p, sonuç) |
|---|---|---|---|
| Çoğunluk tabanı | -0,2743 (Holm p <0,001), anlamlı | -0,7476 (Holm p <0,001), anlamlı | -0,3901 (Holm p <0,001), anlamlı |
| Lojistik regresyon | +0,0223 (Holm p 0,774), fark gösterilemedi | +0,0301 (Holm p 0,801), fark gösterilemedi | +0,0172 (Holm p 0,748), fark gösterilemedi |
| K-NN | referans | referans | referans |
| K-Means (K sabit) | -0,1095 (Holm p 0,008), anlamlı | -0,0889 (Holm p 0,334), fark gösterilemedi | -0,1876 (Holm p <0,001), anlamlı |
| K-Means (K eğitimde) | -0,1111 (Holm p 0,006), anlamlı | -0,0934 (Holm p 0,305), fark gösterilemedi | -0,1869 (Holm p <0,001), anlamlı |
| Random Forest | +0,0138 (Holm p 0,774), fark gösterilemedi | +0,0156 (Holm p 1,000), fark gösterilemedi | +0,0173 (Holm p 0,748), fark gösterilemedi |
| SVM | +0,0227 (Holm p 0,774), fark gösterilemedi | +0,0193 (Holm p 1,000), fark gösterilemedi | +0,0133 (Holm p 0,748), fark gösterilemedi |

Okuma kuralı: "fark gösterilemedi" tek başına eşdeğerlik kanıtı değildir. K-NN karşısında en küçük görülebilir fark denetimli rakiplerde doğrulukta 0,0319-0,0402, ROC AUC'de 0,0291-0,0319 arasındadır, gözlenen farklar bunun altındadır (`karsilastirma/eslestirilmis_test_tablo.csv`). K-Means (K sabit) için K tüm veride etiketsiz seçilmiştir ve hafif iyimserdir. K-Means (K eğitimde) sızıntısız sürümdür.

Nihai yapılandırmalar tüm veride seçildiği için iyimserdir ve başarı kestirimi sayılmaz (örneğin K-NN 0,8370, lojistik regresyon 0,8528, `karsilastirma/ozet.md`). Bu nedenle yukarıdaki tablo yalnızca iç içe doğrulama sonuçlarını gösterir.

## Eşik ve hata analizinden çıkanlar

Ne soruyoruz: Eşiği ayarlamak duyarlılık hedefini kurtarır mı, modeller hangi hastalarda yanılır?

1. **Duyarlılık hedefi hiçbir modelde tutmadı.** Eşik yalnızca eğitim bölümünde seçildiğinde (K1 kuralı) duyarlılık: lojistik regresyon 0,7857 ± 0,0778, SVM 0,7870 ± 0,0857, Random Forest 0,7956 ± 0,0852, K-NN 0,7792 ± 0,0836. Hedeften farklar Holm sonrası anlamlı değildir. Bu "hedef tutuyor" demek değildir, yalnızca hedeften farkın gösterilemediği anlamına gelir. K-NN'in bu konudaki durumu diğerlerinden anlamlı olarak ayrılmaz (`hata_analizi/ozet.md`).
2. **Bedel.** K1 eşiği varsayılana göre duyarlılığı +0,0080 ile +0,0324 arasında artırdı, özgüllüğü -0,0286 ile -0,0116 arasında düşürdü. Holm sonrası anlamlı fark yoktur, yani fark gösterilemedi. Duyarlılığı 0,85'in üstüne çıkaran tek ayar varsayımsal 5:1 maliyetle seçilen eşiktir: duyarlılık 0,922-0,948, özgüllük 0,505-0,554. Maliyet ağırlıkları varsayımsaldır, gerçek klinik maliyet değildir (`hata_analizi/ozet.md`).
3. **Hatalar ortaktır.** Dört modelin hepsinde çoğunlukla yanlış sınıflanan 39 hasta vardır (28 kaçan, 11 yanlış alarm). Çoğunlukla yanlış sınıflanan hasta sayısı: lojistik regresyon 45, SVM 47, Random Forest 52, K-NN 56. Bu sayılar betimleyicidir, farklar test edilmedi. Model değiştirmek bu hastaları büyük ölçüde kurtarmaz (`hata_analizi/ozet.md`).
4. **K-NN komşu bilgisi hatayı açıklar, önlemez.** Yanlış sınıflanan 559 gözlemde karşı sınıf komşu payı ortalama 0,72'dir. Güven hatayı kısmen ayırt eder (AUC 0,750). Güven < 0,7 iken yanlış payı 0,419, güven >= 0,8 iken 0,092'dir. Yanlışların 183'ü yine de güven >= 0,8 iken oluşur. Üç örnek hastada 15 komşunun 15'i karşı sınıftandır, örnek sayısı üçtür ve genelleme yapılmaz (`hata_analizi/ozet.md`).
5. **Kalibrasyon.** Olasılıklar gerçek orandan sapar (en az 100 gözlemli aralıklarda en büyük sapma: lojistik regresyon 0,131, Random Forest 0,189, K-NN 0,066). Olasılık mutlak değer değil, yaklaşık skor olarak okunmalıdır (`hata_analizi/ozet.md`).
6. K-Means eşik analizinin dışındadır, çünkü en fazla iki farklı skor üretir.

## Sınırlamalar

Ne soruyoruz: Bu sonuçlara ne kadar güvenebiliriz?

1. **Tek veri seti, n=303.** Yalnızca Cleveland kullanıldı. Katmanlar arası standart sapma 0,04-0,07'dir (`knn/ozet.md`). Her dış test bölümünde ortalama 27,8 Hastalık var hastası vardır. Bu nedenle tek bir hasta duyarlılığı yaklaşık 0,036 değiştirir (`hata_analizi/ozet.md`).
2. **Test gücü düşük.** Eşleştirilmiş testin en küçük görülebilir farkı rakibe göre doğrulukta 0,0319 ile 0,0677 arasındadır. Gözlenen model farkları (0,0138-0,0227) bunun altındadır (`karsilastirma/eslestirilmis_test_tablo.csv`, `karsilastirma/ozet.md`). "Fark gösterilemedi" ifadesi "eşdeğer" anlamına gelmez. Küçük gerçek farklar kaçmış olabilir.
3. **İyimser iç ölçüt seçimleri.** K-Means'te K=2 tüm veride, etiketsiz ölçütle seçildi (hafif iyimser, K eğitimde seçilen sürüm sızıntısızdır). Nihai yapılandırmalar tüm veride seçildi ve iyimserdir (K-NN 0,8370 doğruluk, tarafsız iç içe sonuç 0,8156, `knn/ozet.md`). Karşılaştırmada ızgara boyutları eşit değildir (lojistik regresyon 36, K-NN 160, SVM 60, Random Forest 64 yapılandırma, `karsilastirma/ozet.md`).
4. **Dış doğrulama yapılmadı.** Cleveland ile eğitip Macaristan, İsviçre ya da VA verisinde test etmek isteğe bağlı bir işti ve bu çalışmada yapılmadı. Sonuçlar başka hasta topluluklarına genellenemez.
5. **Sentetik hastalar ve panel klinik değildir.** Panelde kullanılan örnek raporlar uydurulmuş (sentetik) kayıtlardır. Panel yalnızca tahmin gösteren bir eğitim aracıdır, ölçülmüş başarı değildir.
6. **Tıbbi uyarı:** eğitim amaçlıdır, doktor yerine geçmez. Hiçbir çıktı klinik karar için kullanılamaz.
7. Hata analizi betimleyicidir. Aynı hasta 10 tekrarda yinelenir, gözlemler bağımsız değildir. Alt grup sayıları küçüktür (kadın Hastalık var n=25, 50 yaş altı n=26, `hata_analizi/ozet.md`), bu gruplar için çıkarım yapılmaz.
8. Bazı iddialar ölçülmedi: K-NN'in büyük veriye ölçeklenmesi, vaka bazlı açıklamanın anlaşılırlığı, K-Means'in aykırı değere duyarlılığı (bu veride gözlenmedi).

## Sonuç ve öneri

Ne soruyoruz: Hangi durumda hangi yöntem?

Cleveland üzerinde K-NN makul, rekabetçi ve açıklaması kolay bir temel modeldir: doğruluğu 0,8156'dır, tabandan anlamlı olarak iyidir (`karsilastirma/ozet.md`). Lojistik regresyon, SVM ya da Random Forest'tan farkı gösterilemedi, hiçbir yönde. K-NN, tahminin gerçek benzer hastalarla gösterilmesi istendiğinde ve veri küçük, ölçeklenmiş ve düşük boyutluyken makuldür. Kompakt bir model gerekiyorsa lojistik regresyon 26 değerle tanımlanır, K-NN 6292 değer saklar (`karsilastirma/ozet.md`). Doğrulukta lojistik regresyonla K-NN arasında fark gösterilemedi (+0,0223, Holm p 0,774). K-NN ölçeklenmemiş veride (doğruluk 0,6404) güvenilir değildir. Duyarlılık hedefi gereken bir kullanımda K-NN tek başına yetmez, ancak bu hedefi hiçbir model tutturamadı. K-Means sınıflandırıcı olarak K-NN'den anlamlı olarak düşük ölçüldü (`karsilastirma/ozet.md`). Hastaların etiketsiz olarak iki gruba ayrıldığını (hastalık oranları 0,6894 ve 0,2807) göstermek ve merkezleri okumak için keşifsel bir araç olarak değer taşır. Özellik sadeleştirmeden bu veride kazanç gösterilemedi (`knn/ozet.md`, `kmeans/ozet.md`). Tüm bu sonuçlar tek veri setinde ve düşük test gücüyle elde edildi, dış doğrulama yapılmadı.

## Panel ve sunum için devir notları

Ne soruyoruz: Hangi sayı ve şekil nerede?

- Panel yalnızca tahmin aracıdır: K-NN, lojistik regresyon, Random Forest ve SVM sonucunu gösterir, K-NN seçiliyken en yakın hastaları gösterir. **Panelde K-Means yoktur, K-Means sunumda anlatılır.**
- Panelde başarı sayıları yalnızca `karsilastirma/karsilastirma_tablo.csv` (iç içe doğrulama) dosyasından gelir. Paneldeki modeller tüm veride yalnızca tahmin göstermek için eğitilir, başarı ölçümü değildir.
- Panelde ve sunumda uyarı: eğitim amaçlıdır, doktor yerine geçmez. Olasılığı mutlak değer gibi değil, yaklaşık skor olarak sunun. Panel varsayılan eşikle (0,5) tahmin göstermelidir, çünkü eşik ayarı hedefi kurtarmadı.
- Düşük güvenli K-NN tahminleri (güven < 0,7, yanlış payı 0,419) için "belirsiz" uyarısı betimleyicidir, klinik karar değildir.
- Sunum şekilleri: model karşılaştırması `karsilastirma/model_karsilastirma.png`, `roc_egrileri.png` (ortalama eğri FPR=0 noktasında yaklaşık başlar, AUC etkilenmez), `ogrenme_boyutu.png`, `yorumlanabilirlik.png`. K-NN için `knn/k_egrisi.png`, `sadelestirme.png` (sağ panel iyimser seçilmiş yapılandırmayı gösterir, başarı kestirimi değildir), `karsilastirma_olcekleme.png`. K-Means için `kmeans/k_secimi.png`, `kume_profilleri.png`, `pca_kumeler.png`, `kararlilik.png`. Eşik ve hata için `hata_analizi/esik_bedel.png`, `hata_ortusme.png`, `knn_hata_komsular.png`, `kalibrasyon.png`. Veri keşfi için `sekiller/` klasörü.
- Sunumda kullanılacak cümle kalıbı: "hedef tutturulmadı, farklar Holm sonrası gösterilemedi". "Eşdeğer", "belirgin geride" ya da "avantajlı değil" denmez.

> Eğitim amaçlıdır, doktor yerine geçmez.
