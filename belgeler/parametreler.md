# Parametre defteri: hangi ayar neden bu değerde?

> **Eğitim amaçlıdır, doktor yerine geçmez.**

Bu belge Cleveland verisiyle (303 hasta, 13 özellik) kurulan K-NN, K-Means, lojistik regresyon (LR), SVM, Random Forest (RF) ve çoğunluk tabanı modellerinin her ayarını açıklar: ne işe yarar, hangi değerler denendi, hangisi seçildi, seçim ne kadar kararlı. Her sayının yanında kaynağı yazılır, `sonuclar/` altındaki dosyalardan alınmıştır, yeni sayı üretilmemiştir. Ondalık ayırıcı virgüldür. Kodun davranışı dosya ve fonksiyon adıyla anılır.

Okuma notu: "fark gösterilemedi" ifadesi "eşdeğer" demek değildir, yalnızca bu veriyle farkın kanıtlanamadığını söyler (kaynak: `sonuclar/kontrol/ozet.md`).

## İçindekiler

1. Genel ayarlar
2. Model başına parametre tabloları
3. "Her değeri denediniz mi?"
4. "Sürüm artarsa bozulur mu?"
5. K-NN'e özgü noktalar
6. Hiper parametre ile parametre farkı
7. Olası sorular
8. Kod haritası
9. Kanıt nerede?

---

## 1. Genel ayarlar

### 1.1 Tohum (`TOHUM = 42`)

- **Ne işe yarar:** Bilgisayarın "rastgele" seçimleri aslında bir sayıdan başlayan bir diziden gelir. Bu başlangıç sayısı tohumdur. Aynı tohum aynı bölmeleri ve aynı sonucu verir. Katmanlara bölme, iç CV'nin karıştırılması, RF, SVM, LR, PCA, K-Means (SVM'de `random_state` yalnızca olasılık kalibrasyonu açıkken etkilidir, `probability` kullanılmadığı için bu çalışmada sonucu etkilemez) ve `mutual_info_classif` aynı sabiti kullanır (`kaynak/degerlendirme.py` içinde `TOHUM`, diğer modüller buradan alır).
- **Neden sabit:** Sonuçlar her çalıştırmada aynı çıksın, başkası tekrar ürettiğinde aynı tabloyu görsün diye.
- **Neden 42:** Özel bir anlamı yoktur, bilimsel bir gerekçe yoktur. Önemli olan sonucun bu seçime bağlı olmadığını göstermektir.
- **Tohum kontrolü:** Dış katmanlar ve iç CV tohum 0, 1, 2 ve 42 ile yeniden kuruldu. Doğrulukta tohumlar arası en büyük aralık: K-NN 0,0033, LR 0,0024, SVM 0,0050, RF 0,0043, K-Means (K=2) 0,0022. K-NN'e karşı Nadeau-Bengio ve Holm etiketi dört tohumda da hiçbir modelde değişmedi. Doğruluk sıralaması tohum 0, 1, 2 için aynıdır, tohum 42'de yalnızca LR ile SVM yer değiştirdi (ortalama doğruluk farkı 0,0004) (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/tohum_tablo.csv`).

### 1.2 Dış CV: 5 kat x 10 tekrar (`CV_KAT = 5`, `CV_TEKRAR = 10`)

- Veri 5 parçaya bölünür, sırayla her parça test olur, kalan 4 parça eğitim olur. Bu bölme 10 kez farklı karıştırmayla tekrarlanır. Sonuç 50 dış katmandır. Katman başına ortalama eğitim büyüklüğü yaklaşık 242,4, test büyüklüğü yaklaşık 60,6'dır (kaynak: `sonuclar/kontrol/ozet.md`).
- **Neden tekrar:** 303 hastalık veride tek bir 5 katlı bölmenin sonucu şansa bağlıdır. Katmanlar arası standart sapma 0,04-0,07 aralığındadır (kaynak: `sonuclar/knn/ozet.md`). 10 tekrar ortalamayı kararlı hâle getirir.
- **Bedeli:** Tekrarlı bölmelerde eğitim kümeleri örtüşür, bu yüzden sıradan eşleştirilmiş t testi sahte anlamlılık üretir. Karşılaştırmalarda Nadeau-Bengio düzeltmeli test ve Holm düzeltmesi kullanılır (`eslestirilmis_t_testi` fonksiyonu, kaynak: `sonuclar/karsilastirma/ozet.md`).
- Her dış test bölümünde ortalama 27,8 "Hastalık var" hastası bulunur, yani tek hasta duyarlılığı yaklaşık 3,6 puan oynatır (kaynak: `sonuclar/hata_analizi/ozet.md`).

### 1.3 İç CV: 5 kat (`IC_KAT = 5`), neden iç içe

- Hiper parametre (K, C, alpha gibi) seçimi için de veri gerekir. Seçimi test bölümüne bakarak yaparsak sonuç iyimser çıkar. Bu yüzden her dış katmanın yalnızca eğitim bölümünde 5 katlı bir iç CV (`GridSearchCV`, `StratifiedKFold` karıştırmalı, tohum 42) çalışır. Kazanan yapılandırma tüm dış eğitim bölümüyle yeniden eğitilir ve dış test bölümünde ölçülür. Dış test bölümü seçimde hiç kullanılmaz (`ic_ice_capraz_dogrula` fonksiyonu).
- Bu yüzden raporlanan başarı "ayarı da yapılmış modelin" tarafsız kestirimidir. Ayarın kazancı küçüktür: ayarsız varsayılana göre doğruluk kazancı LR +0,0003, SVM +0,0040, RF +0,0099, K-NN -0,0059 (hepsinde Holm p=1,000) (kaynak: `sonuclar/karsilastirma/ozet.md`).
- Tüm veride seçilen nihai yapılandırmalar (`SECILEN_PARAMETRELER`) yalnızca panel içindir ve **iyimserdir**. Örnek: K-NN nihai yapılandırması aynı katmanlarda 0,8370 doğruluk verir, tarafsız iç içe sonuç 0,8156'dır (kaynak: `sonuclar/knn/ozet.md`).

### 1.4 Seçim ölçütü: dengeli doğruluk

- Dengeli doğruluk = (duyarlılık + özgüllük) / 2. Hastayı yakalama ile sağlıklıyı doğru bırakmayı eşit tartar.
- **Neden:** Sınıflar tam eşit değildir (çoğunluk tabanının doğruluğu 0,5413), yalnızca doğruluk bu dengesizlikten etkilenir. Dengeli doğrulukta çoğunluk tabanı tam 0,5000 alır, yani şansın üstündeki başarı daha açık görünür (kaynak: `sonuclar/karsilastirma/ozet.md`).
- Tüm modellerde aynı ölçüt kullanılır, böylece ayar emeği karşılaştırılabilir kalır.

### 1.5 Ön işleme seçimleri ve sızıntı kuralı

Hepsi `kaynak/veri.py` içindeki `onisleme_hatti` fonksiyonunda tanımlıdır.

| Sütun grubu | Eksik değer | Ölçekleme | Kodlama | Neden |
|---|---|---|---|---|
| Sürekli sayısal (age, trestbps, chol, thalach, oldpeak) | medyan | StandardScaler (ortalama 0, std 1) | yok | Medyan uç değerlerden ortalamaya göre daha az etkilenir |
| `ca` (0-3, sıralı) | en sık değer | StandardScaler | yok | Sıralı tamsayıdır, medyan kesirli değer üretebilir |
| Kategorik (sex, cp, fbs, restecg, exang, slope, thal) | en sık değer | yok | one-hot (25 sütun toplam) ya da ordinal (13 sütun toplam) | Sıra olmayan kategorilere yapay sıra dayatmamak için one-hot ilkesel olarak uygun varsayılandır. Ordinal de ızgaraya girer ve seçimi iç CV yapar |

- One-hot kodlamada `drop=None` kullanılır: tüm düzeyler mesafede eşit ağırlıkta kalır. `handle_unknown="ignore"` eğitimde görülmemiş düzeyi hata yerine sıfır vektörü yapar.
- Ölçekleme mesafe tabanlı yöntemler için şarttır. Ölçeksiz K-NN doğruluğu 0,8215'ten 0,6404'e düşer (K=5, one-hot) (kaynak: `sonuclar/knn/olcekleme_tablo.csv`).
- **Sızıntı kuralı:** Doldurma, ölçekleme, kodlama, özellik seçimi, PCA ve K seçimi yalnızca eğitim bölümünde öğrenilir. Bunun için her şey bir `Pipeline` içindedir ve `capraz_dogrula` her katmanda modeli `clone` edip yalnızca eğitim bölümünde `fit` eder. Veriyi tümden dönüştüren bir yardımcı bilerek yazılmamıştır (`kaynak/veri.py` başlık açıklaması).
- Bilinen tek hafif istisna: "K-Means (K sabit)" sürümünde K=2, tüm verinin etiketsiz özelliklerinden silhouette ile seçilmiştir. Etiket kullanılmadı ama test katmanlarının özellikleri K seçimine girdi. Bu nedenle bir de tam sızıntısız "K eğitimde seçilir" sürümü raporlanır (kaynak: `sonuclar/kmeans/ozet.md`).

---

## 2. Model başına parametre tabloları

Tablo sütunları: **parametre | ne yapar | denenen değerler | nihai seçim | iç içe CV'de seçim dağılımı | kontrol deneyi**. Nihai seçim `SECILEN_PARAMETRELER` sabitidir (tüm veride tekrarlı 5x10 CV, dengeli doğruluk, iyimser). Seçim dağılımı, 50 dış katmanın her birinde iç CV'nin kazanan olarak seçtiği değerlerin sayımıdır (K-NN: `sonuclar/knn/secilen_parametreler.csv`, diğerleri: `sonuclar/karsilastirma/secilen_parametreler_<model>.csv`).

### 2.1 K-NN (`kaynak/knn.py`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı (50 katman) | Kontrol |
|---|---|---|---|---|---|
| `k` | Oylamaya katılan en yakın komşu sayısı. Küçükse gürültüye duyarlı, büyükse fazla düzgün | 1-20 (kaynak: `sonuclar/knn/ozet.md`) | 17 | 5 ve 16 en sık (7'şer), 3-20 aralığı, medyan 12,0, 17 hiç seçilmedi | Genişletilmiş 1-40 ızgarada doğruluk farkı +0,0056, p=0,607 |
| `agirlik` | `uniform` her komşu bir oy. `distance` yakın komşunun oyu daha ağır | uniform, distance | uniform | 25 uniform, 25 distance | K=5 öklid one-hot: iki ağırlıkta da 0,8215 (kaynak: `sonuclar/knn/karsilastirma_tablo.csv`) |
| `metrik` | Hastalar arası uzaklık ölçüsü | euclidean, manhattan | manhattan | 34 manhattan, 16 euclidean | K=15 one-hot: manhattan 0,8301, öklid 0,8195 (kaynak: aynı tablo) |
| `kodlama` | Kategorik sütunların sayıya çevrilişi | onehot, ordinal | onehot | 25 onehot, 25 ordinal | Ordinal eksi one-hot farkı 8 yapılandırmada -0,0218 ile +0,0069 arası (kaynak: `sonuclar/knn/ozet.md`) |
| `sadelestirme` | Özellik seçimi (SelectKBest) ya da PCA ile sütun azaltma (one-hot sonrası 25 sütun üzerinde) | yok, SelectKBest f_classif k=5-20, mutual_info k=8 ve 15, PCA n=3-25 | yok | - | En iyi fark +0,0119 (p=0,439), kazanç gösterilemedi (kaynak: `sonuclar/knn/ozet.md`) |
| `olceklemesiz` | Ölçeklemeyi kapatır | yalnızca kontrol deneyinde | False (ölçekli) | - | Ölçeksiz doğruluk 0,6404 (K=5, one-hot) |

- İç içe CV'de seçilen yapılandırma kararsızdır: 50 katmanda 35 farklı tam yapılandırma çıktı (kaynak: `sonuclar/knn/ozet.md`). Bu, ayarların birbirine yakın başarı verdiğini ve 303 hastada küçük farkların gürültü içinde kaldığını gösterir.
- Izgara boyutu: 20 x 2 x 2 x 2 = 160 yapılandırma (kaynak: `sonuclar/karsilastirma/ozet.md`).
- **Sabit bırakılanlar:** `algorithm="auto"` ve `leaf_size=30`. Bunlar yalnızca komşuyu bulma hızını etkiler. Eşit uzaklıkta komşular varsa hangisinin alınacağı arama yöntemine bağlanabilir. Kütüphane varsayılanına güvenmemek için kodda açık yazılıdır (`knn_hatti`).

### 2.2 K-Means (`kaynak/kmeans.py`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı | Kontrol |
|---|---|---|---|---|---|
| `k` (`n_clusters`) | Küme sayısı | 2-10 (kaynak: `sonuclar/kmeans/k_secimi_tablo.csv`) | 2 | Eğitim bölümünde seçilince: K=2 48 katmanda, K=3 2 katmanda (kaynak: `sonuclar/kmeans/k_egitimde_dagilim.csv`) | K eğitimde seçilince doğruluk 0,7044 ± 0,0591, sabit K=2'de 0,7061 ± 0,0596 |
| `n_init` | Farklı başlangıçla kaç kez kümeleme denenir, en düşük inertia kazanır | 1, 10, 20, 50 | 20 | - | `sonuclar/kontrol/ozet.md` bölüm 3.2, aşağıda |
| `ozellikler` | Hangi sütunlar kümelemeye girer | surekli (5 sütun), tumu (25 sütun one-hot) | surekli | - | 25 sütunda ARI 0,3014, doğruluk +0,0735 (Holm p=0,039), ama ilkesel olarak uygunsuz |
| `sadelestirme` | PCA ile boyut azaltma | yok, PCA n=2, n=3 | yok | - | PCA n=2: doğruluk farkı -0,0043, Holm p=1,000, kazanç gösterilemedi (kaynak: `sonuclar/kmeans/ozet.md`) |

- **K seçimi etiketsizdir:** Ölçüt silhouette'tur (inertia, Davies-Bouldin, Calinski-Harabasz ve bootstrap kararlılığı yardımcıdır). Silhouette K=2'de 0,2374'tür. Ölçütler tam uyuşmaz: silhouette ve Calinski-Harabasz K=2, Davies-Bouldin K=10, dirsek K=3 gösterir (kaynak: `sonuclar/kmeans/ozet.md`). K=2'nin iki sınıf varsayımıyla aynı sayı olması seçim gerekçesi değildir.
- **n_init kontrolü** (K=2, 5 sürekli özellik): n_init=1 ile 20 farklı tohumda 10 farklı inertia değeri çıktı, en küçük ikili ARI 0,7641. n_init=20 ile 4 farklı değer, en küçük ARI 0,8719. CV doğruluğunda n_init değerleri arasındaki en büyük fark 0,0020 (20'ye karşı en küçük p=0,822). n_init=20 ve n_init=50 aynı CV doğruluğunu verir (0,7061 ± 0,0596) (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/kmeans_ninit_tablo.csv`). Yani 20, kümelemenin kararlılığı için yeterlidir ve 50 ek kazanç getirmez.
- **Sabit bırakılanlar:** `init="k-means++"` (ilk merkezleri birbirinden uzak seçer), `max_iter=300`, `tol=1e-4`, `algorithm="lloyd"` (`_kmeans` fonksiyonu, açık yazılı). Küme sayısı dışında bunların farkı ölçülmedi.
- `KumeEtiketSiniflandirici` her kümeye eğitim bölümündeki çoğunluk etiketini atar ve bu eşleme yalnızca eğitim bölümünden öğrenilir. `k_araligi=range(2, 11)` yalnızca `k=None` iken, eğitim bölümünde silhouette ile K seçmek için kullanılır.

### 2.3 Lojistik regresyon (`kaynak/modeller.py`, `lr_hatti`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı | Kontrol |
|---|---|---|---|---|---|
| `alpha` | Düzenlileştirme şiddeti. Büyük alpha katsayıları küçültür, modeli sadeleştirir (scikit-learn 1.10 ile C = 1/alpha) | 0,003, 0,01, 0,03, 0,1, 0,3, 1, 3, 10, 30 | 10 | 3: 16, 10: 14, 30: 11, 1: 4, 0,003: 2, 0,3: 2, 0,03: 1 | Genişletilmiş 0,0003-1000 ızgarada doğruluk farkı -0,0000, p=0,998 |
| `l1_ratio` | 0 ise L2 (katsayıları küçültür), 1 ise L1 (bazı katsayıları sıfırlar) | 0,0, 1,0 | 0,0 | 0,0: 44, 1,0: 6 | - |
| `kodlama` | one-hot ya da ordinal | onehot, ordinal | onehot | ordinal 26, onehot 24 | - |

- Izgara 9 x 2 x 2 = 36 yapılandırma. Genişletilmiş ızgara 56 yapılandırma (kaynak: `sonuclar/kontrol/ozet.md`). Seçilen yapılandırma 50 katmanda 15 farklıdır (kaynak: `sonuclar/karsilastirma/secilen_parametreler_lr.csv`).
- **Sabit bırakılanlar:** `solver="saga"` (hem L1 hem L2 destekler, böylece `l1_ratio` 0 ve 1 aynı çözücüyle denenir ve karşılaştırma tutarlı kalır), `max_iter=5000` ve `tol=1e-4` (çözücünün yakınsaması için geniş pay), `class_weight=None` (sınıflar çok dengesiz değil, sınıf ağırlığı eklenmedi).

### 2.4 SVM (`kaynak/modeller.py`, `svm_hatti`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı | Kontrol |
|---|---|---|---|---|---|
| `kernel` | Karar sınırının biçimi. `linear` düz sınır, `rbf` esnek eğri | rbf, linear | rbf | rbf 43, linear 7 | - |
| `C` | Hata cezası. Büyük C eğitimi daha sıkı uydurur, aşırı uydurma riski artar | 0,1, 0,3, 1, 3, 10, 30 | 1 | 1: 18, 3: 10, 0,3: 9, 0,1: 8, 10: 4, 30: 1 | Genişletilmiş C 0,01-300: doğruluk farkı +0,0030, p=0,692 |
| `gamma` (yalnızca rbf) | Tek bir hastanın etki alanı. Büyük gamma çok yerel, küçük gamma çok düzgün | 0,003, 0,01, 0,03, 0,1 | 0,01 | 0,01: 18, 0,003: 14, 0,03: 7, 0,1: 4 (linear 7 katmanda gamma yok) | Genişletilmiş gamma 0,0003-0,1 |
| `kodlama` | one-hot ya da ordinal | onehot, ordinal | onehot | 25 onehot, 25 ordinal | - |

- Izgara: rbf için 6 x 4 x 2 = 48, linear için 6 x 2 = 12, toplam 60 yapılandırma. Genişletilmiş ızgara 140 yapılandırma (kaynak: `sonuclar/kontrol/ozet.md`). Seçilen yapılandırma 50 katmanda 23 farklıdır (kaynak: `sonuclar/karsilastirma/secilen_parametreler_svm.csv`).
- **Sabit bırakılanlar:** `tol=1e-3`, `class_weight=None`. Olasılık için `probability` kullanılmaz: scikit-learn 1.9'dan beri kullanımdan kalkmıştır ve ek iç CV maliyeti getirir. AUC için sıralama yeterli olduğundan `decision_function` skoru kullanılır (kaynak: `kaynak/modeller.py` başlık açıklaması).

### 2.5 Random Forest (`kaynak/modeller.py`, `rf_hatti`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı | Kontrol |
|---|---|---|---|---|---|
| `max_depth` | Ağacın en fazla derinliği. Sığ ağaç daha az ezberler | 2, 3, 5, sınırsız | 3 | 5: 16, 3: 14, 2: 12, sınırsız: 8 | - |
| `min_samples_leaf` | Bir yaprakta en az kaç hasta kalmalı | 1, 3, 5, 8 | 5 | 1: 18, 5: 15, 3: 9, 8: 8 | - |
| `max_features` | Her bölmede bakılan özellik sayısı (`sqrt` karekök, 0,5 yarısı) | sqrt, 0,5 | sqrt | sqrt 44, 0,5: 6 | - |
| `kodlama` | one-hot ya da ordinal | onehot, ordinal | onehot | ordinal 32, onehot 18 | - |
| `n_estimators` | Ormandaki ağaç sayısı | yalnızca kontrolde 100, 300, 500 | 300 sabit | - | Aşağıda |

- Izgara 4 x 4 x 2 x 2 = 64 yapılandırma. Seçilen yapılandırma 50 katmanda 30 farklıdır (kaynak: `sonuclar/karsilastirma/secilen_parametreler_rf.csv`).
- **Ağaç sayısı kontrolü** (`RF_AGAC_SAYISI = 300`): 100 ağaç -0,0013 (p=0,898), 500 ağaç +0,0023 (p=0,798) doğruluk farkı, 300'e göre. Fark gösterilemedi. Süre: 100 ağaç 235 sn, 300 ağaç 600 sn, 500 ağaç 965 sn (tüm iç içe CV). Fark gösterilemediği ve süre ağaç sayısıyla arttığı için 300 orta bir seçimdir (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/rf_agac_tablo.csv`, `sonuclar/kontrol/sure.csv`).
- **Sabit bırakılanlar:** `criterion="gini"`, `bootstrap=True`, `class_weight=None`, `n_jobs=1` (paralellik zaten üst düzeyde kurulur: iç içe CV'de iç `GridSearchCV(n_jobs=n_is)` düzeyinde, eşik analizinde dış katmanlar üzerinde. Ağaç içinde ikinci bir paralellik açılmaz, çekirdekler fazla bölünmesin diye).

### 2.6 Çoğunluk tabanı (`taban_hatti`)

| Parametre | Ne yapar | Denenen | Nihai | Seçim dağılımı | Kontrol |
|---|---|---|---|---|---|
| `strategy` | Her hastaya eğitim bölümünün çoğunluk sınıfını verir | most_frequent (sabit) | most_frequent | - | - |
| `kodlama` | Ön işleme kodlaması | onehot, ordinal | onehot | 50 katmanın tümünde onehot (iç skor hepsinde 0,5) | - |

- Tabanın ayarlanacak gerçek bir parametresi yoktur. İç skor iki kodlamada da aynıdır, gözlenen sonuç her katmanda onehot seçilmesidir (kaynak: `sonuclar/karsilastirma/secilen_parametreler_taban.csv`).
- Taban yalnızca "hiç öğrenmeyen model" çıtasıdır: doğruluk 0,5413 ± 0,0053, dengeli doğruluk 0,5000, AUC 0,5000. Olasılık sabit olduğundan AUC tam 0,5 çıkar (kaynak: `sonuclar/karsilastirma/ozet.md`).

### 2.7 Ortak sabitler özeti

| Sabit | Değer | Neden |
|---|---|---|
| `TOHUM` | 42 | Tekrar üretilebilirlik, tohum 0, 1, 2 ile kontrol edildi (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/tohum_tablo.csv`) |
| `CV_KAT`, `CV_TEKRAR` | 5, 10 | 50 dış katman, kararlı ortalama |
| `IC_KAT` | 5 | Her iç eğitim bölümü yeterince büyük kalsın ve süre aşırı artmasın diye yaygın bir değer seçildi |
| `RF_AGAC_SAYISI` | 300 | 100, 300, 500 denendi, fark gösterilemedi, süre artar (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/rf_agac_tablo.csv`) |
| K-Means `n_init` | 20 | 1, 10, 20, 50 denendi, 20 ile 50 aynı CV sonucu (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/kmeans_ninit_tablo.csv`) |
| `HEDEF_DUYARLILIK` | 0,80 | Eşik analizinde önceden yazılmış hedef (kaynak: `sonuclar/hata_analizi/ozet.md`) |

---

## 3. "Her değeri denediniz mi?"

- **Hayır, ve denemek mümkün de değildir.** K tam sayıdır, ama C, alpha ve gamma sürekli sayılardır. İki değer arasında sonsuz sayıda değer vardır. Bu yüzden sürekli parametreler için bir ızgara (önceden seçilmiş adaylar listesi) taranır.
- **Logaritmik ızgara:** Bu parametreler büyüklük mertebesine duyarlıdır (0,01 ile 0,02 arasındaki fark, 10 ile 10,01 arasındakinden çok daha önemlidir). Bu yüzden adaylar yaklaşık 3 kat artan basamaklarla dizilir: alpha 0,003, 0,01, 0,03, 0,1 ... 30. Eşit aralıklı ızgara büyük değerlere gereksiz yer harcar.
- **Kenar kontrolü:** İyi bir ızgarada seçilen değer ızgaranın ucunda değil ortasında olmalıdır, uçta olması "daha ötesine bakmalıydık" demektir. Ana ızgaranın kenarında seçilme sayıları (50 katmandan): K-NN 4, LR 13, SVM 25 (kaynak: `sonuclar/kontrol/ozet.md`). LR ve SVM'de kenar seçimi sık olduğundan ızgaralar genişletildi.
- **Genişletilmiş ızgaralar** (her biri ana ızgaranın üst kümesi): K-NN 160'tan 320 yapılandırmaya (K 1-40), LR 36'dan 56'ya (alpha 0,0003-1000), SVM 60'tan 140'a (C 0,01-300, gamma 0,0003-0,1) (kaynak: `sonuclar/kontrol/ozet.md`).

| Model | Doğruluk ana | Doğruluk genişletilmiş | Fark | p (Nadeau-Bengio) | Yeni değer seçilen katman | Yeni ızgara kenarında seçilen katman |
|---|---|---|---|---|---|---|
| K-NN | 0,8156 ± 0,0437 | 0,8212 ± 0,0429 | +0,0056 | 0,607 | 27 | 3 |
| LR | 0,8379 ± 0,0452 | 0,8379 ± 0,0450 | 0,0000 | 0,998 | 4 | 1 |
| SVM | 0,8383 ± 0,0475 | 0,8413 ± 0,0458 | +0,0030 | 0,692 | 19 | 10 |

(kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/izgara_genis_ozet.csv`, `sonuclar/kontrol/izgara_genis_dagilim.csv`)

- **Sonuç:** Hiçbir modelde genişletilmiş ızgara ile ana ızgara arasında fark gösterilemedi. K-NN'e karşı LR, SVM ve RF için "fark gösterilemedi" etiketi üç ailede de korundu (kaynak: `sonuclar/kontrol/ozet.md`).
- **Dürüst not:** SVM'de yeni ızgaranın kenarında 10 katmanda seçim görüldü. Genişletilmiş ızgarada gamma üst sınırı 0,1 olarak kaldı ve bu değer 3 katmanda seçildi (kaynak: `sonuclar/kontrol/izgara_genis_dagilim.csv`). Daha da genişletmek sonucu değiştirir mi sorusu bu çalışmada sınanmadı, yalnızca iki ızgarada da fark gösterilemediği söylenebilir.

---

## 4. "Sürüm artarsa bozulur mu?"

- **Sürümler sabitlenmiştir:** `requirements.txt` içindeki her paket `==` ile sabittir (örnek: scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2). Dolaylı bağımlılıklar `joblib` ve `threadpoolctl` da sabittir. Sonuçlar Python 3.12 ile bu sürümlerle üretildi (kaynak: `README.md`, `requirements.txt`). Sonuçların birebir tekrarı için aynı ortam kurulmalıdır.
- **Farklı sürüm kurulursa ne olur:**
  - Bir parametrenin varsayılanı değişirse sonuç sessizce değişebilir. Bunu önlemek için sonucu etkileyen varsayılanlar kodda açık yazılıdır: `algorithm`, `leaf_size`, `svd_solver`, `whiten`, KMeans `init`, `max_iter`, `tol`, `algorithm`, LR `solver`, `max_iter`, `tol`, `class_weight`, SVC `tol`, `class_weight`, RF `criterion`, `bootstrap`, `class_weight`, `n_estimators`, imputer `strategy`, StandardScaler `with_mean`, `with_std`, OneHotEncoder `categories`, `drop`, `handle_unknown`, `sparse_output`, OrdinalEncoder `categories`, `handle_unknown`, `unknown_value`.
  - Bu açık değerleri sınayan test: `testler/test_modeller.py` içinde `test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit`. Test, her hattın o ayarları beklenen değerde taşıdığını doğrular. Bir sürüm bir varsayılanı değiştirirse kod yine açık değeri geçtiği için sonuç aynı kalır. Bir parametre kaldırılırsa test ve kod hata verir ve sessiz değişim olmaz.
- **LR `alpha` örneği:** Kurulu scikit-learn 1.10'da `LogisticRegression` düzenlileştirmeyi `alpha` ile alır (`C` kullanımdan kalkmış olarak işaretlidir ve `C = 1/alpha` ilişkisi geçerlidir). Kod `alpha` adını kullanır (`lr_hatti`). Daha eski bir sürümde `alpha` parametresi olmadığından `LogisticRegression(alpha=...)` çağrısı `TypeError` verir, ya da `C` kullanılır. Bu yüzden `requirements.txt` sabit sürüm ister.
- **Sürüm değişirse yapılacaklar:** (1) `pip install -r requirements.txt` ile belirtilen sürümleri kurmak. (2) `python -m pytest testler` komutunu çalıştırmak. (3) Test uyarı verirse ya da sonuç değişirse yeni sürümün varsayılanlarını incelemek, gerekirse açık değerleri güncelleyip defterleri yeniden çalıştırmak. (4) Sonuç tablolarını bu belgeyle karşılaştırmak. Defterler yeniden çalıştırılırsa `sonuclar/` yeniden üretilir, sayılar değişirse bu belgedeki sayılar da güncellenmelidir.
- Python sürümü de önemlidir. Bu çalışma `.venv` içindeki Python 3.12 ile üretildi. Sistemde farklı bir Python bulunabilir, ama kütüphane tekerlekleri ve sayısal sonuçlar sürüme bağlı olabilir.

---

## 5. K-NN'e özgü noktalar

### 5.1 İki ayrı K

- **Panel nihai K=17** (`SECILEN_PARAMETRELER`): tüm veride tekrarlı 5x10 CV ile seçilmiş tek bir yapılandırma. Panelde gösterilen model budur. İyimserdir, başarı kestirimi sayılmaz.
- **İç içe CV'de katman başına seçilen K:** Her dış katmanda iç CV kendi eğitim bölümünden K seçer. 50 katmanda 15 farklı K çıktı (3-20 aralığı, medyan 12,0), 17 hiç seçilmedi (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/knn/secilen_parametreler.csv`).
- Bu iki K'nın farklı çıkması bir çelişki değildir: tarafsız başarı kestirimi, "K seçme yöntemini" ölçer, tek bir K'yı değil. Tarafsız kestirim iç içe CV sonucudur (doğruluk 0,8156 ± 0,0437), nihai K'nın aynı katmanlardaki doğruluğu (0,8370) iyimserdir (kaynak: `sonuclar/knn/ozet.md`).

### 5.2 K eğrisinin düzlüğü

- K=5 ile 40 arasında (uniform, one-hot, öklid) doğruluk 0,8185-0,8298 aralığında kalır (K=20: 0,8238, K=40: 0,8198). K=1'de doğruluk 0,7475'e düşer. K arttıkça duyarlılık düşer (K=5: 0,7936, K=40: 0,7124) (kaynak: `sonuclar/knn/ozet.md`). Yani K'nın tam değeri 5 ile 40 arasında kritik değildir, bu yüzden iç CV'nin farklı K'lar seçmesi şaşırtıcı değildir.

### 5.3 Çift K ve beraberlik

- K çiftse iki sınıf eşit oy alabilir (örneğin K=2'de bir komşu hasta, biri sağlıklı). Beraberlikte scikit-learn her seferinde en küçük etiketi, yani sınıf 0'ı ("Hastalık yok") verdi (gözlenen davranış).
- Ölçüm (5x10 dış test, 3030 test tahmini): nihai K=17'de 0 beraberlik. Çift K'lerde beraberlik oranı K=2'de 0,2591 (785 satır), K=4'te 0,1241, K=6'da 0,0954, K=8'de 0,0762, K=10'da 0,0594, K=16'da 0,0317, K=20'de 0,0320. Beraberlik satırlarının hepsinde verilen sınıf 0'dır. Beraberlik satırlarında gerçek sınıf 1 olanlar: K=2'de 415 (kaynak: `sonuclar/kontrol/ozet.md`, `sonuclar/kontrol/knn_beraberlik_tablo.csv`).
- **Yön:** Beraberlik "hasta yok" yönünde çözülür, bu çift K'de sistematik bir yanlılık yaratabilir (hasta kaçırma yönünde). Ana sonuç ve nihai model tek K (17) kullandığı için etkilenmez. Izgarada çift K'ler de bulunur (1-20) ve iç içe CV'de seçilen K'ların bir kısmı çifttir (örneğin 8, 10, 12, 14, 16, 18, 20). `distance` ağırlıklı oylamada oylar mesafeyle ağırlıklandığı için tam eşitlik beklenmez. Bu sezgisel bir açıklamadır, iç içe CV'deki beraberlik oranı ayrıca ölçülmedi.

### 5.4 Manhattan ve uniform neden

- **Manhattan:** Mesafe, sütun farklarının mutlak değerlerinin toplamıdır. Öklid farkların karesini toplar (karekökü sonda alınır), sürekli sütunlarda tek bir büyük fark mesafeye daha çok hâkim olur. One-hot sütunlar 0 ya da 1 olduğundan (`drop=None`), uyuşmayan her kategori iki sütunda fark yaratır, yani manhattan mesafesine 2 katkı verir (mesafe = 2 x uyuşmayan kategori sayısı). 0/1 sütunlarda farkın karesi de aynı sayıdır, bu yüzden kategorik kısımda iki mesafe aynı sayıyı verir. Fark esas olarak sürekli sütunlarda ortaya çıkar. İç içe CV'de manhattan 50 katmanın 34'ünde seçildi, öklid 16'sında. K=15 one-hot'ta manhattan 0,8301, öklid 0,8195 doğruluk verir (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/knn/karsilastirma_tablo.csv`). Bunun nedeni sezgiseldir ve ayrıca sınanmamıştır, ölçülen yalnızca seçim sayısı ve küçük doğruluk farkıdır.
- **Uniform:** Her komşu bir oy, ek varsayım yok. İç içe CV'de uniform ve distance 25'er katmanda seçildi, yani veri ikisini ayırt etmedi. K=5 öklid one-hot'ta iki ağırlık aynı doğruluğu verir (0,8215). Nihai yapılandırma basitlik gerekçesiyle değil, tüm veride tekrarlı 5x10 CV'de en yüksek dengeli doğruluğu veren yapılandırma olarak seçildi (`GridSearchCV.best_params_`, iyimser). Orada K=17 manhattan one-hot için uniform 0,8322, distance 0,8296 aldı (kaynak: `defterler/02_knn.ipynb`, nihai yapılandırma hücresi). Aradaki 0,0026'lık fark küçüktür ve iç içe CV'de ikisi 25'er katmanda seçilmiştir (kaynak: `sonuclar/knn/ozet.md`).

---

## 6. Hiper parametre ile parametre farkı

- **Parametre (öğrenilen):** Model eğitimde verinin kendisinden hesaplar.
  - LR: katsayılar (kaynak: `sonuclar/karsilastirma/yorumlanabilirlik_olcum.csv`: 26 değer, sıfırdan farklı katsayı ve kesişim).
  - K-Means: küme merkezleri (K x sütun, K=2 için 10 değer).
  - RF: ağaçların bölme noktaları ve yapraklardaki sınıf oranları (4322 düğüm).
  - SVM: destek vektörleri ve çift katsayıları (3771 değer).
  - Ön işleme: medyan ve en sık değerler, ortalama ve standart sapma, kategori listeleri (hepsi yalnızca eğitim bölümünden).
- **Hiper parametre (elle seçilen):** Eğitimden önce biz seçeriz, veriden doğrudan hesaplanmaz: K-NN'de K, ağırlık ve metrik. K-Means'te küme sayısı K ve `n_init`. LR'de `alpha` ve `l1_ratio`. SVM'de `C`, `gamma`, `kernel`. RF'de `max_depth`, `min_samples_leaf`, `max_features`, `n_estimators`. İç içe CV bu seçimleri veriye bakarak otomatikleştirir ama seçilen şey hâlâ hiper parametredir.
- **K-NN'in öğrenilen parametresi yoktur.** "Eğitim", tüm eğitim kayıtlarını saklamaktan ibarettir (6292 değer: 242 satır x sütun ve etiketler, kaynak: `sonuclar/karsilastirma/yorumlanabilirlik_olcum.csv`). Bu saklanan kayıtlar öğrenilmiş bir özet değil, verinin kendisidir. Bu yüzden K-NN "tembel öğrenici" olarak anılır ve saklanan değer sayısı LR'ninkinin yaklaşık 242 katıdır (kaynak: `sonuclar/karsilastirma/ozet.md`). Ön işleme adımları (ölçekleyici gibi) K-NN hattında yine eğitim bölümünden öğrenilen parametre taşır.
- Çoğunluk tabanı tek bir değer öğrenir: çoğunluk sınıf etiketi.

---

## 7. Olası sorular

**S1: Neden K-NN ve K-Means seçildi?**
C: K-NN parametrik bir varsayım yapmaz ve tahmini gerçek komşu hastalarla gösterebilir. K-Means etiketsizdir ve hastaların kendiliğinden gruplanıp gruplanmadığını sorar. İkisi de niteliksel gerekçedir, sayıyla kanıtlanmamıştır. Ölçülen kısım: K-NN tabandan anlamlı iyidir (doğruluk 0,8156 ± 0,0437, taban 0,5413) (kaynak: `sonuclar/sentez/ozet.md`, `sonuclar/karsilastirma/ozet.md`).

**S2: K-NN diğer algoritmalardan daha mı iyi?**
C: Hayır, ölçülmüş bir üstünlük yok. Doğrulukta dördüncü sıradadır (SVM 0,8383, LR 0,8379, RF 0,8294, K-NN 0,8156). Farklar +0,0138 ile +0,0227 arasındadır ve Holm sonrası p=0,774, yani fark gösterilemedi. Eşdeğerlik de kanıtlanmadı (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S3: Neden tohum 42?**
C: Özel bir anlamı yok, sabit olması önemli. Tohum 0, 1, 2 ve 42 ile tüm deney tekrarlandı. Doğrulukta tohumlar arası en büyük aralık 0,0050 (SVM), K-NN için 0,0033 oldu ve K-NN'e karşı sonuç etiketi hiçbir tohumda değişmedi (kaynak: `sonuclar/kontrol/ozet.md`).

**S4: Neden iç içe çapraz doğrulama kullandınız?**
C: Hiper parametreyi test bölümüne bakarak seçersek başarı olduğundan yüksek görünür. İç içe yapıda seçim yalnızca dış eğitim bölümündeki 5 katlı iç CV'de yapılır, dış test bölümü hiç görülmez. Nihai yapılandırmaların tüm veride seçilmiş iyimser sonucu K-NN için 0,8370, tarafsız sonuç 0,8156'dır (kaynak: `sonuclar/knn/ozet.md`).

**S5: Neden 5x10 tekrar?**
C: 303 hastada tek bir bölmenin sonucu şansa bağlıdır. 10 tekrar 50 dış katman verir ve ortalamayı kararlı yapar. Katmanlar arası std 0,04-0,07 aralığındadır, bu yüzden tek bölme güvenilmezdi. Bedel olarak tekrarlı katmanlar bağımsız olmadığından Nadeau-Bengio düzeltmeli test kullanılır (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/karsilastirma/ozet.md`).

**S6: Neden dengeli doğruluk ile seçim yaptınız?**
C: Sınıflar tam eşit değildir (taban doğruluğu 0,5413). Dengeli doğruluk hasta yakalama ile sağlıklıyı doğru bırakmayı eşit tartar ve tabanı 0,5000'e indirir. Aynı ölçüt tüm modellerde kullanıldığı için karşılaştırma adildir (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S7: Veri sızıntısını nasıl önlediniz?**
C: Doldurma, ölçekleme, kodlama, özellik seçimi, PCA ve K seçimi bir `Pipeline` içindedir ve her katmanda yalnızca eğitim bölümünde öğrenilir. Test bölümü yalnızca dönüştürülür. Tek hafif istisna "K-Means (K sabit)" sürümüdür, onun için tam sızıntısız "K eğitimde" sürümü de raporlandı: doğruluk 0,7044 ± 0,0591, K sabitte 0,7061 ± 0,0596 (kaynak: `sonuclar/kmeans/ozet.md`).

**S8: Eksik değerleri neden medyanla ve en sık değerle doldurdunuz?**
C: Eksik değer azdır (ca ve thal sütunlarında birkaç kayıt). Medyan sürekli sütunlarda uç değerlerden az etkilenir. `ca` ve kategorik sütunlarda en sık değer kullanılır, çünkü bunlar tamsayı ya da kategoridir ve medyan kesirli değer üretebilir. Dolduruculara yalnızca eğitim bölümünden bakılır (kaynak: `kaynak/veri.py` başlık açıklaması).

**S9: K-NN için ölçekleme neden şart?**
C: K-NN mesafeye dayanır, ölçeksiz sütunlardan büyük sayılı olanlar (chol gibi) mesafeye hâkim olur. Ölçeksiz doğruluk 0,8215'ten 0,6404'e, duyarlılık 0,7936'dan 0,5565'e düştü (K=5, one-hot, p<0,0001) (kaynak: `sonuclar/knn/olcekleme_tablo.csv`, `sonuclar/knn/ozet.md`).

**S10: One-hot ve ordinal kodlamadan hangisi daha iyi?**
C: Net bir üstünlük yok. İç içe CV'de 25 katmanda one-hot, 25 katmanda ordinal seçildi. Ordinal eksi one-hot doğruluk farkı 8 yapılandırmada -0,0218 ile +0,0069 arasında değişti, yani sonuç tutarsız. K-NN nihai yapılandırmasında one-hot, aynı tekrarlı CV'de en yüksek dengeli doğruluğu verdiği için çıktı: one-hot 0,8322, en iyi ordinal yapılandırma (K=15) 0,8305 (kaynak: `defterler/02_knn.ipynb`, nihai yapılandırma hücresi). Fark küçüktür. Ordinal kodlamanın sırasız kategorilere yapay sıra dayatması yalnızca ek ilkesel bir nottur, seçim kuralı değildir (kaynak: `sonuclar/knn/ozet.md`). LR, SVM ve RF nihai yapılandırmaları da aynı yolla, aynı ölçütle seçilir.

**S11: Panelde K=17, iç içe CV'de başka K'lar seçilmiş. Çelişki yok mu?**
C: Yok. Panel modeli tüm veride tekrarlı CV ile seçilmiş tek yapılandırmadır ve iyimserdir. Başarı kestirimi iç içe CV'den gelir, orada katman başına 15 farklı K seçildi (3-20, medyan 12,0), 17 hiç çıkmadı. Ölçülen "K seçme yöntemi"dir, tek bir K değildir (kaynak: `sonuclar/knn/ozet.md`).

**S12: K eğrisi neden önemli, K'yı hassas ayarlamak gerekir mi?**
C: Bu veride gerekmez. K=5-40 arasında (uniform, one-hot, öklid) doğruluk 0,8185-0,8298 aralığında düz kalır. Yalnızca K=1'de belirgin düşüş var (0,7475). Duyarlılık K arttıkça düşer (K=5: 0,7936, K=40: 0,7124) (kaynak: `sonuclar/knn/ozet.md`).

**S13: Çift K'de beraberlik olursa ne olur?**
C: scikit-learn beraberlikte her seferinde sınıf 0'ı ("Hastalık yok") verdi. K=2'de test tahminlerinin 0,2591'inde beraberlik oldu (785 satır), K=16'da 0,0317. Nihai K=17 tek olduğu için 0 beraberlik oluşur. Çift K'de bu, hasta kaçırma yönünde sistematik bir yanlılık yaratabilir (kaynak: `sonuclar/kontrol/ozet.md`).

**S14: Neden Manhattan mesafesi?**
C: İç içe CV'de 34/50 katmanda seçildi (öklid 16/50). K=15 one-hot'ta manhattan 0,8301, öklid 0,8195. Sezgisel neden: kategorik kısımda iki mesafe aynı sayıyı verir (uyuşmayan kategori başına 2 sütunda fark), fark sürekli sütunlarda büyük farkların öklidde karesiyle öne çıkmasından gelebilir. Bu neden ayrıca sınanmadı (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/knn/karsilastirma_tablo.csv`).

**S15: Her K değerini denediniz mi, 17,5 gibi, ya da daha büyük K'lar?**
C: K tam sayıdır, ana ızgarada 1-20 hepsi denendi. Daha büyük K'lar için ızgara 1-40'a genişletildi, doğruluk farkı +0,0056 (p=0,607) çıktı ve ana sonuç değişmedi. Sürekli parametreler (C, alpha, gamma) için her değer denenemez, logaritmik ızgara kullanıldı (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/kontrol/ozet.md`).

**S16: Izgaranın kenarında seçim çıkarsa ne yaparsınız?**
C: Izgarayı genişletiriz. Ana ızgara kenarında seçilme: K-NN 4, LR 13, SVM 25 katman (50'den). Genişletilmiş ızgarada doğruluk farkı K-NN +0,0056, LR 0,0000, SVM +0,0030, hiçbirinde anlamlı değil (kaynak: `sonuclar/kontrol/ozet.md`).

**S17: Random Forest'ta neden 300 ağaç?**
C: 100, 300 ve 500 denendi. 100 ağaç -0,0013 (p=0,898), 500 ağaç +0,0023 (p=0,798) doğruluk farkı verdi, fark gösterilemedi. Süre ise 235, 600 ve 965 saniye olduğu için 300 makul bir orta noktadır (kaynak: `sonuclar/kontrol/ozet.md`).

**S18: K-Means'te neden n_init=20?**
C: n_init=1 ile 20 farklı tohumda 10 farklı inertia ve en küçük ikili ARI 0,7641 çıktı, yani tek başlangıç kararsız. n_init=20'de 4 farklı değer ve en küçük ARI 0,8719. 50'de CV doğruluğu 20 ile aynı (0,7061 ± 0,0596). 20 yeterli, 50 ek kazanç getirmedi (kaynak: `sonuclar/kontrol/ozet.md`).

**S19: K-Means'te K=2 neden seçildi, etikete bakarak mı?**
C: Hayır. K yalnızca iç ölçütlerle (silhouette ana ölçüt) seçildi, etiket kullanılmadı. Silhouette K=2'de 0,2374 ile en yüksektir. K=2'nin iki sınıfla aynı sayı olması gerekçe değildir. Ölçütler tam uyuşmaz (Davies-Bouldin K=10, dirsek K=3 der) (kaynak: `sonuclar/kmeans/ozet.md`).

**S20: K-Means hastalığı iyi ayırt ediyor mu?**
C: Kısmen. ARI 0,1674, tesadüf düzeyinden anlamlı büyük (permütasyon p=0,0005) ama 1'den uzak. Küme 0'da hastalık oranı 0,6894, küme 1'de 0,2807. Tahmin doğruluğu 0,7061, K-NN'den anlamlı düşük (fark -0,1095, Holm p=0,008). Bu bir sonuçtur, eksiklik değil: K-Means etiket için eğitilmedi (kaynak: `sonuclar/kmeans/ozet.md`, `sonuclar/karsilastirma/ozet.md`).

**S21: Neden K-Means yalnızca 5 sürekli sütunla çalışıyor?**
C: K-Means öklid mesafesi kullanır ve ikili (one-hot) sütunlarda ilkesel olarak uygunsuzdur. 25 sütunla ARI 0,3014 ve doğruluk +0,0735 (Holm p=0,039) arttı ama silhouette 0,175'e düştü. Bu karşılaştırma planlı bir kontroldü, tek başına seçim gerekçesi sayılmadı. K-Modes denenmedi (kaynak: `sonuclar/kmeans/ozet.md`).

**S22: Özellik sadeleştirme (boyut laneti) işe yaradı mı?**
C: Kazanç gösterilemedi. K-NN'de en iyi fark +0,0119 (SelectKBest f_classif k=20, Holm p=1,000), PCA n=3 doğruluğu 0,7602'ye düşürdü. K-Means'te PCA farkı -0,0043 (Holm p=1,000). Olası sebep, Cleveland'ın düşük boyutlu olmasıdır (13 ham özellik, one-hot sonrası 25 sütun). Bu açıklama sonuçlarla tutarlıdır ama ayrıca sınanmadı (kaynak: `sonuclar/knn/ozet.md`, `sonuclar/kmeans/ozet.md`, `sonuclar/sentez/ozet.md`).

**S23: Sonuçlar sürüm değişince bozulur mu?**
C: Sürümler `requirements.txt` içinde `==` ile sabittir ve sonucu etkileyen kütüphane varsayılanları kodda açık yazılıdır. Bunları sınayan test `test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit`. Farklı sürümde bir parametre kalkarsa kod ve test sessizce değil, hata vererek bozulur. Örnek: LR `alpha` parametresi eski sürümlerde yoktur (kaynak: `requirements.txt`, `testler/test_modeller.py`).

**S24: Lojistik regresyonda alpha ne demek, C ile ilişkisi nedir?**
C: alpha düzenlileştirme şiddetidir. Büyük alpha katsayıları küçültür ve modeli sadeleştirir. scikit-learn 1.10'da C = 1/alpha. Nihai alpha 10, iç içe CV'de en sık 3 (16 katman), 10 (14) ve 30 (11) seçildi, yani iç CV çoğunlukla güçlü düzenlileştirmeyi seçiyor (kaynak: `kaynak/modeller.py`, `sonuclar/karsilastirma/secilen_parametreler_lr.csv`).

**S25: Duyarlılık hedefi (0,80) neden tutmadı, eşik ayarı kurtarmadı mı?**
C: Hiçbir model hedefi tutturmadı. Varsayılan eşikte duyarlılık LR 0,7777, SVM 0,7669, RF 0,7633, K-NN 0,7476. Eşik yalnızca eğitim bölümünde seçilince bile (K1 kuralı) en yakın RF 0,7956 ± 0,0852, K-NN 0,7792 ± 0,0836. Hedefi tutturmak için test verisine bakılmadı, hiper parametreler bu amaçla ayarlanmadı (kaynak: `sonuclar/hata_analizi/ozet.md`, `sonuclar/karsilastirma/ozet.md`).

**S26: "Fark gösterilemedi" ne demek, modeller eşdeğer mi?**
C: Eşdeğer demek değildir. Test, o büyüklükte farkı görebilecek güçte olmayabilir. K-NN karşısında en küçük görülebilir doğruluk farkı 0,0319 ile 0,0402 arasındadır, gözlenen farklar (0,0138-0,0227) bunun altındadır. Yani küçük gerçek farklar kaçmış olabilir (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S27: Nadeau-Bengio ve Holm düzeltmeleri neden gerekli?**
C: Tekrarlı bölmelerde eğitim kümeleri örtüşür, sıradan t testi sahte anlamlılık üretir. Nadeau-Bengio testi varyansı eğitim ve test büyüklüğü oranıyla (n_test / n_egitim ≈ 60,6 / 242,4) düzeltir. Birden çok karşılaştırma yapıldığında tesadüfen anlamlı çıkma riskini Holm düzeltmesi azaltır (kaynak: `kaynak/degerlendirme.py` `eslestirilmis_t_testi`, `sonuclar/karsilastirma/ozet.md`).

**S28: K-NN'in "eğitim aşaması yok" avantajı ölçüldü mü?**
C: Süre farkı olarak ölçülemedi. Fit süresi: çoğunluk tabanı 16,0 ms, K-NN 16,2 ms. Fark büyük ölçüde ön işlemedir. Süreler makineye ve çalıştırmaya göre değişir, hız avantajı iddia edilmez (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S29: K-NN'in avantajı nedir, madem doğrulukta önde değil?**
C: Savunulabilir avantaj niteliksel: tahmin gerçek benzer hastalarla gösterilebilir (örnek hastada K=17 komşunun 17'si "Hastalık var", en yakın mesafe 2,067, en uzak 7,467). Anlaşılırlık sayıyla ölçülmedi. Model boyutu K-NN lehine değildir: K-NN 6292 değer saklar, LR 26 (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S30: Küçük veride K-NN avantajlı mı?**
C: Gösterilemedi. Eğitim bölümünün %30'unda (yaklaşık 72 satır) doğruluk: LR 0,8268, SVM 0,8172, RF 0,8159, K-NN 0,8139. Hiçbir fark Holm sonrası anlamlı değil. Dört modelde de doğruluk kaybı en çok 0,0171 olduğundan bu aralıkta eğriler düze yakındır (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S31: Nihai yapılandırmayı tüm veride seçmek hile değil mi?**
C: Başarı kestirimi olarak kullanılsaydı olurdu. Bu yüzden nihai yapılandırmaların sayıları "iyimser, başarı kestirimi değildir" diye etiketlenir (K-NN 0,8370, LR 0,8528, SVM 0,8522, RF 0,8397). Başarı iddiası yalnızca iç içe CV sonuçlarına dayanır. Nihai yapılandırma yalnızca panelde tahmin göstermek içindir (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S32: Çoğunluk tabanının AUC'si neden tam 0,5?**
C: Her hastaya aynı olasılığı verdiği için sıralama bilgisi yoktur. Doğruluk 0,5413 ± 0,0053, duyarlılık 0,0000, özgüllük 1,0000 olur (kaynak: `sonuclar/karsilastirma/ozet.md`).

**S33: SVM'de neden olasılık yok, AUC nasıl hesaplandı?**
C: `probability` seçeneği scikit-learn 1.9'dan beri kullanımdan kalktı. AUC yalnızca sıralamaya bakar, bu yüzden `decision_function` skoru yeterlidir. SVM için varsayılan eşik olasılık değil karar fonksiyonunda 0'dır (kaynak: `kaynak/modeller.py`, `sonuclar/hata_analizi/ozet.md`).

**S34: Dış doğrulama yapıldı mı?**
C: Hayır. Yalnızca Cleveland kullanıldı, Macaristan, İsviçre ya da VA verisiyle test edilmedi. Sonuçlar başka hasta topluluklarına genellenemez (kaynak: `sonuclar/sentez/ozet.md`).

**S35: Panel ve örnek raporlar gerçek hasta mı?**
C: Hayır. Örnek raporlar sentetik ve kurgusaldır. Panel yalnızca tahmin gösteren bir eğitim aracıdır ve klinik karar için kullanılamaz. Eğitim amaçlıdır, doktor yerine geçmez (kaynak: `sonuclar/sentez/ozet.md`, `README.md`).

**S36: Sonuçları tekrar üretmek ne kadar sürer?**
C: Kontrol deneyleri defterinin toplam süresi 84,4 dakikadır (5061,8 saniye), 14 paralel işle (`N_IS=14`). RF ağaç sayısı denemesi tek başına 100, 300 ve 500 ağaç için sırayla yaklaşık 235, 600 ve 965 saniye sürdü (kaynak: `sonuclar/kontrol/sure.csv`, `sonuclar/kontrol/ozet.md`).

**S37: Modeller aynı hastalarda mı yanılıyor?**
C: Evet büyük ölçüde. Dört modelin hepsinde çoğunlukla yanlış sınıflanan 39 hasta var (28 kaçan, 11 yanlış alarm). Çiftlerin Jaccard benzerliği 0,71-0,80. Model değiştirmek bu hastaları büyük ölçüde kurtarmaz. Analiz betimleyicidir, aynı hasta 10 tekrarda yinelendiği için gözlemler bağımsız değildir (kaynak: `sonuclar/sentez/ozet.md`, `sonuclar/hata_analizi/ozet.md`).

---

## 8. Kod haritası

### 8.1 Okuma sırası

1. `kaynak/veri.py`: indirme ve doğrulama, `yukle_veri` (X: 13 özellik, y: 0/1), `onisleme_hatti` (sızıntısız ön işleme), `kmeans_icin_hat` (yalnızca 5 sürekli sütun).
2. `kaynak/knn.py`: `knn_hatti` (ön işleme + isteğe bağlı SelectKBest ya da PCA + K-NN), `SECILEN_PARAMETRELER`, `en_iyi_knn_modeli`.
3. `kaynak/kmeans.py`: `kmeans_hatti`, `KumeEtiketSiniflandirici` (kümele, her kümeye eğitim çoğunluk etiketi ata), `ic_olcut_tablosu`, `dis_olcutler`, `tohum_kararliligi`, `bootstrap_kararliligi`.
4. `kaynak/modeller.py`: `taban_hatti`, `lr_hatti`, `svm_hatti`, `rf_hatti`, `IZGARALAR`, `en_iyi_model`, `model_kur`.
5. `kaynak/degerlendirme.py`: `TOHUM`, `CV_KAT`, `CV_TEKRAR`, `IC_KAT`, `capraz_dogrula`, `ic_ice_capraz_dogrula`, `metrikler`, `eslestirilmis_t_testi`, eşik ve hata analizi işlevleri, sentez tabloları (`python -m kaynak.degerlendirme`).
6. `panel/`: `app.py` (giriş noktası, tahmin ve en yakın komşular sayfası), `tema.py` (açık ve koyu tema, CSS ve HTML bileşenleri), `veriler.py` (veri, modeller ve CV tablosu, önbellekli), `pdf_oku.py` (yalnızca projenin kendi rapor şablonunu okur), `ornek_rapor_uret.py` (sentetik örnek raporlar).
7. `testler/`: modül başına bir dosya (`test_veri.py`, `test_knn.py`, `test_kmeans.py`, `test_modeller.py`, `test_degerlendirme.py`, `test_panel.py`) ve `conftest.py`. Çalıştırma: `python -m pytest testler`.

### 8.2 Defterler ve ürettikleri klasörler

| Defter | Ne yapar | Yazdığı klasör |
|---|---|---|
| `defterler/01_veri_kesfi.ipynb` | Veri keşfi, dağılımlar, korelasyon | `sonuclar/sekiller/` |
| `defterler/02_knn.ipynb` | K-NN iç içe CV, sadeleştirme, ölçekleme, K eğrisi | `sonuclar/knn/` |
| `defterler/03_kmeans.ipynb` | K-Means K seçimi, dış doğrulama, kararlılık, PCA | `sonuclar/kmeans/` |
| `defterler/04_model_karsilastirma.ipynb` | LR, SVM, RF, taban ile karşılaştırma, istatistiksel testler, süreler | `sonuclar/karsilastirma/` (K-NN ve K-Means tablolarını `sonuclar/knn/` ve `sonuclar/kmeans/` altından yalnızca okur) |
| `defterler/05_hata_analizi.ipynb` | Eşik analizi, hata ortüşmesi, kalibrasyon, komşu analizi | `sonuclar/hata_analizi/` (seçilen parametre günlüklerini okur) |
| `defterler/06_kontrol_deneyleri.ipynb` | Genişletilmiş ızgara, tohum, RF ağaç sayısı, n_init, çift K beraberliği | `sonuclar/kontrol/` |
| `python -m kaynak.degerlendirme` | Artı/eksi sentez tabloları | `sonuclar/sentez/` |

### 8.3 Sık komutlar

```
python -m kaynak.veri                 # ham veriyi indir ve doğrula
python -m pytest testler              # testler
streamlit run panel/app.py            # panel
```

---

## 9. Kanıt nerede?

Bu belgedeki iddiaların hangi testle ya da hangi sonuç dosyasıyla desteklendiği aşağıdadır. Test komutları proje kökünden çalıştırılır. Sonuç dosyası satırlarında komut dosyanın ilk satırlarını okur, dosyayı yeniden üretmek için ilgili defter (`defterler/06_kontrol_deneyleri.ipynb`) `jupyter nbconvert --to notebook --execute --inplace` ile çalıştırılır (RF ağaç deneyi nedeniyle uzun sürer).

| İddia | Kanıt dosyası | Test adı ya da sonuç dosyası | Çalıştırma komutu |
|---|---|---|---|
| Sızıntı yok: doldurucu ve ölçekleyici yalnızca eğitimde öğrenir | `testler/test_veri.py` | `test_egitim_istatistikleri_kullanilir` | `.venv/bin/python -m pytest testler -k test_egitim_istatistikleri_kullanilir -v` |
| Sızıntı yok: ön işleme ve model dış katmanın yalnızca eğitim bölümünde fit edilir | `testler/test_degerlendirme.py`, `testler/test_modeller.py` | `test_egitim_test_ayrik_fit_yalnizca_egitimde`, `test_on_isleme_ve_model_yalniz_egitim_bolumunda_ogrenir` | `.venv/bin/python -m pytest testler -k "test_egitim_test_ayrik_fit_yalnizca_egitimde or test_on_isleme_ve_model_yalniz_egitim_bolumunda_ogrenir" -v` |
| K iç CV ile seçilir, dış test bölümü seçime girmez | `testler/test_degerlendirme.py` | `test_ic_ice_secim_dis_test_bolumune_bakmaz` | `.venv/bin/python -m pytest testler -k test_ic_ice_secim_dis_test_bolumune_bakmaz -v` |
| K-Means'te K yalnızca eğitim bölümünden seçilir | `testler/test_kmeans.py` | `test_ic_secilen_k_egitimden` | `.venv/bin/python -m pytest testler -k test_ic_secilen_k_egitimden -v` |
| Sonucu etkileyen varsayılanlar kodda açık yazılıdır | `testler/test_modeller.py` | `test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit` | `.venv/bin/python -m pytest testler -k test_hatlarin_sonucu_etkileyen_varsayilanlari_acik_ve_sabit -v` |
| Tohum sabit, sonuç tekrar üretilebilir | `testler/test_degerlendirme.py`, `testler/test_knn.py`, `testler/test_kmeans.py`, `testler/test_modeller.py` | `test_katmanlar_ayni_tohum_ayni_bolme`, `test_tohum_sabit_ayni_cagri_ayni_sonuc`, `test_tohum_sabit_ayni_sonuc`, `test_tohum_sabit` | `.venv/bin/python -m pytest testler -k "test_katmanlar_ayni_tohum_ayni_bolme or test_tohum_sabit" -v` |
| Dış test bozulunca eşik, nihai model skorları ve LR katsayıları değişmez | `testler/test_degerlendirme.py` | `test_dis_test_bozulunca_esik_ve_model_degismez` | `.venv/bin/python -m pytest testler -k test_dis_test_bozulunca_esik_ve_model_degismez -v` |
| Izgara genişletme ana sonucu değiştirmedi | `defterler/06_kontrol_deneyleri.ipynb`, `sonuclar/kontrol/ozet.md` (bölüm 1) | `sonuclar/kontrol/izgara_genis_ozet.csv` | `head -5 sonuclar/kontrol/izgara_genis_ozet.csv` |
| Tohum kontrolü: 0, 1, 2 ve 42 arasında etiket değişmedi | `defterler/06_kontrol_deneyleri.ipynb`, `sonuclar/kontrol/ozet.md` (bölüm 2) | `sonuclar/kontrol/tohum_tablo.csv` | `head -5 sonuclar/kontrol/tohum_tablo.csv` |
| RF ağaç sayısı 100, 300, 500 arasında fark gösterilemedi | `defterler/06_kontrol_deneyleri.ipynb`, `sonuclar/kontrol/ozet.md` (bölüm 3.1) | `sonuclar/kontrol/rf_agac_tablo.csv` | `cat sonuclar/kontrol/rf_agac_tablo.csv` |
| K-Means `n_init` kararlılığı ve CV doğruluğu | `defterler/06_kontrol_deneyleri.ipynb`, `sonuclar/kontrol/ozet.md` (bölüm 3.2) | `sonuclar/kontrol/kmeans_ninit_tablo.csv` | `cat sonuclar/kontrol/kmeans_ninit_tablo.csv` |
| Çift K'de beraberlik oranı ve yönü | `defterler/06_kontrol_deneyleri.ipynb`, `sonuclar/kontrol/ozet.md` (bölüm 3.3) | `sonuclar/kontrol/knn_beraberlik_tablo.csv` | `cat sonuclar/kontrol/knn_beraberlik_tablo.csv` |
| K-NN nihai K=17, uniform, manhattan, one-hot nerede hesaplandı | `defterler/02_knn.ipynb` (nihai yapılandırma hücresi, `assert nihai == SECILEN_PARAMETRELER`), `sonuclar/knn/ozet.md` | `sonuclar/knn/secilen_parametreler.csv` (iç içe CV seçim dağılımı) | `grep -n "Nihai yapılandırma" sonuclar/knn/ozet.md` |
| K-Means K=2 ve `surekli` özellik kümesi nerede hesaplandı | `defterler/03_kmeans.ipynb` (`assert K_SEC == SECILEN_PARAMETRELER["k"]`), `sonuclar/kmeans/ozet.md` | `sonuclar/kmeans/k_secimi_tablo.csv`, `sonuclar/kmeans/sadelestirme_tablo.csv` | `head -4 sonuclar/kmeans/k_secimi_tablo.csv` |
| LR alpha=10, SVM C=1 ve gamma=0,01, RF derinlik 3 nerede hesaplandı | `defterler/04_model_karsilastirma.ipynb` (nihai yapılandırma hücresi), `sonuclar/karsilastirma/ozet.md` | `testler/test_modeller.py` `test_secilen_parametreler_izgara_icinde` (değerler ızgara içinde) | `.venv/bin/python -m pytest testler -k test_secilen_parametreler_izgara_icinde -v` |


> **Eğitim amaçlıdır, doktor yerine geçmez.**
