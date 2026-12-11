# K-Means özeti (Cleveland, Hastalık var = 1)

> Eğitim amaçlıdır, doktor yerine geçmez.

K-Means etiketsiz kümelemedir; etiket yalnızca dış doğrulamada ve "küme -> etiket" tahmin deneyinde (eğitim katmanında öğrenilerek) kullanıldı. Tohum 42, n_init 20.

## K seçimi (yalnızca iç ölçütler, etiket kullanılmadı)

| k | inertia | silhouette | davies_bouldin | calinski_harabasz | bootstrap_ari_ort_30tekrar |
|---|---|---|---|---|---|
| 2 | 1142,0675 | 0,2374 | 1,6418 | 98,289 | 0,8686 |
| 3 | 981,2754 | 0,2287 | 1,6105 | 81,5864 | 0,6736 |
| 4 | 875,5766 | 0,2005 | 1,5283 | 72,7854 | 0,6109 |
| 5 | 787,4151 | 0,2055 | 1,4214 | 68,8393 | 0,6182 |
| 6 | 726,2916 | 0,1959 | 1,4635 | 64,5048 | 0,506 |
| 7 | 683,6612 | 0,1622 | 1,4395 | 59,9898 | 0,454 |
| 8 | 639,6286 | 0,1714 | 1,4403 | 57,6751 | 0,464 |
| 9 | 610,43 | 0,163 | 1,4571 | 54,4582 | 0,4869 |
| 10 | 574,7467 | 0,1765 | 1,3894 | 53,2591 | 0,524 |

Kural: ana ölçüt silhouette. En iyi K: silhouette 2, Calinski-Harabasz 2, Davies-Bouldin 10, bootstrap kararlılığı 2, dirsek 3. **Seçilen K = 2** (`SECILEN_PARAMETRELER`). Silhouette 0,162-0,237: belirgin küme yapısı yok (0,25 ve altı). Ölçütler tam uyuşmuyor. K=2 etiketten değil, iç ölçütten (silhouette) seçildi; iki-sınıf varsayımıyla aynı sayıya denk gelmesi seçim gerekçesi değildir.

## Etiketle örtüşme (dış doğrulama)

| yapilandirma | ari | nmi | homojenlik | tamlik | saflik | perm_ari_ort | perm_p |
|---|---|---|---|---|---|---|---|
| K=2 (iç ölçütlerle seçilen; aynı zamanda iki-sınıf varsayımı) | 0,1674 | 0,1234 | 0,123 | 0,1238 | 0,7063 | -0,0001 | 0,0005 |

Permütasyon tabanı 2000 karıştırma; ARI = 0 tesadüf düzeyidir. Küme x etiket (K=2):

| kume | Hastalık var | Hastalık yok | n | hastalik_orani |
|---|---|---|---|---|
| 0 | 91 | 41 | 132 | 0,6894 |
| 1 | 48 | 123 | 171 | 0,2807 |

Yorum: ARI tesadüf tabanından anlamlı büyüktür ama 1'den uzaktır; K-Means etiketsiz bir yapı bulur, bu yapı hastalık etiketiyle yalnızca kısmen örtüşür. Bu bir bulgudur.

## Kararlılık

| k | tohum_inertia_ort | tohum_inertia_std | tohum_inertia_min | tohum_inertia_max | tohum_ikili_ari_ort | tohum_ikili_ari_min | bootstrap_ari_ort_100tekrar | bootstrap_ari_std_100tekrar | bootstrap_ari_min_100tekrar |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1142,4007 | 0,2844 | 1142,047 | 1143,14 | 0,8938 | 0,7641 | 0,8432 | 0,0793 | 0,4829 |
| 3 | 985,8478 | 8,1527 | 981,4061 | 1026,3254 | 0,6482 | 0,2692 | 0,6519 | 0,1984 | 0,2895 |
| 4 | 883,4087 | 10,4438 | 875,1305 | 926,0349 | 0,5899 | 0,2708 | 0,6039 | 0,1209 | 0,3437 |
| 5 | 806,3698 | 17,7396 | 787,3289 | 842,2627 | 0,5422 | 0,2652 | 0,6193 | 0,1546 | 0,2911 |

## Tahmin olarak ölçülen sonuç (5x10 dış katman, K-NN ile aynı katmanlar)

| Ölçüt | K-Means, K sabit (iç ölçütle, etiketsiz) | K-Means, K eğitimde seçilir | K-NN (iç içe CV) | Çoğunluk tabanı |
|---|---|---|---|---|
| dogruluk | 0,7061 ± 0,0596 | 0,7044 ± 0,0591 | 0,8156 ± 0,0437 | 0,5413 ± 0,0053 |
| duyarlilik | 0,6587 ± 0,0878 | 0,6543 ± 0,0904 | 0,7476 ± 0,0676 | 0,0000 ± 0,0000 |
| ozgulluk | 0,7462 ± 0,0711 | 0,7469 ± 0,0723 | 0,8733 ± 0,0572 | 1,0000 ± 0,0000 |
| kesinlik | 0,6897 ± 0,0705 | 0,6891 ± 0,0704 | 0,8372 ± 0,0663 | 0,0000 ± 0,0000 |
| f1 | 0,6715 ± 0,0708 | 0,6685 ± 0,0713 | 0,7875 ± 0,0520 | 0,0000 ± 0,0000 |
| dengeli_dogruluk | 0,7025 ± 0,0603 | 0,7006 ± 0,0599 | 0,8105 ± 0,0442 | 0,5000 ± 0,0000 |
| roc_auc | 0,7025 ± 0,0603 | 0,7032 ± 0,0612 | 0,8901 ± 0,0373 | 0,5000 ± 0,0000 |

"K sabit" sürümünde K tüm verinin etiketsiz özelliklerinden seçildi (etiket kullanılmadı; test katmanı özellikleri K seçimine girdi, hafif geçişli etki). "K eğitimde seçilir" tam sızıntısızdır; katman başına seçilen K: K=2: 48/50, K=3: 2/50. Birincil CSV: `ic_ice_tablo.csv` (K sabit); diğeri `ic_ice_tablo_k_egitimde.csv`.

| K-Means sürümü | rakip | ölçüt | fark (K-Means - rakip) | t | p (Nadeau-Bengio) |
|---|---|---|---|---|---|
| K sabit | K-NN | dogruluk | -0,1095 | -3,2491 | 0,0021 |
| K sabit | K-NN | dengeli_dogruluk | -0,1080 | -3,1507 | 0,0028 |
| K sabit | K-NN | duyarlilik | -0,0889 | -1,7663 | 0,0836 |
| K sabit | çoğunluk tabanı | dogruluk | 0,1648 | 5,3872 | 0,0000 |
| K sabit | çoğunluk tabanı | dengeli_dogruluk | 0,2025 | 6,4618 | 0,0000 |
| K sabit | çoğunluk tabanı | duyarlilik | 0,6587 | 14,4386 | 0,0000 |
| K eğitimde seçilir | K-NN | dogruluk | -0,1111 | -3,4186 | 0,0013 |
| K eğitimde seçilir | K-NN | dengeli_dogruluk | -0,1099 | -3,3399 | 0,0016 |
| K eğitimde seçilir | K-NN | duyarlilik | -0,0934 | -1,9172 | 0,0611 |
| K eğitimde seçilir | çoğunluk tabanı | dogruluk | 0,1632 | 5,3617 | 0,0000 |
| K eğitimde seçilir | çoğunluk tabanı | dengeli_dogruluk | 0,2006 | 6,4486 | 0,0000 |
| K eğitimde seçilir | çoğunluk tabanı | duyarlilik | 0,6543 | 13,9251 | 0,0000 |

## Sadeleştirme / PCA kontrolü (K=2 sabit)

| yapilandirma | sutun_sayisi | ari | nmi | tahmin_dogruluk | dogruluk_fark_ana | p_NB | p_Holm |
|---|---|---|---|---|---|---|---|
| 5 sürekli (ana) | 5 | 0,1674 | 0,1234 | 0,7061 | - | - | - |
| tüm 25 sütun (one-hot) | 25 | 0,3014 | 0,2291 | 0,7796 | 0,0735 | 0,0128 | 0,0385 |
| PCA n=2 (5 sürekli) | 2 | 0,1567 | 0,1154 | 0,7018 | -0,0043 | 0,5600 | 1,0000 |
| PCA n=3 (5 sürekli) | 3 | 0,1567 | 0,1154 | 0,7045 | -0,0016 | 0,7588 | 1,0000 |

PCA (n=2,3) kümeleri ve tahmini anlamlı değiştirmedi (Holm p 1,000 / 1,000; doğruluk farkı -0,0043 / -0,0016): boyut azaltmanın kazancı gösterilemedi. Beklenmedik bulgu: kategorik sütunlar eklenince (25 sütun) etiketle örtüşme ve tahmin doğruluğu arttı (ARI 0,301 > 0,167; doğruluk farkı +0,0735, Holm p=0,039); buna karşılık iç ölçüt düştü (silhouette 0,175 < 0,237; farklı boyutlarda doğrudan karşılaştırılamaz). Yani bu veride özellik sayısını azaltmak değil, kategorik özellikleri tutmak daha fazla etiket bilgisi taşıyor (nedenini bu çalışma ayrıca sınamadı). Bu karşılaştırma önceden planlı bir kontroldü (K ve yapılandırma etiketle aranmadı), ancak 25 sütunlu sürüm K-Means için ilkesel olarak uygunsuzdur (ikili sütunlarda öklid mesafesi); bu nedenle ana yapılandırma 5 sürekli özellik olarak bırakıldı ve 25 sütun sonucu tek başına bir seçim gerekçesi sayılmamalıdır. Testin gücü sınırlıdır (katman std'si ~0,05; 50 örtüşen katman); anlamlı çıkmayan farklar için 'eşdeğer' denemez, 'kanıtlanamadı' denir. İç ölçütler farklı boyutlu uzaylarda doğrudan karşılaştırılamaz. Tek özellik çıkarma sonuçları `ozellik_cikarma_tablo.csv` dosyasında.

## Hedef / örtüşme gerekçesi

K-Means için doğruluk hedefi yoktur. Doğruluk 0,7061 (taban 0,5413, K-NN 0,8156). Hedefi tutturmak için ayar yapılmadı; K etiketle seçilmedi.

## Artılar

- Merkezler özgün birimlerde okunabilir (bölüm d): K=2 kümenin hastalık oranları 0,689, 0,281.
- Etiket kullanmadan, tesadüf düzeyinden anlamlı bir yapı buluyor: ARI 0,167 (permütasyon tabanı -0,000, p=0,0005).
- Tahminde çoğunluk tabanının üstünde: doğruluk 0,706 (taban 0,541), yalnızca K=2 merkezle.
- K=2 bootstrap kararlılığı (100 tekrar) ARI 0,843 ± 0,079 (K=3: 0,652, K=4: 0,604); en düşük örnek 0,483, yani kararlılık mükemmel değil.
- n_init=20 ile tohuma bağlılık küçük: 30 tohumda ikili ARI ortalama 0,943, en düşük 0,860 (n_init=1: ortalama 0,894, en düşük 0,764).

## Eksiler

- Küme yapısı belirgin değil: silhouette 0,237 (0,25 altı), noktaların %5,9 kadarı yanlış kümeye daha yakın (silhouette<0).
- Etiketle örtüşme zayıf/orta: ARI 0,167, saflık 0,706 (taban 0,541); K-NN doğruluğu 0,816 iken K-Means 0,706.
- K baştan gerekir ve ölçütler tam uyuşmuyor: silhouette K=2, CH K=2, Davies-Bouldin K=10, dirsek K=3.
- Girdi seçimine duyarlı: yalnızca sürekli özellikler kullanılıyor (ARI 0,167); kategorik sütunlar eklenince ARI 0,301, doğruluk 0,780 ama silhouette 0,175; ikili sütunlarda öklid mesafesi ilkesel olarak uygunsuzdur (K-Modes / K-Prototypes bu çalışmada denenmedi).
- K=3,4,5'te kararlılık düşük (100 tekrarlı bootstrap ARI 0,652 / 0,604 / 0,619); K=2 dışındaki bölünmeler örneklemeye duyarlı.
- Eğitim bölümünde K seçimi (katman başına: K=2: 48/50, K=3: 2/50) silhouette'a bağlı; ölçütler uyuşmadığı için seçilen K ölçüte bağlıdır.

## Ölçülen ama avantaj / dezavantaj sayılmayan

- Hız: K-Means fit 38,5 ms (n_init=20), predict 2,09 ms; K-NN (k=5) fit 13,6 ms, predict 14,31 ms. K-Means tahmini K-NN'e göre daha hızlıdır, fit'i ise K-NN'den yavaştır; her ikisi de milisaniye düzeyinde olduğundan bu ölçekte önemsizdir. Bu çalışmada hız bir avantaj olarak iddia edilmiyor.
- Aykırı değer duyarlılığı bu veride gözlenmedi: en uç 10 satır çıkarılınca ARI 0,946, rastgele 10 satır çıkarılınca ortalama 0,928 (en düşük 0,855). K-Means'in aykırı değere duyarlı olduğu genel bilgidir, burada doğrulanmadı.

## F paketine devir notu

- Karşılaştırmaya girecek K-Means sonucu: `ic_ice_tablo.csv` (50 satır, `tekrar, kat` K-NN ile aynı; K sabit, etiketsiz seçilmiş). Daha sıkı sürüm: `ic_ice_tablo_k_egitimde.csv`.
- K-Means tahmin olarak denetimli bir model değildir; kümeler etiket için eğitilmedi. AUC küme hastalık oranından gelir (2 küme -> en fazla 2 farklı skor), bu yüzden eşik / sıralama çözünürlüğü çok düşüktür.
- Eşleştirilmiş testler Nadeau-Bengio (n_egitim=242,4; n_test=60,6).
- İP-I için: K-Means'in avantajı doğruluk değil, merkezlerin okunabilirliği; hız avantajı ölçümle desteklenmedi ("Ölçülen ama avantaj / dezavantaj sayılmayan" bölümü); etiketle örtüşmesi sınırlıdır.
