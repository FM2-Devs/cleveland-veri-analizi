# K-NN özeti (Cleveland, Hastalık var = 1)

> Eğitim amaçlıdır, doktor yerine geçmez.

## Ana sonuç: iç içe çapraz doğrulama (5x10 dış, 5 kat iç, tohum 42)

Izgara: K = 1..20, ağırlık (uniform/distance), metrik (öklid/manhattan), kodlama (one-hot/ordinal); iç skor: dengeli doğruluk. Ortalama ± std (50 dış katman).

| Ölçüt | Ortalama ± std |
|---|---|
| Doğruluk | 0,8156 ± 0,0437 |
| Duyarlılık (Hastalık var) | 0,7476 ± 0,0676 |
| Özgüllük | 0,8733 ± 0,0572 |
| Kesinlik | 0,8372 ± 0,0663 |
| F1 | 0,7875 ± 0,0520 |
| Dengeli doğruluk | 0,8105 ± 0,0442 |
| ROC AUC | 0,8901 ± 0,0373 |

Çoğunluk tabanı: 0,5413. Ayarsız referans (k=5, one-hot, öklid): doğruluk 0,8215 ± 0,0353, duyarlılık 0,7936 ± 0,0729.
Hedef (doğruluk >= 0,80 ve duyarlılık >= 0,80): doğruluk sağlandı (0,8156), duyarlılık sağlanmadı (0,7476).

## Seçilen parametrelerin dağılımı (50 dış katman)

- K: {3: 1, 5: 7, 7: 5, 8: 5, 9: 1, 10: 1, 11: 4, 12: 2, 13: 3, 14: 4, 15: 2, 16: 7, 18: 2, 19: 2, 20: 4} (medyan 12,0, aralık 3-20)
- ağırlık: {'uniform': 25, 'distance': 25}
- metrik: {'manhattan': 34, 'euclidean': 16}
- kodlama: {'onehot': 25, 'ordinal': 25}
- farklı tam yapılandırma sayısı: 35

Nihai yapılandırma (`SECILEN_PARAMETRELER`, tüm veride tekrarlı 5x10 CV ile seçildi, performans kestirimi değildir): {'k': 17, 'agirlik': 'uniform', 'metrik': 'manhattan', 'kodlama': 'onehot'}.

## Sadeleştirme kontrolü (k=5, one-hot; 25 sütuna karşı)

| Yöntem | Doğruluk | Duyarlılık | Fark (doğruluk) | p (NB) | p (Holm) |
|---|---|---|---|---|---|
| tam (25 sütun) | 0,8215 ± 0,0353 | 0,7936 ± 0,0729 | - | - | - |
| SelectKBest f_classif k=5 | 0,7977 ± 0,0563 | 0,7351 ± 0,0753 | -0,0237 | 0,379 | 1,000 |
| SelectKBest f_classif k=8 | 0,8119 ± 0,0444 | 0,7475 ± 0,0706 | -0,0096 | 0,642 | 1,000 |
| SelectKBest f_classif k=10 | 0,8093 ± 0,0450 | 0,7484 ± 0,0774 | -0,0122 | 0,561 | 1,000 |
| SelectKBest f_classif k=15 | 0,8215 ± 0,0388 | 0,7921 ± 0,0712 | -0,0000 | 0,999 | 1,000 |
| SelectKBest f_classif k=20 | 0,8334 ± 0,0392 | 0,8016 ± 0,0764 | +0,0119 | 0,439 | 1,000 |
| SelectKBest mutual_info k=8 | 0,8175 ± 0,0422 | 0,7562 ± 0,0682 | -0,0040 | 0,855 | 1,000 |
| SelectKBest mutual_info k=15 | 0,8172 ± 0,0430 | 0,7820 ± 0,0790 | -0,0043 | 0,835 | 1,000 |
| PCA n=3 | 0,7602 ± 0,0421 | 0,7088 ± 0,0749 | -0,0613 | 0,007 | 0,100 |
| PCA n=5 | 0,8056 ± 0,0337 | 0,7484 ± 0,0687 | -0,0158 | 0,408 | 1,000 |
| PCA n=8 | 0,8195 ± 0,0390 | 0,7583 ± 0,0611 | -0,0020 | 0,911 | 1,000 |
| PCA n=10 | 0,8198 ± 0,0372 | 0,7568 ± 0,0612 | -0,0017 | 0,898 | 1,000 |
| PCA n=15 | 0,8278 ± 0,0368 | 0,7937 ± 0,0719 | +0,0063 | 0,530 | 1,000 |
| PCA n=20 | 0,8215 ± 0,0353 | 0,7936 ± 0,0729 | +0,0000 | 1,000 | 1,000 |
| PCA n=25 | 0,8215 ± 0,0353 | 0,7936 ± 0,0729 | +0,0000 | 1,000 | 1,000 |

p değerleri Nadeau-Bengio düzeltmeli eşleştirilmiş testten; Holm, 14 karşılaştırma içindir.

Ana sadeleştirme sonucu bu ayarsız tabana dayanır: hiçbir sadeleştirme tam sürümden anlamlı biçimde iyi değildir (en iyi doğruluk farkı +0,0119, p=0,439, SelectKBest f_classif k=20); sadeleştirmeden kazanç gösterilemedi.
Seçilen yapılandırmayla yapılan ikinci karşılaştırma (`sadelestirme_tablo.csv`, `uyari` sütunu) iyimserdir: yapılandırma aynı katmanlarda seçildi ve tam özellikli tabanın lehine yanlıdır; başarı kestirimi olarak kullanılmamalıdır.

## K-NN başarı kestirimi

K-NN'in tarafsız başarı kestirimi yalnızca iç içe CV sonucudur: doğruluk 0,8156 ± 0,0437, duyarlılık 0,7476 ± 0,0676. Test verisiyle seçilmiş sayılar (seçilen yapılandırmanın aynı katmanlardaki 0,8370 doğruluk / 0,7734 duyarlılığı, K eğrisinin en yüksek noktaları) iyimserdir ve başarı olarak raporlanmamalıdır.

## Duyarlılık hedefi için gerekçe

Duyarlılık 0,7476 ile hedefin (0,80) altındadır; özgüllük 0,8733 ± 0,0572. Model hastayı kaçırmaya, sağlıklıyı hasta saymaktan daha yatkındır. ROC AUC 0,8901 ± 0,0373; sıralama yeteneği iyidir, bu nedenle sabit 0,5 eşiği duyarlılığı sınırlıyor olabilir, ancak bu henüz sınanmadı. Hedefi tutturmak için test verisine bakılmadı, hiperparametreler bu amaçla ayarlanmadı.

## G paketine devir notu

- Eşik analizi gerekiyor: `predict_proba` üzerinde duyarlılık-özgüllük ödünleşimi; eşiğin, iç döngüde (eğitim katmanında) seçilmesi gerekir, test katmanında değil.
- K-NN olasılıkları 1/K'nın katlarıdır (K=17 için 18 farklı değer); eşik çözünürlüğü K ile sınırlıdır ve bağlı olasılıklar oluşabilir.
- Hata analizi için dış katman tahminleri aynı 5x10 katmanlardadır (`ic_ice_tablo.csv`, `tekrar, kat`); karşılaştırmada aynı dış katmanlar kullanılmalıdır.
- Seçilen yapılandırma kararsızdır (50 dış katmanda 35 farklı yapılandırma); nihai `SECILEN_PARAMETRELER` yalnızca dağıtım içindir.

## K-NN: artılar ve eksiler (bu çalışmadaki bulgulara göre)


**Artılar**
1. *Basit ve rekabetçi.* İç içe CV doğruluğu 0,8156 ± 0,0437, çoğunluk tabanı 0,5413'ün yaklaşık 0,27 üstünde; ROC AUC 0,8901 ± 0,0373; özgüllük 0,8733, kesinlik 0,8372.
2. *Yorumlanabilir.* Her tahmin gerçek komşu kayıtlarla açıklanabilir: örnek hastada K=17 komşunun hepsi "Hastalık var" idi (en yakın mesafe 2,067, en uzak 7,467) ve model P=1,0 verdi.
3. *Eğitimi neredeyse yok.* Fit ve tahmin süreleri milisaniye düzeyindedir (242 eğitim satırı, ön işleme dahil; 61 satırın tahmini satır başına yaklaşık 0,1 ms; bu çalıştırmadaki ölçüm yukarıdaki süre çıktısındadır); süreler makineye ve çalıştırmaya göre değişir.
4. *K'ya dayanıklı düzlük.* K=5-40 arasında (uniform) doğruluk 0,8185-0,8298 aralığında kalır (K=20: 0,8238, K=40: 0,8198); K=1 hariç belirgin bir çöküş yoktur.
5. *Sadeleştirmeden kazanç gösterilemedi.* 14 sadeleştirilmiş sürümün hiçbiri 25 sütunlu tam sürümden anlamlı biçimde iyi değil (en iyi fark +0,0119, p=0,439).

**Eksiler**
1. *Ölçeklemeye çok duyarlı.* Ölçeksiz doğruluk 0,8215'ten 0,6404'e, duyarlılık 0,7936'dan 0,5565'e düşer (p<0,0001).
2. *K'ya (aşırı uçlarda) duyarlı.* K=1 doğruluğu 0,7475; K arttıkça duyarlılık düşer (K=5: 0,7936, K=40 uniform: 0,7124).
3. *Kodlamaya duyarlı ve tutarsız.* Ordinal - one-hot doğruluk farkı 8 yapılandırmada -0,0218 ile +0,0069 arasında; K=5 öklidde ordinal 0,8019, one-hot 0,8215.
4. *Hiperparametre seçimi kararsız.* 50 dış katmanda 35 farklı tam yapılandırma seçildi; ayarlama ayarsız k=5'e kazanç getirmedi (0,8156 ve 0,8215, p=0,771).
5. *Duyarlılık hedefi tutmuyor.* 0,7476 ± 0,0676 (hedef 0,80); 50 katmanın yalnızca 8'inde >= 0,80. Asimetri (özgüllük 0,8733) sabit 0,5 eşiğinden ve oylama yapısından kaynaklanıyor olabilir; bu henüz sınanmadı, eşik analizi G paketine bırakıldı.
6. *Tahmin maliyeti eğitim kümesi boyutuyla büyür.* Model tüm eğitim kayıtlarını saklar ve her tahminde mesafe hesaplar. Bu çalışmadaki küçük veride maliyet önemsizdir (yukarıdaki ölçümler); büyük veriye ölçeklenme burada ölçülmedi, yalnızca yöntemin yapısından bilinir.
7. *Küçük veri ve katman gürültüsü.* Katmanlar arası std 0,04-0,07; 303 kayıtta K-NN ayarları arasındaki küçük farklar gürültü içindedir.

> Eğitim amaçlıdır, doktor yerine geçmez.
