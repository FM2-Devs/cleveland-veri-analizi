# Eşik ve hata analizi özeti (Cleveland, Hastalık var = 1)

> Eğitim amaçlıdır, doktor yerine geçmez.

Bu paket iki soruyu yanıtlar: (1) karar eşiği yalnızca eğitim bölümünde seçilirse Hastalık var duyarlılığı için 0,80 hedefi tutturulabilir mi ve bedeli nedir; (2) modeller hangi hastalarda yanılır. Tüm sayılar 5x10 dış katmanın (50 katman, tohum 42) dış test bölümlerinden gelir; eşik her dış katmanda yalnızca dış eğitim bölümünün iç 5 katlı out-of-fold skorlarından seçilir, hiperparametreler karşılaştırma ve K-NN paketlerinin dış-katman-başı günlüklerinden okunur. **Bu dosyada iyimser (tüm veride seçilmiş yapılandırmayla üretilmiş) sayı yoktur.** Değerler ortalama ± std (50 dış katman), ondalık ayırıcı virgüldür. Hata analizi betimleyicidir.

Eşik kuralları (sonuçtan önce yazılmıştır): **K1** iç out-of-fold duyarlılığı >= 0,80 olan en yüksek eşik; **K2** Youden J; **C1, C2, C5** varsayımsal FN:FP = 1:1, 2:1, 5:1 maliyetini en aza indiren eşik (ağırlıklar varsayımsaldır, gerçek klinik maliyet değildir). Varsayılan eşik: olasılık 0,5 (SVM için karar fonksiyonu 0). K-Means ve çoğunluk tabanı eşik analizinin dışındadır (gerekçe aşağıda).

## Ana sonuç: eşik analizi (dış test)

| Model | Kural | Duyarlılık | Özgüllük | Doğruluk | F1 | Dengeli doğruluk | Eşik ort ± std [min; maks] | Hedefe ulaşan katman (duy >= 0,80) |
|---|---|---|---|---|---|---|---|---|
| Lojistik regresyon | Varsayılan eşik | 0,7777 ± 0,0620 | 0,8891 ± 0,0594 | 0,8379 ± 0,0452 | 0,8147 ± 0,0512 | 0,8334 ± 0,0452 | 0,500 ± 0,000 [0,500; 0,500] | 17/50 |
| SVM | Varsayılan eşik | 0,7669 ± 0,0686 | 0,8989 ± 0,0631 | 0,8383 ± 0,0475 | 0,8128 ± 0,0550 | 0,8329 ± 0,0478 | 0,000 ± 0,000 [0,000; 0,000] | 15/50 |
| Random Forest | Varsayılan eşik | 0,7633 ± 0,0674 | 0,8854 ± 0,0578 | 0,8294 ± 0,0450 | 0,8036 ± 0,0521 | 0,8243 ± 0,0453 | 0,500 ± 0,000 [0,500; 0,500] | 17/50 |
| K-NN | Varsayılan eşik | 0,7476 ± 0,0676 | 0,8733 ± 0,0572 | 0,8156 ± 0,0437 | 0,7875 ± 0,0520 | 0,8105 ± 0,0442 | 0,500 ± 0,000 [0,500; 0,500] | 8/50 |
| Lojistik regresyon | K1 (hedef duyarlılık) | 0,7857 ± 0,0778 | 0,8776 ± 0,0564 | 0,8353 ± 0,0406 | 0,8129 ± 0,0497 | 0,8316 ± 0,0418 | 0,482 ± 0,052 [0,360; 0,586] | 21/50 |
| SVM | K1 (hedef duyarlılık) | 0,7870 ± 0,0857 | 0,8722 ± 0,0615 | 0,8330 ± 0,0428 | 0,8107 ± 0,0531 | 0,8296 ± 0,0444 | -0,100 ± 0,145 [-0,400; 0,163] | 22/50 |
| Random Forest | K1 (hedef duyarlılık) | 0,7956 ± 0,0852 | 0,8599 ± 0,0564 | 0,8304 ± 0,0442 | 0,8100 ± 0,0544 | 0,8277 ± 0,0458 | 0,471 ± 0,037 [0,406; 0,585] | 25/50 |
| K-NN | K1 (hedef duyarlılık) | 0,7792 ± 0,0836 | 0,8447 ± 0,0601 | 0,8146 ± 0,0415 | 0,7926 ± 0,0516 | 0,8120 ± 0,0429 | 0,479 ± 0,092 [0,300; 0,667] | 22/50 |
| Lojistik regresyon | K2 (Youden J) | 0,7712 ± 0,0640 | 0,8976 ± 0,0600 | 0,8396 ± 0,0435 | 0,8149 ± 0,0499 | 0,8344 ± 0,0436 | 0,513 ± 0,033 [0,421; 0,589] | 15/50 |
| SVM | K2 (Youden J) | 0,7676 ± 0,0747 | 0,8922 ± 0,0625 | 0,8350 ± 0,0458 | 0,8094 ± 0,0538 | 0,8299 ± 0,0465 | -0,008 ± 0,079 [-0,229; 0,219] | 16/50 |
| Random Forest | K2 (Youden J) | 0,7640 ± 0,0678 | 0,8915 ± 0,0511 | 0,8330 ± 0,0458 | 0,8070 ± 0,0542 | 0,8278 ± 0,0466 | 0,505 ± 0,026 [0,439; 0,583] | 13/50 |
| K-NN | K2 (Youden J) | 0,7584 ± 0,0709 | 0,8654 ± 0,0631 | 0,8162 ± 0,0460 | 0,7905 ± 0,0536 | 0,8119 ± 0,0463 | 0,526 ± 0,068 [0,320; 0,667] | 11/50 |

Kesinlik ve diğer ölçütler `esik_ozet_tablo.csv` içindedir. Eşik sütunu SVM için karar fonksiyonu ekseninde, diğerleri için olasılık eksenindedir.

**Hedef (dış test duyarlılığı >= 0,80), K1 eşiğiyle ortalamada tutturan model: yok.** Varsayılan eşikte tutturan: yok. K1'e en yakın model Random Forest (duyarlılık 0,7956 ± 0,0852; hedefe fark -0,0044, 25/50 katmanda hedef sağlandı).
Model başına: Lojistik regresyon: varsayılan 0,7777 (17/50 katman) -> K1 0,7857 (21/50 katman), hedeften fark -0,0143 (Holm p=1,000); SVM: varsayılan 0,7669 (15/50 katman) -> K1 0,7870 (22/50 katman), hedeften fark -0,0130 (Holm p=1,000); Random Forest: varsayılan 0,7633 (17/50 katman) -> K1 0,7956 (25/50 katman), hedeften fark -0,0044 (Holm p=1,000); K-NN: varsayılan 0,7476 (8/50 katman) -> K1 0,7792 (22/50 katman), hedeften fark -0,0208 (Holm p=1,000).
Dış test duyarlılığının 0,80 hedefinden farkı Holm sonrası anlamlı olan model: yok. Anlamlı fark yoksa bu «hedef tutuyor» anlamına gelmez: ortalama hedefin altındaysa hedef tutturulmamıştır, test yalnızca hedeften farkı gösterememiştir (en küçük görülebilir fark ~ 0,081-0,089).
İç out-of-fold duyarlılık (eşik bu skorlardan seçilir) / dış test duyarlılığı: Lojistik regresyon 0,8022 / 0,7857; SVM 0,8022 / 0,7870; Random Forest 0,8022 / 0,7956; K-NN 0,8101 / 0,7792. Dört modelde de dış test duyarlılığı iç değerin altındadır: eşik iç skorlarda hedefi tutturur, dış testte aynen tutmaz (olası nedenler: eşiğin iç skorlara uyarlanması ve iç modellerin daha küçük eğitim bölümü; ayrıştırılmadı).
**Bedel (K1, varsayılan eşiğe göre).** Duyarlılık farkı +0,0080 ile +0,0324 arasındadır; özgüllük farkı -0,0286 ile -0,0116; doğruluk farkı -0,0053 ile +0,0010. Holm sonrası anlamlı fark sayısı (K1, 16 karşılaştırma: 4 model x 4 ölçüt): 0; K2 için: 0. Anlamlı fark yoksa bunlar «bedel yok» değil, «fark gösterilemedi»dir (50 katmanlı testin gücü sınırlıdır; `min_fark` sütunu).
K1 eşiği ortalama ± std (varsayılan): Lojistik regresyon 0,482 ± 0,052 (0,500); SVM -0,100 ± 0,145 (0,000); Random Forest 0,471 ± 0,037 (0,500); K-NN 0,479 ± 0,092 (0,500). Varsayılan eşik ile K1 eşiğinin ortalama uzaklığı en fazla 0,100 (SVM için karar fonksiyonu ekseninde, diğerleri olasılık); duyarlılık kazancı en fazla +0,0324. K1 bu kuralla hedefi aşan bir eşik aramaz; daha agresif bir eşiğin bedeli varsayımsal 5:1 maliyetle seçilen C5 eşiğinde görülür: duyarlılık Lojistik regresyon 0,948; SVM 0,944; Random Forest 0,946; K-NN 0,922, özgüllük Lojistik regresyon 0,554; SVM 0,520; Random Forest 0,505; K-NN 0,543 (sonradan hedef veya kural değiştirilmedi).
Her dış test katmanında ortalama 27,8 Hastalık var hastası vardır: duyarlılık tek bir hastanın ~3,6 puanına duyarlıdır; katmanlar arası duyarlılık std değerleri (K1) 0,078-0,086 aralığındadır; tek hasta farkı bu büyüklüğün bir bölümüdür, farklar bu std ile birlikte okunmalıdır.

### Hedeften fark (duyarlılık - 0,80; Nadeau-Bengio, Holm: kural başına 4 model)

| Model | Kural | Fark | p (ham) | p (Holm) | min_fark |
|---|---|---|---|---|---|
| Lojistik regresyon | Varsayılan eşik | -0,0223 | 0,492 | 0,897 | 0,0648 |
| SVM | Varsayılan eşik | -0,0331 | 0,358 | 0,897 | 0,0716 |
| Random Forest | Varsayılan eşik | -0,0367 | 0,299 | 0,897 | 0,0704 |
| K-NN | Varsayılan eşik | -0,0524 | 0,142 | 0,569 | 0,0706 |
| Lojistik regresyon | K1 (hedef duyarlılık) | -0,0143 | 0,724 | 1,000 | 0,0812 |
| SVM | K1 (hedef duyarlılık) | -0,0130 | 0,772 | 1,000 | 0,0894 |
| Random Forest | K1 (hedef duyarlılık) | -0,0044 | 0,921 | 1,000 | 0,0889 |
| K-NN | K1 (hedef duyarlılık) | -0,0208 | 0,634 | 1,000 | 0,0873 |
| Lojistik regresyon | K2 (Youden J) | -0,0288 | 0,391 | 1,000 | 0,0668 |
| SVM | K2 (Youden J) | -0,0324 | 0,408 | 1,000 | 0,0780 |
| Random Forest | K2 (Youden J) | -0,0360 | 0,312 | 1,000 | 0,0708 |
| K-NN | K2 (Youden J) | -0,0416 | 0,264 | 1,000 | 0,0740 |

`min_fark`: ham p < 0,05 için gereken en küçük mutlak fark; gözlenen fark bunun altındaysa test o büyüklükte farkı gösterebilecek güçte değildir, bu yüzden anlamlı olmayan sonuçlar «eşdeğer» değil «fark gösterilemedi» diye okunur.

### Eşik kuralı - varsayılan eşik (eşleştirilmiş Nadeau-Bengio; Holm: kural ve ölçüt başına 4 model)

| Kural | Model | Ölçüt | Fark | t | p (ham) | p (Holm) | min_fark | Sonuç |
|---|---|---|---|---|---|---|---|---|
| K1 | Lojistik regresyon | Duyarlılık | +0,0080 | 0,46 | 0,650 | 0,760 | 0,0350 | fark gösterilemedi |
| K1 | SVM | Duyarlılık | +0,0201 | 0,96 | 0,343 | 0,760 | 0,0421 | fark gösterilemedi |
| K1 | Random Forest | Duyarlılık | +0,0324 | 1,39 | 0,172 | 0,687 | 0,0469 | fark gösterilemedi |
| K1 | K-NN | Duyarlılık | +0,0316 | 1,16 | 0,253 | 0,760 | 0,0549 | fark gösterilemedi |
| K1 | Lojistik regresyon | Özgüllük | -0,0116 | -0,52 | 0,607 | 1,000 | 0,0449 | fark gösterilemedi |
| K1 | SVM | Özgüllük | -0,0267 | -0,98 | 0,331 | 1,000 | 0,0546 | fark gösterilemedi |
| K1 | Random Forest | Özgüllük | -0,0255 | -1,07 | 0,291 | 1,000 | 0,0481 | fark gösterilemedi |
| K1 | K-NN | Özgüllük | -0,0286 | -1,05 | 0,301 | 1,000 | 0,0549 | fark gösterilemedi |
| K1 | Lojistik regresyon | Doğruluk | -0,0026 | -0,29 | 0,776 | 1,000 | 0,0186 | fark gösterilemedi |
| K1 | SVM | Doğruluk | -0,0053 | -0,43 | 0,669 | 1,000 | 0,0247 | fark gösterilemedi |
| K1 | Random Forest | Doğruluk | +0,0010 | 0,09 | 0,930 | 1,000 | 0,0231 | fark gösterilemedi |
| K1 | K-NN | Doğruluk | -0,0010 | -0,08 | 0,939 | 1,000 | 0,0259 | fark gösterilemedi |
| K1 | Lojistik regresyon | Dengeli doğruluk | -0,0018 | -0,21 | 0,836 | 1,000 | 0,0174 | fark gösterilemedi |
| K1 | SVM | Dengeli doğruluk | -0,0033 | -0,28 | 0,777 | 1,000 | 0,0233 | fark gösterilemedi |
| K1 | Random Forest | Dengeli doğruluk | +0,0034 | 0,30 | 0,765 | 1,000 | 0,0228 | fark gösterilemedi |
| K1 | K-NN | Dengeli doğruluk | +0,0015 | 0,12 | 0,906 | 1,000 | 0,0255 | fark gösterilemedi |
| K2 | Lojistik regresyon | Duyarlılık | -0,0065 | -0,53 | 0,601 | 1,000 | 0,0247 | fark gösterilemedi |
| K2 | SVM | Duyarlılık | +0,0007 | 0,06 | 0,950 | 1,000 | 0,0209 | fark gösterilemedi |
| K2 | Random Forest | Duyarlılık | +0,0008 | 0,05 | 0,963 | 1,000 | 0,0329 | fark gösterilemedi |
| K2 | K-NN | Duyarlılık | +0,0107 | 0,76 | 0,452 | 1,000 | 0,0285 | fark gösterilemedi |
| K2 | Lojistik regresyon | Özgüllük | +0,0085 | 0,54 | 0,592 | 1,000 | 0,0317 | fark gösterilemedi |
| K2 | SVM | Özgüllük | -0,0067 | -0,42 | 0,680 | 1,000 | 0,0325 | fark gösterilemedi |
| K2 | Random Forest | Özgüllük | +0,0061 | 0,40 | 0,694 | 1,000 | 0,0309 | fark gösterilemedi |
| K2 | K-NN | Özgüllük | -0,0079 | -0,65 | 0,522 | 1,000 | 0,0247 | fark gösterilemedi |
| K2 | Lojistik regresyon | Doğruluk | +0,0017 | 0,22 | 0,824 | 1,000 | 0,0149 | fark gösterilemedi |
| K2 | SVM | Doğruluk | -0,0033 | -0,41 | 0,687 | 1,000 | 0,0164 | fark gösterilemedi |
| K2 | Random Forest | Doğruluk | +0,0037 | 0,51 | 0,616 | 1,000 | 0,0145 | fark gösterilemedi |
| K2 | K-NN | Doğruluk | +0,0007 | 0,10 | 0,925 | 1,000 | 0,0139 | fark gösterilemedi |
| K2 | Lojistik regresyon | Dengeli doğruluk | +0,0010 | 0,14 | 0,886 | 1,000 | 0,0142 | fark gösterilemedi |
| K2 | SVM | Dengeli doğruluk | -0,0030 | -0,39 | 0,697 | 1,000 | 0,0156 | fark gösterilemedi |
| K2 | Random Forest | Dengeli doğruluk | +0,0034 | 0,47 | 0,637 | 1,000 | 0,0145 | fark gösterilemedi |
| K2 | K-NN | Dengeli doğruluk | +0,0014 | 0,20 | 0,842 | 1,000 | 0,0140 | fark gösterilemedi |

### Diğer model - K-NN (aynı kural içinde; Holm: kural ve ölçüt başına 3 karşılaştırma)

| Kural | Model | Ölçüt | Fark (model - K-NN) | p (ham) | p (Holm) | min_fark | Sonuç |
|---|---|---|---|---|---|---|---|
| K1 | Lojistik regresyon | Duyarlılık | +0,0065 | 0,849 | 1,000 | 0,0679 | fark gösterilemedi |
| K1 | SVM | Duyarlılık | +0,0078 | 0,801 | 1,000 | 0,0620 | fark gösterilemedi |
| K1 | Random Forest | Duyarlılık | +0,0164 | 0,620 | 1,000 | 0,0661 | fark gösterilemedi |
| K1 | Lojistik regresyon | Özgüllük | +0,0328 | 0,341 | 1,000 | 0,0685 | fark gösterilemedi |
| K1 | SVM | Özgüllük | +0,0275 | 0,377 | 1,000 | 0,0619 | fark gösterilemedi |
| K1 | Random Forest | Özgüllük | +0,0151 | 0,637 | 1,000 | 0,0641 | fark gösterilemedi |
| K1 | Lojistik regresyon | Dengeli doğruluk | +0,0197 | 0,319 | 0,957 | 0,0392 | fark gösterilemedi |
| K1 | SVM | Dengeli doğruluk | +0,0177 | 0,326 | 0,957 | 0,0358 | fark gösterilemedi |
| K1 | Random Forest | Dengeli doğruluk | +0,0158 | 0,423 | 0,957 | 0,0392 | fark gösterilemedi |
| K2 | Lojistik regresyon | Duyarlılık | +0,0129 | 0,665 | 1,000 | 0,0595 | fark gösterilemedi |
| K2 | SVM | Duyarlılık | +0,0092 | 0,777 | 1,000 | 0,0651 | fark gösterilemedi |
| K2 | Random Forest | Duyarlılık | +0,0057 | 0,824 | 1,000 | 0,0508 | fark gösterilemedi |
| K2 | Lojistik regresyon | Özgüllük | +0,0323 | 0,315 | 0,946 | 0,0639 | fark gösterilemedi |
| K2 | SVM | Özgüllük | +0,0268 | 0,393 | 0,946 | 0,0626 | fark gösterilemedi |
| K2 | Random Forest | Özgüllük | +0,0261 | 0,388 | 0,946 | 0,0603 | fark gösterilemedi |
| K2 | Lojistik regresyon | Dengeli doğruluk | +0,0226 | 0,217 | 0,650 | 0,0362 | fark gösterilemedi |
| K2 | SVM | Dengeli doğruluk | +0,0180 | 0,328 | 0,656 | 0,0366 | fark gösterilemedi |
| K2 | Random Forest | Dengeli doğruluk | +0,0159 | 0,333 | 0,656 | 0,0326 | fark gösterilemedi |

### Varsayılan eşiğe göre kaçan hastaların kurtulması (dış test gözlemleri, 3030 gözlem/model)

| Model | Kural | Kaçan (varsayılan) | Kurtulan | Kurtulan pay | Yakalanan (varsayılan) | Kaybedilen | Doğru negatif (varsayılan) | Yeni yanlış alarm | Yeni yanlış alarm payı |
|---|---|---|---|---|---|---|---|---|---|
| Lojistik regresyon | K1 | 309 | 19 | 0,061 | 1081 | 8 | 1458 | 32 | 0,022 |
| Lojistik regresyon | K2 | 309 | 5 | 0,016 | 1081 | 14 | 1458 | 8 | 0,005 |
| SVM | K1 | 324 | 33 | 0,102 | 1066 | 5 | 1474 | 55 | 0,037 |
| SVM | K2 | 324 | 6 | 0,019 | 1066 | 5 | 1474 | 19 | 0,013 |
| Random Forest | K1 | 329 | 50 | 0,152 | 1061 | 5 | 1452 | 51 | 0,035 |
| Random Forest | K2 | 329 | 12 | 0,036 | 1061 | 11 | 1452 | 9 | 0,006 |
| K-NN | K1 | 351 | 46 | 0,131 | 1039 | 2 | 1432 | 51 | 0,036 |
| K-NN | K2 | 351 | 16 | 0,046 | 1039 | 1 | 1432 | 13 | 0,009 |

**Kaçanlar ne kadar kurtulur?** Varsayılan eşikte kaçan (yanlış negatif) gözlemlerin K1 ile kurtulan payı: Lojistik regresyon %6,1 (19/309); SVM %10,2 (33/324); Random Forest %15,2 (50/329); K-NN %13,1 (46/351); doğru negatiflerin yeni yanlış alarma dönen payı: Lojistik regresyon %2,2; SVM %3,7; Random Forest %3,5; K-NN %3,6; doğru yakalananlardan kaybedilen pay: Lojistik regresyon %0,7; SVM %0,5; Random Forest %0,5; K-NN %0,2 (gözlem = hasta x tekrar).

**K-NN'in durumu.** K1'de duyarlılık sırası: Random Forest 0,7956 > SVM 0,7870 > Lojistik regresyon 0,7857 > K-NN 0,7792; özgüllük sırası: Lojistik regresyon 0,8776 > SVM 0,8722 > Random Forest 0,8599 > K-NN 0,8447. K-NN ile diğer üç model arasındaki (aynı kural içinde, 2 kural x 3 ölçüt x 3 model = 18 karşılaştırma) Holm sonrası anlamlı fark sayısı: 0. K-NN sayısal olarak duyarlılıkta ilk sırada değil, özgüllükte ilk sırada değil; farklar gösterilemedi, bu eşdeğerlik değildir.

**K-NN skorlarının kabalığı.** K1 eşiği seçilirken iç out-of-fold skorlardaki farklı değer sayısı (dış katman başına ortalama): Lojistik regresyon 242,4; SVM 242,4; Random Forest 237,2; K-NN 103,0. K-NN'de ağırlık uniform olan 25/50 dış katmanda skorlar komşu oy payıdır (1/K katları), distance olan katmanlarda ağırlıklı oy payıdır; eşik adayları daha az (103,0, LR: 242,4); 50 dış katmanda seçilen farklı K1 eşiği sayısı K-NN için 38, LR için 50. K-NN'de K1 iç out-of-fold duyarlılığı ortalama 0,8101 (LR 0,8022; hedef 0,8000): kaba skor eşiğin hedefi daha fazla aştığını gösterir.

**K-Means neden eşik analizinden dışlandı?** K-Means (K=2) sınıflandırıcısının skoru yalnızca kümenin eğitim Hastalık oranıdır; dış test bölümünde katman başına en fazla 2 farklı skor üretir (50 katmanın 50 tanesinde tam 2). Eşik bu iki değerden birini seçmekten ibarettir; sürekli bir duyarlılık-özgüllük bedeli eğrisi yoktur. Çoğunluk tabanı sabit skor verir; eşik anlamsızdır.

## Maliyet duyarlılığı (VARSAYIMSAL ağırlıklar, gerçek klinik maliyet değildir)

Maliyet = ağırlık x FN + FP, dış test katmanı başına (ortalama 60,6 hasta); 100 hasta başına değer ayrıca verilir. Varsayılana göre fark = kural - varsayılan (negatif: maliyet azalır). Holm: ağırlık ve kural başına 4 model.

| Model | FN:FP (varsayımsal) | Kural | FN | FP | Maliyet | 100 hasta | Eşik ort | Fark | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| Lojistik regresyon | 1:1 | Varsayılan eşik | 6,18 | 3,64 | 9,82 ± 2,74 | 16,2 | 0,500 | +0,00 |  |
| SVM | 1:1 | Varsayılan eşik | 6,48 | 3,32 | 9,80 ± 2,89 | 16,2 | 0,000 | +0,00 |  |
| Random Forest | 1:1 | Varsayılan eşik | 6,58 | 3,76 | 10,34 ± 2,73 | 17,1 | 0,500 | +0,00 |  |
| K-NN | 1:1 | Varsayılan eşik | 7,02 | 4,16 | 11,18 ± 2,67 | 18,4 | 0,500 | +0,00 |  |
| Lojistik regresyon | 1:1 | K1 (hedef duyarlılık) | 5,96 | 4,02 | 9,98 ± 2,45 | 16,5 | 0,482 | +0,16 | 1,000 |
| SVM | 1:1 | K1 (hedef duyarlılık) | 5,92 | 4,20 | 10,12 ± 2,61 | 16,7 | -0,100 | +0,32 | 1,000 |
| Random Forest | 1:1 | K1 (hedef duyarlılık) | 5,68 | 4,60 | 10,28 ± 2,69 | 17,0 | 0,471 | -0,06 | 1,000 |
| K-NN | 1:1 | K1 (hedef duyarlılık) | 6,14 | 5,10 | 11,24 ± 2,54 | 18,5 | 0,479 | +0,06 | 1,000 |
| Lojistik regresyon | 1:1 | K2 (Youden J) | 6,36 | 3,36 | 9,72 ± 2,63 | 16,0 | 0,513 | -0,10 | 1,000 |
| SVM | 1:1 | K2 (Youden J) | 6,46 | 3,54 | 10,00 ± 2,78 | 16,5 | -0,008 | +0,20 | 1,000 |
| Random Forest | 1:1 | K2 (Youden J) | 6,56 | 3,56 | 10,12 ± 2,79 | 16,7 | 0,505 | -0,22 | 1,000 |
| K-NN | 1:1 | K2 (Youden J) | 6,72 | 4,42 | 11,14 ± 2,81 | 18,4 | 0,526 | -0,04 | 1,000 |
| Lojistik regresyon | 1:1 | C1 (FN:FP 1:1) | 6,58 | 3,20 | 9,78 ± 2,59 | 16,1 | 0,524 | -0,04 | 1,000 |
| SVM | 1:1 | C1 (FN:FP 1:1) | 6,66 | 3,18 | 9,84 ± 2,64 | 16,2 | 0,032 | +0,04 | 1,000 |
| Random Forest | 1:1 | C1 (FN:FP 1:1) | 6,88 | 3,32 | 10,20 ± 2,78 | 16,8 | 0,517 | -0,14 | 1,000 |
| K-NN | 1:1 | C1 (FN:FP 1:1) | 6,98 | 4,24 | 11,22 ± 2,79 | 18,5 | 0,540 | +0,04 | 1,000 |
| Lojistik regresyon | 2:1 | Varsayılan eşik | 6,18 | 3,64 | 16,00 ± 4,15 | 26,4 | 0,500 | +0,00 |  |
| SVM | 2:1 | Varsayılan eşik | 6,48 | 3,32 | 16,28 ± 4,45 | 26,9 | 0,000 | +0,00 |  |
| Random Forest | 2:1 | Varsayılan eşik | 6,58 | 3,76 | 16,92 ± 4,28 | 27,9 | 0,500 | +0,00 |  |
| K-NN | 2:1 | Varsayılan eşik | 7,02 | 4,16 | 18,20 ± 4,23 | 30,0 | 0,500 | +0,00 |  |
| Lojistik regresyon | 2:1 | K1 (hedef duyarlılık) | 5,96 | 4,02 | 15,94 ± 4,25 | 26,3 | 0,482 | -0,06 | 1,000 |
| SVM | 2:1 | K1 (hedef duyarlılık) | 5,92 | 4,20 | 16,04 ± 4,57 | 26,5 | -0,100 | -0,24 | 1,000 |
| Random Forest | 2:1 | K1 (hedef duyarlılık) | 5,68 | 4,60 | 15,96 ± 4,71 | 26,3 | 0,471 | -0,96 | 1,000 |
| K-NN | 2:1 | K1 (hedef duyarlılık) | 6,14 | 5,10 | 17,38 ± 4,45 | 28,7 | 0,479 | -0,82 | 1,000 |
| Lojistik regresyon | 2:1 | K2 (Youden J) | 6,36 | 3,36 | 16,08 ± 4,05 | 26,5 | 0,513 | +0,08 | 1,000 |
| SVM | 2:1 | K2 (Youden J) | 6,46 | 3,54 | 16,46 ± 4,47 | 27,2 | -0,008 | +0,18 | 1,000 |
| Random Forest | 2:1 | K2 (Youden J) | 6,56 | 3,56 | 16,68 ± 4,46 | 27,5 | 0,505 | -0,24 | 1,000 |
| K-NN | 2:1 | K2 (Youden J) | 6,72 | 4,42 | 17,86 ± 4,41 | 29,5 | 0,526 | -0,34 | 1,000 |
| Lojistik regresyon | 2:1 | C2 (FN:FP 2:1) | 5,78 | 4,56 | 16,12 ± 4,19 | 26,6 | 0,467 | +0,12 | 1,000 |
| SVM | 2:1 | C2 (FN:FP 2:1) | 6,06 | 4,56 | 16,68 ± 4,39 | 27,5 | -0,122 | +0,40 | 1,000 |
| Random Forest | 2:1 | C2 (FN:FP 2:1) | 5,50 | 5,60 | 16,60 ± 3,89 | 27,4 | 0,453 | -0,32 | 1,000 |
| K-NN | 2:1 | C2 (FN:FP 2:1) | 5,58 | 5,70 | 16,86 ± 4,44 | 27,8 | 0,457 | -1,34 | 1,000 |
| Lojistik regresyon | 5:1 | Varsayılan eşik | 6,18 | 3,64 | 34,54 ± 9,07 | 57,0 | 0,500 | +0,00 |  |
| SVM | 5:1 | Varsayılan eşik | 6,48 | 3,32 | 35,72 ± 9,91 | 58,9 | 0,000 | +0,00 |  |
| Random Forest | 5:1 | Varsayılan eşik | 6,58 | 3,76 | 36,66 ± 9,65 | 60,5 | 0,500 | +0,00 |  |
| K-NN | 5:1 | Varsayılan eşik | 7,02 | 4,16 | 39,26 ± 9,68 | 64,8 | 0,500 | +0,00 |  |
| Lojistik regresyon | 5:1 | K1 (hedef duyarlılık) | 5,96 | 4,02 | 33,82 ± 10,53 | 55,8 | 0,482 | -0,72 | 0,933 |
| SVM | 5:1 | K1 (hedef duyarlılık) | 5,92 | 4,20 | 33,80 ± 11,47 | 55,8 | -0,100 | -1,92 | 0,933 |
| Random Forest | 5:1 | K1 (hedef duyarlılık) | 5,68 | 4,60 | 33,00 ± 11,60 | 54,5 | 0,471 | -3,66 | 0,850 |
| K-NN | 5:1 | K1 (hedef duyarlılık) | 6,14 | 5,10 | 35,80 ± 11,21 | 59,1 | 0,479 | -3,46 | 0,933 |
| Lojistik regresyon | 5:1 | K2 (Youden J) | 6,36 | 3,36 | 35,16 ± 9,14 | 58,0 | 0,513 | +0,62 | 1,000 |
| SVM | 5:1 | K2 (Youden J) | 6,46 | 3,54 | 35,84 ± 10,42 | 59,1 | -0,008 | +0,12 | 1,000 |
| Random Forest | 5:1 | K2 (Youden J) | 6,56 | 3,56 | 36,36 ± 9,94 | 60,0 | 0,505 | -0,30 | 1,000 |
| K-NN | 5:1 | K2 (Youden J) | 6,72 | 4,42 | 38,02 ± 10,07 | 62,7 | 0,526 | -1,24 | 1,000 |
| Lojistik regresyon | 5:1 | C5 (FN:FP 5:1) | 1,46 | 14,62 | 21,92 ± 6,27 | 36,2 | 0,198 | -12,62 | 0,017 |
| SVM | 5:1 | C5 (FN:FP 5:1) | 1,56 | 15,74 | 23,54 ± 6,36 | 38,8 | -0,928 | -12,18 | 0,029 |
| Random Forest | 5:1 | C5 (FN:FP 5:1) | 1,50 | 16,22 | 23,72 ± 6,72 | 39,1 | 0,251 | -12,94 | 0,021 |
| K-NN | 5:1 | C5 (FN:FP 5:1) | 2,16 | 15,00 | 25,80 ± 6,79 | 42,6 | 0,199 | -13,46 | 0,029 |

**Varsayımsal FN:FP = 1:1.** Lojistik regresyon: en düşük ortalama maliyet K2 (Youden J) (9,72; varsayılan 9,82); SVM: en düşük ortalama maliyet Varsayılan eşik (9,80; varsayılan 9,80); Random Forest: en düşük ortalama maliyet K2 (Youden J) (10,12; varsayılan 10,34); K-NN: en düşük ortalama maliyet K2 (Youden J) (11,14; varsayılan 11,18). Aynı ağırlıkla seçilen C1 (FN:FP 1:1) eşiğinin varsayılana göre maliyet farkının Holm sonrası anlamlı olduğu modeller: yok.

**Varsayımsal FN:FP = 2:1.** Lojistik regresyon: en düşük ortalama maliyet K1 (hedef duyarlılık) (15,94; varsayılan 16,00); SVM: en düşük ortalama maliyet K1 (hedef duyarlılık) (16,04; varsayılan 16,28); Random Forest: en düşük ortalama maliyet K1 (hedef duyarlılık) (15,96; varsayılan 16,92); K-NN: en düşük ortalama maliyet C2 (FN:FP 2:1) (16,86; varsayılan 18,20). Aynı ağırlıkla seçilen C2 (FN:FP 2:1) eşiğinin varsayılana göre maliyet farkının Holm sonrası anlamlı olduğu modeller: yok.

**Varsayımsal FN:FP = 5:1.** Lojistik regresyon: en düşük ortalama maliyet C5 (FN:FP 5:1) (21,92; varsayılan 34,54); SVM: en düşük ortalama maliyet C5 (FN:FP 5:1) (23,54; varsayılan 35,72); Random Forest: en düşük ortalama maliyet C5 (FN:FP 5:1) (23,72; varsayılan 36,66); K-NN: en düşük ortalama maliyet C5 (FN:FP 5:1) (25,80; varsayılan 39,26). Aynı ağırlıkla seçilen C5 (FN:FP 5:1) eşiğinin varsayılana göre maliyet farkının Holm sonrası anlamlı olduğu modeller: Lojistik regresyon, SVM, Random Forest ve K-NN.

5:1 varsayımında C5 eşiğiyle dış test duyarlılığı / özgüllüğü (eşik ort): Lojistik regresyon 0,948 / 0,554 (0,198); SVM 0,944 / 0,520 (-0,928); Random Forest 0,946 / 0,505 (0,251); K-NN 0,922 / 0,543 (0,199); varsayılan eşikte duyarlılık 0,748-0,778, özgüllük 0,873-0,899. Bu, yanlış negatif ağırlığı yeterince büyükse eşiğin varsayılandan çok farklı bir yere taşındığını ve duyarlılığın özgüllük pahasına yükseldiğini gösterir; ağırlıklar varsayımsaldır, gerçek klinik maliyet değildir.

Ağırlık başına ortalama maliyet sıralaması modeller arasında farklı kurallar öne çıkarabilir; Holm sonrası anlamlı maliyet farkı sayısı (varsayılana göre; 3 ağırlık x 4 model = 12 ağırlıklı kural karşılaştırması): 4, bunlardan maliyet azalması yönünde olan: 4. Anlamlı olmayan farklar «fark yok» değil «fark gösterilemedi»dir.

## Hata analizi (betimleyici)

Her hasta 10 tekrarın her birinde bir kez dış test bölümüne düşer; hata oranı = yanlış sınıflanma sayısı / 10 (varsayılan eşik). «Çoğunlukla yanlış» = hata oranı >= 0,5. Zor hasta = dört modelde de çoğunlukla yanlış. Hasta başına tablo: `hasta_hata_tablosu.csv` (indeks, gerçek etiket, 8 özellik, hata oranları).

Varsayılan eşikte çoğunlukla yanlış sınıflanan (hata oranı >= 0,5) hasta sayısı: Lojistik regresyon 45 (kaçan 29/139, yanlış alarm 16/164); SVM 47 (kaçan 33/139, yanlış alarm 14/164); Random Forest 52 (kaçan 33/139, yanlış alarm 19/164); K-NN 56 (kaçan 35/139, yanlış alarm 21/164).

**Zor hastalar.** Dört modelin hepsinde çoğunlukla yanlış sınıflanan hasta sayısı: 39 (28 kaçan, 11 yanlış alarm); modeller birbirinden bağımsız hata yapsaydı bu sayı ~0,2 beklenirdi. En az bir modelin çoğunlukla yanıldığı hasta sayısı 66; zor hastaların bu kümedeki payı %59 (39/66). Hatalar modeller arasında büyük ölçüde ortaktır: çiftlerin Jaccard benzerliği 0,71-0,80, Cohen kappa 0,80-0,87.

| Model A | Model B | n A | n B | Ortak | Jaccard | Ortak / küçük küme | Cohen kappa | Spearman (hata oranı) |
|---|---|---|---|---|---|---|---|---|
| Lojistik regresyon | SVM | 45 | 47 | 41 | 0,804 | 0,911 | 0,872 | 0,843 |
| Lojistik regresyon | Random Forest | 45 | 52 | 41 | 0,732 | 0,911 | 0,816 | 0,795 |
| Lojistik regresyon | K-NN | 45 | 56 | 42 | 0,712 | 0,933 | 0,798 | 0,810 |
| SVM | Random Forest | 47 | 52 | 42 | 0,737 | 0,894 | 0,819 | 0,825 |
| SVM | K-NN | 47 | 56 | 44 | 0,746 | 0,936 | 0,825 | 0,872 |
| Random Forest | K-NN | 52 | 56 | 46 | 0,742 | 0,885 | 0,820 | 0,831 |

Kaç modelde çoğunlukla yanlış (satır: gerçek sınıf; sütun: 0..4 model): gerçek Hastalık yok: 137 / 10 / 2 / 4 / 11; gerçek Hastalık var: 100 / 5 / 5 / 1 / 28. Zor hasta veri satırı indeksleri: 16, 22, 32, 33, 44, 52, 57, 59, 66, 69, 74, 80, 92, 124, 141, 145, 171, 172, 176, 183, 184, 188, 199, 209, 211, 214, 218, 250, 252, 259, 261, 266, 268, 271, 274, 278, 294, 298, 301.

Yorum: dört model aynı 13 özelliği kullandığından modeller arası ortaklık beklenen bir sonuçtur; ortak hata, bu dört model arasında model değiştirmenin zor hastaları büyük ölçüde kurtarmayacağını gösterir, ancak hatanın yöntemden bağımsız olduğunu kanıtlamaz (başka özellikler veya başka model aileleri denenmedi). Bu betimleyici bir gözlemdir, nedensel kanıt değildir.

**Özellik profili (betimleme, anlamlılık iddiası yok; en büyük standartlaştırılmış 3 fark).** Kodlar UCI veri açıklamasındaki gibidir: thal 3 normal, 6 sabit kusur, 7 geri dönüşlü kusur; cp 4 asemptomatik göğüs ağrısı; exang 1 egzersizle tetiklenen anjina var; ca renklendirilen büyük damar sayısı. Gruplar: kaçan = gerçek Hastalık var ve dört modelin ortalama hata oranı (hata_ort) >= 0,5 (n=32); yanlış alarm = gerçek Hastalık yok ve hata_ort >= 0,5 (n=16). Bu gruplar model başına sayılardan (kaçan 29/33/33/35; her model kendi hata oranına göre) ve dört modelde birden çoğunlukla yanılınan 28 kaçan zor hastadan farklı ölçütle tanımlıdır: ortalama ölçütü, birkaç modelin yanıldığı hastaları da içerir; zor hastalar bu gruba dahildir. Kaçan hastalar (n_A=32, n_B=107): thal=3 payı: kaçan 0,68, yakalanan 0,15, tüm Hastalık yok 0,79 (hatalı grup karşı sınıfa daha yakın); cp=4 payı: kaçan 0,38, yakalanan 0,87, tüm Hastalık yok 0,24 (hatalı grup karşı sınıfa daha yakın); exang=0 payı: kaçan 0,84, yakalanan 0,34, tüm Hastalık yok 0,86 (hatalı grup karşı sınıfa daha yakın). Yanlış alarmlar (n_A=16, n_B=148; **n < 30: küçük örneklem uyarısı**): thal=3 payı: yanlış alarm 0,19, doğru negatif 0,86, tüm Hastalık var 0,27 (hatalı grup karşı sınıfa daha yakın); thal=7 payı: yanlış alarm 0,69, doğru negatif 0,12, tüm Hastalık var 0,64 (hatalı grup karşı sınıfa daha yakın); exang=0 payı: yanlış alarm 0,50, doğru negatif 0,90, tüm Hastalık var 0,45 (hatalı grup karşı sınıfa daha yakın). Listelenen 6 özellikten 6 tanesinde hatalı grup, doğru sınıflanan gruptan çok karşı sınıfın ortalamasına yakındır.

**Kaçan hastalar (A) - yakalanan hastalar (B)** (A n=32, B n=107; en büyük 6 |standartlaştırılmış fark|, betimleme)

| Özellik | A (ort / pay) | B (ort / pay) | Karşı sınıf (tümü) | A medyan | B medyan | Std fark (A - B) |
|---|---|---|---|---|---|---|
| thal=3 | 0,68 | 0,15 | 0,79 |  |  | +1,36 |
| cp=4 | 0,38 | 0,87 | 0,24 |  |  | -1,30 |
| exang=0 | 0,84 | 0,34 | 0,86 |  |  | +1,12 |
| exang=1 | 0,16 | 0,66 | 0,14 |  |  | -1,12 |
| thalach | 154,94 | 134,57 | 158,38 | 158,00 | 136,00 | +0,97 |
| thal=7 | 0,32 | 0,74 | 0,17 |  |  | -0,93 |

**Yanlış alarmlar (A) - doğru negatifler (B)** (A n=16, B n=148; n < 30 uyarısı; en büyük 6 |standartlaştırılmış fark|, betimleme)

| Özellik | A (ort / pay) | B (ort / pay) | Karşı sınıf (tümü) | A medyan | B medyan | Std fark (A - B) |
|---|---|---|---|---|---|---|
| thal=3 | 0,19 | 0,86 | 0,27 |  |  | -1,88 |
| thal=7 | 0,69 | 0,12 | 0,64 |  |  | +1,69 |
| exang=0 | 0,50 | 0,90 | 0,45 |  |  | -1,21 |
| exang=1 | 0,50 | 0,10 | 0,55 |  |  | +1,21 |
| thalach | 140,06 | 160,36 | 139,26 | 145,50 | 162,00 | -1,11 |
| cp=4 | 0,62 | 0,20 | 0,76 |  |  | +1,05 |

**Alt gruplar (betimleme; n < 30 olan hücreler uyarılıdır).** Dört modelin ortalama duyarlılığı: kadın 0,706 (Hastalık var n=25), erkek 0,777 (n=114); ortalama hata oranı: kadın 0,097, erkek 0,204. Yaş bandına göre ortalama duyarlılık: 50-59 0,777 (Hastalık var n=60), <50 0,628 (Hastalık var n=26), >=60 0,816 (Hastalık var n=53). Hastalık var sayısı 30'un altında olan gruplar: <50 ve kadın; bu gruplardaki duyarlılık kestirimi çok belirsizdir ve gruplar arası fark için çıkarım yapılmaz (aynı hasta 10 tekrarda yinelenir, gözlemler bağımsız değildir).

| Grup | Model | n hasta | Hastalık var n | Hastalık yok n | Hata oranı | Duyarlılık | Özgüllük | Uyarı |
|---|---|---|---|---|---|---|---|---|
| cinsiyet: erkek | Lojistik regresyon | 206 | 114 | 92 | 0,192 | 0,793 | 0,826 |  |
| cinsiyet: erkek | SVM | 206 | 114 | 92 | 0,195 | 0,780 | 0,837 |  |
| cinsiyet: erkek | Random Forest | 206 | 114 | 92 | 0,204 | 0,774 | 0,823 |  |
| cinsiyet: erkek | K-NN | 206 | 114 | 92 | 0,225 | 0,760 | 0,795 |  |
| cinsiyet: kadın | Lojistik regresyon | 97 | 25 | 72 | 0,098 | 0,708 | 0,969 | n < 30 |
| cinsiyet: kadın | SVM | 97 | 25 | 72 | 0,092 | 0,708 | 0,978 | n < 30 |
| cinsiyet: kadın | Random Forest | 97 | 25 | 72 | 0,099 | 0,716 | 0,965 | n < 30 |
| cinsiyet: kadın | K-NN | 97 | 25 | 72 | 0,099 | 0,692 | 0,974 | n < 30 |
| yaş bandı: 50-59 | Lojistik regresyon | 125 | 60 | 65 | 0,180 | 0,782 | 0,855 |  |
| yaş bandı: 50-59 | SVM | 125 | 60 | 65 | 0,180 | 0,780 | 0,857 |  |
| yaş bandı: 50-59 | Random Forest | 125 | 60 | 65 | 0,178 | 0,782 | 0,860 |  |
| yaş bandı: 50-59 | K-NN | 125 | 60 | 65 | 0,201 | 0,763 | 0,832 |  |
| yaş bandı: <50 | Lojistik regresyon | 87 | 26 | 61 | 0,123 | 0,658 | 0,970 | n < 30 |
| yaş bandı: <50 | SVM | 87 | 26 | 61 | 0,120 | 0,650 | 0,979 | n < 30 |
| yaş bandı: <50 | Random Forest | 87 | 26 | 61 | 0,136 | 0,608 | 0,974 | n < 30 |
| yaş bandı: <50 | K-NN | 87 | 26 | 61 | 0,134 | 0,596 | 0,980 | n < 30 |
| yaş bandı: >=60 | Lojistik regresyon | 91 | 53 | 38 | 0,175 | 0,832 | 0,816 |  |
| yaş bandı: >=60 | SVM | 91 | 53 | 38 | 0,177 | 0,809 | 0,842 |  |
| yaş bandı: >=60 | Random Forest | 91 | 53 | 38 | 0,195 | 0,819 | 0,787 |  |
| yaş bandı: >=60 | K-NN | 91 | 53 | 38 | 0,210 | 0,804 | 0,771 |  |

## K-NN'e özgü hata analizi

| Bölüm | Grup | Gözlem | Hasta | Yanlış gözlem | Yanlış payı | Karşı sınıf payı ort | Güven ort | AUC |
|---|---|---|---|---|---|---|---|---|
| sinif | TP | 1039 | 122 | 0 | 0,000 | 0,152 | 0,849 |  |
| sinif | TN | 1432 | 160 | 0 | 0,000 | 0,137 | 0,864 |  |
| sinif | FP | 208 | 37 | 208 | 1,000 | 0,676 | 0,683 |  |
| sinif | FN | 351 | 52 | 351 | 1,000 | 0,741 | 0,738 |  |
| sinif | doğru (TP+TN) | 2471 | 282 | 0 | 0,000 | 0,144 | 0,857 |  |
| sinif | yanlış (FP+FN) | 559 | 89 | 559 | 1,000 | 0,717 | 0,718 |  |
| karsi_sinif_pay_bandi | [0; 0,25) | 1858 | 239 | 0 | 0,000 | 0,077 | 0,924 |  |
| karsi_sinif_pay_bandi | [0,25; 0,5) | 589 | 163 | 3 | 0,005 | 0,341 | 0,660 |  |
| karsi_sinif_pay_bandi | [0,5; 0,6) | 154 | 62 | 127 | 0,825 | 0,536 | 0,542 |  |
| karsi_sinif_pay_bandi | [0,6; 0,75) | 199 | 68 | 199 | 1,000 | 0,652 | 0,651 |  |
| karsi_sinif_pay_bandi | [0,75; 1] | 230 | 51 | 230 | 1,000 | 0,872 | 0,871 |  |
| guven_bandi | [0,5; 0,6) | 272 | 83 | 136 | 0,500 | 0,497 | 0,549 |  |
| guven_bandi | [0,6; 0,7) | 410 | 139 | 150 | 0,366 | 0,459 | 0,639 |  |
| guven_bandi | [0,7; 0,8) | 369 | 161 | 90 | 0,244 | 0,375 | 0,744 |  |
| guven_bandi | [0,8; 0,9) | 726 | 216 | 94 | 0,129 | 0,244 | 0,845 |  |
| guven_bandi | [0,9; 1] | 1253 | 218 | 89 | 0,071 | 0,093 | 0,974 |  |
| hata_ayirimi_auc | güven (düşük güven = hata) | 3030 | 303 | 559 | 0,184 | 0,249 | 0,832 | 0,750 |
| hata_ayirimi_auc | karşı sınıf payı (yüksek = hata) | 3030 | 303 | 559 | 0,184 | 0,249 | 0,832 | 1,000 |

Yanlış sınıflanan 559 gözlemde (hasta x tekrar) K komşunun karşı sınıftan olan komşu payı ortalaması %72 (doğru sınıflananlarda %14; kaçanlarda (FN) %74, yanlış alarmlarda (FP) %68). Yanlışların 130 tanesi (%23) sınırda (karşı sınıf payı < 0,6), 429 tanesi (%77) komşuların açık çoğunluğunun karşı sınıftan olduğu (>= 0,6) gözlemdir. Karşı sınıf payı ile hata ayrımı AUC 1,000 (neredeyse tanımsal: komşu çoğunluğu karşı sınıftan olduğunda tahmin yanlıştır): komşular hatanın nedenini **gösterir** (benzer hastalar karşı sınıftan); karşı sınıf payı gerçek etikete bağlı olduğundan tahmin anında kullanılabilir bir uyarı değildir.

**Güven hatayı ayırt ediyor mu?** K-NN güveniyle (düşük güven = hata) hata ayrımı AUC 0,750. Güven < 0,7 olan 682 gözlemde yanlış payı %41,9, güven >= 0,8 olan 1979 gözlemde %9,2. Bu, güvenin hatayı kısmen ayırt ettiğini gösterir (AUC 0,5 = ayrım yok); ancak yanlışların 183 tanesi (%33) güven >= 0,8 iken oluşur: yüksek güvenli hatalar da vardır.

**Yorumlanabilirlik hatayı açıklıyor mu?** Üç örnek hastada (`knn_hata_ornek_tablo.csv`) gösterilen 15 en yakın komşudan 15 tanesi karşı sınıftandır: komşu tablosu hatanın nedenini görünür kılar (hasta, karşı sınıfın komşularına benzer). Tahmin anında hatayı önlemek için aynı bilgi yetmez: güven AUC 0,750, yanlışların %33 güven >= 0,8 iken oluşur. Yorumlanabilirlik burada ağırlıklı olarak hatayı sonradan açıklamaya yarar (örnek sayısı üçtür; genelleme yapılmaz).

Örnek hastalar (özgün birimlerde; mesafe ön işlenmiş uzayda): `knn_hata_ornek_tablo.csv`.

## Tahmin kalibrasyonu (LR, RF, K-NN)

| Model | Aralık | Gözlem | Hasta | Ortalama tahmin | Gözlenen Hastalık var oranı |
|---|---|---|---|---|---|
| Lojistik regresyon | [0,00; 0,10) | 528 | 95 | 0,058 | 0,045 |
| Lojistik regresyon | [0,10; 0,20) | 443 | 126 | 0,148 | 0,117 |
| Lojistik regresyon | [0,20; 0,30) | 367 | 104 | 0,250 | 0,240 |
| Lojistik regresyon | [0,30; 0,40) | 256 | 84 | 0,347 | 0,305 |
| Lojistik regresyon | [0,40; 0,50) | 173 | 62 | 0,445 | 0,387 |
| Lojistik regresyon | [0,50; 0,60) | 169 | 55 | 0,549 | 0,580 |
| Lojistik regresyon | [0,60; 0,70) | 136 | 57 | 0,649 | 0,779 |
| Lojistik regresyon | [0,70; 0,80) | 175 | 63 | 0,753 | 0,806 |
| Lojistik regresyon | [0,80; 0,90) | 292 | 80 | 0,854 | 0,911 |
| Lojistik regresyon | [0,90; 1,00) | 491 | 86 | 0,955 | 0,957 |
| Lojistik regresyon | [0,35; 0,50) | 287 | 79 | 0,417 | 0,373 |
| Random Forest | [0,00; 0,10) | 242 | 56 | 0,058 | 0,033 |
| Random Forest | [0,10; 0,20) | 428 | 106 | 0,152 | 0,054 |
| Random Forest | [0,20; 0,30) | 418 | 105 | 0,251 | 0,163 |
| Random Forest | [0,30; 0,40) | 364 | 94 | 0,346 | 0,286 |
| Random Forest | [0,40; 0,50) | 329 | 74 | 0,446 | 0,383 |
| Random Forest | [0,50; 0,60) | 239 | 70 | 0,552 | 0,565 |
| Random Forest | [0,60; 0,70) | 272 | 71 | 0,649 | 0,838 |
| Random Forest | [0,70; 0,80) | 242 | 72 | 0,751 | 0,905 |
| Random Forest | [0,80; 0,90) | 292 | 74 | 0,849 | 0,955 |
| Random Forest | [0,90; 1,00) | 204 | 53 | 0,942 | 0,980 |
| Random Forest | [0,35; 0,50) | 483 | 93 | 0,424 | 0,356 |
| K-NN | [0,00; 0,10) | 746 | 132 | 0,025 | 0,088 |
| K-NN | [0,10; 0,20) | 368 | 123 | 0,142 | 0,147 |
| K-NN | [0,20; 0,30) | 314 | 120 | 0,239 | 0,248 |
| K-NN | [0,30; 0,40) | 165 | 76 | 0,349 | 0,339 |
| K-NN | [0,40; 0,50) | 175 | 82 | 0,435 | 0,497 |
| K-NN | [0,50; 0,60) | 199 | 72 | 0,561 | 0,543 |
| K-NN | [0,60; 0,70) | 147 | 67 | 0,653 | 0,673 |
| K-NN | [0,70; 0,80) | 136 | 68 | 0,741 | 0,801 |
| K-NN | [0,80; 0,90) | 288 | 89 | 0,844 | 0,910 |
| K-NN | [0,90; 1,00) | 492 | 86 | 0,976 | 0,957 |
| K-NN | [0,35; 0,50) | 255 | 94 | 0,416 | 0,463 |

Aralıklar 0,1 genişliğindedir; son aralık 1,0'ı içerir; «bant_0,35-0,50» satırı eşik çevresi içindir. Gözlemler hasta x tekrardır (bağımsız değil).

Lojistik regresyon: Brier 0,1222 ± 0,0216 (eğitim sıklığı referansı 0,2483); 0,35-0,50 bandında 287 gözlem (79 hasta), ortalama tahmin 0,417, gözlenen Hastalık var oranı 0,373 (tahmin gözlenenin üstünde: olasılık bu bantta fazla yüksek).

Random Forest: Brier 0,1312 ± 0,0181 (eğitim sıklığı referansı 0,2483); 0,35-0,50 bandında 483 gözlem (93 hasta), ortalama tahmin 0,424, gözlenen Hastalık var oranı 0,356 (tahmin gözlenenin üstünde: olasılık bu bantta fazla yüksek).

K-NN: Brier 0,1313 ± 0,0237 (eğitim sıklığı referansı 0,2483); 0,35-0,50 bandında 255 gözlem (94 hasta), ortalama tahmin 0,416, gözlenen Hastalık var oranı 0,463 (tahmin gözlenenin altında: olasılık bu bantta fazla düşük).

Random Forest: 0,6 ve üzeri aralıkların 4/4 tanesinde gözlenen oran tahminin üstündedir; 0,3 ve altı aralıkların 2/2 tanesinde gözlenen oran tahminin altındadır (olasılıklar uçlarda gerçek orandan sayısal olarak sapar).

En az 100 gözlemli aralıklarda |gözlenen - tahmin| en büyük sapma: Lojistik regresyon 0,131; Random Forest 0,189; K-NN 0,066. Sapmalar 0,05'i aştığından olasılık değeri mutlak risk gibi okunmamalıdır; kalibrasyon sapmasının eşik başarısına etkisi bu çalışmada ayrıştırılmadı. SVM olasılık üretmediğinden kalibrasyon dışıdır.

## Sonuç: hata ve eşik

1. **Hedef:** K1 eşiğiyle dış test duyarlılığı >= 0,80'i ortalamada tutturan model: yok; en yakın Random Forest (0,7956, hedefe fark -0,0044, 25/50 katmanda hedef sağlandı). Hedeften farkın Holm sonrası anlamlı olduğu model: yok; ortalama hedefin altında kalmıştır ve altında kaldığı kesin gösterilemedi (test gücü sınırlıdır).
2. **Bedel:** K1'de duyarlılık kazancı +0,0080 / +0,0324, özgüllük farkı -0,0286 / -0,0116; Holm sonrası anlamlı fark yok (fark gösterilemedi). Duyarlılığın 0,85 üzerine çıktığı tek ayar varsayımsal 5:1 maliyetle seçilen C5 eşiğidir (duyarlılık 0,922-0,948, özgüllük 0,505-0,554).
3. **K-NN:** eşik analizinde K-NN diğer modellerden Holm sonrası anlamlı olarak ayrılmadı (anlamlı fark sayısı 0); sayısal olarak K1 duyarlılığı ve özgüllüğü en düşük olandır. Çoğunlukla yanlış sınıflanan hasta sayısı sırası (az -> çok): Lojistik regresyon 45 < SVM 47 < Random Forest 52 < K-NN 56.
4. **Hatalar ortak:** zor hasta sayısı 39 (bağımsızlıkta beklenen ~0,2); çift Jaccard 0,71-0,80. Bu dört model arasında model değiştirmek bu hastaları büyük ölçüde kurtarmaz.
5. **K-NN açıklaması:** komşu tablosu hatayı gösterir (karşı sınıf payı yanlışlarda ortalama 0,72); güven hatayı kısmen ayırt eder (AUC 0,750); yanlışların %33 güven >= 0,8 iken oluşur.

### Artı / eksi sentezi için devir notları
- K-NN eksisi (ölçülen): K1 ile bile duyarlılık hedefi ortalamada tutturulamadı (0,7792), ancak bu K-NN'e özgü değildir: hedefi hiçbir model tutturamadı ve K-NN ile diğer modeller arasında Holm sonrası anlamlı fark sayısı 0; skorları kaba (103,0 farklı iç skor, LR 242,4); K-NN çoğunlukla yanlış hasta sayısı 56 (dört model arasında en yüksek; farklar test edilmedi, betimleyici sayıdır).
- K-NN artısı (niteliksel, sınırlı): komşu tablosu hatanın nedenini gösterir; ancak yanıltıcı yüksek güvenli hatalar vardır ve örnek sayısı üçtür, genelleme yapılmaz.
- Cümle kalıbı: «hedef tutturulmadı; farklar Holm sonrası gösterilemedi»; «eşdeğer» denmemeli; K-Means eşik analizinden iki skor düzeyi nedeniyle dışlandı.

### Panel için devir notları
- Panel varsayılan eşikle (olasılık 0,5) tahmin göstermelidir; K1 eşiği duyarlılığı anlamlı yükseltmedi ve hedefi tutturmadı (bkz. 1-2). Eşik kaydırma sürgüsü konulacaksa «hedef tutmaz, özgüllük bedeli vardır» uyarısıyla ve varsayımsal bir araç olarak.
- Belirsizlik göstergesi: K-NN güveni < 0,7 olan gözlemlerde yanlış payı %41,9, güven >= 0,8 olanlarda %9,2: panelde düşük güvenli tahminler için «belirsiz, yeniden değerlendirin» uyarısı gösterilebilir (betimleyici eşik, klinik karar değildir).
- Olasılıklar kalibrasyon sapması taşır (en büyük sapma 0,189); panelde olasılığı mutlak risk gibi değil, yaklaşık bir skor olarak göstermek gerekir.
- `hasta_hata_tablosu.csv` ile zor hastalar (39 hasta) ve K-NN komşu tablosu (`knn_hata_ornek_tablo.csv` biçimi) örnek olarak gösterilebilir; panel yeni hasta verisi uydurmamalıdır.

> Eğitim amaçlıdır, doktor yerine geçmez.
