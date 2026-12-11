# Örnek raporlar anahtarı

**Bunlar gerçek tanı değil, tasarım hedefidir.** Raporlar sentetiktir (gerçek hasta yok), Cleveland satırlarının kopyası değildir. Eğitim amaçlıdır, doktor yerine geçmez. Panel bu dosyayı okumaz.

| Rapor | Tasarım hedefi |
|---|---|
| rapor_01.pdf | Hastalık yok gibi görünen bir profil (genç, düşük risk işaretleri). |
| rapor_02.pdf | Hastalık var gibi görünen bir profil (belirtisiz göğüs ağrısı, egzersizle ağrı, 2 damar, geri dönüşlü kusur). |
| rapor_03.pdf | Sınırda, belirsiz bir profil (modeller tam bir ayrım yapmıyor). |
| rapor_04.pdf | Boyanan damar sayısı ve talyum testi "Bilinmiyor" yazan, eksik testli bir profil. |
| rapor_05.pdf | Modellerin ayrıştığı profil: K-NN ve Random Forest "yok", Lojistik regresyon ve SVM "var" yönünde. |
| rapor_06.pdf | Bozuk rapor: kan basıncı (420) ve kolesterol (1450) aralık dışı, "Egzersizle ST çökmesi" satırı yok. Panel hata listesini göstermelidir, tahmin yapılmamalıdır. |

## Rapor 05: hangi model ne dedi

Panelin modelleriyle (tüm veride fit edilmiş) alınan çıktılar:

| Model | Çıktı | Yön |
|---|---|---|
| K-NN | 17 benzer hastanın 6'sında hastalık var | Hastalık yok |
| Random Forest | olasılık 0,316 | Hastalık yok |
| Lojistik regresyon | skor 0,701 | Hastalık var |
| SVM | sınıra uzaklık +0,258 | Hastalık var |

## Diğer raporların model çıktıları (doğrulama için)

| Rapor | K-NN (17 komşuda hastalık) | Lojistik regresyon | Random Forest olasılığı | SVM sınıra uzaklık |
|---|---|---|---|---|
| 01 | 0 | 0,037 | 0,083 | -1,813 |
| 02 | 17 | 0,984 | 0,949 | +2,110 |
| 03 | 11 | 0,610 | 0,522 | +0,173 |
| 04 | 15 | 0,772 | 0,638 | +0,591 |
