"""Kalp hastaligi risk analizi paneli (tahmin ve en yakin komsular).

Tek sayfa: hasta degerleri (elle ya da PDF rapordan) girilir, bir yontem secilir.
Yontem sonucu ve nedenini (en yakin komsular, katsayilar, agac oylari) gosterir.

Calistirma (proje kokunden):
    .venv/bin/streamlit run panel/app.py

Egitim amaclidir, doktor yerine gecmez.
"""
# sys: modul arama yolunu (sys.path) duzenlemek icin. Path: dosya yollarini isletim sisteminden bagimsiz kurmak icin.
import sys
from pathlib import Path

# Proje kokunu (panel klasorunun bir ustu) bu dosyanin konumundan bulur, boylece panel hangi klasorden calistirilirsa calistirilsin ayni yol kullanilir.
KOK = Path(__file__).resolve().parent.parent
# Proje kokunu ve panel klasorunu arama yoluna ekler: 'kaynak' paketi ve panel icindeki modullerin (pdf_oku, tema, veriler) import edilebilmesi icin. Zaten ekliyse tekrar eklenmez.
for yol in (str(KOK), str(Path(__file__).resolve().parent)):
    if yol not in sys.path:
        sys.path.insert(0, yol)

# Importlar arama yolu ayarindan sonra yapilir (noqa: E402 bunu linter'a bildirir).
# numpy: sayisal diziler ve nan (eksik deger). pandas: tablo (DataFrame). streamlit: web paneli.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

# Panelin kendi modulleri: pdf_oku (PDF rapor okuma), tema (CSS ve HTML parcalari), veriler (onbellekli veri ve model islemleri). kaynak.veri: ozellik adlari ve veri yukleme.
import pdf_oku as po  # noqa: E402
import tema  # noqa: E402
import veriler as v  # noqa: E402
from kaynak.veri import OZELLIKLER, SAYISAL  # noqa: E402

# Sayfa adi: grafiklerin benzersiz anahtarini kurmak icin on ek olarak kullanilir.
SAYFA = "tahmin"
# Komsu tablosunun piksel yuksekligi (tablo bu yukseklikte kayar).
ST_YUKSEKLIK = 400
# Sonuc karti ve guvenilirlik kutusunun ortak piksel yuksekligi, iki kart yan yana hizali olsun diye.
KUTU_YUK = 288
# Ekranda gorunen model adi -> model_getir icinde kullanilan kisa ad eslemesi.
MODELLER = {"K-NN": "knn", "Lojistik regresyon": "lr", "Random Forest": "rf", "SVM": "svm"}
# Ca ve thal icin 'bilinmiyor' secenegi: veride bu iki alanda eksik deger olabildigi icin sunulur.
BILINMIYOR = "Bilinmiyor"


# Form alanlarinin baslangic degerleri: sayisal alanlarda medyan (aykiri degerlerden daha az etkilenir), kategorik ve sirali alanlarda en sik deger. Boylece hazir bir 'tipik hasta' ile baslanir.
def _varsayilanlar():
    # Istatistikler yalnizca egitim verisinden hesaplanir (onbellekli).
    st_ = v.istatistikler()
    d = {}
    for c in OZELLIKLER:
        if c in SAYISAL:
            # oldpeak ondalikli oldugu icin float, diger sayisal alanlar tam sayi (formdaki adim tipiyle uyumlu).
            d[c] = float(st_["medyan"][c]) if c == "oldpeak" else int(st_["medyan"][c])
        else:
            d[c] = int(st_["mod"][c])
    return d


# Her alan icin st.session_state anahtari f_<ozellik> bicimindedir. Session state: Streamlit'in kullanici etkilesimleri arasinda degerleri sakladigi sozluk.
def _baslat():
    """Form alanlarinin ilk degerleri (veri medyani ya da en sik deger)."""
    if "f_age" not in st.session_state:
        # Form alanlari silindiyse (oturum yenilendi) PDF durumu da sifirlanir, boylece eski PDF bildirimi yeni oturumda kalmaz.
        st.session_state["pdf_sonuc"] = None
        st.session_state["pdf_aktif"] = False
        st.session_state["pdf_onay"] = None
        st.session_state.pop("pdf_islenen", None)
    # setdefault: anahtar yoksa baslangic degerini koyar, varsa kullanicinin girdigine dokunmaz.
    for c, x in _varsayilanlar().items():
        st.session_state.setdefault(f"f_{c}", x)
    st.session_state.setdefault("pdf_sonuc", None)
    st.session_state.setdefault("pdf_aktif", False)
    st.session_state.setdefault("pdf_onay", None)
    st.session_state.setdefault("pdf_n", 0)


# Iki degeri sayi olarak karsilastirir (1 ile 1.0 esit sayilir). Sayiya cevrilemezse oldugu gibi karsilastirir.
def _esit(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


# PDF'ten gelen bir degerin kullanici tarafindan degistirilip degistirilmedigini rozetle gosterir.
def _rozet(c):
    """Alan etiketine eklenecek kucuk rozet (PDF'ten gelen / duzeltilen / eksik)."""
    sn = st.session_state.get("pdf_sonuc")
    # PDF yuklenmediyse ya da okuma basarisizsa rozet gosterilmez.
    if not st.session_state.get("pdf_aktif") or sn is None:
        return ""
    # gelen: PDF'ten okunan deger. simdi: formdaki guncel deger. Ikisini karsilastirarak rozet secilir.
    gelen = sn.degerler.get(c)
    simdi = st.session_state.get(f"f_{c}")
    # PDF'te bu alan yoksa: form de bossa 'Eksik', elle doldurulduysa 'Elle girildi'.
    if gelen is None:
        return " :orange-badge[Eksik]" if simdi is None else " :gray-badge[Elle girildi]"
    return " :blue-badge[PDF]" if _esit(gelen, simdi) else " :gray-badge[Düzeltildi]"


# Kategorik alan icin acilir liste. index=None: baslangicta secili deger yok, kullanici secmeli.
def _sec(c, etiket, bilinmiyor=False):
    # bilinmiyor=True ise listenin basina 'Bilinmiyor' secenegi eklenir. Liste, kodlari (anahtarlar) tutar.
    secenekler = ([BILINMIYOR] if bilinmiyor else []) + list(v.DEGER_ETIKET[c])
    # format_func: listede kod yerine okunur Turkce etiketi gosterir.
    return st.selectbox(etiket + _rozet(c), secenekler, index=None, key=f"f_{c}", placeholder="Seçin",
                        format_func=lambda k: k if k == BILINMIYOR else v.DEGER_ETIKET[c][k])


# Sayisal alan icin sayi kutusu. Alt ve ust sinir egitim verisinin min ve maks degeridir, boylece veri araligi disinda deger girilemez (model orada guvenilir tahmin yapamaz).
def _sayi(c, etiket, adim, ondalik=False):
    s = v.istatistikler()
    lo, hi = s["min"][c], s["maks"][c]
    et = etiket + _rozet(c)
    # ondalik=True ise float sinirlar ve %.1f gosterim, degilse tam sayi sinirlar.
    if ondalik:
        return st.number_input(et, min_value=float(lo), max_value=float(hi), value=None,
                               step=adim, format="%.1f", key=f"f_{c}", placeholder="Değer girin")
    return st.number_input(et, min_value=int(lo), max_value=int(hi), value=None,
                           step=int(adim), key=f"f_{c}", placeholder="Değer girin")


# PDF'ten okunan degerleri form anahtarlarina yazar. Okunamayan alan None olur ve form bos gorunur.
def _pdf_uygula(sn, ad):
    """Okunan degerleri form alanlarina yazar, okunamayan alan bos kalir."""
    for c in OZELLIKLER:
        d = sn.degerler[c]
        if d is None:
            st.session_state[f"f_{c}"] = None
        # PDF'te 'Bilinmiyor' yazan deger (ca, thal) formdaki ayni metinle eslenir.
        elif d == po.BILINMIYOR:
            st.session_state[f"f_{c}"] = BILINMIYOR
        elif c in SAYISAL:
            st.session_state[f"f_{c}"] = float(d) if c == "oldpeak" else int(d)
        else:
            st.session_state[f"f_{c}"] = int(d)
    # Okuma sonucunu ve dosya adini saklar. PDF'ten gelen degerler kullanici onaylayana kadar tahmine girmez.
    st.session_state["pdf_sonuc"] = sn
    st.session_state["pdf_ad"] = ad
    st.session_state["pdf_aktif"] = True
    st.session_state["pdf_onay"] = None


# PDF kaynakli degerleri siler ve formu baslangic degerlerine dondurur.
def _pdf_temizle():
    for c, x in _varsayilanlar().items():
        st.session_state[f"f_{c}"] = x
    st.session_state["pdf_sonuc"] = None
    st.session_state["pdf_aktif"] = False
    st.session_state["pdf_onay"] = None
    # pdf_n sayaci dosya yukleme kutusunun anahtarinda kullanilir, artinca kutu sifirlanir.
    st.session_state["pdf_n"] += 1
    # Islenen dosya isareti silinir, ayni PDF tekrar yuklenebilsin.
    st.session_state.pop("pdf_islenen", None)


# Formdaki 13 alanin o anki degerlerini bir demet (tuple) olarak dondurur. Onaydan sonra deger degisirse imza farkli cikar ve onay gecersiz olur.
def _imza():
    return tuple(st.session_state.get(f"f_{c}") for c in OZELLIKLER)


# Onay: o anki form imzasini saklar. Tahmin yalnizca onaylanan imza degismediyse yapilir.
def _onayla():
    st.session_state["pdf_onay"] = _imza()


# Basliktaki PDF yukleme dugmesi ve acilir kutusu.
def _pdf_dugmesi():
    """Baslik yanindaki simge dugmesi: acilan kutuda PDF yukleme."""
    # popover: tiklaninca acilan kucuk kutu.
    with st.popover("PDF raporu yükle", help="Bu panelin örnek rapor şablonunu yükleyin"):
        st.html("<p class='pdf-not'>Yalnızca bu panelin kendi rapor şablonu okunur. Okunan değerler forma yazılır, "
                "siz de kontrol edip onaylarsınız. Dosya diske yazılmaz. Yalnızca PDF, en fazla 5 MB.</p>")
        # Yukleme kutusunun anahtari pdf_n ile degisir, boylece 'temizle' sonrasi secilen dosya silinir.
        y = st.file_uploader("PDF raporu seçin", type=["pdf"], key=f"pdf_yukle_{st.session_state['pdf_n']}",
                             label_visibility="collapsed")
    # Ayni dosya her yeniden calistirmada tekrar okunmasin diye file_id ile bir kez islenir.
    if y is not None and st.session_state.get("pdf_islenen") != y.file_id:
        st.session_state["pdf_islenen"] = y.file_id
        # PDF baytlari bellekte okunur, diske yazilmaz.
        sn = po.oku(y.getvalue())
        # Genel hata (sablon degil, sifreli, bos vb.) varsa form doldurulmaz, yalnizca bildirim gosterilir.
        if sn.genel_hata:
            st.session_state["pdf_sonuc"] = sn
            st.session_state["pdf_ad"] = y.name
            st.session_state["pdf_aktif"] = False
        else:
            _pdf_uygula(sn, y.name)


# PDF okuma sonucunu (okunan, reddedilen, genel hata) form ustunde bildirim olarak gosterir.
def _pdf_bildirim():
    """PDF okuma sonucunu form basinda gosterir (eksik ve reddedilen alanlar)."""
    sn = st.session_state.get("pdf_sonuc")
    if sn is None:
        return
    # Dosya adi disaridan geldigi icin HTML'e koymadan once kacislanir (HTML enjeksiyonunu onler).
    ad = tema.kacis(st.session_state.get("pdf_ad", "rapor"))
    if sn.genel_hata:
        st.html(f"<div class='bildirim bhata'><b>{ad} okunamadı.</b><p>{tema.kacis(sn.genel_hata)} Tahmin yapılmadı.</p></div>")
        st.button("Bildirimi kapat", key="pdf_kapat", on_click=_pdf_temizle)
        return
    # n_ok: okunabilen (None olmayan) alan sayisi.
    n_ok = sum(1 for x in sn.degerler.values() if x is not None)
    if sn.hatalar:
        liste = "".join(f"<li><b>{tema.kacis(a)}:</b> {tema.kacis(m)}</li>" for a, m in sn.hatalar)
        st.html(f"<div class='bildirim bhata'><b>{ad}: {n_ok} alan okundu, {len(sn.hatalar)} alan reddedildi.</b>"
                f"<ul>{liste}</ul><p>Reddedilen alanlar boş bırakıldı. Raporu düzeltin ya da değerleri elle girin. "
                "Tüm alanlar dolmadan tahmin yapılmaz.</p></div>")
    else:
        st.html(f"<div class='bildirim'><b>{ad}: {n_ok} alanın hepsi okundu.</b>"
                "<p>Değerler forma yazıldı, PDF'ten gelenlerin yanında mavi PDF rozeti var. "
                "Kontrol edin, gerekirse düzeltin, sonra onaylayın.</p></div>")
    st.button("PDF değerlerini temizle, elle girişe dön", key="pdf_temizle", on_click=_pdf_temizle)


# Hasta formunu cizer ve girilen ham degerleri sozluk olarak dondurur.
def _form():
    g = {}
    # Kart gorunumu icin anahtarli kutu (CSS bu anahtara gore stillenir).
    with st.container(key="kart-form"):
        # Baslik solda, PDF dugmesi sagda: 4'e 1 genislikte iki sutun.
        bas, dug = st.columns([4, 1], vertical_alignment="center")
        with bas:
            st.html("<h3 class='fh'>Hasta bilgileri</h3><p class='fa'>Elle girin ya da PDF raporu yükleyin. "
                    "Başlangıç değerleri veri setinin medyanı ya da en sık değeridir.</p>")
        with dug:
            with st.container(key="pdf_pop"):
                _pdf_dugmesi()
        _pdf_bildirim()
        # Alanlar uc sutunda gruplanir: kisisel, olcumler, testler.
        k1, k2, k3 = st.columns(3)
        with k1:
            st.html("<div class='grp'>Kişisel</div>")
            g["age"] = _sayi("age", "Yaş", 1)
            g["sex"] = _sec("sex", "Cinsiyet")
            g["cp"] = _sec("cp", "Göğüs ağrısı türü")
            # Bos kalan alanlarin Turkce adlari: onay dugmesini kapatmak ve eksik listesini yazmak icin.
            eksik = [v.BILGI[c][0] for c in OZELLIKLER if st.session_state.get(f"f_{c}") is None]
            # Onay adimi yalniz PDF'ten gelen degerlerde istenir, elle girilen degerlerde gerekmez.
            if st.session_state.get("pdf_aktif"):
                # Onayli: onay imzasi guncel imzayla ayni ve bos alan yok.
                onayli = st.session_state.get("pdf_onay") == _imza() and not eksik
                if onayli:
                    st.html("<div class='onay-tamam'><span class='pill p0'>Onaylandı</span>"
                            "<span class='soluk'>Değiştirirseniz yeniden onaylayın.</span></div>")
                else:
                    st.button("Değerleri onayla ve tahmin et", key="pdf_onay_dugme", type="primary",
                              on_click=_onayla, disabled=bool(eksik))
                    if eksik:
                        st.html("<div class='alt-not'>Onaylamak için boş alanları doldurun.</div>")
        with k2:
            st.html("<div class='grp'>Ölçümler</div>")
            g["trestbps"] = _sayi("trestbps", "Kan basıncı (mm Hg)", 1)
            g["chol"] = _sayi("chol", "Kolesterol (mg/dl)", 1)
            g["thalach"] = _sayi("thalach", "En yüksek kalp hızı (atım/dk)", 1)
            g["oldpeak"] = _sayi("oldpeak", "Egzersizle ST çökmesi", 0.1, ondalik=True)
            g["fbs"] = _sec("fbs", "Açlık kan şekeri 120 mg/dl üzeri mi")
        with k3:
            st.html("<div class='grp'>Testler</div>")
            g["exang"] = _sec("exang", "Egzersizle göğüs ağrısı")
            g["slope"] = _sec("slope", "ST segmenti eğimi")
            g["restecg"] = _sec("restecg", "Dinlenme EKG sonucu")
            g["ca"] = _sec("ca", "Boyanan ana damar sayısı", bilinmiyor=True)
            g["thal"] = _sec("thal", "Talyum testi", bilinmiyor=True)
    return g


# Form degerlerini modelin bekledigi tek satirlik tabloya cevirir. 'Bilinmiyor' eksik deger (nan) olur ve modelin icindeki doldurucu (imputer) egitimden ogrendigi degerle doldurur.
def _satir(g):
    # Tum degerler float yapilir, boylece sutun turleri tutarli olur.
    d = {c: (np.nan if g[c] == BILINMIYOR else float(g[c])) for c in OZELLIKLER}
    return pd.DataFrame([d], columns=OZELLIKLER)


# Bir ozellik degerini ekranda gosterilecek metne cevirir (kategorik: etiket, sayisal: sayi).
def _deger_metni(c, x):
    if pd.isna(x):
        return "yok"
    if c in v.DEGER_ETIKET:
        return v.DEGER_ETIKET[c].get(int(x), f"{x:.0f}")
    return tema.tr(x, 1) if c == "oldpeak" else f"{x:.0f}"


# Her yontemin tek cumlelik sade anlatimi. K-NN'deki {k}, calisirken gercek komsu sayisiyla doldurulur.
NASIL = {
    "K-NN": "Hastaya en çok benzeyen {k} hastaya bakar, çoğunluğa uyar.",
    "Lojistik regresyon": "Her özelliğe bir ağırlık verir, etkileri toplayıp hasta olma ihtimaline çevirir.",
    "Random Forest": "Yüzlerce küçük karar ağacı hasta olasılığı tahmin eder, ortalama sonucu belirler.",
    "SVM": "Hasta olan ve olmayan grupları ayıran bir sınır çizer, hastanın sınırın hangi tarafına düştüğüne bakar. "
           "Bu yöntem ihtimal yüzdesi vermez, yalnızca sınıf ve sınıra uzaklık verir.",
}
# Sonuc basliginin ortak satir ici stili (yazi boyutu, kalinlik, satir araligi).
BASLIK_STIL = "margin:16px 0 8px;font-size:24px;font-weight:300;line-height:1.25;letter-spacing:-.02em"


# Secilen yonteme gore sonuc kartini kurar. M: komsulardaki hasta sayisi, N: komsu sayisi, deger: yonteme ozgu skor (K-NN icin kullanilmaz).
def _sonuc_karti(ad, M, N, deger):
    if ad == "K-NN":
        # K-NN: hasta komsularin orani. Ne hasta ne saglikli en az %70 cogunluk yoksa 'Belirsiz' denir.
        oran = M / N
        belirsiz = max(oran, 1 - oran) < 0.7
        # Oran 0,5'ten buyukse cogunluk hastadir. Tam 0,5 (cift K beraberligi) 'Hastalik yok' sayilir.
        etiket = "Hastalık var" if oran > 0.5 else "Hastalık yok"
        sinif = "p1" if oran > 0.5 else "p0"
        uyari = ("<span class='pill pn'>Belirsiz</span>" if belirsiz else f"<span class='pill {sinif}'>{etiket}</span>")
        aciklama = ("Komşular net bir çoğunluk göstermiyor." if belirsiz else "En yakın hastaların çoğunluğuna göre.")
        # Sonuc karti HTML metni olarak kurulur. data-sayi ve data-cb: sayfadaki animasyonun baslangic degerleri (sayac ve ilerleme cubugu).
        govde = (f"<div class='etiket gir'>K-NN sonucu</div>"
                 f"<div class='gir' style='--i:1;{BASLIK_STIL}'>{N} benzer hastanın <span style='font-weight:600' "
                 f"data-sayi='{M}' data-id='kn'>0</span> tanesinde hastalık var.</div>"
                 f"<div class='gir' style='--i:2;margin:16px 0'><div class='iz'><div class='cb c1' data-id='knb' data-cb='{oran:.5f}'></div></div></div>"
                 f"<div class='gir' style='--i:3;display:flex;align-items:center;gap:16px;flex-wrap:wrap'>{uyari}"
                 f"<span class='soluk'>{tema.kacis(aciklama)}</span></div>"
                 f"<div class='soluk gir' style='--i:4;margin-top:16px;font-size:13px'>Bu oran mutlak risk değildir. Yalnızca "
                 f"bu veri setindeki benzer hastaları sayar.</div>")
        yuk = KUTU_YUK
    # SVM: karar fonksiyonunun isareti sinifi belirler (pozitif: hastalik var). Olasilik vermez, yalnizca sinira uzaklik verir.
    elif ad == "SVM":
        etiket = "Hastalık var" if deger > 0 else "Hastalık yok"
        sinif = "p1" if deger > 0 else "p0"
        govde = (f"<div class='etiket gir'>SVM sonucu</div>"
                 f"<div class='gir' style='--i:1;{BASLIK_STIL}'>Sınıf: <span style='font-weight:600'>{etiket}</span></div>"
                 f"<div class='gir' style='--i:2;margin:16px 0 8px;display:flex;gap:16px;align-items:center'>"
                 f"<span class='pill {sinif}'>{etiket}</span><span class='soluk' style='font-size:14px'>Sınıra uzaklık "
                 f"{'+' if deger > 0 else ''}{tema.tr(deger, 2)}</span></div>"
                 f"<div class='soluk gir' style='--i:3;margin-top:16px;font-size:13px'>Bu bir risk yüzdesi değildir. "
                 f"SVM ihtimal vermez, yalnızca sınıf ve sınıra uzaklık verir.</div>")
        yuk = KUTU_YUK
    # Random Forest: deger = (hasta diyen agac sayisi, toplam agac sayisi, modelin tahmin sinifi).
    elif ad == "Random Forest":
        oy, n, tahmin_sinifi = deger
        # Oy orani cubuk icin kullanilir. Model sinifi ise agaclarin olasilik ortalamasindan gelir.
        oran = oy / n
        etiket = "Hastalık var" if tahmin_sinifi == 1 else "Hastalık yok"
        sinif = "p1" if tahmin_sinifi == 1 else "p0"
        # Celiski: model hasta diyor ama agaclarin yarisindan azi hasta diyor (ya da tersi). Cunku sinif, oylarin degil olasiliklarin ortalamasina gore verilir.
        celiski = (tahmin_sinifi == 1) != (oran > 0.5)
        oy_notu = ("Sonuç, ağaçların hasta olasılığı tahminlerinin ortalamasına göre verilir. "
                   + ("Bu hastada oy sayısı ile ortalama farklı yönde, ağaçlar neredeyse yarı yarıya bölünmüş. "
                      if celiski else "Oy sayısı bunun özetidir. ")
                   + "Bu bir risk yüzdesi değildir.")
        govde = (f"<div class='etiket gir'>Random Forest sonucu</div>"
                 f"<div class='gir' style='--i:1;{BASLIK_STIL}'>{n} ağacın <span style='font-weight:600' "
                 f"data-sayi='{oy}' data-id='rfo'>0</span> tanesi hasta dedi.</div>"
                 f"<div class='gir' style='--i:2;margin:16px 0'><div class='iz'><div class='cb c1' data-id='rfb' data-cb='{oran:.5f}'></div></div></div>"
                 f"<div class='gir' style='--i:3'><span class='pill {sinif}'>{etiket}</span></div>"
                 f"<div class='soluk gir' style='--i:4;margin-top:16px;font-size:13px'>{oy_notu}</div>")
        yuk = KUTU_YUK
    # Lojistik regresyon: deger = hasta olma olasiligi (0 ile 1). 0,5'ten buyukse hastalik var.
    else:
        p = deger
        etiket = "Hastalık var" if p > 0.5 else "Hastalık yok"
        sinif = "p1" if p > 0.5 else "p0"
        govde = (f"<div class='etiket gir'>Lojistik regresyon sonucu</div>"
                 f"<div class='gir' style='--i:1;margin:16px 0 4px'><span class='buyuk' data-sayi='{p * 100:.3f}' data-ond='0' "
                 f"data-on='%' data-id='ol'>0</span></div>"
                 f"<div class='soluk gir' style='--i:2;font-size:14px'>Modelin hastalık var skoru</div>"
                 f"<div class='gir' style='--i:3;margin:16px 0'><div class='iz'><div class='cb c1' data-id='olb' data-cb='{p:.5f}'></div></div></div>"
                 f"<div class='gir' style='--i:4'><span class='pill {sinif}'>{etiket}</span></div>"
                 f"<div class='soluk gir' style='--i:5;margin-top:16px;font-size:13px'>Bu skor mutlak risk değildir. Modelin "
                 f"bu veriden öğrendiği bir değerdir.</div>")
        yuk = KUTU_YUK
    # Hazirlanan HTML kartini sabit yukseklikli bir cerceve icinde cizer.
    tema.cerceve(govde, yuk, SAYFA + ":sonuc")


# Secilen modelin dis capraz dogrulamadaki basarisini (ortalama ve standart sapma) gosterir.
# Egitim verisindeki skor bilerek gosterilmez, cunku iyimser olur.
def _guvenilirlik_kutusu(ad):
    g = v.guvenilirlik(ad)
    # Katman sayisi / tekrar sayisi = kat sayisi (ipucu metninde gosterilir).
    kat = g["n_katman"] // g["tekrar"]
    ipucu = (f"Bu sayı, modelin eğitimde hiç görmediği hastalar üzerinde {g['n_katman']} testin ortalamasıdır "
             f"({kat} kat x {g['tekrar']} tekrar). Parantezdeki aralık ortalamanın bir standart sapma altı ve "
             f"üstüdür (standart sapma {tema.puan(g['std'])}) ve testler arasındaki dalgalanmayı gösterir. "
             "Eğitim verisindeki skor gösterilmez, çünkü iyimser olurdu. Veri yalnızca 303 hastadan oluştuğu için aralık geniştir.")
    # Kutu ve ipucu metni HTML oldugu icin degiskenler kacislanarak yerlestirilir.
    st.html("<div class='kart kutu'><div class='etiket'>Bu modele ne kadar güvenilir? "
            f"<span class='ipu' tabindex='0' role='img' aria-label='Ayrıntı' data-ipucu='{tema.kacis(ipucu)}'>i</span></div>"
            f"<div class='kutu-sayi'>{g['sayi']}</div>"
            f"<div class='kutu-aralik'>({g['aralik_ek']})</div>"
            f"<p class='alt'>{tema.kacis(ad)} modelinin, hiç görmediği hastalardaki doğruluğu. Bu hastanın sonucunun "
            "doğru olacağı anlamına gelmez, modelin genel başarısıdır.</p></div>")


# Secilen yonteme ozgu gerekce karti (sag sutun).
def _neden(ad, Xq, y_, X):
    """Secilen yonteme ozgu gerekce karti (sag sutun)."""
    # K-NN'in gerekcesi zaten komsu tablosunda gosterilir, burada ek kart yok.
    if ad == "K-NN":
        return
    if ad == "Lojistik regresyon":
        # Lojistik regresyon: her ozelligin ortalama hastaya gore karar degerine katkisi.
        # Katki = katsayi x (hastanin degeri - egitim ortalamasi).
        etki, taban, karar = v.lr_etkileri(Xq)
        # Mutlak degeri en buyuk 8 etki gosterilir.
        en = sorted(etki.items(), key=lambda t: -abs(t[1]))[:8]
        satirlar = []
        for c, e in en:
            x = Xq.iloc[0][c]
            deger = "Bilinmiyor" if pd.isna(x) else _deger_metni(c, x)
            satirlar.append((f"{v.BILGI[c][0]}: {deger}", e))
        tema.etki_grafigi(satirlar, SAYFA + ":neden", 430)
    elif ad == "Random Forest":
        onem = list(v.rf_onemleri().items())[:5]
        # Random Forest: genel ozellik onemi, en onemli 5 ozellik.
        tema.onem_listesi([(v.BILGI[c][0], f) for c, f in onem], SAYFA + ":neden", 328)
    else:
        # SVM: hastanin karar degeri, egitim hastalarindaki en buyuk mutlak degere gore olceklenip cubukta gosterilir.
        tema.svm_cubugu(float(v.model_getir("svm").decision_function(Xq)[0]), v.svm_olcegi(), SAYFA + ":neden", 252)


# Bir bilgi kutusu: tahmin yapilamadigi durumlarda nedenini yazar. Metinler kacislanir.
def _bekleme(baslik, metin):
    st.html(f"<div class='kart kutu'><div class='etiket'>{tema.kacis(baslik)}</div>"
            f"<p class='alt' style='margin-top:8px'>{tema.kacis(metin)}</p></div>")


# Panelin ana akisi: form, hazirlik kontrolu, model secimi, sonuc, gerekce ve harita.
def goster():
    _baslat()
    # Egitim verisi (onbellekli). Hasta girdileri diske yazilmaz.
    X, y = v.veri()
    tema.baslik("Tahmin", "Benzer hastalara bakın",
             "Değerleri girin ya da PDF raporu yükleyin, bir yöntem seçin. Yöntem hastanıza bakıp sonucu ve nedenini gösterir.")
    st.html("<div class='adimlar'>"
            "<div class='adim'><span class='no'>1</span><span>Değerleri girin ya da PDF yükleyin.</span></div>"
            "<div class='adim'><span class='no'>2</span><span>PDF ise değerleri kontrol edip onaylayın.</span></div>"
            "<div class='adim'><span class='no'>3</span><span>Sonuç ve nedeni aşağıda.</span></div></div>")
    # Form cizilir. Doluluk kontrolleri asagida, tahminden once yapilir.
    g = _form()
    # Bos alan varsa tahmin yapilmaz, eksik alanlarin adi yazilir.
    eksik = [v.BILGI[c][0] for c in OZELLIKLER if g.get(c) is None]
    sn = st.session_state.get("pdf_sonuc")
    # PDF okunamadiysa tahmin yapilmaz.
    if sn is not None and sn.genel_hata:
        _bekleme("PDF okunamadı, tahmin yapılmadı", "Bildirimi kapatıp elle girişe dönebilir ya da başka bir rapor yükleyebilirsiniz.")
        return
    # PDF'ten gelen degerler kullanici onaylamadan tahmine girmez.
    hazir = not eksik
    if hazir and st.session_state.get("pdf_aktif"):
        hazir = st.session_state.get("pdf_onay") == _imza()
    if not hazir:
        if eksik:
            _bekleme("Tahmin için değerler eksik", "Boş alanlar: " + ", ".join(eksik) + ". Doldurulmadan tahmin yapılmaz.")
        else:
            _bekleme("Onay bekleniyor", "PDF'ten okunan değerleri kontrol edin, sonra \"Değerleri onayla ve tahmin et\" "
                     "düğmesine basın. Onaylanmadan tahmin yapılmaz.")
        return
    # Form degerleri tek satirlik tabloya cevrilir. Model secimi yatay dugmelerle yapilir.
    Xq = _satir(g)
    ad = st.radio("Model", list(MODELLER), key="model_sec", horizontal=True, label_visibility="collapsed")
    st.html(f"<div class='nasil'><h3>Bu yöntem nasıl karar verir?</h3><p>{tema.kacis(NASIL[ad].format(k=v.model_getir('knn').named_steps['knn'].n_neighbors))}</p></div>")
    # Komsular ve harita her yontem icin K-NN modelinden hesaplanir. Model ve on isleme, tum veriyle egitilmis tek kopyadir.
    knn = v.model_getir("knn")
    # knn[:-1]: son adim (siniflandirici) haric on isleme adimlari. Hasta, egitimdeki ayni doldurma, olcekleme ve kodlamadan gecerek komsu uzayina tasinir.
    zq = knn[:-1].transform(Xq)
    # kneighbors: en yakin K egitim hastasinin uzakliklari ve satir numaralari.
    mesafe, idx = knn.named_steps["knn"].kneighbors(zq)
    mesafe, idx = mesafe[0], idx[0]
    # N: komsu sayisi (K). M: bu komsulardan hastalik etiketi 1 olanlarin sayisi.
    N = len(idx)
    M = int(y.iloc[idx].sum())
    # Yonteme gore skor: SVM karar degeri, RF agac oylari, LR olasiligi. K-NN icin skor gerekmez.
    if ad == "K-NN":
        deger = None
    elif ad == "SVM":
        deger = float(v.model_getir("svm").decision_function(Xq)[0])
    elif ad == "Random Forest":
        deger = v.rf_oylari(Xq)
    else:
        deger = float(v.model_getir("lr").predict_proba(Xq)[0, 1])
    # Sonuc karti ve guvenilirlik kutusu yan yana.
    c1, c2 = st.columns(2)
    with c1:
        _sonuc_karti(ad, M, N, deger)
    with c2:
        _guvenilirlik_kutusu(ad)
    # K-NN seciliyse komsu tablosu, degilse yonteme ozgu gerekce karti gosterilir.
    if ad == "K-NN":
        # Tablo basliklari: hastalik etiketi, uzaklik, 13 ozellik.
        basliklar = ["Hastalık", "Benzerlik uzaklığı"] + [v.BILGI[c][0] for c in OZELLIKLER]
        satirlar = []
        for r, i in enumerate(idx):
            et = int(y.iloc[i])
            pill = f"<span class='pill {'p1' if et else 'p0'}'>{'Var' if et else 'Yok'}</span>"
            # Tablodaki degerler ham (olceklenmemis) birimlerdedir, okuyucu icin anlasilir olsun diye.
            satirlar.append([pill, tema.tr(mesafe[r], 2)] + [tema.kacis(_deger_metni(c, X.iloc[i][c])) for c in OZELLIKLER])
        tema.tablo_kart(f"En yakın {N} hasta",
                     "Benzerlik uzaklığı: küçük, daha benzer demektir. Değerler özgün birimlerde (kan basıncı mm Hg, "
                     "kolesterol mg/dl, kalp hızı atım/dk). Tablo kendi içinde kayar, yana ve aşağı kaydırabilirsiniz.",
                     basliklar, satirlar, sag_hizali=(1,), ad_sutunu=False, yukseklik=ST_YUKSEKLIK)
    else:
        _neden(ad, Xq, y, X)

    # Hasta haritasi: 13 ozellikten olusan, on isleme (one-hot) sonrasi 25 sutunlu veri PCA ile 2 eksene indirilir (yalnizca gorsel, tahmin degil).
    tema.bolum("Hasta haritası", "", "303 hastanın ölçümlerini iki eksene özetler. Yeni hastanız elmas işaretiyle gösterilir, "
            "birbirine yakın noktalar benzer hastalardır.")
    h = v.knn_harita()
    # Yeni hasta, egitim hastalariyla ayni PCA donusumuyle haritaya yerlestirilir.
    pq = h["pca"].transform(zq)[0]
    nok = []
    # Her egitim hastasi icin fare ile ustune gelince cikan kisa bilgi metni hazirlanir.
    for i in range(len(X)):
        r = X.iloc[i]
        ip = (f"{'Hastalık var' if y.iloc[i] else 'Hastalık yok'}: yaş {r['age']:.0f}, "
              f"{_deger_metni('sex', r['sex']).lower()}, kolesterol {r['chol']:.0f}")
        nok.append((float(h["P"][i, 0]), float(h["P"][i, 1]), int(y.iloc[i]), ip))
    # vy: iki eksenin aciklayabildigi varyans orani. Eksen adlarina yazilir.
    vy = h["varyans"]
    tema.dagilim_haritasi(nok, SAYFA + ":harita", 600,
                       f"Benzerlik ekseni 1 (%{vy[0] * 100:.0f})", f"Benzerlik ekseni 2 (%{vy[1] * 100:.0f})",
                       # K-NN seciliyse komsulara ait noktalar haritada vurgulanir.
                       yeni=(float(pq[0]), float(pq[1])), komsular=[int(i) for i in idx] if ad == "K-NN" else [])
    # Harita 25 sutunlu uzayi 2 eksene sikistirdigi icin bilgi kaybi uyarisi yazilir.
    if ad == "K-NN":
        st.html(f"<div class='not'>Harita, 13 özelliği iki eksene sıkıştırır ve bilginin yalnızca %{sum(vy) * 100:.0f}'ini taşır. "
                "Bu yüzden gerçekte yakın olan komşular haritada yan yana görünmeyebilir.</div>")
    else:
        st.html("<div class='not'>Harita yalnızca hastanın veri içindeki konumunu gösterir, seçili yöntemin nedenini göstermez. "
                f"Harita, 13 özelliği iki eksene sıkıştırır ve bilginin yalnızca %{sum(vy) * 100:.0f}'ini taşır.</div>")


# Tema (acik / koyu) arasinda gecis yapar.
def _tema_degistir():
    st.session_state["tema"] = "koyu" if st.session_state["tema"] == "acik" else "acik"


# Sayfa iskeleti: sayfa ayari, tema, tibbi uyari, tema dugmesi ve tahmin sayfasi.
def sayfa():
    """Sayfa iskeleti (tema, uyari, tema dugmesi) ve tahmin sayfasi."""
    st.set_page_config(page_title="Kalp hastalığı risk analizi", layout="wide",
                       initial_sidebar_state="collapsed")
    # Varsayilan tema acik.
    st.session_state.setdefault("tema", "acik")
    # CSS dizesi sayfaya eklenir (unsafe_allow_html: yalnizca kendi urettigimiz CSS icin).
    st.markdown(tema.css(st.session_state["tema"]), unsafe_allow_html=True)
    # Tibbi uyari her sayfada en ustte gosterilir.
    st.html("<div class='uyari'>Eğitim amaçlıdır, doktor yerine geçmez.</div>")
    with st.container(key="tema_kutu"):
        st.button("Tema", key="tema_dugme", on_click=_tema_degistir, help="Açık ve koyu tema arasında geçiş")
    goster()


# Dosya dogrudan 'streamlit run' ile calistirildiginda sayfa kurulur.
if __name__ == "__main__":
    sayfa()
