"""Renk paletleri, ortak CSS (acik ve koyu tema) ve animasyonlu HTML/SVG/CSS/JS bilesenleri.

Renkler CSS degiskenleri olarak ana belgeye yazilir. Grafik cerceveleri (iframe, st.iframe ile cizilir) ayni degiskenleri ana belgeden canli okur, boylece tema degisince yeniden yuklenmeden yumusak gecis yapar. Her iframe govdesi seffaftir. Sayilar 0'dan (ya da onceki degerden) sayarak artar, cubuklar buyuyerek cizilir. Onceki degerler (model cikti sayilari, hasta girdisi degil) sessionStorage'da tutulur ve sekme kapaninca silinir, boylece model ya da olcut degisince cubuklar eski degerinden yeni degerine gider.
"""
# html: kullanici metnini HTML'de guvenli hale getirmek (kacislamak) icin. json: sayfa adini JavaScript'e dogru tirnaklanmis aktarmak icin. streamlit: iframe ve HTML cizimi.
import html as _html
import json

import streamlit as st

# Renk paletleri: acik ve koyu tema icin ayni anahtarlar. Anahtarlar CSS degiskeni (--t-<ad>) olur.
# bg: sayfa zemini, yuzey: kart zemini, yazi/soluk: ana ve ikincil yazi, cizgi: ince kenarlik, alan: girdi kutusu zemini, vurgu: duyuru rengi, sinif0/sinif1: hastalik yok / var renkleri, bar: ust uyari seridi, golge: kart golgesi, secili: secili segment, iz: cubuk arka plani, diger: ikincil isaret rengi.
PALETLER = {
    "acik": {
        "bg": "#f5f5f7", "yuzey": "#ffffff", "yazi": "#1d1d1f",
        "soluk": "#6e6e73", "cizgi": "rgba(0,0,0,0.09)", "alan": "#ececf0",
        "vurgu": "#0071e3", "sinif0": "#12a4b4", "sinif1": "#f26b0f",
        "bar": "rgba(245,245,247,0.78)",
        "uyari": "rgba(255,255,255,0.7)", "golge": "0 1px 2px rgba(0,0,0,0.04), 0 8px 24px rgba(0,0,0,0.05)",
        "secili": "#ffffff", "iz": "rgba(0,0,0,0.06)", "diger": "#9a9aa0",
    },
    "koyu": {
        "bg": "#000000", "yuzey": "#1c1c1e", "yazi": "#f5f5f7",
        "soluk": "#a1a1a6", "cizgi": "rgba(255,255,255,0.12)", "alan": "#2c2c2e",
        "vurgu": "#2997ff", "sinif0": "#3cc4d4", "sinif1": "#ff9f0a",
        "bar": "rgba(22,22,24,0.72)",
        "uyari": "rgba(28,28,30,0.7)", "golge": "0 1px 2px rgba(0,0,0,0.4), 0 8px 24px rgba(0,0,0,0.35)",
        "secili": "#48484a", "iz": "rgba(255,255,255,0.09)", "diger": "#6e6e73",
    },
}

# Sayfa yazi tipi: sistem yazi tipleri sirayla denenir, hicbiri yoksa sans-serif.
YAZI_TIPI = ('-apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", '
             '"Segoe UI", sans-serif')


# Secilen temanin renklerini ':root' icine yazilacak CSS degiskeni bildirimlerine cevirir.
def degiskenler(tema):
    """:root icine yazilacak degisken bildirimleri."""
    return ";".join(f"--t-{ad}:{deger}" for ad, deger in PALETLER[tema].items())


# Tema dugmesinin simgesi: SVG metni veri URI'si olarak dugmenin arka planina konur.
# Acik temada ay, koyu temada gunes cizilir (basilinca digerine gecilecegini gosterir).
def _simge(tema):
    """Tema dugmesi SVG simgesi (acikta ay, koyuda gunes), veri URI olarak."""
    # URI icinde '#' karakteri kullanilamayacagi icin %23 ile kodlanir.
    renk = PALETLER[tema]["yazi"].replace("#", "%23")
    if tema == "acik":
        yol = ("<path d='M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z' "
               f"fill='none' stroke='{renk}' stroke-width='1.8' stroke-linejoin='round'/>")
    else:
        # Gunes isinlari: 45 derecelik adimlarla 8 cizgi, merkez etrafinda dondurulerek cizilir.
        isin = "".join(
            f"<line x1='12' y1='2.5' x2='12' y2='5' transform='rotate({a} 12 12)'/>"
            for a in range(0, 360, 45))
        yol = (f"<circle cx='12' cy='12' r='4' fill='none' stroke='{renk}' stroke-width='1.8'/>"
               f"<g stroke='{renk}' stroke-width='1.8' stroke-linecap='round'>{isin}</g>")
    return (f"url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' "
            f"viewBox='0 0 24 24'>{yol}</svg>\")")


# PDF yukleme dugmesinin simgesi (belge ve yukari ok), ayni veri URI yontemiyle.
def _simge_yukle(tema):
    """PDF yukleme dugmesi SVG simgesi (belge ve yukari ok), veri URI olarak."""
    renk = PALETLER[tema]["vurgu"].replace("#", "%23")
    yol = (f"<g fill='none' stroke='{renk}' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
           "<path d='M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z'/><path d='M14 3v5h5'/>"
           "<path d='M12 17v-6'/><path d='M9.5 13.5L12 11l2.5 2.5'/></g>")
    return (f"url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' "
            f"viewBox='0 0 24 24'>{yol}</svg>\")")


# Sayfaya enjekte edilen ana CSS metni. Bolumleri sirayla:
# 1) kok degiskenler ve genel yazi/arka plan, Streamlit'in kendi ust bar ve alt bilgisinin gizlenmesi 2) yerlesim: ortalanmis icerik, tema dugmesi, sabit uyari seridi 3) sayfa acilis animasyonu (hareket azaltma tercihi olan kullanicida kapali) 4) yatay radyo secimi segmentli kontrol gibi gorunur 5) form kartlari ve girdi kutulari (acilir liste, sayi kutusu) tema renklerine zorlanir 6) adimlar, yontem kutusu, basliklar, kart, tablo, rozet (pill) ve not stilleri 7) PDF yukleme dugmesi, yukleme alani, bildirimler, dugmeler ve rozetler 8) guvenilirlik kutusu ve ipucu balonu 9) iframe (grafik) cerceveleri ve dar ekran (900 piksel alti) duzeni CSS metni kodun parcasi oldugu icin bu aciklamalar burada, fonksiyonun ustunde yazildi.
def css(tema):
    # Streamlit'in radyo secenegi dugumunun CSS secicisi, birden cok kuralda tekrar kullanilir.
    ok = "[data-testid=\"stRadioOption\"]"
    return f"""<style>
:root{{{degiskenler(tema)};--t-tema-adi:"{tema}";color-scheme:{'dark' if tema == 'koyu' else 'light'}}}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{{background:var(--t-bg)!important;color:var(--t-yazi);
  font-family:{YAZI_TIPI};-webkit-font-smoothing:antialiased}}
.stApp p,.stApp label,.stApp input,.stApp button,.stApp li,.stApp td,.stApp th,.stApp h1,.stApp h2,.stApp h3,
.stApp textarea,.stApp [data-baseweb]{{font-family:{YAZI_TIPI}}}
:where(.stApp,.stApp p,.stApp span,.stApp li){{color:var(--t-yazi)}}
.stApp *{{transition:background-color .35s ease,color .35s ease,border-color .35s ease,box-shadow .35s ease}}
[data-testid="stElementContainer"]:has(style){{display:none}}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer,#MainMenu,
[data-testid="stStatusWidget"]{{display:none!important}}
[data-stale="true"]{{opacity:1!important}}

/* yerlesim: ortalanmis icerik */
.st-key-tema_kutu{{position:fixed;top:3px;right:16px;z-index:60;width:26px;height:26px;padding:0;border:none}}
.st-key-tema_dugme button{{width:26px;height:26px;min-height:0;border-radius:999px;border:1px solid var(--t-cizgi);background-color:var(--t-alan);
  background-repeat:no-repeat;background-position:center;background-size:16px;padding:0;font-size:0}}
.st-key-tema_dugme button p{{font-size:0;color:transparent}}
.st-key-tema_dugme button:hover{{border-color:var(--t-vurgu)}}
.st-key-tema_dugme button:focus-visible{{outline:2px solid var(--t-vurgu);outline-offset:2px}}
[data-testid="stMainBlockContainer"]{{max-width:1200px!important;width:100%;padding:80px 40px 96px!important;margin:0 auto}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]{{gap:24px}}
[data-testid="stHorizontalBlock"]{{gap:24px!important;align-items:stretch}}
[data-testid="stElementContainer"],[data-testid="stHtml"],[data-testid="stMarkdown"]{{width:100%}}
.uyari{{position:fixed;top:0;left:0;right:0;z-index:50;height:32px;display:flex;align-items:center;justify-content:center;
  font-size:12px;color:var(--t-soluk);background:var(--t-bar);backdrop-filter:saturate(180%) blur(22px);-webkit-backdrop-filter:saturate(180%) blur(22px);
  border-bottom:1px solid var(--t-cizgi)}}
[data-testid="stElementContainer"]:has(.uyari){{animation:none!important;height:0;margin:0;min-height:0}}
@media (min-width:901px){{[data-testid="stHorizontalBlock"]{{flex-wrap:nowrap!important}}[data-testid="stColumn"]{{min-width:0!important}}}}

/* sayfa acilis animasyonu */
@keyframes gir{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:none}}}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>[data-testid="stElementContainer"],
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]{{animation:gir .7s cubic-bezier(.2,.7,.2,1) both}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>*:nth-child(2){{animation-delay:.06s}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>*:nth-child(3){{animation-delay:.12s}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>*:nth-child(4){{animation-delay:.18s}}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>*:nth-child(n+5){{animation-delay:.24s}}
@media (prefers-reduced-motion:reduce){{.stApp *,.stApp *::before{{animation:none!important;transition:none!important}}}}

{ok}>div>div:not([data-testid="stMarkdownContainer"]){{display:none!important}}

/* segmentli kontrol (ana alandaki yatay radyo) */
[data-testid="stMain"] [data-testid="stRadioGroup"]{{display:inline-flex;flex-wrap:wrap;gap:4px;background:var(--t-alan);padding:4px;border-radius:999px}}
[data-testid="stMain"] {ok}{{margin:0;padding:6px 16px;border-radius:999px;cursor:pointer}}
[data-testid="stMain"] {ok} p{{font-size:14px;font-weight:500;color:var(--t-soluk)}}
[data-testid="stMain"] {ok}[data-selected="true"]{{background:var(--t-secili);box-shadow:0 1px 3px rgba(0,0,0,.18)}}
[data-testid="stMain"] {ok}[data-selected="true"] p{{color:var(--t-yazi)}}
[data-testid="stMain"] [data-testid="stRadio"]>label{{display:none}}

/* form kartlari ve girdiler */
[data-testid="stMain"] div[class*="st-key-kart"]{{background:var(--t-yuzey);border:1px solid var(--t-cizgi);border-radius:24px;padding:24px;box-shadow:var(--t-golge);gap:16px!important;box-sizing:border-box}}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{{font-size:13px;font-weight:500;color:var(--t-soluk)}}
[data-testid="stSelectbox"] [role="group"],[data-testid="stNumberInputContainer"]{{background:var(--t-alan)!important;border:1px solid transparent!important;border-radius:12px!important;box-shadow:none}}
[data-testid="stSelectbox"] input,[data-testid="stNumberInputField"]{{background:transparent!important;color:var(--t-yazi)!important;-webkit-text-fill-color:var(--t-yazi)!important}}
[data-testid="stSelectbox"] [role="group"]:focus-within,[data-testid="stNumberInputContainer"]:focus-within{{box-shadow:0 0 0 2px var(--t-vurgu)!important}}
[data-testid="stSelectbox"] button,[data-testid="stNumberInputContainer"] button,[data-testid="stNumberInputContainer"]>div{{background:transparent!important;color:var(--t-soluk)!important;border-color:transparent!important}}
[data-testid="stSelectbox"] svg,[data-testid="stNumberInputContainer"] svg{{fill:var(--t-soluk);color:var(--t-soluk)}}
[data-testid="stSelectboxVirtualDropdown"],[role="listbox"],[role="dialog"]{{background:var(--t-yuzey)!important;color:var(--t-yazi)!important}}
[data-testid="stSelectboxVirtualDropdown"]{{border:1px solid var(--t-cizgi);border-radius:12px;box-shadow:var(--t-golge)}}
[role="option"]{{background:transparent!important;color:var(--t-yazi)!important}}
[role="option"]:hover,[role="option"][data-focused="true"],[role="option"][aria-selected="true"]{{background:var(--t-alan)!important}}
[role="option"] *{{color:var(--t-yazi)!important}}
[data-testid="stTooltipContent"]{{background:var(--t-yuzey)!important;color:var(--t-yazi)!important;border:1px solid var(--t-cizgi)}}

.alt-not{{font-size:13px;line-height:1.5;color:var(--t-soluk)}}
/* adimlar ve yontem kutusu */
.adimlar{{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}}
.adim{{display:flex;align-items:center;gap:16px;background:var(--t-yuzey);border:1px solid var(--t-cizgi);border-radius:24px;padding:16px 24px;box-shadow:var(--t-golge);font-size:15px;font-weight:500;color:var(--t-yazi)}}
.adim .no{{flex:none;width:32px;height:32px;border-radius:999px;background:var(--t-vurgu);color:#fff;display:flex;align-items:center;justify-content:center;font-weight:600;font-size:15px}}
.nasil{{background:var(--t-yuzey);border:1px solid var(--t-cizgi);border-radius:24px;padding:16px 24px;box-shadow:var(--t-golge)}}
.nasil h3{{font-size:15px;font-weight:600;margin:0 0 4px;color:var(--t-yazi)}}
.nasil p{{font-size:14px;line-height:1.5;margin:0;color:var(--t-soluk)}}
/* form basliklari */
.fh{{font-size:21px;font-weight:600;letter-spacing:-.01em;margin:0;color:var(--t-yazi)}}
.fa{{font-size:14px;color:var(--t-soluk);margin:4px 0 0}}
.grp{{font-size:13px;font-weight:600;color:var(--t-vurgu);padding-top:8px;border-top:1px solid var(--t-cizgi)}}
div[class*="st-key-kart-form"] [data-testid="stHorizontalBlock"]{{gap:24px!important}}
div[class*="st-key-kart-form"] [data-testid="stVerticalBlock"]{{gap:16px}}
/* yazi ogeleri */
.baslik{{padding:0}}
.eyebrow{{font-size:15px;font-weight:600;color:var(--t-vurgu);margin:0 0 8px}}
.baslik h1{{font-size:48px;line-height:1.1;font-weight:600;letter-spacing:-.028em;margin:0 0 16px;color:var(--t-yazi)}}
.baslik p.ozet{{font-size:20px;line-height:1.45;font-weight:400;color:var(--t-soluk);margin:0;max-width:760px}}
.bolum{{padding-top:24px}}
.bolum h2{{font-size:28px;line-height:1.2;font-weight:600;letter-spacing:-.02em;margin:0 0 8px;color:var(--t-yazi)}}
.bolum p{{font-size:16px;line-height:1.5;color:var(--t-soluk);margin:0;max-width:800px}}
.bolum p.nedir b{{color:var(--t-vurgu);font-weight:600}}
.kart{{background:var(--t-yuzey);border:1px solid var(--t-cizgi);border-radius:24px;padding:24px;box-shadow:var(--t-golge);width:100%;box-sizing:border-box}}
.kart h3{{font-size:21px;font-weight:600;letter-spacing:-.01em;margin:0 0 8px;color:var(--t-yazi)}}
.kart .alt{{font-size:14px;line-height:1.5;color:var(--t-soluk);margin:0 0 16px}}
.kart .tasma{{overflow-x:auto}}
.kart .tasma.kayar{{max-height:var(--yuk,none);overflow-y:auto}}
.tablo{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
.tablo thead th{{position:sticky;top:0;background:var(--t-yuzey);text-align:left;font-size:12px;font-weight:600;color:var(--t-soluk);
  padding:8px 12px;border-bottom:1px solid var(--t-cizgi);white-space:nowrap;z-index:1}}
.tablo td{{padding:12px;border-bottom:1px solid var(--t-cizgi);vertical-align:middle;color:var(--t-yazi)}}
.tablo tbody tr:last-child td{{border-bottom:none}}
.tablo th:first-child,.tablo td:first-child{{padding-left:0}}
.tablo th:last-child,.tablo td:last-child{{padding-right:0}}
.tablo th.s,.tablo td.s{{text-align:right}}
.tablo td.ad{{font-weight:600}}
.pill{{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}}
.pill.p0{{background:color-mix(in srgb,var(--t-sinif0) 18%,transparent);color:var(--t-sinif0)}}
.pill.p1{{background:color-mix(in srgb,var(--t-sinif1) 18%,transparent);color:var(--t-sinif1)}}
.pill.pn{{background:var(--t-alan);color:var(--t-soluk)}}
.not{{border-left:3px solid var(--t-vurgu);padding:8px 0 8px 16px;font-size:16px;line-height:1.5;color:var(--t-yazi)}}

/* PDF yukleme dugmesi (baslik yaninda) ve bildirimler */
.st-key-pdf_pop{{display:flex;flex-direction:column;align-items:flex-end;width:100%}}
.st-key-pdf_pop>div,.st-key-pdf_pop [data-testid="stPopover"]{{width:auto}}
.st-key-pdf_pop button{{height:36px;min-height:0;border-radius:999px;border:1px solid var(--t-cizgi);background-color:var(--t-alan);
  background-image:{_simge_yukle(tema)};background-repeat:no-repeat;background-position:14px center;background-size:18px;padding:0 16px 0 38px;white-space:nowrap}}
.st-key-pdf_pop button p{{font-size:14px;font-weight:500;color:var(--t-yazi)}}
.st-key-pdf_pop button:hover{{border-color:var(--t-vurgu)}}
.st-key-pdf_pop button svg{{display:none}}
[data-testid="stPopoverBody"]{{background:var(--t-yuzey)!important;border:1px solid var(--t-cizgi)!important;border-radius:18px!important;box-shadow:var(--t-golge);padding:16px!important}}
.pdf-not{{font-size:13px;line-height:1.5;color:var(--t-soluk);margin:0 0 8px}}
[data-testid="stFileUploaderDropzone"]{{background:var(--t-alan)!important;border:1.5px dashed var(--t-cizgi)!important;border-radius:16px!important}}
[data-testid="stFileUploaderDropzone"] *{{color:var(--t-soluk)!important}}
[data-testid="stFileUploaderDropzone"] button{{border-radius:999px!important;background:var(--t-yuzey)!important;border:1px solid var(--t-cizgi)!important}}
[data-testid="stFileUploaderDropzone"] button *{{color:var(--t-yazi)!important}}
[data-testid="stFileUploaderDropzoneInstructions"]{{display:none!important}}
[data-testid="stFileUploaderDropzone"] button{{font-size:0!important}}
[data-testid="stFileUploaderDropzone"] button{{white-space:nowrap;padding:6px 16px!important}}
[data-testid="stFileUploaderDropzone"] button::after{{content:"Dosya seç";font-size:14px;color:var(--t-yazi);white-space:nowrap}}
[data-testid="stFileUploaderDropzone"] button svg,[data-testid="stFileUploaderDropzone"] button span{{display:none!important}}
[data-testid="stFileUploader"] small,[data-testid="stFileUploaderFile"] *{{color:var(--t-soluk)!important}}
.bildirim{{background:color-mix(in srgb,var(--t-vurgu) 10%,transparent);border:1px solid color-mix(in srgb,var(--t-vurgu) 30%,transparent);
  border-radius:16px;padding:16px;font-size:14px;line-height:1.5;color:var(--t-yazi)}}
.bildirim.bhata{{background:color-mix(in srgb,var(--t-sinif1) 10%,transparent);border-color:color-mix(in srgb,var(--t-sinif1) 40%,transparent)}}
.bildirim ul{{margin:8px 0 8px 16px;padding:0}}
.bildirim li{{margin:4px 0}}
.bildirim p{{margin:8px 0 0;color:var(--t-soluk);font-size:13px}}
.onay-tamam{{display:flex;align-items:center;gap:16px;flex-wrap:wrap;font-size:13px}}
[data-testid="stBaseButton-primary"]{{border-radius:999px!important;background:var(--t-vurgu)!important;border:none!important}}
[data-testid="stBaseButton-primary"] p{{color:#fff!important;font-weight:600}}
[data-testid="stBaseButton-primary"]:disabled{{opacity:.4}}
[data-testid="stBaseButton-secondary"]{{border-radius:999px;background:var(--t-alan);border:1px solid var(--t-cizgi)}}
[data-testid="stBaseButton-secondary"] p{{font-size:14px}}
/* rozetler */
.stMarkdownBadge{{font-size:11px!important;font-weight:600;padding:0 8px;border-radius:999px;background:var(--t-alan)!important;color:var(--t-soluk)!important}}
.stMarkdownBadge[style*="237, 245, 255"]{{background:color-mix(in srgb,var(--t-vurgu) 16%,transparent)!important;color:var(--t-vurgu)!important}}
.stMarkdownBadge[style*="255, 246, 237"]{{background:color-mix(in srgb,var(--t-sinif1) 18%,transparent)!important;color:var(--t-sinif1)!important}}
/* kutular (guvenilirlik) */
[data-testid="stElementContainer"]:has(.ipu:hover),[data-testid="stColumn"]:has(.ipu:hover),[data-testid="stElementContainer"]:has(.ipu:focus),[data-testid="stColumn"]:has(.ipu:focus){{position:relative;z-index:100}}
.kutu{{display:flex;flex-direction:column;gap:8px;height:288px;overflow:visible}}
.kutu .etiket{{font-size:14px;font-weight:500;color:var(--t-soluk);display:flex;align-items:center;gap:8px}}
.kutu-sayi{{font-size:40px;line-height:1.1;font-weight:300;letter-spacing:-.02em;font-variant-numeric:tabular-nums}}
.kutu-aralik{{font-size:15px;color:var(--t-soluk);margin-top:-4px}}
.kutu .alt{{margin:0;font-size:13px}}
.ipu{{position:relative;display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:999px;
  border:1px solid var(--t-soluk);font-size:11px;font-weight:600;font-style:italic;color:var(--t-soluk);cursor:help}}
.ipu:hover::after,.ipu:focus::after{{content:attr(data-ipucu);position:absolute;left:-8px;top:26px;z-index:200;width:300px;max-width:70vw;white-space:normal;padding:12px 16px;
  border-radius:12px;background:var(--t-yazi);color:var(--t-yuzey);font-size:12px;font-style:normal;font-weight:400;line-height:1.5;text-align:left;
  box-shadow:var(--t-golge)}}

/* iframe grafik kartlari */
iframe{{display:block;width:100%;border:1px solid var(--t-cizgi)!important;border-radius:24px;box-shadow:var(--t-golge);background:var(--t-yuzey);box-sizing:border-box;color-scheme:normal}}
.st-key-tema_dugme button{{background-image:{_simge(tema)}}}
@media (max-width:900px){{
[data-testid="stAppViewContainer"]{{flex-direction:column;overflow:auto}}
.uyari{{left:0}}
[data-testid="stMainBlockContainer"]{{padding:64px 16px 64px!important}}
.baslik h1{{font-size:32px}}.baslik p.ozet{{font-size:17px}}
[data-testid="stHorizontalBlock"]{{flex-wrap:wrap!important}}
}}
</style>"""


# Asagidaki bilesenler, iframe icinde cizilen grafiklerdir: her biri kendi HTML, CSS ve kucuk JavaScript'iyle bagimsiz bir belge olarak gosterilir.
# --------------------------------------------------------------------------
# Bilesenler
# --------------------------------------------------------------------------
# Iframe'in ilk renk degerleri (acik tema). Gercek renkler JavaScript ile ana sayfadan canli okunur.
ILK_RENKLER = ("--t-bg:#f5f5f7;--t-yuzey:#fff;--t-yazi:#1d1d1f;--t-soluk:#6e6e73;--t-cizgi:rgba(0,0,0,.09);"
            "--t-alan:#ececf0;--t-vurgu:#0071e3;--t-sinif0:#12a4b4;--t-sinif1:#f26b0f;"
            "--t-iz:rgba(0,0,0,.06);--t-diger:#9a9aa0;--t-secili:#fff")

# Iframe icindeki ortak CSS: sifirlanmis kenar bosluklari, animasyonlar (gir, belir, nabiz), rozet, ilerleme cubugu (iz ve cb) ve ipucu balonu. Hareket azaltma tercihinde animasyon kapanir.
TEMEL_CSS = """
:root{""" + ILK_RENKLER + """}
*{box-sizing:border-box;margin:0;padding:0;transition:background-color .35s ease,color .35s ease,border-color .35s ease,fill .35s ease,stroke .35s ease}
html,body{height:100%;background:transparent;color:var(--t-yazi);overflow:hidden;
 font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Inter","Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
body{padding:24px;font-size:14px;line-height:1.4}
@keyframes gir{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes belir{from{opacity:0;transform:scale(.4)}to{opacity:1;transform:none}}
@keyframes nabiz{0%{transform:scale(.6);opacity:.7}100%{transform:scale(2.2);opacity:0}}
.gir{animation:gir .7s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i,0)*70ms)}
.soluk{color:var(--t-soluk)}
.etiket{font-size:14px;font-weight:500;color:var(--t-soluk)}
.buyuk{font-size:56px;line-height:1.05;font-weight:300;letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.pill{display:inline-flex;align-items:center;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}
.p0{background:color-mix(in srgb,var(--t-sinif0) 18%,transparent);color:var(--t-sinif0)}
.p1{background:color-mix(in srgb,var(--t-sinif1) 18%,transparent);color:var(--t-sinif1)}
.pn{background:var(--t-alan);color:var(--t-soluk)}
.iz{position:relative;height:12px;border-radius:999px;background:var(--t-iz);overflow:hidden}
.cb{height:100%;width:0;border-radius:999px;background:var(--t-vurgu);transition:width 1s cubic-bezier(.2,.7,.2,1),background-color .35s ease}
.cb.c0{background:var(--t-sinif0)}.cb.c1{background:var(--t-sinif1)}.cb.cd{background:var(--t-diger)}
.ipucu{position:fixed;pointer-events:none;z-index:9;background:var(--t-yazi);color:var(--t-yuzey);font-size:12px;padding:6px 10px;border-radius:8px;opacity:0;transition:opacity .15s ease;max-width:240px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

# Iframe icindeki ortak JavaScript. Yaptiklari:
# 1) renk(): ana sayfadaki CSS degiskenlerini 150 ms'de bir okuyup iframe'e kopyalar, tema degisince grafik yeniden yuklenmeden renk degistirir.
# 2) say(): sayilari 0'dan (ya da onceki degerden) hedefe dogru sayarak gosterir.
# 3) boyut(): cubuklari onceki genislikten yeni genislige buyutur. Onceki degerler tarayicinin sessionStorage'inda tutulur ve sekme kapaninca silinir.
# 4) fare ucunda ipucu balonu: data-t ozelligi olan ogelerin uzerinde metni gosterir.
# %SAYFA% yer tutucusu, cerceve() icinde sayfa adiyla degistirilir. Sayfa degisince eski degerler silinir.
TEMEL_JS = """
(function(){
 var SAYFA=%SAYFA%;
 var AD=['bg','yuzey','yazi','soluk','cizgi','alan','vurgu','sinif0','sinif1','iz','diger','secili'];
 var son={};
 function renk(){
  try{
   var cs=parent.getComputedStyle(parent.document.documentElement);
   AD.forEach(function(a){var v=cs.getPropertyValue('--t-'+a).trim();
    if(v&&son[a]!==v){son[a]=v;document.documentElement.style.setProperty('--t-'+a,v);}});
  }catch(e){}
 }
 renk(); setInterval(renk,150);
 var AZ=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
 var dep=null; try{dep=window.sessionStorage;}catch(e){}
 try{ if(dep && dep.getItem('vm:sayfa')!==SAYFA){
   Object.keys(dep).filter(function(k){return k.indexOf('vm:')===0;}).forEach(function(k){dep.removeItem(k);});
   dep.setItem('vm:sayfa',SAYFA);} }catch(e){}
 function oku(id,vars){ if(!dep) return vars; var v=dep.getItem('vm:'+id); return v===null?vars:parseFloat(v); }
 function yaz(id,v){ if(dep) try{dep.setItem('vm:'+id,String(v));}catch(e){} }
 function bicim(v,ond,onek,on){return (on||'')+v.toLocaleString('tr-TR',{minimumFractionDigits:ond,maximumFractionDigits:ond})+(onek||'');}
 function say(el){
  var h=parseFloat(el.dataset.sayi),ond=parseInt(el.dataset.ond||'0'),onek=el.dataset.onek||'',on=el.dataset.on||'',id=el.dataset.id;
  var b=id?oku('s'+id,0):0; if(id) yaz('s'+id,h);
  if(AZ||b===h){el.textContent=bicim(h,ond,onek,on);return;}
  var t0=null,sure=1100;
  function adim(t){ if(t0===null)t0=t; var p=Math.min(1,(t-t0)/sure); var e=1-Math.pow(1-p,3);
   el.textContent=bicim(b+(h-b)*e,ond,onek,on); if(p<1)requestAnimationFrame(adim); }
  el.textContent=bicim(b,ond,onek,on); requestAnimationFrame(adim);
 }
 function boyut(el,oz,ozellik){
  var id=el.dataset.id,h=parseFloat(el.dataset[oz]);
  var b=oku(oz+id,0); yaz(oz+id,h);
  el.style[ozellik]=(b*100)+'%'; void el.offsetWidth;
  requestAnimationFrame(function(){requestAnimationFrame(function(){el.style[ozellik]=(h*100)+'%';});});
 }
 window.vmBaslat=function(){
  document.querySelectorAll('[data-sayi]').forEach(say);
  document.querySelectorAll('[data-cb]').forEach(function(e){boyut(e,'cb','width');});
  document.querySelectorAll('[data-cy]').forEach(function(e){boyut(e,'cy','height');});
  document.querySelectorAll('[data-cl]').forEach(function(e){boyut(e,'cl','left');});
 };
 var ip=document.createElement('div'); ip.className='ipucu'; document.body.appendChild(ip);
 document.addEventListener('mousemove',function(ev){
  var t=ev.target&&ev.target.getAttribute&&ev.target.getAttribute('data-t');
  if(t){ip.textContent=t;ip.style.opacity=1;var x=ev.clientX+14,y=ev.clientY+14;
   if(x>window.innerWidth-250)x=ev.clientX-250; ip.style.left=x+'px'; ip.style.top=y+'px';}
  else ip.style.opacity=0;});
 window.addEventListener('load',function(){window.vmBaslat();});
})();
"""


# Sayiyi Turkce ondalik virgullu metne cevirir.
def tr(sayi, ondalik=3):
    """Turkce ondalik virgullu bicim."""
    return f"{sayi:.{ondalik}f}".replace(".", ",")


# 0-1 arasi orani yuzde metnine cevirir.
def yuzde(x, ondalik=1):
    """0-1 orani Turkce yuzde metnine cevirir: 0.8156 -> %81,6"""
    return "%" + tr(x * 100, ondalik)


# 0-1 arasi farki 'puan' olarak gosterir (yuzdeler arasi fark, yuzde degil).
def puan(x, ondalik=1):
    """0-1 farki yuzde puani metnine cevirir: 0.044 -> 4,4 puan"""
    return f"{tr(x * 100, ondalik)} puan"


# Ortalama +- bir standart sapma araligini yuzde metni olarak verir.
def aralik(ort, std):
    """Ortalama +- bir standart sapma: '%83,8 (genelde %79 ile %88 arasi)'."""
    return f"{yuzde(ort)} ({aralik_ek(ort, std)})"


# Yalnizca parantez ici aralik metni. Standart sapma neredeyse sifirsa 'her testte ayni' yazilir.
def aralik_ek(ort, std):
    """Yalnizca parantez ici: 'genelde %79 ile %88 arasi' (sd 0 ise 'her testte ayni')."""
    if std < 1e-9:
        return "her testte aynı"
    # Aralik 0 ile 1 (yuzde 0 ile 100) disina tasmaz.
    alt, ust = max(0.0, ort - std), min(1.0, ort + std)
    return f"genelde {yuzde(alt, 0)} ile {yuzde(ust, 0)} arası"


# Disaridan gelen metni HTML'e guvenle koymak icin ozel karakterleri kacislar.
def kacis(metin):
    return _html.escape(str(metin), quote=True)


# Bir HTML govdesini temel CSS ve JavaScript ile tam bir belge haline getirip iframe olarak cizer.
def cerceve(govde, yukseklik, sayfa, ek_css=""):
    """Govdeyi temel stil ve betikle sarip iframe olarak gosterir."""
    belge = ("<!doctype html><html lang='tr'><head><meta charset='utf-8'><style>"
             + TEMEL_CSS + ek_css + "</style></head><body>" + govde + "<script>"
             + TEMEL_JS.replace("%SAYFA%", json.dumps(sayfa)) + "</script></body></html>")
    st.iframe(belge, height=yukseklik)


# Veri koordinatlarini SVG piksel koordinatlarina cevirecek iki donusum fonksiyonu uretir.
# SVG'de y ekseni asagi dogru arttigi icin y ekseni ters cevrilir. Kenarlarda 40 piksel bosluk birakilir.
def _olcekle(noktalar, g, y):
    bosluk = 40
    xs = [p[0] for p in noktalar]
    ys = [p[1] for p in noktalar]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    # Tum noktalar ayni degerdeyse bolme hatasi olmasin diye payda 1 alinir.
    dx, dy = (x1 - x0) or 1, (y1 - y0) or 1
    return (lambda v: bosluk + (v - x0) / dx * (g - 2 * bosluk),
            lambda v: y - bosluk - (v - y0) / dy * (y - 2 * bosluk))


# PCA haritasi: tum hastalar nokta olarak, yeni hasta elmas olarak, komsular halka ile cizilir.
def dagilim_haritasi(noktalar, sayfa, yukseklik, eksen_x, eksen_y, yeni=None, komsular=(), g=1000, y=490):
    """PCA noktali dagilim haritasi.

    noktalar: [(x, y, etiket, ipucu_metni)], yeni: (x, y) yeni hasta, komsular: halkalanacak nokta indeksleri.
    """
    # Yeni hasta da olcege dahil edilir, boylece harita disina tasmaz.
    fx, fy = _olcekle(noktalar + ([yeni] if yeni else []), g, y)
    # Her egitim hastasi bir daire: sinifa gore renk (s0 / s1), fare ustune gelince ipucu metni.
    daireler = []
    for i, (px, py, et, ip) in enumerate(noktalar):
        # Dairelerin ortaya cikis gecikmesi kademelidir (animasyon icin).
        gecik = (i * 7) % 900
        daireler.append(
            f"<circle class='n s{et}' cx='{fx(px):.1f}' cy='{fy(py):.1f}' r='6' data-t='{kacis(ip)}' "
            f"style='animation-delay:{gecik}ms'/>")
    # Komsulari vurgulayan halkalar.
    halka = "".join(
        f"<circle class='halka' cx='{fx(noktalar[i][0]):.1f}' cy='{fy(noktalar[i][1]):.1f}' r='11'/>"
        for i in komsular)
    # Yeni hasta isareti: nabiz atan daire ve elmas sekli.
    isaret = ""
    if yeni:
        cx, cy = fx(yeni[0]), fy(yeni[1])
        isaret = (f"<g class='yeni'><circle class='nabiz' cx='{cx:.1f}' cy='{cy:.1f}' r='14'/>"
                  f"<path d='M{cx:.1f} {cy - 15:.1f} L{cx + 12:.1f} {cy:.1f} L{cx:.1f} {cy + 15:.1f} "
                  f"L{cx - 12:.1f} {cy:.1f} Z' data-t='Yeni hasta (girdiğiniz değerler)'/></g>")
    # Eksen cizgileri ve eksen adlari (y ekseni adi dik yazilir).
    eks = (f"<line class='eks' x1='40' y1='{y - 40}' x2='{g - 40}' y2='{y - 40}'/>"
           f"<line class='eks' x1='40' y1='40' x2='40' y2='{y - 40}'/>"
           f"<text class='ym' x='{g / 2}' y='{y - 12}' text-anchor='middle'>{kacis(eksen_x)}</text>"
           f"<text class='ym' transform='translate(14 {y / 2}) rotate(-90)' text-anchor='middle'>{kacis(eksen_y)}</text>")
    # SVG belgesi: viewBox olceklenebilir cizim alani, preserveAspectRatio orani korur.
    svg = (f"<svg id='harita' viewBox='0 0 {g} {y}' preserveAspectRatio='xMidYMid meet'>"
           f"{eks}{''.join(daireler)}{halka}{isaret}</svg>")
    # Renk aciklamasi (lejant): sinif renkleri, yeni hasta ve komsu halkasi.
    etiket_lej = ("<span><i style='background:var(--t-sinif0)'></i>Hastalık yok</span>"
                  "<span><i style='background:var(--t-sinif1)'></i>Hastalık var</span>")
    yeni_lej = ""
    if yeni:
        yeni_lej = ("<span><i class='el'></i>Yeni hasta</span>"
                    + ("<span><i class='ha'></i>En yakın komşular</span>" if komsular else ""))
    # Haritaya ozel CSS: lejant, daireler, halkalar, nabiz animasyonu ve eksenler.
    css = """
    body{display:flex;flex-direction:column;gap:16px}
    .lej{display:flex;gap:16px;font-size:14px;color:var(--t-soluk);flex-wrap:wrap}
    .lej i{display:inline-block;width:10px;height:10px;border-radius:999px;margin-right:8px}
    .lej i.el{border-radius:2px;transform:rotate(45deg);background:var(--t-vurgu)}
    .lej i.ha{background:transparent;border:2px solid var(--t-vurgu);width:12px;height:12px;margin-right:8px}
    #harita{flex:1;min-height:0;width:100%}
    .n{opacity:.85;animation:belir .7s cubic-bezier(.2,.7,.2,1) both;transform-box:fill-box;transform-origin:center;transition:fill .6s ease}
    .n:hover{opacity:1;stroke:var(--t-yazi);stroke-width:2}
    .s0{fill:var(--t-sinif0)}.s1{fill:var(--t-sinif1)}
    .halka{fill:none;stroke:var(--t-vurgu);stroke-width:2.5;animation:belir .8s ease .9s both;transform-box:fill-box;transform-origin:center}
    .yeni path{fill:var(--t-vurgu);stroke:var(--t-yuzey);stroke-width:2.5;animation:belir .8s ease 1.1s both;transform-box:fill-box;transform-origin:center}
    .nabiz{fill:var(--t-vurgu);transform-box:fill-box;transform-origin:center;animation:nabiz 2.2s ease-out 1.6s infinite}
    .eks{stroke:var(--t-cizgi);stroke-width:1.5}
    .ym{fill:var(--t-soluk);font-size:13px}
    """
    # Lejant ve SVG birlikte iframe icinde gosterilir.
    cerceve(f"<div class='lej'>{etiket_lej}{yeni_lej}</div>" + svg, yukseklik, sayfa, css)


# Sayfa basligi: ust etiket, ana baslik ve ozet metni.
def baslik(eyebrow, ana, ozet):
    st.html(f"<div class='baslik'><p class='eyebrow'>{kacis(eyebrow)}</p><h1>{kacis(ana)}</h1>"
            f"<p class='ozet'>{kacis(ozet)}</p></div>")


# Bolum basligi. nedir: 'Bu ne gosteriyor?' tek cumlelik aciklama.
def bolum(ana, aciklama="", nedir=""):
    """Bolum basligi. nedir: 'Bu ne gosteriyor?' tek cumlelik aciklama."""
    ac = f"<p>{kacis(aciklama)}</p>" if aciklama else ""
    nd = f"<p class='nedir' style='margin-top:8px'><b>Bu ne gösteriyor?</b> {kacis(nedir)}</p>" if nedir else ""
    st.html(f"<div class='bolum'><h2>{kacis(ana)}</h2>{ac}{nd}</div>")


# Hucreleri hazir HTML olan tablo karti. sag_hizali: saga yaslanacak sutun numaralari.
# yukseklik verilirse tablo bu yukseklikte kendi icinde kayar ve baslik satiri yapiskan kalir.
def tablo_kart(baslik_metni, alt, basliklar, satirlar, sag_hizali=(), ad_sutunu=True, yukseklik=None):
    """HTML tablo karti. satirlar: hucre HTML dizeleri listesi (hazir kacislanmis)."""
    # Baslik hucreleri.
    th = "".join(f"<th class='{'s' if i in sag_hizali else ''}'>{kacis(b)}</th>" for i, b in enumerate(basliklar))
    # Govde satirlari: ilk sutun ad_sutunu ise kalin yazilir. Hucre metinleri onceden kacislanmis gelir.
    govde = ""
    for satir in satirlar:
        hc = ""
        for i, h in enumerate(satir):
            sinif = ("s " if i in sag_hizali else "") + ("ad" if (i == 0 and ad_sutunu) else "")
            hc += f"<td class='{sinif.strip()}'>{h}</td>"
        govde += f"<tr>{hc}</tr>"
    ust = f"<h3>{kacis(baslik_metni)}</h3>" if baslik_metni else ""
    alt_h = f"<p class='alt'>{kacis(alt)}</p>" if alt else ""
    st.html(f"<div class='kart'>{ust}{alt_h}<div class='tasma{' kayar' if yukseklik else ''}'{f" style='--yuk:{yukseklik}px'" if yukseklik else ''}><table class='tablo'><thead><tr>{th}</tr></thead>"
            f"<tbody>{govde}</tbody></table></div></div>")


# Lojistik regresyon etki grafigi: isaretli etkiler orta cizginin sagina (hastalik yonu, turuncu) ya da soluna (hastalik yok yonu, teal) cizilir. Cubuk uzunlugu en buyuk mutlak etkiye gore oranlanir.
def etki_grafigi(satirlar, sayfa, yukseklik):
    """satirlar: [(etiket, deger)] isaretli etki. Sagda turuncu (hastalik yonu), solda teal."""
    # En buyuk mutlak etki: oranlamada payda. Hepsi sifirsa 1 alinir.
    en = max((abs(s[1]) for s in satirlar), default=1.0) or 1.0
    govde = ""
    for i, (et, d) in enumerate(satirlar):
        f = min(abs(d) / en, 1.0)
        sol = f if d < 0 else 0
        sag = f if d >= 0 else 0
        govde += (
            f"<div class='er gir' style='--i:{i}'><div class='ead'>{kacis(et)}</div><div class='ez'>"
            f"<div class='yarim sol'><div class='eb c0' data-id='el{i}' data-cb='{sol:.5f}'></div></div>"
            f"<div class='yarim sag'><div class='eb c1' data-id='er{i}' data-cb='{sag:.5f}'></div></div></div></div>")
    # Etki grafigine ozel CSS: iki yarim cubuk alani, orta cizgi ve baslik satiri.
    css = """
    .er{display:grid;grid-template-columns:240px 1fr;column-gap:16px;align-items:center;min-height:36px}
    .ead{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .ez{position:relative;display:grid;grid-template-columns:1fr 1fr;height:16px}
    .liste{position:relative}
    .liste::before{content:"";position:absolute;left:calc(50% + 128px);top:-6px;bottom:-6px;border-left:1px solid var(--t-soluk)}
    .yarim{position:relative;height:100%}
    .eb{position:absolute;top:0;height:100%;width:0;transition:width 1s cubic-bezier(.2,.7,.2,1),background-color .35s ease}
    .sol .eb{right:0;border-radius:8px 0 0 8px;background:var(--t-sinif0)}
    .sag .eb{left:0;border-radius:0 8px 8px 0;background:var(--t-sinif1)}
    .ust{display:grid;grid-template-columns:240px 1fr;gap:16px;margin:16px 0 8px;font-size:12px;font-weight:600}
    .ust div:last-child{display:grid;grid-template-columns:1fr 1fr}
    .ust .l{color:var(--t-sinif0);text-align:left}.ust .r{color:var(--t-sinif1);text-align:right}
    h3{font-size:17px;font-weight:600;letter-spacing:-.01em}
    .alt{font-size:13px;line-height:1.5;color:var(--t-soluk);margin-top:16px}
    """
    # Grafik metni ve aciklama. Iframe icine kurulur.
    govde_t = ("<h3>Hangi özellik ne kadar etki etti?</h3>"
               "<div class='ust'><div></div><div><span class='l'>Hastalık yok</span>"
               "<span class='r'>Hastalık var</span></div></div><div class='liste'>" + govde + "</div>" +
               "<div class='alt'>Çubuklar, bu hastayı ortalama bir hastadan ayıran etkilerdir. Sağdakiler hastalık yönünde, "
               "soldakiler tersine etki eder. En etkili 8 özellik gösterilir.</div>")
    cerceve(govde_t, yukseklik, sayfa, css)


# SVM cubugu: hastanin karar degeri, egitim hastalarindaki en buyuk mutlak degere gore olceklenip 0 ile 1 arasi bir konuma cevrilir. Orta cizgi karar sinirini gosterir.
def svm_cubugu(deger, referans, sayfa, yukseklik):
    """Hasta ve saglikli taraflari olan tek olcek cubugu, hastanin konumu isaretlenir."""
    # Konum: karar degeri / referans, -1 ile 1 arasina kirpilir, 0 ile 1 araligina tasinir (0,5 = sinir).
    f = 0.5 + 0.5 * max(-1.0, min(1.0, deger / referans))
    sinif = "p1" if deger > 0 else "p0"
    etiket = "Hastalık var tarafı" if deger > 0 else "Hastalık yok tarafı"
    govde = (
        "<h3>Hasta, sınırın hangi tarafında?</h3>"
        f"<div class='gir' style='--i:1;margin:24px 0 8px'><span class='pill {sinif}'>{etiket}</span> "
        f"<span class='soluk' style='margin-left:8px;font-size:14px'>Sınıra uzaklık: {'+' if deger > 0 else ''}{tr(deger, 2)}</span></div>"
        "<div class='ol gir' style='--i:2'><div class='yar a'></div><div class='yar b'></div><div class='orta-cizgi'></div>"
        f"<div class='isaret' data-id='svm' data-cl='{f:.5f}'></div></div>"
        "<div class='alt-etiket'><span>Hastalık yok tarafı</span><span>Sınır</span><span>Hastalık var tarafı</span></div>"
        "<div class='alt'>Sınıra uzaklık 0'a ne kadar yakınsa hasta o kadar sınırda demektir. "
        "Bu yöntem nedenini özellik özellik göstermez.</div>")
    # SVM cubuguna ozel CSS: iki yari (teal ve turuncu), kesikli orta cizgi ve hastanin isareti.
    css = """
    h3{font-size:17px;font-weight:600;letter-spacing:-.01em}
    .ol{position:relative;height:16px;margin:32px 0 8px;border-radius:999px;overflow:visible}
    .yar{position:absolute;top:0;bottom:0;width:50%}
    .yar.a{left:0;border-radius:999px 0 0 999px;background:color-mix(in srgb,var(--t-sinif0) 45%,transparent)}
    .yar.b{right:0;border-radius:0 999px 999px 0;background:color-mix(in srgb,var(--t-sinif1) 45%,transparent)}
    .orta-cizgi{position:absolute;left:50%;top:-8px;bottom:-8px;border-left:2px dashed var(--t-soluk)}
    .isaret{position:absolute;top:50%;left:0;width:28px;height:28px;margin:-14px 0 0 -14px;border-radius:999px;background:var(--t-vurgu);
      border:4px solid var(--t-yuzey);box-shadow:0 2px 8px rgba(0,0,0,.3);transition:left 1.1s cubic-bezier(.2,.7,.2,1),background-color .35s ease}
    .alt-etiket{display:flex;justify-content:space-between;font-size:12px;color:var(--t-soluk)}
    .alt{font-size:13px;line-height:1.5;color:var(--t-soluk);margin-top:24px}
    """
    cerceve(govde, yukseklik, sayfa, css)


# Random Forest ozellik onemi: en onemli ozellik en uzun cubuk olacak sekilde oranlanir, yanda gercek yuzde yazilir (tum model icin, hastaya ozel degil).
def onem_listesi(satirlar, sayfa, yukseklik):
    """satirlar: [(ad, oran0_1)] genel ozellik onemi cubuklari."""
    govde = ""
    # En buyuk onem: cubuk uzunlugunu oranlamak icin payda.
    en = max(f for _, f in satirlar)
    for i, (ad, f) in enumerate(satirlar):
        govde += (f"<div class='or gir' style='--i:{i}'><div class='oad'>{kacis(ad)}</div>"
                  f"<div class='iz'><div class='cb' data-id='on{i}' data-cb='{f / en:.5f}'></div></div>"
                  f"<div class='ov' data-sayi='{f * 100:.3f}' data-ond='0' data-on='%' data-id='onv{i}'>0</div></div>")
    # Onem listesine ozel CSS: ad, cubuk ve yuzde icin uc sutunlu satir duzeni.
    css = """
    h3{font-size:17px;font-weight:600;letter-spacing:-.01em}
    .or{display:grid;grid-template-columns:220px 1fr 56px;gap:16px;align-items:center;height:36px}
    .oad{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .ov{text-align:right;font-size:13px;font-variant-numeric:tabular-nums}
    .iz{height:10px}
    .alt{font-size:13px;line-height:1.5;color:var(--t-soluk);margin-top:16px}
    """
    # Baslik, cubuklar ve aciklama notu tek iframe icinde gosterilir.
    cerceve("<h3>En önemli 5 özellik (tüm model için)</h3><div style='height:12px'></div>" + govde +
            "<div class='alt'>Bu, modelin genel olarak hangi özelliklere çok baktığını gösterir, bu hastaya özel değildir. "
            "Yüzdeler toplam önemin payıdır.</div>", yukseklik, sayfa, css)
