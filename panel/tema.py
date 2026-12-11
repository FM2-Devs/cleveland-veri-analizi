"""Renk paletleri ve ortak CSS (acik ve koyu tema).

Renkler CSS degiskenleri olarak ana belgeye yazilir. Grafik cerceveleri
(iframe) ayni degiskenleri ana belgeden canli okur, boylece tema
degisince yeniden yuklenmeden yumusak gecis yapar.
"""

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

YAZI_TIPI = ('-apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", '
             '"Segoe UI", sans-serif')


def degiskenler(tema):
    """:root icine yazilacak degisken bildirimleri."""
    return ";".join(f"--t-{ad}:{deger}" for ad, deger in PALETLER[tema].items())


def _simge(tema):
    """Tema dugmesi SVG simgesi (acikta ay, koyuda gunes), veri URI olarak."""
    renk = PALETLER[tema]["yazi"].replace("#", "%23")
    if tema == "acik":
        yol = ("<path d='M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z' "
               f"fill='none' stroke='{renk}' stroke-width='1.8' stroke-linejoin='round'/>")
    else:
        isin = "".join(
            f"<line x1='12' y1='2.5' x2='12' y2='5' transform='rotate({a} 12 12)'/>"
            for a in range(0, 360, 45))
        yol = (f"<circle cx='12' cy='12' r='4' fill='none' stroke='{renk}' stroke-width='1.8'/>"
               f"<g stroke='{renk}' stroke-width='1.8' stroke-linecap='round'>{isin}</g>")
    return (f"url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' "
            f"viewBox='0 0 24 24'>{yol}</svg>\")")


def _simge_yukle(tema):
    """PDF yukleme dugmesi SVG simgesi (belge ve yukari ok), veri URI olarak."""
    renk = PALETLER[tema]["vurgu"].replace("#", "%23")
    yol = (f"<g fill='none' stroke='{renk}' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
           "<path d='M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z'/><path d='M14 3v5h5'/>"
           "<path d='M12 17v-6'/><path d='M9.5 13.5L12 11l2.5 2.5'/></g>")
    return (f"url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' "
            f"viewBox='0 0 24 24'>{yol}</svg>\")")


def css(tema):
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
.tablo tr.vurgulu td{{background:color-mix(in srgb,var(--t-vurgu) 8%,transparent)}}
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

