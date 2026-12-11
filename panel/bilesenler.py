"""Animasyonlu HTML/SVG/CSS/JS bilesenleri (st.iframe icinde cizilir).

Her iframe govdesi seffaftir; renkleri ana belgedeki CSS degiskenlerinden
canli okur. Sayilar 0'dan (ya da onceki degerden) sayarak artar, cubuklar
buyuyerek cizilir. Onceki degerler (model cikti sayilari, hasta girdisi degil) sessionStorage'da
tutulur ve sekme kapaninca silinir; boylece model ya da olcut degisince
cubuklar eski degerinden yeni degerine gider.
"""
import html as _html
import json

import streamlit as st

ILK_RENKLER = ("--t-bg:#f5f5f7;--t-yuzey:#fff;--t-yazi:#1d1d1f;--t-soluk:#6e6e73;--t-cizgi:rgba(0,0,0,.09);"
            "--t-alan:#ececf0;--t-vurgu:#0071e3;--t-sinif0:#12a4b4;--t-sinif1:#f26b0f;"
            "--t-iz:rgba(0,0,0,.06);--t-diger:#9a9aa0;--t-secili:#fff")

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


def tr(sayi, ondalik=3):
    """Turkce ondalik virgullu bicim."""
    return f"{sayi:.{ondalik}f}".replace(".", ",")


def yuzde(x, ondalik=1):
    """0-1 orani Turkce yuzde metnine cevirir: 0.8156 -> %81,6"""
    return "%" + tr(x * 100, ondalik)


def puan(x, ondalik=1):
    """0-1 farki yuzde puani metnine cevirir: 0.044 -> 4,4 puan"""
    return f"{tr(x * 100, ondalik)} puan"


def aralik(ort, std):
    """Ortalama artı eksi bir standart sapma: '%83,8 (genelde %79 ile %88 arası)'."""
    return f"{yuzde(ort)} ({aralik_ek(ort, std)})"


def aralik_ek(ort, std):
    """Yalnızca parantez içi: 'genelde %79 ile %88 arası' (sd 0 ise 'her testte aynı')."""
    if std < 1e-9:
        return "her testte aynı"
    alt, ust = max(0.0, ort - std), min(1.0, ort + std)
    return f"genelde {yuzde(alt, 0)} ile {yuzde(ust, 0)} arası"


def kacis(metin):
    return _html.escape(str(metin), quote=True)


def cerceve(govde, yukseklik, sayfa, ek_css="", ek_js=""):
    """Govdeyi temel stil ve betikle sarip iframe olarak gosterir."""
    belge = ("<!doctype html><html lang='tr'><head><meta charset='utf-8'><style>"
             + TEMEL_CSS + ek_css + "</style></head><body>" + govde + "<script>"
             + TEMEL_JS.replace("%SAYFA%", json.dumps(sayfa)) + ek_js + "</script></body></html>")
    st.iframe(belge, height=yukseklik)


def _olcekle(noktalar, g, y, bosluk=40):
    xs = [p[0] for p in noktalar]
    ys = [p[1] for p in noktalar]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    dx, dy = (x1 - x0) or 1, (y1 - y0) or 1
    return (lambda v: bosluk + (v - x0) / dx * (g - 2 * bosluk),
            lambda v: y - bosluk - (v - y0) / dy * (y - 2 * bosluk))


def dagilim_haritasi(noktalar, sayfa, yukseklik, eksen_x, eksen_y, yeni=None, komsular=(), g=1000, y=490):
    """PCA noktali dagilim haritasi.

    noktalar: [(x, y, etiket, ipucu_metni)]; yeni: (x, y) yeni hasta;
    komsular: halkalanacak nokta indeksleri.
    """
    fx, fy = _olcekle(noktalar + ([yeni] if yeni else []), g, y)
    daireler = []
    for i, (px, py, et, ip) in enumerate(noktalar):
        gecik = (i * 7) % 900
        daireler.append(
            f"<circle class='n s{et}' cx='{fx(px):.1f}' cy='{fy(py):.1f}' r='6' data-t='{kacis(ip)}' "
            f"style='animation-delay:{gecik}ms'/>")
    halka = "".join(
        f"<circle class='halka' cx='{fx(noktalar[i][0]):.1f}' cy='{fy(noktalar[i][1]):.1f}' r='11'/>"
        for i in komsular)
    isaret = ""
    if yeni:
        cx, cy = fx(yeni[0]), fy(yeni[1])
        isaret = (f"<g class='yeni'><circle class='nabiz' cx='{cx:.1f}' cy='{cy:.1f}' r='14'/>"
                  f"<path d='M{cx:.1f} {cy - 15:.1f} L{cx + 12:.1f} {cy:.1f} L{cx:.1f} {cy + 15:.1f} "
                  f"L{cx - 12:.1f} {cy:.1f} Z' data-t='Yeni hasta (girdiğiniz değerler)'/></g>")
    eks = (f"<line class='eks' x1='40' y1='{y - 40}' x2='{g - 40}' y2='{y - 40}'/>"
           f"<line class='eks' x1='40' y1='40' x2='40' y2='{y - 40}'/>"
           f"<text class='ym' x='{g / 2}' y='{y - 12}' text-anchor='middle'>{kacis(eksen_x)}</text>"
           f"<text class='ym' transform='translate(14 {y / 2}) rotate(-90)' text-anchor='middle'>{kacis(eksen_y)}</text>")
    svg = (f"<svg id='harita' viewBox='0 0 {g} {y}' preserveAspectRatio='xMidYMid meet'>"
           f"{eks}{''.join(daireler)}{halka}{isaret}</svg>")
    etiket_lej = ("<span><i style='background:var(--t-sinif0)'></i>Hastalık yok</span>"
                  "<span><i style='background:var(--t-sinif1)'></i>Hastalık var</span>")
    yeni_lej = ""
    if yeni:
        yeni_lej = ("<span><i class='el'></i>Yeni hasta</span>"
                    + ("<span><i class='ha'></i>En yakın komşular</span>" if komsular else ""))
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
    cerceve(f"<div class='lej'>{etiket_lej}{yeni_lej}</div>" + svg, yukseklik, sayfa, css)


def baslik(eyebrow, ana, ozet):
    st.html(f"<div class='baslik'><p class='eyebrow'>{kacis(eyebrow)}</p><h1>{kacis(ana)}</h1>"
            f"<p class='ozet'>{kacis(ozet)}</p></div>")


def bolum(ana, aciklama="", nedir=""):
    """Bolum basligi; nedir: 'Bu ne gosteriyor?' tek cumlelik aciklama."""
    ac = f"<p>{kacis(aciklama)}</p>" if aciklama else ""
    nd = f"<p class='nedir' style='margin-top:8px'><b>Bu ne gösteriyor?</b> {kacis(nedir)}</p>" if nedir else ""
    st.html(f"<div class='bolum'><h2>{kacis(ana)}</h2>{ac}{nd}</div>")


def tablo_kart(baslik_metni, alt, basliklar, satirlar, sag_hizali=(), vurgulu=(), ad_sutunu=True, yukseklik=None):
    """HTML tablo karti. satirlar: hucre HTML dizeleri listesi (hazir kacislanmis)."""
    th = "".join(f"<th class='{'s' if i in sag_hizali else ''}'>{kacis(b)}</th>" for i, b in enumerate(basliklar))
    govde = ""
    for r, satir in enumerate(satirlar):
        hc = ""
        for i, h in enumerate(satir):
            sinif = ("s " if i in sag_hizali else "") + ("ad" if (i == 0 and ad_sutunu) else "")
            hc += f"<td class='{sinif.strip()}'>{h}</td>"
        govde += f"<tr class='{'vurgulu' if r in vurgulu else ''}'>{hc}</tr>"
    ust = f"<h3>{kacis(baslik_metni)}</h3>" if baslik_metni else ""
    alt_h = f"<p class='alt'>{kacis(alt)}</p>" if alt else ""
    st.html(f"<div class='kart'>{ust}{alt_h}<div class='tasma{' kayar' if yukseklik else ''}'{f" style='--yuk:{yukseklik}px'" if yukseklik else ''}><table class='tablo'><thead><tr>{th}</tr></thead>"
            f"<tbody>{govde}</tbody></table></div></div>")


def etki_grafigi(satirlar, sayfa, yukseklik):
    """satirlar: [(etiket, deger)] isaretli etki. Sagda turuncu (hastalik yonu), solda teal."""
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
    govde_t = ("<h3>Hangi özellik ne kadar etki etti?</h3>"
               "<div class='ust'><div></div><div><span class='l'>Hastalık yok</span>"
               "<span class='r'>Hastalık var</span></div></div><div class='liste'>" + govde + "</div>" +
               "<div class='alt'>Çubuklar, bu hastayı ortalama bir hastadan ayıran etkilerdir. Sağdakiler hastalık yönünde, "
               "soldakiler tersine etki eder. En etkili 8 özellik gösterilir.</div>")
    cerceve(govde_t, yukseklik, sayfa, css)


def svm_cubugu(deger, referans, sayfa, yukseklik):
    """Sagliksiz/hasta taraflari olan tek olcek cubugu; hastanin konumu isaretlenir."""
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


def onem_listesi(satirlar, sayfa, yukseklik):
    """satirlar: [(ad, oran0_1)] genel ozellik onemi cubuklari."""
    govde = ""
    en = max(f for _, f in satirlar)
    for i, (ad, f) in enumerate(satirlar):
        govde += (f"<div class='or gir' style='--i:{i}'><div class='oad'>{kacis(ad)}</div>"
                  f"<div class='iz'><div class='cb' data-id='on{i}' data-cb='{f / en:.5f}'></div></div>"
                  f"<div class='ov' data-sayi='{f * 100:.3f}' data-ond='0' data-on='%' data-id='onv{i}'>0</div></div>")
    css = """
    h3{font-size:17px;font-weight:600;letter-spacing:-.01em}
    .or{display:grid;grid-template-columns:220px 1fr 56px;gap:16px;align-items:center;height:36px}
    .oad{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .ov{text-align:right;font-size:13px;font-variant-numeric:tabular-nums}
    .iz{height:10px}
    .alt{font-size:13px;line-height:1.5;color:var(--t-soluk);margin-top:16px}
    """
    cerceve("<h3>En önemli 5 özellik (tüm model için)</h3><div style='height:12px'></div>" + govde +
            "<div class='alt'>Bu, modelin genel olarak hangi özelliklere çok baktığını gösterir, bu hastaya özel değildir. "
            "Yüzdeler toplam önemin payıdır.</div>", yukseklik, sayfa, css)
