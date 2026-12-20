/* Sunum sitesi betigi: tema, bolum gecisi (ok tuslari), pencereler, kod goruntuleyici, adim adim, konusma notu, sayilar, grafik. */
(function () {
  "use strict";
  var kok = document.documentElement;
  var azalt = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

  /* ---------- tema ---------- */
  var temaDugme = $("tema-dugme");
  function temaDegis() {
    var yeni = kok.getAttribute("data-tema") === "koyu" ? "acik" : "koyu";
    kok.setAttribute("data-tema", yeni);
    try { localStorage.setItem("sunum-tema", yeni); } catch (e) {}
  }
  if (temaDugme) temaDugme.addEventListener("click", temaDegis);

  /* ---------- bolumler: ilerleme, secili menu, ilerleme noktalari ---------- */
  var cubuk = $("ilerleme"), kodBolum = $("kod"), kodGeri = null;
  var baglar = Array.prototype.slice.call(document.querySelectorAll(".menu a[data-b], .noktalar a[data-b]"));
  var anaBolumler = Array.prototype.slice.call(document.querySelectorAll("section.ana"));
  function simdikiBolum() {
    var sec = 0;
    anaBolumler.forEach(function (b, i) { if (b.getBoundingClientRect().top <= window.innerHeight * 0.4) sec = i; });
    return sec;
  }
  function kaydirma() {
    var h = document.documentElement.scrollHeight - window.innerHeight;
    cubuk.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + "%";
    var bolum = anaBolumler[simdikiBolum()], id = bolum.id, grup = bolum.getAttribute("data-grup") || id;
    var kodAcik = kodBolum && !kodBolum.hidden;
    baglar.forEach(function (a) { a.classList.toggle("secili", !kodAcik && a.getAttribute("data-b") === (a.closest(".menu") ? grup : id)); });
    var kodBag = document.querySelector(".menu a[data-kod]");
    if (kodBag) kodBag.classList.toggle("secili", !!kodAcik);
    if (notAcik) notYaz();
  }
  window.addEventListener("scroll", kaydirma, { passive: true });
  window.addEventListener("resize", kaydirma);
  function bolumGit(d) {
    var i = Math.max(0, Math.min(anaBolumler.length - 1, simdikiBolum() + d));
    anaBolumler[i].scrollIntoView({ behavior: azalt ? "auto" : "smooth", block: "start" });
  }

  /* ---------- yedek bolumler: kaydirirken gorunmez, listeden acilir, Kapat ile gizlenir ---------- */
  var yedek = $("yedek");
  function yedekAc(id) {
    var s = $(id);
    if (!s) return;
    s.hidden = false;
    s.scrollIntoView({ behavior: azalt ? "auto" : "smooth", block: "start" });
  }
  function yedekKapat(s) {
    var geri = $(s.getAttribute("data-geri"));
    s.hidden = true;
    if (geri) geri.scrollIntoView({ behavior: "auto", block: "start" });
  }
  if (yedek) {
    yedek.querySelector(".yedek-dugme").addEventListener("click", function (e) { e.stopPropagation(); yedek.classList.toggle("acik"); });
    document.addEventListener("click", function () { yedek.classList.remove("acik"); });
    yedek.querySelectorAll("a[data-yedek]").forEach(function (a) {
      a.addEventListener("click", function (e) { e.preventDefault(); yedek.classList.remove("acik"); yedekAc(a.getAttribute("data-yedek")); });
    });
  }
  document.querySelectorAll("section.yedek .yedek-kapat").forEach(function (d) {
    d.addEventListener("click", function () { yedekKapat(d.closest("section.yedek")); });
  });
  document.querySelectorAll('a[href^="#y"]').forEach(function (a) {
    a.addEventListener("click", function (e) { e.preventDefault(); yedekAc(a.getAttribute("href").slice(1)); });
  });

  /* ---------- kaynak kod bolumu: yalnizca menuden acilir, Kapat acilmadan onceki bolume dondurur ---------- */
  function kodAc() {
    if (!kodBolum) return;
    if (kodBolum.hidden) kodGeri = anaBolumler[simdikiBolum()];
    kodBolum.hidden = false;
    kodBolum.scrollIntoView({ behavior: azalt ? "auto" : "smooth", block: "start" });
    kaydirma();
  }
  function kodKapat() {
    if (!kodBolum) return;
    kodBolum.hidden = true;
    if (kodGeri) kodGeri.scrollIntoView({ behavior: "auto", block: "start" });
    kaydirma();
  }
  if (kodBolum) {
    $("kod-kapat").addEventListener("click", kodKapat);
    document.querySelectorAll('a[href="#kod"]').forEach(function (a) {
      a.addEventListener("click", function (e) { e.preventDefault(); kodAc(); });
    });
  }

  /* ---------- sayilar (count-up) ve giris animasyonu ---------- */
  function bicim(v, ond) { return v.toFixed(ond).replace(".", ","); }
  function say(el) {
    if (el.getAttribute("data-sayildi")) return;
    el.setAttribute("data-sayildi", "1");
    var son = parseFloat(el.getAttribute("data-say"));
    var ond = parseInt(el.getAttribute("data-ond") || "0", 10);
    var on = el.getAttribute("data-on") || "";
    var ek = el.getAttribute("data-ek") || "";
    if (azalt) { el.textContent = on + bicim(son, ond) + ek; return; }
    var t0 = null;
    function adim(t) {
      if (t0 === null) t0 = t;
      var p = Math.min(1, (t - t0) / 1100);
      var e = 1 - Math.pow(1 - p, 3);
      el.textContent = on + bicim(son * e, ond) + ek;
      if (p < 1) requestAnimationFrame(adim);
    }
    requestAnimationFrame(adim);
  }
  var gozlem = new IntersectionObserver(function (liste) {
    liste.forEach(function (g) {
      if (!g.isIntersecting) return;
      var el = g.target;
      el.classList.add("gor-oge");
      el.querySelectorAll("[data-say]").forEach(say);
      if (el.hasAttribute("data-say")) say(el);
      if (el.hasAttribute("data-id")) grafikCiz(el);
      gozlem.unobserve(el);
    });
  }, { threshold: 0.15 });
  document.querySelectorAll(".gir, .sema, .egri").forEach(function (e) { gozlem.observe(e); });

  /* ---------- kod goruntuleyici: tam dosya, yorum anahtari ---------- */
  var DOSYALAR = JSON.parse($("dosya-verisi").textContent);
  var YORUM = JSON.parse($("yorum-verisi").textContent);
  var gor = $("gor"), perde = $("perde"), govde = gor.querySelector(".govde"), gAd = gor.querySelector(".dosya-adi"), ghLink = $("gh-link");
  var yorumAnahtar = $("yorum-anahtar");
  var gDosya = null, gA = 0, gB = 0;
  function ghAdres(ad, a, b) {
    return document.body.getAttribute("data-gh") + ad + (a ? "#L" + a + (b && b > a ? "-L" + b : "") : "");
  }
  /* satirlari sarilan kod: devam satirlari girintiyle hizali. gizle=true ise yorum ve docstring satirlari atlanir, satir numaralari gercek kalir */
  function satirHtml(ad, a, b, onek, gizle) {
    var satirlar = DOSYALAR[ad], h = [], gk = {}, oncekiBos = true;
    if (gizle) (YORUM[ad] || []).forEach(function (n) { gk[n] = true; });
    for (var i = a - 1; i < b; i++) {
      if (gizle) {
        if (gk[i + 1]) continue;
        if (satirlar[i] === "") { if (oncekiBos) continue; oncekiBos = true; } else { oncekiBos = false; }
      }
      var bos = (satirlar[i].match(/^ */) || [""])[0].length;
      var asili = Math.min(bos, 32) + 4;
      h.push('<div class="vs" id="' + onek + (i + 1) + '"><span class="no">' + (i + 1) + '</span><code style="padding-left:' + asili + 'ch;text-indent:-' + asili + 'ch">' + satirlar[i] + "</code></div>");
    }
    return h.join("");
  }
  function dosyaCiz() {
    var satirlar = DOSYALAR[gDosya];
    govde.innerHTML = satirHtml(gDosya, 1, satirlar.length, "v", !yorumAnahtar.checked);
    var b = gB || gA;
    if (gA) for (var k = gA; k <= b; k++) { var s = $("v" + k); if (s) s.classList.add("vurgu"); }
    gAd.innerHTML = esc(gDosya) + "<small>" + satirlar.length + " satır" + (gA ? ", vurgulanan satır " + gA + (b > gA ? "-" + b : "") : "") + ", yorumlar " + (yorumAnahtar.checked ? "açık" : "gizli") + "</small>";
    ghLink.href = ghAdres(gDosya, gA, b);
    var hedef = null;
    for (var j = Math.max(1, (gA || 1) - 3); j <= satirlar.length && !hedef; j++) hedef = $("v" + j);
    govde.scrollTop = hedef ? hedef.offsetTop - govde.offsetTop : 0;
  }
  function dosyaAc(ad, a, b) {
    if (!DOSYALAR[ad]) return;
    gDosya = ad; gA = a || 0; gB = b || a || 0;
    dosyaCiz();
    gor.classList.add("acik");
    perde.classList.add("acik");
  }
  function dosyaKapat() { gor.classList.remove("acik"); perde.classList.remove("acik"); }
  yorumAnahtar.addEventListener("change", function () { if (gDosya) dosyaCiz(); });
  $("gor-kapat").addEventListener("click", dosyaKapat);
  perde.addEventListener("click", dosyaKapat);

  /* ---------- ortada pencere: sayfadaki gizli kutuyu pencereye tasir ---------- */
  var pen = $("pen"), penPerde = $("pen-perde"), penGovde = pen.querySelector(".pen-govde"), penAd = pen.querySelector(".dosya-adi");
  var penKutu = null, penYer = null;
  function penAc(id) {
    var el = $(id);
    if (!el) return;
    penKapat();
    penYer = document.createComment("pen");
    el.parentNode.insertBefore(penYer, el);
    penGovde.appendChild(el);
    el.hidden = false;
    penKutu = el;
    penAd.textContent = el.getAttribute("data-baslik") || "";
    pen.classList.toggle("genis", el.classList.contains("genis"));
    pen.classList.add("acik");
    penPerde.classList.add("acik");
    penGovde.scrollTop = 0;
    el.querySelectorAll(".sema, .egri, .gir").forEach(function (e) { e.classList.add("gor-oge"); });
    el.querySelectorAll("[data-say]").forEach(say);
    el.querySelectorAll(".grafik[data-id]").forEach(grafikCiz);
  }
  function penKapat() {
    if (!penKutu) return;
    penKutu.hidden = true;
    penYer.parentNode.insertBefore(penKutu, penYer);
    penYer.parentNode.removeChild(penYer);
    penKutu = null; penYer = null;
    pen.classList.remove("acik");
    penPerde.classList.remove("acik");
  }
  $("pen-kapat").addEventListener("click", penKapat);
  penPerde.addEventListener("click", penKapat);

  /* pencere icindeki bolum baglantisi (bkz. Bolum X): pencereyi kapatir, bolume kayar */
  document.addEventListener("click", function (e) {
    var b = e.target.closest("a.bag-bolum");
    if (!b) return;
    e.preventDefault();
    penKapat();
    var h = $(b.getAttribute("href").slice(1));
    if (h) h.scrollIntoView({ behavior: azalt ? "auto" : "smooth", block: "start" });
  });

  /* ---------- tiklamalar: acilir kutular, pencere dugmeleri, adim adim, kod baglantilari ---------- */
  function acToggle(ac, hedef) {
    var acik = ac.classList.contains("acik");
    if (hedef === undefined) hedef = !acik;
    if (hedef === acik) return;
    var d = ac.querySelector(".ac-dugme"), et = d.querySelector(".et");
    if (hedef) {
      ac.classList.add("acik");
      clearTimeout(ac._t);
      if (azalt) ac.classList.add("tam"); else ac._t = setTimeout(function () { ac.classList.add("tam"); }, 480);
    } else {
      clearTimeout(ac._t);
      ac.classList.remove("tam");
      ac.classList.remove("acik");
    }
    d.setAttribute("aria-expanded", hedef ? "true" : "false");
    if (et) et.textContent = d.getAttribute(hedef ? "data-k" : "data-a");
  }
  document.addEventListener("click", function (e) {
    var acd = e.target.closest(".ac-dugme");
    if (acd) { acToggle(acd.closest(".ac")); return; }
    var pd = e.target.closest("[data-pen]");
    if (pd) { penAc(pd.getAttribute("data-pen")); return; }
    var izd = e.target.closest("button[data-iz]");
    if (izd) { izAc(izd.getAttribute("data-iz")); return; }
    var kb = e.target.closest(".kb");
    if (kb) {
      e.preventDefault();
      dosyaAc(kb.getAttribute("data-d"), parseInt(kb.getAttribute("data-a") || "0", 10), parseInt(kb.getAttribute("data-b") || "0", 10));
    }
  });

  /* ---------- aciklama sutunu: satir ve madde iki yonlu vurgu (uzerine gelince) ---------- */
  function odak(parca, i) {
    parca.classList.toggle("odak", i !== null);
    parca.querySelectorAll(".sat.ac").forEach(function (s) { s.classList.toggle("aktif", i !== null && s.getAttribute("data-i") === String(i)); });
    parca.querySelectorAll(".acik-sutun li").forEach(function (l) { l.classList.toggle("aktif", i !== null && l.getAttribute("data-i") === String(i)); });
  }
  document.querySelectorAll(".parca").forEach(function (p) {
    p.querySelectorAll(".sat.ac, .acik-sutun li").forEach(function (e) {
      e.addEventListener("mouseenter", function () { odak(p, e.getAttribute("data-i")); });
      e.addEventListener("mouseleave", function () { odak(p, null); });
    });
  });

  /* ---------- adim adim penceresi: her adim kaynak koddaki gercek ifadeye (satir araligi) baglidir ---------- */
  var IZ = JSON.parse($("iz-verisi").textContent);
  var izpen = $("izpen"), izperde = $("iz-perde"), izSag = $("iz-sag");
  var izAd = null, izSira = 0, izVeri = null;
  function izGit(i) {
    var adimlar = izVeri.adimlar;
    izSira = (i + adimlar.length) % adimlar.length;
    var a = adimlar[izSira];
    izpen.querySelectorAll(".iz-kod .vs.vurgu").forEach(function (s) { s.classList.remove("vurgu"); });
    var ilk = null;
    for (var n = a.a; n <= a.b; n++) {
      var s = $("iz-s" + n);
      if (s) { s.classList.add("vurgu"); if (!ilk) ilk = s; }
    }
    if (ilk) {
      var kutu = izpen.querySelector(".iz-sol");
      kutu.scrollTo({ top: Math.max(0, ilk.offsetTop - kutu.clientHeight / 3), behavior: azalt ? "auto" : "smooth" });
    }
    $("iz-sayac").textContent = (izSira + 1) + " / " + adimlar.length;
    var yer = izVeri.dosya + ":" + a.a + (a.b > a.a ? "-" + a.b : "");
    var h = '<p class="iz-adim-yer">Adım ' + (izSira + 1) + " / " + adimlar.length + ", " + esc(yer) + "</p>";
    if (a.t) h += '<p class="iz-baslik">' + esc(a.t) + "</p>";
    if (a.o) h += '<h5>Bu satır ne yapıyor?</h5><p class="iz-acik">' + esc(a.o) + "</p>";
    if (a.c) h += '<h5>Bu adımda çıkan değer</h5><div class="iz-deger">' + a.c + "</div>";
    if (a.d && a.d.length) {
      h += '<h5>Değerler</h5><ul class="degerler">' + a.d.map(function (d) {
        var yer2 = d.yd + ":" + d.ya + (d.yb > d.ya ? "-" + d.yb : "");
        return '<li><div><code>' + esc(d.ad) + "</code> = <b>" + esc(d.d) + '</b></div><div class="tanim">Tanım yeri: <a class="kb" href="#" data-d="' + esc(d.yd) + '" data-a="' + d.ya + '" data-b="' + d.yb + '">' + esc(yer2) + "</a></div>" +
          (d.n ? "<small>" + esc(d.n) + "</small>" : "") + "</li>";
      }).join("") + "</ul>";
    }
    izSag.innerHTML = h;
    izSag.scrollTop = 0;
  }
  function izKodYaz(satirlar) {
    var h = [], oncekiBos = true;
    satirlar.forEach(function (r) {
      if (r[0] === 0) { h.push('<div class="vs ayrac"><span class="no"></span><code>' + esc(r[1]) + "</code></div>"); return; }
      if (r[1] === "") { if (oncekiBos) return; oncekiBos = true; } else { oncekiBos = false; }
      var bos = r[1].length - r[1].replace(/^ +/, "").length, asili = bos + 4;
      h.push('<div class="vs" id="iz-s' + r[0] + '"><span class="no">' + r[0] + '</span><code style="padding-left:' + asili + "ch;text-indent:-" + asili + 'ch">' + r[1] + "</code></div>");
    });
    return h.join("");
  }
  function izAc(ad) {
    var iz = IZ[ad];
    if (!iz) return;
    izAd = ad; izVeri = iz;
    $("iz-kod").innerHTML = izKodYaz(iz.kod);
    izpen.querySelector(".dosya-adi").innerHTML = esc(iz.ad) + "<small>" + esc(iz.yer) + "</small>";
    var izGh = $("iz-gh");
    var nums = iz.yer.match(/\d+/g), dosyaAd = iz.yer.split(":")[0];
    if (nums && nums.length >= 2) { izGh.href = ghAdres(dosyaAd, parseInt(nums[0], 10), parseInt(nums[nums.length - 1], 10)); izGh.hidden = false; } else { izGh.hidden = true; }
    izpen.classList.add("acik");
    izperde.classList.add("acik");
    izpen.querySelector(".iz-sol").scrollTop = 0;
    izGit(0);
  }
  function izKapat() {
    if (!izAd) return;
    izAd = null;
    izpen.classList.remove("acik");
    izperde.classList.remove("acik");
  }
  $("iz-onceki").addEventListener("click", function () { izGit(izSira - 1); });
  $("iz-sonraki").addEventListener("click", function () { izGit(izSira + 1); });
  $("iz-kapat").addEventListener("click", izKapat);
  izperde.addEventListener("click", izKapat);

  /* ---------- konusma notu (N): varsayilan gizli, projektorde gorunmez ---------- */
  var notPanel = $("not-panel"), notAcik = false;
  function notYaz() {
    var b = anaBolumler[simdikiBolum()];
    var v = b.querySelector(".konusma-veri");
    notPanel.querySelector(".not-govde").innerHTML = v ? v.innerHTML : "<p>Bu bölüm için konuşma notu henüz yazılmadı.</p>";
  }
  function notDegis() {
    notAcik = !notAcik;
    notPanel.hidden = !notAcik;
    if (notAcik) notYaz();
  }
  $("not-kapat").addEventListener("click", notDegis);

  /* ---------- klavye: ok tuslari bolum degistirir, pencere aciksa pencereye aittir ---------- */
  function pencereAcik() { return gor.classList.contains("acik") || izpen.classList.contains("acik") || pen.classList.contains("acik"); }
  document.addEventListener("keydown", function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var hedef = e.target, yazi = hedef.tagName === "TEXTAREA" || hedef.tagName === "SELECT" || (hedef.tagName === "INPUT" && hedef.type !== "checkbox");
    if (yazi) return;
    var k = e.key;
    if (k === "Escape") {
      if (gor.classList.contains("acik")) dosyaKapat();
      else if (izAd) izKapat();
      else if (penKutu) penKapat();
      else if (notAcik) notDegis();
      else if (yedek) yedek.classList.remove("acik");
      return;
    }
    if (pencereAcik()) {
      if (izAd && !gor.classList.contains("acik") && (k === "ArrowRight" || k === "ArrowLeft")) { e.preventDefault(); izGit(izSira + (k === "ArrowRight" ? 1 : -1)); }
      return;
    }
    if (k === "ArrowRight" || k === "PageDown") { e.preventDefault(); bolumGit(1); }
    else if (k === "ArrowLeft" || k === "PageUp") { e.preventDefault(); bolumGit(-1); }
    else if (k === "n" || k === "N") notDegis();
    else if (k === "t" || k === "T") temaDegis();
  });

  /* ---------- veri tablosu: siralama ve filtre ---------- */
  var vt = $("veri-tablo");
  if (vt) {
    var govdeV = vt.querySelector("tbody");
    var satirlarV = Array.prototype.slice.call(govdeV.rows);
    satirlarV.forEach(function (r, i) { r.setAttribute("data-s", i); });
    var filtre = "", sutun = null, yon = 1;
    var sayV = $("veri-say");
    var veriGuncelle = function () {
      var goster = 0;
      satirlarV.forEach(function (r) {
        var g = filtre === "" || r.getAttribute("data-h") === filtre;
        r.hidden = !g;
        if (g) goster++;
      });
      sayV.textContent = goster + " / " + sayV.getAttribute("data-toplam") + " satır";
    };
    var sirala = function () {
      var c = sutun;
      var kopya = satirlarV.slice().sort(function (a, b) {
        if (c === null) return a.getAttribute("data-s") - b.getAttribute("data-s");
        var x = a.cells[c].getAttribute("data-v"), y = b.cells[c].getAttribute("data-v");
        if (x === "" && y === "") return 0;
        if (x === "") return 1;
        if (y === "") return -1;
        return (parseFloat(x) - parseFloat(y)) * yon;
      });
      kopya.forEach(function (r) { govdeV.appendChild(r); });
    };
    vt.querySelectorAll("th").forEach(function (th) {
      th.addEventListener("click", function () {
        var c = parseInt(th.getAttribute("data-c"), 10);
        yon = (sutun === c) ? -yon : 1;
        sutun = c;
        vt.querySelectorAll("th").forEach(function (x) { x.removeAttribute("aria-sort"); });
        th.setAttribute("aria-sort", yon === 1 ? "ascending" : "descending");
        sirala();
      });
    });
    document.querySelectorAll("#veri-filtre button").forEach(function (b) {
      b.addEventListener("click", function () {
        filtre = b.getAttribute("data-f");
        document.querySelectorAll("#veri-filtre button").forEach(function (x) { x.setAttribute("aria-selected", x === b ? "true" : "false"); });
        veriGuncelle();
      });
    });
  }

  /* ---------- kopyala dugmesi ve PCA gecisi ---------- */
  function eskiKopya(m) {
    var t = document.createElement("textarea"); t.value = m; document.body.appendChild(t); t.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(t);
  }
  document.querySelectorAll("[data-kopyala]").forEach(function (d) {
    d.addEventListener("click", function () {
      var metin = $(d.getAttribute("data-kopyala")).textContent;
      function bitti() { var eski = d.textContent; d.textContent = "Kopyalandı"; setTimeout(function () { d.textContent = eski; }, 1500); }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(metin).then(bitti, function () { eskiKopya(metin); bitti(); });
      } else { eskiKopya(metin); bitti(); }
    });
  });
  document.querySelectorAll(".pca-kart").forEach(function (k) {
    var svg = k.querySelector("svg");
    k.querySelectorAll(".seg button").forEach(function (b) {
      b.addEventListener("click", function () {
        svg.setAttribute("data-mod", b.getAttribute("data-mod"));
        k.querySelectorAll(".seg button").forEach(function (x) { x.setAttribute("aria-selected", x === b ? "true" : "false"); });
        k.querySelectorAll(".pca-not").forEach(function (n) { n.hidden = n.getAttribute("data-mod") !== b.getAttribute("data-mod"); });
      });
    });
  });

  /* ---------- yatay cubuk grafikleri (ortak) ---------- */
  var SPEC = JSON.parse($("grafik-verisi").textContent);
  var grafikler = {};
  function bic(x, o) { return o.bicim === "sayi" ? x.toFixed(4).replace(".", ",") : "%" + (x * 100).toFixed(1).replace(".", ","); }
  function cetvelYaz(el, o) {
    var c = "", adet = o.adet || 4;
    for (var i = 0; i <= adet; i++) {
      var v = o.maks * i / adet;
      c += '<span style="left:' + (i * 100 / adet) + '%">' + (o.bicim === "sayi" ? v.toFixed(2).replace(".", ",") : "%" + Math.round(v * 100)) + "</span>";
    }
    el.querySelector(".cetvel").innerHTML = c;
  }
  function grafikKur(el, g) {
    var o = g.olcutler[g.secim];
    var h = "";
    o.satirlar.forEach(function (m) {
      h += '<div class="g-sat"><div class="g-ad ' + m.sinif + '">' + m.ad + '</div>' +
        '<div class="g-iz"><div class="arka"></div><div class="g-bar ' + m.sinif + '"></div><div class="g-hata"></div><div class="g-deger"></div></div></div>';
    });
    el.querySelector(".g-govde").innerHTML = h;
    cetvelYaz(el, o);
  }
  function grafikGuncelle(el, g) {
    var o = g.olcutler[g.secim];
    var sirada = el.querySelectorAll(".g-sat");
    o.satirlar.forEach(function (m, i) {
      var s = sirada[i];
      s.querySelector(".g-bar").style.width = (m.ort / o.maks * 100) + "%";
      var hata = s.querySelector(".g-hata");
      var son = m.ort;
      if (m.std !== null && m.std !== undefined) {
        var sol = Math.max(0, m.ort - m.std), sag = Math.min(o.maks, m.ort + m.std);
        hata.style.display = "block";
        hata.style.left = (sol / o.maks * 100) + "%";
        hata.style.width = ((sag - sol) / o.maks * 100) + "%";
        son = sag;
      } else { hata.style.display = "none"; }
      var dg = s.querySelector(".g-deger");
      dg.style.left = "calc(" + (son / o.maks * 100) + "% + 14px)";
      dg.innerHTML = bic(m.ort, o) + (m.std !== null && m.std !== undefined ? "<small>std " + bic(m.std, o) + "</small>" : "");
    });
    var cizgi = el.querySelector(".g-taban");
    if (o.taban && o.taban.deger > 0) {
      cizgi.style.display = "block";
      cizgi.style.left = (o.taban.deger / o.maks * 100) + "%";
      cizgi.firstChild.textContent = o.taban.ad;
    } else { cizgi.style.display = "none"; }
    el.querySelector(".sonuc-cumle").innerHTML = o.cumle;
  }
  function grafikCiz(el) {
    var g = grafikler[el.getAttribute("data-id")];
    if (!g) return;
    g.cizildi = true;
    setTimeout(function () { grafikGuncelle(el, g); }, 60);
  }
  document.querySelectorAll(".grafik[data-id]").forEach(function (el) {
    var g = { olcutler: SPEC[el.getAttribute("data-id")], secim: 0, cizildi: false };
    grafikler[el.getAttribute("data-id")] = g;
    grafikKur(el, g);
    el.querySelectorAll(".seg button").forEach(function (b) {
      b.addEventListener("click", function () {
        g.secim = parseInt(b.getAttribute("data-s"), 10);
        el.querySelectorAll(".seg button").forEach(function (x) { x.setAttribute("aria-selected", x === b ? "true" : "false"); });
        grafikKur(el, g);
        if (g.cizildi) setTimeout(function () { grafikGuncelle(el, g); }, 30);
      });
    });
    if (azalt) { g.cizildi = true; grafikGuncelle(el, g); }
  });
  kaydirma();
})();
