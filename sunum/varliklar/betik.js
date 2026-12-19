/* Sunum sitesi betigi: tema, ilerleme, kod goruntuleyici, aciklama balonu, adim adim modu, sayilar, grafik. */
(function () {
  "use strict";
  var kok = document.documentElement;
  var azalt = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- tema ---------- */
  var temaDugme = document.getElementById("tema-dugme");
  function temaUygula(t) { kok.setAttribute("data-tema", t); }
  if (temaDugme) {
    temaDugme.addEventListener("click", function () {
      var yeni = kok.getAttribute("data-tema") === "koyu" ? "acik" : "koyu";
      temaUygula(yeni);
      try { localStorage.setItem("sunum-tema", yeni); } catch (e) {}
    });
  }

  /* ---------- ilerleme cubugu ve secili menu ---------- */
  var cubuk = document.getElementById("ilerleme");
  var baglar = Array.prototype.slice.call(document.querySelectorAll(".menu a[data-b]"));
  var bolumler = Array.prototype.slice.call(document.querySelectorAll("section.bolum"));
  function kaydirma() {
    var h = document.documentElement.scrollHeight - window.innerHeight;
    cubuk.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + "%";
    var secili = null;
    bolumler.forEach(function (b) {
      if (b.getBoundingClientRect().top <= window.innerHeight * 0.35) secili = b.id;
    });
    baglar.forEach(function (a) { a.classList.toggle("secili", a.getAttribute("data-b") === secili); });
  }
  window.addEventListener("scroll", kaydirma, { passive: true });
  window.addEventListener("resize", kaydirma);
  kaydirma();

  /* ---------- yedek menusu ---------- */
  var yedek = document.getElementById("yedek");
  if (yedek) {
    yedek.querySelector(".yedek-dugme").addEventListener("click", function (e) {
      e.stopPropagation();
      yedek.classList.toggle("acik");
    });
    document.addEventListener("click", function () { yedek.classList.remove("acik"); });
    yedek.querySelector(".yedek-liste").addEventListener("click", function () { yedek.classList.remove("acik"); });
  }

  /* ---------- sayilar (count-up) ve giris animasyonu ---------- */
  function bicim(v, ond) { return v.toFixed(ond).replace(".", ","); }
  function say(el) {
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
  document.querySelectorAll("[data-say]").forEach(function (e) {
    if (!e.closest(".gir")) gozlem.observe(e);
  });

  /* ---------- kod goruntuleyici ---------- */
  var DOSYALAR = JSON.parse(document.getElementById("dosya-verisi").textContent);
  var gor = document.getElementById("gor");
  var perde = document.getElementById("perde");
  var govde = gor.querySelector(".govde");
  var gAd = gor.querySelector(".dosya-adi");
  var ghLink = document.getElementById("gh-link");
  var simdiki = null;

  /* dosyanin GitHub adresi: taban body'de, satir araligi biliniyorsa #La-Lb eklenir */
  function ghAdres(ad, a, b) {
    return document.body.getAttribute("data-gh") + ad + (a ? "#L" + a + (b && b > a ? "-L" + b : "") : "");
  }
  /* satirlari sarilan kod: devam satirlari girintiyle hizali (asili girinti). gizle=true ise yorum ve docstring satirlari atlanir, ardisik bos satirlar teke iner */
  var YORUM = JSON.parse(document.getElementById("yorum-verisi").textContent);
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
  function dosyaAc(ad, a, b) {
    var satirlar = DOSYALAR[ad];
    if (!satirlar) return;
    if (simdiki !== ad) {
      govde.innerHTML = satirHtml(ad, 1, satirlar.length, "v", false);
      simdiki = ad;
    }
    govde.querySelectorAll(".vurgu").forEach(function (e) { e.classList.remove("vurgu"); });
    b = b || a;
    if (a) for (var k = a; k <= b; k++) { var s = document.getElementById("v" + k); if (s) s.classList.add("vurgu"); }
    gAd.innerHTML = ad + "<small>" + satirlar.length + " satır" + (a ? ", vurgulanan satır " + a + (b > a ? "-" + b : "") : "") + "</small>";
    ghLink.href = ghAdres(ad, a, b);
    gor.classList.add("acik");
    perde.classList.add("acik");
    var hedef = document.getElementById("v" + Math.max(1, (a || 1) - 3));
    if (hedef) govde.scrollTop = hedef.offsetTop - govde.offsetTop;
    else govde.scrollTop = 0;
  }
  function dosyaKapat() { gor.classList.remove("acik"); perde.classList.remove("acik"); }
  document.addEventListener("click", function (e) {
    var acd = e.target.closest(".ac-dugme");
    if (acd) { acToggle(acd.closest(".ac"), undefined, true); return; }
    var cal = e.target.closest(".calistir");
    if (cal) {
      var pz = cal.closest(".ac").querySelector(".parca[data-iz]");
      if (pz) izAc(pz.getAttribute("data-iz"));
      return;
    }
    var kb = e.target.closest(".kb");
    if (kb) {
      e.preventDefault();
      dosyaAc(kb.getAttribute("data-d"), parseInt(kb.getAttribute("data-a") || "0", 10), parseInt(kb.getAttribute("data-b") || "0", 10));
    }
  });
  /* ---------- asagi acilan kutular (kod, yedek, test kodu) ---------- */
  function acToggle(ac, hedef, kaydir) {
    var acik = ac.classList.contains("acik");
    if (hedef === undefined) hedef = !acik;
    if (hedef === acik) return;
    var d = ac.querySelector(".ac-dugme");
    var et = d.querySelector(".et");
    if (hedef) {
      var lazy = d.getAttribute("data-lazy");
      if (lazy) {
        var kod = ac.querySelector(".t-kod");
        if (kod && !kod.firstChild) {
          var pr = lazy.split("|");
          kod.innerHTML = satirHtml(pr[0], parseInt(pr[1], 10), parseInt(pr[2], 10), "t" + Math.random().toString(36).slice(2, 7), true);
        }
      }
      ac.classList.add("acik");
      clearTimeout(ac._t);
      if (azalt) ac.classList.add("tam"); else ac._t = setTimeout(function () { ac.classList.add("tam"); }, 480);
      if (kaydir && (ac.classList.contains("kod-ac") || ac.classList.contains("oge"))) {
        setTimeout(function () {
          var r = ac.getBoundingClientRect();
          if (r.top < 90 || r.top > window.innerHeight * 0.45) window.scrollTo({ top: window.scrollY + r.top - 100, behavior: azalt ? "auto" : "smooth" });
        }, 60);
      }
    } else {
      clearTimeout(ac._t);
      ac.classList.remove("tam");
      ac.classList.remove("acik");
    }
    d.setAttribute("aria-expanded", hedef ? "true" : "false");
    if (et) et.textContent = d.getAttribute(hedef ? "data-k" : "data-a");
  }
  document.querySelectorAll('a[href^="#y"]').forEach(function (a) {
    a.addEventListener("click", function () {
      var sec = document.querySelector(a.getAttribute("href"));
      var ac = sec && sec.querySelector(".ac.akord");
      if (ac) acToggle(ac, true);
    });
  });
  document.getElementById("gor-kapat").addEventListener("click", dosyaKapat);
  perde.addEventListener("click", dosyaKapat);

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
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      if (gor.classList.contains("acik")) { dosyaKapat(); return; }
      if (izAd) { izKapat(); return; }
      if (yedek) yedek.classList.remove("acik");
      return;
    }
    if (!gor.classList.contains("acik") && izAd && (e.key === "ArrowRight" || e.key === "ArrowLeft") && !/input|textarea/i.test((e.target.tagName || ""))) {
      e.preventDefault();
      izGit(izSira + (e.key === "ArrowRight" ? 1 : -1));
    }
  });

  /* ---------- "Calistir" izi: ortada pencere, gercek kod calistirilarak uretilmis degerler ---------- */
  var IZ = JSON.parse(document.getElementById("iz-verisi").textContent);
  var izpen = document.getElementById("izpen"), izperde = document.getElementById("iz-perde");
  var izAd = null, izSira = 0, izKip = "calistir", izVeri = null;
  var izMaddeler = izpen.querySelector(".iz-sag");
  function izGit(i) {
    var adimlar = izVeri.adimlar;
    izSira = (i + adimlar.length) % adimlar.length;
    var a = adimlar[izSira];
    izpen.querySelectorAll(".iz-kod .vs.vurgu").forEach(function (s) { s.classList.remove("vurgu"); });
    var s = document.getElementById("iz-s" + a.n);
    if (s) {
      s.classList.add("vurgu");
      var kutu = izpen.querySelector(".iz-sol");
      var hedef = s.offsetTop - kutu.clientHeight / 2 + s.offsetHeight / 2;
      kutu.scrollTo({ top: Math.max(0, hedef), behavior: azalt ? "auto" : "smooth" });
    }
    document.getElementById("iz-sayac").textContent = (izSira + 1) + " / " + adimlar.length;
    if (izKip === "adim") {
      izMaddeler.querySelectorAll("li").forEach(function (l, k) {
        l.classList.toggle("aktif", k === izSira);
        if (k === izSira) l.scrollIntoView({ block: "nearest", behavior: azalt ? "auto" : "smooth" });
      });
    } else {
      document.getElementById("iz-baslik").textContent = a.b;
      document.getElementById("iz-deger").innerHTML = a.h;
      izMaddeler.scrollTop = 0;
    }
  }
  function izKodYaz(satirlar) {
    var h = [], oncekiBos = true;
    satirlar.forEach(function (r) {
      if (r[2]) return;
      if (r[1] === "") { if (oncekiBos) return; oncekiBos = true; } else { oncekiBos = false; }
      var bos = r[1].length - r[1].replace(/^ +/, "").length, asili = bos + 4;
      h.push('<div class="vs" id="iz-s' + r[0] + '"><span class="no">' + r[0] + '</span><code style="padding-left:' + asili + 'ch;text-indent:-' + asili + 'ch">' + r[1] + "</code></div>");
    });
    return h.join("");
  }
  function izPencereAc(baslik, yer, kip) {
    izKip = kip;
    izpen.classList.toggle("adim-kip", kip === "adim");
    izpen.setAttribute("aria-label", kip === "adim" ? "Adım adım kod" : "Çalıştırma izi");
    izpen.querySelector(".dosya-adi").innerHTML = baslik + "<small>" + yer + "</small>";
    var m = /^(.*):(\d+)-(\d+)$/.exec(yer);
    var izGh = document.getElementById("iz-gh");
    if (m) { izGh.href = ghAdres(m[1], parseInt(m[2], 10), parseInt(m[3], 10)); izGh.hidden = false; } else { izGh.hidden = true; }
    izpen.classList.add("acik");
    izperde.classList.add("acik");
    izpen.querySelector(".iz-sol").scrollTop = 0;
  }
  function izAc(ad) {
    var iz = IZ[ad];
    if (!iz) return;
    izAd = ad; izVeri = iz;
    izMaddeler.innerHTML = '<p class="iz-baslik" id="iz-baslik"></p><div class="iz-deger" id="iz-deger"></div>';
    document.getElementById("iz-kod").innerHTML = izKodYaz(iz.kod);
    izPencereAc(iz.ad, iz.yer, "calistir");
    izGit(0);
  }
  /* "Adim adim": sayfadaki parcanin satirlari ve maddeleri pencereye kopyalanir (ek veri gerekmez) */
  function adimAc(p) {
    var sat = [], adimlar = [], maddeler = [];
    p.querySelectorAll(".kod .sat").forEach(function (r) {
      if (r.classList.contains("ayrac")) { sat.push([0, '<span class="atla">' + r.querySelector("code").textContent.replace(/,.*$/, "") + "</span>", 0]); return; }
      var n = parseInt(r.getAttribute("data-n"), 10), c = r.querySelector("code");
      var bos = (c.getAttribute("style").match(/padding-left:(\d+)ch/) || [0, 4])[1] - 4;
      sat.push([n, c.innerHTML, 0, bos]);
      if (r.classList.contains("ac")) adimlar.push({ n: n, i: parseInt(r.getAttribute("data-i"), 10) });
    });
    p.querySelectorAll(".acik-sutun li").forEach(function (l) { maddeler[parseInt(l.getAttribute("data-i"), 10)] = l.innerHTML; });
    adimlar.sort(function (a, b) { return a.i - b.i; });
    if (!adimlar.length) return;
    var h = [];
    sat.forEach(function (r) {
      if (r[0] === 0) { h.push('<div class="vs ayrac"><span class="no"></span><code>' + r[1] + "</code></div>"); return; }
      h.push('<div class="vs" id="iz-s' + r[0] + '"><span class="no">' + r[0] + '</span><code style="padding-left:' + (r[3] + 4) + 'ch;text-indent:-' + (r[3] + 4) + 'ch">' + r[1] + "</code></div>");
    });
    document.getElementById("iz-kod").innerHTML = h.join("");
    izMaddeler.innerHTML = '<ol class="iz-maddeler">' + maddeler.map(function (m, k) { return '<li data-i="' + k + '">' + m + "</li>"; }).join("") + "</ol>";
    var ac = p.closest(".ac"), ad = ac && ac.querySelector(".kd-ad, .oge-ad code");
    var ilk = p.querySelector(".kod .sat:not(.ayrac)").getAttribute("data-n"), son = p.querySelector(".kod .sat:not(.ayrac):last-child");
    var dosya = p.querySelector("figcaption .kb").getAttribute("data-d");
    izAd = "adim"; izVeri = { adimlar: adimlar };
    izPencereAc(ad ? ad.textContent : dosya, dosya + ":" + ilk + "-" + (son ? son.getAttribute("data-n") : ilk), "adim");
    izGit(0);
  }
  function izKapat() {
    if (!izAd) return;
    izAd = null;
    izpen.classList.remove("acik");
    izperde.classList.remove("acik");
  }
  document.querySelectorAll(".parca").forEach(function (p) {
    p.querySelector(".adim-dugme").addEventListener("click", function () { adimAc(p); });
    var d = p.querySelector(".iz-dugme");
    if (d) d.addEventListener("click", function () { izAc(p.getAttribute("data-iz")); });
  });
  document.getElementById("iz-onceki").addEventListener("click", function () { izGit(izSira - 1); });
  document.getElementById("iz-sonraki").addEventListener("click", function () { izGit(izSira + 1); });
  document.getElementById("iz-kapat").addEventListener("click", izKapat);
  izperde.addEventListener("click", izKapat);

  /* ---------- veri tablosu: siralama ve filtre ---------- */
  var vt = document.getElementById("veri-tablo");
  if (vt) {
    var govdeV = vt.querySelector("tbody");
    var satirlarV = Array.prototype.slice.call(govdeV.rows);
    satirlarV.forEach(function (r, i) { r.setAttribute("data-s", i); });
    var filtre = "", sutun = null, yon = 1;
    var sayV = document.getElementById("veri-say");
    function veriGuncelle() {
      var goster = 0;
      satirlarV.forEach(function (r) {
        var g = filtre === "" || r.getAttribute("data-h") === filtre;
        r.hidden = !g;
        if (g) goster++;
      });
      sayV.textContent = goster + " / " + sayV.getAttribute("data-toplam") + " satır";
    }
    function sirala() {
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
    }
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
  document.querySelectorAll("[data-kopyala]").forEach(function (d) {
    d.addEventListener("click", function () {
      var metin = document.getElementById(d.getAttribute("data-kopyala")).textContent;
      function bitti() { var eski = d.textContent; d.textContent = "Kopyalandı"; setTimeout(function () { d.textContent = eski; }, 1500); }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(metin).then(bitti, function () { eskiKopya(metin); bitti(); });
      } else { eskiKopya(metin); bitti(); }
    });
  });
  function eskiKopya(m) {
    var t = document.createElement("textarea"); t.value = m; document.body.appendChild(t); t.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(t);
  }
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
  var SPEC = JSON.parse(document.getElementById("grafik-verisi").textContent);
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
    o.satirlar.forEach(function (m, i) {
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
})();
