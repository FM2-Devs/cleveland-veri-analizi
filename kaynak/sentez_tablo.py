"""Sentez tablolari: mevcut sonuc CSV'lerinden elle sayi yazmadan uretilir.

Cikti (sonuclar/sentez/):
  ozet_tablo.csv            model karsilastirma ozeti (ortalama ± std, K-NN karsisinda Holm sonucu)
  sadelestirme_ozet_tablo.csv  K-NN ve K-Means ozellik sadelestirme kontrolu ozeti

Yeni istatistik hesaplanmaz, yalnizca bicimlendirme (4 hane, ondalik ayirici virgul).
Calistirma: python kaynak/sentez_tablo.py
"""
import csv
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "sonuclar"
CIKTI = SONUC / "sentez"

MODELLER = ["Çoğunluk tabanı", "Lojistik regresyon", "K-NN", "K-Means (K sabit)",
            "K-Means (K eğitimde)", "Random Forest", "SVM"]
OLCUTLER = [("dogruluk", "dogruluk"), ("duyarlilik", "duyarlilik"), ("roc_auc", "roc_auc")]


def virgul(x, hane=4, isaret=False):
    """Sayiyi sabit haneli, ondalik ayirici virgul olan metne cevirir."""
    bicim = f"{{:{'+' if isaret else ''}.{hane}f}}"
    return bicim.format(x).replace(".", ",")


def ort_std(ort, std):
    return f"{virgul(ort)} ± {virgul(std)}"


def p_metni(p):
    return "<0,001" if p < 0.001 else virgul(p, 3)


def sonuc_metni(s):
    return "anlamlı" if str(s).startswith("anlamlı") else "fark gösterilemedi"


def karsilastirma_tablosu():
    t = pd.read_csv(SONUC / "karsilastirma" / "karsilastirma_tablo.csv").set_index("model")
    e = pd.read_csv(SONUC / "karsilastirma" / "eslestirilmis_test_tablo.csv")
    e = e[e["referans"] == "K-NN"].set_index(["model", "metrik"])
    satirlar = []
    for m in MODELLER:
        r = {"model": m}
        for ad, anahtar in OLCUTLER:
            r[ad] = ort_std(t.loc[m, f"{anahtar}_ort"], t.loc[m, f"{anahtar}_std"])
        for ad, anahtar in OLCUTLER:
            if m == "K-NN":
                r[f"{ad}_fark_knn"], r[f"{ad}_holm_p"], r[f"{ad}_sonuc"] = "referans", "", ""
            else:
                x = e.loc[(m, anahtar)]
                r[f"{ad}_fark_knn"] = virgul(x["ortalama_fark"], isaret=True)
                r[f"{ad}_holm_p"] = p_metni(x["p_holm"])
                r[f"{ad}_sonuc"] = sonuc_metni(x["sonuc"])
        satirlar.append(r)
    return satirlar


def sadelestirme_tablosu():
    satirlar = []
    k = pd.read_csv(SONUC / "knn" / "sadelestirme_tablo.csv")
    k = k[k["taban"].str.startswith("k=5")]
    for _, x in k.iterrows():
        tam = x["yontem"].startswith("tam")
        satirlar.append({
            "model": "K-NN (k=5, one-hot, ayarsız)", "yapilandirma": x["yontem"],
            "dogruluk": ort_std(x["dogruluk"], x["dogruluk_std"]),
            "duyarlilik": ort_std(x["duyarlilik"], x["duyarlilik_std"]),
            "dogruluk_fark_tam": "referans" if tam else virgul(x["dogruluk_fark"], isaret=True),
            "p_holm": "" if tam else p_metni(x["dogruluk_p_holm"]),
        })
    m = pd.read_csv(SONUC / "kmeans" / "sadelestirme_tablo.csv")
    for _, x in m.iterrows():
        ana = pd.isna(x["dogruluk_fark_ana"])
        satirlar.append({
            "model": "K-Means (K=2)", "yapilandirma": x["yapilandirma"],
            "dogruluk": ort_std(x["tahmin_dogruluk"], x["tahmin_dogruluk_std"]),
            "duyarlilik": "",
            "dogruluk_fark_tam": "referans" if ana else virgul(x["dogruluk_fark_ana"], isaret=True),
            "p_holm": "" if ana else p_metni(x["p_Holm"]),
        })
    return satirlar


def yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(satirlar)


def uret():
    return {"ozet_tablo.csv": karsilastirma_tablosu(),
            "sadelestirme_ozet_tablo.csv": sadelestirme_tablosu()}


if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    for ad, satirlar in uret().items():
        yaz(CIKTI / ad, satirlar)
        print("yazildi:", (CIKTI / ad).relative_to(KOK))
