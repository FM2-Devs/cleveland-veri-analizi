"""veri_indir: bozuk ya da eksik icerik diske yazilmaz (ag gerekmez)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaynak"))
import veri_indir as vi  # noqa: E402


def _gecerli():
    return vi.VERI_DOSYASI.read_bytes()


def test_gecerli_icerik_yazilir(tmp_path):
    sonuc = vi.kaydet(_gecerli(), b"aciklama", klasor=tmp_path)
    assert sonuc["satir"] == 303
    assert (tmp_path / vi.VERI_DOSYASI.name).exists()
    assert (tmp_path / vi.ACIKLAMA_DOSYASI.name).exists()


def test_eksik_satir_diske_yazilmaz(tmp_path):
    kesik = b"\n".join(_gecerli().splitlines()[:100])
    with pytest.raises(ValueError):
        vi.kaydet(kesik, b"aciklama", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bozuk_sutun_diske_yazilmaz(tmp_path):
    satirlar = _gecerli().decode().splitlines()
    satirlar[5] = "1,2,3"
    with pytest.raises(ValueError):
        vi.kaydet("\n".join(satirlar).encode(), b"aciklama", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bos_aciklama_diske_yazilmaz(tmp_path):
    with pytest.raises(ValueError):
        vi.kaydet(_gecerli(), b"  ", klasor=tmp_path)
    assert list(tmp_path.iterdir()) == []
