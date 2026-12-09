"""kaynak.veri testleri."""
import numpy as np
import pandas as pd

from kaynak import veri


def test_boyutlar():
    X, y = veri.yukle_veri()
    assert X.shape == (303, 13)
    assert len(y) == 303
    assert list(X.columns) == veri.OZELLIKLER
    assert "num" not in X.columns


def test_hedef_dagilimi_ve_ikili():
    X, y = veri.yukle_veri()
    assert set(y.unique()) == {0, 1}
    assert int((y == 0).sum()) == 164
    assert int((y == 1).sum()) == 139
    ham = veri.yukle_ham()
    # 0 -> 0, 1-4 -> 1 eslemesi satir satir dogru
    assert (y.values == (ham["num"].values > 0).astype(int)).all()
    assert sorted(ham["num"].unique()) == [0, 1, 2, 3, 4]
    assert pd.api.types.is_integer_dtype(y)


def test_eksik_degerler_korunur():
    X, _ = veri.yukle_veri()
    eksik = X.isna().sum()
    assert eksik["ca"] == 4
    assert eksik["thal"] == 2
    assert eksik.sum() == 6  # baska eksik yok
    # doldurma yapilmamis: ham tabloyla birebir ayni
    ham = veri.yukle_ham()
    pd.testing.assert_frame_equal(X, ham[veri.OZELLIKLER])


def test_tipler_ve_sutun_adlari():
    ham = veri.yukle_ham()
    assert list(ham.columns) == veri.SUTUNLAR
    assert ham.shape == (303, 14)
    for s in veri.OZELLIKLER:
        assert pd.api.types.is_float_dtype(ham[s]), s
    assert pd.api.types.is_integer_dtype(ham["num"])


def test_sutun_gruplari():
    assert veri.SAYISAL == ["age", "trestbps", "chol", "thalach", "oldpeak"]
    assert veri.ORDINAL == ["ca"]
    assert veri.KATEGORIK == ["sex", "cp", "fbs", "restecg", "exang",
                              "slope", "thal"]
    tum = veri.SAYISAL + veri.ORDINAL + veri.KATEGORIK
    assert len(tum) == len(set(tum)) == 13


def test_ham_degerler_olceklenmemis():
    X, _ = veri.yukle_veri()
    assert X["chol"].max() > 400 and X["age"].between(20, 90).all()
    assert np.isclose(X.loc[0, "age"], 63.0)
