"""Fungsi feature engineering yang DIPAKAI BERSAMA oleh notebook, train.py, dan app.py.

File ini harus ada satu folder dengan model_batu_ginjal.pkl, karena pipeline model
memanggil fungsi tambah_fitur() saat prediksi. Dengan begitu fitur turunan di aplikasi
selalu identik dengan saat training (tidak terjadi train-serve skew).
"""
import numpy as np
import pandas as pd

FITUR = ["gravity", "ph", "osmo", "cond", "urea", "calc"]


def tambah_fitur(d):
    """Menerima 6 fitur mentah, mengembalikan 8 fitur (6 mentah + 2 turunan)."""
    if not isinstance(d, pd.DataFrame):
        d = pd.DataFrame(d, columns=FITUR)
    d = d[FITUR].astype(float).copy()
    d["log_calc"] = np.log1p(d["calc"])                       # calc sangat miring ke kanan
    d["rasio_calc_urea"] = (d["calc"] / d["urea"]).replace([np.inf, -np.inf], np.nan)
    return d
