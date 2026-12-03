"""Shared project paths, constants, and thermodynamic feature engineering."""

import os
from typing import Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "fridge_fault_timeseries_dataset.csv")
SAMPLE_RUNS_PATH = os.path.join(BASE_DIR, "dataset", "sample_test_runs.csv")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "final_patchtst_fridge_model")

WINDOW_SIZE = 128
STRIDE = 32
FUTURE_STEP = 20

METADATA_COLS = frozenset({
    "timestamp", "datetime", "fault", "binary_fault",
    "future_fault", "Unnamed: 0", "id", "run_id",
    "fault_encoded", "taregt", "fault_id",
})

RAW_THERMO_COLS = (
    "T_set", "T_cab", "T_evap_sat", "T_cond_sat",
    "P_suc_bar", "P_dis_bar", "N_comp_Hz",
    "P_comp_W", "Q_evap_W", "T_cab_meas",
)

EPS = 1e-5


def add_thermodynamic_features(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """Compute the 9 thermodynamic domain features expected by the PatchTST model."""
    out = df if inplace else df.copy()
    p_comp_safe = out["P_comp_W"] + EPS

    out["PressRatio"] = out["P_dis_bar"] / (out["P_suc_bar"] + EPS)
    out["PressDiff"] = out["P_dis_bar"] - out["P_suc_bar"]
    out["TempLift"] = out["T_cond_sat"] - out["T_evap_sat"]
    out["T_error"] = out["T_cab"] - out["T_set"]
    out["Sensor_Delta"] = out["T_cab_meas"] - out["T_cab"]
    out["PowerPerHz"] = out["P_comp_W"] / (out["N_comp_Hz"] + EPS)
    out["DischargeLoad"] = out["P_dis_bar"] / p_comp_safe
    out["EvapLoad"] = out["Q_evap_W"] / p_comp_safe
    out["CondenserThermalResistanceProxy"] = (out["T_cond_sat"] - out["T_cab"]) / p_comp_safe
    return out


def create_sliding_windows(
    values: np.ndarray,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> np.ndarray:
    """Slice a 2D array (T, C) into contiguous 3D windows (N, window_size, C) via strided view."""
    if len(values) < window_size:
        return np.empty((0, window_size, values.shape[1]), dtype=np.float32)
    windows = sliding_window_view(values, window_shape=window_size, axis=0)[::stride]
    return np.ascontiguousarray(np.swapaxes(windows, 1, 2), dtype=np.float32)


def create_labeled_windows(
    values: np.ndarray,
    targets: np.ndarray,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice 2D sensor values and 1D targets into aligned (X, y) windows for training/eval."""
    X = create_sliding_windows(values, window_size=window_size, stride=stride)
    if len(X) == 0:
        return X, np.empty((0,), dtype=np.int64)
    end_indices = np.arange(window_size - 1, len(values), stride)[: len(X)]
    y = np.ascontiguousarray(targets[end_indices], dtype=np.int64)
    return X, y
