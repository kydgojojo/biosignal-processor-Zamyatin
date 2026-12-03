"""Фильтрация ЭКГ, локализация R-пиков и расчёт признаков."""

import numpy as np
from scipy import signal

import config


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Фильтрация сигнала в полосе, заданной вариантом."""
    low_cut = kwargs.get("low_cut", config.LOW_CUT_HZ)
    high_cut = kwargs.get("high_cut", config.HIGH_CUT_HZ)
    data = np.asarray(raw_data, dtype=float)
    if data.ndim != 1 or data.size < 3 or not np.isfinite(data).all():
        raise ValueError("Нужны не менее трёх конечных числовых отсчётов ЭКГ")
    if not np.isfinite(fs) or not 0 < low_cut < high_cut < fs / 2:
        raise ValueError("Требуется 0 < low_cut < high_cut < fs/2")

    # Полосовое преобразование удваивает порядок прототипа Баттерворта.
    sos = signal.butter(config.BANDPASS_ORDER // 2, (low_cut, high_cut),
                        btype="bandpass", fs=fs, output="sos")
    initial_state = signal.sosfilt_zi(sos) * data[0]
    filtered_data, _ = signal.sosfilt(sos, data, zi=initial_state)
    return filtered_data


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Локализация событий. Возвращает индексы R-пиков."""
    prominence = kwargs.get("prominence")
    data = np.asarray(filtered_data, dtype=float)
    if prominence is not None and (not np.isfinite(prominence) or prominence < 0):
        raise ValueError("prominence должен быть конечным и неотрицательным")
    if data.size < 3:
        return []

    # Первая разность / шаг времени приближает производную.
    derivative = np.diff(data, prepend=data[0]) * fs
    width = max(1, round(config.QRS_WINDOW_SECONDS * fs))
    integrated = signal.convolve(derivative ** 2, np.ones(width) / fs, mode="same")
    max_integral = float(np.max(integrated))
    if max_integral <= np.finfo(float).eps:
        return []
    if prominence is None:
        prominence = config.DEFAULT_PROMINENCE_FRACTION * max_integral

    distance = max(1, round(config.MIN_PEAK_DISTANCE_SECONDS * fs))
    radius = max(1, round(config.PEAK_SEARCH_RADIUS_SECONDS * fs))
    candidates, _ = signal.find_peaks(integrated, prominence=prominence, distance=distance)

    event_indices: list[int] = []
    for candidate in candidates:
        left = max(0, candidate - radius)
        right = min(data.size, candidate + radius + 1)
        peak = int(left + np.argmax(np.abs(data[left:right])))
        if not event_indices or peak - event_indices[-1] >= distance:
            event_indices.append(peak)
        elif abs(data[peak]) > abs(data[event_indices[-1]]):
            event_indices[-1] = peak
    return event_indices


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Расчёт статистических параметров и признаков ЭКГ."""
    rr = np.diff(np.asarray(event_indices, dtype=float)) / fs
    features = {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
        "r_peak_count": len(event_indices),
        "rr_count": int(rr.size),
        "rr_mode_bin_count": None,
        "rr_histogram_bin_width_seconds": config.RR_BIN_SECONDS,
        "mean_heart_rate_bpm": None,
        "triangular_index": None,
    }
    if rr.size:
        # Номер интервала гистограммы с началом отсчёта в нуле.
        bins = np.floor(rr / config.RR_BIN_SECONDS).astype(int)
        mode_height = int(np.unique(bins, return_counts=True)[1].max())
        features["rr_mode_bin_count"] = mode_height
        features["mean_heart_rate_bpm"] = float(config.SECONDS_PER_MINUTE / np.mean(rr))
        features["triangular_index"] = len(event_indices) / mode_height
    return features


def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS, **kwargs) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)

    # Этап 1: очистка от шумов.
    filtered_np = filter_signal(raw_np, fs, **kwargs)
    # Этап 2: поиск событий.
    events = detect_events(filtered_np, fs, **kwargs)
    # Этап 3: расчёт признаков.
    features = extract_features(filtered_np, events, fs)
    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
