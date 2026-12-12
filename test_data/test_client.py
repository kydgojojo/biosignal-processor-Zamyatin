"""Проверка REST API на эталонной синтетической ЭКГ и построение графиков."""

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

REFERENCE_FS = 250.0
REFERENCE_SAMPLES = 2500
REFERENCE_R_TIMES = 0.55 + np.arange(10) * 0.92
# Допуск для пика после причинного фильтра; включаем дискретизацию и фазовый сдвиг.
REFERENCE_TOLERANCE_SECONDS = 0.030


def check_api(analyze_url: str, samples: bytes, reference_result: dict) -> None:
    two_columns = b"\n".join(b"0," + sample for sample in samples.splitlines())
    files = {"file": ("two_channels.csv", two_columns, "text/csv")}
    params = {"fs": REFERENCE_FS}

    selected = requests.post(analyze_url, params={**params, "column": 1},
                             files=files, timeout=30)
    selected.raise_for_status()
    assert selected.json() == reference_result, "Результат выбора канала ЭКГ отличается от эталона"

    flat = requests.post(analyze_url, params={**params, "column": 0},
                         files=files, timeout=30)
    flat.raise_for_status()
    flat_result = flat.json()
    assert flat_result["raw_signal"] == [0.0] * REFERENCE_SAMPLES
    assert flat_result["detected_events"] == []
    assert flat_result["calculated_features"]["mean_heart_rate_bpm"] is None
    assert flat_result["calculated_features"]["triangular_index"] is None

    for query, request_files, status_code, detail in (
        ({**params, "column": 2}, files, 400, "Столбец 2 отсутствует"),
        ({"fs": 25}, files, 400, "0 < low_cut < high_cut < fs/2"),
        (params, None, 422, "body.file"),
    ):
        response = requests.post(analyze_url, params=query, files=request_files, timeout=30)
        assert response.status_code == status_code, response.text
        error = response.json()
        assert error["status"] == "error" and detail in error["detail"], error
    print("Дополнительные проверки пройдены: выбор канала, сигнал без пиков и ошибки 400/422")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=f"http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    parser.add_argument("--save", type=Path, help="Сохранить графики в файл вместо показа окна")
    args = parser.parse_args()

    sample_path = Path(__file__).with_name("raw_signal.txt")
    samples = sample_path.read_bytes()
    analyze_url = f"{args.url.rstrip('/')}/analyze"
    response = requests.post(
        analyze_url, params={"fs": REFERENCE_FS},
        files={"file": (sample_path.name, samples, "text/plain")}, timeout=30,
    )
    response.raise_for_status()
    result = response.json()
    raw = np.asarray(result["raw_signal"])
    filtered = np.asarray(result["filtered_signal"])
    events = np.asarray(result["detected_events"], dtype=int)
    features = result["calculated_features"]

    assert result["status"] == "success" and result["fs"] == REFERENCE_FS
    assert raw.size == filtered.size == REFERENCE_SAMPLES
    np.testing.assert_array_equal(raw, np.loadtxt(sample_path))
    assert np.isfinite(filtered).all()
    np.testing.assert_allclose(events / REFERENCE_FS, REFERENCE_R_TIMES,
                               atol=REFERENCE_TOLERANCE_SECONDS, rtol=0)
    assert features["r_peak_count"] == 10
    assert features["rr_count"] == features["rr_mode_bin_count"] == 9
    assert math.isclose(features["mean_heart_rate_bpm"], 60 / 0.92, rel_tol=0.005)
    assert math.isclose(features["triangular_index"], 10 / 9)
    check_api(analyze_url, samples, result)

    print(f"R-пиков: {features['r_peak_count']}")
    print(f"RR-интервалов: {features['rr_count']}")
    print(f"Средняя ЧСС: {features['mean_heart_rate_bpm']:.2f} уд/мин")
    print(f"Индекс триангулярности: {features['triangular_index']:.4f}")

    time = np.arange(raw.size) / REFERENCE_FS
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
    titles = ("Исходная ЭКГ", "ЭКГ после полосового фильтра Баттерворта 5–15 Гц")
    for axis, values, title in zip(axes, (raw, filtered), titles):
        axis.set_title(title, loc="left")
        axis.plot(time, values, linewidth=1.1)
        axis.scatter(time[events], values[events], s=23, color="crimson", label="R-пики", zorder=3)
        axis.set_ylabel("Амплитуда, усл. ед.")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set(xlabel="Время, с", xlim=(0, raw.size / REFERENCE_FS))
    fig.suptitle(f"ЧСС: {features['mean_heart_rate_bpm']:.2f} уд/мин   |   "
                 f"Индекс триангулярности: {features['triangular_index']:.4f}")
    if args.save:
        fig.savefig(args.save, dpi=160)
    else:
        plt.show()


if __name__ == "__main__":
    main()
