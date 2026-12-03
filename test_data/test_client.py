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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=f"http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    parser.add_argument("--save", type=Path, help="Сохранить графики в файл вместо показа окна")
    args = parser.parse_args()

    sample_path = Path(__file__).with_name("raw_signal.txt")
    with sample_path.open("rb") as sample:
        response = requests.post(
            f"{args.url.rstrip('/')}/analyze", params={"fs": REFERENCE_FS},
            files={"file": (sample_path.name, sample, "text/plain")}, timeout=30,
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
    assert features["r_peak_count"] == 10 and features["rr_mode_bin_count"] == 9
    assert math.isclose(features["mean_heart_rate_bpm"], 60 / 0.92, rel_tol=0.005)
    assert math.isclose(features["triangular_index"], 10 / 9)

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
    axes[-1].set_xlabel("Время, с")
    fig.suptitle(f"ЧСС: {features['mean_heart_rate_bpm']:.2f} уд/мин   |   "
                 f"Индекс триангулярности: {features['triangular_index']:.4f}")
    if args.save:
        fig.savefig(args.save, dpi=160)
    else:
        plt.show()


if __name__ == "__main__":
    main()
