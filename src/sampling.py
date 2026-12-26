"""Lấy mẫu để vẽ và kiểm tra khả năng quan sát nhãn hiếm."""

from time import perf_counter
import tracemalloc

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .analysis import tvd
from .preprocessing import LABEL, LABELS, PAYLOAD, RARE, read_d1, write_table

METHODS = {
    "srs": "Ngẫu nhiên đơn",
    "proportional": "Phân tầng theo tỷ lệ",
    "minimum": "Phân tầng tối thiểu",
    "reservoir": "Reservoir",
}
SIZES = (500, 1000, 2000, 5000, 10000)
SEEDS = range(42, 72)
BENCHMARK_COLUMNS = [LABEL, "flow_duration", PAYLOAD]
STRATIFIED_METHODS = ("proportional", "minimum")
BENCHMARK_PLOTS = {
    "m5_time": (("prepare_ms", "Chuẩn bị (ms)"), ("sample_ms", "Chọn mẫu (ms)")),
    "m5_memory": (("python_peak_mib", "Đỉnh cấp phát Python (MiB)"),),
    "m5_render": (("figure_ms", "Dựng hình (ms)"), ("render_ms", "Kết xuất hình (ms)")),
}
MEMORY_SCOPE = "Đỉnh tracemalloc từ chuẩn bị phân tầng đến kết xuất Matplotlib, ngoài bước đọc Parquet."


def allocate(m, weights, capacity):
    """Largest remainder có giới hạn sức chứa, hòa theo thứ tự nhãn."""
    result = np.zeros(len(capacity), dtype=int)
    while result.sum() < m:
        remaining = m - result.sum()
        room = capacity - result
        active = room > 0
        active_weights = np.where(active, weights, 0)
        exact = remaining * active_weights / active_weights.sum()
        integer = np.floor(exact).astype(int)
        result += np.minimum(room, integer)
        marginal = np.argsort(-(exact - integer), kind="stable")
        candidates = marginal[result[marginal] < capacity[marginal]]
        result[candidates[:m-result.sum()]] += 1
    return result


def strata(labels):
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def sample_indices(method, labels, m, seed, groups=None):
    n = len(labels)
    if not 0 <= m <= n:
        raise ValueError("Cỡ mẫu phải nằm trong [0, N].")
    if m == n:
        return np.arange(n)
    if m == 0:
        return np.empty(0, dtype=int)
    rng = np.random.default_rng(seed)
    if method == "srs":
        return rng.choice(n, m, replace=False)
    if method == "reservoir":
        # R theo lô. Mỗi i dùng j độc lập trong [0, i]. Với mỗi vị trí
        # reservoir, lần ghi chấp nhận cuối cùng xác định dòng còn lại.
        chosen = np.arange(m)
        for start in range(m, n, 8192):
            incoming = np.arange(start, min(start+8192, n))
            slots = rng.integers(incoming + 1)
            update = slots < m
            np.maximum.at(chosen, slots[update], incoming[update])
        return chosen
    if method not in ("proportional", "minimum"):
        raise ValueError(f"Phương pháp lấy mẫu không hợp lệ: {method}")
    groups = strata(labels) if groups is None else groups
    size = np.array([len(group) for group in groups])
    reserve = np.minimum(5, size)
    quota = np.zeros_like(size)
    if method == "minimum":
        quota = allocate(min(m, reserve.sum()), np.ones(len(size)), reserve)
    quota += allocate(m-quota.sum(), size, size-quota)
    return np.concatenate([rng.choice(group, k, replace=False) for group, k in zip(groups, quota)])


def miss_probability(n, k, m):
    if not n or not k:
        return np.nan
    return float(hypergeom.pmf(0, n, k, m))


def threshold(n, k, q):
    if not n or not k:
        return None
    left, right = 0, n
    while left < right:
        middle = (left + right) // 2
        if 1 - miss_probability(n, k, middle) >= q:
            right = middle
        else:
            left = middle + 1
    return left


def probability_tables(counts, n):
    rng = np.random.default_rng(42)
    probabilities, thresholds = [], []
    for label in RARE:
        k = int(counts[label])
        for m in SIZES:
            theory = miss_probability(n, k, m)
            sim = np.mean(rng.hypergeometric(k, n-k, m, size=2000) == 0)
            probabilities.append((label, n, k, m, theory, sim, 2000, 42))
        for q in (.95, .99):
            m = threshold(n, k, q)
            prior = 1 - miss_probability(n, k, m-1)
            actual = 1 - miss_probability(n, k, m)
            assert prior < q <= actual
            thresholds.append((label, n, k, q, m, prior, actual))
    return (
        pd.DataFrame(probabilities, columns=[LABEL, "N", "K", "m", "p0", "sim_p0", "trials", "seed"]),
        pd.DataFrame(thresholds, columns=[LABEL, "N", "K", "q", "min_m", "hit_at_previous", "hit_at_min"]),
    )


def drawing(sample):
    figure = Figure(figsize=(6, 4), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.scatter(sample.flow_duration, sample[PAYLOAD], s=5, alpha=.3)
    return figure


def python_peak_mib(data, labels, method, m, seed):
    figure = None
    tracemalloc.start()
    try:
        groups = strata(labels) if method in STRATIFIED_METHODS else None
        indices = sample_indices(method, labels, m, seed, groups)
        figure = drawing(data.iloc[indices])
        figure.canvas.draw()
        return tracemalloc.get_traced_memory()[1] / 1024**2
    finally:
        tracemalloc.stop()
        if figure is not None:
            figure.clear()


def m5():
    from .visuals import m5_figures

    data = read_d1(BENCHMARK_COLUMNS)
    labels = data[LABEL].to_numpy()
    counts = data[LABEL].value_counts().reindex(LABELS, fill_value=0)
    n = len(data)
    baseline = counts / n
    probability, bounds = probability_tables(counts, n)
    write_table(probability, "m5_probability")
    write_table(bounds, "m5_thresholds")
    for method in METHODS:
        figure = drawing(data.iloc[sample_indices(method, labels, min(500, n), 41)])
        figure.canvas.draw()
        figure.clear()
    rows = []
    for method in METHODS:
        for m in SIZES:
            for seed in SEEDS:
                t0 = perf_counter()
                data = read_d1(BENCHMARK_COLUMNS)
                read_ms = (perf_counter() - t0) * 1000
                labels = data[LABEL].to_numpy()
                t0 = perf_counter()
                groups = strata(labels) if method in STRATIFIED_METHODS else None
                prepare_ms = (perf_counter() - t0) * 1000
                t0 = perf_counter()
                indices = sample_indices(method, labels, m, seed, groups)
                sample = data.iloc[indices]
                sample_ms = (perf_counter() - t0) * 1000
                assert len(indices) == len(np.unique(indices)) == m
                t0 = perf_counter()
                figure = drawing(sample)
                created = perf_counter()
                figure.canvas.draw()
                rendered = perf_counter()
                figure_ms = (created - t0) * 1000
                render_ms = (rendered - created) * 1000
                figure.clear()
                peak = python_peak_mib(data, labels, method, m, seed)
                observed = sample[LABEL].value_counts().reindex(LABELS, fill_value=0)
                retained = int(observed.gt(0).sum())
                rare = observed.loc[list(RARE)].gt(0)
                rows.append({
                    "method": method, "m": m, "seed": seed, "n": n, "labels": retained,
                    "coverage": retained / len(LABELS), "fin_present": int(rare.iloc[0]),
                    "ssh_present": int(rare.iloc[1]), "rare_retention": rare.mean(),
                    "tvd": tvd(baseline, observed / m),
                    "max_delta_pp": (baseline - observed / m).abs().max() * 100,
                    "read_ms": read_ms, "prepare_ms": prepare_ms, "sample_ms": sample_ms,
                    "figure_ms": figure_ms, "render_ms": render_ms, "python_peak_mib": peak,
                })
    runs = write_table(pd.DataFrame(rows), "m5_runs")
    metrics = ["coverage", "rare_retention", "fin_present", "ssh_present", "tvd", "max_delta_pp"]
    timings = ["read_ms", "prepare_ms", "sample_ms", "figure_ms", "render_ms", "python_peak_mib"]
    grouped = runs.groupby(["method", "m"])
    summary = grouped[metrics].mean()
    for q, name in ((.25, "q1"), (.5, "median"), (.75, "q3")):
        summary = summary.join(grouped[timings].quantile(q).add_suffix(f"_{name}"))
    summary = write_table(summary.reset_index(), "m5_summary")
    m5_figures(probability, summary)
    return bounds, summary
