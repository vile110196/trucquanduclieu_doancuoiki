"""Hình tĩnh dùng trong notebook, báo cáo và bảo vệ."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .preprocessing import CORR_COLUMNS, CORR_NAMES, FIGURES, FIGURE_PREVIEWS, KS, LABEL, LABELS, PAYLOAD, RARE

EXPORT_DPI = 900
PREVIEW_DPI = 110
NAVY = "#172c45"
TEAL = "#167e7d"
RUST = "#c45537"
BLUE = "#3d67a5"
SAND = "#e8a94d"
PALETTE = [TEAL, RUST, BLUE, SAND, "#7c4f98", "#617b32", "#b64e76",
           "#516376", "#ab6441", "#477eaa", "#816439", "#6875ac"]
LABEL_COLORS = dict(zip(LABELS, PALETTE))
REPORT_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY,
    "axes.grid": True, "grid.color": "#dae3ea", "grid.alpha": .65,
    "axes.axisbelow": True, "axes.titlesize": 12,
}


def count_label(value):
    return f"{value:,.0f}".replace(",", ".")


def write_figure_png(fig, path, dpi, caption):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, dpi=dpi, facecolor="white",
                    metadata={"Title": path.stem, "Description": caption})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save(fig, name, scope, n):
    caption = f"Nguồn RT-IoT2022 (UCI). {scope.rstrip('.')}. N = {count_label(n)} luồng."
    width, height = fig.get_size_inches()
    notes = fill(caption, width=int(width * 13), break_long_words=False, break_on_hyphens=False)
    bottom = (.14 * len(notes.splitlines()) + .11) / height
    try:
        fig.tight_layout(rect=(0, bottom, 1, .99))
        fig.text(.018, .06 / height, notes, va="bottom", fontsize=8.5,
                 linespacing=1.15, color="#4d657c")
        write_figure_png(fig, FIGURES / f"{name}.png", EXPORT_DPI, caption)
        write_figure_png(fig, FIGURE_PREVIEWS / f"{name}.png", PREVIEW_DPI, caption)
    finally:
        plt.close(fig)


@plt.style.context(REPORT_STYLE, after_reset=True)
def diagnostics(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.suptitle("Phân phối payload trên thang gốc và thang log1p")
    values = data[PAYLOAD]
    for ax, x, label in zip(axes, (values, np.log1p(values)), ("Payload (byte)", "log1p(payload theo byte)")):
        ax.hist(x, bins=35, color=TEAL)
        ax.set(xlabel=label, ylabel="Số luồng", yscale="symlog", title=label)
    save(fig, "diagnostic_hist", "D0, trục số luồng dùng thang symlog", len(data))
    fig, ax = plt.subplots(figsize=(7.8, 3.3))
    ax.boxplot([np.log1p(data[PAYLOAD]), np.log1p(data.flow_duration)], tick_labels=["Payload (byte)", "Thời lượng (giây)"])
    ax.set(xlabel="Biến và đơn vị gốc", ylabel="log1p(giá trị)", title="Hộp phân phối payload và thời lượng")
    save(fig, "diagnostic_box", "D0, hộp là Q1–Q3, vạch giữa là trung vị, chấm là điểm ngoài râu 1,5 IQR",
         len(data))


@plt.style.context(REPORT_STYLE, after_reset=True)
def quality_figures(profile, checks, duplicates, outliers, durations):
    n = checks["rows"]
    entries = {
        "Ô thiếu (ô)": int(profile.missing.sum()),
        "Dịch vụ ghi dấu − (luồng)": checks["service_dash"],
        "Lặp sau lần đầu (luồng)": checks["exact_duplicate_rows"],
        "Thời lượng bằng 0 (luồng)": checks["zero_duration"],
    }
    fig, ax = plt.subplots(figsize=(9, 3.45))
    bars = ax.barh(list(entries), list(entries.values()), color=[BLUE, TEAL, RUST, SAND])
    ax.bar_label(bars, fmt=count_label, padding=4)
    ax.set(xlabel="Số ô hoặc số luồng", ylabel="Chỉ tiêu", xlim=(0, max(1, max(entries.values()) * 1.23)),
           title="Kiểm tra chất lượng theo từng tiêu chí")
    ax.invert_yaxis()
    save(fig, "quality_counts", "D0, các nhóm có thể chồng lấn", n)

    ranked = duplicates.sort_values("duplicate_pct", ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 5.35))
    bars = ax.barh(ranked[LABEL], ranked.duplicate_pct, color=RUST)
    ax.bar_label(bars, labels=[f"{count_label(row.duplicate_rows)}/{count_label(row.rows)}" for row in ranked.itertuples()],
                 padding=4, fontsize=8)
    ax.set(xlabel="Tỷ lệ lặp trong nhãn (%)", ylabel="Nhãn luồng",
           xlim=(0, max(ranked.duplicate_pct.max() * 1.33, 1)),
           title="Luồng lặp sau lần đầu theo nhãn")
    save(fig, "duplicate_rates", "D0 chuẩn hóa, số cạnh thanh là số luồng lặp chia tổng luồng trong nhãn", n)

    flags = outliers.loc[outliers.scope.eq("D1")].set_index("field")
    selected = [PAYLOAD, *flags.drop(index=PAYLOAD).nlargest(7, "iqr_flags").index]
    selected = flags.loc[selected].iloc[::-1]
    y = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(10, 4.75))
    bars = ax.barh(y - .18, selected.iqr_flags, height=.34, label="Quy tắc IQR", color=TEAL)
    z_bars = ax.barh(y + .18, selected.z_flags.fillna(0), height=.34, label="|z| > 3", color=BLUE)
    ax.bar_label(bars, fmt=count_label, padding=3, fontsize=7)
    ax.bar_label(z_bars, labels=["KXĐ" if pd.isna(x) else count_label(x) for x in selected.z_flags],
                 padding=3, fontsize=7)
    maximum = selected[["iqr_flags", "z_flags"]].max().max()
    ax.set(yticks=y, yticklabels=[f"{field} (IQR = 0)" if row.iqr_degenerate else field
                                 for field, row in selected.iterrows()],
           xlabel="Số luồng được gắn cờ", ylabel="Trường dữ liệu", xlim=(0, max(1, maximum * 1.23)),
           title="Số luồng được gắn cờ theo IQR và |z|")
    ax.legend()
    save(fig, "outlier_rules",
         "D1, payload và 7 biến có nhiều cờ IQR nhất. KXĐ là giá trị không xác định", n)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [f"{label} (n={count_label(total)})"
              for label, total in durations[[LABEL, "rows"]].itertuples(index=False, name=None)]
    ax.barh(labels, durations.zero_pct, color=RUST, label="Thời lượng bằng 0")
    ax.barh(labels, durations.positive_pct, left=durations.zero_pct, color=TEAL, label="Thời lượng dương")
    ax.set(xlim=(0, 100), xlabel="Tỷ lệ trong nhãn (%)", ylabel="Nhãn luồng",
           title="Thời lượng bằng 0 theo nhãn")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2)
    ax.invert_yaxis()
    save(fig, "zero_duration", "D0 chuẩn hóa, mẫu số riêng theo nhãn", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def eda_figures(data, summary, proto):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), gridspec_kw={"width_ratios": [2, 1.35]})
    fig.suptitle("Phân bố số luồng theo nhãn")
    counts = summary.flows.sort_values()
    for ax, selected, title in zip(axes, (counts, counts.iloc[:5]), ("Đủ 12 nhãn", "Năm nhãn ít luồng nhất")):
        ax.barh(selected.index, selected, color=TEAL)
        ax.set(xlabel="Số luồng", ylabel="Nhãn luồng", title=title, xlim=(0, selected.max() * 1.24))
        ax.bar_label(ax.containers[0], fmt=count_label, padding=3, fontsize=8)
    save(fig, "b1_labels", "D1, toàn bộ", len(data))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    heatmap(fig, ax, proto, 0, 100, "Tỷ lệ trong nhãn (%)", "YlGnBu", annotate=True)
    ax.set(xlabel="Giao thức", ylabel="Nhãn luồng", title="Giao thức trong từng nhãn")
    save(fig, "b2_proto", "D1, mẫu số riêng từng hàng", len(data))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    fig.suptitle("Phân phối số gói theo chiều truyền")
    groups = list(data.groupby(LABEL))
    labels = [f"{label} (n={count_label(len(group))})" for label, group in groups]
    for ax, transform, title in zip(axes, (lambda x: x, np.log1p), ("Thang gốc (gói)", "log1p(số gói)")):
        for offset, col, color, direction in (
            (-.15, "fwd_pkts_tot", TEAL, "Chiều đi"), (.15, "bwd_pkts_tot", RUST, "Chiều về"),
        ):
            ax.boxplot([transform(g[col]) for _, g in groups], positions=np.arange(len(groups)) + offset,
                       orientation="horizontal", patch_artist=True, widths=.24, manage_ticks=False,
                       boxprops={"facecolor": color, "alpha": .45}, flierprops={"markersize": 1, "alpha": .25})
            ax.plot([], [], color=color, label=direction)
        ax.set(xlabel=title, yticks=range(len(labels)), yticklabels=labels)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Nhãn luồng")
    save(fig, "b3_packets", "D1, hộp là Q1–Q3, vạch giữa là trung vị, cỡ nhóm trong ngoặc", len(data))


@plt.style.context(REPORT_STYLE, after_reset=True)
def extended_eda_figures(data, durations, services, ports):
    n = len(data)
    fig, ax = plt.subplots(figsize=(9.5, 5.55))
    for i, (label, group) in enumerate(data.groupby(LABEL, sort=True)):
        values = np.log1p(group.flow_duration.to_numpy())
        if len(values) > 1 and np.ptp(values) > 0:
            violins = ax.violinplot(values, positions=[i], widths=.78, points=60,
                                    orientation="horizontal", showextrema=False)
            violins["bodies"][0].set_facecolor(TEAL)
        median = durations.loc[durations[LABEL].eq(label), "median"].iloc[0]
        ax.scatter(np.log1p(median), i, color=NAVY, s=18, zorder=3)
    ax.set(yticks=range(len(durations)), yticklabels=durations[LABEL],
           xlabel="log1p(thời lượng theo giây)", ylabel="Nhãn luồng", title="Phân phối thời lượng và trung vị")
    ax.invert_yaxis()
    ax.legend(handles=[Line2D([], [], color=NAVY, marker="o", linestyle="none", label="Trung vị")])
    save(fig, "b4_violin", "D1 kể cả thời lượng 0. Nhóm có thời lượng hằng hiển thị bằng một chấm", n)

    shares = services.pivot(index=LABEL, columns="service", values="pct").reindex(
        columns=services.service.drop_duplicates())
    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    left = np.zeros(len(shares))
    for i, name in enumerate(shares):
        color = {"Chưa xác định": "#a2acb9", "Khác": "#57496d"}.get(name, PALETTE[i])
        ax.barh(shares.index, shares[name], left=left, color=color, label=name)
        left += shares[name].to_numpy()
    ax.set(xlim=(0, 100), xlabel="Tỷ lệ trong nhãn (%)", ylabel="Nhãn luồng", title="Cơ cấu dịch vụ theo nhãn")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, fontsize=8, title="Dịch vụ")
    ax.invert_yaxis()
    save(fig, "b5_services", "D1. Khác gồm dịch vụ có tên ngoài sáu dịch vụ phổ biến nhất", n)

    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    cells = ax.hexbin(np.log1p(data.flow_duration), np.log1p(data[PAYLOAD]),
                      gridsize=45, mincnt=1, bins="log", cmap="YlGnBu")
    ax.set(xlabel="log1p(thời lượng theo giây)", ylabel="log1p(payload theo byte)",
           title="Mật độ thời lượng và payload")
    fig.colorbar(cells, ax=ax, label="Số luồng mỗi ô, thang log")
    centers = pd.DataFrame(cells.get_offsets(), columns=["log1p_duration_center", "log1p_payload_center"])
    centers["flows"] = np.asarray(cells.get_array(), dtype=int)
    save(fig, "b6_density", "D1, mỗi luồng thuộc một ô", n)

    top = ports.head(10)
    names = top.port.astype(str).tolist()
    counts = top.flows.to_numpy()
    if len(ports) > len(top):
        names.append("Khác")
        counts = np.r_[counts, ports.flows.iloc[len(top):].sum()]
    fig, ax = plt.subplots(figsize=(9, 4.45))
    bars = ax.bar(names, counts, color=TEAL, label="Số luồng theo cổng")
    ax.set(xlabel="Cổng đích", ylabel="Số luồng", title="Pareto cổng đích")
    right = ax.twinx()
    line, = right.plot(names, counts.cumsum() / n * 100, "-o", color=RUST,
                       label="Tỷ lệ tích lũy trên D1")
    right.set(ylabel="Tỷ lệ tích lũy (%)", ylim=(0, 100))
    right.yaxis.set_major_formatter(PercentFormatter())
    right.grid(False)
    ax.legend(handles=[bars, line], loc="center right", fontsize=8)
    save(fig, "b7_pareto", "D1, 10 cổng nhiều luồng nhất và nhóm Khác", n)
    return centers


def heatmap(fig, ax, table, low, high, unit, cmap, annotate=False, precision=1):
    palette = plt.get_cmap(cmap).with_extremes(bad="#e0e7ec")
    heat = ax.imshow(table, aspect="auto", vmin=low, vmax=high, cmap=palette)
    ax.set(xticks=range(len(table.columns)), xticklabels=table.columns,
           yticks=range(len(table.index)), yticklabels=table.index)
    ax.grid(False)
    fig.colorbar(heat, ax=ax, label=unit, shrink=.78)
    if annotate:
        for i, row in enumerate(table.to_numpy()):
            for j, value in enumerate(row):
                valid = np.isfinite(value)
                color = palette(heat.norm(value))[:3] if valid else palette.get_bad()[:3]
                luminance = np.dot(color, [0.213, 0.715, 0.072])
                text = f"{value:.{precision}f}".replace(".", ",") if valid else "KXĐ"
                ax.text(j, i, text, ha="center", va="center",
                        color="white" if luminance < .49 else NAVY, fontsize=8)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m3_rank_figure(scenarios):
    ranks = scenarios.pivot(index="k", columns=LABEL, values="rank").reindex(KS)
    leaders = ranks.columns[ranks.le(3).any()]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for label in leaders:
        ax.plot(range(len(KS)), ranks[label], marker="o", color=LABEL_COLORS[label], label=label)
    ax.set(xticks=range(len(KS)), xticklabels=KS, xlabel="Số luồng payload lớn nhất tạm bỏ",
           ylabel="Hạng theo tổng payload", yticks=range(1, len(LABELS) + 1),
           ylim=(len(LABELS) + .5, .5), title="Thứ hạng các nhãn từng vào top 3")
    if len(leaders):
        ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8, title="Nhãn luồng")
    return fig


@plt.style.context(REPORT_STYLE, after_reset=True)
def m123_figures(base, rates, detail, scenarios, curves):
    n = int(base.flows.sum())
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    for label, row in base.iterrows():
        highlighted = label in ("DOS_SYN_Hping", "ARP_poisioning")
        values = row[["flows_rank", "packets_rank", "payload_rank"]]
        ax.plot(range(3), values, marker="o", lw=2.8 if highlighted else 1.15, label=label,
                color=LABEL_COLORS[label], alpha=1 if highlighted else .78)
    ax.set(xticks=range(3), xticklabels=["Luồng", "Gói", "Payload (byte)"],
           yticks=range(1, len(LABELS) + 1), xlabel="Đơn vị xếp hạng", ylabel="Hạng",
           xlim=(-.13, 2.15), ylim=(len(LABELS) + .5, .5), title="Thứ hạng nhãn theo đơn vị đo")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8, title="Nhãn luồng")
    save(fig, "m1_rank", "D1, hạng 1 là tổng lớn nhất của đơn vị đang xét", n)
    fig, ax = plt.subplots(figsize=(8.7, 3.8))
    ax.barh(rates.scope, rates.attack_pct, color=[BLUE, TEAL, RUST])
    ax.set(xlim=(0, 130), xlabel="Tỷ lệ luồng tấn công (%)", ylabel="Tập so sánh",
           title="Tỷ lệ tấn công theo điều kiện dịch vụ", xticks=range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter())
    for i, r in enumerate(rates.itertuples()):
        ratio = f"{r.attack_pct:.2f}".replace(".", ",")
        ax.text(r.attack_pct + 1.4, i, f"{ratio}%  ({count_label(r.attacks)}/{count_label(r.n)})",
                va="center", fontsize=9)
    ax.invert_yaxis()
    save(fig, "m2_rates", "D1, D3 và dịch vụ chưa xác định. Trong ngoặc là số luồng tấn công chia cỡ tập", n)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    heatmap(fig, ax, detail[["retained_pct"]].rename(columns={"retained_pct": "Có tên"}), 0, 100, "Giữ lại trong nhãn (%)", "YlGnBu", True)
    ax.set(xlabel="Điều kiện tên dịch vụ", ylabel="Nhãn luồng", title="Tỷ lệ giữ lại khi chọn dịch vụ có tên")
    save(fig, "m2_retention", "D3 trên từng nhãn D1", n)
    focus = scenarios.loc[scenarios[LABEL].eq("MQTT_Publish")].set_index("k").reindex(KS)
    save(m3_rank_figure(scenarios), "m3_ranks", "D4(k), hạng theo payload trong tập còn lại ở mỗi k", n)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(range(len(KS)), focus.share_pct, marker="o", color=RUST)
    ax.set(xticks=range(len(KS)), xticklabels=KS, xlabel="Số luồng payload lớn nhất tạm bỏ",
           ylabel="Tỷ trọng payload (%)", ylim=(0, focus.share_pct.max() * 1.24),
           title="Tỷ trọng payload của MQTT_Publish")
    for point, value in enumerate(focus.share_pct):
        if np.isfinite(value):
            ax.annotate(f"{value:.2f}%".replace(".", ","), (point, value), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8)
    save(fig, "m3_share", "D4(k), mẫu số là tổng payload sau loại", n)
    fig, ax = plt.subplots(figsize=(7.7, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#718498", label="Bình đẳng")
    for (k, (x, y)), color in zip(curves.items(), PALETTE):
        ax.plot(x, y, color=color, label=f"k = {k}, n = {count_label(len(x) - 1)}")
    ax.set(xlabel="Tỷ lệ luồng tích lũy (%)", ylabel="Tỷ lệ payload tích lũy (%)",
           xlim=(0, 1), ylim=(0, 1), title="Đường Lorenz trước và sau khi bỏ luồng cực đại")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", title="Kịch bản")
    save(fig, "m3_lorenz", "D4(k), đường Lorenz", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m1_d2_figure(delta, n):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.25), sharey=True)
    fig.suptitle("Chênh lệch tỷ trọng sau khi loại dòng lặp")
    extent = max(.01, np.abs(delta.to_numpy()).max()) * 1.12
    for ax, col, name in zip(axes, ("flows_pct", "packets_pct", "payload_pct"), ("Luồng", "Gói", "Payload")):
        ax.barh(delta.index, delta[col], color=np.where(delta[col].ge(0), TEAL, RUST))
        ax.axvline(0, color=NAVY, lw=1)
        ax.set(title=name, xlabel="Điểm phần trăm", xlim=(-extent, extent))
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Nhãn luồng")
    save(fig, "m1_d2_delta", "D2 trừ D1, mỗi tỷ trọng tính theo tổng của tập tương ứng", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m4_figures(corr, boot):
    pair_delta = corr.loc[corr.scope.ne("D1")].assign(pair=lambda f: f.a + " / " + f.b)
    table = pair_delta.pivot(index="scope", columns="pair", values="delta")
    index = boot.set_index("scope").n
    table.index = [f"{label} (n={count_label(index[label])})" for label in table.index]
    table.columns = [" / ".join(CORR_NAMES[col] for col in pair.split(" / ")) for pair in table.columns]
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    heatmap(fig, ax, table, -2, 2, "ρ nhóm − ρ chung", "RdBu_r")
    ax.tick_params(axis="x", labelrotation=55)
    ax.set(xlabel="Cặp biến", ylabel="Nhãn luồng", title="Chênh lệch Spearman giữa từng nhãn và toàn D1")
    n = int(boot.n.sum())
    save(fig, "m4_heatmap", "D1, cỡ nhóm trong ngoặc. Ô xám là hệ số không xác định", n)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    boot = boot.sort_values("delta", na_position="last").reset_index(drop=True)
    for i, row in boot.iterrows():
        if np.isfinite(row.delta):
            color = RUST if row.small_group else TEAL
            ax.hlines(i, row.lo, row.hi, color=color, lw=1.8)
            ax.scatter(row.delta, i, color=color, zorder=3)
        else:
            ax.text(.04, i, "Không xác định", color="#4d657c", va="center", fontsize=8)
    ax.axvline(0, color=NAVY, ls="--", lw=1)
    ax.set(yticks=range(len(boot)), yticklabels=[f"{r.scope} (n={count_label(r.n)})" for r in boot.itertuples()],
           xlabel="Chênh lệch ρ Spearman, nhóm − D1", ylabel="Nhãn luồng",
           title="Chênh lệch tương quan giữa thời lượng và payload")
    ax.legend(handles=[
        Line2D([], [], color=TEAL, marker="o", label="Nhóm n ≥ 100"),
        Line2D([], [], color=RUST, marker="o", label="Nhóm n < 100"),
    ], fontsize=8)
    save(fig, "m4_bootstrap", "D1, 500 lượt bootstrap. Chấm là chênh lệch quan sát, đoạn ngang là khoảng 95%", n)


def overall_correlation_matrix(rows, value):
    matrix = pd.DataFrame(np.nan, index=CORR_COLUMNS, columns=CORR_COLUMNS)
    for row in rows.itertuples(index=False):
        matrix.loc[row.a, row.b] = matrix.loc[row.b, row.a] = getattr(row, value)
        if value == "coefficient":
            for column, count in ((row.a, row.unique_a), (row.b, row.unique_b)):
                if count >= 2:
                    matrix.loc[column, column] = 1.
    return matrix.rename(index=CORR_NAMES, columns=CORR_NAMES)


@plt.style.context(REPORT_STYLE, after_reset=True)
def correlation_figures(spearman, pearson, sensitivity, changes, n):
    overall = [overall_correlation_matrix(rows.loc[rows.scope.eq("D1")], "coefficient")
               for rows in (spearman, pearson)]
    fig, ax = plt.subplots(figsize=(7.3, 5.2))
    heatmap(fig, ax, overall[0], -1, 1, "Hệ số ρ", "RdBu_r", annotate=True, precision=2)
    ax.tick_params(axis="x", labelrotation=28)
    ax.set(xlabel="Biến", ylabel="Biến", title="Tương quan Spearman trên toàn D1")
    save(fig, "m4_overall", "D1, ô xám là hệ số không xác định", n)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.25))
    fig.suptitle("So sánh hai hệ số tương quan trên toàn D1")
    for ax, matrix, method in zip(axes, overall, ("Spearman", "Pearson")):
        heatmap(fig, ax, matrix, -1, 1, "Hệ số", "RdBu_r", annotate=True, precision=2)
        ax.tick_params(axis="x", labelrotation=28)
        ax.set(xlabel="Biến", ylabel="Biến", title=method)
    save(fig, "m4_methods", "D1, cùng thứ tự biến và thang màu", n)

    fig, grid = plt.subplots(2, 3, figsize=(13.8, 7.8))
    fig.suptitle("Độ nhạy Spearman theo cách xử lý thời lượng")
    scenes = sensitivity.loc[sensitivity.scope.eq("D1") & sensitivity.method.eq("spearman")]
    for ax, scenario in zip(grid[0], ["T0", "T1", "T2"]):
        rows = scenes.loc[scenes.scenario.eq(scenario)]
        heatmap(fig, ax, overall_correlation_matrix(rows, "coefficient"), -1, 1, "ρ", "RdBu_r")
        ax.tick_params(axis="x", labelrotation=30)
        ax.set_title(f"{scenario} · {count_label(rows.n.max())} luồng")
    difference = changes.loc[changes.scope.eq("D1") & changes.method.eq("spearman")]
    for ax, col, title in zip(grid[1], ("delta_filter", "delta_recalculated"), ("T1 − T0", "T2 − T1")):
        heatmap(fig, ax, overall_correlation_matrix(difference, col), -2, 2, "Δρ", "RdBu_r")
        ax.tick_params(axis="x", labelrotation=30)
        ax.set_title(title)
    grid[1, 2].axis("off")
    grid[1, 2].text(
        .03, .9, "T0   Giữ toàn D1 và tốc độ gốc.\n\n"
        "T1   Giữ thời lượng dương và tốc độ gốc.\n\n"
        "T2   Cùng luồng với T1. Tính tốc độ gói\n"
        "        bằng tổng số gói chia thời lượng.\n\n"
        "Ô xám   Hệ số không xác định.",
        va="top", fontsize=9, transform=grid[1, 2].transAxes,
    )
    save(fig, "m4_duration", "D1, hệ số dùng thang −1 đến 1, chênh lệch dùng thang −2 đến 2", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m5_figures(probability, summary):
    from .sampling import BENCHMARK_PLOTS, METHODS

    n = int(probability.N.iloc[0])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for label, color in zip(RARE, PALETTE):
        group = probability.loc[probability[LABEL].eq(label)]
        ax.plot(group.m, group.p0, color=color, label=f"{label}, K = {group.K.iloc[0]}")
        ax.scatter(group.m, group.sim_p0, color=color, edgecolor="white", s=48, zorder=3)
    ax.set(xlabel="Cỡ mẫu ngẫu nhiên đơn (luồng)", ylabel="Xác suất bỏ sót nhãn (%)", ylim=(0, 1.02),
           title="Xác suất bỏ sót hai nhãn hiếm")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(title="Nhãn hiếm và số luồng K", fontsize=8)
    save(fig, "m5_probability", "D1, đường là xác suất siêu bội, mỗi chấm tổng hợp 2.000 lượt mô phỏng", n)
    for mode in ("coverage", "tradeoff"):
        fig, ax = plt.subplots(figsize=(8.3, 4.15))
        for (method, name), color, marker in zip(METHODS.items(), PALETTE, ["o", "s", "^", "D"]):
            group = summary.loc[summary.method.eq(method)]
            ax.plot(group.m if mode == "coverage" else group.tvd, group.coverage,
                    color=color, marker=marker, label=name, lw=1.8)
        ax.set(xlabel="Cỡ mẫu (luồng)" if mode == "coverage" else "TVD trung bình so với D1 (0–1)",
               ylabel="Độ bao phủ nhãn trung bình (%)",
               title="Độ bao phủ nhãn theo cỡ mẫu" if mode == "coverage" else "Độ bao phủ nhãn và sai lệch tỷ trọng")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8, title="Phương pháp")
        save(fig, f"m5_{mode}", "D1, mỗi điểm là trung bình của 30 seed tại một cỡ mẫu", n)
    for name, panels in BENCHMARK_PLOTS.items():
        fig, axes = plt.subplots(1, len(panels), figsize=(7.7 * len(panels), 4.25), squeeze=False)
        for ax, (column, title) in zip(axes[0], panels):
            for (method, label), color in zip(METHODS.items(), PALETTE):
                group = summary.loc[summary.method.eq(method)].sort_values("m")
                ax.plot(group.m, group[f"{column}_median"], "-o", color=color, label=label)
                ax.fill_between(group.m, group[f"{column}_q1"], group[f"{column}_q3"], color=color, alpha=.17)
            ax.set(xlabel="Cỡ mẫu (luồng)", ylabel=title, ylim=(0, None))
        axes[0, 0].legend(fontsize=8, title="Phương pháp")
        scope = "D1, 30 seed mỗi cấu hình. Đường là trung vị, dải màu là Q1–Q3"
        if name == "m5_time":
            fig.suptitle("Thời gian chuẩn bị và chọn mẫu")
        if name == "m5_render":
            fig.suptitle("Thời gian dựng và kết xuất hình Matplotlib trên máy chạy")
        if name == "m5_memory":
            axes[0, 0].set_title("Đỉnh cấp phát từ chuẩn bị phân tầng đến kết xuất")
            scope += ". Đỉnh tracemalloc, đọc Parquet đo riêng"
        save(fig, name, scope, n)
