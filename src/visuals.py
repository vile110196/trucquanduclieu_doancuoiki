"""Hình tĩnh dùng trong notebook, báo cáo và bảo vệ."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .preprocessing import CORR_COLUMNS, FIGURES, KS, LABEL, PAYLOAD, RARE

NAVY = "#172c45"
TEAL = "#167e7d"
RUST = "#c45537"
BLUE = "#3d67a5"
SAND = "#e8a94d"
PALETTE = [TEAL, RUST, BLUE, SAND, "#7c4f98", "#617b32", "#b64e76",
           "#516376", "#ab6441", "#477eaa", "#816439", "#6875ac"]
REPORT_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY,
    "axes.grid": True, "grid.color": "#dae3ea", "grid.alpha": .65,
    "axes.axisbelow": True, "axes.titlesize": 12,
}


def save(fig, name, scope, n):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, .06, 1, .99))
    fig.text(.015, .013, f"Nguồn RT-IoT2022 (UCI)  |  {scope}  |  N = {n:,} luồng", fontsize=8, color="#4d657c")
    fig.savefig(FIGURES / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


@plt.style.context(REPORT_STYLE, after_reset=True)
def diagnostics(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    values = data[PAYLOAD]
    for ax, x, label in zip(axes, (values, np.log1p(values)), ("Payload (byte)", "log1p(payload theo byte)")):
        ax.hist(x, bins=35, color=TEAL)
        ax.set(xlabel=label, ylabel="Số luồng", yscale="symlog", title=label)
    save(fig, "diagnostic_hist", "D0", len(data))
    fig, ax = plt.subplots(figsize=(7.8, 3.3))
    ax.boxplot([np.log1p(data[PAYLOAD]), np.log1p(data.flow_duration)], tick_labels=["Payload (byte)", "Thời lượng (giây)"])
    ax.set(ylabel="log1p(giá trị)", title="Phân bố và điểm ngoài râu hộp")
    save(fig, "diagnostic_box", "D0", len(data))


@plt.style.context(REPORT_STYLE, after_reset=True)
def eda_figures(data, summary, proto):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), gridspec_kw={"width_ratios": [2, 1.35]})
    counts = summary.flows.sort_values()
    for ax, selected, title in zip(axes, (counts, counts.iloc[:5]), ("Đủ 12 nhãn", "Năm nhãn ít luồng nhất")):
        ax.barh(selected.index, selected, color=TEAL)
        ax.set(xlabel="Số luồng", title=title, xlim=(0, selected.max()*1.24))
        ax.bar_label(ax.containers[0], fmt=lambda value: f"{value:,.0f}", padding=3, fontsize=8)
    save(fig, "b1_labels", "D1, toàn bộ", len(data))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    heatmap(fig, ax, proto, 0, 100, "Tỷ lệ trong nhãn (%)", "YlGnBu", annotate=True)
    ax.set_title("Giao thức trong từng nhãn")
    save(fig, "b2_proto", "D1, mẫu số riêng từng hàng", len(data))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    groups = list(data.groupby(LABEL))
    labels = [f"{label} ({len(group):,})" for label, group in groups]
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
    save(fig, "b3_packets", "D1, cỡ nhóm trong ngoặc", len(data))


def heatmap(fig, ax, table, low, high, unit, cmap, annotate=False):
    palette = plt.get_cmap(cmap).with_extremes(bad="#e0e7ec")
    heat = ax.imshow(table, aspect="auto", vmin=low, vmax=high, cmap=palette)
    ax.set(xticks=range(len(table.columns)), xticklabels=table.columns,
           yticks=range(len(table.index)), yticklabels=table.index)
    ax.grid(False)
    fig.colorbar(heat, ax=ax, label=unit, shrink=.78)
    if annotate:
        for i, row in enumerate(table.to_numpy()):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.1f}" if np.isfinite(value) else "KXĐ", ha="center", va="center",
                        color="white" if value > (low+high)*.7 else NAVY, fontsize=8)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m123_figures(base, rates, detail, scenarios, curves):
    n = int(base.flows.sum())
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    for i, (label, row) in enumerate(base.iterrows()):
        highlighted = label in ("DOS_SYN_Hping", "ARP_poisioning")
        values = row[["flows_rank", "packets_rank", "payload_rank"]]
        ax.plot(range(3), values, marker="o", lw=2.8 if highlighted else 1, color=PALETTE[i], alpha=1 if highlighted else .59)
        ax.text(2.06, values.iloc[-1], label, fontsize=8, va="center", color=PALETTE[i])
    ax.set(xticks=range(3), xticklabels=["Luồng", "Gói", "Payload (byte)"],
           yticks=range(1, 13), ylabel="Hạng", xlim=(-.13, 3.35), ylim=(12.5, .5))
    save(fig, "m1_rank", "D1, 12 nhãn", n)
    fig, ax = plt.subplots(figsize=(8.7, 3.8))
    ax.barh(rates.scope, rates.attack_pct, color=[BLUE, TEAL, RUST])
    ax.set(xlim=(0, 125), xlabel="Tỷ lệ luồng tấn công", title="Tỷ lệ theo điều kiện dịch vụ", xticks=range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter())
    for i, r in enumerate(rates.itertuples()):
        ax.text(r.attack_pct + 1.4, i, f"{r.attack_pct:.2f}%  ({r.attacks:,}/{r.n:,})", va="center", fontsize=9)
    ax.invert_yaxis()
    save(fig, "m2_rates", "D1, D3 và dịch vụ chưa xác định", n)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    heatmap(fig, ax, detail[["retained_pct"]].rename(columns={"retained_pct": "Có tên"}), 0, 100, "Giữ lại trong nhãn (%)", "YlGnBu", True)
    save(fig, "m2_retention", "D3 trên từng nhãn D1", n)
    leaders = base.nlargest(3, "payload").index
    focus = scenarios.loc[scenarios[LABEL].eq("MQTT_Publish")]
    fig, ax = plt.subplots(figsize=(8.5, 4.25))
    for label, color in zip(leaders, [TEAL, RUST, BLUE]):
        part = scenarios.loc[scenarios[LABEL].eq(label)]
        ax.plot(range(len(KS)), part["rank"], marker="o", color=color, label=label)
    ax.set(xticks=range(len(KS)), xticklabels=KS, xlabel="Số luồng payload lớn nhất tạm bỏ",
           ylabel="Hạng theo tổng payload")
    ax.invert_yaxis()
    ax.legend()
    save(fig, "m3_ranks", "D4(k), hạng trong tập còn lại", n)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(range(len(KS)), focus.share_pct, marker="o", color=RUST)
    ax.set(xticks=range(len(KS)), xticklabels=KS, xlabel="Số luồng payload lớn nhất tạm bỏ",
           ylabel="MQTT_Publish (% payload)", ylim=(0, focus.share_pct.max()*1.12))
    save(fig, "m3_share", "D4(k), mẫu số là tổng payload sau loại", n)
    fig, ax = plt.subplots(figsize=(7.7, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#718498", label="Bình đẳng")
    for (k, (x, y)), color in zip(curves.items(), PALETTE):
        ax.plot(x, y, color=color, label=f"k = {k}, n = {len(x)-1:,}")
    ax.set(xlabel="Tỷ phần luồng tích lũy", ylabel="Tỷ phần payload tích lũy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    save(fig, "m3_lorenz", "D4(k), đường Lorenz", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m4_figures(corr, boot):
    pair_delta = corr.loc[corr.scope.ne("D1")].assign(pair=lambda f: f.a + " / " + f.b)
    table = pair_delta.pivot(index="scope", columns="pair", values="delta")
    index = boot.set_index("scope").n
    table.index = [f"{label} ({index[label]:,})" for label in table.index]
    pair_labels = {
        "flow_duration": "Thời lượng", "fwd_pkts_tot": "Gói đi", "bwd_pkts_tot": "Gói về",
        "flow_pkts_payload.tot": "Payload", "flow_iat.avg": "IAT TB", "flow_pkts_per_sec": "Gói/giây",
    }
    table.columns = [" / ".join(pair_labels[col] for col in pair.split(" / ")) for pair in table.columns]
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    heatmap(fig, ax, table, -2, 2, "ρ nhóm − ρ chung", "RdBu_r")
    ax.tick_params(axis="x", labelrotation=55)
    ax.set_title("Chênh lệch Spearman theo nhãn. Ô xám biểu thị hệ số không xác định")
    n = int(boot.n.sum())
    save(fig, "m4_heatmap", "D1, cỡ nhóm trong ngoặc", n)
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
    ax.set(yticks=range(len(boot)), yticklabels=[f"{r.scope} (n={r.n:,})" for r in boot.itertuples()],
           xlabel="Chênh lệch ρ Spearman, nhóm − D1", title="Thời lượng và payload. Khoảng bootstrap 95%")
    save(fig, "m4_bootstrap", "D1, 500 lần bootstrap; màu cam khi n < 100", n)


@plt.style.context(REPORT_STYLE, after_reset=True)
def m5_figures(probability, summary):
    from .sampling import METHODS

    n = int(probability.N.iloc[0])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for label, color in zip(RARE, PALETTE):
        group = probability.loc[probability[LABEL].eq(label)]
        ax.plot(group.m, group.p0, color=color, label=f"{label}, K = {group.K.iloc[0]}")
        ax.scatter(group.m, group.sim_p0, color=color, edgecolor="white", s=48, zorder=3)
    ax.set(xlabel="Cỡ mẫu ngẫu nhiên đơn", ylabel="Xác suất bỏ sót nhãn", ylim=(0, 1.02),
           title="Đường lý thuyết và điểm mô phỏng")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    save(fig, "m5_probability", "D1, 2.000 lần mô phỏng mỗi điểm", n)
    for mode in ("coverage", "tradeoff"):
        fig, ax = plt.subplots(figsize=(8.3, 4.15))
        for (method, name), color, marker in zip(METHODS.items(), PALETTE, ["o", "s", "^", "D"]):
            group = summary.loc[summary.method.eq(method)]
            ax.plot(group.m if mode == "coverage" else group.tvd, group.coverage,
                    color=color, marker=marker, label=name, lw=1.8)
        ax.set(xlabel="Cỡ mẫu" if mode == "coverage" else "TVD trung bình so với D1",
               ylabel="Độ bao phủ nhãn trung bình")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
        save(fig, f"m5_{mode}", "D1, trung bình 30 seed mỗi cấu hình", n)
